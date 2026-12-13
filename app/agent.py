"""TurnManager: the conversational orchestrator (Phases 3 and 4).

Pipelined turn, all stages overlapping:

  user stops ─160 ms─▶ SpeechPaused (speculative end of turn)
                         ├─ ASR finalize ─┐   (streaming ASR: only the tail is left)
                         └─ visual pack  ─┴─▶ VLM stream ─tokens─▶ PhraseChunker ─▶ TTS stream
                                                                                       │ PCM chunks
                         release gate (≥ RELEASE_MS of silence) ◀──────────────────────┘
                                         │ paced ≤ LEAD_MS ahead of playback
                                         ▼
                                     TTSAudio ─▶ WebSocket ─▶ browser player

  SpeechResumed before release  -> turn dropped silently (false end of turn)
  SpeechStarted while speaking  -> BARGE-IN: client told to flush first, then the
                                   VLM stream, TTS context and sender are cancelled.
"""
from __future__ import annotations

import asyncio
import itertools
import re
import logging
import os
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .bus import EventBus
from .events import (AgentMessage, AgentState, AudioFrame, ClientControl, SpeechEnded,
                     SpeechPaused, SpeechResumed, SpeechStarted, TTSAudio, now)
from .metrics import Metrics
from .providers import get_llm, make_asr, make_tts
from .stages import Stage
from .textchunk import PhraseChunker
from .vision.selector import ContextPack, build_context

log = logging.getLogger(__name__)
SR_IN = 16000
# Never start talking before the end of turn is confirmed (VAD hangover). The
# pipeline starts at the *speculative* end (VAD_SPEC_SILENCE_MS) so this gate
# usually costs nothing: it only holds audio that would otherwise be early.
RELEASE_MS = float(os.getenv("RELEASE_MS", os.getenv("VAD_MIN_SILENCE_MS", 320)))
EAGER_LLM = os.getenv("EAGER_LLM", "1") == "1"
LEAD_MS = float(os.getenv("PLAYBACK_LEAD_MS", 300)) # max audio buffered ahead in the client
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", 8))

SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", (
    "You are a real-time voice assistant that can see the user through their webcam. "
    "Answer in one or two short spoken sentences (under 40 words), plain conversational English, "
    "no lists, no markdown, no emojis. Images you may get: 'now' is the live camera view at the "
    "moment the user stopped talking; 'context' is a collage of earlier moments since the last turn, "
    "tiles numbered #1, #2... in time order; 'zoom' is a close-up of what most recently changed. "
    "Ground what you say in what is visible. If you cannot tell, say so briefly."))


class Timeline:
    """Maps audio-stream sample positions to server/client arrival times."""

    def __init__(self, keep: int = 3000):
        self.frames: deque[tuple[int, float, float]] = deque(maxlen=keep)   # (end_sample, ts, client_ts)
        self.samples = 0

    def add(self, n: int, ts: float, client_ts: float) -> None:
        self.samples += n
        self.frames.append((self.samples, ts, client_ts))

    def at(self, audio_t: float) -> tuple[float, float]:
        s = int(audio_t * SR_IN)
        for end, ts, cts in self.frames:
            if end >= s:
                return ts, cts
        return (self.frames[-1][1], self.frames[-1][2]) if self.frames else (now(), 0.0)


@dataclass
class Turn:
    id: int
    end_wall: float               # server time the user's last speech frame arrived
    end_client_ts: float          # same moment on the client's clock (for client-side TTFAB)
    source: str = "voice"         # "voice" | "text"
    transcript: str = ""
    task: asyncio.Task | None = None
    tts_stream: object | None = None
    released: bool = False
    cancelled: bool = False
    text_out: str = ""
    audio_s: float = 0.0          # audio sent so far (s)
    play_t0: float = 0.0
    eager: bool = False           # VLM started on the interim transcript
    marks: dict = field(default_factory=dict)

    def mark(self, k: str) -> None:
        self.marks.setdefault(k, now())

    def ms(self, a: str, b: str) -> float | None:
        if a in self.marks and b in self.marks:
            return round((self.marks[b] - self.marks[a]) * 1000, 1)
        return None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).split().__str__()


class TurnManager(Stage):
    name = "agent"

    def __init__(self, bus: EventBus, metrics: Metrics, vision, timeline: Timeline, send_now):
        super().__init__(bus, metrics)
        self.vision, self.timeline, self.send_now = vision, timeline, send_now
        self.asr, self.llm, self.tts = make_asr(), get_llm(), make_tts()
        self.sub = bus.subscribe(SpeechStarted, SpeechPaused, SpeechResumed, SpeechEnded,
                                 AudioFrame, ClientControl, maxsize=4000, policy="block")
        self.ids = itertools.count(1)
        self.turn: Turn | None = None
        self.history: list[dict] = []
        self.listening_audio = False
        self.recent = deque(maxlen=200)           # (start_sample, pcm) last ~4 s, for ASR catch-up
        self.utt_turn_started = False             # a turn was already started for this utterance
        self.carry = ""                           # transcript of a turn the user talked over before it spoke
        self.samples = 0
        self.ready = asyncio.Event()

    # ------------------------------------------------------------------ lifecycle
    async def run(self) -> None:
        asyncio.create_task(self._warmup())
        async for ev in self.sub:
            if isinstance(ev, AudioFrame):
                self._on_audio(ev)
            elif isinstance(ev, SpeechStarted):
                await self._on_speech_start(ev)
            elif isinstance(ev, SpeechPaused):
                if not self._active():
                    self._start_turn(ev.audio_t, utterance=ev.audio)
            elif isinstance(ev, SpeechResumed):
                await self._on_resume(ev)
            elif isinstance(ev, SpeechEnded):
                self.listening_audio = False
                if not self._active() and not self.utt_turn_started:
                    self._start_turn(ev.audio_t, utterance=ev.audio)   # no pause was emitted
                self.asr.end()
            elif isinstance(ev, ClientControl):
                await self._on_control(ev)

    async def _warmup(self) -> None:
        try:
            await self.asr.start()
            for p in (self.llm, self.tts):
                if hasattr(p, "warmup"):
                    await p.warmup()
            await self.send_now({"type": "providers", "asr": self.asr.name, "llm": self.llm.name, "tts": self.tts.name})
        except Exception as e:
            log.exception("provider warmup failed")
            await self.send_now({"type": "error", "message": f"provider warmup failed: {e}"})
        finally:
            self.ready.set()

    async def close(self) -> None:
        if self.turn and self._active():
            await self._cancel(self.turn, "session_closed", now())
        for p in (self.asr, self.tts):
            try:
                await p.close()
            except Exception:
                pass

    def _active(self) -> bool:
        return self.turn is not None and self.turn.task is not None and not self.turn.task.done() \
            and not self.turn.cancelled

    # ------------------------------------------------------------------ input events
    def _on_audio(self, ev: AudioFrame) -> None:
        self.recent.append((self.samples, ev.pcm))
        self.samples += len(ev.pcm)
        if self.listening_audio:
            self.asr.feed(ev.pcm)

    async def _on_speech_start(self, ev: SpeechStarted) -> None:
        t_detect = ev.ts
        if self.turn and self._active():
            if self.turn.released:
                await self._cancel(self.turn, "barge_in", t_detect, onset_audio_t=ev.audio_t)
            else:
                # the user kept talking before we answered: fold what they said into the next turn
                self.carry = (self.carry + " " + self.turn.transcript).strip()
                await self._cancel(self.turn, "user_continued", t_detect)
        self.utt_turn_started = False
        # start streaming this utterance to ASR, catching up from the onset (minus 200 ms)
        onset = max(0, int((ev.audio_t - 0.2) * SR_IN))
        catchup = [pcm[max(0, onset - s):] for s, pcm in self.recent if s + len(pcm) > onset]
        self.asr.begin(np.concatenate(catchup) if catchup else None)
        self.listening_audio = True
        # pre-warm the visual context cache (mosaic/zoom encodes) off the critical path
        v = self.vision
        asyncio.create_task(asyncio.to_thread(build_context, v.buf, v.last_turn_end, now(), v.budget, 0))
        await self.send_now({"type": "user_speaking"})

    async def _on_resume(self, ev: SpeechResumed) -> None:
        if self.turn and self._active():
            if self.turn.released:
                await self._cancel(self.turn, "barge_in", ev.ts, onset_audio_t=ev.audio_t)
            else:
                self.metrics.inc("speculative_turns_dropped")
                await self._cancel(self.turn, "false_end_of_turn", ev.ts)
                self.utt_turn_started = False

    async def _on_control(self, ev: ClientControl) -> None:
        if ev.kind == "text_turn":                       # typed question / scripted benchmark question
            if self._active():
                await self._cancel(self.turn, "barge_in_text", ev.ts)
            self._start_turn(None, utterance=None, text=str(ev.payload.get("text", "")))
        elif ev.kind == "hint_transcript" and hasattr(self.asr, "hint"):
            self.asr.hint = str(ev.payload.get("text", "")) or None   # simulated ASR only
        elif ev.kind == "cancel_ack":
            t = self.turn
            if t and t.id == ev.payload.get("turn") and "cancel_detect" in t.marks:
                ms = (ev.ts - t.marks["cancel_detect"]) * 1000
                self.metrics.observe("bargein_detect_to_client_flushed_ms", ms)
                await self.send_now({"type": "bargein_metrics", "turn": t.id, "detect_to_client_flushed_ms": round(ms, 1)})
        elif ev.kind == "reset":
            self.history.clear()

    # ------------------------------------------------------------------ turn
    def _start_turn(self, end_audio_t: float | None, utterance: np.ndarray | None, text: str | None = None) -> None:
        if end_audio_t is None:
            end_wall, end_cts = now(), 0.0
        else:
            end_wall, end_cts = self.timeline.at(end_audio_t)
        t = Turn(next(self.ids), end_wall, end_cts, source="text" if text is not None else "voice")
        if text is None:
            self.utt_turn_started = True
        t.marks["end_of_speech"] = end_wall
        t.mark("turn_start")
        self.turn = t
        self.bus.publish(AgentState(state="thinking", turn=t.id))
        t.task = asyncio.create_task(self._run_turn(t, utterance, text), name=f"turn-{t.id}")

    async def _run_turn(self, t: Turn, utterance, text) -> None:
        try:
            await self._pipeline(t, utterance, text)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("turn %s failed", t.id)
            self.metrics.inc("turn_errors")
            await self.send_now({"type": "error", "turn": t.id, "message": str(e)[:300]})
            self.bus.publish(AgentState(state="listening", turn=t.id))

    async def _pipeline(self, t: Turn, utterance, text) -> None:
        await self.ready.wait()

        async def final_transcript() -> str:
            if text is not None:
                return text
            return await self.asr.finalize(utterance if utterance is not None else np.zeros(0, np.int16))

        async def visual() -> ContextPack:
            v = self.vision
            return await asyncio.to_thread(build_context, v.buf, v.last_turn_end, t.end_wall, v.budget,
                                           v.frames_since_turn)

        # 1. ASR tail + visual context in parallel. With a streaming ASR the
        #    interim transcript is usually already complete at this point, so
        #    (EAGER_LLM) the VLM starts on it right away and is restarted only
        #    if the final transcript turns out different.
        final_task = asyncio.create_task(final_transcript())
        try:
            pack = await visual()
        except BaseException:
            final_task.cancel()
            raise
        t.mark("ctx_ready")
        self.vision.record(pack, t.end_wall)
        partial = "" if text is not None else self.asr.partial().strip()
        respond: asyncio.Task | None = None
        if EAGER_LLM and partial:
            t.eager = True
            respond = asyncio.create_task(self._respond(t, partial, pack))
        try:
            tr = (await final_task).strip()
        except BaseException:
            if respond:
                respond.cancel()
            raise
        t.mark("asr_final")
        if respond is not None:
            if _norm(tr) == _norm(partial) or not tr or t.released:
                await respond
            else:                                   # interim was wrong: restart on the final text
                self.metrics.inc("eager_restarts")
                respond.cancel()
                await asyncio.gather(respond, return_exceptions=True)
                if t.tts_stream is not None:
                    await t.tts_stream.cancel()
                t.marks = {k: v for k, v in t.marks.items() if k in ("end_of_speech", "turn_start", "asr_final")}
                t.text_out, t.eager = "", False
                await self._respond(t, tr, pack)
        else:
            if not tr:
                self.metrics.inc("empty_transcripts")
                t.cancelled = True
                self.bus.publish(AgentState(state="listening", turn=t.id))
                return
            await self._respond(t, tr, pack)

        # 4. let the client finish playing, then commit the turn
        remaining = t.play_t0 + t.audio_s - now()
        if remaining > 0:
            await asyncio.sleep(remaining)
        self.vision.last_turn_end, self.vision.frames_since_turn = t.end_wall, 0
        self._commit(t, t.text_out)
        self._report(t)
        self.bus.publish(AgentState(state="listening", turn=t.id))

    async def _respond(self, t: Turn, transcript: str, pack: ContextPack) -> None:
        t.transcript = (self.carry + " " + transcript).strip() if t.source == "voice" else transcript
        await self.send_now({"type": "user_transcript", "turn": t.id, "text": t.transcript,
                             "images": [i.role for i in pack.images], "tokens": pack.est_tokens})
        # 2. VLM -> chunker -> TTS and 3. TTS -> gate -> paced sender, concurrently
        messages = self._messages(t.transcript, pack)
        t.tts_stream = await self.tts.open(f"turn-{t.id}-{id(t)}-{len(t.marks)}")
        await asyncio.gather(self._generate(t, messages), self._speak(t))
        self.carry = ""

    def _messages(self, transcript: str, pack: ContextPack) -> list[dict]:
        import base64
        content: list[dict] = [{"type": "image_url", "image_url": {
            "url": "data:image/jpeg;base64," + base64.b64encode(im.jpeg).decode()}} for im in pack.images]
        content.append({"type": "text", "text": (pack.prompt_text() + "\n\n" if pack.images else "")
                        + f'User said: "{transcript}"'})
        return [{"role": "system", "content": SYSTEM_PROMPT}, *self.history[-2 * HISTORY_TURNS:],
                {"role": "user", "content": content}]

    async def _generate(self, t: Turn, messages: list[dict]) -> None:
        chunker = PhraseChunker()
        t.mark("llm_request")
        async for tok in self.llm.stream(messages):
            t.mark("llm_first_token")
            for chunk in chunker.add(tok):
                await self._to_tts(t, chunk)
        rest = chunker.flush()
        if rest:
            await self._to_tts(t, rest)
        t.mark("llm_done")
        await t.tts_stream.finish()

    async def _to_tts(self, t: Turn, chunk: str) -> None:
        t.mark("tts_first_text")
        t.text_out += chunk
        await t.tts_stream.push(chunk)
        await self.send_now({"type": "assistant_delta", "turn": t.id, "text": chunk})

    async def _speak(self, t: Turn) -> None:
        sr = self.tts.sample_rate
        seq = 0
        async for pcm in t.tts_stream.audio():
            if t.cancelled:
                return
            if not t.released:
                t.mark("tts_first_audio")
                wait = t.end_wall + RELEASE_MS / 1000 - now()
                if wait > 0:                                  # release gate
                    await asyncio.sleep(wait)
                t.released = True
                t.play_t0 = now()
                t.mark("first_audio_sent")
                await self.send_now({"type": "assistant_audio_start", "turn": t.id,
                                     "end_client_ts": t.end_client_ts, "sample_rate": sr})
                self.bus.publish(AgentState(state="speaking", turn=t.id))
            else:                                             # pacing: stay <= LEAD_MS ahead
                ahead = t.play_t0 + t.audio_s - now()
                if ahead > LEAD_MS / 1000:
                    await asyncio.sleep(ahead - LEAD_MS / 1000)
            if t.cancelled:
                return
            self.bus.publish(TTSAudio(turn=t.id, pcm=pcm, seq=seq))
            seq += 1
            t.audio_s += len(pcm) / 2 / sr

    # ------------------------------------------------------------------ cancellation (Phase 4)
    async def _cancel(self, t: Turn, reason: str, t_detect: float, onset_audio_t: float | None = None) -> None:
        if t.cancelled:
            return
        t.cancelled = True
        t.marks["cancel_detect"] = t_detect
        # 1. tell the client to flush its playback buffer: playback stops first
        if t.released:
            await self.send_now({"type": "cancel", "turn": t.id, "reason": reason})
            t.mark("cancel_sent")
        # 2. stop generation at the source: LLM HTTP stream, TTS context, sender
        if t.task and not t.task.done():
            t.task.cancel()
        if t.tts_stream is not None:
            await t.tts_stream.cancel()
        if t.task:
            await asyncio.wait([t.task], timeout=0.2)
        t.mark("cancel_done")
        server_ms = (t.marks["cancel_done"] - t_detect) * 1000
        self.metrics.inc(f"turns_cancelled_{reason}")
        if t.released:
            # what the user actually heard: text pro-rated by audio played
            played = max(0.0, min(1.0, (t_detect - t.play_t0) / t.audio_s)) if t.audio_s else 0.0
            heard = t.text_out[: int(len(t.text_out) * played)].rsplit(" ", 1)[0]
            self._commit(t, (heard + " ... [interrupted by the user]").strip())
            self.metrics.observe("bargein_cancel_server_ms", server_ms)
            msg = {"type": "bargein_metrics", "turn": t.id, "reason": reason,
                   "cancel_server_ms": round(server_ms, 1), "sent_audio_s": round(t.audio_s, 2),
                   "heard_fraction": round(played, 2)}
            if onset_audio_t is not None:
                onset_wall, _ = self.timeline.at(onset_audio_t)
                det = (t_detect - onset_wall) * 1000
                self.metrics.observe("bargein_detect_ms", det)
                msg["detect_ms"] = round(det, 1)
            await self.send_now(msg)
        self.bus.publish(AgentState(state="listening", turn=t.id))

    # ------------------------------------------------------------------ bookkeeping
    def _commit(self, t: Turn, assistant_text: str) -> None:
        self.history += [{"role": "user", "content": t.transcript},
                         {"role": "assistant", "content": assistant_text or "..."}]

    def _report(self, t: Turn) -> None:
        m = {
            "turn": t.id, "source": t.source,
            "ttfab_ms": t.ms("end_of_speech", "first_audio_sent"),
            "spec_wait_ms": t.ms("end_of_speech", "turn_start"),
            "asr_final_ms": t.ms("turn_start", "asr_final"),
            "pre_llm_ms": t.ms("turn_start", "llm_request"),
            "vlm_ttft_ms": t.ms("llm_request", "llm_first_token"),
            "first_phrase_ms": t.ms("llm_first_token", "tts_first_text"),
            "tts_first_audio_ms": t.ms("tts_first_text", "tts_first_audio"),
            "gate_wait_ms": t.ms("tts_first_audio", "first_audio_sent"),
            "audio_s": round(t.audio_s, 2), "end_client_ts": t.end_client_ts, "eager": t.eager,
        }
        for k, v in m.items():
            if k.endswith("_ms") and v is not None:
                self.metrics.observe(f"turn_{k}", v)
        self.bus.publish(AgentMessage(payload={"type": "turn_metrics", **m, "text": t.text_out}))
