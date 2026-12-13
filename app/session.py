"""One Session per connected client: owns the event bus and all stage tasks.

The transport only *publishes* ingest events and *forwards* outbound events;
everything else happens in stages, so ingestion, inference and rendering are
decoupled and cancel independently.
"""
from __future__ import annotations

import asyncio
import base64
import logging
import uuid
from typing import Awaitable, Callable

import numpy as np

from .agent import Timeline, TurnManager
from .bus import EventBus
from .config import Settings, settings as default_settings
from .events import (AgentMessage, AgentState, AudioFrame, KeyframeAdded, SessionClosed, SpeechEnded,
                     SpeechStarted, TTSAudio, VADScore, VideoFrame, VisualContextReady, now)
from .metrics import Metrics
from .protocol import KIND_AUDIO, KIND_TTS, KIND_VIDEO, Packet, encode
from .stages import Stage, VADStage
from .vision.stage import VisionStage

log = logging.getLogger(__name__)
SendJSON = Callable[[dict], Awaitable[None]]
SendBytes = Callable[[bytes], Awaitable[None]]


class SeqTracker:
    """Counts gaps / reorders per media kind for transport health."""

    def __init__(self) -> None:
        self.last: int | None = None
        self.gaps = 0
        self.reordered = 0

    def see(self, seq: int) -> int:
        """Returns the number of frames missing before `seq` (-1 = stale/duplicate)."""
        missing = 0
        if self.last is not None:
            if seq > self.last + 1:
                missing = seq - self.last - 1
                self.gaps += missing
            elif seq <= self.last:
                self.reordered += 1
                return -1
        self.last = seq
        return missing


class Session:
    MAX_CONCEAL_FRAMES = 25  # conceal up to 500 ms of lost audio; beyond that, resync

    def __init__(self, send_json: SendJSON, settings: Settings = default_settings,
                 metrics: Metrics | None = None, send_bytes: SendBytes | None = None,
                 agent: bool = True):
        self.id = uuid.uuid4().hex[:8]
        self.settings = settings
        self.bus = EventBus()
        self.metrics = metrics or Metrics()
        self.send_json = send_json
        self.send_bytes = send_bytes
        self.seq = {KIND_AUDIO: SeqTracker(), KIND_VIDEO: SeqTracker()}
        self.timeline = Timeline()
        self.vision = VisionStage(self.bus, self.metrics, auto_turns=not agent)
        self.stages: list[Stage] = [VADStage(self.bus, self.metrics, settings), self.vision]
        self.agent: TurnManager | None = None
        if agent:
            self.agent = TurnManager(self.bus, self.metrics, self.vision, self.timeline, self.send_json)
            self.stages.append(self.agent)
        self._out = self.bus.subscribe(SpeechStarted, SpeechEnded, VADScore, KeyframeAdded, AgentState,
                                       VisualContextReady, AgentMessage, maxsize=512, policy="drop_oldest")
        self._audio_out = self.bus.subscribe(TTSAudio, maxsize=1000, policy="block")   # never drop speech
        self._tasks: list[asyncio.Task] = []
        self.started_at = now()
        self.audio_samples = 0

    # ---- lifecycle ------------------------------------------------------
    def start(self) -> None:
        for st in self.stages:
            self._tasks.append(asyncio.create_task(self._guard(st), name=f"{self.id}:{st.name}"))
        self._tasks.append(asyncio.create_task(self._outbound(), name=f"{self.id}:outbound"))
        self._tasks.append(asyncio.create_task(self._audio_sender(), name=f"{self.id}:audio-out"))

    async def _guard(self, st: Stage) -> None:
        try:
            await st.run()
        except asyncio.CancelledError:
            raise
        except Exception:  # a crashing stage must not kill the connection silently
            log.exception("stage %s crashed", st.name)
            await self.send_json({"type": "error", "stage": st.name})

    async def close(self, reason: str = "closed") -> None:
        self.bus.publish(SessionClosed(reason=reason))
        if self.agent:
            await self.agent.close()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    # ---- ingest (called by transport) ----------------------------------
    def ingest(self, pkt: Packet) -> None:
        missing = self.seq[pkt.kind].see(pkt.seq)
        if missing < 0:          # late/duplicate frame: audio is time-critical, drop it
            self.metrics.inc("stale_frames")
            return
        if pkt.kind == KIND_AUDIO:
            pcm = np.frombuffer(pkt.payload, dtype=np.int16)
            if missing:
                # Packet-loss concealment: insert silence so the server's audio
                # clock stays aligned with the client's (keeps VAD timestamps and
                # audio/video alignment correct).
                n = min(missing, self.MAX_CONCEAL_FRAMES)
                self.metrics.inc("audio_frames_concealed", n)
                filler = np.zeros(len(pcm) * n, dtype=np.int16)
                self.audio_samples += len(filler)
                self.timeline.add(len(filler), now(), pkt.ts_ms)
                self.bus.publish(AudioFrame(pcm=filler, seq=pkt.seq - 1, client_ts=pkt.ts_ms))
            self.audio_samples += len(pcm)
            self.timeline.add(len(pcm), now(), pkt.ts_ms)
            self.metrics.inc("audio_frames")
            self.bus.publish(AudioFrame(pcm=pcm, seq=pkt.seq, client_ts=pkt.ts_ms))
        elif pkt.kind == KIND_VIDEO:
            self.metrics.inc("video_frames")
            self.bus.publish(VideoFrame(jpeg=pkt.payload, seq=pkt.seq, client_ts=pkt.ts_ms))

    # ---- outbound -------------------------------------------------------
    async def _audio_sender(self) -> None:
        async for ev in self._audio_out:
            assert isinstance(ev, TTSAudio)
            t = self.agent.turn if self.agent else None
            if t is None or t.id != ev.turn or t.cancelled:
                self.metrics.inc("tts_chunks_discarded_after_cancel")
                continue
            if self.send_bytes:
                await self.send_bytes(encode(KIND_TTS, ev.seq, now() * 1000, ev.pcm))

    async def _outbound(self) -> None:
        async for ev in self._out:
            if isinstance(ev, VADScore):
                msg = {"type": "vad", "p": round(ev.prob, 3), "speaking": ev.speaking}
            elif isinstance(ev, SpeechStarted):
                msg = {"type": "speech_start", "audio_t": round(ev.audio_t, 3)}
            elif isinstance(ev, SpeechEnded):
                msg = {"type": "speech_end", "audio_t": round(ev.audio_t, 3),
                       "duration_s": round(ev.duration_s, 3)}
            elif isinstance(ev, KeyframeAdded):
                msg = {"type": "keyframe", "reason": ev.reason, "score": round(ev.score, 3),
                       "kept": ev.kept, "seen": ev.seen}
            elif isinstance(ev, AgentState):
                msg = {"type": "agent_state", "state": ev.state, "turn": ev.turn}
            elif isinstance(ev, AgentMessage):
                msg = ev.payload
            elif isinstance(ev, VisualContextReady):
                p = ev.pack
                msg = {"type": "visual_context", "images": [i.role for i in p.images],
                       "captions": [i.caption for i in p.images], "tokens": p.est_tokens,
                       "naive_tokens": p.frames_in_window * self.vision.budget.tokens_per_image,
                       "candidates": p.candidates, "build_ms": round(p.build_ms, 1)}
                if self.settings.debug_previews:   # lets the UI show exactly what the VLM will see
                    msg["previews"] = ["data:image/jpeg;base64," + base64.b64encode(i.jpeg).decode()
                                       for i in p.images]
            else:
                continue
            await self.send_json(msg)

    def health(self) -> dict:
        return {
            "session": self.id,
            "uptime_s": round(now() - self.started_at, 1),
            "audio_s": round(self.audio_samples / self.settings.vad.sample_rate, 2),
            "audio_gaps": self.seq[KIND_AUDIO].gaps,
            "video_gaps": self.seq[KIND_VIDEO].gaps,
            "reordered": self.seq[KIND_AUDIO].reordered + self.seq[KIND_VIDEO].reordered,
            "bus": self.bus.stats(),
        }
