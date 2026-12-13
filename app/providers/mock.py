"""Simulated providers: no keys, no network, deterministic-ish latencies.

They exist so the whole pipeline (streaming, chunking, gating, cancellation,
metrics) can be run and benchmarked anywhere. Their latencies are *parameters*
(defaults approximate published figures for Deepgram finalize, Groq TTFT and
Cartesia first-chunk latency) and every report that uses them says so.
"""
from __future__ import annotations

import asyncio
import os
import random
import re
from typing import AsyncIterator

import numpy as np

_rng = random.Random(0)


def _ms(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _jitter(ms: float, frac: float = 0.15) -> float:
    return max(0.0, ms * (1 + _rng.uniform(-frac, frac))) / 1000


class MockASR:
    name = "sim-asr"

    def __init__(self) -> None:
        self.final_ms = _ms("SIM_ASR_FINAL_MS", 50)
        self.hint: str | None = None
        self._samples = 0

    async def start(self) -> None: ...

    def begin(self, preroll) -> None:
        self._samples = 0 if preroll is None else len(preroll)

    def feed(self, pcm: np.ndarray) -> None:
        self._samples += len(pcm)

    def partial(self) -> str:
        """Simulates a streaming ASR whose interim result is already complete at
        end of speech (the common case). SIM_ASR_PARTIAL=0 disables it."""
        return (self.hint or "") if os.getenv("SIM_ASR_PARTIAL", "1") == "1" else ""

    async def finalize(self, utterance: np.ndarray) -> str:
        await asyncio.sleep(_jitter(self.final_ms))
        if self.hint:
            return self.hint
        return f"(simulated transcript of {len(utterance) / 16000:.1f} s of speech) what can you see right now?"

    def end(self) -> None:
        """The hint is sticky until the client sends the next one."""

    async def close(self) -> None: ...


class MockLLM:
    name = "sim-vlm"

    def __init__(self) -> None:
        self.ttft_ms = _ms("SIM_LLM_TTFT_MS", 230)
        self.tok_s = _ms("SIM_LLM_TOKENS_PER_S", 250)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        user = messages[-1]["content"]
        text = user if isinstance(user, str) else " ".join(p.get("text", "") for p in user if p.get("type") == "text")
        n_img = 0 if isinstance(user, str) else sum(p.get("type") == "image_url" for p in user)
        said = re.sub(r"\s+", " ", text.split("User said:")[-1]).strip().strip('"')[:80]
        reply = os.getenv("SIM_LLM_REPLY") or (f"This is the simulated model. I received {n_img} image{'s' if n_img != 1 else ''} "
                 f"and your words: {said}. Add a Groq key to get real answers about what the camera sees.")
        await asyncio.sleep(_jitter(self.ttft_ms))
        for tok in re.findall(r"\S+\s*", reply):
            yield tok
            await asyncio.sleep(1 / self.tok_s)


class _MockTTSStream:
    SR = 24000

    def __init__(self, first_ms: float, rtf: float):
        self.first_ms, self.rtf = first_ms, rtf
        self.q: asyncio.Queue[str | None] = asyncio.Queue()
        self.cancelled = False
        self._first = True

    async def push(self, text: str) -> None:
        await self.q.put(text)

    async def finish(self) -> None:
        await self.q.put(None)

    async def cancel(self) -> None:
        self.cancelled = True
        await self.q.put(None)

    def _syllable(self, word: str) -> np.ndarray:
        """Vowel-like harmonic burst: sounds like murmured speech, ~real word length."""
        dur = min(0.45, 0.12 + 0.045 * len(word))
        t = np.arange(int(dur * self.SR)) / self.SR
        f0 = 120 + 25 * np.sin(2 * np.pi * 1.3 * t + len(word))           # intonation
        phase = 2 * np.pi * np.cumsum(f0) / self.SR
        sig = sum(np.sin(k * phase) * w for k, w in ((1, 1.0), (2, 0.6), (3, 0.45), (4, 0.25), (6, 0.12)))
        env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5
        gap = np.zeros(int(0.05 * self.SR))
        return np.concatenate([sig * env * 0.18, gap])

    async def audio(self) -> AsyncIterator[bytes]:
        while True:
            text = await self.q.get()
            if text is None or self.cancelled:
                return
            if self._first:
                await asyncio.sleep(_jitter(self.first_ms))
                self._first = False
            for word in text.split():
                pcm = (np.clip(self._syllable(word), -1, 1) * 32767).astype(np.int16).tobytes()
                for i in range(0, len(pcm), 4800):           # 100 ms chunks, like a real TTS stream
                    if self.cancelled:
                        return
                    yield pcm[i:i + 4800]
                    await asyncio.sleep(0.1 / self.rtf)


class MockTTS:
    name = "sim-tts"
    sample_rate = 24000

    def __init__(self) -> None:
        self.first_ms = _ms("SIM_TTS_FIRST_MS", 90)
        self.rtf = _ms("SIM_TTS_REALTIME_FACTOR", 6)

    async def open(self, turn_id: str) -> _MockTTSStream:
        return _MockTTSStream(self.first_ms, self.rtf)

    async def close(self) -> None: ...
