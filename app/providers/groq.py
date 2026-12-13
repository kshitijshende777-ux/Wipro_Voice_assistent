"""Groq: streaming vision LLM (OpenAI-compatible) and Whisper ASR fallback."""
from __future__ import annotations

import io
import json
import logging
import os
import wave
from typing import AsyncIterator

import httpx
import numpy as np

log = logging.getLogger(__name__)
BASE = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")


def _client() -> httpx.AsyncClient:
    # One pooled keep-alive client per process: no TCP/TLS handshake on the hot path.
    return httpx.AsyncClient(base_url=BASE, timeout=httpx.Timeout(20.0, connect=5.0),
                             headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                             limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=120))


class GroqLLM:
    def __init__(self) -> None:
        self.model = os.getenv("GROQ_VLM_MODEL", "qwen/qwen3.8-27b")
        self.name = f"groq:{self.model}"
        self.max_tokens = int(os.getenv("LLM_MAX_TOKENS", 160))
        self.reasoning = os.getenv("GROQ_REASONING_EFFORT", "none")   # thinking off: it only adds latency here
        self.http = _client()

    async def warmup(self) -> None:
        try:
            await self.http.get("/models")
        except httpx.HTTPError as e:
            log.warning("groq warmup failed: %s", e)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        body = {"model": self.model, "messages": messages, "stream": True, "temperature": 0.5,
                "max_completion_tokens": self.max_tokens}
        if self.reasoning:
            body["reasoning_effort"] = self.reasoning
        async with self.http.stream("POST", "/chat/completions", json=body) as r:
            if r.status_code != 200:
                detail = (await r.aread()).decode(errors="replace")[:300]
                raise RuntimeError(f"Groq {r.status_code}: {detail}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                delta = json.loads(data)["choices"][0].get("delta", {})
                if delta.get("content"):
                    yield delta["content"]


class GroqWhisperASR:
    """Batch ASR on the utterance audio at the speculative end of turn.
    Slower than streaming (whole clip uploaded at the end), used when no
    Deepgram key is configured."""

    def __init__(self) -> None:
        self.model = os.getenv("GROQ_ASR_MODEL", "whisper-large-v3-turbo")
        self.name = f"groq:{self.model}"
        self.http = _client()

    async def start(self) -> None:
        try:
            await self.http.get("/models")
        except httpx.HTTPError:
            pass

    def partial(self) -> str:
        return ""          # batch ASR has no interim results

    def begin(self, preroll) -> None: ...
    def feed(self, pcm) -> None: ...
    def end(self) -> None: ...

    async def finalize(self, utterance: np.ndarray) -> str:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(utterance.tobytes())
        r = await self.http.post("/audio/transcriptions",
                                 files={"file": ("utt.wav", buf.getvalue(), "audio/wav")},
                                 data={"model": self.model, "response_format": "json", "language": "en",
                                       "temperature": "0"})
        r.raise_for_status()
        return r.json().get("text", "").strip()

    async def close(self) -> None:
        await self.http.aclose()
