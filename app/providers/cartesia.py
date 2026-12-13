"""Cartesia streaming TTS over one persistent WebSocket per client session.

Each assistant turn is a Cartesia *context*: text is pushed in chunks as the
LLM produces it (`continue: true`), audio chunks stream back as raw PCM16, and
a barge-in sends `{"context_id", "cancel": true}` so generation stops at the
source too.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from typing import AsyncIterator

import websockets

log = logging.getLogger(__name__)
VERSION = os.getenv("CARTESIA_VERSION", "2026-03-01")


class _Ctx:
    def __init__(self, tts: "CartesiaTTS", cid: str):
        self.tts, self.cid = tts, cid
        self.q: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.cancelled = False

    def _msg(self, text: str, cont: bool) -> str:
        return json.dumps({
            "model_id": self.tts.model, "transcript": text, "context_id": self.cid, "continue": cont,
            "voice": {"mode": "id", "id": self.tts.voice},
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": self.tts.sample_rate},
            "max_buffer_delay_ms": self.tts.buffer_ms, "language": "en",
        })

    async def push(self, text: str) -> None:
        await self.tts.send(self._msg(text, True))

    async def finish(self) -> None:
        await self.tts.send(self._msg("", False))

    async def cancel(self) -> None:
        if not self.cancelled:
            self.cancelled = True
            self.q.put_nowait(None)
            try:
                await self.tts.send(json.dumps({"context_id": self.cid, "cancel": True}))
            except Exception:
                pass
            self.tts.ctx.pop(self.cid, None)

    async def audio(self) -> AsyncIterator[bytes]:
        while True:
            b = await self.q.get()
            if b is None:
                return
            yield b


class CartesiaTTS:
    sample_rate = 24000

    def __init__(self) -> None:
        self.model = os.getenv("CARTESIA_MODEL", "sonic-3.5")
        self.voice = os.getenv("CARTESIA_VOICE_ID", "228fca29-3a0a-435c-8728-5cb483251068")
        self.buffer_ms = int(os.getenv("CARTESIA_MAX_BUFFER_DELAY_MS", 0))   # we chunk text ourselves
        self.name = f"cartesia:{self.model}"
        self.url = f"wss://api.cartesia.ai/tts/websocket?cartesia_version={VERSION}"
        self.ws = None
        self.ctx: dict[str, _Ctx] = {}
        self._rx: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    async def _connect(self) -> None:
        self.ws = await websockets.connect(
            self.url, additional_headers={"X-API-Key": os.environ["CARTESIA_API_KEY"], "Cartesia-Version": VERSION},
            max_size=None, ping_interval=10)
        self._rx = asyncio.create_task(self._receiver())

    async def send(self, msg: str) -> None:
        async with self._lock:
            if self.ws is None or self.ws.state.name != "OPEN":
                await self._connect()
            await self.ws.send(msg)

    async def _receiver(self) -> None:
        try:
            async for raw in self.ws:
                m = json.loads(raw)
                c = self.ctx.get(m.get("context_id", ""))
                if c is None or c.cancelled:
                    continue
                t = m.get("type")
                if t == "chunk" and m.get("data"):
                    c.q.put_nowait(base64.b64decode(m["data"]))
                if t == "error":
                    log.error("cartesia error: %s %s", m.get("title"), m.get("message"))
                if t in ("done", "error") or m.get("done"):
                    c.q.put_nowait(None)
                    self.ctx.pop(c.cid, None)
        except websockets.ConnectionClosed:
            for c in list(self.ctx.values()):
                c.q.put_nowait(None)
            self.ctx.clear()

    async def warmup(self) -> None:
        async with self._lock:
            if self.ws is None:
                await self._connect()

    async def open(self, turn_id: str) -> _Ctx:
        c = _Ctx(self, turn_id)
        self.ctx[turn_id] = c
        return c

    async def close(self) -> None:
        if self._rx:
            self._rx.cancel()
        if self.ws:
            await self.ws.close()
