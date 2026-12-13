"""Deepgram live streaming ASR over a persistent WebSocket.

Audio is streamed while the user speaks, so by the end of the turn almost
everything is already transcribed; at the speculative end of turn we send
`Finalize` and only wait for the last few hundred ms of audio.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from urllib.parse import urlencode

import numpy as np
import websockets

log = logging.getLogger(__name__)


class DeepgramASR:
    def __init__(self) -> None:
        self.model = os.getenv("DEEPGRAM_MODEL", "nova-3")
        self.name = f"deepgram:{self.model}"
        q = {"model": self.model, "encoding": "linear16", "sample_rate": 16000, "channels": 1,
             "interim_results": "true", "punctuate": "true", "smart_format": "true",
             "endpointing": "false", "language": os.getenv("DEEPGRAM_LANGUAGE", "en")}
        self.url = "wss://api.deepgram.com/v1/listen?" + urlencode(q)
        self.ws = None
        self.out: asyncio.Queue[bytes | str] = asyncio.Queue()
        self.finals: list[str] = []
        self.interim = ""
        self._final_evt = asyncio.Event()
        self._sent_since_final = False
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        await self._connect()

    async def _connect(self) -> None:
        self.ws = await websockets.connect(
            self.url, additional_headers={"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"},
            max_size=None, ping_interval=10)
        for t in self._tasks:
            t.cancel()
        self._tasks = [asyncio.create_task(self._sender()), asyncio.create_task(self._receiver()),
                       asyncio.create_task(self._keepalive())]

    async def _sender(self) -> None:
        while True:
            m = await self.out.get()
            try:
                await self.ws.send(m)
            except websockets.ConnectionClosed:
                log.warning("deepgram closed, reconnecting")
                await self._connect()
                return

    async def _receiver(self) -> None:
        async for raw in self.ws:
            msg = json.loads(raw)
            if msg.get("type") != "Results":
                continue
            text = msg["channel"]["alternatives"][0].get("transcript", "")
            if msg.get("is_final"):
                if text:
                    self.finals.append(text)
                self.interim = ""
                if msg.get("from_finalize"):
                    self._final_evt.set()
            else:
                self.interim = text

    async def _keepalive(self) -> None:
        while True:
            await asyncio.sleep(4)
            self.out.put_nowait(json.dumps({"type": "KeepAlive"}))

    def begin(self, preroll: np.ndarray | None) -> None:
        self.finals, self.interim = [], ""
        if preroll is not None and len(preroll):
            self.feed(preroll)

    def feed(self, pcm: np.ndarray) -> None:
        self.out.put_nowait(pcm.astype(np.int16).tobytes())
        self._sent_since_final = True

    def partial(self) -> str:
        return " ".join(self.finals + ([self.interim] if self.interim else [])).strip()

    async def finalize(self, utterance: np.ndarray) -> str:
        if self._sent_since_final:
            self._final_evt.clear()
            self._sent_since_final = False
            self.out.put_nowait(json.dumps({"type": "Finalize"}))
            try:
                await asyncio.wait_for(self._final_evt.wait(), timeout=float(os.getenv("ASR_FINALIZE_TIMEOUT_S", 0.6)))
            except asyncio.TimeoutError:
                log.info("finalize timeout; using interim text")
        return " ".join(self.finals + ([self.interim] if self.interim else [])).strip()

    def end(self) -> None:
        """Nothing to do: a finalize may still be reading this utterance's text;
        begin() resets for the next one."""

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        if self.ws:
            try:
                await self.ws.send(json.dumps({"type": "CloseStream"}))
                await self.ws.close()
            except Exception:
                pass
