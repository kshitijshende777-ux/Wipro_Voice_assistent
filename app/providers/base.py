"""Provider interfaces. Real (network) and simulated backends implement the
same three protocols, so the orchestrator never knows which one it talks to."""
from __future__ import annotations

from typing import AsyncIterator, Protocol

import numpy as np


class ASRSession(Protocol):
    """One per client connection; utterances are delimited by begin()/finalize()."""
    name: str

    async def start(self) -> None: ...
    def begin(self, preroll: np.ndarray | None) -> None: ...
    def feed(self, pcm: np.ndarray) -> None: ...
    def partial(self) -> str:
        """Best transcript so far without waiting (streaming ASR interim); '' if unsupported."""
    async def finalize(self, utterance: np.ndarray) -> str:
        """Return the full transcript of the current utterance so far."""
    def end(self) -> None: ...
    async def close(self) -> None: ...


class LLM(Protocol):
    name: str

    def stream(self, messages: list[dict]) -> AsyncIterator[str]: ...


class TTSStream(Protocol):
    async def push(self, text: str) -> None: ...
    async def finish(self) -> None: ...
    def audio(self) -> AsyncIterator[bytes]: ...
    async def cancel(self) -> None: ...


class TTS(Protocol):
    name: str
    sample_rate: int

    async def open(self, turn_id: str) -> TTSStream: ...
    async def close(self) -> None: ...
