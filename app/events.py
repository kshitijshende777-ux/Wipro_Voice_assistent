"""Typed events that flow over the session event bus.

Every stage (transport, VAD, vision, inference, TTS, playback) talks only through
these events, so stages are decoupled and can be swapped or profiled in isolation.
All timestamps are server monotonic time in seconds (time.perf_counter()).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


def now() -> float:
    return time.perf_counter()


@dataclass(slots=True)
class Event:
    ts: float = field(default_factory=now, kw_only=True)


# ---- ingestion -------------------------------------------------------------
@dataclass(slots=True)
class AudioFrame(Event):
    pcm: np.ndarray            # int16 mono, 16 kHz
    seq: int
    client_ts: float           # client clock, ms


@dataclass(slots=True)
class VideoFrame(Event):
    jpeg: bytes
    seq: int
    client_ts: float
    width: int = 0
    height: int = 0


# ---- VAD -------------------------------------------------------------------
@dataclass(slots=True)
class SpeechStarted(Event):
    audio_t: float             # position in the audio stream (s) where speech began
    preroll: np.ndarray | None = None   # audio captured before/at onset (int16)


@dataclass(slots=True)
class SpeechPaused(Event):
    """Speculative end of turn: short silence, agent may start thinking."""
    audio_t: float
    audio: np.ndarray          # utterance so far


@dataclass(slots=True)
class SpeechResumed(Event):
    audio_t: float


@dataclass(slots=True)
class SpeechEnded(Event):
    audio_t: float             # position in the audio stream (s) where speech ended
    audio: np.ndarray          # whole utterance incl. pre-roll, int16
    duration_s: float


@dataclass(slots=True)
class VADScore(Event):
    prob: float
    speaking: bool


# ---- transport/control -----------------------------------------------------
@dataclass(slots=True)
class ClientControl(Event):
    kind: str
    payload: dict


@dataclass(slots=True)
class SessionClosed(Event):
    reason: str


# ---- vision ----------------------------------------------------------------
@dataclass(slots=True)
class KeyframeAdded(Event):
    reason: str
    score: float
    kept: int
    seen: int


@dataclass(slots=True)
class VisualContextReady(Event):
    pack: object               # app.vision.selector.ContextPack
    for_turn_end: float        # ts of the SpeechEnded it belongs to


# ---- agent -----------------------------------------------------------------
@dataclass(slots=True)
class AgentState(Event):
    state: str                 # "listening" | "thinking" | "speaking"
    turn: int


@dataclass(slots=True)
class TTSAudio(Event):
    turn: int
    pcm: bytes                 # PCM16 mono at TTS sample rate
    seq: int


@dataclass(slots=True)
class AgentMessage(Event):
    """JSON-able message for the client (transcripts, metrics, cancel...)."""
    payload: dict
