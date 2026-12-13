"""Pipeline stages. Each stage is an independent asyncio task that consumes
events from the bus and publishes new ones; none of them knows about the
transport or about each other."""
from __future__ import annotations

import asyncio
import logging

import numpy as np

from .audio.vad import VADSegmenter
from .bus import EventBus
from .config import Settings
from .events import (AgentState, AudioFrame, SpeechEnded, SpeechPaused, SpeechResumed,
                     SpeechStarted, VADScore, now)
from .metrics import Metrics

log = logging.getLogger(__name__)


class Stage:
    name = "stage"

    def __init__(self, bus: EventBus, metrics: Metrics):
        self.bus, self.metrics = bus, metrics

    async def run(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class VADStage(Stage):
    name = "vad"

    def __init__(self, bus: EventBus, metrics: Metrics, settings: Settings,
                 segmenter: VADSegmenter | None = None, score_every: int = 3):
        super().__init__(bus, metrics)
        self.seg = segmenter or VADSegmenter(settings.vad)
        self.sub = bus.subscribe(AudioFrame, maxsize=settings.transport.audio_queue_max, policy="block")
        self.agent = bus.subscribe(AgentState, maxsize=64, policy="drop_oldest")
        self.score_every = score_every
        self._n = 0

    async def run(self) -> None:
        async for ev in self.sub:
            assert isinstance(ev, AudioFrame)
            while not self.agent.queue.empty():   # agent talking -> fast, echo-robust barge-in detection
                self.seg.barge_in_mode = self.agent.queue.get_nowait().state == "speaking"
            t0 = now()
            boundaries = self.seg.push(ev.pcm)
            self.metrics.observe("vad_process_ms", (now() - t0) * 1000)
            self.metrics.observe("audio_ingest_queue_ms", (t0 - ev.ts) * 1000)
            for b in boundaries:
                if b.kind == "start":
                    self.metrics.inc("utterances_started")
                    self.bus.publish(SpeechStarted(audio_t=b.audio_t, preroll=b.audio))
                elif b.kind == "pause":
                    self.bus.publish(SpeechPaused(audio_t=b.audio_t, audio=b.audio))
                elif b.kind == "resume":
                    self.metrics.inc("speech_resumed_after_pause")
                    self.bus.publish(SpeechResumed(audio_t=b.audio_t))
                else:
                    audio = b.audio if b.audio is not None else np.zeros(0, np.int16)
                    self.metrics.inc("utterances_ended")
                    self.bus.publish(SpeechEnded(audio_t=b.audio_t, audio=audio,
                                                 duration_s=len(audio) / self.seg.cfg.sample_rate))
            self._n += 1
            if self._n % self.score_every == 0:
                self.bus.publish(VADScore(prob=self.seg.last_prob, speaking=self.seg.speaking))
