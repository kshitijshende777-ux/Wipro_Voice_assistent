"""VisionStage: continuous keyframe selection + turn-time context packing."""
from __future__ import annotations

import asyncio

from ..bus import EventBus
from ..events import KeyframeAdded, SpeechEnded, SpeechStarted, VideoFrame, VisualContextReady, now
from ..metrics import Metrics
from ..stages import Stage
from .buffer import BufferConfig, VisualBuffer
from .features import extract
from .selector import VLMBudget, build_context


class VisionStage(Stage):
    name = "vision"

    def __init__(self, bus: EventBus, metrics: Metrics,
                 cfg: BufferConfig = BufferConfig(), budget: VLMBudget = VLMBudget(),
                 auto_turns: bool = True):
        """auto_turns: build a context on every SpeechEnded by itself (Phase 2
        standalone mode). With the agent running, the agent builds it at the
        speculative end of turn instead."""
        super().__init__(bus, metrics)
        self.auto_turns = auto_turns
        self.buf = VisualBuffer(cfg)
        self.budget = budget
        # Video is lossy by design: if analysis ever falls behind, stale frames
        # are dropped rather than queued (we only care about the newest view).
        self.frames = bus.subscribe(VideoFrame, maxsize=2, policy="drop_oldest")
        self.turns = bus.subscribe(SpeechStarted, SpeechEnded, maxsize=32)
        self.last_turn_end = 0.0
        self.frames_since_turn = 0

    async def run(self) -> None:
        await asyncio.gather(self._frames(), self._turns() if self.auto_turns else asyncio.sleep(0))

    async def _frames(self) -> None:
        async for ev in self.frames:
            assert isinstance(ev, VideoFrame)
            t0 = now()
            try:
                feats = await asyncio.to_thread(extract, ev.jpeg)   # keep the audio loop free
            except Exception:
                self.metrics.inc("video_decode_errors")
                continue
            dec = self.buf.push(ev.ts, ev.jpeg, feats)
            self.frames_since_turn += 1
            self.metrics.observe("vision_frame_ms", (now() - t0) * 1000)
            self.metrics.inc("video_frames_analysed")
            if dec.kept:
                self.metrics.inc("keyframes")
                self.bus.publish(KeyframeAdded(reason=dec.reason, score=dec.score,
                                               kept=self.buf.kept, seen=self.buf.seen))

    async def _turns(self) -> None:
        async for ev in self.turns:
            if isinstance(ev, SpeechEnded):
                await self.publish_context(ev.ts)

    def record(self, pack, turn_end: float) -> None:
        self.metrics.observe("context_build_ms", pack.build_ms)
        self.metrics.observe("context_images", len(pack.images))
        self.metrics.observe("context_tokens", pack.est_tokens)
        self.metrics.observe("naive_tokens", pack.frames_in_window * self.budget.tokens_per_image)
        self.bus.publish(VisualContextReady(pack=pack, for_turn_end=turn_end))

    async def publish_context(self, turn_end: float) -> None:
        pack = await asyncio.to_thread(build_context, self.buf, self.last_turn_end, turn_end,
                                       self.budget, self.frames_since_turn)
        self.metrics.observe("context_build_ms", pack.build_ms)
        self.metrics.observe("context_images", len(pack.images))
        self.metrics.observe("context_tokens", pack.est_tokens)
        self.metrics.observe("naive_tokens", pack.frames_in_window * self.budget.tokens_per_image)
        self.last_turn_end, self.frames_since_turn = turn_end, 0
        self.bus.publish(VisualContextReady(pack=pack, for_turn_end=turn_end))
