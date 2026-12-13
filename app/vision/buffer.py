"""Dynamic visual buffer: decides, frame by frame, what is worth remembering.

State machine per frame (all on ~1 ms features, no model calls):

  STILL ──(change > thr)──▶ MOVING ──(change < thr for `settle_frames`)──▶ STILL
    │                          │                                   │
    │ heartbeat every          │ keep 1 frame every                └─ keep the *settled*
    │ `heartbeat_s`            │ `motion_keep_s` (sharpest)           frame ("after" state)
    ▼                          ▼
  keyframe                  keyframe

Plus:
  * an adaptive threshold: `thr = max(min_thr, k * noise_floor)`, where the
    noise floor is an EMA of the change score on still frames, so sensor noise
    and compression artefacts of *this* camera never trigger keyframes;
  * quality gating: when several candidates compete (motion), the sharpest
    one wins; black/blown-out frames are never kept;
  * the newest frame is always held (not as a keyframe) so the model can see
    "now" without the buffer storing every frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .features import FrameFeatures, change, changed_bbox, extract, hamming


@dataclass(frozen=True)
class BufferConfig:
    min_thr: float = 0.035          # absolute floor for the change score
    noise_k: float = 4.0            # threshold = noise_k * noise floor
    settle_frames: int = 2          # still frames needed to call motion "settled"
    motion_keep_s: float = 1.5      # during long motion, keep at most one frame per this
    heartbeat_s: float = 10.0       # keep a frame at least this often even if nothing moves
    max_keyframes: int = 24
    max_age_s: float = 120.0
    dark: float = 0.06              # mean luma below this = unusable
    bright: float = 0.97


@dataclass(slots=True)
class Keyframe:
    t: float
    jpeg: bytes
    feats: FrameFeatures
    reason: str                     # "first" | "settled" | "motion" | "heartbeat" | "cut"
    score: float                    # change score that caused it
    bbox: tuple[int, int, int, int] | None = None   # region that changed (full-res px)


@dataclass(slots=True)
class Decision:
    kept: bool
    reason: str
    score: float
    state: str


@dataclass
class VisualBuffer:
    cfg: BufferConfig = field(default_factory=BufferConfig)

    def __post_init__(self) -> None:
        self.keyframes: deque[Keyframe] = deque(maxlen=self.cfg.max_keyframes)
        self.latest: tuple[float, bytes, FrameFeatures] | None = None
        self.state = "STILL"
        self.noise = 0.01
        self._prev: FrameFeatures | None = None
        self._still_run = 0
        self._motion_best: tuple[float, bytes, FrameFeatures, float, np.ndarray] | None = None
        self._motion_peak: tuple[float, bytes, FrameFeatures, float, np.ndarray] | None = None
        self._motion_started = 0.0
        self._last_motion_keep = 0.0
        self.seen = 0
        self.kept = 0

    @property
    def threshold(self) -> float:
        return max(self.cfg.min_thr, self.cfg.noise_k * self.noise)

    # ------------------------------------------------------------------
    def push(self, t: float, jpeg: bytes, feats: FrameFeatures | None = None) -> Decision:
        f = feats or extract(jpeg)
        self.seen += 1
        usable = self.cfg.dark < f.brightness < self.cfg.bright
        if usable:
            self.latest = (t, jpeg, f)
        if not usable:
            return Decision(False, "unusable", 0.0, self.state)

        if not self.keyframes:
            self._prev = f
            return self._keep(t, jpeg, f, "first", 0.0, None)

        ref = self._ref().feats
        d_prev, _ = change(self._prev, f) if self._prev else (0.0, None)
        d_ref, cells = change(ref, f)
        # a hard cut (camera turned, scene swap): structure hash flips a lot
        cut = hamming(ref.dhash, f.dhash) > 24 and d_ref > 2 * self.threshold
        self._prev = f
        thr = self.threshold
        moving_now = d_prev > thr

        if self.state == "STILL":
            if not moving_now:
                self.noise = 0.95 * self.noise + 0.05 * d_prev   # learn this camera's noise
            if moving_now or d_ref > thr:
                self.state, self._still_run = "MOVING", 0
                self._motion_started = self._last_motion_keep = t
                self._motion_best = self._motion_peak = (t, jpeg, f, d_ref, cells)
                if cut:
                    return self._keep(t, jpeg, f, "cut", d_ref, changed_bbox(cells, thr, (f.width, f.height)))
                return Decision(False, "motion_start", d_ref, self.state)
            if t - self._ref().t >= self.cfg.heartbeat_s:
                return self._keep(t, jpeg, f, "heartbeat", d_ref, None)
            return Decision(False, "static", d_ref, self.state)

        # MOVING
        # quality gating: among frames that actually carry the change, prefer the
        # sharpest (motion blur hurts the VLM); never trade content for sharpness.
        if d_ref > thr and (self._motion_best is None or self._motion_best[3] <= thr
                            or f.sharpness > self._motion_best[2].sharpness):
            self._motion_best = (t, jpeg, f, d_ref, cells)
        if self._motion_peak is None or d_ref > self._motion_peak[3]:
            self._motion_peak = (t, jpeg, f, d_ref, cells)
        if moving_now:
            self._still_run = 0
            if t - self._last_motion_keep >= self.cfg.motion_keep_s and self._motion_best:
                bt, bj, bf, bd, bc = self._motion_best
                self._last_motion_keep, self._motion_best, self._motion_peak = t, None, None
                if bd > thr:
                    return self._keep(bt, bj, bf, "motion", bd, changed_bbox(bc, thr, (bf.width, bf.height)))
            return Decision(False, "moving", d_ref, self.state)

        self._still_run += 1
        if self._still_run >= self.cfg.settle_frames:
            peak, self._motion_best, self._motion_peak = self._motion_peak, None, None
            self.state = "STILL"
            # Transient: something appeared during the episode and was gone by the
            # time the scene settled (an object flashed at the camera). Keep the
            # frame where it was most visible.
            if peak and peak[3] > thr and change(peak[2], f)[0] > thr:
                pt, pj, pf, pd, pc = peak
                self._keep(pt, pj, pf, "transient", pd, changed_bbox(pc, thr, (pf.width, pf.height)))
            if d_ref > thr:   # the scene really ended up different from the last keyframe
                return self._keep(t, jpeg, f, "settled", d_ref, changed_bbox(cells, thr, (f.width, f.height)))
            if self.keyframes[-1].reason == "transient":
                return Decision(True, "transient", peak[3], self.state)
            return Decision(False, "settled_same", d_ref, self.state)
        return Decision(False, "settling", d_ref, self.state)

    def _ref(self) -> Keyframe:
        """Reference for change detection: the last keyframe describing a
        persistent scene state (transients don't count)."""
        for k in reversed(self.keyframes):
            if k.reason != "transient":
                return k
        return self.keyframes[-1]

    def _keep(self, t, jpeg, f, reason, score, bbox) -> Decision:
        self.keyframes.append(Keyframe(t, jpeg, f, reason, score, bbox))
        self.kept += 1
        while self.keyframes and t - self.keyframes[0].t > self.cfg.max_age_s:
            self.keyframes.popleft()
        return Decision(True, reason, score, self.state)

    def since(self, t0: float) -> list[Keyframe]:
        return [k for k in self.keyframes if k.t >= t0]
