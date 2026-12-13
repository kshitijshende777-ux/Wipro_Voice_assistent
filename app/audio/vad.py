"""Streaming voice activity detection.

`SileroVAD` runs the Silero v5 ONNX model on 32 ms windows (CPU, ~0.1 ms each).
`VADSegmenter` turns per-window probabilities into utterance boundaries with
hysteresis + debouncing, and keeps a pre-roll ring buffer so the first syllable
is never clipped. It is pure and synchronous: easy to unit-test and benchmark.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..config import VADConfig

CONTEXT = 64  # Silero v5 expects the previous 64 samples prepended at 16 kHz


class SileroVAD:
    def __init__(self, model_path: Path, sample_rate: int = 16000):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        self.sr = np.array(sample_rate, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        """window: float32 [-1,1], exactly 512 samples."""
        x = np.concatenate([self.context, window.reshape(1, -1)], axis=1)
        out, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.context = x[:, -CONTEXT:]
        return float(out[0, 0])


@dataclass(slots=True)
class Boundary:
    kind: str            # "start" | "pause" | "resume" | "end"
    audio_t: float       # stream position in seconds
    audio: np.ndarray | None = None  # pre-roll on "start", utterance so far on "pause"/"end"


class VADSegmenter:
    """Feeds arbitrary-sized int16 chunks, yields speech boundaries.

    Besides start/end it emits a *speculative* "pause" after `spec_silence_ms`
    of silence (the agent starts thinking then) and "resume" if speech comes
    back before the full `min_silence_ms` hangover confirms the end of turn.
    In barge-in mode (while the agent is talking) onset detection uses a
    shorter debounce and a higher threshold: fast but robust to residual echo.
    """

    def __init__(self, cfg: VADConfig, model: SileroVAD | None = None):
        self.cfg = cfg
        self.model = model or SileroVAD(cfg.model_path, cfg.sample_rate)
        self.win = cfg.window
        self.win_ms = 1000 * self.win / cfg.sample_rate
        self._pending = np.zeros(0, dtype=np.int16)
        self._pre = deque(maxlen=max(1, int(cfg.pre_roll_ms / self.win_ms)))
        self._utt: list[np.ndarray] = []
        self.samples_seen = 0
        self.speaking = False
        self.paused = False
        self.barge_in_mode = False
        self._run_speech = 0      # consecutive speech windows while idle
        self._run_silence = 0     # consecutive silence windows while speaking
        self._start_t = 0.0
        self.last_prob = 0.0

    @property
    def t(self) -> float:
        return self.samples_seen / self.cfg.sample_rate

    def reset(self) -> None:
        self.model.reset()
        self.__init__(self.cfg, self.model)  # type: ignore[misc]

    def push(self, pcm: np.ndarray) -> list[Boundary]:
        self._pending = np.concatenate([self._pending, pcm.astype(np.int16, copy=False)])
        out: list[Boundary] = []
        while len(self._pending) >= self.win:
            w, self._pending = self._pending[: self.win], self._pending[self.win:]
            b = self._step(w)
            if b:
                out.append(b)
        return out

    def _windows(self, ms: float) -> int:
        return max(1, round(ms / self.win_ms))

    def _step(self, w: np.ndarray) -> Boundary | None:
        p = self.model(w.astype(np.float32) / 32768.0)
        self.last_prob = p
        self.samples_seen += len(w)
        cfg = self.cfg
        if self.barge_in_mode:
            need_speech, start_thr = self._windows(cfg.barge_in_min_speech_ms), cfg.barge_in_threshold
        else:
            need_speech, start_thr = self._windows(cfg.min_speech_ms), cfg.start_threshold
        need_silence = self._windows(cfg.min_silence_ms)
        need_spec = min(self._windows(cfg.spec_silence_ms), need_silence)

        if not self.speaking:
            self._pre.append(w)
            self._run_speech = self._run_speech + 1 if p >= start_thr else 0
            if self._run_speech >= need_speech:
                self.speaking, self.paused = True, False
                self._run_silence = 0
                self._utt = list(self._pre)
                self._pre.clear()
                # onset = first window of the debounced run
                self._start_t = self.t - need_speech * self.win_ms / 1000
                return Boundary("start", self._start_t, np.concatenate(self._utt))
            return None

        self._utt.append(w)
        if p < cfg.end_threshold:
            self._run_silence += 1
        else:
            self._run_silence = 0
            if self.paused and p >= cfg.start_threshold:
                self.paused = False
                return Boundary("resume", self.t)
        if self._run_silence == need_spec and not self.paused and need_spec < need_silence:
            self.paused = True
            return Boundary("pause", self.t - need_spec * self.win_ms / 1000, self._trimmed(need_spec))
        if self._run_silence >= need_silence:
            self.speaking = self.paused = False
            self._run_speech = 0
            end_t = self.t - need_silence * self.win_ms / 1000
            audio = self._trimmed(need_silence)
            self._utt = []
            return Boundary("end", end_t, audio)
        return None

    def _trimmed(self, silent_windows: int) -> np.ndarray:
        """Utterance audio minus the trailing silence, keeping ~100 ms of tail."""
        audio = np.concatenate(self._utt)
        keep_tail = int(0.1 * self.cfg.sample_rate)
        return audio[: max(0, len(audio) - silent_windows * self.win + keep_tail)]
