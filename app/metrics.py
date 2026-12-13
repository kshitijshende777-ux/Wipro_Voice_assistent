"""Lightweight latency profiling: named histograms with percentile summaries."""
from __future__ import annotations

import statistics
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Iterator

from .events import now


class Metrics:
    def __init__(self, maxlen: int = 2000) -> None:
        self._h: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=maxlen))
        self.counters: dict[str, int] = defaultdict(int)

    def observe(self, name: str, ms: float) -> None:
        self._h[name].append(ms)

    def inc(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        t0 = now()
        try:
            yield
        finally:
            self.observe(name, (now() - t0) * 1000)

    @staticmethod
    def _pct(xs: list[float], p: float) -> float:
        xs = sorted(xs)
        k = (len(xs) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

    def summary(self) -> dict:
        out: dict = {"counters": dict(self.counters), "latency_ms": {}}
        for name, d in self._h.items():
            xs = list(d)
            if not xs:
                continue
            out["latency_ms"][name] = {
                "n": len(xs),
                "mean": round(statistics.fmean(xs), 2),
                "p50": round(self._pct(xs, 0.50), 2),
                "p90": round(self._pct(xs, 0.90), 2),
                "p99": round(self._pct(xs, 0.99), 2),
                "max": round(max(xs), 2),
            }
        return out


GLOBAL = Metrics()
