"""Monotonic nanosecond timing and percentile latency profiler."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

import numpy as np


def now_ns() -> int:
    """Return high-resolution monotonic clock in nanoseconds."""
    return time.perf_counter_ns()


@dataclass(slots=True)
class LatencyStats:
    count: int
    mean_us: float
    p50_us: float
    p99_us: float
    p999_us: float
    max_us: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "mean_us": round(self.mean_us, 3),
            "p50_us": round(self.p50_us, 3),
            "p99_us": round(self.p99_us, 3),
            "p999_us": round(self.p999_us, 3),
            "max_us": round(self.max_us, 3),
        }


class LatencyTracker:
    """Collects per-stage latencies in microseconds and computes p50/p99/p99.9."""

    def __init__(self) -> None:
        self._samples: Dict[str, List[float]] = defaultdict(list)

    def record(self, stage: str, latency_us: float) -> None:
        self._samples[stage].append(latency_us)

    def record_many(self, stage_map: dict[str, float]) -> None:
        for stage, val in stage_map.items():
            self._samples[stage].append(val)

    def stats(self, stage: str) -> LatencyStats:
        arr = np.asarray(self._samples.get(stage, []), dtype=np.float64)
        if arr.size == 0:
            return LatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        p50, p99, p999 = np.percentile(arr, [50.0, 99.0, 99.9])
        return LatencyStats(
            count=int(arr.size),
            mean_us=float(np.mean(arr)),
            p50_us=float(p50),
            p99_us=float(p99),
            p999_us=float(p999),
            max_us=float(np.max(arr)),
        )

    def summary(self) -> dict[str, dict[str, float | int]]:
        return {stage: self.stats(stage).to_dict() for stage in sorted(self._samples)}
