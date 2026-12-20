"""Performance metrics, percentile calculation, and resource usage tracking."""

from __future__ import annotations

import math
import threading
import time
import tracemalloc
from collections import defaultdict
from typing import Any


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]. Returns 0.0 for empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def summarize_samples(values: list[float]) -> dict[str, float]:
    """Return count, mean, min, p50, p95, p99, max."""
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 6),
        "min": round(min(values), 6),
        "p50": round(percentile(values, 50), 6),
        "p95": round(percentile(values, 95), 6),
        "p99": round(percentile(values, 99), 6),
        "max": round(max(values), 6),
    }


_PSUTIL_PROC: Any = None


def _get_psutil_process() -> Any:
    global _PSUTIL_PROC
    if _PSUTIL_PROC is None:
        import psutil  # type: ignore[import-not-found]

        _PSUTIL_PROC = psutil.Process()
        _PSUTIL_PROC.cpu_percent(interval=None)  # Prime baseline delta
    return _PSUTIL_PROC


def sample_process_resources() -> dict[str, float]:
    """Measure CPU % and RSS memory in MB using a persistent psutil.Process handle."""
    try:
        proc = _get_psutil_process()
        mem_mb = proc.memory_info().rss / (1024 * 1024)
        cpu_pct = proc.cpu_percent(interval=None)
        return {"cpu_percent": round(cpu_pct, 2), "rss_mb": round(mem_mb, 2)}
    except Exception:
        current_b, peak_b = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
        return {
            "cpu_percent": -1.0,
            "traced_mem_mb": round(current_b / (1024 * 1024), 3),
            "peak_traced_mem_mb": round(peak_b / (1024 * 1024), 3),
        }


class MetricsCollector:
    """Thread-safe telemetry store for latency distributions, counters, and gauges."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._start_time = time.perf_counter()
        self._counters: dict[str, int] = defaultdict(int)
        self._gauges: dict[str, float] = {}
        self._timings: dict[str, list[float]] = defaultdict(list)

    def inc(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = value

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            self._timings[name].append(value)

    def raw_timings(self, name: str) -> list[float]:
        with self._lock:
            return list(self._timings.get(name, []))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed = max(1e-9, time.perf_counter() - self._start_time)
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            timings = {k: summarize_samples(v) for k, v in self._timings.items()}
        return {
            "elapsed_s": round(elapsed, 3),
            "counters": counters,
            "gauges": gauges,
            "timings": timings,
            "resources": sample_process_resources(),
        }

    def reset(self) -> None:
        with self._lock:
            self._start_time = time.perf_counter()
            self._counters.clear()
            self._gauges.clear()
            self._timings.clear()
