"""In-memory request statistics, shown on the monitoring page.

The numbers cover the time since the server started. They are not persisted.
"""

import threading
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

MAX_LATENCY_SAMPLES = 1000  # only the most recent requests count towards the percentiles


@dataclass(frozen=True)
class StatsSnapshot:
    """Request statistics at one moment."""

    requests_total: int
    error_rate: float  # failed requests divided by all requests, 0.0 when there were none
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    since: datetime


class RequestStats:
    """Thread-safe counters for prediction requests."""

    def __init__(self, max_samples: int = MAX_LATENCY_SAMPLES) -> None:
        self._lock = threading.Lock()
        self._latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._requests_total = 0
        self._failures = 0
        self._since = datetime.now(UTC)

    def record_success(self, latency_ms: float) -> None:
        """Count a request that returned a prediction."""
        with self._lock:
            self._requests_total += 1
            self._latencies_ms.append(latency_ms)

    def record_failure(self) -> None:
        """Count a request that was rejected or failed, including invalid uploads."""
        with self._lock:
            self._requests_total += 1
            self._failures += 1

    def snapshot(self) -> StatsSnapshot:
        """Return the current counters and latency percentiles."""
        with self._lock:
            latencies = np.array(self._latencies_ms, dtype=float)
            total, failures = self._requests_total, self._failures
        has_latency = latencies.size > 0
        return StatsSnapshot(
            requests_total=total,
            error_rate=failures / total if total else 0.0,
            latency_ms_p50=round(float(np.percentile(latencies, 50)), 1) if has_latency else None,
            latency_ms_p95=round(float(np.percentile(latencies, 95)), 1) if has_latency else None,
            since=self._since,
        )
