"""Request statistics shown on the monitoring page."""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class StatsSnapshot:
    """Request statistics over a period of time."""

    requests_total: int
    error_rate: float  # failed requests divided by all requests, 0.0 when there were none
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    since: datetime  # start of the covered period, or of the first request if that is later
