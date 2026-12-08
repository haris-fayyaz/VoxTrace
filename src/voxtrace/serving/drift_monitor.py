"""Runs the drift check on the requests of the last day and keeps the answer for a minute.

The maths lives in ``voxtrace.monitoring.drift``. This class only reads the logged
requests and hands them over, so the API route and the metrics page stay thin.
"""

import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from voxtrace.config import DriftParams
from voxtrace.monitoring.drift import (
    DriftReference,
    DriftReferenceError,
    DriftResult,
    compute_drift,
    load_reference,
)
from voxtrace.serving.request_log import RequestLog

logger = logging.getLogger(__name__)

DRIFT_REFERENCE_FILE = "drift_reference.json"
CACHE_SECONDS = 60.0  # /metrics is scraped often, the check reads up to a day of rows


def load_reference_or_none(path: Path) -> DriftReference | None:
    """Load the reference. Without it the service still runs and reports ``not_available``."""
    try:
        return load_reference(path)
    except DriftReferenceError as error:
        logger.warning("Drift monitoring is off: %s", error)
        return None


class DriftMonitor:
    """Compares the live requests of the last ``window_hours`` with the reference."""

    def __init__(
        self, reference: DriftReference | None, request_log: RequestLog, limits: DriftParams
    ) -> None:
        self.reference = reference
        self._request_log = request_log
        self._limits = limits
        self._lock = threading.Lock()
        self._cached: DriftResult | None = None
        self._cached_at = 0.0

    def check(self, now: datetime) -> DriftResult | None:
        """Return the drift result, or ``None`` when there is no reference."""
        if self.reference is None:
            return None
        with self._lock:
            if self._cached is not None and time.monotonic() - self._cached_at < CACHE_SECONDS:
                return self._cached
            features, scores = self._request_log.drift_window(
                timedelta(hours=self._limits.window_hours), now
            )
            self._cached = compute_drift(self.reference, features, scores, self._limits)
            self._cached_at = time.monotonic()
            return self._cached
