"""Persistent log of prediction requests. It feeds the statistics, the drift check and metrics."""

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, cast

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.engine import CursorResult

from voxtrace.serving.database import Database, DriftSample, RequestRecord
from voxtrace.serving.stats import StatsSnapshot

MAX_LATENCY_SAMPLES = 10_000  # the percentiles use at most this many of the newest requests
ERROR_STATUS_FROM = 400


class RequestLog:
    """Writes one row per prediction request and summarises recent rows."""

    def __init__(self, database: Database) -> None:
        self._database = database

    def record_success(
        self,
        *,
        now: datetime,
        latency_ms: float,
        model_version: str,
        prediction: str,
        mean_spoof_score: float,
        duration_seconds: float,
        window_scores: list[float],
        feature_summary: Sequence[float] | None = None,
    ) -> None:
        """Log a request that returned a prediction, and its drift summary when there is one."""
        with self._database.session() as session:
            if feature_summary is not None:
                session.add(
                    DriftSample(
                        created_at=now,
                        mean_spoof_score=mean_spoof_score,
                        features=[float(value) for value in feature_summary],
                    )
                )
            session.add(
                RequestRecord(
                    created_at=now,
                    status_code=200,
                    latency_ms=latency_ms,
                    model_version=model_version,
                    prediction=prediction,
                    mean_spoof_score=mean_spoof_score,
                    duration_seconds=duration_seconds,
                    window_scores=window_scores,
                )
            )

    def record_failure(self, *, now: datetime, status_code: int) -> None:
        """Log a request that was rejected or failed, including invalid uploads."""
        with self._database.session() as session:
            session.add(
                RequestRecord(
                    created_at=now,
                    status_code=status_code,
                    latency_ms=None,
                    model_version=None,
                    prediction=None,
                    mean_spoof_score=None,
                    duration_seconds=None,
                    window_scores=None,
                )
            )

    def snapshot(self, window: timedelta, now: datetime) -> StatsSnapshot:
        """Summarise the requests of the last ``window``."""
        start = now - window
        in_window = RequestRecord.created_at >= start
        failed = RequestRecord.status_code >= ERROR_STATUS_FROM
        with self._database.session() as session:
            total = session.scalar(select(func.count()).where(in_window)) or 0
            failures = session.scalar(select(func.count()).where(in_window, failed)) or 0
            earliest = session.scalar(select(func.min(RequestRecord.created_at)).where(in_window))
            latencies = np.array(
                session.scalars(
                    select(RequestRecord.latency_ms)
                    .where(in_window, ~failed, RequestRecord.latency_ms.is_not(None))
                    .order_by(RequestRecord.id.desc())
                    .limit(MAX_LATENCY_SAMPLES)
                ).all(),
                dtype=float,
            )
        has_latency = latencies.size > 0
        return StatsSnapshot(
            requests_total=total,
            error_rate=failures / total if total else 0.0,
            latency_ms_p50=round(float(np.percentile(latencies, 50)), 1) if has_latency else None,
            latency_ms_p95=round(float(np.percentile(latencies, 95)), 1) if has_latency else None,
            since=earliest if earliest is not None else now,
        )

    def drift_window(self, window: timedelta, now: datetime) -> tuple[np.ndarray, np.ndarray]:
        """Feature rows (n, n_features) and mean scores (n,) of the last ``window`` of requests."""
        with self._database.session() as session:
            rows = session.execute(
                select(DriftSample.features, DriftSample.mean_spoof_score).where(
                    DriftSample.created_at >= now - window
                )
            ).all()
        features = np.array([row[0] for row in rows], dtype=float)
        scores = np.array([row[1] for row in rows], dtype=float)
        return features, scores

    def purge_older_than(self, cutoff: datetime) -> int:
        """Delete log and drift rows older than ``cutoff``. Returns how many log rows went."""
        with self._database.session() as session:
            session.execute(delete(DriftSample).where(DriftSample.created_at < cutoff))
            result = cast(
                "CursorResult[Any]",
                session.execute(delete(RequestRecord).where(RequestRecord.created_at < cutoff)),
            )
            return int(result.rowcount or 0)
