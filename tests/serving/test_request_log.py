from datetime import UTC, datetime, timedelta

import pytest

from voxtrace.serving.database import Database
from voxtrace.serving.request_log import RequestLog

NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
DAY = timedelta(hours=24)


def success(log: RequestLog, at: datetime, latency_ms: float) -> None:
    log.record_success(
        now=at,
        latency_ms=latency_ms,
        model_version="1",
        prediction="spoof",
        mean_spoof_score=0.9,
        duration_seconds=4.0,
        window_scores=[0.9],
    )


def test_empty_log_has_no_latency(database: Database) -> None:
    snapshot = RequestLog(database).snapshot(DAY, NOW)
    assert snapshot.requests_total == 0
    assert snapshot.error_rate == 0.0
    assert snapshot.latency_ms_p50 is None
    assert snapshot.since == NOW


def test_counts_error_rate_and_percentiles(database: Database) -> None:
    log = RequestLog(database)
    for latency in (100.0, 200.0, 300.0):
        success(log, NOW - timedelta(hours=1), latency)
    log.record_failure(now=NOW - timedelta(hours=1), status_code=400)

    snapshot = log.snapshot(DAY, NOW)
    assert snapshot.requests_total == 4
    assert snapshot.error_rate == pytest.approx(0.25)
    assert snapshot.latency_ms_p50 == pytest.approx(200.0)
    assert snapshot.latency_ms_p95 == pytest.approx(290.0)
    assert snapshot.since == NOW - timedelta(hours=1)


def test_requests_outside_the_window_are_ignored(database: Database) -> None:
    log = RequestLog(database)
    success(log, NOW - timedelta(days=3), 5000.0)
    success(log, NOW - timedelta(hours=1), 100.0)
    snapshot = log.snapshot(DAY, NOW)
    assert snapshot.requests_total == 1
    assert snapshot.latency_ms_p50 == pytest.approx(100.0)


def test_old_rows_are_purged(database: Database) -> None:
    log = RequestLog(database)
    success(log, NOW - timedelta(days=100), 1.0)
    success(log, NOW, 1.0)
    assert log.purge_older_than(NOW - timedelta(days=90)) == 1
    assert log.snapshot(timedelta(days=365), NOW).requests_total == 1
