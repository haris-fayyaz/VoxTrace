"""Drift monitoring through the API: samples are logged, /api/drift and /metrics report them."""

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.serving.conftest import FakePredictor, make_analysis, wav_bytes
from voxtrace.config import load_params
from voxtrace.constants import FeatureSet, ModelFamily
from voxtrace.inference import ChampionModel
from voxtrace.monitoring.drift import FEATURE_NAMES, build_reference
from voxtrace.serving.api import create_app
from voxtrace.serving.audio_store import LocalAudioStore
from voxtrace.serving.database import Database
from voxtrace.serving.predictor import AnalysisResult
from voxtrace.serving.request_log import RequestLog
from voxtrace.serving.settings import ServingSettings

N_FEATURES = len(FEATURE_NAMES)
REFERENCE_SIZE = 2000
LIVE_SIZE = 300  # above min_samples, and large enough to keep PSI false alarms rare


def reference_rows() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    return rng.normal(0.0, 1.0, (REFERENCE_SIZE, N_FEATURES)), rng.normal(0.0, 1.0, REFERENCE_SIZE)


class SummaryPredictor(FakePredictor):
    """Fake predictor whose result carries a drift summary, like the real one."""

    def analyze(self, waveform: np.ndarray) -> AnalysisResult:  # type: ignore[type-arg]
        return replace(make_analysis(), feature_summary=(0.0,) * N_FEATURES)


def champion(feature_set: FeatureSet = FeatureSet.LOG_MEL) -> ChampionModel:
    return ChampionModel(
        run_id="run-1",
        model_version="1",
        model_family=ModelFamily.CNN,
        feature_set=feature_set,
        decision_threshold=0.5,
        model=None,
    )


@pytest.fixture
def drift_database(tmp_path: Path) -> Iterator[Database]:
    """A file database. The shared in-memory one has a single connection, which the startup
    purge task and a test writing rows from its own thread would use at the same time."""
    db = Database(f"sqlite:///{tmp_path / 'drift.db'}")
    yield db
    db.dispose()


@pytest.fixture
def drift_client(
    drift_database: Database, audio_store: LocalAudioStore, settings: ServingSettings
) -> Iterator[TestClient]:
    features, scores = reference_rows()
    reference = build_reference(features, scores, model_run_id="run-1", seed=0)
    predictor = SummaryPredictor(champion(), load_params(), settings)
    app = create_app(
        predictor,
        settings,
        database=drift_database,
        audio_store=audio_store,
        drift_reference=reference,
    )
    with TestClient(app) as test_client:
        yield test_client


def log_live(
    drift_database: Database, features: np.ndarray, scores: np.ndarray, at: datetime | None = None
) -> None:
    """Write live requests straight into the log, as /api/predict would."""
    log = RequestLog(drift_database)
    moment = at or datetime.now(UTC)
    for row, score in zip(features, scores, strict=True):
        log.record_success(
            now=moment,
            latency_ms=100.0,
            model_version="1",
            prediction="spoof",
            mean_spoof_score=float(score),
            duration_seconds=4.0,
            window_scores=[float(score)],
            feature_summary=row.tolist(),
        )


def live_like_reference(seed: int, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.normal(shift, 1.0, (LIVE_SIZE, N_FEATURES)), rng.normal(shift, 1.0, LIVE_SIZE)


def test_without_a_reference_drift_is_not_available(client: TestClient) -> None:
    body = client.get("/api/drift").json()
    assert body["status"] == "not_available"


def test_predict_logs_a_drift_sample(drift_client: TestClient) -> None:
    reply = drift_client.post("/api/predict", files={"file": ("a.wav", wav_bytes(), "audio/wav")})
    assert reply.status_code == 200
    body = drift_client.get("/api/drift").json()
    assert body["status"] == "insufficient_data"
    assert body["incoming_samples"] == 1
    assert body["reference_samples"] == REFERENCE_SIZE
    assert body["max_psi"] is None
    assert body["reasons"]


def test_traffic_like_the_reference_is_stable(
    drift_client: TestClient, drift_database: Database
) -> None:
    log_live(drift_database, *live_like_reference(seed=1))
    body = drift_client.get("/api/drift").json()
    assert body["status"] == "stable"
    assert body["incoming_samples"] == LIVE_SIZE
    assert body["max_psi"] < body["threshold"]
    assert [item["name"] for item in body["features"]] == list(FEATURE_NAMES)
    assert body["reasons"] == []


def test_shifted_traffic_is_drift(drift_client: TestClient, drift_database: Database) -> None:
    log_live(drift_database, *live_like_reference(seed=2, shift=3.0))
    body = drift_client.get("/api/drift").json()
    assert body["status"] == "drift_detected"
    assert body["max_psi"] >= body["threshold"]
    assert body["score_ks_p_value"] < 0.01
    assert body["reasons"]


def test_requests_older_than_the_window_are_ignored(
    drift_client: TestClient, drift_database: Database
) -> None:
    old = datetime.now(UTC) - timedelta(hours=load_params().drift.window_hours + 1)
    log_live(drift_database, *live_like_reference(seed=3, shift=3.0), at=old)
    body = drift_client.get("/api/drift").json()
    assert body["status"] == "insufficient_data"
    assert body["incoming_samples"] == 0


def test_metrics_publish_the_drift_values(
    drift_client: TestClient, drift_database: Database
) -> None:
    log_live(drift_database, *live_like_reference(seed=2, shift=3.0))
    text = drift_client.get("/metrics").text
    assert "voxtrace_drift_detected 1.0" in text
    assert f"voxtrace_drift_window_samples {float(LIVE_SIZE)}" in text
    assert "voxtrace_drift_max_psi" in text


def test_metrics_show_nan_while_there_is_too_little_data(drift_client: TestClient) -> None:
    text = drift_client.get("/metrics").text
    assert "voxtrace_drift_detected NaN" in text


def test_purge_removes_old_drift_samples(drift_database: Database) -> None:
    log = RequestLog(drift_database)
    now = datetime.now(UTC)
    log_live(drift_database, *live_like_reference(seed=4), at=now - timedelta(days=100))
    log.purge_older_than(now - timedelta(days=90))
    features, _ = log.drift_window(timedelta(days=365), now)
    assert features.size == 0


def test_log_mel_models_get_a_feature_summary(settings: ServingSettings) -> None:
    predictor = FakePredictor(champion(), load_params(), settings)
    log_mel = np.random.default_rng(0).normal(size=(2, 64, 126)).astype(np.float16)
    summary = predictor._feature_summary(log_mel)
    assert summary is not None
    assert len(summary) == N_FEATURES


def test_mfcc_models_get_no_feature_summary(settings: ServingSettings) -> None:
    predictor = FakePredictor(champion(FeatureSet.MFCC_STATS), load_params(), settings)
    assert predictor._feature_summary(np.zeros((2, 40))) is None
