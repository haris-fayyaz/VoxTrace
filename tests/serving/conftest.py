"""Shared fixtures: a fake predictor, an in-memory database and a test client."""

import io
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from sqlalchemy import delete

from voxtrace.config import load_params
from voxtrace.constants import FeatureSet, ModelFamily
from voxtrace.inference import ChampionModel
from voxtrace.serving.api import create_app
from voxtrace.serving.audio_store import LocalAudioStore
from voxtrace.serving.database import Database, DriftSample, HistoryRecord, RequestRecord
from voxtrace.serving.predictor import AnalysisResult, ChampionPredictor, WindowResult
from voxtrace.serving.settings import ServingSettings

VISITOR_A = "11111111-1111-4111-8111-111111111111"
VISITOR_B = "22222222-2222-4222-8222-222222222222"
SAMPLE_RATE = 16_000


def make_analysis(verdict: str = "spoof") -> AnalysisResult:
    """A fixed two-window result."""
    return AnalysisResult(
        verdict=verdict,
        confidence=0.8,
        mean_spoof_score=0.9 if verdict == "spoof" else 0.1,
        decision_threshold=0.5,
        spoof_window_ratio=1.0 if verdict == "spoof" else 0.0,
        duration_seconds=6.0,
        analysed_seconds=6.0,
        truncated=False,
        windows=[
            WindowResult(0.0, 4.0, 0.9, verdict),
            WindowResult(2.0, 6.0, 0.8, verdict),
        ],
    )


class FakePredictor(ChampionPredictor):
    """Returns a fixed result instead of running a model."""

    def analyze(self, waveform: np.ndarray) -> AnalysisResult:  # type: ignore[type-arg]
        return make_analysis()


def wav_bytes(seconds: float = 2.0) -> bytes:
    """A mono sine wave as WAV bytes."""
    samples = np.sin(np.linspace(0, 440 * seconds, int(SAMPLE_RATE * seconds))).astype("float32")
    buffer = io.BytesIO()
    sf.write(buffer, samples, SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


@pytest.fixture
def database() -> Iterator[Database]:
    """In-memory SQLite, or the database named by VOXTRACE_TEST_DATABASE_URL (e.g. PostgreSQL)."""
    db = Database(os.environ.get("VOXTRACE_TEST_DATABASE_URL", "sqlite:///:memory:"))
    with db.session() as session:
        session.execute(delete(HistoryRecord))
        session.execute(delete(RequestRecord))
        session.execute(delete(DriftSample))
    yield db
    db.dispose()


@pytest.fixture
def audio_store(tmp_path: Path) -> LocalAudioStore:
    return LocalAudioStore(tmp_path / "audio", secret=b"test-secret")


@pytest.fixture
def settings(tmp_path: Path) -> ServingSettings:
    return ServingSettings(
        reports_dir=tmp_path / "no-reports",
        frontend_dir=tmp_path / "no-frontend",
        max_history_per_visitor=3,
    )


@pytest.fixture
def client(
    database: Database, audio_store: LocalAudioStore, settings: ServingSettings
) -> Iterator[TestClient]:
    champion = ChampionModel(
        run_id="run-1",
        model_version="1",
        model_family=ModelFamily.CNN,
        feature_set=FeatureSet.LOG_MEL,
        decision_threshold=0.5,
        model=None,
    )
    predictor = FakePredictor(champion, load_params(), settings)
    app = create_app(predictor, settings, database=database, audio_store=audio_store)
    with TestClient(app) as test_client:
        yield test_client
