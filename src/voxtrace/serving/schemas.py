"""Request and response models of the HTTP API. They also drive the OpenAPI docs."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from voxtrace.inference import BONAFIDE_VERDICT
from voxtrace.serving.predictor import AnalysisResult
from voxtrace.serving.stats import StatsSnapshot

Prediction = Literal["bona_fide", "spoof"]


def to_api_label(verdict: str) -> Prediction:
    """Map the internal verdict ('bonafide' / 'spoof') to the label the web interface uses."""
    return "bona_fide" if verdict == BONAFIDE_VERDICT else "spoof"


class WindowResponse(BaseModel):
    """Score of one window of the recording."""

    start_seconds: float
    end_seconds: float
    spoof_score: float
    prediction: Prediction


class PredictionResponse(BaseModel):
    """Verdict for one uploaded recording."""

    prediction: Prediction
    confidence: float = Field(
        ge=0.5,
        le=1.0,
        description="Distance of the mean score from the threshold, not a probability",
    )
    mean_spoof_score: float
    decision_threshold: float = Field(description="Scores at or above this are flagged as spoof")
    spoof_window_ratio: float
    duration_seconds: float
    analysed_seconds: float
    truncated: bool
    inference_time_ms: float = Field(description="Server time to decode and analyse the file")
    model_name: str
    model_version: str
    windows: list[WindowResponse]

    @classmethod
    def from_analysis(
        cls,
        analysis: AnalysisResult,
        *,
        inference_time_ms: float,
        model_name: str,
        model_version: str,
    ) -> "PredictionResponse":
        """Convert an analysis result to the API shape."""
        return cls(
            prediction=to_api_label(analysis.verdict),
            confidence=analysis.confidence,
            mean_spoof_score=analysis.mean_spoof_score,
            decision_threshold=analysis.decision_threshold,
            spoof_window_ratio=analysis.spoof_window_ratio,
            duration_seconds=analysis.duration_seconds,
            analysed_seconds=analysis.analysed_seconds,
            truncated=analysis.truncated,
            inference_time_ms=inference_time_ms,
            model_name=model_name,
            model_version=model_version,
            windows=[
                WindowResponse(
                    start_seconds=w.start_seconds,
                    end_seconds=w.end_seconds,
                    spoof_score=w.spoof_score,
                    prediction=to_api_label(w.verdict),
                )
                for w in analysis.windows
            ],
        )


class HealthResponse(BaseModel):
    """Service status and the loaded model."""

    status: str
    model_family: str
    feature_set: str
    registry_version: str
    run_id: str
    decision_threshold: float
    ffmpeg_available: bool = Field(description="Whether M4A and WebM uploads can be decoded")


class ModelInfoResponse(BaseModel):
    """The model that is currently served."""

    name: str
    version: str
    architecture: str
    features: str
    registry_status: str
    decision_threshold: float
    trained_on: str | None
    run_id: str
    mlflow_run_url: str | None


class MetricSet(BaseModel):
    """Evaluation metrics of one split. Precision and recall are for the spoof class."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    eer: float
    latency_ms: float | None = Field(description="Measured median request latency, if any")


class ComparisonRow(BaseModel):
    """Dev-split result of one trained model."""

    model: str
    accuracy: float
    f1: float
    eer: float
    recall: float
    champion: bool
    run_url: str | None


class PerformanceResponse(BaseModel):
    """Evaluation results of the served model and the other trained models."""

    metrics_split: Literal["test", "dev"]
    metrics: MetricSet
    dev_metrics: MetricSet
    comparison_split: Literal["dev"] = "dev"
    comparison: list[ComparisonRow]


class StatsResponse(BaseModel):
    """Request statistics since the server started."""

    requests_total: int
    error_rate: float
    latency_ms_p50: float | None
    latency_ms_p95: float | None
    since: datetime

    @classmethod
    def from_snapshot(cls, snapshot: StatsSnapshot) -> "StatsResponse":
        """Convert a statistics snapshot to the API shape."""
        return cls(**vars(snapshot))


class ModelVersionMetrics(BaseModel):
    """Headline metrics of one model version in a champion versus challenger comparison."""

    version: str
    eer: float
    recall: float
    f1: float


class ChampionChallenger(BaseModel):
    """Outcome of comparing a retrained challenger with the current champion."""

    champion: ModelVersionMetrics
    challenger: ModelVersionMetrics
    decision: Literal["pending", "promoted", "rolled_back"]
    reason: str
    evaluated_at: datetime


class ModelEvent(BaseModel):
    """One entry of the model history."""

    at: datetime
    type: Literal["registered", "promoted", "rolled_back"]
    version: str
    note: str


class DriftPoint(BaseModel):
    """Drift score of one monitoring window."""

    date: str
    score: float


class DriftResponse(BaseModel):
    """Drift status and the retraining loop. Not computed yet in this phase."""

    status: Literal["stable", "drift_detected", "not_available"]
    threshold: float
    reference_samples: int
    incoming_samples: int
    last_checked: datetime
    retraining: Literal["idle", "pending", "evaluating", "promoted", "rolled_back"]
    model_version: str
    history: list[DriftPoint]
    champion_vs_challenger: ChampionChallenger | None = None
    model_history: list[ModelEvent] | None = None

    @classmethod
    def not_available(cls, model_version: str) -> "DriftResponse":
        """Response used until drift monitoring exists: no data, all counts zero."""
        return cls(
            status="not_available",
            threshold=0.0,
            reference_samples=0,
            incoming_samples=0,
            last_checked=datetime.now(UTC),
            retraining="idle",
            model_version=model_version,
            history=[],
        )
