"""Request and response models of the HTTP API. They also drive the OpenAPI docs."""

from pydantic import BaseModel, Field


class WindowResponse(BaseModel):
    """Score of one window of the recording."""

    start_seconds: float
    end_seconds: float
    spoof_score: float
    verdict: str = Field(description="'bonafide' (real human) or 'spoof' (AI-generated)")


class PredictionResponse(BaseModel):
    """Verdict for one uploaded recording."""

    verdict: str = Field(description="'bonafide' (real human) or 'spoof' (AI-generated)")
    mean_spoof_score: float
    decision_threshold: float = Field(description="Scores at or above this are flagged as spoof")
    spoof_window_ratio: float
    duration_seconds: float
    analysed_seconds: float
    truncated: bool
    windows: list[WindowResponse]


class HealthResponse(BaseModel):
    """Service status and the loaded model."""

    status: str
    model_family: str
    feature_set: str
    registry_version: str
    run_id: str
    decision_threshold: float
