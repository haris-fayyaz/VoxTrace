"""Analyse a recording of any length with the champion model.

The recording is cut into overlapping 4 s windows. Each window gets a spoof score. The
final verdict compares the **mean** window score with the champion's decision threshold,
which was chosen on 4 s dev clips, so the scale of the score stays the same. The per-window
scores are returned too, so a user can see which part of the recording sounded suspicious.
"""

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from voxtrace.config import Params
from voxtrace.constants import FeatureSet, ModelFamily
from voxtrace.inference import (
    BONAFIDE_VERDICT,
    SPOOF_VERDICT,
    ChampionModel,
    build_features,
    load_champion,
)
from voxtrace.models.scoring import score_spoof
from voxtrace.monitoring.drift import summarize_log_mel
from voxtrace.serving.confidence import margin_confidence
from voxtrace.serving.settings import ServingSettings
from voxtrace.serving.windowing import split_into_windows

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WindowResult:
    """Score of one window of the recording."""

    start_seconds: float
    end_seconds: float
    spoof_score: float
    verdict: str


@dataclass(frozen=True)
class AnalysisResult:
    """Verdict for a whole recording plus the evidence behind it."""

    verdict: str
    confidence: float  # margin from the threshold, 0.5 to 1.0, not a probability
    mean_spoof_score: float
    decision_threshold: float
    spoof_window_ratio: float  # share of windows that on their own would be flagged
    duration_seconds: float
    analysed_seconds: float
    truncated: bool
    windows: list[WindowResult]
    # Drift features of the recording (see monitoring.drift.FEATURE_NAMES). None when the
    # model does not use log-mel spectrograms, because the drift reference is built from them.
    feature_summary: tuple[float, ...] | None = None


class ChampionPredictor:
    """Holds the loaded champion model and analyses recordings with it."""

    def __init__(
        self,
        champion: ChampionModel,
        params: Params,
        settings: ServingSettings,
        loaded_from_alias: bool = True,
    ) -> None:
        self.champion = champion
        self.params = params
        self.settings = settings
        self.loaded_from_alias = loaded_from_alias  # False when a specific run was served

    @classmethod
    def load(
        cls, params: Params, settings: ServingSettings, run_id: str | None = None
    ) -> "ChampionPredictor":
        """Load the champion from the MLflow registry (or the model of ``run_id``)."""
        return cls(
            load_champion(params, run_id), params, settings, loaded_from_alias=run_id is None
        )

    def model_info(self) -> dict[str, Any]:
        """Describe the loaded model, for the health endpoint and the UI."""
        return {
            "model_family": self.champion.model_family.value,
            "feature_set": self.champion.feature_set.value,
            "registry_version": self.champion.model_version,
            "run_id": self.champion.run_id,
            "decision_threshold": self.champion.decision_threshold,
        }

    def _score_bounds(self) -> tuple[float, float]:
        """Lowest and highest score the model can give, used to scale the confidence.

        Probability models score within 0 to 1. The SVM returns an unbounded margin, so one
        unit on each side of the threshold counts as fully confident.
        """
        if self.champion.model_family is ModelFamily.SVM:
            threshold = self.champion.decision_threshold
            return threshold - 1.0, threshold + 1.0
        return 0.0, 1.0

    def _feature_summary(self, features: np.ndarray) -> tuple[float, ...] | None:
        """Mean of the per-window log-mel summaries. Monitoring must never fail a request."""
        if self.champion.feature_set is FeatureSet.MFCC_STATS:
            return None
        try:
            return tuple(float(value) for value in summarize_log_mel(features).mean(axis=0))
        except Exception:
            logger.exception("Could not summarise the recording for drift monitoring.")
            return None

    def analyze(self, waveform: np.ndarray) -> AnalysisResult:
        """Score every window of a 16 kHz mono waveform and combine the scores."""
        sample_rate = self.params.audio.sample_rate_hz
        max_samples = int(self.settings.max_audio_seconds * sample_rate)
        truncated = waveform.size > max_samples
        analysed = waveform[:max_samples]

        windows = split_into_windows(
            analysed,
            window_samples=self.params.audio.clip_samples,
            hop_samples=int(self.settings.window_hop_seconds * sample_rate),
            min_tail_samples=int(self.settings.min_tail_seconds * sample_rate),
        )
        features = np.concatenate(
            [build_features(w.samples, self.champion.feature_set, self.params) for w in windows]
        )
        scores = score_spoof(self.champion.model, self.champion.model_family, features)

        threshold = self.champion.decision_threshold
        window_results = [
            WindowResult(
                start_seconds=window.start_sample / sample_rate,
                end_seconds=window.end_sample / sample_rate,
                spoof_score=float(score),
                verdict=SPOOF_VERDICT if score >= threshold else BONAFIDE_VERDICT,
            )
            for window, score in zip(windows, scores, strict=True)
        ]
        mean_score = float(np.mean(scores))
        return AnalysisResult(
            verdict=SPOOF_VERDICT if mean_score >= threshold else BONAFIDE_VERDICT,
            confidence=margin_confidence(mean_score, threshold, *self._score_bounds()),
            mean_spoof_score=mean_score,
            decision_threshold=threshold,
            spoof_window_ratio=float(np.mean(scores >= threshold)),
            duration_seconds=waveform.size / sample_rate,
            analysed_seconds=analysed.size / sample_rate,
            truncated=truncated,
            windows=window_results,
            feature_summary=self._feature_summary(features),
        )
