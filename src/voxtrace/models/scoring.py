"""One entry point to load any trained model and score clips with it.

Used by the champion registration stage and, later, by the inference API.
"""

from typing import Any

import mlflow.pytorch
import mlflow.sklearn
import numpy as np

from voxtrace.constants import MODEL_ARTIFACT_PATH, ModelFamily
from voxtrace.models.classical import spoof_scores
from voxtrace.models.cnn import predict_spoof_probabilities


def load_model_from_uri(model_uri: str, family: ModelFamily) -> Any:
    """Load an MLflow model from a ``runs:/`` URI or from a local model folder."""
    if family is ModelFamily.CNN:
        return mlflow.pytorch.load_model(model_uri, map_location="cpu")
    return mlflow.sklearn.load_model(model_uri)


def load_model_from_run(run_id: str, family: ModelFamily) -> Any:
    """Load the model logged by a training run."""
    return load_model_from_uri(f"runs:/{run_id}/{MODEL_ARTIFACT_PATH}", family)


def score_spoof(model: Any, family: ModelFamily, features: np.ndarray) -> np.ndarray:
    """Return a spoof score per clip (higher means more likely spoof)."""
    if family is ModelFamily.CNN:
        return predict_spoof_probabilities(model, features)
    return np.asarray(
        spoof_scores(model, features, uses_probabilities=family is ModelFamily.RANDOM_FOREST)
    )
