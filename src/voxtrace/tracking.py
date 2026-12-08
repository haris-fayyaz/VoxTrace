"""MLflow setup and the helpers that make every run documented the same way."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any

import mlflow

from voxtrace.config import MlflowParams
from voxtrace.constants import DATASET_NAME, TASK_NAME, FeatureSet, ModelFamily

TRACKING_URI_ENV_VAR = "MLFLOW_TRACKING_URI"
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"  # local fallback; Kaggle runs use DagsHub


def configure_mlflow(params: MlflowParams) -> None:
    """Point MLflow at the tracking server and select the experiment."""
    mlflow.set_tracking_uri(os.environ.get(TRACKING_URI_ENV_VAR, DEFAULT_TRACKING_URI))
    mlflow.set_experiment(params.experiment_name)


def make_run_name(model_family: ModelFamily, feature_set: FeatureSet) -> str:
    """Readable run name such as ``random-forest-mfcc-stats``."""
    return f"{model_family.value}-{feature_set.value}".replace("_", "-")


@contextmanager
def training_run(
    model_family: ModelFamily,
    feature_set: FeatureSet,
    description: str,
    extra_tags: dict[str, str] | None = None,
) -> Iterator[Any]:
    """Start a tagged and described MLflow run for one model.

    ``extra_tags`` adds tags such as ``role=challenger``. The champion's tags do not change.
    """
    with mlflow.start_run(
        run_name=make_run_name(model_family, feature_set), description=description
    ) as run:
        tags = {
            "model_family": model_family.value,
            "feature_set": feature_set.value,
            "task": TASK_NAME,
            "dataset": DATASET_NAME,
            "pipeline_stage": "training",
        }
        tags.update(extra_tags or {})
        mlflow.set_tags(tags)
        yield run


def log_hyperparameters(model_family: ModelFamily, hyperparameters: Any) -> None:
    """Log a params dataclass as ``<model_family>.<name>``, for example ``svm.C``."""
    mlflow.log_params(
        {f"{model_family.value}.{name}": value for name, value in asdict(hyperparameters).items()}
    )
