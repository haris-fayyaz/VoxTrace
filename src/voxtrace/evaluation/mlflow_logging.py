"""Evaluate scores on one split and log the metrics and figures to the active MLflow run."""

import mlflow
import numpy as np

from voxtrace.evaluation.metrics import evaluate_scores
from voxtrace.evaluation.plots import confusion_matrix_figure, roc_curve_figure


def log_split_evaluation(
    split_name: str,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    """Log metrics as ``<split>_<metric>`` and save the ROC and confusion matrix figures.

    Figures are stored under ``evaluation/<split>/`` in the run's artifacts.
    """
    metrics = evaluate_scores(split_name, labels, scores, threshold)
    mlflow.log_metrics(metrics)

    decision_threshold = metrics[f"{split_name}_decision_threshold"]
    predictions = (scores >= decision_threshold).astype(int)
    artifact_folder = f"evaluation/{split_name}"
    mlflow.log_figure(
        roc_curve_figure(labels, scores, f"ROC curve ({split_name} split)"),
        f"{artifact_folder}/roc_curve.png",
    )
    mlflow.log_figure(
        confusion_matrix_figure(labels, predictions, f"Confusion matrix ({split_name} split)"),
        f"{artifact_folder}/confusion_matrix.png",
    )
    return metrics
