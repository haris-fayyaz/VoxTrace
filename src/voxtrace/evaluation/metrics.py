"""Evaluation metrics for spoof detection.

Convention used everywhere: label 1 is *spoof*, label 0 is *bonafide*, and a higher score
means "more likely spoof". A clip is predicted as spoof when ``score >= threshold``.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_eer(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return the equal error rate and the score threshold where it occurs.

    The equal error rate (EER) is the operating point where the share of spoof clips
    accepted as bonafide equals the share of bonafide clips rejected as spoof. Lower is
    better. It is the standard headline metric for spoof detection.
    """
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores, pos_label=1)
    false_negative_rate = 1.0 - true_positive_rate
    closest = int(np.nanargmin(np.abs(false_negative_rate - false_positive_rate)))
    eer = (false_positive_rate[closest] + false_negative_rate[closest]) / 2.0
    return float(eer), float(thresholds[closest])


def evaluate_scores(
    split_name: str,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    """Compute all metrics for one split, named ``<split>_<metric>``.

    When ``threshold`` is ``None`` it is set to the EER threshold of this split. Pass the
    threshold chosen on the dev split when scoring the final test split, so the test
    data never influences the operating point.
    """
    eer, eer_threshold = compute_eer(labels, scores)
    decision_threshold = eer_threshold if threshold is None else threshold
    predictions = (scores >= decision_threshold).astype(int)

    metrics = {
        "eer": eer,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_spoof": float(precision_score(labels, predictions, zero_division=0)),
        "recall_spoof": float(recall_score(labels, predictions, zero_division=0)),
        "recall_bonafide": float(recall_score(labels, predictions, pos_label=0, zero_division=0)),
        "f1_spoof": float(f1_score(labels, predictions, zero_division=0)),
        "decision_threshold": float(decision_threshold),
    }
    return {f"{split_name}_{name}": value for name, value in metrics.items()}
