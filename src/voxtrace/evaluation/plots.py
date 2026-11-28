"""Figures logged next to every evaluated model."""

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def roc_curve_figure(labels: np.ndarray, scores: np.ndarray, title: str) -> Figure:
    """ROC curve with the chance diagonal and the AUC in the legend."""
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores, pos_label=1)
    auc = roc_auc_score(labels, scores)

    figure = Figure(figsize=(5, 5))
    axes = figure.subplots()
    axes.plot(false_positive_rate, true_positive_rate, label=f"AUC = {auc:.3f}")
    axes.plot([0, 1], [0, 1], linestyle="--", color="grey", label="chance")
    axes.set_xlabel("False positive rate (bonafide flagged as spoof)")
    axes.set_ylabel("True positive rate (spoof detected)")
    axes.set_title(title)
    axes.legend(loc="lower right")
    figure.tight_layout()
    return figure


def confusion_matrix_figure(labels: np.ndarray, predictions: np.ndarray, title: str) -> Figure:
    """Confusion matrix with counts written inside each cell."""
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    class_names = ["bonafide", "spoof"]

    figure = Figure(figsize=(4.5, 4.5))
    axes = figure.subplots()
    axes.imshow(matrix, cmap="Blues")
    axes.set_xticks([0, 1], labels=class_names)
    axes.set_yticks([0, 1], labels=class_names)
    axes.set_xlabel("Predicted")
    axes.set_ylabel("Actual")
    axes.set_title(title)
    for row in range(2):
        for column in range(2):
            axes.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.tight_layout()
    return figure
