"""Human readable descriptions and evaluation numbers of the served model, for the web interface."""

from typing import Any, Literal

from voxtrace.config import Params
from voxtrace.constants import FeatureSet, ModelFamily
from voxtrace.serving.mlflow_links import RunLinks
from voxtrace.serving.predictor import ChampionPredictor
from voxtrace.serving.reports import EvaluationReports
from voxtrace.serving.schemas import (
    ComparisonRow,
    MetricSet,
    ModelInfoResponse,
    PerformanceResponse,
)

REGISTERED_MODEL_NAME = "voxtrace-spoof-detector"
CHAMPION_STATUS = "Champion"
NON_CHAMPION_STATUS = "Pinned run"  # the server was started with a specific run, not the alias

FAMILY_DISPLAY_NAME: dict[ModelFamily, str] = {
    ModelFamily.CNN: "Mel Spectrogram + CNN",
    ModelFamily.SVM: "MFCC + SVM",
    ModelFamily.RANDOM_FOREST: "MFCC + Random Forest",
}
FAMILY_ARCHITECTURE: dict[ModelFamily, str] = {
    ModelFamily.CNN: "Convolutional neural network",
    ModelFamily.SVM: "Support vector machine (RBF kernel)",
    ModelFamily.RANDOM_FOREST: "Random forest",
}


class EvaluationUnavailableError(Exception):
    """Raised when the pipeline reports needed for the performance page are missing."""


def describe_features(feature_set: FeatureSet, params: Params) -> str:
    """Describe the input features of the model."""
    if feature_set is FeatureSet.LOG_MEL:
        return f"Log-mel spectrogram ({params.features.n_mels} bands)"
    n_mfcc = params.features.n_mfcc
    return f"MFCC statistics ({2 * n_mfcc} values: mean and std of {n_mfcc} MFCCs)"


def describe_training_data(validation: dict[str, Any] | None) -> str | None:
    """Describe the training data from the validation report, or ``None`` when it is missing."""
    if validation is None:
        return None
    try:
        counts = validation["summary"]["clips_per_split_and_label"]["train"]
        total = sum(counts.values())
    except (KeyError, TypeError):
        return None
    return f"ASVspoof 2019 LA, balanced subset ({total:,} training clips)"


def build_model_info(
    predictor: ChampionPredictor, reports: EvaluationReports, links: RunLinks
) -> ModelInfoResponse:
    """Describe the served model."""
    champion = predictor.champion
    return ModelInfoResponse(
        name=REGISTERED_MODEL_NAME,
        version=champion.model_version,
        architecture=FAMILY_ARCHITECTURE[champion.model_family],
        features=describe_features(champion.feature_set, predictor.params),
        registry_status=CHAMPION_STATUS if predictor.loaded_from_alias else NON_CHAMPION_STATUS,
        decision_threshold=champion.decision_threshold,
        trained_on=describe_training_data(reports.validation),
        run_id=champion.run_id,
        mlflow_run_url=links.run_url(champion.run_id),
    )


def _metric_set(raw: dict[str, float], split: str, latency_ms: float | None) -> MetricSet:
    return MetricSet(
        accuracy=raw[f"{split}_accuracy"],
        precision=raw[f"{split}_precision_spoof"],
        recall=raw[f"{split}_recall_spoof"],
        f1=raw[f"{split}_f1_spoof"],
        eer=raw[f"{split}_eer"],
        latency_ms=latency_ms,
    )


def build_performance(
    predictor: ChampionPredictor,
    reports: EvaluationReports,
    links: RunLinks,
    latency_ms: float | None,
) -> PerformanceResponse:
    """Collect the evaluation results of the served model and of every trained model.

    Test metrics belong to the model in ``champion.json``. If the server runs another run,
    they are not shown and the dev metrics are used for both fields.
    """
    if not reports.training:
        raise EvaluationUnavailableError("No training reports were found in the reports folder.")

    served_run_id = predictor.champion.run_id
    served = next((r for r in reports.training.values() if r["run_id"] == served_run_id), None)
    if served is None:
        raise EvaluationUnavailableError("The served model has no training report.")

    dev = _metric_set(served["dev_metrics"], "dev", latency_ms)
    champion_report = reports.champion
    has_test = (
        champion_report is not None
        and champion_report.get("run_id") == served_run_id
        and "test_metrics" in champion_report
    )
    split: Literal["test", "dev"]
    if has_test and champion_report is not None:
        test = _metric_set(champion_report["test_metrics"], "test", latency_ms)
        split = "test"
    else:
        test, split = dev, "dev"

    rows = [
        ComparisonRow(
            model=FAMILY_DISPLAY_NAME[ModelFamily(report["model_family"])],
            accuracy=report["dev_metrics"]["dev_accuracy"],
            f1=report["dev_metrics"]["dev_f1_spoof"],
            eer=report["dev_metrics"]["dev_eer"],
            recall=report["dev_metrics"]["dev_recall_spoof"],
            champion=report["run_id"] == served_run_id,
            run_url=links.run_url(report["run_id"]),
        )
        for report in reports.training.values()
    ]
    rows.sort(key=lambda row: row.eer)
    return PerformanceResponse(metrics_split=split, metrics=test, dev_metrics=dev, comparison=rows)
