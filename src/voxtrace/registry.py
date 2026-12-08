"""Final stage: pick the champion by dev EER, test it once, and register it.

The champion is the model with the lowest ``dev_eer`` (ties go to the higher spoof
recall). Only after that choice is made is the eval partition used, with the decision
threshold fixed on dev. The test metrics are added to the champion's MLflow run, and the
model is registered in the MLflow Model Registry under the ``champion`` alias.

Run with ``python -m voxtrace.registry``.
"""

import json
import logging

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from voxtrace.config import PATHS, load_params
from voxtrace.constants import MODEL_ARTIFACT_PATH
from voxtrace.evaluation.mlflow_logging import log_split_evaluation
from voxtrace.features.store import load_split_features
from voxtrace.logging_utils import configure_logging
from voxtrace.models.scoring import load_model_from_run, score_spoof
from voxtrace.tracking import configure_mlflow
from voxtrace.training.reports import TrainingReport, read_training_reports

logger = logging.getLogger(__name__)

SELECTION_RULE = "lowest dev_eer, ties broken by highest dev_recall_spoof"


def select_champion(reports: list[TrainingReport]) -> TrainingReport:
    """Return the best report according to the selection rule."""
    if not reports:
        raise RuntimeError("No training reports found. Train at least one model first.")
    return min(
        reports,
        key=lambda report: (report.dev_metrics["dev_eer"], -report.dev_metrics["dev_recall_spoof"]),
    )


def describe_model_version(champion: TrainingReport, test_metrics: dict[str, float]) -> str:
    """Markdown description shown on the registered model version page."""
    return (
        f"### {champion.model_family.value} on {champion.feature_set.value}\n"
        f"- **Selected by:** {SELECTION_RULE}\n"
        f"- **Dev EER:** {champion.dev_metrics['dev_eer']:.4f}\n"
        f"- **Test EER:** {test_metrics['test_eer']:.4f} (eval partition, threshold from dev)\n"
        f"- **Test spoof recall:** {test_metrics['test_recall_spoof']:.4f}\n"
        f"- **Training run:** `{champion.run_id}`"
    )


def _alias_exists(client: MlflowClient, name: str, alias: str) -> bool:
    """Whether the alias already points at a version."""
    try:
        client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return False
    return True


def main() -> None:
    """Select the champion, evaluate it on the test split, and register it."""
    configure_logging()
    params = load_params()
    configure_mlflow(params.mlflow)

    champion = select_champion(read_training_reports())
    logger.info(
        "Champion: %s (dev EER %.4f)", champion.model_family.value, champion.dev_metrics["dev_eer"]
    )

    model = load_model_from_run(champion.run_id, champion.model_family)
    test_features, test_labels = load_split_features(
        PATHS.features_dir, "eval", champion.feature_set
    )
    test_scores = score_spoof(model, champion.model_family, test_features)
    with mlflow.start_run(run_id=champion.run_id):
        test_metrics = log_split_evaluation(
            "test", test_labels, test_scores, threshold=champion.decision_threshold
        )

    name = params.mlflow.registered_model_name
    version = mlflow.register_model(f"runs:/{champion.run_id}/{MODEL_ARTIFACT_PATH}", name)
    client = MlflowClient()
    if not _alias_exists(client, name, params.mlflow.champion_alias):
        # Only the first registration sets the alias. Later moves go through voxtrace.promotion,
        # so rerunning this stage cannot undo a promotion.
        client.set_registered_model_alias(name, params.mlflow.champion_alias, version.version)
    client.update_model_version(
        name, version.version, description=describe_model_version(champion, test_metrics)
    )
    client.set_tag(champion.run_id, "registered_model_version", version.version)
    logger.info(
        "Registered %s version %s as '%s'", name, version.version, params.mlflow.champion_alias
    )

    PATHS.champion_report.parent.mkdir(parents=True, exist_ok=True)
    PATHS.champion_report.write_text(
        json.dumps(
            {
                "model_family": champion.model_family.value,
                "feature_set": champion.feature_set.value,
                "run_id": champion.run_id,
                "registered_model_name": name,
                "registered_model_version": int(version.version),
                "selection_rule": SELECTION_RULE,
                "dev_metrics": champion.dev_metrics,
                "test_metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
