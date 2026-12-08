"""Move the 'champion' alias to a challenger only when it passes two checks, in this order.

1. Evaluation gate: scripts/eval_gate.py must exit 0 on the exported challenger. The limits come
   from params.yaml. A missing limit makes the gate exit 2, which blocks promotion.
2. Held-out comparison: the challenger's EER on the augmented microphone set must be lower than
   the champion's EER on the same set.

Rollback moves the alias back to an earlier registry version without these checks, because that
version was approved when it was promoted.

Run with ``python -m voxtrace.promotion`` to promote the newest challenger, or
``python -m voxtrace.promotion --rollback VERSION``.
"""

import argparse
import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from voxtrace.config import PATHS, load_params
from voxtrace.constants import MODEL_ARTIFACT_PATH, FeatureSet, ModelFamily
from voxtrace.evaluation.metrics import compute_eer
from voxtrace.features.store import load_split_features
from voxtrace.logging_utils import configure_logging
from voxtrace.models.scoring import load_model_from_run, score_spoof
from voxtrace.tracking import configure_mlflow
from voxtrace.training.reports import TrainingReport, read_training_reports

logger = logging.getLogger(__name__)

GATE_SCRIPT = Path("scripts/eval_gate.py")
EXPORT_SCRIPT = Path("scripts/fetch_champion.py")
CANDIDATE_FOLDER = "candidate"
EVAL_SPLIT = "eval"
EXIT_PROMOTED = 0
EXIT_BLOCKED = 1
EXIT_NOTHING_TO_PROMOTE = 2
EXIT_CANNOT_RUN = 2


class AliasClient(Protocol):
    """The one MLflow call promotion needs. Lets the tests use a fake client."""

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None: ...


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of the checks, with the numbers that led to it."""

    promoted: bool
    reason: str
    gate_exit_code: int
    challenger_eer: float
    champion_eer: float


def decide_promotion(
    gate_exit_code: int, challenger_eer: float, champion_eer: float
) -> PromotionDecision:
    """The rule itself. The gate must exit 0, and the challenger must have a lower EER."""
    if gate_exit_code != 0:
        reason = f"evaluation gate did not pass (exit code {gate_exit_code})"
        return PromotionDecision(False, reason, gate_exit_code, challenger_eer, champion_eer)
    if challenger_eer >= champion_eer:
        reason = (
            "not better than the champion on the held-out set "
            f"({challenger_eer:.4f} >= {champion_eer:.4f})"
        )
        return PromotionDecision(False, reason, gate_exit_code, challenger_eer, champion_eer)
    reason = "passed the gate and beat the champion on the held-out set"
    return PromotionDecision(True, reason, gate_exit_code, challenger_eer, champion_eer)


def move_alias(client: AliasClient, name: str, alias: str, version: int | str) -> None:
    """Point the alias at one registry version."""
    client.set_registered_model_alias(name, alias, str(version))


def apply_decision(
    client: AliasClient,
    name: str,
    alias: str,
    decision: PromotionDecision,
    version: int | str,
) -> None:
    """Move the alias only when the decision is a promotion. A blocked candidate changes nothing."""
    if decision.promoted:
        move_alias(client, name, alias, version)


def run_family_and_feature_set(client: MlflowClient, run_id: str) -> tuple[ModelFamily, FeatureSet]:
    """Read the model family and feature set a run was tagged with."""
    tags = client.get_run(run_id).data.tags
    return ModelFamily(tags["model_family"]), FeatureSet(tags["feature_set"])


def held_out_eer(run_id: str, family: ModelFamily, feature_set: FeatureSet) -> float:
    """EER of one run on the augmented microphone set."""
    model = load_model_from_run(run_id, family)
    features, labels = load_split_features(PATHS.mic_features_dir, EVAL_SPLIT, feature_set)
    eer, _ = compute_eer(labels, score_spoof(model, family, features))
    return float(eer)


def run_gate(run_id: str, workdir: Path) -> int:
    """Export the run as a model folder, then run the evaluation gate on it.

    Returns the gate's exit code. An export failure counts as a failed gate.
    """
    candidate = workdir / CANDIDATE_FOLDER
    export = subprocess.run(
        [sys.executable, str(EXPORT_SCRIPT), "--dest", str(candidate), "--run-id", run_id],
        check=False,
    )
    if export.returncode != 0:
        logger.error("Could not export run %s for the gate.", run_id)
        return EXIT_CANNOT_RUN
    gate = subprocess.run(
        [
            sys.executable,
            str(GATE_SCRIPT),
            "--model-dir",
            str(candidate),
            "--report",
            str(workdir / "gate.json"),
        ],
        check=False,
    )
    return gate.returncode


def promote(challenger: TrainingReport, client: MlflowClient | None = None) -> PromotionDecision:
    """Run both checks and move the alias if the challenger passes. Returns the decision."""
    params = load_params()
    name = params.mlflow.registered_model_name
    alias = params.mlflow.champion_alias
    client = client or MlflowClient()

    try:
        champion = client.get_model_version_by_alias(name, alias)
    except MlflowException as error:
        raise RuntimeError(
            f"No model has the '{alias}' alias yet. Run: dvc repro register_champion"
        ) from error

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workdir:
        gate_code = run_gate(challenger.run_id, Path(workdir))

    challenger_eer = held_out_eer(
        challenger.run_id, challenger.model_family, challenger.feature_set
    )
    champion_family, champion_feature_set = run_family_and_feature_set(client, champion.run_id)
    champion_eer = held_out_eer(champion.run_id, champion_family, champion_feature_set)

    decision = decide_promotion(gate_code, challenger_eer, champion_eer)
    logger.info("Promotion decision: %s", decision.reason)
    if not decision.promoted:
        return decision

    registered = mlflow.register_model(f"runs:/{challenger.run_id}/{MODEL_ARTIFACT_PATH}", name)
    apply_decision(client, name, alias, decision, registered.version)
    return decision


def rollback(version: int, client: AliasClient | None = None) -> None:
    """Point the alias back at an earlier version, without the checks."""
    params = load_params()
    move_alias(
        client or MlflowClient(),
        params.mlflow.registered_model_name,
        params.mlflow.champion_alias,
        version,
    )


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Promote the challenger, or roll back.")
    parser.add_argument(
        "--rollback", type=int, metavar="VERSION", help="move the alias back to this version"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Promote the newest challenger or roll back. Returns the exit code."""
    arguments = parse_arguments(argv)
    configure_logging()
    configure_mlflow(load_params().mlflow)

    if arguments.rollback is not None:
        rollback(arguments.rollback)
        print(f"Alias moved back to version {arguments.rollback}.")
        return EXIT_PROMOTED

    reports = read_training_reports(PATHS.challenger_reports_dir)
    if not reports:
        print("No challenger report found. Run: dvc repro train_challenger")
        return EXIT_NOTHING_TO_PROMOTE
    decision = promote(reports[0])
    print(decision.reason)
    return EXIT_PROMOTED if decision.promoted else EXIT_BLOCKED


if __name__ == "__main__":
    sys.exit(main())
