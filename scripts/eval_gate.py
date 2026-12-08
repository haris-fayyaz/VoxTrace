"""Evaluation gate: score the model on the fixed gate slice and compare with the limits.

The gate checks the same model folder that goes into the Docker image. Create it with the
same command the Dockerfile uses, then run the gate on it. The gate needs no DagsHub login::

    python scripts/fetch_champion.py --dest model --expect-run-id "$MODEL_RUN_ID"
    python scripts/eval_gate.py --model-dir model

It scores the 300 clips of ``eval_gate/`` (made by ``scripts/export_gate_slice.py``) with the
model's own decision threshold, the one production uses, and checks three limits from the
``gate`` section of ``params.yaml``:

- EER at or below ``gate.max_eer``
- spoof recall at or above ``gate.min_recall_spoof``
- bonafide recall at or above ``gate.min_recall_bonafide``

Exit codes: 0 passed (or measured), 1 a limit was broken, 2 the gate could not run, for
example because a limit is not set. It never passes by accident.

To pick the limits, look at the numbers first without checking anything::

    python scripts/eval_gate.py --model-dir model --measure

The gate slice comes from the dev split, which was also used to choose the model, so these
numbers are better than real-world numbers. Treat the gate as a guard against a broken or
mismatched model, and keep the limits looser than the measured values.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voxtrace.config import GateParams, load_params
from voxtrace.evaluation.metrics import evaluate_scores
from voxtrace.features.store import load_split_features
from voxtrace.models.scoring import score_spoof
from voxtrace.serving.bundle import BundleError, BundleInfo, load_bundle

# Keep in sync with scripts/export_gate_slice.py (a test checks it).
GATE_SPLIT_NAME = "gate"
DEFAULT_FIXTURE_DIR = Path("eval_gate")

DEFAULT_MODEL_DIR = Path("model")  # where scripts/fetch_champion.py writes by default
DEFAULT_REPORT = Path("reports/gate.json")

EXIT_PASSED = 0
EXIT_LIMIT_BROKEN = 1
EXIT_CANNOT_RUN = 2

AT_MOST = "at_most"
AT_LEAST = "at_least"
MEASURED_ONLY = ("roc_auc", "accuracy", "precision_spoof", "f1_spoof", "decision_threshold")


class GateSetupError(Exception):
    """The gate cannot run: missing limits, model or fixture, or unusable scores."""


@dataclass(frozen=True)
class GateCheck:
    """One limit and whether the model met it."""

    metric: str
    value: float
    direction: str  # AT_MOST or AT_LEAST
    limit: float
    passed: bool


def require_limits(limits: GateParams) -> None:
    """Stop with a clear message when a limit is not set, before anything is loaded."""
    if limits.is_set:
        return
    missing = ", ".join(f"gate.{name}" for name, value in vars(limits).items() if value is None)
    raise GateSetupError(
        f"These limits are not set in params.yaml: {missing}. "
        "Run the gate with --measure to see the numbers, then set them."
    )


def check_limits(metrics: dict[str, float], limits: GateParams) -> list[GateCheck]:
    """Compare the metrics with every limit. Refuses to run when a limit is not set."""
    require_limits(limits)
    rules = (
        ("eer", AT_MOST, limits.max_eer),
        ("recall_spoof", AT_LEAST, limits.min_recall_spoof),
        ("recall_bonafide", AT_LEAST, limits.min_recall_bonafide),
    )
    checks = []
    for metric, direction, limit in rules:
        if limit is None:  # cannot happen after require_limits; keeps the types honest
            continue
        value = metrics[metric]
        passed = value <= limit if direction == AT_MOST else value >= limit
        checks.append(GateCheck(metric, value, direction, limit, passed))
    return checks


def score_gate_slice(model_dir: Path, fixture_dir: Path) -> tuple[BundleInfo, dict[str, Any]]:
    """Score the gate slice with the model folder. Returns its details and the metrics."""
    try:
        champion, _, info = load_bundle(model_dir)
    except BundleError as error:
        raise GateSetupError(
            f"{error} Create it with: python scripts/fetch_champion.py --dest {model_dir}"
        ) from error
    if not (fixture_dir / GATE_SPLIT_NAME).is_dir():
        raise GateSetupError(
            f"No gate slice in {fixture_dir}. Create it with: python scripts/export_gate_slice.py"
        )

    features, labels = load_split_features(fixture_dir, GATE_SPLIT_NAME, champion.feature_set)
    bonafide, spoof = int((labels == 0).sum()), int((labels == 1).sum())
    if bonafide == 0 or spoof == 0:
        raise GateSetupError(f"The gate slice needs both classes, found {bonafide} and {spoof}.")

    scores = np.asarray(score_spoof(champion.model, champion.model_family, features))
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise GateSetupError("The model gave scores that are missing, NaN or infinite.")

    # The model's own threshold decides spoof or bonafide, exactly as in production.
    prefixed = evaluate_scores(
        GATE_SPLIT_NAME, labels, scores, threshold=champion.decision_threshold
    )
    metrics = {name.removeprefix(f"{GATE_SPLIT_NAME}_"): value for name, value in prefixed.items()}
    return info, {"metrics": metrics, "clips": {"bonafide": bonafide, "spoof": spoof}}


def build_report(
    info: BundleInfo, scored: dict[str, Any], limits: GateParams, checks: list[GateCheck] | None
) -> dict[str, Any]:
    """The JSON report: model, metrics, limits, each check and the overall status."""
    if checks is None:
        status = "measured"
    else:
        status = "passed" if all(check.passed for check in checks) else "failed"
    return {
        "status": status,
        "run_id": info.run_id,
        "model_version": info.model_version,
        "model_family": info.model_family.value,
        "feature_set": info.feature_set.value,
        "clips": scored["clips"],
        "metrics": scored["metrics"],
        "limits": asdict(limits),
        "checks": [asdict(check) for check in checks or []],
    }


def format_report(report: dict[str, Any]) -> str:
    """Plain text summary for the console and the CI log."""
    clips = report["clips"]
    lines = [
        f"Model: {report['model_family']} on {report['feature_set']} "
        f"(run {report['run_id']}, registry version {report['model_version']})",
        f"Gate slice: {clips['bonafide'] + clips['spoof']} clips "
        f"({clips['bonafide']} bonafide, {clips['spoof']} spoof)",
        "",
    ]
    if report["status"] == "measured":
        metrics = report["metrics"]
        for name in ("eer", "recall_spoof", "recall_bonafide", *MEASURED_ONLY):
            lines.append(f"  {name:<20}{metrics[name]:.4f}")
        lines += ["", "Result: MEASURED only, no limits were checked."]
        return "\n".join(lines)
    for check in report["checks"]:
        sign = "<=" if check["direction"] == AT_MOST else ">="
        verdict = "PASS" if check["passed"] else "FAIL"
        lines.append(
            f"  {check['metric']:<20}{check['value']:.4f}   limit {sign} {check['limit']:.4f}   "
            f"{verdict}"
        )
    lines += ["", f"Result: {report['status'].upper()}"]
    return "\n".join(lines)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--fixture-dir", type=Path, default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--measure",
        action="store_true",
        help="print the numbers and write the report without checking any limit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the gate. Returns the exit code."""
    arguments = parse_arguments(argv)
    limits = load_params().gate
    try:
        if not arguments.measure:
            require_limits(limits)
        info, scored = score_gate_slice(arguments.model_dir, arguments.fixture_dir)
        checks = None if arguments.measure else check_limits(scored["metrics"], limits)
    except GateSetupError as error:
        print(f"The gate cannot run. {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN

    report = build_report(info, scored, limits, checks)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(format_report(report))
    return EXIT_LIMIT_BROKEN if report["status"] == "failed" else EXIT_PASSED


if __name__ == "__main__":
    sys.exit(main())
