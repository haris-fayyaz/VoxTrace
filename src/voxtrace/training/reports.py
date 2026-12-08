"""Small JSON summary written by each training script.

DVC tracks these files as metrics. The registry stage reads the champion reports, and the
promotion stage reads the challenger reports. The two folders are kept apart on purpose.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from voxtrace.config import PATHS
from voxtrace.constants import FeatureSet, ModelFamily


@dataclass(frozen=True)
class TrainingReport:
    """What the registry or promotion stage needs to know about one finished training run."""

    run_id: str
    model_family: ModelFamily
    feature_set: FeatureSet
    decision_threshold: float
    dev_metrics: dict[str, float]


def report_path(model_family: ModelFamily, directory: Path | None = None) -> Path:
    """Location of the report of one model family in ``directory``."""
    return (directory or PATHS.training_reports_dir) / f"{model_family.value}.json"


def write_training_report(report: TrainingReport, directory: Path | None = None) -> None:
    """Save a training report as JSON."""
    path = report_path(report.model_family, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


def read_training_reports(directory: Path | None = None) -> list[TrainingReport]:
    """Read the reports of all model families that have been trained in ``directory``."""
    reports = []
    for family in ModelFamily:
        path = report_path(family, directory)
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        reports.append(
            TrainingReport(
                run_id=raw["run_id"],
                model_family=ModelFamily(raw["model_family"]),
                feature_set=FeatureSet(raw["feature_set"]),
                decision_threshold=raw["decision_threshold"],
                dev_metrics=raw["dev_metrics"],
            )
        )
    return reports
