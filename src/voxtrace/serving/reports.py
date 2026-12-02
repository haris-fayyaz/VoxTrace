"""Read the evaluation reports that the training pipeline writes to ``reports/``."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voxtrace.config import PATHS
from voxtrace.constants import ModelFamily


@dataclass(frozen=True)
class EvaluationReports:
    """The JSON reports of the last pipeline run. Missing files are left out."""

    champion: dict[str, Any] | None  # champion.json: dev and test metrics of the registered model
    training: dict[ModelFamily, dict[str, Any]]  # one report per trained model family
    validation: dict[str, Any] | None  # data_validation.json: clip counts of the dataset


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return report


def load_reports(reports_dir: Path) -> EvaluationReports:
    """Load every report found in ``reports_dir``."""
    training_dir = reports_dir / PATHS.training_reports_dir.name
    training = {}
    for family in ModelFamily:
        report = _read_json(training_dir / f"{family.value}.json")
        if report is not None:
            training[family] = report
    return EvaluationReports(
        champion=_read_json(reports_dir / PATHS.champion_report.name),
        training=training,
        validation=_read_json(reports_dir / PATHS.validation_report.name),
    )
