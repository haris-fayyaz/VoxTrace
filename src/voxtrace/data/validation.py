"""Stage 3: validate the subset before any training starts.

The checks catch corrupted or missing inputs and data leakage:

* schema and value checks on the manifest (Pandera),
* every audio file exists, is readable, and has the expected sample rate,
* no speaker or file appears in more than one split (speaker-disjoint splits),
* bonafide and spoof counts are equal in every split,
* the CI gate slice lives in the dev split and is balanced.

All problems are collected and reported together. The report is written before the stage
fails, so a failed run still leaves a readable explanation.

Run with ``python -m voxtrace.data.validation``.
"""

import itertools
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
import soundfile as sf

from voxtrace.config import PATHS, AudioParams, load_params
from voxtrace.constants import LABEL_BONAFIDE, LABEL_SPOOF, NO_ATTACK_MARKER, SPLITS
from voxtrace.logging_utils import configure_logging

logger = logging.getLogger(__name__)

MIN_CLIP_DURATION_SECONDS = 0.25
MAX_EXAMPLES_PER_PROBLEM = 5


class DataValidationError(Exception):
    """Raised when the subset fails one or more validation checks."""


def _attack_matches_label(frame: pd.DataFrame) -> bool:
    """Bonafide clips have no attack id, spoof clips always have one."""
    is_bonafide = frame["label"] == LABEL_BONAFIDE
    has_no_attack = frame["attack_id"] == NO_ATTACK_MARKER
    return bool((is_bonafide == has_no_attack).all())


SUBSET_SCHEMA = pa.DataFrameSchema(
    columns={
        "file_id": pa.Column(str, unique=True),
        "speaker_id": pa.Column(str),
        "attack_id": pa.Column(str),
        "label": pa.Column(str, pa.Check.isin([LABEL_BONAFIDE, LABEL_SPOOF])),
        "split": pa.Column(str, pa.Check.isin(list(SPLITS))),
        "is_gate_slice": pa.Column(bool),
        "audio_path": pa.Column(str, pa.Check.str_endswith(".flac")),
    },
    checks=pa.Check(
        _attack_matches_label,
        error="bonafide clips must have no attack id and spoof clips must have one",
    ),
    strict=True,
)


@dataclass
class ValidationReport:
    """Outcome of all validation checks."""

    errors: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """True when no check reported a problem."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the report."""
        return {"passed": self.passed, "errors": self.errors, "summary": self.summary}


def _examples(items: list[str]) -> str:
    shown = ", ".join(items[:MAX_EXAMPLES_PER_PROBLEM])
    extra = len(items) - MAX_EXAMPLES_PER_PROBLEM
    return shown + (f" (and {extra} more)" if extra > 0 else "")


def check_schema(subset: pd.DataFrame) -> list[str]:
    """Validate column types, allowed values and uniqueness."""
    try:
        SUBSET_SCHEMA.validate(subset, lazy=True)
    except pa.errors.SchemaErrors as error:
        return [
            f"schema: column '{row.column}' failed '{row.check}' ({row.failure_case})"
            for row in error.failure_cases.itertuples()
        ]
    return []


def check_split_leakage(subset: pd.DataFrame) -> list[str]:
    """Make sure no speaker or file is shared between two splits."""
    problems = []
    for first, second in itertools.combinations(SPLITS, 2):
        first_rows = subset[subset["split"] == first]
        second_rows = subset[subset["split"] == second]
        for column in ("speaker_id", "file_id"):
            shared = sorted(set(first_rows[column]) & set(second_rows[column]))
            if shared:
                problems.append(
                    f"leakage: {len(shared)} {column} value(s) appear in both "
                    f"'{first}' and '{second}': {_examples(shared)}"
                )
    return problems


def check_class_balance(subset: pd.DataFrame) -> list[str]:
    """Each split must hold the same number of bonafide and spoof clips."""
    problems = []
    for split in SPLITS:
        labels = subset.loc[subset["split"] == split, "label"]
        bonafide, spoof = (labels == LABEL_BONAFIDE).sum(), (labels == LABEL_SPOOF).sum()
        if bonafide != spoof or bonafide == 0:
            problems.append(f"balance: split '{split}' has {bonafide} bonafide and {spoof} spoof")
    return problems


def check_gate_slice(subset: pd.DataFrame) -> list[str]:
    """The CI gate slice must be non-empty, balanced and taken from the dev split only."""
    gate = subset[subset["is_gate_slice"]]
    if gate.empty:
        return ["gate slice: no clips are marked as gate slice"]

    problems = []
    if set(gate["split"]) != {"dev"}:
        problems.append("gate slice: clips must all belong to the dev split")
    if (gate["label"] == LABEL_BONAFIDE).sum() != (gate["label"] == LABEL_SPOOF).sum():
        problems.append("gate slice: bonafide and spoof counts differ")
    return problems


def check_audio_files(subset: pd.DataFrame, audio: AudioParams) -> list[str]:
    """Every file must exist, be readable, and have the expected sample rate and length."""
    missing, unreadable, wrong_rate, too_short = [], [], [], []
    for audio_path in subset["audio_path"]:
        path = Path(audio_path)
        if not path.is_file():
            missing.append(audio_path)
            continue
        try:
            info = sf.info(path)
        except RuntimeError:
            unreadable.append(audio_path)
            continue
        if info.samplerate != audio.sample_rate_hz:
            wrong_rate.append(f"{audio_path}@{info.samplerate}Hz")
        if info.duration < MIN_CLIP_DURATION_SECONDS:
            too_short.append(audio_path)

    problems = []
    for name, items in (
        ("missing file", missing),
        ("unreadable file", unreadable),
        (f"sample rate is not {audio.sample_rate_hz} Hz", wrong_rate),
        (f"clip shorter than {MIN_CLIP_DURATION_SECONDS}s", too_short),
    ):
        if items:
            problems.append(f"audio: {len(items)} {name}: {_examples(items)}")
    return problems


def summarise(subset: pd.DataFrame) -> dict[str, Any]:
    """Collect counts that make the report easy to read."""
    clips = {
        split: {
            label: int(((subset["split"] == split) & (subset["label"] == label)).sum())
            for label in (LABEL_BONAFIDE, LABEL_SPOOF)
        }
        for split in SPLITS
    }
    speakers = {
        split: int(subset.loc[subset["split"] == split, "speaker_id"].nunique()) for split in SPLITS
    }
    attacks = {
        split: sorted(
            set(
                subset.loc[
                    (subset["split"] == split) & (subset["label"] == LABEL_SPOOF), "attack_id"
                ]
            )
        )
        for split in SPLITS
    }
    return {
        "clips_per_split_and_label": clips,
        "speakers_per_split": speakers,
        "spoof_attacks_per_split": attacks,
        "gate_slice_clips": int(subset["is_gate_slice"].sum()),
    }


def validate_subset(subset: pd.DataFrame, audio: AudioParams) -> ValidationReport:
    """Run every check and return the combined report."""
    report = ValidationReport()
    report.errors += check_schema(subset)
    if report.errors:  # later checks assume a well-formed manifest
        return report

    report.errors += check_split_leakage(subset)
    report.errors += check_class_balance(subset)
    report.errors += check_gate_slice(subset)
    report.errors += check_audio_files(subset, audio)
    report.summary = summarise(subset)
    return report


def main() -> None:
    """Validate the subset, write the report, and fail the stage on any problem."""
    configure_logging()
    params = load_params()
    subset = pd.read_parquet(PATHS.subset_manifest)

    report = validate_subset(subset, params.audio)
    PATHS.validation_report.parent.mkdir(parents=True, exist_ok=True)
    PATHS.validation_report.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    if not report.passed:
        raise DataValidationError("\n".join(report.errors))
    logger.info("Validation passed. Report written to %s", PATHS.validation_report)


if __name__ == "__main__":
    main()
