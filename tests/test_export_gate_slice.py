"""Exporting the CI gate slice: right rows, right order, no audio, licence files present."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from voxtrace.config import load_params
from voxtrace.constants import FeatureSet
from voxtrace.features.store import load_split_features, save_split_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEV_CLIPS = 12  # 6 bonafide, 6 spoof; the gate takes 2 + 2 of them


def load_export_script() -> ModuleType:
    """Import scripts/export_gate_slice.py, which is a script and not part of the package."""
    spec = importlib.util.spec_from_file_location(
        "export_gate_slice", PROJECT_ROOT / "scripts" / "export_gate_slice.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def prepared(tmp_path: Path) -> tuple[Path, Path, pd.DataFrame]:
    """A manifest and matching features. Feature values equal the row number."""
    labels = np.array([0, 1] * (DEV_CLIPS // 2), dtype=np.int8)
    dev = pd.DataFrame(
        {
            "file_id": [f"LA_D_{index:04d}" for index in range(DEV_CLIPS)],
            "speaker_id": "LA_0001",
            "attack_id": ["-" if label == 0 else "A01" for label in labels],
            "label": ["bonafide" if label == 0 else "spoof" for label in labels],
            "split": "dev",
            "is_gate_slice": [index in (0, 1, 6, 7) for index in range(DEV_CLIPS)],
            "audio_path": "unused.flac",
        }
    )
    other = dev.assign(
        split="train", file_id=lambda frame: "T" + frame["file_id"], is_gate_slice=False
    )
    manifest = pd.concat([other, dev], ignore_index=True)  # dev rows do not start at row 0
    manifest_path = tmp_path / "manifest.parquet"
    manifest.to_parquet(manifest_path)

    features_dir = tmp_path / "features"
    row_values = np.arange(DEV_CLIPS, dtype=np.float32)
    save_split_features(
        features_dir,
        "dev",
        np.repeat(row_values[:, None], 4, axis=1),
        np.repeat(row_values[:, None, None], 6, axis=1).repeat(3, axis=2).astype(np.float16),
        labels,
    )
    return manifest_path, features_dir, dev


def test_export_keeps_only_gate_rows_in_order(
    prepared: tuple[Path, Path, pd.DataFrame], tmp_path: Path
) -> None:
    manifest_path, features_dir, _ = prepared
    script = load_export_script()
    output = tmp_path / "eval_gate"

    summary = script.export_gate_slice(manifest_path, features_dir, output, load_params())

    mfcc, labels = load_split_features(output, "gate", FeatureSet.MFCC_STATS)
    log_mel, _ = load_split_features(output, "gate", FeatureSet.LOG_MEL)
    assert summary["clips"] == {"bonafide": 2, "spoof": 2}
    assert mfcc[:, 0].tolist() == [0.0, 1.0, 6.0, 7.0]  # the gate rows, original order
    assert log_mel.shape == (4, 6, 3)
    assert labels.tolist() == [0, 1, 0, 1]
    assert pd.read_csv(output / "manifest.csv")["file_id"].tolist() == [
        "LA_D_0000",
        "LA_D_0001",
        "LA_D_0006",
        "LA_D_0007",
    ]


def test_export_writes_docs_and_no_audio(
    prepared: tuple[Path, Path, pd.DataFrame], tmp_path: Path
) -> None:
    manifest_path, features_dir, _ = prepared
    script = load_export_script()
    output = tmp_path / "eval_gate"

    script.export_gate_slice(manifest_path, features_dir, output, load_params())

    assert {path.suffix for path in output.rglob("*") if path.is_file()} == {
        ".npy",
        ".csv",
        ".md",
        ".txt",
    }
    readme = (output / "README.md").read_text(encoding="utf-8")
    licence = (output / "LICENSE.txt").read_text(encoding="utf-8")
    for text in (readme, licence):
        assert "10.7488/ds/2555" in text
        assert "ODC-By" in text
        assert "opendatacommons.org/licenses/by/1-0" in text
    assert readme.count("labels.npy") == 1


def test_export_removes_stale_files_from_an_older_export(
    prepared: tuple[Path, Path, pd.DataFrame], tmp_path: Path
) -> None:
    manifest_path, features_dir, _ = prepared
    script = load_export_script()
    output = tmp_path / "eval_gate"
    (output / "gate").mkdir(parents=True)
    (output / "gate" / "old_leftover.npy").write_bytes(b"x")

    script.export_gate_slice(manifest_path, features_dir, output, load_params())

    assert not (output / "gate" / "old_leftover.npy").exists()


def test_export_fails_when_features_and_manifest_differ(
    prepared: tuple[Path, Path, pd.DataFrame], tmp_path: Path
) -> None:
    manifest_path, features_dir, _ = prepared
    script = load_export_script()
    labels = np.load(features_dir / "dev" / "labels.npy")
    np.save(features_dir / "dev" / "labels.npy", labels[::-1].copy())  # same count, wrong order

    with pytest.raises(script.GateExportError, match="disagree"):
        script.export_gate_slice(manifest_path, features_dir, tmp_path / "out", load_params())


def test_export_fails_when_row_counts_differ(
    prepared: tuple[Path, Path, pd.DataFrame], tmp_path: Path
) -> None:
    manifest_path, features_dir, _ = prepared
    script = load_export_script()
    for name in ("mfcc_stats", "log_mel", "labels"):
        file = features_dir / "dev" / f"{name}.npy"
        np.save(file, np.load(file)[:-1])

    with pytest.raises(script.GateExportError, match="same run"):
        script.export_gate_slice(manifest_path, features_dir, tmp_path / "out", load_params())


def test_export_fails_without_a_gate_slice(
    prepared: tuple[Path, Path, pd.DataFrame], tmp_path: Path
) -> None:
    manifest_path, features_dir, _ = prepared
    script = load_export_script()
    manifest = pd.read_parquet(manifest_path).assign(is_gate_slice=False)
    manifest.to_parquet(manifest_path)

    with pytest.raises(script.GateExportError, match="gate slice"):
        script.export_gate_slice(manifest_path, features_dir, tmp_path / "out", load_params())
