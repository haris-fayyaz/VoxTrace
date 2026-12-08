"""The evaluation gate: passes a good model, fails a bad one, never passes by accident."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import mlflow.sklearn
import numpy as np
import pytest
import yaml
from sklearn.svm import SVC

from voxtrace.features.store import save_split_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLIPS_PER_CLASS = 30
SMALL_LIMITS = {"max_eer": 0.1, "min_recall_spoof": 0.9, "min_recall_bonafide": 0.9}


def load_script(name: str) -> ModuleType:
    """Import a file from scripts/, which is not part of the package."""
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_features(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two well separated classes: bonafide around -1, spoof around +1."""
    rng = np.random.default_rng(seed)
    labels = np.array([0] * CLIPS_PER_CLASS + [1] * CLIPS_PER_CLASS, dtype=np.int8)
    centres = np.where(labels == 1, 1.0, -1.0)[:, None]
    return centres + rng.normal(0, 0.3, size=(len(labels), 4)), labels


def write_model_folder(folder: Path) -> None:
    """A model folder like the one scripts/fetch_champion.py makes: bundle.json and model/."""
    features, labels = make_features(seed=1)
    mlflow.sklearn.save_model(SVC(kernel="linear").fit(features, labels), str(folder / "model"))
    (folder / "bundle.json").write_text(
        json.dumps(
            {
                "run_id": "abc123",
                "model_version": "7",
                "model_family": "svm",
                "feature_set": "mfcc_stats",
                "decision_threshold": 0.0,
                "from_alias": True,
                "mlflow_web_url": None,
                "experiment_id": None,
            }
        ),
        encoding="utf-8",
    )


def write_fixture(folder: Path, flip_labels: bool = False) -> None:
    """A gate slice folder with the same layout as eval_gate/."""
    features, labels = make_features(seed=2)
    if flip_labels:
        labels = 1 - labels
    save_split_features(folder, "gate", features, np.zeros((len(labels), 2, 2), np.float16), labels)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A model folder, a gate slice and a params file whose limits are set."""
    write_model_folder(tmp_path / "model")
    write_fixture(tmp_path / "eval_gate")
    write_params(tmp_path / "params.yaml", SMALL_LIMITS, monkeypatch)
    return tmp_path


def write_params(
    path: Path, limits: dict[str, float | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copy params.yaml with the given gate limits and make the gate read the copy."""
    raw = yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text(encoding="utf-8"))
    raw["gate"] = limits
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("VOXTRACE_PARAMS_FILE", str(path))


def run_gate(workspace: Path, *extra: str) -> int:
    script = load_script("eval_gate")
    return int(
        script.main(
            [
                "--model-dir", str(workspace / "model"),
                "--fixture-dir", str(workspace / "eval_gate"),
                "--report", str(workspace / "gate.json"),
                *extra,
            ]
        )
    )  # fmt: skip


def read_report(workspace: Path) -> dict[str, object]:
    report: dict[str, object] = json.loads((workspace / "gate.json").read_text(encoding="utf-8"))
    return report


def test_good_model_passes(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_gate(workspace) == 0

    report = read_report(workspace)
    assert report["status"] == "passed"
    assert report["run_id"] == "abc123"
    assert [check["passed"] for check in report["checks"]] == [True, True, True]
    assert "Result: PASSED" in capsys.readouterr().out


def test_wrong_predictions_fail_every_limit(workspace: Path) -> None:
    write_fixture(workspace / "eval_gate", flip_labels=True)  # labels now disagree with features

    assert run_gate(workspace) == 1

    report = read_report(workspace)
    assert report["status"] == "failed"
    assert [check["passed"] for check in report["checks"]] == [False, False, False]


def test_the_models_own_threshold_is_used(workspace: Path) -> None:
    """EER does not depend on the threshold, recall does. An extreme threshold must fail recall."""
    bundle_file = workspace / "model" / "bundle.json"
    bundle = json.loads(bundle_file.read_text(encoding="utf-8"))
    bundle["decision_threshold"] = 100.0  # nothing is called spoof
    bundle_file.write_text(json.dumps(bundle), encoding="utf-8")

    assert run_gate(workspace) == 1

    checks = {c["metric"]: c["passed"] for c in read_report(workspace)["checks"]}
    assert checks == {"eer": True, "recall_spoof": False, "recall_bonafide": True}


def test_unset_limits_stop_the_gate(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    unset = {"max_eer": 0.1, "min_recall_spoof": None, "min_recall_bonafide": None}
    write_params(workspace / "params.yaml", unset, monkeypatch)

    assert run_gate(workspace) == 2

    error = capsys.readouterr().err
    assert "gate.min_recall_spoof" in error
    assert "gate.min_recall_bonafide" in error
    assert "--measure" in error
    assert not (workspace / "gate.json").exists()  # no report, so nothing can look like a pass


def test_measure_mode_needs_no_limits(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    all_unset = {"max_eer": None, "min_recall_spoof": None, "min_recall_bonafide": None}
    write_params(workspace / "params.yaml", all_unset, monkeypatch)

    assert run_gate(workspace, "--measure") == 0

    report = read_report(workspace)
    assert report["status"] == "measured"
    assert report["checks"] == []
    assert set(report["metrics"]) >= {"eer", "recall_spoof", "recall_bonafide", "roc_auc"}


def test_missing_gate_slice_stops_the_gate(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (workspace / "eval_gate" / "gate" / "labels.npy").unlink()
    for file in (workspace / "eval_gate" / "gate").iterdir():
        file.unlink()
    (workspace / "eval_gate" / "gate").rmdir()

    assert run_gate(workspace) == 2
    assert "export_gate_slice.py" in capsys.readouterr().err


def test_missing_model_stops_the_gate(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (workspace / "model" / "bundle.json").unlink()

    assert run_gate(workspace) == 2
    assert "fetch_champion.py" in capsys.readouterr().err


def test_gate_slice_with_one_class_stops_the_gate(workspace: Path) -> None:
    features, _ = make_features(seed=2)
    one_class = np.zeros(len(features), dtype=np.int8)
    save_split_features(
        workspace / "eval_gate",
        "gate",
        features,
        np.zeros((len(features), 2, 2), np.float16),
        one_class,
    )

    assert run_gate(workspace) == 2


def test_gate_and_export_script_agree_on_the_fixture_layout() -> None:
    gate, export = load_script("eval_gate"), load_script("export_gate_slice")
    assert gate.GATE_SPLIT_NAME == export.GATE_SPLIT_NAME
    assert gate.DEFAULT_FIXTURE_DIR == export.DEFAULT_OUTPUT_DIR
