"""The ``gate`` section of the params files: loads, starts unset, and rejects bad values."""

from pathlib import Path

import pytest
import yaml

from voxtrace.config import GateParams, load_params

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["params.yaml", "params.smoke.yaml"])
def test_params_files_have_a_gate_section(name: str) -> None:
    gate = load_params(PROJECT_ROOT / name).gate
    assert isinstance(gate, GateParams)


def test_the_real_params_file_has_every_gate_limit_set() -> None:
    """CI runs the gate with this file. An unset limit would make every CI run fail."""
    assert load_params(PROJECT_ROOT / "params.yaml").gate.is_set


def test_gate_is_not_set_until_every_limit_has_a_value() -> None:
    assert not GateParams(None, None, None).is_set
    assert not GateParams(0.1, None, 0.9).is_set
    assert GateParams(0.1, 0.8, 0.9).is_set


def test_gate_limits_are_read_from_the_file(tmp_path: Path) -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text(encoding="utf-8"))
    raw["gate"] = {"max_eer": 0.08, "min_recall_spoof": 0.7, "min_recall_bonafide": 0.95}
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    gate = load_params(path).gate

    assert gate == GateParams(0.08, 0.7, 0.95)
    assert gate.is_set


@pytest.mark.parametrize("bad_value", [8.0, -0.1])
def test_gate_rejects_values_that_are_not_rates(bad_value: float) -> None:
    with pytest.raises(ValueError, match=r"gate\.max_eer"):
        GateParams(max_eer=bad_value, min_recall_spoof=None, min_recall_bonafide=None)


def test_gate_rejects_unknown_keys(tmp_path: Path) -> None:
    raw = yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text(encoding="utf-8"))
    raw["gate"]["max_err"] = 0.1  # typo
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(TypeError):
        load_params(path)
