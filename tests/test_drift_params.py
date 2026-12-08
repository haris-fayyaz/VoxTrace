"""The ``drift`` section of the params files: loads, and rejects values that cannot work."""

from pathlib import Path

import pytest

from voxtrace.config import DriftParams, load_params

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["params.yaml", "params.smoke.yaml"])
def test_params_files_have_a_drift_section(name: str) -> None:
    drift = load_params(PROJECT_ROOT / name).drift
    assert isinstance(drift, DriftParams)
    assert drift.psi_moderate == 0.1
    assert drift.psi_significant == 0.2


def test_the_real_min_samples_is_large_enough_to_avoid_false_alarms() -> None:
    """PSI on fewer than about 100 requests raised false alarms in a no-drift simulation."""
    assert load_params(PROJECT_ROOT / "params.yaml").drift.min_samples >= 100


@pytest.mark.parametrize(
    "overrides",
    [
        {"window_hours": 0},
        {"min_samples": 1},
        {"psi_moderate": 0.0},
        {"psi_moderate": 0.3},  # above psi_significant
        {"ks_p_value": 0.0},
        {"ks_p_value": 1.0},
    ],
)
def test_bad_drift_limits_are_rejected(overrides: dict[str, float]) -> None:
    values = {
        "window_hours": 24,
        "min_samples": 50,
        "psi_moderate": 0.1,
        "psi_significant": 0.2,
        "ks_p_value": 0.01,
    } | overrides
    with pytest.raises(ValueError):
        DriftParams(**values)  # type: ignore[arg-type]
