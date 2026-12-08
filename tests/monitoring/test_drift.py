"""Drift logic: feature summaries, reference file, PSI, KS test and the final decision."""

import json
from pathlib import Path

import numpy as np
import pytest

from voxtrace.config import DriftParams
from voxtrace.monitoring.drift import (
    FEATURE_NAMES,
    DriftReference,
    DriftReferenceError,
    build_reference,
    compute_drift,
    ks_two_sample,
    load_reference,
    psi,
    summarize_log_mel,
)

LIMITS = DriftParams(
    window_hours=24, min_samples=50, psi_moderate=0.1, psi_significant=0.2, ks_p_value=0.01
)
N_FEATURES = len(FEATURE_NAMES)


def make_traffic(
    rng: np.random.Generator, count: int, *, level_shift: float = 0.0, score_shift: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Fake feature rows and scores. ``level_shift`` moves the overall level (like loudness)."""
    features = rng.normal(0.0, 1.0, size=(count, N_FEATURES))
    features[:, 0] += level_shift
    scores = rng.normal(0.0, 1.0, size=count) + score_shift
    return features, scores


@pytest.fixture
def reference() -> DriftReference:
    features, scores = make_traffic(np.random.default_rng(1), 4000)
    return build_reference(features, scores, model_run_id="run-1", seed=42)


# --- feature summary ----------------------------------------------------------------------


def test_summary_of_a_flat_spectrogram_is_its_level() -> None:
    flat = np.full((64, 126), -30.0)

    row = summarize_log_mel(flat)[0]

    assert row.shape == (N_FEATURES,)
    assert row[FEATURE_NAMES.index("mel_mean_db")] == pytest.approx(-30.0)
    assert row[FEATURE_NAMES.index("mel_std_db")] == pytest.approx(0.0)
    assert row[FEATURE_NAMES.index("frame_energy_std_db")] == pytest.approx(0.0)


def test_summary_separates_low_and_high_bands() -> None:
    spectrogram = np.zeros((60, 10))
    spectrogram[:20] = -10.0  # low third
    spectrogram[40:] = -50.0  # high third

    row = summarize_log_mel(spectrogram)[0]

    assert row[FEATURE_NAMES.index("mel_low_db")] == pytest.approx(-10.0)
    assert row[FEATURE_NAMES.index("mel_mid_db")] == pytest.approx(0.0)
    assert row[FEATURE_NAMES.index("mel_high_db")] == pytest.approx(-50.0)


def test_summary_accepts_a_batch_and_float16() -> None:
    batch = np.zeros((7, 64, 20), dtype=np.float16)
    assert summarize_log_mel(batch).shape == (7, N_FEATURES)


@pytest.mark.parametrize("bad_shape", [(10,), (2, 2, 20), (1, 64, 0)])
def test_summary_rejects_unusable_shapes(bad_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        summarize_log_mel(np.zeros(bad_shape))


# --- PSI and KS ---------------------------------------------------------------------------


def test_psi_is_zero_for_equal_distributions_and_large_for_different_ones() -> None:
    same = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    shifted = np.array([0.6, 0.2, 0.1, 0.05, 0.05])

    assert psi(same, same) == pytest.approx(0.0)
    assert psi(same, shifted) > 0.2


def test_psi_survives_empty_bins() -> None:
    value = psi(np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5]))
    assert np.isfinite(value)


def test_ks_of_fully_separated_samples_is_one() -> None:
    statistic, p_value = ks_two_sample(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))

    assert statistic == pytest.approx(1.0)
    assert p_value < 0.5


def test_ks_p_value_is_high_for_one_distribution_and_low_for_two() -> None:
    rng = np.random.default_rng(3)
    base = rng.normal(0, 1, 2000)

    _, p_same = ks_two_sample(base, rng.normal(0, 1, 500))
    _, p_shifted = ks_two_sample(base, rng.normal(0.5, 1, 500))

    assert p_same > 0.01
    assert p_shifted < 1e-6


def test_ks_needs_data() -> None:
    with pytest.raises(ValueError):
        ks_two_sample(np.array([]), np.array([1.0]))


# --- reference file -----------------------------------------------------------------------


def test_reference_round_trips_through_json(tmp_path: Path, reference: DriftReference) -> None:
    path = tmp_path / "drift_reference.json"
    path.write_text(json.dumps(reference.to_dict()), encoding="utf-8")

    loaded = load_reference(path)

    assert loaded == reference
    assert loaded.model_run_id == "run-1"
    assert len(loaded.scores) == 2000  # the 4000 dev scores are cut to the stored sample
    assert loaded.n_scores == 4000
    assert all(abs(sum(item.fractions) - 1.0) < 1e-9 for item in loaded.features)


def test_missing_or_broken_reference_gives_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(DriftReferenceError, match="build_drift_reference"):
        load_reference(tmp_path / "nope.json")

    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"version": 1}), encoding="utf-8")
    with pytest.raises(DriftReferenceError):
        load_reference(broken)

    broken.write_text("not json", encoding="utf-8")
    with pytest.raises(DriftReferenceError):
        load_reference(broken)


def test_build_reference_rejects_bad_input() -> None:
    features = np.zeros((10, N_FEATURES))
    with pytest.raises(ValueError):
        build_reference(features, np.zeros(9), model_run_id=None, seed=1)
    with pytest.raises(ValueError):
        build_reference(np.zeros((10, 3)), np.zeros(10), model_run_id=None, seed=1)
    features[0, 0] = np.nan
    with pytest.raises(ValueError):
        build_reference(features, np.zeros(10), model_run_id=None, seed=1)


# --- the decision -------------------------------------------------------------------------


def test_traffic_like_the_reference_is_stable(reference: DriftReference) -> None:
    features, scores = make_traffic(np.random.default_rng(2), 400)

    result = compute_drift(reference, features, scores, LIMITS)

    assert result.status == "stable"
    assert result.reasons == ()
    assert result.samples == 400
    assert result.max_psi is not None and result.max_psi < LIMITS.psi_significant
    assert [item.name for item in result.features] == list(FEATURE_NAMES)


def test_a_loudness_shift_is_reported_as_drift_on_that_feature(reference: DriftReference) -> None:
    features, scores = make_traffic(np.random.default_rng(2), 400, level_shift=2.0)

    result = compute_drift(reference, features, scores, LIMITS)

    assert result.status == "drift_detected"
    levels = {item.name: item.level for item in result.features}
    assert levels["mel_mean_db"] == "significant"
    assert levels["mel_std_db"] == "ok"
    assert any("mel_mean_db" in reason for reason in result.reasons)


def test_a_score_shift_alone_is_drift_through_the_ks_test(reference: DriftReference) -> None:
    features, scores = make_traffic(np.random.default_rng(2), 400, score_shift=1.0)

    result = compute_drift(reference, features, scores, LIMITS)

    assert result.status == "drift_detected"
    assert result.ks_p_value is not None and result.ks_p_value < LIMITS.ks_p_value
    assert any("KS" in reason for reason in result.reasons)


def test_too_few_requests_give_insufficient_data_not_an_alarm(reference: DriftReference) -> None:
    features, scores = make_traffic(np.random.default_rng(2), 10, level_shift=5.0)

    result = compute_drift(reference, features, scores, LIMITS)

    assert result.status == "insufficient_data"
    assert result.samples == 10
    assert result.max_psi is None and result.ks_p_value is None


def test_no_requests_at_all_is_insufficient_data(reference: DriftReference) -> None:
    result = compute_drift(reference, np.empty((0, N_FEATURES)), np.empty(0), LIMITS)

    assert result.status == "insufficient_data"
    assert result.samples == 0


def test_non_finite_rows_are_ignored(reference: DriftReference) -> None:
    features, scores = make_traffic(np.random.default_rng(2), 100)
    features[:60, 1] = np.nan  # 60 bad rows leave 40, below the minimum of 50

    result = compute_drift(reference, features, scores, LIMITS)

    assert result.samples == 40
    assert result.status == "insufficient_data"


def test_mismatched_inputs_are_rejected(reference: DriftReference) -> None:
    with pytest.raises(ValueError):
        compute_drift(reference, np.zeros((5, 2)), np.zeros(5), LIMITS)
    with pytest.raises(ValueError):
        compute_drift(reference, np.zeros((5, N_FEATURES)), np.zeros(4), LIMITS)
