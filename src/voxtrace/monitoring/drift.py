"""Drift detection: compare recent live traffic with statistics saved at training time.

Two checks run on the requests of the last ``drift.window_hours``:

- PSI (population stability index) per audio feature. The feature is the shape of the
  recording's log-mel spectrogram: overall level, spread, low/mid/high band level and
  how much the loudness moves over time. PSI 0.1 is a moderate shift, 0.2 a significant one.
- A two-sample KS test of the live spoof scores against the dev-set scores.

The reference is written once by ``scripts/build_drift_reference.py`` to
``reports/drift_reference.json``. This module has no web or database code, so it is easy to
test. The API route only loads the reference, collects the recent rows and calls
:func:`compute_drift`.

Known limits, on purpose left visible:

- The dev set is half bonafide and half spoof. Live traffic can have another mix, which
  alone can shift the score distribution. The KS check therefore means "the scores look
  different from the dev set", not "the model got worse".
- PSI is noisy on small samples, which is why ``drift.min_samples`` exists. With no real drift,
  a simulation (5 bins, 6 features) gave a false alarm in about 1 check in 3 with 50 requests,
  1 in 40 with 100 and 1 in 100 with 200.
- The KS p-value is the classic large-sample (asymptotic) one, written with NumPy so the
  project needs no extra dependency. It equals ``scipy.stats.kstwobign.sf``.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from voxtrace.config import DriftParams

REFERENCE_VERSION = 1
N_BINS = 5  # quintiles of the reference. Fewer bins keep PSI stable on small live samples.
EPSILON = 1e-4  # keeps empty bins from giving log(0) in PSI
MAX_REFERENCE_SCORES = 2000  # size of the stored dev-score sample
MIN_MEL_BANDS = 3  # low, mid and high band need at least one mel band each

FEATURE_NAMES: tuple[str, ...] = (
    "mel_mean_db",  # overall level of the spectrogram, close to loudness
    "mel_std_db",  # spread of the spectrogram values
    "mel_low_db",  # mean level of the lowest third of the mel bands
    "mel_mid_db",  # mean level of the middle third
    "mel_high_db",  # mean level of the highest third
    "frame_energy_std_db",  # how much the energy changes from frame to frame
)

Status = Literal["stable", "drift_detected", "insufficient_data"]
Level = Literal["ok", "moderate", "significant"]


class DriftReferenceError(Exception):
    """Raised when the reference file is missing or does not look like a reference."""


def summarize_log_mel(log_mel: np.ndarray) -> np.ndarray:
    """Reduce log-mel spectrograms to one row of :data:`FEATURE_NAMES` values per clip.

    Accepts one spectrogram ``(n_mels, n_frames)`` or a batch ``(n, n_mels, n_frames)``.
    Returns an array of shape ``(n, len(FEATURE_NAMES))``.
    """
    values = np.asarray(log_mel, dtype=np.float64)
    if values.ndim == 2:
        values = values[None]
    if values.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D log-mel array, got {values.ndim} dimensions.")
    n_mels = values.shape[1]
    if n_mels < MIN_MEL_BANDS or values.shape[2] < 1:
        raise ValueError(f"Log-mel array has an unusable shape {values.shape}.")

    third = n_mels // 3
    whole = (1, 2)
    columns = [
        values.mean(axis=whole),
        values.std(axis=whole),
        values[:, :third, :].mean(axis=whole),
        values[:, third : 2 * third, :].mean(axis=whole),
        values[:, 2 * third :, :].mean(axis=whole),
        values.mean(axis=1).std(axis=1),  # per-frame energy, then its spread over time
    ]
    return np.stack(columns, axis=1)


def _bin_fractions(values: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
    """Share of ``values`` in each bin. The first and last bin are open-ended."""
    bins = np.searchsorted(inner_edges, values, side="right")
    counts = np.bincount(bins, minlength=inner_edges.size + 1)
    return counts / max(values.size, 1)


def psi(reference_fractions: np.ndarray, live_fractions: np.ndarray) -> float:
    """Population stability index of two binned distributions with the same bins."""
    expected = np.clip(reference_fractions, EPSILON, None)
    actual = np.clip(live_fractions, EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _kolmogorov_survival(z: float) -> float:
    """P(K > z) of the Kolmogorov distribution (the large-sample KS p-value)."""
    if z < 0.27:  # the series is not needed here, the p-value is practically 1
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * k * k * z * z)
        total += term if k % 2 == 1 else -term
        if term < 1e-12:
            break
    return min(1.0, max(0.0, 2.0 * total))


def ks_two_sample(reference: np.ndarray, sample: np.ndarray) -> tuple[float, float]:
    """Two-sample KS test. Returns the statistic D and the asymptotic p-value."""
    a = np.sort(np.asarray(reference, dtype=np.float64))
    b = np.sort(np.asarray(sample, dtype=np.float64))
    if a.size == 0 or b.size == 0:
        raise ValueError("Both samples need at least one value.")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    statistic = float(np.max(np.abs(cdf_a - cdf_b)))
    effective_n = a.size * b.size / (a.size + b.size)
    return statistic, _kolmogorov_survival(math.sqrt(effective_n) * statistic)


@dataclass(frozen=True)
class FeatureReference:
    """Training-time statistics of one feature."""

    name: str
    mean: float
    std: float
    inner_edges: tuple[float, ...]  # bin borders, from the reference quantiles
    fractions: tuple[float, ...]  # share of the reference in each bin (one more than edges)


@dataclass(frozen=True)
class DriftReference:
    """Everything the drift check needs from training time."""

    n_samples: int
    model_run_id: str | None
    features: tuple[FeatureReference, ...]
    scores: tuple[float, ...]  # sorted sample of the dev-set spoof scores
    n_scores: int  # how many dev scores the sample was drawn from

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form, written to ``reports/drift_reference.json``."""
        return {
            "version": REFERENCE_VERSION,
            "model_run_id": self.model_run_id,
            "n_samples": self.n_samples,
            "features": {
                item.name: {
                    "mean": item.mean,
                    "std": item.std,
                    "inner_edges": list(item.inner_edges),
                    "fractions": list(item.fractions),
                }
                for item in self.features
            },
            "scores": {"n_total": self.n_scores, "values": list(self.scores)},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DriftReference":
        """Rebuild a reference, failing with a clear message when it is malformed."""
        try:
            if raw["version"] != REFERENCE_VERSION:
                raise DriftReferenceError(f"Unsupported reference version {raw['version']}.")
            features = tuple(
                FeatureReference(
                    name=name,
                    mean=float(raw["features"][name]["mean"]),
                    std=float(raw["features"][name]["std"]),
                    inner_edges=tuple(float(x) for x in raw["features"][name]["inner_edges"]),
                    fractions=tuple(float(x) for x in raw["features"][name]["fractions"]),
                )
                for name in FEATURE_NAMES
            )
            reference = cls(
                n_samples=int(raw["n_samples"]),
                model_run_id=raw.get("model_run_id"),
                features=features,
                scores=tuple(float(x) for x in raw["scores"]["values"]),
                n_scores=int(raw["scores"]["n_total"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise DriftReferenceError(
                f"The drift reference is incomplete or invalid: {error}"
            ) from error
        for item in features:
            if len(item.fractions) != len(item.inner_edges) + 1:
                raise DriftReferenceError(
                    f"Feature {item.name} has bins and edges that do not match."
                )
        if not reference.scores:
            raise DriftReferenceError("The drift reference has no scores.")
        return reference


def build_reference(
    features: np.ndarray,
    scores: np.ndarray,
    *,
    model_run_id: str | None,
    seed: int,
) -> DriftReference:
    """Build the reference from the dev set.

    ``features`` has one :data:`FEATURE_NAMES` row per clip, ``scores`` one spoof score per clip.
    """
    matrix = np.asarray(features, dtype=np.float64)
    score_values = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected features of shape (n, {len(FEATURE_NAMES)}), got {matrix.shape}."
        )
    if matrix.shape[0] != score_values.size or matrix.shape[0] == 0:
        raise ValueError("Features and scores must have the same, non-zero number of clips.")
    if not (np.isfinite(matrix).all() and np.isfinite(score_values).all()):
        raise ValueError("The reference data contains NaN or infinite values.")

    quantiles = np.linspace(0.0, 1.0, N_BINS + 1)[1:-1]
    references = []
    for index, name in enumerate(FEATURE_NAMES):
        column = matrix[:, index]
        edges = np.unique(np.quantile(column, quantiles))
        references.append(
            FeatureReference(
                name=name,
                mean=float(column.mean()),
                std=float(column.std()),
                inner_edges=tuple(float(x) for x in edges),
                fractions=tuple(float(x) for x in _bin_fractions(column, edges)),
            )
        )

    if score_values.size > MAX_REFERENCE_SCORES:
        rng = np.random.default_rng(seed)
        sample = rng.choice(score_values, size=MAX_REFERENCE_SCORES, replace=False)
    else:
        sample = score_values
    return DriftReference(
        n_samples=int(matrix.shape[0]),
        model_run_id=model_run_id,
        features=tuple(references),
        scores=tuple(float(x) for x in np.sort(sample)),
        n_scores=int(score_values.size),
    )


def load_reference(path: Path) -> DriftReference:
    """Read ``drift_reference.json``."""
    if not path.is_file():
        raise DriftReferenceError(
            f"No drift reference at {path}. Create it with: python scripts/build_drift_reference.py"
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DriftReferenceError(f"{path} is not valid JSON: {error}") from error
    return DriftReference.from_dict(raw)


@dataclass(frozen=True)
class FeatureDrift:
    """PSI of one feature and how serious it is."""

    name: str
    psi: float
    level: Level


@dataclass(frozen=True)
class DriftResult:
    """Outcome of one drift check. The numbers are ``None`` when there is too little data."""

    status: Status
    samples: int
    min_samples: int
    features: tuple[FeatureDrift, ...]
    max_psi: float | None
    ks_statistic: float | None
    ks_p_value: float | None
    reasons: tuple[str, ...]  # plain-language list of what broke a limit


def _level(value: float, limits: DriftParams) -> Level:
    if value >= limits.psi_significant:
        return "significant"
    if value >= limits.psi_moderate:
        return "moderate"
    return "ok"


def compute_drift(
    reference: DriftReference,
    live_features: np.ndarray,
    live_scores: np.ndarray,
    limits: DriftParams,
) -> DriftResult:
    """Compare live requests with the reference.

    ``live_features`` has one :data:`FEATURE_NAMES` row per request and ``live_scores`` the
    mean spoof score of the same requests. Rows with NaN or infinite values are ignored.
    """
    matrix = np.asarray(live_features, dtype=np.float64)
    score_values = np.asarray(live_scores, dtype=np.float64)
    if matrix.size == 0 and score_values.size == 0:
        matrix = matrix.reshape(0, len(FEATURE_NAMES))
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected features of shape (n, {len(FEATURE_NAMES)}), got {matrix.shape}."
        )
    if matrix.shape[0] != score_values.size:
        raise ValueError("Features and scores must have the same number of requests.")

    keep = np.isfinite(matrix).all(axis=1) & np.isfinite(score_values)
    matrix, score_values = matrix[keep], score_values[keep]
    samples = int(matrix.shape[0])
    if samples < limits.min_samples:
        return DriftResult(
            status="insufficient_data",
            samples=samples,
            min_samples=limits.min_samples,
            features=(),
            max_psi=None,
            ks_statistic=None,
            ks_p_value=None,
            reasons=(f"only {samples} requests, at least {limits.min_samples} are needed",),
        )

    drifts = []
    for index, item in enumerate(reference.features):
        edges = np.asarray(item.inner_edges, dtype=np.float64)
        live = _bin_fractions(matrix[:, index], edges)
        value = psi(np.asarray(item.fractions, dtype=np.float64), live)
        drifts.append(FeatureDrift(item.name, value, _level(value, limits)))
    ks_statistic, ks_p_value = ks_two_sample(np.asarray(reference.scores), score_values)

    reasons = [
        f"PSI of {item.name} is {item.psi:.3f} (limit {limits.psi_significant})"
        for item in drifts
        if item.level == "significant"
    ]
    if ks_p_value < limits.ks_p_value:
        reasons.append(
            f"score KS test p-value is {ks_p_value:.4f} (limit {limits.ks_p_value}), "
            f"statistic {ks_statistic:.3f}"
        )
    return DriftResult(
        status="drift_detected" if reasons else "stable",
        samples=samples,
        min_samples=limits.min_samples,
        features=tuple(drifts),
        max_psi=max(item.psi for item in drifts),
        ks_statistic=ks_statistic,
        ks_p_value=ks_p_value,
        reasons=tuple(reasons),
    )
