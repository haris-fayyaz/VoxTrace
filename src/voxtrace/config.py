"""Typed access to ``params.yaml`` and the fixed on-disk project layout."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

DEFAULT_PARAMS_FILE = Path("params.yaml")
PARAMS_FILE_ENV_VAR = "VOXTRACE_PARAMS_FILE"
ASVSPOOF_ROOT_ENV_VAR = "VOXTRACE_ASVSPOOF_ROOT"

T = TypeVar("T")


@dataclass(frozen=True)
class ProjectPaths:
    """Locations of pipeline inputs and outputs, relative to the repository root.

    These must stay in sync with the ``outs`` entries in ``dvc.yaml``.
    """

    full_manifest: Path = Path("data/interim/manifest_full.parquet")
    subset_audio_dir: Path = Path("data/raw/subset")
    subset_manifest: Path = Path("data/processed/manifest_subset.parquet")
    features_dir: Path = Path("data/features")
    validation_report: Path = Path("reports/data_validation.json")
    training_reports_dir: Path = Path("reports/training")
    champion_report: Path = Path("reports/champion.json")
    augmented_features_dir: Path = Path("data/features_aug")
    mic_features_dir: Path = Path("data/features_mic")
    challenger_reports_dir: Path = Path("reports/challengers")


PATHS = ProjectPaths()


@dataclass(frozen=True)
class SamplingParams:
    """How many clips per class to draw from each official partition."""

    train_per_class: int
    dev_per_class: int
    eval_per_class: int
    gate_slice_per_class: int

    def per_class(self, split: str) -> int:
        """Return the number of clips per class requested for ``split``."""
        return {
            "train": self.train_per_class,
            "dev": self.dev_per_class,
            "eval": self.eval_per_class,
        }[split]


@dataclass(frozen=True)
class AudioParams:
    """Waveform preprocessing settings."""

    sample_rate_hz: int
    clip_seconds: float

    @property
    def clip_samples(self) -> int:
        """Number of samples in one fixed-length clip."""
        return int(self.sample_rate_hz * self.clip_seconds)


@dataclass(frozen=True)
class FeatureParams:
    """Feature extraction settings."""

    n_mfcc: int
    n_mels: int
    n_fft: int
    hop_length: int


@dataclass(frozen=True)
class SvmParams:
    """Hyperparameters of the SVM baseline."""

    C: float
    kernel: str
    gamma: str


@dataclass(frozen=True)
class RandomForestParams:
    """Hyperparameters of the Random Forest baseline."""

    n_estimators: int
    max_depth: int | None
    min_samples_leaf: int


@dataclass(frozen=True)
class CnnParams:
    """Hyperparameters of the log-mel CNN."""

    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    early_stopping_patience: int
    dropout: float


@dataclass(frozen=True)
class GateParams:
    """Limits of the CI evaluation gate. ``None`` means the limit is not set yet."""

    max_eer: float | None
    min_recall_spoof: float | None
    min_recall_bonafide: float | None

    def __post_init__(self) -> None:
        """Reject values that are not rates, for example 8 typed instead of 0.08."""
        for name, value in vars(self).items():
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"gate.{name} must be between 0 and 1, got {value}.")

    @property
    def is_set(self) -> bool:
        """True when every limit has a value."""
        return all(value is not None for value in vars(self).values())


@dataclass(frozen=True)
class DriftParams:
    """Limits of the drift check on live traffic."""

    window_hours: int  # the check looks at requests of this many recent hours
    min_samples: int  # below this many requests the check reports "insufficient_data"
    psi_moderate: float  # PSI at or above this is a moderate shift (reported only)
    psi_significant: float  # PSI at or above this on any feature counts as drift
    ks_p_value: float  # a score KS test p-value below this counts as drift

    def __post_init__(self) -> None:
        """Reject values that cannot work, for example a window of zero hours."""
        if self.window_hours < 1:
            raise ValueError(f"drift.window_hours must be at least 1, got {self.window_hours}.")
        if self.min_samples < 2:
            raise ValueError(f"drift.min_samples must be at least 2, got {self.min_samples}.")
        if not 0.0 < self.psi_moderate <= self.psi_significant:
            raise ValueError("drift limits must satisfy 0 < psi_moderate <= psi_significant.")
        if not 0.0 < self.ks_p_value < 1.0:
            raise ValueError(f"drift.ks_p_value must be between 0 and 1, got {self.ks_p_value}.")


@dataclass(frozen=True)
class MlflowParams:
    """Experiment tracking and model registry names."""

    experiment_name: str
    registered_model_name: str
    champion_alias: str


@dataclass(frozen=True)
class Params:
    """Every parameter of the pipeline, loaded from ``params.yaml``."""

    seed: int
    sampling: SamplingParams
    audio: AudioParams
    features: FeatureParams
    svm: SvmParams
    random_forest: RandomForestParams
    cnn: CnnParams
    gate: GateParams
    drift: DriftParams
    mlflow: MlflowParams


def _build(section_type: type[T], values: dict[str, Any]) -> T:
    """Build a params dataclass, failing loudly on missing or unknown keys."""
    return section_type(**values)


def resolve_params_path() -> Path:
    """Return ``params.yaml``, or the file named by ``VOXTRACE_PARAMS_FILE`` if it is set."""
    return Path(os.environ.get(PARAMS_FILE_ENV_VAR, DEFAULT_PARAMS_FILE))


def load_params(path: Path | None = None) -> Params:
    """Load every pipeline parameter from the params file."""
    params_path = path or resolve_params_path()
    with params_path.open(encoding="utf-8") as file:
        raw: dict[str, Any] = yaml.safe_load(file)
    return Params(
        seed=raw["seed"],
        sampling=_build(SamplingParams, raw["sampling"]),
        audio=_build(AudioParams, raw["audio"]),
        features=_build(FeatureParams, raw["features"]),
        svm=_build(SvmParams, raw["svm"]),
        random_forest=_build(RandomForestParams, raw["random_forest"]),
        cnn=_build(CnnParams, raw["cnn"]),
        gate=_build(GateParams, raw["gate"]),
        drift=_build(DriftParams, raw["drift"]),
        mlflow=_build(MlflowParams, raw["mlflow"]),
    )


def resolve_asvspoof_root() -> Path:
    """Return the ASVspoof 2019 LA root folder from ``VOXTRACE_ASVSPOOF_ROOT``."""
    value = os.environ.get(ASVSPOOF_ROOT_ENV_VAR)
    if not value:
        raise OSError(
            f"Set the {ASVSPOOF_ROOT_ENV_VAR} environment variable to the folder that "
            "contains ASVspoof2019_LA_train, ASVspoof2019_LA_dev, ASVspoof2019_LA_eval "
            "and ASVspoof2019_LA_cm_protocols."
        )
    root = Path(value)
    if not root.is_dir():
        raise FileNotFoundError(f"{ASVSPOOF_ROOT_ENV_VAR} points to a missing folder: {root}")
    return root
