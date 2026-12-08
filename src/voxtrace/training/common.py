"""Helpers shared by all training scripts: data loading, seeding and run documentation."""

import random
import warnings
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.data.pandas_dataset import from_pandas

from voxtrace.config import PATHS, Params, resolve_params_path
from voxtrace.constants import DATASET_NAME, FeatureSet, ModelFamily
from voxtrace.data.manifest import fingerprint_clip_set
from voxtrace.features.store import load_split_features

MODEL_SUMMARIES: dict[ModelFamily, str] = {
    ModelFamily.SVM: "Support Vector Machine with a standardised input and an RBF kernel.",
    ModelFamily.RANDOM_FOREST: "Random Forest of decision trees.",
    ModelFamily.CNN: "Convolutional network with four conv blocks and global average pooling.",
}


@dataclass(frozen=True)
class SplitData:
    """Features, labels and manifest rows of one split, all in the same order."""

    name: str
    features: np.ndarray
    labels: np.ndarray
    clips: pd.DataFrame


@dataclass(frozen=True)
class TrainingData:
    """The splits a training script needs. The eval split is deliberately absent."""

    feature_set: FeatureSet
    train: SplitData
    dev: SplitData


def _load_split(
    split: str, feature_set: FeatureSet, subset: pd.DataFrame, features_dir: Path
) -> SplitData:
    features, labels = load_split_features(features_dir, split, feature_set)
    features, labels = load_split_features(features_dir, split, feature_set)
    clips = subset[subset["split"] == split].reset_index(drop=True)
    if len(clips) != len(labels):
        raise ValueError(f"Manifest and features disagree on the size of split '{split}'.")
    return SplitData(name=split, features=features, labels=labels, clips=clips)


def load_training_data(
    feature_set: FeatureSet, train_features_dir: Path | None = None
) -> TrainingData:
    """Load the train and dev splits. The eval split is only used after model selection.

    ``train_features_dir`` lets the challenger train on augmented clips. Dev always comes
    from the original features, so the comparison stays fair.
    """
    subset = pd.read_parquet(PATHS.subset_manifest)
    return TrainingData(
        feature_set=feature_set,
        train=_load_split("train", feature_set, subset, train_features_dir or PATHS.features_dir),
        dev=_load_split("dev", feature_set, subset, PATHS.features_dir),
    )


def set_global_seed(seed: int) -> None:
    """Seed every random number generator so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_run_description(params: Params, family: ModelFamily, feature_set: FeatureSet) -> str:
    """Markdown shown at the top of the run page in the MLflow UI."""
    if feature_set is FeatureSet.MFCC_STATS:
        input_text = (
            f"{2 * params.features.n_mfcc} features per clip: the mean and standard deviation "
            f"of {params.features.n_mfcc} MFCCs"
        )
    else:
        frames = 1 + params.audio.clip_samples // params.features.hop_length
        input_text = f"log-mel spectrogram of {params.features.n_mels} bands x {frames} frames"

    return (
        f"### {family.value} on {feature_set.value}\n"
        f"- **Task:** detect whether speech is bonafide (human) or spoof (AI-generated or "
        f"manipulated), {DATASET_NAME}\n"
        f"- **Model:** {MODEL_SUMMARIES[family]}\n"
        f"- **Input:** {input_text}, for {params.audio.clip_seconds:g} s clips at "
        f"{params.audio.sample_rate_hz} Hz\n"
        f"- **Training data:** balanced subset, classes weighted equally\n"
        f"- **Model selection metric:** `dev_eer` (equal error rate on dev, lower is better)\n"
        f"- **Test metrics:** only computed for the selected champion model"
    )


def log_shared_parameters(params: Params, data: TrainingData, family: ModelFamily) -> None:
    """Log the settings every run shares, so runs can be compared side by side."""
    all_clips = pd.concat([data.train.clips, data.dev.clips])
    shared_parameters: dict[str, str | int | float] = {
        "model.family": family.value,
        "seed": params.seed,
        "dataset.name": DATASET_NAME,
        "dataset.clip_set_fingerprint": fingerprint_clip_set(all_clips),
        "dataset.train_clips": len(data.train.clips),
        "dataset.dev_clips": len(data.dev.clips),
        "audio.sample_rate_hz": params.audio.sample_rate_hz,
        "audio.clip_seconds": params.audio.clip_seconds,
        "features.set": data.feature_set.value,
    }
    if data.feature_set is FeatureSet.MFCC_STATS:
        shared_parameters["features.n_mfcc"] = params.features.n_mfcc
    else:
        shared_parameters["features.n_mels"] = params.features.n_mels
        shared_parameters["features.n_fft"] = params.features.n_fft
        shared_parameters["features.hop_length"] = params.features.hop_length
    mlflow.log_params(shared_parameters)

    for split_data in (data.train, data.dev):
        with warnings.catch_warnings():
            # MLflow warns that a local file path could be several source types. Harmless here.
            warnings.filterwarnings("ignore", category=UserWarning, module="mlflow.data")
            dataset = from_pandas(
                split_data.clips,
                source=str(PATHS.subset_manifest),
                name=f"{DATASET_NAME}-{split_data.name}",
            )
        mlflow.log_input(dataset, context=split_data.name)
    mlflow.log_artifact(str(resolve_params_path()), artifact_path="config")
