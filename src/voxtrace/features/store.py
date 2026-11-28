"""Saving and loading extracted features.

Layout: ``data/features/<split>/{mfcc_stats,log_mel,labels}.npy``. Row ``i`` of every file
describes the same clip, in the order of that split's rows in the subset manifest.
"""

from pathlib import Path

import numpy as np

from voxtrace.constants import FeatureSet

LABELS_FILE_NAME = "labels.npy"


def _feature_file(features_dir: Path, split: str, feature_set: FeatureSet) -> Path:
    return features_dir / split / f"{feature_set.value}.npy"


def save_split_features(
    features_dir: Path,
    split: str,
    mfcc_stats: np.ndarray,
    log_mel: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Write all feature sets and the labels of one split."""
    (features_dir / split).mkdir(parents=True, exist_ok=True)
    np.save(_feature_file(features_dir, split, FeatureSet.MFCC_STATS), mfcc_stats)
    np.save(_feature_file(features_dir, split, FeatureSet.LOG_MEL), log_mel)
    np.save(features_dir / split / LABELS_FILE_NAME, labels)


def load_split_features(
    features_dir: Path, split: str, feature_set: FeatureSet
) -> tuple[np.ndarray, np.ndarray]:
    """Load one feature set and its labels (0 = bonafide, 1 = spoof)."""
    features = np.load(_feature_file(features_dir, split, feature_set))
    labels = np.load(features_dir / split / LABELS_FILE_NAME)
    if len(features) != len(labels):
        raise ValueError(f"Feature and label counts differ for split '{split}'.")
    return features, labels
