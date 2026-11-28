"""Stage 4: extract features once so every model trains on identical inputs.

Two feature sets are produced for every clip:

* ``mfcc_stats``: mean and standard deviation of MFCCs (flat vector, for SVM and Random Forest),
* ``log_mel``: log-mel spectrogram stored as float16 to save space (for the CNN).

Run with ``python -m voxtrace.features.extraction``.
"""

import logging

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from voxtrace.config import PATHS, AudioParams, FeatureParams, load_params
from voxtrace.constants import LABEL_TO_INT, SPLITS
from voxtrace.features.audio import (
    compute_log_mel_spectrogram,
    compute_mfcc_statistics,
    load_fixed_length_waveform,
)
from voxtrace.features.store import save_split_features
from voxtrace.logging_utils import configure_logging

logger = logging.getLogger(__name__)


def extract_clip_features(
    audio_path: str, audio: AudioParams, features: FeatureParams
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(mfcc_stats, log_mel)`` for one clip."""
    waveform = load_fixed_length_waveform(audio_path, audio)
    mfcc_stats = compute_mfcc_statistics(waveform, audio, features)
    log_mel = compute_log_mel_spectrogram(waveform, audio, features).astype(np.float16)
    return mfcc_stats, log_mel


def extract_split_features(
    split_clips: pd.DataFrame, audio: AudioParams, features: FeatureParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract features for every clip of one split, using all CPU cores."""
    results = Parallel(n_jobs=-1)(
        delayed(extract_clip_features)(audio_path, audio, features)
        for audio_path in split_clips["audio_path"]
    )
    mfcc_stats = np.stack([mfcc for mfcc, _ in results])
    log_mel = np.stack([mel for _, mel in results])
    labels = split_clips["label"].map(LABEL_TO_INT).to_numpy(dtype=np.int8)
    return mfcc_stats, log_mel, labels


def main() -> None:
    """Extract and save features for all splits."""
    configure_logging()
    params = load_params()
    subset = pd.read_parquet(PATHS.subset_manifest)

    for split in SPLITS:
        split_clips = subset[subset["split"] == split]
        logger.info("Extracting features for %d '%s' clips", len(split_clips), split)
        mfcc_stats, log_mel, labels = extract_split_features(
            split_clips, params.audio, params.features
        )
        save_split_features(PATHS.features_dir, split, mfcc_stats, log_mel, labels)
        logger.info("Saved '%s': mfcc_stats %s, log_mel %s", split, mfcc_stats.shape, log_mel.shape)


if __name__ == "__main__":
    main()
