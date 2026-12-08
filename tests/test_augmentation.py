"""Augmentation keeps the clip length and the labels, and writes finite features."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from voxtrace.augmentation import (
    add_noise,
    augment_waveform,
    compress_mu_law,
    resolve_audio_path,
    write_augmented_split,
)
from voxtrace.config import load_params
from voxtrace.constants import FeatureSet
from voxtrace.features.store import load_split_features

SAMPLE_RATE = 16_000


def tone(seconds: float = 1.0) -> np.ndarray:
    return np.sin(np.linspace(0, 440 * seconds, int(SAMPLE_RATE * seconds))).astype(np.float32)


def test_augmentation_keeps_length_and_is_finite() -> None:
    wave = tone()
    for seed in range(5):
        out = augment_waveform(wave, SAMPLE_RATE, np.random.default_rng(seed))
        assert out.shape == wave.shape
        assert np.isfinite(out).all()


def test_noise_changes_the_waveform() -> None:
    wave = tone()
    assert not np.allclose(add_noise(wave, np.random.default_rng(1)), wave)


def test_mu_law_stays_within_the_original_peak() -> None:
    wave = np.linspace(-0.5, 0.5, 1000)
    out = compress_mu_law(wave)
    assert out.shape == wave.shape
    assert np.max(np.abs(out)) <= 0.5 + 1e-6


def test_missing_clip_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_audio_path(str(tmp_path / "missing.flac"))


def test_augmented_split_keeps_labels_and_order(tmp_path: Path) -> None:
    params = load_params()
    paths = []
    for index in range(3):
        path = tmp_path / f"clip{index}.wav"
        sf.write(path, tone(2.0) * (index + 1) / 3, SAMPLE_RATE)
        paths.append(str(path))
    clips = pd.DataFrame({"audio_path": paths})
    labels = np.array([0, 1, 1], dtype=np.int64)

    out_dir = tmp_path / "out"
    write_augmented_split(out_dir, "train", clips, labels, params, seed=0)

    features, saved_labels = load_split_features(out_dir, "train", FeatureSet.LOG_MEL)
    assert np.array_equal(saved_labels, labels)
    assert features.shape[0] == 3
    assert np.isfinite(features.astype(np.float32)).all()
