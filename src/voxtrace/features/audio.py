"""Waveform loading and feature computation for a single clip.

These functions work on plain NumPy arrays, so the same code can be reused by the
inference API to preprocess uploaded audio exactly as it was done for training.
"""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from voxtrace.config import AudioParams, FeatureParams


def fit_to_length(waveform: np.ndarray, length: int) -> np.ndarray:
    """Crop a waveform to ``length`` samples, or repeat it until it is long enough."""
    if waveform.size == 0:
        raise ValueError("Cannot process an empty waveform.")
    if waveform.size >= length:
        return waveform[:length]
    repeats = int(np.ceil(length / waveform.size))
    return np.tile(waveform, repeats)[:length]


def load_fixed_length_waveform(path: Path | str, audio: AudioParams) -> np.ndarray:
    """Load an audio file as a mono float32 waveform of exactly ``audio.clip_samples``."""
    waveform, native_rate = sf.read(path, dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if native_rate != audio.sample_rate_hz:
        waveform = librosa.resample(waveform, orig_sr=native_rate, target_sr=audio.sample_rate_hz)
    return fit_to_length(waveform, audio.clip_samples)


def compute_mfcc_statistics(
    waveform: np.ndarray, audio: AudioParams, features: FeatureParams
) -> np.ndarray:
    """Return the mean and standard deviation of each MFCC over time.

    The result is one vector of ``2 * n_mfcc`` values: all means, then all standard
    deviations.
    """
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=audio.sample_rate_hz,
        n_mfcc=features.n_mfcc,
        n_fft=features.n_fft,
        hop_length=features.hop_length,
    )
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)


def compute_log_mel_spectrogram(
    waveform: np.ndarray, audio: AudioParams, features: FeatureParams
) -> np.ndarray:
    """Return a log-mel spectrogram in decibels with shape ``(n_mels, n_frames)``."""
    mel_power = librosa.feature.melspectrogram(
        y=waveform,
        sr=audio.sample_rate_hz,
        n_fft=features.n_fft,
        hop_length=features.hop_length,
        n_mels=features.n_mels,
    )
    log_mel: np.ndarray = librosa.power_to_db(mel_power).astype(np.float32)
    return log_mel
