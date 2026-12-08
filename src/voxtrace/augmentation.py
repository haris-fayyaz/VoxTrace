"""Training-time augmentation: noise, room reverb, telephone band-limiting and codec compression.

The challenger is trained on augmented copies of the training clips. A second augmented copy
of the eval clips, made with other random draws, is the held-out "microphone" set. Labels never
change. Both sets come from the same recipe, so the held-out set shows how well the model handles
that recipe. It does not prove the model works on real microphones.

Run with ``python -m voxtrace.augmentation``.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal

from voxtrace.config import PATHS, Params, load_params
from voxtrace.constants import FeatureSet
from voxtrace.features.audio import (
    compute_log_mel_spectrogram,
    compute_mfcc_statistics,
    load_fixed_length_waveform,
)
from voxtrace.features.store import load_split_features, save_split_features
from voxtrace.logging_utils import configure_logging

logger = logging.getLogger(__name__)

TRAIN_SPLIT = "train"
EVAL_SPLIT = "eval"
HELD_OUT_SEED_OFFSET = 1_000  # the held-out copy uses other random draws than the training copy
EFFECT_PROBABILITY = 0.5  # each effect is applied to about half of the clips
NOISE_SNR_DB = (5.0, 30.0)
REVERB_SECONDS = 0.3
REVERB_DECAY = 6.0  # larger values make the simulated room sound drier
TELEPHONE_BAND_HZ = (300.0, 3400.0)
MU_LAW_MU = 255.0  # 8-bit mu-law, as in telephone networks


def add_noise(waveform: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add white noise at a random signal-to-noise ratio."""
    snr_db = rng.uniform(*NOISE_SNR_DB)
    signal_power = float(np.mean(waveform**2)) + 1e-12
    noise = rng.standard_normal(waveform.shape)
    noise_power = float(np.mean(noise**2)) + 1e-12
    scale = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
    noisy: np.ndarray = waveform + scale * noise
    return noisy


def add_reverb(waveform: np.ndarray, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    """Convolve with a random decaying impulse response, a rough model of a small room."""
    length = int(REVERB_SECONDS * sample_rate)
    t = np.arange(length) / sample_rate
    impulse = rng.standard_normal(length) * np.exp(-REVERB_DECAY * t / REVERB_SECONDS)
    impulse[0] = 1.0  # keep the direct sound
    convolved: np.ndarray = scipy_signal.fftconvolve(waveform, impulse)
    wet = convolved[: waveform.size]
    peak_in = float(np.max(np.abs(waveform))) + 1e-12
    peak_out = float(np.max(np.abs(wet))) + 1e-12
    scaled: np.ndarray = wet * (peak_in / peak_out)
    return scaled


def band_limit_telephone(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Keep only the telephone band, about 300 Hz to 3.4 kHz."""
    sos = scipy_signal.butter(4, TELEPHONE_BAND_HZ, btype="bandpass", fs=sample_rate, output="sos")
    filtered: np.ndarray = scipy_signal.sosfiltfilt(sos, waveform)
    return filtered


def compress_mu_law(waveform: np.ndarray) -> np.ndarray:
    """Quantise with 8-bit mu-law, which adds the distortion of a codec."""
    peak = float(np.max(np.abs(waveform))) + 1e-12
    x = np.clip(waveform / peak, -1.0, 1.0)
    companded = np.sign(x) * np.log1p(MU_LAW_MU * np.abs(x)) / np.log1p(MU_LAW_MU)
    quantised = np.round((companded + 1.0) / 2.0 * 255.0) / 255.0 * 2.0 - 1.0
    expanded = np.sign(quantised) * ((1.0 + MU_LAW_MU) ** np.abs(quantised) - 1.0) / MU_LAW_MU
    result: np.ndarray = expanded * peak
    return result


def augment_waveform(
    waveform: np.ndarray, sample_rate: int, rng: np.random.Generator
) -> np.ndarray:
    """Apply each effect to about half of the clips. The length never changes."""
    augmented = waveform
    if rng.random() < EFFECT_PROBABILITY:
        augmented = add_noise(augmented, rng)
    if rng.random() < EFFECT_PROBABILITY:
        augmented = add_reverb(augmented, sample_rate, rng)
    if rng.random() < EFFECT_PROBABILITY:
        augmented = band_limit_telephone(augmented, sample_rate)
    if rng.random() < EFFECT_PROBABILITY:
        augmented = compress_mu_law(augmented)
    return augmented.astype(np.float32)


def resolve_audio_path(audio_path: str) -> Path:
    """Find a clip listed in the manifest. Tries the path as written, then the subset folder."""
    as_written = Path(audio_path)
    in_subset = PATHS.subset_audio_dir / as_written.name
    for candidate in (as_written, in_subset):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Audio clip not found: {audio_path} (also looked in {PATHS.subset_audio_dir})."
    )


def write_augmented_split(
    features_dir: Path,
    split: str,
    clips: pd.DataFrame,
    labels: np.ndarray,
    params: Params,
    seed: int,
) -> None:
    """Augment every clip of one split and save the features with the unchanged labels.

    ``clips`` and ``labels`` must be in the same order: the order of the split in the manifest.
    """
    if len(clips) != len(labels):
        raise ValueError(f"Split '{split}' has {len(clips)} clips but {len(labels)} labels.")
    rng = np.random.default_rng(seed)
    mfcc_rows: list[np.ndarray] = []
    mel_rows: list[np.ndarray] = []
    for audio_path in clips["audio_path"]:
        waveform = load_fixed_length_waveform(resolve_audio_path(str(audio_path)), params.audio)
        augmented = augment_waveform(waveform, params.audio.sample_rate_hz, rng)
        mfcc_rows.append(compute_mfcc_statistics(augmented, params.audio, params.features))
        mel = compute_log_mel_spectrogram(augmented, params.audio, params.features)
        mel_rows.append(mel.astype(np.float16))  # same storage type as the original features
    save_split_features(features_dir, split, np.stack(mfcc_rows), np.stack(mel_rows), labels)


def main() -> None:
    """Write the augmented training copies and the held-out microphone set."""
    configure_logging()
    params = load_params()
    subset = pd.read_parquet(PATHS.subset_manifest)
    jobs = (
        (TRAIN_SPLIT, PATHS.augmented_features_dir, params.seed),
        (EVAL_SPLIT, PATHS.mic_features_dir, params.seed + HELD_OUT_SEED_OFFSET),
    )
    for split, output_dir, seed in jobs:
        clips = subset[subset["split"] == split].reset_index(drop=True)
        _, labels = load_split_features(PATHS.features_dir, split, FeatureSet.LOG_MEL)
        logger.info("Augmenting %d '%s' clips into %s", len(clips), split, output_dir)
        write_augmented_split(output_dir, split, clips, labels, params, seed)


if __name__ == "__main__":
    main()
