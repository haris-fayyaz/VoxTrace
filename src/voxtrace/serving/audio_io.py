"""Decode an uploaded or recorded file into a mono waveform at the model sample rate."""

import warnings
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


class AudioDecodeError(ValueError):
    """Raised when a file cannot be decoded as audio."""


def decode_audio(path: Path, sample_rate_hz: int) -> np.ndarray:
    """Return the whole recording as mono float32 at ``sample_rate_hz``.

    WAV, FLAC and most MP3 files are read directly. Formats that libsndfile cannot decode,
    such as ``.m4a`` or browser ``.webm`` recordings, fall back to librosa and ffmpeg.
    """
    try:
        waveform, native_rate = sf.read(path, dtype="float32", always_2d=False)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if native_rate != sample_rate_hz:
            waveform = librosa.resample(waveform, orig_sr=native_rate, target_sr=sample_rate_hz)
    except RuntimeError:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # librosa deprecates its ffmpeg fallback
                waveform, _ = librosa.load(path, sr=sample_rate_hz, mono=True)
        except Exception as error:
            raise AudioDecodeError(
                "The file could not be decoded as audio. Try a WAV, FLAC or MP3 file."
            ) from error

    if waveform.size == 0:
        raise AudioDecodeError("The recording is empty.")
    return np.asarray(waveform, dtype=np.float32)
