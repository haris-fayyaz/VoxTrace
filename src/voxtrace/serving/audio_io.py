"""Decode an uploaded or recorded file into a mono waveform at the model sample rate."""

import shutil
import warnings
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

DIRECT_FORMATS = "WAV, FLAC, MP3, OGG, AIFF"  # decoded by libsndfile, no ffmpeg needed
FFMPEG_FORMATS = "M4A, WebM"  # phone and browser recordings, decoded through ffmpeg


class AudioDecodeError(ValueError):
    """Raised when a file cannot be decoded as audio."""


def build_unreadable_file_message() -> str:
    """Explain which formats this server can read, based on whether ffmpeg is installed."""
    if shutil.which("ffmpeg"):
        return (
            f"Could not read this file as audio. Supported formats: {DIRECT_FORMATS}, "
            f"{FFMPEG_FORMATS}. Video-only files are not supported."
        )
    return (
        f"Could not read this file as audio. Supported formats: {DIRECT_FORMATS}. "
        f"{FFMPEG_FORMATS} need ffmpeg, which is not installed on this server."
    )


def decode_audio(path: Path, sample_rate_hz: int, max_seconds: float | None = None) -> np.ndarray:
    """Return the recording as mono float32 at ``sample_rate_hz``.

    With ``max_seconds`` only the first part is decoded, so a very long upload cannot use
    much memory. Without it the whole recording is decoded.

    WAV, FLAC, MP3, OGG and AIFF files are read directly, whatever their sample rate or
    channel count. Formats that libsndfile cannot decode, such as ``.m4a`` or browser
    ``.webm`` recordings, fall back to librosa and ffmpeg, which must be installed.
    """
    try:
        frames = -1 if max_seconds is None else int(max_seconds * sf.info(path).samplerate)
        waveform, native_rate = sf.read(path, frames=frames, dtype="float32", always_2d=False)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if native_rate != sample_rate_hz:
            waveform = librosa.resample(waveform, orig_sr=native_rate, target_sr=sample_rate_hz)
    except RuntimeError:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # librosa deprecates its ffmpeg fallback
                waveform, _ = librosa.load(path, sr=sample_rate_hz, mono=True, duration=max_seconds)
        except Exception as error:
            raise AudioDecodeError(build_unreadable_file_message()) from error

    if waveform.size == 0:
        raise AudioDecodeError("The recording is empty.")
    return np.asarray(waveform, dtype=np.float32)
