"""Runtime settings of the inference service, with environment variable overrides."""

import os
from dataclasses import dataclass


def _read_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class ServingSettings:
    """Limits and sliding-window settings used when analysing a recording."""

    window_hop_seconds: float = 2.0  # distance between the starts of two 4 s windows
    min_tail_seconds: float = 1.0  # leftover audio shorter than this is not scored on its own
    max_audio_seconds: float = 60.0  # longer recordings are cut to keep latency low
    max_upload_megabytes: float = 10.0

    @classmethod
    def from_environment(cls) -> "ServingSettings":
        """Read overrides such as ``VOXTRACE_WINDOW_HOP_SECONDS`` from the environment."""
        defaults = cls()
        return cls(
            window_hop_seconds=_read_float(
                "VOXTRACE_WINDOW_HOP_SECONDS", defaults.window_hop_seconds
            ),
            min_tail_seconds=_read_float("VOXTRACE_MIN_TAIL_SECONDS", defaults.min_tail_seconds),
            max_audio_seconds=_read_float("VOXTRACE_MAX_AUDIO_SECONDS", defaults.max_audio_seconds),
            max_upload_megabytes=_read_float(
                "VOXTRACE_MAX_UPLOAD_MEGABYTES", defaults.max_upload_megabytes
            ),
        )
