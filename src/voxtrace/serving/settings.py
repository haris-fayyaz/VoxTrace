"""Runtime settings of the inference service, with environment variable overrides."""

import os
from dataclasses import dataclass
from pathlib import Path

TRUNCATION_MARGIN_SECONDS = 1.0  # decoded beyond the cap, so longer files are detected as cut


def _read_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _read_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _read_optional_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


@dataclass(frozen=True)
class ServingSettings:
    """Limits and sliding-window settings used when analysing a recording."""

    window_hop_seconds: float = 2.0  # distance between the starts of two 4 s windows
    min_tail_seconds: float = 1.0  # leftover audio shorter than this is not scored on its own
    max_audio_seconds: float = 60.0  # longer recordings are cut to keep latency low
    max_upload_megabytes: float = 25.0  # a 60 s stereo 16-bit WAV at 44.1 kHz is about 10.6 MB

    reports_dir: Path = Path("reports")  # evaluation reports written by the pipeline
    frontend_dir: Path = Path("frontend/dist")  # built React app
    model_dir: Path | None = None  # folder with a baked-in model; the registry is used when unset

    database_url: str = "sqlite:///runtime/voxtrace.db"  # PostgreSQL when deployed
    audio_store: str = "local"  # "local" folder for development, "s3" when deployed
    audio_dir: Path = Path("runtime/audio")  # used by the local audio store
    s3_bucket: str | None = None  # required when audio_store is "s3"
    s3_region: str | None = None
    audio_signing_secret: str | None = None  # random per start when unset, so links reset

    history_retention_days: int = 7  # saved recordings are deleted after this
    max_history_per_visitor: int = 20  # the oldest entry is dropped beyond this
    audio_url_expiry_seconds: int = 900  # lifetime of a playback link
    purge_interval_seconds: int = 3600  # how often expired data is removed
    request_log_retention_days: int = 90
    stats_window_hours: int = 24  # period covered by /api/stats

    @property
    def max_decode_seconds(self) -> float:
        """Seconds of audio to decode: the analysis cap plus a margin that reveals truncation."""
        return self.max_audio_seconds + TRUNCATION_MARGIN_SECONDS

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
            reports_dir=Path(os.environ.get("VOXTRACE_REPORTS_DIR", defaults.reports_dir)),
            frontend_dir=Path(os.environ.get("VOXTRACE_FRONTEND_DIR", defaults.frontend_dir)),
            model_dir=_read_optional_path("VOXTRACE_MODEL_DIR"),
            database_url=os.environ.get("VOXTRACE_DATABASE_URL", defaults.database_url),
            audio_store=os.environ.get("VOXTRACE_AUDIO_STORE", defaults.audio_store),
            audio_dir=Path(os.environ.get("VOXTRACE_AUDIO_DIR", defaults.audio_dir)),
            s3_bucket=os.environ.get("VOXTRACE_S3_BUCKET") or None,
            s3_region=os.environ.get("VOXTRACE_S3_REGION") or None,
            audio_signing_secret=os.environ.get("VOXTRACE_AUDIO_SIGNING_SECRET") or None,
            history_retention_days=_read_int(
                "VOXTRACE_HISTORY_RETENTION_DAYS", defaults.history_retention_days
            ),
            max_history_per_visitor=_read_int(
                "VOXTRACE_MAX_HISTORY_PER_VISITOR", defaults.max_history_per_visitor
            ),
            audio_url_expiry_seconds=_read_int(
                "VOXTRACE_AUDIO_URL_EXPIRY_SECONDS", defaults.audio_url_expiry_seconds
            ),
            purge_interval_seconds=_read_int(
                "VOXTRACE_PURGE_INTERVAL_SECONDS", defaults.purge_interval_seconds
            ),
            request_log_retention_days=_read_int(
                "VOXTRACE_REQUEST_LOG_RETENTION_DAYS", defaults.request_log_retention_days
            ),
            stats_window_hours=_read_int(
                "VOXTRACE_STATS_WINDOW_HOURS", defaults.stats_window_hours
            ),
        )
