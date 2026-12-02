"""Storage of saved recordings: a local folder for development, S3 when deployed.

Both backends hand out temporary links, so the browser can play a recording without
sending any header and a link stops working after a short time.
"""

import base64
import binascii
import hashlib
import hmac
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

AUDIO_CONTENT_TYPES = {
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
}
FALLBACK_SUFFIX = ".audio"
FALLBACK_CONTENT_TYPE = "application/octet-stream"
LOCAL_URL_PREFIX = "/api/audio"


class AudioStore(Protocol):
    """Where saved recordings are kept."""

    def put(self, key: str, data: bytes, content_type: str) -> None:
        """Store ``data`` under ``key``."""

    def delete(self, key: str) -> None:
        """Remove ``key``. A key that does not exist is not an error."""

    def url(self, key: str, expires_in_seconds: int) -> str:
        """Return a temporary link to play the recording."""


def storage_suffix(filename: str) -> str:
    """Return a safe file suffix for an upload, keeping only formats a browser can play."""
    suffix = Path(filename).suffix.lower()
    return suffix if suffix in AUDIO_CONTENT_TYPES else FALLBACK_SUFFIX


def content_type_for(suffix: str) -> str:
    """Return the media type for a suffix from :func:`storage_suffix`."""
    return AUDIO_CONTENT_TYPES.get(suffix, FALLBACK_CONTENT_TYPE)


def new_audio_key(entry_id: str, suffix: str, now: datetime) -> str:
    """Build the storage key of a recording, grouped by day."""
    return f"uploads/{now:%Y-%m-%d}/{entry_id}{suffix}"


class LocalAudioStore:
    """Keeps recordings in a folder and serves them through signed, expiring links."""

    def __init__(self, root: Path, secret: bytes) -> None:
        self._root = root.resolve()
        self._secret = secret
        self._root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self._root / key).resolve()
        if not path.is_relative_to(self._root):
            raise ValueError("Audio key points outside the storage folder.")
        return path

    def _signature(self, payload: str) -> str:
        return hmac.new(self._secret, payload.encode(), hashlib.sha256).hexdigest()

    def put(self, key: str, data: bytes, content_type: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def url(self, key: str, expires_in_seconds: int) -> str:
        expires_at = int(time.time()) + expires_in_seconds
        payload = base64.urlsafe_b64encode(f"{expires_at}:{key}".encode()).decode()
        return f"{LOCAL_URL_PREFIX}/{payload}.{self._signature(payload)}"

    def resolve(self, token: str) -> Path | None:
        """Return the file a link points to, or ``None`` if it is invalid, expired or gone."""
        payload, _, signature = token.rpartition(".")
        if not payload or not hmac.compare_digest(signature, self._signature(payload)):
            return None
        try:
            expires_text, _, key = (
                base64.urlsafe_b64decode(payload.encode()).decode().partition(":")
            )
            expired = int(expires_text) < time.time()
            path = self._path(key)
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return None
        return None if expired or not path.is_file() else path


class S3AudioStore:
    """Keeps recordings in a private S3 bucket and links to them with presigned URLs."""

    def __init__(self, bucket: str, client: Any) -> None:
        self._bucket = bucket
        self._client = client

    @classmethod
    def create(cls, bucket: str, region: str | None) -> "S3AudioStore":
        """Build the S3 client. Credentials come from the environment or the instance role."""
        import boto3
        from botocore.config import Config

        config = Config(signature_version="s3v4", s3={"addressing_style": "virtual"})
        return cls(bucket, boto3.client("s3", region_name=region, config=config))

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self._client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
            ServerSideEncryption="AES256",
        )

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self._bucket, Key=key)

    def url(self, key: str, expires_in_seconds: int) -> str:
        url = self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self._bucket, "Key": key},
            ExpiresIn=expires_in_seconds,
        )
        return str(url)
