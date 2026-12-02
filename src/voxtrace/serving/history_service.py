"""Saves recordings together with their history entry, and removes both again."""

import logging
import secrets
from datetime import datetime
from uuid import uuid4

from voxtrace.serving.audio_store import (
    AudioStore,
    LocalAudioStore,
    S3AudioStore,
    content_type_for,
    new_audio_key,
    storage_suffix,
)
from voxtrace.serving.history import HistoryEntry, HistoryStore
from voxtrace.serving.predictor import AnalysisResult
from voxtrace.serving.settings import ServingSettings

logger = logging.getLogger(__name__)

SIGNING_SECRET_BYTES = 32


def build_audio_store(settings: ServingSettings) -> AudioStore:
    """Create the audio store named in the settings."""
    if settings.audio_store == "s3":
        if not settings.s3_bucket:
            raise ValueError("VOXTRACE_S3_BUCKET must be set when VOXTRACE_AUDIO_STORE is 's3'.")
        return S3AudioStore.create(settings.s3_bucket, settings.s3_region)
    if settings.audio_store == "local":
        secret = (
            settings.audio_signing_secret.encode()
            if settings.audio_signing_secret
            else secrets.token_bytes(SIGNING_SECRET_BYTES)
        )
        return LocalAudioStore(settings.audio_dir, secret)
    raise ValueError(f"Unknown audio store '{settings.audio_store}', use 'local' or 's3'.")


class HistoryService:
    """Keeps database rows and stored audio in step."""

    def __init__(self, store: HistoryStore, audio: AudioStore, url_expiry_seconds: int) -> None:
        self._store = store
        self._audio = audio
        self._url_expiry_seconds = url_expiry_seconds

    def save(
        self,
        *,
        visitor_id: str,
        filename: str,
        content: bytes,
        analysis: AnalysisResult,
        model_version: str,
        now: datetime,
    ) -> str:
        """Store the audio and its result. Returns the id of the new history entry."""
        entry_id = str(uuid4())
        suffix = storage_suffix(filename)
        key = new_audio_key(entry_id, suffix, now)
        self._audio.put(key, content, content_type_for(suffix))
        try:
            entry, evicted_keys = self._store.add(
                entry_id=entry_id,
                visitor_id=visitor_id,
                filename=filename,
                audio_key=key,
                analysis=analysis,
                model_version=model_version,
                now=now,
            )
        except Exception:
            self._remove_audio(key)
            raise
        for old_key in evicted_keys:
            self._remove_audio(old_key)
        return entry.id

    def list_entries(
        self, visitor_id: str, limit: int, offset: int, now: datetime
    ) -> tuple[list[HistoryEntry], int]:
        """Return one page of the visitor's entries and their total number."""
        return self._store.list_entries(visitor_id, limit, offset, now)

    def audio_url(self, entry: HistoryEntry) -> str:
        """Return a temporary link to play an entry."""
        return self._audio.url(entry.audio_key, self._url_expiry_seconds)

    def delete(self, visitor_id: str, entry_id: str) -> bool:
        """Delete one entry and its audio. Returns ``False`` if it is not this visitor's."""
        audio_key = self._store.delete(visitor_id, entry_id)
        if audio_key is None:
            return False
        self._remove_audio(audio_key)
        return True

    def delete_all(self, visitor_id: str) -> int:
        """Delete all of a visitor's entries and audio. Returns how many entries were removed."""
        keys = self._store.delete_all(visitor_id)
        for key in keys:
            self._remove_audio(key)
        return len(keys)

    def purge_expired(self, now: datetime) -> int:
        """Delete entries and audio past their expiry. Returns how many entries were removed."""
        keys = self._store.purge_expired(now)
        for key in keys:
            self._remove_audio(key)
        return len(keys)

    def _remove_audio(self, key: str) -> None:
        """Delete stored audio. A failure is logged, the bucket lifecycle rule is the backstop."""
        try:
            self._audio.delete(key)
        except Exception:
            logger.exception("Could not delete stored audio %s.", key)
