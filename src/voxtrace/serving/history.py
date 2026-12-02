"""Per-visitor history of saved recordings. Handles the database rows only, not the audio."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, cast

from sqlalchemy import delete, func, select

from voxtrace.serving.database import Database, HistoryRecord
from voxtrace.serving.labels import Prediction, to_api_label
from voxtrace.serving.predictor import AnalysisResult


@dataclass(frozen=True)
class HistoryEntry:
    """A saved recording and its result."""

    id: str
    created_at: datetime
    expires_at: datetime
    filename: str
    audio_key: str
    prediction: Prediction
    confidence: float
    mean_spoof_score: float
    decision_threshold: float
    spoof_window_ratio: float
    duration_seconds: float
    analysed_seconds: float
    truncated: bool
    model_version: str
    windows: list[dict[str, Any]]


def _to_entry(record: HistoryRecord) -> HistoryEntry:
    return HistoryEntry(
        id=record.id,
        created_at=record.created_at,
        expires_at=record.expires_at,
        filename=record.filename,
        audio_key=record.audio_key,
        prediction=cast(Prediction, record.prediction),
        confidence=record.confidence,
        mean_spoof_score=record.mean_spoof_score,
        decision_threshold=record.decision_threshold,
        spoof_window_ratio=record.spoof_window_ratio,
        duration_seconds=record.duration_seconds,
        analysed_seconds=record.analysed_seconds,
        truncated=record.truncated,
        model_version=record.model_version,
        windows=record.windows,
    )


class HistoryStore:
    """Saves, lists and deletes history rows. Every read and delete is limited to one visitor."""

    def __init__(self, database: Database, retention_days: int, max_per_visitor: int) -> None:
        self._database = database
        self._retention = timedelta(days=retention_days)
        self._max_per_visitor = max_per_visitor

    def add(
        self,
        *,
        entry_id: str,
        visitor_id: str,
        filename: str,
        audio_key: str,
        analysis: AnalysisResult,
        model_version: str,
        now: datetime,
    ) -> tuple[HistoryEntry, list[str]]:
        """Save a result. Returns the entry and the audio keys of entries pushed out by the cap."""
        record = HistoryRecord(
            id=entry_id,
            visitor_id=visitor_id,
            created_at=now,
            expires_at=now + self._retention,
            filename=filename,
            audio_key=audio_key,
            prediction=to_api_label(analysis.verdict),
            confidence=analysis.confidence,
            mean_spoof_score=analysis.mean_spoof_score,
            decision_threshold=analysis.decision_threshold,
            spoof_window_ratio=analysis.spoof_window_ratio,
            duration_seconds=analysis.duration_seconds,
            analysed_seconds=analysis.analysed_seconds,
            truncated=analysis.truncated,
            model_version=model_version,
            windows=[
                {
                    "start_seconds": w.start_seconds,
                    "end_seconds": w.end_seconds,
                    "spoof_score": w.spoof_score,
                    "prediction": to_api_label(w.verdict),
                }
                for w in analysis.windows
            ],
        )
        with self._database.session() as session:
            session.add(record)
            session.flush()
            overflow = session.scalars(
                select(HistoryRecord)
                .where(HistoryRecord.visitor_id == visitor_id)
                .order_by(HistoryRecord.created_at.desc(), HistoryRecord.id)
                .offset(self._max_per_visitor)
            ).all()
            evicted_keys = [old.audio_key for old in overflow]
            for old in overflow:
                session.delete(old)
            return _to_entry(record), evicted_keys

    def list_entries(
        self, visitor_id: str, limit: int, offset: int, now: datetime
    ) -> tuple[list[HistoryEntry], int]:
        """Return one page of unexpired entries, newest first, and the total count."""
        active = (HistoryRecord.visitor_id == visitor_id) & (HistoryRecord.expires_at > now)
        with self._database.session() as session:
            total = session.scalar(select(func.count()).select_from(HistoryRecord).where(active))
            rows = session.scalars(
                select(HistoryRecord)
                .where(active)
                .order_by(HistoryRecord.created_at.desc(), HistoryRecord.id)
                .limit(limit)
                .offset(offset)
            ).all()
            return [_to_entry(row) for row in rows], total or 0

    def delete(self, visitor_id: str, entry_id: str) -> str | None:
        """Delete one entry of this visitor. Returns its audio key, or ``None`` if not found."""
        with self._database.session() as session:
            record = session.get(HistoryRecord, entry_id)
            if record is None or record.visitor_id != visitor_id:
                return None
            audio_key = record.audio_key
            session.delete(record)
            return audio_key

    def delete_all(self, visitor_id: str) -> list[str]:
        """Delete every entry of this visitor. Returns their audio keys."""
        with self._database.session() as session:
            keys = list(
                session.scalars(
                    select(HistoryRecord.audio_key).where(HistoryRecord.visitor_id == visitor_id)
                )
            )
            session.execute(delete(HistoryRecord).where(HistoryRecord.visitor_id == visitor_id))
            return keys

    def purge_expired(self, now: datetime) -> list[str]:
        """Delete entries past their expiry. Returns their audio keys."""
        with self._database.session() as session:
            keys = list(
                session.scalars(
                    select(HistoryRecord.audio_key).where(HistoryRecord.expires_at <= now)
                )
            )
            session.execute(delete(HistoryRecord).where(HistoryRecord.expires_at <= now))
            return keys
