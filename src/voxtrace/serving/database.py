"""Database connection and tables for visitor history and request monitoring.

Both tables are created on first start. The service runs on SQLite for local work and on
PostgreSQL when deployed. Only the connection URL changes.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Dialect,
    Float,
    Index,
    Integer,
    String,
    create_engine,
    text,
)
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.types import TypeDecorator

logger = logging.getLogger(__name__)

SQLITE_MEMORY = ":memory:"


class UtcDateTime(TypeDecorator[datetime]):
    """Store timezone-aware datetimes as naive UTC, so SQLite and PostgreSQL behave alike."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("Datetimes must be timezone-aware.")
        return value.astimezone(UTC).replace(tzinfo=None)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        return None if value is None else value.replace(tzinfo=UTC)


class Base(DeclarativeBase):
    """Base class of all tables."""


class HistoryRecord(Base):
    """One recording a visitor chose to keep, with its result."""

    __tablename__ = "history"
    __table_args__ = (Index("ix_history_visitor_created", "visitor_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    visitor_id: Mapped[str] = mapped_column(String(36))
    created_at: Mapped[datetime] = mapped_column(UtcDateTime)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime, index=True)
    filename: Mapped[str] = mapped_column(String(255))
    audio_key: Mapped[str] = mapped_column(String(512))
    prediction: Mapped[str] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    mean_spoof_score: Mapped[float] = mapped_column(Float)
    decision_threshold: Mapped[float] = mapped_column(Float)
    spoof_window_ratio: Mapped[float] = mapped_column(Float)
    duration_seconds: Mapped[float] = mapped_column(Float)
    analysed_seconds: Mapped[float] = mapped_column(Float)
    truncated: Mapped[bool] = mapped_column(Boolean)
    model_version: Mapped[str] = mapped_column(String(32))
    windows: Mapped[list[dict[str, Any]]] = mapped_column(JSON)


class RequestRecord(Base):
    """One prediction request, kept for monitoring. It holds no audio and no visitor id."""

    __tablename__ = "request_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, index=True)
    status_code: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    prediction: Mapped[str | None] = mapped_column(String(16), nullable=True)
    mean_spoof_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    window_scores: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)


class DriftSample(Base):
    """Summary of one analysed recording for the drift check. No audio, no visitor id."""

    __tablename__ = "drift_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, index=True)
    mean_spoof_score: Mapped[float] = mapped_column(Float)
    # One value per entry of monitoring.drift.FEATURE_NAMES, in that order.
    features: Mapped[list[float]] = mapped_column(JSON)


class Database:
    """Engine and sessions for the service. Creates the tables when it is built."""

    def __init__(self, url: str) -> None:
        self._engine = self._build_engine(url)
        Base.metadata.create_all(self._engine)
        self._sessions = sessionmaker(self._engine, expire_on_commit=False)

    @staticmethod
    def _build_engine(url: str) -> Any:
        parsed = make_url(url)
        if parsed.get_backend_name() != "sqlite":
            return create_engine(url, pool_pre_ping=True)
        # FastAPI runs endpoints in worker threads, so SQLite must allow cross-thread use.
        if parsed.database in (None, "", SQLITE_MEMORY):
            return create_engine(
                url, connect_args={"check_same_thread": False}, poolclass=StaticPool
            )
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, connect_args={"check_same_thread": False})

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Open a session that commits on success and rolls back on any error."""
        with self._sessions() as session:
            try:
                yield session
                session.commit()
            except Exception:
                session.rollback()
                raise

    def ping(self) -> bool:
        """Return whether the database answers a trivial query."""
        try:
            with self._engine.connect() as connection:
                connection.execute(text("SELECT 1"))
        except Exception:
            logger.exception("Database health check failed.")
            return False
        return True

    def dispose(self) -> None:
        """Close all pooled connections."""
        self._engine.dispose()
