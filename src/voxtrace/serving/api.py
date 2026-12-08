"""HTTP service: the JSON API under ``/api``, ``/health``, ``/metrics`` and the React app at ``/``.

Start it from the repository root::

    uvicorn --factory voxtrace.serving.api:create_default_app --port 8000

The champion model is loaded from the MLflow registry once, at startup. The web interface
and the API share one origin, so no CORS setup is needed.
"""

import asyncio
import logging
import os
import re
import shutil
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Form, Header, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse

from voxtrace import __version__
from voxtrace.config import load_params
from voxtrace.logging_utils import configure_logging
from voxtrace.monitoring.drift import DriftReference
from voxtrace.serving.audio_io import AudioDecodeError, decode_audio
from voxtrace.serving.audio_store import AudioStore, LocalAudioStore, content_type_for
from voxtrace.serving.bundle import load_bundle
from voxtrace.serving.catalog import (
    REGISTERED_MODEL_NAME,
    EvaluationUnavailableError,
    build_model_info,
    build_performance,
)
from voxtrace.serving.database import Database
from voxtrace.serving.drift_monitor import (
    DRIFT_REFERENCE_FILE,
    DriftMonitor,
    load_reference_or_none,
)
from voxtrace.serving.frontend import mount_frontend
from voxtrace.serving.history import HistoryStore
from voxtrace.serving.history_service import HistoryService, build_audio_store
from voxtrace.serving.metrics import ServingMetrics
from voxtrace.serving.mlflow_links import RunLinks
from voxtrace.serving.predictor import ChampionPredictor
from voxtrace.serving.reports import load_reports
from voxtrace.serving.request_log import RequestLog
from voxtrace.serving.schemas import (
    DeleteAllResponse,
    DriftResponse,
    HealthResponse,
    HistoryItem,
    HistoryListResponse,
    ModelInfoResponse,
    PerformanceResponse,
    PredictionResponse,
    StatsResponse,
)
from voxtrace.serving.settings import ServingSettings

logger = logging.getLogger(__name__)

RUN_ID_ENV_VAR = "VOXTRACE_RUN_ID"  # optional: serve a specific run instead of the champion
MILLISECONDS = 1000.0
VISITOR_ID_PATTERN = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
HISTORY_PAGE_MAX = 100
INTERNAL_ERROR_STATUS = 500
NO_STORE = {"Cache-Control": "private, no-store"}


def _visitor_id(x_visitor_id: Annotated[str | None, Header()] = None) -> str:
    """Return the anonymous visitor id from the request header, or reject the request."""
    visitor_id = (x_visitor_id or "").strip().lower()
    if not VISITOR_ID_PATTERN.fullmatch(visitor_id):
        raise HTTPException(400, "A valid X-Visitor-Id header is required.")
    return visitor_id


VisitorId = Annotated[str, Depends(_visitor_id)]


def _log_failure(description: str, action: Callable[[], None]) -> None:
    """Run a monitoring write. Monitoring must never turn a good request into an error."""
    try:
        action()
    except Exception:
        logger.exception("Could not write %s.", description)


def create_app(
    predictor: ChampionPredictor,
    settings: ServingSettings,
    run_links: RunLinks | None = None,
    database: Database | None = None,
    audio_store: AudioStore | None = None,
    drift_reference: DriftReference | None = None,
) -> FastAPI:
    """Build the FastAPI app around an already loaded predictor."""
    database = database or Database(settings.database_url)
    audio_store = audio_store or build_audio_store(settings)
    history = HistoryService(
        HistoryStore(database, settings.history_retention_days, settings.max_history_per_visitor),
        audio_store,
        settings.audio_url_expiry_seconds,
    )
    request_log = RequestLog(database)
    metrics = ServingMetrics(
        predictor.champion.model_family.value, predictor.champion.model_version
    )
    drift_monitor = DriftMonitor(
        drift_reference or load_reference_or_none(settings.reports_dir / DRIFT_REFERENCE_FILE),
        request_log,
        predictor.params.drift,
    )

    def purge() -> None:
        now = datetime.now(UTC)
        removed = history.purge_expired(now)
        cutoff = now - timedelta(days=settings.request_log_retention_days)
        old_rows = request_log.purge_older_than(cutoff)
        if removed or old_rows:
            logger.info("Purged %d expired recordings and %d old log rows.", removed, old_rows)

    async def purge_forever() -> None:
        while True:
            try:
                await asyncio.to_thread(purge)
            except Exception:
                logger.exception("Purging expired data failed.")
            await asyncio.sleep(settings.purge_interval_seconds)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(purge_forever())
        try:
            yield
        finally:
            task.cancel()
            database.dispose()

    app = FastAPI(
        title="VoxTrace API",
        description="Detect whether a voice recording is real or AI-generated.",
        version=__version__,
        docs_url="/api/docs",  # "/docs" belongs to the React documentation page
        openapi_url="/api/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )
    sample_rate = predictor.params.audio.sample_rate_hz
    max_upload_bytes = int(settings.max_upload_megabytes * 1024 * 1024)
    links = run_links or RunLinks()
    model_version = predictor.champion.model_version
    stats_window = timedelta(hours=settings.stats_window_hours)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report that the service is up and which model it serves."""
        database_ok = database.ping()
        return HealthResponse(
            status="ok" if database_ok else "degraded",
            ffmpeg_available=shutil.which("ffmpeg") is not None,
            database_ok=database_ok,
            **predictor.model_info(),
        )

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        """Metrics in the Prometheus text format."""
        _log_failure(
            "the drift metrics",
            lambda: metrics.observe_drift(drift_monitor.check(datetime.now(UTC))),
        )
        body, content_type = metrics.render()
        return Response(body, media_type=content_type)

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(
        file: UploadFile,
        save_history: Annotated[bool, Form()] = False,
        x_visitor_id: Annotated[str | None, Header()] = None,
    ) -> PredictionResponse:
        """Classify an uploaded recording (WAV, FLAC, MP3, OGG, M4A, WebM) of any length.

        With ``save_history`` the recording and its result are kept for this visitor.
        """
        started = time.perf_counter()
        try:
            visitor_id = _visitor_id(x_visitor_id) if save_history else None
            content = file.file.read(max_upload_bytes + 1)
            if len(content) > max_upload_bytes:
                raise HTTPException(
                    413, f"File is larger than {settings.max_upload_megabytes:g} MB."
                )
            suffix = Path(file.filename or "").suffix or ".wav"
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                upload_path = Path(folder) / f"upload{suffix}"
                upload_path.write_bytes(content)
                try:
                    waveform = decode_audio(upload_path, sample_rate, settings.max_decode_seconds)
                except AudioDecodeError as error:
                    raise HTTPException(400, str(error)) from error
            analysis = predictor.analyze(waveform)
        except Exception as error:
            status_code = error.status_code if isinstance(error, HTTPException) else 500
            elapsed = time.perf_counter() - started
            _log_failure(
                "the failed request",
                lambda: request_log.record_failure(now=datetime.now(UTC), status_code=status_code),
            )
            metrics.observe_failure(status_code=status_code, latency_seconds=elapsed)
            raise

        elapsed = time.perf_counter() - started
        elapsed_ms = elapsed * MILLISECONDS
        now = datetime.now(UTC)
        response = PredictionResponse.from_analysis(
            analysis,
            inference_time_ms=round(elapsed_ms, 1),
            model_name=REGISTERED_MODEL_NAME,
            model_version=model_version,
        )
        metrics.observe_success(
            latency_seconds=elapsed,
            prediction=response.prediction,
            mean_score=analysis.mean_spoof_score,
            duration_seconds=analysis.analysed_seconds,
        )
        _log_failure(
            "the request log",
            lambda: request_log.record_success(
                now=now,
                latency_ms=elapsed_ms,
                model_version=model_version,
                prediction=response.prediction,
                mean_spoof_score=analysis.mean_spoof_score,
                duration_seconds=analysis.analysed_seconds,
                window_scores=[window.spoof_score for window in analysis.windows],
                feature_summary=analysis.feature_summary,
            ),
        )
        if visitor_id is not None:
            try:
                response.history_id = history.save(
                    visitor_id=visitor_id,
                    filename=Path(file.filename or "recording").name[:255],
                    content=content,
                    analysis=analysis,
                    model_version=model_version,
                    now=now,
                )
            except Exception:
                # The verdict is still valid. A missing history_id tells the page nothing was saved.
                logger.exception("Could not save the recording to the history.")
        return response

    @app.get("/api/history", response_model=HistoryListResponse)
    def list_history(
        visitor_id: VisitorId,
        limit: Annotated[int, Query(ge=1, le=HISTORY_PAGE_MAX)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> HistoryListResponse:
        """List the recordings this visitor saved, newest first."""
        entries, total = history.list_entries(visitor_id, limit, offset, datetime.now(UTC))
        return HistoryListResponse(
            total=total,
            retention_days=settings.history_retention_days,
            items=[HistoryItem.from_entry(entry, history.audio_url(entry)) for entry in entries],
        )

    @app.delete("/api/history/{entry_id}", status_code=204)
    def delete_history_entry(entry_id: str, visitor_id: VisitorId) -> Response:
        """Delete one saved recording of this visitor."""
        if not history.delete(visitor_id, entry_id):
            raise HTTPException(404, "History entry not found.")
        return Response(status_code=204)

    @app.delete("/api/history", response_model=DeleteAllResponse)
    def delete_all_history(visitor_id: VisitorId) -> DeleteAllResponse:
        """Delete every saved recording of this visitor."""
        return DeleteAllResponse(deleted=history.delete_all(visitor_id))

    if isinstance(audio_store, LocalAudioStore):
        local_store = audio_store

        @app.get("/api/audio/{token}", include_in_schema=False)
        def local_audio(token: str) -> FileResponse:
            """Serve a recording from the local store through a signed link."""
            path = local_store.resolve(token)
            if path is None:
                raise HTTPException(404, "This link is invalid or has expired.")
            return FileResponse(path, media_type=content_type_for(path.suffix), headers=NO_STORE)

    @app.get("/api/model", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        """Describe the served model."""
        return build_model_info(predictor, load_reports(settings.reports_dir), links)

    @app.get("/api/performance", response_model=PerformanceResponse)
    def performance() -> PerformanceResponse:
        """Evaluation results of the served model and of the other trained models."""
        snapshot = request_log.snapshot(stats_window, datetime.now(UTC))
        try:
            return build_performance(
                predictor, load_reports(settings.reports_dir), links, snapshot.latency_ms_p50
            )
        except EvaluationUnavailableError as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/api/stats", response_model=StatsResponse)
    def request_stats() -> StatsResponse:
        """Request count, error rate and latency over the last day."""
        return StatsResponse.from_snapshot(request_log.snapshot(stats_window, datetime.now(UTC)))

    @app.get("/api/drift", response_model=DriftResponse)
    def drift() -> DriftResponse:
        """Drift of the last day of requests against the training reference."""
        now = datetime.now(UTC)
        result = drift_monitor.check(now)
        if result is None or drift_monitor.reference is None:
            return DriftResponse.not_available(model_version)
        metrics.observe_drift(result)
        return DriftResponse.from_result(
            result,
            reference_samples=drift_monitor.reference.n_samples,
            psi_limit=predictor.params.drift.psi_significant,
            model_version=model_version,
            now=now,
        )

    if not mount_frontend(app, settings.frontend_dir):

        @app.get("/", include_in_schema=False)
        def api_only() -> dict[str, str]:
            return {"message": "VoxTrace API. The web interface is not built. See /api/docs."}

    return app


def create_default_app() -> FastAPI:
    """Load the model and build the app. Used by uvicorn.

    With ``VOXTRACE_MODEL_DIR`` the model is read from a folder exported at build time (the
    Docker image does this). Otherwise it is loaded from the MLflow registry.
    """
    configure_logging()
    params = load_params()
    settings = ServingSettings.from_environment()
    if settings.model_dir is not None:
        champion, links, info = load_bundle(settings.model_dir)
        predictor = ChampionPredictor(champion, params, settings, loaded_from_alias=info.from_alias)
    else:
        predictor = ChampionPredictor.load(params, settings, os.environ.get(RUN_ID_ENV_VAR))
        links = RunLinks.for_run(predictor.champion.run_id)
    logger.info("Serving model: %s", predictor.model_info())
    return create_app(predictor, settings, links)
