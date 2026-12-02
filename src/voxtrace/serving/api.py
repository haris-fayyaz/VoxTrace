"""HTTP service: the JSON API under ``/api``, ``/health`` and the React web interface at ``/``.

Start it from the repository root::

    uvicorn --factory voxtrace.serving.api:create_default_app --port 8000

The champion model is loaded from the MLflow registry once, at startup. The web interface
and the API share one origin, so no CORS setup is needed.
"""

import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from voxtrace import __version__
from voxtrace.config import load_params
from voxtrace.logging_utils import configure_logging
from voxtrace.serving.audio_io import AudioDecodeError, decode_audio
from voxtrace.serving.catalog import (
    REGISTERED_MODEL_NAME,
    EvaluationUnavailableError,
    build_model_info,
    build_performance,
)
from voxtrace.serving.frontend import mount_frontend
from voxtrace.serving.mlflow_links import RunLinks
from voxtrace.serving.predictor import ChampionPredictor
from voxtrace.serving.reports import load_reports
from voxtrace.serving.schemas import (
    DriftResponse,
    HealthResponse,
    ModelInfoResponse,
    PerformanceResponse,
    PredictionResponse,
    StatsResponse,
)
from voxtrace.serving.settings import ServingSettings
from voxtrace.serving.stats import RequestStats

logger = logging.getLogger(__name__)

RUN_ID_ENV_VAR = "VOXTRACE_RUN_ID"  # optional: serve a specific run instead of the champion
MILLISECONDS = 1000.0


def create_app(
    predictor: ChampionPredictor, settings: ServingSettings, run_links: RunLinks | None = None
) -> FastAPI:
    """Build the FastAPI app around an already loaded predictor."""
    app = FastAPI(
        title="VoxTrace API",
        description="Detect whether a voice recording is real or AI-generated.",
        version=__version__,
        docs_url="/api/docs",  # "/docs" belongs to the React documentation page
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    sample_rate = predictor.params.audio.sample_rate_hz
    max_upload_bytes = int(settings.max_upload_megabytes * 1024 * 1024)
    links = run_links or RunLinks()
    stats = RequestStats()
    model_version = predictor.champion.model_version

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report that the service is up and which model it serves."""
        return HealthResponse(
            status="ok",
            ffmpeg_available=shutil.which("ffmpeg") is not None,
            **predictor.model_info(),
        )

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(file: UploadFile) -> PredictionResponse:
        """Classify an uploaded recording (WAV, FLAC, MP3, OGG, M4A, WebM) of any length."""
        started = time.perf_counter()
        try:
            content = file.file.read(max_upload_bytes + 1)
            if len(content) > max_upload_bytes:
                raise HTTPException(
                    413, f"File is larger than {settings.max_upload_megabytes:g} MB."
                )
            suffix = Path(file.filename or "").suffix or ".wav"
            with tempfile.TemporaryDirectory() as folder:
                upload_path = Path(folder) / f"upload{suffix}"
                upload_path.write_bytes(content)
                try:
                    waveform = decode_audio(upload_path, sample_rate, settings.max_decode_seconds)
                except AudioDecodeError as error:
                    raise HTTPException(400, str(error)) from error
            analysis = predictor.analyze(waveform)
        except Exception:
            stats.record_failure()
            raise
        elapsed_ms = (time.perf_counter() - started) * MILLISECONDS
        stats.record_success(elapsed_ms)
        return PredictionResponse.from_analysis(
            analysis,
            inference_time_ms=round(elapsed_ms, 1),
            model_name=REGISTERED_MODEL_NAME,
            model_version=model_version,
        )

    @app.get("/api/model", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        """Describe the served model."""
        return build_model_info(predictor, load_reports(settings.reports_dir), links)

    @app.get("/api/performance", response_model=PerformanceResponse)
    def performance() -> PerformanceResponse:
        """Evaluation results of the served model and of the other trained models."""
        snapshot = stats.snapshot()
        try:
            return build_performance(
                predictor, load_reports(settings.reports_dir), links, snapshot.latency_ms_p50
            )
        except EvaluationUnavailableError as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/api/stats", response_model=StatsResponse)
    def request_stats() -> StatsResponse:
        """Request count, error rate and latency since the server started."""
        return StatsResponse.from_snapshot(stats.snapshot())

    @app.get("/api/drift", response_model=DriftResponse)
    def drift() -> DriftResponse:
        """Drift status. Drift monitoring is added in a later phase."""
        return DriftResponse.not_available(model_version)

    if not mount_frontend(app, settings.frontend_dir):

        @app.get("/", include_in_schema=False)
        def api_only() -> dict[str, str]:
            return {"message": "VoxTrace API. The web interface is not built. See /api/docs."}

    return app


def create_default_app() -> FastAPI:
    """Load the champion from the registry and build the app. Used by uvicorn."""
    configure_logging()
    params = load_params()
    settings = ServingSettings.from_environment()
    predictor = ChampionPredictor.load(params, settings, os.environ.get(RUN_ID_ENV_VAR))
    logger.info("Serving model: %s", predictor.model_info())
    return create_app(predictor, settings, RunLinks.for_run(predictor.champion.run_id))
