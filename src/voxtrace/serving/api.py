"""HTTP service: ``/health``, ``/predict`` and the web interface at ``/ui``.

Start it from the repository root::

    uvicorn --factory voxtrace.serving.api:create_default_app --port 8000

The champion model is loaded from the MLflow registry once, at startup.
"""

import logging
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import gradio as gr
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import RedirectResponse

from voxtrace import __version__
from voxtrace.config import load_params
from voxtrace.logging_utils import configure_logging
from voxtrace.serving.audio_io import AudioDecodeError, decode_audio
from voxtrace.serving.predictor import ChampionPredictor
from voxtrace.serving.schemas import HealthResponse, PredictionResponse
from voxtrace.serving.settings import ServingSettings
from voxtrace.serving.ui import build_ui

logger = logging.getLogger(__name__)

RUN_ID_ENV_VAR = "VOXTRACE_RUN_ID"  # optional: serve a specific run instead of the champion


def create_app(predictor: ChampionPredictor, settings: ServingSettings) -> FastAPI:
    """Build the FastAPI app around an already loaded predictor."""
    app = FastAPI(
        title="VoxTrace API",
        description="Detect whether a voice recording is real or AI-generated.",
        version=__version__,
    )
    sample_rate = predictor.params.audio.sample_rate_hz
    max_upload_bytes = int(settings.max_upload_megabytes * 1024 * 1024)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report that the service is up and which model it serves."""
        return HealthResponse(status="ok", **predictor.model_info())

    @app.post("/predict", response_model=PredictionResponse)
    def predict(file: UploadFile) -> PredictionResponse:
        """Classify an uploaded recording (WAV, FLAC, MP3, M4A) of any length."""
        content = file.file.read(max_upload_bytes + 1)
        if len(content) > max_upload_bytes:
            raise HTTPException(413, f"File is larger than {settings.max_upload_megabytes:g} MB.")

        suffix = Path(file.filename or "").suffix or ".wav"
        with tempfile.TemporaryDirectory() as folder:
            upload_path = Path(folder) / f"upload{suffix}"
            upload_path.write_bytes(content)
            try:
                waveform = decode_audio(upload_path, sample_rate)
            except AudioDecodeError as error:
                raise HTTPException(400, str(error)) from error

        return PredictionResponse(**asdict(predictor.analyze(waveform)))

    @app.get("/", include_in_schema=False)
    def open_interface() -> RedirectResponse:
        return RedirectResponse("/ui")

    mounted_app: FastAPI = gr.mount_gradio_app(app, build_ui(predictor), path="/ui")
    return mounted_app


def create_default_app() -> FastAPI:
    """Load the champion from the registry and build the app. Used by uvicorn."""
    configure_logging()
    params = load_params()
    settings = ServingSettings.from_environment()
    predictor = ChampionPredictor.load(params, settings, os.environ.get(RUN_ID_ENV_VAR))
    logger.info("Serving model: %s", predictor.model_info())
    return create_app(predictor, settings)
