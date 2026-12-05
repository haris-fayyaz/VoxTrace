# syntax=docker/dockerfile:1.7
#
# VoxTrace application image: the React app, the FastAPI server and the champion model.
#
# The file is ordered so that a change only rebuilds the layers that depend on it.
# From slowest and rarest to fastest and most frequent:
#
#   1. system packages (ffmpeg)           changes almost never
#   2. Python packages                    changes when pyproject.toml dependencies change
#   3. Node packages                      changes when frontend/package-lock.json changes
#   4. the model                          changes when a new champion is promoted
#   5. params.yaml and reports/           changes when the pipeline is re-run
#   6. backend code (src/)                changes on every backend edit
#   7. frontend build                     changes on every frontend edit
#
# Editing backend code therefore rebuilds only step 6. Editing the frontend rebuilds only
# the frontend build. Neither touches the model or the Python packages.
#
# Build it through docker compose (see docker-compose.override.yml), which passes the build
# arguments and the DagsHub secret. The server needs neither at run time.

ARG PYTHON_VERSION=3.11
ARG NODE_VERSION=20

# ---------------------------------------------------------------------------
# Stage: base. Python plus the system packages the server needs.
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg decodes M4A and WebM, which includes recordings made in the browser.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Stage: requirements. Turns pyproject.toml into a plain list of packages.
#
# Why a separate stage: a Docker layer is reused only while the files it copies are
# unchanged. Copying pyproject.toml straight into the install step would reinstall
# everything after any edit to that file, even to the ruff settings. This stage copies it,
# but the install step copies only the generated list, which changes only when the
# dependencies change.
#
# dvc is left out because only the training pipeline uses it. torch is left out because it
# is installed separately below, as the small CPU-only build.
# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS requirements
WORKDIR /work
COPY pyproject.toml scripts/export_requirements.py ./
RUN python export_requirements.py pyproject.toml --extra serve --exclude dvc torch \
    > requirements.txt

# ---------------------------------------------------------------------------
# Stage: python-deps. A virtual environment with every Python package. The slow step.
# ---------------------------------------------------------------------------
FROM base AS python-deps

# The version the model was verified with. Change it on purpose, not by accident.
ARG TORCH_VERSION=2.15.0

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
RUN python -m venv "${VIRTUAL_ENV}"

# The default torch wheel for Linux bundles GPU libraries and is several gigabytes. The
# server has no GPU, so use the CPU-only build. The cache mounts keep downloaded wheels
# between builds, so even a changed dependency list does not download everything again.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

COPY --from=requirements /work/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt

# ---------------------------------------------------------------------------
# Stage: model. Exports the champion from the MLflow registry into a folder.
#
# Only params.yaml and the export script are copied here, not the application code, so
# editing code never repeats the download.
#
# MODEL_RUN_ID is the run id of the champion that was approved for this image. It is
# required, and it is also the cache key: a new champion has a new run id, so this step
# runs again, and an unchanged champion reuses the cached model. The script stops with an
# error when the registry champion is a different run than the one expected.
#
# The DagsHub token comes from a build secret. It is never written into an image layer.
# ---------------------------------------------------------------------------
FROM python-deps AS model
ARG MLFLOW_TRACKING_URI=https://dagshub.com/haris-fayyaz/VoxTrace.mlflow
ARG MLFLOW_TRACKING_USERNAME=haris-fayyaz
ARG MODEL_RUN_ID
WORKDIR /build
COPY params.yaml ./
COPY scripts/fetch_champion.py scripts/fetch_champion.py
RUN --mount=type=secret,id=dagshub_token \
    test -n "${MODEL_RUN_ID}" \
    || { echo "MODEL_RUN_ID is not set. See docker-compose.override.yml for how to set it."; exit 1; }; \
    MLFLOW_TRACKING_PASSWORD="$(cat /run/secrets/dagshub_token)" \
    python scripts/fetch_champion.py --dest /model --expect-run-id "${MODEL_RUN_ID}"

# ---------------------------------------------------------------------------
# Stage: frontend-deps. Node packages, installed from the lock file only.
# ---------------------------------------------------------------------------
FROM node:${NODE_VERSION}-slim AS frontend-deps
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci

# ---------------------------------------------------------------------------
# Stage: frontend-build. Compiles the React app to static files.
# ---------------------------------------------------------------------------
FROM frontend-deps AS frontend-build
COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------------------
# Stage: runtime. The final image. Layers are ordered from rarest to most frequent change.
# ---------------------------------------------------------------------------
FROM base AS runtime

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app/src \
    # Where the server finds its files. docker-compose.yml overrides the rest at run time.
    VOXTRACE_MODEL_DIR=/app/model \
    VOXTRACE_REPORTS_DIR=/app/reports \
    VOXTRACE_FRONTEND_DIR=/app/frontend/dist \
    VOXTRACE_AUDIO_DIR=/app/runtime/audio \
    # Libraries that want a writable home or cache folder get one inside runtime/.
    HOME=/app/runtime \
    MPLCONFIGDIR=/app/runtime/.matplotlib \
    NUMBA_CACHE_DIR=/app/runtime/.numba

# The server runs as a normal user, never as root.
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app/runtime --no-create-home app
WORKDIR /app

# 2. Python packages
COPY --from=python-deps /opt/venv /opt/venv
# 4. The model
COPY --from=model /model ./model
# 5. Pipeline settings and evaluation reports
COPY params.yaml ./
COPY reports ./reports
# 6. Backend code. The package is found through PYTHONPATH, so there is nothing to install.
COPY src ./src
# 7. Built frontend
COPY --from=frontend-build /frontend/dist ./frontend/dist

# runtime/ holds the SQLite file and local audio when no database or S3 is configured.
RUN mkdir -p runtime/audio && chown -R app:app runtime
USER app

# Added last, so a new commit does not invalidate any layer above.
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.title="VoxTrace" \
      org.opencontainers.image.revision="${GIT_SHA}"

EXPOSE 8000

# Loading the model takes a while, so the first checks have a generous start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# One worker: every worker would load its own copy of the model into memory. The proxy
# flags make the server trust the X-Forwarded-* headers that Caddy sets.
CMD ["uvicorn", "--factory", "voxtrace.serving.api:create_default_app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
