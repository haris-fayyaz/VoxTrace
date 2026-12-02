"""Serve the built React app from the same origin as the API."""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)

NO_CACHE = {"Cache-Control": "no-cache"}  # index.html must never be stale after a deploy


def mount_frontend(app: FastAPI, dist_dir: Path) -> bool:
    """Serve ``dist_dir`` at ``/``, with ``index.html`` for unknown paths so routing works.

    Returns ``False`` when the app has not been built, so the caller can serve a notice.
    """
    index = dist_dir / "index.html"
    if not index.is_file():
        logger.warning("Frontend build not found at %s, only the API is served.", dist_dir)
        return False

    root = dist_dir.resolve()
    app.mount("/assets", StaticFiles(directory=root / "assets", check_dir=False), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def serve_app(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "Unknown API endpoint.")
        candidate = (root / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        return FileResponse(index, headers=NO_CACHE)

    return True
