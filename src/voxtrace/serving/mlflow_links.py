"""Links from the web interface to the matching MLflow run pages."""

import logging

import mlflow
from mlflow import MlflowClient

logger = logging.getLogger(__name__)

WEB_URI_PREFIXES = ("http://", "https://")


class RunLinks:
    """Builds links to MLflow run pages. Without a web tracking server there are no links."""

    def __init__(self, base_url: str | None = None, experiment_id: str | None = None) -> None:
        self._base_url = base_url
        self._experiment_id = experiment_id

    @classmethod
    def for_run(cls, run_id: str) -> "RunLinks":
        """Find the experiment of ``run_id`` and prepare links to runs of the same experiment.

        Links are optional, so a lookup failure is logged and never stops the server.
        """
        tracking_uri = mlflow.get_tracking_uri()
        if not tracking_uri.startswith(WEB_URI_PREFIXES):
            return cls()
        try:
            experiment_id = MlflowClient().get_run(run_id).info.experiment_id
        except Exception:
            logger.warning("Could not look up the MLflow experiment, run links are disabled.")
            return cls()
        return cls(tracking_uri.rstrip("/"), experiment_id)

    def run_url(self, run_id: str) -> str | None:
        """Return the page of a run, or ``None`` when links are not available."""
        if self._base_url is None or self._experiment_id is None:
            return None
        return f"{self._base_url}/#/experiments/{self._experiment_id}/runs/{run_id}"
