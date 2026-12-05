"""Export the champion model from the MLflow registry to a plain folder.

The Docker build runs this once, so the image carries the model and the running server
never needs the registry. The script imports only mlflow and PyYAML on purpose: the build
layer that runs it then stays cached until the model or ``params.yaml`` changes, and not
every time application code changes.

Usage::

    python scripts/fetch_champion.py --dest model            # model with the champion alias
    python scripts/fetch_champion.py --dest model --run-id X # a specific run instead
    python scripts/fetch_champion.py --print-run-id          # only print the champion run id
    python scripts/fetch_champion.py --expect-run-id X       # fail if the champion is not X

Set ``MLFLOW_TRACKING_URI``, ``MLFLOW_TRACKING_USERNAME`` and ``MLFLOW_TRACKING_PASSWORD``
first so the registry on DagsHub can be reached.
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow import MlflowClient

MODEL_ARTIFACT_PATH = "model"  # keep in sync with voxtrace.constants.MODEL_ARTIFACT_PATH
BUNDLE_FILE = "bundle.json"  # keep in sync with voxtrace.serving.bundle.BUNDLE_FILE
WEB_URI_PREFIXES = ("http://", "https://")


def resolve_champion(params_file: Path, run_id: str | None) -> tuple[str, str]:
    """Return ``(run_id, registry_version)`` of the champion, or of ``run_id`` when given."""
    if run_id is not None:
        return run_id, "n/a (run id given)"
    params: dict[str, Any] = yaml.safe_load(params_file.read_text(encoding="utf-8"))
    registry = params["mlflow"]
    version = MlflowClient().get_model_version_by_alias(
        registry["registered_model_name"], registry["champion_alias"]
    )
    return version.run_id, str(version.version)


def export_champion(params_file: Path, destination: Path, run_id: str | None) -> dict[str, Any]:
    """Download the model of the champion run and write ``bundle.json`` next to it."""
    resolved_run_id, version = resolve_champion(params_file, run_id)
    run = MlflowClient().get_run(resolved_run_id)

    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{resolved_run_id}/{MODEL_ARTIFACT_PATH}",
        dst_path=str(destination),
    )

    tracking_uri = mlflow.get_tracking_uri()
    bundle = {
        "run_id": resolved_run_id,
        "model_version": version,
        "model_family": run.data.tags["model_family"],
        "feature_set": run.data.tags["feature_set"],
        "decision_threshold": run.data.metrics["dev_decision_threshold"],
        "from_alias": run_id is None,
        "mlflow_web_url": (
            tracking_uri.rstrip("/") if tracking_uri.startswith(WEB_URI_PREFIXES) else None
        ),
        "experiment_id": run.info.experiment_id,
    }
    (destination / BUNDLE_FILE).write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def parse_arguments() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, default=Path("model"), help="folder to write")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--run-id", help="export this run instead of the champion")
    parser.add_argument(
        "--print-run-id", action="store_true", help="print the champion run id and exit"
    )
    parser.add_argument(
        "--expect-run-id",
        help="stop with an error when the champion is a different run, so an image always "
        "contains the model that was approved for it",
    )
    return parser.parse_args()


def main() -> None:
    """Export the champion, or just print its run id."""
    arguments = parse_arguments()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    if arguments.print_run_id:
        print(resolve_champion(arguments.params, arguments.run_id)[0])
        return
    if arguments.expect_run_id:
        champion_run_id = resolve_champion(arguments.params, arguments.run_id)[0]
        if champion_run_id != arguments.expect_run_id:
            raise SystemExit(
                f"The champion is run {champion_run_id}, but run {arguments.expect_run_id} "
                "was expected. Start the build again with the current champion run id."
            )
    bundle = export_champion(arguments.params, arguments.dest, arguments.run_id)
    print(
        f"Exported run {bundle['run_id']} (registry version {bundle['model_version']}, "
        f"{bundle['model_family']}) to {arguments.dest}"
    )


if __name__ == "__main__":
    main()
