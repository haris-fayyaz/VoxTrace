"""A model exported to a plain folder, so the server can start without the MLflow registry.

``scripts/fetch_champion.py`` writes the folder while the Docker image is built. The server
then loads the model from disk. It needs no network access and no DagsHub login, and the
image always contains exactly one known model version.

Layout of the folder::

    bundle.json   run id, registry version, model family, threshold and run link details
    model/        the MLflow model folder of that run
"""

import json
from dataclasses import dataclass
from pathlib import Path

from voxtrace.constants import FeatureSet, ModelFamily
from voxtrace.inference import ChampionModel
from voxtrace.models.scoring import load_model_from_uri
from voxtrace.serving.mlflow_links import RunLinks

BUNDLE_FILE = "bundle.json"
MODEL_FOLDER = "model"


class BundleError(Exception):
    """Raised when the model folder is missing or incomplete."""


@dataclass(frozen=True)
class BundleInfo:
    """What ``bundle.json`` says about the exported model."""

    run_id: str
    model_version: str
    model_family: ModelFamily
    feature_set: FeatureSet
    decision_threshold: float
    from_alias: bool  # True when the model held the champion alias at export time
    mlflow_web_url: str | None  # base URL of the tracking server, for links to the run page
    experiment_id: str | None


def read_bundle_info(bundle_dir: Path) -> BundleInfo:
    """Read ``bundle.json``."""
    info_path = bundle_dir / BUNDLE_FILE
    if not info_path.is_file():
        raise BundleError(f"No {BUNDLE_FILE} in {bundle_dir}. Was the model exported?")
    raw = json.loads(info_path.read_text(encoding="utf-8"))
    try:
        return BundleInfo(
            run_id=raw["run_id"],
            model_version=raw["model_version"],
            model_family=ModelFamily(raw["model_family"]),
            feature_set=FeatureSet(raw["feature_set"]),
            decision_threshold=float(raw["decision_threshold"]),
            from_alias=bool(raw["from_alias"]),
            mlflow_web_url=raw.get("mlflow_web_url"),
            experiment_id=raw.get("experiment_id"),
        )
    except (KeyError, ValueError) as error:
        raise BundleError(f"{info_path} is incomplete or invalid: {error}") from error


def load_bundle(bundle_dir: Path) -> tuple[ChampionModel, RunLinks, BundleInfo]:
    """Load the exported model, the links to its MLflow run and the export details."""
    info = read_bundle_info(bundle_dir)
    model_path = bundle_dir / MODEL_FOLDER
    if not model_path.is_dir():
        raise BundleError(f"No {MODEL_FOLDER} folder in {bundle_dir}.")
    champion = ChampionModel(
        run_id=info.run_id,
        model_version=info.model_version,
        model_family=info.model_family,
        feature_set=info.feature_set,
        decision_threshold=info.decision_threshold,
        model=load_model_from_uri(str(model_path), info.model_family),
    )
    return champion, RunLinks(info.mlflow_web_url, info.experiment_id), info
