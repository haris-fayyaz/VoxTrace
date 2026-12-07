"""Exporting the champion to a folder and loading it back without the registry."""

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import mlflow
import mlflow.sklearn
import numpy as np
import pytest
from mlflow import MlflowClient
from sklearn.svm import SVC

from voxtrace.constants import MODEL_ARTIFACT_PATH, FeatureSet, ModelFamily
from voxtrace.models.scoring import score_spoof
from voxtrace.serving.bundle import BundleError, load_bundle, read_bundle_info
from voxtrace.serving.settings import ServingSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTERED_NAME = "voxtrace-spoof-detector"


def load_fetch_script() -> ModuleType:
    """Import scripts/fetch_champion.py, which is a script and not part of the package."""
    spec = importlib.util.spec_from_file_location(
        "fetch_champion", PROJECT_ROOT / "scripts" / "fetch_champion.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def registry(tmp_path: Path) -> Iterator[str]:
    """A throwaway MLflow registry whose champion is a tiny SVM. Returns the champion run id."""
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_registry_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    rng = np.random.default_rng(0)
    features = rng.normal(size=(40, 4))
    labels = np.array([0, 1] * 20)
    model = SVC().fit(features, labels)
    experiment = mlflow.create_experiment(
        "test", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    with mlflow.start_run(experiment_id=experiment) as run:
        mlflow.set_tags({"model_family": "svm", "feature_set": "mfcc_stats"})
        mlflow.log_metric("dev_decision_threshold", 0.25)
        mlflow.sklearn.log_model(model, MODEL_ARTIFACT_PATH)
    client = MlflowClient()
    client.create_registered_model(REGISTERED_NAME)
    version = client.create_model_version(
        REGISTERED_NAME, f"{run.info.artifact_uri}/{MODEL_ARTIFACT_PATH}", run.info.run_id
    )
    client.set_registered_model_alias(REGISTERED_NAME, "champion", version.version)
    yield run.info.run_id
    mlflow.set_tracking_uri("sqlite:///mlflow.db")


def test_export_then_load_without_the_registry(registry: str, tmp_path: Path) -> None:
    script = load_fetch_script()
    destination = tmp_path / "bundle"
    bundle = script.export_champion(PROJECT_ROOT / "params.yaml", destination, None)
    assert bundle["run_id"] == registry
    assert bundle["from_alias"] is True

    # Point MLflow somewhere empty: loading must not need the registry any more.
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'empty.db'}")
    champion, links, info = load_bundle(destination)
    assert champion.run_id == registry
    assert champion.model_family is ModelFamily.SVM
    assert champion.feature_set is FeatureSet.MFCC_STATS
    assert champion.decision_threshold == pytest.approx(0.25)
    assert info.from_alias is True
    assert links.run_url(registry) is None  # a local SQLite registry has no web pages
    scores = score_spoof(champion.model, champion.model_family, np.zeros((2, 4)))
    assert scores.shape == (2,)


def test_export_of_a_given_run_is_not_marked_as_champion(registry: str, tmp_path: Path) -> None:
    script = load_fetch_script()
    bundle = script.export_champion(PROJECT_ROOT / "params.yaml", tmp_path / "pinned", registry)
    assert bundle["from_alias"] is False


def test_incomplete_bundle_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(BundleError, match=r"bundle\.json"):
        read_bundle_info(tmp_path)
    (tmp_path / "bundle.json").write_text(json.dumps({"run_id": "x"}), encoding="utf-8")
    with pytest.raises(BundleError, match="incomplete"):
        read_bundle_info(tmp_path)


def test_model_dir_setting_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOXTRACE_MODEL_DIR", raising=False)
    assert ServingSettings.from_environment().model_dir is None
    monkeypatch.setenv("VOXTRACE_MODEL_DIR", "/app/model")
    assert ServingSettings.from_environment().model_dir == Path("/app/model")
