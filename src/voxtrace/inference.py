"""Score one audio file with the registered champion model.

The model, its model family, its feature set and its decision threshold are all read from
the MLflow Model Registry, so this works for whichever model currently holds the
``champion`` alias.

Run from the repository root::

    python -m voxtrace.inference path/to/recording.wav

Set ``MLFLOW_TRACKING_URI``, ``MLFLOW_TRACKING_USERNAME`` and ``MLFLOW_TRACKING_PASSWORD``
first, so the registry on DagsHub can be reached.
"""

import argparse
import json
import logging
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from voxtrace.config import AudioParams, Params, load_params
from voxtrace.constants import FeatureSet, ModelFamily
from voxtrace.features.audio import (
    compute_log_mel_spectrogram,
    compute_mfcc_statistics,
    fit_to_length,
    load_fixed_length_waveform,
)
from voxtrace.logging_utils import configure_logging
from voxtrace.models.scoring import load_model_from_run, score_spoof
from voxtrace.tracking import configure_mlflow

BONAFIDE_VERDICT = "bonafide"
SPOOF_VERDICT = "spoof"


@dataclass(frozen=True)
class ChampionModel:
    """A trained model together with everything needed to use it correctly."""

    run_id: str
    model_version: str
    model_family: ModelFamily
    feature_set: FeatureSet
    decision_threshold: float
    model: Any


@dataclass(frozen=True)
class Prediction:
    """Result of scoring one audio file."""

    file: str
    verdict: str
    spoof_score: float
    decision_threshold: float
    model_family: str
    feature_set: str
    model_version: str
    run_id: str


def load_champion(params: Params, run_id: str | None = None) -> ChampionModel:
    """Load the model that holds the champion alias, or the model of ``run_id`` if given."""
    configure_mlflow(params.mlflow)
    client = MlflowClient()
    version = "n/a (run id given)"
    if run_id is None:
        try:
            champion_version = client.get_model_version_by_alias(
                params.mlflow.registered_model_name, params.mlflow.champion_alias
            )
        except MlflowException as error:
            raise SystemExit(
                f"No '{params.mlflow.champion_alias}' model found for "
                f"'{params.mlflow.registered_model_name}'. Check MLFLOW_TRACKING_URI and "
                f"your DagsHub credentials.\n{error}"
            ) from error
        run_id, version = champion_version.run_id, str(champion_version.version)

    run = client.get_run(run_id)
    family = ModelFamily(run.data.tags["model_family"])
    return ChampionModel(
        run_id=run_id,
        model_version=version,
        model_family=family,
        feature_set=FeatureSet(run.data.tags["feature_set"]),
        decision_threshold=run.data.metrics["dev_decision_threshold"],
        model=load_model_from_run(run_id, family),
    )


def load_waveform(path: Path, audio: AudioParams) -> np.ndarray:
    """Load a recording as a fixed-length mono waveform.

    Uses the same loader as training. Formats it cannot decode, such as phone ``.m4a``
    files, fall back to librosa, which needs ffmpeg installed for those formats.
    """
    try:
        return load_fixed_length_waveform(path, audio)
    except RuntimeError:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore"
                )  # librosa warns that its ffmpeg fallback is deprecated
                waveform, _ = librosa.load(path, sr=audio.sample_rate_hz, mono=True)
        except Exception as error:
            raise SystemExit(
                f"Could not decode {path}. Convert it to WAV first, for example: "
                f"ffmpeg -i {path.name} recording.wav"
            ) from error
        return fit_to_length(waveform, audio.clip_samples)


def build_features(waveform: np.ndarray, feature_set: FeatureSet, params: Params) -> np.ndarray:
    """Compute the features the champion was trained on, as a batch of one clip."""
    if feature_set is FeatureSet.MFCC_STATS:
        return compute_mfcc_statistics(waveform, params.audio, params.features)[None]
    # Training stored spectrograms as float16, so do the same to match the training inputs.
    log_mel = compute_log_mel_spectrogram(waveform, params.audio, params.features)
    return log_mel.astype(np.float16)[None]


def predict_file(path: Path, champion: ChampionModel, params: Params) -> Prediction:
    """Score one recording and apply the champion's decision threshold."""
    waveform = load_waveform(path, params.audio)
    features = build_features(waveform, champion.feature_set, params)
    spoof_score = float(score_spoof(champion.model, champion.model_family, features)[0])
    is_spoof = spoof_score >= champion.decision_threshold
    return Prediction(
        file=path.name,
        verdict=SPOOF_VERDICT if is_spoof else BONAFIDE_VERDICT,
        spoof_score=spoof_score,
        decision_threshold=champion.decision_threshold,
        model_family=champion.model_family.value,
        feature_set=champion.feature_set.value,
        model_version=champion.model_version,
        run_id=champion.run_id,
    )


def format_prediction(prediction: Prediction) -> str:
    """Human-readable summary of a prediction."""
    meaning = "AI-generated or manipulated" if prediction.verdict == SPOOF_VERDICT else "human"
    return (
        f"File:         {prediction.file}\n"
        f"Verdict:      {prediction.verdict.upper()} ({meaning})\n"
        f"Spoof score:  {prediction.spoof_score:.4f} "
        f"(flagged as spoof at or above {prediction.decision_threshold:.4f})\n"
        f"Model:        {prediction.model_family} on {prediction.feature_set}, "
        f"registry version {prediction.model_version}"
    )


def parse_arguments() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_file", type=Path, help="recording to classify (wav, flac, mp3, ...)")
    parser.add_argument("--run-id", help="score with the model of this MLflow run instead")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    return parser.parse_args()


def main() -> None:
    """Classify one recording with the champion model."""
    configure_logging(logging.WARNING)
    arguments = parse_arguments()
    if not arguments.audio_file.is_file():
        raise SystemExit(f"Audio file not found: {arguments.audio_file}")

    params = load_params()
    champion = load_champion(params, arguments.run_id)
    prediction = predict_file(arguments.audio_file, champion, params)
    print(
        json.dumps(asdict(prediction), indent=2)
        if arguments.json
        else format_prediction(prediction)
    )


if __name__ == "__main__":
    main()
