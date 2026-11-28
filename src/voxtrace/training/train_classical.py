"""Train an SVM or Random Forest baseline on MFCC statistics and track it in MLflow.

Run with ``python -m voxtrace.training.train_classical --model svm`` or
``--model random_forest``.
"""

import argparse
import logging
import time
from typing import Any

import mlflow
import mlflow.sklearn

from voxtrace.config import Params, load_params
from voxtrace.constants import FEATURE_SET_BY_MODEL_FAMILY, MODEL_ARTIFACT_PATH, ModelFamily
from voxtrace.evaluation.mlflow_logging import log_split_evaluation
from voxtrace.logging_utils import configure_logging
from voxtrace.models.classical import build_random_forest, build_svm
from voxtrace.models.scoring import score_spoof
from voxtrace.tracking import configure_mlflow, log_hyperparameters, training_run
from voxtrace.training.common import (
    build_run_description,
    load_training_data,
    log_shared_parameters,
    set_global_seed,
)
from voxtrace.training.reports import TrainingReport, write_training_report

logger = logging.getLogger(__name__)

CLASSICAL_FAMILIES = (ModelFamily.SVM, ModelFamily.RANDOM_FOREST)


def build_model(family: ModelFamily, params: Params) -> tuple[Any, Any]:
    """Return the untrained model and its hyperparameters."""
    if family is ModelFamily.SVM:
        return build_svm(params.svm), params.svm
    return build_random_forest(params.random_forest, params.seed), params.random_forest


def parse_arguments() -> ModelFamily:
    """Read which classical model to train from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=[f.value for f in CLASSICAL_FAMILIES])
    return ModelFamily(parser.parse_args().model)


def main() -> None:
    """Train one classical model, evaluate it on dev, and log everything to MLflow."""
    configure_logging()
    family = parse_arguments()
    params = load_params()
    feature_set = FEATURE_SET_BY_MODEL_FAMILY[family]
    data = load_training_data(feature_set)
    model, hyperparameters = build_model(family, params)

    configure_mlflow(params.mlflow)
    with training_run(
        family, feature_set, build_run_description(params, family, feature_set)
    ) as run:
        set_global_seed(params.seed)
        log_shared_parameters(params, data, family)
        log_hyperparameters(family, hyperparameters)

        logger.info("Training %s on %d clips", family.value, len(data.train.labels))
        started = time.perf_counter()
        model.fit(data.train.features, data.train.labels)
        mlflow.log_metric("training_seconds", time.perf_counter() - started)

        dev_scores = score_spoof(model, family, data.dev.features)
        dev_metrics = log_split_evaluation("dev", data.dev.labels, dev_scores)
        mlflow.sklearn.log_model(
            model, artifact_path=MODEL_ARTIFACT_PATH, input_example=data.dev.features[:5]
        )
        logger.info("%s dev EER: %.4f", family.value, dev_metrics["dev_eer"])

        write_training_report(
            TrainingReport(
                run_id=run.info.run_id,
                model_family=family,
                feature_set=feature_set,
                decision_threshold=dev_metrics["dev_decision_threshold"],
                dev_metrics=dev_metrics,
            )
        )


if __name__ == "__main__":
    main()
