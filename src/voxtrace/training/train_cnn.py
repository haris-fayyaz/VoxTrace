"""Train the log-mel CNN with early stopping and track it in MLflow.

Per-epoch curves are logged as ``epoch_train_loss``, ``epoch_dev_loss`` and
``epoch_dev_eer``. The final ``dev_*`` metrics come from the best epoch, which is chosen
by dev loss.

Run with ``python -m voxtrace.training.train_cnn``.
"""

import argparse
import copy
import logging
import time
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from voxtrace.config import CnnParams, load_params
from voxtrace.constants import (
    FEATURE_SET_BY_MODEL_FAMILY,
    MODEL_ARTIFACT_PATH,
    ModelFamily,
)
from voxtrace.evaluation.metrics import compute_eer
from voxtrace.evaluation.mlflow_logging import log_split_evaluation
from voxtrace.logging_utils import configure_logging
from voxtrace.models.cnn import LogMelCnn, predict_spoof_probabilities
from voxtrace.tracking import configure_mlflow, log_hyperparameters, training_run
from voxtrace.training.common import (
    SplitData,
    build_run_description,
    load_training_data,
    log_shared_parameters,
    set_global_seed,
)
from voxtrace.training.reports import TrainingReport, write_training_report

logger = logging.getLogger(__name__)

FAMILY = ModelFamily.CNN


def select_device() -> torch.device:
    """Use the GPU when one is available."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_train_loader(train: SplitData, params: CnnParams, seed: int) -> DataLoader:  # type: ignore[type-arg]
    """Shuffled mini-batches. Spectrograms stay float16 in memory and are cast per batch."""
    dataset = TensorDataset(
        torch.from_numpy(train.features),
        torch.from_numpy(train.labels.astype(np.float32)),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=params.batch_size, shuffle=True, generator=generator)


def train_one_epoch(
    model: LogMelCnn,
    loader: DataLoader,  # type: ignore[type-arg]
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    """Run one pass over the training data and return the mean training loss."""
    model.train()
    total_loss, seen = 0.0, 0
    for spectrograms, labels in loader:
        spectrograms, labels = spectrograms.float().to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_function(model(spectrograms), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        seen += len(labels)
    return total_loss / seen


def fit(
    model: LogMelCnn,
    data_train: SplitData,
    data_dev: SplitData,
    params: CnnParams,
    seed: int,
    device: torch.device,
) -> tuple[int, int]:
    """Train with early stopping on dev loss and restore the best weights.

    Returns ``(best_epoch, epochs_run)``.
    """
    loader = make_train_loader(data_train, params, seed)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params.learning_rate, weight_decay=params.weight_decay
    )
    loss_function = nn.BCEWithLogitsLoss()

    best_dev_loss, best_epoch, best_weights = (
        float("inf"),
        0,
        copy.deepcopy(model.state_dict()),
    )
    for epoch in range(1, params.epochs + 1):
        train_loss = train_one_epoch(model, loader, optimizer, loss_function, device)
        dev_scores = predict_spoof_probabilities(model, data_dev.features)
        dev_loss = float(log_loss(data_dev.labels, dev_scores, labels=[0, 1]))
        dev_eer, _ = compute_eer(data_dev.labels, dev_scores)

        mlflow.log_metrics(
            {
                "epoch_train_loss": train_loss,
                "epoch_dev_loss": dev_loss,
                "epoch_dev_eer": dev_eer,
            },
            step=epoch,
        )
        logger.info(
            "epoch %02d | train loss %.4f | dev loss %.4f | dev EER %.4f",
            epoch,
            train_loss,
            dev_loss,
            dev_eer,
        )

        if dev_loss < best_dev_loss:
            best_dev_loss, best_epoch = dev_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= params.early_stopping_patience:
            logger.info(
                "Early stopping: no dev loss improvement for %d epochs",
                epoch - best_epoch,
            )
            break

    model.load_state_dict(best_weights)
    return best_epoch, epoch


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line. With no arguments it behaves exactly as the champion stage."""
    parser = argparse.ArgumentParser(description="Train the log-mel CNN.")
    parser.add_argument(
        "--train-features-dir",
        type=Path,
        default=None,
        help="folder with the training features (default: data/features)",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="folder for the training report (default: reports/training)",
    )
    parser.add_argument("--role", choices=["champion", "challenger"], default="champion")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Train the CNN, evaluate it on dev, and log everything to MLflow."""
    arguments = parse_arguments(argv)
    configure_logging()
    params = load_params()
    feature_set = FEATURE_SET_BY_MODEL_FAMILY[FAMILY]
    data = load_training_data(feature_set, arguments.train_features_dir)
    device = select_device()

    set_global_seed(params.seed)
    train_features = data.train.features.astype(np.float32)
    model = LogMelCnn(
        dropout=params.cnn.dropout,
        input_mean=float(train_features.mean()),
        input_std=float(train_features.std()) + 1e-6,
    ).to(device)

    extra_tags = None if arguments.role == "champion" else {"role": arguments.role}
    configure_mlflow(params.mlflow)
    with training_run(
        FAMILY,
        feature_set,
        build_run_description(params, FAMILY, feature_set),
        extra_tags,
    ) as run:
        log_shared_parameters(params, data, FAMILY)
        log_hyperparameters(FAMILY, params.cnn)
        mlflow.log_param("training.device", device.type)

        logger.info("Training CNN on %d clips using %s", len(data.train.labels), device.type)
        started = time.perf_counter()
        best_epoch, epochs_run = fit(model, data.train, data.dev, params.cnn, params.seed, device)
        mlflow.log_metrics(
            {
                "training_seconds": time.perf_counter() - started,
                "best_epoch": best_epoch,
                "epochs_run": epochs_run,
            }
        )

        dev_scores = predict_spoof_probabilities(model, data.dev.features)
        dev_metrics = log_split_evaluation("dev", data.dev.labels, dev_scores)
        model.cpu()
        mlflow.pytorch.log_model(
            model,
            artifact_path=MODEL_ARTIFACT_PATH,
            input_example=data.dev.features[:2].astype(np.float32),
        )
        logger.info("cnn dev EER: %.4f (best epoch %d)", dev_metrics["dev_eer"], best_epoch)

        write_training_report(
            TrainingReport(
                run_id=run.info.run_id,
                model_family=FAMILY,
                feature_set=feature_set,
                decision_threshold=dev_metrics["dev_decision_threshold"],
                dev_metrics=dev_metrics,
            ),
            arguments.report_dir,
        )


if __name__ == "__main__":
    main()
