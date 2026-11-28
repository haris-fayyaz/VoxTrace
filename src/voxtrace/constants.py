"""Project-wide constants shared by the data, feature, training and registry code."""

from enum import StrEnum

# Dataset ---------------------------------------------------------------------------
DATASET_NAME = "ASVspoof2019-LA"
TASK_NAME = "bonafide-vs-spoof-speech-detection"

SPLITS: tuple[str, ...] = ("train", "dev", "eval")

LABEL_BONAFIDE = "bonafide"
LABEL_SPOOF = "spoof"
LABEL_TO_INT: dict[str, int] = {LABEL_BONAFIDE: 0, LABEL_SPOOF: 1}
NO_ATTACK_MARKER = "-"  # attack id used by the protocol files for bonafide clips

# Models ----------------------------------------------------------------------------
MODEL_ARTIFACT_PATH = "model"  # folder name of the model inside every MLflow run


class FeatureSet(StrEnum):
    """Feature representations produced by the feature extraction stage."""

    MFCC_STATS = "mfcc_stats"  # mean and std of MFCCs, one flat vector per clip
    LOG_MEL = "log_mel"  # log-mel spectrogram, one 2D array per clip


class ModelFamily(StrEnum):
    """Model types compared in the experiments."""

    SVM = "svm"
    RANDOM_FOREST = "random_forest"
    CNN = "cnn"


# Each model family trains on one feature set.
FEATURE_SET_BY_MODEL_FAMILY: dict[ModelFamily, FeatureSet] = {
    ModelFamily.SVM: FeatureSet.MFCC_STATS,
    ModelFamily.RANDOM_FOREST: FeatureSet.MFCC_STATS,
    ModelFamily.CNN: FeatureSet.LOG_MEL,
}
