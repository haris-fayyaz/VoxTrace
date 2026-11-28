"""Classical baselines trained on MFCC statistics."""

from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from voxtrace.config import RandomForestParams, SvmParams


def build_svm(params: SvmParams) -> Pipeline:
    """Standardise the features, then classify with an SVM.

    Scaling matters for SVMs because MFCC coefficients have very different ranges.
    """
    classifier = SVC(C=params.C, kernel=params.kernel, gamma=params.gamma, class_weight="balanced")
    return make_pipeline(StandardScaler(), classifier)


def build_random_forest(params: RandomForestParams, seed: int) -> RandomForestClassifier:
    """Random Forest; trees do not need feature scaling."""
    return RandomForestClassifier(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )


def spoof_scores(model: Any, features: Any, uses_probabilities: bool) -> Any:
    """Return a spoof score per clip: probability for forests, margin for SVMs."""
    if uses_probabilities:
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)
