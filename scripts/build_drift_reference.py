"""Write the drift reference: statistics of the dev set, for the live drift check.

Run it once after the champion changes, then commit ``reports/drift_reference.json``::

    python scripts/fetch_champion.py --dest model --expect-run-id "$MODEL_RUN_ID"
    python scripts/build_drift_reference.py --model-dir model

It needs ``data/features`` (``dvc pull``) and the model folder the Docker image contains.
It reads the dev split only. No audio is loaded and nothing is sent anywhere.
What it saves, from the dev clips:

- per feature (see ``FEATURE_NAMES`` in ``voxtrace.monitoring.drift``): mean, spread, bin
  borders and the share of clips in each bin (what PSI compares against)
- a sample of the champion's spoof scores on the dev set (what the KS test compares against)

Exit codes: 0 written, 2 could not run.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from voxtrace.config import PATHS, load_params
from voxtrace.constants import FeatureSet
from voxtrace.features.store import load_split_features
from voxtrace.models.scoring import score_spoof
from voxtrace.monitoring.drift import build_reference, summarize_log_mel
from voxtrace.serving.bundle import BundleError, load_bundle

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path("model")
DEFAULT_OUTPUT = Path("reports/drift_reference.json")
DEV_SPLIT = "dev"
CHUNK = 500  # clips summarised at once, keeps memory small (float16 -> float64 is 4x bigger)

EXIT_WRITTEN = 0
EXIT_CANNOT_RUN = 2


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--features-dir", type=Path, default=PATHS.features_dir)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the reference from the dev split and write it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_arguments(argv)
    params = load_params()
    try:
        champion, _, info = load_bundle(args.model_dir)
        log_mel, labels = load_split_features(args.features_dir, DEV_SPLIT, FeatureSet.LOG_MEL)
        # The model may use another feature set than log-mel. Score with the one it was trained on.
        if champion.feature_set is FeatureSet.LOG_MEL:
            model_input = log_mel
        else:
            model_input, _ = load_split_features(args.features_dir, DEV_SPLIT, champion.feature_set)
    except (BundleError, FileNotFoundError) as error:
        logger.error("Cannot build the reference: %s", error)
        return EXIT_CANNOT_RUN

    summary = np.concatenate(
        [
            summarize_log_mel(log_mel[start : start + CHUNK])
            for start in range(0, len(log_mel), CHUNK)
        ]
    )
    scores = np.asarray(score_spoof(champion.model, champion.model_family, model_input))
    reference = build_reference(summary, scores, model_run_id=info.run_id, seed=params.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reference.to_dict(), indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Wrote %s: %d dev clips (%d bonafide, %d spoof), model run %s",
        args.output,
        reference.n_samples,
        int((labels == 0).sum()),
        int((labels == 1).sum()),
        info.run_id,
    )
    return EXIT_WRITTEN


if __name__ == "__main__":
    sys.exit(main())
