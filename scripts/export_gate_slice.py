"""Export the CI evaluation gate slice to a small folder that is committed to git.

The gate slice is the fixed set of dev clips marked ``is_gate_slice`` in the subset manifest
(see ``sampling.gate_slice_per_class`` in ``params.yaml``). CI cannot download the full
dataset (about 1.2 GB), so this script copies only the features of those clips, never the
audio, into ``eval_gate/``. CI then scores the model on that folder.

Run it on a machine that has the DVC data (``dvc pull``)::

    python scripts/export_gate_slice.py
    python scripts/export_gate_slice.py --output-dir eval_gate --features-dir data/features

Output layout (the ``gate`` folder has the same layout as one split of ``data/features``,
so ``load_split_features(Path("eval_gate"), "gate", feature_set)`` reads it)::

    eval_gate/gate/{mfcc_stats,log_mel,labels}.npy
    eval_gate/manifest.csv     file_id, label, attack_id, same row order as the arrays
    eval_gate/README.md        what the folder is and where it comes from
    eval_gate/LICENSE.txt      attribution notice for ASVspoof 2019 (ODC-By 1.0)

Run it again after any change to the sampling, audio or feature settings, then commit the
folder. The script never reads or writes audio.
"""

import argparse
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from voxtrace.config import PATHS, Params, load_params
from voxtrace.constants import DATASET_NAME, LABEL_TO_INT, FeatureSet
from voxtrace.data.validation import check_gate_slice
from voxtrace.features.store import load_split_features, save_split_features

SOURCE_SPLIT = "dev"  # the gate slice is always drawn from the dev partition
GATE_SPLIT_NAME = "gate"  # folder name of the exported arrays inside the output folder
DEFAULT_OUTPUT_DIR = Path("eval_gate")

DATASET_DOI = "10.7488/ds/2555"
LICENSE_NAME = "Open Data Commons Attribution License (ODC-By) v1.0"
LICENSE_URL = "https://opendatacommons.org/licenses/by/1-0/"


class GateExportError(RuntimeError):
    """The manifest and the features do not describe the same clips."""


def select_gate_rows(subset: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the dev rows in feature order and a boolean mask of the gate rows.

    Row ``i`` of every feature file describes row ``i`` of the dev rows of the manifest,
    so the order must not change here.
    """
    problems = check_gate_slice(subset)
    if problems:
        raise GateExportError("\n".join(problems))
    dev = subset[subset["split"] == SOURCE_SPLIT].reset_index(drop=True)
    mask = dev["is_gate_slice"].to_numpy(dtype=bool)
    return dev, mask


def render_readme(
    clip_counts: dict[str, int], array_shapes: dict[str, tuple[int, ...]], params: Params
) -> str:
    """Text of ``eval_gate/README.md``."""
    shapes = "\n".join(
        f"- `{GATE_SPLIT_NAME}/{name}.npy`: shape {shape}"
        for name, shape in array_shapes.items()
        if name != "labels"
    )
    total = sum(clip_counts.values())
    per_class = params.sampling.gate_slice_per_class
    audio, features = params.audio, params.features
    return f"""# eval_gate

Small, fixed test set for the evaluation gate in the VoxTrace CI. It holds **features only,
no audio files**.

## Contents

{shapes}
- `{GATE_SPLIT_NAME}/labels.npy`: 0 = bonafide, 1 = spoof (same row order as the feature files)
- `manifest.csv`: `file_id`, `label`, `attack_id` for every row
- `LICENSE.txt`: licence and attribution notice

The set has {total} clips: {clip_counts["bonafide"]} bonafide and {clip_counts["spoof"]} spoof.
It is used only to check a model before deployment. Never train on it.

## Where it comes from

The clips are a fixed slice of the **dev** partition of the {DATASET_NAME} data
(seed {params.seed}, {per_class} clips per class, spoof clips spread over the attack types).
For each clip the audio was cut or repeat-padded to {audio.clip_seconds} seconds at
{audio.sample_rate_hz} Hz, then turned into MFCC statistics ({features.n_mfcc} coefficients)
and a log-mel spectrogram ({features.n_mels} mel bands, n_fft {features.n_fft},
hop {features.hop_length}) by the VoxTrace feature extraction stage.
The audio itself is not part of this folder.

Regenerate it with `python scripts/export_gate_slice.py` on a machine that has the DVC data.

## Attribution and licence

This folder is a derived database of the ASVspoof 2019 Logical Access (LA) database:
a subset of clips, converted from audio into features.

- Source: ASVspoof 2019 database, University of Edinburgh (Edinburgh DataShare),
  DOI [{DATASET_DOI}](https://doi.org/{DATASET_DOI}). See the dataset page for the full
  author list and the paper to cite.
- Licence: {LICENSE_NAME},
  <{LICENSE_URL}>.
  You may use, share and adapt this data, including commercially, if you credit the
  source above and keep this notice.
"""


def render_license(clip_total: int) -> str:
    """Text of ``eval_gate/LICENSE.txt``."""
    return f"""ASVspoof 2019 derived data: licence and attribution notice
=========================================================

The files in this folder are a derived database of the ASVspoof 2019 Logical Access (LA)
database. They contain features of {clip_total} dev clips (MFCC statistics and log-mel
spectrograms), not the original audio.

Source database:  ASVspoof 2019, University of Edinburgh (Edinburgh DataShare)
DOI:              https://doi.org/{DATASET_DOI}

Licence:          {LICENSE_NAME}
Full licence:     {LICENSE_URL}

You are free to share, create works from and adapt this database, including for commercial
use, as long as you credit the source database above and keep this notice with it.

Changes made to the source database: a fixed subset of {clip_total} dev clips was selected,
the audio was converted into features, and the audio was not copied.
"""


def export_gate_slice(
    manifest_path: Path, features_dir: Path, output_dir: Path, params: Params
) -> dict[str, Any]:
    """Write the gate slice features, manifest, README and licence. Returns a summary."""
    subset = pd.read_parquet(manifest_path)
    dev, mask = select_gate_rows(subset)

    mfcc_stats, labels = load_split_features(features_dir, SOURCE_SPLIT, FeatureSet.MFCC_STATS)
    log_mel, mel_labels = load_split_features(features_dir, SOURCE_SPLIT, FeatureSet.LOG_MEL)
    if len(dev) != len(labels) or len(dev) != len(log_mel):
        raise GateExportError(
            f"The manifest has {len(dev)} dev clips but the features have {len(labels)}. "
            "Run `dvc repro` (or `dvc pull`) so both come from the same run."
        )
    # Cheap proof that row i of the features is row i of the manifest.
    manifest_labels = dev["label"].map(LABEL_TO_INT).to_numpy(dtype=labels.dtype)
    if not (np.array_equal(manifest_labels, labels) and np.array_equal(labels, mel_labels)):
        raise GateExportError("Labels in the manifest and in the features disagree.")

    gate = dev[mask].reset_index(drop=True)
    gate_labels = labels[mask]

    # Start clean so a file from an older export can never stay behind.
    gate_dir = output_dir / GATE_SPLIT_NAME
    if gate_dir.exists():
        shutil.rmtree(gate_dir)
    save_split_features(output_dir, GATE_SPLIT_NAME, mfcc_stats[mask], log_mel[mask], gate_labels)
    gate[["file_id", "label", "attack_id"]].to_csv(output_dir / "manifest.csv", index=False)

    clip_counts = {
        "bonafide": int((gate_labels == LABEL_TO_INT["bonafide"]).sum()),
        "spoof": int((gate_labels == LABEL_TO_INT["spoof"]).sum()),
    }
    array_shapes = {
        FeatureSet.MFCC_STATS.value: tuple(mfcc_stats[mask].shape),
        FeatureSet.LOG_MEL.value: tuple(log_mel[mask].shape),
        "labels": tuple(gate_labels.shape),
    }
    (output_dir / "README.md").write_text(
        render_readme(clip_counts, array_shapes, params), encoding="utf-8"
    )
    (output_dir / "LICENSE.txt").write_text(render_license(len(gate)), encoding="utf-8")

    size_bytes = sum(path.stat().st_size for path in output_dir.rglob("*") if path.is_file())
    return {"clips": clip_counts, "shapes": array_shapes, "size_bytes": size_bytes}


def parse_arguments() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, default=PATHS.subset_manifest)
    parser.add_argument("--features-dir", type=Path, default=PATHS.features_dir)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    """Export the gate slice and print what was written."""
    arguments = parse_arguments()
    summary = export_gate_slice(
        arguments.manifest, arguments.features_dir, arguments.output_dir, load_params()
    )
    print(f"Wrote {arguments.output_dir}: {summary['clips']} clips")
    for name, shape in summary["shapes"].items():
        print(f"  {name}: {shape}")
    print(f"  total size: {summary['size_bytes'] / 1_000_000:.2f} MB")


if __name__ == "__main__":
    main()
