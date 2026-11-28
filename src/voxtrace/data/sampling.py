"""Stage 2: draw a balanced, attack-stratified subset and copy its audio into the repo.

Rules, applied inside each official partition so the speaker-disjoint split is kept:

* the same number of bonafide and spoof clips,
* spoof clips spread as evenly as possible across attack types,
* a fixed seed, so the same subset is drawn every time.

Run with ``python -m voxtrace.data.sampling``.
"""

import logging
import shutil
from pathlib import Path

import pandas as pd

from voxtrace.config import PATHS, SamplingParams, load_params, resolve_asvspoof_root
from voxtrace.constants import LABEL_BONAFIDE, LABEL_SPOOF, SPLITS
from voxtrace.logging_utils import configure_logging

logger = logging.getLogger(__name__)

SUBSET_COLUMNS = [
    "file_id",
    "speaker_id",
    "attack_id",
    "label",
    "split",
    "is_gate_slice",
    "audio_path",
]


def allocate_evenly(available: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` across groups as evenly as possible without exceeding any group size.

    Example: ``allocate_evenly({"A01": 100, "A02": 3, "A03": 100}, 30)`` gives
    ``{"A01": 14, "A02": 3, "A03": 13}``. A small group is used up first and its unused
    share is passed on to the larger groups.
    """
    if total > sum(available.values()):
        raise ValueError(f"Cannot draw {total} clips from only {sum(available.values())}.")

    allocation = dict.fromkeys(available, 0)
    open_groups = sorted(group for group, count in available.items() if count > 0)
    remaining = total
    while remaining > 0 and open_groups:
        base_share, extra = divmod(remaining, len(open_groups))
        still_open = []
        for position, group in enumerate(open_groups):
            wanted = base_share + (1 if position < extra else 0)
            granted = min(wanted, available[group] - allocation[group])
            allocation[group] += granted
            remaining -= granted
            if allocation[group] < available[group]:
                still_open.append(group)
        open_groups = still_open
    return allocation


def sample_balanced(clips: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Draw ``per_class`` bonafide clips and ``per_class`` spoof clips, stratified by attack."""
    bonafide = clips[clips["label"] == LABEL_BONAFIDE]
    spoof = clips[clips["label"] == LABEL_SPOOF]
    if len(bonafide) < per_class:
        raise ValueError(f"Only {len(bonafide)} bonafide clips available, need {per_class}.")

    attack_sizes = {
        str(attack): int(size) for attack, size in spoof.groupby("attack_id").size().items()
    }
    quota = allocate_evenly(attack_sizes, per_class)

    parts = [bonafide.sample(n=per_class, random_state=seed)]
    for attack_id, attack_clips in spoof.groupby("attack_id"):
        if quota[str(attack_id)] > 0:
            parts.append(attack_clips.sample(n=quota[str(attack_id)], random_state=seed))
    return pd.concat(parts).sort_values("file_id").reset_index(drop=True)


def build_subset_manifest(
    full_manifest: pd.DataFrame, params: SamplingParams, seed: int
) -> pd.DataFrame:
    """Sample every split and mark the fixed dev slice used by the CI evaluation gate."""
    split_subsets = []
    for split in SPLITS:
        split_clips = full_manifest[full_manifest["split"] == split]
        subset = sample_balanced(split_clips, params.per_class(split), seed)
        subset["is_gate_slice"] = False
        if split == "dev":
            gate_slice = sample_balanced(subset, params.gate_slice_per_class, seed)
            subset["is_gate_slice"] = subset["file_id"].isin(gate_slice["file_id"])
        split_subsets.append(subset)
    return pd.concat(split_subsets, ignore_index=True)


def copy_subset_audio(subset: pd.DataFrame, asvspoof_root: Path, destination: Path) -> pd.DataFrame:
    """Copy the selected clips into ``destination/<split>/`` and record their repo paths."""
    audio_paths = []
    for split, file_id, relative_path in zip(
        subset["split"], subset["file_id"], subset["source_relative_path"], strict=True
    ):
        target = destination / split / f"{file_id}.flac"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(asvspoof_root / relative_path, target)
        audio_paths.append(target.as_posix())

    result = subset.assign(audio_path=audio_paths)
    return result[SUBSET_COLUMNS]


def main() -> None:
    """Sample the subset, copy its audio and save the subset manifest."""
    configure_logging()
    params = load_params()
    full_manifest = pd.read_parquet(PATHS.full_manifest)

    subset = build_subset_manifest(full_manifest, params.sampling, params.seed)
    subset = copy_subset_audio(subset, resolve_asvspoof_root(), PATHS.subset_audio_dir)

    PATHS.subset_manifest.parent.mkdir(parents=True, exist_ok=True)
    subset.to_parquet(PATHS.subset_manifest, index=False)
    logger.info("Subset manifest written to %s", PATHS.subset_manifest)
    logger.info(
        "Clips per split and label:\n%s", subset.groupby(["split", "label"]).size().unstack()
    )


if __name__ == "__main__":
    main()
