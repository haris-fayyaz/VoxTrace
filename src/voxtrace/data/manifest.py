"""Stage 1: turn the official ASVspoof 2019 LA protocol files into one manifest.

The manifest is built from the countermeasure (CM) protocol files, never by scanning the
audio folders. The audio folders also hold ASV enrollment clips that are not part of the
spoof detection task, so scanning them would add clips that have no label.

Run with ``python -m voxtrace.data.manifest``.
"""

import hashlib
import logging
from pathlib import Path

import pandas as pd

from voxtrace.config import PATHS, resolve_asvspoof_root
from voxtrace.constants import LABEL_BONAFIDE, LABEL_SPOOF, SPLITS
from voxtrace.logging_utils import configure_logging

logger = logging.getLogger(__name__)

PROTOCOL_FILE_NAMES: dict[str, str] = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}
PROTOCOL_FOLDER_NAME = "ASVspoof2019_LA_cm_protocols"
PROTOCOL_COLUMNS = ["speaker_id", "file_id", "environment_id", "attack_id", "label"]
MANIFEST_COLUMNS = ["file_id", "speaker_id", "attack_id", "label", "split", "source_relative_path"]


def read_cm_protocol(protocol_path: Path, split: str) -> pd.DataFrame:
    """Read one CM protocol file.

    Each line looks like ``LA_0079 LA_T_1138215 - - bonafide`` and holds the speaker id,
    the file id, an unused environment column, the attack id and the label.
    """
    frame = pd.read_csv(protocol_path, sep=r"\s+", header=None, names=PROTOCOL_COLUMNS, dtype=str)
    if frame.isna().any().any():
        raise ValueError(f"Malformed protocol file, found empty fields: {protocol_path}")
    unknown_labels = set(frame["label"]) - {LABEL_BONAFIDE, LABEL_SPOOF}
    if unknown_labels:
        raise ValueError(f"Unknown labels {sorted(unknown_labels)} in {protocol_path}")

    frame["split"] = split
    frame["source_relative_path"] = (
        "ASVspoof2019_LA_" + split + "/flac/" + frame["file_id"] + ".flac"
    )
    return frame[MANIFEST_COLUMNS]


def build_full_manifest(asvspoof_root: Path) -> pd.DataFrame:
    """Combine the train, dev and eval protocols into one manifest."""
    frames = []
    for split in SPLITS:
        protocol_path = asvspoof_root / PROTOCOL_FOLDER_NAME / PROTOCOL_FILE_NAMES[split]
        if not protocol_path.is_file():
            raise FileNotFoundError(f"Protocol file not found: {protocol_path}")
        frames.append(read_cm_protocol(protocol_path, split))
    return pd.concat(frames, ignore_index=True)


def fingerprint_clip_set(manifest: pd.DataFrame) -> str:
    """Return a short hash that identifies the exact set of clips in a manifest.

    It is logged to MLflow so every run can be traced back to its data version.
    """
    joined_ids = "\n".join(sorted(manifest["file_id"]))
    return hashlib.sha256(joined_ids.encode("utf-8")).hexdigest()[:12]


def main() -> None:
    """Build and save the full manifest."""
    configure_logging()
    manifest = build_full_manifest(resolve_asvspoof_root())
    PATHS.full_manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(PATHS.full_manifest, index=False)

    summary = manifest.groupby(["split", "label"]).size().unstack(fill_value=0)
    logger.info("Full manifest written to %s\n%s", PATHS.full_manifest, summary)


if __name__ == "__main__":
    main()
