"""Create a tiny fake ASVspoof 2019 LA dataset for debugging the pipeline on a laptop.

The folder layout, protocol format and file names match the real dataset, so the whole
pipeline runs on it unchanged. The audio is synthetic and only meant for testing code.

Usage::

    python scripts/make_mock_asvspoof.py --output-dir mock_asvspoof/LA
    set VOXTRACE_ASVSPOOF_ROOT=mock_asvspoof/LA
    set VOXTRACE_PARAMS_FILE=params.smoke.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE_HZ = 16000
TRAIN_DEV_ATTACKS = ("A01", "A02", "A03", "A04", "A05", "A06")
EVAL_ATTACKS = tuple(f"A{number:02d}" for number in range(7, 20))

# split -> (file id letter, first speaker number, spoof attack ids)
SPLIT_SETTINGS: dict[str, tuple[str, int, tuple[str, ...]]] = {
    "train": ("T", 1, TRAIN_DEV_ATTACKS),
    "dev": ("D", 100, TRAIN_DEV_ATTACKS),
    "eval": ("E", 200, EVAL_ATTACKS),
}
PROTOCOL_NAMES = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}


def synthesize_clip(rng: np.random.Generator, is_spoof: bool) -> np.ndarray:
    """Make a voice-like tone. Spoof clips get quantisation noise and a high buzz."""
    duration = rng.uniform(1.0, 6.0)  # mixes clips shorter and longer than 4 s
    time = np.arange(int(duration * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
    pitch = rng.uniform(90.0, 250.0)
    voice = sum(np.sin(2 * np.pi * pitch * k * time) / k for k in range(1, 6))
    voice *= 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2.0, 5.0) * time)
    signal = voice / 4.0 + rng.normal(0.0, 0.01, time.size)
    if is_spoof:
        signal = np.round(signal * 12.0) / 12.0
        signal += 0.03 * np.sin(2 * np.pi * rng.uniform(5000.0, 7000.0) * time)
    return np.clip(signal, -1.0, 1.0).astype(np.float32)


def write_split(
    root: Path, split: str, bonafide_count: int, spoof_per_attack: int, rng: np.random.Generator
) -> int:
    """Write the audio and protocol file of one split. Returns the number of clips."""
    letter, first_speaker, attacks = SPLIT_SETTINGS[split]
    speakers = [f"LA_{first_speaker + index:04d}" for index in range(10)]
    audio_dir = root / f"ASVspoof2019_LA_{split}" / "flac"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str | None, bool]] = [(None, False)] * bonafide_count
    rows += [(attack, True) for attack in attacks for _ in range(spoof_per_attack)]
    lines = []
    for index, (attack, is_spoof) in enumerate(rows):
        file_id = f"LA_{letter}_{1000000 + index}"
        speaker = speakers[index % len(speakers)]
        sf.write(audio_dir / f"{file_id}.flac", synthesize_clip(rng, is_spoof), SAMPLE_RATE_HZ)
        label = "spoof" if is_spoof else "bonafide"
        lines.append(f"{speaker} {file_id} - {attack or '-'} {label}")

    protocol_dir = root / "ASVspoof2019_LA_cm_protocols"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    (protocol_dir / PROTOCOL_NAMES[split]).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(rows)


def main() -> None:
    """Generate the mock dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bonafide-per-split", type=int, default=60)
    parser.add_argument("--spoof-per-attack", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    for split in SPLIT_SETTINGS:
        count = write_split(
            args.output_dir, split, args.bonafide_per_split, args.spoof_per_attack, rng
        )
        print(f"{split}: wrote {count} clips")


if __name__ == "__main__":
    main()
