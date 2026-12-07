# eval_gate

Small, fixed test set for the evaluation gate in the VoxTrace CI. It holds **features only,
no audio files**.

## Contents

- `gate/mfcc_stats.npy`: shape (300, 80)
- `gate/log_mel.npy`: shape (300, 64, 126)
- `gate/labels.npy`: 0 = bonafide, 1 = spoof (same row order as the feature files)
- `manifest.csv`: `file_id`, `label`, `attack_id` for every row
- `LICENSE.txt`: licence and attribution notice

The set has 300 clips: 150 bonafide and 150 spoof.
It is used only to check a model before deployment. Never train on it.

## Where it comes from

The clips are a fixed slice of the **dev** partition of the ASVspoof2019-LA data
(seed 42, 150 clips per class, spoof clips spread over the attack types).
For each clip the audio was cut or repeat-padded to 4.0 seconds at
16000 Hz, then turned into MFCC statistics (40 coefficients)
and a log-mel spectrogram (64 mel bands, n_fft 1024,
hop 512) by the VoxTrace feature extraction stage.
The audio itself is not part of this folder.

Regenerate it with `python scripts/export_gate_slice.py` on a machine that has the DVC data.

## Attribution and licence

This folder is a derived database of the ASVspoof 2019 Logical Access (LA) database:
a subset of clips, converted from audio into features.

- Source: ASVspoof 2019 database, University of Edinburgh (Edinburgh DataShare),
  DOI [10.7488/ds/2555](https://doi.org/10.7488/ds/2555). See the dataset page for the full
  author list and the paper to cite.
- Licence: Open Data Commons Attribution License (ODC-By) v1.0,
  <https://opendatacommons.org/licenses/by/1-0/>.
  You may use, share and adapt this data, including commercially, if you credit the
  source above and keep this notice.
