# VoxTrace: An MLOps-Driven, Robust AI Voice Spoofing Detection System

VoxTrace classifies speech as **bonafide** (human) or **spoof** (AI-generated or manipulated).
The focus of the project is the machine learning lifecycle around the model: versioned data,
automatic validation, leakage-free splits, tracked experiments, a model registry, and a
pipeline that anyone can reproduce with one command.

This repository currently covers the training half of the lifecycle. Serving, CI/CD,
monitoring and retraining are added in the next phase.

## Pipeline

```
ASVspoof 2019 LA protocols
        |
build_manifest      read the official CM protocol files (never scan audio folders)
        |
sample_subset       balanced, attack-stratified subset inside each official partition
        |
validate_data       schema, file health, speaker-disjoint splits, class balance
        |
extract_features    MFCC statistics (SVM, Random Forest) and log-mel spectrograms (CNN)
        |
train_svm / train_random_forest / train_cnn      every run tracked in MLflow
        |
register_champion   lowest dev EER wins, tested once on eval, registered as "champion"
```

Every stage is defined in `dvc.yaml`. Every tunable value lives in `params.yaml`.

## Design decisions

- **Speaker-disjoint evaluation.** The official train, dev and eval partitions share no
  speakers. Sampling happens inside each partition, and `validate_data` fails the pipeline if
  any speaker or file appears in two splits.
- **Balanced classes.** Each split holds as many bonafide as spoof clips. Spoof clips are
  spread evenly across attack types, so no single attack dominates.
- **Honest evaluation.** Models are compared on dev. The eval partition is used once, for the
  chosen champion only, with the decision threshold fixed on dev.
- **EER as the headline metric.** Equal error rate is the standard metric for spoof
  detection. Spoof recall, precision, F1 and ROC AUC are logged as well.
- **Reproducibility.** Fixed seeds, versioned data (DVC), versioned parameters, and a
  dataset fingerprint logged with every MLflow run.

## What you see in MLflow

- **Experiment:** `voxtrace-spoof-detection`
- **Run names:** `svm-mfcc-stats`, `random-forest-mfcc-stats`, `cnn-log-mel`
- **Parameters:** grouped by prefix, for example `svm.C`, `cnn.learning_rate`,
  `audio.clip_seconds`, `features.n_mfcc`, `dataset.clip_set_fingerprint`
- **Metrics:** `dev_eer`, `dev_roc_auc`, `dev_recall_spoof`, `dev_recall_bonafide`,
  `dev_f1_spoof`, `dev_accuracy`, `dev_decision_threshold`; the champion also gets `test_*`
- **CNN curves:** `epoch_train_loss`, `epoch_dev_loss`, `epoch_dev_eer`
- **Artifacts:** model, ROC curve, confusion matrix, and a copy of `params.yaml`
- **Registry:** model `voxtrace-spoof-detector`, alias `champion`

## Project structure

```
src/voxtrace/
  config.py            typed access to params.yaml
  constants.py         labels, splits, model and feature enums
  data/                manifest, sampling, validation
  features/            audio loading, feature computation, feature storage
  models/              SVM and Random Forest builders, CNN, scoring
  evaluation/          metrics (EER and more), plots, MLflow logging
  training/            training scripts and shared helpers
  tracking.py          MLflow setup and naming
  registry.py          champion selection and registration
scripts/make_mock_asvspoof.py   tiny fake dataset for debugging on a laptop
notebooks/kaggle_pipeline_launcher.ipynb   runs the pipeline on Kaggle
```

## Setup

```
python -m venv .venv          # Python 3.11
pip install -r requirements.txt
```

## Run on the real dataset (Kaggle)

Open `notebooks/kaggle_pipeline_launcher.ipynb` on Kaggle and run the cells in order.
Locally, set `VOXTRACE_ASVSPOOF_ROOT` to the folder that contains `ASVspoof2019_LA_train`,
`ASVspoof2019_LA_dev`, `ASVspoof2019_LA_eval` and `ASVspoof2019_LA_cm_protocols`, then run
`dvc repro`.

## Smoke test on a laptop with fake data

```
python scripts/make_mock_asvspoof.py --output-dir mock_asvspoof/LA
set VOXTRACE_ASVSPOOF_ROOT=mock_asvspoof/LA
set VOXTRACE_PARAMS_FILE=params.smoke.yaml
python -m voxtrace.data.manifest
python -m voxtrace.data.sampling
python -m voxtrace.data.validation## Monitoring and retraining

- **Drift:** the API logs a summary of each recording. `/api/drift` compares the last 24 hours with the training reference (PSI per feature, KS test on scores). Grafana gets the same values from `/metrics`.
- **Retrain on drift:** `python -m voxtrace.retraining --api-url <url>` retrains only when the status is `drift_detected`. It runs `dvc repro augment train_challenger`, then `python -m voxtrace.promotion`.
- **Augmentation:** the challenger trains on noise, reverb, telephone band-limiting and codec-compressed copies of the training clips. Labels do not change.
- **Promotion:** the challenger gets the `champion` alias only if it passes the evaluation gate (`scripts/eval_gate.py`) and has a lower EER than the champion on the held-out microphone set.
- **Rollback:** `python -m voxtrace.promotion --rollback <version>` moves the alias back to an earlier version.
- **Limitation:** the held-out set is made with the same augmentation recipe as the training data. It measures how well the model handles that recipe, not real microphones. Real recordings should replace it before the model is trusted in production.
python -m voxtrace.features.extraction
python -m voxtrace.training.train_classical --model svm
python -m voxtrace.training.train_classical --model random_forest
python -m voxtrace.training.train_cnn
python -m voxtrace.registry
```

Without `MLFLOW_TRACKING_URI`, runs are stored in a local `mlflow.db`. Use `set` on Windows
CMD and `$env:NAME="value"` in PowerShell. On macOS or Linux use `export`.

## Dataset

[ASVspoof 2019 Logical Access](https://datashare.ed.ac.uk/handle/10283/3336). Raw audio is not
stored in this repository. The balanced subset and extracted features are versioned with DVC.



## Monitoring and retraining

- **Drift:** the API logs a summary of each recording. `/api/drift` compares the last 24 hours with the training reference (PSI per feature, KS test on scores). Grafana gets the same values from `/metrics`.
- **Retrain on drift:** `python -m voxtrace.retraining --api-url <url>` retrains only when the status is `drift_detected`. It runs `dvc repro augment train_challenger`, then `python -m voxtrace.promotion`.
- **Augmentation:** the challenger trains on noise, reverb, telephone band-limiting and codec-compressed copies of the training clips. Labels do not change.
- **Promotion:** the challenger gets the `champion` alias only if it passes the evaluation gate (`scripts/eval_gate.py`) and has a lower EER than the champion on the held-out microphone set.
- **Rollback:** `python -m voxtrace.promotion --rollback <version>` moves the alias back to an earlier version.
- **Limitation:** the held-out set is made with the same augmentation recipe as the training data. It measures how well the model handles that recipe, not real microphones. Real recordings should replace it before the model is trusted in production.