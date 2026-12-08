"""Retrain when the live traffic drifts, then run the promotion checks.

Run with ``python -m voxtrace.retraining --api-url http://localhost:8000``. It reads /api/drift
from the running service. Only when the status is ``drift_detected`` does it run the DVC stages
``augment`` and ``train_challenger``, then ``python -m voxtrace.promotion``.
"""

import argparse
import json
import subprocess
import sys
import urllib.request
from typing import Any

DRIFT_ENDPOINT = "/api/drift"
DRIFT_DETECTED = "drift_detected"
RETRAIN_COMMANDS: tuple[list[str], ...] = (
    ["dvc", "repro", "augment", "train_challenger"],
    [sys.executable, "-m", "voxtrace.promotion"],
)


def should_retrain(drift: dict[str, Any]) -> bool:
    """Retrain only on a confirmed drift. Too little data or a missing reference does not count."""
    return drift.get("status") == DRIFT_DETECTED


def fetch_drift(api_url: str) -> dict[str, Any]:
    """Read the drift status from the running service."""
    with urllib.request.urlopen(api_url.rstrip("/") + DRIFT_ENDPOINT, timeout=10) as response:
        data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
    return data


def main(argv: list[str] | None = None) -> int:
    """Check drift and, when it is detected, retrain and try to promote."""
    parser = argparse.ArgumentParser(description="Retrain on drift, then promote if it passes.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    arguments = parser.parse_args(argv)

    drift = fetch_drift(arguments.api_url)
    if not should_retrain(drift):
        print(f"Drift status is '{drift.get('status')}'. Nothing to retrain.")
        return 0
    print("Drift detected. Retraining the challenger.")
    for command in RETRAIN_COMMANDS:
        code = subprocess.run(command, check=False).returncode
        if code != 0:
            print(f"Stopped: {' '.join(command)} exited with {code}.")
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
