"""Retraining runs only on confirmed drift, and stops at the first failed step."""

import subprocess

from voxtrace import retraining


def test_only_confirmed_drift_triggers_retraining() -> None:
    assert retraining.should_retrain({"status": "drift_detected"})
    assert not retraining.should_retrain({"status": "stable"})
    assert not retraining.should_retrain({"status": "insufficient_data"})
    assert not retraining.should_retrain({"status": "not_available"})


def test_stable_traffic_runs_nothing(monkeypatch) -> None:
    monkeypatch.setattr(retraining, "fetch_drift", lambda url: {"status": "stable"})
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda command, check: calls.append(command))
    assert retraining.main([]) == 0
    assert calls == []


def test_drift_runs_retraining_then_promotion(monkeypatch) -> None:
    monkeypatch.setattr(retraining, "fetch_drift", lambda url: {"status": "drift_detected"})
    commands: list[list[str]] = []

    def fake_run(command, check):
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert retraining.main([]) == 0
    assert commands == list(retraining.RETRAIN_COMMANDS)


def test_failed_step_stops_the_chain(monkeypatch) -> None:
    monkeypatch.setattr(retraining, "fetch_drift", lambda url: {"status": "drift_detected"})
    commands: list[list[str]] = []

    def fake_run(command, check):
        commands.append(list(command))
        return subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert retraining.main([]) == 3
    assert len(commands) == 1
