"""The promotion rule: the gate must pass, the challenger must win, and blocked candidates
never move the alias."""

from voxtrace.promotion import apply_decision, decide_promotion, rollback


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        self.calls.append((name, alias, version))


def test_failed_gate_blocks_promotion_even_when_better() -> None:
    decision = decide_promotion(gate_exit_code=1, challenger_eer=0.01, champion_eer=0.05)
    assert not decision.promoted
    assert "gate" in decision.reason


def test_unset_gate_limits_block_promotion() -> None:
    # eval_gate exits 2 when a limit is not set, and that must block too.
    assert not decide_promotion(gate_exit_code=2, challenger_eer=0.01, champion_eer=0.05).promoted


def test_worse_challenger_is_blocked() -> None:
    assert not decide_promotion(0, 0.06, 0.05).promoted


def test_equal_eer_is_blocked() -> None:
    assert not decide_promotion(0, 0.05, 0.05).promoted


def test_passing_gate_and_better_eer_promotes() -> None:
    assert decide_promotion(0, 0.04, 0.05).promoted


def test_blocked_candidate_never_moves_the_alias() -> None:
    client = FakeClient()
    apply_decision(client, "voxtrace", "champion", decide_promotion(1, 0.01, 0.05), 3)
    assert client.calls == []


def test_promoted_candidate_moves_the_alias() -> None:
    client = FakeClient()
    apply_decision(client, "voxtrace", "champion", decide_promotion(0, 0.04, 0.05), 3)
    assert client.calls == [("voxtrace", "champion", "3")]


def test_rollback_moves_the_alias_back_without_checks() -> None:
    client = FakeClient()
    rollback(2, client=client)
    assert len(client.calls) == 1
    assert client.calls[0][2] == "2"
