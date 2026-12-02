import pytest

from voxtrace.serving.confidence import margin_confidence


def test_score_on_the_threshold_is_undecided() -> None:
    assert margin_confidence(0.5, 0.5, 0.0, 1.0) == pytest.approx(0.5)


def test_score_at_either_end_of_the_range_is_fully_confident() -> None:
    assert margin_confidence(1.0, 0.5, 0.0, 1.0) == pytest.approx(1.0)
    assert margin_confidence(0.0, 0.5, 0.0, 1.0) == pytest.approx(1.0)


def test_score_beyond_the_range_is_capped() -> None:
    assert margin_confidence(5.0, 0.5, 0.0, 1.0) == 1.0
    assert margin_confidence(-5.0, 0.5, 0.0, 1.0) == 1.0


def test_each_side_is_scaled_by_its_own_distance_to_the_end() -> None:
    # Threshold 0.8: the spoof side has only 0.2 of room, the bonafide side has 0.8.
    assert margin_confidence(0.9, 0.8, 0.0, 1.0) == pytest.approx(0.75)
    assert margin_confidence(0.4, 0.8, 0.0, 1.0) == pytest.approx(0.75)
