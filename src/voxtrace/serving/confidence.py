"""Turn a spoof score into the confidence value shown to the user."""


def margin_confidence(score: float, threshold: float, low: float, high: float) -> float:
    """Return how far a score is from the decision threshold, from 0.5 to 1.0.

    * 0.5 means the score sits exactly on the threshold, so the model is undecided.
    * 1.0 means the score is at or beyond the end of its range on the side it was assigned
      to: ``high`` for a spoof verdict, ``low`` for a bonafide verdict.

    This is a margin, not a calibrated probability. A confidence of 0.9 does not mean the
    verdict is right nine times out of ten.
    """
    if score >= threshold:
        distance, span = score - threshold, high - threshold
    else:
        distance, span = threshold - score, threshold - low
    ratio = min(distance / span, 1.0) if span > 0 else 1.0
    return 0.5 + 0.5 * ratio
