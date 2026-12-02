"""Labels used by the web interface for the two possible verdicts."""

from typing import Literal

from voxtrace.inference import BONAFIDE_VERDICT

Prediction = Literal["bona_fide", "spoof"]


def to_api_label(verdict: str) -> Prediction:
    """Map the internal verdict ('bonafide' / 'spoof') to the label the web interface uses."""
    return "bona_fide" if verdict == BONAFIDE_VERDICT else "spoof"
