"""Split a long recording into the fixed-length windows the models were trained on."""

from dataclasses import dataclass

import numpy as np

from voxtrace.features.audio import fit_to_length


@dataclass(frozen=True)
class Window:
    """One slice of a recording, with its position in samples."""

    start_sample: int
    end_sample: int  # end of the real audio, even when the window itself was padded
    samples: np.ndarray


def split_into_windows(
    waveform: np.ndarray, window_samples: int, hop_samples: int, min_tail_samples: int
) -> list[Window]:
    """Cut a waveform into overlapping windows of exactly ``window_samples``.

    * A recording no longer than one window becomes a single window, repeat-padded like
      in training.
    * Otherwise windows start every ``hop_samples``. If more than ``min_tail_samples`` of
      audio is left after the last window, one more window aligned to the end covers it.
    """
    if waveform.size <= window_samples:
        padded = fit_to_length(waveform, window_samples)
        return [Window(0, int(waveform.size), padded)]

    starts = list(range(0, waveform.size - window_samples + 1, hop_samples))
    uncovered = waveform.size - (starts[-1] + window_samples)
    if uncovered >= min_tail_samples:
        starts.append(waveform.size - window_samples)
    return [Window(s, s + window_samples, waveform[s : s + window_samples]) for s in starts]
