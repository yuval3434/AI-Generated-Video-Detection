"""Turn sound samples into bar heights for a waveform picture."""

import numpy as np


def bar_heights(samples: np.ndarray, bars: int) -> list[float]:
    """Return the loudest level in each of `bars` equal parts, scaled so the loudest part is 1."""
    if len(samples) == 0:
        return []
    peaks = np.array([np.abs(part).max() for part in np.array_split(samples, min(bars, len(samples)))])
    loudest = peaks.max()
    return (peaks / loudest if loudest > 0 else peaks).tolist()
