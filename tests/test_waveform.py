import numpy as np
import pytest

from utils.waveform import bar_heights


def test_bars_follow_the_sound():
    samples = np.array([0.1, -0.2, 0.0, 0.0, 0.3, -0.4], np.float32)
    assert bar_heights(samples, bars=3) == pytest.approx([0.5, 0, 1])


def test_silence_and_no_samples():
    assert bar_heights(np.zeros(100, np.float32), bars=4) == [0, 0, 0, 0]
    assert bar_heights(np.zeros(0, np.float32), bars=4) == []
