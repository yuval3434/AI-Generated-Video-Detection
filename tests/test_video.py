import numpy as np
import pytest

from utils.video import frame_times, sample_frames


def test_one_frame_per_second_as_rgb(tiny_video):
    frames = sample_frames(tiny_video, fps=1)
    assert len(frames) == 3
    for frame in frames:
        assert frame.shape == (48, 64, 3) and frame.dtype == np.uint8
    # Frames must be RGB: red, green, blue in that order
    for frame, channel in zip(frames, [0, 1, 2]):
        assert np.argmax(frame.reshape(-1, 3).mean(axis=0)) == channel


def test_max_frames(tiny_video):
    assert len(sample_frames(tiny_video, fps=10, max_frames=5)) == 5


def test_frame_times_match_sampled_frames(tiny_video):
    assert frame_times(tiny_video, n_frames=3) == pytest.approx([0, 1, 2])
    assert frame_times(tiny_video, n_frames=4, fps=10) == pytest.approx([0, 0.1, 0.2, 0.3])


def test_missing_file_raises(tmp_path):
    with pytest.raises(ValueError):
        sample_frames(str(tmp_path / "missing.mp4"))
