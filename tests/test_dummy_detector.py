from detectors.base import Detector
from detectors.dummy_detector import DummyDetector

KEYS = {"prob", "frames_checked", "frames_with_face", "per_frame", "time_sec"}


def check_result(result):
    """Output format agreed in detectors/base.py."""
    assert set(result) == KEYS
    assert isinstance(result["frames_checked"], int) and isinstance(result["frames_with_face"], int)
    assert isinstance(result["per_frame"], list) and isinstance(result["time_sec"], float)
    assert len(result["per_frame"]) == result["frames_with_face"] <= result["frames_checked"]
    assert all(0 <= p <= 1 for p in result["per_frame"])
    if result["frames_with_face"] == 0:
        assert result["prob"] is None
    else:
        assert 0 <= result["prob"] <= 1


def test_dummy_output_matches_interface(tiny_video):
    assert issubclass(DummyDetector, Detector)
    results = [DummyDetector(seed=s).predict(tiny_video) for s in range(30)]
    for result in results:
        check_result(result)
        assert result["frames_checked"] == 3  # tiny_video is 3 s at fps=1
    assert any(r["prob"] is None for r in results)  # the "no face" case is covered too
