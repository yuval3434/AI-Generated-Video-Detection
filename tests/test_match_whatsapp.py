import numpy as np
import pytest

from match_whatsapp import face_region, find_twin, match, match_all, whole

BOX = [(0.25, 0.25, 0.75, 0.75)]


def picture(seed, face_seed):
    """One 80x80 grey frame: a random background with a random 'face' in the middle."""
    frame = np.random.default_rng(seed).integers(0, 256, (80, 80)).astype(np.uint8)
    frame[20:60, 20:60] = np.random.default_rng(face_seed).integers(0, 256, (40, 40))
    return [frame]


@pytest.fixture
def originals():
    frames = {"real/sdfvd_v1.mp4": picture(1, 10), "real/sdfvd_v2.mp4": picture(2, 20),
              "fake/sdfvd_vs1.mp4": picture(1, 11), "fake/sdfvd_vs2.mp4": picture(2, 21)}
    return {f: {"label": int(f.startswith("fake")), "whole": whole(p), "boxes": BOX, "face": face_region(p, BOX),
                "face_in_twin_box": face_region(p, BOX)} for f, p in frames.items()}


def test_find_twin(originals):
    assert find_twin("fake/sdfvd_vs2.mp4", originals) == "real/sdfvd_v2.mp4"


def test_match_finds_the_original(originals):
    result = match(picture(2, 21), 1, originals)
    assert result["original"] == "fake/sdfvd_vs2.mp4"
    assert result["problems"] == []


def test_match_stops_on_wrong_folder(originals):
    assert any("wrong folder" in p for p in match(picture(2, 21), 0, originals)["problems"])


def test_match_stops_on_unknown_video(originals):
    problems = " ".join(match(picture(3, 30), 0, originals)["problems"])
    assert "no close original" in problems and "two originals are close" in problems


def test_two_copies_of_one_original_are_uncertain(originals, monkeypatch):
    monkeypatch.setattr("match_whatsapp.read_points", lambda path: picture(1, 10))
    assert all(r["problems"] for r in match_all([("a.mp4", 0), ("b.mp4", 0)], originals))
