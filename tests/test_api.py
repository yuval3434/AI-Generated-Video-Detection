"""Tests for the upload API. They use the dummy detector, so no model download is needed.

Run from the repository root:
    pytest
"""

import os

import cv2
import numpy as np
import pytest

os.environ["DETECTOR"] = "dummy"

from fastapi.testclient import TestClient  # noqa: E402

from backend import app as app_module  # noqa: E402


def make_video(path, seconds=2, fps=10, size=(320, 240)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(seconds * fps):
        frame = np.full((size[1], size[0], 3), (i * 5) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def client():
    with TestClient(app_module.app) as c:
        yield c


def upload(client, path, name=None):
    with open(path, "rb") as f:
        return client.post("/api/analyze", files={"file": (name or path.name, f, "video/mp4")})


def test_rejects_wrong_format(client, tmp_path):
    p = tmp_path / "notes.pdf"
    p.write_bytes(b"not a video")
    r = upload(client, p)
    assert r.status_code == 400
    assert "Unsupported format" in r.json()["detail"]


def test_rejects_long_video(client, tmp_path):
    p = make_video(tmp_path / "long.mp4", seconds=61, fps=2)
    r = upload(client, p)
    assert r.status_code == 400
    assert "too long" in r.json()["detail"]


def test_no_face_found(client, tmp_path):
    p = make_video(tmp_path / "blank.mp4")
    r = upload(client, p)
    assert r.status_code == 200
    body = r.json()
    assert body["score"] is None
    assert body["label"] == "No face found"
    assert body["frames_checked"] > 0


def test_score_with_faces(client, tmp_path, monkeypatch):
    # Pretend every frame has a face, so we test the scoring path.
    monkeypatch.setattr(app_module, "crop_largest_face", lambda frame: frame[:, :, ::-1])
    p = make_video(tmp_path / "talking.mp4")
    r = upload(client, p)
    assert r.status_code == 200
    body = r.json()
    assert body["score"] == 0.5
    assert body["label"] == "Uncertain"
    assert body["faces_found"] == body["frames_checked"] == len(body["per_frame"])


def test_labels():
    assert app_module.score_to_label(0.1) == "Likely real"
    assert app_module.score_to_label(0.5) == "Uncertain"
    assert app_module.score_to_label(0.9) == "Likely fake"


def test_uploaded_file_is_deleted(client, tmp_path, monkeypatch):
    seen = {}
    real_run = app_module.run_analysis

    def spy(path):
        seen["path"] = path
        return real_run(path)

    monkeypatch.setattr(app_module, "run_analysis", spy)
    upload(client, make_video(tmp_path / "v.mp4"))
    assert not os.path.exists(seen["path"])
