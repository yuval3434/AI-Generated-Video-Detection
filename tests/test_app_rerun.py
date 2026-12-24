"""The whole app.py with fake models: a rerun shows the same report and does not run or load anything again."""

from html import unescape
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import detectors.gend_detector
import ui.content_section as section
import ui.risk_section as risk
import utils.audio
import utils.transcriber

APP = str(Path(__file__).resolve().parent.parent / "app.py")
FACE = {"prob": 0.2, "per_frame": [0.2, 0.3], "faces": [np.zeros((8, 8, 3), np.uint8)] * 2, "face_times": [0, 1],
        "frames_checked": 3, "frames_with_face": 2, "time_sec": 0.1}
SPEECH = {"language": "en", "sentences": [{"start": 0, "end": 2, "text": "Send the money today."}]}
CONTENT = {"score": 0.9, "signs": [], "explanation": "The speaker asks for money.", "time_sec": 1.0}


@pytest.fixture
def counts(monkeypatch, tmp_path):
    counts = {"load": 0, "face": 0, "speech": 0, "content": 0}
    counts["result"], counts["audio"] = CONTENT, np.ones(16000, np.float32)

    class Detector:
        def __init__(self):
            counts["load"] += 1

        def predict(self, path):
            counts["face"] += 1
            return FACE

    class Transcriber:
        def transcribe(self, audio):
            counts["speech"] += 1
            if isinstance(counts.get("transcript"), Exception):
                raise counts["transcript"]
            return SPEECH

    class Server:
        url = "http://fake"

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def layers(self):
            return "33/33"

    class Check:
        def __init__(self, server):
            pass

        def check(self, sentences):
            counts["content"] += 1
            if isinstance(counts["result"], Exception):
                raise counts["result"]
            return counts["result"]

    (tmp_path / "file").write_text("x")
    monkeypatch.setenv("LLAMA_SERVER", str(tmp_path / "file"))
    monkeypatch.setenv("LLM_MODEL_FILE", str(tmp_path / "file"))
    monkeypatch.setattr(detectors.gend_detector, "GenDDetector", Detector)
    monkeypatch.setattr(utils.transcriber, "Transcriber", Transcriber)
    monkeypatch.setattr(utils.audio, "extract_audio", lambda path: counts["audio"])
    monkeypatch.setattr(section, "LocalServer", Server)
    monkeypatch.setattr(section, "RUN_LOG", tmp_path / "log.csv")
    monkeypatch.setattr(section, "LLMCheck", Check)
    st.cache_resource.clear()
    yield counts
    st.cache_resource.clear()


@pytest.fixture
def video(tiny_video):
    return "clip.mp4", Path(tiny_video).read_bytes(), "video/mp4"


def done(counts: dict) -> list[int]:
    return [counts[name] for name in ("load", "face", "speech", "content")]


def page(at: AppTest) -> str:
    assert not at.exception
    return "\n".join(str(element.proto) for element in at.get("html"))


def start(video) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.file_uploader(key="video_file").set_value(video).run()
    return at


def test_rerun_keeps_the_report_and_runs_nothing(counts, video):
    at = start(video)
    assert done(counts) == [1, 0, 0, 0]
    at.button(key="analyze").click().run()
    first = page(at)
    assert "Scam risk" in first and "Send the money today." in first and "<b>No clear signs</b> · 20<" in first
    assert done(counts) == [1, 1, 1, 1]
    at.run().run()
    assert page(at) == first
    assert done(counts) == [1, 1, 1, 1]


def test_analyze_again_and_a_new_video_load_the_face_model_again(counts, video):
    at = start(video)
    at.button(key="analyze").click().run()
    at.button(key="again").click().run()
    assert done(counts) == [2, 2, 2, 2]
    at.file_uploader(key="video_file").set_value(("second.mp4", *video[1:])).run()
    assert "Scam risk" not in page(at)  # the old report is not shown for a new video
    at.button(key="analyze").click().run()
    assert "Scam risk" in page(at)
    assert done(counts) == [3, 3, 3, 3]


def test_failed_check_keeps_the_rest_and_is_not_tried_again(counts, video):
    counts["result"] = RuntimeError("no model")
    at = start(video)
    at.button(key="analyze").click().run()
    at.run()
    text = page(at)
    assert section.FAILED in text and "Scam risk" not in text
    assert "Send the money today." in text and "<b>No clear signs</b> · 20<" in text  # transcript and face score
    assert done(counts) == [1, 1, 1, 1]


@pytest.mark.parametrize("case", ["no audio", "transcription failed"])
def test_no_transcript_says_that_the_check_was_not_run(counts, video, case):
    if case == "no audio":
        counts["audio"] = None
    else:
        counts["transcript"] = RuntimeError("broken")
    at = start(video)
    at.button(key="analyze").click().run()
    text = page(at)
    assert (section.NO_SPEECH if case == "no audio" else section.NOT_RUN) in text
    assert "Scam risk" not in text and "<b>No clear signs</b> · 20<" in text
    assert counts["content"] == 0


LABEL = "Scam score (model estimate, not a probability)"


def scores(at: AppTest) -> list[str]:
    """The scam score in the open or closed Technical details, and nowhere else."""
    assert LABEL not in page(at)
    return [m.value for m in at.expander[-1].metric if m.label == LABEL] if at.expander else []


def test_scam_score_is_in_the_technical_details(counts, video):
    at = start(video)
    at.button(key="analyze").click().run()
    assert at.expander[-1].label == "Technical details"
    assert scores(at) == ["90"] and len(at.expander[-1].metric) == 4
    assert scores(at.run()) == ["90"]


def test_scam_score_is_shown_without_a_face(counts, video, monkeypatch):
    monkeypatch.setitem(FACE, "prob", None)
    monkeypatch.setitem(FACE, "faces", [])
    at = start(video)
    at.button(key="analyze").click().run()
    assert scores(at) == ["90"] and len(at.expander[-1].metric) == 1


def test_no_scam_score_after_a_failure(counts, video):
    counts["result"] = RuntimeError("no model")
    at = start(video)
    at.button(key="analyze").click().run()
    assert scores(at) == [] and len(at.expander[-1].metric) == 3


def test_interrupted_report_is_not_continued_by_a_rerun(counts, video):
    at = start(video)
    at.button(key="analyze").click().run()
    at.session_state["report"]["done"] = False
    del at.session_state["report"]["steps"]["content"]
    at.run()
    assert "Scam risk" not in page(at)
    assert counts["content"] == 1
    assert at.button(key="analyze")


def top(at: AppTest) -> str:
    """The combined result: everything above the face analysis."""
    text = page(at)
    return unescape(text[:text.index("Face analysis")])


HIGH, MEDIUM, LOW = (f"<span>Overall risk: {level}</span>" for level in ("High", "Medium", "Low"))
NO_FACE = {"prob": None, "faces": [], "per_frame": [], "frames_with_face": 0}
CLEAR, UNCLEAR, SIGNS = "No clear signs found", "Not conclusive", "Signs found"


@pytest.mark.parametrize("face, content, level, score, face_row, content_row, text", [
    ({"prob": 0.9}, 0.1, HIGH, 90, f"90</b> · {SIGNS}", f"10</b> · {CLEAR}", "The person may be fake. No clear scam signs in the speech."),
    ({"prob": 0.1}, 0.9, HIGH, 90, f"10</b> · {CLEAR}", f"90</b> · {SIGNS}", "The speech has scam signs. No clear signs that the person is fake."),
    ({"prob": 0.8}, 0.9, HIGH, 90, f"80</b> · {SIGNS}", f"90</b> · {SIGNS}", "The person may be fake, and the speech has scam signs."),
    ({"prob": 0.5}, 0.1, MEDIUM, 50, f"50</b> · {UNCLEAR}", f"10</b> · {CLEAR}", risk.FACE_UNCLEAR),
    ({"prob": 0.696}, 0.1, MEDIUM, 69, f"69</b> · {SIGNS}", f"10</b> · {CLEAR}", risk.FACE_FAKE),
    ({"prob": 0.1}, 0.05, LOW, 10, f"10</b> · {CLEAR}", f"5</b> · {CLEAR}", risk.LOW),
    ({"prob": 0.1}, RuntimeError("x"), risk.NO_LEVEL, None, f"10</b> · {CLEAR}", f"–</b> · {section.FAILED}", risk.NO_LEVEL_NOTE),
    ({"prob": 0.9}, RuntimeError("x"), HIGH, 90, f"90</b> · {SIGNS}", f"–</b> · {section.FAILED}", "The person may be fake."),
    (NO_FACE, 0.1, LOW, 10, f"–</b> · {risk.NO_FACE}", f"10</b> · {CLEAR}", "We couldn't check if the person is fake."),
    (NO_FACE, 0.9, HIGH, 90, f"–</b> · {risk.NO_FACE}", f"90</b> · {SIGNS}", "We couldn't check if the person is fake."),
    (NO_FACE, RuntimeError("x"), risk.NO_LEVEL, None, f"–</b> · {risk.NO_FACE}", f"–</b> · {section.FAILED}",
     "We couldn't check the person or the speech."),
])
def test_combined_level(counts, video, monkeypatch, face, content, level, score, face_row, content_row, text):
    for name, value in face.items():
        monkeypatch.setitem(FACE, name, value)
    counts["result"] = content if isinstance(content, Exception) else CONTENT | {"score": content}
    at = start(video)
    at.button(key="analyze").click().run()
    shown = top(at)
    for expected in (level, f"<b>Face: {face_row}<", "<b>Voice: –</b> · Not available yet<", f"<b>Content: {content_row}<", text):
        assert expected in shown
    assert (f"<b>{score}</b>{level}" in shown) == (score is not None)
    assert sum(other in shown for other in (HIGH, MEDIUM, LOW, risk.NO_LEVEL)) == 1
    assert risk.NOT_PROBABILITY in [caption.value for caption in at.caption]
    assert risk.CHECKING not in page(at) and "likely real" not in page(at).lower()
    if face["prob"] is not None:  # the same number in the face part
        assert f"</b> · {int(face['prob'] * 1000) // 10}<" in page(at)[page(at).index("Face analysis"):]
    before = done(counts)
    assert top(at.run()) == shown and done(counts) == before


def test_no_sound_is_skipped_but_a_failed_transcription_is_not_low(counts, video):
    audio, counts["audio"] = counts["audio"], None
    at = start(video)
    at.button(key="analyze").click().run()
    assert LOW in top(at) and f"Content: –</b> · {section.NO_SPEECH}" in top(at)
    counts["audio"], counts["transcript"] = audio, RuntimeError("broken")
    at.button(key="again").click().run()
    assert risk.NO_LEVEL in top(at) and section.NO_TRANSCRIPT in top(at)


def test_no_level_while_the_checks_run(counts, video, monkeypatch):
    shown = []
    monkeypatch.setattr(risk, "show_checking", lambda: shown.append("checking"))
    monkeypatch.setattr(risk, "show_risk", lambda checks, note: shown.append(done(counts)))
    start(video).button(key="analyze").click().run()
    assert shown == ["checking", [1, 1, 1, 1]]
