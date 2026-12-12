"""Streamlit dashboard: upload a video and check whether it is likely a deepfake."""

import os
import tempfile

import streamlit as st

from utils.video import video_duration

# --- Detector: change this one line to switch models ---
# from detectors.dummy_detector import DummyDetector; DETECTOR = DummyDetector
from detectors.gend_detector import GenDDetector; DETECTOR = GenDDetector

REAL_BELOW = 0.4  # prob < REAL_BELOW  -> Likely real
FAKE_ABOVE = 0.6  # prob > FAKE_ABOVE  -> Likely fake
MAX_SECONDS = 60
FILE_TYPES = ["mp4", "mov", "webm"]


@st.cache_resource
def load_detector():
    return DETECTOR()


def verdict(prob: float) -> tuple[str, str]:
    if prob < REAL_BELOW:
        return "Likely real", "#2e7d32"
    if prob > FAKE_ABOVE:
        return "Likely fake", "#c62828"
    return "Uncertain", "#f9a825"


def face_section(result: dict) -> None:
    if result["prob"] is None:
        st.warning("No face found in the video, so the face check could not run.")
    else:
        label, color = verdict(result["prob"])
        st.markdown(
            f"<div style='font-size:4rem;font-weight:700;color:{color};line-height:1'>"
            f"{result['prob']:.2f}</div>"
            f"<div style='font-size:1.5rem;color:{color}'>{label}</div>",
            unsafe_allow_html=True,
        )
        st.caption("0 = real, 1 = fake")

    with st.expander("Details", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames checked", result["frames_checked"])
        c2.metric("Frames with a face", result["frames_with_face"])
        c3.metric("Time taken", f"{result['time_sec']:.1f} s")
        if result["per_frame"]:
            st.line_chart(result["per_frame"], x_label="Frame with face", y_label="Fake probability")


# Each check: (key in results, title, render function). Add voice/content checks here later.
SECTIONS = [
    ("face", "Face check", face_section),
]


def run_checks(path: str) -> dict:
    """Run every check on the video. Returns {key: result or Exception}."""
    results = {}
    try:
        results["face"] = load_detector().predict(path)
    except Exception as e:
        results["face"] = e
    return results


def show_results(results: dict) -> None:
    for key, title, render in SECTIONS:
        if key not in results:
            continue
        with st.container(border=True):
            st.subheader(title)
            if isinstance(results[key], Exception):
                st.error(f"Sorry, this check failed: {results[key]}")
            else:
                render(results[key])


def main() -> None:
    st.set_page_config(page_title="Deepfake Video Check", page_icon="🎬")
    st.title("Deepfake Video Check")
    st.write(f"Upload a short video (up to {MAX_SECONDS} seconds) to check whether it may be AI-generated.")

    with st.spinner("Loading model..."):
        load_detector()

    upload = st.file_uploader("Video file", type=FILE_TYPES)
    if upload is None:
        return

    suffix = os.path.splitext(upload.name)[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(upload.getbuffer())
        path = tmp.name

    try:
        st.video(upload)
        st.caption("If the preview doesn't play in your browser (e.g. iPhone .mov), analysis still works.")

        try:
            duration = video_duration(path)
        except ValueError:
            st.error("This file couldn't be opened as a video. Please try a different file.")
            return
        if duration is not None and duration > MAX_SECONDS:
            st.error(f"This video is {duration:.0f} seconds long. Please upload one of {MAX_SECONDS} seconds or less.")
            return

        if st.button("Analyze", type="primary"):
            with st.spinner("Analyzing video..."):
                results = run_checks(path)
            show_results(results)
    finally:
        os.remove(path)


main()
