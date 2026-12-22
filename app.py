"""Streamlit dashboard: upload a video and check whether it is likely a deepfake."""

import base64
import html
import os
import subprocess
import tempfile
from pathlib import Path

import altair as alt  # installed with streamlit
import imageio_ffmpeg
import pandas as pd
import streamlit as st
import yaml

from utils.audio import extract_audio
from utils.faces import split_suspicious
from utils.transcriber import LANGUAGES, Transcriber
from utils.video import video_duration

# --- Detector: change this one line to switch models ---
# from detectors.dummy_detector import DummyDetector; DETECTOR = DummyDetector
from detectors.gend_detector import GenDDetector; DETECTOR = GenDDetector

ROOT = Path(__file__).parent
_THRESHOLDS = yaml.safe_load((ROOT / "config.yaml").read_text())["thresholds"]
REAL_BELOW = _THRESHOLDS["real_below"]  # prob < REAL_BELOW  -> Likely real
FAKE_ABOVE = _THRESHOLDS["fake_above"]  # prob > FAKE_ABOVE  -> Likely fake
MAX_SECONDS = 60
TOP_FACES = 3  # show at most this many suspicious faces (score >= REAL_BELOW)
FACE_SIZE = 160  # pixels, the same for every face image
FILE_TYPES = ["mp4", "mov", "webm"]
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()  # bundled ffmpeg, no system install needed


@st.cache_resource
def load_detector():
    return DETECTOR()


@st.cache_resource(show_spinner=False)
def load_transcriber():
    return Transcriber()


def is_browser_playable(path: str) -> bool:
    """True for H.264 in an .mp4 file, which every browser can play."""
    try:
        info = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True, timeout=30).stderr
    except (subprocess.SubprocessError, OSError):
        return False
    return path.lower().endswith(".mp4") and "Video: h264" in info


@st.cache_data(max_entries=3, show_spinner="Preparing preview...")
def h264_preview(file_id: str, _path: str) -> bytes | None:
    """Convert a copy of the video to H.264 mp4 for the preview. None if conversion fails."""
    fd, out = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", _path, "-c:v", "libx264", "-preset", "veryfast",
             "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
             "-c:a", "aac", "-movflags", "+faststart", out],
            check=True, capture_output=True, timeout=120,
        )
        return Path(out).read_bytes()
    except (subprocess.SubprocessError, OSError):
        return None
    finally:
        os.remove(out)


def show_preview(upload, path: str) -> None:
    if is_browser_playable(path):
        st.video(upload)
    elif (data := h264_preview(upload.file_id, path)) is not None:
        st.video(data)
    else:
        st.caption("Preview not available.")


def show_header() -> None:
    logo = base64.b64encode((ROOT / "assets/logo.svg").read_bytes()).decode()
    st.html(ROOT / "assets/style.css")
    st.html(f"<div class='brand'><img src='data:image/svg+xml;base64,{logo}' alt=''>"
            "<div><b>DeepCheck</b><span>AI video detection</span></div></div>")
    st.divider()


def note(text: str) -> None:
    """A plain message with a thin line, used instead of Streamlit's coloured boxes."""
    st.html(f"<p class='note'>{html.escape(text)}</p>")


def section(title: str) -> None:
    st.divider()
    st.subheader(title, anchor=False)


def verdict(prob: float) -> tuple[str, str]:
    if prob < REAL_BELOW:
        return "Likely real", "#1E6B3A"
    if prob > FAKE_ABOVE:
        return "Likely fake", "#B3342D"
    return "Uncertain", "#8A5A00"


def time_label(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def show_score(result: dict) -> None:
    if result["prob"] is None:
        note("No face found in the video, so the face check could not run.")
        return
    label, color = verdict(result["prob"])
    st.html(f"<div class='score' style='color:{color}'><b>{result['prob']:.2f}</b><span>{label}</span></div>")
    st.caption("0 = real, 1 = fake")


def show_faces(result: dict) -> None:
    """Show the suspicious faces, the rest in an expander. Skipped if the detector returns no faces."""
    faces, times = result.get("faces"), result.get("face_times")
    if not faces or not times:
        return
    scores = result["per_frame"]
    suspicious, rest = split_suspicious(scores, REAL_BELOW, TOP_FACES)

    def row(indexes):
        with st.container(horizontal=True):  # wraps in a narrow window
            for i in indexes:
                st.image(faces[i], caption=f"Score {scores[i]:.2f} at {time_label(times[i])}", width=FACE_SIZE)

    section("Suspicious faces")
    if suspicious:
        row(suspicious)
    else:
        note("No suspicious faces were found.")
    if rest:
        with st.expander(f"{'Other' if suspicious else 'All'} faces ({len(rest)})"):
            row(rest)


def score_chart(per_frame: list[float]) -> alt.Chart:
    """Line chart of the per-frame scores, with the y axis fixed to 0-1 so peaks are never cut off."""
    data = pd.DataFrame({"frame": range(len(per_frame)), "score": per_frame})
    return alt.Chart(data).mark_line(color="#111", point=alt.OverlayMarkDef(color="#111")).encode(
        x=alt.X("frame:Q", title="Frame with face", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("score:Q", title="Fake probability", scale=alt.Scale(domain=[0, 1])),
        tooltip=["frame", alt.Tooltip("score", format=".2f")],
    )


def show_details(result: dict) -> None:
    section("Details")
    c1, c2, c3 = st.columns(3)
    c1.metric("Frames checked", result["frames_checked"])
    c2.metric("Frames with a face", result["frames_with_face"])
    c3.metric("Time taken", f"{result['time_sec']:.1f} s")
    if result["per_frame"]:
        st.altair_chart(score_chart(result["per_frame"]))


def run_face_check(path: str) -> dict:
    return load_detector().predict(path)


def run_transcription(path: str) -> dict:
    audio = extract_audio(path)
    if audio is None:
        return {"language": None, "sentences": []}
    return load_transcriber().transcribe(audio)


def show_speech(result: dict) -> None:
    language = result["language"]
    if language and language not in LANGUAGES:
        note(f"The detected language ({language}) isn't supported. Only English and Hebrew are.")
        return
    if not result["sentences"]:
        note("No speech found.")
        return
    st.caption(f"Detected language: {LANGUAGES[language]}")
    direction = "rtl" if language == "he" else "ltr"
    st.html("".join(
        f"<div class='line' dir='{direction}'>"
        f"<time dir='ltr'>{time_label(s['start'])}–{time_label(s['end'])}</time>"
        f"<span>{html.escape(s['text'])}</span></div>"
        for s in result["sentences"]
    ))


def attempt(spinner: str, run, path: str) -> dict | None:
    """Run one check. If it fails, show a short error and return None, so the other checks still run."""
    try:
        with st.spinner(spinner):
            return run(path)
    except Exception as e:
        note(f"Sorry, this check failed: {e}")
        return None


def analyze(path: str, score_area) -> None:
    """Run the checks one after the other (to save memory) and show each result as soon as it is ready."""
    with score_area:
        face = attempt("Checking faces...", run_face_check, path)
        if face:
            show_score(face)
    if face:
        show_faces(face)

    section("What was said")
    speech = attempt("Transcribing speech...", run_transcription, path)
    if speech:
        show_speech(speech)

    if face and face["prob"] is not None:
        show_details(face)


def main() -> None:
    st.set_page_config(page_title="DeepCheck", page_icon=str(ROOT / "assets/icon.svg"), layout="wide")
    show_header()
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
        st.divider()
        video_side, result_side = st.columns(2, gap="large")
        with video_side:
            show_preview(upload, path)

        try:
            duration = video_duration(path)
        except ValueError:
            with result_side:
                note("This file couldn't be opened as a video. Please try a different file.")
            return
        if duration is not None and duration > MAX_SECONDS:
            with result_side:
                note(f"This video is {duration:.0f} seconds long. Please upload one of {MAX_SECONDS} seconds or less.")
            return

        score_area = result_side.container()  # above the button
        button = result_side.empty()
        # "Analyze again" is only drawn after a run, so its click is read from the session state
        if button.button("Analyze", type="primary") or st.session_state.get("again"):
            button.empty()
            analyze(path, score_area)
            button.button("Analyze again", key="again")
    finally:
        os.remove(path)


main()
