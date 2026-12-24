"""Streamlit dashboard: upload a video and check whether it is likely a deepfake."""

import base64
import html
import io
import os
import subprocess
import tempfile
from pathlib import Path

import altair as alt  # installed with streamlit
import imageio_ffmpeg
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from PIL import Image

from checks.risk import points
from ui.content_section import content_section
from ui.risk_section import face_item, show_checking, show_risk
from utils.audio import SAMPLE_RATE, extract_audio
from utils.faces import split_suspicious
from utils.transcriber import LANGUAGES, Transcriber
from utils.video import video_duration
from utils.waveform import bar_heights

# --- Detector: change this one line to switch models ---
# from detectors.dummy_detector import DummyDetector; DETECTOR = DummyDetector
from detectors.gend_detector import GenDDetector; DETECTOR = GenDDetector

ROOT = Path(__file__).parent
_THRESHOLDS = yaml.safe_load((ROOT / "config.yaml").read_text())["thresholds"]
REAL_BELOW = _THRESHOLDS["real_below"]  # prob < REAL_BELOW  -> no clear signs
FAKE_ABOVE = _THRESHOLDS["fake_above"]  # prob >= FAKE_ABOVE -> signs found
MAX_SECONDS = 60
TOP_FACES = 3  # show at most this many suspicious faces (score >= REAL_BELOW)
WAVEFORM_BARS = 240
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
    with st.container(key="topbar"):
        st.html(f"<div class='brand'><img src='data:image/svg+xml;base64,{logo}' alt=''>"
                "<div><b>Deep<em>Check</em></b><span>AI video detection</span></div></div>")


def note(text: str) -> None:
    """A plain centered message, used instead of Streamlit's coloured boxes."""
    st.html(f"<p class='note'>{html.escape(text)}</p>")


def part(title: str, subtitle: str) -> None:
    """Start one of the equal parts of the report: divider line, big title, short line."""
    st.html(f"<div class='part'><h2>{title}</h2><p>{subtitle}</p></div>")


def verdict(prob: float) -> str:
    """The page never says that a face is real: a low score only means that no clear signs were found."""
    return "No clear signs" if prob < REAL_BELOW else "Signs found" if prob >= FAKE_ABOVE else "Not conclusive"


def time_label(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def show_score(result: dict) -> None:
    """The face score, in small text: the combined score at the top is the main result."""
    prob = result["prob"]
    if prob is None:
        note("No face found in the video, so the face check could not run.")
        return
    zones = [("No clear signs", f"below {points(REAL_BELOW)}", REAL_BELOW, "#1E6B3A"),
             ("Not conclusive", f"{points(REAL_BELOW)} to {points(FAKE_ABOVE)}", FAKE_ABOVE - REAL_BELOW, "#8A5A00"),
             ("Signs found", f"from {points(FAKE_ABOVE)}", 1 - FAKE_ABOVE, "#B3342D")]
    st.html(
        f"<p class='note'><b>{verdict(prob)}</b> · {points(prob)}</p>"
        f"<div class='scale'><i class='mark' style='left:{prob:.1%}'></i>"
        + "".join(f"<div style='width:{width:.2%}'><i style='background:{zone_color}'></i>{name}<small>{limits}</small></div>"
                  for name, limits, width, zone_color in zones)
        + "</div>"
    )


def face_grid(result: dict, indexes: list[int], size: str) -> None:
    """Show faces as a centered group. size is "large" or "small" (see style.css)."""
    figures = ""
    for i in indexes:
        buffer = io.BytesIO()
        Image.fromarray(result["faces"][i]).save(buffer, "JPEG", quality=88)
        when = time_label(result["face_times"][i])
        figures += (f"<figure><img src='data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}' "
                    f"alt='Face at {when}'><figcaption><b>{points(result['per_frame'][i])}</b> at {when}</figcaption></figure>")
    st.html(f"<div class='faces {size}'>{figures}</div>")


def show_faces(result: dict) -> None:
    """Show the suspicious faces, the rest in an expander. Skipped if the detector returns no faces."""
    if not result.get("faces") or not result.get("face_times"):
        return
    suspicious, rest = split_suspicious(result["per_frame"], REAL_BELOW, TOP_FACES)
    if suspicious:
        face_grid(result, suspicious, "large")
    else:
        note("No suspicious faces were found.")
    if rest:
        with st.expander(f"{'Other' if suspicious else 'All'} faces ({len(rest)})"):
            face_grid(result, rest, "small")


def score_chart(per_frame: list[float]) -> alt.Chart:
    """Line chart of the per-frame scores, with the y axis fixed to 0-100 so peaks are never cut off."""
    data = pd.DataFrame({"frame": range(len(per_frame)), "score": [points(score) for score in per_frame]})
    return alt.Chart(data).mark_line(color="#111", point=alt.OverlayMarkDef(color="#111")).encode(
        x=alt.X("frame:Q", title="Frame with face", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("score:Q", title="Face score", scale=alt.Scale(domain=[0, 100])),
        tooltip=["frame", "score"],
    )


def show_details(result: dict | None, scam_score: float | None) -> None:
    """result is None if no face was checked, scam_score is None if the content check gave no score."""
    if result is None and scam_score is None:
        return
    with st.container(key="details"), st.expander("Technical details"):
        if scam_score is not None:
            st.metric("Scam score (model estimate, not a probability)", points(scam_score))
        if result is None:
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames checked", result["frames_checked"])
        c2.metric("Frames with a face", result["frames_with_face"])
        c3.metric("Time taken", f"{result['time_sec']:.1f} s")
        if result["per_frame"]:
            st.altair_chart(score_chart(result["per_frame"]))


def show_waveform(audio: np.ndarray) -> None:
    bars = "".join(f"<i style='height:{max(h, .015):.1%}'></i>" for h in bar_heights(audio, WAVEFORM_BARS))
    st.html(f"<div class='wave' role='img' aria-label='Sound level over time'>{bars}</div>"
            f"<div class='wave-times'><span>0:00</span><span>{time_label(round(len(audio) / SAMPLE_RATE))}</span></div>")


def show_transcript(result: dict) -> None:
    language = result["language"]
    if language and language not in LANGUAGES:
        note(f"The detected language ({language}) isn't supported. Only English and Hebrew are.")
        return
    if not result["sentences"]:
        note("No speech found.")
        return
    direction = "rtl" if language == "he" else "ltr"
    rows = "".join(
        f"<div><time dir='ltr'>{time_label(s['start'])}–{time_label(s['end'])}</time>"
        f"<span>{html.escape(s['text'])}</span></div>"
        for s in result["sentences"]
    )
    st.html(f"<div class='transcript'><h3>Transcript</h3><p>Detected language: {LANGUAGES[language]}</p>"
            f"<div dir='{direction}' lang='{language}'>{rows}</div></div>")


def attempt(spinner: str, run) -> tuple[bool, object]:
    """Run one step and return (True, result). If it fails, show a short error and return (False, None).

    The outcome is kept in the report of this video, so a rerun shows it again without running the step."""
    steps = st.session_state["report"]["steps"]
    if spinner not in steps:
        try:
            with st.spinner(spinner):
                steps[spinner] = True, run()
        except Exception as e:
            steps[spinner] = False, str(e)
    ok, result = steps[spinner]
    if not ok:
        note(f"Sorry, this check failed: {result}")
        return False, None
    return True, result


def is_finished(upload) -> bool:
    """True if this video has a complete report. An interrupted one does not count."""
    report = st.session_state.get("report")
    return upload is not None and report is not None and report["done"] and report["file"] == upload.file_id


def analyze_audio(path: str) -> dict | None:
    """Show the sound and the transcript. Return the transcript, without sentences if there is no sound.
    None means that a step failed."""
    part("Audio analysis", "What is said in the video")
    ok, audio = attempt("Reading the sound...", lambda: extract_audio(path))
    if not ok:
        return None
    if audio is None or len(audio) == 0:
        note("No speech found.")
        return {"language": None, "sentences": []}
    show_waveform(audio)
    ok, speech = attempt("Transcribing speech...", lambda: load_transcriber().transcribe(audio))
    if ok:
        show_transcript(speech)
    # More audio results can be added here
    return speech


def analyze(path: str, risk_area) -> None:
    """Run the checks one after the other (to save memory) and show the details of each as soon as it is ready.
    The combined level comes last, in risk_area (an st.empty at the top)."""
    with risk_area.container():
        show_checking()
    part("Face analysis", "Are there signs of a fake face?")
    ok, face = attempt("Checking faces...", lambda: load_detector().predict(path))
    if ok:
        show_score(face)
        show_faces(face)
    speech = analyze_audio(path)
    content = content_section(speech, st.session_state["report"]["steps"], (load_detector,), part, note, time_label)
    show_details(face if ok and face["prob"] is not None else None, content["score"])
    with risk_area.container():
        show_risk([face_item(ok, face), content], note)


def main() -> None:
    st.set_page_config(page_title="DeepCheck", page_icon=str(ROOT / "assets/icon.svg"), layout="wide")
    show_header()
    with st.container(key="page"):
        show_page()


def show_page() -> None:
    with st.container(key="upload"):
        st.html(f"<p>Upload a short video (up to {MAX_SECONDS} seconds) to check whether it may be AI-generated.</p>")
        if not is_finished(st.session_state.get("video_file")):  # a finished report does not need the model
            with st.spinner("Loading model..."):
                load_detector()
        upload = st.file_uploader("Video file", type=FILE_TYPES, label_visibility="collapsed", key="video_file")
        button = st.empty()
    if upload is None:
        return

    suffix = os.path.splitext(upload.name)[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(upload.getbuffer())
        path = tmp.name

    try:
        with st.container(key="video"):
            show_preview(upload, path)

        try:
            duration = video_duration(path)
        except ValueError:
            note("This file couldn't be opened as a video. Please try a different file.")
            return
        if duration is not None and duration > MAX_SECONDS:
            note(f"This video is {duration:.0f} seconds long. Please upload one of {MAX_SECONDS} seconds or less.")
            return

        with st.container(key="result"):
            risk_area = st.empty()
            again = st.empty()
        # "Analyze again" is only drawn after a run, so its click is read from the session state
        clicked = button.button("Analyze", type="primary", key="analyze") or st.session_state.get("again")
        if clicked:
            st.session_state["report"] = {"file": upload.file_id, "steps": {}, "done": False}
        if clicked or is_finished(upload):
            button.empty()
            analyze(path, risk_area)
            st.session_state["report"]["done"] = True
            again.button("Analyze again", key="again")
    finally:
        os.remove(path)


main()
