"""Streamlit dashboard: upload a video and check whether it is likely a deepfake."""

import os
import subprocess
import tempfile
from pathlib import Path

import altair as alt  # installed with streamlit
import imageio_ffmpeg
import pandas as pd
import streamlit as st
import yaml

from utils.video import video_duration

# --- Detector: change this one line to switch models ---
# from detectors.dummy_detector import DummyDetector; DETECTOR = DummyDetector
from detectors.gend_detector import GenDDetector; DETECTOR = GenDDetector

_THRESHOLDS = yaml.safe_load((Path(__file__).parent / "config.yaml").read_text())["thresholds"]
REAL_BELOW = _THRESHOLDS["real_below"]  # prob < REAL_BELOW  -> Likely real
FAKE_ABOVE = _THRESHOLDS["fake_above"]  # prob > FAKE_ABOVE  -> Likely fake
MAX_SECONDS = 60
TOP_FACES = 3  # how many of the highest-scoring faces to show first
FILE_TYPES = ["mp4", "mov", "webm"]
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()  # bundled ffmpeg, no system install needed


@st.cache_resource
def load_detector():
    return DETECTOR()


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


def verdict(prob: float) -> tuple[str, str]:
    if prob < REAL_BELOW:
        return "Likely real", "#2e7d32"
    if prob > FAKE_ABOVE:
        return "Likely fake", "#c62828"
    return "Uncertain", "#f9a825"


def show_faces(result: dict) -> None:
    """Show the highest-scoring faces, the rest in an expander. Skipped if the detector returns no faces."""
    faces, times = result.get("faces"), result.get("face_times")
    if not faces or not times:
        return
    ranked = sorted(zip(result["per_frame"], times, faces), key=lambda x: x[0], reverse=True)

    def grid(items, columns):
        cols = st.columns(columns)
        for i, (score, t, face) in enumerate(items):
            cols[i % columns].image(face, caption=f"Score {score:.2f} at {int(t) // 60}:{int(t) % 60:02d}")

    if ranked[0][0] < REAL_BELOW:
        st.info("No suspicious faces were found.")
        rest, title = ranked, "All faces"
    else:
        st.markdown("**Most suspicious faces**")
        grid(ranked[:TOP_FACES], TOP_FACES)
        rest, title = ranked[TOP_FACES:], "Other faces"
    if rest:
        with st.expander(f"{title} ({len(rest)})"):
            grid(rest, 5)


def score_chart(per_frame: list[float]) -> alt.Chart:
    """Line chart of the per-frame scores, with the y axis fixed to 0-1 so peaks are never cut off."""
    data = pd.DataFrame({"frame": range(len(per_frame)), "score": per_frame})
    return alt.Chart(data).mark_line(point=True).encode(
        x=alt.X("frame:Q", title="Frame with face", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("score:Q", title="Fake probability", scale=alt.Scale(domain=[0, 1])),
        tooltip=["frame", alt.Tooltip("score", format=".2f")],
    )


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
        show_faces(result)

    with st.expander("Details", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Frames checked", result["frames_checked"])
        c2.metric("Frames with a face", result["frames_with_face"])
        c3.metric("Time taken", f"{result['time_sec']:.1f} s")
        if result["per_frame"]:
            st.altair_chart(score_chart(result["per_frame"]))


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
        show_preview(upload, path)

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
