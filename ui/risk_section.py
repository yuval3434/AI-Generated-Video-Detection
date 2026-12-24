"""The top of the report: one combined risk level, two separate answers (fake? scam?), the reasons, and what was not checked.
The rule and the answers are in checks/risk.py."""

import html
from pathlib import Path

import streamlit as st
import yaml

from checks.risk import combine
from ui.content_section import COLORS

_CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
UNCLEAR_FROM, FAKE_FROM = _CONFIG["thresholds"]["real_below"], _CONFIG["thresholds"]["fake_above"]
LIMITS = _CONFIG["risk"] | {"fake_from": FAKE_FROM}

CHECKING = "Checking..."
LOW = "No clear warning signs found. This doesn't prove that the video is real or safe."  # half of the compressed fakes get Low
NO_LEVEL = "Not enough information"
NO_LEVEL_NOTE = "We can't give a risk level. This doesn't mean that the video is safe."

FACE_CLEAR = "No clear signs of a fake face were found."
FACE_UNCLEAR = "The face check was not conclusive."
FACE_FAKE = "The face shows signs of manipulation."
NO_FACE = "No face was found in the video."
FACE_FAILED = "The face check failed."


def face_item(ok: bool, result: dict | None) -> dict:
    """The outcome of the face check as an item for combine(). ok is False if the check failed."""
    if not ok:
        return {"name": "face", "status": "failed", "score": None, "reason": FACE_FAILED}
    prob = result["prob"]
    if prob is None:
        return {"name": "face", "status": "not_applicable", "score": None, "reason": NO_FACE}
    reason = FACE_FAKE if prob >= FAKE_FROM else FACE_UNCLEAR if prob >= UNCLEAR_FROM else FACE_CLEAR
    return {"name": "face", "status": "ok", "score": prob, "reason": reason}


def show_checking() -> None:
    st.html(f"<div class='score'><span>{CHECKING}</span></div>")


def show_risk(checks: list[dict], note) -> None:
    """Call it only when all the checks are done, so the user never sees Low turn into High. note: the helper of app.py."""
    risk = combine(checks, **LIMITS)
    level = risk["level"]
    if level is None:
        st.html(f"<div class='score'><span>{NO_LEVEL}</span></div>")
    else:
        st.html(f"<div class='score' style='color:{COLORS[level]}'><b>{level}</b><span>Overall risk</span></div>")
    note(risk["headline"])
    st.html(f"<p class='note'><b>Is it fake?</b> {risk['fake']}</p><p class='note'><b>Is it a scam?</b> {risk['scam']}</p>")
    if level in ("Medium", "High"):  # otherwise the two answers already say everything
        rows = "".join(f"<p>{html.escape(reason)}</p>" for reason in risk["reasons"])
        st.html(f"<div class='transcript'><h3>What we found</h3>{rows}</div>")
    else:
        note(NO_LEVEL_NOTE if level is None else LOW)
    if risk["missing"]:
        rows = "".join(f"<p>{html.escape(text)}</p>" for text in risk["missing"])
        st.html(f"<div class='transcript'><h3>Not checked</h3>{rows}</div>")
