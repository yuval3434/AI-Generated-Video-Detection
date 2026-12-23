"""The "Scam signs" part of the report: run the content check on the transcript and show the result.

A check that did not run never gets a level, so it cannot look like a low risk."""

import html
import logging
import os
import threading
from pathlib import Path

import streamlit as st
import yaml

from checks.llm_check import LLMCheck
from checks.llm_server import LocalServer
from utils.gpu import free_models

_LIMITS = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))["content_check"]
MEDIUM_FROM, HIGH_FROM = _LIMITS["medium_from"], _LIMITS["high_from"]
COLORS = {"Low": "#111", "Medium": "#8A5A00", "High": "#B3342D"}  # Low is not green: it does not mean safe

NOT_RUN = "The scam check was not run."
NO_SPEECH = "No speech was found."
NOT_ENGLISH = "The content check works only in English."
NOT_INSTALLED = "The content check is not installed on this computer."
FAILED = "The content check could not run."
LOW = "No clear scam signs found."
LOW_QUOTES = "These phrases can also appear in honest messages."

_one_server = threading.Lock()  # two browser tabs share this process: the second one waits


def risk_level(score: float) -> str:
    return "High" if score >= HIGH_FROM else "Medium" if score >= MEDIUM_FROM else "Low"


def run_check(speech: dict, loaders: tuple) -> dict:
    """Return {"message": text} if there is no score, or {"result": the output of LLMCheck.check()}."""
    if speech["language"] not in (None, "en"):
        return {"message": NOT_ENGLISH}
    if not any(s["text"].strip() for s in speech["sentences"]):
        return {"message": NO_SPEECH}
    exe, model_file = os.environ.get("LLAMA_SERVER", ""), os.environ.get("LLM_MODEL_FILE", "")
    if not (os.path.isfile(exe) and os.path.isfile(model_file)):
        logging.warning("Content check: set LLAMA_SERVER and LLM_MODEL_FILE, see docs/content_check_usage.md")
        return {"message": NOT_INSTALLED}
    try:
        with st.spinner("Checking for scam signs..."), _one_server:
            free_models(*loaders)  # a 4 GB GPU has no room for the other models and the language model
            with LocalServer(exe, model_file) as server:
                result = LLMCheck(server=server.url).check(speech["sentences"])
    except Exception:  # the details are too long for the user
        logging.exception("Content check failed")
        return {"message": FAILED}
    return {"message": NO_SPEECH} if result["score"] is None else {"result": result}


def group_signs(signs: list[dict]) -> list[dict]:
    """Sort the signs by time, and join the categories of the same quote: {"categories", "quote", "start", "end"}."""
    groups = {}
    for sign in sorted(signs, key=lambda s: (s["start"], s["end"])):
        key = sign["start"], sign["end"], sign["quote"]
        group = groups.setdefault(key, {"categories": [], "quote": sign["quote"], "start": sign["start"], "end": sign["end"]})
        if sign["category"] and sign["category"] not in group["categories"]:
            group["categories"].append(sign["category"])
    return list(groups.values())


def signs_html(signs: list[dict], title: str, time_label) -> str:
    """The quotes come from the video, so they are escaped."""
    rows = ""
    for sign in group_signs(signs):
        name = f"<b>{html.escape(', '.join(sign['categories']).capitalize())}</b><br>" if sign["categories"] else ""
        rows += (f"<div><time>{time_label(sign['start'])}–{time_label(sign['end'])}</time>"
                 f"<span>{name}“{html.escape(sign['quote'])}”</span></div>")
    return f"<div class='transcript'><h3>{title}</h3><div>{rows}</div></div>"


def show_result(result: dict, note, time_label) -> None:
    level = risk_level(result["score"])
    st.html(f"<div class='score' style='color:{COLORS[level]}'><b>{level}</b><span>Scam risk</span></div>")
    note(LOW if level == "Low" else result["explanation"])
    if result["signs"]:
        if level == "Low":
            note(LOW_QUOTES)
        st.html(signs_html(result["signs"], "What was noticed" if level == "Low" else "Signs found", time_label))


def content_section(speech: dict | None, saved: dict, loaders: tuple, part, note, time_label) -> float | None:
    """Show the scam signs. Return the score for the technical details, or None if there is no score.

    speech is the result of Transcriber.transcribe(), or None if there is no transcript.

    saved: a dict of this video. The outcome is kept there, so a rerun does not run the check again.
    loaders: the cached model loaders to free first. part, note, time_label: the helpers of app.py."""
    if speech is None:
        note(NOT_RUN)
        return None
    part("Scam signs", "Does it sound like a scam?")
    if "content" not in saved:
        saved["content"] = run_check(speech, loaders)
    outcome = saved["content"]
    if "result" not in outcome:
        note(outcome["message"])
        return None
    show_result(outcome["result"], note, time_label)
    return outcome["result"]["score"]
