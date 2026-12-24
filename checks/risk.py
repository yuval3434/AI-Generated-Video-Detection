"""Combine the checks into one risk level and two answers: is it fake, and is it a scam. Pure functions: no models, no files
and no state, so combine() can be called again whenever a check has a new result.

The checks are never averaged: a real person can record a scam, so a low face score must not lower a high content score.
For the same reason the level alone is not enough: High can come only from the speech, and then nothing says that the
person is fake. No text here may say that the person is real: a low score only means that no clear signs were found."""

NAMES = {"face": "Face", "voice": "Voice", "content": "Speech"}  # for the list of what was not checked
SIGNS, UNCLEAR, CLEAR, NOT_CHECKED = "Signs found", "Not conclusive", "No clear signs found", "Not checked"
ORDER = [SIGNS, UNCLEAR, CLEAR, NOT_CHECKED]  # the headline starts with the most important answer
FAKE_TEXT = {SIGNS: "The person may be fake.",
             UNCLEAR: "It's not clear if the person is fake.",
             CLEAR: "No clear signs that the person is fake.",
             NOT_CHECKED: "We couldn't check if the person is fake."}
SCAM_TEXT = {SIGNS: "The speech has scam signs.",
             UNCLEAR: "It's not clear if the speech is a scam.",
             CLEAR: "No clear scam signs in the speech.",
             NOT_CHECKED: "We couldn't check the speech for scam signs."}
BOTH = "The person may be fake, and the speech has scam signs."
NOTHING = "We couldn't check the person or the speech."


def has_score(check: dict) -> bool:
    score = check["score"]
    return check["status"] == "ok" and score is not None and 0 <= score <= 1  # False for NaN too


def did_fail(check: dict) -> bool:
    return not has_score(check) and check["status"] != "not_applicable"


def answer(checks: list[dict], unclear_from: float, signs_from: float) -> str:
    """The answer to one question, from the checks that belong to it. The highest score decides."""
    scores = [c["score"] for c in checks if has_score(c)]
    if not scores:
        return NOT_CHECKED
    if max(scores) >= signs_from:
        return SIGNS
    # For example a low face score when the voice check failed: half an answer is not "no clear signs"
    return UNCLEAR if max(scores) >= unclear_from or any(map(did_fail, checks)) else CLEAR


def headline(fake: str, scam: str) -> str:
    if fake == scam == SIGNS:
        return BOTH
    if fake == scam == NOT_CHECKED:
        return NOTHING
    texts = [FAKE_TEXT[fake], SCAM_TEXT[scam]]
    return " ".join(texts if ORDER.index(fake) <= ORDER.index(scam) else reversed(texts))


def combine(checks: list[dict], medium_from: float, high_from: float, fake_from: float) -> dict:
    """checks: one item per check that is part of the system, in any order:
        {"name": "face" | "voice" | "content", "status": "ok" | "not_applicable" | "failed",
         "score": 0-1 or None, "reason": one short sentence for the user}
    medium_from, high_from: `risk` in config.yaml. fake_from: `thresholds.fake_above`, used only for the "fake" answer.

    Return {"level": "Low" | "Medium" | "High" | None,   # None means not enough information
            "headline": one or two sentences about both answers,
            "fake": is it fake? From face and voice. Signs from fake_from, not conclusive from medium_from,
            "scam": is it a scam? From content. Signs from high_from, not conclusive from medium_from,
            "reasons": [str], from every check with a score, highest first,
            "missing": [str], what was not checked, and why}.

    A failed check cannot lower or hide a Medium or High from another check, but without one there is no level, never Low.
    An "ok" check without a valid score counts as failed."""
    scored = sorted((c for c in checks if has_score(c)), key=lambda c: (-c["score"], c["name"]))
    others = sorted((c for c in checks if not has_score(c)), key=lambda c: c["name"])
    highest = scored[0]["score"] if scored else None

    if highest is not None and highest >= medium_from:
        level = "High" if highest >= high_from else "Medium"
    else:
        level = None if highest is None or any(map(did_fail, others)) else "Low"
    fake = answer([c for c in checks if c["name"] != "content"], medium_from, fake_from)
    scam = answer([c for c in checks if c["name"] == "content"], medium_from, high_from)
    return {
        "level": level,
        "headline": headline(fake, scam),
        "fake": fake,
        "scam": scam,
        "reasons": [c["reason"] for c in scored],
        "missing": [f"{NAMES[c['name']]}: {c['reason']}" for c in others],
    }
