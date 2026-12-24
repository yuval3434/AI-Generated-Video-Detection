"""Combine the checks into one risk level. Pure functions: no models, no files and no state, so combine() can be called
again whenever a check has a new result.

The checks are never averaged: a real person can record a scam, so a low face score must not lower a high content score."""

NAMES = {"face": "Face check", "voice": "Voice check", "content": "Content check"}


def has_score(check: dict) -> bool:
    score = check["score"]
    return check["status"] == "ok" and score is not None and 0 <= score <= 1  # False for NaN too


def combine(checks: list[dict], limits: dict) -> dict:
    """checks: one item per check that is part of the system, in any order:
        {"name": "face" | "voice" | "content", "status": "ok" | "not_applicable" | "failed",
         "score": 0-1 or None, "reason": one short sentence for the user}
    limits: `risk` in config.yaml. For each name: medium_from, high_from, and optionally unclear_from. A score from
        unclear_from up to medium_from does not raise the level, but adds a note.

    Return {"level": "Low" | "Medium" | "High" | None, "reasons": [str], "notes": [str], "missing": [str]}.
    None means not enough information. The reasons are sorted by score, highest first. For Medium and High they are only
    from the checks that raised the level.

    A failed check cannot lower or hide a Medium or High from another check, but without one there is no level, never Low.
    An "ok" check without a valid score counts as failed."""
    scored = sorted((c for c in checks if has_score(c)), key=lambda c: (-c["score"], c["name"]))
    others = sorted((c for c in checks if not has_score(c)), key=lambda c: c["name"])
    raised = [c for c in scored if c["score"] >= limits[c["name"]]["medium_from"]]
    unclear = [c for c in scored if c not in raised and c["score"] >= limits[c["name"]].get("unclear_from", 2)]

    if any(c["score"] >= limits[c["name"]]["high_from"] for c in raised):
        level = "High"
    elif raised:
        level = "Medium"
    elif not scored or any(c["status"] != "not_applicable" for c in others):
        level = None
    else:
        level = "Low"
    return {
        "level": level,
        "reasons": [c["reason"] for c in raised or scored if c not in unclear],
        "notes": [f"The {NAMES[c['name']].lower()} was not conclusive." for c in unclear],
        "missing": [f"{NAMES[c['name']]}: {c['reason']}" for c in others],
    }
