"""Count the combined levels (checks/risk.py) that ONE check gives on the scores we already have. No model is run.

Two rules, fixed before computing anything here:
  A. Medium starts at 0.4 for every check.
  B. Face Medium starts at 0.6. A face score from 0.4 up to 0.6 does not raise the level, but adds a note.
High starts at 0.7 in both. A was chosen, see docs/results.md. B was suggested after we saw the SDFVD scores, so SDFVD cannot prove that it is better.

The score files are in results/ (not in git).

Usage (from the repository root):
    python scripts/compare_risk_rules.py
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from checks.risk import combine  # noqa: E402

RESULTS = ROOT / "results"
FACE_FILE = RESULTS / "gend_GenD_PE_L_2026-12-12.csv"
DEGRADED_FILE = RESULTS / "degradation" / "scores_GenD_PE_L.csv"
CONTENT_FILES = [RESULTS / "content" / "LOCKED_v2_s1.json", RESULTS / "content" / "TEST_locked.json"]
HIGH_FROM = 0.7
NOTE_FROM = 0.4  # rule B: a face score from here up to its Medium gets the note
MEDIUM_FROM = {"A": {"face": 0.4, "content": 0.4}, "B": {"face": 0.6, "content": 0.4}}


def count(name: str, scores: list[float | None], medium_from: float) -> Counter:
    """Levels when this is the only check, and how many of them have the note. No score is counted as "None"."""
    counts = Counter()
    for score in scores:
        result = combine([{"name": name, "status": "failed" if score is None else "ok", "score": score, "reason": ""}],
                         medium_from, HIGH_FROM, fake_from=0.6)  # fake_from does not change the level
        counts[str(result["level"])] += 1
        counts["note"] += score is not None and NOTE_FROM <= score < medium_from
    return counts


def face_groups() -> dict:
    groups = {}
    for path in (FACE_FILE, DEGRADED_FILE):
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = row.get("version", "original"), "fake" if row["label"] == "1" else "real"
                groups.setdefault(key, []).append(float(row["prob"]) if row["prob"] else None)
    return groups


def content_groups() -> dict:
    groups = {}
    for path in CONTENT_FILES:
        for item in json.loads(path.read_text(encoding="utf-8")):
            key = item["id"].split("-")[0], item["label"]
            groups.setdefault(key, []).append(None if item["error"] else item["score_b"])
    return groups


def main() -> None:
    print("| Check | Set | Label | Rule | Low | of them with the note | Medium | High | No level |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, groups in (("face", face_groups()), ("content", content_groups())):
        for (group, label), scores in groups.items():
            for rule, medium_from in MEDIUM_FROM.items():
                c = count(name, scores, medium_from[name])
                print(f"| {name} | {group} | {label} ({len(scores)}) | {rule} | {c['Low']} | {c['note']} | {c['Medium']} "
                      f"| {c['High']} | {c['None']} |")


if __name__ == "__main__":
    main()
