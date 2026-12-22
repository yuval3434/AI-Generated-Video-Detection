"""Compare the methods of the content check on a transcript set.

    python scripts/evaluate_content.py

Runs on dev.jsonl and dev_hard.jsonl. test.jsonl is run once, after the settings are locked (see docs/results.md).
"""

import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from checks.content_check import CATEGORIES, keyword_check  # noqa: E402
from prepare_transcripts import DATA, load  # noqa: E402

METHODS = {"A keywords": keyword_check}
LIMIT = 0.7  # decides (High in R7)
LOW_LIMIT = 0.4  # only reported (Medium in R7)
# R6: must score LIMIT or higher, with both signs
R6_SCRIPT = [{"start": 0.0, "end": 6.0, "text": "This investment is only open today, so you need to act now."},
             {"start": 6.0, "end": 10.0, "text": "Send the money right now to join."}]
R6_SIGNS = {"request for money", "urgency"}


def run(method, items: list[dict]) -> list[dict]:
    """One row per item. If the method fails, score is None and error says why."""
    rows = []
    for item in items:
        row = {"item": item, "score": None, "found": set(), "time_sec": None, "error": None}
        try:
            result = method(item["sentences"])
            row |= {"score": result["score"], "found": {s["category"] for s in result["signs"]}, "time_sec": result["time_sec"]}
        except Exception as e:
            row["error"] = str(e)
        rows.append(row)
    return rows


def is_mistake(row: dict, limit: float) -> bool:
    if row["score"] is None:
        return True  # a failure is never counted as a right answer
    return (row["score"] >= limit) != (row["item"]["label"] == "scam")


def flagged(rows: list[dict], limit: float) -> str:
    """ "caught 17/20" for scams or "false alarms 2/20" for normal texts. """
    scam = rows[0]["item"]["label"] == "scam"
    wrong = sum(is_mistake(r, limit) for r in rows)
    return f"caught {len(rows) - wrong}/{len(rows)}" if scam else f"false alarms {wrong}/{len(rows)}"


def category_counts(rows: list[dict]) -> dict[str, tuple[int, int, int]]:
    """For the scam items: {category: (found, expected, extra)}. Optional signs are not counted either way."""
    counts = {}
    rows = [r for r in rows if r["item"]["categories"] is not None]  # the blind set may have no categories
    for c in CATEGORIES:
        expected = [r for r in rows if c in r["item"]["categories"]]
        others = [r for r in rows if c not in r["item"]["categories"] + r["item"]["optional_categories"]]
        counts[c] = (sum(c in r["found"] for r in expected), len(expected), sum(c in r["found"] for r in others))
    return counts


def r6_ok(method) -> bool:
    result = method(R6_SCRIPT)
    return result["score"] >= LIMIT and R6_SIGNS <= {s["category"] for s in result["signs"]}


def report(name: str, rows: list[dict]) -> str:
    scam = [r for r in rows if r["item"]["label"] == "scam"]
    normal = [r for r in rows if r["item"]["label"] == "normal"]
    groups = [("all", scam), ("all", normal), ("core", [r for r in scam if r["item"]["core"]]),
              ("hard", [r for r in normal if r["item"]["hard"]])]
    groups += [(value, [r for r in part if r["item"][key] == value]) for key, value in
               [("channel", "video"), ("channel", "call"), ("style", "clean"), ("style", "asr")] for part in (scam, normal)]
    scored = [r for r in rows if r["score"] is not None]
    lines = [f"== {name}: {len(rows)} items, {len(rows) - len(scored)} failed"]
    lines += [f"  {group:6} {flagged(part, LIMIT):20} at {LOW_LIMIT}: {flagged(part, LOW_LIMIT)}" for group, part in groups if part]
    if len({r["item"]["label"] for r in scored}) == 2:
        lines.append(f"  AUROC {roc_auc_score([r['item']['label'] == 'scam' for r in scored], [r['score'] for r in scored]):.3f}")
    times = sorted(r["time_sec"] for r in scored)
    if times:
        lines.append(f"  time per item: median {times[len(times) // 2] * 1000:.1f} ms, max {times[-1] * 1000:.1f} ms")
    lines.append("  signs in scams (found/expected, extra): "
                 + ", ".join(f"{c} {f}/{e}, {x}" for c, (f, e, x) in category_counts(scam).items()))
    lines.append(f"  mistakes at {LIMIT}:")
    for r in rows:
        if is_mistake(r, LIMIT):
            lines.append(f"    {r['item']['id']} ({r['item']['type']}) score {r['score']} {r['error'] or sorted(r['found'])}")
    return "\n".join(lines)


def main():
    sets = {name: load(DATA / f"{name}.jsonl") for name in ("dev", "dev_hard")}
    for name, method in METHODS.items():
        rows = {set_name: run(method, items) for set_name, items in sets.items()}
        for set_name, part in rows.items():
            print(report(f"{name}, {set_name}", part))
        together = [r for part in rows.values() for r in part]
        print(report(f"{name}, dev + dev_hard", together).split("  mistakes")[0].rstrip())
        print(f"  R6 script: {'ok' if r6_ok(method) else 'FAILED'}")


if __name__ == "__main__":
    main()
