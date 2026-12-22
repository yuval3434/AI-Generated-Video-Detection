"""Build and check the transcript sets in data/transcripts/ (format: data/transcripts/README.md).

    python scripts/prepare_transcripts.py build my_items.csv blind.jsonl   # hand-written CSV -> JSONL with times
    python scripts/prepare_transcripts.py check blind.jsonl                # format of one file
    python scripts/prepare_transcripts.py check                            # dev, dev_hard, test: format, counts, near copies, bias
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "transcripts"
CATEGORIES = ["request for money", "urgency", "secrecy", "request for details", "guaranteed profit", "impersonation"]
SCAM_TYPES = ["investment", "family_emergency", "bank_police", "giveaway", "romance", "tech_support"]
HARD_TYPES = ["ad", "charity", "bank_safety", "scam_news", "small_favour", "finance_education", "company_results"]
STYLES = ["clean", "asr"]
CHANNELS = ["video", "call"]
FIELDS = ["id", "label", "type", "core", "hard", "channel", "style", "source", "categories", "optional_categories", "text"]  # CSV
REQUIRED = ["label", "text"]  # enough for the blind set. dev, dev_hard and test need all fields
# scam, normal, then at least this many: hard normal, core scam (a celebrity or expert recommends an investment)
COUNTS = {"dev": (20, 20, 0, 5), "dev_hard": (25, 25, 25, 6), "test": (50, 50, 20, 12)}
MIN_VIDEO = 0.7  # share of each label in each set
MAX_BIAS = 0.65  # AUROC of text length, number of sentences or style alone
WORD_SECONDS = 0.4  # about 150 words per minute
PAUSE_SECONDS = 1.2  # "|" in the text. Longer than MAX_PAUSE in utils/transcriber.py, so it ends a sentence
MAX_SIMILARITY = 0.6


def to_sentences(text: str) -> list[dict]:
    """Give every word an invented time and split with the function the app uses. "|" is a long pause."""
    from utils.transcriber import split_sentences  # slow import, only needed here

    words, now = [], 0.0
    for token in text.replace("|", " | ").split():
        if token == "|":
            now += PAUSE_SECONDS
            continue
        words.append(SimpleNamespace(start=round(now, 2), end=round(now + WORD_SECONDS, 2), word=" " + token))
        now += WORD_SECONDS
    return split_sentences(words)


def yes_no(text: str) -> bool | None:
    return {"yes": True, "no": False, "": None}.get(text.lower(), text)  # anything else is reported by check_items


def split_names(text: str) -> list[str]:
    return [name.strip() for name in text.split(";") if name.strip()]


def build(source: Path, target: Path) -> None:
    with open(source, encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel adds a BOM
        rows = list(csv.DictReader(f))
    items = []
    for number, row in enumerate(rows, start=2):
        missing = [field for field in REQUIRED if row.get(field) is None]
        if missing:
            raise ValueError(f"{source.name} line {number}: missing columns {missing}")
        row = {field: (row.get(field) or "").strip() for field in FIELDS}
        row["label"] = row["label"].lower()
        scam = row["label"] == "scam"
        items.append({
            "id": row["id"] or f"{target.stem}-{number - 1:02d}", "label": row["label"], "type": row["type"] or None,
            "core": yes_no(row["core"]), "hard": yes_no(row["hard"]),
            "channel": row["channel"] or None, "style": row["style"] or None, "source": row["source"] or None,
            "categories": split_names(row["categories"]) if scam and row["categories"] + row["optional_categories"] else None,
            "optional_categories": split_names(row["optional_categories"]) if scam and row["categories"] + row["optional_categories"] else None,
            "sentences": to_sentences(row["text"]),
        })
    problems = check_items(items)
    if problems:
        raise ValueError("Nothing written:\n" + "\n".join(problems))
    target.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8", newline="\n")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def full_text(item: dict) -> str:
    return " ".join(s["text"] for s in item["sentences"])


def check_items(items: list[dict], complete: bool = False) -> list[str]:
    """Return the format problems, empty if there are none. An empty (None) field is a problem only if complete."""
    problems = [f"{id_}: id is used {n} times" for id_, n in Counter(i["id"] for i in items).items() if n > 1]
    for item in items:
        def bad(message):
            problems.append(f"{item['id']}: {message}")

        if not item["id"]:
            bad("empty id")
        if item["label"] not in ("scam", "normal"):
            bad(f"label {item['label']!r} is not scam or normal")
        empty = [f for f in ("type", "core", "hard", "channel", "style", "source") if item[f] is None]
        if item["label"] == "scam" and not (item["categories"] or item["optional_categories"]):
            empty.append("categories")
        if complete and empty:
            bad(f"empty fields {empty}")
        for field in ("core", "hard"):
            if item[field] not in (True, False, None):
                bad(f"{field} {item[field]!r} is not yes or no")
        if item["style"] not in [*STYLES, None]:
            bad(f"style {item['style']!r} is not one of {STYLES}")
        if item["channel"] not in [*CHANNELS, None]:
            bad(f"channel {item['channel']!r} is not one of {CHANNELS}")
        if item["core"] and (item["label"] != "scam" or item["type"] not in ("investment", None)):
            bad("core is only for investment scams")
        if item["label"] == "scam":
            if item["type"] not in [*SCAM_TYPES, None]:
                bad(f"type {item['type']!r} is not one of {SCAM_TYPES}")
            if item["hard"]:
                bad("hard is only for normal items")
            names = (item["categories"] or []) + (item["optional_categories"] or [])
            for category in names:
                if category not in CATEGORIES:
                    bad(f"unknown category {category!r}")
            if len(set(names)) < len(names):
                bad("a category is listed twice")
        elif None not in (item["hard"], item["type"]) and item["hard"] != (item["type"] in HARD_TYPES):
            bad(f"hard must be yes for the types {HARD_TYPES}, and only for them")
        if not item["sentences"]:
            bad("no text")
        last = 0.0
        for s in item["sentences"]:
            if not s["text"].strip() or not last <= s["start"] < s["end"]:
                bad(f"bad sentence {s}")
            last = s["end"]
        if last > 60:
            bad(f"{last:.0f} seconds long, the app accepts up to 60")
    return problems


def check_counts(name: str, items: list[dict]) -> list[str]:
    scam, normal, hard, core = COUNTS[name]
    found = Counter(i["label"] for i in items)
    problems = []
    if (found["scam"], found["normal"]) != (scam, normal):
        problems.append(f"{name}: {found['scam']} scam + {found['normal']} normal, expected {scam} + {normal}")
    if sum(i["hard"] for i in items) < hard:
        problems.append(f"{name}: fewer than {hard} hard items")
    if sum(i["core"] for i in items) < core:
        problems.append(f"{name}: fewer than {core} core items")
    for label in ("scam", "normal"):
        channels = [i["channel"] for i in items if i["label"] == label]
        if channels.count("video") < MIN_VIDEO * len(channels):
            problems.append(f"{name}: under {MIN_VIDEO:.0%} of the {label} items are video")
    missing = set(SCAM_TYPES) - {i["type"] for i in items}
    return problems + ([f"{name}: no items of type {sorted(missing)}"] if missing else [])


def bias(items: list[dict]) -> dict[str, float]:
    """AUROC of simple properties used alone as a score, in the direction that separates better. 0.5 = no bias."""
    from sklearn.metrics import roc_auc_score

    labels = [i["label"] == "scam" for i in items]
    values = {
        "words": [len(full_text(i).split()) for i in items],
        "sentences": [len(i["sentences"]) for i in items],
        "asr style": [i["style"] == "asr" for i in items],
        "call": [i["channel"] == "call" for i in items],
    }
    scores = {name: float(roc_auc_score(labels, v)) for name, v in values.items()}
    return {name: max(score, 1 - score) for name, score in scores.items()}


def near_copies(items: list[dict]) -> list[str]:
    """Pairs of items with almost the same words, within a set or between sets."""
    words = [(i["id"], re.findall(r"[a-z']+", full_text(i).lower())) for i in items]
    problems = []
    for n, (id_a, a) in enumerate(words):
        for id_b, b in words[n + 1:]:
            matcher = SequenceMatcher(None, a, b, autojunk=False)
            if matcher.quick_ratio() > MAX_SIMILARITY and matcher.ratio() > MAX_SIMILARITY:
                problems.append(f"{id_a} and {id_b} are near copies")
    return problems


def summary(name: str, items: list[dict]) -> str:
    lines = [f"{name}: {len(items)} items"]
    for label in ("scam", "normal"):
        group = [i for i in items if i["label"] == label]
        if group:
            lengths = sorted(len(full_text(i).split()) for i in group)
            lines.append(f"  {label}: {len(group)}, core {sum(bool(i['core']) for i in group)}, "
                         f"hard {sum(bool(i['hard']) for i in group)}, video {sum(i['channel'] == 'video' for i in group)}, "
                         f"asr {sum(i['style'] == 'asr' for i in group)}, "
                         f"words {lengths[0]}-{lengths[-1]} (median {lengths[len(lengths) // 2]}), "
                         f"types {dict(Counter(i['type'] for i in group))}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build_args = commands.add_parser("build")
    build_args.add_argument("csv", type=Path)
    build_args.add_argument("jsonl", type=Path)
    commands.add_parser("check").add_argument("jsonl", type=Path, nargs="?")
    args = parser.parse_args()

    if args.command == "build":
        try:
            build(args.csv, args.jsonl)
        except ValueError as e:
            sys.exit(str(e))
        print(summary(args.jsonl.name, load(args.jsonl)))
        return
    if args.jsonl:
        items = load(args.jsonl)
        problems = check_items(items)
        print(summary(args.jsonl.name, items))
    else:
        sets = {name: load(DATA / f"{name}.jsonl") for name in COUNTS}
        everything = [i for items in sets.values() for i in items]
        problems = check_items(everything, complete=True) + near_copies(everything)
        for name, items in sets.items():
            problems += check_counts(name, items)
            print(summary(name, items))
            scores = bias(items)
            print("  bias, AUROC alone: " + ", ".join(f"{key} {score:.2f}" for key, score in scores.items()))
            problems += [f"{name}: {key} alone separates the labels ({score:.2f})" for key, score in scores.items() if score >= MAX_BIAS]
    if problems:
        sys.exit("\n".join(problems))
    print("OK")


if __name__ == "__main__":
    main()
