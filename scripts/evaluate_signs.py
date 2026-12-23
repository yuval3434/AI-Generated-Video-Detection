"""Measure the second step of the content check: is each sign supported by its quote?

    python scripts/evaluate_signs.py --exe llama-server.exe --model-file MODEL.gguf

Uses the signs that the locked prompt gave on dev and dev_hard (data/transcripts/sign_labels.jsonl), so the scores are not computed again.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from checks.content_check import CATEGORIES  # noqa: E402
from checks.llm_check import SIGN_PROMPT_VERSION, LLMCheck  # noqa: E402
from checks.llm_server import LocalServer  # noqa: E402
from prepare_transcripts import DATA, load  # noqa: E402


def ratio(part: int, whole: int) -> str:
    return f"{part}/{whole}" + (f" {part / whole:.0%}" if whole else "")


def table(signs: list[dict], items: dict[str, dict]) -> str:
    """signs: rows of sign_labels.jsonl with "kept". Two lines per category: before and after the check."""
    scams = {i: item for i, item in items.items() if item["label"] == "scam"}
    expected = {(i, c) for i, item in scams.items() for c in item["categories"]}
    allowed = expected | {(i, c) for i, item in scams.items() for c in item["optional_categories"]}
    lines = [f"{'':20}{'':8}{'quote precision':18}{'quote recall':16}{'text precision':18}text recall"]
    for c in [*CATEGORIES, "all"]:
        rows = [s for s in signs if c in (s["category"], "all")]
        good = sum(s["supports"] for s in rows)
        wanted = {pair for pair in expected if c in (pair[1], "all")}
        for name, part in (("before", rows), ("after", [s for s in rows if s["kept"]])):
            right = sum(s["supports"] for s in part)
            texts = {(s["id"], s["category"]) for s in part if s["id"] in scams}
            lines.append(f"{c if name == 'before' else '':20}{name:8}{ratio(right, len(part)):18}{ratio(right, good):16}"
                         f"{ratio(len(texts & allowed), len(texts)):18}{ratio(len(texts & wanted), len(wanted))}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", required=True, help="path of llama-server")
    parser.add_argument("--model-file", required=True, type=Path)
    args = parser.parse_args()
    items = {i["id"]: i for name in ("dev", "dev_hard") for i in load(DATA / f"{name}.jsonl")}
    signs = load(DATA / "sign_labels.jsonl")
    with LocalServer(args.exe, args.model_file) as server:
        check = LLMCheck(server=server.url)
        check.supports("urgency", "Hello.")  # warm up
        for s in signs:
            start = time.perf_counter()
            s["kept"] = check.supports(s["category"], s["quote"])
            s["time"] = time.perf_counter() - start
    print(f"sign check {SIGN_PROMPT_VERSION}, {len(signs)} signs\n{table(signs, items)}")
    per_text = sorted(sum(s["time"] for s in signs if s["id"] == i) for i in {s["id"] for s in signs})
    print(f"added time, texts with signs: median {per_text[len(per_text) // 2]:.2f} s, longest {per_text[-1]:.2f} s")
    for title, rows in (("wrong but kept", [s for s in signs if s["kept"] and not s["supports"]]),
                        ("supported but dropped", [s for s in signs if not s["kept"] and s["supports"]])):
        print(f"{title}: {len(rows)}")
        for s in rows:
            print(f"  {s['id']} {s['category']}: {s['quote']}")


if __name__ == "__main__":
    main()
