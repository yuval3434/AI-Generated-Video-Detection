"""Compare the methods of the content check on a transcript set.

    python scripts/evaluate_content.py                                                       # A, keywords
    python scripts/evaluate_content.py --exe llama-server.exe --model-file MODEL.gguf        # A, B and A+B, local model
    python scripts/evaluate_content.py --server http://ADDRESS/v1 --model NAME               # the same, model on another computer
    python scripts/evaluate_content.py --exe llama-server.exe --model-file MODEL.gguf --test   # the locked settings on test.jsonl, once

Runs on dev.jsonl and dev_hard.jsonl. With --test it runs on test.jsonl instead, and refuses to do it a second time (see docs/results.md).
Every answer of the model is saved in results/content/ (not in git).
"""

import argparse
import json
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from checks.content_check import CATEGORIES, keyword_check  # noqa: E402
from checks.llm_check import PROMPT_VERSION, LLMCheck  # noqa: E402
from checks.llm_server import LocalServer  # noqa: E402
from prepare_transcripts import DATA, load  # noqa: E402

SETS = ["dev", "dev_hard"]
OUTPUT = ROOT / "results" / "content"
TEST_OUTPUT = OUTPUT / "TEST_locked.json"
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
        row = {"item": item, "score": None, "found": set(), "signs": [], "time_sec": None, "error": None}
        try:
            result = method(item["sentences"])
            row |= {"score": result["score"], "found": {s["category"] for s in result["signs"]}, "signs": result["signs"],
                    "time_sec": result["time_sec"]}
        except Exception as e:
            row["error"] = str(e)
        rows.append(row)
    return rows


def combine(rows_a: list[dict], rows_b: list[dict], how) -> list[dict]:
    """A+B: how(score A, score B), and the signs of both. If one method failed, the combination fails too."""
    rows = []
    for a, b in zip(rows_a, rows_b, strict=True):
        failed = a["score"] is None or b["score"] is None
        rows.append({"item": a["item"], "score": None if failed else how(a["score"], b["score"]), "found": a["found"] | b["found"],
                     "signs": a["signs"] + b["signs"], "time_sec": None if failed else a["time_sec"] + b["time_sec"],
                     "error": a["error"] or b["error"]})
    return rows


class GpuMemory:
    """Highest total GPU memory in use while the block runs, in MiB. None without an NVIDIA GPU."""

    def __init__(self):
        self.before = self.peak = self.used()

    @staticmethod
    def used() -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10, check=True).stdout
            return int(out.split()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None

    def watch(self):
        while not self.done.wait(0.5):
            self.peak = max(self.peak, self.used() or 0)

    def __enter__(self):
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        if self.before is not None:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        if self.before is not None:
            self.thread.join()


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
    try:
        result = method(R6_SCRIPT)
    except Exception:
        return False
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
        lines.append(f"  time per item: median {times[len(times) // 2]:.3f} s, max {times[-1]:.3f} s")
    lines.append("  signs in scams (found/expected, extra): "
                 + ", ".join(f"{c} {f}/{e}, {x}" for c, (f, e, x) in category_counts(scam).items()))
    lines.append(f"  mistakes at {LIMIT}:")
    for r in rows:
        if is_mistake(r, LIMIT):
            lines.append(f"    {r['item']['id']} ({r['item']['type']}) score {r['score']} {r['error'] or sorted(r['found'])}")
    return "\n".join(lines)


def report_sets(name: str, rows: list[dict], names: list[str] = SETS) -> str:
    """One report per set, and a short one for the sets together (this one decides)."""
    parts = [report(f"{name}, {set_name}", [r for r in rows if r["set"] == set_name]) for set_name in names]
    if len(names) == 1:
        return parts[0]
    return "\n".join([*parts, report(f"{name}, {' + '.join(names)}", rows).split("  mistakes")[0].rstrip()])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", help="path of llama-server")
    parser.add_argument("--model-file", type=Path, help="GGUF file to run with --exe")
    parser.add_argument("--cpu", action="store_true", help="do not use the GPU")
    parser.add_argument("--server", help="address of a server that is already running")
    parser.add_argument("--model", help="model name on that server")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--no-sign-check", action="store_true", help="keep the signs as the model gave them")
    parser.add_argument("--limit", type=int, help="only the first N items of each set and label, for a quick try")
    parser.add_argument("--test", action="store_true", help="run the locked settings on test.jsonl, once")
    args = parser.parse_args()
    if args.test:
        if not args.model_file or args.limit or args.cpu or args.thinking or args.no_sign_check:
            parser.error("--test needs --exe and --model-file, and no other option")
        if TEST_OUTPUT.exists():
            parser.error(f"the test set was already run: {TEST_OUTPUT}")
    names = ["test"] if args.test else SETS

    items, sets = [], []
    for name in names:
        part = load(DATA / f"{name}.jsonl")
        if args.limit:
            part = [i for label in ("scam", "normal") for i in [x for x in part if x["label"] == label][:args.limit]]
        items += part
        sets += [name] * len(part)

    def scored(method):
        return [row | {"set": name} for row, name in zip(run(method, items), sets, strict=True)]

    rows_a = scored(keyword_check)
    print(report_sets("A keywords", rows_a, names))
    print(f"  R6 script: {'ok' if r6_ok(keyword_check) else 'FAILED'}")
    if not args.model_file and not args.server:
        return

    name = args.model or args.model_file.stem
    gpu = GpuMemory()
    start = time.perf_counter()
    with gpu, (nullcontext() if args.server else LocalServer(args.exe, args.model_file, cpu=args.cpu)) as local:
        loaded = time.perf_counter() - start
        check = LLMCheck(model=name, server=args.server or local.url, thinking=args.thinking,
                         check_signs=not args.no_sign_check).check
        r6 = r6_ok(check)  # also warms up the model, so the first item is not slower
        rows_b = scored(check)
    title = f"B {name}, prompt {PROMPT_VERSION}" + (", thinking" if args.thinking else "") + (", CPU" if args.cpu else "") + (", no sign check" if args.no_sign_check else "")
    rows_max = [r | {"set": s} for r, s in zip(combine(rows_a, rows_b, max), sets)]
    rows_mean = [r | {"set": s} for r, s in zip(combine(rows_a, rows_b, lambda a, b: (a + b) / 2), sets)]
    print(report_sets(title, rows_b, names))
    print(f"  R6 script: {'ok' if r6 else 'FAILED'}")
    print(f"  start of the server: {loaded:.1f} s. GPU memory: {gpu.before} MiB before, {gpu.peak} MiB at most")
    if not args.test:  # A+B was not chosen
        print(report_sets("A+B, higher score", rows_max))
        print(report_sets("A+B, mean score", rows_mean))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / (title[2:].replace(", ", "_").replace(" ", "-") + ("_try" if args.limit else "") + ".json")
    target = TEST_OUTPUT if args.test else target
    target.write_text(json.dumps([{"id": r["item"]["id"], "label": r["item"]["label"], "score_a": a["score"], "score_b": r["score"],
                                   "signs": r["signs"], "time_sec": r["time_sec"], "error": r["error"]}
                                  for a, r in zip(rows_a, rows_b)], indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
