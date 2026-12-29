"""Score programs against the audited labels (Claude-labeled blind, a sample re-checked by a person).

The labelled set has, per question, clips the reference program matched and clips it didn't,
all labelled blind. For any program (the reference, or one an LLM wrote) we run it on those
clips and count:

  precision  - of the clips it matched, how many the labeller said yes to
  recall     - of the clips the labeller said yes to, how many it matched

Recall is measured on the labelled clips only; the unmatched clips are a random sample, so a
miss there stands for many in the full set. "unsure" labels are left out of both.

    python -m scenario_miner.evaluate data/val            # reference programs
    python -m scenario_miner.evaluate data/val --search   # LLM translations of every phrasing
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from .data import load_scenario
from .functions import Context
from .program import ProgramError, check, run

EVALS = Path("evals")


FINAL_LABELS = ["labels_final_dev.jsonl", "labels_dev_overlap.jsonl", "labels_final_holdout.jsonl", "labels_measured.jsonl"]


def load_labels(path: Path = EVALS / "labels.jsonl") -> dict[tuple[str, str], str]:
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            latest[(r["query_id"], r["scenario_id"])] = r["answer"]
    return latest


@dataclass
class Score:
    query_id: str
    phrasing: str
    tp: int
    fp: int
    fn: int
    tn: int
    valid_program: bool = True

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None


def score_program(program: dict | None, query_id: str, phrasing: str, labels, root: Path, cache: dict) -> Score:
    if program is not None:
        try:
            check(program)
        except ProgramError:  # a recorded program that today's checker rejects counts as invalid
            program = None
    sc = Score(query_id, phrasing, 0, 0, 0, 0, program is not None)
    for (qid, sid), answer in sorted(labels.items()):
        if qid != query_id or answer == "unsure":
            continue
        truth = answer == "yes"
        if program is None:
            hit = False
        else:
            if sid not in cache:
                s = load_scenario(root / sid)
                cache[sid] = (s, Context(s))
            s, ctx = cache[sid]
            hit = run(program, s, ctx).matched
        if hit and truth:
            sc.tp += 1
        elif hit:
            sc.fp += 1
        elif truth:
            sc.fn += 1
        else:
            sc.tn += 1
    return sc


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a proportion k/n (Wilson score), fine for small n and for k = 0 or n."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# Their labels are the same distance measurement as the rule, so they would score 100% by
# construction. They are shown per question but kept out of every overall number.
MEASURED = {"cyclist_near", "bus_near"}


def totals(scores: list[Score]) -> dict:
    valid, programs = sum(s.valid_program for s in scores), len(scores)
    scores = [s for s in scores if s.query_id not in MEASURED]
    tp, fp, fn, tn = (sum(getattr(s, k) for s in scores) for k in ("tp", "fp", "fn", "tn"))
    return {"precision": tp / (tp + fp) if tp + fp else None, "precision_ci": wilson(tp, tp + fp),
            "recall": tp / (tp + fn) if tp + fn else None,
            "missed": fn, "unmatched": fn + tn, "missed_ci": wilson(fn, fn + tn),
            "valid_programs": valid, "programs": programs}


def table(scores: list[Score]) -> str:
    f = lambda x: "  -  " if x is None else f"{x:5.0%}"  # noqa: E731
    lines = [f"{'question':26s} {'phrasing':48s} {'prec':>5s} {'recall':>6s}  tp fp fn tn"]
    for s in scores:
        lines.append(f"{s.query_id:26s} {s.phrasing[:48]:48s} {f(s.precision)} {f(s.recall):>6s}  "
                     f"{s.tp:2d} {s.fp:2d} {s.fn:2d} {s.tn:2d}" + ("" if s.valid_program else "  (no valid program)")
                     + ("  (measured, not in totals)" if s.query_id in MEASURED else ""))
    t = totals(scores)
    ci = t["precision_ci"]
    lines.append(f"overall (judged questions only): precision {f(t['precision'])}, recall {f(t['recall'])}, "
                 f"valid programs {t['valid_programs']}/{t['programs']}")
    if ci:
        lines.append(f"  precision 95% CI {ci[0]:.0%}-{ci[1]:.0%} over {sum(s.tp + s.fp for s in scores)} matched clips")
    if t["missed_ci"]:
        lines.append(f"  misses: {t['missed']} of {t['unmatched']} sampled unmatched clips had the event "
                     f"(95% CI up to {t['missed_ci'][1]:.0%}). The sample over-represents matches, so 'recall' "
                     f"above is recall on the labelled sample, not on all scenarios.")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--search", action="store_true", help="score LLM translations instead of reference programs")
    ap.add_argument("--runs", default=None, help="recorded translations (JSON); default: translate live")
    ap.add_argument("--save", default=None, help="write translations here for later re-scoring")
    ap.add_argument("--holdout", action="store_true",
                    help="translate evals/paraphrases_holdout.json instead of the queries' own phrasings")
    ap.add_argument("--min-precision", type=float, default=None)
    ap.add_argument("--min-recall", type=float, default=None)
    ap.add_argument("--check-prompt", action="store_true",
                    help="with --runs: fail if the prompt changed since the run was recorded")
    ap.add_argument("--labels", default=",".join(str(EVALS / f) for f in FINAL_LABELS),
                    help="labels file(s), JSONL, comma separated; later files win on the same clip")
    a = ap.parse_args(argv)
    root = Path(a.root)
    queries = json.loads((EVALS / "queries.json").read_text())
    labels = {}
    for path in a.labels.split(","):
        labels.update(load_labels(Path(path)))
    cache: dict = {}
    scores = []
    if not a.search:
        for q in queries:
            scores.append(score_program(q["program"], q["id"], q["text"], labels, root, cache))
    else:
        if a.runs:
            runs = json.loads(Path(a.runs).read_text())
            if a.check_prompt:
                from .search import prompt_hash
                if runs.get("prompt_hash") != prompt_hash():
                    print(f"STALE: {a.runs} was recorded with a different prompt or model "
                          f"({runs.get('prompt_hash')} vs {prompt_hash()} now). Re-run the LLM and save again.")
                    return 1
        else:
            from .search import MODEL, prompt_hash, translate
            if a.save and Path(a.save).exists():
                sys.exit(f"{a.save} already exists. Recorded runs are kept as history: save under a new name.")
            runs = {"model": MODEL, "prompt_hash": prompt_hash(), "translations": []}
            held = json.loads((EVALS / "paraphrases_holdout.json").read_text()) if a.holdout else None
            for q in queries:
                for text in (held[q["id"]] if held else [q["text"], *q["paraphrases"]]):
                    tr = translate(text)
                    runs["translations"].append({"query_id": q["id"], "phrasing": text, "program": tr.program,
                                                 "error": tr.error, "unsupported": tr.unsupported,
                                                 "attempts": len(tr.attempts)})
                    why = "" if tr.program else f"  ({tr.unsupported or tr.error})"
                    print(f"  {'ok ' if tr.program else 'ERR'} {text}{why}", file=sys.stderr)
            if a.save:
                Path(a.save).parent.mkdir(parents=True, exist_ok=True)
                Path(a.save).write_text(json.dumps(runs, indent=1))
        from .guard import unsupported_reason
        for row in runs["translations"]:
            prog = None if unsupported_reason(row["phrasing"]) else row["program"]  # as the live search would now
            scores.append(score_program(prog, row["query_id"], row["phrasing"], labels, root, cache))
    print(table(scores))
    t = totals(scores)
    failed = (a.min_precision is not None and (t["precision"] or 0) < a.min_precision) or \
             (a.min_recall is not None and (t["recall"] or 0) < a.min_recall)
    if failed:
        print(f"FAILED: below the required precision {a.min_precision} / recall {a.min_recall}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
