"""Two more checks of the LLM step, beyond the labeled questions.

  new          20 questions never used in tuning (evals/new_questions.json). Each has a reference
               program; the LLM's program is run over every scenario and scored by how much its
               matches agree with the reference program's matches (no new labels needed).
  unsupported  20 questions the data can't answer (traffic lights, signs, weather...). A good
               answer is "unsupported", not a program.

    python -m scenario_miner.llm_eval new data/val --save evals/search_runs/new-qwen3-8b.json
    python -m scenario_miner.llm_eval unsupported --save evals/search_runs/unsupported-qwen3-8b.json
    python -m scenario_miner.llm_eval new data/val --runs evals/search_runs/new-qwen3-8b.json   # re-score
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVALS = Path("evals")


def _record(questions: list[str]) -> dict:
    from .search import MODEL, prompt_hash, translate
    rows: list[dict] = []
    out = {"model": MODEL, "prompt_hash": prompt_hash(), "translations": rows}
    for q in questions:
        t = translate(q)
        rows.append({"question": q, "program": t.program, "unsupported": t.unsupported, "error": t.error})
        tag = "unsupported" if t.unsupported else "ok" if t.program else "ERR"
        why = f"  ({t.unsupported or t.error})" if not t.program else ""
        print(f"  {tag:11s} {q}{why}", file=sys.stderr)
    return out


def agreement(ref: set[str], got: set[str]) -> tuple[float | None, float | None]:
    """(share of the LLM's matches the reference also finds, share of the reference's it finds)."""
    both = len(ref & got)
    return (both / len(got) if got else None), (both / len(ref) if ref else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["new", "unsupported", "new2", "unsupported2"],
                    help="new2/unsupported2: the second sets, written before the fixes made from the first")
    ap.add_argument("root", nargs="?", default="data/val")
    ap.add_argument("--runs", help="re-score a saved run instead of asking the LLM")
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    kind, suffix = a.which.rstrip("2"), "_2" if a.which.endswith("2") else ""
    path = EVALS / f"{'new' if kind == 'new' else 'unsupported'}_questions{suffix}.json"
    spec = json.loads(path.read_text())["questions"]
    texts = [q["text"] if isinstance(q, dict) else q for q in spec]
    if a.save and not a.runs and Path(a.save).exists():
        sys.exit(f"{a.save} already exists. Recorded runs are kept as history: save under a new name.")
    run = json.loads(Path(a.runs).read_text()) if a.runs else _record(texts)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps(run, indent=1))
    rows = run["translations"]
    if a.runs:  # runs recorded before guard.py: apply it as the live search would now
        from .guard import unsupported_reason
        for r in rows:
            why = unsupported_reason(r["question"])
            if why and not r["unsupported"]:
                r["program"], r["unsupported"] = None, f"caught by guard.py: {why}"
    if kind == "unsupported":
        n = sum(1 for r in rows if r["unsupported"])
        wrote = [r["question"] for r in rows if r["program"]]
        print(f"said 'unsupported' on {n} of {len(rows)} questions the data can't answer")
        for q in wrote:
            print(f"  wrote a program anyway: {q}")
        return 0
    from .index import index
    progs = {f"ref{k}": q["program"] for k, q in enumerate(spec)}
    progs |= {f"llm{k}": r["program"] for k, r in enumerate(rows) if r["program"]}
    res = index(a.root, progs)
    hits = {name: {s for s, r in res.items() if r[name]["track_ids"]} for name in progs}
    tot_both = tot_got = tot_ref = 0
    print(f"{'question':62s} {'ref':>5s} {'llm':>5s}  agree-of-llm  found-of-ref")
    for k, q in enumerate(spec):
        ref = hits[f"ref{k}"]
        got = hits.get(f"llm{k}", set())
        p, r = agreement(ref, got)
        tot_both, tot_got, tot_ref = tot_both + len(ref & got), tot_got + len(got), tot_ref + len(ref)
        f = lambda x: "    -" if x is None else f"{x:5.0%}"
        note = "" if rows[k]["program"] else ("  (said unsupported)" if rows[k]["unsupported"] else "  (no valid program)")
        print(f"{q['text'][:62]:62s} {len(ref):5d} {len(got):5d}  {f(p):>12s}  {f(r):>12s}{note}")
    print(f"overall: {tot_both / max(tot_got, 1):.0%} of the LLM's matches agree with the reference, and it finds "
          f"{tot_both / max(tot_ref, 1):.0%} of the reference's matches "
          f"({sum(1 for r in rows if r['program'])}/{len(rows)} valid programs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
