"""Score held-out set 3 exactly as evals/pool_set_3/PLAN.md says.

    python scripts/score_pool_set_3.py

Reads labeling/set3_items.json, evals/pool_set_3/matches.json (rule matches) and evals/pool_set_3/labels_person.jsonl,
plus set 2 (labeling/pool_items.json, evals/pool_set/labels_person.jsonl) for the 30-per-question
precision. Unsure answers are left out of every number and counted.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score_pool_set import latest, wilson  # noqa: E402

DIR = Path("evals/pool_set_3")
ITEMS = Path("labeling/set3_items.json")
SET2_ITEMS, SET2_LABELS = Path("labeling/pool_items.json"), Path("evals/pool_set/labels_person.jsonl")


def rows(path: Path) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["query_id"], r["scenario_id"])] = r
    return out


def pct(k: int, n: int) -> str:
    if not n:
        return "no answers yet"
    lo, hi = wilson(k, n)
    return f"{k / n:.0%} ({k}/{n}, 95% CI {lo:.0%}-{hi:.0%})"


def main() -> int:
    items = json.loads(ITEMS.read_text())
    mfile = json.loads((DIR / "matches.json").read_text())
    matches, n_pool = mfile["matches"], mfile["n_scenarios"]
    lab = rows(DIR / "labels_person.jsonl")
    ans = {k: r["answer"] for k, r in lab.items()}
    set2 = latest(SET2_LABELS)
    set2_items = json.loads(SET2_ITEMS.read_text())

    def hit(q: str, s: str) -> bool:
        return bool(matches[s][q]["matched"])

    print("1. Precision, 30 matched clips per question (15 from set 2 + 15 from set 3)")
    tot_y = tot_n = 0
    for q in sorted({i["query_id"] for i in items if i["part"] == "more"}):
        keys = [(q, i["scenario_id"]) for i in items if i["part"] == "more" and i["query_id"] == q]
        keys2 = [(q, i["scenario_id"]) for i in set2_items if i["query_id"] == q and hit(q, i["scenario_id"])]
        a3, a2 = [ans.get(k) for k in keys], [set2.get(k) for k in keys2]
        y, n = a3.count("yes") + a2.count("yes"), a3.count("no") + a2.count("no")
        tot_y, tot_n = tot_y + y, tot_n + n
        print(f"  {q:24s} {pct(y, y + n)}  unsure {a3.count('unsure') + a2.count('unsure')}, "
              f"unlabeled {a3.count(None)}")
    print(f"  {'all':24s} {pct(tot_y, tot_y + tot_n)}")

    print("\n2. Recall on 200 random pool scenarios (the clips the person says have the event)")
    rec = [i for i in items if i["part"] == "recall"]
    for qd in rec[0]["questions"] if rec else []:
        q = qd["query_id"]
        yes = [i["scenario_id"] for i in rec if ans.get((q, i["scenario_id"])) == "yes"]
        found = sum(hit(q, s) for s in yes)
        labeled = sum(1 for i in rec if ans.get((q, i["scenario_id"])) in ("yes", "no"))
        base = len(yes) / labeled if labeled else 0
        print(f"  {q:24s} recall {pct(found, len(yes))}; the event is in {len(yes)} of {labeled} "
              f"random clips ({base:.0%}, about {base * n_pool:.0f} of {n_pool} pool scenarios)")

    print("\n3. Timing, matched clips the person said yes to (rule window vs the person's times)")
    starts, ends, overlap = [], [], 0
    for k, r in lab.items():
        if "start" not in r or r["answer"] != "yes":
            continue
        q, s = k
        wins = matches[s][q].get("windows") or []
        if not wins:
            continue
        a0, a1 = min(w[0] for w in wins), max(w[1] for w in wins)
        starts.append(a0 - r["start"])
        ends.append(a1 - r["end"])
        overlap += a0 <= r["end"] and r["start"] <= a1
    if starts:
        def med(x: list[float]) -> float:
            x = sorted(x)
            return (x[len(x) // 2] + x[(len(x) - 1) // 2]) / 2
        n = len(starts)
        print(f"  {n} clips: rule window overlaps the person's in {overlap} of {n}")
        print(f"  start, rule minus person: median {med(starts):+.1f} s, within 1 s in "
              f"{sum(abs(x) <= 1 for x in starts)} of {n}")
        print(f"  end, rule minus person: median {med(ends):+.1f} s, within 1 s in "
              f"{sum(abs(x) <= 1 for x in ends)} of {n}")
    else:
        print("  no timed answers yet")

    print("\n4. Cut-in misses: a vehicle changes lanes to within 30 m ahead, the rule says no")
    cut = [(i["query_id"], i["scenario_id"]) for i in items if i["part"] == "cutin"]
    a = [ans.get(k) for k in cut]
    y, n = a.count("yes"), a.count("no")
    print(f"  the person says it is a cut-in in {pct(y, y + n)}; unsure {a.count('unsure')}, unlabeled {a.count(None)}")
    left = defaultdict(int)
    for i in items:
        if i.get("questions"):
            for qd in i["questions"]:
                left["unlabeled"] += (qd["query_id"], i["scenario_id"]) not in ans
        else:
            left["unlabeled"] += (i["query_id"], i["scenario_id"]) not in ans
    print(f"\n{left['unlabeled']} answers still to give")
    return 0


if __name__ == "__main__":
    sys.exit(main())
