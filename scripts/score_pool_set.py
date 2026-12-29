"""Score held-out set 2 exactly as evals/pool_set/PLAN.md says.

    python scripts/score_pool_set.py

Reads labeling/pool_items.json and, from evals/pool_set/: labels_claude.jsonl,
labels_person.jsonl and (once adjudication is done) labels_adjudicated.jsonl. Prints the report and
writes labeling/pool_adjudicate_items.json: the clips where the two disagree or either is unsure,
for `python tools/label.py --pool-adjudicate`.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

DIR = Path("evals/pool_set")
ITEMS = Path("labeling/pool_items.json")
PERSON_FINAL = True


def latest(path: Path) -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["query_id"], r["scenario_id"])] = r["answer"]
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa on yes/no pairs (pairs with an unsure are left out)."""
    pairs = [p for p in pairs if "unsure" not in p]
    n = len(pairs)
    if n == 0:
        return None
    agree = sum(a == b for a, b in pairs) / n
    pa = sum(a == "yes" for a, _ in pairs) / n
    pb = sum(b == "yes" for _, b in pairs) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return None if chance == 1 else (agree - chance) / (1 - chance)


def precision_line(name, labels, matched_keys):
    ans = [labels.get(k) for k in matched_keys]
    yes, no, uns = ans.count("yes"), ans.count("no"), ans.count("unsure")
    lo, hi = wilson(yes, yes + no)
    p = yes / (yes + no) if yes + no else float("nan")
    return p, lo, hi, f"{name:10s} {p:5.0%} ({yes}/{yes + no}, 95% CI {lo:.0%}-{hi:.0%}), unsure {uns}, unlabeled {ans.count(None)}"


def main() -> int:
    items = json.loads(ITEMS.read_text())
    mfile = json.loads((DIR / "matches.json").read_text())
    hit = mfile["item_matched"]
    claude, person = latest(DIR / "labels_claude.jsonl"), latest(DIR / "labels_person.jsonl")
    adjudicated = latest(DIR / "labels_adjudicated.jsonl")
    final: dict[tuple[str, str], str] = {}
    disputed = []
    if PERSON_FINAL:  # PLAN.md log, 2026-12-29: no adjudication round, the person's label is final
        final = {k: v for k, v in person.items() if v != "unsure"}
    for it in [] if PERSON_FINAL else items:
        k = (it["query_id"], it["scenario_id"])
        a, b = claude.get(k), person.get(k)
        if a is None:
            continue
        if b is None:  # option B (PLAN.md): the person labels only 122 of the 250
            if a != "unsure":
                final[k] = a
            continue
        if a == b and a != "unsure":
            final[k] = a
        else:
            disputed.append(it)
            if k in adjudicated:
                final[k] = adjudicated[k]
    Path("labeling/pool_adjudicate_items.json").write_text(json.dumps(disputed, indent=1))

    by_q = defaultdict(list)
    for it in items:
        by_q[it["query_id"]].append(it)
    tot = defaultdict(int)
    for qid, its in by_q.items():
        matched = [(qid, i["scenario_id"]) for i in its if hit[f"{qid}|{i['scenario_id']}"]]
        unmatched = [(qid, i["scenario_id"]) for i in its if not hit[f"{qid}|{i['scenario_id']}"]]
        n_m = mfile["matched_counts"][qid]
        n_u = mfile["n_scenarios"] - n_m
        print(f"\n{qid}: {n_m} of {mfile['n_scenarios']} pool scenarios matched; labeled {len(matched)} matched, {len(unmatched)} unmatched")
        for name, lab in (("claude", claude), ("person", person), ("final", final)):
            print("  precision " + precision_line(name, lab, matched)[3])
        f_yes = sum(final.get(k) == "yes" for k in matched)
        f_no = sum(final.get(k) == "no" for k in matched)
        u_yes = sum(final.get(k) == "yes" for k in unmatched)
        u_no = sum(final.get(k) == "no" for k in unmatched)
        if f_yes + f_no and u_yes + u_no:
            p, q = f_yes / (f_yes + f_no), u_yes / (u_yes + u_no)
            (plo, phi), (qlo, qhi) = wilson(f_yes, f_yes + f_no), wilson(u_yes, u_yes + u_no)
            rec = p * n_m / (p * n_m + q * n_u) if p * n_m + q * n_u else float("nan")
            lo = plo * n_m / (plo * n_m + qhi * n_u)
            hi = phi * n_m / (phi * n_m + qlo * n_u) if phi * n_m + qlo * n_u else 1.0
            print(f"  misses    {u_yes} of {u_yes + u_no} unmatched clips have the event; "
                  f"estimated recall over the pool {rec:.0%} (rough range {lo:.0%}-{hi:.0%})")
        for k, v in (("m_yes", f_yes), ("m_no", f_no), ("u_yes", u_yes), ("u_no", u_no)):
            tot[k] += v
    pairs = [(claude[k], person[k]) for k in claude if k in person]
    kap = kappa(pairs)
    agree = sum(a == b for a, b in pairs) / len(pairs) if pairs else float("nan")
    lo, hi = wilson(tot["m_yes"], tot["m_yes"] + tot["m_no"])
    print(f"\noverall final precision {tot['m_yes']}/{tot['m_yes'] + tot['m_no']} "
          f"(95% CI {lo:.0%}-{hi:.0%}); misses {tot['u_yes']} of {tot['u_yes'] + tot['u_no']} unmatched")
    print(f"claude vs person: {len(pairs)} clips both labeled, agree {agree:.0%}, "
          f"kappa {'-' if kap is None else f'{kap:.2f}'} (unsure pairs left out of kappa)")
    print(f"{len(disputed)} clips to adjudicate ({sum(1 for it in disputed if (it['query_id'], it['scenario_id']) in adjudicated)} done)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
