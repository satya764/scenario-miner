"""A/A test for the release gate: compare a recipe against itself.

Every model here was trained the same way and differs only by random seed, so any REGRESSION
is a false alarm. Prints false alarms for single-model pairs and for seed groups, then checks
the gate can still see real damage by adding error to one side on purpose.

    python scripts/aa_test.py out/exp_results.json "learned:models/exp/control_s{}.pkl" 0 1 2 3 4 5

The results file is a gate cache (or a list of gate rows) that already has every seed's errors.
"""

from __future__ import annotations

import copy
import itertools
import json
import sys
from pathlib import Path

from scenario_miner.gate import compare


def load(path):
    d = json.loads(Path(path).read_text())
    return d["results"] if isinstance(d, dict) else d


def blocked(rows):
    return [f"{r.name} {r.change_pct:+.1f}% ({r.why})" for r in rows if r.status == "regression"]


def main(path, pattern, *seeds):
    res = load(path)
    names = [pattern.format(s) for s in seeds]
    missing = [n for n in names if n not in res[0]["errors"]]
    if missing:
        sys.exit(f"not in {path}: {missing}")

    pairs = [(a, b) for a, b in itertools.permutations(names[:3], 2)]
    single = [(a, b, blocked(compare(res, a, b))) for a, b in pairs]
    print(f"single models, same recipe: {sum(bool(x[2]) for x in single)} of {len(single)} pairs blocked")
    for a, b, bad in single:
        if bad:
            print(f"  {Path(a).stem} -> {Path(b).stem}: {'; '.join(bad)}")

    half = len(names) // 2
    splits = []
    for left in itertools.combinations(range(len(names)), half):
        right = tuple(i for i in range(len(names)) if i not in left)
        if left < right and len(splits) < 5:
            splits.append(([names[i] for i in left], [names[i] for i in right]))
    group = []
    for a, b in splits:
        for x, y in ((a, b), (b, a)):
            rows = compare(res, x, y)
            group.append((x, y, blocked(rows), [r.name for r in rows if r.status == "not proven"]))
    print(f"seed groups of {half}: {sum(bool(g[2]) for g in group)} of {len(group)} comparisons blocked "
          f"({len(splits)} splits of {len(names)} models, both directions)")
    for x, y, bad, _ in group:
        if bad:
            print(f"  {[Path(n).stem for n in x]} -> {[Path(n).stem for n in y]}: {'; '.join(bad)}")

    a, b = splits[0]
    print("errors added on purpose to the second group:")
    for slice_, bump in [("turning_right", 1.05), ("turning_right", 1.10), ("turning_right", 1.20), ("all", 1.05)]:
        r2 = copy.deepcopy(res)
        for r in r2:
            if slice_ == "all" or slice_ in r["tags"]:
                for n in b:
                    r["errors"][n]["fde"] *= bump
        rows = {r.name: r for r in compare(r2, a, b)}
        print(f"  +{(bump - 1) * 100:.0f}% on {slice_:14s}: {rows[slice_].status}")


if __name__ == "__main__":
    main(*sys.argv[1:])
