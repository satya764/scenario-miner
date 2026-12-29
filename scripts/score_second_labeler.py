"""Compare a second person's labels (docs/label/, 50 set-2 clips) with mine.

    python scripts/score_second_labeler.py evals/pool_set/labels_second/<name>.jsonl

Prints agreement and Cohen's kappa on the clips where both of us answered yes or no, and lists
every disagreement so each one can be looked at again.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MINE = Path("evals/pool_set/labels_person.jsonl")


def latest(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["query_id"] + "|" + r["scenario_id"]] = r["answer"]
    return out


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    agree = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a == "yes" for a, _ in pairs) / n, sum(b == "yes" for _, b in pairs) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return None if chance == 1 else (agree - chance) / (1 - chance)


def main(path: str) -> None:
    other, mine = latest(Path(path)), latest(MINE)
    both = [(mine[k], other[k], k) for k in other if k in mine and {mine[k], other[k]} <= {"yes", "no"}]
    unsure = sum(1 for k in other if other[k] == "unsure")
    pairs = [(a, b) for a, b, _ in both]
    agree = sum(a == b for a, b in pairs)
    k = kappa(pairs)
    print(f"{len(other)} answers, {unsure} unsure; both said yes or no on {len(pairs)}")
    if pairs:
        print(f"agreement {agree}/{len(pairs)} = {agree / len(pairs):.0%}, kappa {k:.2f}" if k is not None
              else f"agreement {agree}/{len(pairs)}")
    for a, b, key in both:
        if a != b:
            q, s = key.split("|")
            print(f"  disagree: {q:24s} {s}  me={a} them={b}")


if __name__ == "__main__":
    main(*sys.argv[1:])
