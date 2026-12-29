"""How often a person's answers agree with Claude's on the audit sample.

    python scripts/agreement.py [evals/labels_audit.jsonl]

Prints raw agreement, Cohen's kappa, and every clip where the two disagree. Clips the person
marked unsure are counted separately and left out of both numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CLAUDE = ["evals/labels_claude.jsonl", "evals/labels_claude_holdout.jsonl"]


def latest(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["query_id"], r["scenario_id"])] = r["answer"]
    return out


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a == "yes" for a, _ in pairs) / n
    pb = sum(b == "yes" for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main(audit_path="evals/labels_audit.jsonl"):
    claude = {}
    for p in CLAUDE:
        claude.update(latest(p))
    person = latest(audit_path)
    pairs, unsure, diffs = [], 0, []
    for key, ans in sorted(person.items()):
        if key not in claude:
            continue
        if ans == "unsure":
            unsure += 1
            continue
        pairs.append((claude[key], ans))
        if claude[key] != ans:
            diffs.append((key, claude[key], ans))
    agree = sum(a == b for a, b in pairs)
    print(f"answered {len(pairs)} (+{unsure} unsure)  agreement {agree}/{len(pairs)}"
          f" = {agree / max(len(pairs), 1):.0%}  kappa {kappa(pairs):.2f}")
    for (qid, sid), c, p in diffs:
        print(f"  {qid:24s} {sid[:8]}  claude={c:3s} person={p}")


if __name__ == "__main__":
    main(*sys.argv[1:])
