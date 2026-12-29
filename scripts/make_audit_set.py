"""Pick a random sample of Claude's labels for a person to re-answer blind.

40 clips, spread evenly over the questions, drawn with a fixed seed from the clips Claude
answered yes or no (unsure ones are left out). Claude's answers are not shown. Renders any
clip that is missing, then writes labeling/audit_items.json for `python tools/label.py --audit`.

    python scripts/make_audit_set.py data/val evals/queries.json labeling/ [N]
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from scenario_miner.data import scenario_dirs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_label_set import _render_all  # noqa: E402

SEED = 2026
LABEL_FILES = ["evals/labels_claude.jsonl", "evals/labels_claude_holdout.jsonl"]


def main(root, queries_path, out_dir, n="40"):
    n = int(n)
    queries = {q["id"]: q["text"] for q in json.loads(Path(queries_path).read_text())}
    by_query = defaultdict(list)
    for path in LABEL_FILES:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if row["answer"] in ("yes", "no"):
                by_query[row["query_id"]].append(row["scenario_id"])
    rng = random.Random(SEED)
    qids = sorted(by_query)
    picked = []
    for k, qid in enumerate(qids):
        want = n // len(qids) + (1 if k < n % len(qids) else 0)
        for sid in rng.sample(sorted(set(by_query[qid])), min(want, len(set(by_query[qid])))):
            picked.append({"query_id": qid, "question": queries[qid], "scenario_id": sid})
    rng.shuffle(picked)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_items.json").write_text(json.dumps(picked, indent=1))
    dirs = {d.name: d for d in scenario_dirs(root)}
    _render_all(picked, dirs, out)


if __name__ == "__main__":
    main(*sys.argv[1:])
