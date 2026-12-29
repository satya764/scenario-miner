"""Pick the pool held-out set (evals/pool_set/PLAN.md) and render its clips.

    python scripts/make_pool_set.py data/pool out/matches_pool.json

Writes labeling/pool_items.json and the clips (labeling/clips/<scenario>.gif, nothing highlighted).
If pool_items.json already exists it is kept, so a set being labeled never changes.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from scenario_miner.data import scenario_dirs

sys.path.insert(0, str(Path(__file__).parent))
from make_label_set import _render_all  # noqa: E402

MATCHED, UNMATCHED, SEED = 15, 10, 2027
MEASURED = {"cyclist_near", "bus_near"}
OUT = Path("labeling")


def pick(queries: list[dict], matches: dict[str, dict]) -> list[dict]:
    rng = random.Random(SEED)
    items = []
    for q in queries:
        if q["id"] in MEASURED:
            continue
        hit = sorted(s for s, r in matches.items() if r[q["id"]]["track_ids"])
        miss = sorted(s for s, r in matches.items() if not r[q["id"]]["track_ids"])
        for sid in rng.sample(hit, min(MATCHED, len(hit))) + rng.sample(miss, UNMATCHED):
            items.append({"query_id": q["id"], "question": q["text"], "scenario_id": sid})
    rng.shuffle(items)
    return items


def main(root: str, matches_path: str) -> None:
    dirs = {d.name: d for d in scenario_dirs(root)}
    path = OUT / "pool_items.json"
    if path.exists():
        items = json.loads(path.read_text())
        print(f"using existing {path} ({len(items)} items)")
    else:
        items = pick(json.loads(Path("evals/queries.json").read_text()), json.loads(Path(matches_path).read_text()))
        OUT.mkdir(exist_ok=True)
        path.write_text(json.dumps(items, indent=1))
        print(f"wrote {path} ({len(items)} items)")
    _render_all(items, dirs, OUT)


if __name__ == "__main__":
    main(*sys.argv[1:])
