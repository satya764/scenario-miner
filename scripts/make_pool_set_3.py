"""Pick held-out set 3 (evals/pool_set_3/PLAN.md) from pool scenarios not used in set 2.

    python scripts/make_pool_set_3.py data/pool out/matches_pool.json [--render]

Writes labeling/set3_items.json. Three parts, shuffled together:
  more    15 more clips each rule matched, for the 10 person-labeled questions, so each has 30 (#58).
          5 per question also ask when the event starts and ends (#65).
  recall  200 random scenarios, each asked 3 questions: lane change, cut-in, jaywalking (#23).
  cutin   50 scenarios where a vehicle changes lanes and ends up within 30 m ahead of the AV, but the
          cut-in rule didn't match: what the rule misses (#79).
If set3_items.json already exists it is kept, so a set being labeled never changes.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

MORE, TIMED, RECALL, CUTIN, SEED = 15, 5, 200, 50, 2028
MEASURED = {"cyclist_near", "bus_near"}
RECALL_QS = ["ego_lane_change", "cut_in", "jaywalking"]
OUT = Path("labeling")
# A loose cut-in: any vehicle that changes lanes and is ever within 30 m ahead of the AV. Used only
# to find candidates the real rule rejects; the person decides.
LOOSE_CUT_IN = {"block": "in_front_of", "of": {"block": "objects", "category": "ego"},
                "related": {"block": "changing_lanes", "of": {"block": "objects", "category": "vehicle"}},
                "max_dist": 30, "lateral": 2.0}


def pick(queries: list[dict], matches: dict[str, dict], loose: set[str], used: set[str]) -> list[dict]:
    rng = random.Random(SEED)
    text = {q["id"]: q["text"] for q in queries}
    free = sorted(s for s in matches if s not in used)
    items: list[dict] = []
    taken: set[str] = set()
    for q in queries:
        if q["id"] in MEASURED:
            continue
        hit = [s for s in free if matches[s][q["id"]]["track_ids"] and s not in taken]
        chosen = rng.sample(hit, min(MORE, len(hit)))
        for k, sid in enumerate(chosen):
            items.append({"part": "more", "query_id": q["id"], "question": q["text"], "scenario_id": sid,
                          "timing": k < TIMED})
        taken |= set(chosen)
    rest = [s for s in free if s not in taken]
    for sid in rng.sample(rest, RECALL):
        items.append({"part": "recall", "scenario_id": sid,
                      "questions": [{"query_id": k, "question": text[k]} for k in RECALL_QS]})
        taken.add(sid)
    cand = [s for s in free if s in loose and s not in taken and not matches[s]["cut_in"]["track_ids"]]
    for sid in rng.sample(cand, min(CUTIN, len(cand))):
        items.append({"part": "cutin", "query_id": "cut_in", "question": text["cut_in"], "scenario_id": sid})
    rng.shuffle(items)
    return items


def main(root: str, matches_path: str, render: bool = False) -> None:
    path = OUT / "set3_items.json"
    if path.exists():
        items = json.loads(path.read_text())
        print(f"using existing {path} ({len(items)} items)")
    else:
        from scenario_miner.index import index
        matches = json.loads(Path(matches_path).read_text())
        used = {i["scenario_id"] for i in json.loads((OUT / "pool_items.json").read_text())}
        res = index(root, {"loose": LOOSE_CUT_IN})
        loose = {s for s, r in res.items() if r["loose"]["track_ids"]}
        print(f"loose cut-in candidates: {len(loose)} of {len(res)}")
        items = pick(json.loads(Path("evals/queries.json").read_text()), matches, loose, used)
        OUT.mkdir(exist_ok=True)
        path.write_text(json.dumps(items, indent=1))
        parts: dict[str, int] = {}
        for i in items:
            parts[i["part"]] = parts.get(i["part"], 0) + 1
        print(f"wrote {path}: {parts}, {len({i['scenario_id'] for i in items})} clips")
    if render:
        from scenario_miner.data import scenario_dirs
        sys.path.insert(0, str(Path(__file__).parent))
        from make_label_set import _render_all
        dirs = {d.name: d for d in scenario_dirs(root)}
        todo = [i for i in items if not (OUT / "clips" / f"{i['scenario_id']}.gif").exists()]
        _render_all(todo, dirs, OUT)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--render"]
    main(*args, render="--render" in sys.argv)
