"""Pick clips to label for each query and render them.

For each query: up to 12 scenarios the reference program matched (to measure precision) and 8
it did not (to look for misses), drawn with a fixed seed. The clips are shuffled together and
shown without any highlight, so the person labelling can't tell which ones the system matched.

    python scripts/make_label_set.py data/val evals/queries.json out/matches.json labeling/ [--force]

--force re-renders clips that already exist (after a change to the renderer).
"""

from __future__ import annotations

import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenario_miner.data import load_scenario, scenario_dirs
from scenario_miner.render import frames, save_gif

MATCHED, UNMATCHED, SEED = 12, 8, 7


FORCE = "--force" in sys.argv


def _render(args):
    d, out = args
    if Path(out).exists() and not FORCE:
        return out
    s = load_scenario(d)
    save_gif(frames(s, None, view_m=60, step=2, size_px=520, title=s.city), out, fps=5)
    return out


def main(root, queries_path, matches_path, out_dir):
    dirs = {d.name: d for d in scenario_dirs(root)}
    out = Path(out_dir)
    if (out / "items.json").exists():
        # Keep the set that is already being labelled; only render clips that are missing.
        items = json.loads((out / "items.json").read_text())
        print(f"using existing {out / 'items.json'} ({len(items)} items)")
        return _render_all(items, dirs, out)
    queries = json.loads(Path(queries_path).read_text())
    matches = json.loads(Path(matches_path).read_text())
    rng = random.Random(SEED)
    items = []
    for q in queries:
        hit = sorted(s for s, r in matches.items() if r[q["id"]]["track_ids"])
        miss = sorted(s for s, r in matches.items() if not r[q["id"]]["track_ids"])
        for sid in rng.sample(hit, min(MATCHED, len(hit))) + rng.sample(miss, UNMATCHED):
            items.append({"query_id": q["id"], "question": q["text"], "scenario_id": sid})
    rng.shuffle(items)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(items, indent=1))
    _render_all(items, dirs, out)


def _render_all(items, dirs, out: Path):
    (out / "clips").mkdir(parents=True, exist_ok=True)
    jobs = sorted({(str(dirs[i["scenario_id"]]), str(out / "clips" / f"{i['scenario_id']}.gif")) for i in items})
    with ProcessPoolExecutor(os.cpu_count() or 2) as ex:
        for n, _ in enumerate(ex.map(_render, jobs), 1):
            if n % 25 == 0 or n == len(jobs):
                print(f"rendered {n}/{len(jobs)}")
    print(f"{len(items)} items, {len(jobs)} clips")


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if a != "--force"])
