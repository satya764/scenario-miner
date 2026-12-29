"""Run a set of programs over every scenario in a folder, in parallel, and save what matched.

    python -m scenario_miner.index data/val evals/queries.json out/matches.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from .data import load_scenario, scenario_dirs
from .functions import Context
from .program import check, run


def _one(args):
    d, programs = args
    s = load_scenario(d)
    ctx = Context(s)  # shared across programs so lane lookups are computed once
    return s.scenario_id, {qid: asdict(run(p, s, ctx)) for qid, p in programs.items()}


def index(root: str | Path, programs: dict[str, dict], workers: int | None = None) -> dict[str, dict]:
    for p in programs.values():
        check(p)
    dirs = scenario_dirs(root)
    with ProcessPoolExecutor(workers or os.cpu_count() or 2) as ex:
        return dict(ex.map(_one, [(d, programs) for d in dirs], chunksize=8))


def main(argv: list[str]) -> None:
    root, queries_path, out = argv
    queries = json.loads(Path(queries_path).read_text())
    t = time.time()
    res = index(root, {q["id"]: q["program"] for q in queries})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res))
    print(f"{len(res)} scenarios in {time.time() - t:.0f}s")
    for q in queries:
        n = sum(r[q["id"]]["track_ids"] != [] for r in res.values())
        print(f"  {q['id']:26s} {n:5d}")


if __name__ == "__main__":
    main(sys.argv[1:])
