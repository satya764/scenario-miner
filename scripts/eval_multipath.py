"""Score multi-path models the benchmark way: best of 6 paths (minADE6, minFDE6, miss rate at
2 m) and the single best guess (K=1), on the focal vehicle of each scenario.

    python scripts/eval_multipath.py data/val models/mp_s0.npz [more models ...]
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scenario_miner.data import OBSERVED_STEPS, load_scenario, scenario_dirs
from scenario_miner.multipath import load, predict_all


def _one(args):
    d, paths = args
    s = load_scenario(d)
    gt = s.focal.xy[OBSERVED_STEPS:]
    if s.focal.object_type != "vehicle" or np.isnan(gt).any():
        return None
    out = {}
    for p in paths:
        modes, _, single = predict_all(s, s.focal, load(p))
        dist = np.linalg.norm(modes - gt[None], axis=-1)
        one = single if single is not None else modes[0]
        d1 = np.linalg.norm(one - gt, axis=-1)
        out[p] = (dist.mean(1).min(), dist[:, -1].min(), float(dist[:, -1].min() > 2), d1.mean(), d1[-1])
    return out


def main(root, *paths):
    with ProcessPoolExecutor(os.cpu_count() or 2) as ex:
        rows = [r for r in ex.map(_one, [(d, paths) for d in scenario_dirs(root)], chunksize=8) if r]
    print(f"{len(rows)} scenarios with a vehicle to predict in {root}")
    print(f"{'model':40s} {'minADE6':>8s} {'minFDE6':>8s} {'MR6':>6s} {'ADE1':>7s} {'FDE1':>7s}")
    for p in paths:
        a = np.array([r[p] for r in rows])
        print(f"{os.path.basename(p):40s} {a[:, 0].mean():8.2f} {a[:, 1].mean():8.2f} {a[:, 2].mean():6.0%} {a[:, 3].mean():7.2f} {a[:, 4].mean():7.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
