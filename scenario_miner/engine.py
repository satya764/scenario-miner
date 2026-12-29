"""One turn of the data engine: find where the model is weakest, mine more of it, retrain, gate.

    1. weakest  read a gate run and pick the slice where the model's error is worst
    2. build    turn the train scenarios into training examples, and tag every example with the
                slices its agent's future falls into, using the same search blocks as the gate
    3. train    retrain with the mined slice weighted up (everything else unchanged)
    4. gate     python -m scenario_miner.gate data/val --champion learned:<old> --candidate learned:<new>

    python -m scenario_miner.engine weakest out/gate_v1.json learned_mlp
    python -m scenario_miner.engine build data/train out/train_set.npz
    python -m scenario_miner.engine train out/train_set.npz models/mlp_v2.pkl --upweight turning_right --factor 3

Tagging uses the agent's own future (steps 50-109), the same window the gate slices on, so
"mined left turns" means "agents that go on to turn left", which the model must learn to predict
from their first 5 s.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import OBSERVED_STEPS, load_scenario, scenario_dirs
from .functions import Context
from .gate import SLICES
from .learned import examples, fit
from .program import _eval

ALL = {"block": "either", "a": {"block": "objects", "category": "any_road_user"},
       "b": {"block": "objects", "category": "ego"}}
NAMES = list(SLICES)


def _for_every_agent(node):
    """The gate's slice program with 'the focal track' replaced by 'every track'."""
    if isinstance(node, dict):
        if node == {"block": "objects", "category": "focal"}:
            return ALL
        return {k: _for_every_agent(v) for k, v in node.items()}
    return node


AGENT_SLICES = {name: _for_every_agent(prog) for name, prog in SLICES.items()}


def weakest(results: list[dict], model: str, min_n: int = 20) -> tuple[str, float, float]:
    """(slice, its mean final error, the overall mean) for the slice the model does worst on."""
    overall = float(np.mean([r["errors"][model]["fde"] for r in results]))
    best = None
    for name in NAMES:
        rows = [r["errors"][model]["fde"] for r in results if name in r["tags"]]
        if len(rows) >= min_n and (best is None or np.mean(rows) > best[1]):
            best = (name, float(np.mean(rows)), overall)
    return best


def _tagged(scenario_dir: str):
    s = load_scenario(scenario_dir)
    X, Y, ids = examples(s, with_ids=True)
    if not X:
        return [], [], [], []
    ctx = Context(s)
    sel = {name: _eval(prog, ctx) for name, prog in AGENT_SLICES.items()}
    tags = [[bool(sel[n].get(tid) is not None and sel[n][tid][OBSERVED_STEPS:].any()) for n in NAMES] for tid in ids]
    return X, Y, tags, [s.scenario_id] * len(X)


def build(root: str, out: str):
    dirs = [str(d) for d in scenario_dirs(root)]
    X, Y, T, S = [], [], [], []
    with ProcessPoolExecutor(os.cpu_count() or 2) as ex:
        for n, (x, y, t, sid) in enumerate(ex.map(_tagged, dirs, chunksize=8), 1):
            X += x
            Y += y
            T += t
            S += sid
            if n % 500 == 0:
                print(f"  {n}/{len(dirs)} scenarios, {len(X)} agents", file=sys.stderr)
    X, Y, T = np.array(X, np.float32), np.array(Y, np.float32), np.array(T, bool)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, Y=Y, tags=T, names=np.array(NAMES), n_scenarios=len(dirs),
                        scenario=np.array(S))
    print(f"{len(X)} agents from {len(dirs)} scenarios -> {out}")
    for k, name in enumerate(NAMES):
        print(f"  {name:18s} {int(T[:, k].sum()):6d} agents ({T[:, k].mean():.1%})")


def train(dataset: str, out: str, upweight: list[str] | None = None, factor: float = 3.0, seed: int = 0,
          exclude: str | None = None):
    d = np.load(dataset)
    X, Y, T, names = d["X"], d["Y"], d["tags"], list(d["names"])
    if exclude:  # keep these scenarios out of training (a model-selection split)
        held = set(Path(exclude).read_text().split())
        keep = ~np.isin(d["scenario"], list(held))
        X, Y, T = X[keep], Y[keep], T[keep]
        print(f"left out {len(held)} scenarios ({int((~keep).sum())} agents) for model selection")
    w = np.ones(len(X))
    for name in upweight or []:
        mined = T[:, names.index(name)]
        w[mined] = factor
        print(f"weighting {int(mined.sum())} mined '{name}' agents x{factor}")
    model = fit(X, Y, seed=seed, sample_weight=w)
    import sklearn

    model.update(n_scenarios=int(d["n_scenarios"]), trained_on=str(dataset), upweight=upweight,
                 factor=factor if upweight else 1.0, seed=seed, sklearn_version=sklearn.__version__)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(model, f)
    print(f"trained on {len(X)} agents, {model['epochs']} epochs, held-back R^2 {model['best_val_r2']:.3f} -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weakest")
    w.add_argument("gate_cache")
    w.add_argument("model")
    b = sub.add_parser("build")
    b.add_argument("root")
    b.add_argument("out")
    t = sub.add_parser("train")
    t.add_argument("dataset")
    t.add_argument("out")
    t.add_argument("--upweight", choices=NAMES, action="append", help="repeat for several slices")
    t.add_argument("--exclude", help="file of scenario ids to leave out of training")
    t.add_argument("--factor", type=float, default=3.0)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "weakest":
        results = json.loads(Path(a.gate_cache).read_text())["results"]
        name, err, overall = weakest(results, a.model)
        print(f"weakest slice for {a.model}: {name} ({err:.2f} m vs {overall:.2f} m overall)")
    elif a.cmd == "build":
        build(a.root, a.out)
    else:
        train(a.dataset, a.out, a.upweight, a.factor, a.seed, a.exclude)


if __name__ == "__main__":
    main()
