"""One turn of the data engine: find where the model is weakest, mine more of it, retrain, gate.

    1. weakest  read a gate run and pick the slice where the model's error is worst
    2. build    turn the train scenarios into training examples, and tag every example with the
                slices its agent's future falls into, using the same search blocks as the gate
    3. train    retrain with the mined slice weighted up (everything else unchanged)
    4. gate     python -m scenario_miner.gate data/val --champion learned:<old> --candidate learned:<new>

    python -m scenario_miner.engine weakest out/gate_v1.json learned_mlp
    python -m scenario_miner.engine build data/train out/train_set.npz
    python -m scenario_miner.engine build data/pool out/pool_set.npz
    python -m scenario_miner.engine mine out/pool_set.npz turning_right evals/engine/round3_mined.txt
    python -m scenario_miner.engine merge out/train_set.npz out/pool_set.npz evals/engine/round3_mined.txt out/D.npz
    python -m scenario_miner.engine train out/D.npz models/mlp_mined_s0.npz --seed 0

Tagging uses the agent's own future (steps 50-109), the same window the gate slices on, so
"mined left turns" means "agents that go on to turn left", which the model must learn to predict
from their first 5 s.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import OBSERVED_STEPS, load_scenario, scenario_dirs
from .functions import Context
from .gate import SLICES
from .learned import ACCEL, examples, fit, save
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
    if best is None:
        raise ValueError(f"no slice has {min_n} or more scenarios")
    return best


def _tagged(job: tuple[str, str]):
    scenario_dir, accel_from = job
    s = load_scenario(scenario_dir)
    X, Y, ids = examples(s, with_ids=True, accel_from=accel_from)
    if not X:
        return [], [], [], []
    ctx = Context(s)
    sel = {name: _eval(prog, ctx) for name, prog in AGENT_SLICES.items()}
    tags = [[bool(sel[n].get(tid) is not None and sel[n][tid][OBSERVED_STEPS:].any()) for n in NAMES] for tid in ids]
    return X, Y, tags, [s.scenario_id] * len(X)


def build(root: str, out: str, accel_from: str = ACCEL):
    dirs = [str(d) for d in scenario_dirs(root)]
    X, Y, T, S = [], [], [], []
    with ProcessPoolExecutor(os.cpu_count() or 2) as ex:
        for n, (x, y, t, sid) in enumerate(ex.map(_tagged, [(d, accel_from) for d in dirs], chunksize=8), 1):
            X += x
            Y += y
            T += t
            S += sid
            if n % 500 == 0:
                print(f"  {n}/{len(dirs)} scenarios, {len(X)} agents", file=sys.stderr)
    Xa, Ya, Ta = np.array(X, np.float32), np.array(Y, np.float32), np.array(T, bool)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=Xa, Y=Ya, tags=Ta, names=np.array(NAMES), n_scenarios=len(dirs),
                        scenario=np.array(S), accel_from=np.array(accel_from))
    print(f"{len(Xa)} agents from {len(dirs)} scenarios -> {out}")
    for k, name in enumerate(NAMES):
        print(f"  {name:18s} {int(Ta[:, k].sum()):6d} agents ({Ta[:, k].mean():.1%})")


def mine(pool: str, slice_name: str, out: str, random_like: str | None = None, seed: int = 2026) -> list[str]:
    """Scenario ids in the pool where some agent's future falls in the slice. With random_like,
    also write the same number of pool scenarios picked at random: the control for 'more data'."""
    import random
    d = np.load(pool)
    names = list(d["names"])
    hit = d["tags"][:, names.index(slice_name)]
    ids = sorted(set(d["scenario"][hit]))
    Path(out).write_text("\n".join(ids) + "\n")
    print(f"{len(ids)} of {len(set(d['scenario']))} pool scenarios have an agent that goes on to {slice_name} -> {out}")
    if random_like:
        rnd = sorted(random.Random(seed).sample(sorted(set(d["scenario"])), len(ids)))
        Path(random_like).write_text("\n".join(rnd) + "\n")
        print(f"{len(rnd)} random pool scenarios -> {random_like}")
    return ids


def merge(base: str, pool: str, ids_file: str, out: str):
    """Training set = every base example + the pool examples from the listed scenarios."""
    b, p = np.load(base), np.load(pool)
    kinds = {str(x["accel_from"]) if "accel_from" in x.files else "mixed" for x in (b, p)}
    if len(kinds) > 1:
        raise ValueError(f"{base} and {pool} were built with different acceleration inputs {sorted(kinds)}; rebuild one")
    ids = Path(ids_file).read_text().split()
    m = np.isin(p["scenario"], ids)
    S = np.concatenate([b["scenario"], p["scenario"][m]])
    np.savez_compressed(out, X=np.concatenate([b["X"], p["X"][m]]), Y=np.concatenate([b["Y"], p["Y"][m]]),
                        tags=np.concatenate([b["tags"], p["tags"][m]]), names=b["names"],
                        n_scenarios=len(set(S)), scenario=S, accel_from=np.array(kinds.pop()))
    print(f"{len(S)} agents from {len(set(S))} scenarios -> {out}")


def train(dataset: str, out: str, upweight: list[str] | None = None, factor: float = 3.0, seed: int = 0,
          exclude: str | None = None):
    d = np.load(dataset)
    X, Y, T, names = d["X"], d["Y"], d["tags"], list(d["names"])
    if exclude:  # keep these scenarios out of training (a model-selection split)
        held = set(Path(exclude).read_text().split())
        keep = ~np.isin(d["scenario"], list(held))
        X, Y, T = X[keep], Y[keep], T[keep]
        n_scen = len(set(d["scenario"][keep]))
        print(f"left out {len(held)} scenarios ({int((~keep).sum())} agents) for model selection")
    else:
        n_scen = len(set(d["scenario"])) if "scenario" in d else int(d["n_scenarios"])
    w = np.ones(len(X))
    for name in upweight or []:
        mined = T[:, names.index(name)]
        w[mined] = factor
        print(f"weighting {int(mined.sum())} mined '{name}' agents x{factor}")
    model = fit(X, Y, seed=seed, sample_weight=w)
    import sklearn

    # a dataset built before round 7 has no accel_from: its inputs are the old "mixed" kind
    accel_from = str(d["accel_from"]) if "accel_from" in d.files else "mixed"
    model.update(n_scenarios=n_scen, trained_on=str(dataset), upweight=",".join(upweight or []), accel_from=accel_from,
                 factor=factor if upweight else 1.0, seed=seed, sklearn_version=sklearn.__version__)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save(model, out)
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
    b.add_argument("--accel", choices=("mixed", "reported"), default=ACCEL,
                   help="acceleration input (fix #74): 'mixed' is the shipped model's, see PLAN.md round 7")
    m = sub.add_parser("mine")
    m.add_argument("pool")
    m.add_argument("slice", choices=NAMES)
    m.add_argument("out")
    m.add_argument("--random-like", help="also write the same number of random pool scenarios here")
    g = sub.add_parser("merge")
    g.add_argument("base")
    g.add_argument("pool")
    g.add_argument("ids")
    g.add_argument("out")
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
        build(a.root, a.out, a.accel)
    elif a.cmd == "mine":
        mine(a.pool, a.slice, a.out, a.random_like)
    elif a.cmd == "merge":
        merge(a.base, a.pool, a.ids, a.out)
    else:
        train(a.dataset, a.out, a.upweight, a.factor, a.seed, a.exclude)


if __name__ == "__main__":
    main()
