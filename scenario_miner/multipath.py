"""A multi-path prediction model: 6 possible futures, each with a probability.

Inputs, all in the predicted agent's own frame (origin at its last observed position, x along
its direction of travel):

  - 5 s of its own positions, with a mask for frames where it wasn't seen
  - speed, acceleration and yaw rate, all from positions (one source, not two)
  - up to 3 lane continuations ahead (straight-most, left-most and right-most branch of the lane
    graph, 8 points each), including bike lanes for cyclists
  - the 5 nearest other agents: their last 1 s of positions, velocity and type
  - its own type

Output: 6 trajectories (a point every 0.5 s for 6 s, as a correction to constant velocity) and
a probability for each. Training uses the usual winner-takes-all loss: only the path closest to
what happened is pulled toward it, and the probabilities learn which path that was. A single
averaged path would land between "turn left" and "go straight"; this doesn't.

Training examples are every fully observed moving agent in the training scenarios. The
early-stopping split is by scenario, so no scene is on both sides.

    python -m scenario_miner.multipath build data/train out/mp_train.npz [more folders ...]
    python -m scenario_miner.multipath train out/mp_train.npz models/mp_s0.pkl --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import HZ, NUM_STEPS, OBSERVED_STEPS, Scenario, Track, load_scenario, scenario_dirs
from .geometry import LaneIndex, wrap

K = 6
HIST = 50                       # 5 s of history
HORIZON = NUM_STEPS - OBSERVED_STEPS
KNOTS = np.arange(5, HORIZON + 1, 5)  # every 0.5 s
LANE_AT = np.array([2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0])
N_BRANCH = 3
N_NEIGH = 5
NEIGH_HIST = 10
TYPES = ["vehicle", "bus", "motorcyclist", "cyclist", "pedestrian"]
MIN_MOVE_M = 1.0
I = OBSERVED_STEPS - 1


# ---------------------------------------------------------------- features

def _frame(xy: np.ndarray, i: int):
    """Origin and world->agent rotation at step i, from positions only."""
    p = xy[max(0, i - 5):i + 1]
    p = p[~np.isnan(p).any(1)]
    d = p[-1] - p[0] if len(p) > 1 else np.zeros(2)
    h = np.arctan2(d[1], d[0]) if np.hypot(*d) > 0.2 else 0.0
    c, s = np.cos(h), np.sin(h)
    return xy[i], np.array([[c, s], [-s, c]]), h


def _fill(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = a.copy()
    ok = ~np.isnan(a).any(1)
    if not ok.any():
        return np.zeros_like(a), ok
    first = np.argmax(ok)
    a[:first] = a[first]
    for k in range(first + 1, len(a)):
        if not ok[k]:
            a[k] = a[k - 1]
    return a, ok


def _kinematics(xy: np.ndarray) -> tuple[float, float, float]:
    """Speed, acceleration and yaw rate at the last observed step, all from positions."""
    def speed(a, b):
        p = xy[a:b]
        if np.isnan(p).any() or len(p) < 2:
            return np.nan
        return float(np.linalg.norm(p[-1] - p[0]) / ((len(p) - 1) / HZ))
    v_now, v_before = speed(I - 4, I + 1), speed(I - 9, I - 4)
    v_now = 0.0 if np.isnan(v_now) else v_now
    acc = 0.0 if np.isnan(v_before) else (v_now - v_before) / 0.5
    d1, d0 = xy[I] - xy[I - 5], xy[I - 5] - xy[I - 10]
    yaw = 0.0
    if not (np.isnan(d1).any() or np.isnan(d0).any()) and np.hypot(*d1) > 0.5 and np.hypot(*d0) > 0.5:
        yaw = float(wrap(np.arctan2(d1[1], d1[0]) - np.arctan2(d0[1], d0[0]))) / 0.5
    return v_now, acc, yaw


def _branches(s: Scenario, lane_id: int, start: np.ndarray, length: float = 85.0) -> list[np.ndarray]:
    """Lane paths ahead through the successor graph: the straight-most, left-most and right-most."""
    lanes = s.lanes
    cl = lanes[lane_id].centerline
    j = int(np.argmin(np.linalg.norm(cl - start, axis=1)))
    first = np.vstack([start, cl[j + 1:]]) if j + 1 < len(cl) else np.vstack([start, cl[-1:]])
    leaves: list[np.ndarray] = []
    stack = [(lane_id, first, {lane_id})]
    while stack and len(leaves) < 40:
        cur, pts, seen = stack.pop()
        total = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        succ = [x for x in lanes[cur].successors if x in lanes and x not in seen]
        if total >= length or not succ:
            leaves.append(pts)
            continue
        for x in succ:
            stack.append((x, np.vstack([pts, lanes[x].centerline[1:]]), seen | {x}))
    if not leaves:
        return []

    def turn(p):
        d0 = p[min(1, len(p) - 1)] - p[0]
        d1 = p[-1] - p[max(0, len(p) - 3)]
        return float(wrap(np.arctan2(d1[1], d1[0]) - np.arctan2(d0[1], d0[0])))
    t = [turn(p) for p in leaves]
    order = [int(np.argmin(np.abs(t))), int(np.argmax(t)), int(np.argmin(t))]
    out, used = [], set()
    for k in order:
        if k not in used:
            used.add(k)
            out.append(leaves[k])
    return out


def _sample(path: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    at = np.minimum(LANE_AT, arc[-1])
    return np.stack([np.interp(at, arc, path[:, 0]), np.interp(at, arc, path[:, 1])], axis=1)


class Featurizer:
    """Builds the feature vector for any agent of one scenario."""

    def __init__(self, s: Scenario, drop: frozenset = frozenset()):
        self.s = s
        self.drop = drop
        self.idx = {"car": LaneIndex(s.lanes), "bike": LaneIndex(s.lanes, ("VEHICLE", "BUS", "BIKE"))}
        self.others = [t for t in s.tracks.values() if t.object_type in TYPES or t.track_id == "AV"]
        self.pos49 = np.array([t.xy[I] for t in self.others])

    def __call__(self, tr: Track):
        xy = tr.xy
        if np.isnan(xy[I]).any() or np.isnan(xy[I - 1]).any():
            return None
        origin, R, h = _frame(xy, I)
        to = lambda p: (np.asarray(p) - origin) @ R.T  # noqa: E731
        hist, ok = _fill(xy[I - HIST + 1:I + 1])
        if ok.sum() < 2:
            return None
        h_agent = to(hist)
        if "long_history" in self.drop:  # ablation: keep only the last 2 s
            h_agent[:-20] = h_agent[-20]
            ok = ok.copy()
            ok[:-20] = False
        v, acc, yaw = _kinematics(xy)
        # lanes
        lane_feat = np.zeros((N_BRANCH, len(LANE_AT), 2))
        lane_mask = np.zeros(N_BRANCH)
        if "lanes" not in self.drop:
            idx = self.idx["bike" if tr.object_type == "cyclist" else "car"]
            lane, _ = idx.assign(xy[I][None], np.array([h]), max_dist=2.5)
            if lane[0] >= 0:
                for b, path in enumerate(_branches(self.s, int(lane[0]), xy[I])[:N_BRANCH]):
                    lane_feat[b] = to(_sample(path))
                    lane_mask[b] = 1
        # neighbours
        neigh = np.zeros((N_NEIGH, NEIGH_HIST * 2 + 2 + len(TYPES) + 1))
        if "neighbours" not in self.drop:
            d = np.linalg.norm(self.pos49 - xy[I], axis=1)
            d[np.isnan(d)] = np.inf
            for k, j in enumerate([j for j in np.argsort(d) if self.others[j].track_id != tr.track_id and d[j] < 50][:N_NEIGH]):
                o = self.others[j]
                oh, _ = _fill(o.xy[I - NEIGH_HIST + 1:I + 1])
                ov = (oh[-1] - oh[-3]) * HZ / 2
                t = np.zeros(len(TYPES))
                ot = "vehicle" if o.track_id == "AV" else o.object_type
                t[TYPES.index(ot)] = 1
                neigh[k] = np.concatenate([to(oh).ravel(), ov @ R.T, t, [1.0]])
        typ = np.zeros(len(TYPES))
        if "type" not in self.drop and tr.object_type in TYPES:
            typ[TYPES.index(tr.object_type)] = 1
        x = np.concatenate([h_agent.ravel(), ok.astype(float), [v, acc, yaw], lane_feat.ravel(), lane_mask,
                            neigh.ravel(), typ])
        return x.astype(np.float32), (origin, R, v)


def _cv_knots(v: float) -> np.ndarray:
    return np.stack([KNOTS / HZ * v, np.zeros(len(KNOTS))], axis=1)


def _examples(args):
    scenario_dir, drop = args
    s = load_scenario(scenario_dir)
    feat = Featurizer(s, frozenset(drop))
    X, Y = [], []
    for tr in s.tracks.values():
        if tr.object_type not in TYPES and tr.track_id != "AV":
            continue
        fut = tr.xy[OBSERVED_STEPS:]
        if np.isnan(fut).any() or np.isnan(tr.xy[I]).any():
            continue
        if np.nanmax(np.linalg.norm(tr.xy - tr.xy[I], axis=1)) < MIN_MOVE_M:
            continue
        f = feat(tr)
        if f is None:
            continue
        x, (origin, R, v) = f
        y = (tr.xy[I + KNOTS] - origin) @ R.T - _cv_knots(v)
        X.append(x)
        Y.append(y.ravel().astype(np.float32))
    return X, Y, [s.scenario_id] * len(X)


def build(roots: list[str], out: str, drop: tuple = ()):
    dirs = [str(d) for r in roots for d in scenario_dirs(r)]
    X, Y, S = [], [], []
    with ProcessPoolExecutor(os.cpu_count() or 2) as ex:
        for n, (x, y, s) in enumerate(ex.map(_examples, [(d, drop) for d in dirs], chunksize=8), 1):
            X += x
            Y += y
            S += s
            if n % 1000 == 0:
                print(f"  {n}/{len(dirs)} scenarios, {len(X)} agents", file=sys.stderr)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.array(X), Y=np.array(Y), scenario=np.array(S), drop=np.array(list(drop)),
                        n_scenarios=len(dirs))
    print(f"{len(X)} agents from {len(dirs)} scenarios -> {out}")


# ---------------------------------------------------------------- model

def _net(n_in: int, hidden: int = 512, single: bool = False):
    import torch.nn as nn
    n_out = K * len(KNOTS) * 2 + K + (len(KNOTS) * 2 if single else 0)
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))


def _split(out, k=K):
    """(6 paths, 6 logits, single best-guess path or None)."""
    n = len(KNOTS) * 2
    paths = out[:, :k * n].reshape(-1, k, len(KNOTS), 2)
    logits = out[:, k * n:k * n + k]
    rest = out[:, k * n + k:]
    return paths, logits, (rest.reshape(-1, len(KNOTS), 2) if rest.shape[1] else None)


def columns() -> dict[str, slice]:
    """Where each input group sits in the feature vector."""
    sizes = [("history", HIST * 2), ("history_mask", HIST), ("kinematics", 3), ("lanes", N_BRANCH * len(LANE_AT) * 2),
             ("lane_mask", N_BRANCH), ("neighbours", N_NEIGH * (NEIGH_HIST * 2 + 2 + len(TYPES) + 1)), ("type", len(TYPES))]
    out, at = {}, 0
    for name, n in sizes:
        out[name] = slice(at, at + n)
        at += n
    return out


def _drop_columns(X: np.ndarray, drop: tuple) -> np.ndarray:
    """Ablation: blank an input group (constant after scaling, so the net can't use it)."""
    X = X.copy()
    c = columns()
    for g in drop:
        if g == "lanes":
            X[:, c["lanes"]] = 0
            X[:, c["lane_mask"]] = 0
        elif g == "long_history":  # keep the last 2 s
            h = X[:, c["history"]].reshape(len(X), HIST, 2)
            h[:, :-20] = h[:, -20:-19]
            X[:, c["history"]] = h.reshape(len(X), -1)
            m = X[:, c["history_mask"]]
            m[:, :-20] = 0
            X[:, c["history_mask"]] = m
        else:
            X[:, c[g]] = 0
    return X


def train(dataset: str, out: str, seed: int = 0, epochs: int = 60, patience: int = 6, exclude: str | None = None,
          drop_cols: tuple = (), cls_weight: float = 0.1, single: bool = False):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(os.cpu_count() or 2)
    d = np.load(dataset)
    X, Y, S = d["X"], d["Y"], d["scenario"]
    if drop_cols:
        X = _drop_columns(X, drop_cols)
    if exclude:
        held = set(Path(exclude).read_text().split())
        keep = ~np.isin(S, list(held))
        X, Y, S = X[keep], Y[keep], S[keep]
    rng = np.random.default_rng(seed)
    scen = np.unique(S)
    val_s = set(rng.choice(scen, max(1, len(scen) // 10), replace=False))
    va = np.isin(S, list(val_s))
    mx, sx = X[~va].mean(0), X[~va].std(0) + 1e-6
    sy = float(Y[~va].std()) + 1e-6
    Xt = torch.tensor((X - mx) / sx, dtype=torch.float32)
    Yt = torch.tensor(Y / sy, dtype=torch.float32).reshape(len(Y), len(KNOTS), 2)
    net = _net(X.shape[1], single=single)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    tr_idx, va_idx = np.flatnonzero(~va), np.flatnonzero(va)

    def loss_fn(xb, yb):
        paths, logits, one = _split(net(xb))
        err = (paths - yb[:, None]).norm(dim=-1).mean(-1)          # (B, K) average distance per path
        best = err.argmin(1)
        reg = torch.nn.functional.smooth_l1_loss(paths[torch.arange(len(xb)), best], yb)
        cls = torch.nn.functional.cross_entropy(logits, best)
        loss = reg + cls_weight * cls
        if one is not None:  # the single best guess: plain regression to what happened
            loss = loss + torch.nn.functional.smooth_l1_loss(one, yb)
        return loss, err.min(1).values.mean()

    best_val, best_state, bad = np.inf, None, 0
    ep = 0
    for ep in range(epochs):  # noqa: B007 (ep is reported after the loop)
        net.train()
        perm = rng.permutation(tr_idx)
        for k in range(0, len(perm), 512):
            b = perm[k:k + 512]
            loss, _ = loss_fn(Xt[b], Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            _, v = loss_fn(Xt[va_idx], Yt[va_idx])
        v = float(v) * sy
        sched.step(v)
        if v < best_val - 1e-3:
            best_val, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    assert best_state is not None, "no epoch ran"
    net.load_state_dict(best_state)
    meta = {"n_in": int(X.shape[1]), "sy": sy, "single": single, "cls_weight": cls_weight, "epochs": ep + 1, "val_min_ade_knots": best_val,
            "n_agents": int((~va).sum()), "seed": seed, "drop": [str(x) for x in d["drop"]] + list(drop_cols),
            "trained_on": str(dataset)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    out = str(out) if str(out).endswith(".npz") else str(out) + ".npz"
    np.savez(out, **{f"p:{k}": t.numpy() for k, t in best_state.items()}, mx=mx, sx=sx,
             meta=np.array(json.dumps(meta)))  # plain arrays: opening a model never runs code
    print(f"trained on {meta['n_agents']} agents, {meta['epochs']} epochs, held-back best-of-6 average "
          f"error at the knots {best_val:.2f} m -> {out}")


_cache: dict = {}


def load(path: str):
    if path not in _cache:
        import torch
        torch.set_num_threads(1)
        d = np.load(path, allow_pickle=False)
        m = json.loads(str(d["meta"])) | {"mx": d["mx"], "sx": d["sx"]}
        net = _net(m["n_in"], single=bool(m.get("single", False)))
        net.load_state_dict({k[2:]: torch.tensor(d[k]) for k in d.files if k.startswith("p:")})
        net.eval()
        m["net"] = net
        _cache[path] = m
    return _cache[path]


def predict_all(s: Scenario, tr: Track, model: dict, feat: Featurizer | None = None):
    """(paths (K, 60, 2) in world coordinates, probabilities (K,), most likely first; and the single
    best-guess path (60, 2) if the model has that head, else None)."""
    import torch
    feat = feat or Featurizer(s, frozenset(model.get("drop", [])))
    f = feat(tr)
    if f is not None and model.get("drop"):
        f = (_drop_columns(f[0][None], tuple(model["drop"]))[0], f[1])
    if f is None:
        from .predict import constant_velocity
        p = constant_velocity(s, tr)
        return np.repeat(p[None], K, 0), np.full(K, 1 / K), p
    x, (origin, R, v) = f
    with torch.no_grad():
        out = model["net"](torch.tensor(((x - model["mx"]) / model["sx"])[None], dtype=torch.float32))
    paths, logits, one = _split(out)
    paths = paths[0].numpy() * model["sy"] + _cv_knots(v)[None]
    prob = torch.softmax(logits[0], 0).numpy()
    t = np.concatenate([[0], KNOTS])
    steps = np.arange(1, HORIZON + 1)

    def dense(p):
        return np.stack([np.interp(steps, t, np.concatenate([[0], p[:, 0]])), np.interp(steps, t, np.concatenate([[0], p[:, 1]]))], 1)
    world = np.stack([dense(p) for p in paths]) @ R + origin
    order = np.argsort(-prob)
    single = None if one is None else dense(one[0].numpy() * model["sy"] + _cv_knots(v)) @ R + origin
    return world[order], prob[order], single


def from_file(path: str):
    """Most likely path only, for the gate (which compares single predictions)."""
    def model(s: Scenario) -> np.ndarray:
        paths, _, single = predict_all(s, s.focal, load(path))
        return paths[0] if single is None else single
    model.__name__ = f"multipath:{path}"
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("roots", nargs="+", help="scenario folders, then the output .npz last")
    b.add_argument("--drop", action="append", default=[], choices=["lanes", "neighbours", "type", "long_history"],
                   help="leave an input out (ablation)")
    t = sub.add_parser("train")
    t.add_argument("dataset")
    t.add_argument("out")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--exclude")
    t.add_argument("--drop", action="append", default=[], choices=["lanes", "neighbours", "type", "long_history"],
                   help="ablation: train with an input group blanked")
    t.add_argument("--cls-weight", type=float, default=0.1)
    t.add_argument("--single", action="store_true", help="add a single best-guess path head (what the gate scores)")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.roots[:-1], a.roots[-1], tuple(a.drop))
    else:
        train(a.dataset, a.out, a.seed, exclude=a.exclude, drop_cols=tuple(a.drop), cls_weight=a.cls_weight, single=a.single)


if __name__ == "__main__":
    main()
