"""A learned prediction model: a small neural net trained on Argoverse 2 *train* scenarios.

Everything is done in the agent's own frame (origin at its last observed position, x along its
direction of travel), so the net never sees map coordinates. Inputs, per agent:

  - the last 2 s of positions (20 points) and its speed, acceleration and yaw rate
  - the lane it is in, as 8 points along the centreline ahead (straightest successor at splits),
    or zeros and a flag when it is not on a lane
  - its object type

Output: its position every 0.5 s for the next 6 s, as an offset from where constant velocity
would put it. Predicting the residual means an untrained or confused net degrades toward the
constant-velocity baseline instead of producing nonsense.

Training uses every fully observed moving agent in each train scenario, not just the focal one,
which gives ~15x more examples than scenarios. Evaluation (predict.py, gate.py) is on the
focal track of val scenarios only, so train and test never share a scenario.

    python -m scenario_miner.learned train data/train models/mlp.pkl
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

HIST = 20  # steps of history fed to the net (2 s)
HORIZON = NUM_STEPS - OBSERVED_STEPS
KNOTS = np.arange(5, HORIZON + 1, 5)  # predict every 0.5 s: steps 5, 10, ..., 60 after now
LANE_AT = np.array([2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0])  # metres along the lane
TYPES = ["vehicle", "bus", "motorcyclist", "cyclist", "pedestrian"]
MIN_MOVE_M = 1.0  # skip training agents that move less than this in the whole 11 s
DEFAULT_MODEL = Path(os.environ.get("SM_MODEL", "models/mlp.npz"))


def _frame(tr: Track, i: int):
    """Origin and rotation of the agent frame at step i (x along direction of travel)."""
    xy = tr.xy[i]
    v = tr.velocity[i]
    if np.isnan(v).any():
        v = (tr.xy[i] - tr.xy[i - 1]) * HZ
    h = np.arctan2(v[1], v[0]) if np.hypot(*v) > 0.5 or np.isnan(tr.heading[i]) else tr.heading[i]
    c, s = np.cos(h), np.sin(h)
    R = np.array([[c, s], [-s, c]])  # world -> agent
    return xy, R, v


def _to_agent(pts, xy, R):
    return (np.asarray(pts) - xy) @ R.T


def _lane_points(s: Scenario, idx: LaneIndex, tr: Track, i: int):
    from .predict import _lane_path  # local import: predict imports this module for MODELS

    lane, _ = idx.assign(tr.xy[i][None], np.array([tr.heading[i]]), max_dist=2.0)
    if lane[0] < 0:
        return None, False
    path = _lane_path(s, int(lane[0]), tr.xy[i], length_m=LANE_AT[-1] + 5)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    if arc[-1] < 1.0:
        return None, False
    at = np.minimum(LANE_AT, arc[-1])
    pts = np.stack([np.interp(at, arc, path[:, 0]), np.interp(at, arc, path[:, 1])], axis=1)
    return pts, bool(s.lanes[int(lane[0])].is_intersection)


# How the acceleration input is computed. "mixed" (every model before round 7, mlp_v1 included):
# speed now from the reported velocity, speed 1 s earlier from positions. "reported": both from the
# reported velocity, positions only where it's missing (fix #74). A model records which it was
# trained with; a model that records nothing is "mixed". The default stays "mixed" because that's
# what the shipped model uses: "reported" was gated against it in round 7 (evals/engine/PLAN.md)
# and came out NOT PROVEN SAFE, so it didn't replace it. Pass --accel reported to train with it.
ACCEL = "mixed"


def _speed_at(tr: Track, i: int, fallback) -> float:
    v = tr.velocity[i]
    if np.isnan(v).any():
        ok = not np.isnan(tr.xy[i]).any() and not np.isnan(tr.xy[i - 1]).any()
        v = (tr.xy[i] - tr.xy[i - 1]) * HZ if ok else fallback
    return float(np.hypot(*v))


def features(s: Scenario, tr: Track, idx: LaneIndex, i: int = OBSERVED_STEPS - 1, accel_from: str = ACCEL):
    """Feature vector for agent `tr` at step i, plus the frame used, or None if unusable."""
    hist = tr.xy[i - HIST + 1:i + 1]
    if np.isnan(tr.xy[i]).any() or np.isnan(tr.xy[i - 1]).any():
        return None
    hist = hist.copy()
    ok = ~np.isnan(hist).any(axis=1)
    if ok.sum() < 2:
        return None
    first = np.argmax(ok)
    hist[:first] = hist[first]  # pad a short history with its first position
    for k in range(first + 1, HIST):  # fill gaps with the previous position
        if not ok[k]:
            hist[k] = hist[k - 1]
    xy, R, v = _frame(tr, i)
    h_agent = _to_agent(hist, xy, R)
    speed = float(np.hypot(*v))
    if accel_from == "reported":
        accel = speed - _speed_at(tr, i - 10, v)  # over 1 s
    elif accel_from == "mixed":
        prev_ok = not np.isnan(tr.xy[i - 11]).any() and not np.isnan(tr.xy[i - 10]).any()
        v_prev = (tr.xy[i - 10] - tr.xy[i - 11]) * HZ if prev_ok else v
        accel = (speed - float(np.hypot(*v_prev))) / 1.0
    else:
        raise ValueError(f"unknown accel_from {accel_from!r}")
    hh = tr.heading[i - 10:i + 1]
    yaw = float(wrap(hh[-1] - hh[0])) if not np.isnan(hh[[0, -1]]).any() and speed > 1.0 else 0.0
    lane_pts, in_int = _lane_points(s, idx, tr, i)
    lane = _to_agent(lane_pts, xy, R).ravel() if lane_pts is not None else np.zeros(2 * len(LANE_AT))
    t = np.zeros(len(TYPES))
    if tr.object_type in TYPES:
        t[TYPES.index(tr.object_type)] = 1.0
    x = np.concatenate([h_agent.ravel(), [speed, accel, yaw, float(lane_pts is not None), float(in_int)], lane, t])
    return x.astype(np.float32), (xy, R, v)


def _cv_knots(v_agent_speed: float) -> np.ndarray:
    """Constant-velocity positions at the knots, in the agent frame (straight ahead)."""
    return np.stack([KNOTS / HZ * v_agent_speed, np.zeros(len(KNOTS))], axis=1)


def _examples(job: tuple[str, str]):
    scenario_dir, accel_from = job
    return examples(load_scenario(scenario_dir), accel_from=accel_from)


def examples(s: Scenario, with_ids: bool = False, accel_from: str = ACCEL):
    """Training pairs from every fully observed agent that moves at all."""
    idx = LaneIndex(s.lanes)
    X, Y, ids = [], [], []
    i = OBSERVED_STEPS - 1
    for tr in s.tracks.values():
        fut = tr.xy[OBSERVED_STEPS:]
        if np.isnan(fut).any() or np.isnan(tr.xy[i]).any():
            continue
        if np.nanmax(np.linalg.norm(tr.xy - tr.xy[i], axis=1)) < MIN_MOVE_M:
            continue
        f = features(s, tr, idx, i, accel_from)
        if f is None:
            continue
        x, (xy, R, v) = f
        y = _to_agent(tr.xy[OBSERVED_STEPS - 1 + KNOTS], xy, R) - _cv_knots(float(np.hypot(*v)))
        X.append(x)
        Y.append(y.ravel().astype(np.float32))
        ids.append(tr.track_id)
    return (X, Y, ids) if with_ids else (X, Y)


def build_dataset(root: str, limit: int | None = None, accel_from: str = ACCEL):
    dirs = [str(d) for d in scenario_dirs(root)][:limit]
    X, Y = [], []
    with ProcessPoolExecutor(os.cpu_count() or 2) as ex:
        for n, (x, y) in enumerate(ex.map(_examples, [(d, accel_from) for d in dirs], chunksize=8), 1):
            X += x
            Y += y
            if n % 500 == 0:
                print(f"  {n}/{len(dirs)} scenarios, {len(X)} agents", file=sys.stderr)
    return np.array(X), np.array(Y), len(dirs)


def train(root: str, out: str, limit: int | None = None, seed: int = 0, accel_from: str = ACCEL):
    X, Y, n_scen = build_dataset(root, limit, accel_from)
    model = fit(X, Y, seed)
    import sklearn

    model.update(n_scenarios=n_scen, trained_on=str(root), sklearn_version=sklearn.__version__, accel_from=accel_from)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save(model, out)
    print(f"trained on {len(X)} agents from {n_scen} scenarios, {model['epochs']} epochs, "
          f"held-back R^2 {model['best_val_r2']:.3f} -> {out}")
    return model


def fit(X, Y, seed: int = 0, hidden=(256, 256), max_iter: int = 200, sample_weight=None) -> dict:
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    if len(X) < 100:
        raise SystemExit(f"only {len(X)} training agents: need at least 100")
    sx, sy = StandardScaler().fit(X), StandardScaler().fit(Y)
    net = MLPRegressor(hidden_layer_sizes=hidden, alpha=1e-4, batch_size=min(256, len(X)), learning_rate_init=1e-3,
                       max_iter=max_iter, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                       random_state=seed)
    net.fit(sx.transform(X), sy.transform(Y), sample_weight=sample_weight)
    return {"net": net, "sx": sx, "sy": sy, "n_agents": len(X), "epochs": net.n_iter_,
            "best_val_r2": float(net.best_validation_score_)}


_cache: dict[str, dict] = {}


class _Net:
    """The trained network as plain arrays: ReLU hidden layers, linear output (what scikit-learn's
    MLPRegressor computes), so a model file is data only and never runs code when opened."""

    def __init__(self, Ws, bs):
        self.Ws, self.bs = Ws, bs

    def predict(self, x):
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            x = np.maximum(x @ W + b, 0.0)
        return x @ self.Ws[-1] + self.bs[-1]


class _Scaler:
    def __init__(self, mean, scale):
        self.mean, self.scale = mean, scale

    def transform(self, x):
        return (x - self.mean) / self.scale

    def inverse_transform(self, x):
        return x * self.scale + self.mean


def save(model: dict, path: str | Path) -> None:
    """Write weights and scalers to .npz (no pickle)."""
    net, sx, sy = model["net"], model["sx"], model["sy"]
    Ws = getattr(net, "coefs_", None) or net.Ws
    bs = getattr(net, "intercepts_", None) or net.bs
    meta = {k: v for k, v in model.items() if k not in ("net", "sx", "sy") and isinstance(v, (int, float, str))}
    arrays = {f"W{k}": w for k, w in enumerate(Ws)} | {f"b{k}": b for k, b in enumerate(bs)}
    def arr(obj, *names) -> np.ndarray:
        for n in names:
            if getattr(obj, n, None) is not None:
                return np.asarray(getattr(obj, n))
        raise ValueError(f"scaler has none of {names}")
    np.savez(path, **arrays, sx_mean=arr(sx, "mean_", "mean"), sx_scale=arr(sx, "scale_", "scale"),
             sy_mean=arr(sy, "mean_", "mean"), sy_scale=arr(sy, "scale_", "scale"), meta=np.array(json.dumps(meta)))


def load(path: str | Path = DEFAULT_MODEL) -> dict:
    path = str(path)
    if path not in _cache:
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found: train it with `python -m scenario_miner.learned train ...`")
        if not path.endswith(".npz"):
            raise ValueError(f"{path}: only .npz model files are loaded (pickles can run code); "
                             f"convert one you trust with `python -m scenario_miner.learned convert`")
        d = np.load(path, allow_pickle=False)
        n = sum(1 for k in d.files if k.startswith("W"))
        _cache[path] = {"net": _Net([d[f"W{k}"] for k in range(n)], [d[f"b{k}"] for k in range(n)]),
                        "sx": _Scaler(d["sx_mean"], d["sx_scale"]), "sy": _Scaler(d["sy_mean"], d["sy_scale"]),
                        **json.loads(str(d["meta"]))}
    return _cache[path]


def predict_track(s: Scenario, tr: Track, model: dict, idx: LaneIndex | None = None) -> np.ndarray:
    """(60, 2) predicted world positions for the next 6 s."""
    idx = idx or LaneIndex(s.lanes)
    f = features(s, tr, idx, accel_from=model.get("accel_from", "mixed"))
    if f is None:  # not enough history to build features: fall back for *this* track
        from .predict import constant_velocity
        return constant_velocity(s, tr)
    x, (xy, R, v) = f
    res = model["sy"].inverse_transform(model["net"].predict(model["sx"].transform(x[None])))[0]
    knots = res.reshape(-1, 2) + _cv_knots(float(np.hypot(*v)))
    t = np.concatenate([[0], KNOTS])
    k = np.vstack([[0.0, 0.0], knots])
    steps = np.arange(1, HORIZON + 1)
    agent = np.stack([np.interp(steps, t, k[:, 0]), np.interp(steps, t, k[:, 1])], axis=1)
    return agent @ R + xy  # R is a rotation, so R.T is its inverse: (a @ R) == (R.T @ a.T).T


def learned_mlp(s: Scenario) -> np.ndarray:
    return predict_track(s, s.focal, load())


def from_file(path: str):
    """A prediction function for a specific model file, e.g. to gate one version against another."""
    def model(s: Scenario) -> np.ndarray:
        return predict_track(s, s.focal, load(path))
    model.__name__ = f"learned:{path}"
    return model


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("root")
    t.add_argument("out", nargs="?", default=str(DEFAULT_MODEL))
    t.add_argument("--limit", type=int)
    t.add_argument("--accel", choices=("mixed", "reported"), default=ACCEL,
                   help="acceleration input (fix #74): 'mixed' is the shipped model's, see PLAN.md round 7")
    c = sub.add_parser("convert", help="turn an old pickled model you trust into .npz")
    c.add_argument("src")
    c.add_argument("dst")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.root, a.out, a.limit, accel_from=a.accel)
    elif a.cmd == "convert":
        import pickle
        with open(a.src, "rb") as f:
            save(pickle.load(f), a.dst)
        print(f"{a.src} -> {a.dst}")


if __name__ == "__main__":
    main()
