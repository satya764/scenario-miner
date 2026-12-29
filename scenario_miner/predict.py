"""Motion prediction baselines for the focal track: see the first 5 s, predict the next 6 s.

These are the models the release gate compares. They are deliberately simple and transparent,
so a regression in one kind of scenario has an explanation you can point at.
"""

from __future__ import annotations

import numpy as np

from .data import HZ, NUM_STEPS, OBSERVED_STEPS, Scenario
from .geometry import LaneIndex, wrap

HORIZON = NUM_STEPS - OBSERVED_STEPS  # 60 steps = 6 s


def _last_state(s: Scenario, tr=None):
    tr = tr or s.focal
    i = OBSERVED_STEPS - 1
    xy, h = tr.xy[i], tr.heading[i]
    v = tr.velocity[i] if not np.isnan(tr.velocity[i]).any() else (tr.xy[i] - tr.xy[i - 1]) * HZ
    if np.isnan(v).any():  # a single observed point: assume it stays put
        v = np.zeros(2)
    return tr, i, xy, h, v


def constant_velocity(s: Scenario, tr=None) -> np.ndarray:
    """Straight on at the last observed velocity. `tr` defaults to the focal track."""
    _, _, xy, _, v = _last_state(s, tr)
    steps = np.arange(1, HORIZON + 1)[:, None] / HZ
    return xy + steps * v


def constant_turn(s: Scenario, window_s: float = 1.0) -> np.ndarray:
    """Keep the current speed and the yaw rate of the last `window_s` seconds."""
    tr, i, xy, h, v = _last_state(s)
    k = int(window_s * HZ)
    yaw_rate = wrap(tr.heading[i] - tr.heading[i - k]) / window_s if not np.isnan(tr.heading[i - k]) else 0.0
    speed = float(np.hypot(*v))
    out = np.zeros((HORIZON, 2))
    pos, heading = xy.copy(), h
    for t in range(HORIZON):
        heading += yaw_rate / HZ
        pos = pos + speed / HZ * np.array([np.cos(heading), np.sin(heading)])
        out[t] = pos
    return out


def lane_following(s: Scenario) -> np.ndarray:
    """Snap to the lane the focal vehicle is in and drive along it (taking the straightest
    successor at each split) at the current speed. Falls back to constant velocity off-lane."""
    _, i, xy, h, v = _last_state(s)
    idx = LaneIndex(s.lanes)
    lane, _ = idx.assign(xy[None], np.array([h]), max_dist=2.0)
    if lane[0] < 0:
        return constant_velocity(s)
    path = _lane_path(s, int(lane[0]), xy)
    speed = float(np.hypot(*v))
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arclen = np.concatenate([[0.0], np.cumsum(seg)])
    want = speed * np.arange(1, HORIZON + 1) / HZ
    if arclen[-1] < want[-1]:  # lane runs out: extend straight along its last direction
        d = path[-1] - path[-2]
        d = d / max(np.linalg.norm(d), 1e-9)
        extra = want[-1] - arclen[-1] + 1.0
        path = np.vstack([path, path[-1] + d * extra])
        arclen = np.append(arclen, arclen[-1] + extra)
    return np.stack([np.interp(want, arclen, path[:, 0]), np.interp(want, arclen, path[:, 1])], axis=1)


def _lane_path(s: Scenario, lane_id: int, start: np.ndarray, length_m: float = 250.0) -> np.ndarray:
    lanes = s.lanes
    cl = lanes[lane_id].centerline
    j = int(np.argmin(np.linalg.norm(cl - start, axis=1)))
    pts = [start, *cl[j + 1:]]
    total, cur, seen = 0.0, lane_id, {lane_id}
    while total < length_m:
        succ = [x for x in lanes[cur].successors if x in lanes and x not in seen]
        if not succ:
            break
        # straightest continuation: smallest heading change from the end of this lane
        end_dir = lanes[cur].centerline[-1] - lanes[cur].centerline[-2]

        def turn(x, end_dir=end_dir):
            c = lanes[x].centerline
            d = c[min(1, len(c) - 1)] - c[0]
            return abs(wrap(np.arctan2(d[1], d[0]) - np.arctan2(end_dir[1], end_dir[0])))
        cur = min(succ, key=turn)
        seen.add(cur)
        pts.extend(lanes[cur].centerline[1:])
        total = float(np.sum(np.linalg.norm(np.diff(np.array(pts), axis=0), axis=1)))
    return np.array(pts)


MODELS = {"constant_velocity": constant_velocity, "constant_turn": constant_turn, "lane_following": lane_following}


def errors(s: Scenario, pred: np.ndarray) -> dict[str, float] | None:
    """ADE and FDE (metres) against the focal track's real future; None if the future is missing."""
    gt = s.focal.xy[OBSERVED_STEPS:]
    if np.isnan(gt).any() or np.isnan(s.focal.xy[OBSERVED_STEPS - 1]).any():
        return None
    d = np.linalg.norm(pred - gt, axis=1)
    return {"ade": float(d.mean()), "fde": float(d[-1]), "miss": float(d[-1] > 2.0),
            "miss5": float(d[-1] > 5.0), "miss10": float(d[-1] > 10.0)}


from .learned import learned_mlp  # noqa: E402  (needs a trained model file; see learned.py)

MODELS["learned_mlp"] = learned_mlp


def get_model(name: str):
    """A model by name: one of MODELS, or "learned:<path to .pkl>" for a specific trained file."""
    if name in MODELS:
        return MODELS[name]
    if name.startswith("learned:"):
        from .learned import from_file
        return from_file(name[len("learned:"):])
    if name.startswith("multipath:"):
        from .multipath import from_file as mp
        return mp(name[len("multipath:"):])
    raise KeyError(f"unknown model {name!r}: use one of {sorted(MODELS)}, learned:<path> or multipath:<path>")
