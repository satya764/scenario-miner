"""Hand-built scenarios for unit tests: each track is a function of time, so a test reads like
the situation it describes."""

from __future__ import annotations

import numpy as np

from scenario_miner.data import HZ, NUM_STEPS, Crosswalk, Lane, Scenario, Track

T = np.arange(NUM_STEPS) / HZ


def track(tid: str, xy: np.ndarray, kind: str = "vehicle", category: int = 1) -> Track:
    xy = np.asarray(xy, dtype=float)
    vel = np.gradient(xy, 1 / HZ, axis=0)
    heading = np.arctan2(vel[:, 1], vel[:, 0])
    # A stopped track keeps the last heading it had while moving (or 0).
    still = np.linalg.norm(vel, axis=1) < 1e-6
    for i in range(1, NUM_STEPS):
        if still[i]:
            heading[i] = heading[i - 1]
    if still[0]:
        heading[0] = 0.0
    return Track(tid, kind, category, xy, heading, vel)


def straight(speed: float = 10.0, y: float = 0.0, x0: float = 0.0) -> np.ndarray:
    return np.stack([x0 + speed * T, np.full(NUM_STEPS, y)], axis=1)


def braking_profile(v0: float = 15.0, decel: float = 4.0, start_s: float = 3.0) -> np.ndarray:
    v = np.where(T < start_s, v0, np.maximum(v0 - decel * (T - start_s), 0.0))
    x = np.concatenate([[0.0], np.cumsum(v[:-1] / HZ)])
    return np.stack([x, np.zeros(NUM_STEPS)], axis=1)


def arc(direction: str, speed: float = 6.0, radius: float = 12.0, start_s: float = 3.0, end_s: float = 6.0) -> np.ndarray:
    """Drive straight east, turn 90 degrees left or right between start_s and end_s, then straight."""
    sign = 1 if direction == "left" else -1
    xy = np.zeros((NUM_STEPS, 2))
    h = 0.0
    pos = np.zeros(2)
    omega = sign * (np.pi / 2) / (end_s - start_s)
    for i in range(NUM_STEPS):
        xy[i] = pos
        if start_s <= T[i] < end_s:
            h += omega / HZ
        pos = pos + speed / HZ * np.array([np.cos(h), np.sin(h)])
    return xy


def scenario(*tracks: Track, focal: str | None = None, lanes=None, crosswalks=None, areas=None) -> Scenario:
    d = {t.track_id: t for t in tracks}
    return Scenario("synthetic", "test", focal or next(iter(d)), d, lanes or {}, crosswalks or [], areas or [])


def two_lanes() -> dict[int, Lane]:
    """Two eastbound lanes 3.5 m apart: lane 1 at y=0, lane 2 (its left neighbour) at y=3.5."""
    xs = np.linspace(-50, 200, 60)
    l1 = Lane(1, np.stack([xs, np.zeros_like(xs)], 1), False, "VEHICLE", 2, None, [], [])
    l2 = Lane(2, np.stack([xs, np.full_like(xs, 3.5)], 1), False, "VEHICLE", None, 1, [], [])
    return {1: l1, 2: l2}


def box(x0, y0, x1, y1) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def crosswalk(x0, y0, x1, y1) -> Crosswalk:
    return Crosswalk(1, box(x0, y0, x1, y1))


def two_lanes_and_right() -> dict[int, Lane]:
    """Lanes at y=3.5 (2), y=0 (1) and y=-3.5 (3), all eastbound, neighbours in order."""
    xs = np.linspace(-50, 300, 80)
    mk = lambda i, y, left, right: Lane(i, np.stack([xs, np.full_like(xs, y)], 1), False, "VEHICLE", left, right, [], [])
    return {2: mk(2, 3.5, None, 1), 1: mk(1, 0.0, 2, 3), 3: mk(3, -3.5, 1, None)}
