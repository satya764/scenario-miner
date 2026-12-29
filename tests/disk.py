"""Write synthetic scenarios to disk in the real Argoverse 2 layout, for end-to-end tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scenario_miner.data import NUM_STEPS


def write(root: Path, sid: str, tracks: list[tuple[str, str, np.ndarray]], focal: str, lanes=None) -> Path:
    """tracks: (track_id, object_type, xy (110, 2) with NaN where unobserved)."""
    d = Path(root) / sid
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for tid, typ, xy in tracks:
        v = np.gradient(xy, axis=0) * 10
        h = np.arctan2(v[:, 1], v[:, 0])
        for t in range(NUM_STEPS):
            if np.isnan(xy[t]).any():
                continue
            rows.append(dict(observed=t < 50, track_id=tid, object_type=typ, object_category=3 if tid == focal else 1,
                             timestep=t, position_x=xy[t, 0], position_y=xy[t, 1], heading=h[t],
                             velocity_x=v[t, 0], velocity_y=v[t, 1], scenario_id=sid, start_timestamp=0.0,
                             end_timestamp=11.0, num_timestamps=NUM_STEPS, focal_track_id=focal, city="test"))
    pd.DataFrame(rows).to_parquet(d / f"scenario_{sid}.parquet")
    lanes = lanes or {1: np.stack([np.linspace(-100, 300, 80), np.zeros(80)], 1)}
    pts = lambda a: [{"x": float(x), "y": float(y), "z": 0.0} for x, y in a]
    m = {"lane_segments": {str(k): {"id": k, "centerline": pts(c), "is_intersection": False, "lane_type": "VEHICLE",
                                     "successors": [], "predecessors": []} for k, c in lanes.items()},
         "pedestrian_crossings": {},
         "drivable_areas": {"1": {"area_boundary": pts([[-100, -8], [300, -8], [300, 8], [-100, 8]])}}}
    (d / f"log_map_archive_{sid}.json").write_text(json.dumps(m))
    return d


def drive(v0=10.0, decel=0.0, y=0.0, x0=0.0, start_brake=6.0):
    t = np.arange(NUM_STEPS) / 10
    v = np.where(t < start_brake, v0, np.maximum(0.0, v0 - decel * (t - start_brake)))
    x = x0 + np.concatenate([[0], np.cumsum(v[:-1] / 10)])
    return np.stack([x, np.full(NUM_STEPS, y)], 1)


def folder(root: Path, n: int = 24) -> Path:
    """n scenarios: an AV, a focal car (some brake hard after 5 s), and a couple of others."""
    rng = np.random.default_rng(0)
    for i in range(n):
        brake = 4.0 if i % 3 == 0 else 0.0
        write(root, f"s{i:03d}", [("AV", "vehicle", drive(8, 0, 3.5)),
                                  ("f", "vehicle", drive(10 + rng.normal(), brake, 0.0, 15.0)),
                                  ("o1", "vehicle", drive(9, 0, 0.0, -20.0)),
                                  ("p", "pedestrian", np.tile([[40.0, 12.0]], (NUM_STEPS, 1)))], "f")
    return root
