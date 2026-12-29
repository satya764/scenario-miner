"""Load one Argoverse 2 motion-forecasting scenario: every track as arrays, plus the lane map.

A scenario is 11 s of driving sampled at 10 Hz (110 timesteps). Positions are metres in a
city frame. "AV" is the self-driving car itself; the focal track is the one the dataset asks
models to predict. In the validation split the whole 11 s is known, so we can mine all of it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

HZ = 10
NUM_STEPS = 110
OBSERVED_STEPS = 50  # the first 5 s; prediction models see only these
# Measured on this slice (README, "Data quality"): positions bunch up over the first and last
# ~0.5 s of every track. For cars at steady speed, the distance moved in the first and last frame
# is about half what the reported speed implies, so the last frame of a scenario (where 6 s
# forecasting error is scored) sits a median 1.25 m short for moving focal vehicles. Reported
# speed is 0 at the first frame for 25% of moving tracks, and goes to 0 in the last 0.5 s for
# about 5%. Speed and braking are not judged in the last 0.5 s (positions are kept).
TRUSTED_VELOCITY_END = NUM_STEPS - 5

# object_type values in the dataset
MOVING_TYPES = {"vehicle", "pedestrian", "motorcyclist", "cyclist", "bus"}
VEHICLE_TYPES = {"vehicle", "bus", "motorcyclist"}


@dataclass
class Track:
    track_id: str
    object_type: str
    category: int  # 0 fragment, 1 unscored, 2 scored, 3 focal
    xy: np.ndarray  # (NUM_STEPS, 2), NaN where the track has no observation
    heading: np.ndarray  # (NUM_STEPS,) radians
    velocity: np.ndarray  # (NUM_STEPS, 2) m/s

    @cached_property
    def valid(self) -> np.ndarray:
        return ~np.isnan(self.xy[:, 0])

    @cached_property
    def speed(self) -> np.ndarray:
        return np.linalg.norm(self.velocity, axis=1)


@dataclass
class Lane:
    lane_id: int
    centerline: np.ndarray  # (N, 2)
    is_intersection: bool
    lane_type: str  # VEHICLE, BIKE, BUS
    left_neighbor: int | None
    right_neighbor: int | None
    successors: list[int]
    predecessors: list[int]


@dataclass
class Crosswalk:
    crossing_id: int
    polygon: np.ndarray  # (4, 2): the two edges joined into a quadrilateral


@dataclass
class Scenario:
    scenario_id: str
    city: str
    focal_id: str
    tracks: dict[str, Track]
    lanes: dict[int, Lane] = field(default_factory=dict)
    crosswalks: list[Crosswalk] = field(default_factory=list)
    drivable_areas: list[np.ndarray] = field(default_factory=list)

    @property
    def ego(self) -> Track:
        return self.tracks["AV"]

    @property
    def focal(self) -> Track:
        return self.tracks[self.focal_id]


def _points(pts: list[dict]) -> np.ndarray:
    return np.array([[p["x"], p["y"]] for p in pts], dtype=float)


def load_map(path: Path) -> tuple[dict[int, Lane], list[Crosswalk], list[np.ndarray]]:
    raw = json.loads(path.read_text())
    lanes = {}
    for ls in raw["lane_segments"].values():
        lanes[int(ls["id"])] = Lane(
            lane_id=int(ls["id"]), centerline=_points(ls["centerline"]),
            is_intersection=bool(ls["is_intersection"]), lane_type=ls["lane_type"],
            left_neighbor=ls.get("left_neighbor_id"), right_neighbor=ls.get("right_neighbor_id"),
            successors=list(ls.get("successors") or []), predecessors=list(ls.get("predecessors") or []))
    crosswalks = []
    for pc in raw["pedestrian_crossings"].values():
        e1, e2 = _points(pc["edge1"]), _points(pc["edge2"])
        crosswalks.append(Crosswalk(int(pc["id"]), np.vstack([e1[0], e1[1], e2[1], e2[0]])))
    areas = [_points(a["area_boundary"]) for a in raw["drivable_areas"].values()]
    return lanes, crosswalks, areas


def load_scenario(scenario_dir: str | Path) -> Scenario:
    d = Path(scenario_dir)
    sid = d.name
    df = pd.read_parquet(d / f"scenario_{sid}.parquet")
    tracks = {}
    for tid, g in df.groupby("track_id", sort=False):
        xy = np.full((NUM_STEPS, 2), np.nan)
        heading = np.full(NUM_STEPS, np.nan)
        vel = np.full((NUM_STEPS, 2), np.nan)
        t = g["timestep"].to_numpy()
        xy[t] = g[["position_x", "position_y"]].to_numpy()
        heading[t] = g["heading"].to_numpy()
        vel[t] = g[["velocity_x", "velocity_y"]].to_numpy()
        # Reported velocity at a track's first and last frame is often exactly 0 while the
        # positions show it moving (25% / 9% of moving tracks), which reads as hard braking or
        # acceleration that never happened. Keep the positions, drop velocity there.
        vel[t.min()] = np.nan
        vel[t.max()] = np.nan
        vel[TRUSTED_VELOCITY_END:] = np.nan
        tracks[str(tid)] = Track(str(tid), str(g["object_type"].iloc[0]), int(g["object_category"].iloc[0]),
                                 xy, heading, vel)
    lanes, crosswalks, areas = load_map(d / f"log_map_archive_{sid}.json")
    return Scenario(sid, str(df["city"].iloc[0]), str(df["focal_track_id"].iloc[0]), tracks, lanes, crosswalks, areas)


def scenario_dirs(root: str | Path) -> list[Path]:
    return sorted(p for p in Path(root).iterdir() if p.is_dir())
