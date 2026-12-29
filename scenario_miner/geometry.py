"""Small geometry helpers. Every function takes arrays over timesteps and keeps NaN where a
track has no observation, so callers never have to special-case gaps."""

from __future__ import annotations

import numpy as np

from .data import HZ, Lane


def wrap(angle: np.ndarray) -> np.ndarray:
    """Angle to (-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def heading_change(heading: np.ndarray, window_s: float) -> np.ndarray:
    """Signed heading change from t - window/2 to t + window/2 (positive = counter-clockwise =
    turning left). NaN where either end is missing."""
    half = int(round(window_s * HZ / 2))
    n = len(heading)
    out = np.full(n, np.nan)
    if n > 2 * half:
        out[half:n - half] = wrap(heading[2 * half:] - heading[:n - 2 * half])
    return out


def path_heading(xy: np.ndarray, speed: np.ndarray, min_speed: float = 1.0, half_window: int = 5) -> np.ndarray:
    """Direction of motion from the positions (displacement over +-0.5 s), unwrapped, NaN while
    slower than min_speed. Steadier than the reported heading, which can jump while the
    positions show the vehicle driving straight."""
    n = len(xy)
    out = np.full(n, np.nan)
    for t in range(n):
        a, b = max(0, t - half_window), min(n - 1, t + half_window)
        d = xy[b] - xy[a]
        if not np.isnan(d).any() and np.hypot(*d) > 0.2 and not (np.nan_to_num(speed[t]) <= min_speed):
            out[t] = np.arctan2(d[1], d[0])
    ok = ~np.isnan(out)
    if ok.any():
        out[ok] = np.unwrap(out[ok])
    return out


def net_turn(heading_unwrapped: np.ndarray, half_window: int) -> np.ndarray:
    """Net heading change across t +- half_window, using the nearest defined values inside the
    window (so a turn cut off by the clip's edge still counts what it shows). NaN if undefined."""
    n = len(heading_unwrapped)
    out = np.full(n, np.nan)
    ok = np.flatnonzero(~np.isnan(heading_unwrapped))
    if len(ok) < 2:
        return out
    for t in range(n):
        inside = ok[(ok >= t - half_window) & (ok <= t + half_window)]
        if len(inside) >= 2:
            out[t] = heading_unwrapped[inside[-1]] - heading_unwrapped[inside[0]]
    return out


def acceleration(speed: np.ndarray, window_s: float = 1.0) -> np.ndarray:
    """Longitudinal acceleration (m/s^2) as the change in speed over a centred window."""
    half = int(round(window_s * HZ / 2))
    n = len(speed)
    out = np.full(n, np.nan)
    if n > 2 * half:
        out[half:n - half] = (speed[2 * half:] - speed[:n - 2 * half]) / (2 * half / HZ)
    return out


def to_frame(origin_xy: np.ndarray, origin_heading: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions `xy` in the moving frame of an origin track: (ahead, left) in metres, per timestep."""
    d = xy - origin_xy
    c, s = np.cos(origin_heading), np.sin(origin_heading)
    return d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c


def points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Ray-casting test, vectorised over points. NaN points are outside."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    px, py = polygon[:, 0], polygon[:, 1]
    j = len(polygon) - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        for i in range(len(polygon)):
            crosses = ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / (py[j] - py[i]) + px[i])
            inside ^= crosses
            j = i
    return inside & ~np.isnan(x)


def distance_to_boundary(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Distance from each point to the nearest edge of a polygon (NaN points give inf)."""
    a = polygon
    b = np.roll(polygon, -1, axis=0)
    p = np.nan_to_num(points, nan=1e12)
    ab = b - a
    t = np.clip(((p[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(1), 1e-12)[None], 0, 1)
    d = np.linalg.norm(p[:, None] - (a[None] + t[..., None] * ab[None]), axis=-1).min(1)
    return np.where(np.isnan(points[:, 0]), np.inf, d)


class LaneIndex:
    """Nearest-lane lookup for a whole map: every centreline segment in one array."""

    def __init__(self, lanes: dict[int, Lane], lane_types: tuple[str, ...] = ("VEHICLE", "BUS")):
        starts, ends, ids = [], [], []
        for lane in lanes.values():
            if lane.lane_type not in lane_types or len(lane.centerline) < 2:
                continue
            starts.append(lane.centerline[:-1])
            ends.append(lane.centerline[1:])
            ids.extend([lane.lane_id] * (len(lane.centerline) - 1))
        self.lanes = lanes
        if starts:
            self.a = np.vstack(starts)
            self.b = np.vstack(ends)
        else:
            self.a = self.b = np.zeros((0, 2))
        self.ids = np.array(ids)
        seg = self.b - self.a
        self.seg_heading = np.arctan2(seg[:, 1], seg[:, 0])
        self.seg_len2 = np.maximum((seg ** 2).sum(1), 1e-9)

    def assign(self, xy: np.ndarray, heading: np.ndarray, max_dist: float = 2.5,
               max_angle: float = np.pi / 4) -> tuple[np.ndarray, np.ndarray]:
        """Lane id (or -1) and distance to its centreline, per timestep. A lane only counts if
        the track points the same way (within max_angle) and is within max_dist of it."""
        n = len(xy)
        lane = np.full(n, -1, dtype=np.int64)
        dist = np.full(n, np.nan)
        if len(self.ids) == 0:
            return lane, dist
        ok = ~np.isnan(xy[:, 0])
        p = xy[ok]
        ap = p[:, None, :] - self.a[None]
        t = np.clip((ap * (self.b - self.a)[None]).sum(-1) / self.seg_len2[None], 0, 1)
        proj = self.a[None] + t[..., None] * (self.b - self.a)[None]
        d = np.linalg.norm(p[:, None, :] - proj, axis=-1)
        h = heading[ok]
        aligned = np.abs(wrap(h[:, None] - self.seg_heading[None])) <= max_angle
        d = np.where(aligned, d, np.inf)
        best = d.argmin(1)
        bd = d[np.arange(len(p)), best]
        hit = bd <= max_dist
        lane_ok = np.where(hit, self.ids[best], -1)
        lane[ok] = lane_ok
        dist[ok] = np.where(hit, bd, np.nan)
        return lane, dist
