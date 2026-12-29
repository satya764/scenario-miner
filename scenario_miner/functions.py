"""The scenario library: small, tested building blocks that a query is composed from.

Every block works on a Selection: for each track, a boolean per timestep saying "this track
matches at this moment". Category blocks start a selection; motion and map blocks narrow it;
relation blocks keep a subject only while some related track is in a given position; logic
blocks combine selections. A scenario matches a query when the final selection is non-empty.

Each block is registered with a typed signature. The LLM may only compose registered blocks
with arguments inside their declared ranges (see program.py), so a query can never run code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable

import numpy as np

from .data import HZ, NUM_STEPS, VEHICLE_TYPES, Scenario
from .geometry import LaneIndex, acceleration, distance_to_boundary, net_turn, path_heading, points_in_polygon, to_frame, wrap

Selection = dict[str, np.ndarray]  # track_id -> bool[NUM_STEPS]


@dataclass
class Context:
    scenario: Scenario
    # When a dict, relation blocks record which related track made each subject match, so a
    # viewer can show the other road user too (the car that cut in, not just the AV).
    partners: dict | None = None

    @cached_property
    def lane_index(self) -> LaneIndex:
        return LaneIndex(self.scenario.lanes)

    @cached_property
    def _lanes(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {}

    @cached_property
    def _dirs(self) -> dict[str, np.ndarray]:
        return {}

    def direction(self, track_id: str) -> np.ndarray:
        """Direction of travel (displacement over +/-0.5 s) while moving, else the heading field,
        carried forward over gaps. The raw heading jumps on slow agents, so relations use this."""
        if track_id not in self._dirs:
            tr = self.scenario.tracks[track_id]
            d = wrap(path_heading(tr.xy, tr.speed))
            d = np.where(np.isnan(d), tr.heading, d)
            for k in range(1, len(d)):
                if np.isnan(d[k]):
                    d[k] = d[k - 1]
            for k in range(len(d) - 2, -1, -1):
                if np.isnan(d[k]):
                    d[k] = d[k + 1]
            self._dirs[track_id] = d
        return self._dirs[track_id]

    @cached_property
    def traffic_lane_segments(self) -> tuple[np.ndarray, np.ndarray]:
        """Start and end points of every segment of every car or bus lane centre line."""
        a, b = [], []
        for lane in self.scenario.lanes.values():
            if lane.lane_type in ("VEHICLE", "BUS") and len(lane.centerline) > 1:
                a.append(lane.centerline[:-1])
                b.append(lane.centerline[1:])
        if not a:
            return np.zeros((0, 2)), np.zeros((0, 2))
        return np.concatenate(a), np.concatenate(b)

    def lane_of(self, track_id: str) -> np.ndarray:
        if track_id not in self._lanes:
            tr = self.scenario.tracks[track_id]
            self._lanes[track_id] = self.lane_index.assign(tr.xy, tr.heading)
        return self._lanes[track_id][0]


@dataclass
class Param:
    kind: str  # "selection", "number", "choice"
    doc: str
    default: object = None
    min: float | None = None
    max: float | None = None
    choices: tuple[str, ...] = ()


@dataclass
class Block:
    name: str
    doc: str
    params: dict[str, Param]
    run: Callable = field(repr=False)


REGISTRY: dict[str, Block] = {}


def block(name: str, doc: str, **params: Param):
    def register(f):
        REGISTRY[name] = Block(name, doc, params, f)
        return f
    return register


SEL = lambda doc: Param("selection", doc)  # noqa: E731
CATEGORIES = ("ego", "focal", "vehicle", "pedestrian", "cyclist", "motorcyclist", "bus", "any_road_user",
              "construction", "riderless_bicycle")


def _empty() -> np.ndarray:
    return np.zeros(NUM_STEPS, dtype=bool)


def _filter(sel: Selection, mask_for: Callable[[str], np.ndarray]) -> Selection:
    out = {}
    for tid, m in sel.items():
        keep = m & mask_for(tid)
        if keep.any():
            out[tid] = keep
    return out


# ---------------------------------------------------------------- categories

@block("objects", "All tracks of one kind, at every moment they are observed. 'ego' is the "
       "self-driving car; 'focal' is the track the dataset marks as most interesting; "
       "'any_road_user' is every vehicle, pedestrian and cyclist; 'construction' is cones, barriers "
       "and signs placed on the road; 'riderless_bicycle' is a parked or fallen bike.",
       category=Param("choice", "which kind of road user", choices=CATEGORIES))
def objects(ctx: Context, category: str) -> Selection:
    s = ctx.scenario
    wanted = {
        "vehicle": {"vehicle"}, "pedestrian": {"pedestrian"}, "cyclist": {"cyclist"},
        "motorcyclist": {"motorcyclist"}, "bus": {"bus"},
        "any_road_user": {"vehicle", "pedestrian", "cyclist", "motorcyclist", "bus"},
        "construction": {"construction"}, "riderless_bicycle": {"riderless_bicycle"},
    }
    out = {}
    for tid, tr in s.tracks.items():
        if category == "ego":
            hit = tid == "AV"
        elif category == "focal":
            hit = tid == s.focal_id
        else:
            # The ego car is a vehicle too, but "a vehicle" in a query means another one.
            hit = tr.object_type in wanted[category] and tid != "AV"
        if hit and tr.valid.any():
            out[tid] = tr.valid.copy()
    return out


# ---------------------------------------------------------------- motion

@block("moving", "Keep moments when the track moves faster than min_speed (m/s).",
       of=SEL("tracks to filter"), min_speed=Param("number", "m/s", 0.5, 0.0, 40.0))
def moving(ctx, of: Selection, min_speed: float = 0.5) -> Selection:
    t = ctx.scenario.tracks
    return _filter(of, lambda tid: np.nan_to_num(t[tid].speed) > min_speed)


@block("stationary", "Keep moments when the track is stopped (slower than max_speed m/s).",
       of=SEL("tracks to filter"), max_speed=Param("number", "m/s", 0.5, 0.0, 5.0))
def stationary(ctx, of: Selection, max_speed: float = 0.5) -> Selection:
    t = ctx.scenario.tracks
    return _filter(of, lambda tid: t[tid].valid & (np.nan_to_num(t[tid].speed, nan=np.inf) <= max_speed))


@block("speed_between", "Keep moments when speed is within [low, high] m/s (1 m/s is about 2.2 mph).",
       of=SEL("tracks to filter"), low=Param("number", "m/s", 0.0, 0.0, 60.0),
       high=Param("number", "m/s", 60.0, 0.0, 60.0))
def speed_between(ctx, of: Selection, low: float = 0.0, high: float = 60.0) -> Selection:
    t = ctx.scenario.tracks
    return _filter(of, lambda tid: (t[tid].speed >= low) & (t[tid].speed <= high))


@block("accelerating", "Keep moments when the track speeds up by at least min_accel m/s^2. "
       "Ordinary pulling away is 1; hard acceleration is 2.5 or more.",
       of=SEL("tracks to filter"), min_accel=Param("number", "m/s^2", 1.0, 0.2, 8.0))
def accelerating(ctx, of: Selection, min_accel: float = 1.0) -> Selection:
    t = ctx.scenario.tracks
    return _filter(of, lambda tid: np.nan_to_num(acceleration(t[tid].speed)) >= min_accel)


@block("braking", "Keep moments when the track slows down by at least min_decel m/s^2. "
       "Ordinary slowing is 1-2; hard, sharp or sudden braking is 3; above 5 almost never happens.",
       of=SEL("tracks to filter"), min_decel=Param("number", "m/s^2", 2.0, 0.5, 10.0))
def braking(ctx, of: Selection, min_decel: float = 2.0) -> Selection:
    t = ctx.scenario.tracks
    return _filter(of, lambda tid: np.nan_to_num(acceleration(t[tid].speed)) <= -min_decel)


TURN_MIN_DEG = 45.0  # a junction turn; road bends in the labelled set were 25-42 degrees


@block("turning", "Keep moments when the track is turning left, right or either way: its direction "
       "of travel changes by at least 45 degrees within 6 s (a bend in the road is less), "
       "and it is still turning at that moment.",
       of=SEL("tracks to filter"), direction=Param("choice", "turn direction", "any", choices=("left", "right", "any")))
def turning(ctx, of: Selection, direction: str = "any") -> Selection:
    t = ctx.scenario.tracks

    def mask(tid):
        tr = t[tid]
        ph = path_heading(tr.xy, tr.speed)
        net = net_turn(ph, 3 * HZ)
        rate = net_turn(ph, HZ // 2)  # change over the surrounding second
        big, still_turning = np.deg2rad(TURN_MIN_DEG), np.deg2rad(5)
        with np.errstate(invalid="ignore"):
            left = (net >= big) & (rate >= still_turning)
            right = (net <= -big) & (rate <= -still_turning)
        m = left if direction == "left" else right if direction == "right" else left | right
        return np.nan_to_num(m).astype(bool)
    return _filter(of, mask)


def _turning_any(ctx, tid: str) -> np.ndarray:
    return turning(ctx, {tid: np.ones(NUM_STEPS, dtype=bool)}).get(tid, _empty())


def _lane_change_mask(ctx: Context, tid: str, direction: str = "any") -> np.ndarray:
    """Moments (+-1 s) when a vehicle's assigned lane switches to a neighbouring lane."""
    lanes = ctx.scenario.lanes
    if ctx.scenario.tracks[tid].object_type not in VEHICLE_TYPES:
        return _empty()

    def neighbours(lane_id: int, side: str) -> set[int]:
        lane = lanes.get(lane_id)
        if lane is None:
            return set()
        n = lane.left_neighbor if side == "left" else lane.right_neighbor
        if n is None or int(n) not in lanes:
            return set()
        n = int(n)
        return {n, *lanes[n].successors, *lanes[n].predecessors}

    lane = ctx.lane_of(tid)
    out = _empty()
    sides = ("left", "right") if direction == "any" else (direction,)
    # Lanes switch during turns too (turn lanes are neighbours of through lanes): not a lane change.
    tr = ctx.scenario.tracks[tid]
    with np.errstate(invalid="ignore"):
        turning_now = np.abs(net_turn(path_heading(tr.xy, tr.speed), 2 * HZ)) > np.deg2rad(20)
    last, last_t = -1, -1
    for i, cur in enumerate(lane):
        if cur < 0:
            continue
        if last >= 0 and cur != last and i - last_t <= 3 * HZ:
            if any(cur in neighbours(last, sd) for sd in sides) and not turning_now[max(0, i - HZ):i + HZ].any():
                out[max(0, i - HZ):min(NUM_STEPS, i + HZ)] = True
        last, last_t = cur, i
    return out


@block("changing_lanes", "Keep moments when a vehicle moves into the lane to its left, right or either side.",
       of=SEL("tracks to filter"), direction=Param("choice", "side", "any", choices=("left", "right", "any")))
def changing_lanes(ctx, of: Selection, direction: str = "any") -> Selection:
    return _filter(of, lambda tid: _lane_change_mask(ctx, tid, direction))


# ---------------------------------------------------------------- map

@block("at_intersection", "Keep moments when the track is on a lane inside an intersection.",
       of=SEL("tracks to filter"))
def at_intersection(ctx, of: Selection) -> Selection:
    lanes = ctx.scenario.lanes
    inter = {lid for lid, lane in lanes.items() if lane.is_intersection}

    def mask(tid):
        tr = ctx.scenario.tracks[tid]
        if tr.object_type in VEHICLE_TYPES:
            return np.isin(ctx.lane_of(tid), list(inter))
        # Pedestrians don't follow lanes: use distance to any intersection lane centreline.
        idx = ctx.lane_index
        sel = np.isin(idx.ids, list(inter))
        if not sel.any():
            return _empty()
        a, b = idx.a[sel], idx.b[sel]
        p = np.nan_to_num(tr.xy, nan=1e9)
        ab = b - a
        tt = np.clip(((p[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(1), 1e-9)[None], 0, 1)
        d = np.linalg.norm(p[:, None] - (a[None] + tt[..., None] * ab[None]), axis=-1).min(1)
        return (d < 4.0) & tr.valid
    return _filter(of, mask)


@block("in_crosswalk", "Keep moments when the track is inside a marked pedestrian crosswalk.",
       of=SEL("tracks to filter"))
def in_crosswalk(ctx, of: Selection) -> Selection:
    cws = ctx.scenario.crosswalks

    def mask(tid):
        xy = ctx.scenario.tracks[tid].xy
        m = _empty()
        for cw in cws:
            m |= points_in_polygon(xy, cw.polygon)
        return m
    return _filter(of, mask)


@block("on_road", "Keep moments when the track is on the drivable road surface, at least "
       "`margin` metres in from its edge so people at the curb don't count (a pedestrian "
       "on_road but not in_crosswalk is jaywalking).",
       of=SEL("tracks to filter"), margin=Param("number", "metres in from the road edge", 1.5, 0.0, 10.0))
def on_road(ctx, of: Selection, margin: float = 1.5) -> Selection:
    areas = ctx.scenario.drivable_areas

    def mask(tid):
        xy = ctx.scenario.tracks[tid].xy
        m = _empty()
        for a in areas:
            inside = points_in_polygon(xy, a)
            if margin > 0:
                inside &= distance_to_boundary(xy, a) >= margin
            m |= inside
        return m
    return _filter(of, mask)


@block("in_traffic_lane", "Keep moments when the track is within max_dist metres of the centre "
       "line of a car or bus lane, which leaves out parking lots and plazas that the map also marks "
       "as drivable (a pedestrian in_traffic_lane but not in_crosswalk is jaywalking).",
       of=SEL("tracks to filter"), max_dist=Param("number", "metres from a lane centre line", 1.5, 0.1, 5.0))
def in_traffic_lane(ctx, of: Selection, max_dist: float = 1.5) -> Selection:
    a, b = ctx.traffic_lane_segments

    def mask(tid):
        xy = ctx.scenario.tracks[tid].xy
        if not len(a):
            return _empty()
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-9)
        d = np.full(len(xy), np.inf)
        ok = ~np.isnan(xy).any(1)
        for k in range(0, len(a), 512):  # chunks keep memory small on big maps
            sa, sab, sl = a[k:k + 512], ab[k:k + 512], L2[k:k + 512]
            p = xy[ok][:, None, :] - sa[None]
            u = np.clip((p * sab[None]).sum(-1) / sl[None], 0, 1)
            dist = np.linalg.norm(p - u[..., None] * sab[None], axis=-1).min(1)
            d[ok] = np.minimum(d[ok], dist)
        return d <= max_dist
    return _filter(of, mask)


# ---------------------------------------------------------------- relations

def _relation(ctx, of: Selection, related: Selection, test) -> Selection:
    t = ctx.scenario.tracks

    def mask(tid):
        me = t[tid]
        m = _empty()
        for rid, rmask in related.items():
            if rid == tid:
                continue
            ahead, left = to_frame(me.xy, ctx.direction(tid), t[rid].xy)
            with np.errstate(invalid="ignore"):
                hit = test(me, t[rid], ahead, left) if test.__code__.co_argcount == 4 else \
                    test(me, t[rid], ahead, left, ctx, tid, rid)
            h = np.nan_to_num(hit).astype(bool) & rmask
            m |= h
            if ctx.partners is not None:
                ctx.partners[rid] = ctx.partners.get(rid, _empty()) | (h & of[tid])
        return m
    return _filter(of, mask)


@block("in_front_of", "Keep a subject while one of the related tracks is ahead of it in its "
       "path: between 0 and max_dist metres ahead and within lateral metres of its centre line.",
       of=SEL("the subject: the tracks this returns, e.g. the AV in 'a pedestrian ahead of the AV'"), related=SEL("tracks that must be in front"),
       max_dist=Param("number", "metres", 20.0, 1.0, 100.0), lateral=Param("number", "metres", 2.0, 0.5, 10.0))
def in_front_of(ctx, of, related, max_dist: float = 20.0, lateral: float = 2.0) -> Selection:
    return _relation(ctx, of, related, lambda me, o, a, l: (a > 0) & (a <= max_dist) & (np.abs(l) <= lateral))


@block("behind", "Keep a subject while one of the related tracks is behind it in its lane, "
       "within max_dist metres.",
       of=SEL("the subject: the tracks this returns, e.g. the AV in 'a pedestrian ahead of the AV'"), related=SEL("tracks that must be behind"),
       max_dist=Param("number", "metres", 20.0, 1.0, 100.0))
def behind(ctx, of, related, max_dist: float = 20.0) -> Selection:
    return _relation(ctx, of, related, lambda me, o, a, l: (a < 0) & (a >= -max_dist) & (np.abs(l) <= 2.0))


# length x width used to measure between outlines, not centres (a bus's centre can be 6 m away
# while its side is beside you)
OUTLINE = {"AV": (4.6, 1.95), "vehicle": (4.5, 1.9), "bus": (11.0, 2.6), "motorcyclist": (2.2, 0.8),
           "cyclist": (1.8, 0.7), "riderless_bicycle": (1.8, 0.7), "pedestrian": (0.6, 0.6), "construction": (0.8, 0.8)}
_UNIT = np.array([[0.5, 0.5], [0.5, 0], [0.5, -0.5], [0, -0.5], [-0.5, -0.5], [-0.5, 0], [-0.5, 0.5], [0, 0.5]])


def _outline(ctx, tid) -> np.ndarray:
    """(T, 8, 2) corners and edge midpoints of the track's box at every step."""
    tr = ctx.scenario.tracks[tid]
    L, W = OUTLINE.get("AV" if tid == "AV" else tr.object_type, (1.0, 1.0))
    h = ctx.direction(tid)
    c, s_ = np.cos(h)[:, None], np.sin(h)[:, None]
    u = _UNIT * [L, W]
    return np.stack([tr.xy[:, None, 0] + u[None, :, 0] * c - u[None, :, 1] * s_,
                     tr.xy[:, None, 1] + u[None, :, 0] * s_ + u[None, :, 1] * c], axis=-1)


def outline_gap(ctx, tid, rid) -> np.ndarray:
    """Smallest distance between the two tracks' outlines at each step (0 when they touch)."""
    a, b = _outline(ctx, tid), _outline(ctx, rid)
    return np.linalg.norm(a[:, :, None, :] - b[:, None, :, :], axis=-1).min(axis=(1, 2))


@block("near", "Keep a subject while one of the related tracks is within max_dist metres in any "
       "direction, measured between their outlines (a bus right beside the car is 0.5 m away, not 6).",
       of=SEL("the subject: the tracks this returns, e.g. the AV in 'a pedestrian ahead of the AV'"), related=SEL("nearby tracks"),
       max_dist=Param("number", "metres", 10.0, 0.5, 100.0))
def near(ctx, of, related, max_dist: float = 10.0) -> Selection:
    def test(me, o, a, l, ctx, tid, rid):
        close = np.hypot(a, l) <= max_dist + 8.0  # cheap pre-filter before measuring outlines
        if not np.any(close):
            return close
        return close & (outline_gap(ctx, tid, rid) <= max_dist)
    return _relation(ctx, of, related, test)


@block("crossing_path", "Keep a subject while one of the related tracks crosses its path ahead: "
       "within max_dist metres ahead and inside its lane width, moving sideways faster than 0.5 m/s, "
       "and actually going from one side of its path to the other within 1.5 s.",
       of=SEL("the subject: the tracks this returns, e.g. the AV in 'a pedestrian ahead of the AV'"), related=SEL("tracks crossing in front"),
       max_dist=Param("number", "metres", 25.0, 1.0, 100.0))
def crossing_path(ctx, of, related, max_dist: float = 25.0) -> Selection:
    win = int(1.5 * HZ)

    def test(me, o, a, l, ctx, tid, rid):
        h = ctx.direction(tid)
        lateral_v = -o.velocity[:, 0] * np.sin(h) + o.velocity[:, 1] * np.cos(h)
        ahead = (a > 0) & (a <= max_dist)
        side = np.sign(np.nan_to_num(l))
        flips = np.flatnonzero((side[1:] * side[:-1] < 0) & ahead[1:] & ahead[:-1])  # the path's centre line crossed
        crosses = _empty()
        for k in flips:
            crosses[max(0, k - win):k + win + 1] = True
        return ahead & (np.abs(l) <= 2.5) & (np.abs(lateral_v) > 0.5) & crosses
    return _relation(ctx, of, related, test)


@block("oncoming", "Keep a subject while one of the related tracks drives toward it from the "
       "direction it came from: opposite to the subject's direction of travel 4 s earlier (so a "
       "car on the road it is turning into doesn't count), within max_dist metres ahead.",
       of=SEL("the subject: the tracks this returns, e.g. the AV in 'a pedestrian ahead of the AV'"), related=SEL("oncoming tracks"),
       max_dist=Param("number", "metres", 40.0, 1.0, 150.0))
def oncoming(ctx, of, related, max_dist: float = 40.0) -> Selection:
    lag = 4 * HZ

    def test(me, o, a, l):
        ph = path_heading(me.xy, me.speed)
        approach = np.full(NUM_STEPS, np.nan)
        ok = np.flatnonzero(~np.isnan(ph))
        for t in range(NUM_STEPS):
            earlier = ok[ok <= t - lag]
            approach[t] = ph[earlier[-1]] if len(earlier) else (ph[ok[0]] if len(ok) and ok[0] <= t else np.nan)
        # position and direction judged in the approach frame
        aa, ll = to_frame(me.xy, approach, o.xy)
        opposite = np.abs(wrap(o.heading - approach)) > np.deg2rad(150)
        return opposite & (aa > 0) & (aa <= max_dist) & (np.abs(ll) <= 8.0) & (np.nan_to_num(o.speed) > 1.0)
    return _relation(ctx, of, related, test)


@block("cut_in", "Keep a subject while one of the related vehicles changes lanes into its lane "
       "in front of it, travelling the same way: it was 2-5 m to the side within the last 3 s and "
       "is now ahead within 1.5 m of its centre line and closer than max_dist metres.",
       of=SEL("the subject: the tracks this returns, e.g. the AV in 'a pedestrian ahead of the AV'"), related=SEL("vehicles that may cut in"),
       max_dist=Param("number", "metres", 25.0, 2.0, 60.0))
def cut_in(ctx, of, related, max_dist: float = 25.0) -> Selection:
    window = 3 * HZ

    def test(me, o, a, l):
        in_lane = (a > 0) & (a <= max_dist) & (np.abs(l) <= 1.5)
        beside = (np.abs(l) >= 2.0) & (np.abs(l) <= 5.0) & (a > -5) & (a <= max_dist + 10)
        was_beside = np.zeros(NUM_STEPS, dtype=bool)
        idx = np.flatnonzero(np.nan_to_num(beside).astype(bool))
        for i in idx:
            was_beside[i + 1:i + 1 + window] = True
        # The other vehicle must change lanes itself: when the ego car changes lanes, cars in
        # the new lane also "slide" in front of it in its own frame, and that isn't a cut-in.
        changing = _lane_change_mask(ctx, o.track_id)
        # ...and travel the same way: cross traffic switching intersection lanes isn't a cut-in.
        same_way = np.abs(wrap(o.heading - me.heading)) < np.deg2rad(30)
        return (np.nan_to_num(in_lane).astype(bool) & was_beside & changing & np.nan_to_num(same_way).astype(bool)
                & (np.nan_to_num(o.speed) > 1.0))
    return _relation(ctx, of, related, test)


# ---------------------------------------------------------------- logic and time

@block("both", "Moments when the SAME track is in both selections at the same time: two conditions "
       "on one kind of object, e.g. the AV turning and the AV at an intersection. To connect two "
       "different objects (the AV and an oncoming car) use a relation block instead.",
       a=SEL("first"), b=SEL("second"))
def both(ctx, a: Selection, b: Selection) -> Selection:
    return {k: a[k] & b[k] for k in a.keys() & b.keys() if (a[k] & b[k]).any()}


@block("either", "Moments in either selection (same kind of object in both).", a=SEL("first"), b=SEL("second"))
def either(ctx, a: Selection, b: Selection) -> Selection:
    out = {k: v.copy() for k, v in a.items()}
    for k, v in b.items():
        out[k] = out.get(k, _empty()) | v
    return out


@block("excluding", "Moments in `of` that are not in `remove` (same track, same time).",
       of=SEL("selection to keep"), remove=SEL("selection to take away"))
def excluding(ctx, of: Selection, remove: Selection) -> Selection:
    return _filter(of, lambda tid: ~remove.get(tid, _empty()))


@block("then", "Keep moments when `second` holds for a track that had `first` within the previous "
       "max_gap seconds (same track): 'the AV brakes after a car cuts in' is "
       "then(first=cut_in(AV, cars), second=braking(AV)).",
       first=SEL("what happens first"), second=SEL("what happens after"),
       max_gap=Param("number", "seconds", 3.0, 0.1, 10.0))
def then(ctx, first: Selection, second: Selection, max_gap: float = 3.0) -> Selection:
    gap = int(round(max_gap * HZ))

    def mask(tid):
        if tid not in first:
            return _empty()
        seen = np.flatnonzero(first[tid])
        out = _empty()
        for t in np.flatnonzero(second[tid]):
            before = seen[seen <= t]
            if len(before) and t - before[-1] <= gap and before[0] < t:
                out[t] = True
        return out
    return _filter(second, mask)


@block("for_at_least", "Keep only stretches that last at least `seconds` without a break.",
       of=SEL("selection"), seconds=Param("number", "seconds", 1.0, 0.1, 11.0))
def for_at_least(ctx, of: Selection, seconds: float = 1.0) -> Selection:
    need = int(round(seconds * HZ))

    def mask(tid):
        m = of[tid]
        out = _empty()
        i = 0
        while i < NUM_STEPS:
            if m[i]:
                j = i
                while j < NUM_STEPS and m[j]:
                    j += 1
                if j - i >= need:
                    out[i:j] = True
                i = j
            else:
                i += 1
        return out
    return _filter(of, mask)
