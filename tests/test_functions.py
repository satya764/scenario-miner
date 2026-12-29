"""Each block on a hand-built scene: one case that should match and at least one that shouldn't."""

import numpy as np
import pytest
from synth import T, arc, box, braking_profile, crosswalk, scenario, straight, track, two_lanes, two_lanes_and_right

from scenario_miner.data import HZ, NUM_STEPS, Lane
from scenario_miner.functions import REGISTRY, Context


def run(name, sc, **kw):
    return REGISTRY[name].run(Context(sc), **kw)


def obj(sc, category):
    return run("objects", sc, category=category)


# ---------------------------------------------------------------- categories

def test_vehicle_means_other_vehicles_not_the_ego_car():
    sc = scenario(track("AV", straight()), track("v1", straight(y=3.5)), track("p1", straight(1.0, y=6), "pedestrian"))
    assert set(obj(sc, "vehicle")) == {"v1"}
    assert set(obj(sc, "ego")) == {"AV"}
    assert set(obj(sc, "pedestrian")) == {"p1"}
    assert set(obj(sc, "any_road_user")) == {"v1", "p1"}


def test_focal_track():
    sc = scenario(track("AV", straight()), track("v1", straight(y=3.5)), focal="v1")
    assert set(obj(sc, "focal")) == {"v1"}


def test_objects_only_where_observed():
    xy = straight()
    xy[60:] = np.nan
    sc = scenario(track("AV", straight()), track("v1", xy))
    m = obj(sc, "vehicle")["v1"]
    assert m[:60].all() and not m[60:].any()


# ---------------------------------------------------------------- motion

def test_stationary_and_moving():
    parked = np.tile([[5.0, 3.5]], (NUM_STEPS, 1))
    sc = scenario(track("AV", straight()), track("parked", parked))
    v = obj(sc, "vehicle")
    assert set(run("stationary", sc, of=v)) == {"parked"}
    assert run("moving", sc, of=v) == {}
    assert set(run("moving", sc, of=obj(sc, "ego"))) == {"AV"}


def test_braking_finds_hard_stop_and_not_steady_driving():
    sc = scenario(track("AV", braking_profile(decel=4.0, start_s=3.0)), track("v1", straight(y=3.5)))
    hit = run("braking", sc, of=obj(sc, "ego"), min_decel=3.0)["AV"]
    times = np.flatnonzero(hit) / HZ
    assert 3.0 <= times.min() <= 3.6 and times.max() <= 7.0
    assert run("braking", sc, of=obj(sc, "vehicle"), min_decel=1.0) == {}


def test_gentle_braking_is_not_hard_braking():
    sc = scenario(track("AV", braking_profile(decel=1.5)))
    assert run("braking", sc, of=obj(sc, "ego"), min_decel=3.0) == {}


def test_accelerating():
    v = np.minimum(2.0 * T, 15.0)
    x = np.concatenate([[0.0], np.cumsum(v[:-1] / HZ)])
    sc = scenario(track("AV", np.stack([x, np.zeros(NUM_STEPS)], 1)))
    hit = run("accelerating", sc, of=obj(sc, "ego"), min_accel=1.5)["AV"]
    assert hit[10:60].all() and not hit[90:].any()


@pytest.mark.parametrize("direction, other", [("left", "right"), ("right", "left")])
def test_turning_direction(direction, other):
    sc = scenario(track("AV", arc(direction)))
    ego = obj(sc, "ego")
    hit = run("turning", sc, of=ego, direction=direction)["AV"]
    times = np.flatnonzero(hit) / HZ
    assert 2.5 <= times.min() and times.max() <= 6.5
    assert run("turning", sc, of=ego, direction=other) == {}
    assert run("turning", sc, of=ego, direction="any")


def test_a_gentle_curve_is_not_a_turn():
    # 40 degrees of curve over 2.5 s (like the false matches in the labelled set): a bend, not a turn.
    xy = np.zeros((NUM_STEPS, 2))
    h = 0.0
    pos = np.zeros(2)
    for i in range(NUM_STEPS):
        xy[i] = pos
        if 3.0 <= T[i] < 5.5:
            h += np.deg2rad(40) / 2.5 / HZ
        pos = pos + 8.0 / HZ * np.array([np.cos(h), np.sin(h)])
    sc = scenario(track("AV", xy))
    assert run("turning", sc, of=obj(sc, "ego")) == {}


def test_turning_follows_motion_not_a_glitchy_heading_field():
    tr = track("AV", straight(8.0))
    tr.heading[20:40] += np.deg2rad(50)  # the reported heading jumps; the car drives straight
    sc = scenario(tr)
    assert run("turning", sc, of=obj(sc, "ego")) == {}


def test_a_turn_cut_off_by_the_end_of_the_clip_still_counts_if_big_enough():
    sc = scenario(track("AV", arc("left", start_s=7.5, end_s=11.5)))  # ~70 degrees done by 11 s
    assert run("turning", sc, of=obj(sc, "ego"), direction="left")


def test_driving_straight_is_not_turning():
    sc = scenario(track("AV", straight()))
    assert run("turning", sc, of=obj(sc, "ego")) == {}


def test_speed_between():
    sc = scenario(track("AV", straight(10.0)), track("v1", straight(25.0, y=3.5)))
    assert set(run("speed_between", sc, of=obj(sc, "any_road_user") | obj(sc, "ego"), low=20, high=30)) == {"v1"}


# ---------------------------------------------------------------- relations

def test_in_front_of_needs_the_object_ahead_and_in_the_path():
    ego = track("AV", straight(5.0))
    ahead = track("p_ahead", np.tile([[30.0, 0.5]], (NUM_STEPS, 1)), "pedestrian")
    sc = scenario(ego, ahead)
    hit = run("in_front_of", sc, of=obj(sc, "ego"), related=obj(sc, "pedestrian"), max_dist=15)["AV"]
    gap = 30.0 - 5.0 * T  # pedestrian is ahead within 15 m from t=3 s until the ego car reaches it
    assert np.array_equal(hit, (gap > 0) & (gap <= 15))


def test_in_front_of_ignores_objects_to_the_side_and_behind():
    ego = track("AV", straight(5.0))
    side = track("p_side", np.tile([[30.0, 6.0]], (NUM_STEPS, 1)), "pedestrian")
    back = track("v_back", straight(5.0, x0=-10.0))
    sc = scenario(ego, side, back)
    assert run("in_front_of", sc, of=obj(sc, "ego"), related=obj(sc, "any_road_user"), max_dist=50) == {}
    assert run("behind", sc, of=obj(sc, "ego"), related=obj(sc, "vehicle"))


def test_crossing_path_sees_sideways_motion_not_walking_along():
    ego = track("AV", straight(3.0))
    crossing = track("p_cross", np.stack([np.full(NUM_STEPS, 25.0), -5 + 1.4 * T], 1), "pedestrian")
    along = track("p_along", np.stack([10 + 1.4 * T, np.full(NUM_STEPS, 0.5)], 1), "pedestrian")
    sc = scenario(ego, crossing, along)
    ped = obj(sc, "pedestrian")
    hit = run("crossing_path", sc, of=obj(sc, "ego"), related={"p_cross": ped["p_cross"]})
    assert hit
    assert run("crossing_path", sc, of=obj(sc, "ego"), related={"p_along": ped["p_along"]}) == {}


def test_oncoming():
    ego = track("AV", straight(8.0))
    oncoming_v = track("v_on", np.stack([80 - 8.0 * T, np.full(NUM_STEPS, 3.5)], 1))
    same_way = track("v_same", straight(8.0, y=3.5, x0=20))
    sc = scenario(ego, oncoming_v, same_way)
    v = obj(sc, "vehicle")
    assert set(run("oncoming", sc, of=obj(sc, "vehicle") | obj(sc, "ego"), related={"v_on": v["v_on"]})) >= {"AV"}
    assert run("oncoming", sc, of=obj(sc, "ego"), related={"v_same": v["v_same"]}) == {}


def test_traffic_on_the_road_being_turned_into_is_not_oncoming():
    # Like the false matches in the labelled set: the ego car turns left (east -> north); a car
    # creeps south on the road it is turning into. Mid-turn it faces "opposite" the ego car's
    # current heading, but it isn't coming from the ego car's approach direction.
    ego_xy = arc("left", start_s=3.0, end_s=6.0)
    x_north_road = ego_xy[-1, 0] - 3.5
    cross = track("v_cross", np.stack([np.full(NUM_STEPS, x_north_road), 30 - 2.5 * T], 1))
    sc = scenario(track("AV", ego_xy), cross)
    left_turn = REGISTRY["turning"].run(Context(sc), of=obj(sc, "ego"), direction="left")
    assert run("oncoming", sc, of=left_turn, related=obj(sc, "vehicle")) == {}


def test_oncoming_during_a_left_turn_uses_the_approach_direction():
    ego = track("AV", arc("left", start_s=3.0, end_s=6.0))
    onc = track("v_onc", np.stack([70 - 8.0 * T, np.full(NUM_STEPS, -3.5)], 1))  # westbound, the ego's old road
    sc = scenario(ego, onc)
    left_turn = REGISTRY["turning"].run(Context(sc), of=obj(sc, "ego"), direction="left")
    assert run("oncoming", sc, of=left_turn, related=obj(sc, "vehicle"))


def test_crossing_traffic_is_not_a_cut_in():
    # Like the false match in the labelled set: a car crosses the ego car's path 20 m ahead while
    # switching between two neighbouring northbound intersection lanes.
    ego = track("AV", straight(5.0))
    ys = np.linspace(-60, 60, 40)
    lanes = {**two_lanes_and_right(),
             10: Lane(10, np.stack([np.full_like(ys, 38.0), ys], 1), True, "VEHICLE", None, 11, [], []),
             11: Lane(11, np.stack([np.full_like(ys, 41.5), ys], 1), True, "VEHICLE", 10, None, [], [])}
    x = np.interp(T, [0, 3, 5, 11], [38.0, 38.0, 41.5, 41.5])
    crosser = track("v_x", np.stack([x, -25 + 8.0 * T], 1))
    sc = scenario(ego, crosser, lanes=lanes)
    assert REGISTRY["changing_lanes"].run(Context(sc), of=obj(sc, "vehicle"))  # it does change lanes
    assert run("cut_in", sc, of=obj(sc, "ego"), related=obj(sc, "vehicle")) == {}


def test_turning_is_not_a_lane_change():
    sc = scenario(track("AV", straight()), track("v1", arc("left", start_s=3.0, end_s=6.0)), lanes=two_lanes())
    assert run("changing_lanes", sc, of=obj(sc, "vehicle")) == {}


def test_cut_in_from_the_next_lane():
    ego = track("AV", straight(10.0))
    # Starts in the next lane slightly ahead, moves across into the ego lane between 4 and 6 s.
    y = np.interp(T, [0, 4, 6, 11], [3.5, 3.5, 0.0, 0.0])
    cutter = track("v_cut", np.stack([15 + 11.0 * T, y], 1))
    stays = track("v_stay", np.stack([15 + 11.0 * T, np.full(NUM_STEPS, -3.5)], 1))
    sc = scenario(ego, cutter, stays, lanes=two_lanes_and_right())
    v = obj(sc, "vehicle")
    hit = run("cut_in", sc, of=obj(sc, "ego"), related={"v_cut": v["v_cut"]})["AV"]
    assert 5.0 <= np.flatnonzero(hit).min() / HZ <= 7.0
    assert run("cut_in", sc, of=obj(sc, "ego"), related={"v_stay": v["v_stay"]}) == {}


def test_ego_changing_lanes_in_front_of_a_car_is_not_a_cut_in():
    # The ego car moves left into lane 2, ending up behind a car that was driving straight there.
    y = np.interp(T, [0, 4, 6, 11], [0.0, 0.0, 3.5, 3.5])
    ego = track("AV", np.stack([10.0 * T, y], 1))
    straight_car = track("v_lane2", straight(10.0, y=3.5, x0=15))
    sc = scenario(ego, straight_car, lanes=two_lanes())
    assert run("cut_in", sc, of=obj(sc, "ego"), related=obj(sc, "vehicle")) == {}


def test_vehicle_already_ahead_in_lane_is_not_a_cut_in():
    sc = scenario(track("AV", straight(10.0)), track("lead", straight(10.0, x0=15)))
    assert run("cut_in", sc, of=obj(sc, "ego"), related=obj(sc, "vehicle")) == {}


def test_near():
    sc = scenario(track("AV", straight(0.0)), track("p", np.tile([[3.0, 4.0]], (NUM_STEPS, 1)), "pedestrian"))
    # measured between outlines: the AV's side passes 4 - 0.975 - 0.3 = 2.7 m from the pedestrian
    assert run("near", sc, of=obj(sc, "ego"), related=obj(sc, "pedestrian"), max_dist=3.0)
    assert run("near", sc, of=obj(sc, "ego"), related=obj(sc, "pedestrian"), max_dist=2.5) == {}


def test_a_bus_beside_the_car_is_close_even_though_its_centre_is_not():
    # bus centre 5 m ahead and 2.5 m to the side: centres are 5.6 m apart, outlines about 0.3 m
    bus = straight(y=2.5)
    bus[:, 0] += 5.0
    sc = scenario(track("AV", straight()), track("b", bus, "bus"))
    assert run("near", sc, of=obj(sc, "ego"), related=obj(sc, "bus"), max_dist=1.0)


def test_a_track_is_never_related_to_itself():
    sc = scenario(track("AV", straight()), track("v1", straight(y=3.5)))
    v = obj(sc, "vehicle")
    assert run("near", sc, of=v, related=v, max_dist=1.0) == {}


# ---------------------------------------------------------------- map

def test_changing_lanes_left_and_not_right():
    y = np.interp(T, [0, 4, 6, 11], [0.0, 0.0, 3.5, 3.5])
    sc = scenario(track("AV", straight()), track("v1", np.stack([10 * T, y], 1)), lanes=two_lanes())
    v = obj(sc, "vehicle")
    hit = run("changing_lanes", sc, of=v, direction="left")["v1"]
    assert 3.5 <= np.flatnonzero(hit).min() / HZ <= 6.0
    assert run("changing_lanes", sc, of=v, direction="right") == {}


def test_staying_in_lane_is_not_a_lane_change():
    sc = scenario(track("AV", straight()), track("v1", straight(y=3.5)), lanes=two_lanes())
    assert run("changing_lanes", sc, of=obj(sc, "vehicle")) == {}


def test_on_road_ignores_people_at_the_curb_edge():
    road = box(-50, -10, 200, 10)
    at_curb = track("p_curb", np.tile([[60.0, 9.3]], (NUM_STEPS, 1)), "pedestrian")
    in_road = track("p_road", np.tile([[60.0, 4.0]], (NUM_STEPS, 1)), "pedestrian")
    sc = scenario(track("AV", straight(0.0)), at_curb, in_road, areas=[road])
    assert set(run("on_road", sc, of=obj(sc, "pedestrian"))) == {"p_road"}
    assert set(run("on_road", sc, of=obj(sc, "pedestrian"), margin=0.0)) == {"p_curb", "p_road"}


def test_in_crosswalk_and_jaywalking():
    road = box(-50, -10, 200, 10)
    in_cw = track("p_cw", np.stack([np.full(NUM_STEPS, 40.0), -12 + 2.0 * T], 1), "pedestrian")
    jay = track("p_jay", np.stack([np.full(NUM_STEPS, 80.0), -12 + 2.0 * T], 1), "pedestrian")
    sc = scenario(track("AV", straight(0.0)), in_cw, jay, crosswalks=[crosswalk(37, -10, 43, 10)], areas=[road])
    ped = obj(sc, "pedestrian")
    assert set(run("in_crosswalk", sc, of=ped)) == {"p_cw"}
    jaywalkers = REGISTRY["excluding"].run(Context(sc), of=run("on_road", sc, of=ped), remove=run("in_crosswalk", sc, of=ped))
    assert set(jaywalkers) == {"p_jay"}


# ---------------------------------------------------------------- logic and time

def test_for_at_least_drops_short_blips():
    sc = scenario(track("AV", straight()))
    m = np.zeros(NUM_STEPS, dtype=bool)
    m[10:13] = True   # 0.3 s
    m[50:80] = True   # 3.0 s
    out = run("for_at_least", sc, of={"AV": m}, seconds=1.0)["AV"]
    assert not out[10:13].any() and out[50:80].all()


def test_both_either_excluding():
    sc = scenario(track("AV", straight()))
    a = {"AV": np.arange(NUM_STEPS) < 50}
    b = {"AV": np.arange(NUM_STEPS) >= 40}
    assert run("both", sc, a=a, b=b)["AV"].sum() == 10
    assert run("either", sc, a=a, b=b)["AV"].all()
    assert run("excluding", sc, of=a, remove=b)["AV"].sum() == 40


def test_every_block_has_docs_and_typed_params():
    for b in REGISTRY.values():
        assert b.doc and len(b.doc) > 20, b.name
        for p in b.params.values():
            assert p.kind in {"selection", "number", "choice"}
            if p.kind == "number":
                assert p.min <= p.default <= p.max, (b.name, p)


def test_relations_can_report_which_other_track_made_the_match():
    sc = scenario(track("AV", straight(0.0)), track("p", np.tile([[3.0, 4.0]], (NUM_STEPS, 1)), "pedestrian"),
                  track("far", np.tile([[300.0, 4.0]], (NUM_STEPS, 1)), "pedestrian"))
    ctx = Context(sc, partners={})
    hit = REGISTRY["near"].run(ctx, of=obj(sc, "ego"), related=obj(sc, "pedestrian"), max_dist=5.5)
    assert set(hit) == {"AV"}
    assert set(t for t, m in ctx.partners.items() if m.any()) == {"p"}
    assert (ctx.partners["p"] <= hit["AV"]).all()  # only at moments the subject matched


def test_then_needs_the_first_event_shortly_before_the_second():
    from synth import braking_profile
    xy = braking_profile(v0=12, decel=4, start_s=6.0)
    sc = scenario(track("AV", xy))
    ego = obj(sc, "ego")
    early = {"AV": np.zeros(NUM_STEPS, bool)}
    early["AV"][40:45] = True       # something at 4.0-4.5 s, braking starts at 6 s
    late = {"AV": np.zeros(NUM_STEPS, bool)}
    late["AV"][5:8] = True          # something at 0.5 s: too long before
    brake = run("braking", sc, of=ego, min_decel=3.0)
    assert brake
    ctx = Context(sc)
    assert REGISTRY["then"].run(ctx, first=early, second=brake, max_gap=3.0)
    assert REGISTRY["then"].run(ctx, first=late, second=brake, max_gap=3.0) == {}


def test_a_pedestrian_in_a_parking_lot_is_not_in_a_traffic_lane():
    lanes = two_lanes()  # lanes along y=0 and y=3.5
    sc = scenario(track("AV", straight()), track("p_lane", np.tile([[20.0, 0.5]], (NUM_STEPS, 1)), "pedestrian"),
                  track("p_lot", np.tile([[20.0, 30.0]], (NUM_STEPS, 1)), "pedestrian"), lanes=lanes)
    hit = run("in_traffic_lane", sc, of=obj(sc, "pedestrian"), max_dist=1.5)
    assert set(hit) == {"p_lane"}


def test_walking_alongside_ahead_is_not_crossing():
    # pedestrian 10 m ahead in the lane, drifting sideways 1 m/s but never reaching the other side
    p = np.stack([np.full(NUM_STEPS, 10.0), -2.4 + 0.02 * np.arange(NUM_STEPS) * 0], 1)
    p[:, 1] = -2.4 + np.minimum(np.arange(NUM_STEPS), 15) * 0.1  # moves 1.5 m toward the path, stops at -0.9
    sc = scenario(track("AV", np.tile([[0.0, 0.0]], (NUM_STEPS, 1))), track("p", p, "pedestrian"))
    assert run("crossing_path", sc, of=obj(sc, "ego"), related=obj(sc, "pedestrian")) == {}
