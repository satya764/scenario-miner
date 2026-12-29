"""Prediction baselines on known motion, and the gate's decision rule."""

import numpy as np

from scenario_miner.data import OBSERVED_STEPS, Lane
from scenario_miner.gate import compare, slice_tags
from scenario_miner.predict import constant_turn, constant_velocity, errors, lane_following
from synth import arc, scenario, straight, track


def test_constant_velocity_is_exact_on_a_straight_line():
    sc = scenario(track("AV", straight()), track("f", straight(12.0, y=3.5), category=3), focal="f")
    e = errors(sc, constant_velocity(sc))
    assert e["ade"] < 1e-6 and e["fde"] < 1e-6 and e["miss"] == 0.0


def test_constant_turn_beats_constant_velocity_mid_turn():
    # Turning left from 4 s to 8 s: at 5 s the vehicle is mid-turn.
    sc = scenario(track("AV", straight()), track("f", arc("left", start_s=4.0, end_s=8.0), category=3), focal="f")
    assert errors(sc, constant_turn(sc))["fde"] < errors(sc, constant_velocity(sc))["fde"]


def test_lane_following_follows_a_curved_lane():
    # A lane that bends 90 degrees left; the focal vehicle drives along it.
    theta = np.linspace(0, np.pi / 2, 40)
    bend = np.stack([100 + 30 * np.sin(theta), 30 - 30 * np.cos(theta)], 1)
    entry = np.stack([np.linspace(-20, 100, 30), np.zeros(30)], 1)
    lanes = {1: Lane(1, entry, False, "VEHICLE", None, None, [2], []),
             2: Lane(2, bend, False, "VEHICLE", None, None, [], [1])}
    path = np.vstack([entry, bend[1:]])
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s_along = np.concatenate([[0], np.cumsum(seg)])
    want = 60.0 + 9.0 * np.arange(110) / 10  # 9 m/s; reaches the bend (120 m in) after the 5 s seen
    xy = np.stack([np.interp(want, s_along, path[:, 0]), np.interp(want, s_along, path[:, 1])], 1)
    sc = scenario(track("AV", straight()), track("f", xy, category=3), focal="f", lanes=lanes)
    assert errors(sc, lane_following(sc))["fde"] < 1.0 < errors(sc, constant_velocity(sc))["fde"]


def test_missing_future_is_not_scored():
    xy = straight(y=3.5)
    xy[80:] = np.nan
    sc = scenario(track("AV", straight()), track("f", xy, category=3), focal="f")
    assert errors(sc, constant_velocity(sc)) is None


def test_slices_use_the_future_only():
    # Turns left only in the first 4 s (seen by the model), then drives straight.
    sc = scenario(track("AV", straight()), track("f", arc("left", start_s=1.0, end_s=3.5), category=3), focal="f")
    assert "turning_left" not in slice_tags(sc)
    sc2 = scenario(track("AV", straight()), track("f", arc("left", start_s=6.0, end_s=9.0), category=3), focal="f")
    assert "turning_left" in slice_tags(sc2)


def _rows(n, tag, champ, cand):
    return [{"scenario_id": f"{tag}{i}", "tags": [tag],
             "errors": {"a": {"fde": champ, "miss": 0.0}, "b": {"fde": cand + 0.01 * (i % 3), "miss": 0.0}}}
            for i in range(n)]


def test_gate_blocks_a_worse_slice_even_when_the_average_improves():
    rows = _rows(200, "straight", 2.0, 1.0) + _rows(40, "turning_left", 2.0, 3.0)
    res = {r.name: r for r in compare(rows, "a", "b")}
    assert res["all"].candidate_fde < res["all"].champion_fde and not res["all"].regressed
    assert res["turning_left"].regressed


def test_gate_ignores_noise_and_tiny_slices():
    rng = np.random.default_rng(1)
    rows = [{"scenario_id": str(i), "tags": ["braking"],
             "errors": {"a": {"fde": 2.0 + rng.normal(0, 1), "miss": 0.0}, "b": {"fde": 2.0 + rng.normal(0, 1), "miss": 0.0}}}
            for i in range(30)]
    assert not any(r.regressed for r in compare(rows, "a", "b"))
    assert all(r.name != "turning_left" for r in compare(rows + _rows(5, "turning_left", 1.0, 9.0), "a", "b"))


def test_gate_blocks_more_misses_even_when_mean_error_falls():
    # The candidate is closer on average but now misses (> 2 m) on 30 of 60 lane changes instead of 10.
    rows = [{"scenario_id": str(i), "tags": ["changing_lanes"],
             "errors": {"a": {"fde": 3.0, "miss": float(i < 10)}, "b": {"fde": 2.5, "miss": float(i < 30)}}}
            for i in range(60)]
    res = {r.name: r for r in compare(rows, "a", "b")}
    assert res["changing_lanes"].regressed and res["changing_lanes"].why == "miss rate"


def test_gate_allows_a_couple_of_extra_misses_within_noise():
    rows = [{"scenario_id": str(i), "tags": ["changing_lanes"],
             "errors": {"a": {"fde": 3.0, "miss": float(i < 53)}, "b": {"fde": 2.5, "miss": float(i < 55)}}}
            for i in range(57)]
    assert not {r.name: r for r in compare(rows, "a", "b")}["changing_lanes"].regressed


def _seed_rows(n, k, tag, base, shift=0.0, seed_sd=0.4, rng=None, prefix="m"):
    rng = rng or np.random.default_rng(0)
    seed_off = rng.normal(0, seed_sd, k)  # each retrain is a bit better or worse everywhere
    rows = []
    for i in range(n):
        e = {f"{prefix}{j}": {"fde": base + shift + seed_off[j] + rng.normal(0, 1.0), "miss": 0.0} for j in range(k)}
        rows.append({"scenario_id": str(i), "tags": [tag], "errors": e})
    return rows


def _merge(a, b):
    for ra, rb in zip(a, b):
        ra["errors"].update(rb["errors"])
    return a


def test_seed_groups_absorb_retraining_noise_a_single_pair_does_not():
    rng = np.random.default_rng(3)
    rows = _merge(_seed_rows(150, 3, "turning_right", 10.0, rng=rng, prefix="a"),
                  _seed_rows(150, 3, "turning_right", 10.0, rng=rng, prefix="b"))
    group = {r.name: r for r in compare(rows, ["a0", "a1", "a2"], ["b0", "b1", "b2"])}
    assert not group["turning_right"].regressed


def test_seed_groups_still_block_a_real_regression():
    rng = np.random.default_rng(4)
    rows = _merge(_seed_rows(150, 3, "turning_right", 10.0, rng=rng, prefix="a"),
                  _seed_rows(150, 3, "turning_right", 10.0, shift=2.5, rng=rng, prefix="b"))
    group = {r.name: r for r in compare(rows, ["a0", "a1", "a2"], ["b0", "b1", "b2"])}
    assert group["turning_right"].regressed and group["turning_right"].why == "error"
