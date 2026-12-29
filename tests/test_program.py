"""Programs are data: anything outside the library is rejected before it runs."""

import pytest
from synth import arc, scenario, straight, track

from scenario_miner.program import MAX_NODES, ProgramError, check, describe_library, run

EGO = {"block": "objects", "category": "ego"}
PED = {"block": "objects", "category": "pedestrian"}


def test_valid_program_runs_and_reports_tracks_and_time():
    sc = scenario(track("AV", arc("left")))
    m = run({"block": "turning", "of": EGO, "direction": "left"}, sc)
    assert m.matched and m.track_ids == ["AV"]
    assert 2.5 <= m.start_s < m.end_s <= 6.5


def test_no_match_is_empty():
    sc = scenario(track("AV", straight()))
    m = run({"block": "turning", "of": EGO}, sc)
    assert not m.matched and m.track_ids == []


@pytest.mark.parametrize("program, error", [
    ({"block": "teleport", "of": EGO}, "unknown block"),
    ({"block": "turning", "of": EGO, "speed": 3}, "no argument"),
    ({"block": "turning", "of": EGO, "direction": "up"}, "must be one of"),
    ({"block": "braking", "of": EGO, "min_decel": 99}, "outside"),
    ({"block": "braking", "of": EGO, "min_decel": "3"}, "must be a number"),
    ({"block": "braking", "of": EGO, "min_decel": True}, "must be a number"),
    ({"block": "braking", "of": EGO, "min_decel": float("nan")}, "must be a number"),
    ({"block": "turning"}, "needs 'of'"),
    ({"block": "objects"}, "needs 'category'"),
    ({"block": "objects", "category": "drone"}, "must be one of"),
    ({"block": "in_front_of", "of": EGO, "related": "pedestrian"}, "expected a block"),
    ("objects", "expected a block"),
    ({"block": "turning", "of": {"block": "__import__", "of": EGO}}, "unknown block"),
])
def test_bad_programs_are_rejected(program, error):
    with pytest.raises(ProgramError, match=error):
        check(program)


def test_deep_or_huge_programs_are_rejected():
    deep = EGO
    for _ in range(10):
        deep = {"block": "moving", "of": deep}
    with pytest.raises(ProgramError, match="nested deeper"):
        check(deep)
    wide = EGO
    for _ in range(MAX_NODES):
        wide = {"block": "either", "a": wide, "b": PED}
    with pytest.raises(ProgramError):
        check(wide)


def test_library_description_lists_every_block_with_ranges():
    text = describe_library()
    assert "- turning(" in text and "one of ['left', 'right', 'any']" in text
    assert "min_decel: number 0.5..10.0" in text


def test_both_on_two_kinds_of_object_is_rejected_with_a_hint():
    from scenario_miner.program import ProgramError, check
    bad = {"block": "both",
           "a": {"block": "turning", "of": {"block": "objects", "category": "ego"}, "direction": "left"},
           "b": {"block": "oncoming", "of": {"block": "objects", "category": "any_road_user"},
                 "related": {"block": "objects", "category": "ego"}}}
    with pytest.raises(ProgramError, match="relation block"):
        check(bad)


def test_both_on_overlapping_kinds_is_allowed():
    from scenario_miner.program import check
    check({"block": "both", "a": {"block": "moving", "of": {"block": "objects", "category": "vehicle"}},
           "b": {"block": "at_intersection", "of": {"block": "objects", "category": "any_road_user"}}})
    check({"block": "both", "a": {"block": "moving", "of": {"block": "objects", "category": "focal"}},
           "b": {"block": "braking", "of": {"block": "objects", "category": "ego"}}})


@pytest.mark.parametrize("program, msg", [
    ({"block": ["turning"], "of": EGO}, "unknown block"),  # unhashable name from a confused LLM
    ({"block": {"x": 1}}, "unknown block"),
    ({"block": "braking", "of": EGO, "min_decel": 10 ** 400}, "outside"),  # too big for a float
    ({"block": "braking", "of": EGO, "min_decel": float("inf")}, "outside"),
    ({"block": "speed_between", "of": EGO, "low": 50, "high": 10}, "can never match"),
    ({"block": "near", "of": EGO, "related": EGO}, "itself"),
    ({"block": "both", "a": {"block": "moving", "of": EGO}, "b": {"block": "stationary", "of": EGO}}, "same moment"),
    ({"block": "both", "a": {"block": "turning", "of": EGO, "direction": "left"},
      "b": {"block": "turning", "of": EGO, "direction": "right"}}, "same moment"),
    ({"block": "turning", "of": EGO, "direction": ["left"]}, "must be one of"),
])
def test_more_programs_that_can_never_work_are_rejected(program, msg):
    with pytest.raises(ProgramError, match=msg):
        check(program)


def test_two_separate_events_are_two_windows():
    import numpy as np
    from synth import scenario, track

    from scenario_miner.program import run
    xy = np.zeros((110, 2))
    x = 0.0
    for t in range(110):  # moves 0-2 s, stops 2-8 s, moves again 8-11 s
        if t < 20 or t >= 80:
            x += 1.0
        xy[t] = [x, 0.0]
    m = run({"block": "stationary", "of": EGO}, scenario(track("AV", xy)))
    assert len(m.windows) == 1
    m = run({"block": "moving", "of": EGO}, scenario(track("AV", xy)))
    assert len(m.windows) == 2, m.windows


def test_then_is_checked_like_any_other_block():
    first = {"block": "cut_in", "of": EGO, "related": {"block": "objects", "category": "vehicle"}}
    check({"block": "then", "first": first, "second": {"block": "braking", "of": EGO}})
    with pytest.raises(ProgramError, match="same track"):
        check({"block": "then", "first": {"block": "objects", "category": "pedestrian"}, "second": {"block": "braking", "of": EGO}})
