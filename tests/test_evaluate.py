"""Precision/recall counting against labels, with 'unsure' left out."""

from scenario_miner.evaluate import Score, score_program, totals


class FakeRun:
    pass


def test_counts(monkeypatch):
    import scenario_miner.evaluate as ev
    hits = {"s1": True, "s2": True, "s3": False, "s4": False, "s5": True}
    monkeypatch.setattr(ev, "load_scenario", lambda p: p.name)
    monkeypatch.setattr(ev, "Context", lambda s: None)
    monkeypatch.setattr(ev, "run", lambda prog, s, ctx: type("M", (), {"matched": hits[s]})())
    labels = {("q", "s1"): "yes", ("q", "s2"): "no", ("q", "s3"): "yes", ("q", "s4"): "no",
              ("q", "s5"): "unsure", ("other", "s1"): "no"}
    from pathlib import Path
    prog = {"block": "objects", "category": "ego"}
    sc = score_program(prog, "q", "text", labels, Path("."), {})
    assert (sc.tp, sc.fp, sc.fn, sc.tn) == (1, 1, 1, 1)
    assert sc.precision == 0.5 and sc.recall == 0.5


def test_no_program_matches_nothing(monkeypatch):
    from pathlib import Path
    labels = {("q", "s1"): "yes", ("q", "s2"): "no"}
    sc = score_program(None, "q", "text", labels, Path("."), {})
    assert (sc.tp, sc.fp, sc.fn, sc.tn) == (0, 0, 1, 1) and not sc.valid_program
    t = totals([sc, Score("q2", "t", 3, 1, 0, 2)])
    assert t["precision"] == 0.75 and t["recall"] == 0.75 and t["valid_programs"] == 1


def test_recorded_program_the_checker_now_rejects_counts_as_invalid():
    from pathlib import Path
    bad = {"block": "both", "a": {"block": "objects", "category": "ego"},
           "b": {"block": "objects", "category": "pedestrian"}}
    sc = score_program(bad, "q", "text", {("q", "s1"): "yes"}, Path("."), {})
    assert not sc.valid_program and sc.fn == 1 and sc.tp == 0
