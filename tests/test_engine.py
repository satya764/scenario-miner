import numpy as np
import pytest

from scenario_miner.engine import AGENT_SLICES, ALL, NAMES, _for_every_agent, weakest

pytest.importorskip("sklearn")


def test_slices_are_rewritten_for_every_agent_and_only_the_focal_part_changes():
    p = {"block": "near", "of": {"block": "objects", "category": "focal"},
         "related": {"block": "objects", "category": "pedestrian"}, "max_dist": 15.0}
    q = _for_every_agent(p)
    assert q["of"] == ALL and q["related"] == p["related"] and q["max_dist"] == 15.0
    assert set(AGENT_SLICES) == set(NAMES)


def test_weakest_ignores_slices_too_small_to_trust():
    rows = [{"tags": ["turning_right"], "errors": {"m": {"fde": 10.0}}} for _ in range(25)]
    rows += [{"tags": ["changing_lanes"], "errors": {"m": {"fde": 50.0}}} for _ in range(5)]
    rows += [{"tags": [], "errors": {"m": {"fde": 2.0}}} for _ in range(70)]
    name, err, overall = weakest(rows, "m")
    assert name == "turning_right" and err == 10.0 and overall == pytest.approx((250 + 250 + 140) / 100)


def test_train_weights_mined_agents_and_leaves_out_selection_scenarios(tmp_path, monkeypatch):
    import scenario_miner.engine as eng
    rng = np.random.default_rng(0)
    n = 300
    T = np.zeros((n, len(NAMES)), bool)
    T[:30, NAMES.index("turning_right")] = True
    np.savez(tmp_path / "d.npz", X=rng.normal(size=(n, 4)).astype(np.float32), Y=rng.normal(size=(n, 24)).astype(np.float32),
             tags=T, names=np.array(NAMES), n_scenarios=3, scenario=np.array(["a"] * 100 + ["b"] * 100 + ["c"] * 100))
    (tmp_path / "held.txt").write_text("c\n")
    seen = {}

    def fake_fit(X, Y, seed=0, sample_weight=None):
        seen["n"], seen["w"] = len(X), sample_weight
        return {"epochs": 1, "best_val_r2": 0.0}
    monkeypatch.setattr(eng, "fit", fake_fit)
    monkeypatch.setattr(eng, "save", lambda model, path: None)
    eng.train(str(tmp_path / "d.npz"), str(tmp_path / "m.pkl"), ["turning_right"], 3.0, 0, str(tmp_path / "held.txt"))
    assert seen["n"] == 200
    assert (seen["w"][:30] == 3.0).all() and (seen["w"][30:] == 1.0).all()
