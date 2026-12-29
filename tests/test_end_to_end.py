"""The commands, run on scenario folders written to disk in the real file layout."""

import json

import numpy as np
import pytest
from disk import folder

from scenario_miner import cli, gate, index, render
from scenario_miner.data import load_scenario, scenario_dirs


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return folder(tmp_path_factory.mktemp("val"))


def test_index_finds_hard_braking_only_where_it_happens(data, tmp_path):
    q = [{"id": "brake", "program": {"block": "braking", "of": {"block": "objects", "category": "focal"}, "min_decel": 3.0}}]
    (tmp_path / "q.json").write_text(json.dumps(q))
    index.main([str(data), str(tmp_path / "q.json"), str(tmp_path / "m.json")])
    m = json.loads((tmp_path / "m.json").read_text())
    hits = sorted(s for s, r in m.items() if r["brake"]["track_ids"])
    assert hits == [f"s{i:03d}" for i in range(0, 24, 3)]
    assert all(m[s]["brake"]["windows"] for s in hits)


def test_gate_end_to_end_blocks_a_model_that_is_clearly_worse(data, tmp_path, capsys, monkeypatch):
    from scenario_miner import predict

    def stops_dead(s):  # predicts every car freezes where it is
        return np.repeat(s.focal.xy[49][None], 60, 0)
    monkeypatch.setitem(predict.MODELS, "stops_dead", stops_dead)
    code = gate.main([str(data), "--champion", "constant_velocity", "--candidate", "stops_dead",
                      "--cache", str(tmp_path / "c.json")])
    out = capsys.readouterr().out
    assert code == 1 and "BLOCKED" in out and "REGRESSION" in out
    assert json.loads((tmp_path / "c.json").read_text())["fingerprint"]["scenarios"]
    # the same comparison the other way round can't be called a regression
    assert gate.main([str(data), "--champion", "stops_dead", "--candidate", "constant_velocity",
                      "--cache", str(tmp_path / "c2.json")]) in (0, 2)


def test_gate_refuses_an_empty_folder(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert gate.main([str(tmp_path / "empty"), "--cache", str(tmp_path / "c.json")]) == 3
    assert "no scenarios" in capsys.readouterr().err


def test_gate_cache_is_rebuilt_when_a_slice_rule_changes(data, tmp_path, monkeypatch):
    a = gate.fingerprint(data, ["constant_velocity"])
    monkeypatch.setitem(gate.SLICES, "braking", {**gate.SLICES["braking"], "min_decel": 3.0})
    assert gate.fingerprint(data, ["constant_velocity"]) != a


def test_render_writes_a_gif_with_the_matched_track_highlighted(data, tmp_path):
    s = load_scenario(scenario_dirs(data)[0])
    sel = {"f": np.ones(110, bool)}
    imgs = render.frames(s, sel, size_px=120, step=20)
    p = render.save_gif(imgs, tmp_path / "x.gif")
    assert p.exists() and len(imgs) == 6
    match = np.array(imgs[0])
    assert ((match[..., 0] > 150) & (match[..., 1] < 80) & (match[..., 2] > 60)).any()  # crimson pixels


def test_cli_routes_to_each_command(data, tmp_path, capsys):
    assert cli.main(["--help"]) == 0
    assert cli.main(["nope"]) == 2
    q = [{"id": "f", "program": {"block": "moving", "of": {"block": "objects", "category": "focal"}}}]
    (tmp_path / "q.json").write_text(json.dumps(q))
    cli.main(["index", str(data), str(tmp_path / "q.json"), str(tmp_path / "m.json")])
    assert (tmp_path / "m.json").exists()


def test_engine_build_mine_merge_train_round_trip(data, tmp_path):
    pytest.importorskip("sklearn")
    from scenario_miner import engine
    engine.build(str(data), str(tmp_path / "pool.npz"))
    ids = engine.mine(str(tmp_path / "pool.npz"), "braking", str(tmp_path / "ids.txt"), str(tmp_path / "rnd.txt"))
    assert ids and len((tmp_path / "rnd.txt").read_text().split()) == len(ids)
    engine.merge(str(tmp_path / "pool.npz"), str(tmp_path / "pool.npz"), str(tmp_path / "ids.txt"), str(tmp_path / "m.npz"))
    d = np.load(tmp_path / "m.npz")
    assert len(d["X"]) > len(np.load(tmp_path / "pool.npz")["X"])
