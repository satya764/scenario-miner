import numpy as np
import pytest

torch = pytest.importorskip("torch")

from synth import braking_profile, scenario, straight, track  # noqa: E402

from scenario_miner import multipath as mp  # noqa: E402


def test_two_possible_futures_get_two_paths_not_their_average(tmp_path):
    # identical inputs, but half the agents go straight and half veer 6 m left
    n = 1200
    rng = np.random.default_rng(0)
    X = np.tile(rng.normal(size=(1, 349)).astype(np.float32), (n, 1)) + rng.normal(0, 0.01, (n, 349)).astype(np.float32)
    left = np.arange(n) % 2 == 1
    Y = np.zeros((n, 12, 2), np.float32)
    Y[left, :, 1] = np.linspace(0.5, 6.0, 12)
    np.savez(tmp_path / "d.npz", X=X, Y=Y.reshape(n, -1), scenario=np.array([f"s{i // 4}" for i in range(n)]),
             drop=np.array([], dtype=str), n_scenarios=n // 4)
    mp.train(str(tmp_path / "d.npz"), str(tmp_path / "m.npz"), seed=0, epochs=40, patience=8)
    m = mp.load(str(tmp_path / "m.npz"))
    out = m["net"](torch.tensor(((X[:1] - m["mx"]) / m["sx"]), dtype=torch.float32))
    paths, logits, _ = mp._split(out)
    ends = paths[0, :, -1, 1].detach().numpy() * m["sy"]
    assert ends.min() < 1.0 and ends.max() > 5.0, ends  # one path for each future, not one in between
    np.load(tmp_path / "m.npz", allow_pickle=False)  # weights only, no pickle


def test_features_are_the_same_wherever_the_scene_is_and_however_it_is_turned():
    def turn(xy, a, shift):
        c, s = np.cos(a), np.sin(a)
        return xy @ np.array([[c, s], [-s, c]]) + shift
    xy = braking_profile(v0=12, decel=2, start_s=4)
    other = straight(y=3.5)
    a = scenario(track("AV", other), track("f", xy, category=3), focal="f")
    b = scenario(track("AV", turn(other, 0.7, np.array([300.0, -40.0]))), track("f", turn(xy, 0.7, np.array([300.0, -40.0])), category=3), focal="f")
    fa, _ = mp.Featurizer(a)(a.focal)
    fb, _ = mp.Featurizer(b)(b.focal)
    assert np.allclose(fa, fb, atol=1e-3)


def test_lane_branches_cover_straight_left_and_right():
    from scenario_miner.data import Lane
    xs = np.linspace(0, 50, 20)
    lanes = {1: Lane(1, np.stack([xs, 0 * xs], 1), False, "VEHICLE", None, None, [2, 3, 4], []),
             2: Lane(2, np.stack([50 + xs, 0 * xs], 1), True, "VEHICLE", None, None, [], [1]),
             3: Lane(3, np.stack([50 + xs * 0.1, xs], 1), True, "VEHICLE", None, None, [], [1]),
             4: Lane(4, np.stack([50 + xs * 0.1, -xs], 1), True, "VEHICLE", None, None, [], [1])}
    s = scenario(track("AV", straight()), lanes=lanes)
    br = mp._branches(s, 1, np.array([10.0, 0.0]))
    ends = sorted(round(float(p[-1, 1])) for p in br)
    assert len(br) == 3 and ends[0] < -40 and ends[-1] > 40
