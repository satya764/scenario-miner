import numpy as np
import pytest
from synth import T, braking_profile, scenario, track, two_lanes

from scenario_miner.geometry import LaneIndex
from scenario_miner.learned import examples, features, fit, predict_track
from scenario_miner.predict import constant_velocity

pytest.importorskip("sklearn")


def _rotate(xy, angle, shift):
    c, s = np.cos(angle), np.sin(angle)
    return xy @ np.array([[c, s], [-s, c]]) + shift


def test_features_do_not_depend_on_where_the_map_is_or_how_it_is_turned():
    xy = braking_profile(v0=12, decel=3, start_s=4)
    a = scenario(track("f", xy, category=3))
    b = scenario(track("f", _rotate(xy, 1.1, np.array([500.0, -300.0])), category=3))
    fa, _ = features(a, a.focal, LaneIndex({}))
    fb, _ = features(b, b.focal, LaneIndex({}))
    assert np.allclose(fa, fb, atol=1e-3)


class _Zero:
    """A 'net' that predicts no correction, so the output must equal constant velocity."""

    def predict(self, x):
        return np.zeros((len(x), 24))


class _Identity:
    def transform(self, x):
        return x

    def inverse_transform(self, x):
        return x


def test_zero_correction_is_exactly_constant_velocity_in_world_coordinates():
    xy = _rotate(np.stack([8 * T, 0 * T], 1), 2.3, np.array([40.0, 7.0]))
    s = scenario(track("f", xy, category=3))
    model = {"net": _Zero(), "sx": _Identity(), "sy": _Identity()}
    assert np.allclose(predict_track(s, s.focal, model), constant_velocity(s), atol=1e-6)


def test_net_learns_braking_that_constant_velocity_cannot_see():
    rng = np.random.default_rng(0)
    X, Y, test = [], [], []
    for k in range(300):
        v0, decel = rng.uniform(6, 16), rng.uniform(1.5, 4.0)
        xy = _rotate(braking_profile(v0=v0, decel=decel, start_s=3.5), rng.uniform(-3, 3), rng.uniform(-100, 100, 2))
        s = scenario(track("f", xy, category=3), lanes=None)
        if k < 250:
            x, y = examples(s)
            X += x
            Y += y
        else:
            test.append(s)
    model = fit(np.array(X), np.array(Y), hidden=(64,), max_iter=300)
    fde = lambda s, p: np.linalg.norm(p[-1] - s.focal.xy[-1])
    learned = np.mean([fde(s, predict_track(s, s.focal, model)) for s in test])
    cv = np.mean([fde(s, constant_velocity(s)) for s in test])
    assert learned < 0.5 * cv, (learned, cv)


def test_agents_that_never_move_are_not_training_examples():
    s = scenario(track("parked", np.tile([[3.0, 4.0]], (110, 1))), track("f", braking_profile(), category=3), lanes=two_lanes())
    X, Y = examples(s)
    assert len(X) == 1 and Y[0].shape == (24,)


def test_fallback_predicts_the_track_asked_about_not_the_focal_one():
    from scenario_miner.learned import predict_track
    other = np.full((110, 2), np.nan)
    other[49] = [500.0, 500.0]  # one observed point: no history, so no features
    s = scenario(track("f", braking_profile(), category=3), track("o", other))
    from scenario_miner.geometry import LaneIndex
    assert features(s, s.tracks["o"], LaneIndex({})) is None  # really takes the fallback path
    p = predict_track(s, s.tracks["o"], {"net": _Zero(), "sx": _Identity(), "sy": _Identity()})
    assert np.isfinite(p).all() and np.linalg.norm(p[0] - [500.0, 500.0]) < 2.0


def test_saved_model_is_plain_arrays_and_predicts_the_same(tmp_path):
    from scenario_miner.learned import load, save
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(300, 6)).astype(np.float32), rng.normal(size=(300, 24)).astype(np.float32)
    m = fit(X, Y, hidden=(16,), max_iter=20)
    save(m, tmp_path / "m.npz")
    np.load(tmp_path / "m.npz", allow_pickle=False)  # no pickled objects inside
    back = load(str(tmp_path / "m.npz"))
    a = m["sy"].inverse_transform(m["net"].predict(m["sx"].transform(X[:5])))
    b = back["sy"].inverse_transform(back["net"].predict(back["sx"].transform(X[:5])))
    assert np.allclose(a, b, atol=1e-5)


def test_pickle_files_are_refused(tmp_path):
    from scenario_miner.learned import load
    p = tmp_path / "m.pkl"
    p.write_bytes(b"not loaded")
    with pytest.raises(ValueError, match="only .npz"):
        load(str(p))


def test_old_models_keep_the_old_acceleration_input():
    """Fix #74 must not change what an already-saved model sees."""
    from synth import straight
    tr = track("1", straight(10.0))  # positions say 10 m/s throughout
    tr.velocity[:] = [12.0, 0.0]  # the reported velocity says 12 m/s
    s = scenario(tr, lanes=two_lanes())
    idx = LaneIndex(s.lanes)
    k = 2 * 20 + 1  # 20 history points, then speed, then acceleration
    mixed = features(s, tr, idx, accel_from="mixed")[0]
    reported = features(s, tr, idx, accel_from="reported")[0]
    assert mixed[k] == pytest.approx(2.0)  # 12 now minus 10 from positions: a made-up 2 m/s^2
    assert reported[k] == pytest.approx(0.0)
