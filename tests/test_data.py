"""Loader behaviour that the scenario blocks depend on."""

import numpy as np
import pandas as pd

from scenario_miner.data import NUM_STEPS, load_scenario


def write_scenario(tmp_path, speeds_at_ends_zero=True):
    sid = "test-scenario"
    d = tmp_path / sid
    d.mkdir()
    rows = []
    for t in range(NUM_STEPS):
        v = 10.0
        # Real AV2 files report 0 m/s at the first or last frame of many tracks even when the
        # positions show the track moving: the tracker has no estimate there yet / any more.
        if speeds_at_ends_zero and t in (0, NUM_STEPS - 1):
            v = 0.0
        if speeds_at_ends_zero and t == NUM_STEPS - 3:
            v = 0.0  # and in the last half second of a scenario
        rows.append(dict(observed=t < 50, track_id="AV", object_type="vehicle", object_category=1, timestep=t,
                         position_x=t * 1.0, position_y=0.0, heading=0.0, velocity_x=v, velocity_y=0.0,
                         scenario_id=sid, start_timestamp=0.0, end_timestamp=1.0, num_timestamps=NUM_STEPS,
                         focal_track_id="AV", city="test"))
    pd.DataFrame(rows).to_parquet(d / f"scenario_{sid}.parquet")
    (d / f"log_map_archive_{sid}.json").write_text('{"drivable_areas": {}, "lane_segments": {}, "pedestrian_crossings": {}}')
    return d


def test_velocity_at_track_ends_is_not_trusted(tmp_path):
    s = load_scenario(write_scenario(tmp_path))
    sp = s.ego.speed
    assert np.isnan(sp[0]) and np.isnan(sp[-5:]).all()
    assert np.allclose(sp[1:-5], 10.0)
    assert s.ego.valid.all()  # positions are kept
