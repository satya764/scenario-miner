"""Re-run the data-quality checks quoted in the README, straight from the parquet files.

    python scripts/data_quality.py data/val [n_scenarios]

1. Over the last 0.5 s of a track, speed from positions vs the reported speed, by step.
2. Cars at steady speed: first and last frame's distance vs what the reported speed implies.
3. Where the scored 6 s endpoint sits vs where the reported speed puts the car.
4. How often reported speed is 0 at a moving track's first or last frame.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from scenario_miner.data import scenario_dirs


def tracks(dirs):
    for d in dirs:
        df = pd.read_parquet(next(d.glob("*.parquet")))
        focal = df.focal_track_id.iloc[0]
        for tid, g in df.groupby("track_id"):
            g = g.sort_values("timestep")
            t = g.timestep.values
            if len(t) < 20 or not (np.diff(t) == 1).all():
                continue
            yield (tid, tid == focal, g.object_type.iloc[0], t,
                   g[["position_x", "position_y"]].values, np.hypot(g.velocity_x.values, g.velocity_y.values))


def main(root, n="400"):
    dirs = scenario_dirs(root)
    sub = dirs[:int(n)]
    end_ratio = {k: [] for k in range(-15, 0)}
    steady_first, steady_last, zero_first, zero_last = [], [], [], []
    for _tid, _focal, _typ, t, xy, v in tracks(sub):
        fd = np.r_[np.nan, np.linalg.norm(np.diff(xy, axis=0), axis=1) * 10]  # speed from positions
        if t[-1] == 109 and len(t) >= 30 and np.nanmean(v[-20:-5]) >= 3:
            for k in range(-15, 0):
                end_ratio[k].append(fd[k] / v[k])
        if len(t) >= 40:
            ref = v[10:20].mean()
            if ref >= 3 and np.std(v[10:20]) / ref <= 0.05:
                steady_first.append(fd[1] / ref)
            ref = v[-20:-10].mean()
            if ref >= 3 and np.std(v[-20:-10]) / ref <= 0.05:
                steady_last.append(fd[-1] / ref)
        if np.nanmean(fd[2:7]) > 2:
            zero_first.append(v[0] < 0.05)
        if t[-1] < 109 and np.nanmean(fd[-6:-1]) > 2:
            zero_last.append(v[-1] < 0.05)
    print(f"1. last 0.5 s, speed from positions / reported speed (median over {len(end_ratio[-1])} moving tracks "
          f"in {len(sub)} scenarios):")
    print("   " + " ".join(f"{k}:{np.nanmedian(end_ratio[k]):.2f}" for k in range(-15, 0)))
    print(f"2. steady-speed cars, frame distance / reported speed: first frame {np.median(steady_first):.2f} "
          f"(n={len(steady_first)}), last frame {np.median(steady_last):.2f} (n={len(steady_last)})")

    short = []
    for d in dirs:
        df = pd.read_parquet(next(d.glob("*.parquet")))
        g = df[df.track_id == df.focal_track_id.iloc[0]].sort_values("timestep")
        if len(g) != 110 or g.object_type.iloc[0] != "vehicle":
            continue
        xy = g[["position_x", "position_y"]].values
        v = np.hypot(g.velocity_x.values, g.velocity_y.values)
        if v[95:105].mean() < 3:
            continue
        short.append(v[104] * 0.5 - np.linalg.norm(np.diff(xy, axis=0), axis=1)[104:109].sum())
    print(f"3. scored endpoint vs reported speed over the last 0.5 s: median {np.median(short):.2f} m short "
          f"(IQR {np.percentile(short, 25):.2f}-{np.percentile(short, 75):.2f}), {len(short)} moving focal vehicles, all of {root}")
    print(f"4. reported speed 0 at the first frame of a moving track: {np.mean(zero_first):.0%} (n={len(zero_first)}); "
          f"at the last frame of a track ending mid-scenario: {np.mean(zero_last):.0%} (n={len(zero_last)})")


if __name__ == "__main__":
    main(*sys.argv[1:])
