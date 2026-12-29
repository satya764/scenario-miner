"""Contact sheets for labelling from still images: each panel shows every road user's whole
11 s path (faint = early, solid = late, arrowhead = where it ends), the AV's route with a dot
each second, and the AV's speed over time. No match information is drawn.

    python scripts/judge_sheets.py data/val labeling/items.json out/judge/
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from scenario_miner.data import HZ, NUM_STEPS, TRUSTED_VELOCITY_END, load_scenario, scenario_dirs  # noqa: E402

COL = {"vehicle": "#495057", "pedestrian": "#2b8a3e", "cyclist": "#ae3ec9", "motorcyclist": "#ae3ec9", "bus": "#e8590c"}


def panel(ax, s, label):
    e = s.ego
    pts = e.xy[e.valid]
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2
    zoom = bool(os.environ.get("ZOOM"))  # tighter view and darker lane lines, for lane changes and cut-ins
    half = max(18.0, (hi - lo).max() / 2 + 8) if zoom else max(35.0, (hi - lo).max() / 2 + 22)
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for a in s.drivable_areas:
        ax.add_patch(Polygon(a, closed=True, fc="#eef0f2", ec="none", zorder=0))
    for cw in s.crosswalks:
        ax.add_patch(Polygon(cw.polygon, closed=True, fc="#ffd8a8", ec="none", zorder=1))
    for lane in s.lanes.values():
        ax.plot(*lane.centerline.T, color="#868e96" if zoom else "#ced4da", lw=1.0 if zoom else 0.6, zorder=1)
    t = np.arange(NUM_STEPS)
    for tid, tr in s.tracks.items():
        if tid == "AV" or tr.object_type not in COL or tr.valid.sum() < 3:
            continue
        m = tr.valid
        xy = tr.xy[m]
        if np.hypot(*(xy - c).T).min() > half * 1.5:
            continue
        alpha = 0.15 + 0.85 * t[m] / (NUM_STEPS - 1)
        size = 14 if tr.object_type == "pedestrian" else 6
        ax.scatter(xy[:, 0], xy[:, 1], s=size, c=[COL[tr.object_type]] * len(xy), alpha=alpha, lw=0, zorder=3)
        if len(xy) > 3 and np.linalg.norm(xy[-1] - xy[-4]) > 0.3:
            ax.annotate("", xy=xy[-1], xytext=xy[-4], arrowprops=dict(arrowstyle="-|>", color=COL[tr.object_type], lw=1.2), zorder=4)
    ax.plot(*pts.T, color="#1f5fbf", lw=2.2, zorder=5)
    for k in range(0, NUM_STEPS, HZ):
        if e.valid[k]:
            ax.plot(*e.xy[k], "o", ms=4 if k else 6, color="#1f5fbf", zorder=6)
            if k in (0, 50, 100):
                ax.text(e.xy[k][0], e.xy[k][1] + 2.5, f"{k // HZ}s", fontsize=7, color="#1f5fbf", ha="center", zorder=7)
    ax.annotate("", xy=pts[-1], xytext=pts[-5], arrowprops=dict(arrowstyle="-|>", color="#1f5fbf", lw=2), zorder=6)
    ax.set_title(label, fontsize=8, loc="left")
    ins = ax.inset_axes([0.62, 0.02, 0.36, 0.2])
    sp = e.speed.copy()
    ins.plot(t[:TRUSTED_VELOCITY_END] / HZ, sp[:TRUSTED_VELOCITY_END], color="#1f5fbf", lw=1.2)
    ins.set_xlim(0, 11)
    ins.set_ylim(0, max(5, np.nanmax(sp) * 1.15))
    ins.tick_params(labelsize=6, length=2)
    ins.set_title("AV speed m/s", fontsize=6, pad=1)
    ins.patch.set_alpha(0.85)


def main(root, items_path, out_dir, only=None):
    items = json.loads(Path(items_path).read_text())
    if only:
        items = [i for i in items if i["query_id"] in only.split(",")]
    dirs = {d.name: d for d in scenario_dirs(root)}
    by_q = defaultdict(list)
    for it in items:
        by_q[it["query_id"]].append(it)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for qid, its in by_q.items():
        its = sorted(its, key=lambda x: x["scenario_id"])  # not the match order
        for page in range(0, len(its), 4):
            chunk = its[page:page + 4]
            fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=90)
            for k, ax in enumerate(axes.flat):
                if k >= len(chunk):
                    ax.axis("off")
                    continue
                it = chunk[k]
                panel(ax, load_scenario(dirs[it["scenario_id"]]), f"[{page + k + 1}] {it['scenario_id'][:8]}")
            fig.suptitle(chunk[0]["question"] + "?", fontsize=11)
            fig.tight_layout()
            name = f"{qid}_{page // 4 + 1}.png"
            fig.savefig(out / name)
            plt.close(fig)
            index.append({"sheet": name, "query_id": qid, "scenario_ids": [c["scenario_id"] for c in chunk]})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(len(index), "sheets")


if __name__ == "__main__":
    main(*sys.argv[1:])
