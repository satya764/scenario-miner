"""Bird's-eye-view clips of a scenario: road, lanes, crosswalks, every track, with the tracks a
query matched highlighted while they match. Used for labelling, the README and the demo page."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

from .data import HZ, NUM_STEPS, Scenario  # noqa: E402

COLORS = {
    "ego": "#1f5fbf", "match": "#c2255c", "vehicle": "#7a7f87", "pedestrian": "#2b8a3e",
    "cyclist": "#ae3ec9", "motorcyclist": "#ae3ec9", "bus": "#e8a317",
}
ROAD, LANE, CROSSWALK, BG = "#e9ecef", "#ced4da", "#ffe8cc", "#ffffff"
SIZES = {"vehicle": (4.5, 1.9), "bus": (11.0, 2.6), "motorcyclist": (2.2, 0.8), "cyclist": (1.8, 0.7)}
SHOWN = {"vehicle", "pedestrian", "cyclist", "motorcyclist", "bus"}


def _box(x, y, h, length, width):
    c, s = np.cos(h), np.sin(h)
    pts = np.array([[length / 2, width / 2], [length / 2, -width / 2], [-length / 2, -width / 2], [-length / 2, width / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + [x, y]


def _fixed_view(track_xy: np.ndarray, min_view_m: float, margin_m: float = 18.0):
    """A fixed square window that holds the whole route of the centre track."""
    pts = track_xy[~np.isnan(track_xy[:, 0])]
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2
    half = max(min_view_m / 2, (hi - lo).max() / 2 + margin_m)
    return c, half


def frames(s: Scenario, matched: dict[str, np.ndarray] | None = None, view_m: float = 70.0,
           center_on: str = "AV", size_px: int = 480, step: int = 2, title: str = "",
           follow: bool = False) -> list[Image.Image]:
    """One image per `step` timesteps. By default the camera is fixed on the whole route of the
    centre track (turns and lane changes read as a shape); follow=True keeps it centred instead."""
    matched = matched or {}
    center = s.tracks[center_on]
    c_fixed, half = _fixed_view(center.xy, view_m)
    fig = plt.figure(figsize=(size_px / 100, size_px / 100), dpi=100)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    out = []
    for t in range(0, NUM_STEPS, step):
        ax.clear()
        ax.set_facecolor(BG)
        if follow:
            c = center.xy[t] if center.valid[t] else np.nanmean(center.xy, axis=0)
            half = view_m / 2
        else:
            c = c_fixed
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal")
        ax.axis("off")
        for a in s.drivable_areas:
            ax.add_patch(Polygon(a, closed=True, fc=ROAD, ec="none", zorder=0))
        for cw in s.crosswalks:
            ax.add_patch(Polygon(cw.polygon, closed=True, fc=CROSSWALK, ec="none", zorder=1))
        for lane in s.lanes.values():
            ax.plot(lane.centerline[:, 0], lane.centerline[:, 1], color=LANE, lw=0.8, zorder=2)
        route = center.xy[center.valid]
        ax.plot(route[:, 0], route[:, 1], color=COLORS["ego"], lw=1.0, ls=(0, (2, 3)), alpha=0.6, zorder=2.5)
        for tid, tr in s.tracks.items():
            if not tr.valid[t] or (tr.object_type not in SHOWN and tid != "AV"):
                continue
            is_match = tid in matched and matched[tid][t]
            color = COLORS["match"] if is_match else COLORS["ego"] if tid == "AV" else COLORS.get(tr.object_type, "#adb5bd")
            past = tr.xy[max(0, t - 20):t + 1]
            ax.plot(past[:, 0], past[:, 1], color=color, lw=1.2, alpha=0.5, zorder=3)
            x, y = tr.xy[t]
            if tr.object_type == "pedestrian":
                ax.add_patch(plt.Circle((x, y), 0.6 if not is_match else 0.9, color=color, zorder=4))
            else:
                h = tr.heading[t] if not np.isnan(tr.heading[t]) else 0.0
                ln, w = SIZES.get(tr.object_type, (4.5, 1.9))
                ax.add_patch(Polygon(_box(x, y, h, ln, w), closed=True, fc=color, ec="white", lw=0.6, zorder=4))
                # nose mark: a white stripe across the front, so you can see which way it faces
                nose = _box(x + np.cos(h) * ln * 0.38, y + np.sin(h) * ln * 0.38, h, ln * 0.12, w * 0.8)
                ax.add_patch(Polygon(nose, closed=True, fc="white", ec="none", zorder=5))
                if tr.object_type == "bus":
                    ax.text(x, y + w + 1.2, "BUS", ha="center", va="bottom", fontsize=8, weight="bold",
                            color="#9c6500", zorder=6)
                if tid == "AV":
                    ax.text(x, y + w + 1.2, "AV", ha="center", va="bottom", fontsize=9, weight="bold",
                            color=COLORS["ego"], zorder=6)
        ax.text(0.02, 0.97, f"{title}  {t / HZ:4.1f} s of 11", transform=ax.transAxes, fontsize=9, va="top",
                family="DejaVu Sans", color="#212529")
        ax.plot([0.02, 0.02 + 0.3 * t / (NUM_STEPS - 1)], [0.925, 0.925], transform=ax.transAxes,
                color="#212529", lw=3, solid_capstyle="butt")
        fig.canvas.draw()
        rgba = fig.canvas.buffer_rgba()  # type: ignore[attr-defined]
        out.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), rgba).convert("RGB"))
    plt.close(fig)
    return out


def save_gif(images: list[Image.Image], path: str | Path, fps: int = 5) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pal = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=64) for im in images]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=False)
    return path


def save_still(images: list[Image.Image], path: str | Path, at: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[len(images) // 2 if at is None else at].save(path)
    return path
