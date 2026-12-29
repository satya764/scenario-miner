"""Export what the demo page needs, as small JSON files in docs/:

  docs/index.json        the 12 questions, their programs, a recorded LLM translation of a
                         held-out phrasing, precision from the labels, every matching scenario
  docs/s/<id8>.json      one scenario: map, every track, the matched tracks for each question,
                         and the focal track's 6 s forecasts (constant velocity, lane following,
                         the shipped learned model) next to what really happened

Coordinates are in decimetres relative to the scenario's centre, so they fit in small integers.

    python scripts/export_demo.py data/val [per_question]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from scenario_miner.data import OBSERVED_STEPS, load_scenario, scenario_dirs
from scenario_miner.evaluate import FINAL_LABELS, load_labels
from scenario_miner.functions import Context
from scenario_miner.learned import load, predict_track
from scenario_miner.predict import constant_velocity, lane_following
from scenario_miner.program import _eval

DOCS = Path("docs")
EVALS = Path("evals")
TYPES = ["vehicle", "pedestrian", "cyclist", "motorcyclist", "bus"]
MARGIN_M = 45.0


def q(a: np.ndarray, origin: np.ndarray) -> list[int]:
    """Decimetres from origin, flattened."""
    return np.round((np.asarray(a) - origin) * 10).astype(int).ravel().tolist()


def runs(mask: np.ndarray) -> list[list[int]]:
    """[[first, last], ...] step ranges where mask is true."""
    out, start = [], None
    for t, m in enumerate(mask):
        if m and start is None:
            start = t
        if not m and start is not None:
            out.append([start, t - 1])
            start = None
    if start is not None:
        out.append([start, len(mask) - 1])
    return out


def export_scenario(s, queries, model) -> dict:
    av = s.ego.xy[s.ego.valid]
    origin = np.round(av.mean(axis=0))
    lo, hi = av.min(axis=0) - MARGIN_M, av.max(axis=0) + MARGIN_M

    def near(pts):
        return bool(((pts >= lo) & (pts <= hi)).all(axis=1).any())

    tracks = []
    for tid, tr in s.tracks.items():
        if tid != "AV" and tr.object_type not in TYPES:
            continue
        idx = np.where(tr.valid)[0]
        if len(idx) == 0 or not near(tr.xy[idx]):
            continue
        a, b = int(idx[0]), int(idx[-1])
        xy = tr.xy[a:b + 1].copy()
        for k in range(1, len(xy)):  # short gaps: hold the last position
            if np.isnan(xy[k]).any():
                xy[k] = xy[k - 1]
        h = tr.heading[a:b + 1].copy()
        for k in range(1, len(h)):
            if np.isnan(h[k]):
                h[k] = h[k - 1]
        h = np.nan_to_num(h)
        tracks.append({"id": tid, "type": "av" if tid == "AV" else tr.object_type, "start": a,
                       "xy": q(xy, origin), "h": np.round(h * 100).astype(int).tolist()})
    matched = {}
    for qq in queries:
        ctx = Context(s, partners={})
        res = {t: m for t, m in _eval(qq["program"], ctx).items() if m.any()}
        if not res:
            continue
        when = np.any(list(res.values()), axis=0)  # the other road user only counts while the match holds
        other = {t: runs(m & when) for t, m in ctx.partners.items() if t not in res and (m & when).any()}
        matched[qq["id"]] = {"s": {t: runs(m) for t, m in res.items()}, "r": other}
    f = s.focal
    pred = None
    if not np.isnan(f.xy[OBSERVED_STEPS:]).any():
        gt = f.xy[OBSERVED_STEPS:]
        models = {"constant velocity": constant_velocity(s), "lane following": lane_following(s),
                  "learned": predict_track(s, f, model)}
        pred = {"focal": s.focal_id, "truth": q(gt, origin),
                "models": {k: {"xy": q(v, origin), "fde": round(float(np.linalg.norm(v[-1] - gt[-1])), 2)}
                           for k, v in models.items()}}
    return {
        "id": s.scenario_id, "city": s.city, "origin": origin.tolist(),
        "areas": [q(a, origin) for a in s.drivable_areas if near(a)],
        "crosswalks": [q(c.polygon, origin) for c in s.crosswalks if near(c.polygon)],
        "lanes": [q(l.centerline, origin) for l in s.lanes.values() if near(l.centerline)],
        "tracks": tracks, "matched": matched, "prediction": pred,
    }


def main(root: str, per_question: str = "8"):
    per_question = int(per_question)
    queries = json.loads((EVALS / "queries.json").read_text())
    matches = json.loads(Path("out/matches.json").read_text())
    labels = {}
    for f in FINAL_LABELS:
        labels.update(load_labels(EVALS / f))
    held = load_labels(EVALS / "labels_final_holdout.jsonl")
    llm = {t["query_id"]: t for t in json.loads((EVALS / "search_runs" / "qwen3-8b-holdout-after.json").read_text())["translations"]}
    dirs = {d.name: d for d in scenario_dirs(root)}

    index, wanted = [], {}
    for qq in queries:
        hits = sorted(((sid, r[qq["id"]]) for sid, r in matches.items() if r[qq["id"]]["track_ids"]), key=lambda x: x[0])
        def status(sid, qq=qq):
            a = labels.get((qq["id"], sid))
            return {"yes": "correct", "no": "wrong"}.get(a, "unchecked")
        checked = [h for h in hits if status(h[0]) != "unchecked"]
        rest = [h for h in hits if status(h[0]) == "unchecked"]
        # labelled matches first (correct before wrong), then unlabelled ones, so the list is honest
        shown = sorted(checked, key=lambda h: status(h[0]) != "correct")[:per_question - 2] + rest[:2]
        shown = shown[:per_question]
        tp = sum(1 for (qid, sid), a in held.items() if qid == qq["id"] and a == "yes" and matches[sid][qid]["track_ids"])
        fp = sum(1 for (qid, sid), a in held.items() if qid == qq["id"] and a == "no" and matches[sid][qid]["track_ids"])
        t = llm.get(qq["id"])
        index.append({
            "id": qq["id"], "text": qq["text"], "paraphrases": qq["paraphrases"], "program": qq["program"],
            "matches_total": len(hits), "held_out": [tp, tp + fp],
            "measured": qq["id"] in ("cyclist_near", "bus_near"),
            "llm": {"phrasing": t["phrasing"], "program": t["program"]} if t else None,
            "results": [{"id": sid, "start_s": m["start_s"], "end_s": m["end_s"], "status": status(sid)} for sid, m in shown],
        })
        for sid, _ in shown:
            wanted[sid] = True
    model = load("models/mlp.npz")
    out = DOCS / "s"
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for k, sid in enumerate(sorted(wanted), 1):
        data = export_scenario(load_scenario(dirs[sid]), queries, model)
        text = json.dumps(data, separators=(",", ":"))
        (out / f"{sid[:8]}.json").write_text(text)
        total += len(text)
        if k % 20 == 0:
            print(f"  {k}/{len(wanted)} scenarios", file=sys.stderr)
    (DOCS / "index.json").write_text(json.dumps({"questions": index, "scenarios": len(dirs)}, separators=(",", ":")))
    print(f"{len(wanted)} scenarios, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
