"""Build the static demo page in docs/: one labelled, correctly matched clip per question, the
matched tracks highlighted, plus the numbers from evals/. GitHub Pages serves docs/ as-is.

    python scripts/make_demo.py data/val

Clips are only taken from clips a label says contain the event and the reference program
matched (true positives), held-out labels first. One known false match (jaywalking in a parking
lot) is shown as well, because it is the most common way the search is wrong.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scenario_miner.data import load_scenario, scenario_dirs
from scenario_miner.evaluate import FINAL_LABELS, load_labels
from scenario_miner.functions import Context
from scenario_miner.program import _eval
from scenario_miner.render import frames, save_gif

EVALS = Path("evals")
DOCS = Path("docs")
FALSE_MATCH = ("jaywalking", "0a9b90a9")  # pedestrians in a parking lot, which the map calls road


def main(root: str):
    queries = json.loads((EVALS / "queries.json").read_text())
    matches = json.loads(Path("out/matches.json").read_text())
    dirs = {d.name: d for d in scenario_dirs(root)}
    held = load_labels(EVALS / "labels_final_holdout.jsonl")
    labels = {}
    for f in FINAL_LABELS:
        labels.update(load_labels(EVALS / f))
    items = []
    for q in queries:
        def tp(lbl):
            return sorted(s for (qid, s), a in lbl.items()
                          if qid == q["id"] and a == "yes" and matches.get(s, {}).get(q["id"], {}).get("track_ids"))
        pick = (tp(held) or tp(labels))[:1]
        for sid in pick:
            items.append((q, sid, True))
    fq, prefix = FALSE_MATCH
    q = next(q for q in queries if q["id"] == fq)
    sid = next(s for s in dirs if s.startswith(prefix))
    items.append((q, sid, False))

    out = []
    for q, sid, correct in items:
        s = load_scenario(dirs[sid])
        sel = {t: m for t, m in _eval(q["program"], Context(s)).items() if m.any()}
        name = f"{q['id']}{'' if correct else '_false'}.gif"
        # the false match happens away from the AV, so follow one of the matched pedestrians
        center = "AV" if correct else sorted(sel)[0]
        save_gif(frames(s, sel, size_px=440, step=2, center_on=center), DOCS / "clips" / name, fps=5)
        m = matches[sid][q["id"]]
        out.append({"id": q["id"], "text": q["text"], "paraphrases": q["paraphrases"], "scenario": sid,
                    "clip": f"clips/{name}", "correct": correct,
                    "start_s": m["start_s"], "end_s": m["end_s"], "n_tracks": len(m["track_ids"])})
        print(f"{name}: {sid[:8]} {m['start_s']:.1f}-{m['end_s']:.1f}s")
    # precision per question from the same labels and matches the README uses
    for c in out:
        for name, lbl in (("held_out", held), ("all", labels)):
            tp = fp = 0
            for (qid, sid), a in lbl.items():
                if qid == c["id"] and a in ("yes", "no") and matches.get(sid, {}).get(qid, {}).get("track_ids"):
                    tp += a == "yes"
                    fp += a == "no"
            c[f"precision_{name}"] = [tp, tp + fp]
    (DOCS / "data.js").write_text("window.DEMO = " + json.dumps(out, indent=1) + ";\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
