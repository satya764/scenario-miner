"""Release gate: a candidate prediction model must not get worse on any kind of scenario.

Scenarios are sliced by what the focal track actually does in the predicted 6 s (turning,
changing lanes, braking, ...), using the same library the search uses. For every slice the
gate compares candidate and champion on the same scenarios (paired), and blocks the release
if the candidate's final-position error is worse by more than `tolerance`, or its miss rate
(final error over 2 m) is worse by more than 2 points, each with a 95% bootstrap interval that
excludes "no change". A better overall average does not excuse a worse slice.

    python -m scenario_miner.gate data/val --champion constant_velocity --candidate lane_following
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import OBSERVED_STEPS, load_scenario, scenario_dirs
from .functions import Context
from .program import _eval, check
from .predict import MODELS, errors, get_model

F = {"block": "objects", "category": "focal"}
SLICES: dict[str, dict] = {
    "turning_left": {"block": "turning", "of": F, "direction": "left"},
    "turning_right": {"block": "turning", "of": F, "direction": "right"},
    "changing_lanes": {"block": "changing_lanes", "of": F},
    "braking": {"block": "braking", "of": F, "min_decel": 2.0},
    "accelerating": {"block": "accelerating", "of": F, "min_accel": 1.5},
    "at_intersection": {"block": "at_intersection", "of": F},
    "stopped_2s": {"block": "for_at_least", "of": {"block": "stationary", "of": F}, "seconds": 2.0},
    "pedestrian_nearby": {"block": "near", "of": F, "related": {"block": "objects", "category": "pedestrian"}, "max_dist": 15.0},
}


def slice_tags(s, ctx=None) -> list[str]:
    """Slices the focal track belongs to, judged on the future window only."""
    ctx = ctx or Context(s)
    tags = []
    for name, prog in SLICES.items():
        sel = _eval(prog, ctx)
        m = sel.get(s.focal_id)
        if m is not None and m[OBSERVED_STEPS:].any():
            tags.append(name)
    return tags


def _one(args):
    d, names = args
    s = load_scenario(d)
    if s.focal.object_type != "vehicle":
        return None
    errs = {}
    for name in names:
        model = get_model(name)
        e = errors(s, model(s))
        if e is None:
            return None
        errs[name] = e
    return {"scenario_id": s.scenario_id, "tags": slice_tags(s), "errors": errs}


def evaluate(root: str | Path, names=tuple(MODELS), workers: int | None = None) -> list[dict]:
    for p in SLICES.values():
        check(p)
    jobs = [(d, tuple(names)) for d in scenario_dirs(root)]
    with ProcessPoolExecutor(workers or os.cpu_count() or 2) as ex:
        return [r for r in ex.map(_one, jobs, chunksize=8) if r is not None]


def fingerprint(root, names) -> dict:
    """What a cached result depends on: the data folder and, for the learned model, its file."""
    import hashlib

    from .learned import DEFAULT_MODEL

    fp = {"root": str(Path(root).resolve()), "models": sorted(names)}
    for name in names:
        path = DEFAULT_MODEL if name == "learned_mlp" else Path(name[8:]) if name.startswith("learned:") else None
        if path is not None and path.exists():
            fp[name] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return fp


@dataclass
class SliceResult:
    name: str
    n: int
    champion_fde: float
    candidate_fde: float
    change_pct: float
    ci_low: float
    ci_high: float
    champion_miss: float
    candidate_miss: float
    regressed: bool
    why: str = ""


def paired_ci(diff: np.ndarray, rng: np.random.Generator, reps: int = 2000) -> tuple[float, float]:
    idx = rng.integers(0, len(diff), (reps, len(diff)))
    means = diff[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


MISS_TOLERANCE = 0.02  # a slice may lose at most 2 points of miss rate before it counts


# two-sided 95% t critical values by degrees of freedom (seeds on both sides minus 2)
_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}


def _group_ci(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, reps: int = 2000) -> tuple[float, float]:
    """95% interval of mean(b) - mean(a), where a and b are (scenarios, seeds) for two recipes.

    Two independent sources of noise, added: which scenarios were sampled (paired bootstrap of
    the seed-averaged per-scenario difference) and retraining (the spread of each side's
    per-seed means). With few seeds the seed part is uncertain itself, so the width uses a t
    value for ka + kb - 2 degrees of freedom instead of 1.96."""
    d = b.mean(1) - a.mean(1)
    idx = rng.integers(0, len(d), (reps, len(d)))
    var_scen = float(d[idx].mean(1).var(ddof=1))
    ka, kb = a.shape[1], b.shape[1]
    var_seed = (a.mean(0).var(ddof=1) / ka if ka > 1 else 0.0) + (b.mean(0).var(ddof=1) / kb if kb > 1 else 0.0)
    t = _T95.get(ka + kb - 2, 1.96)
    half = t * np.sqrt(var_scen + var_seed)
    return float(d.mean() - half), float(d.mean() + half)


def compare(results: list[dict], champion, candidate, tolerance: float = 0.05,
            min_n: int = 20, seed: int = 0, miss_tolerance: float = MISS_TOLERANCE) -> list[SliceResult]:
    """champion / candidate: one model name, or a list of names (seeds of one recipe)."""
    champs = [champion] if isinstance(champion, str) else list(champion)
    cands = [candidate] if isinstance(candidate, str) else list(candidate)
    grouped = len(champs) > 1 or len(cands) > 1
    rng = np.random.default_rng(seed)
    out = []
    for name in ["all", *SLICES]:
        rows = [r for r in results if name == "all" or name in r["tags"]]
        if len(rows) < min_n:
            continue
        get = lambda names, k: np.array([[r["errors"][m][k] for m in names] for r in rows])  # noqa: E731
        A, B, MA, MB = get(champs, "fde"), get(cands, "fde"), get(champs, "miss"), get(cands, "miss")
        a, b, ma, mb = A.mean(1), B.mean(1), MA.mean(1), MB.mean(1)
        if grouped:
            lo, hi = _group_ci(A, B, rng)
            mlo, _ = _group_ci(MA, MB, rng)
        else:
            lo, hi = paired_ci(b - a, rng)
            mlo, _ = paired_ci(mb - ma, rng)
        worse = b.mean() > a.mean() * (1 + tolerance) and lo > 0
        worse_miss = mb.mean() > ma.mean() + miss_tolerance and mlo > 0
        out.append(SliceResult(
            name, len(rows), float(a.mean()), float(b.mean()), float(100 * (b.mean() / a.mean() - 1)), lo, hi,
            float(ma.mean()), float(mb.mean()), bool(worse or worse_miss),
            "error" if worse else "miss rate" if worse_miss else ""))
    return out


def report(rows: list[SliceResult], champion: str, candidate: str) -> str:
    lines = [f"Release gate: {candidate} (candidate) vs {champion} (champion), final-position error at 6 s",
             f"{'slice':18s} {'n':>5s} {'champion':>9s} {'candidate':>9s} {'change':>8s}  95% CI of diff (m)   miss rate      verdict"]
    for r in rows:
        verdict = f"REGRESSION ({r.why})" if r.regressed else "ok"
        lines.append(f"{r.name:18s} {r.n:5d} {r.champion_fde:8.2f}m {r.candidate_fde:8.2f}m {r.change_pct:+7.1f}%  "
                     f"[{r.ci_low:+6.2f}, {r.ci_high:+6.2f}]   {r.champion_miss:4.0%} -> {r.candidate_miss:4.0%}   {verdict}")
    blocked = [r.name for r in rows if r.regressed]
    lines.append("BLOCKED: worse on " + ", ".join(blocked) if blocked else "PASSED: no slice is worse")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--champion", default="constant_velocity",
                    help=f"one of {sorted(MODELS)} or learned:<path>; comma-separate several seeds of one recipe")
    ap.add_argument("--candidate", default="lane_following",
                    help=f"one of {sorted(MODELS)} or learned:<path>; comma-separate several seeds of one recipe")
    ap.add_argument("--cache", default="out/predictions.json")
    ap.add_argument("--tolerance", type=float, default=0.05)
    a = ap.parse_args(argv)
    champs, cands = a.champion.split(","), a.candidate.split(",")
    for name in champs + cands:
        get_model(name)  # fail now on a typo, not inside every worker
    cache = Path(a.cache)
    names = sorted(set(champs + cands))
    fp = fingerprint(a.root, names)
    cached = json.loads(cache.read_text()) if cache.exists() else {}
    if isinstance(cached, dict) and cached.get("fingerprint") == fp:
        results = cached["results"]
    else:  # data, models or the learned model's weights changed: recompute
        results = evaluate(a.root, names)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"fingerprint": fp, "results": results}))
    rows = compare(results, champs if len(champs) > 1 else champs[0], cands if len(cands) > 1 else cands[0], a.tolerance)
    print(report(rows, a.champion, a.candidate))
    return 1 if any(r.regressed for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
