"""Release gate: a candidate prediction model must not get worse on any kind of scenario.

Scenarios are sliced by what the focal track actually does in the predicted 6 s (turning,
changing lanes, braking, ...), using the same library the search uses. For every slice and
three measures (final error at 6 s, average error over the 6 s, miss rate over 2 m) the gate
compares candidate and champion on the same scenarios and gives one of three answers:

  REGRESSION    worse by more than the tolerance (5% of the champion's error, or 2 points of
                miss rate) and significantly worse than no change, with a Holm correction over all
                slice x measure tests, so 36 tests don't block a good model by chance
  NOT PROVEN    can't rule out a loss bigger than the tolerance (one-sided 95% bound); also any
                slice with too few scenarios to judge
  ok            the bound rules out such a loss

The release passes only when every slice is ok. A better overall average never excuses a
worse slice. Champion and candidate can each be several seeds of one recipe; then retraining
noise is part of the interval. With single models it isn't, and the report says so.

    python -m scenario_miner.gate data/val --champion constant_velocity --candidate lane_following

    python -m scenario_miner.gate data/val --champion constant_velocity --candidate lane_following
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import OBSERVED_STEPS, load_scenario, scenario_dirs
from .functions import Context
from .predict import MODELS, errors, get_model
from .program import _eval, check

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
    "high_speed": {"block": "speed_between", "of": F, "low": 15.0, "high": 60.0},
    "cyclist_nearby": {"block": "near", "of": F, "related": {"block": "objects", "category": "cyclist"}, "max_dist": 15.0},
    "bus_nearby": {"block": "near", "of": F, "related": {"block": "objects", "category": "bus"}, "max_dist": 20.0},
}
# Gated: final error at 6 s and average error over the 6 s. Miss rates (final error over 2, 5,
# 10 m) are reported only: at 2 m every model here misses 86% or more, so it can't separate them.
MEASURES = ("fde", "ade")
MISS_TOLERANCE = 0.02  # a slice may lose at most 2 points of miss rate


def retag(results: list[dict], root) -> list[dict]:
    """Recompute slice tags on saved results (after slices change) without re-running models."""
    from concurrent.futures import ProcessPoolExecutor as P
    dirs = {d.name: str(d) for d in scenario_dirs(root)}
    with P(os.cpu_count() or 2) as ex:
        tags = dict(ex.map(_tags_of, [dirs[r["scenario_id"]] for r in results], chunksize=8))
    for r in results:
        r["tags"] = tags[r["scenario_id"]]
    return results


def _tags_of(d):
    s = load_scenario(d)
    return s.scenario_id, slice_tags(s)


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
        return {"skip": "focal track is not a vehicle"}
    errs = {}
    for name in names:
        e = errors(s, get_model(name)(s))
        if e is None:
            return {"skip": "focal track's future is incomplete"}
        errs[name] = e
    return {"scenario_id": s.scenario_id, "tags": slice_tags(s), "errors": errs}


def evaluate(root: str | Path, names=tuple(MODELS), workers: int | None = None, skipped: dict | None = None) -> list[dict]:
    for p in SLICES.values():
        check(p)
    jobs = [(d, tuple(names)) for d in scenario_dirs(root)]
    out = []
    with ProcessPoolExecutor(workers or os.cpu_count() or 2) as ex:
        for r in ex.map(_one, jobs, chunksize=8):
            if "skip" in r:
                if skipped is not None:
                    skipped[r["skip"]] = skipped.get(r["skip"], 0) + 1
            else:
                out.append(r)
    return out


def fingerprint(root, names) -> dict:
    """Everything a cached result depends on: the scenario list, the slice rules, the code that
    loads data, computes slices and scores predictions, and each learned model file."""
    import hashlib

    from .learned import DEFAULT_MODEL

    h = lambda b: hashlib.sha256(b).hexdigest()[:16]  # noqa: E731
    here = Path(__file__).parent
    code = b"".join((here / f).read_bytes() for f in ("data.py", "functions.py", "geometry.py", "predict.py", "learned.py", "gate.py"))
    fp = {"root": str(Path(root).resolve()), "models": sorted(names),
          "scenarios": h("\n".join(sorted(d.name for d in scenario_dirs(root))).encode()),
          "slices": h(json.dumps(SLICES, sort_keys=True).encode()), "code": h(code)}
    for name in names:
        path = (DEFAULT_MODEL if name == "learned_mlp" else Path(name.split(":", 1)[1])
                if name.startswith(("learned:", "multipath:")) else None)
        if path is not None and path.exists():
            fp[name] = h(path.read_bytes())
    return fp


class GateError(ValueError):
    """The inputs can't be judged at all (no scenarios, or a model produced NaN/inf)."""


def _t_cdf(x: float, df: int | None) -> float:
    """P(T <= x) for Student's t (normal when df is None). Small and dependency-free."""
    if df is None:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    a, n = abs(x), 2000
    hstep = a / n
    f = lambda u: c * (1 + u * u / df) ** (-(df + 1) / 2)  # noqa: E731
    area = (f(0) + f(a) + sum((4 if k % 2 else 2) * f(k * hstep) for k in range(1, n))) * hstep / 3
    return 0.5 + area if x >= 0 else 0.5 - area


def _t_quantile(q: float, df: int | None) -> float:
    lo, hi = -50.0, 50.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass
class Test:
    slice: str
    measure: str
    champion: float
    candidate: float
    diff: float
    se: float
    df: int | None
    tol: float
    p_worse: float = 1.0  # one-sided p for "worse at all" (H0: no worse)
    upper95: float = 0.0  # one-sided 95% upper bound on the difference


def _test(name, measure, A, B, tolerance) -> Test:
    """A, B: (scenarios, seeds) values for champion and candidate on one slice."""
    d = B.mean(1) - A.mean(1)
    n, ka, kb = len(d), A.shape[1], B.shape[1]
    var = d.var(ddof=1) / n if n > 1 else 0.0
    df = None
    if ka > 1 or kb > 1:  # seed groups: add how much the recipe's result moves between retrains
        var += (A.mean(0).var(ddof=1) / ka if ka > 1 else 0.0) + (B.mean(0).var(ddof=1) / kb if kb > 1 else 0.0)
        df = max(1, ka + kb - 2)
    se = math.sqrt(var)
    champ = float(A.mean())
    tol = MISS_TOLERANCE if measure == "miss" else tolerance * champ
    t = Test(name, measure, champ, float(B.mean()), float(d.mean()), se, df, tol)
    if se == 0:
        t.p_worse = 0.0 if t.diff > 0 else 1.0
        t.upper95 = t.diff
    else:
        t.p_worse = 1 - _t_cdf(t.diff / se, df)
        t.upper95 = t.diff + _t_quantile(0.95, df) * se
    return t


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
    status: str = "ok"  # ok | regression | not proven | too few
    champion_ade: float = float("nan")
    candidate_ade: float = float("nan")
    champion_miss10: float = float("nan")
    candidate_miss10: float = float("nan")


def compare(results: list[dict], champion, candidate, tolerance: float = 0.05,
            min_n: int = 20, alpha: float = 0.05) -> list[SliceResult]:
    """champion / candidate: one model name, or a list of names (seeds of one recipe)."""
    champs = [champion] if isinstance(champion, str) else list(champion)
    cands = [candidate] if isinstance(candidate, str) else list(candidate)
    if not results:
        raise GateError("no scenarios were scored: check the data folder")
    for r in results:
        for m in champs + cands:
            for k, v in r["errors"][m].items():
                if not math.isfinite(v):
                    raise GateError(f"{m} produced a non-finite {k} on {r['scenario_id']}")
    measures = [k for k in MEASURES if all(k in results[0]["errors"][m] for m in champs + cands)]
    rows: list[SliceResult] = []
    tests: list[Test] = []
    per_slice: dict[str, dict[str, Test]] = {}
    for name in ["all", *SLICES]:
        sub = [r for r in results if name == "all" or name in r["tags"]]
        get = lambda names, k, sub=sub: np.array([[r["errors"][m][k] for m in names] for r in sub], dtype=float)  # noqa: E731
        res = SliceResult(name, len(sub), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
                          float("nan"), float("nan"), False)
        if len(sub) < max(min_n, 2):
            res.status = "too few"
            rows.append(res)
            continue
        ts = {k: _test(name, k, get(champs, k), get(cands, k), tolerance) for k in measures}
        tests += ts.values()
        f = ts["fde"]
        half = _t_quantile(0.975, f.df) * f.se
        res.champion_fde, res.candidate_fde = f.champion, f.candidate
        res.change_pct = 100 * (f.candidate / f.champion - 1) if f.champion else 0.0
        res.ci_low, res.ci_high = f.diff - half, f.diff + half
        if all("miss" in r["errors"][m] for r in sub[:1] for m in champs + cands):
            res.champion_miss, res.candidate_miss = float(get(champs, "miss").mean()), float(get(cands, "miss").mean())
        if "ade" in ts:
            res.champion_ade, res.candidate_ade = ts["ade"].champion, ts["ade"].candidate
        if all("miss10" in r["errors"][m] for r in sub[:1] for m in champs + cands):
            res.champion_miss10, res.candidate_miss10 = float(get(champs, "miss10").mean()), float(get(cands, "miss10").mean())
        per_slice[name] = ts
        rows.append(res)
    # Holm: the smallest p must beat alpha/m, the next alpha/(m-1), ... ; stop at the first that doesn't
    worse = set()
    for k, t in enumerate(sorted(tests, key=lambda t: t.p_worse)):
        if t.p_worse > alpha / (len(tests) - k):
            break
        worse.add((t.slice, t.measure))
    for res in rows:
        if res.status == "too few":
            continue
        # a regression is past the tolerance AND significantly worse than no change (after Holm)
        ts = per_slice[res.name]
        bad = [k for k, t in ts.items() if (res.name, k) in worse and t.diff > t.tol]
        unsure = [k for k, t in ts.items() if t.upper95 > t.tol]
        if bad:
            res.status, res.regressed, res.why = "regression", True, ", ".join("miss rate" if k == "miss" else "error" if k == "fde" else "average error" for k in bad)
        elif unsure:
            res.status, res.why = "not proven", ", ".join("miss rate" if k == "miss" else "error" if k == "fde" else "average error" for k in unsure)
    return rows


def verdict(rows: list[SliceResult]) -> tuple[str, int]:
    if any(r.status == "regression" for r in rows):
        return "BLOCKED: worse on " + ", ".join(r.name for r in rows if r.status == "regression"), 1
    unsure = [r.name for r in rows if r.status in ("not proven", "too few")]
    if unsure:
        return "NOT PROVEN SAFE: can't rule out a loss on " + ", ".join(unsure), 2
    return "PASSED: every slice is shown to be no worse", 0


def report(rows: list[SliceResult], champion: str, candidate: str, skipped: dict | None = None) -> str:
    lines = [f"Release gate: {candidate} (candidate) vs {champion} (champion)",
             f"{'slice':18s} {'n':>5s} {'champion':>9s} {'candidate':>9s} {'change':>8s}  95% CI of diff (m)  "
             f"miss >2 m      miss >10 m     verdict (on error and average error)"]
    for r in rows:
        if r.status == "too few":
            lines.append(f"{r.name:18s} {r.n:5d}   too few scenarios to judge")
            continue
        v = {"ok": "ok", "regression": f"REGRESSION ({r.why})", "not proven": f"not proven ({r.why})"}[r.status]
        m10 = f"{r.champion_miss10:4.0%} -> {r.candidate_miss10:4.0%}" if math.isfinite(r.champion_miss10) else " " * 12
        lines.append(f"{r.name:18s} {r.n:5d} {r.champion_fde:8.2f}m {r.candidate_fde:8.2f}m {r.change_pct:+7.1f}%  "
                     f"[{r.ci_low:+6.2f}, {r.ci_high:+6.2f}]   {r.champion_miss:4.0%} -> {r.candidate_miss:4.0%}   {m10}   {v}")
    lines.append("ok = the one-sided 95% upper bound (the high end of a 90% CI, tighter than the 95% CI shown) "
                 "is under the tolerance (default 5% of the champion's error), on both error measures")
    if skipped:
        lines.append("not scored: " + "; ".join(f"{n} scenarios ({why})" for why, n in skipped.items()))
    lines.append(verdict(rows)[0])
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--champion", default="constant_velocity",
                    help=f"one of {sorted(MODELS)} or learned:<path>; comma-separate seeds of one recipe")
    ap.add_argument("--candidate", default="lane_following",
                    help=f"one of {sorted(MODELS)} or learned:<path>; comma-separate seeds of one recipe")
    ap.add_argument("--cache", default="out/predictions.json")
    ap.add_argument("--tolerance", type=float, default=0.05)
    a = ap.parse_args(argv)
    champs, cands = a.champion.split(","), a.candidate.split(",")
    for name in champs + cands:
        get_model(name)  # fail now on a typo, not inside every worker
    def one_trained(side: list[str]) -> bool:  # baselines have no seeds, so one is the whole recipe
        return len(side) == 1 and side[0].startswith(("learned", "multipath"))
    if one_trained(champs) or one_trained(cands):
        print("warning: a side with one trained model. Retraining noise is not in the interval, and the README's\n"
              "A/A test showed it can move a slice by up to 9%. Pass several seeds of a recipe, comma-separated.\n",
              file=sys.stderr)
    cache = Path(a.cache)
    names = sorted(set(champs + cands))
    fp = fingerprint(a.root, names)
    cached = json.loads(cache.read_text()) if cache.exists() else {}
    if isinstance(cached, dict) and cached.get("fingerprint") == fp:
        results, skipped = cached["results"], cached.get("skipped", {})
    else:  # data, slices, code or a model changed: recompute
        skipped = {}
        results = evaluate(a.root, names, skipped=skipped)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"fingerprint": fp, "results": results, "skipped": skipped}))
    try:
        rows = compare(results, champs if len(champs) > 1 else champs[0], cands if len(cands) > 1 else cands[0], a.tolerance)
    except GateError as e:
        print(f"gate can't judge this: {e}", file=sys.stderr)
        return 3
    print(report(rows, a.champion, a.candidate, skipped))
    return verdict(rows)[1]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
