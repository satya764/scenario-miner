"""Query programs: a JSON tree of registered blocks, checked before it runs.

    {"block": "in_front_of",
     "of": {"block": "turning", "of": {"block": "objects", "category": "ego"}, "direction": "left"},
     "related": {"block": "objects", "category": "pedestrian"},
     "max_dist": 15}

The tree is data, never code: an LLM writes it, `check` rejects anything outside the library
(unknown blocks, unknown arguments, values out of range, oversized trees), and `run` walks it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import HZ, Scenario
from .functions import REGISTRY, Context, Selection

MAX_DEPTH = 8
MAX_NODES = 40


class ProgramError(ValueError):
    """The program uses something the library doesn't have, or a value it doesn't allow."""


def check(node: object, _depth: int = 0, _count: list | None = None) -> None:
    _check_shape(node, _depth, _count)
    if _depth == 0:
        assert isinstance(node, dict)  # _check_shape guarantees it
        subject(node)


# Which object kinds two selections could share a track in. The AV is only ever "ego" (and
# possibly "focal"); "vehicle" and "any_road_user" leave the AV out on purpose.
_OTHERS = {"vehicle", "pedestrian", "cyclist", "motorcyclist", "bus"}


def _overlap(a: str, b: str) -> bool:
    if a == b or "focal" in (a, b):
        return True
    if "ego" in (a, b):
        return False
    return "any_road_user" in (a, b)


def subject(node: dict) -> str:
    """The kind of object a selection returns. Combining two selections that can never share a
    track (both(the AV turning, an oncoming car)) is always empty, so it is rejected with a hint."""
    name = node["block"]
    if name == "objects":
        return node["category"]
    if name in ("both", "either"):
        a, b = subject(node["a"]), subject(node["b"])
        if name == "both" and _exclusive(node["a"], node["b"]) and a == b:
            raise ProgramError(f"both: {node['a']['block']} and {node['b']['block']} can't be true of the same "
                               f"track at the same moment, so it matches nothing")
        if not _overlap(a, b):
            raise ProgramError(
                f"{name} combines '{a}' with '{b}', which are never the same track, so it matches nothing. "
                f"{name} is for two conditions on the same objects; to connect the {a} with a {b} use a "
                f"relation block (in_front_of, behind, near, crossing_path, oncoming, cut_in) with of=<the {a}> "
                f"and related=<the {b}>")
        return a if b in ("any_road_user", "focal") else b
    if name == "excluding":
        subject(node["remove"])
        return subject(node["of"])
    if name == "then":
        a, b = subject(node["first"]), subject(node["second"])
        if not _overlap(a, b):
            raise ProgramError(f"then needs both events to happen to the same track, but first is a '{a}' and second "
                               f"a '{b}'. Put the other road user inside a relation block, e.g. first=cut_in(of=ego, related=vehicle)")
        return b
    if "related" in node:
        me, other = subject(node["of"]), subject(node["related"])
        if me == other and me in ("ego", "focal"):
            raise ProgramError(f"{name} relates the {me} track to itself, which never matches: "
                               f"use a different category for related")
    return subject(node["of"])


# filters that can never hold for the same track at the same moment
_OPPOSITE = [{"moving", "stationary"}, {"braking", "accelerating"}]


def _exclusive(a: dict, b: dict) -> bool:
    pair = {a["block"], b["block"]}
    if pair in _OPPOSITE:
        return True
    if pair == {"turning"} and {a.get("direction", "left"), b.get("direction", "left")} == {"left", "right"}:
        return True
    return False


def _check_shape(node: object, _depth: int = 0, _count: list | None = None) -> None:
    count = _count if _count is not None else [0]
    count[0] += 1
    if count[0] > MAX_NODES:
        raise ProgramError(f"program has more than {MAX_NODES} blocks")
    if _depth >= MAX_DEPTH:
        raise ProgramError(f"program is nested deeper than {MAX_DEPTH}")
    if not isinstance(node, dict):
        raise ProgramError(f"expected a block, got {type(node).__name__}")
    name = node.get("block")
    if not isinstance(name, str) or name not in REGISTRY:
        raise ProgramError(f"unknown block {name!r}")
    spec = REGISTRY[name]
    extra = set(node) - {"block"} - set(spec.params)
    if extra:
        raise ProgramError(f"{name} has no argument(s) {sorted(extra)}")
    for pname, p in spec.params.items():
        if pname not in node:
            if p.kind == "selection" or (p.kind == "choice" and p.default is None):
                raise ProgramError(f"{name} needs {pname!r}")
            continue
        v = node[pname]
        if p.kind == "selection":
            _check_shape(v, _depth + 1, count)
        elif p.kind == "number":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:  # v != v: NaN
                raise ProgramError(f"{name}.{pname} must be a number")
            lo, hi = float("-inf") if p.min is None else p.min, float("inf") if p.max is None else p.max
            if not (lo <= v <= hi):  # compares fine for huge ints too
                raise ProgramError(f"{name}.{pname}={v!r:.40} is outside {p.min}..{p.max}")
        elif p.kind == "choice":
            if not isinstance(v, str) or v not in p.choices:
                raise ProgramError(f"{name}.{pname}={v!r:.40} must be one of {list(p.choices)}")
    if "low" in spec.params and "high" in spec.params:
        lo = node.get("low", spec.params["low"].default)
        hi = node.get("high", spec.params["high"].default)
        if lo > hi:
            raise ProgramError(f"{name}: low ({lo}) is above high ({hi}), so it can never match")


def _eval(node: dict, ctx: Context) -> Selection:
    spec = REGISTRY[node["block"]]
    kwargs = {}
    for pname, p in spec.params.items():
        if pname in node:
            kwargs[pname] = _eval(node[pname], ctx) if p.kind == "selection" else node[pname]
    return spec.run(ctx, **kwargs)


@dataclass
class Match:
    scenario_id: str
    track_ids: list[str]
    start_s: float  # first matched moment
    end_s: float    # end of the last matched moment
    windows: list[tuple[float, float]] = field(default_factory=list)  # each separate event

    @property
    def matched(self) -> bool:
        return bool(self.track_ids)


def run(program: dict, scenario: Scenario, ctx: Context | None = None) -> Match:
    check(program)
    sel = _eval(program, ctx or Context(scenario))
    if not sel:
        return Match(scenario.scenario_id, [], 0.0, 0.0)
    any_t = np.any(np.stack(list(sel.values())), axis=0)
    times = np.flatnonzero(any_t)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], any_t.astype(int), [0]])))
    windows = [(float(a) / HZ, float(b) / HZ) for a, b in zip(edges[::2], edges[1::2])]
    return Match(scenario.scenario_id, sorted(sel), times[0] / HZ, (times[-1] + 1) / HZ, windows)


def describe_library() -> str:
    """The block reference given to the LLM, generated from the registry so it can't drift."""
    lines = []
    for b in REGISTRY.values():
        args = []
        for pname, p in b.params.items():
            if p.kind == "selection":
                args.append(f"{pname}: <block>")
            elif p.kind == "number":
                args.append(f"{pname}: number {p.min}..{p.max} (default {p.default}, {p.doc})")
            else:
                d = f", default {p.default}" if p.default is not None else ""
                args.append(f"{pname}: one of {list(p.choices)}{d}")
        lines.append(f"- {b.name}({'; '.join(args)}): {b.doc}")
    return "\n".join(lines)
