"""Query programs: a JSON tree of registered blocks, checked before it runs.

    {"block": "in_front_of",
     "of": {"block": "turning", "of": {"block": "objects", "category": "ego"}, "direction": "left"},
     "related": {"block": "objects", "category": "pedestrian"},
     "max_dist": 15}

The tree is data, never code: an LLM writes it, `check` rejects anything outside the library
(unknown blocks, unknown arguments, values out of range, oversized trees), and `run` walks it.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    for related in [v for k, v in node.items() if k == "related"]:
        subject(related)
    return subject(node["of"])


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
    if name not in REGISTRY:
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
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
                raise ProgramError(f"{name}.{pname} must be a number")
            if not (p.min <= v <= p.max):
                raise ProgramError(f"{name}.{pname}={v} is outside {p.min}..{p.max}")
        elif p.kind == "choice":
            if v not in p.choices:
                raise ProgramError(f"{name}.{pname}={v!r} must be one of {list(p.choices)}")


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
    start_s: float
    end_s: float

    @property
    def matched(self) -> bool:
        return bool(self.track_ids)


def run(program: dict, scenario: Scenario, ctx: Context | None = None) -> Match:
    check(program)
    sel = _eval(program, ctx or Context(scenario))
    if not sel:
        return Match(scenario.scenario_id, [], 0.0, 0.0)
    times = np.flatnonzero(np.any(np.stack(list(sel.values())), axis=0))
    return Match(scenario.scenario_id, sorted(sel), times[0] / HZ, (times[-1] + 1) / HZ)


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
