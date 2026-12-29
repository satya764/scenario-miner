"""Plain-English search: an LLM turns a question into a program, the checker vets it, and the
index runs it.

The model sees only the generated block reference and two worked examples. Its answer must be
one JSON object. If the checker rejects it, the model gets the error once to repair it; a
second failure means "couldn't translate", never a guess.

    python -m scenario_miner.search "the AV brakes hard" --data data/val --clips out/clips

prints the program, how many scenarios match, and the first matches with each separate event's
time window; --clips also renders them as GIFs with the matched road users highlighted.
If the library can't express a question (traffic lights, colours, weather, signs), the model is
told to say so instead of writing a wrong program.

Providers: ollama (local, default) or anthropic (needs ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from .guard import unsupported_reason
from .program import ProgramError, check, describe_library

PROVIDER = os.environ.get("SEARCH_PROVIDER", "ollama")
MODEL = os.environ.get("SEARCH_MODEL") or ("qwen3:8b" if PROVIDER == "ollama" else "claude-haiku-5-5")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

EXAMPLES = [
    ("A truck stops in front of the self-driving car",
     {"block": "in_front_of", "of": {"block": "objects", "category": "ego"},
      "related": {"block": "stationary", "of": {"block": "objects", "category": "vehicle"}},
      "max_dist": 20, "lateral": 2.0}),
    ("A motorcyclist speeds past at more than 15 m/s",
     {"block": "speed_between", "of": {"block": "objects", "category": "motorcyclist"}, "low": 15, "high": 60}),
]
EXAMPLES_V3 = [  # added with the v3 rules
    ("The AV waits stopped inside an intersection for more than 3 seconds",
     {"block": "for_at_least", "seconds": 3, "of": {"block": "both",
      "a": {"block": "stationary", "of": {"block": "objects", "category": "ego"}},
      "b": {"block": "at_intersection", "of": {"block": "objects", "category": "ego"}}}}),
    ("A taxi honks at the AV", {"unsupported": "the data has no vehicle types besides bus, and no sounds"}),
]


# The rules part of the prompt. v3 tried to fix what the first new/unsupported question sets
# showed (dropped conditions, programs for questions the data can't answer). It did refuse more of
# the unanswerable questions, but on the 24 held-out phrasings its recall fell from 94% to 70%, so
# by the rule written before that run (evals/search_runs/README.md) v2 stays the default.
PROMPT = os.environ.get("SEARCH_PROMPT", "v2")
RULES = {
    "v2": (
        "The data has positions, speeds, object types, lanes, crosswalks and road edges only: no traffic "
        "lights, signs, colours, weather, sounds or what people intend. If a question needs something the "
        'blocks can\'t express, answer {"unsupported": "<one short reason>"} instead of a program.\n\n'
    ),
    "v3": (
        "'Unprotected left' means a left turn at an intersection with oncoming traffic.\n"
        "Every condition in the question must be in the program: where (at an intersection, on the road, in "
        "a crosswalk, ahead, behind), how fast, how long ('for more than 5 seconds' is for_at_least), and in what "
        "order ('after', 'from a stop' is then). Never leave one out. A condition on the other object goes inside "
        "`related`: 'a vehicle brakes in front of the AV' is in_front_of(of: ego, related: braking(vehicle)).\n"
        "The data has positions, speeds, sizes, object types, lanes, crosswalks, intersections and road edges "
        "only. It has no traffic lights or signs; no turn signals, vehicle lights or sirens; no colours, weather, "
        "road surface or time of day; no sounds; no animals; no vehicle types besides bus (cars, trucks, police "
        "cars and ambulances are all just 'vehicle'); nothing about a person but where they are and how they move "
        "(not age, phones, gestures or intent); and no road features besides those above (no tunnels or potholes). "
        "If any part of the question needs one of these, answer {\"unsupported\": \"<one short reason>\"} instead "
        "of a program. Don't answer a nearby question the blocks can express.\n\n"
    ),
}


def system_prompt() -> str:
    examples = EXAMPLES + (EXAMPLES_V3 if PROMPT == "v3" else [])
    ex = "\n".join(f"Question: {q}\nProgram: {json.dumps(p)}" for q, p in examples)
    return (
        "You translate questions about driving scenarios into programs built from a fixed library.\n"
        "Answer with exactly one JSON object and nothing else. Every node is "
        '{"block": <name>, ...arguments}. Use only these blocks and arguments, with values in range:\n\n'
        f"{describe_library()}\n\n"
        "'The self-driving car', 'the AV', 'ego' and 'our car' all mean category ego. "
        "Speeds are in m/s, distances in metres, times in seconds.\n"
        f"{RULES[PROMPT]}"
        f"Examples:\n{ex}"
    )


def prompt_hash() -> str:
    """Recorded runs store this, so CI can tell when the prompt changed after they were made."""
    return hashlib.sha256((MODEL + system_prompt()).encode()).hexdigest()[:16]


class Unsupported(Exception):
    """The model says the library can't express the question."""


def _ask(messages: list[dict]) -> str:
    if PROVIDER == "anthropic":
        import anthropic  # optional dependency
        # current SDKs and models take no temperature, so runs from this provider aren't forced to 0
        r = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=800, system=system_prompt(),
                                                  messages=cast(Any, messages))
        return next(str(b.text) for b in r.content if isinstance(b, anthropic.types.TextBlock))
    body = json.dumps({"model": MODEL, "stream": False, "format": "json", "think": False,
                       "options": {"temperature": 0},
                       "messages": [{"role": "system", "content": system_prompt()}, *messages]}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            reply = json.loads(r.read())
    except urllib.error.HTTPError as err:
        if err.code == 404:
            raise SystemExit(f"Ollama doesn't have {MODEL}. Run: ollama pull {MODEL}") from None
        raise SystemExit(f"Ollama returned HTTP {err.code}: {err.reason}") from None
    except (urllib.error.URLError, ConnectionError, TimeoutError) as err:
        raise SystemExit(f"Can't reach Ollama at {OLLAMA_URL} ({getattr(err, 'reason', err)}).\n"
                         f"Start it (open the Ollama app, or run: ollama serve), then: ollama pull {MODEL}") from None
    return reply["message"]["content"]


def parse(raw: str) -> dict:
    """The first JSON object in the reply. Code fences and stray text around it are tolerated;
    anything that isn't a single valid program is a ProgramError."""
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start = text.find("{")
    if start < 0:
        raise ProgramError("reply has no JSON object")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as err:
        raise ProgramError(f"reply is not valid JSON: {err.msg}") from err
    if isinstance(obj, dict) and "unsupported" in obj and "block" not in obj:
        raise Unsupported(str(obj["unsupported"])[:200])
    if isinstance(obj, dict) and "program" in obj and "block" not in obj:
        obj = obj["program"]
    check(obj)
    return obj


@dataclass
class Translation:
    question: str
    program: dict | None
    attempts: list[str] = field(default_factory=list)
    error: str | None = None
    unsupported: str | None = None  # the model's reason when it says the question can't be expressed


def translate(question: str, ask=None) -> Translation:
    why = unsupported_reason(question)
    if why:  # caught before the LLM: see guard.py
        return Translation(question, None, unsupported=why)
    ask = ask or _ask
    messages = [{"role": "user", "content": f"Question: {question}\nProgram:"}]
    out = Translation(question, None)
    for _ in range(2):
        raw = ask(messages)
        out.attempts.append(raw)
        try:
            out.program = parse(raw)
            out.error = None
            return out
        except Unsupported as why:
            out.unsupported = str(why)
            return out
        except ProgramError as err:
            out.error = str(err)
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That program was rejected: {err}. "
                                                     "Reply with one corrected JSON program."}]
    return out


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description="Plain-English search over driving scenarios")
    ap.add_argument("question", nargs="+")
    ap.add_argument("--data", default="data/val", help="folder of scenarios to search")
    ap.add_argument("--top", type=int, default=5, help="how many matches to list")
    ap.add_argument("--clips", help="also render the listed matches as GIFs into this folder")
    a = ap.parse_args(argv)
    t = translate(" ".join(a.question))
    if t.unsupported:
        sys.exit(f"This can't be answered from this data: {t.unsupported}")
    if t.program is None:
        sys.exit(f"Couldn't translate that question: {t.error}")
    print(json.dumps(t.program, indent=1))
    if not Path(a.data).exists():
        sys.exit(f"\n{a.data} not found, so nothing was searched (run scripts/fetch_data.sh)")
    from .index import index
    res = index(a.data, {"q": t.program})
    hits = sorted(((sid, r["q"]) for sid, r in res.items() if r["q"]["track_ids"]), key=lambda x: x[0])
    print(f"\n{len(hits)} of {len(res)} scenarios match")
    for sid, m in hits[:a.top]:
        w = ", ".join(f"{x:.1f}-{y:.1f} s" for x, y in m["windows"])
        print(f"  {sid}  {w}  ({len(m['track_ids'])} track{'s' if len(m['track_ids']) != 1 else ''})")
    if a.clips and hits:
        from .data import load_scenario, scenario_dirs
        from .functions import Context
        from .program import _eval
        from .render import frames, save_gif
        dirs = {d.name: d for d in scenario_dirs(a.data)}
        for sid, _ in hits[:a.top]:
            s = load_scenario(dirs[sid])
            sel = {k: v for k, v in _eval(t.program, Context(s)).items() if v.any()}
            print("  wrote", save_gif(frames(s, sel), Path(a.clips) / f"{sid[:8]}.gif"))


if __name__ == "__main__":
    main(sys.argv[1:])
