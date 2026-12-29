"""Plain-English search: an LLM turns a question into a program, the checker vets it, and the
index runs it.

The model sees only the generated block reference and two worked examples. Its answer must be
one JSON object. If the checker rejects it, the model gets the error once to repair it; a
second failure means "couldn't translate", never a guess.

    python -m scenario_miner.search "a cyclist passes the car while it waits at a light"

Providers: ollama (local, default) or anthropic (needs ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass, field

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


def system_prompt() -> str:
    ex = "\n".join(f"Question: {q}\nProgram: {json.dumps(p)}" for q, p in EXAMPLES)
    return (
        "You translate questions about driving scenarios into programs built from a fixed library.\n"
        "Answer with exactly one JSON object and nothing else. Every node is "
        '{"block": <name>, ...arguments}. Use only these blocks and arguments, with values in range:\n\n'
        f"{describe_library()}\n\n"
        "'The self-driving car', 'the AV', 'ego' and 'our car' all mean category ego. "
        "Speeds are in m/s, distances in metres, times in seconds.\n\n"
        f"Examples:\n{ex}"
    )


def _ask(messages: list[dict]) -> str:
    if PROVIDER == "anthropic":
        import anthropic  # optional dependency
        r = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=800, temperature=0,
                                                  system=system_prompt(), messages=messages)
        return r.content[0].text
    body = json.dumps({"model": MODEL, "stream": False, "format": "json", "think": False,
                       "options": {"temperature": 0},
                       "messages": [{"role": "system", "content": system_prompt()}, *messages]}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"]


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


def translate(question: str, ask=None) -> Translation:
    ask = ask or _ask
    messages = [{"role": "user", "content": f"Question: {question}\nProgram:"}]
    out = Translation(question, None)
    for attempt in range(2):
        raw = ask(messages)
        out.attempts.append(raw)
        try:
            out.program = parse(raw)
            out.error = None
            return out
        except ProgramError as err:
            out.error = str(err)
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That program was rejected: {err}. "
                                                     "Reply with one corrected JSON program."}]
    return out


def main(argv: list[str]) -> None:
    t = translate(" ".join(argv))
    if t.program is None:
        sys.exit(f"Couldn't translate that question: {t.error}")
    print(json.dumps(t.program, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
