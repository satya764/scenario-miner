"""One command for everything: `scenario-miner <command> ...`.

    scenario-miner search "the AV brakes hard"         plain-English search
    scenario-miner index data/val evals/queries.json out/matches.json
    scenario-miner evaluate data/val                   search accuracy against the labels
    scenario-miner gate data/val --champion A --candidate B
    scenario-miner engine weakest|build|mine|merge|train ...
    scenario-miner multipath build|train ...
    scenario-miner learned train|convert ...
    scenario-miner llm-eval new|unsupported ...         LLM on new and impossible questions
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {"search": "search", "index": "index", "evaluate": "evaluate", "gate": "gate",
            "engine": "engine", "multipath": "multipath", "learned": "learned", "llm-eval": "llm_eval"}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    mod = importlib.import_module(f"scenario_miner.{COMMANDS[argv[0]]}")
    rest = argv[1:]
    sys.argv = [f"scenario-miner {argv[0]}", *rest]
    out = mod.main(rest) if mod.main.__code__.co_argcount else mod.main()
    return int(out or 0)


if __name__ == "__main__":
    sys.exit(main())
