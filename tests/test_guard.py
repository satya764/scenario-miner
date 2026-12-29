import json
import re
from pathlib import Path

from scenario_miner.guard import unsupported_reason
from scenario_miner.search import translate

ROOT = Path(__file__).resolve().parents[1]
EVALS = ROOT / "evals"


def _texts(name: str) -> list[str]:
    qs = json.loads((EVALS / name).read_text())["questions"]
    return [q["text"] if isinstance(q, dict) else q for q in qs]


def _answerable() -> list[str]:
    out = [p for q in json.loads((EVALS / "queries.json").read_text()) for p in [q["text"], *q["paraphrases"]]]
    hold = json.loads((EVALS / "paraphrases_holdout.json").read_text())
    out += [p for k, v in hold.items() if not k.startswith("_") for p in v]
    out += _texts("new_questions.json") + _texts("new_questions_2.json")
    return out


def test_no_answerable_question_is_refused():
    qs = _answerable()
    assert len(qs) >= 90
    assert [q for q in qs if unsupported_reason(q)] == []


def test_first_unsupported_set_is_caught():
    assert all(unsupported_reason(q) for q in _texts("unsupported_questions.json"))


def test_held_out_unsupported_set_score_is_kept():
    # written before guard.py and never used to tune it: 10 of 12 when it was added
    assert sum(1 for q in _texts("unsupported_questions_2.json") if unsupported_reason(q)) >= 10


def test_translate_skips_the_llm_when_caught():
    def ask(_):
        raise AssertionError("the LLM should not be asked")
    t = translate("A red car runs a red light", ask=ask)
    assert t.program is None and t.unsupported and re.search("light", t.unsupported)
