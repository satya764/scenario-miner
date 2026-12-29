"""Translation with a fake model: valid replies pass, invalid ones get one repair, then fail."""

import json
from pathlib import Path

import pytest

from scenario_miner import search
from scenario_miner.search import parse, system_prompt, translate

ROOT = Path(__file__).resolve().parent.parent

GOOD = {"block": "turning", "of": {"block": "objects", "category": "ego"}, "direction": "left"}


def fake(*replies):
    calls = []

    def ask(messages):
        calls.append(messages)
        return replies[len(calls) - 1]
    return ask, calls


def test_valid_reply_is_used_as_is():
    ask, calls = fake(json.dumps(GOOD))
    t = translate("the car turns left", ask)
    assert t.program == GOOD and len(calls) == 1 and t.error is None


def test_fenced_or_wrapped_replies_are_accepted():
    assert parse("```json\n" + json.dumps(GOOD) + "\n```") == GOOD
    assert parse("Here you go: " + json.dumps({"program": GOOD})) == GOOD


def test_invented_block_gets_one_repair_with_the_error():
    bad = json.dumps({"block": "u_turn", "of": {"block": "objects", "category": "ego"}})
    ask, calls = fake(bad, json.dumps(GOOD))
    t = translate("the car does a u-turn", ask)
    assert t.program == GOOD and len(calls) == 2
    assert "unknown block 'u_turn'" in calls[1][-1]["content"]


def test_two_bad_replies_mean_no_program_not_a_guess():
    ask, calls = fake("I think it's a left turn", json.dumps({"block": "turning", "of": "ego"}))
    t = translate("left turn", ask)
    assert t.program is None and "expected a block" in t.error and len(calls) == 2


def test_prompt_contains_the_whole_library_and_no_eval_questions():
    p = system_prompt()
    assert "- cut_in(" in p and "- on_road(" in p
    evals = json.loads((ROOT / "evals" / "queries.json").read_text())
    for q in evals:
        for text in [q["text"], *q["paraphrases"]]:
            assert text.lower() not in p.lower(), text


def test_model_can_say_a_question_is_out_of_reach_without_a_repair_round():
    # a question guard.py doesn't catch, so the LLM's own "unsupported" answer is what counts
    ask, calls = fake('{"unsupported": "the data has no trailers"}')
    t = translate("a lorry pulls a caravan", ask)
    assert t.program is None and "trailers" in t.unsupported and len(calls) == 1


def test_ollama_not_running_gives_an_instruction_not_a_traceback(monkeypatch):
    monkeypatch.setattr(search, "PROVIDER", "ollama")
    monkeypatch.setattr(search, "OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    with pytest.raises(SystemExit, match="ollama pull"):
        search._ask([{"role": "user", "content": "hi"}])


def test_new_question_agreement_counts_overlap_both_ways():
    from scenario_miner.llm_eval import agreement
    assert agreement({"a", "b", "c", "d"}, {"a", "b", "x"}) == (2 / 3, 0.5)
    assert agreement(set(), set()) == (None, None)


def test_the_new_and_impossible_question_files_are_well_formed():
    from scenario_miner.program import check
    new = json.loads((ROOT / "evals" / "new_questions.json").read_text())["questions"]
    imp = json.loads((ROOT / "evals" / "unsupported_questions.json").read_text())["questions"]
    assert len(new) == 20 and len(imp) == 20
    for q in new:
        check(q["program"])
    seen = {t.lower() for q in json.loads((ROOT / "evals" / "queries.json").read_text()) for t in [q["text"], *q["paraphrases"]]}
    assert not seen & {q["text"].lower() for q in new}
