"""Translation with a fake model: valid replies pass, invalid ones get one repair, then fail."""

import json

from scenario_miner.search import parse, system_prompt, translate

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
    evals = json.load(open("evals/queries.json"))
    for q in evals:
        for text in [q["text"], *q["paraphrases"]]:
            assert text.lower() not in p.lower(), text
