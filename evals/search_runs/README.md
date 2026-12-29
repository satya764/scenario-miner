# Recorded LLM translations (local Ollama, temperature 0)

Each file holds the programs a model wrote for each phrasing, so the scores can be re-checked
without the model (`python -m scenario_miner.evaluate data/val --search --runs <file>`).
A recorded program that today's checker rejects is scored as invalid.

| run | phrasings | precision | recall | valid |
|---|---|---|---|---|
| qwen3-8b | 36 original | 86% | 74% | 32/36 |
| mistral-7b | 36 original | 73% | 78% | 33/36 |
| llama3.2-3b | 36 original | 80% | 74% | 33/36 |
| qwen3-8b-holdout-before | 24 held-out | 84% | 80% | 21/24 |
| qwen3-8b-after | 36 original | 84% | 83% | 33/36 |
| qwen3-8b-holdout-after | 24 held-out | 83% | 92% | 24/24 |

"held-out" = evals/paraphrases_holdout.json, written before the fixes below and never looked at
while making them. The fixes, all made from the first qwen3-8b run:

- braking/accelerating say what number "hard" means (the model had guessed 2 and 5 m/s^2)
- relation blocks say which side is the subject
- the checker rejects both/either over objects that can never be the same track, with a hint,
  so the model's one repair attempt can fix it

Still wrong after the fixes: "the AV is behind a stopped car" is often written as
behind(of=AV, related=car), which means the car is behind the AV; and unprotected left turns
often drop the oncoming-traffic part. `latest.json` (used by CI) is qwen3-8b-after.

## Prompt v3 (2026-12-28)

The first new-question and unsupported sets (run with v2: `*-new-before`, `*-unsupported-before`)
showed two failures: conditions dropped from the program, and programs written for questions the
data can't answer. v3 (`SEARCH_PROMPT=v3`, the default) adds rules for both. A second set of each
was written before v3 and never used to tune it.

| set | v2 | v3 |
|---|---|---|
| new set 1 (tuned on): agree / found / valid | 44% / 97% / 20 | 70% / 98% / 20 |
| unsupported set 1 (tuned on) | 8 of 20 | 19 of 20 |
| new set 2 (held out): agree / found / valid | 65% / 90% / 10 | 67% / 96% / 10 |
| unsupported set 2 (held out) | 3 of 12 | 7 of 12 |
| 24 held-out phrasings, all labels: prec / recall / valid | 84% / 94% / 24 | 83% / 70% / 22 |
| 36 original phrasings, all labels: prec / recall / valid | 82% / 76% / 32 | 83% / 79% / 34 |

The older `-after` runs (prompt before this session's block changes) scored 83% / 91% / 24 and
83% / 80% / 33 on the same labels, but blocks changed since then, so they don't isolate v3.

Decision rule, written before the v2 runs on the 24 and 36 phrasings were made: the 24 held-out
phrasings decide. v3 stays the default only if its precision and recall there are each no more than
3 points below v2's. Otherwise v2 goes back as the default and v3's better refusals are reported as
a trade-off that wasn't worth its cost.

Result: v3's recall on the 24 held-out phrasings is 24 points below v2's, so v2 is the default
again (`qwen3-8b-v2.json`, `qwen3-8b-holdout-v2.json`; CI re-scores the second). v3 lost mostly by
refusing or garbling questions v2 answers ("person walking on the roadway where there is no
crosswalk" was refused as "the data has no pedestrians"). So on the held-out set the system (before guard.py, below) still writes programs for
about 3 in 4 questions the data can't answer, and on new questions about 1 in 3 of its matches
disagree with the reference program, mostly because it drops a condition. Both are open.

Seen in both prompts: "the AV is waiting behind a stopped car" is sometimes written as
behind(of: AV, related: car), which means the car is behind the AV. The block description needs to
say this, but changing it changes the prompt, so it waits for the next round of runs.

## Prompt v2 with a fixed `behind` description (2026-12-29)

Both prompts sometimes wrote "the AV is behind a stopped car" as behind(of: AV, related: car),
which means the car is behind the AV. The block description now says which way round it goes.
That changes the prompt, so the recorded v2 runs are stale. Decision rule, written before the new
runs: the new description stays only if, on the 24 held-out phrasings, precision and recall are
each no more than 3 points below v2's (84% and 94%, all labels). Otherwise it is reverted.

Result: 24 held-out phrasings 84% / 88% / 24 (v2: 84% / 94% / 24); 36 original 81% / 78% / 33.
Recall is 6 points below v2, so by the rule the description was reverted and v2 stays as it was
(`qwen3-8b-holdout-v2.json` is still the run CI re-scores). The "behind" phrasing itself came out
right in both runs. The drop came from an unrelated phrasing: "emergency-style deceleration by our
car" got a braking threshold that matches nothing. Recorded as `qwen3-8b-holdout-v2b.json` and
`qwen3-8b-v2b.json`.

## guard.py (2026-12-29)

A fixed check that answers "can't answer" before the LLM is asked, for things the data doesn't
have. Written from the dataset's fields and unsupported set 1 only; set 2 was run once afterwards.
Re-scoring the recorded v2 runs with it (`llm_eval unsupported --runs ...` applies it):

| set | v2 alone | guard alone | guard, then v2 |
|---|---|---|---|
| unsupported set 1 (patterns written from it) | 8 of 20 | 20 of 20 | 20 of 20 |
| unsupported set 2 (held out) | 3 of 12 | 10 of 12 | 11 of 12 |
| answerable questions refused (36 + 24 + 20 + 12) | | 0 of 92 | |

The prompt is unchanged, so every recorded run's prompt hash still matches. `tests/test_guard.py`
fails if the check ever refuses one of the 92 answerable questions.

## A large model on the same 24 held-out phrasings (2026-12-29)

`claude-sonnet-5-5-holdout-v2.json`, prompt v2 and guard.py, `scripts/run_large_model.sh`. The
API doesn't take a temperature for this model, so this run isn't forced to 0 like the Ollama ones.

| model | precision | recall | valid |
|---|---|---|---|
| qwen3:8b (local) | 84% | 94% | 24/24 |
| Claude Sonnet 5.5 | 85% | 93% | 24/24 |

Same misses: "emergency-style deceleration" gets a threshold that matches nothing, and both
pedestrian-crossing phrasings find 1 of 2 labeled events. A bigger model doesn't fix those.
