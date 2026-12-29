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
