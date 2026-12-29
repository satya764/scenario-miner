# scenario-miner

[![tests](https://github.com/satya764/scenario-miner/actions/workflows/ci.yml/badge.svg)](https://github.com/satya764/scenario-miner/actions/workflows/ci.yml)

**Demo: [satya764.github.io/scenario-miner](https://satya764.github.io/scenario-miner/)**

Ask a question about driving data in plain English ("the AV brakes hard", "a pedestrian walks
in the road outside a crosswalk") and get back the matching moments from real Argoverse 2 logs.
Then use the same questions to decide whether a new prediction model is safe to ship, slice by
slice, and to mine more training data where it is weakest.

Everything here is measured. Where a number can't be measured with the data I have, this page
says so instead of guessing.

| | |
|---|---|
| Data | Argoverse 2 Motion Forecasting: 1,508 val scenarios, 6,340 train, 6,245 more train as a mining pool |
| Search accuracy, held out | precision 87% (95% CI 76-93%) on 61 matched clips the rules were never tuned on |
| Labels | blind labels by Claude, 40 re-checked blind by me: 81% agreement, kappa 0.57 |
| LLM question -> program | qwen3:8b on 24 held-out phrasings: precision 83%, recall 92%, 24/24 valid |
| Prediction | learned model 8.58 m final error at 6 s vs 13.25 m constant velocity (-35%) |
| Release gate | per-seed gate blocked 7 of 12 identical retrains; seed-group gate blocks 0 of 20 and still catches a 10% slice regression |
| Data engine | mined right-turn logs beat the same amount of random logs by 8.5% on right turns, on val, nothing else worse |
| Data finding | the scored 6 s endpoint sits a median 1.25 m short of where the reported speed puts the car |

## How it works

### 1. A small search language instead of free-form code

A question becomes a JSON program built from 21 blocks: `objects`, `moving`, `braking`,
`turning`, `changing_lanes`, `in_crosswalk`, `in_front_of`, `oncoming`, `cut_in`, `both`,
`for_at_least` and so on. Every block works on selections (track id -> which of the 110
timesteps). Example, "unprotected left":

```json
{"block": "oncoming",
 "of": {"block": "both",
        "a": {"block": "turning", "of": {"block": "objects", "category": "ego"}, "direction": "left"},
        "b": {"block": "at_intersection", "of": {"block": "objects", "category": "ego"}}},
 "related": {"block": "objects", "category": "vehicle"}, "max_dist": 40}
```

Programs never run as code. `program.check` rejects unknown blocks, extra or missing
arguments, numbers out of range, more than 8 levels or 40 nodes, and combinations that can't
match anything (for example `both` over the AV and a pedestrian, which are never the same
track). The error text is written for the model, which gets one repair attempt.

12 reference questions with 2 rewordings each are in `evals/queries.json`.

### 2. Labels: what's true in each clip

Precision means nothing without an answer key, so every number above comes from labeled clips:

- **Dev set:** 240 clips (12 matched + 8 unmatched per question). The rules were fixed using these.
- **Held-out set:** 136 new clips from scenarios not in the dev set, labeled after the rules were
  frozen. Those are the numbers I report.
- **Who labeled:** Claude, from plots of each clip, without seeing what the rules matched.
  I then re-answered 40 random clips blind (`tools/label.py --audit`). Raw agreement was 30/40.
  8 of the 40 were "is X close?" questions with no distance in them; we disagreed with each other
  on those, so both now say a number (cyclist 5 m, bus 10 m) and are answered by measuring. On
  the other 32: 26 agree (81%, kappa 0.57, which is moderate, not great). Each disagreement and
  how it was settled is in `evals/adjudication.md`.

Per question, held out (`python -m scenario_miner.evaluate data/val --labels evals/labels_final_holdout.jsonl`):

| question | precision | matched clips |
|---|---|---|
| left turn / right turn / hard brake | 86% / 88% / 86% | 7 / 8 / 7 |
| lane change, queued behind stopped car, pedestrian in crosswalk ahead | 100% each | 7 / 8 / 6 |
| left turn with oncoming traffic | 83% | 6 |
| pedestrian crosses ahead | 71% | 7 |
| jaywalking | 60% | 5 |

**Recall isn't claimed.** The labeled sample has about 12 matched clips per 8 unmatched, while
the real data has about 20 unmatched for every match, so recall on the sample overstates real
recall. What I can say: 0 of 38 random unmatched held-out clips had the event (95% CI: at most
9% of unmatched clips do).

### 3. Plain English -> program with a local LLM

`python -m scenario_miner.search "AV slams on the brakes"` asks a local model through Ollama
(Anthropic's API also works) to write a program, checks it, and retries once with the error.

The first run on the 36 phrasings showed three repeated mistakes: guessed numbers for vague words
(hard braking as 2 or 5 m/s^2), `both` over two different kinds of object, and swapped
subject/object in relations. Before fixing anything I wrote 24 new phrasings
(`evals/paraphrases_holdout.json`) and scored the old code on them, then fixed the block docs and
added the subject check above.

| run (temperature 0) | precision | recall* | valid |
|---|---|---|---|
| qwen3:8b, 24 held-out phrasings, before fixes | 84% | 80% | 21/24 |
| **qwen3:8b, 24 held-out phrasings, after fixes** | **83%** | **92%** | **24/24** |
| qwen3:8b / mistral:7b / llama3.2:3b, 36 original phrasings, before | 86% / 73% / 80% | 74% / 78% / 74% | 32-33/36 |
| reference programs | 92% dev, 87% held out | | 12/12 |

\* on the labeled sample. Every translation is saved in `evals/search_runs/` and can be
re-scored without the model. Still wrong after the fixes: "the AV is behind a stopped car" is
often written the wrong way round, and unprotected lefts often lose the oncoming-traffic part.

### 4. Prediction models and a release gate

Three models predict the focal vehicle's next 6 s from its first 5 s:

- `constant_velocity`
- `lane_following` (follows the straightest lane ahead at current speed)
- `learned_mlp`: a 256x256 network in the agent's own frame. It takes 2 s of history, speed,
  acceleration, yaw rate, 8 points along its lane and its object type, and predicts a correction
  to constant velocity every 0.5 s. It's trained on every moving, fully observed agent in the
  train scenarios (55,180 agents) and scored on val only.

`python -m scenario_miner.gate` compares two models on every slice (left/right turns, lane
changes, braking, accelerating, at intersection, stopped 2 s, pedestrian nearby). The slices are
programs in the same search language. A slice fails if final-position error is more than 5%
worse, or miss rate (final error over 2 m) more than 2 points worse, with a 95% interval that
excludes no change. A better average does not excuse a worse slice.

Shipped model vs the baselines, 1,338 val scenarios with a vehicle focal track:

| slice | constant velocity | lane following | learned_mlp |
|---|---|---|---|
| all | 13.25 m | 12.84 m | **8.58 m** |
| turning left | 23.71 | 15.97 | 12.24 |
| turning right | 21.17 | 16.21 | 12.04 |
| changing lanes | 12.12 | 13.68 | 9.07 |
| braking | 20.50 | 19.60 | 11.84 |

The gate also blocks `lane_following` against constant velocity: it is 33% better on left turns
and 13% worse on lane changes.

For scale, the Argoverse 2 paper's single-prediction (K=1) baselines on its Beta release are
constant velocity 17.44 m minFDE, LSTM 8.28 m and WIMP (map + social context) 7.71 m. The split
differs from mine, so this is a rough level check, not a leaderboard comparison: this model is
about at the LSTM baseline, and well behind current models.

**The gate was flaky, and an A/A test showed it.** Retraining the same recipe with a different
random seed and gating it against itself got blocked in 7 of 12 pairs. The 95% interval covered
which scenarios were sampled but not retraining noise, which moves a single slice by up to 9%.
The gate now compares *groups* of seeds: each scenario's error is averaged over seeds, and the
interval adds scenario noise and seed-to-seed spread, with a t value for the small number of
seeds. Checked against itself on 5 splits of 6 seeds, both directions, on two scenario sets:
0 of 20 blocked. With errors added on purpose it still blocks a 10% regression on a 79-scenario
slice and a 5% regression overall; it misses 5% on a small slice. That's the limit with 3 seeds
a side.

### 5. One turn of the data engine

`scenario_miner/engine.py`: find the weakest slice, mine more of it, retrain, gate. Every round's
plan was written down before its result, in `evals/engine/PLAN.md`, including the two that failed.

1. Weakest slice for the first model: right turns, 13.28 m vs 8.76 m overall.
2. **Weighting existing right-turn examples x3:** right turns got better on every seed; the
   gate blocked 2 of 3 seeds for lane changes. Re-done with model choice on 1,000 held-back train
   scenarios (to keep val untouched): blocked on every seed. Weighting just moves error around.
3. **Mining new data:** in 6,245 unused train scenarios, 1,389 have an agent that goes on to turn
   right (found with the gate's own `turning_right` block). D adds those; E adds 1,389 random pool
   scenarios, so "mined data" is tested against "more data". D beat E on the held-back train
   scenarios.
4. **Val, run once, 3 seeds each:** right turns 13.17 m -> 12.05 m (-8.5%, 95% CI -1.96 to
   -0.29 m), no slice worse, gate passed. Braking looked 11.6% better during model choice but only
   -2.8% on val, inside the noise. The right-turn gain is the one that held.

## Data quality findings

Measured on these files with `scenario_miner/data.py`. The checks are short enough to re-run.

- **Positions bunch up at both ends of every track.** For cars at steady speed, the distance moved
  in the first and last frame is about half what the reported speed implies. Over the last 0.5 s
  of a track, speed computed from positions falls to 52% of the reported speed by the final frame
  (median, 1,614 moving tracks in 400 scenarios). It looks like a smoothing filter's edge effect.
- **The 6 s endpoint is in that zone.** Forecasting error is scored at the scenario's last
  frame. For 1,025 moving focal vehicles, that point is a median 1.25 m short of where the
  reported speed puts the car after the last 0.5 s. Set that against the 2 m miss threshold.
- **Reported speed is 0 at the first frame for 25% of moving tracks**, and for 9% at the last
  frame of tracks that end mid-scenario. Read naively, that is hard braking that never happened.
  The loader drops velocity there and in the last 0.5 s, and keeps the positions.
- **Heading jumps** on slow or stopped agents. Turns are measured from the direction of travel
  (displacement over plus or minus 0.5 s), not the heading field.

## Known limits

- One prediction per agent (K=1). The benchmark also scores K=6.
- The model sees no other agents, only its own past and its lane.
- 1,508 val scenarios is about 6% of val, so numbers can't sit directly next to published tables.
- Recall of the search isn't measured (see above).
- One person audited 40 clips. Jaywalking (60%) and pedestrian crossing (71%) are the weak
  questions; parking lots count as drivable area in the map.
- "Unprotected left" can't really be known: this dataset has no traffic-light state. The question
  finds left turns at intersections with oncoming traffic present.
- The LLM part was only tested with local 7-8B models.

## Prior work

The closest work is [RefAV](https://arxiv.org/abs/2505.20981) (Davidson, Ramanan, Peri, CVPR
2026). It has an LLM write composable functions over tracks to find scenarios in the Argoverse 2
*Sensor* dataset, and is the baseline for the 2026 Argoverse 2 Scenario Mining Challenge. The
block-composition idea here comes from there. What this project adds is a checked program
language on the *Motion Forecasting* data, audited labels with held-out numbers, and using the
same queries as release-gate slices and to mine training data.

## Run it

```bash
uv sync --all-extras
bash scripts/fetch_data.sh                        # 1,508 val scenarios, 366 MB (needs s5cmd)
uv run pytest -q
uv run python -m scenario_miner.index data/val evals/queries.json out/matches.json
uv run python -m scenario_miner.evaluate data/val
uv run python -m scenario_miner.search "a bus within 10 m of the AV"          # needs Ollama
uv run python -m scenario_miner.gate data/val --champion lane_following --candidate learned_mlp

# the data engine (another 3.2 GB)
bash scripts/fetch_train.sh && bash scripts/fetch_pool.sh
uv run python -m scenario_miner.engine build data/train out/train_set.npz
uv run python -m scenario_miner.engine train out/train_set.npz models/new.pkl --seed 0
uv run python -m scenario_miner.gate data/val --champion learned:models/mlp_v1.pkl --candidate learned:models/new.pkl
```

CI runs the unit tests and then, on the real val slice, the reference-program evaluation, the
recorded LLM translations and the release gate for `models/mlp.pkl`.

## License and data

Code: MIT. The Argoverse 2 data is not in this repository. It is licensed under CC BY-NC-SA 4.0
(non-commercial) and the Argoverse terms of use. The labels, clips and trained models here are
derived from it and shared under the same license.

Data: Wilson et al., "Argoverse 2: Next Generation Datasets for Self-Driving Perception and
Forecasting", NeurIPS Datasets and Benchmarks 2021.
