# scenario-miner

[![tests](https://github.com/satya764/scenario-miner/actions/workflows/ci.yml/badge.svg)](https://github.com/satya764/scenario-miner/actions/workflows/ci.yml)

**Finds risky driving moments in real self-driving logs, and blocks prediction models that get worse at them.**

**Live demo: [satya764.github.io/scenario-miner](https://satya764.github.io/scenario-miner/)**

[![A real intersection: three 6-second forecasts for a car turning left. Constant velocity misses by 24.8 m, the shipped model by 3.6 m](docs/img/demo.png)](https://satya764.github.io/scenario-miner/)

[![The search console: pick a question, replay every match, compare forecasts with what happened](docs/img/search.png)](https://satya764.github.io/scenario-miner/#search)

Three parts, all on Argoverse 2 Motion Forecasting data:

1. **Search.** A question ("the AV brakes hard", "a pedestrian walks in the road outside a crosswalk")
   becomes a small checked program; running it returns every scenario and time window that matches.
2. **Release gate.** A new prediction model is compared with the current one on every kind of
   scenario (turns, lane changes, braking, high speed, cyclists nearby...). It ships only if no
   slice is shown or suspected to be worse.
3. **Data engine.** Find the model's weakest slice, mine more of it from unused logs, retrain, gate.

Every number below is measured, with its sample size, and the places where I couldn't measure
something are said plainly. Things went wrong along the way, and those are written down too.

| | |
|---|---|
| Data | 1,508 val scenarios (6% of val), 6,340 train, 6,245 more train as a mining pool |
| Search precision, unseen scenarios | **94%** (132 of 140 matched clips, 95% CI 89-97%), labeled by me from moving clips. Recall: misses found for lane change, cut-in and jaywalking |
| Labels | 250 clips labeled by me and, separately, by Claude: **84%** agreement where both answered (kappa 0.69) |
| LLM question to program | qwen3:8b, 24 held-out phrasings: recall 94%, precision 84%, 24/24 valid. Unanswerable questions: refuses 20 of 20 tuned on and 11 of 12 held out (a fixed check, then the LLM) |
| Prediction | shipped model 8.76 m final error at 6 s, against constant velocity's 13.25 m (-34%). Behind the 2021 LSTM baseline (see below) |
| Release gate | on 6 identically trained models: single-model comparisons blocked 3 of 12 pairs by chance; seed groups blocked 0 of 10. Shipped recipe (3 seeds) vs both baselines: every slice passes except high speed, not proven |
| Data finding | the scored 6 s endpoint sits a median 1.25 m short of where the car's reported speed puts it |

## 1. Search

A question becomes a JSON program built from 23 blocks: `objects`, `moving`, `braking`, `turning`,
`changing_lanes`, `in_crosswalk`, `in_traffic_lane`, `in_front_of`, `near`, `oncoming`, `cut_in`,
`then`, `for_at_least`... Every block works on selections (track id to the timesteps that hold).

```bash
scenario-miner search "the AV brakes hard after a car cuts in" --data data/val --clips out/clips
```

prints the program, how many scenarios match, and the first matches with each separate event's
time window; `--clips` renders them as GIFs. Programs never run as code. The checker rejects:

- unknown blocks, missing or extra arguments, out-of-range or non-numeric values, and programs
  deeper than 8 or bigger than 40 nodes
- some combinations that can never match: `both` over two kinds of object that are never the same
  track, `moving` and `stationary` (or left and right turns) at the same moment, a speed range with
  low above high, and a relation between the AV and itself

Errors are written for the model, which gets one retry with the reason. Before the model sees a
question, `guard.py` checks it for things the data doesn't have (traffic lights, signs, colours,
sounds, weather, time of day, vehicle roles, animals, gestures) and answers "can't answer" itself.
For anything it misses, the model is told to say so.

Relations measure between object outlines, not centres (a bus right beside the car is 0.5 m away,
not 6), and use direction of travel instead of the heading field, which jumps on slow agents.

## 2. Labels, and how often a match is right

- **Dev set:** 240 clips (12 matched and 8 unmatched per question). Rules were fixed using these.
- **Held-out set:** 136 clips labeled after the rules were frozen. 22 of them turned out to come
  from scenarios also in the dev set (I sampled by question and scenario pair, not by scenario), so
  those 22 are moved out. That leaves 114, and 46 matched clips on the 10 judged questions.
- **Who labeled:** Claude, from plots of each clip, without seeing what the rules matched. I
  re-answered 40 random ones blind in the label tool: 30 agree (75%, kappa 0.45). 8 were "is X
  close?" questions with no distance in them; those now say a distance (cyclist 5 m, bus 10 m) and
  are answered by measuring, which makes them a code test, not a judgment, so they are kept out of
  every overall number. On the other 32: 26 agree (81%, kappa 0.57, moderate). Each disagreement
  is settled in `evals/adjudication.md`. 41 of the 376 clips Claude labeled were "unsure" and are
  not scored; if the 8 unsure held-out matches were all wrong, held-out precision would be 74%.
- **Known weakness of this audit:** my answers came quickly (median 6 s per 11 s clip), and Claude
  labeled from still plots while I watched moving clips. Held-out set 2, below, redoes this properly.

Held out (`scenario-miner evaluate data/val --labels evals/labels_final_holdout.jsonl`):

| question | precision | matched clips |
|---|---|---|
| left turn / right turn / hard brake | 83% / 88% / 80% | 6 / 8 / 5 |
| lane change, queued behind a stopped car, pedestrian in crosswalk ahead | 100% each | 5 / 7 / 4 |
| left turn across oncoming traffic | 80% | 5 |
| jaywalking | 100% | 3 |
| pedestrian crosses ahead | 33% | 3 |
| cut-in | not tested on held-out data (no held-out match) | 0 |

With 3 to 8 matched clips per question, one clip moves a score by 12-33 points; read these as
rough. Two rule fixes came after the first held-out pass: jaywalking now needs the pedestrian
within 1.5 m of a car or bus lane's centre line, which leaves out parking lots (matches 330 to 238);
pedestrian-crossing now needs the pedestrian to actually go from one side of the path to the other.

Recall on this sample isn't claimed: it has about 12 matched clips per 8 unmatched, while the data
has about 20 unmatched per match. 1 of 34 random unmatched held-out clips had the event.

### Held-out set 2: 250 clips from unseen scenarios, labeled by a person from moving clips

`evals/pool_set/` (plan and scoring script written before any label; every change to the plan is
logged there with its reason). The 6,245 pool scenarios were never used to write or tune a search
rule. Per question, 15 clips the rule matched and 10 random ones it didn't, shuffled, nothing
highlighted. I labeled all 250 from the moving clips (the tool won't take an answer before the clip
has played once; median 13.8 s per clip). Claude labeled the same 250 blind from still plots; it
was unsure on 72, mostly cut-ins, jaywalking and lane changes, which stills don't show well. My
labels are final; Claude's are a second opinion. On the 163 clips we both answered yes or no, we
agree on 137 (84%, kappa 0.69), and 25 of the 26 disagreements are Claude "no", me "yes".
Claude then labeled the same 250 again from the clips I watched (4 frames of each GIF, 0 to 10.8 s,
`labels_claude_clips.jsonl`), so both of us saw the same evidence: 119 of 138 agree (86%, kappa
0.73), but it was unsure on 103, mostly braking, cut-ins and lane changes, which a few frames
can't show. My labels stay final.

**Precision: 132 of 140 matched clips are right, 94% (95% CI 89-97%).** 10 matched clips I marked
unsure are left out; if all were wrong it would be 88%.

| question | precision | misses in random unmatched clips |
|---|---|---|
| left turn / right turn | 14/14 / 14/14 | 0 of 10 / 0 of 10 |
| left turn across oncoming traffic | 15/15 | 0 of 7 (I marked 2 more, but in one the AV never moves and in the other it turns right) |
| lane change | 15/15 | **2 of 8** |
| cut-in | 13/14 | **2 of 7** |
| queued behind a stopped car | 14/14 | 3 of 7 (plus 1 where the AV never stops): stops of 1.2 and 1.9 s, under the 2 s asked, and a 10 s stop with no stopped car within 40 m ahead |
| hard brake | 12/14 | 6 of 9 as labeled, but their measured peak braking is 0.2-2.0 m/s²; every match is 3.0-4.6 |
| pedestrian in crosswalk ahead / crosses ahead | 12/13 / 12/14 | 0 of 9 / 0 of 8 |
| jaywalking | 11/13 | **2 of 10** |

**What this says about recall.** Turns and the two pedestrian questions missed nothing in 7-10
random clips each. Lane change, cut-in and jaywalking each missed 2. Scaled up to the whole pool,
that would mean those rules find well under half of the real events (cut-in maybe only a few
percent), but 2 misses in 7-10 clips is far too few to put a number on, so I don't. Braking and
queueing "misses" are mostly my eye against the question's own numbers. So: precision holds on
unseen data; recall is the open problem, and it's worst for cut-ins and lane changes.


## 3. Plain English to a program, with a local LLM

The first run showed three repeated mistakes: guessed numbers for vague words, `both` over two
different kinds of object, and swapped subject and object. Before fixing anything I wrote 24 new
phrasings (`evals/paraphrases_holdout.json`) and scored the old code on them.

| run (qwen3:8b, temperature 0, all scored on today's labels) | precision | recall* | valid |
|---|---|---|---|
| 24 held-out phrasings, before the fixes | 84% | 77% | 21/24 |
| **24 held-out phrasings, after the fixes (prompt v2, shipped)** | 84% | **94%** | **24/24** |
| 24 held-out phrasings, prompt v3 (rejected, below) | 83% | 70% | 22/24 |
| 36 original phrasings: first run / v2 / v3 | 86% / 82% / 83% | 71% / 76% / 79% | 32 / 32 / 34 |
| mistral:7b / llama3.2:3b, 36 original, first run | 76% / 79% | 78% / 73% | 31 / 33 |

\* on the labeled sample, which over-represents matches. Recorded runs and their prompt hashes are
in `evals/search_runs/`; CI re-scores the shipped held-out run and fails if the prompt has changed
since it was recorded. On held-out labels only, that run scores 82% precision, 91% recall.

**Questions it wasn't tuned on.** 20 new questions, each with a reference program, scored by how
far the LLM's matches over all 1,508 scenarios agree with the reference's: 44% of its matches agree,
and it finds 97% of the reference's. It keeps the main condition and drops the rest ("stopped at an
intersection" becomes "stopped"). On 20 questions the data can't answer (sirens, colours, signs,
animals), it said "can't answer" to only 8.

**The refusal fix that did ship.** The LLM kept writing programs for questions about things the
data simply doesn't have, so `scenario_miner/guard.py` catches those with fixed patterns before the
LLM is asked. I wrote the patterns from what Argoverse 2 lacks and from the first unanswerable set,
then ran them once on the second set: 10 of 12 caught by the check, 11 of 12 with the LLM behind it
(v2 alone: 3). It refuses none of the 92 answerable questions in `evals/` (36 original phrasings, 24
held-out, 32 new), so search scores don't change. Missed: "a truck towing a trailer passes the AV",
left as a miss instead of tuned in. Same caveat as below: I wrote both sets and the check.

**A fix that didn't ship.** Prompt v3 adds rules for both problems. Before writing it I wrote a
second set of 12 + 12 questions to test it on. v3 looked worse on the 24 held-out phrasings than an
older run, but blocks had changed since that run, so I wrote down the rule (v3 ships only if it
loses no more than 3 points there) and then re-ran v2 with today's blocks for a fair comparison. On the second set it refused 7 of 12 unanswerable questions (v2: 3) and
agreement barely moved (67% vs 65%). On the 24 phrasings its recall fell from 94% to 70%, mostly by
refusing questions it could answer ("the data has no pedestrians"). So v2 stays, and both problems
are open. Details and the second set's caveat (I wrote both it and the fix) are in
`evals/search_runs/README.md`. Also still wrong: "the AV is behind a stopped car" is sometimes
written the wrong way round. A one-sentence fix to that block's description was tried under the
same rule; recall on the 24 phrasings went from 94% to 88% because an unrelated phrasing
("emergency-style deceleration") got a threshold that matches nothing, so it was reverted. With a
7-8B model and 24 phrasings, any prompt edit moves a few of them, so this rule is strict.

## 4. Prediction models and the release gate

Four baselines and a learned model predict the focal vehicle's next 6 s from its first 5 s:
`constant_velocity`, `constant_turn`, `lane_following` (straightest lane ahead) and `learned_mlp`
(256x256 network in the agent's own frame: 2 s of history, speed, acceleration, yaw rate, 8 points
along its lane, its type; predicts a correction to constant velocity every 0.5 s; trained on 43,606
agents from the 6,340 train scenarios).

![slices](docs/img/slices.png)

1,338 val scenarios with a vehicle to predict (170 skipped: the focal track isn't a vehicle):

| | constant velocity | constant turn | lane following | **learned (shipped)** |
|---|---|---|---|---|
| final error at 6 s | 13.25 m | 14.11 m | 12.84 m | **8.76 m** |
| average error over 6 s | 5.14 m | 5.30 m | 5.08 m | **3.29 m** |
| miss rate, over 2 m / 5 m / 10 m | 91 / 72 / 54% | 93 / 76 / 58% | 89 / 71 / 51% | 88 / 61 / 33% |

The 2 m miss rate is 88% or more for every model, so it can't separate them; 5 m and 10 m can.
For scale: in the Argoverse 2 paper (Beta release, different split) the single-prediction LSTM
cuts constant-velocity error by 53% (17.44 to 8.28 m). This model cuts it by 34%. It is behind
that baseline, and far behind current models.

**The gate** (`scenario-miner gate data/val --champion A --candidate B`) compares the two on 12
slices and two measures (final error, average error) and gives one of three answers per slice:

- **REGRESSION:** worse by more than 5% and significantly worse than no change, with a Holm
  correction across all 24 tests, so it doesn't block a good model by chance
- **NOT PROVEN:** it can't rule out a loss of more than 5% (one-sided 95% bound), or the slice has
  fewer than 20 scenarios
- **ok:** the bound rules out such a loss

It passes only when every slice is ok. It also refuses to judge an empty folder or a model that
outputs NaN, and its cache is rebuilt when the scenario list, slice rules, code or a model file change.

**Retraining noise.** A model trained twice with different seeds isn't the same model. On 6
identically trained models (`scripts/aa_test.py`), comparing single models blocked 3 of 12 pairs
(the first version of the gate, without Holm, blocked 7 of 12). Comparing groups of 3 seeds,
where retraining spread is part of the interval, blocked 0 of 10 (5 splits of the 6 models, both
directions, on each of two scenario sets: the same 6 models reused, not 20 separate tests). The
cost: with 3 seeds a side it only proves about a 20% loss on a ~100-scenario slice; smaller
losses come out NOT PROVEN, never PASSED. The command warns when a side is a single model.

Results with this gate, the shipped recipe as 3 seeds (`models/seeds/`): against constant velocity
and against lane following, every slice passes except high speed (107 scenarios), which comes out
NOT PROVEN SAFE. It's 12% and 21% better there on average, but the three seeds disagree too much to
rule out a loss. One model at a time, as first run, both said PASSED. It stays the shipped model
because nothing has passed the gate against it, and high speed is listed under Known limits. Lane following
vs constant velocity, NOT PROVEN (33% better on left turns, 13% worse on lane changes).

## 5. The data engine

Each round's plan was written in `evals/engine/PLAN.md` before its result. The repository started
as one commit, so the order of those notes can't be checked from git history; from here on, plans
are committed before results, except round 7, whose plan and result went in one commit.

1. **Weakest slice** of the learned model on val: right turns (13.28 m vs 8.76 m overall). Val was
   used here, so val is not untouched by this experiment.
2. **Weighting existing right-turn examples x3:** right turns better, other slices worse. Blocked.
3. **Mining new data:** in the 6,245 unused pool scenarios, 1,389 have an agent that goes on to
   turn right (found with the gate's own `turning_right` block, `scenario-miner engine mine`).
   D = train + those 1,389; E = train + 1,389 random pool scenarios, to test mined data against
   simply more data. Model choice used 1,000 held-back train scenarios.
4. **Val, once, 3 seeds each:** right turns 13.17 to 12.05 m (-8.5%, 95% CI -1.95 to -0.29 m).
   Overall 8.57 vs 8.59 m, no gain. With the gate as it was then, that passed and D shipped.
5. **Re-judged with the stricter gate** (three answers, more slices): D vs E is NOT PROVEN SAFE on
   left turns, lane changes, high speed and cyclist nearby. By the gate's own rule D shouldn't
   ship, so the shipped model went back to `models/mlp_v1.npz`. Mined data helps right turns; with
   3 seeds on this much data it isn't proven to cost nothing elsewhere. The round-3 plan also said
   "ship only if all 3 seeds pass", which they didn't; the gate was changed to seed groups after
   that, and PLAN.md explains why.
6. **A bug fix that didn't ship.** The acceleration input compared speed now (reported) with speed
   1 s earlier (from positions), which biased it by -0.16 m/s² on average. Fixed and retrained, 3
   seeds against 3, judged on the 6,245 pool scenarios that no model trained on: 1.3% better
   overall, but NOT PROVEN SAFE on braking and starting from a stop. So the shipped model keeps the
   old input, and the fix is behind `--accel reported`.

**A multi-path model** (`scenario_miner/multipath.py`, PyTorch): 6 paths with probabilities, 5 s
of history, every lane branch (bike lanes for cyclists), the 5 nearest agents, a winner-takes-all
loss, early stopping split by scenario; trained on train + pool (12,585 scenarios). Three rounds
on the held-back train scenarios, against the shipped recipe (3 seeds each):

| round | single best guess vs 7.92 m | gate | best of 6 (minFDE6, miss rate) |
|---|---|---|---|
| 4: most likely of the 6 | 9.14 m (+15%) | BLOCKED | 3.15 m, 56% |
| 5: + a single-guess head, 10x probability loss | 8.26 m (+4%) | NOT PROVEN | |
| 6: round 5 without the nearby-agent inputs | 8.15 m (+3%) | NOT PROVEN | 3.07-3.19 m, 52-56% |

Ablations (round-4 recipe, one seed, best of 6 / single guess): without lanes 3.92 / 10.07 m,
without nearby agents 2.89 / 8.93 m, without type 3.07 / 8.93 m, without history beyond 2 s
3.10 / 9.41 m. Lanes matter most; the nearby-agent inputs as built hurt. The multi-path model
covers what might happen well, but its single guess isn't better than the shipped model's, which
is what the gate compares, so it doesn't ship.

## Data quality findings

`python scripts/data_quality.py data/val` re-runs all of these from the parquet files.

- **Positions bunch up at both ends of every track.** For cars at steady speed, the first and last
  frame cover about half the distance the reported speed implies (0.51 and 0.53). Over the last
  0.5 s, speed from positions falls to 52% of the reported speed by the final frame (median, 1,614
  moving tracks in 400 scenarios).
- **The 6 s endpoint is in that zone.** For 1,025 moving focal vehicles, the scored last frame is a
  median 1.25 m short of where the reported speed puts the car (IQR 0.82-1.70 m). The miss
  threshold is 2 m.
- **Reported speed is 0 at the first frame for 25% of moving tracks**, and at the last frame of 9%
  of tracks that end mid-scenario. The loader drops velocity there and in the last 0.5 s.

## Known limits

- Search recall is only roughly known: lane change, cut-in and jaywalking miss events, and 7-10 random
  clips per question can't say how many. One person labeled set 2. Set 3
  (`evals/pool_set_3/PLAN.md`) is picked and waiting for labels: 30 matches per question, recall on
  200 random clips, start and end times, and 50 likely cut-ins the rule rejected.
  `python tools/label.py --set3`, then `python scripts/score_pool_set_3.py`.
- Set 1's audit was 40 labels, done quickly. Set 2 replaced it: 250 clips, each watched in full
  (median 13.8 s). It's still one person. A second person can label 50 of those clips in a browser,
  with nothing to install: https://satya764.github.io/scenario-miner/label/ (answers come back as
  a file; `python scripts/score_second_labeler.py <file>` compares them with mine).
- "Unprotected left" can't be known: there's no traffic-light state, so it means a left turn with
  oncoming traffic present.
- The shipped model makes one prediction and sees no other agents; the multi-path model that does
  hasn't beaten it on the single guess.
- No published model was run on these same scenarios, so comparisons with the paper are rough.
- Claude can't watch video: its labels come from still frames, mine from moving clips. Relabeling
  from frames of the same clips raised agreement to 86% but left 103 unsure. My labels are final
  and include every clip Claude was unsure on; set 1's audit left those out.
- Labels are yes/no per clip. Whether a match's start and end times are right isn't checked.
- Cut-in finds 10 matches in 1,508 val scenarios and 41 in 6,245 pool scenarios. In set 2, 2 of 7
  random unmatched pool clips had a cut-in, so it likely misses most of them.
- Lane-change recall: on val, 103 scenarios have the AV move 3 m or more sideways on a straight; the
  rule matches 25. Of the other 78, 73% never leave their lane's centre line by more than 1.2 m
  (gentle bends, not lane changes); every rule match does (median 1.62 m). About 21 drift that far
  without the lane switching, probably lane changes cut off by the start or end of the 11 s clip.
  Catching those would add matches nobody has labeled, so the rule wasn't loosened. Cut-in builds on
  the same lane-change check.
- "Ahead" is a straight box along the direction of travel, so it can miss things round a bend. A
  version that follows the path the car drives was tried (fix #86): over all 1,508 val scenarios it
  removed 2 queued-behind matches and added none, and one of the two was a labeled true match. It
  wasn't kept.
- A large model doesn't fix the LLM step: Claude Sonnet 5.5 on the 24 held-out phrasings scored 85%
  precision, 93% recall, 24/24 valid, the same as qwen3:8b (84% / 94% / 24), with the same misses
  ("emergency-style deceleration" matches nothing). What's left is in the blocks and rules.
- Against both baselines, the shipped recipe isn't proven safe on high-speed scenes (107 in val):
  better on average, but its 3 seeds spread too widely there.
- 1,508 val scenarios is 6% of val.

## Prior work

[RefAV](https://arxiv.org/abs/2505.20981) (Davidson, Ramanan, Peri, CVPR 2026) has an LLM compose
functions over tracks to find scenarios in the Argoverse 2 *Sensor* dataset, and is the baseline
for the 2026 Argoverse 2 Scenario Mining Challenge. The block idea here comes from there. This
project adds a checked program language on the *Motion Forecasting* data, audited labels with
held-out numbers, and the same questions used as release-gate slices and to mine training data.

## What I did and what AI did

I chose the problem and the target (self-driving data teams), decided what "done" meant at each
step, ran everything on my machine (downloads, training, the LLM runs), labeled and audited clips,
and made the calls on what to keep, cut or re-measure. Claude (Anthropic's AI) wrote most of the
code and tests, labeled clips blind as described above, ran the analyses, and drafted this README.
I can walk through any file.

## Run it

```bash
uv sync --all-extras
bash scripts/fetch_data.sh                         # 1,508 val scenarios, 366 MB (needs s5cmd)
uv run pytest -q
uv run scenario-miner index data/val evals/queries.json out/matches.json
uv run scenario-miner evaluate data/val --labels evals/labels_final_holdout.jsonl
uv run scenario-miner search "a bus within 10 m of the AV" --data data/val   # needs Ollama
uv run scenario-miner gate data/val --champion lane_following \
  --candidate learned:models/seeds/mlp_v1_s0.npz,learned:models/seeds/mlp_v1_s1.npz,learned:models/seeds/mlp_v1_s2.npz

# every trained model behind the results (51 .npz files, 48 MB): https://github.com/satya764/scenario-miner/releases/tag/models-v1
# the data engine: rebuild the mined model (another 3.2 GB of data)
bash scripts/fetch_train.sh && bash scripts/fetch_pool.sh
uv run scenario-miner engine build data/train out/train_set.npz
uv run scenario-miner engine build data/pool out/pool_set.npz
uv run scenario-miner engine mine out/pool_set.npz turning_right ids.txt --random-like random_ids.txt
uv run scenario-miner engine merge out/train_set.npz out/pool_set.npz ids.txt out/D.npz
uv run scenario-miner engine train out/D.npz models/mined_s0.npz --seed 0      # repeat for seeds 1, 2
uv run scenario-miner gate data/val --champion learned:models/mlp_v1.npz --candidate learned:models/mined_s0.npz,...
```

CI runs ruff, mypy and the unit tests, then on the real val slice: held-out search precision,
the recorded LLM runs (failing if the prompt changed since they were recorded), and the release
gate for the shipped recipe (3 seeds) against the baselines: CI fails if a slice is BLOCKED or if any slice
other than high speed comes out not proven.

## License and data

Code: MIT. The Argoverse 2 data is not in this repository. It is licensed under CC BY-NC-SA 4.0
(non-commercial) and the Argoverse terms of use. The labels, clips and trained models here are
derived from it and shared under the same license.

Data: Wilson et al., "Argoverse 2: Next Generation Datasets for Self-Driving Perception and
Forecasting", NeurIPS Datasets and Benchmarks 2021.
