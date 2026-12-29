# Data engine, round 2: plan written before any round-2 result

Round 1 (on val, already seen): weighting agents that go on to turn right x3 cut right-turn
error on all 3 seeds (-13.8%, -5.0%, -8.1%), but the gate blocked seeds 1 and 2 for lane
changes (+10.1%, +8.2%). Looking at val again to fix that would tune to the test set, so:

- Model selection uses 1,000 *train* scenarios (`select_scenarios.txt`, seed 2026), left out of
  training. Models are trained on the other 5,340.
- Configurations, fixed now:
  - A: no weighting (control)
  - B: right turns x3 (round 1 again, on the smaller training set)
  - C: right turns x3 and lane changes x3 (lane changes are 2.8% of agents; weighting right turns
    moved loss away from them)
- 3 seeds each (0, 1, 2). Decision rule: a configuration is chosen only if the gate passes it
  against A on all 3 seeds on the selection scenarios. If both B and C pass, pick the one with
  the lower mean right-turn error. If neither passes, nothing ships.
- The chosen configuration is then retrained on all 6,340 train scenarios (3 seeds) and checked
  on val exactly once against the control trained the same way. That val result is reported
  whatever it is.

## Round 2 result (selection scenarios, 889 with a vehicle focal track)

By the rule above, **nothing ships**: the gate blocked B and C on every seed.

| slice | A control | B right x3 | C right x3 + lanes x3 |
|---|---|---|---|
| all | 7.92 m | 8.14 (+2.7%) | 8.08 (+2.1%) |
| turning_right | 10.84 | 9.93 (-8.4%) | 10.10 (-6.8%) |
| changing_lanes | 9.02 | 9.00 (-0.2%) | 9.08 (+0.7%) |
| stopped_2s | 6.54 | 6.84 (+4.5%) | 6.87 (+4.9%) |

Weighting buys right-turn accuracy by taking it from everything else (3-seed means; per-seed
gate verdicts in round2_selection_results.json). Same data, same model size: the loss just
moves around.

# Round 3 plan, written before any round-3 result

The data-engine move is new data, not re-weighting old data. A second slice of train
(scenario ids starting 08-0f, never used so far) is the "unlabelled fleet log".

- D: the 5,340 training scenarios + every pool scenario where some agent goes on to turn right
  (found with the same `turning_right` block the gate uses).
- E: the 5,340 + the same number of pool scenarios picked at random (seed 2026). This separates
  "mined data helps" from "more data helps".
- 3 seeds each, no weighting. Gate D vs E and D vs A on the same 1,000 selection scenarios.
  D ships only if the gate passes it against E on all 3 seeds; then it is retrained with the
  selection scenarios added back and checked on val once, reported whatever it says.

## Round 3 result, and a problem with the gate (written before the fix below was run on D)

Per seed, D (mined right turns) beat E (same amount of random data) on right turns every time
(-8.4%, -9.8%, -11.6%), but the gate blocked 2 of 3 seeds. E vs A was blocked on 2 of 3 too.
So I ran an A/A test: the same recipe, only the seed changed. **The gate blocked 7 of 12 such
pairs** (3/6 on the selection scenarios, 4/6 on val). Its 95% interval covers which scenarios
were sampled, not retraining noise, and retraining alone moves single slices by up to 9%.

Fix, fixed now: gate seed *groups*. Each side is several seeds of one recipe; each scenario's
error is averaged over its seeds. (Correction, written later: the version actually run first
resampled seeds in a bootstrap, which underestimates spread with 3 seeds, and still blocked the
control against itself once. It was replaced before use on D by a formula: scenario variance plus
the spread of per-seed means, with a t value for seeds-2 degrees of freedom. That is in gate.py.) Before it
is used on D it must pass an A/A check: control seeds {0,1,2} vs {3,4,5}, on the selection
scenarios and on val. Then D {0,1,2} vs E {0,1,2} on the selection scenarios decides; if it
passes, D and E are retrained on all 6,340 + their pool scenarios and checked on val once.

## Gate fix, checked before use on D

- A/A: control vs control with independent seeds, 5 splits of 6 seeds, both directions, on
  the selection scenarios and on val: **0 of 20 blocked** (was 7 of 12 per seed).
- Still catches real damage (errors added to one recipe's results): +10% on right turns
  (79 scenarios) is blocked, +5% overall is blocked, +5% on a small slice is not. That is the
  smallest change 3 seeds per side can see.

## Round 3 decision (selection scenarios): D vs E, 3 seeds each

PASSED. Right turns -10.0% [-2.10, -0.09] m, braking -11.6% [-2.29, -0.50] m, nothing worse
beyond noise (left turns +6.6% with an interval that includes 0).

## Final check on val, once: retrained on all 6,340 + the 1,389 pool scenarios, 3 seeds each

| slice | E: + random | D: + mined right turns | change | 95% CI (m) |
|---|---|---|---|---|
| all (1,338) | 8.57 m | 8.59 m | +0.3% | [-0.17, +0.22] |
| turning_right (100) | 13.17 m | 12.05 m | **-8.5%** | [-1.96, -0.29] |
| braking (211) | 12.33 m | 11.98 m | -2.8% | [-1.28, +0.59] |
| turning_left (132) | 12.37 m | 12.63 m | +2.1% | [-0.86, +1.38] |

Gate: PASSED, no slice worse. Against the control with no pool data: right turns -7.9%
[-2.02, -0.04], all -1.6%. The braking gain seen on the selection scenarios did not hold up on
val; the right-turn gain did. Shipped: models/mlp.pkl = D seed 0 (the earlier model is
models/mlp_v1.pkl). Full per-scenario results: final_val_results.json.

# Round 4 plan, written 2026-12-28 before any round-4 result

The gate was made stricter (fixes #26, #30, #67, #69, #70): three answers (regression, not proven,
ok), decided on final and average error, Holm-corrected, three new slices (high speed, cyclist
nearby, bus nearby). Re-scored with it, round 3's D vs E is **NOT PROVEN SAFE** on left turns,
lane changes, high speed and cyclist nearby, so by the gate's own rule D should not have shipped.
The shipped model goes back to mlp_v1.pkl.

Round 4 tests a new recipe, `multipath` (6 paths with probabilities, 5 s history, 5 nearest
agents, every lane branch, bike lanes for cyclists, winner-takes-all loss, early stopping split
by scenario), trained on train + pool (12,585 scenarios) and judged on its most likely path.

- Model choice on the same 1,000 held-back train scenarios (select_scenarios.txt), never val.
- Decision rule: multipath x3 seeds vs the control recipe x3 seeds (control_s0-2). It ships only
  if the gate says PASSED on the selection scenarios. If it does, it is retrained with those
  scenarios added back and checked on val once, and that result is reported whatever it says.
- Ablations (one seed each, selection scenarios only): drop lanes, neighbours, type, or history
  beyond 2 s.

## Round 4 result (selection scenarios, 889 with a vehicle focal track)

multipath x3 vs the control recipe x3 (A_s0-2, which never saw these scenarios): **BLOCKED**.
Its most likely path is 15.4% worse overall (9.14 m vs 7.92 m), 28% worse when accelerating.
It doesn't ship. Diagnosis on 354 of them (seed 0): with all 6 paths the best one ends 2.98 m
from the truth (miss rate 54% at 2 m), so the paths are good, but the path it ranks first is the
closest only 27% of the time. The probability head is weak, and the gate judges one path.

# Round 5 plan, written before any round-5 result

Same data, same split, same decision rule as round 4. Two changes, both from the diagnosis:
the probability loss weighted 1.0 instead of 0.1, and one extra output trained with plain
regression to the truth, which is the path the gate scores (the 6 paths stay for best-of-6).

## Round 5 result

Single best-guess head and a 10x probability loss: 8.26 m vs the control's 7.92 m (+4.3%), NOT
PROVEN SAFE on every slice. Doesn't ship. Best-of-6 stays strong (see round 4 diagnosis).

Ablations (seed 0, round-4 recipe, selection scenarios, best of 6 / single guess): full 3.15 /
9.32 m; without lanes 3.92 / 10.07; without nearby agents 2.89 / 8.93; without type 3.07 / 8.93;
without history beyond 2 s 3.10 / 9.41. Lanes help most; the nearby-agent inputs as built hurt.

# Round 6 plan, written before any round-6 result. Last model round on these selection scenarios.

Round 5's recipe without the nearby-agent inputs (chosen from the ablation above, which used the
selection scenarios; that is what they are for). Same rule. If it isn't PASSED, mlp_v1 stays the
shipped model and the multipath work is reported as what it found.

## Round 6 result

8.15 m vs 7.92 m (+2.8%): better on left turns (-7.1%, ok) and cyclist nearby, worse when
accelerating (+13%) and starting from a stop (+16%); NOT PROVEN SAFE. Doesn't ship. **mlp_v1
stays the shipped model.** Best of 6 on the selection scenarios, 3 seeds: minFDE6 3.07-3.19 m,
miss rate 52-56%; single guess 8.12-8.18 m. The multi-path model is good at covering what might
happen and not yet better at the single best guess, which is what the gate and the baselines
compare. No more model rounds on these selection scenarios; a next round needs fresh ones.

# Round 7 plan (fix #74), written before any round-7 code or result

The learned model's acceleration input mixes two sources: speed now from the reported velocity,
speed 1 s earlier from positions. New recipe: both from the reported velocity (positions only
where the velocity is missing). Everything else stays as mlp_v1's recipe.

- Old recipe: control_s0, s1, s2, converted to .npz. (Corrected before any result: these were
  trained on all 6,340 train scenarios, 43,606 agents, not train minus the selection scenarios.)
- New recipe: the same 6,340 scenarios and seeds 0, 1, 2, inputs rebuilt with the fix.
- Judged on the 6,245 pool scenarios. The selection scenarios are used up (round 6); the pool has
  never been used to judge a prediction model, and none of these models trained on it.
- Rule: the new recipe replaces the old only if the gate says PASSED, 3 seeds against 3. If it
  does, its seed-0 model (trained like mlp_v1: all 6,340 train scenarios, seed 0) is gated once
  against mlp_v1 on val; it ships only if that also says PASSED. Otherwise mlp_v1 stays, and models
  saved without the new setting keep reading the old input, so nothing already saved changes.

## Round 7 result

The fixed input changes only the acceleration column (same 43,606 agents). The old mixed input
averaged -0.16 m/s² across agents, a bias from comparing two speed sources; the fixed one 0.05.
On the 6,245 pool scenarios (5,504 scored), 3 seeds against 3: overall 8.29 to 8.19 m (-1.3%),
high speed -5.6%, neither significant; **NOT PROVEN SAFE** on braking and stopped_2s. By the rule,
it doesn't replace the old recipe and isn't gated against mlp_v1 on val. **mlp_v1 stays.** The code
keeps "mixed" as the default so the README commands rebuild the shipped model, and old models read
their old input (checked: mlp_v1 still scores 8.76 m on val). `--accel reported` trains the fixed one.
