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
error is averaged over its seeds, and the bootstrap resamples both scenarios and seeds. Before it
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
