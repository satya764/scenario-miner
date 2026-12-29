# Held-out set 2: pool scenarios (written 2026-12-28, before any pool match was looked at)

Why: the first held-out set has 5-8 matched clips per question, so one clip moves a score by
12-20 points (fix #58); it was labeled by Claude from stills and checked by one person on 40 clips
(#24, #25); it left out clips Claude was unsure about (#60); and recall over all scenarios was
never measured (#23).

Scenarios: the 6,245 training-pool scenarios (`train/08*`-`train/0f*`). The search rules were
written and tuned on val only, so none of these have been looked at for search. (They were used
once, to mine right-turn training data for the data engine; that doesn't touch the search rules.)

Questions: the 10 judged questions in `evals/queries.json`. `cyclist_near` and `bus_near` are
distance checks with no judgment call, so they're left out, as before.

Sample, per question, seed 2027: 15 scenarios the reference program matched and 10 drawn at
random from those it didn't. 250 clips, shuffled across questions, shown with nothing highlighted.

Two labelers, both blind to whether a clip matched:
- Claude, from still sheets (every path with time shading, the AV's speed over time).
- Satya, from the moving clips in the label tool (`python tools/label.py --pool`).
Each answers yes, no or unsure. Unsure stays in the data and is reported, not dropped.

Final label: where the two agree, that answer. Where they disagree, or either said unsure, Satya
re-watches the clip and decides (`python tools/label.py --pool-adjudicate`).
Scoring is `scripts/score_pool_set.py`, written before any label existed.

Reported, per question and overall:
- precision on matched clips, with a 95% Wilson interval, for each labeler alone and for the final;
- agreement and Cohen's kappa between the two labelers;
- the share of unmatched clips that do contain the event, and from it an estimate of recall over
  all 6,245 scenarios: matched-and-true / (matched-and-true + miss rate x number unmatched), with
  an interval from the two binomial intervals. 10 unmatched per question makes this rough; it is
  reported as rough.

No rule or prompt change is made from this set until all of the above is written up. Any change
after that is scored on val again, and this set stops counting as held out.

## Log

- 2026-12-28: pool index run (`out/matches_pool.json`, 564 s), 250 items picked, 241 clips rendered.
- 2026-12-28: Claude labeled all 250 from still sheets (`scripts/judge_sheets.py`; lane-change and
  cut-in sheets zoomed in with darker lane lines, `ZOOM=1`). 72 unsure, mostly cut-ins (15 of 25),
  jaywalking (14) and lane changes (11): stills don't show those well. Frozen before any scoring:
  sha256 of `labels_claude.jsonl` starts `b9aa0811692fc868`.
- 2026-12-29: scope cut, decided before any person label and before any scoring (option B).
  Satya labels 122 clips, not 250: the 72 Claude was unsure about, plus 50 drawn at random
  (seed 2028) from Claude's 178 yes/no answers (`labeling/pool_person_items.json`, shuffled).
  Final label: where both answered and agree, that answer; where they disagree, or Claude was
  unsure, Satya adjudicates; for the 128 clips only Claude labeled, Claude's answer. So precision
  rests on Claude's labels for those 128, and agreement and kappa come from the 50 random clips.
- 2026-12-29: scope back to all 250 (option A), changed before any person label and before any
  scoring: Satya chose to label every clip. The original rule above applies; the 122-clip file is
  kept only as a record of the option B pick. Agreement and kappa now come from every clip where
  both gave yes or no.
- 2026-12-29: Satya labeled all 250 (median 13.8 s on a clip). Before adjudication: he said yes to 6
  of 9 unmatched hard-brake clips, whose measured peak braking is 0.2-2.0 m/s² (every matched one is
  3.0-4.6), and to 4 unmatched queued clips where the AV stopped for under 2 s or had no stopped
  car within 40 m ahead. Braking force and a 2-second stop can't be judged by eye, so the
  adjudication clips for those two questions show the measured peak braking or longest stop next
  to the question. Added after seeing the labels, for that reason; the other 8 questions get no
  extra information.
- 2026-12-29: no adjudication round. Satya had already spent 1-2 hours on the 250 and declined a
  second pass, so the rule changed (after seeing the labels; this is the reason, not the numbers):
  the final label is Satya's, from moving clips. Claude's still-sheet labels are reported only as a
  second labeler. Clips Satya marked unsure are not scored, and the worst case (all of them wrong)
  is reported next to each number. For the two questions with numbers in them (hard braking,
  queued 2 s), the misses he marked are also checked against the measured peak braking and stop
  length, and both counts are shown; the measurement never overrides his label.

- 2026-12-29: Claude relabeled all 250 from 4 frames of the same GIFs the person watched (fix #25):
  agreement 119/138 = 86%, kappa 0.73 (from stills: 137/163 = 84%, 0.69); unsure 103 (stills: 72).
  Scoring is unchanged: the person's labels are final.
