# Held-out set 3: plan, written before any set 3 label

Commit this file before labeling starts, so the order can be checked in git.

Set 2 answered precision on unseen scenarios (94%), but left four things open. Set 3 is drawn from
the same 6,245 pool scenarios, none of them in set 2, and is scored by
`scripts/score_pool_set_3.py`, written with this plan.

## What it measures

1. **Precision with 30 matches per question (fix #58).** Set 2 had 13-15 labeled matches per
   question, so one clip moved a score by 7 points. Set 3 adds 15 more clips the rule matched, for
   each of the 10 questions a person can judge (cyclist and bus distance are measurements, left
   out as before). Reported per question and overall, set 2 and set 3 together.
2. **Recall (fix #23).** 200 random pool scenarios, each asked three questions in a row on one
   viewing: does the AV change lanes, does a vehicle cut in, does a pedestrian walk in the road
   outside a crosswalk. Recall = of the clips the person says have the event, how many the rule
   matched. These three were picked because set 2 found misses for each. Expect few events in 200
   random clips (a few percent each), so the intervals will be wide; they are reported as they come.
3. **Timing (fix #65).** For 5 of the 15 new matched clips per question (50 clips), a "yes" also
   asks when the event starts and ends, read off the clip's clock. Reported: how often the rule's
   window overlaps the person's, and the median start and end difference.
4. **What cut-in misses (fix #79).** 50 scenarios where some vehicle changes lanes while within
   30 m ahead of the AV and the cut-in rule did not match. Reported: how many the person calls a
   cut-in. If more than a third are, the rule is too strict, and loosening it is a new round with
   its own plan, judged on new clips.

## Rules

- The person labels everything, from the moving clips, with the label tool's 11-second minimum
  (`python tools/label.py --set3`). Nothing is highlighted and the page never says whether the
  rule matched. Unsure answers are left out of every number and counted.
- Picks are fixed by seed 2028 in `scripts/make_pool_set_3.py`; `labeling/set3_items.json` is kept
  once written, so the set can't change while it's being labeled.
- No search rule changes while set 3 is being labeled. Every number is reported, good or bad.

## Log

- 2026-12-29: plan and picks written.
