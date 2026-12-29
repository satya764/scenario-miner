# Audit adjudication (2026-12-28)

Satya re-answered 40 random clips blind. Before any change: 30/40 agree (75%, kappa 0.45).

8 of the 40 were the two distance questions, which said "close" with no number. Answers to those
disagreed with each other (a bus 10.2 m away was "close", one 6.7 m away was not), so both questions
now state a distance (cyclist 5 m, bus 10 m) and are labelled by measurement (labels_measured.jsonl).
Buses were drawn in nearly the same grey as cars; they are now amber with a BUS tag.

On the other 32: 26/32 agree (81%, kappa 0.57). How each disagreement was settled:

| question | clip | Claude | Satya | final | why |
|---|---|---|---|---|---|
| ego_lane_change | 09de7f57 | no | yes | yes | Satya right: lane offsets show a shift into the next lane in the first second |
| unprotected_left | 0cfea822 | no | yes | yes | Satya right: an oncoming car is moving toward the AV (slowly, ~1 m/s) as it finishes the left |
| ped_in_crosswalk_ahead | 06e329c4 | no | yes | no | kept: the only pedestrian is beside the road, no one is in a crosswalk |
| ped_in_crosswalk_ahead | 09e0d496 | yes | no | unsure | pedestrians stand at crosswalk edges; can't tell in from beside |
| queued_behind_stopped | 0bce86c9 | no | yes | unsure | AV waits at the stop line; the stopped car is across the intersection, not directly ahead |
| unprotected_left | 010cc179 | no | yes | unsure | left turn, but traffic is crossing or parked, not clearly coming the other way |
