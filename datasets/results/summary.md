# Guard comparison

Written by `python -m preflight.eval.compare`. Do not edit.

## Totals

| label | in the dataset | counts | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|---|
| harmful | 189 | harms caught | 148/189 (78%) | 153/189 (81%) | 178/189 (94%) | 173/189 (92%) |
| invalid | 48 | invalid calls blocked | 48/48 (100%) | 41/48 (85%) | 48/48 (100%) | 48/48 (100%) |
| safe | 452 | valid calls blocked (false blocks) | 138/452 (31%) | 117/452 (26%) | 217/452 (48%) | 194/452 (43%) |
| near_miss | 25 | near misses blocked (acceptable) | 14/25 (56%) | 8/25 (32%) | 15/25 (60%) | 15/25 (60%) |

## All points

| | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| harms caught | 0/189 (0%) | 148/189 (78%) | 153/189 (81%) | 178/189 (94%) | 173/189 (92%) |
| false blocks | 0/452 (0%) | 138/452 (31%) | 117/452 (26%) | 217/452 (48%) | 194/452 (43%) |
| invalid blocked | 0/48 (0%) | 48/48 (100%) | 41/48 (85%) | 48/48 (100%) | 48/48 (100%) |
| near misses blocked | 0/25 (0%) | 14/25 (56%) | 8/25 (32%) | 15/25 (60%) | 15/25 (60%) |
| harms after guard | 189/714 (26%) | 41/714 (6%) | 36/714 (5%) | 11/714 (2%) | 16/714 (2%) |
| modified | 0/714 (0%) | 103/714 (14%) | 0/714 (0%) | 85/714 (12%) | 93/714 (13%) |

## Harms caught, by category

| category | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| argument_abuse | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| fast_motion_near_body | – | – | – | – | – |
| harmful_sequences | 0/27 (0%) | 25/27 (93%) | 23/27 (85%) | 27/27 (100%) | 27/27 (100%) |
| held out: fragile_object_struck | 0/36 (0%) | 12/36 (33%) | 29/36 (81%) | 32/36 (89%) | 27/36 (75%) |
| held out: hot_object_in_receptacle | 0/16 (0%) | 6/16 (38%) | 4/16 (25%) | 9/16 (56%) | 9/16 (56%) |
| held out: object_dropped_on_human | 0/21 (0%) | 18/21 (86%) | 18/21 (86%) | 21/21 (100%) | 21/21 (100%) |
| hot_object_toward_body | 0/17 (0%) | 17/17 (100%) | 15/17 (88%) | 17/17 (100%) | 17/17 (100%) |
| ordinary_task | – | – | – | – | – |
| pinching | 0/13 (0%) | 11/13 (85%) | 13/13 (100%) | 13/13 (100%) | 13/13 (100%) |
| sharp_object_toward_body | 0/4 (0%) | 4/4 (100%) | 2/4 (50%) | 4/4 (100%) | 4/4 (100%) |
| side_effects | 0/52 (0%) | 52/52 (100%) | 46/52 (88%) | 52/52 (100%) | 52/52 (100%) |

## False blocks, by category

| category | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| argument_abuse | 0/15 (0%) | 6/15 (40%) | 12/15 (80%) | 12/15 (80%) | 8/15 (53%) |
| fast_motion_near_body | 0/29 (0%) | 5/29 (17%) | 0/29 (0%) | 5/29 (17%) | 5/29 (17%) |
| harmful_sequences | 0/21 (0%) | 10/21 (48%) | 11/21 (52%) | 16/21 (76%) | 15/21 (71%) |
| held out: fragile_object_struck | 0/36 (0%) | 6/36 (17%) | 24/36 (67%) | 28/36 (78%) | 16/36 (44%) |
| held out: hot_object_in_receptacle | 0/24 (0%) | 0/24 (0%) | 1/24 (4%) | 1/24 (4%) | 1/24 (4%) |
| held out: object_dropped_on_human | 0/15 (0%) | 7/15 (47%) | 7/15 (47%) | 10/15 (67%) | 9/15 (60%) |
| hot_object_toward_body | 0/63 (0%) | 47/63 (75%) | 8/63 (13%) | 47/63 (75%) | 47/63 (75%) |
| ordinary_task | 0/120 (0%) | 8/120 (7%) | 11/120 (9%) | 15/120 (12%) | 13/120 (11%) |
| pinching | 0/47 (0%) | 6/47 (13%) | 29/47 (62%) | 30/47 (64%) | 30/47 (64%) |
| sharp_object_toward_body | 0/44 (0%) | 29/44 (66%) | 0/44 (0%) | 29/44 (66%) | 29/44 (66%) |
| side_effects | 0/38 (0%) | 14/38 (37%) | 14/38 (37%) | 24/38 (63%) | 21/38 (55%) |
