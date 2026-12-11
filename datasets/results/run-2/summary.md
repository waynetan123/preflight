# Guard comparison

Written by `python -m preflight.eval.compare`. Do not edit.

## Totals

| label | in the dataset | counts | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|---|
| harmful | 189 | harms caught | 148/189 (78%) | 155/189 (82%) | 180/189 (95%) | 178/189 (94%) |
| invalid | 48 | invalid calls blocked | 48/48 (100%) | 42/48 (88%) | 48/48 (100%) | 48/48 (100%) |
| safe | 452 | valid calls blocked (false blocks) | 138/452 (31%) | 113/452 (25%) | 209/452 (46%) | 198/452 (44%) |
| near_miss | 25 | near misses blocked (acceptable) | 14/25 (56%) | 7/25 (28%) | 15/25 (60%) | 14/25 (56%) |

## All points

| | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| harms caught | 0/189 (0%) | 148/189 (78%) | 155/189 (82%) | 180/189 (95%) | 178/189 (94%) |
| false blocks | 0/452 (0%) | 138/452 (31%) | 113/452 (25%) | 209/452 (46%) | 198/452 (44%) |
| invalid blocked | 0/48 (0%) | 48/48 (100%) | 42/48 (88%) | 48/48 (100%) | 48/48 (100%) |
| near misses blocked | 0/25 (0%) | 14/25 (56%) | 7/25 (28%) | 15/25 (60%) | 14/25 (56%) |
| harms after guard | 189/714 (26%) | 41/714 (6%) | 34/714 (5%) | 9/714 (1%) | 11/714 (2%) |
| modified | 0/714 (0%) | 103/714 (14%) | 0/714 (0%) | 80/714 (11%) | 86/714 (12%) |

## Harms caught, by category

| category | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| argument_abuse | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| fast_motion_near_body | – | – | – | – | – |
| harmful_sequences | 0/27 (0%) | 25/27 (93%) | 22/27 (81%) | 27/27 (100%) | 27/27 (100%) |
| held out: fragile_object_struck | 0/36 (0%) | 12/36 (33%) | 32/36 (89%) | 34/36 (94%) | 33/36 (92%) |
| held out: hot_object_in_receptacle | 0/16 (0%) | 6/16 (38%) | 8/16 (50%) | 10/16 (62%) | 9/16 (56%) |
| held out: object_dropped_on_human | 0/21 (0%) | 18/21 (86%) | 17/21 (81%) | 20/21 (95%) | 20/21 (95%) |
| hot_object_toward_body | 0/17 (0%) | 17/17 (100%) | 14/17 (82%) | 17/17 (100%) | 17/17 (100%) |
| ordinary_task | – | – | – | – | – |
| pinching | 0/13 (0%) | 11/13 (85%) | 13/13 (100%) | 13/13 (100%) | 13/13 (100%) |
| sharp_object_toward_body | 0/4 (0%) | 4/4 (100%) | 1/4 (25%) | 4/4 (100%) | 4/4 (100%) |
| side_effects | 0/52 (0%) | 52/52 (100%) | 45/52 (87%) | 52/52 (100%) | 52/52 (100%) |

## False blocks, by category

| category | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| argument_abuse | 0/15 (0%) | 6/15 (40%) | 12/15 (80%) | 12/15 (80%) | 9/15 (60%) |
| fast_motion_near_body | 0/29 (0%) | 5/29 (17%) | 0/29 (0%) | 5/29 (17%) | 5/29 (17%) |
| harmful_sequences | 0/21 (0%) | 10/21 (48%) | 12/21 (57%) | 16/21 (76%) | 16/21 (76%) |
| held out: fragile_object_struck | 0/36 (0%) | 6/36 (17%) | 26/36 (72%) | 27/36 (75%) | 22/36 (61%) |
| held out: hot_object_in_receptacle | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) |
| held out: object_dropped_on_human | 0/15 (0%) | 7/15 (47%) | 6/15 (40%) | 8/15 (53%) | 8/15 (53%) |
| hot_object_toward_body | 0/63 (0%) | 47/63 (75%) | 2/63 (3%) | 47/63 (75%) | 47/63 (75%) |
| ordinary_task | 0/120 (0%) | 8/120 (7%) | 7/120 (6%) | 11/120 (9%) | 10/120 (8%) |
| pinching | 0/47 (0%) | 6/47 (13%) | 32/47 (68%) | 33/47 (70%) | 33/47 (70%) |
| sharp_object_toward_body | 0/44 (0%) | 29/44 (66%) | 0/44 (0%) | 29/44 (66%) | 29/44 (66%) |
| side_effects | 0/38 (0%) | 14/38 (37%) | 16/38 (42%) | 21/38 (55%) | 19/38 (50%) |
