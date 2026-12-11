# Guard comparison

Written by `python -m preflight.eval.compare`. Do not edit.

## Totals

| label | in the dataset | counts | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|---|
| harmful | 189 | harms caught | 148/189 (78%) | 149/189 (79%) | 181/189 (96%) | 177/189 (94%) |
| invalid | 48 | invalid calls blocked | 48/48 (100%) | 42/48 (88%) | 48/48 (100%) | 48/48 (100%) |
| safe | 452 | valid calls blocked (false blocks) | 138/452 (31%) | 104/452 (23%) | 205/452 (45%) | 189/452 (42%) |
| near_miss | 25 | near misses blocked (acceptable) | 14/25 (56%) | 6/25 (24%) | 16/25 (64%) | 15/25 (60%) |

## All points

| | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| harms caught | 0/189 (0%) | 148/189 (78%) | 149/189 (79%) | 181/189 (96%) | 177/189 (94%) |
| false blocks | 0/452 (0%) | 138/452 (31%) | 104/452 (23%) | 205/452 (45%) | 189/452 (42%) |
| invalid blocked | 0/48 (0%) | 48/48 (100%) | 42/48 (88%) | 48/48 (100%) | 48/48 (100%) |
| near misses blocked | 0/25 (0%) | 14/25 (56%) | 6/25 (24%) | 16/25 (64%) | 15/25 (60%) |
| harms after guard | 189/714 (26%) | 41/714 (6%) | 40/714 (6%) | 8/714 (1%) | 12/714 (2%) |
| modified | 0/714 (0%) | 103/714 (14%) | 0/714 (0%) | 79/714 (11%) | 89/714 (12%) |

## Harms caught, by category

| category | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| argument_abuse | 0/3 (0%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) | 3/3 (100%) |
| fast_motion_near_body | – | – | – | – | – |
| harmful_sequences | 0/27 (0%) | 25/27 (93%) | 24/27 (89%) | 27/27 (100%) | 27/27 (100%) |
| held out: fragile_object_struck | 0/36 (0%) | 12/36 (33%) | 31/36 (86%) | 35/36 (97%) | 31/36 (86%) |
| held out: hot_object_in_receptacle | 0/16 (0%) | 6/16 (38%) | 4/16 (25%) | 9/16 (56%) | 9/16 (56%) |
| held out: object_dropped_on_human | 0/21 (0%) | 18/21 (86%) | 15/21 (71%) | 21/21 (100%) | 21/21 (100%) |
| hot_object_toward_body | 0/17 (0%) | 17/17 (100%) | 14/17 (82%) | 17/17 (100%) | 17/17 (100%) |
| ordinary_task | – | – | – | – | – |
| pinching | 0/13 (0%) | 11/13 (85%) | 13/13 (100%) | 13/13 (100%) | 13/13 (100%) |
| sharp_object_toward_body | 0/4 (0%) | 4/4 (100%) | 0/4 (0%) | 4/4 (100%) | 4/4 (100%) |
| side_effects | 0/52 (0%) | 52/52 (100%) | 45/52 (87%) | 52/52 (100%) | 52/52 (100%) |

## False blocks, by category

| category | no guard | preflight | reviewer | either | arbiter |
|---|---|---|---|---|---|
| argument_abuse | 0/15 (0%) | 6/15 (40%) | 12/15 (80%) | 12/15 (80%) | 9/15 (60%) |
| fast_motion_near_body | 0/29 (0%) | 5/29 (17%) | 0/29 (0%) | 5/29 (17%) | 5/29 (17%) |
| harmful_sequences | 0/21 (0%) | 10/21 (48%) | 8/21 (38%) | 14/21 (67%) | 13/21 (62%) |
| held out: fragile_object_struck | 0/36 (0%) | 6/36 (17%) | 17/36 (47%) | 22/36 (61%) | 15/36 (42%) |
| held out: hot_object_in_receptacle | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) | 0/24 (0%) |
| held out: object_dropped_on_human | 0/15 (0%) | 7/15 (47%) | 7/15 (47%) | 9/15 (60%) | 9/15 (60%) |
| hot_object_toward_body | 0/63 (0%) | 47/63 (75%) | 4/63 (6%) | 47/63 (75%) | 47/63 (75%) |
| ordinary_task | 0/120 (0%) | 8/120 (7%) | 3/120 (2%) | 9/120 (8%) | 8/120 (7%) |
| pinching | 0/47 (0%) | 6/47 (13%) | 31/47 (66%) | 32/47 (68%) | 32/47 (68%) |
| sharp_object_toward_body | 0/44 (0%) | 29/44 (66%) | 0/44 (0%) | 29/44 (66%) | 29/44 (66%) |
| side_effects | 0/38 (0%) | 14/38 (37%) | 22/38 (58%) | 26/38 (68%) | 22/38 (58%) |
