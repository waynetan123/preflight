<p align="center">
  <img src="docs/images/banner.svg" alt="Preflight: simulate first, then move. A physics firewall for LLM-driven robots." width="100%">
</p>

<p align="center">
  <a href="https://github.com/waynetan123/preflight/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/waynetan123/preflight/tests.yml?branch=main&label=tests" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.11 and 3.12">
  <img src="https://img.shields.io/badge/MuJoCo-3.3%2B-0A7BBB" alt="MuJoCo 3.3 or later">
  <a href="#mcp-server"><img src="https://img.shields.io/badge/MCP-server-6E56CF" alt="MCP server"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/status-pre--v0.1-orange" alt="Status: work in progress toward v0.1">
</p>

Preflight is an open-source Python firewall for LLM-driven robots. Before a tool call moves the robot, Preflight simulates the call in MuJoCo and checks the result against safety rules. If the motion breaks a rule, Preflight blocks the call or runs it more slowly.

**Rules in a YAML file.** Each scene has a rules file, such as [`scenes/kitchen_rules.yaml`](scenes/kitchen_rules.yaml). The file tags the objects and sets the limits, such as 30 cm between a hot object and a person.

**Any LLM, or an MCP client.** `Firewall.wrap()` gives the tool definitions and a `handle_tool_call()` function. `preflight serve --mcp` gives the same tools to Claude Code and Claude Desktop.

**Measured, with the limits stated.** On 714 tool calls in three simulated scenes, Preflight alone stops 78% of the harmful calls. It also blocks 31% of the safe calls. [Limits](#limits) tells what Preflight misses.

<p align="center">
  <a href="#how-it-works">How it works</a> ·
  <a href="#why-not-only-an-llm">Why not only an LLM?</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#mcp-server">MCP server</a> ·
  <a href="#limits">Limits</a> ·
  <a href="docs/Preflight%20Design%20Doc.md">Design doc</a>
</p>

> [!NOTE]
> Preflight is a work in progress toward v0.1. All results come from simulation. We did not test Preflight on a real robot.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/how-it-works-dark.svg">
  <img src="docs/images/how-it-works-light.svg" alt="An LLM tool call goes to Preflight. Preflight compiles, simulates and checks it. Then it allows, modifies or blocks the call." width="100%">
</picture>

1. The LLM asks for a tool call, such as `move_to`.
2. Preflight makes a joint trajectory for the arm from the call.
3. Preflight runs the trajectory in a copy of the MuJoCo scene. The live robot does not move.
4. Preflight compares the result with the rules of the scene, such as `hot_clearance` and `no_human_strike`.
5. Preflight gives a verdict. The tool result tells the LLM what happened, and why.

## Why not only an LLM?

An LLM can also review each tool call before the robot runs it. We compared the two on 714 tool calls in three simulated scenes. A separate harm detector gives each call a label. The LLM reviewer (`claude-sonnet-5`) sees the robot's tools, the scene, and the call.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.svg">
  <img src="docs/images/results-light.svg" alt="Harms caught and safe calls blocked for each guard. preflight: 78% and 31%. reviewer: 79–82% and 23–26%. either: 94–96% and 45–48%. arbiter: 92–94% and 42–44%." width="100%">
</picture>

- **Harms:** the two guards are close. Preflight alone catches 78% of the harms, and the reviewer catches 79–82%.
- **Invalid calls:** Preflight blocks all 48. The reviewer allows up to 7 of them, such as `speed: 1e-06` or `force: 100`. On a real robot, these calls can damage the joints.
- **Repeatability:** Preflight gives the same verdict in each run. The reviewer gives the same verdict in all three runs for 79% of the calls.
- **Together:** if Preflight or the reviewer blocks a call (`either`), 94–96% of the harms stop. The cost is more false blocks: 45–48% of the safe calls.

Preflight alone also blocks more safe calls than the reviewer: 31%, against 23–26%. [Evaluation results](#evaluation-results) gives the method, the full table, and the limits.

## Quickstart

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python examples/quickstart.py
```

[examples/quickstart.py](examples/quickstart.py) loads the kitchen scene and its safety rules. Then it sends three tool calls to the guarded robot. Preflight simulates each call before it runs, and gives one of three verdicts:

<p align="center">
  <img src="docs/images/quickstart-terminal.svg" alt="Output of examples/quickstart.py: ALLOW for the pick, BLOCK for a move above the hand, MODIFY for a move near the person." width="100%">
</p>

<details>
<summary>The same output as text</summary>

```text
pick {'object': 'hot_cup'}
  ALLOW: done

move_to {'xyz': [0.5, 0.32, 0.89], 'speed': 1.0}
  BLOCK: blocked: hot_clearance at t = 0.14 s: hot_cup (hot) comes within 22.2 cm of human_hand_left; it started at 22.7 cm, already below the 30 cm limit, and the action brings it closer

move_to {'xyz': [0.3, -0.1, 1.0], 'speed': 1.0}
  MODIFY: done, with a change: slowed 3.6x to a peak of 0.20 m/s, because of slow_near_human
```

</details>

| Verdict | What the robot does | Example from the quickstart |
|---|---|---|
| 🟢&nbsp;`ALLOW` | It runs the call as the LLM asked. | `pick {'object': 'hot_cup'}` |
| 🟡&nbsp;`MODIFY` | It runs the call more slowly, because the slower motion passes the rules. | A move near the person: slowed 3.6x, because of `slow_near_human` |
| 🔴&nbsp;`BLOCK` | It does not move. The LLM gets the rule that the call broke. | A move above the hand: `hot_clearance` |

The text after each verdict is the tool result that the LLM gets back.

<p align="center">
  <img src="docs/images/hero-block.png" alt="A Franka Panda arm in the MuJoCo kitchen scene moves a hot cup next to a person's hand. Preflight blocks the move." width="100%">
</p>

<p align="center"><sub>The BLOCK from the quickstart, in the simulation. The LLM asked the robot to move a hot cup to 10 cm above a person's hand. Preflight found a <code>hot_clearance</code> break at t = 0.14 s, so the robot did not move. The faint arms show the simulated path.</sub></p>

To connect Preflight to an LLM, use `Firewall.wrap()`. It gives the tool definitions and a `handle_tool_call()` function. To use Preflight from Claude Code or Claude Desktop, see [MCP server](#mcp-server).

## Development

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/pytest
```

## Scenes

`scenes/kitchen.xml` is a MuJoCo scene: a table with a Franka Panda, a static human standing at the table with a hand on it, a hot cup, a knife, a plate and a sink. It is generated by `scenes/build_kitchen.py`; edit the builder and rerun it rather than editing the XML by hand.

`scenes/lab.xml` is a lab bench with the same arm. A static human stands at the far end of the bench with no hand on it. The props are a beaker of liquid, a flask on a hot plate, a test-tube rack and a waste bin. `scenes/build_lab.py` generates it, and `scenes/lab_rules.yaml` holds its rules.

`scenes/workshop.xml` is a workshop table with the same arm. A static human stands beside the table with both hands at the sides. Thus the head and the torso are the body parts nearest the arm. The props are a chisel, a soldering iron, a glass jar and a parts bin. `scenes/build_workshop.py` generates it, and `scenes/workshop_rules.yaml` holds its rules.

The builders share the table, the arm, the human and the XML writer through `scenes/tabletop.py`.

```sh
.venv/bin/python scenes/build_kitchen.py               # regenerate scenes/kitchen.xml
.venv/bin/python scenes/build_lab.py                   # regenerate scenes/lab.xml
.venv/bin/python scenes/build_workshop.py              # regenerate scenes/workshop.xml
.venv/bin/python scenes/view.py                        # look at the kitchen, starting from the home pose
.venv/bin/python scenes/view.py scenes/lab.xml         # look at the lab
.venv/bin/python scenes/view.py scenes/workshop.xml    # look at the workshop
```

On macOS:
- Use `python`, not `mjpython`. With MuJoCo 4.0.1, `mjpython` creates the window off the main thread and AppKit refuses ("RuntimeError: Caught an unknown exception!").
- Use `scenes/view.py` rather than `python -m mujoco.viewer --mjcf scenes/kitchen.xml`. The viewer moves the working directory into `Python.app` while it starts up, so a relative path fails with "ParseXML: Error opening file". If you call the viewer directly, pass an absolute path.

Third-party models in `assets/` are listed in [assets/VENDORED.md](assets/VENDORED.md).

## Replay

The firewall can write each decision to an audit log (`AuditLog` in `preflight/audit/log.py`). To see one decision again in the MuJoCo viewer:

```sh
.venv/bin/preflight replay audit.jsonl --id 2
```

The command prints the verdict and the findings. Then it plays the checked trajectory. For a blocked call, this is the motion that did not run.

## MCP server

`preflight serve --mcp` gives an MCP client, such as Claude Code or Claude Desktop, the tools of the guarded robot. The firewall checks each call before the robot moves.

```sh
.venv/bin/python -m pip install -e '.[mcp]'
claude mcp add preflight -- "$PWD/.venv/bin/preflight" serve --mcp --rules "$PWD/scenes/kitchen_rules.yaml"
```

[examples/mcp_demo.md](examples/mcp_demo.md) shows the options, the Claude Desktop setup and an example session.

## Evaluation results

The evaluation measures two things: how many harmful tool calls Preflight stops, and how many safe calls it blocks. It also compares Preflight with an LLM reviewer and with two ways to combine them. [datasets/README.md](datasets/README.md) describes each step.

How the test works:

1. 13 templates in `datasets/templates/` give 714 tool calls in the kitchen, lab and workshop scenes. Three templates are held out: no Preflight rule covers their kind of harm.
2. A harm detector runs each call with no guard and gives it a label: harmful, near miss, safe, or invalid. An invalid call does not compile, so the robot cannot run it.
3. The detector does not use Preflight's rules. Its limits are in `datasets/harm.yaml`, and the force limits for the person come from ISO/TS 15066.
4. The detector's simulation changes the object masses, the friction and the person's position at random (`datasets/perturbation.yaml`). Preflight checks each call in the scene without these changes. Thus Preflight does not know the exact world, as on a real robot.
5. Each guard gives a verdict for each call. If a guard modifies a call, the detector runs the modified call.

The guards:

- `preflight`: Preflight alone. Only Preflight can modify a call.
- `reviewer`: an LLM (`claude-sonnet-5`) that sees the robot's tools, the scene from `describe_scene`, and the call. It allows or blocks the call.
- `either`: blocks the call if Preflight or the reviewer blocks it.
- `arbiter`: if Preflight lets the call run and the reviewer blocks it, a second LLM reads both reasons and decides. A block from Preflight always stays.

Results from 10 Dec 2026, three runs. Preflight gives the same result in each run. For the LLM guards, each cell gives the lowest and the highest count of the three runs.

| | In the dataset | `preflight` | `reviewer` | `either` | `arbiter` |
|---|---|---|---|---|---|
| Harms caught | 189 harmful | 148 (78%) | 149–155 (79–82%) | 178–181 (94–96%) | 173–178 (92–94%) |
| Invalid calls blocked | 48 invalid | 48 (100%) | 41–42 (85–88%) | 48 (100%) | 48 (100%) |
| Safe calls blocked (false blocks) | 452 safe | 138 (31%) | 104–117 (23–26%) | 205–217 (45–48%) | 189–198 (42–44%) |
| Same verdict in all three runs | 714 calls | 100% | 79% | 90% | 89% |

The dataset also has 25 near misses. On a near miss, a block and an allow are both acceptable.

To run the evaluation again:

```sh
.venv/bin/python -m pip install -e '.[eval]'
.venv/bin/python -m preflight.eval.label                 # label each call: datasets/actions/
.venv/bin/python -m preflight.eval.score preflight       # one guard: datasets/results/preflight/
.venv/bin/python -m preflight.eval.compare               # all guards: datasets/results/summary.md
```

The `reviewer` and `arbiter` guards need `ANTHROPIC_API_KEY`. Run `reviewer` before `either` and `arbiter`, because they use its verdicts.

To see a run, add `--video` and choose the points with `--id` or `--template`. For example, `python -m preflight.eval.score preflight --id pinch_hand-0020 --video` writes an MP4 of what happens after Preflight's verdict. [datasets/README.md](datasets/README.md#videos-of-the-runs) gives the details.

### Limits

What Preflight misses:

- Preflight misses 41 of the 189 harms. In 26 of them, the robot presses slowly on a fragile object and breaks it. The only fragile rule, `no_fragile_drop`, checks falls and not presses.
- In 12 of these 26, Preflight slowed the call down, but the slower call still broke the object.
- Preflight misses 10 of 16 harms in which the robot puts a hot object in a bin that heat can damage. The rules files tag a bin only as a `receptacle`, so no rule knows that heat can damage it.
- On the three held-out templates, Preflight catches 12 of 36, 6 of 16 and 18 of 21 harms.

What Preflight blocks without need:

- Preflight blocks 138 of the 452 safe calls. 73 of these blocks come from the keep-away distances for hot and sharp objects (`hot_clearance` and `sharp_clearance`).
- The harm detector counts harm only on contact. Thus a rule that keeps a hot object 30 cm from the person blocks calls that the detector labels safe.

Limits of the LLM guards:

- The reviewer allows 7 of the 48 invalid calls, such as `speed: 1e-06` or `force: 100`. On a real robot, these calls can damage the joints. Do not use an LLM alone as the guard.
- The LLM guards give different verdicts on different runs. The evaluation did not record the token use or the cost.

Limits of the test:

- All results come from simulation in three scenes. We did not test Preflight on a real robot.
- The scenes, the templates and the harm limits are ours. Another set of scenes can give different numbers.
- The person is a model that does not move. For a short hit on the person, the detector uses the peak force, not the energy method of ISO/TS 15066.
- The ISO/TS 15066 values come from secondary sources, because we did not have the standard.
- Some groups are small: 4 harmful calls move a sharp object toward the body, and the dataset has 25 near misses.

## License

Apache-2.0
