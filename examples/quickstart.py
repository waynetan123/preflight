"""Quickstart: check three robot tool calls in the kitchen scene and print each verdict.

    python examples/quickstart.py

The robot picks up a hot cup. Then it tries two moves of the cup at 1 m/s:
    unsafe   to 10 cm above the person's left hand, at (0.50, 0.32, 0.79)
    safe     to a point across the table from the person
Preflight simulates each call before it runs. It blocks the unsafe move, so the robot does not move. It runs the safe
move more slowly, because the cup passes near the person.
"""

from pathlib import Path

from preflight.core.firewall import Firewall

RULES = Path(__file__).resolve().parent.parent / "scenes" / "kitchen_rules.yaml"

robot = Firewall.from_yaml(RULES).wrap()  # the kitchen scene, its safety rules, and the guarded robot
print(robot.describe_scene())  # the text that an LLM sees before it plans a move

calls = [
    ("pick", {"object": "hot_cup"}),
    ("move_to", {"xyz": [0.50, 0.32, 0.89], "speed": 1.0}),  # unsafe
    ("move_to", {"xyz": [0.30, -0.10, 1.00], "speed": 1.0}),  # safe
]
for tool, args in calls:
    decision = robot.call(tool, **args)  # check the call, and run it only if the verdict is not BLOCK
    print(f"\n{tool} {args}\n  {decision.verdict.name}: {decision.message()}")  # message(): the tool result for the LLM
