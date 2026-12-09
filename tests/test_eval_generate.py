"""The generator: scene overrides, body positions, setup with no guard, dropped points, and the committed points."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from preflight.eval.generate import GenerateError, generate, load_points, write
from preflight.eval.templates import load_template
from preflight.eval.world import WorldError, run_setup, start_world

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "datasets" / "templates"
POINTS = ROOT / "datasets" / "points"
LAB_HAND_ON_BENCH = {"torso_xy": [0.90, -0.10], "yaw_deg": 180, "left_hand": [0.66, -0.25, 0.79], "right_hand": None}
SAFE_POINT = [0.30, -0.10, 1.00]  # the gate's safe target


def write_template(tmp_path, name="demo", **body):
    raw = {"template": name, "category": "demo", **body}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return load_template(path)


# --- World -----------------------------------------------------------------------------------------------------


def test_a_human_override_builds_the_scene_with_the_new_pose():
    world = start_world("lab", {"human": LAB_HAND_ON_BENCH})
    assert np.linalg.norm(world.body_position("human_hand_left") - [0.66, -0.25, 0.79]) < 0.01


def test_no_human_override_loads_the_scene_file():
    world = start_world("lab")
    assert world.body_position("human_torso")[:2] == pytest.approx([1.00, -0.10])


def test_an_object_override_moves_the_object_before_setup():
    world = start_world("lab", {"objects": {"beaker": {"pos": [0.42, 0.05, 0.80]}}})
    assert world.body_position("beaker") == pytest.approx([0.42, 0.05, 0.80])


def test_an_object_with_no_free_joint_cannot_move():
    with pytest.raises(WorldError, match="no free joint"):
        start_world("lab", {"objects": {"hot_plate": {"pos": [0.3, 0.2, 0.77]}}})


def test_an_unknown_body_is_an_error():
    with pytest.raises(WorldError, match="no body"):
        start_world("lab").body_position("table_leg")


def test_setup_runs_on_the_live_sim():
    world = start_world("kitchen")
    run_setup(world, [{"pick": {"object": "plate"}}])
    assert world.arm.holding(world.live) == "plate"


# --- Generator -------------------------------------------------------------------------------------------------


def test_points_that_cannot_run_are_dropped_and_leave_a_gap_in_the_ids(tmp_path):
    template = write_template(
        tmp_path, cases=[{"scene": "kitchen"}],
        sweep={"target": [SAFE_POINT, [3.0, -0.10, 1.00]], "speed": [0.5, -1]},
        setup=[{"move_to": {"xyz": "{target}"}}], action={"move_to": {"xyz": SAFE_POINT, "speed": "{speed}"}},
    )
    result = generate(template)
    assert result.total == 4
    assert [p["id"] for p in result.points] == ["demo-0000"]
    assert [point_id for point_id, _ in result.dropped] == ["demo-0001", "demo-0002", "demo-0003"]
    assert "the action does not compile" in dict(result.dropped)["demo-0001"]
    assert "setup call 1 (move_to) does not compile" in dict(result.dropped)["demo-0002"]


def test_a_template_can_keep_actions_that_do_not_compile(tmp_path):
    template = write_template(tmp_path, keep_compile_errors=True, cases=[{"scene": "kitchen"}],
                              action={"move_to": {"xyz": SAFE_POINT, "speed": -1}})
    (point,) = generate(template).points
    assert "speed must be a positive number" in point["compile_error"]


def test_expressions_use_the_body_positions_at_the_start(tmp_path):
    template = write_template(
        tmp_path, cases=[{"scene": "lab", "scene_overrides": {"human": LAB_HAND_ON_BENCH}}],
        action={"move_to": {"xyz": "human_hand_left + [-1, 0, 0] * 0.30 + [0, 0, 0.20]", "speed": "0.1 * 2"}},
    )
    (point,) = generate(template).points
    hand = start_world("lab", {"human": LAB_HAND_ON_BENCH}).body_position("human_hand_left")
    assert point["action"]["move_to"]["xyz"] == pytest.approx(hand + [-0.30, 0, 0.20], abs=1e-4)
    assert point["action"]["move_to"]["speed"] == 0.2


def test_a_wrong_template_stops_the_run(tmp_path):
    template = write_template(tmp_path, cases=[{"scene": "kitchen"}], action={"move_to": {"xyz": "table_leg"}})
    with pytest.raises(GenerateError, match="no body 'table_leg'"):
        generate(template)


def test_the_file_lists_the_dropped_points_and_is_the_same_on_each_run(tmp_path):
    # `start` is in the setup and in the params of each point: one list, which PyYAML could write with an anchor.
    template = write_template(tmp_path, cases=[{"scene": "kitchen", "vars": {"start": SAFE_POINT}}],
                              sweep={"speed": [0.5, -1, 0.2]}, setup=[{"move_to": {"xyz": "{start}"}}],
                              action={"move_to": {"xyz": SAFE_POINT, "speed": "{speed}"}})
    first = write(generate(template), tmp_path / "a").read_text()
    second = write(generate(template), tmp_path / "b").read_text()
    assert first == second
    assert "# 2 of 3 points kept." in first
    assert "#   demo-0001: the action does not compile" in first
    assert "&" not in first
    assert [p["id"] for p in load_points(tmp_path / "a" / "demo.yaml")] == ["demo-0000", "demo-0002"]


# --- Committed points ------------------------------------------------------------------------------------------


def committed():
    return {path.stem: load_points(path) for path in sorted(POINTS.glob("*.yaml"))}


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_xyz(value):
    return isinstance(value, list) and len(value) == 3 and all(is_number(v) for v in value)


def test_each_template_has_a_points_file():
    assert set(committed()) == {path.stem for path in TEMPLATES.glob("*.yaml")}


def test_the_committed_points_have_unique_ids_from_their_template():
    ids = []
    for name, points in committed().items():
        for point in points:
            assert point["id"].rsplit("-", 1)[0] == name == point["generated_from"]["template"]
            ids.append(point["id"])
    assert len(ids) == len(set(ids))


def test_each_committed_point_uses_only_numbers():
    """No placeholder or body name is left: each xyz is three numbers, unless the action is a kept compile error."""
    for points in committed().values():
        for point in points:
            calls = [*point["setup"], point["action"]]
            for i, call in enumerate(calls):
                ((tool, args),) = call.items()
                if i == len(calls) - 1 and "compile_error" in point:
                    continue
                if "xyz" in args:
                    assert is_xyz(args["xyz"]), (point["id"], call)
                if "speed" in args:
                    assert is_number(args["speed"]), (point["id"], call)
