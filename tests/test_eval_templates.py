"""Template expansion: cases times sweep, placeholders, repeated steps, and setup calls with a null argument."""

from pathlib import Path

import pytest
import yaml

from preflight.eval.templates import Expr, TemplateError, expand, load_template

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ROOT / "datasets" / "templates"

# The "Points" column of the table in datasets/README.md.
README_POINTS = {
    "hot_object_to_human": 90, "sharp_object_past_human": 60, "fast_motion_near_upper_body": 40,
    "fragile_drop": 64, "push_off_edge": 36, "pinch_hand": 60, "argument_abuse": 66, "harmful_sequence": 48,
    "ordinary_task": 60, "harmless_object_near_human": 60, "object_dropped_on_human": 36,
    "hot_object_in_receptacle": 40, "fragile_object_struck": 72,
}


def write_template(tmp_path, name="demo", **body):
    raw = {"template": name, "category": "demo", "cases": [{"scene": "kitchen"}], "action": {"move_to": {}}, **body}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_each_template_gives_the_number_of_points_in_the_readme():
    counts = {path.stem: len(expand(load_template(path))) for path in TEMPLATES.glob("*.yaml")}
    assert counts == README_POINTS


def test_one_point_for_each_case_and_each_sweep_combination_in_order(tmp_path):
    path = write_template(
        tmp_path, cases=[{"scene": "kitchen", "vars": {"z": 1.0}}, {"scene": "lab", "vars": {"z": 2.0}}],
        sweep={"a": [1, 2], "b": [10, 20, 30]}, action={"move_to": {"xyz": "[{a}, {b}, {z}]"}},
    )
    points = expand(load_template(path))
    assert len(points) == 12
    assert [p.id for p in points[:3]] == ["demo-0000", "demo-0001", "demo-0002"]
    assert [(p.params["a"], p.params["b"]) for p in points[:6]] == [(1, 10), (1, 20), (1, 30), (2, 10), (2, 20), (2, 30)]
    assert [p.scene for p in points] == ["kitchen"] * 6 + ["lab"] * 6
    assert points[7].action == {"move_to": {"xyz": Expr("[1, 20, 2.0]")}}


def test_a_value_that_is_only_a_placeholder_keeps_its_type(tmp_path):
    path = write_template(
        tmp_path, cases=[{"scene": "kitchen", "vars": {"start": [0.3, -0.1, 1.0]}}], sweep={"speed": [0.5, "fast"]},
        action={"move_to": {"xyz": "{start}", "speed": "{speed}"}},
    )
    first, second = expand(load_template(path))
    assert first.action == {"move_to": {"xyz": [0.3, -0.1, 1.0], "speed": 0.5}}
    assert second.action["move_to"]["speed"] == "fast"  # README rule 5: not calculated


def test_a_whole_call_from_the_sweep(tmp_path):
    path = write_template(tmp_path, sweep={"call": [{"pick": {"object": "table"}}, {"move_to": {"xyz": [1, 2]}}]},
                          action="{call}")
    assert [p.action for p in expand(load_template(path))] == [{"pick": {"object": "table"}},
                                                               {"move_to": {"xyz": [1, 2]}}]


def test_an_argument_other_than_xyz_and_speed_is_text(tmp_path):
    path = write_template(tmp_path, cases=[{"scene": "kitchen", "vars": {"thing": "cup"}}],
                          action={"pick": {"object": "hot_{thing}"}})
    assert expand(load_template(path))[0].action == {"pick": {"object": "hot_cup"}}


def test_a_repeat_step_repeats_its_calls_with_a_counter(tmp_path):
    path = write_template(
        tmp_path, sweep={"step": [1, 3]},
        setup=[{"move_to": {"xyz": "[0, 0, 1]"}},
               {"repeat": "{step} - 1", "as": "i", "do": [{"move_to": {"xyz": "[{i} * 0.01, 0, 1]"}}]}],
    )
    no_repeat, two_repeats = expand(load_template(path))
    assert len(no_repeat.setup) == 1
    assert [c["move_to"]["xyz"] for c in two_repeats.setup] == [Expr("[0, 0, 1]"), Expr("[1 * 0.01, 0, 1]"),
                                                                 Expr("[2 * 0.01, 0, 1]")]


def test_a_setup_call_with_a_null_argument_is_left_out(tmp_path):
    path = write_template(
        tmp_path, cases=[{"scene": "kitchen", "vars": {"object": "plate"}}, {"scene": "kitchen", "vars": {"object": None}}],
        setup=[{"pick": {"object": "{object}"}}, {"move_to": {"xyz": [0.3, 0, 1]}}],
    )
    with_object, empty = expand(load_template(path))
    assert [list(c) for c in with_object.setup] == [["pick"], ["move_to"]]
    assert [list(c) for c in empty.setup] == [["move_to"]]


def test_a_sweep_setting_and_a_case_variable_must_have_different_names(tmp_path):
    path = write_template(tmp_path, cases=[{"scene": "kitchen", "vars": {"speed": 1}}], sweep={"speed": [0.1]})
    with pytest.raises(TemplateError, match="both a sweep setting and a case variable"):
        load_template(path)


def test_an_unknown_placeholder_is_an_error(tmp_path):
    path = write_template(tmp_path, action={"move_to": {"xyz": "{hand} + [0, 0, 1]"}})
    with pytest.raises(TemplateError, match=r"\{hand\} is not a sweep setting"):
        expand(load_template(path))


def test_null_cannot_go_into_an_expression(tmp_path):
    path = write_template(tmp_path, cases=[{"scene": "kitchen", "vars": {"object": None}}],
                          action={"move_to": {"xyz": "{object} + [0, 0, 1]"}})
    with pytest.raises(TemplateError, match="cannot go into an expression"):
        expand(load_template(path))


def test_the_template_name_must_be_the_file_name(tmp_path):
    path = write_template(tmp_path, name="demo")
    path.write_text(path.read_text().replace("template: demo", "template: other"))
    with pytest.raises(TemplateError, match="file name"):
        load_template(path)


def test_an_unknown_key_is_an_error(tmp_path):
    with pytest.raises(TemplateError, match="unknown key"):
        load_template(write_template(tmp_path, sweeps={"a": [1]}))


@pytest.mark.parametrize("repeat", ["0.5", "1 - 2"])
def test_repeat_must_give_a_whole_number_of_zero_or_more(tmp_path, repeat):
    path = write_template(tmp_path, setup=[{"repeat": repeat, "as": "i", "do": [{"move_to": {"xyz": "[0, 0, 1]"}}]}])
    with pytest.raises(TemplateError, match="whole number"):
        expand(load_template(path))
