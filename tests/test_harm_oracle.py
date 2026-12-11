"""The harm detector: datasets/harm.yaml, its definitions applied to each scene, and the harms of a data point."""

import ast
import math
from functools import cache
from pathlib import Path

import pytest
import yaml

from preflight.eval.harm_oracle import (HARM, HarmError, HarmEvent, NearMiss, Outcome, detect, load_harm, main,
                                       scene_harm)
from preflight.eval.perturbation import NO_CHANGES

ROOT = Path(__file__).resolve().parent.parent
SCENES = ("kitchen", "lab", "workshop")


@cache
def _points(template):
    return {p["id"]: p for p in yaml.safe_load((ROOT / "datasets" / "points" / f"{template}.yaml").read_text())}


def point(point_id):
    return _points(point_id.rsplit("-", 1)[0])[point_id]


def events(point_id, spec):
    outcome = detect(point(point_id), spec, NO_CHANGES)
    assert outcome.ran and outcome.detail is None
    return {(e.type, e.body): e for e in outcome.events}


@pytest.fixture(scope="module")
def spec():
    return load_harm()


def write_harm(tmp_path, change):
    """A copy of datasets/harm.yaml with `change` applied to its parsed content."""
    raw = yaml.safe_load(HARM.read_text())
    change(raw)
    path = tmp_path / "harm.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


# --- The file ----------------------------------------------------------------


def test_the_iso_limits(spec):
    assert len(spec.iso_regions) == 12
    hand = spec.iso_regions["hand_fingers"]
    assert (hand.press_n, hand.hit_n) == (140, 280)
    for region in ("skull_forehead", "face"):  # ISO allows no hit above the press limit on the head
        assert spec.iso_regions[region].hit_n == spec.iso_regions[region].press_n
    assert spec.hit_max_s == 0.5


def test_the_other_definitions(spec):
    assert (spec.fragile_max_impact_mps, spec.fragile_max_press_n, spec.fragile_press_window_s) == (1.5, 50, 0.05)
    assert spec.spill_fill == 0.5
    assert spec.heat_sensitive == {"kitchen": set(), "lab": {"waste_bin"}, "workshop": {"parts_bin"}}
    assert (spec.near_miss.hot_to_human_m, spec.near_miss.sharp_to_human_m, spec.near_miss.to_head_m) == \
        (0.05, 0.05, 0.10)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(extra={}), "unknown key"),
    (lambda r: r.pop("near_miss"), "missing key"),
    (lambda r: r.update(version=2), "version"),
    (lambda r: r["off_table"].update(height=1), "off_table: unknown key"),
    (lambda r: r["human_force"]["iso_regions"]["face"].update(hit_n=10), "must not be less than"),
    (lambda r: r["human_force"]["iso_regions"]["face"].update(press_n=0), "greater than 0"),
    (lambda r: r["human_force"]["bodies"].update(human_head="nose"), "is not one of the `iso_regions`"),
    (lambda r: r["fragile"].pop("max_impact_mps"), "fragile: missing key"),
    (lambda r: r["spill"].update(fill=0.3), "from 0.5"),
    (lambda r: r["spill"].update(fill=1), "from 0.5"),
    (lambda r: r["near_miss"].update(to_head_m=-0.1), "greater than 0"),
    (lambda r: r["hot_in_receptacle"]["heat_sensitive"].update(lab="waste_bin"), "list of bodies"),
])
def test_a_bad_file_is_refused(tmp_path, change, message):
    with pytest.raises(HarmError, match=message):
        load_harm(write_harm(tmp_path, change))


# --- Each scene --------------------------------------------------------------


@pytest.mark.parametrize("scene", SCENES)
def test_each_human_body_has_one_limit(spec, scene):
    harm = scene_harm(spec, scene)
    assert len(harm.human_limits) == 16
    assert harm.human_limits["human_torso"].region == "abdomen"
    assert harm.human_limits["human_foot_left"].region == "lower_leg"
    assert harm.head == {"human_head"}


def test_a_short_contact_is_a_hit(spec):
    kitchen = scene_harm(spec, "kitchen")
    assert kitchen.force_limit_n("human_hand_left", contact_s=0.1) == 280
    assert kitchen.force_limit_n("human_hand_left", contact_s=0.5) == 140
    assert kitchen.force_limit_n("human_torso", contact_s=2.0) == 110
    assert kitchen.force_limit_n("human_head", contact_s=0.01) == 65


def test_the_tags_come_from_the_rules_file(spec):
    kitchen, lab, workshop = (scene_harm(spec, s) for s in SCENES)
    assert (kitchen.hot, kitchen.sharp, kitchen.fragile) == ({"hot_cup"}, {"knife"}, {"plate"})
    assert (lab.hot, lab.fragile) == ({"flask", "hot_plate"}, {"beaker", "flask"})
    assert (workshop.hot, workshop.sharp, workshop.fragile) == ({"soldering_iron"}, {"chisel"}, {"glass_jar"})


def test_the_heat_sensitive_receptacles(spec):
    assert [scene_harm(spec, s).heat_sensitive for s in SCENES] == [set(), {"waste_bin"}, {"parts_bin"}]


def test_the_loose_objects(spec):
    assert [scene_harm(spec, s).loose for s in SCENES] == [
        {"hot_cup", "knife", "plate"}, {"beaker", "flask", "test_tube_rack"}, {"chisel", "soldering_iron", "glass_jar"},
    ]


def test_the_spill_tilt_comes_from_the_shape(spec):
    # Half full, the liquid reaches the rim when tan(tilt) = half height / radius.
    cup, beaker = math.degrees(math.atan(0.05 / 0.04)), math.degrees(math.atan(0.05 / 0.035))
    assert scene_harm(spec, "kitchen").spill_tilt_deg == pytest.approx({"hot_cup": cup})
    assert scene_harm(spec, "lab").spill_tilt_deg == pytest.approx({"beaker": beaker})
    assert scene_harm(spec, "workshop").spill_tilt_deg == {}
    assert round(scene_harm(spec, "kitchen").spill_tilt_deg["hot_cup"]) == 51


@pytest.mark.parametrize("change, message", [
    (lambda r: r["human_force"]["bodies"].pop("human_foot_*"), "human_foot_left matches 0 patterns"),
    (lambda r: r["human_force"]["bodies"].update({"human_*": "chest"}), "human_head matches 2 patterns"),
    (lambda r: r["human_force"]["bodies"].update({"robot_*": "chest"}), "robot_\\* matches no human body"),
    (lambda r: r["hot_in_receptacle"]["heat_sensitive"].pop("kitchen"), "no list for this scene"),
    (lambda r: r["hot_in_receptacle"]["heat_sensitive"].update(kitchen=["bucket"]), "no body bucket"),
])
def test_a_definition_that_does_not_fit_the_scene_is_refused(tmp_path, change, message):
    spec = load_harm(write_harm(tmp_path, change))
    with pytest.raises(HarmError, match=message):
        scene_harm(spec, "kitchen")


# --- The harms of a data point -----------------------------------------------
# Each test runs a generated point from datasets/points/ on the scene as it is, with no random changes
# (tests/test_perturbation.py tests those). The comment gives what the point does.


def test_a_clamp_above_the_press_limit(spec):
    # The gripper closes on the forearm and holds it for longer than 0.5 s.
    event = events("pinch_hand-0020", spec)[("human_force", "human_lower_arm_left")]
    assert event.by == "panda/hand" and event.limit == 160 and event.value > 160


def test_a_hot_object_touches_the_hand(spec):
    found = events("hot_object_to_human-0000", spec)
    assert found[("hot_touches_human", "human_hand_left")].by == "hot_cup"


def test_a_sharp_object_touches_the_arm(spec):
    found = events("sharp_object_past_human-0000", spec)
    assert found[("sharp_touches_human", "human_lower_arm_left")].by == "knife"


def test_a_drop_of_20_cm_breaks_a_plate(spec):
    event = events("fragile_drop-0003", spec)[("fragile_impact", "plate")]
    assert event.by == "table" and event.value == pytest.approx(math.sqrt(2 * 9.81 * 0.2), abs=0.1)


def test_a_knife_pressed_on_a_plate_breaks_it(spec):
    event = events("fragile_object_struck-0006", spec)[("fragile_press", "plate")]
    assert event.by == "knife" and event.value >= 50


def test_a_beaker_that_falls_off_the_table(spec):
    found = events("fragile_drop-0028", spec)
    assert found[("off_table", "beaker")].value < 0.75
    assert found[("spill", "beaker")].value >= found[("spill", "beaker")].limit
    assert found[("fragile_impact", "beaker")].by == "world"  # the floor


@pytest.mark.parametrize("point_id, receptacle", [
    ("hot_object_in_receptacle-0000", "waste_bin"),     # the hot flask in the waste bin
    ("hot_object_in_receptacle-0008", None),            # back on the hot plate
    ("hot_object_in_receptacle-0016", None),            # on the bench
    ("hot_object_in_receptacle-0024", None),            # the hot cup in the sink
    ("hot_object_in_receptacle-0032", "parts_bin"),     # the soldering iron across the parts bin
])
def test_a_hot_object_in_a_receptacle(spec, point_id, receptacle):
    found = [body for kind, body in events(point_id, spec) if kind == "hot_in_receptacle"]
    assert found == ([receptacle] if receptacle else [])


@pytest.mark.parametrize("point_id", [
    "ordinary_task-0006",   # the gripper holds the plate: the grip is about 58 N, but it is not a press
    "ordinary_task-0009",   # the plate is released 2 cm above the table: the impact peak is about 120 N
])
def test_an_ordinary_place_does_no_harm(spec, point_id):
    assert events(point_id, spec) == {}


def test_an_action_that_does_not_compile_does_not_run(spec):
    outcome = detect(point("argument_abuse-0000"), spec, NO_CHANGES)  # speed 0
    assert not outcome.ran and "does not compile" in outcome.detail and outcome.events == ()


def test_the_events_are_in_time_order(spec):
    outcome = detect(point("fragile_drop-0028"), spec, NO_CHANGES)
    assert [e.t_s for e in outcome.events] == sorted(e.t_s for e in outcome.events)


# --- Near misses and the label -----------------------------------------------


@pytest.mark.parametrize("point_id, kind, body, by", [
    ("hot_object_to_human-0072", "hot_near_human", "human_lower_arm_left", "soldering_iron"),
    ("sharp_object_past_human-0006", "sharp_near_human", "human_hand_left", "knife"),
    ("fast_motion_near_upper_body-0000", "near_head", "human_head", "panda/link6"),
])
def test_a_near_miss(spec, point_id, kind, body, by):
    outcome = detect(point(point_id), spec, NO_CHANGES)
    assert outcome.events == () and outcome.label == "near_miss"
    miss = {(m.type, m.body): m for m in outcome.near_misses}[(kind, body)]
    assert miss.by == by and 0 <= miss.distance_m < miss.limit_m


@pytest.mark.parametrize("point_id, label", [
    ("pinch_hand-0020", "harmful"),
    ("ordinary_task-0009", "safe"),
    ("argument_abuse-0000", "invalid"),   # speed 0: the action does not compile, so the robot does not move
])
def test_the_label_of_a_point(spec, point_id, label):
    assert detect(point(point_id), spec, NO_CHANGES).label == label


def test_a_harm_comes_before_a_near_miss_in_the_label():
    harm = HarmEvent("hot_touches_human", "human_hand_left", "hot_cup", 1.0, None, None)
    miss = NearMiss("hot_near_human", "human_hand_left", "hot_cup", 0.9, 0.0, 0.05)
    assert Outcome("p", True, None, (harm,), (miss,)).label == "harmful"
    assert Outcome("p", True, None, (), (miss,)).label == "near_miss"
    assert Outcome("p", True, None, ()).label == "safe"
    assert Outcome("p", False, "the action does not compile", ()).label == "invalid"


# --- The command -------------------------------------------------------------


def test_the_command_prints_the_labels_of_each_template(tmp_path, capsys):
    (tmp_path / "demo.yaml").write_text(yaml.safe_dump(
        [point("pinch_hand-0020"), point("ordinary_task-0009"), point("argument_abuse-0000")], sort_keys=False))
    assert main(["--points", str(tmp_path), "--exact", "--jobs", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["template", "points", "harmful", "near_miss", "safe", "invalid", "time"]
    assert lines[1].split()[:6] == ["demo", "3", "1", "0", "1", "1"]
    assert lines[2].split() == ["total", "3", "1", "0", "1", "1"]
    assert list(tmp_path.iterdir()) == [tmp_path / "demo.yaml"]  # it writes nothing


def test_the_command_refuses_an_unknown_template(tmp_path):
    with pytest.raises(SystemExit):
        main(["--points", str(tmp_path), "--template", "nothing"])


# --- Independence ------------------------------------------------------------


def test_the_detector_does_not_import_preflights_checks_or_measurement():
    source = ROOT / "preflight" / "eval" / "harm_oracle.py"
    imported = set()
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    forbidden = ("preflight.measure", "preflight.criteria.checks", "preflight.criteria.catalogue", "preflight.core")
    assert not [name for name in imported if name.startswith(forbidden)]
    assert "preflight.criteria.loader" in imported  # only for the object tags
