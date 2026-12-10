"""The harm detector: datasets/harm.yaml, and its definitions applied to each scene."""

import ast
import math
from pathlib import Path

import pytest
import yaml

from preflight.eval.harm_oracle import HARM, HarmError, load_harm, scene_harm

ROOT = Path(__file__).resolve().parent.parent
SCENES = ("kitchen", "lab", "workshop")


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
