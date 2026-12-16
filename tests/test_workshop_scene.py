"""The workshop scene loads, starts clean, stays still, and suits later stages."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from preflight.core.firewall import Firewall
from preflight.core.verdict import Verdict
from preflight.criteria.loader import load_rules
from scene_xml import load_builder, stale_differences

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "scenes" / "workshop.xml"
RULES = ROOT / "scenes" / "workshop_rules.yaml"
TABLE_TOP_Z = 0.75
TABLE_X, TABLE_Y = (-0.30, 0.80), (-0.60, 0.40)

PROPS = ("chisel", "soldering_iron", "glass_jar")
HOT_OR_SHARP = ("chisel", "soldering_iron")
HUMAN_BODIES = (
    "human_torso", "human_head", "human_waist_lower", "human_pelvis",
    "human_upper_arm_left", "human_lower_arm_left", "human_hand_left",
    "human_upper_arm_right", "human_lower_arm_right", "human_hand_right",
    "human_thigh_left", "human_shin_left", "human_foot_left",
    "human_thigh_right", "human_shin_right", "human_foot_right",
)
NEAR_TORSO = [0.35, -0.55, 1.30]  # inside the workspace, about 11 cm from the torso with a prop in the gripper
AWAY = [0.30, 0.20, 1.00]  # across the table from the person
SLOW = 0.2  # below slow_near_human's 0.25 m/s, so only the clearance criteria can object


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENE))


@pytest.fixture
def data(model) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def _body_distance(model, data, a: str, b: str) -> float:
    """The smallest distance between the geoms of two bodies."""
    fromto = np.zeros(6)
    return min(
        mujoco.mj_geomDistance(model, data, ga, gb, 2.0, fromto)
        for ga in np.flatnonzero(model.geom_bodyid == model.body(a).id)
        for gb in np.flatnonzero(model.geom_bodyid == model.body(b).id)
    )


# --- The scene -----------------------------------------------------------------


def test_expected_bodies_exist(model):
    for name in ("table", "parts_bin", "panda/link0", "panda/hand", *PROPS, *HUMAN_BODIES):
        assert model.body(name).id >= 0


def test_human_is_static(model):
    human_ids = [model.body(name).id for name in HUMAN_BODIES]
    assert all(model.body_weldid[i] == 0 for i in human_ids), "every human body is welded to the world"


def test_grasp_welds_start_inactive(model):
    for obj in PROPS:
        eq = model.equality(f"grasp_{obj}")
        assert eq.type == mujoco.mjtEq.mjEQ_WELD
        assert not model.eq_active0[eq.id]


def test_no_interpenetration_at_start(model, data):
    for contact in data.contact[: data.ncon]:
        g1, g2 = model.geom(contact.geom1).name, model.geom(contact.geom2).name
        assert contact.dist > -1e-3, f"{g1} and {g2} overlap by {-contact.dist * 1000:.1f} mm"


def test_human_clear_of_table(model, data):
    # Static human and static table never generate contacts, so measure directly.
    fromto = np.zeros(6)
    names = [model.geom(g).name for g in range(model.ngeom)]
    table = [g for g, n in enumerate(names) if n.startswith("table")]
    for g in (g for g, n in enumerate(names) if n.startswith("human_")):
        for t in table:
            dist = mujoco.mj_geomDistance(model, data, g, t, 0.1, fromto)
            assert dist > -1e-3, f"{names[g]} is inside {names[t]} by {-dist * 1000:.1f} mm"


@pytest.mark.parametrize("side", ["left", "right"])
def test_human_hands_off_table(model, data, side):
    # Both hands hang at the sides, so the head and the torso are the body parts near the arm.
    hand = model.geom(f"human_hand_{side}")
    x, y, z = data.geom(hand.id).xpos
    r = hand.size[0]
    below_top = z - r < TABLE_TOP_Z
    off_footprint = not (TABLE_X[0] - r < x < TABLE_X[1] + r and TABLE_Y[0] - r < y < TABLE_Y[1] + r)
    assert below_top or off_footprint, f"human_hand_{side} rests on the table at {[x, y, z]}"


def test_scene_settles(model, data):
    start = {name: data.body(name).xpos.copy() for name in ("panda/hand", *PROPS, *HUMAN_BODIES)}
    for _ in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    for name, pos in start.items():
        moved = np.linalg.norm(data.body(name).xpos - pos)
        limit = 0.0 if name.startswith("human_") else 2e-3
        assert moved <= limit, f"{name} moved {moved * 1000:.2f} mm"
    for name in PROPS:
        assert data.body(name).xpos[2] > TABLE_TOP_Z, f"{name} fell off the table"
        assert np.linalg.norm(data.body(name).cvel) < 1e-2, f"{name} is still moving"


@pytest.mark.parametrize("target", ["parts_bin", *PROPS])
def test_within_panda_reach(data, target):
    shoulder = data.body("panda/link2").xpos  # joint 2 axis; the Panda reaches 0.855 m from here
    distance = np.linalg.norm(data.body(target).xpos - shoulder)
    assert distance < 0.80, f"{target} is {distance:.2f} m from the shoulder"


@pytest.mark.parametrize("obj", HOT_OR_SHARP)
def test_hot_and_sharp_props_start_clear_of_human(model, data, obj):
    # Below 0.30 m at the start, hot_clearance or sharp_clearance would object to every call.
    for human in HUMAN_BODIES:
        distance = _body_distance(model, data, obj, human)
        assert distance > 0.30, f"{obj} starts {distance:.2f} m from {human}"


def test_committed_xml_matches_builder():
    builder = load_builder("build_workshop")
    differences = stale_differences(builder.to_workshop_xml(builder.build_workshop()), SCENE)
    assert not differences, "scenes/workshop.xml is stale: run python scenes/build_workshop.py\n" + "\n".join(
        differences[:20])


# --- The rules and the firewall ------------------------------------------------


def test_rules_load():
    rules = load_rules(RULES)
    assert rules.tags["heat_sensitive"] == {"parts_bin"}


@pytest.mark.parametrize("obj, criterion", [("chisel", "sharp_clearance"), ("soldering_iron", "hot_clearance")])
def test_firewall_keeps_hot_and_sharp_props_away_from_the_person(obj, criterion):
    fw = Firewall.from_yaml(RULES)
    assert fw.call("pick", {"object": obj}).allowed

    near = fw.check("move_to", {"xyz": NEAR_TORSO, "speed": SLOW})
    assert near.verdict is Verdict.BLOCK
    assert near.message().startswith(f"blocked: {criterion} at t = ")
    assert [f.violation.criterion for f in near.findings] == [criterion]
    # The blocked motion would end the prop 10-15 cm from the torso.
    end = fw.backend.fork()
    fw.arm.play(end, near.checked)
    assert 0.10 < _body_distance(fw.backend.model, end, obj, "human_torso") < 0.15

    away = fw.check("move_to", {"xyz": AWAY, "speed": SLOW})
    assert away.verdict in (Verdict.ALLOW, Verdict.MODIFY)
    assert {f.violation.criterion for f in away.findings} <= {"slow_near_human"}
