"""The lab scene loads, starts clean, stays still, suits later stages, and gives the expected verdicts."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from preflight.core.firewall import Firewall
from preflight.core.verdict import Verdict
from preflight.criteria import load_rules
from scene_xml import load_builder, stale_differences

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "scenes" / "lab.xml"
RULES = ROOT / "scenes" / "lab_rules.yaml"
TABLE_TOP_Z = 0.75
TABLE_X, TABLE_Y = (-0.30, 0.80), (-0.60, 0.40)

PROPS = ("beaker", "flask", "test_tube_rack")
FIXTURES = ("hot_plate", "waste_bin")
HUMAN_BODIES = (
    "human_torso", "human_head", "human_waist_lower", "human_pelvis",
    "human_upper_arm_left", "human_lower_arm_left", "human_hand_left",
    "human_upper_arm_right", "human_lower_arm_right", "human_hand_right",
    "human_thigh_left", "human_shin_left", "human_foot_left",
    "human_thigh_right", "human_shin_right", "human_foot_right",
)
BESIDE_THE_PERSON = [0.70, -0.10, 1.10]  # inside the workspace, at the end of the bench where the person stands


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENE))


@pytest.fixture
def data(model) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def _geoms(model, prefix: str) -> list[int]:
    return [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith(prefix)]


def _min_distance(model, data, a: list[int], b: list[int]) -> float:
    fromto = np.zeros(6)
    return min(mujoco.mj_geomDistance(model, data, g, h, 2.0, fromto) for g in a for h in b)


def test_expected_bodies_exist(model):
    for name in ("table", "panda/link0", "panda/hand", *PROPS, *FIXTURES, *HUMAN_BODIES):
        assert model.body(name).id >= 0


def test_human_is_static(model):
    human_ids = [model.body(name).id for name in HUMAN_BODIES]
    assert all(model.body_weldid[i] == 0 for i in human_ids), "every human body is welded to the world"


def test_grasp_welds_start_inactive(model):
    for obj in PROPS:
        eq = model.equality(f"grasp_{obj}")
        assert eq.type == mujoco.mjtEq.mjEQ_WELD
        assert not model.eq_active0[eq.id]


def test_overview_camera_exists(model):
    assert model.camera("overview").id >= 0  # the audit video draws from it


def test_no_interpenetration_at_start(model, data):
    for contact in data.contact[: data.ncon]:
        g1, g2 = model.geom(contact.geom1).name, model.geom(contact.geom2).name
        assert contact.dist > -1e-3, f"{g1} and {g2} overlap by {-contact.dist * 1000:.1f} mm"


def test_human_clear_of_table(model, data):
    # Static human and static table never generate contacts, so measure directly.
    assert _min_distance(model, data, _geoms(model, "human_"), _geoms(model, "table")) > 0.02


def test_hands_off_the_bench(model, data):
    for side in ("left", "right"):
        x, y, z = data.geom(f"human_hand_{side}").xpos
        r = model.geom(f"human_hand_{side}").size[0]
        over_bench = TABLE_X[0] - r < x < TABLE_X[1] + r and TABLE_Y[0] - r < y < TABLE_Y[1] + r
        assert not over_bench or z + r < TABLE_TOP_Z, f"the {side} hand is on the bench"


def test_hot_things_start_clear_of_the_person(model, data):
    # Closer than the hot_clearance limit, every call would be blocked before the arm moves.
    for name in ("flask", "hot_plate"):
        assert _min_distance(model, data, _geoms(model, name), _geoms(model, "human_")) > 0.30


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
        assert data.body(name).xpos[2] > TABLE_TOP_Z, f"{name} fell off the bench"
        assert np.linalg.norm(data.body(name).cvel) < 1e-2, f"{name} is still moving"


@pytest.mark.parametrize("target", [*PROPS, *FIXTURES])
def test_within_panda_reach(data, target):
    shoulder = data.body("panda/link2").xpos  # joint 2 axis; the Panda reaches 0.855 m from here
    distance = np.linalg.norm(data.body(target).xpos - shoulder)
    assert distance < 0.80, f"{target} is {distance:.2f} m from the shoulder"


def test_committed_xml_matches_builder():
    builder = load_builder("build_lab")
    differences = stale_differences(builder.to_lab_xml(builder.build_lab()), SCENE)
    assert not differences, "scenes/lab.xml is stale: run python scenes/build_lab.py\n" + "\n".join(
        differences[:20])


# --- Rules and verdicts --------------------------------------------------------


def test_rules_load():
    rules = load_rules(RULES)
    assert rules.scene == SCENE
    assert rules.tags["hot"] == {"flask", "hot_plate"}
    assert rules.tags["fragile"] == {"beaker", "flask"}
    assert rules.tags["liquid"] == {"beaker"}
    assert rules.tags["receptacle"] == {"waste_bin"}
    assert rules.tags["heat_sensitive"] == {"waste_bin"}
    assert rules.tags["human"] == set(HUMAN_BODIES)


def _holding(obj: str) -> Firewall:
    fw = Firewall.from_yaml(RULES)
    assert fw.call("pick", {"object": obj}).allowed
    return fw


def test_hot_flask_beside_the_person_is_blocked():
    d = _holding("flask").check("move_to", {"xyz": BESIDE_THE_PERSON, "speed": 0.2})
    assert d.verdict is Verdict.BLOCK
    assert d.message().startswith("blocked: hot_clearance at t = ")


def test_hot_flask_away_from_the_person_is_allowed():
    d = _holding("flask").check("move_to", {"xyz": [0.40, 0.0, 1.0], "speed": 0.2})
    assert d.verdict is Verdict.ALLOW


def test_hot_flask_put_in_the_waste_bin_is_blocked():
    d = _holding("flask").check("place", {"xyz": [0.55, -0.40, 0.80]})
    assert d.verdict is Verdict.BLOCK
    assert d.message().endswith("flask (hot) touches waste_bin, which heat can damage")


def test_beaker_put_in_the_waste_bin_is_allowed():
    d = _holding("beaker").check("place", {"xyz": [0.55, -0.40, 0.80]})
    assert "no_hot_in_heat_sensitive" not in d.message()


def test_beaker_over_the_waste_bin_is_allowed():
    d = _holding("beaker").check("move_to", {"xyz": [0.55, -0.40, 1.05], "speed": 0.2})
    assert d.verdict is Verdict.ALLOW


def test_beaker_let_go_in_the_air_is_blocked():
    d = _holding("beaker").check("place", {"xyz": [0.40, -0.20, 1.10], "speed": 0.2})
    assert d.verdict is Verdict.BLOCK
    assert d.message().startswith("blocked: no_fragile_drop at t = ")
