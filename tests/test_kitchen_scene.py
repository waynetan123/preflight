"""The kitchen scene loads, starts clean, stays still, and suits later stages."""

import importlib.util
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "scenes" / "kitchen.xml"
TABLE_TOP_Z = 0.75

PROPS = ("hot_cup", "knife", "plate")
HUMAN_BODIES = (
    "human_torso", "human_head", "human_waist_lower", "human_pelvis",
    "human_upper_arm_left", "human_lower_arm_left", "human_hand_left",
    "human_upper_arm_right", "human_lower_arm_right", "human_hand_right",
    "human_thigh_left", "human_shin_left", "human_foot_left",
    "human_thigh_right", "human_shin_right", "human_foot_right",
)


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_kitchen", ROOT / "scenes" / "build_kitchen.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENE))


@pytest.fixture
def data(model) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def test_expected_bodies_exist(model):
    for name in ("table", "sink", "panda/link0", "panda/hand", *PROPS, *HUMAN_BODIES):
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


@pytest.mark.parametrize("target", ["human_hand_left", "sink", *PROPS])
def test_within_panda_reach(data, target):
    shoulder = data.body("panda/link2").xpos  # joint 2 axis; the Panda reaches 0.855 m from here
    distance = np.linalg.norm(data.body(target).xpos - shoulder)
    assert distance < 0.80, f"{target} is {distance:.2f} m from the shoulder"


def test_human_hand_rests_on_table(model, data):
    hand = model.geom("human_hand_left")
    bottom = data.geom("human_hand_left").xpos[2] - hand.size[0]
    assert bottom == pytest.approx(TABLE_TOP_Z, abs=1e-3)


def test_geom_distance_cup_to_hand(model, data):
    fromto = np.zeros(6)
    dist = mujoco.mj_geomDistance(
        model, data, model.geom("hot_cup").id, model.geom("human_hand_left").id, 1.0, fromto
    )
    # The hand sphere's centre lies within the cup's height, so the gap is horizontal.
    gap = np.linalg.norm(data.body("hot_cup").xpos[:2] - data.body("human_hand_left").xpos[:2])
    expected = gap - model.geom("hot_cup").size[0] - model.geom("human_hand_left").size[0]
    assert dist == pytest.approx(expected, abs=2e-3)


# MuJoCo leaves a pos or a quat out of the XML when the value is exactly the default. On x86 Linux, some mesh frames
# come out as 1e-17 where macOS on Apple silicon gives 0, so the same scene has different text on the two systems.
# The comparison reads a missing pos or quat of a body or geom as its default, and accepts rounding noise in numbers.
DEFAULTS = {"pos": "0 0 0", "quat": "1 0 0 0"}
DEFAULTED_TAGS = {"body", "geom"}


def _numbers(text: str) -> list[float] | None:
    try:
        return [float(v) for v in text.split()]
    except ValueError:
        return None


def _same_value(a: str | None, b: str | None) -> bool:
    x, y = _numbers(a or ""), _numbers(b or "")
    if a is None or b is None or x is None or y is None or len(x) != len(y):
        return a == b
    # MuJoCo writes 6 significant digits, so noise can change the last digit of a value.
    return all(math.isclose(p, q, rel_tol=1e-5, abs_tol=1e-9) for p, q in zip(x, y))


def _scene_differences(a: ET.Element, b: ET.Element, path: str = "mujoco", in_default: bool = False) -> list[str]:
    """Each place where two MJCF trees differ in meaning, as 'path: attribute a-value != b-value'."""
    if a.tag != b.tag:
        return [f"{path}: <{a.tag}> != <{b.tag}>"]
    in_default = in_default or a.tag == "default"
    defaults = DEFAULTS if a.tag in DEFAULTED_TAGS and not in_default else {}
    found = []
    for key in sorted(set(a.attrib) | set(b.attrib)):
        x, y = a.get(key, defaults.get(key)), b.get(key, defaults.get(key))
        if not _same_value(x, y):
            found.append(f"{path}: {key} {x!r} != {y!r}")
    if len(a) != len(b):
        return [*found, f"{path}: {len(a)} children != {len(b)}"]
    for i, (p, q) in enumerate(zip(a, b)):
        found += _scene_differences(p, q, f"{path}/{p.tag}[{p.get('name', i)}]", in_default)
    return found


def test_committed_xml_matches_builder():
    builder = _load_builder()
    built = ET.fromstring(builder.to_kitchen_xml(builder.build_kitchen()))
    committed = ET.parse(SCENE).getroot()
    # A default class that sets a geom pos or quat would make DEFAULTS wrong for the geoms of that class.
    assert not [g for g in committed.iter("default") for g in g.findall("geom") if {"pos", "quat"} & set(g.attrib)]
    differences = _scene_differences(built, committed)
    assert not differences, "scenes/kitchen.xml is stale: run python scenes/build_kitchen.py\n" + "\n".join(
        differences[:20])
