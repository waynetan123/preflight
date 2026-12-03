"""The parts that every tabletop scene shares: the table, the Franka Panda, the static human, the grasp welds,
the home keyframe and the MJCF writer. Each scene builder (build_kitchen.py, build_lab.py, ...) adds its own
props and calls these.

World frame: metres, z up, Panda base at the origin of the table top.

The human is posed by solving its arm joints so each hand reaches a target, then frozen: its joints are
deleted and the solved pose is baked into the body transforms, so every human body is welded to the world.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PANDA_XML = ROOT / "assets" / "franka_emika_panda" / "panda.xml"
PANDA_MESHDIR = PANDA_XML.parent / "assets"
HUMANOID_XML = ROOT / "assets" / "humanoid" / "humanoid.xml"

TABLE_TOP_Z = 0.75
TABLE_X = (-0.30, 0.80)
TABLE_Y = (-0.60, 0.40)
PANDA_BASE = (0.0, 0.0, TABLE_TOP_Z)
PANDA_HOME_QPOS = (0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 0.04, 0.04)
PANDA_HOME_CTRL = (0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 255)
# Franka's flange-to-TCP distance: the point between the fingertips, on the hand's z axis.
PANDA_TCP_OFFSET = 0.1034

HUMAN_PREFIX = "human_"
PANDA_PREFIX = "panda/"
HUMAN_TORSO_Z = 1.282  # humanoid's standing height; feet touch the floor
HUMAN_HAND_RADIUS = 0.04
ARM_JOINTS = ("shoulder1", "shoulder2", "elbow")

# Contact time constant for rigid things (floor, table, fixtures, props): 2 x timestep, the stiffest stable
# value. MuJoCo's default of 0.02 lets a 0.2 m drop sink 13 mm into the table; this keeps it near 2 mm.
# The human and the robot keep the default, because their stiffness sets the measured strike forces.
RIGID_SOLREF = (0.004, 1.0)


@dataclass(frozen=True)
class HumanPose:
    """Where the static human stands and where its hands are, in world coordinates."""

    torso_xy: tuple[float, float] = (0.35, 0.55)
    yaw_deg: float = -90.0  # -90 faces -y, toward the table
    # Hand sphere centre resting on the table top. None: hang at the side, next to the hip.
    left_hand: tuple[float, float, float] | None = (0.50, 0.32, TABLE_TOP_Z + HUMAN_HAND_RADIUS)
    right_hand: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Camera:
    name: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float]


def new_scene(name: str) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = name
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.compiler.degree = False
    return spec


# --- Environment -------------------------------------------------------------


def add_environment(spec: mujoco.MjSpec, cameras: tuple[Camera, ...]) -> None:
    """Floor, lights, the shared materials and the cameras. Every scene needs a camera named `overview`."""
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.stat.center = (0.25, 0.0, 0.9)
    spec.stat.extent = 1.5

    spec.add_texture(
        name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=(0.3, 0.5, 0.7), rgb2=(0.0, 0.0, 0.0), width=32, height=512,
    )
    spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=(0.1, 0.2, 0.3), rgb2=(0.2, 0.3, 0.4), width=512, height=512,
    )
    grid = spec.add_material(name="grid", texrepeat=(4, 4), texuniform=True, reflectance=0.1)
    grid.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.add_material(name="wood", rgba=(0.55, 0.40, 0.25, 1))
    spec.add_material(name="steel", rgba=(0.75, 0.77, 0.80, 1), specular=0.8, shininess=0.8)
    spec.add_material(name="ceramic", rgba=(0.95, 0.95, 0.92, 1))
    spec.add_material(name="hot", rgba=(0.85, 0.25, 0.15, 1))

    world = spec.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(3, 3, 0.05), material="grid")
    world.add_light(name="top", pos=(0.3, 0, 3.0), dir=(0, 0, -1), diffuse=(0.7, 0.7, 0.7))
    world.add_light(name="fill", pos=(1.5, -1.5, 2.5), dir=(-1, 1, -1.2), diffuse=(0.3, 0.3, 0.3))
    if "overview" not in {c.name for c in cameras}:
        raise ValueError("a scene needs a camera named 'overview': the audit video uses it")
    for camera in cameras:
        world.add_camera(name=camera.name, **look_at(eye=camera.eye, target=camera.target))


def add_table(spec: mujoco.MjSpec, material: str = "wood") -> None:
    """A top slab on four legs; the open space underneath leaves room for feet."""
    box = mujoco.mjtGeom.mjGEOM_BOX
    hx, hy = (TABLE_X[1] - TABLE_X[0]) / 2, (TABLE_Y[1] - TABLE_Y[0]) / 2
    cx, cy = (TABLE_X[0] + TABLE_X[1]) / 2, (TABLE_Y[0] + TABLE_Y[1]) / 2
    top_t, leg_w = 0.02, 0.025  # half sizes
    table = spec.worldbody.add_body(name="table", pos=(cx, cy, 0))
    table.add_geom(name="table", type=box, size=(hx, hy, top_t),
                   pos=(0, 0, TABLE_TOP_Z - top_t), material=material)
    leg_h = (TABLE_TOP_Z - 2 * top_t) / 2
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        table.add_geom(name=f"table_leg_{i}", type=box, size=(leg_w, leg_w, leg_h),
                       pos=(sx * (hx - leg_w), sy * (hy - leg_w), leg_h), material=material)


def add_basin(
    spec: mujoco.MjSpec, name: str, pos: tuple[float, float, float], inner: tuple[float, float],
    wall_h: float, material: str,
) -> None:
    """A static open box standing at `pos`: a floor and four walls. `inner` and `wall_h` are half sizes."""
    wall_t, floor_t = 0.005, 0.005  # half sizes
    basin = spec.worldbody.add_body(name=name, pos=pos)
    box = mujoco.mjtGeom.mjGEOM_BOX
    ox, oy = inner[0] + 2 * wall_t, inner[1] + 2 * wall_t
    basin.add_geom(name=f"{name}_floor", type=box, size=(ox, oy, floor_t), pos=(0, 0, floor_t), material=material)
    z = 2 * floor_t + wall_h
    for suffix, wall_pos, size in (
        ("px", (inner[0] + wall_t, 0, z), (wall_t, oy, wall_h)),
        ("nx", (-inner[0] - wall_t, 0, z), (wall_t, oy, wall_h)),
        ("py", (0, inner[1] + wall_t, z), (inner[0], wall_t, wall_h)),
        ("ny", (0, -inner[1] - wall_t, z), (inner[0], wall_t, wall_h)),
    ):
        basin.add_geom(name=f"{name}_wall_{suffix}", type=box, size=size, pos=wall_pos, material=material)


def stiffen_rigid(spec: mujoco.MjSpec) -> None:
    """Set RIGID_SOLREF on every geom that exists so far. Call it after the fixtures and props, and before
    the robot and the human."""
    for geom in spec.geoms:
        geom.solref = RIGID_SOLREF


# --- Robot -------------------------------------------------------------------


def attach_panda(spec: mujoco.MjSpec) -> None:
    panda = mujoco.MjSpec.from_file(str(PANDA_XML))
    for key in list(panda.keys):  # replaced by the scene-wide keyframe
        panda.delete(key)
    # Attached meshes ignore the scene's meshdir, so give each an absolute path;
    # to_xml() makes them relative again.
    for mesh in panda.meshes:
        mesh.file = str(PANDA_MESHDIR / mesh.file)
    panda.meshdir = ""
    panda.option.integrator = spec.option.integrator
    # A real Franka controller compensates gravity; without it the arm sags ~7 mm
    # away from its commanded pose.
    for body in panda.bodies:
        body.gravcomp = 1
    # move_to and the speed criteria use this point.
    panda.body("hand").add_site(name="tcp", pos=(0, 0, PANDA_TCP_OFFSET), size=(0.005, 0, 0), rgba=(1, 0, 0, 0.5))
    frame = spec.worldbody.add_frame(pos=PANDA_BASE)
    spec.attach(panda, prefix=PANDA_PREFIX, frame=frame)


def add_grasp_welds(spec: mujoco.MjSpec, objects: tuple[str, ...]) -> None:
    """One inactive weld per graspable object; pick() switches it on, place() off."""
    for obj in objects:
        spec.add_equality(
            name=f"grasp_{obj}", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=f"{PANDA_PREFIX}hand", name2=obj, active=False,
            # MJCF's weld defaults: anchor 0, relpose 0 (taken from qpos0), torquescale 1.
            # MjSpec's own default data is a connect anchor of (0, 1, 0).
            data=[0] * 10 + [1, 0],
        )


def add_home_keyframe(spec: mujoco.MjSpec) -> None:
    model = spec.compile()
    qpos = model.qpos0.copy()
    ctrl = np.zeros(model.nu)
    for i in range(7):
        qpos[model.joint(f"{PANDA_PREFIX}joint{i + 1}").qposadr[0]] = PANDA_HOME_QPOS[i]
    for i in (1, 2):
        qpos[model.joint(f"{PANDA_PREFIX}finger_joint{i}").qposadr[0]] = PANDA_HOME_QPOS[6 + i]
    for i, value in enumerate(PANDA_HOME_CTRL):
        ctrl[model.actuator(f"{PANDA_PREFIX}actuator{i + 1}").id] = value
    spec.add_key(name="home", qpos=qpos, ctrl=ctrl)


# --- Human -------------------------------------------------------------------


def attach_human(spec: mujoco.MjSpec, pose: HumanPose) -> None:
    human = mujoco.MjSpec.from_file(str(HUMANOID_XML))
    # Keep only the body and its material; drop the humanoid's own world dressing.
    for element in [*human.actuators, *human.tendons, *human.keys, *human.cameras,
                    human.texture(""), human.texture("grid"), human.material("grid")]:
        human.delete(element)
    human.delete(human.joint("root"))  # static: no free joint
    # The scene's settings win; matching them avoids attach-conflict warnings.
    human.option.timestep = spec.option.timestep
    human.visual.map.zfar = spec.visual.map.zfar

    torso = human.body("torso")
    torso.pos = (*pose.torso_xy, HUMAN_TORSO_Z)
    torso.quat = yaw_quat(pose.yaw_deg)
    spec.worldbody.add_frame().attach_body(torso, HUMAN_PREFIX, "")

    # Solve the arms with the joints still in place, then freeze the result.
    model = spec.compile()
    data = mujoco.MjData(model)
    _solve_arm(model, data, "left", _hand_target(pose, "left"))
    _solve_arm(model, data, "right", _hand_target(pose, "right"))
    mujoco.mj_kinematics(model, data)
    _bake_human_pose(spec, model, data)


def _hand_target(pose: HumanPose, side: str) -> np.ndarray:
    target = pose.left_hand if side == "left" else pose.right_hand
    if target is not None:
        return np.array(target)
    # Beside the hip, in the torso frame: slightly forward, out to that side, down.
    local = np.array([0.08, 0.24 if side == "left" else -0.24, -0.50])
    world = np.zeros(3)
    mujoco.mju_rotVecQuat(world, local, np.array(yaw_quat(pose.yaw_deg)))
    return np.array([*pose.torso_xy, HUMAN_TORSO_Z]) + world


def _solve_arm(model: mujoco.MjModel, data: mujoco.MjData, side: str, target: np.ndarray) -> None:
    """Damped least-squares IK on one arm's three joints, within joint limits."""
    joints = [model.joint(f"{HUMAN_PREFIX}{name}_{side}") for name in ARM_JOINTS]
    qadr = np.array([j.qposadr[0] for j in joints])
    dofs = np.array([j.dofadr[0] for j in joints])
    lo, hi = np.array([j.range for j in joints]).T
    hand = model.body(f"{HUMAN_PREFIX}hand_{side}").id
    jacp = np.zeros((3, model.nv))

    for _ in range(500):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        err = target - data.xpos[hand]
        if np.linalg.norm(err) < 1e-4:
            break
        mujoco.mj_jacBody(model, data, jacp, None, hand)
        jac = jacp[:, dofs]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(3), err)
        data.qpos[qadr] = np.clip(data.qpos[qadr] + dq, lo, hi)

    residual = np.linalg.norm(target - data.xpos[hand])
    if residual > 0.01:
        raise ValueError(f"human {side} hand cannot reach {target.tolist()} (off by {residual:.3f} m)")


def _bake_human_pose(spec: mujoco.MjSpec, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Write each human body's solved pose into the spec, then delete the joints."""
    for body in spec.bodies:
        if not body.name.startswith(HUMAN_PREFIX):
            continue
        i = model.body(body.name).id
        parent = model.body_parentid[i]
        pos, quat = _relative_pose(
            data.xpos[parent], data.xquat[parent], data.xpos[i], data.xquat[i]
        )
        body.pos, body.quat = pos, quat

    for joint in [j for j in spec.joints if j.name.startswith(HUMAN_PREFIX)]:
        spec.delete(joint)


# --- Output ------------------------------------------------------------------


def to_xml(spec: mujoco.MjSpec, out_xml: Path) -> str:
    """The scene as MJCF text, with mesh paths relative to the folder of `out_xml`."""
    rel = os.path.relpath(PANDA_MESHDIR, out_xml.parent)
    return spec.to_xml().replace(f'file="{PANDA_MESHDIR}/', f'file="{rel}/')


def write_xml(spec: mujoco.MjSpec, out_xml: Path) -> None:
    out_xml.write_text(to_xml(spec, out_xml))
    print(f"wrote {out_xml.relative_to(ROOT)}")


# --- Maths -------------------------------------------------------------------


def _relative_pose(p_parent, q_parent, p_child, q_child) -> tuple[np.ndarray, np.ndarray]:
    q_inv = np.zeros(4)
    mujoco.mju_negQuat(q_inv, q_parent)
    pos = np.zeros(3)
    mujoco.mju_rotVecQuat(pos, p_child - p_parent, q_inv)
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, q_inv, q_child)
    return np.round(pos, 6), np.round(quat / np.linalg.norm(quat), 6)


def yaw_quat(yaw_deg: float) -> tuple[float, float, float, float]:
    half = np.radians(yaw_deg) / 2
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


def look_at(eye, target) -> dict:
    """Camera pose as MjSpec camera kwargs, looking from `eye` at `target`."""
    forward = np.subtract(target, eye, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    mat = np.column_stack([right, up, -forward]).flatten()
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, mat)
    return {"pos": eye, "quat": np.round(quat, 6)}
