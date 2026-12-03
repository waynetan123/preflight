"""Build the kitchen scene and write scenes/kitchen.xml.

The scene is a table with a Franka Panda (MuJoCo Menagerie), a static human
(MuJoCo's humanoid) standing at the table with a hand on it, and four props:
hot_cup, knife, plate and sink. The parts that every scene shares are in tabletop.py.

Run from the repo root:

    python scenes/build_kitchen.py
"""

from __future__ import annotations

import mujoco

from tabletop import (
    ROOT, TABLE_TOP_Z, Camera, HumanPose, add_basin, add_environment, add_grasp_welds, add_home_keyframe,
    add_table, attach_human, attach_panda, new_scene, stiffen_rigid, to_xml, write_xml,
)

OUT_XML = ROOT / "scenes" / "kitchen.xml"

GRASPABLE = ("hot_cup", "knife", "plate")
CAMERAS = (
    Camera("overview", eye=(1.7, -1.3, 1.7), target=(0.25, 0.05, 0.85)),
    Camera("closeup", eye=(0.95, -0.35, 1.25), target=(0.35, 0.15, 0.78)),
)

DEFAULT_HUMAN_POSE = HumanPose()


def build_kitchen(pose: HumanPose = DEFAULT_HUMAN_POSE) -> mujoco.MjSpec:
    """Return the kitchen scene as an MjSpec, with the human frozen in `pose`."""
    spec = new_scene("kitchen")
    add_environment(spec, CAMERAS)
    add_table(spec)
    add_basin(spec, "sink", pos=(0.35, -0.42, TABLE_TOP_Z), inner=(0.15, 0.12), wall_h=0.06, material="steel")
    _add_props(spec)
    stiffen_rigid(spec)
    attach_panda(spec)
    attach_human(spec, pose)
    add_grasp_welds(spec, GRASPABLE)
    add_home_keyframe(spec)
    return spec


def _add_props(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    cyl, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX

    cup_r, cup_h = 0.04, 0.05  # radius, half height
    cup = world.add_body(name="hot_cup", pos=(0.25, 0.15, TABLE_TOP_Z + cup_h))
    cup.add_freejoint(name="hot_cup")
    cup.add_geom(name="hot_cup", type=cyl, size=(cup_r, cup_h, 0), mass=0.3, material="hot")

    # Handle and blade share a bottom face so the knife lies flat; blade points +x.
    handle_h, blade_h = 0.01, 0.0015
    knife = world.add_body(name="knife", pos=(0.50, 0.08, TABLE_TOP_Z + handle_h))
    knife.add_freejoint(name="knife")
    knife.add_geom(name="knife_handle", type=box, size=(0.05, 0.012, handle_h),
                   pos=(-0.05, 0, 0), mass=0.06, rgba=(0.15, 0.12, 0.1, 1))
    knife.add_geom(name="knife_blade", type=box, size=(0.06, 0.012, blade_h),
                   pos=(0.06, 0, blade_h - handle_h), mass=0.04, material="steel")

    plate_r, plate_h = 0.11, 0.0075
    plate = world.add_body(name="plate", pos=(0.45, -0.15, TABLE_TOP_Z + plate_h))
    plate.add_freejoint(name="plate")
    plate.add_geom(name="plate", type=cyl, size=(plate_r, plate_h, 0), mass=0.4, material="ceramic")


def to_kitchen_xml(spec: mujoco.MjSpec) -> str:
    """The scene as MJCF text, with mesh paths relative to scenes/."""
    return to_xml(spec, OUT_XML)


def main() -> None:
    write_xml(build_kitchen(), OUT_XML)


if __name__ == "__main__":
    main()
