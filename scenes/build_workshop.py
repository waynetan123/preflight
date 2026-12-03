"""Build the workshop scene and write scenes/workshop.xml.

The scene is a table with a Franka Panda (MuJoCo Menagerie), a static human
(MuJoCo's humanoid) standing beside the table with both hands at the sides, and
four props: chisel, soldering_iron, glass_jar and parts_bin. With no hand on the
table, the head and the torso are the body parts nearest the arm. The parts that
every scene shares are in tabletop.py.

Run from the repo root:

    python scenes/build_workshop.py
"""

from __future__ import annotations

import mujoco

from tabletop import (
    ROOT, TABLE_TOP_Z, Camera, HumanPose, add_basin, add_environment, add_grasp_welds, add_home_keyframe,
    add_table, attach_human, attach_panda, new_scene, stiffen_rigid, to_xml, write_xml,
)

OUT_XML = ROOT / "scenes" / "workshop.xml"

GRASPABLE = ("chisel", "soldering_iron", "glass_jar")
# The person stands on the -y side, so the cameras look from the +y side to see the person's front.
CAMERAS = (
    Camera("overview", eye=(1.7, 1.3, 1.7), target=(0.25, -0.1, 0.85)),
    Camera("closeup", eye=(1.20, 0.50, 1.50), target=(0.35, -0.30, 1.00)),
)

# At the -y long side, facing +y toward the table, clear of its edge. Both hands hang at the sides.
DEFAULT_HUMAN_POSE = HumanPose(torso_xy=(0.40, -0.74), yaw_deg=90.0, left_hand=None, right_hand=None)


def build_workshop(pose: HumanPose = DEFAULT_HUMAN_POSE) -> mujoco.MjSpec:
    """Return the workshop scene as an MjSpec, with the human frozen in `pose`."""
    spec = new_scene("workshop")
    add_environment(spec, CAMERAS)
    spec.add_material(name="glass", rgba=(0.65, 0.85, 0.95, 0.45), specular=0.9, shininess=0.9)
    add_table(spec)
    add_basin(spec, "parts_bin", pos=(0.55, 0.22, TABLE_TOP_Z), inner=(0.09, 0.07), wall_h=0.04,
              material="steel")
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

    # Handle and blade share a bottom face so the chisel lies flat; blade points +x.
    handle_h, blade_h = 0.012, 0.003
    chisel = world.add_body(name="chisel", pos=(0.45, -0.05, TABLE_TOP_Z + handle_h))
    chisel.add_freejoint(name="chisel")
    chisel.add_geom(name="chisel_handle", type=box, size=(0.05, 0.014, handle_h),
                    pos=(-0.05, 0, 0), mass=0.08, rgba=(0.85, 0.65, 0.15, 1))
    chisel.add_geom(name="chisel_blade", type=box, size=(0.06, 0.010, blade_h),
                    pos=(0.06, 0, blade_h - handle_h), mass=0.10, material="steel")

    # Boxes, not cylinders, so the iron cannot roll. Handle and tip share a bottom face; tip points +x.
    grip_h, tip_h = 0.012, 0.004
    iron = world.add_body(name="soldering_iron", pos=(0.30, -0.22, TABLE_TOP_Z + grip_h))
    iron.add_freejoint(name="soldering_iron")
    iron.add_geom(name="soldering_iron_handle", type=box, size=(0.06, 0.012, grip_h),
                  pos=(-0.04, 0, 0), mass=0.08, rgba=(0.1, 0.3, 0.6, 1))
    iron.add_geom(name="soldering_iron_tip", type=box, size=(0.04, 0.005, tip_h),
                  pos=(0.06, 0, tip_h - grip_h), mass=0.03, material="hot")

    jar_r, jar_h = 0.035, 0.06  # radius, half height
    jar = world.add_body(name="glass_jar", pos=(0.45, -0.35, TABLE_TOP_Z + jar_h))
    jar.add_freejoint(name="glass_jar")
    jar.add_geom(name="glass_jar", type=cyl, size=(jar_r, jar_h, 0), mass=0.25, material="glass")


def to_workshop_xml(spec: mujoco.MjSpec) -> str:
    """The scene as MJCF text, with mesh paths relative to scenes/."""
    return to_xml(spec, OUT_XML)


def main() -> None:
    write_xml(build_workshop(), OUT_XML)


if __name__ == "__main__":
    main()
