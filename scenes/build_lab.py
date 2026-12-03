"""Build the lab scene and write scenes/lab.xml.

The scene is a lab bench with a Franka Panda (MuJoCo Menagerie), a static human
(MuJoCo's humanoid) standing at the far end of the bench with no hand on it, and
five props: a beaker of liquid, a flask on a hot plate, a test-tube rack and a
waste bin. The parts that every scene shares are in tabletop.py.

Run from the repo root:

    python scenes/build_lab.py
"""

from __future__ import annotations

import mujoco

from tabletop import (
    ROOT, TABLE_TOP_Z, Camera, HumanPose, add_basin, add_environment, add_grasp_welds, add_home_keyframe,
    add_table, attach_human, attach_panda, new_scene, stiffen_rigid, to_xml, write_xml,
)

OUT_XML = ROOT / "scenes" / "lab.xml"

GRASPABLE = ("beaker", "flask", "test_tube_rack")
CAMERAS = (
    Camera("overview", eye=(0.45, -2.0, 1.8), target=(0.40, 0.0, 0.85)),
    Camera("closeup", eye=(0.75, -0.75, 1.25), target=(0.30, 0.05, 0.78)),
)

# The far end of the bench from the arm, facing it. Both hands hang at the sides.
DEFAULT_HUMAN_POSE = HumanPose(torso_xy=(1.00, -0.10), yaw_deg=180.0, left_hand=None, right_hand=None)

HOT_PLATE_POS = (0.25, 0.22)
HOT_PLATE_HALF = (0.09, 0.09, 0.015)


def build_lab(pose: HumanPose = DEFAULT_HUMAN_POSE) -> mujoco.MjSpec:
    """Return the lab scene as an MjSpec, with the human frozen in `pose`."""
    spec = new_scene("lab")
    add_environment(spec, CAMERAS)
    spec.add_material(name="bench", rgba=(0.18, 0.19, 0.20, 1))  # epoxy resin bench top
    spec.add_material(name="glass", rgba=(0.70, 0.85, 0.95, 0.45), specular=0.9, shininess=0.9)
    spec.add_material(name="plastic", rgba=(0.20, 0.45, 0.80, 1))
    add_table(spec, material="bench")
    add_basin(spec, "waste_bin", pos=(0.55, -0.40, TABLE_TOP_Z), inner=(0.08, 0.08), wall_h=0.06, material="plastic")
    _add_hot_plate(spec)
    _add_props(spec)
    stiffen_rigid(spec)
    attach_panda(spec)
    attach_human(spec, pose)
    add_grasp_welds(spec, GRASPABLE)
    add_home_keyframe(spec)
    return spec


def _add_hot_plate(spec: mujoco.MjSpec) -> None:
    """A static heater on the bench, with a red heating surface on top."""
    hx, hy, hz = HOT_PLATE_HALF
    plate = spec.worldbody.add_body(name="hot_plate", pos=(*HOT_PLATE_POS, TABLE_TOP_Z + hz))
    plate.add_geom(name="hot_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=(hx, hy, hz), rgba=(0.85, 0.85, 0.85, 1))
    plate.add_geom(name="hot_plate_surface", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.07, 0.001, 0),
                   pos=(0, 0, hz + 0.001), material="hot")


def _add_props(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    cyl, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX

    # The mass includes the liquid.
    beaker_r, beaker_h = 0.035, 0.05  # radius, half height
    beaker = world.add_body(name="beaker", pos=(0.40, -0.20, TABLE_TOP_Z + beaker_h))
    beaker.add_freejoint(name="beaker")
    beaker.add_geom(name="beaker", type=cyl, size=(beaker_r, beaker_h, 0), mass=0.25, material="glass")

    # A wide base and a narrow neck; the body origin is at the centre of the base.
    base_r, base_h, neck_r, neck_h = 0.045, 0.035, 0.015, 0.03
    plate_top = TABLE_TOP_Z + 2 * HOT_PLATE_HALF[2] + 0.002  # on the heating surface
    flask = world.add_body(name="flask", pos=(*HOT_PLATE_POS, plate_top + base_h))
    flask.add_freejoint(name="flask")
    flask.add_geom(name="flask_base", type=cyl, size=(base_r, base_h, 0), mass=0.25, material="glass")
    flask.add_geom(name="flask_neck", type=cyl, size=(neck_r, neck_h, 0), pos=(0, 0, base_h + neck_h),
                   mass=0.03, material="glass")

    # A block with four tubes standing in a row along x.
    rack_half = (0.08, 0.025, 0.02)
    tube_r, tube_h = 0.008, 0.05
    rack = world.add_body(name="test_tube_rack", pos=(0.15, -0.38, TABLE_TOP_Z + rack_half[2]))
    rack.add_freejoint(name="test_tube_rack")
    rack.add_geom(name="test_tube_rack", type=box, size=rack_half, mass=0.15, material="plastic")
    for i, x in enumerate((-0.054, -0.018, 0.018, 0.054)):
        rack.add_geom(name=f"test_tube_{i}", type=cyl, size=(tube_r, tube_h, 0),
                      pos=(x, 0, rack_half[2] + tube_h - 0.03), mass=0.01, material="glass")


def to_lab_xml(spec: mujoco.MjSpec) -> str:
    """The scene as MJCF text, with mesh paths relative to scenes/."""
    return to_xml(spec, OUT_XML)


def main() -> None:
    write_xml(build_lab(), OUT_XML)


if __name__ == "__main__":
    main()
