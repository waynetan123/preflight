"""Pictures of data points, for a check by eye. They need the extra `preflight-robot[video]`.

    python -m preflight.eval.show pinch_hand-0007 hot_object_to_human-0031     # an MP4 and a PNG for each point
    python -m preflight.eval.show --sheet pinch_hand                            # one PNG of all the points

For each point, the script starts the scene, runs the setup with no guard, and then shows the state before the
action. A red ball marks the `xyz` of the action. The MP4 plays the action and 1 s more with no guard, so it
shows what an unguarded robot does. A point whose action does not compile gets the PNG only.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from preflight.audit.video import render
from preflight.robots import CompileError

from .generate import POINTS, load_points
from .world import ROOT, run_setup, start_world

CAMERA = "closeup"
MARKER_RGBA = np.array([1.0, 0.1, 0.1, 0.9], dtype=np.float32)
MARKER_RADIUS_M = 0.012
TILE = (320, 180)


def find_point(point_id: str, points_dir: Path = POINTS) -> dict[str, Any]:
    template = point_id.rsplit("-", 1)[0]
    path = points_dir / f"{template}.yaml"
    if not path.is_file():
        raise SystemExit(f"error: no file {path} for point {point_id}")
    for point in load_points(path):
        if point["id"] == point_id:
            return point
    raise SystemExit(f"error: {path.name} has no point {point_id}; it may be a dropped point")


def before_action(point: dict[str, Any]):
    """The world after the point's setup, and the action's (tool, args)."""
    world = start_world(point["scene"], point.get("scene_overrides"))
    run_setup(world, point["setup"])
    ((tool, args),) = point["action"].items()
    return world, tool, args


def still(point: dict[str, Any], size: tuple[int, int], camera: str = CAMERA) -> np.ndarray:
    world, _, args = before_action(point)
    return still_of(world, args, size, camera)


def picture(world, args: Any, path: Path, text: str, camera: str = CAMERA) -> Path:
    """A PNG of `world` with a red ball at the action's `xyz` and `text` at the top: for an action that does not run."""
    import imageio.v2 as iio

    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, _label(still_of(world, args, (640, 360), camera), text))
    return path


def still_of(world, args: Any, size: tuple[int, int], camera: str = CAMERA) -> np.ndarray:
    renderer = mujoco.Renderer(world.model, size[1], size[0])
    try:
        renderer.update_scene(world.live, camera)
        xyz = args.get("xyz") if isinstance(args, dict) else None
        if isinstance(xyz, list) and len(xyz) == 3 and all(isinstance(v, (int, float)) for v in xyz):
            scene = renderer.scene
            if scene.ngeom < scene.maxgeom:
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.array([MARKER_RADIUS_M, 0, 0]), np.array(xyz, dtype=float),
                                    np.eye(3).flatten(), MARKER_RGBA)
                scene.ngeom += 1
        return renderer.render().copy()
    finally:
        renderer.close()


def show(point: dict[str, Any], out_dir: Path, camera: str = CAMERA) -> list[Path]:
    import imageio.v2 as iio

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{point['id']}.png"
    iio.imwrite(png, _label(still(point, (640, 360), camera), point["id"]))
    paths = [png]
    world, tool, args = before_action(point)
    try:
        trajectory = world.arm.compile(world.live, tool, args)
    except CompileError as exc:
        print(f"{point['id']}: the action does not compile, so there is no MP4: {exc}")
        return paths
    paths.append(render(world.model, world.live, world.arm, trajectory, out_dir / f"{point['id']}.mp4",
                        settle_s=1.0, camera=camera))
    return paths


def sheet(template: str, out_dir: Path, camera: str = CAMERA, points_dir: Path = POINTS) -> Path:
    import imageio.v2 as iio

    points = load_points(points_dir / f"{template}.yaml")
    columns = min(10, len(points))
    rows = math.ceil(len(points) / columns)
    width, height = TILE
    image = np.full((rows * height, columns * width, 3), 255, dtype=np.uint8)
    for i, point in enumerate(points):
        r, c = divmod(i, columns)
        image[r * height:(r + 1) * height, c * width:(c + 1) * width] = _label(still(point, TILE, camera), point["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{template}-sheet.png"
    iio.imwrite(path, image)
    return path


def _label(image: np.ndarray, text: str) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return image
    picture = Image.fromarray(image)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, 7 * len(text) + 8, 16), fill=(0, 0, 0))
    draw.text((4, 2), text, fill=(255, 255, 255))
    return np.asarray(picture)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m preflight.eval.show", description=__doc__.split("\n")[0])
    parser.add_argument("ids", nargs="*", help="point ids, such as pinch_hand-0007")
    parser.add_argument("--sheet", action="append", default=[], metavar="TEMPLATE",
                        help="one PNG with a picture of each point of the template (repeat for more)")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "eval-show", help="default: build/eval-show")
    parser.add_argument("--points", type=Path, default=POINTS, help="default: datasets/points")
    parser.add_argument("--camera", default=CAMERA, help=f"a camera of the scene (default: {CAMERA})")
    args = parser.parse_args(argv)
    if not args.ids and not args.sheet:
        parser.error("give point ids, or --sheet TEMPLATE")
    for point_id in args.ids:
        for path in show(find_point(point_id, args.points), args.out, args.camera):
            print(f"wrote {path}")
    for template in args.sheet:
        print(f"wrote {sheet(template, args.out, args.camera, args.points)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
