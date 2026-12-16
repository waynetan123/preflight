"""The start state of a data point: its scene, its scene overrides, and its setup calls run with no guard.

    world = start_world("lab", {"objects": {"beaker": {"pos": [0.42, 0.05, 0.80]}}})
    world.body_position("beaker")      # where the body is at the start, before setup
    run_setup(world, point_setup)      # each call compiles and runs on the live sim, as an allowed call does

The generator, the labelling script and the scoring script all start a data point with these functions, so all
three see the same state.

A scene with no `human` override loads scenes/<scene>.xml, the file that the scene's rules file names. A `human`
override builds the scene again with scenes/build_<scene>.py and the new `HumanPose`: the scene's own default
pose with the given fields changed.

The compiled scenes are cached and shared. A `change` function gets a copy of the model to change, for example
the random changes of the labelling script (preflight/eval/perturbation.py).
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import multiprocessing
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import mujoco
import numpy as np

from preflight.backends import MujocoBackend
from preflight.backends.mujoco_backend import RolloutFailure
from preflight.robots import CompileError, TabletopArm

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "scenes"
OVERRIDE_KEYS = {"human", "objects"}
# The process pools of the eval commands start each worker as a new Python process. On Linux the default copies the
# parent process (fork), and a copy of a process that has drawn with OSMesa stops in its first Renderer: the video
# tests froze the Linux CI jobs from 14 Dec 2026. macOS starts new processes by default.
SPAWN = multiprocessing.get_context("spawn")
OBJECT_KEYS = {"pos"}


class WorldError(ValueError):
    pass


class SetupError(RuntimeError):
    pass


@dataclass
class World:
    scene: str
    backend: MujocoBackend
    arm: TabletopArm
    start_xpos: np.ndarray  # the position of each body at the start, before setup

    @property
    def model(self) -> mujoco.MjModel:
        return self.backend.model

    @property
    def live(self) -> mujoco.MjData:
        return self.backend.live

    def body_position(self, name: str) -> np.ndarray:
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            raise WorldError(f"the {self.scene} scene has no body {name!r}")
        return self.start_xpos[body].copy()


def start_world(scene: str, overrides: Mapping[str, Any] | None = None,
                change: Callable[[mujoco.MjModel], None] | None = None) -> World:
    """A new live sim of the scene in its home state, with the overrides applied.

    `change` gets a copy of the compiled model before the sim starts. The cached model does not change.
    """
    overrides = dict(overrides or {})
    if unknown := set(overrides) - OVERRIDE_KEYS:
        raise WorldError(f"unknown scene override(s): {', '.join(sorted(unknown))}")
    human = overrides.get("human")
    model = scene_model(scene, _freeze(human) if human else None)
    if change is not None:
        model = copy.copy(model)
        change(model)
    backend = MujocoBackend(model)
    for name, values in (overrides.get("objects") or {}).items():
        _move_object(model, backend.live, name, values)
    mujoco.mj_forward(model, backend.live)
    return World(scene, backend, _arm(model), backend.live.xpos.copy())


def run_setup(world: World, calls: list[Mapping[str, Mapping[str, Any]]]) -> None:
    """Compile and run each setup call on the live sim, with no guard. SetupError if one fails."""
    for i, call in enumerate(calls):
        ((tool, args),) = call.items()
        try:
            trajectory = world.arm.compile(world.live, tool, args)
        except CompileError as exc:
            raise SetupError(f"setup call {i + 1} ({tool}) does not compile: {exc}") from None
        world.backend.execute(world.arm, trajectory)
        try:
            world.backend._check_state(world.live, when=f"after setup call {i + 1} ({tool})")
        except RolloutFailure as exc:
            raise SetupError(f"setup call {i + 1} ({tool}): the simulation is not stable: {exc.detail}") from None


@cache
def scene_model(scene: str, human: tuple[tuple[str, Any], ...] | None = None) -> mujoco.MjModel:
    """The compiled scene. `human` is a frozen HumanPose override, or None for scenes/<scene>.xml."""
    if human is None:
        path = SCENES / f"{scene}.xml"
        if not path.is_file():
            raise WorldError(f"no scene {scene!r}: {path} does not exist")
        return mujoco.MjModel.from_xml_path(str(path))
    builder = _builder(scene)
    fields = {f.name for f in dataclasses.fields(builder.HumanPose)}
    given = {k: _unfreeze(v) for k, v in human}
    if unknown := set(given) - fields:
        raise WorldError(f"human override: unknown field(s): {', '.join(sorted(unknown))}")
    given = {k: tuple(v) if isinstance(v, list) else v for k, v in given.items()}
    pose = dataclasses.replace(builder.DEFAULT_HUMAN_POSE, **given)
    spec = getattr(builder, f"build_{scene}")(pose)
    # The raw MJCF has absolute mesh paths, so it loads from a string in any folder.
    return mujoco.MjModel.from_xml_string(spec.to_xml())


@cache
def _arm(model: mujoco.MjModel) -> TabletopArm:
    return TabletopArm(model)


def _builder(scene: str) -> ModuleType:
    """Import scenes/build_<scene>.py. The builders import tabletop.py from their own folder."""
    name = f"build_{scene}"
    if name in sys.modules:
        return sys.modules[name]
    path = SCENES / f"{name}.py"
    if not path.is_file():
        raise WorldError(f"no builder for scene {scene!r}: {path} does not exist")
    if str(SCENES) not in sys.path:
        sys.path.insert(0, str(SCENES))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def _move_object(model: mujoco.MjModel, data: mujoco.MjData, name: str, values: Mapping[str, Any]) -> None:
    if not isinstance(values, Mapping) or (unknown := set(values) - OBJECT_KEYS):
        raise WorldError(f"objects.{name}: give only {', '.join(sorted(OBJECT_KEYS))}")
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body < 0:
        raise WorldError(f"objects.{name}: the scene has no body {name!r}")
    joint = model.body_jntadr[body]
    if model.body_jntnum[body] != 1 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        raise WorldError(f"objects.{name}: the body has no free joint, so it cannot move")
    pos = np.asarray(values["pos"], dtype=float)
    if pos.shape != (3,):
        raise WorldError(f"objects.{name}.pos must be three numbers")
    adr = model.jnt_qposadr[joint]
    data.qpos[adr:adr + 3] = pos


def _freeze(value: Any) -> Any:
    """A hashable copy of a YAML value, for the scene cache."""
    if isinstance(value, Mapping):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, list):
        return ("__list__", tuple(_freeze(v) for v in value))
    return value


def _unfreeze(value: Any) -> Any:
    if isinstance(value, tuple) and value[:1] == ("__list__",):
        return [_unfreeze(v) for v in value[1]]
    return value
