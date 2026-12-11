"""The random changes of the live sim: the masses, the friction and the pose of the person.

    live = load_perturbation()                           # datasets/perturbation.yaml
    changes = live.draw("pinch_hand-0007", model, humans)  # the changes for one point, the same on every run
    changes.apply(model)                                 # on a copy of the scene model: start_world(change=...)
    NO_CHANGES                                           # a Perturbation that changes nothing

datasets/perturbation.yaml gives the ranges and their sources. Preflight never uses this module: it checks
against the scene file, and the live sim of the labelling script differs from it.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
PERTURBATION = ROOT / "datasets" / "perturbation.yaml"

VERSION = 1
KEYS = {"version", "seed", "mass", "friction", "person"}


class PerturbationError(ValueError):
    pass


@dataclass(frozen=True)
class Changes:
    """The changes for one data point."""

    mass_scale: Mapping[str, float]  # loose body -> the factor on its mass and inertia
    friction_scale: float  # the factor on the sliding friction of every geom
    person_shift_m: tuple[float, float]  # x and y
    person: frozenset[str]  # the human bodies

    def apply(self, model: mujoco.MjModel) -> None:
        for body, scale in self.mass_scale.items():
            body_id = model.body(body).id
            model.body_mass[body_id] *= scale
            model.body_inertia[body_id] *= scale
        model.geom_friction[:, 0] *= self.friction_scale
        for body in self.person:  # move the top human bodies; the others move with them
            body_id = model.body(body).id
            if model.body(model.body_parentid[body_id]).name not in self.person:
                model.body_pos[body_id][:2] += self.person_shift_m
        # MuJoCo derives constants from the masses when it compiles a model, and the constraints use them. They must
        # be computed again, or a changed mass can make the simulation unstable.
        mujoco.mj_setConst(model, mujoco.MjData(model))

    def as_dict(self) -> dict[str, Any]:
        """The changes as plain numbers, rounded, for a dataset file."""
        return {
            "mass_scale": {body: round(scale, 4) for body, scale in sorted(self.mass_scale.items())},
            "friction_scale": round(self.friction_scale, 4),
            "person_shift_m": [round(v, 4) for v in self.person_shift_m],
        }


@dataclass(frozen=True)
class Perturbation:
    source: Path | None
    seed: int
    mass_scale: tuple[float, float]  # uniform range
    friction_scale: tuple[float, float]  # uniform range
    person_shift_sd_m: float  # standard deviation on x and on y

    def draw(self, point_id: str, model: mujoco.MjModel, humans: Iterable[str]) -> Changes:
        """The changes for one point. They depend only on the seed, the point id and the loose bodies."""
        rng = np.random.default_rng([self.seed, zlib.crc32(point_id.encode())])
        humans = frozenset(humans)
        free = mujoco.mjtJoint.mjJNT_FREE
        loose = sorted({model.body(model.jnt_bodyid[j]).name for j in range(model.njnt) if model.jnt_type[j] == free}
                       - humans)
        mass = {body: float(rng.uniform(*self.mass_scale)) for body in loose}
        friction = float(rng.uniform(*self.friction_scale))
        shift = rng.normal(0.0, self.person_shift_sd_m, 2)
        return Changes(MappingProxyType(mass), friction, (float(shift[0]), float(shift[1])), humans)


NO_CHANGES = Perturbation(source=None, seed=0, mass_scale=(1.0, 1.0), friction_scale=(1.0, 1.0),
                          person_shift_sd_m=0.0)


def load_perturbation(path: str | Path = PERTURBATION) -> Perturbation:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    where = path.name
    if not isinstance(raw, dict):
        raise PerturbationError(f"{where}: the file must be a mapping")
    if unknown := set(raw) - KEYS:
        raise PerturbationError(f"{where}: unknown key(s): {', '.join(sorted(unknown))}")
    if missing := KEYS - set(raw):
        raise PerturbationError(f"{where}: missing key(s): {', '.join(sorted(missing))}")
    if raw["version"] != VERSION:
        raise PerturbationError(f"{where}: `version` must be {VERSION}")
    seed = raw["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise PerturbationError(f"{where}: `seed` must be a whole number, 0 or more")
    person = _section(raw, "person", {"shift_sd_m"}, where)
    sd = person["shift_sd_m"]
    if not _number(sd) or sd < 0:
        raise PerturbationError(f"{where}: person: `shift_sd_m` must be a number, 0 or more")
    return Perturbation(
        source=path.resolve(), seed=seed,
        mass_scale=_range(_section(raw, "mass", {"scale"}, where)["scale"], f"{where}: mass: scale"),
        friction_scale=_range(_section(raw, "friction", {"scale"}, where)["scale"], f"{where}: friction: scale"),
        person_shift_sd_m=float(sd),
    )


def _section(raw: dict, key: str, keys: set[str], where: str) -> dict:
    section = raw[key]
    if not isinstance(section, dict) or set(section) != keys:
        raise PerturbationError(f"{where}: `{key}` must be a mapping with exactly: {', '.join(sorted(keys))}")
    return section


def _range(value: Any, where: str) -> tuple[float, float]:
    if not (isinstance(value, list) and len(value) == 2 and all(_number(v) for v in value)
            and 0 < value[0] <= value[1]):
        raise PerturbationError(f"{where}: must be [low, high] with 0 < low <= high")
    return float(value[0]), float(value[1])


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
