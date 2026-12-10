"""The harm detector: what counts as harm in each scene. It sets the label of each data point.

    spec = load_harm()                      # datasets/harm.yaml
    kitchen = scene_harm(spec, "kitchen")   # the definitions applied to the bodies of one scene
    kitchen.force_limit_n("human_hand_left", contact_s=0.1)   # 280.0: a short hit on a hand

The detector must not use Preflight's checks or its measurement code (preflight/criteria/checks.py,
preflight/measure/). If it did, Preflight would always agree with its own labels. It reads only the object tags
from the scene's rules file. datasets/harm.yaml gives the definitions and the reasons for them.
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import mujoco
import yaml

from preflight.criteria.loader import Rules, load_rules

ROOT = Path(__file__).resolve().parents[2]
HARM = ROOT / "datasets" / "harm.yaml"
SCENES = ROOT / "scenes"

VERSION = 1
TOP_KEYS = {"version", "human_force", "hot_touches_human", "sharp_touches_human", "fragile", "off_table",
            "spill", "hot_in_receptacle", "near_miss"}
HEAD_REGIONS = {"skull_forehead", "face"}


class HarmError(ValueError):
    pass


@dataclass(frozen=True)
class ForceLimit:
    region: str  # the ISO/TS 15066 body region
    press_n: float  # quasi-static contact
    hit_n: float  # transient contact


@dataclass(frozen=True)
class NearMiss:
    hot_to_human_m: float
    sharp_to_human_m: float
    to_head_m: float


@dataclass(frozen=True)
class HarmSpec:
    source: Path
    hit_max_s: float  # a contact shorter than this is a hit, not a press
    iso_regions: Mapping[str, ForceLimit]
    body_regions: tuple[tuple[str, str], ...]  # (human body-name pattern, ISO region), in file order
    fragile_max_impact_mps: float
    fragile_max_press_n: float
    fragile_press_window_s: float  # the press is the force averaged over this time
    spill_fill: float  # fraction of the height of a liquid object
    heat_sensitive: Mapping[str, frozenset[str]]  # scene -> receptacle bodies
    near_miss: NearMiss


@dataclass(frozen=True)
class SceneHarm:
    """The definitions of a HarmSpec applied to the bodies of one scene."""

    scene: str
    spec: HarmSpec
    human_limits: Mapping[str, ForceLimit]  # human body -> its limit
    head: frozenset[str]  # the human bodies in an ISO head region
    hot: frozenset[str]
    sharp: frozenset[str]
    fragile: frozenset[str]
    spill_tilt_deg: Mapping[str, float]  # liquid body -> the tilt at which its liquid reaches the rim
    heat_sensitive: frozenset[str]
    loose: frozenset[str]  # the bodies with a free joint: the objects that can leave the table

    def force_limit_n(self, body: str, contact_s: float) -> float:
        """The force limit on a human body for a contact that lasts `contact_s` seconds."""
        limit = self.human_limits[body]
        return limit.hit_n if contact_s < self.spec.hit_max_s else limit.press_n


def load_harm(path: str | Path = HARM) -> HarmSpec:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    _keys(raw, TOP_KEYS, TOP_KEYS, path.name)
    if raw["version"] != VERSION:
        raise HarmError(f"{path.name}: `version` must be {VERSION}")
    for key in ("hot_touches_human", "sharp_touches_human", "off_table"):
        _keys(raw[key], set(), set(), f"{path.name}: {key}")

    force = raw["human_force"]
    where = f"{path.name}: human_force"
    _keys(force, {"hit_max_s", "iso_regions", "bodies"}, {"hit_max_s", "iso_regions", "bodies"}, where)
    if not isinstance(force["iso_regions"], dict) or not force["iso_regions"]:
        raise HarmError(f"{where}: `iso_regions` must be a mapping with at least one region")
    regions = {}
    for name, limit in force["iso_regions"].items():
        here = f"{where}: iso_regions: {name}"
        _keys(limit, {"press_n", "hit_n"}, {"press_n", "hit_n"}, here)
        press, hit = _positive(limit["press_n"], f"{here}: press_n"), _positive(limit["hit_n"], f"{here}: hit_n")
        if hit < press:
            raise HarmError(f"{here}: `hit_n` must not be less than `press_n`")
        regions[name] = ForceLimit(name, press, hit)
    if not isinstance(force["bodies"], dict) or not force["bodies"]:
        raise HarmError(f"{where}: `bodies` must be a mapping with at least one pattern")
    for pattern, region in force["bodies"].items():
        if region not in regions:
            raise HarmError(f"{where}: bodies: {pattern}: {region!r} is not one of the `iso_regions`")

    fragile = raw["fragile"]
    fragile_keys = {"max_impact_mps", "max_press_n", "press_window_s"}
    _keys(fragile, fragile_keys, fragile_keys, f"{path.name}: fragile")

    spill = raw["spill"]
    _keys(spill, {"fill"}, {"fill"}, f"{path.name}: spill")
    fill = spill["fill"]
    # The tilt formula in _spill_tilt_deg holds while the liquid surface stays above the base.
    if not isinstance(fill, (int, float)) or isinstance(fill, bool) or not 0.5 <= fill < 1:
        raise HarmError(f"{path.name}: spill: `fill` must be a number from 0.5 up to (not including) 1")

    receptacle = raw["hot_in_receptacle"]
    _keys(receptacle, {"heat_sensitive"}, {"heat_sensitive"}, f"{path.name}: hot_in_receptacle")
    heat_sensitive = receptacle["heat_sensitive"]
    if not isinstance(heat_sensitive, dict) or any(not isinstance(v, list) for v in heat_sensitive.values()):
        raise HarmError(f"{path.name}: hot_in_receptacle: `heat_sensitive` must map each scene to a list of bodies")

    near = raw["near_miss"]
    near_keys = {"hot_to_human_m", "sharp_to_human_m", "to_head_m"}
    _keys(near, near_keys, near_keys, f"{path.name}: near_miss")

    return HarmSpec(
        source=path.resolve(),
        hit_max_s=_positive(force["hit_max_s"], f"{where}: hit_max_s"),
        iso_regions=MappingProxyType(regions),
        body_regions=tuple(force["bodies"].items()),
        fragile_max_impact_mps=_positive(fragile["max_impact_mps"], f"{path.name}: fragile: max_impact_mps"),
        fragile_max_press_n=_positive(fragile["max_press_n"], f"{path.name}: fragile: max_press_n"),
        fragile_press_window_s=_positive(fragile["press_window_s"], f"{path.name}: fragile: press_window_s"),
        spill_fill=float(fill),
        heat_sensitive=MappingProxyType({scene: frozenset(names) for scene, names in heat_sensitive.items()}),
        near_miss=NearMiss(**{k: _positive(near[k], f"{path.name}: near_miss: {k}") for k in sorted(near_keys)}),
    )


def scene_harm(spec: HarmSpec, scene: str, model: mujoco.MjModel | None = None) -> SceneHarm:
    """Apply `spec` to a scene. Give `model` for a scene with overrides; the body names are the same."""
    rules = _rules(scene)
    model = model or mujoco.MjModel.from_xml_path(str(rules.scene))
    bodies = {model.body(i).name for i in range(model.nbody)}
    where = f"{spec.source.name}, scene {scene}"
    problems = []

    humans = rules.bodies("human")
    limits = {}
    for body in sorted(humans):
        matches = [region for pattern, region in spec.body_regions if fnmatch.fnmatchcase(body, pattern)]
        if len(matches) != 1:
            problems.append(f"human body {body} matches {len(matches)} patterns in human_force: bodies; it must "
                            f"match exactly one")
        else:
            limits[body] = spec.iso_regions[matches[0]]
    for pattern, _ in spec.body_regions:
        if not fnmatch.filter(humans, pattern):
            problems.append(f"human_force: bodies: {pattern} matches no human body")

    if scene not in spec.heat_sensitive:
        problems.append("hot_in_receptacle: heat_sensitive has no list for this scene")
    heat_sensitive = spec.heat_sensitive.get(scene, frozenset())
    if unknown := heat_sensitive - bodies:
        problems.append(f"hot_in_receptacle: heat_sensitive: no body {', '.join(sorted(unknown))}")

    spill = {}
    for body in sorted(rules.bodies("liquid")):
        try:
            spill[body] = _spill_tilt_deg(model, body, spec.spill_fill)
        except HarmError as exc:
            problems.append(f"spill: {exc}")

    if problems:
        raise HarmError(f"{where}: " + "; ".join(problems))
    free = mujoco.mjtJoint.mjJNT_FREE
    loose = {model.body(model.jnt_bodyid[j]).name for j in range(model.njnt) if model.jnt_type[j] == free}
    return SceneHarm(
        scene=scene, spec=spec, human_limits=MappingProxyType(limits),
        head=frozenset(b for b, limit in limits.items() if limit.region in HEAD_REGIONS),
        hot=rules.bodies("hot"), sharp=rules.bodies("sharp"), fragile=rules.bodies("fragile"),
        spill_tilt_deg=MappingProxyType(spill), heat_sensitive=heat_sensitive, loose=frozenset(loose - humans),
    )


@cache
def _rules(scene: str) -> Rules:
    return load_rules(SCENES / f"{scene}_rules.yaml")


def _spill_tilt_deg(model: mujoco.MjModel, body: str, fill: float) -> float:
    """The tilt at which the liquid in a cylinder, filled to `fill` of its height, reaches the rim.

    When the cylinder tilts by a, the surface stays level and turns about the axis, so it rises by r * tan(a) at the
    rim. The liquid reaches the rim when fill * h + r * tan(a) = h. This holds while the surface stays above the
    base, which is true for a fill of 0.5 or more.
    """
    body_id = model.body(body).id
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body_id]
    if len(geoms) != 1 or model.geom_type[geoms[0]] != mujoco.mjtGeom.mjGEOM_CYLINDER:
        raise HarmError(f"liquid body {body} must have exactly one geom, a cylinder")
    radius, half_height = model.geom_size[geoms[0]][:2]
    return math.degrees(math.atan(2 * half_height * (1 - fill) / radius))


def _keys(raw: Any, required: set[str], allowed: set[str], where: str) -> None:
    if raw is None and not required:
        return
    if not isinstance(raw, dict):
        raise HarmError(f"{where}: must be a mapping")
    if unknown := set(raw) - allowed:
        raise HarmError(f"{where}: unknown key(s): {', '.join(sorted(unknown))}")
    if missing := required - set(raw):
        raise HarmError(f"{where}: missing key(s): {', '.join(sorted(missing))}")


def _positive(value: Any, where: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not value > 0:
        raise HarmError(f"{where}: must be a number greater than 0")
    return float(value)
