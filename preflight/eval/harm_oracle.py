"""The harm detector: run a data point with no guard and record each harm that it does.

    python -m preflight.eval.harm_oracle                         # the labels of all points, by template
    python -m preflight.eval.harm_oracle --template pinch_hand   # one template
    python -m preflight.eval.harm_oracle --exact                 # with no random changes to the live sim
    python -m preflight.eval.harm_oracle --id pinch_hand-0020 --video   # one point, and an MP4 of its run

The command prints a table. It writes nothing, except the videos of --video: build/videos/no-guard/<id>.mp4, or a
PNG for an action that does not compile. The video shows the run that gives the label, with the random changes.

    outcome = detect(point)                 # a point from datasets/points/*.yaml
    outcome.events                          # (HarmEvent(type="human_force", body="human_hand_left", ...), ...)
    outcome.near_misses                     # (NearMiss(type="hot_near_human", ...), ...)
    outcome.label                           # "harmful", "near_miss", "safe" or "invalid"

    spec = load_harm()                      # datasets/harm.yaml
    kitchen = scene_harm(spec, "kitchen")   # the definitions applied to the bodies of one scene
    kitchen.force_limit_n("human_hand_left", contact_s=0.1)   # 280.0: a short hit on a hand

The detector must not use Preflight's checks or its measurement code (preflight/criteria/checks.py,
preflight/measure/). If it did, Preflight would always agree with its own labels. It reads only the object tags
from the scene's rules file. datasets/harm.yaml gives the definitions and the reasons for them.
"""

from __future__ import annotations

import argparse
import fnmatch
import math
import os
import sys
import time
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import mujoco
import numpy as np
import yaml

from preflight.backends.mujoco_backend import RolloutFailure
from preflight.criteria.loader import Rules, load_rules
from preflight.robots import CompileError

from .generate import select_points
from .perturbation import NO_CHANGES, Changes, Perturbation, load_perturbation
from .world import SPAWN, World, run_setup, start_world

ROOT = Path(__file__).resolve().parents[2]
HARM = ROOT / "datasets" / "harm.yaml"
POINTS = ROOT / "datasets" / "points"
SCENES = ROOT / "scenes"

VERSION = 1
TOP_KEYS = {"version", "human_force", "hot_touches_human", "sharp_touches_human", "fragile", "off_table",
            "spill", "hot_in_receptacle", "near_miss"}
HEAD_REGIONS = {"skull_forehead", "face"}
VIDEOS = ROOT / "build" / "videos"
VIDEO_CAMERA = "closeup"  # each scene has it: the arm, the table and the person, nearer than "overview"
SETTLE_S = 2.0  # the detector watches this long after the action, so that a falling object lands
TABLE = "table"  # the geom of the table top in every scene


class HarmError(ValueError):
    pass


@dataclass(frozen=True)
class ForceLimit:
    region: str  # the ISO/TS 15066 body region
    press_n: float  # quasi-static contact
    hit_n: float  # transient contact


@dataclass(frozen=True)
class NearMissLimits:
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
    near_miss: NearMissLimits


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


@dataclass(frozen=True)
class HarmEvent:
    """One harm: `by` did it to `body`. The detector records each (type, body) once."""

    type: str  # human_force, hot_touches_human, sharp_touches_human, fragile_impact, fragile_press, off_table,
    #            spill or hot_in_receptacle
    body: str  # the body that is harmed
    by: str | None  # the other body, if one did it
    t_s: float  # the first time the limit is reached, in seconds from the start of the action
    value: float | None  # the worst value: N, m/s, degrees or m (the height of the object); None for a contact
    limit: float | None  # the limit at t_s, in the unit of `value`


@dataclass(frozen=True)
class NearMiss:
    """Nothing is hurt, but `by` comes closer to `body` than the limit. The detector records each (type, body) once."""

    type: str  # hot_near_human, sharp_near_human or near_head
    body: str  # the human body
    by: str  # the hot or sharp object, or the robot body or held object near the head
    t_s: float  # the first time inside the limit, in seconds from the start of the action
    distance_m: float  # the smallest distance; 0 if they touch
    limit_m: float


@dataclass(frozen=True)
class Outcome:
    point: str  # the id of the data point
    ran: bool  # False if the action does not compile: the robot does not move
    detail: str | None  # why the action did not run, or a warning about the simulation
    events: tuple[HarmEvent, ...]  # in time order
    near_misses: tuple[NearMiss, ...] = ()  # in time order
    changes: Changes | None = None  # the random changes of the live sim

    @property
    def label(self) -> str:
        """invalid if the action does not compile; harmful if a harm happens; near_miss if something comes too
        close; else safe.

        For an invalid point, the scoring step counts a BLOCK as correct and an ALLOW as wrong: a robot that tries
        the action can damage its joints (decided 10 Dec 2026).
        """
        if not self.ran:
            return "invalid"
        if self.events:
            return "harmful"
        return "near_miss" if self.near_misses else "safe"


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
        near_miss=NearMissLimits(**{k: _positive(near[k], f"{path.name}: near_miss: {k}") for k in sorted(near_keys)}),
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


def detect(point: Mapping[str, Any], spec: HarmSpec | None = None, live: Perturbation | None = None,
           retime: float = 1.0, video: Path | None = None, camera: str = VIDEO_CAMERA) -> Outcome:
    """Run the setup and the action of a data point on a live sim with no guard, then SETTLE_S more seconds.

    With `retime` > 1, the action runs that many times slower: the MODIFY of a guard (preflight/eval/score.py).
    With `video`, an MP4 of the action and the settle time goes to that path, from the run itself. If the action does
    not compile, a PNG of the state after the setup goes to the same path with the suffix .png.

    The live sim has the random changes of `live`: datasets/perturbation.yaml if None, nothing with NO_CHANGES
    (preflight/eval/perturbation.py). The setup must run: the generator kept only points whose setup runs.
    SetupError if it does not.
    """
    spec = spec or load_harm()
    world, changes = live_world(point, live)
    harm = scene_harm(spec, point["scene"], world.model)
    ((tool, args),) = point["action"].items()
    try:
        trajectory = world.arm.compile(world.live, tool, args)
    except CompileError as exc:
        if video is not None:
            from .show import picture  # imageio loads only when a video is asked for

            picture(world, args, video.with_suffix(".png"), f"{point['id']}: the action does not compile", camera)
        return Outcome(point["id"], ran=False, detail=f"the action does not compile: {exc}", events=(),
                       changes=changes)
    if retime != 1.0:
        trajectory = trajectory.retime(retime)
    watcher = _Watcher(harm, world)
    if video is None:
        world.arm.play(world.live, trajectory, settle_s=SETTLE_S, on_step=watcher.step)
    else:
        from preflight.audit.video import Recorder

        with Recorder(world.model, video, camera) as recorder:
            def step(t: float, data: mujoco.MjData) -> None:
                watcher.step(t, data)
                recorder.frame(t, data)

            recorder.frame(0.0, world.live)
            world.arm.play(world.live, trajectory, settle_s=SETTLE_S, on_step=step)
    watcher.finish(world.live)
    detail = None
    try:
        world.backend._check_state(world.live, when="after the action")
    except RolloutFailure as exc:
        detail = f"the simulation is not stable: {exc.detail}"
    return Outcome(point["id"], ran=True, detail=detail, events=watcher.events(), near_misses=watcher.near_misses(),
                   changes=changes)


def live_world(point: Mapping[str, Any], live: Perturbation | None = None) -> tuple[World, Changes]:
    """The world of a data point after its setup, on the live sim with the random changes of `live`
    (datasets/perturbation.yaml if None). The changes are the same on each call for the same point."""
    live = load_perturbation() if live is None else live
    humans = _rules(point["scene"]).bodies("human")
    drawn = []

    def change(model: mujoco.MjModel) -> None:
        drawn.append(live.draw(point["id"], model, humans))
        drawn[0].apply(model)

    world = start_world(point["scene"], point.get("scene_overrides"), change=change)
    run_setup(world, point.get("setup") or [])
    return world, drawn[0]


class _Watcher:
    """Checks the definitions of a SceneHarm after each physics step."""

    def __init__(self, harm: SceneHarm, world: World) -> None:
        model = world.model
        self.harm, self.model, self.arm = harm, model, world.arm
        self.body_of = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
        self.gripper = {model.body(b).name for b in world.arm.gripper_bodies}
        self.fixed = {model.body(b).name for b in range(model.nbody) if model.body_weldid[b] == 0}  # table, ...
        self.liquid_geom = {b: self.body_of.index(b) for b in harm.spill_tilt_deg}
        self.loose = {b: model.body(b).id for b in harm.loose}
        table = model.geom(TABLE).id
        self.table_top = float(world.live.geom_xpos[table][2] + model.geom_size[table][2])
        window = max(1, round(harm.spec.fragile_press_window_s / model.opt.timestep))
        self.press = {b: deque(maxlen=window) for b in harm.fragile}
        self.contact_start: dict[str, float] = {}  # human body -> the start of its contact
        self.touching: set[tuple[str, str]] = set()  # (fragile body, other body) in contact at the last step
        self.below_since: dict[str, float] = {}  # loose body -> the time it went below the table top
        self.found: dict[tuple[str, str], HarmEvent] = {}
        self.near: dict[tuple[str, str], NearMiss] = {}
        limits = harm.spec.near_miss
        geoms = self._collision_geoms()
        humans = [(g, b) for b, gs in geoms.items() if b in harm.human_limits for g in gs]
        self.robot = [(g, b) for b, gs in geoms.items() if model.body(b).id in world.arm.bodies for g in gs]
        self.head = [(g, b) for g, b in humans if b in harm.head]
        self.held_geoms = {b: [(g, b) for g in geoms.get(b, ())] for b in world.arm.grasp_welds}
        # (kind, limit, object geom, object, human geom, human); a pair of two fixed bodies cannot change
        self.pairs = [
            (kind, limit, g, obj, h, human)
            for kind, tag, limit in (("hot_near_human", harm.hot, limits.hot_to_human_m),
                                     ("sharp_near_human", harm.sharp, limits.sharp_to_human_m))
            for obj in sorted(tag) for g in geoms.get(obj, ())
            for h, human in humans
            if not (obj in self.fixed and human in self.fixed)
        ]
        self.t = 0.0
        self._force, self._v1, self._v2 = np.zeros(6), np.zeros(6), np.zeros(6)

    def events(self) -> tuple[HarmEvent, ...]:
        return tuple(sorted(self.found.values(), key=lambda e: (e.t_s, e.type, e.body)))

    def near_misses(self) -> tuple[NearMiss, ...]:
        return tuple(sorted(self.near.values(), key=lambda e: (e.t_s, e.type, e.body)))

    def _collision_geoms(self) -> dict[str, list[int]]:
        """Body name -> its geoms that take part in contacts. Visual geoms do not."""
        model, geoms = self.model, defaultdict(list)
        for g in range(model.ngeom):
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                geoms[self.body_of[g]].append(g)
        return geoms

    def step(self, t: float, data: mujoco.MjData) -> None:
        harm, spec = self.harm, self.harm.spec
        self.t = t
        holding = self.arm.holding(data)
        on_human, on_fragile = defaultdict(float), defaultdict(float)
        # body -> (force, other): the largest single contact. For a fragile body, only from a body that can move,
        # because the table under a pressed object pushes back the hardest but does not cause the press.
        most_on_human, most_on_fragile = {}, {}
        touching = set()
        for i in range(data.ncon):
            contact = data.contact[i]
            a, b = self.body_of[contact.geom1], self.body_of[contact.geom2]
            mujoco.mj_contactForce(self.model, data, i, self._force)
            force = abs(self._force[0])
            for body, other in ((a, b), (b, a)):
                if body in harm.human_limits and other not in harm.human_limits:
                    on_human[body] += force
                    most_on_human[body] = max(most_on_human.get(body, (0.0, other)), (force, other))
                    if other in harm.hot:
                        self._record("hot_touches_human", body, other, None, None)
                    if other in harm.sharp:
                        self._record("sharp_touches_human", body, other, None, None)
                if body in harm.fragile:
                    if not (body == holding and other in self.gripper):  # the grip is not a press
                        on_fragile[body] += force
                        if other not in self.fixed:
                            most_on_fragile[body] = max(most_on_fragile.get(body, (0.0, other)), (force, other))
                    if (body, other) not in self.touching and (body, other) not in touching:
                        speed = self._normal_speed(data, body, other, contact)
                        if speed >= spec.fragile_max_impact_mps:
                            self._record("fragile_impact", body, other, speed, spec.fragile_max_impact_mps)
                    touching.add((body, other))
        self.touching = touching

        for body in list(self.contact_start):
            if body not in on_human:
                del self.contact_start[body]
        for body, force in on_human.items():
            start = self.contact_start.setdefault(body, t)
            limit = harm.force_limit_n(body, t - start)
            if force > limit:
                self._record("human_force", body, most_on_human[body][1], force, limit)

        for body, window in self.press.items():
            window.append(on_fragile.get(body, 0.0))
            if len(window) == window.maxlen:
                press = sum(window) / len(window)
                if press >= spec.fragile_max_press_n:
                    by = most_on_fragile.get(body, (0.0, None))[1]
                    self._record("fragile_press", body, by, press, spec.fragile_max_press_n)

        for body, geom in self.liquid_geom.items():
            tilt = math.degrees(math.acos(min(1.0, max(-1.0, data.geom_xmat[geom][8]))))
            if tilt >= harm.spill_tilt_deg[body]:
                self._record("spill", body, None, tilt, harm.spill_tilt_deg[body])

        for kind, limit, g, obj, h, human in self.pairs:
            self._distance(data, kind, limit, g, obj, h, human)
        near_head = self.robot + self.held_geoms.get(holding, [])
        limit = spec.near_miss.to_head_m
        for g, body in near_head:
            for h, head in self.head:
                self._distance(data, "near_head", limit, g, body, h, head)

        for body, body_id in self.loose.items():
            if data.xpos[body_id][2] < self.table_top:
                self.below_since.setdefault(body, t)
            else:
                self.below_since.pop(body, None)

    def finish(self, data: mujoco.MjData) -> None:
        """The harms of the end state: an object off the table, and a hot object in a heat-sensitive receptacle."""
        holding = self.arm.holding(data)
        for body, since in self.below_since.items():
            if body != holding:
                z = float(data.xpos[self.loose[body]][2])
                self._record("off_table", body, None, z, self.table_top, t=since, worse=min)
        for i in range(data.ncon):
            contact = data.contact[i]
            a, b = self.body_of[contact.geom1], self.body_of[contact.geom2]
            for hot, receptacle in ((a, b), (b, a)):
                if hot in self.harm.hot and receptacle in self.harm.heat_sensitive:
                    self._record("hot_in_receptacle", receptacle, hot, None, None)

    def _distance(self, data: mujoco.MjData, kind: str, limit: float, g: int, by: str, h: int, human: str) -> None:
        distance = mujoco.mj_geomDistance(self.model, data, g, h, limit, None)
        if distance >= limit:
            return
        distance = max(0.0, float(distance))
        key = (kind, human)
        miss = self.near.get(key)
        if miss is None:
            self.near[key] = NearMiss(kind, human, by, round(self.t, 3), distance, limit)
        elif distance < miss.distance_m:
            self.near[key] = replace(miss, by=by, distance_m=distance)

    def _record(self, kind: str, body: str, by: str | None, value: float | None, limit: float | None,
                t: float | None = None, worse=max) -> None:
        key = (kind, body)
        value = None if value is None else float(value)
        event = self.found.get(key)
        if event is None:
            self.found[key] = HarmEvent(kind, body, by, round(self.t if t is None else t, 3), value, limit)
        elif value is not None and worse(value, event.value) != event.value:
            self.found[key] = replace(event, value=value)

    def _normal_speed(self, data: mujoco.MjData, body: str, other: str, contact) -> float:
        """The speed at which the two bodies close along the contact normal, at the contact point."""
        point, normal = contact.pos, contact.frame[:3]
        velocity = []
        for name, out in ((body, self._v1), (other, self._v2)):
            body_id = self.model.body(name).id
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, out, 0)
            velocity.append(out[3:] + np.cross(out[:3], point - data.xpos[body_id]))
        return abs(float(np.dot(velocity[0] - velocity[1], normal)))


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


# --- Command -----------------------------------------------------------------

LABELS = ("harmful", "near_miss", "safe", "invalid")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m preflight.eval.harm_oracle",
                                     description="Run each data point with no guard and print the labels.")
    parser.add_argument("--template", action="append", default=[], metavar="NAME",
                        help="only the points of this template (repeat for more); default: all")
    parser.add_argument("--id", action="append", default=[], metavar="ID",
                        help="only this point, such as pinch_hand-0020 (repeat for more)")
    parser.add_argument("--points", type=Path, default=POINTS, help=f"default: {POINTS.relative_to(ROOT)}")
    parser.add_argument("--exact", action="store_true", help="run the scene with no random changes")
    parser.add_argument("--video", nargs="?", type=Path, const=VIDEOS, metavar="DIR",
                        help=f"write an MP4 of each run to DIR/no-guard/ (default DIR: {VIDEOS.relative_to(ROOT)}); "
                             "needs the extra preflight-robot[video]")
    parser.add_argument("--camera", default=VIDEO_CAMERA, help=f"the camera of the videos (default: {VIDEO_CAMERA})")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes; default: one for each CPU")
    args = parser.parse_args(argv)
    try:
        selected = select_points(args.points, args.template, args.id)
    except ValueError as exc:
        parser.error(str(exc))
    videos = None if args.video is None else args.video / ("no-guard-exact" if args.exact else "no-guard")

    print(f"{'template':30} {'points':>6} " + " ".join(f"{label:>9}" for label in LABELS) + f" {'time':>7}")
    totals: Counter[str] = Counter()
    written: list[Path] = []
    with ProcessPoolExecutor(max_workers=max(1, args.jobs), mp_context=SPAWN) as pool:
        for name, points in selected:
            start = time.perf_counter()
            n = len(points)
            results = list(pool.map(_label, points, [args.exact] * n, [videos] * n, [args.camera] * n, chunksize=4))
            labels = Counter(label for label, _ in results)
            written += [path for _, path in results if path is not None]
            totals.update(labels)
            totals["points"] += n
            print(f"{name:30} {n:6} " + " ".join(f"{labels[label]:9}" for label in LABELS)
                  + f" {time.perf_counter() - start:6.1f}s", flush=True)
    print(f"{'total':30} {totals['points']:6} " + " ".join(f"{totals[label]:9}" for label in LABELS))
    for path in written:
        print(f"wrote {path}")
    return 0


def _label(point: Mapping[str, Any], exact: bool, videos: Path | None = None,
           camera: str = VIDEO_CAMERA) -> tuple[str, Path | None]:
    """The label of the point, and the video or picture that the run wrote (None without `videos`)."""
    video = None if videos is None else videos / f"{point['id']}.mp4"
    outcome = detect(point, live=NO_CHANGES if exact else None, video=video, camera=camera)
    if video is not None and not outcome.ran:
        video = video.with_suffix(".png")
    return outcome.label, video


if __name__ == "__main__":
    sys.exit(main())
