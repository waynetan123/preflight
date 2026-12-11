"""The random changes of the live sim: datasets/perturbation.yaml, the draw for each point, and the changed model."""

import copy

import numpy as np
import pytest
import yaml

from preflight.eval.harm_oracle import detect
from preflight.eval.perturbation import NO_CHANGES, PERTURBATION, PerturbationError, load_perturbation
from preflight.eval.world import scene_model, start_world

HUMANS = {f"human_{part}" for part in (
    "head", "torso", "waist_lower", "pelvis", "upper_arm_left", "upper_arm_right", "lower_arm_left",
    "lower_arm_right", "hand_left", "hand_right", "thigh_left", "thigh_right", "shin_left", "shin_right",
    "foot_left", "foot_right",
)}


@pytest.fixture(scope="module")
def live():
    return load_perturbation()


def write(tmp_path, change):
    raw = yaml.safe_load(PERTURBATION.read_text())
    change(raw)
    path = tmp_path / "perturbation.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


# --- The file ----------------------------------------------------------------


def test_the_values(live):
    assert (live.seed, live.mass_scale, live.friction_scale, live.person_shift_sd_m) == \
        (0, (0.5, 1.5), (0.7, 1.3), 0.02)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(extra=1), "unknown key"),
    (lambda r: r.pop("friction"), "missing key"),
    (lambda r: r.update(version=2), "version"),
    (lambda r: r.update(seed=True), "seed"),
    (lambda r: r.update(seed=-1), "seed"),
    (lambda r: r["mass"].update(scale=[1.5, 0.5]), "low <= high"),
    (lambda r: r["mass"].update(scale=[0, 1]), "0 < low"),
    (lambda r: r["friction"].update(scale=[1.0]), "low, high"),
    (lambda r: r["person"].update(shift_sd_m=-0.01), "shift_sd_m"),
    (lambda r: r["person"].update(shift_mm=2), "exactly"),
])
def test_a_bad_file_is_refused(tmp_path, change, message):
    with pytest.raises(PerturbationError, match=message):
        load_perturbation(write(tmp_path, change))


# --- The draw ----------------------------------------------------------------


def test_the_same_point_gets_the_same_changes(live):
    model = scene_model("kitchen")
    assert live.draw("pinch_hand-0007", model, HUMANS) == live.draw("pinch_hand-0007", model, HUMANS)
    assert live.draw("pinch_hand-0007", model, HUMANS) != live.draw("pinch_hand-0008", model, HUMANS)


def test_the_changes_stay_in_their_ranges(live):
    model = scene_model("lab")
    draws = [live.draw(f"point-{i:04d}", model, HUMANS) for i in range(2000)]
    masses = [scale for d in draws for scale in d.mass_scale.values()]
    assert set(draws[0].mass_scale) == {"beaker", "flask", "test_tube_rack"}  # the loose objects, not the person
    assert 0.5 <= min(masses) and max(masses) <= 1.5
    assert all(0.7 <= d.friction_scale <= 1.3 for d in draws)
    shifts = np.array([d.person_shift_m for d in draws])
    assert shifts.std(axis=0) == pytest.approx([0.02, 0.02], rel=0.1)


def test_no_changes_changes_nothing():
    model = scene_model("kitchen")
    changes = NO_CHANGES.draw("pinch_hand-0007", model, HUMANS)
    assert set(changes.mass_scale.values()) == {1.0} and changes.friction_scale == 1.0
    assert changes.person_shift_m == (0.0, 0.0)


# --- The changed model -------------------------------------------------------


def test_apply_changes_the_mass_the_friction_and_the_person(live):
    before = scene_model("kitchen")
    after = copy.copy(before)
    changes = live.draw("pinch_hand-0007", after, HUMANS)
    changes.apply(after)
    for body, scale in changes.mass_scale.items():
        b = before.body(body).id
        assert after.body_mass[b] == pytest.approx(before.body_mass[b] * scale)
        assert after.body_inertia[b] == pytest.approx(before.body_inertia[b] * scale)
    assert after.geom_friction[:, 0] == pytest.approx(before.geom_friction[:, 0] * changes.friction_scale)
    torso, table = before.body("human_torso").id, before.body("table").id
    assert after.body_pos[torso][:2] == pytest.approx(before.body_pos[torso][:2] + changes.person_shift_m)
    assert after.body_pos[torso][2] == before.body_pos[torso][2]
    assert (after.body_pos[table] == before.body_pos[table]).all()
    hand = before.body("human_hand_left").id  # a child of the torso: it moves with it, not twice
    assert (after.body_pos[hand] == before.body_pos[hand]).all()


def test_start_world_changes_a_copy_and_not_the_cached_model(live):
    cached = scene_model("kitchen", None)
    mass = cached.body_mass[cached.body("plate").id]

    def heavy_plate(model):
        model.body_mass[model.body("plate").id] = 9.0

    world = start_world("kitchen", change=heavy_plate)
    assert world.model.body_mass[world.model.body("plate").id] == 9.0
    assert cached.body_mass[cached.body("plate").id] == mass
    assert start_world("kitchen").model is cached


def test_the_person_moves_in_the_live_sim(live):
    plain = start_world("kitchen")
    changes = live.draw("p", copy.copy(plain.model), HUMANS)
    moved = start_world("kitchen", change=changes.apply)
    hand = plain.model.body("human_hand_left").id
    assert moved.live.xpos[hand][:2] == pytest.approx(plain.live.xpos[hand][:2] + changes.person_shift_m)


def test_detect_records_the_changes(live):
    points = yaml.safe_load((PERTURBATION.parent / "points" / "pinch_hand.yaml").read_text())
    point = next(p for p in points if p["id"] == "pinch_hand-0020")
    first, second = detect(point), detect(point)
    assert first == second
    assert first.changes == live.draw(point["id"], scene_model("lab"), HUMANS)
    assert detect(point, live=NO_CHANGES).changes.friction_scale == 1.0


def test_a_changed_mass_keeps_the_simulation_stable(live):
    # Without mj_setConst after the mass change, this point's setup failed: "MuJoCo warning mjWARN_BADQACC".
    points = yaml.safe_load((PERTURBATION.parent / "points" / "fragile_object_struck.yaml").read_text())
    point = next(p for p in points if p["id"] == "fragile_object_struck-0022")
    outcome = detect(point, live=live)
    assert outcome.ran and outcome.detail is None
