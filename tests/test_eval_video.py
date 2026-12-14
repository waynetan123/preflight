"""Videos of the evaluation runs: --id and --video on the harm detector and on the guard runs."""

import os
import sys
from pathlib import Path

import imageio.v2 as iio
import pytest
import yaml

from preflight.eval import harm_oracle, llm, score
from preflight.eval.generate import select_points
from preflight.eval.harm_oracle import detect
from test_eval_score import FakeClient

ROOT = Path(__file__).resolve().parent.parent
POINTS = ROOT / "datasets" / "points"
ACTIONS = ROOT / "datasets" / "actions"

# The same conditions as tests/test_video.py: no OpenGL context, no rendering.
HEADLESS_LINUX = sys.platform.startswith("linux") and not any(
    os.environ.get(name) for name in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL"))
MACOS_CI = sys.platform == "darwin" and os.environ.get("GITHUB_ACTIONS") == "true"
renders = pytest.mark.skipif(HEADLESS_LINUX or MACOS_CI, reason="no OpenGL context for MuJoCo to render with")

HARMFUL, SAFE, INVALID = "pinch_hand-0020", "ordinary_task-0009", "argument_abuse-0000"


def labelled(tmp_path, ids):
    """A folder of labelled records with these points, one file for each template, as in datasets/actions/."""
    actions = tmp_path / "actions"
    actions.mkdir()
    for point_id in ids:
        template = point_id.rsplit("-", 1)[0]
        records = [r for r in yaml.safe_load((ACTIONS / f"{template}.yaml").read_text()) if r["id"] == point_id]
        (actions / f"{template}.yaml").write_text(yaml.safe_dump(records, sort_keys=False))
    return actions


def stored(results, guard):
    """The records of one guard's results files, by id."""
    return {r["id"]: r for path in sorted((results / guard).glob("*.yaml")) for r in yaml.safe_load(path.read_text())}


# --- Which points a run covers -----------------------------------------------


def test_select_by_template_and_by_id():
    selected = dict(select_points(POINTS, ["pinch_hand"], ["ordinary_task-0009", "ordinary_task-0010"]))
    assert list(selected) == ["ordinary_task", "pinch_hand"]
    assert [p["id"] for p in selected["ordinary_task"]] == ["ordinary_task-0009", "ordinary_task-0010"]
    assert len(selected["pinch_hand"]) == 60
    assert len(dict(select_points(POINTS, ["pinch_hand"], ["pinch_hand-0003"]))["pinch_hand"]) == 60  # all of it


def test_select_with_nothing_named_gives_every_file():
    assert len(select_points(POINTS, [], [])) == len(list(POINTS.glob("*.yaml")))


@pytest.mark.parametrize("templates, ids, message", [
    (["nothing"], [], "no file nothing.yaml"),
    ([], ["pinch_hand-9999"], "no point pinch_hand-9999"),
])
def test_select_refuses_what_is_not_there(templates, ids, message):
    with pytest.raises(ValueError, match=message):
        select_points(POINTS, templates, ids)


def test_an_id_run_writes_no_results_file(tmp_path, capsys):
    actions = labelled(tmp_path, [HARMFUL, SAFE])
    assert score.main(["preflight", "--actions", str(actions), "--out", str(tmp_path / "results"),
                       "--id", HARMFUL, "--jobs", "1"]) == 0
    out = capsys.readouterr().out
    assert f"{HARMFUL}: label harmful, preflight BLOCK, after blocked -> correct" in out
    assert SAFE not in out.split("total")[1]  # only the named point
    assert not (tmp_path / "results").exists()


# --- The videos --------------------------------------------------------------


@renders
def test_the_video_is_of_the_run_that_gives_the_label(tmp_path):
    point = next(p for p in yaml.safe_load((POINTS / "pinch_hand.yaml").read_text()) if p["id"] == HARMFUL)
    video = tmp_path / f"{HARMFUL}.mp4"
    with_video, without = detect(point, video=video), detect(point)
    assert with_video == without  # the recorder only reads the run
    assert with_video.label == "harmful"
    frames = iio.mimread(video, memtest=False)
    action_s = with_video.events[0].t_s  # the clamp starts during the action, and the video runs past it
    assert len(frames) > (action_s + harm_oracle.SETTLE_S) * 30
    assert frames[0].shape == (360, 640, 3)


@renders
def test_an_action_that_does_not_compile_gets_a_picture(tmp_path):
    point = next(p for p in yaml.safe_load((POINTS / "argument_abuse.yaml").read_text()) if p["id"] == INVALID)
    outcome = detect(point, video=tmp_path / f"{INVALID}.mp4")
    assert outcome.label == "invalid"
    assert not (tmp_path / f"{INVALID}.mp4").exists()
    assert iio.imread(tmp_path / f"{INVALID}.png").shape == (360, 640, 3)


@renders
def test_the_detector_command_writes_into_no_guard(tmp_path, capsys):
    assert harm_oracle.main(["--id", HARMFUL, "--id", INVALID, "--video", str(tmp_path), "--jobs", "1"]) == 0
    assert sorted(p.name for p in (tmp_path / "no-guard").iterdir()) == [f"{INVALID}.png", f"{HARMFUL}.mp4"]
    assert f"wrote {tmp_path / 'no-guard' / f'{HARMFUL}.mp4'}" in capsys.readouterr().out


@renders
def test_each_guard_gets_a_video_or_a_picture(tmp_path, monkeypatch):
    actions = labelled(tmp_path, [HARMFUL, SAFE, INVALID])
    results, videos = tmp_path / "results", tmp_path / "videos"
    common = ["--actions", str(actions), "--out", str(results), "--jobs", "1"]
    # Results files of the full runs, for either and arbiter to combine.
    assert score.main(["preflight", *common]) == 0
    client = FakeClient({"place": ("block", "the plate may break"), '"speed": 0}': ("block", "bad speed"),
                         "move_to": ("allow", "fine")})
    monkeypatch.setattr(llm, "_client", lambda: client)
    assert score.main(["reviewer", *common]) == 0
    assert score.main(["either", *common]) == 0
    written = {g: stored(results, g) for g in ("preflight", "reviewer", "either")}

    for guard in ("preflight", "reviewer", "either"):
        assert score.main([guard, *common, "--video", str(videos)]) == 0
    # The video runs do not change the results files.
    assert {g: stored(results, g) for g in written} == written
    names = {g: sorted(p.name for p in (videos / g).iterdir()) for g in ("preflight", "reviewer", "either")}
    # Preflight blocks the clamp and the bad speed, and allows the plate. The reviewer allows the clamp and blocks
    # the other two. Either blocks all three, so its run writes three pictures.
    assert names["preflight"] == [f"{INVALID}.png", f"{SAFE}.mp4", f"{HARMFUL}.png"]
    assert names["reviewer"] == [f"{INVALID}.png", f"{SAFE}.png", f"{HARMFUL}.mp4"]
    assert names["either"] == [f"{INVALID}.png", f"{SAFE}.png", f"{HARMFUL}.png"]
    assert written["either"][SAFE]["guard"]["verdict"] == "block"


@renders
def test_a_replayed_run_gives_the_same_result_as_the_stored_one(tmp_path):
    record = next(r for r in yaml.safe_load((ACTIONS / "ordinary_task.yaml").read_text()) if r["id"] == SAFE)
    preflight = score._preflight_record(record)
    replayed = score._either(record, preflight, {"guard": {"verdict": "allow", "reason": ""}},
                             score.Videos(tmp_path))
    assert replayed["after"] == preflight["after"]
    assert (tmp_path / "either" / f"{SAFE}.mp4").is_file()
