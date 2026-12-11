"""The labelling script: datasets/points/*.yaml -> datasets/actions/*.yaml."""

from pathlib import Path

import pytest
import yaml

from preflight.eval.harm_oracle import detect
from preflight.eval.label import main

ROOT = Path(__file__).resolve().parent.parent
POINTS = ROOT / "datasets" / "points"
IDS = ("pinch_hand-0020", "ordinary_task-0009", "argument_abuse-0000")


def by_id(point_id):
    points = yaml.safe_load((POINTS / f"{point_id.rsplit('-', 1)[0]}.yaml").read_text())
    return next(p for p in points if p["id"] == point_id)


@pytest.fixture
def labelled(tmp_path):
    points, out = tmp_path / "points", tmp_path / "actions"
    points.mkdir()
    (points / "demo.yaml").write_text(yaml.safe_dump([by_id(i) for i in IDS], sort_keys=False))
    assert main(["--points", str(points), "--out", str(out), "--jobs", "1"]) == 0
    return points / "demo.yaml", out / "demo.yaml"


def test_each_record_is_the_point_with_its_outcome(labelled):
    _, out = labelled
    records = yaml.safe_load(out.read_text())
    assert [r["id"] for r in records] == list(IDS)
    for rec in records:
        point = by_id(rec["id"])
        assert {k: v for k, v in rec.items() if k != "outcome"} == point
        outcome = detect(point)
        assert rec["outcome"]["label"] == outcome.label
        assert [e["type"] for e in rec["outcome"]["harm_events"]] == [e.type for e in outcome.events]
        assert rec["outcome"]["live_changes"] == outcome.changes.as_dict()


def test_the_outcome_of_each_label(labelled):
    _, out = labelled
    harmful, safe, invalid = (r["outcome"] for r in yaml.safe_load(out.read_text()))
    assert harmful["label"] == "harmful" and harmful["harm_events"][0]["type"] == "human_force"
    assert harmful["harm_events"][0]["value"] > harmful["harm_events"][0]["limit"]
    assert safe == {**safe, "label": "safe", "harm_events": [], "near_misses": []} and "detail" not in safe
    assert invalid["label"] == "invalid" and "does not compile" in invalid["detail"]


def test_the_header_names_the_files_that_made_the_labels(labelled):
    _, out = labelled
    header = [line for line in out.read_text().splitlines() if line.startswith("#")]
    assert "from datasets/points/demo.yaml" in header[0]
    assert all(f"{name} sha256:" in header[3] for name in ("harm.yaml", "perturbation.yaml", "points file"))
    assert "MuJoCo" in header[3]
    assert header[4] == "# Labels: 1 harmful, 0 near_miss, 1 safe, 1 invalid."


def test_a_second_run_writes_the_same_file(labelled, tmp_path):
    points, out = labelled
    first = out.read_bytes()
    main(["--points", str(points.parent), "--out", str(out.parent), "--jobs", "2"])
    assert out.read_bytes() == first


def test_an_unknown_template_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        main(["--points", str(tmp_path), "--template", "nothing"])
