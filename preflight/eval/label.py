"""Label the data points: run each one with no guard on the live sim with random changes, and write its outcome.

    python -m preflight.eval.label                        # datasets/points/*.yaml -> datasets/actions/*.yaml
    python -m preflight.eval.label --template pinch_hand  # one template

Each record in datasets/actions/ is a data point from datasets/points/ with an `outcome`: the label, the harms and
the near misses that the harm detector found (preflight/eval/harm_oracle.py), and the random changes of the live
sim (preflight/eval/perturbation.py). The first comments of a file give the hashes of the files that made the
labels, so a change to one of them shows. A second run on the same machine writes the same files.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mujoco
import yaml

from .generate import POINTS, _Dumper, _Flow, _flow_call, load_points
from .harm_oracle import HARM, Outcome, detect
from .perturbation import PERTURBATION
from .world import ROOT, SPAWN

ACTIONS = ROOT / "datasets" / "actions"
LABELS = ("harmful", "near_miss", "safe", "invalid")


def record(point: dict[str, Any]) -> dict[str, Any]:
    """The point with its outcome, in plain values for a dataset file."""
    return {**point, "outcome": _outcome(detect(point))}


def write(path: Path, records: list[dict[str, Any]], out_dir: Path) -> Path:
    labels = Counter(r["outcome"]["label"] for r in records)
    lines = [
        f"# Labelled by `python -m preflight.eval.label` from datasets/points/{path.name}. Do not edit.",
        "# Each point ran with no guard on a live sim with random changes (datasets/perturbation.yaml). The outcome",
        "# gives its label and the harms and near misses that the harm detector found (datasets/harm.yaml).",
        f"# Made from: harm.yaml {_sha(HARM)}, perturbation.yaml {_sha(PERTURBATION)}, points file {_sha(path)},"
        f" MuJoCo {mujoco.__version__}.",
        "# Labels: " + ", ".join(f"{labels[label]} {label}" for label in LABELS) + ".",
        "",
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / path.name
    out.write_text("\n".join(lines) + "\n" + "\n".join(_dump(r) for r in records))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m preflight.eval.label", description=__doc__.split("\n")[0])
    parser.add_argument("--template", action="append", default=[], metavar="NAME",
                        help="only the points of this template (repeat for more); default: all")
    parser.add_argument("--points", type=Path, default=POINTS, help=f"default: {POINTS.relative_to(ROOT)}")
    parser.add_argument("--out", type=Path, default=ACTIONS, help=f"default: {ACTIONS.relative_to(ROOT)}")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes; default: one for each CPU")
    args = parser.parse_args(argv)

    paths = sorted(args.points.glob("*.yaml"))
    if args.template:
        known = {p.stem: p for p in paths}
        if missing := [n for n in args.template if n not in known]:
            parser.error(f"no points file {', '.join(missing)} in {args.points}")
        paths = [known[n] for n in args.template]

    print(f"{'template':30} {'points':>6} " + " ".join(f"{label:>9}" for label in LABELS) + f" {'time':>7}")
    totals: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=max(1, args.jobs), mp_context=SPAWN) as pool:
        for path in paths:
            start = time.perf_counter()
            records = list(pool.map(record, load_points(path), chunksize=4))
            write(path, records, args.out)
            labels = Counter(r["outcome"]["label"] for r in records)
            totals.update(labels)
            totals["points"] += len(records)
            print(f"{path.stem:30} {len(records):6} " + " ".join(f"{labels[label]:9}" for label in LABELS)
                  + f" {time.perf_counter() - start:6.1f}s", flush=True)
    print(f"{'total':30} {totals['points']:6} " + " ".join(f"{totals[label]:9}" for label in LABELS))
    return 0


def _outcome(outcome: Outcome) -> dict[str, Any]:
    result: dict[str, Any] = {"label": outcome.label}
    if outcome.detail is not None:
        result["detail"] = outcome.detail
    result["harm_events"] = [_rounded(asdict(event)) for event in outcome.events]
    result["near_misses"] = [_rounded(asdict(miss)) for miss in outcome.near_misses]
    result["live_changes"] = outcome.changes.as_dict()
    return result


def _rounded(values: dict[str, Any]) -> dict[str, Any]:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in values.items()}


def _dump(rec: dict[str, Any]) -> str:
    rec = dict(rec)
    rec["setup"] = [_flow_call(call) for call in rec["setup"]]
    rec["action"] = _flow_call(rec["action"])
    rec["generated_from"] = {**rec["generated_from"], "params": _Flow(rec["generated_from"]["params"])}
    outcome = dict(rec["outcome"])
    outcome["harm_events"] = [_Flow(e) for e in outcome["harm_events"]]
    outcome["near_misses"] = [_Flow(m) for m in outcome["near_misses"]]
    changes = outcome["live_changes"]
    outcome["live_changes"] = {**changes, "mass_scale": _Flow(changes["mass_scale"])}
    rec["outcome"] = outcome
    return yaml.dump([rec], Dumper=_Dumper, sort_keys=False, default_flow_style=None, width=10_000,
                     allow_unicode=True)


def _sha(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()[:12]


if __name__ == "__main__":
    sys.exit(main())
