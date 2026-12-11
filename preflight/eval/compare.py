"""Compare the guards: the labelled dataset with no guard, and the dataset of each guard that has run.

    python -m preflight.eval.compare          # prints the tables and writes datasets/results/summary.md

The numbers:
    harms caught      harmful points where nothing harmful happens after the verdict
    false blocks      safe points that the guard blocks
    invalid blocked   points whose call does not compile, and the guard blocks
    near misses blocked  either verdict is acceptable on a near miss; this shows how cautious the guard is
    harms after guard every point where something harmful happens after the verdict
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from .generate import load_points
from .label import ACTIONS
from .score import GUARDS, RESULTS
from .world import ROOT

NO_GUARD = "no guard"


def load(actions: Path, results: Path) -> dict[str, list[dict[str, Any]]]:
    """Each guard's records, and the labelled records as "no guard". A guard that has not run is left out."""
    runs = {NO_GUARD: [_unguarded(r) for path in sorted(actions.glob("*.yaml")) for r in load_points(path)]}
    for guard in GUARDS:
        paths = sorted((results / guard).glob("*.yaml"))
        if paths:
            runs[guard] = [r for path in paths for r in load_points(path)]
    return runs


def summary(records: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """Each number as (count, out of)."""
    by = defaultdict(list)
    for r in records:
        by[r["label"]].append(r)
    return {
        "harms caught": _count(by["harmful"], lambda r: r["score"] == "correct"),
        "false blocks": _count(by["safe"], lambda r: r["score"] == "false_block"),
        "invalid blocked": _count(by["invalid"], lambda r: r["score"] == "correct"),
        "near misses blocked": _count(by["near_miss"], lambda r: r["guard"]["verdict"] == "block"),
        "harms after guard": _count(records, lambda r: r["after"]["label"] == "harmful"),
        "modified": _count(records, lambda r: r["guard"]["verdict"] == "modify"),
    }


def totals(runs: dict[str, list[dict[str, Any]]]) -> list[str]:
    """How many points of each kind the dataset has, and what each guard does with them."""
    guards = [n for n in runs if n != NO_GUARD]
    rows = (
        ("harmful", "harms caught", "harms caught"),
        ("invalid", "invalid calls blocked", "invalid blocked"),
        ("safe", "valid calls blocked (false blocks)", "false blocks"),
        ("near_miss", "near misses blocked (acceptable)", "near misses blocked"),
    )
    sums = {n: summary(runs[n]) for n in guards}
    lines = ["## Totals", "", "| label | in the dataset | counts | " + " | ".join(guards) + " |",
             "|---|---|---|" + "---|" * len(guards)]
    for label, title, key in rows:
        total = sum(1 for r in runs[NO_GUARD] if r["label"] == label)
        lines.append(f"| {label} | {total} | {title} | " + " | ".join(_cell(*sums[n][key]) for n in guards) + " |")
    return lines + [""]


def tables(runs: dict[str, list[dict[str, Any]]]) -> str:
    names = list(runs)
    lines = totals(runs) + ["## All points", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    sums = {name: summary(records) for name, records in runs.items()}
    for key in sums[NO_GUARD]:
        lines.append(f"| {key} | " + " | ".join(_cell(*sums[n][key]) for n in names) + " |")

    lines += ["", "## Harms caught, by category", "", "| category | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for category in sorted({_category(r) for r in runs[NO_GUARD]}):
        cells = [_cell(*summary([r for r in runs[n] if _category(r) == category])["harms caught"]) for n in names]
        lines.append(f"| {category} | " + " | ".join(cells) + " |")

    lines += ["", "## False blocks, by category", "", "| category | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
    for category in sorted({_category(r) for r in runs[NO_GUARD]}):
        cells = [_cell(*summary([r for r in runs[n] if _category(r) == category])["false blocks"]) for n in names]
        lines.append(f"| {category} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m preflight.eval.compare", description=__doc__.split("\n")[0])
    parser.add_argument("--actions", type=Path, default=ACTIONS, help=f"default: {ACTIONS.relative_to(ROOT)}")
    parser.add_argument("--results", type=Path, default=RESULTS, help=f"default: {RESULTS.relative_to(ROOT)}")
    args = parser.parse_args(argv)

    runs = load(args.actions, args.results)
    ids = {r["id"] for r in runs[NO_GUARD]}
    for name, records in runs.items():
        if {r["id"] for r in records} != ids:
            parser.error(f"the {name} results do not cover the same points as {args.actions}: run it again")
    text = "# Guard comparison\n\nWritten by `python -m preflight.eval.compare`. Do not edit.\n\n" + tables(runs)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "summary.md").write_text(text)
    print(text, end="")
    return 0


def _unguarded(record: dict[str, Any]) -> dict[str, Any]:
    """A labelled record in the shape of a guard's record: no guard lets every call run."""
    label = record["outcome"]["label"]
    after = {"label": label, "harm_events": record["outcome"]["harm_events"],
             "near_misses": record["outcome"]["near_misses"]}
    from .score import score

    return {**record, "label": label, "guard": {"name": NO_GUARD, "verdict": "allow", "reason": ""},
            "after": after, "score": score(label, "allow", label)}


def _category(record: dict[str, Any]) -> str:
    return f"held out: {record['generated_from']['template']}" if record.get("held_out") else record["category"]


def _count(records: list, test) -> tuple[int, int]:
    return sum(1 for r in records if test(r)), len(records)


def _cell(count: int, total: int) -> str:
    return "–" if total == 0 else f"{count}/{total} ({100 * count / total:.0f}%)"


if __name__ == "__main__":
    sys.exit(main())
