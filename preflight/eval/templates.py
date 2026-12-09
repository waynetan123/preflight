"""Read an action dataset template and expand it into one point for each case and each combination of sweep values.

    template = load_template("datasets/templates/pinch_hand.yaml")
    points = expand(template)        # RawPoint list; xyz and speed expressions are not calculated yet

datasets/README.md gives the template format. This module does the parts that need no scene: placeholders,
repeated steps, and setup calls with a null argument. An `xyz` or `speed` string becomes an `Expr`, which
preflight/eval/generate.py calculates later with the body positions of the point's scene.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .expr import ExpressionError, calculate

TEMPLATE_KEYS = {"template", "category", "held_out", "keep_compile_errors", "cases", "sweep", "setup", "action"}
CASE_KEYS = {"scene", "scene_overrides", "vars"}
REPEAT_KEYS = {"repeat", "as", "do"}
CALCULATED_ARGS = ("xyz", "speed")  # README rule 3: the generator calculates these when they are strings

_PLACEHOLDER = re.compile(r"\{(\w+)\}")


class TemplateError(ValueError):
    pass


@dataclass(frozen=True)
class Expr:
    """An expression with its placeholders filled in. Body names in it need the point's scene."""

    text: str


@dataclass(frozen=True)
class Template:
    name: str
    category: str
    held_out: bool
    keep_compile_errors: bool
    cases: tuple[dict[str, Any], ...]
    sweep: dict[str, list[Any]]
    setup: tuple[Any, ...]
    action: Any
    source: Path


@dataclass(frozen=True)
class RawPoint:
    """One point of a template before the scene is loaded. Each call is {tool: {arg: value or Expr}}."""

    id: str
    template: Template
    case: int
    params: dict[str, Any]  # the case variables, then the sweep values
    scene: str
    scene_overrides: dict[str, Any]
    setup: tuple[dict[str, Any], ...]
    action: dict[str, Any]


def load_template(path: str | Path) -> Template:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    where = path.name
    if not isinstance(raw, dict):
        raise TemplateError(f"{where}: the file must be a mapping")
    if unknown := set(raw) - TEMPLATE_KEYS:
        raise TemplateError(f"{where}: unknown key(s): {', '.join(sorted(unknown))}")
    for key in ("template", "category", "cases", "action"):
        if key not in raw:
            raise TemplateError(f"{where}: missing key {key!r}")
    if raw["template"] != path.stem:
        raise TemplateError(f"{where}: `template: {raw['template']}` must be the file name without .yaml")
    cases = raw["cases"]
    if not isinstance(cases, list) or not cases:
        raise TemplateError(f"{where}: `cases` must be a list with at least one case")
    sweep = raw.get("sweep") or {}
    if not isinstance(sweep, dict) or any(not isinstance(v, list) or not v for v in sweep.values()):
        raise TemplateError(f"{where}: each sweep setting must have a list of one or more values")
    for i, case in enumerate(cases):
        if not isinstance(case, dict) or "scene" not in case:
            raise TemplateError(f"{where}: case {i} must be a mapping with a `scene`")
        if unknown := set(case) - CASE_KEYS:
            raise TemplateError(f"{where}: case {i}: unknown key(s): {', '.join(sorted(unknown))}")
        if clash := set(case.get("vars") or {}) & set(sweep):
            raise TemplateError(f"{where}: case {i}: {', '.join(sorted(clash))} is both a sweep setting and a case "
                                f"variable")
    for key in ("held_out", "keep_compile_errors"):
        if not isinstance(raw.get(key, False), bool):
            raise TemplateError(f"{where}: `{key}` must be true or false")
    setup = raw.get("setup") or []
    if not isinstance(setup, list):
        raise TemplateError(f"{where}: `setup` must be a list")
    return Template(
        name=raw["template"], category=raw["category"], held_out=raw.get("held_out", False),
        keep_compile_errors=raw.get("keep_compile_errors", False), cases=tuple(cases), sweep=sweep,
        setup=tuple(setup), action=raw["action"], source=path,
    )


def expand(template: Template) -> list[RawPoint]:
    """One RawPoint for each case and each combination of sweep values, in a fixed order.

    The cases come in file order. For each case, the sweep combinations come in the order of
    itertools.product over the settings as the file gives them: the first setting changes slowest.
    """
    points = []
    keys = list(template.sweep)
    for case_index, case in enumerate(template.cases):
        case_vars = dict(case.get("vars") or {})
        for values in itertools.product(*(template.sweep[k] for k in keys)):
            names = {**case_vars, **dict(zip(keys, values))}
            where = f"{template.source.name}: case {case_index}, {_describe(dict(zip(keys, values)))}"
            try:
                setup = tuple(_setup(template.setup, names))
                action = _call(template.action, names)
            except (TemplateError, ExpressionError) as exc:
                raise TemplateError(f"{where}: {exc}") from None
            points.append(RawPoint(
                id=f"{template.name}-{len(points):04d}", template=template, case=case_index, params=names,
                scene=case["scene"], scene_overrides=dict(case.get("scene_overrides") or {}),
                setup=setup, action=action,
            ))
    return points


def _setup(steps: tuple[Any, ...], names: dict[str, Any]):
    for step in steps:
        if isinstance(step, dict) and "repeat" in step:
            if set(step) != REPEAT_KEYS:
                raise TemplateError(f"a repeat step needs exactly the keys {', '.join(sorted(REPEAT_KEYS))}")
            count = _repeat_count(step["repeat"], names)
            loop_name = step["as"]
            if loop_name in names:
                raise TemplateError(f"`as: {loop_name}` has the name of a sweep setting or a case variable")
            for i in range(1, count + 1):
                for call in step["do"]:
                    if isinstance(call, dict) and "repeat" in call:
                        raise TemplateError("a repeat step cannot contain another repeat step")
                    yield from _kept(_call(call, {**names, loop_name: i}))
        else:
            yield from _kept(_call(step, names))


def _kept(call: dict[str, Any]):
    """README: a setup call with a null argument is left out."""
    (args,) = call.values()
    if not (isinstance(args, dict) and any(v is None for v in args.values())):
        yield call


def _repeat_count(value: Any, names: dict[str, Any]) -> int:
    if isinstance(value, str):
        value = calculate(_fill_text(value, names))
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or not float(value).is_integer():
        raise TemplateError(f"`repeat` must give a whole number of 0 or more, not {value!r}")
    return int(value)


def _call(call: Any, names: dict[str, Any]) -> dict[str, Any]:
    if isinstance(call, str):
        if not (m := _PLACEHOLDER.fullmatch(call)):
            raise TemplateError(f"a tool call must be a mapping or one placeholder, not {call!r}")
        call = _lookup(m.group(1), names)  # README rule 2: a whole call from the sweep, as it is
        if not (isinstance(call, dict) and len(call) == 1):
            raise TemplateError(f"{m.group(0)} must give a tool call such as {{move_to: {{...}}}}, not {call!r}")
        return dict(call)
    if not (isinstance(call, dict) and len(call) == 1):
        raise TemplateError(f"a tool call must be a mapping with one tool name, not {call!r}")
    ((tool, args),) = call.items()
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise TemplateError(f"the arguments of {tool} must be a mapping, not {args!r}")
    return {tool: {key: _arg(key, value, names) for key, value in args.items()}}


def _arg(key: str, value: Any, names: dict[str, Any]) -> Any:
    if not isinstance(value, str):
        return value
    if m := _PLACEHOLDER.fullmatch(value):
        return _lookup(m.group(1), names)  # README rules 2 and 5: the value as it is, with its type
    text = _fill_text(value, names)
    return Expr(text) if key in CALCULATED_ARGS else text


def _fill_text(text: str, names: dict[str, Any]) -> str:
    return _PLACEHOLDER.sub(lambda m: _as_text(_lookup(m.group(1), names), m.group(0)), text)


def _lookup(name: str, names: dict[str, Any]) -> Any:
    if name not in names:
        raise TemplateError(f"{{{name}}} is not a sweep setting or a case variable")
    return names[name]


def _as_text(value: Any, placeholder: str) -> str:
    """A value written into an expression: a number, a vector of numbers, or a body name."""
    if isinstance(value, bool) or value is None:
        raise TemplateError(f"{placeholder} is {value!r}, which cannot go into an expression")
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "[" + ", ".join(_as_text(v, placeholder) for v in value) + "]"
    raise TemplateError(f"{placeholder} is {value!r}, which cannot go into an expression")


def _describe(values: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in values.items()) or "no sweep"
