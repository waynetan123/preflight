"""Helpers for the scene tests: load a scene builder, and compare a built scene with the committed XML."""

import importlib.util
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType

SCENES = Path(__file__).resolve().parent.parent / "scenes"


def load_builder(name: str) -> ModuleType:
    """Import scenes/<name>.py. The builders import tabletop.py from their own folder."""
    if str(SCENES) not in sys.path:
        sys.path.insert(0, str(SCENES))
    spec = importlib.util.spec_from_file_location(name, SCENES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def stale_differences(built_xml: str, committed: Path) -> list[str]:
    """Each place where the built scene and the committed XML file differ in meaning."""
    committed_root = ET.parse(committed).getroot()
    # A default class that sets a geom pos or quat would make DEFAULTS wrong for the geoms of that class.
    assert not [g for g in committed_root.iter("default") for g in g.findall("geom")
                if {"pos", "quat"} & set(g.attrib)]
    return _scene_differences(ET.fromstring(built_xml), committed_root)


# MuJoCo leaves a pos or a quat out of the XML when the value is exactly the default. On x86 Linux, some mesh frames
# come out as 1e-17 where macOS on Apple silicon gives 0, so the same scene has different text on the two systems.
# The comparison reads a missing pos or quat of a body or geom as its default, and accepts rounding noise in numbers.
DEFAULTS = {"pos": "0 0 0", "quat": "1 0 0 0"}
DEFAULTED_TAGS = {"body", "geom"}


def _numbers(text: str) -> list[float] | None:
    try:
        return [float(v) for v in text.split()]
    except ValueError:
        return None


def _same_value(a: str | None, b: str | None) -> bool:
    x, y = _numbers(a or ""), _numbers(b or "")
    if a is None or b is None or x is None or y is None or len(x) != len(y):
        return a == b
    # MuJoCo writes 6 significant digits, so noise can change the last digit of a value.
    return all(math.isclose(p, q, rel_tol=1e-5, abs_tol=1e-9) for p, q in zip(x, y))


def _scene_differences(a: ET.Element, b: ET.Element, path: str = "mujoco", in_default: bool = False) -> list[str]:
    """Each place where two MJCF trees differ in meaning, as 'path: attribute a-value != b-value'."""
    if a.tag != b.tag:
        return [f"{path}: <{a.tag}> != <{b.tag}>"]
    in_default = in_default or a.tag == "default"
    defaults = DEFAULTS if a.tag in DEFAULTED_TAGS and not in_default else {}
    found = []
    for key in sorted(set(a.attrib) | set(b.attrib)):
        x, y = a.get(key, defaults.get(key)), b.get(key, defaults.get(key))
        if not _same_value(x, y):
            found.append(f"{path}: {key} {x!r} != {y!r}")
    if len(a) != len(b):
        return [*found, f"{path}: {len(a)} children != {len(b)}"]
    for i, (p, q) in enumerate(zip(a, b)):
        found += _scene_differences(p, q, f"{path}/{p.tag}[{p.get('name', i)}]", in_default)
    return found
