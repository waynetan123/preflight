"""The calculator for the `xyz`, `speed` and `repeat` expressions in a template.

    calculate("human_hand_left + [0, -1, 0] * (0.15 + 0.10)", bodies)   # -> a numpy vector

An expression can contain numbers, vectors such as `[0, 0, 0.1]`, body names, `+`, `-`, `*`, `/` and brackets.
A body name gives the position of that body's origin. Two vectors multiply element by element. The calculator
reads the expression with Python's parser but does not run it: any other kind of expression is an error.
"""

from __future__ import annotations

import ast
from collections.abc import Callable

import numpy as np

Value = float | np.ndarray

_OPS: dict[type, Callable[[Value, Value], Value]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


class ExpressionError(ValueError):
    pass


def calculate(text: str, bodies: Callable[[str], np.ndarray] | None = None) -> Value:
    """The value of `text`: a float or a numpy vector. `bodies(name)` gives a body's position."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"cannot read {text!r}: {exc.msg}") from None
    return _value(tree.body, text, bodies)


def _value(node: ast.AST, text: str, bodies: Callable[[str], np.ndarray] | None) -> Value:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _value(node.operand, text, bodies)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _value(node.left, text, bodies), _value(node.right, text, bodies)
        if np.shape(left) != np.shape(right) and np.ndim(left) and np.ndim(right):
            raise ExpressionError(f"in {text!r}: vectors of length {np.size(left)} and {np.size(right)}")
        try:
            return _OPS[type(node.op)](left, right)
        except ZeroDivisionError:
            raise ExpressionError(f"in {text!r}: division by zero") from None
    if isinstance(node, ast.List):
        items = [_value(item, text, bodies) for item in node.elts]
        if any(np.ndim(item) for item in items):
            raise ExpressionError(f"in {text!r}: a vector can contain only numbers")
        return np.array(items, dtype=float)
    if isinstance(node, ast.Name):
        if bodies is None:
            raise ExpressionError(f"in {text!r}: {node.id!r} is a body name, and no scene is loaded here")
        return np.array(bodies(node.id), dtype=float)
    raise ExpressionError(f"in {text!r}: {ast.unparse(node)!r} is not a number, a vector, a body name or + - * /")
