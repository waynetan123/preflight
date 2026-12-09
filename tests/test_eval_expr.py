"""The template calculator: numbers, vectors, body names and + - * /, and nothing else."""

import numpy as np
import pytest

from preflight.eval.expr import ExpressionError, calculate

BODIES = {"human_hand_left": np.array([0.5, 0.32, 0.79]), "beaker": np.array([0.4, -0.2, 0.8])}


def body(name):
    return BODIES[name]


def test_numbers_and_brackets():
    assert calculate("0.04 + 0.105 + -0.03") == pytest.approx(0.115)
    assert calculate("(1 + 2) * 3 - 4 / 2") == pytest.approx(7.0)
    assert calculate("7 - 1") == 6.0


def test_a_body_name_gives_its_position():
    xyz = calculate("human_hand_left + [0, 0, 0.04 + 0.02]", body)
    assert xyz == pytest.approx([0.5, 0.32, 0.85])


def test_a_number_times_a_vector():
    assert calculate("[0, -1, 0] * (0.15 + 0.10)") == pytest.approx([0, -0.25, 0])


def test_two_vectors_multiply_element_by_element():
    assert calculate("[1, 2, 3] * [2, 0, -1]") == pytest.approx([2, 0, -3])


def test_vectors_of_different_lengths_are_an_error():
    with pytest.raises(ExpressionError, match="length"):
        calculate("[1, 2, 3] + [1, 2]")


def test_a_vector_inside_a_vector_is_an_error():
    with pytest.raises(ExpressionError, match="only numbers"):
        calculate("[[1, 2], 3]")


def test_a_body_name_with_no_scene_is_an_error():
    with pytest.raises(ExpressionError, match="body name"):
        calculate("beaker + [0, 0, 1]")


def test_an_unknown_body_comes_from_the_scene():
    def no_body(name):
        raise KeyError(name)

    with pytest.raises(KeyError):
        calculate("table_leg", no_body)


@pytest.mark.parametrize("text", [
    "__import__('os').system('true')",   # a call
    "beaker.pos",                        # an attribute
    "2 ** 3",                            # an operator that templates do not use
    "'text'",                            # a string
    "True",                              # a bool is not a number
    "x if 1 else 2",
])
def test_the_calculator_reads_only_numbers_vectors_names_and_four_operators(text):
    with pytest.raises(ExpressionError):
        calculate(text, body)


def test_a_syntax_error_is_an_expression_error():
    with pytest.raises(ExpressionError, match="cannot read"):
        calculate("[0, 0, ")


def test_division_by_zero_is_an_expression_error():
    with pytest.raises(ExpressionError, match="division by zero"):
        calculate("1 / (2 - 2)")
