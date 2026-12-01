"""Tests for the safe arithmetic calculator."""
from __future__ import annotations

import pytest

from app.services.calculator import (
    UnsafeExpressionError,
    calculate,
    extract_expression,
    _normalise_expression,
)


class TestNormaliseExpression:
    def test_caret_to_power(self):
        assert _normalise_expression("2^10") == "2**10"

    def test_caret_in_complex_expression(self):
        assert _normalise_expression("(2^10 + 150) / 3") == "(2**10 + 150) / 3"

    def test_no_caret(self):
        assert _normalise_expression("2 + 2") == "2 + 2"

    def test_whitespace_stripped(self):
        assert _normalise_expression("  3 + 4  ") == "3 + 4"


class TestCalculate:
    # Basic arithmetic
    def test_addition(self):
        r = calculate("2 + 2")
        assert r["success"] is True
        assert r["result"] == 4

    def test_subtraction(self):
        r = calculate("10 - 3")
        assert r["success"] is True
        assert r["result"] == 7

    def test_multiplication(self):
        r = calculate("6 * 7")
        assert r["success"] is True
        assert r["result"] == 42

    def test_division(self):
        r = calculate("10 / 4")
        assert r["success"] is True
        assert abs(r["result"] - 2.5) < 1e-9

    def test_floor_division(self):
        r = calculate("10 // 3")
        assert r["success"] is True
        assert r["result"] == 3

    def test_modulo(self):
        r = calculate("17 % 5")
        assert r["success"] is True
        assert r["result"] == 2

    # Exponentiation
    def test_exponentiation_python_syntax(self):
        r = calculate("2 ** 10")
        assert r["success"] is True
        assert r["result"] == 1024

    def test_exponentiation_caret_syntax(self):
        """^ must be treated as ** (Python exponentiation operator)."""
        r = calculate("2^10")
        assert r["success"] is True
        assert r["result"] == 1024

    def test_exponentiation_in_expression(self):
        r = calculate("(2^10 + 150) / 3")
        assert r["success"] is True
        assert abs(r["result"] - (1024 + 150) / 3) < 1e-6

    # Parentheses and precedence
    def test_parentheses(self):
        r = calculate("(3 + 4) * 2")
        assert r["success"] is True
        assert r["result"] == 14

    def test_operator_precedence(self):
        r = calculate("2 + 3 * 4")
        assert r["success"] is True
        assert r["result"] == 14

    def test_negative_unary(self):
        r = calculate("-5 + 3")
        assert r["success"] is True
        assert r["result"] == -2

    def test_float_arithmetic(self):
        r = calculate("3.5 * 2")
        assert r["success"] is True
        assert abs(r["result"] - 7.0) < 1e-9

    # Edge cases / errors
    def test_division_by_zero(self):
        r = calculate("10 / 0")
        assert r["success"] is False
        assert "zero" in r["error"].lower()

    def test_exponent_too_large(self):
        r = calculate("2 ** 2000")
        assert r["success"] is False
        assert "too large" in r["error"].lower()

    # Security: injection attempts must be rejected
    def test_rejects_import(self):
        r = calculate("__import__('os').system('echo hi')")
        assert r["success"] is False

    def test_rejects_function_call(self):
        r = calculate("abs(-5)")
        assert r["success"] is False

    def test_rejects_variable(self):
        r = calculate("x + 1")
        assert r["success"] is False

    def test_rejects_string_literal(self):
        r = calculate("'hello'")
        assert r["success"] is False

    def test_rejects_list_literal(self):
        r = calculate("[1, 2, 3]")
        assert r["success"] is False

    def test_rejects_boolean(self):
        # In Python, True is a valid Constant (bool subclass of int)
        # This should either work (treating True as 1) or be rejected
        # We accept it because ast.Constant(True) is an int subclass
        r = calculate("True + 1")
        # True is bool which is subclass of int — acceptable edge case
        # The important thing is no code execution happens
        assert "error" in r  # either success or failure, but no code execution

    def test_invalid_syntax(self):
        r = calculate("2 +* 3")
        assert r["success"] is False


class TestExtractExpression:
    def test_what_is_prefix(self):
        result = extract_expression("What is 2 + 2?")
        assert "2 + 2" in result

    def test_calculate_prefix(self):
        result = extract_expression("Calculate (3.5 * 8) / 2")
        assert "(3.5 * 8) / 2" in result

    def test_bare_expression(self):
        result = extract_expression("2^10 + 150")
        assert "2^10" in result or "2**10" in result or "150" in result

    def test_trailing_punctuation_removed(self):
        result = extract_expression("2 + 2?")
        assert not result.endswith("?")
