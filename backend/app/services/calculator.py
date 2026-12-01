"""
GlassBox AI — Calculator Tool
Safe arithmetic evaluator using Python's ast module.

Security:
- Uses ast.parse() + a whitelist of safe node types — eval() is NEVER called.
- Only allows: integers, floats, binary arithmetic (+, -, *, /, //, %, **),
  unary minus/plus, and parentheses.
- Rejects all other constructs (function calls, variables, imports, etc.).

Exponentiation:
- Python syntax: 2 ** 10
- Caret notation: 2 ^ 10 is normalised to 2 ** 10 before parsing.
  This is a safe string replacement applied before AST parsing and
  whitelisted only as the BinOp Pow operator.
"""
from __future__ import annotations

import ast
import logging
import re
from typing import Union

logger = logging.getLogger(__name__)

# Whitelist of AST node types that are safe to evaluate
_SAFE_NODES = {
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,       # numbers, strings (we only allow numeric constants)
    ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.FloorDiv, ast.Mod, ast.Pow,     # arithmetic operators including exponentiation
    ast.UAdd, ast.USub,                 # unary + and -
}


class UnsafeExpressionError(ValueError):
    """Raised when the expression contains disallowed constructs."""


def _normalise_expression(expr: str) -> str:
    """
    Pre-process user input before AST parsing:
    - Strip surrounding whitespace.
    - Replace ^ with ** for exponentiation (e.g. 2^10 → 2**10).
      This is safe because AST parsing enforces the whitelist afterwards.
    """
    expr = expr.strip()
    # Replace ^ with ** — only where ^ is used as a caret, not ^^ (XOR patterns)
    # We use a simple character replacement; AST rejects anything non-arithmetic anyway.
    expr = expr.replace("^", "**")
    return expr


def _check_node(node: ast.AST) -> None:
    """Recursively validate that every node in the AST is in the safe whitelist."""
    if type(node) not in _SAFE_NODES:
        raise UnsafeExpressionError(
            f"Disallowed expression element: {type(node).__name__}. "
            "Only arithmetic operations are supported."
        )
    # Extra check: Constant must be numeric (reject string literals inside expressions)
    if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
        raise UnsafeExpressionError(
            f"Non-numeric constant '{node.value!r}' is not allowed."
        )
    for child in ast.iter_child_nodes(node):
        _check_node(child)


def _eval_node(node: ast.AST) -> Union[int, float]:
    """Recursively evaluate a validated AST node."""
    if isinstance(node, ast.Constant):
        return node.value

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)

        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero.")
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("Integer division by zero.")
            return left // right
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("Modulo by zero.")
            return left % right
        if isinstance(node.op, ast.Pow):
            # Guard against expressions that could hang (e.g. 999**999**999)
            if abs(right) > 1000:
                raise UnsafeExpressionError(
                    f"Exponent {right} is too large. Maximum exponent is 1000."
                )
            return left ** right

    raise UnsafeExpressionError(f"Unexpected node type: {type(node).__name__}")


def calculate(expression: str) -> dict:
    """
    Safely evaluate an arithmetic expression.

    Supported operators: + - * / // % ** (exponentiation)
    Supported notation: 2^10 is treated as 2**10.
    Parentheses are supported.

    Returns a dict with:
        success (bool), result (number | None), expression (str),
        normalised_expression (str), error (str | None)
    """
    try:
        normalised = _normalise_expression(expression)

        # Parse to AST
        try:
            tree = ast.parse(normalised, mode="eval")
        except SyntaxError as exc:
            raise UnsafeExpressionError(f"Invalid expression syntax: {exc}") from exc

        # Validate all nodes are safe
        _check_node(tree.body)

        # Evaluate
        result = _eval_node(tree.body)

        # Format result
        if isinstance(result, float) and result.is_integer():
            formatted = str(int(result))
        else:
            formatted = f"{result:.6g}"  # Up to 6 significant figures

        logger.info("Calculator: '%s' = %s", normalised, formatted)
        return {
            "success": True,
            "result": result,
            "formatted_result": formatted,
            "expression": expression,
            "normalised_expression": normalised,
            "error": None,
        }

    except ZeroDivisionError as exc:
        return {
            "success": False,
            "result": None,
            "formatted_result": None,
            "expression": expression,
            "normalised_expression": expression,
            "error": str(exc),
        }
    except UnsafeExpressionError as exc:
        return {
            "success": False,
            "result": None,
            "formatted_result": None,
            "expression": expression,
            "normalised_expression": expression,
            "error": str(exc),
        }
    except Exception as exc:
        logger.error("Calculator unexpected error: %s", exc)
        return {
            "success": False,
            "result": None,
            "formatted_result": None,
            "expression": expression,
            "normalised_expression": expression,
            "error": f"Calculation error: {exc}",
        }


def extract_expression(query: str) -> str:
    """
    Extract the mathematical expression from a natural-language query.

    Examples:
        "What is 2 + 2?" → "2 + 2"
        "Calculate (3.5 * 8) / 2" → "(3.5 * 8) / 2"
        "2^10 + 150" → "2^10 + 150"
    """
    # Remove common leading phrases
    patterns = [
        r"(?:what\s+is|calculate|compute|evaluate|solve|find)\s*:?\s*",
        r"(?:the\s+(?:result|value|answer)\s+of)\s*",
        r"(?:what(?:'s|\s+is)\s+(?:the\s+)?(?:result|value)\s+of)\s*",
    ]
    cleaned = query.strip()
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()

    # Remove trailing punctuation
    cleaned = cleaned.rstrip("?!.")

    return cleaned.strip()
