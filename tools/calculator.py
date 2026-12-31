"""Safe, deterministic AST-based calculator tool for NousGPT v2.3."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

_MAX_EXP = 1000
_MAX_INT_DIGITS = 1000

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}


def _err(code: str, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "tool": "calculator",
        "action": "calculate",
        "data": None,
        "error": {"code": code, "message": message},
    }


def _check_number(val: Any) -> int | float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError("Expression must evaluate to a real number")
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        raise OverflowError("Result is not finite")
    if isinstance(val, int) and abs(val) >= 10**_MAX_INT_DIGITS:
        raise OverflowError("Integer result exceeds safe size limit")
    return val


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        return _check_number(node.value)
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _check_number(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXP:
            raise OverflowError(f"Exponent magnitude exceeds limit ({_MAX_EXP})")
        return _check_number(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        if node.keywords:
            raise ValueError("Keyword arguments are not supported")
        args = [_eval_node(a) for a in node.args]
        if node.func.id == "pow" and len(args) >= 2 and abs(args[1]) > _MAX_EXP:
            raise OverflowError(f"Exponent magnitude exceeds limit ({_MAX_EXP})")
        return _check_number(_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported syntax: {type(node).__name__}")


def calculate(expression: str) -> dict[str, Any]:
    if not isinstance(expression, str) or not expression.strip():
        return _err("INVALID_ARGS", "'expression' must be a non-empty string")
    expr = expression.strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return _err("INVALID_EXPRESSION", f"Syntax error: {exc.msg}")
    try:
        result = _eval_node(tree)
    except ZeroDivisionError:
        return _err("DIVISION_BY_ZERO", "Division by zero")
    except (OverflowError, ValueError) as exc:
        code = "MATH_ERROR" if isinstance(exc, OverflowError) or "math domain" in str(exc) else "INVALID_EXPRESSION"
        return _err(code, str(exc))
    except TypeError as exc:
        return _err("INVALID_EXPRESSION", str(exc))
    if isinstance(result, float):
        result = round(result, 2)
    return {
        "ok": True,
        "tool": "calculator",
        "action": "calculate",
        "data": {"expression": expr, "result": result},
        "error": None,
    }
