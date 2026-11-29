"""Bounded symbolic arithmetic for school-level generated values and polynomials.

Never hand an untrusted string to SymPy's evaluating parser. The only supported
syntax is a small AST grammar that constructs SymPy expressions explicitly.
"""
from __future__ import annotations

import ast
import math

import sympy as sp

MAX_TEXT = 256
MAX_NODES = 64
MAX_EXPONENT = 8
MAX_DEGREE = 8
MAX_MAGNITUDE = 10**12


def parse_school_expression(source: str, *, variable: sp.Symbol | None = None) -> sp.Expr:
    if not isinstance(source, str) or not 0 < len(source) <= MAX_TEXT:
        raise ValueError("Invalid school mathematical expression length.")
    try:
        tree = ast.parse(source.strip().replace("^", "**"), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid school mathematical expression.") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ValueError("Expression is too complex.")

    def bounded(expr: sp.Expr) -> sp.Expr:
        if variable is not None and expr.has(variable):
            poly = sp.Poly(expr, variable)
            if poly.degree() > MAX_DEGREE:
                raise ValueError("Polynomial degree exceeds the supported limit.")
            for coefficient in poly.all_coeffs():
                bounded(coefficient)
            return poly.as_expr()
        if expr.free_symbols or expr.is_real is not True or expr.is_finite is not True:
            raise ValueError("Expected a finite real mathematical value.")
        value = float(expr)
        if not math.isfinite(value) or abs(value) > MAX_MAGNITUDE:
            raise ValueError("Mathematical value exceeds the supported limit.")
        if expr.is_Rational and (abs(int(expr.p)) > MAX_MAGNITUDE or int(expr.q) > MAX_MAGNITUDE):
            raise ValueError("Rational representation exceeds the supported limit.")
        return expr

    def visit(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value) or abs(node.value) > 10**6:
                raise ValueError("Numeric literal exceeds the supported limit.")
            return bounded(sp.Rational(str(node.value)))
        if isinstance(node, ast.Name) and variable is not None and node.id == str(variable):
            return variable
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = visit(node.operand)
            return bounded(-val if isinstance(node.op, ast.USub) else val)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords:
            arg = visit(node.args[0])
            if arg.free_symbols or arg.is_nonnegative is not True:
                raise ValueError("Square root requires a nonnegative numeric value.")
            return bounded(sp.sqrt(arg))
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                result = left + right
            elif isinstance(node.op, ast.Sub):
                result = left - right
            elif isinstance(node.op, ast.Mult):
                if variable is not None and sp.Poly(left, variable).degree() + sp.Poly(right, variable).degree() > MAX_DEGREE:
                    raise ValueError("Polynomial product exceeds degree limit.")
                result = left * right
            elif isinstance(node.op, ast.Div):
                if right.free_symbols or right == 0:
                    raise ValueError("Division requires a nonzero numeric denominator.")
                result = left / right
            elif isinstance(node.op, ast.Pow):
                if right.is_Integer is not True or abs(int(right)) > MAX_EXPONENT:
                    raise ValueError("Only small integer exponents are supported.")
                exponent = int(right)
                if exponent < 0 and (left.free_symbols or left == 0):
                    raise ValueError("Negative powers require a nonzero constant.")
                if left.free_symbols and sp.Poly(left, variable).degree() * exponent > MAX_DEGREE:
                    raise ValueError("Polynomial power exceeds degree limit.")
                result = left ** exponent
            else:
                raise ValueError("Unsupported arithmetic operator.")
            return bounded(result)
        raise ValueError("Unsupported expression syntax.")

    return bounded(visit(tree.body))


def numeric_value(source: str) -> float:
    return float(parse_school_expression(source))


def choice_key(raw: str) -> str:
    text = str(raw).strip()
    items = text.split(",")
    if len(items) > 1 and all(i.strip().startswith("x =") for i in items):
        try:
            vals = sorted({str(parse_school_expression(i.strip()[3:].strip())) for i in items})
            return "roots:" + ",".join(vals)
        except ValueError:
            return "text:" + text.casefold()
    value = text[3:].strip() if text.startswith("x =") else text
    percent = value.endswith("%")
    if percent:
        value = value[:-1].strip()
    try:
        expr = parse_school_expression(value)
        if percent:
            expr /= 100
        return "num:" + str(expr)
    except ValueError:
        return "text:" + text.casefold()
