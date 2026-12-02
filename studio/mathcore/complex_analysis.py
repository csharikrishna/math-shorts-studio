"""Complex analysis engine: polar form, roots, conformal maps, Cauchy-Riemann checks,
contour integrals, residues and singularity classification.

Expressions
-----------
``studio.ai.expr.compile_expr`` casts every value to ``float`` and therefore cannot evaluate
complex maps. ``ComplexExpr`` applies the same whitelist approach (``ast.parse`` + node
checks, never ``eval``) to a complex grammar:

* numbers (``2``, ``0.5``, ``3j``), constants ``pi``, ``e``, ``I`` / ``i`` / ``j`` (imaginary unit)
* ``+ - * / **`` and unary ``+ -``
* holomorphic: ``exp sin cos tan sinh cosh tanh``
* multivalued, evaluated on the PRINCIPAL branch: ``log`` (cut along (-inf, 0], Im in (-pi, pi]),
  ``sqrt`` (= exp(log(z)/2)), and non-integer powers ``z**a`` (= exp(a log z))
* non-holomorphic: ``conj re im abs arg``

Identities such as ``log(z w) = log z + log w`` hold only modulo ``2 pi i`` on the principal
branch; nothing in this module presents them as universal.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import sympy as sp

from studio.mathcore._util import EngineError, check_size

MAX_NODES = 128
MAX_GRID_C = 201          # points per axis on complex grids
MAX_LINES = 41            # grid lines in a conformal picture
MAX_CONTOUR = 16_384      # quadrature nodes on a contour
MAX_POLE_ORDER = 12
MAX_ROOT_N = 360

_HOLO = {"exp": (np.exp, sp.exp), "sin": (np.sin, sp.sin), "cos": (np.cos, sp.cos), "tan": (np.tan, sp.tan),
         "sinh": (np.sinh, sp.sinh), "cosh": (np.cosh, sp.cosh), "tanh": (np.tanh, sp.tanh)}
_BRANCH = {"log": (np.log, sp.log), "sqrt": (np.sqrt, sp.sqrt)}
_NONHOLO = {"conj": (np.conj, sp.conjugate), "re": (np.real, sp.re), "im": (np.imag, sp.im),
            "abs": (np.abs, sp.Abs), "arg": (np.angle, sp.arg)}
_FUNCS = {**_HOLO, **_BRANCH, **_NONHOLO}
_CONSTS = {"pi": (math.pi, sp.pi), "e": (math.e, sp.E), "I": (1j, sp.I), "i": (1j, sp.I), "j": (1j, sp.I)}
_OPS = {ast.Add: (np.add, lambda a, b: a + b), ast.Sub: (np.subtract, lambda a, b: a - b),
        ast.Mult: (np.multiply, lambda a, b: a * b), ast.Div: (np.true_divide, lambda a, b: a / b),
        ast.Pow: (np.power, lambda a, b: a ** b)}


class ComplexExpr:
    """A whitelisted complex expression in the variable ``z`` (or ``variables``)."""

    def __init__(self, source: str, variables: tuple[str, ...] = ("z",)) -> None:
        if not isinstance(source, str) or not source.strip() or len(source) > 400:
            raise EngineError("expression must be a non-empty string of at most 400 characters")
        self.source = source.strip().replace("^", "**")
        self.variables = variables
        try:
            self.tree = ast.parse(self.source, mode="eval")
        except SyntaxError as exc:
            raise EngineError(f"cannot parse {source!r}: {exc.msg}") from exc
        if sum(1 for _ in ast.walk(self.tree)) > MAX_NODES:
            raise EngineError(f"expression exceeds {MAX_NODES} syntax nodes")
        self.functions: set[str] = set()
        self.has_fractional_power = False
        self._check(self.tree.body)

    @property
    def holomorphic_form(self) -> bool:
        """True when built only from holomorphic operations (analytic off its poles/branch cuts)."""
        return not (self.functions & set(_NONHOLO))

    @property
    def multivalued(self) -> bool:
        return bool(self.functions & set(_BRANCH)) or self.has_fractional_power

    def _check(self, node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float, complex)):
                raise EngineError(f"only numeric constants are allowed in {self.source!r}")
        elif isinstance(node, ast.Name):
            if node.id not in self.variables and node.id not in _CONSTS:
                raise EngineError(f"unknown name {node.id!r} in {self.source!r}")
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _OPS:
                raise EngineError(f"operator not allowed in {self.source!r}")
            if isinstance(node.op, ast.Pow):
                exp_ = node.right
                if isinstance(exp_, ast.UnaryOp) and isinstance(exp_.op, (ast.USub, ast.UAdd)):
                    exp_ = exp_.operand
                if not (isinstance(exp_, ast.Constant) and isinstance(exp_.value, int)):
                    self.has_fractional_power = True
            self._check(node.left)
            self._check(node.right)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd)):
                raise EngineError(f"unary operator not allowed in {self.source!r}")
            self._check(node.operand)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords or len(node.args) != 1:
                raise EngineError(f"only one-argument calls of whitelisted functions in {self.source!r}")
            if node.func.id not in _FUNCS:
                raise EngineError(f"unknown function {node.func.id!r} (allowed: {sorted(_FUNCS)})")
            self.functions.add(node.func.id)
            self._check(node.args[0])
        else:
            raise EngineError(f"syntax {type(node).__name__} not allowed in {self.source!r}")

    def _num(self, node: ast.AST, env: dict[str, np.ndarray]):
        if isinstance(node, ast.Constant):
            return node.value  # int exponents stay exact (z**2 at z = 0)
        if isinstance(node, ast.Name):
            return env[node.id] if node.id in env else _CONSTS[node.id][0]
        if isinstance(node, ast.BinOp):
            return _OPS[type(node.op)][0](self._num(node.left, env), self._num(node.right, env))
        if isinstance(node, ast.UnaryOp):
            v = self._num(node.operand, env)
            return -v if isinstance(node.op, ast.USub) else v
        return _FUNCS[node.func.id][0](self._num(node.args[0], env))  # type: ignore[attr-defined]

    def __call__(self, z: Any = None, **values: Any) -> np.ndarray:
        if z is not None:
            values = {self.variables[0]: z, **values}
        env = {k: np.asarray(v, dtype=complex) for k, v in values.items()}
        with np.errstate(all="ignore"):
            out = self._num(self.tree.body, env)
        shape = np.broadcast(*env.values()).shape if env else ()
        return np.broadcast_to(np.asarray(out, dtype=complex), shape).copy()

    def _sym(self, node: ast.AST, syms: dict[str, sp.Symbol]) -> sp.Expr:
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, complex):
                return sp.nsimplify(v.real) + sp.I * sp.nsimplify(v.imag)
            return sp.Integer(v) if isinstance(v, int) else sp.nsimplify(v, rational=True)
        if isinstance(node, ast.Name):
            return syms[node.id] if node.id in syms else _CONSTS[node.id][1]
        if isinstance(node, ast.BinOp):
            return _OPS[type(node.op)][1](self._sym(node.left, syms), self._sym(node.right, syms))
        if isinstance(node, ast.UnaryOp):
            v = self._sym(node.operand, syms)
            return -v if isinstance(node.op, ast.USub) else v
        return _FUNCS[node.func.id][1](self._sym(node.args[0], syms))  # type: ignore[attr-defined]

    def to_sympy(self) -> tuple[sp.Expr, sp.Symbol]:
        """SymPy form with a complex symbol for the first variable (short decimals made rational)."""
        z = sp.Symbol(self.variables[0])
        return self._sym(self.tree.body, {self.variables[0]: z}), z


def compile_complex(source: str, variables: tuple[str, ...] = ("z",)) -> ComplexExpr:
    return ComplexExpr(source, variables)


def _as_fn(f: str | ComplexExpr) -> ComplexExpr:
    return f if isinstance(f, ComplexExpr) else compile_complex(f)


def _cnum(z: Any, name: str = "z") -> complex:
    try:
        c = complex(z)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"{name} must be a complex number") from exc
    if not (math.isfinite(c.real) and math.isfinite(c.imag)):
        raise EngineError(f"{name} must be finite")
    return c


def _pos(v: Any, name: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError) as exc:
        raise EngineError(f"{name} must be a number") from exc
    if not math.isfinite(x) or x <= 0:
        raise EngineError(f"{name} must be a positive finite number")
    return x


# ----------------------------------------------------------------------------- algebra of C


def polar_form(z: Any) -> dict:
    """z = r e^{i theta} with the principal argument theta in (-pi, pi]."""
    c = _cnum(z)
    r, th = abs(c), math.atan2(c.imag, c.real)
    if r == 0:
        th = 0.0  # arg(0) is undefined; 0 is a convention, flagged below
    back = r * complex(math.cos(th), math.sin(th))
    return {"z": c, "r": r, "theta": th, "theta_deg": math.degrees(th), "argument_defined": r > 0,
            "reconstruction_error": abs(back - c)}


def euler_formula_check(thetas: Any) -> dict:
    """max |e^{i theta} - (cos theta + i sin theta)| over the given angles, plus the samples."""
    th = np.asarray(thetas, dtype=float).reshape(-1)
    if th.size < 1 or th.size > 10_000 or not np.all(np.isfinite(th)):
        raise EngineError("thetas must hold 1 to 10000 finite angles")
    lhs = np.exp(1j * th)
    rhs = np.cos(th) + 1j * np.sin(th)
    return {"theta": th, "points": lhs, "max_error": float(np.max(np.abs(lhs - rhs))),
            "unit_modulus_error": float(np.max(np.abs(np.abs(lhs) - 1)))}


def multiply_as_rotation(z: Any, w: Any) -> dict:
    """z w: moduli multiply, arguments add (mod 2 pi) -> scale by |w| and rotate by arg w."""
    a, b = _cnum(z, "z"), _cnum(w, "w")
    prod = a * b
    scale, rot = abs(b), math.atan2(b.imag, b.real)
    via_polar = abs(a) * scale * complex(math.cos(math.atan2(a.imag, a.real) + rot),
                                         math.sin(math.atan2(a.imag, a.real) + rot))
    return {"product": prod, "scale": scale, "rotation": rot, "rotation_deg": math.degrees(rot),
            "modulus": abs(prod), "argument_sum": math.atan2(a.imag, a.real) + rot,
            "principal_argument": math.atan2(prod.imag, prod.real), "polar_error": abs(via_polar - prod)}


def roots_of_unity(n: int) -> dict:
    check_size(n, MAX_ROOT_N, "n")
    k = np.arange(n)
    roots = np.exp(2j * math.pi * k / n)
    return {"n": n, "roots": roots, "angles": 2 * math.pi * k / n,
            "sum": complex(np.sum(roots)), "max_power_error": float(np.max(np.abs(roots ** n - 1)))}


def nth_roots(w: Any, n: int) -> dict:
    """All n solutions of z^n = w: |w|^{1/n} e^{i (Arg w + 2 pi k)/n}, k = 0..n-1 (a regular n-gon)."""
    c = _cnum(w, "w")
    check_size(n, MAX_ROOT_N, "n")
    if c == 0:
        return {"roots": np.zeros(n, complex), "modulus": 0.0, "angles": np.zeros(n), "max_residual": 0.0}
    r = abs(c) ** (1.0 / n)
    ang = (math.atan2(c.imag, c.real) + 2 * math.pi * np.arange(n)) / n
    roots = r * np.exp(1j * ang)
    return {"roots": roots, "modulus": r, "angles": ang,
            "max_residual": float(np.max(np.abs(roots ** n - c))) / max(1.0, abs(c))}


def de_moivre_power(z: Any, n: int) -> dict:
    """z^n = r^n (cos n theta + i sin n theta) for integer n, with the spiral z^0..z^n."""
    c = _cnum(z)
    if type(n) is not int or abs(n) > 64:
        raise EngineError("n must be an integer with |n| <= 64")
    if c == 0 and n < 0:
        raise EngineError("0 has no negative powers")
    r, th = abs(c), math.atan2(c.imag, c.real)
    dm = (r ** n) * complex(math.cos(n * th), math.sin(n * th))
    step = 1 if n >= 0 else -1
    path = [c ** k for k in range(0, n + step, step)]
    direct = c ** n
    return {"power": dm, "direct": direct, "error": abs(dm - direct) / max(1.0, abs(direct)),
            "modulus": r ** n, "angle": n * th, "path": np.array(path, dtype=complex)}


def exp_taylor_partial_sums(z: Any, n_terms: int = 12) -> dict:
    """Partial sums S_k = sum_{m<k} z^m / m! of the exponential series for k = 0..n_terms.

    The terms form a polygon in the plane; for z = i theta every term turns 90 degrees from the
    previous one and the polygon spirals in to e^{i theta} = cos theta + i sin theta.
    """
    c = _cnum(z)
    check_size(n_terms, 60, "n_terms")
    terms = [1 + 0j]
    for m in range(1, n_terms):
        terms.append(terms[-1] * c / m)
    sums = np.concatenate([[0j], np.cumsum(np.array(terms, dtype=complex))])
    limit = complex(np.exp(c))
    return {"terms": np.array(terms, dtype=complex), "partial_sums": sums, "limit": limit,
            "errors": np.abs(sums - limit)}


# ----------------------------------------------------------------------------- maps and grids


def evaluate_on_grid(f: str | ComplexExpr, re_range: Sequence[float] = (-2, 2), im_range: Sequence[float] = (-2, 2),
                     *, n_re: int = 101, n_im: int = 101) -> dict:
    """w = f(z) on a rectangular grid; non-finite values (poles) are masked, not hidden."""
    fn = _as_fn(f)
    check_size(n_re, MAX_GRID_C, "n_re")
    check_size(n_im, MAX_GRID_C, "n_im")
    x = np.linspace(float(re_range[0]), float(re_range[1]), n_re)
    y = np.linspace(float(im_range[0]), float(im_range[1]), n_im)
    Z = x[None, :] + 1j * y[:, None]
    W = fn(Z)
    finite = np.isfinite(W)
    return {"z": Z, "w": W, "finite": finite, "modulus": np.where(finite, np.abs(W), np.nan),
            "argument": np.where(finite, np.angle(W), np.nan), "finite_fraction": float(np.mean(finite))}


def _derivative(fn: ComplexExpr, z0: complex, h: float) -> dict:
    fx = (fn(z0 + h) - fn(z0 - h)) / (2 * h)          # d/dx (u + i v)
    fy = (fn(z0 + 1j * h) - fn(z0 - 1j * h)) / (2 * h)  # d/dy (u + i v)
    return {"f_x": complex(fx), "f_y": complex(fy)}


def cauchy_riemann(f: str | ComplexExpr, z0: Any, *, h: float = 1e-5, tol: float = 1e-6) -> dict:
    """u_x = v_y and u_y = -v_x by central differences; f'(z0) ~ f_x when they hold."""
    fn = _as_fn(f)
    c = _cnum(z0, "z0")
    step = _pos(h, "h")
    d = _derivative(fn, c, step)
    if not (np.isfinite(d["f_x"]) and np.isfinite(d["f_y"])):
        raise EngineError(f"f is not finite near z0 = {c}")
    ux, vx = d["f_x"].real, d["f_x"].imag
    uy, vy = d["f_y"].real, d["f_y"].imag
    r1, r2 = ux - vy, uy + vx
    scale = max(1.0, abs(d["f_x"]), abs(d["f_y"]))
    ok = abs(r1) <= tol * scale and abs(r2) <= tol * scale
    return {"z0": c, "u_x": ux, "u_y": uy, "v_x": vx, "v_y": vy, "residual_1": r1, "residual_2": r2,
            "satisfied": ok, "derivative": d["f_x"] if ok else None,
            "directional_derivatives": {"along_real": d["f_x"], "along_imag": d["f_y"] / 1j}}


def directional_difference_quotients(f: str | ComplexExpr, z0: Any, angles: Any, *, h: float = 1e-5) -> dict:
    """q(phi) = [f(z0 + h e^{i phi}) - f(z0 - h e^{i phi})] / (2 h e^{i phi}).

    The derivative estimate obtained by approaching z0 along direction phi. A complex-differentiable
    f gives the same value for every phi; e.g. conj(z) gives e^{-2 i phi}, a full circle.
    """
    fn = _as_fn(f)
    c = _cnum(z0, "z0")
    step = _pos(h, "h")
    a = np.asarray(angles, dtype=float).reshape(-1)
    if a.size < 1 or a.size > 720 or not np.all(np.isfinite(a)):
        raise EngineError("angles must hold 1 to 720 finite values")
    u = np.exp(1j * a)
    q = (fn(c + step * u) - fn(c - step * u)) / (2 * step * u)
    if not np.all(np.isfinite(q)):
        raise EngineError(f"f is not finite near z0 = {c}")
    return {"angles": a, "quotients": q, "spread": float(np.max(np.abs(q - q[0])))}


def analyticity_verdict(f: str | ComplexExpr, points: Sequence[Any], *, h: float = 1e-5, tol: float = 1e-6) -> dict:
    """CR checks at each point. Pointwise CR is necessary; analyticity needs CR on a neighbourhood."""
    if not points or len(points) > 200:
        raise EngineError("points must list 1 to 200 complex numbers")
    rows = [cauchy_riemann(f, p, h=h, tol=tol) for p in points]
    return {"rows": rows, "cr_everywhere_sampled": all(r["satisfied"] for r in rows),
            "note": "CR at isolated points does not imply analyticity (e.g. |z|^2 satisfies CR only at 0)"}


def conformal_grid_image(f: str | ComplexExpr, re_range: Sequence[float] = (0.2, 2.0),
                         im_range: Sequence[float] = (-1.0, 1.0), *, n_lines: int = 9, n_points: int = 101,
                         h: float = 1e-6, critical_tol: float = 1e-6) -> dict:
    """Images of horizontal and vertical grid lines under w = f(z) and the angle between the
    image curves at every grid crossing (90 deg wherever f is analytic with f'(z) != 0)."""
    fn = _as_fn(f)
    check_size(n_lines, MAX_LINES, "n_lines")
    check_size(n_points, MAX_GRID_C * 2, "n_points")
    x0, x1 = float(re_range[0]), float(re_range[1])
    y0, y1 = float(im_range[0]), float(im_range[1])
    if not (x1 > x0 and y1 > y0):
        raise EngineError("ranges must be increasing")
    xs, ys = np.linspace(x0, x1, n_lines), np.linspace(y0, y1, n_lines)
    tpar_x, tpar_y = np.linspace(x0, x1, n_points), np.linspace(y0, y1, n_points)
    horizontal = [{"im": float(y), "z": tpar_x + 1j * y, "w": fn(tpar_x + 1j * y)} for y in ys]
    vertical = [{"re": float(x), "z": x + 1j * tpar_y, "w": fn(x + 1j * tpar_y)} for x in xs]
    crossings = []
    for x in xs:
        for y in ys:
            z = complex(x, y)
            d = _derivative(fn, z, h)
            tx, ty = d["f_x"], d["f_y"]  # images of the tangents dx and i dy
            if not (np.isfinite(tx) and np.isfinite(ty)):
                crossings.append({"z": z, "status": "singular"})
                continue
            if abs(tx) < critical_tol or abs(ty) < critical_tol:
                crossings.append({"z": z, "status": "critical", "angle_deg": None})
                continue
            ang = math.degrees(abs(math.atan2((ty / tx).imag, (ty / tx).real)))
            crossings.append({"z": z, "status": "regular", "angle_deg": ang, "stretch": abs(tx),
                              "angle_error_deg": abs(ang - 90.0)})
    reg = [c["angle_error_deg"] for c in crossings if c["status"] == "regular"]
    return {"horizontal": horizontal, "vertical": vertical, "crossings": crossings,
            "max_angle_error_deg": max(reg) if reg else None, "holomorphic_form": fn.holomorphic_form}


# ----------------------------------------------------------------------------- contour integrals


def contour_integral_circle(f: str | ComplexExpr, center: Any = 0, radius: float = 1.0, *, n: int = 1024) -> dict:
    """int_{|z-c|=r} f dz with the trapezoid rule in theta (spectrally accurate for analytic
    integrands on the circle). Also reports the n/2 estimate as a convergence check."""
    fn = _as_fn(f)
    c, r = _cnum(center, "center"), _pos(radius, "radius")
    check_size(n, MAX_CONTOUR, "n")
    if n < 8 or n % 2:
        raise EngineError("n must be an even integer >= 8")
    th = 2 * math.pi * np.arange(n) / n
    z = c + r * np.exp(1j * th)
    vals = fn(z)
    if not np.all(np.isfinite(vals)):
        raise EngineError("f is singular on the contour; move the circle off the singularity")
    dz = 1j * r * np.exp(1j * th)
    integral = complex(np.mean(vals * dz) * 2 * math.pi)
    half = complex(np.mean((vals * dz)[::2]) * 2 * math.pi)
    return {"integral": integral, "half_resolution": half, "convergence_gap": abs(integral - half),
            "n": n, "method": "periodic trapezoid in theta"}


def contour_integral_polygon(f: str | ComplexExpr, vertices: Sequence[Any], *, n_per_edge: int = 64) -> dict:
    """int over the closed polygon v0 -> v1 -> ... -> v0 with Gauss-Legendre on each edge."""
    fn = _as_fn(f)
    if not 3 <= len(vertices) <= 64:
        raise EngineError("polygon needs 3 to 64 vertices")
    check_size(n_per_edge, 512, "n_per_edge")
    v = [_cnum(p, "vertex") for p in vertices]
    nodes, weights = np.polynomial.legendre.leggauss(n_per_edge)
    total = 0j
    for a, b in zip(v, v[1:] + v[:1]):
        z = (a + b) / 2 + (b - a) / 2 * nodes
        vals = fn(z)
        if not np.all(np.isfinite(vals)):
            raise EngineError("f is singular on the polygon")
        total += complex(np.sum(weights * vals) * (b - a) / 2)
    return {"integral": total, "method": f"Gauss-Legendre, {n_per_edge} nodes per edge"}


def winding_number(curve: Sequence[Any], z0: Any) -> dict:
    """(1/2 pi) * total change of arg(z - z0) around the closed polyline ``curve``."""
    pts = np.asarray([_cnum(p, "curve point") for p in curve], dtype=complex)
    if not 3 <= pts.size <= MAX_CONTOUR:
        raise EngineError(f"curve needs 3 to {MAX_CONTOUR} points")
    c = _cnum(z0, "z0")
    rel = pts - c
    if np.min(np.abs(rel)) < 1e-12:
        raise EngineError("z0 lies on the curve")
    closed = np.concatenate([rel, rel[:1]])
    dtheta = np.angle(closed[1:] / closed[:-1])
    total = float(np.sum(dtheta)) / (2 * math.pi)
    return {"winding_number": int(round(total)), "raw": total}


def circle_points(center: Any = 0, radius: float = 1.0, n: int = 256) -> np.ndarray:
    c, r = _cnum(center, "center"), _pos(radius, "radius")
    check_size(n, MAX_CONTOUR, "n")
    return c + r * np.exp(2j * math.pi * np.arange(n) / n)


# ----------------------------------------------------------------------------- residues & singularities


def residue_numeric(f: str | ComplexExpr, z0: Any, *, radius: float = 1e-2, n: int = 2048) -> dict:
    """Res(f, z0) = (1/2 pi i) int_{|z-z0|=rho} f dz on a small circle containing no other singularity."""
    r = contour_integral_circle(f, z0, radius, n=n)
    return {"residue": r["integral"] / (2j * math.pi), "radius": radius,
            "convergence_gap": r["convergence_gap"] / (2 * math.pi)}


def _sym_point(z0: Any) -> sp.Expr:
    c = _cnum(z0, "z0")
    return sp.nsimplify(c.real, rational=True) + sp.I * sp.nsimplify(c.imag, rational=True)


def classify_singularity(f: str | ComplexExpr, z0: Any) -> dict:
    """Classify an isolated singularity of a holomorphic-form expression at z0.

    Method: leading term of the Laurent expansion in w = z - z0 (SymPy ``leadterm``).
    exponent >= 0 -> removable (or regular), exponent = -m -> pole of order m; an expansion
    that does not exist (``exp(1/z)``) or has oscillating bounded leading behaviour
    (``sin(1/z)``) -> essential.

    Supported family: single-valued expressions built from rational operations, integer
    powers and exp/sin/cos/tan/sinh/cosh/tanh. Multivalued forms (log, sqrt, non-integer
    powers) are refused: their singular points are branch points and their principal-branch
    cuts are curves of discontinuity, not isolated singularities. ``z0`` is taken exactly as
    the rational number nearest its decimal value, so transcendental singular points such as
    2 pi i are not exactly representable.
    """
    fn = _as_fn(f)
    if not fn.holomorphic_form:
        raise EngineError("classification needs a holomorphic-form expression (no conj/re/im/abs/arg)")
    if fn.multivalued:
        raise EngineError("log, sqrt and non-integer powers have branch points/cuts, not isolated singularities")
    expr, z = fn.to_sympy()
    p = _sym_point(z0)
    w = sp.Symbol("w")
    g = expr.subs(z, w + p)
    value_at = expr.subs(z, p)
    defined = value_at.is_finite is True and not value_at.has(sp.nan, sp.zoo)
    try:
        coeff, exponent = g.leadterm(w)
    except (sp.PoleError, NotImplementedError, ValueError):
        return {"z0": complex(z0), "kind": "essential", "order": None, "method": "Laurent expansion does not exist"}
    if coeff.has(sp.AccumBounds):
        return {"z0": complex(z0), "kind": "essential", "order": None,
                "method": "leading behaviour oscillates without limit (Casorati-Weierstrass)"}
    if coeff.has(w) or not coeff.is_finite or not exponent.is_integer:
        raise EngineError("leading Laurent behaviour is not of the form c (z - z0)^k; unsupported expression")
    e = int(exponent)
    if e >= 0:
        kind = "regular" if defined else "removable"
        return {"z0": complex(z0), "kind": kind, "order": 0, "zero_order": e,
                "limit": complex(sp.N(coeff)) if e == 0 else 0j, "method": "Laurent leading term"}
    if -e > MAX_POLE_ORDER:
        raise EngineError(f"pole order exceeds {MAX_POLE_ORDER}")
    return {"z0": complex(z0), "kind": "pole", "order": -e, "leading_coefficient": complex(sp.N(coeff)),
            "method": "Laurent leading term"}


def residue_symbolic(f: str | ComplexExpr, z0: Any) -> dict:
    """Residue at a pole of order m by the limit formula
    Res = 1/(m-1)! lim_{z->z0} d^{m-1}/dz^{m-1} [(z - z0)^m f(z)].
    Removable/regular points give 0; essential singularities are refused (use residue_numeric)."""
    info = classify_singularity(f, z0)
    if info["kind"] in ("regular", "removable"):
        return {"residue": 0j, "exact": "0", "classification": info}
    if info["kind"] == "essential":
        raise EngineError("symbolic residue at an essential singularity is not supported; use residue_numeric")
    expr, z = _as_fn(f).to_sympy()
    p = _sym_point(z0)
    m = info["order"]
    g = sp.diff(sp.cancel((z - p) ** m * expr) if expr.is_rational_function(z) else (z - p) ** m * expr, z, m - 1)
    val = sp.limit(g, z, p) / sp.factorial(m - 1)
    val = sp.nsimplify(sp.simplify(val))
    return {"residue": complex(sp.N(val)), "exact": str(val), "classification": info}


def residue_theorem(f: str | ComplexExpr, singularities: Sequence[Any], *, center: Any = 0,
                    radius: float = 1.0, n: int = 4096, residue_radius: float | None = None) -> dict:
    """Compare int_{|z-c|=r} f dz with 2 pi i * sum (winding * Res) over the listed singularities.

    Each residue uses its own small circle. By default its radius is half the distance to the
    nearest other listed singularity or to the contour (as large as safely possible, which keeps
    the trapezoid rule accurate near essential singularities such as exp(1/z)). The listed
    singularities must be ALL singularities near the contour; unlisted ones are not detected.
    """
    fn = _as_fn(f)
    if not singularities or len(singularities) > 32:
        raise EngineError("list 1 to 32 singularities")
    contour = contour_integral_circle(fn, center, radius, n=n)
    loop = circle_points(center, radius, 2048)
    pts = [_cnum(s, "singularity") for s in singularities]
    rows, total = [], 0j
    for i, c in enumerate(pts):
        to_contour = abs(abs(c - _cnum(center)) - radius)
        if to_contour < 1e-9:
            raise EngineError("a singularity lies on the contour")
        wn = winding_number(loop, c)["winding_number"]
        others = [abs(c - q) for j, q in enumerate(pts) if j != i]
        rho = residue_radius if residue_radius is not None else 0.5 * min([to_contour] + others)
        res = residue_numeric(fn, c, radius=rho, n=4096)["residue"] if wn else 0j
        total += wn * res
        rows.append({"z": c, "winding_number": wn, "residue": res})
    predicted = 2j * math.pi * total
    return {"contour_integral": contour["integral"], "predicted": predicted, "rows": rows,
            "difference": abs(contour["integral"] - predicted)}


@dataclass
class LaurentSample:
    """Numeric Laurent coefficients a_k for k in [-K, K] on an annulus |z - z0| = rho."""
    k: np.ndarray
    coefficients: np.ndarray


def laurent_coefficients(f: str | ComplexExpr, z0: Any = 0, *, radius: float = 0.5, k_max: int = 8,
                         n: int = 1024) -> LaurentSample:
    """a_k = (1/2 pi i) int f(z) (z - z0)^{-k-1} dz, computed as an FFT-free trapezoid mean."""
    fn = _as_fn(f)
    c, r = _cnum(z0, "z0"), _pos(radius, "radius")
    check_size(k_max, 64, "k_max")
    check_size(n, MAX_CONTOUR, "n")
    th = 2 * math.pi * np.arange(n) / n
    vals = fn(c + r * np.exp(1j * th))
    if not np.all(np.isfinite(vals)):
        raise EngineError("f is singular on the sampling circle")
    ks = np.arange(-k_max, k_max + 1)
    coeffs = np.array([np.mean(vals * np.exp(-1j * k * th)) / r ** k for k in ks])
    return LaurentSample(ks, coeffs)
