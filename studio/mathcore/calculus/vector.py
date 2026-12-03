"""Divergence, curl, line/surface integrals, potentials, and integral theorems."""

from __future__ import annotations

import math
from typing import Any, Callable
import numpy as np
import sympy as sp
from studio.mathcore._util import EngineError, check_size
from studio.mathcore.calculus.core import (
    MAX_ORDER,
    _XYZ,
    _names,
    _parse,
    _compile,
    _symbols,
    _num,
    _value,
    _scalar,
    _interval,
    _point,
    _finite,
    _field,
    _gl,
    _bound_fn,
    _type1_nodes,
)
from studio.mathcore.calculus.integration import _pair


# ============================================================================ vector calculus


def divergence(field: Any, point: Any = None, variables: Any = None) -> dict:
    """∇·F symbolically, and at a point when given."""
    exprs, names = _field(field, variables)
    div = sum((sp.diff(e, s) for e, s in zip(exprs, _symbols(names))), sp.Integer(0))
    out: dict = {"expression": str(div), "latex": sp.latex(div)}
    if point is not None:
        out["value"] = _value(div, names, _point(point, len(names)), "divergence")
    return out


def _curl_exprs(exprs: list[sp.Expr], names: tuple[str, ...]) -> list[sp.Expr]:
    s = _symbols(names)
    if len(exprs) == 2:
        P, Q = exprs
        return [sp.diff(Q, s[0]) - sp.diff(P, s[1])]
    P, Q, R = exprs
    x, y, z = s
    return [sp.diff(R, y) - sp.diff(Q, z), sp.diff(P, z) - sp.diff(R, x), sp.diff(Q, x) - sp.diff(P, y)]


def curl(field: Any, point: Any = None, variables: Any = None) -> dict:
    """Curl: scalar ∂Q/∂x − ∂P/∂y for 2D fields, vector ∇×F for 3D fields."""
    exprs, names = _field(field, variables)
    c = _curl_exprs(exprs, names)
    out: dict = {"dimension": len(names),
                 "expression": str(c[0]) if len(c) == 1 else [str(e) for e in c],
                 "latex": sp.latex(c[0]) if len(c) == 1 else [sp.latex(e) for e in c]}
    if point is not None:
        p = _point(point, len(names))
        vals = [_value(e, names, p, "curl") for e in c]
        out["value"] = vals[0] if len(vals) == 1 else np.array(vals)
    return out


def _vec_eval(exprs: list[sp.Expr], names: tuple[str, ...], *coords) -> np.ndarray:
    return np.stack([_num(e, names, *coords) for e in exprs])


def _curve(curve: Any, parameter: str, dim: int | None = None):
    (pname,) = _names(parameter, (1,), "parameter")
    comps = list(curve)
    if len(comps) not in (2, 3) or (dim is not None and len(comps) != dim):
        raise EngineError(f"curve must have {dim or '2 or 3'} components")
    t = sp.Symbol(pname, real=True)
    ex = [_parse(c, (pname,)) for c in comps]
    dx = [sp.diff(e, t) for e in ex]
    return (lambda tt: _vec_eval(ex, (pname,), tt)), (lambda tt: _vec_eval(dx, (pname,), tt))


def _path_quad(integrand: Callable[[np.ndarray], np.ndarray], t0: float, t1: float, order: int, panels: int):
    t, w = _gl(t0, t1, order, panels)
    vals = _finite(integrand(t), "path integrand")
    return float(w @ vals), t, vals


def line_integral(f: Any, curve: Any, t_range: Any, *, order: int = 32, panels: int = 4,
                  parameter: str = "t", variables: Any = None) -> dict:
    """∫_C f ds = ∫ f(r(t)) |r'(t)| dt (scalar line integral; also returns arc length)."""
    comps = list(curve)
    names = _names(variables if variables is not None else _XYZ[: len(comps)], (len(comps),))
    r, dr = _curve(comps, parameter)
    t0, t1 = _interval(t_range, "t_range")
    fn = _compile(f, names)
    value, t, vals = _path_quad(lambda tt: fn(*r(tt)) * np.linalg.norm(dr(tt), axis=0), t0, t1, order, panels)
    length, *_ = _path_quad(lambda tt: np.linalg.norm(dr(tt), axis=0), t0, t1, order, panels)
    ts = np.linspace(t0, t1, 65)
    return {"value": value, "arc_length": length, "path": _finite(r(ts).T, "curve"), "nodes": t, "integrand": vals}


def work_integral(field: Any, curve: Any, t_range: Any, *, order: int = 32, panels: int = 4,
                  parameter: str = "t", variables: Any = None) -> dict:
    """∫_C F·dr = ∫ F(r(t))·r'(t) dt, with the running (cumulative) work at sample nodes."""
    exprs, names = _field(field, variables)
    r, dr = _curve(curve, parameter, len(names))
    t0, t1 = _interval(t_range, "t_range")
    value, t, vals = _path_quad(lambda tt: np.sum(_vec_eval(exprs, names, *r(tt)) * dr(tt), axis=0),
                                t0, t1, order, panels)
    ts = np.linspace(t0, t1, 65)
    return {"value": value, "path": _finite(r(ts).T, "curve"),
            "field_on_path": _finite(_vec_eval(exprs, names, *r(ts)).T, "field on the curve"),
            "nodes": t, "integrand": vals}


def flux_across_curve(field: Any, curve: Any, t_range: Any, *, order: int = 32, panels: int = 4,
                      parameter: str = "t", variables: Any = None) -> dict:
    """Outward flux ∮ F·n ds = ∫ (P y'(t) − Q x'(t)) dt of a 2D field across a counterclockwise curve."""
    exprs, names = _field(field, variables, (2,))
    r, dr = _curve(curve, parameter, 2)
    t0, t1 = _interval(t_range, "t_range")

    def integrand(tt):
        F, d = _vec_eval(exprs, names, *r(tt)), dr(tt)
        return F[0] * d[1] - F[1] * d[0]

    value, t, vals = _path_quad(integrand, t0, t1, order, panels)
    return {"value": value, "path": _finite(r(np.linspace(t0, t1, 65)).T, "curve"), "nodes": t, "integrand": vals}


def _surface(surface: Any, parameters: Any):
    pn = _names(parameters, (2,), "parameters")
    comps = list(surface)
    if len(comps) != 3:
        raise EngineError("parametric surface needs 3 components r(u, v)")
    ex = [_parse(c, pn) for c in comps]
    u, v = _symbols(pn)
    eu = [sp.diff(e, u) for e in ex]
    evv = [sp.diff(e, v) for e in ex]
    return (lambda U, V: _vec_eval(ex, pn, U, V)), (lambda U, V: _vec_eval(eu, pn, U, V)), \
        (lambda U, V: _vec_eval(evv, pn, U, V))


def _surface_nodes(u_range, v_range, order):
    (u0, u1), (v0, v1) = _interval(u_range, "u_range"), _interval(v_range, "v_range")
    un, uw = _gl(u0, u1, order)
    vn, vw = _gl(v0, v1, order)
    U, V = np.meshgrid(un, vn, indexing="ij")
    return U, V, uw[:, None] * vw[None, :]


def surface_integral(f: Any, surface: Any, u_range: Any, v_range: Any, *, order: int = 24,
                     parameters: Any = ("u", "v"), variables: Any = ("x", "y", "z")) -> dict:
    """∬_S f dS = ∬ f(r(u,v)) |r_u × r_v| du dv (also returns the surface area)."""
    names = _names(variables, (3,))
    r, ru, rv = _surface(surface, parameters)
    U, V, W = _surface_nodes(u_range, v_range, order)
    dS = np.linalg.norm(np.cross(ru(U, V), rv(U, V), axis=0), axis=0)
    vals = _finite(_compile(f, names)(*r(U, V)) * dS, "surface integrand")
    return {"value": float(np.sum(W * vals)), "area": float(np.sum(W * _finite(dS, "area element")))}


def surface_flux(field: Any, surface: Any, u_range: Any, v_range: Any, *, order: int = 24,
                 parameters: Any = ("u", "v"), variables: Any = None) -> dict:
    """∬_S F·dS = ∬ F(r(u,v))·(r_u × r_v) du dv (orientation from r_u × r_v)."""
    exprs, names = _field(field, variables, (3,))
    r, ru, rv = _surface(surface, parameters)
    U, V, W = _surface_nodes(u_range, v_range, order)
    N = np.cross(ru(U, V), rv(U, V), axis=0)
    vals = _finite(np.sum(_vec_eval(exprs, names, *r(U, V)) * N, axis=0), "flux integrand")
    return {"value": float(np.sum(W * vals)), "nodes": int(W.size)}


def potential_function(field: Any, variables: Any = None) -> dict:
    """Potential φ with ∇φ = F by successive symbolic integration, verified by differentiation.

    Returns ``conservative: False`` (no potential) when the curl is not identically zero.
    The curl test is only sufficient on simply connected domains free of singularities.
    """
    exprs, names = _field(field, variables)
    syms = _symbols(names)
    curl_e = [sp.simplify(c) for c in _curl_exprs(exprs, names)]
    if any(c != 0 for c in curl_e):
        return {"conservative": False, "curl": [str(c) for c in curl_e], "potential": None}
    phi = sp.integrate(exprs[0], syms[0], conds="none")
    for i in range(1, len(syms)):
        resid = sp.simplify(exprs[i] - sp.diff(phi, syms[i]))
        if resid.free_symbols & set(syms[:i]):
            raise EngineError("could not separate the potential (curl test inconclusive)")
        phi = phi + sp.integrate(resid, syms[i], conds="none")
    if phi.has(sp.Integral):
        raise EngineError("no closed-form antiderivative for the potential")
    phi = sp.simplify(phi)
    residuals = [sp.simplify(sp.diff(phi, s) - e) for s, e in zip(syms, exprs)]
    if any(r != 0 for r in residuals):
        raise EngineError("potential failed verification ∇φ = F")
    return {"conservative": True, "curl": [str(c) for c in curl_e], "potential": str(phi),
            "latex": sp.latex(phi), "variables": list(names)}


def conservative_test(field: Any, box: Any, *, samples: int = 9, variables: Any = None) -> dict:
    """Curl == 0 test: symbolic simplification plus numeric sampling on a (simply connected) box."""
    exprs, names = _field(field, variables)
    boxes = list(box)
    if len(boxes) != len(names):
        raise EngineError("box needs one range per variable")
    check_size(samples, 41, "samples per axis")
    axes = [np.linspace(*_interval(b, f"{n}-range"), samples) for b, n in zip(boxes, names)]
    grids = np.meshgrid(*axes, indexing="ij")
    c = _curl_exprs(exprs, names)
    F = _finite(_vec_eval(exprs, names, *grids), "field on the box (singularity inside?)")
    C = _finite(_vec_eval(c, names, *grids), "curl on the box")
    scale = 1.0 + float(np.max(np.abs(F)))
    max_curl = float(np.max(np.abs(C)))
    symbolic_zero = all(sp.simplify(e) == 0 for e in c)
    return {"symbolic_curl": [str(sp.simplify(e)) for e in c], "symbolic_zero": bool(symbolic_zero),
            "max_abs_curl": max_curl, "conservative": bool(symbolic_zero or max_curl <= 1e-10 * scale),
            "simply_connected_domain": True}


# ============================================================================ integral theorems


def _boundary_sums(exprs, names, pieces, order, panels):
    """Circulation ∮F·dr and outward flux ∮F·n ds over oriented 2D pieces (r, r', t0, t1, sign, label)."""
    circ, flux, details = 0.0, 0.0, []
    for r, dr, t0, t1, sign, label in pieces:
        t, w = _gl(t0, t1, order, panels)
        F, d = _vec_eval(exprs, names, *r(t)), dr(t)
        c = sign * float(w @ _finite(F[0] * d[0] + F[1] * d[1], "boundary integrand"))
        fl = sign * float(w @ _finite(F[0] * d[1] - F[1] * d[0], "boundary integrand"))
        circ += c
        flux += fl
        details.append({"edge": label, "circulation": c, "flux": fl})
    return circ, flux, details


def greens_theorem(field: Any, region: dict, *, order: int = 32, panels: int = 4, variables: Any = None) -> dict:
    """Green's theorem, both sides: ∮ P dx + Q dy vs ∬ (Q_x − P_y) dA, and ∮ F·n ds vs ∬ ∇·F dA.

    ``region``: {"kind": "type1", "x_range": (a, b), "y_bounds": (g1, g2)} with g1 <= g2
    (numbers or expressions in x), or {"kind": "disk", "center": (cx, cy), "radius": R}.
    """
    exprs, names = _field(field, variables, (2,))
    curl_e = _curl_exprs(exprs, names)[0]
    div_e = sp.diff(exprs[0], _symbols(names)[0]) + sp.diff(exprs[1], _symbols(names)[1])
    check_size(order, MAX_ORDER, "quadrature order")
    kind = region.get("kind") if isinstance(region, dict) else None
    if kind == "type1":
        a, b = _interval(region.get("x_range"), "x_range")
        lower, upper = _pair(region.get("y_bounds"), "y_bounds")
        g1, e1 = _bound_fn(lower, (names[0],))
        g2, e2 = _bound_fn(upper, (names[0],))
        xs = np.linspace(a, b, 201)
        if np.any(_finite(g2(xs), "upper bound") - _finite(g1(xs), "lower bound") < -1e-12):
            raise EngineError("region needs g1(x) <= g2(x) on [a, b]")
        x_sym = sp.Symbol(names[0], real=True)
        d1, d2 = sp.diff(e1, x_sym), sp.diff(e2, x_sym)

        def edge_graph(g, d):
            return (lambda t: np.stack([t, g(t)]),
                    lambda t: np.stack([np.ones_like(t), _num(d, (names[0],), t)]))

        ga, gb = float(g1(np.array(b))), float(g2(np.array(b)))
        la, lb = float(g1(np.array(a))), float(g2(np.array(a)))
        def vert(xc):
            return (lambda t: np.stack([np.full_like(t, xc), t]),
                    lambda t: np.stack([np.zeros_like(t), np.ones_like(t)]))

        pieces = [(*edge_graph(g1, d1), a, b, 1.0, "bottom y = g1(x)")]
        if gb - ga > 1e-14:
            pieces.append((*vert(b), ga, gb, 1.0, "right x = b"))
        pieces.append((*edge_graph(g2, d2), a, b, -1.0, "top y = g2(x)"))
        if lb - la > 1e-14:
            pieces.append((*vert(a), la, lb, -1.0, "left x = a"))
        X, Y, W = _type1_nodes(a, b, lower, upper, names[0], order)
    elif kind == "disk":
        c = _point(region.get("center"), 2, "center")
        R = _scalar(region.get("radius"), "radius")
        if R <= 0:
            raise EngineError("radius must be positive")
        pieces = [(lambda t: np.stack([c[0] + R * np.cos(t), c[1] + R * np.sin(t)]),
                   lambda t: np.stack([-R * np.sin(t), R * np.cos(t)]), 0.0, 2.0 * math.pi, 1.0, "circle")]
        rn, rw = _gl(0.0, R, order)
        tn, tw = _gl(0.0, 2.0 * math.pi, order)
        Rr, T = np.meshgrid(rn, tn, indexing="ij")
        X, Y = c[0] + Rr * np.cos(T), c[1] + Rr * np.sin(T)
        W = rw[:, None] * tw[None, :] * Rr
    else:
        raise EngineError("region kind must be 'type1' or 'disk'")
    circ, flux, details = _boundary_sums(exprs, names, pieces, order, panels)
    area_curl = float(np.sum(W * _finite(_num(curl_e, names, X, Y), "curl on the region")))
    area_div = float(np.sum(W * _finite(_num(div_e, names, X, Y), "divergence on the region")))
    return {"line_integral": circ, "double_integral": area_curl, "circulation_difference": circ - area_curl,
            "outward_flux": flux, "divergence_integral": area_div, "flux_difference": flux - area_div,
            "curl": str(curl_e), "divergence": str(div_e), "edges": details, "area": float(np.sum(W))}


def divergence_theorem(field: Any, region: dict, *, order: int = 24, variables: Any = None) -> dict:
    """Divergence theorem, both sides: outward flux through the boundary vs ∭ ∇·F dV.

    ``region``: {"kind": "box", "ranges": [(x0,x1), (y0,y1), (z0,z1)]} (six faces, each its own
    tensor quadrature) or {"kind": "sphere", "center": (cx,cy,cz), "radius": R}.
    """
    exprs, names = _field(field, variables, (3,))
    check_size(order, MAX_ORDER, "quadrature order")
    div_e = sum((sp.diff(e, s) for e, s in zip(exprs, _symbols(names))), sp.Integer(0))
    kind = region.get("kind") if isinstance(region, dict) else None
    faces = []
    if kind == "box":
        rs = list(region.get("ranges", ()))
        if len(rs) != 3:
            raise EngineError("box needs three ranges")
        iv = [_interval(r, f"{n}-range") for r, n in zip(rs, names)]
        flux = 0.0
        for axis in range(3):
            others = [k for k in range(3) if k != axis]
            an, aw = _gl(*iv[others[0]], order)
            bn, bw = _gl(*iv[others[1]], order)
            A, B = np.meshgrid(an, bn, indexing="ij")
            W = aw[:, None] * bw[None, :]
            for side, sign in ((1, 1.0), (0, -1.0)):
                coords = [None, None, None]
                coords[axis] = np.full_like(A, iv[axis][side])
                coords[others[0]], coords[others[1]] = A, B
                val = sign * float(np.sum(W * _finite(_num(exprs[axis], names, *coords), "field on a face")))
                faces.append({"face": f"{names[axis]} = {iv[axis][side]:g}", "flux": val})
                flux += val
        axes = [_gl(lo, hi, order) for lo, hi in iv]
        G = np.meshgrid(*[ax[0] for ax in axes], indexing="ij")
        WV = axes[0][1][:, None, None] * axes[1][1][None, :, None] * axes[2][1][None, None, :]
        volume = float(np.sum(WV * _finite(_num(div_e, names, *G), "divergence in the box")))
    elif kind == "sphere":
        c = _point(region.get("center"), 3, "center")
        R = _scalar(region.get("radius"), "radius")
        if R <= 0:
            raise EngineError("radius must be positive")
        pn, pw = _gl(0.0, math.pi, order)
        tn, tw = _gl(0.0, 2.0 * math.pi, order)
        PH, TH = np.meshgrid(pn, tn, indexing="ij")
        nhat = np.stack([np.sin(PH) * np.cos(TH), np.sin(PH) * np.sin(TH), np.cos(PH)])
        pts = c[:, None, None] + R * nhat
        W = pw[:, None] * tw[None, :] * R**2 * np.sin(PH)
        flux = float(np.sum(W * _finite(np.sum(_vec_eval(exprs, names, *pts) * nhat, axis=0), "field on sphere")))
        faces.append({"face": "sphere", "flux": flux})
        rn, rw = _gl(0.0, R, order)
        RR, PP, TT = np.meshgrid(rn, pn, tn, indexing="ij")
        WV = rw[:, None, None] * pw[None, :, None] * tw[None, None, :] * RR**2 * np.sin(PP)
        X = c[0] + RR * np.sin(PP) * np.cos(TT)
        Y = c[1] + RR * np.sin(PP) * np.sin(TT)
        Z = c[2] + RR * np.cos(PP)
        volume = float(np.sum(WV * _finite(_num(div_e, names, X, Y, Z), "divergence in the ball")))
    else:
        raise EngineError("region kind must be 'box' or 'sphere'")
    return {"flux": flux, "volume_integral": volume, "difference": flux - volume,
            "divergence": str(div_e), "faces": faces}


def stokes_theorem(field: Any, surface: Any, u_range: Any, v_range: Any, *, order: int = 24,
                   panels: int = 4, parameters: Any = ("u", "v"), variables: Any = None) -> dict:
    """Stokes' theorem, both sides: ∬_S (∇×F)·dS vs ∮_∂S F·dr over the image of the parameter rectangle.

    The boundary is traversed as the counterclockwise boundary of [u0,u1]×[v0,v1], matching the
    r_u × r_v orientation; seams traversed twice cancel and collapsed edges contribute zero.
    """
    exprs, names = _field(field, variables, (3,))
    curl_e = _curl_exprs(exprs, names)
    r, ru, rv = _surface(surface, parameters)
    U, V, W = _surface_nodes(u_range, v_range, order)
    N = np.cross(ru(U, V), rv(U, V), axis=0)
    flux = float(np.sum(W * _finite(np.sum(_vec_eval(curl_e, names, *r(U, V)) * N, axis=0), "curl flux")))
    (u0, u1), (v0, v1) = _interval(u_range, "u_range"), _interval(v_range, "v_range")
    edges = [("v = v0", lambda t: (t, np.full_like(t, v0)), ru, u0, u1, 1.0),
             ("u = u1", lambda t: (np.full_like(t, u1), t), rv, v0, v1, 1.0),
             ("v = v1", lambda t: (t, np.full_like(t, v1)), ru, u0, u1, -1.0),
             ("u = u0", lambda t: (np.full_like(t, u0), t), rv, v0, v1, -1.0)]
    circ, details = 0.0, []
    for label, uv, tangent, t0, t1, sign in edges:
        t, w = _gl(t0, t1, order, panels)
        a, b = uv(t)
        val = sign * float(w @ _finite(np.sum(_vec_eval(exprs, names, *r(a, b)) * tangent(a, b), axis=0),
                                       "boundary integrand"))
        details.append({"edge": label, "circulation": val})
        circ += val
    return {"surface_integral": flux, "line_integral": circ, "difference": flux - circ,
            "curl": [str(e) for e in curl_e], "edges": details}
