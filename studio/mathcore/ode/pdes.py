"""Bounded-grid finite-difference solvers for heat, wave, and Laplace PDEs."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from studio.mathcore._util import EngineError, check_size
from studio.mathcore.ode.solvers import (
    MAX_STEPS,
    MAX_GRID_POINTS,
    MAX_SNAPSHOTS,
    _finite,
    _positive,
    _snapshot_indices,
    _profile,
)


# ----------------------------------------------------------------------------- PDEs on bounded grids


def _grid(length: float, nx: int) -> tuple[np.ndarray, float]:
    L = _positive(length, "length")
    check_size(nx, MAX_GRID_POINTS, "nx")
    if nx < 3:
        raise EngineError("need at least 3 grid points")
    return np.linspace(0.0, L, nx), L / (nx - 1)


def _time_steps(dt: float, t_end: float) -> int:
    dt, t_end = _positive(dt, "dt"), _positive(t_end, "t_end")
    n = int(math.ceil(t_end / dt - 1e-9))
    if n > MAX_STEPS:
        raise EngineError(f"t_end/dt = {n} steps exceeds the bounded {MAX_STEPS}")
    return max(n, 1)


def heat_equation_ftcs(alpha: float, length: float, nx: int, dt: float, t_end: float, initial: Any, *,
                       left: float = 0.0, right: float = 0.0, snapshots: int = 30,
                       allow_unstable: bool = False) -> dict:
    """u_t = α u_xx on [0, L] with Dirichlet ends by explicit FTCS.

    Stability requires r = α dt/dx² <= 1/2. Violations raise unless ``allow_unstable`` (then the
    run is shown and blow-up is detected and reported instead of returning garbage).
    """
    a = _positive(alpha, "alpha")
    xg, dx = _grid(length, nx)
    steps = _time_steps(dt, t_end)
    r = a * dt / dx ** 2
    stable = r <= 0.5 + 1e-12
    if not stable and not allow_unstable:
        raise EngineError(f"FTCS unstable: r = alpha*dt/dx^2 = {r:.4g} > 1/2; use dt <= {0.5 * dx * dx / a:.4g}")
    left, right = _finite(left, "left"), _finite(right, "right")
    u = _profile(initial, "x", xg, "initial condition")
    u[0], u[-1] = left, right
    scale = max(1.0, float(np.max(np.abs(u))))
    keep = set(_snapshot_indices(steps, snapshots))
    snaps_t, snaps_u, amp = [0.0], [u.copy()], [float(np.max(np.abs(u)))]
    blew_up, done = False, 0
    for n in range(1, steps + 1):
        with np.errstate(all="ignore"):
            u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        m = float(np.max(np.abs(u)))
        if not math.isfinite(m) or m > 1e6 * scale:
            if not allow_unstable:
                raise EngineError("FTCS solution became non-finite")
            blew_up = True
            break
        amp.append(m)
        done = n
        if n in keep:
            snaps_t.append(n * dt)
            snaps_u.append(u.copy())
    return {"x": xg, "dx": dx, "dt": float(dt), "r": r, "stability_limit": 0.5, "stable": stable,
            "steps": done, "t_final": done * dt, "blew_up": blew_up, "blow_up_step": done + 1 if blew_up else None,
            "max_amplitude": np.asarray(amp), "snapshot_t": np.asarray(snaps_t), "snapshots": np.asarray(snaps_u),
            "final": u.copy() if not blew_up else None,
            "max_principle_ok": bool(max(amp) <= max(abs(left), abs(right), amp[0]) * (1 + 1e-12) + 1e-15)}


def wave_equation_leapfrog(c: float, length: float, nx: int, dt: float, t_end: float, displacement: Any,
                           velocity: Any = 0.0, *, snapshots: int = 30, allow_unstable: bool = False) -> dict:
    """u_tt = c² u_xx on [0, L] with fixed ends u = 0, centered leapfrog; CFL C = c dt/dx <= 1."""
    cc = _positive(c, "c")
    xg, dx = _grid(length, nx)
    steps = _time_steps(dt, t_end)
    C = cc * dt / dx
    stable = C <= 1 + 1e-12
    if not stable and not allow_unstable:
        raise EngineError(f"leapfrog violates CFL: C = c*dt/dx = {C:.4g} > 1; use dt <= {dx / cc:.4g}")
    u0 = _profile(displacement, "x", xg, "initial displacement")
    v0 = _profile(velocity, "x", xg, "initial velocity")
    u0[0] = u0[-1] = 0.0
    v0[0] = v0[-1] = 0.0
    c2 = C * C
    u1 = u0.copy()
    u1[1:-1] = u0[1:-1] + dt * v0[1:-1] + 0.5 * c2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])   # Taylor start
    scale = max(1.0, float(np.max(np.abs(u0))), float(np.max(np.abs(v0))) * float(t_end))
    keep = set(_snapshot_indices(steps, snapshots))
    snaps_t, snaps_u = [0.0], [u0.copy()]
    if 1 in keep:
        snaps_t.append(dt)
        snaps_u.append(u1.copy())
    amp = [float(np.max(np.abs(u0))), float(np.max(np.abs(u1)))]
    prev, cur = u0, u1
    blew_up, done = False, 1
    for n in range(2, steps + 1):
        nxt = np.zeros_like(cur)
        with np.errstate(all="ignore"):
            nxt[1:-1] = 2 * cur[1:-1] - prev[1:-1] + c2 * (cur[2:] - 2 * cur[1:-1] + cur[:-2])
        m = float(np.max(np.abs(nxt)))
        if not math.isfinite(m) or m > 1e6 * scale:
            if not allow_unstable:
                raise EngineError("wave solution became non-finite")
            blew_up = True
            break
        prev, cur = cur, nxt
        amp.append(m)
        done = n
        if n in keep:
            snaps_t.append(n * dt)
            snaps_u.append(cur.copy())
    return {"x": xg, "dx": dx, "dt": float(dt), "courant": C, "stable": stable, "steps": done,
            "t_final": done * dt, "blew_up": blew_up, "max_amplitude": np.asarray(amp),
            "snapshot_t": np.asarray(snaps_t), "snapshots": np.asarray(snaps_u),
            "final": cur.copy() if not blew_up else None}


def laplace_2d(nx: int, ny: int, *, lx: float = 1.0, ly: float = 1.0, bottom: Any = 0.0, top: Any = 0.0,
               left: Any = 0.0, right: Any = 0.0, method: str = "gauss_seidel", omega: float = 1.0,
               tol: float = 1e-8, max_iter: int = MAX_STEPS, snapshots: int = 20) -> dict:
    """∇²u = 0 on [0,lx]x[0,ly] with Dirichlet data (bottom/top in x, left/right in y).

    ``jacobi`` updates from the previous iterate; ``gauss_seidel`` uses red-black ordering
    (with over-relaxation when ``omega`` > 1). ``residual_history`` is the max point update
    per iteration; ``laplacian_residual`` the max discrete-Laplacian magnitude at the end.
    Snapshots are taken at iterations 0, 1, 2, 4, 8, ... and at the last iteration.
    """
    if method not in ("jacobi", "gauss_seidel"):
        raise EngineError("method must be 'jacobi' or 'gauss_seidel'")
    xg, dx = _grid(lx, nx)
    yg, dy = _grid(ly, ny)
    w = _finite(omega, "omega")
    if not 0 < w < 2 or (method == "jacobi" and w != 1.0):
        raise EngineError("omega must be in (0, 2) and equal 1 for Jacobi")
    check_size(max_iter, MAX_STEPS, "max_iter")
    tol = _positive(tol, "tol")
    check_size(snapshots, MAX_SNAPSHOTS, "snapshots")
    u = np.zeros((ny, nx))
    u[:, 0] = _profile(left, "y", yg, "left boundary")
    u[:, -1] = _profile(right, "y", yg, "right boundary")
    u[0, :] = _profile(bottom, "x", xg, "bottom boundary")
    u[-1, :] = _profile(top, "x", xg, "top boundary")
    wx, wy = dy * dy / (2 * (dx * dx + dy * dy)), dx * dx / (2 * (dx * dx + dy * dy))
    jj, ii = np.meshgrid(np.arange(1, ny - 1), np.arange(1, nx - 1), indexing="ij")
    colors = [(jj + ii) % 2 == 0, (jj + ii) % 2 == 1]

    def avg(v: np.ndarray) -> np.ndarray:
        return wx * (v[1:-1, 2:] + v[1:-1, :-2]) + wy * (v[2:, 1:-1] + v[:-2, 1:-1])

    snap_iters = {0} | {2 ** k for k in range(13)}
    snaps_i, snaps_u, hist = [0], [u.copy()], []
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        old = u[1:-1, 1:-1].copy()
        if method == "jacobi":
            u[1:-1, 1:-1] = avg(u)
        else:
            for mask in colors:
                inner = u[1:-1, 1:-1]
                inner[mask] = inner[mask] + w * (avg(u)[mask] - inner[mask])
        change = float(np.max(np.abs(u[1:-1, 1:-1] - old))) if old.size else 0.0
        if not math.isfinite(change):
            raise EngineError("Laplace iteration became non-finite")
        hist.append(change)
        if it in snap_iters and len(snaps_i) < snapshots:
            snaps_i.append(it)
            snaps_u.append(u.copy())
        if change <= tol:
            converged = True
            break
    if snaps_i[-1] != it:
        if len(snaps_i) >= snapshots:
            snaps_i.pop()
            snaps_u.pop()
        snaps_i.append(it)
        snaps_u.append(u.copy())
    lap = ((u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dx ** 2 +
           (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dy ** 2)
    return {"x": xg, "y": yg, "u": u, "method": method, "omega": w, "iterations": it, "converged": converged,
            "residual_history": np.asarray(hist), "laplacian_residual": float(np.max(np.abs(lap))) if lap.size else 0.0,
            "snapshot_iterations": snaps_i, "snapshots": np.asarray(snaps_u)}
