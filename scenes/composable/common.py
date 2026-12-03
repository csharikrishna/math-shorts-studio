"""Shared theme roles, font kwargs, and Liang-Barsky 2D segment/polyline clipping."""

from __future__ import annotations

from studio.design.fonts import manimgx_font_paths

FONT_KWARGS: dict = {"font_paths": manimgx_font_paths()} if manimgx_font_paths() else {}

ROLE_TO_THEME: dict[str, str] = {
    "primary": "accent_primary",
    "secondary": "accent_secondary",
    "tertiary": "accent_tertiary",
    "success": "success",
    "highlight": "accent_highlight",
    "danger": "danger",
}


def clip_segment_rect(
    p0: list[float],
    p1: list[float],
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[list[float], list[float]] | None:
    """Liang-Barsky 2D segment clip against axis bounds."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return ([x0 + t0 * dx, y0 + t0 * dy], [x0 + t1 * dx, y0 + t1 * dy])


def clip_polyline_runs(
    pts: list[list[float]],
    xr: list[float],
    yr: list[float],
) -> list[list[list[float]]]:
    """Clip a 2D polyline to [xr, yr] and split into contiguous in-bounds runs."""
    xmin, xmax = min(float(xr[0]), float(xr[1])), max(float(xr[0]), float(xr[1]))
    ymin, ymax = min(float(yr[0]), float(yr[1])), max(float(yr[0]), float(yr[1]))
    runs: list[list[list[float]]] = []
    cur: list[list[float]] = []
    for a, b in zip(pts[:-1], pts[1:]):
        clipped = clip_segment_rect(a, b, xmin, xmax, ymin, ymax)
        if clipped is None:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
            continue
        ca, cb = clipped
        if not cur:
            cur = [ca, cb]
        else:
            last = cur[-1]
            if abs(last[0] - ca[0]) + abs(last[1] - ca[1]) <= 1e-5:
                cur.append(cb)
            else:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = [ca, cb]
    if len(cur) >= 2:
        runs.append(cur)
    return runs
