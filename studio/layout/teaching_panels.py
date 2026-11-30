"""Content-aware panel allocation for independent school scenes.

Pure geometry, no provider calls or pixel mutation after mathematical compilation.
Explicitly unsupported compositions keep the legacy layout path.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

Box = tuple[float, float, float, float]
_ROOTS = {"axes", "array_grid", "counting_group", "fraction_bar", "fraction_circle",
          "number_line", "equation_balance", "concept_card", "bar_chart", "matrix", "table"}


def _requirements(obj: Any) -> tuple[float, float]:
    """Relative visual width/height requirements, not fixed screen fractions."""
    kind = obj.kind
    if kind == "array_grid":
        return max(3, obj.cols or 4), max(2, obj.rows or 3) + 1.5
    if kind == "counting_group":
        count = max(1, obj.count or 1)
        cols = min(count, obj.group_size or 5)
        return max(3, cols), max(2, math.ceil(count / cols)) + 1.5
    if kind == "fraction_circle":
        return 5, 5
    if kind == "fraction_bar":
        den = max(1, obj.denominator or 1)
        wholes = max(1, math.ceil((obj.numerator or 0) / den))
        return 8, 2.3 * wholes + 1.5
    if kind == "number_line":
        return 9, 2.7
    if kind == "concept_card":
        lines = [obj.label or "", *(obj.steps_list or [])]
        words = sum(len(s) for s in lines)
        return 6 + min(4, max(map(len, lines), default=0)/35), 2 + min(8, words/80 + len(lines)*.55)
    if kind == "axes":
        return 7, 5
    if kind == "bar_chart":
        return max(5, len(obj.values)*1.2), 5
    return 6, 4


def allocate_panels(objects: Sequence[Any], stage: Box, *, portrait: bool,
                    composition: str) -> dict[str, Box]:
    """Allocate disjoint panels only when ownership is unambiguous.

    Two explicit root panels, plus their axes-bound children, are supported.
    Never move arbitrary overlays or persistent objects into a guessed panel.
    """
    if not objects or any(o.persist or o.model_id for o in objects):
        return {}
    roots = [o for o in objects if not o.axes_id]
    if len(roots) != 2 or any(o.kind not in _ROOTS for o in roots):
        return {}
    slot = {"left": 0, "top": 0, "right": 1, "bottom": 1}
    if any(o.panel_slot not in slot for o in roots) or {slot[o.panel_slot] for o in roots} != {0, 1}:
        return {}
    roots.sort(key=lambda o: slot[o.panel_slot])
    owners = {o.id: i for i,o in enumerate(roots)}
    for obj in objects:
        if obj.axes_id:
            if obj.axes_id not in owners or roots[owners[obj.axes_id]].kind != "axes":
                return {}
            owners[obj.id] = owners[obj.axes_id]
    x,y,w,h = map(float,stage)
    if not all(math.isfinite(v) for v in (x,y,w,h)) or min(w,h)<100:
        raise ValueError("Invalid teaching stage")
    # Preserve declared comparison order, adapt to the aspect ratio. A wide
    # landscape may place a visual and explanatory card side by side.
    vertical = portrait or (composition == "stacked_comparison" and all(o.kind != "concept_card" for o in roots))
    dims = [_requirements(o) for o in roots]
    needs = [d[1 if vertical else 0] for d in dims]
    split = max(.36,min(.64, needs[0]/sum(needs)))
    # More separation between stacked panels on portrait screens without
    # stealing the reserved caption band or changing landscape geometry.
    gutter = max(24.0, (.075 if portrait else .065)*(h if vertical else w))
    inset = max(12.0, (.022 if portrait else .015)*min(w,h))
    if vertical:
        available=h-gutter-2*inset
        a=available*split
        boxes=[(x+inset,y+inset,w-2*inset,a),
               (x+inset,y+inset+a+gutter,w-2*inset,available-a)]
    else:
        available=w-gutter-2*inset
        a=available*split
        boxes=[(x+inset,y+inset,a,h-2*inset),
               (x+inset+a+gutter,y+inset,available-a,h-2*inset)]
    return {oid: boxes[index] for oid,index in owners.items()}
