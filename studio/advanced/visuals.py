"""Typed, beat-synchronized visual specs for advanced lessons, compiled into SceneV3.

Capability authors describe *what* is on screen (computed curves, points, vectors,
heatmaps, matrices, bar charts, networks) and a list of spoken ``Beat`` objects that
say which element appears, which side-panel step is revealed, or which computed
keyframe animation plays while the sentence is spoken.  The compiler generates
bookmarks and animation events, so narration and visuals cannot drift apart.

Every number drawn here must come from the capability's ``compute`` evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Union

from studio.ai.scene_schema import AnimationEvent, SceneObject, SceneV3, StructuredClaim, SweepKeyframe

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
MAX_BEATS = 14
MAX_SAY_WORDS = 60


@dataclass(frozen=True)
class Beat:
    """One spoken sentence and the visual change synchronized with it.

    show:    element ids that appear when this sentence starts.
    step:    a side-panel line revealed as this sentence starts.
    animate: (element_id, from_frame, to_frame) keyframe animation that must finish
             by the start of the next beat (or the end of the scene for the last beat).
    hide:    element ids removed when this sentence starts.
    """

    say: str
    show: tuple[str, ...] = ()
    step: str | None = None
    animate: tuple[str, int, int] | None = None
    hide: tuple[str, ...] = ()
    extra_animations: tuple[tuple[str, int, int], ...] = ()


# ----------------------------------------------------------------------------- plot elements


@dataclass(frozen=True)
class Curve:
    id: str
    expr: str | None = None              # safe-grammar f(x)
    points: tuple[tuple[float, float], ...] = ()  # computed polyline (used when expr is None)
    label: str = ""
    role: str = "primary"
    parametric: str | None = None        # "X(t); Y(t)" with t_range
    t_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class Marker:
    id: str
    xy: tuple[float, float]
    role: str = "secondary"
    label: str = ""
    on_curve: str | None = None          # safe-grammar f(x) the point must satisfy (verified claim)
    style: str = "dot"                   # "dot" | "ring" | "cross" | "diamond"


@dataclass(frozen=True)
class Segment:
    id: str
    start: tuple[float, float]
    end: tuple[float, float]
    role: str = "highlight"
    arrow: bool = True
    dashed: bool = False
    label: str = ""


@dataclass(frozen=True)
class Region:
    id: str
    vertices: tuple[tuple[float, float], ...]
    role: str = "tertiary"
    label: str = ""


@dataclass(frozen=True)
class Mover:
    """A point animated through computed states (iterates, trajectory samples, centroids)."""

    id: str
    frames: tuple[tuple[float, tuple[float, float]], ...]  # (parameter value, (x, y))
    role: str = "highlight"
    label: str = ""
    style: str = "dot"                   # "dot" | "ring" | "cross" | "diamond"


@dataclass(frozen=True)
class MovingVector:
    """An arrow from the origin (or a fixed start) whose tip follows computed states."""

    id: str
    frames: tuple[tuple[float, tuple[float, float]], ...]
    start: tuple[float, float] = (0.0, 0.0)
    role: str = "highlight"
    label: str = ""


@dataclass(frozen=True)
class Field:
    id: str
    dx: str
    dy: str
    role: str = "tertiary"
    var_names: tuple[str, str] = ("x", "y")


@dataclass(frozen=True)
class Callout:
    """Annotation on the graph: text placed at ``text_at`` with an arrow to ``target``.

    The text must come from computed evidence (e.g. a measured overshoot)."""

    id: str
    target: tuple[float, float]
    text_at: tuple[float, float]
    text: str
    role: str = "highlight"


@dataclass(frozen=True)
class Band:
    """Shaded region between two computed curves sampled at the same x values (e.g. an error)."""

    id: str
    upper: tuple[tuple[float, float], ...]
    lower: tuple[tuple[float, float], ...]
    role: str = "danger"
    label: str = ""


@dataclass(frozen=True)
class PlotView:
    title: str
    beats: tuple[Beat, ...]
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    x_label: str = "x"
    y_label: str = "y"
    curves: tuple[Curve, ...] = ()
    markers: tuple[Marker, ...] = ()
    segments: tuple[Segment, ...] = ()
    regions: tuple[Region, ...] = ()
    movers: tuple[Mover, ...] = ()
    vectors: tuple[MovingVector, ...] = ()
    fields: tuple[Field, ...] = ()
    bands: tuple[Band, ...] = ()
    callouts: tuple[Callout, ...] = ()
    equal_aspect: bool = False
    panel_title: str = ""                 # side panel heading when beats carry steps
    evidence: tuple[str, ...] = ()        # evidence keys this view displays (claim binding)


# ----------------------------------------------------------------------------- grid / chart views


@dataclass(frozen=True)
class HeatmapView:
    """Colour-coded numeric grid (attention, kernels, feature maps, confusion, covariance)."""

    title: str
    beats: tuple[Beat, ...]
    values: tuple[tuple[float, ...], ...]
    row_labels: tuple[str, ...] = ()
    col_labels: tuple[str, ...] = ()
    digits: int = 2
    diverging: bool = False
    # Optional computed states: (parameter value, flattened values, highlighted flat indices)
    frames: tuple[tuple[float, tuple[float, ...], tuple[int, ...]], ...] = ()
    id: str = "heatmap"
    panel_title: str = ""
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class MatrixView:
    title: str
    beats: tuple[Beat, ...]
    rows: tuple[tuple[str, ...], ...]
    id: str = "matrix"
    panel_title: str = ""
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableView:
    title: str
    beats: tuple[Beat, ...]
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    id: str = "table"
    panel_title: str = ""
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class BarsView:
    title: str
    beats: tuple[Beat, ...]
    values: tuple[float, ...]
    labels: tuple[str, ...]
    frames: tuple[tuple[float, tuple[float, ...], tuple[int, ...]], ...] = ()
    normalized: bool = False              # adds a verified probability_normalization claim
    id: str = "bars"
    panel_title: str = ""
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class NetworkView:
    """Computational graph / architecture / data-flow diagram with node positions in [-3,3]^2."""

    title: str
    beats: tuple[Beat, ...]
    nodes: tuple[tuple[float, float], ...]
    labels: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]
    # Optional computed states: (param, active_edge_indices, direction[, node_values])
    frames: tuple[tuple[Any, ...], ...] = ()
    id: str = "network"
    panel_title: str = ""
    evidence: tuple[str, ...] = ()
    conceptual: bool = False              # architecture diagram, not a computed object


View = Union[PlotView, HeatmapView, MatrixView, TableView, BarsView, NetworkView]


# ----------------------------------------------------------------------------- compilation


class VisualSpecError(ValueError):
    pass


def _check_id(name: str) -> str:
    if not _ID_RE.match(name):
        raise VisualSpecError(f"invalid element id {name!r} (lowercase snake_case)")
    return name


def _finite(*vals: float) -> None:
    for v in vals:
        if not math.isfinite(float(v)):
            raise VisualSpecError("visual contains a non-finite value")


def _clean_say(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    if "<" in text or ">" in text:
        raise VisualSpecError("beat narration must not contain markup")
    if not text:
        raise VisualSpecError("empty beat narration")
    if len(text.split()) > MAX_SAY_WORDS:
        raise VisualSpecError(f"beat narration exceeds {MAX_SAY_WORDS} words: {text[:60]}...")
    return text


def _frames_u(count: int) -> list[float]:
    return [0.0] if count <= 1 else [i / (count - 1) for i in range(count)]


def view_elements(view: View, prefix: str) -> tuple[list[SceneObject], dict[str, int]]:
    """Scene objects for a view; also returns keyframe counts by local element id."""
    objs: list[SceneObject] = []
    frames: dict[str, int] = {}
    pid = lambda local: f"{prefix}_{local}"  # noqa: E731
    if isinstance(view, PlotView):
        xr, yr = list(map(float, view.x_range)), list(map(float, view.y_range))
        _finite(*xr, *yr)
        if not (xr[0] < xr[1] and yr[0] < yr[1]):
            raise VisualSpecError("plot ranges must be increasing")
        ax = pid("axes")
        objs.append(SceneObject(id=ax, kind="axes", persist=False, x_range=xr, y_range=yr,
                                x_label=view.x_label, y_label=view.y_label, equal_aspect=view.equal_aspect,
                                panel_slot="left" if _has_steps(view) else "auto", color_role="secondary"))
        for f in view.fields:
            objs.append(SceneObject(id=pid(_check_id(f.id)), kind="vector_field", persist=False, axes_id=ax,
                                    dx_expr=f.dx, dy_expr=f.dy, var_names=list(f.var_names),
                                    x_range=xr, y_range=yr, color_role=f.role))
        for b in view.bands:
            if len(b.upper) < 2 or len(b.upper) != len(b.lower):
                raise VisualSpecError(f"band {b.id} needs matching upper and lower samples")
            pts = [list(map(float, q)) for q in (*b.upper, *reversed(b.lower))]
            _finite(*(c for q in pts for c in q))
            objs.append(SceneObject(id=pid(_check_id(b.id)), kind="band", persist=False, axes_id=ax,
                                    points_list=pts, color_role=b.role, label=b.label))
        for r in view.regions:
            _finite(*(c for v in r.vertices for c in v))
            objs.append(SceneObject(id=pid(_check_id(r.id)), kind="polygon", persist=False, axes_id=ax,
                                    vertices=[list(map(float, v)) for v in r.vertices], color_role=r.role, label=r.label))
        for c in view.curves:
            if c.parametric:
                objs.append(SceneObject(id=pid(_check_id(c.id)), kind="parametric_curve", persist=False, axes_id=ax,
                                        expr=c.parametric, t_range=list(c.t_range or (0.0, 2 * math.pi)),
                                        color_role=c.role, label=c.label, point_label=bool(c.label)))
            elif c.expr:
                objs.append(SceneObject(id=pid(_check_id(c.id)), kind="function_plot", persist=False, axes_id=ax,
                                        expr=c.expr, color_role=c.role, label=c.label, point_label=bool(c.label)))
            else:
                if len(c.points) < 2:
                    raise VisualSpecError(f"curve {c.id} needs an expression or at least two points")
                _finite(*(v for p in c.points for v in p))
                objs.append(SceneObject(id=pid(_check_id(c.id)), kind="data_series", persist=False, axes_id=ax,
                                        points_list=[[float(p[0]), float(p[1])] for p in c.points],
                                        color_role=c.role, label=c.label, point_label=bool(c.label)))
        for co in view.callouts:
            _finite(*co.target, *co.text_at)
            if not co.text.strip() or len(co.text) > 48:
                raise VisualSpecError(f"callout {co.id} needs 1-48 characters of text")
            objs.append(SceneObject(id=pid(_check_id(co.id)), kind="annotation", persist=False, axes_id=ax,
                                    coords=list(map(float, co.text_at)), end_coords=list(map(float, co.target)),
                                    text=co.text, color_role=co.role, line_arrow=True))
        for s in view.segments:
            _finite(*s.start, *s.end)
            objs.append(SceneObject(id=pid(_check_id(s.id)), kind="vector" if s.arrow else "line", persist=False,
                                    axes_id=ax, coords=list(map(float, s.start)), end_coords=list(map(float, s.end)),
                                    color_role=s.role, line_style="dashed" if s.dashed else "solid", label=s.label))
        for m in view.markers:
            _finite(*m.xy)
            if m.style not in ("dot", "ring", "cross", "diamond"):
                raise VisualSpecError(f"marker {m.id} has unknown style {m.style!r}")
            objs.append(SceneObject(id=pid(_check_id(m.id)), kind="point", persist=False, axes_id=ax,
                                    coords=list(map(float, m.xy)), color_role=m.role, label=m.label,
                                    point_label=bool(m.label), marker_style=m.style))
        for mv in view.movers:
            if len(mv.frames) < 2:
                raise VisualSpecError(f"mover {mv.id} needs at least two computed frames")
            if mv.style not in ("dot", "ring", "cross", "diamond"):
                raise VisualSpecError(f"mover {mv.id} has unknown style {mv.style!r}")
            us = _frames_u(len(mv.frames))
            kfs = []
            for u, (par, xy) in zip(us, mv.frames):
                _finite(par, *xy)
                kfs.append(SweepKeyframe(param=float(par), u=u, point=list(map(float, xy))))
            objs.append(SceneObject(id=pid(_check_id(mv.id)), kind="point", persist=False, axes_id=ax,
                                    coords=list(map(float, mv.frames[0][1])), color_role=mv.role, label=mv.label,
                                    sweep_keyframes=kfs, param_name="u", marker_style=mv.style))
            frames[mv.id] = len(kfs)
        for vec in view.vectors:
            if len(vec.frames) < 2:
                raise VisualSpecError(f"vector {vec.id} needs at least two computed frames")
            us = _frames_u(len(vec.frames))
            kfs = []
            for u, (par, xy) in zip(us, vec.frames):
                _finite(par, *xy)
                kfs.append(SweepKeyframe(param=float(par), u=u, vector_start=list(map(float, vec.start)),
                                         vector_end=list(map(float, xy))))
            objs.append(SceneObject(id=pid(_check_id(vec.id)), kind="vector", persist=False, axes_id=ax,
                                    coords=list(map(float, vec.start)), end_coords=list(map(float, vec.frames[0][1])),
                                    color_role=vec.role, label=vec.label, sweep_keyframes=kfs, param_name="u"))
            frames[vec.id] = len(kfs)
    elif isinstance(view, HeatmapView):
        rows = [list(map(float, r)) for r in view.values]
        if not rows or any(len(r) != len(rows[0]) for r in rows) or len(rows) > 12 or len(rows[0]) > 12:
            raise VisualSpecError("heatmap must be a rectangular grid of at most 12x12")
        _finite(*(v for r in rows for v in r))
        kfs = []
        for u, (par, flat, hi) in zip(_frames_u(len(view.frames)), view.frames):
            if len(flat) != len(rows) * len(rows[0]):
                raise VisualSpecError("heatmap frame size does not match grid")
            _finite(par, *flat)
            kfs.append(SweepKeyframe(param=float(par), u=u, bar_values=list(map(float, flat)),
                                     bar_highlight_indices=list(hi)))
        objs.append(SceneObject(id=pid(_check_id(view.id)), kind="heatmap", persist=False,
                                matrix_rows=[[f"{v:.{view.digits}f}" for v in r] for r in rows],
                                values=[v for r in rows for v in r], rows=len(rows), cols=len(rows[0]),
                                node_labels=list(view.row_labels), bar_labels=list(view.col_labels),
                                label=view.title, sweep_keyframes=kfs, param_name="u" if kfs else None,
                                panel_slot="left" if _has_steps(view) else "auto",
                                line_style="dashed" if view.diverging else "solid",
                                count=int(view.digits)))
        if kfs:
            frames[view.id] = len(kfs)
    elif isinstance(view, MatrixView):
        if not view.rows or any(len(r) != len(view.rows[0]) for r in view.rows):
            raise VisualSpecError("matrix rows must be rectangular")
        objs.append(SceneObject(id=pid(_check_id(view.id)), kind="matrix", persist=False,
                                matrix_rows=[list(r) for r in view.rows], label=view.title,
                                panel_slot="left" if _has_steps(view) else "auto"))
    elif isinstance(view, TableView):
        if any(len(r) != len(view.headers) for r in view.rows):
            raise VisualSpecError("table rows must match headers")
        objs.append(SceneObject(id=pid(_check_id(view.id)), kind="table", persist=False,
                                table_headers=list(view.headers), table_rows=[list(r) for r in view.rows],
                                label=view.title, panel_slot="left" if _has_steps(view) else "auto"))
    elif isinstance(view, BarsView):
        if len(view.values) != len(view.labels) or not 1 <= len(view.values) <= 16:
            raise VisualSpecError("bars need 1-16 values with matching labels")
        _finite(*view.values)
        kfs = []
        for u, (par, vals, hi) in zip(_frames_u(len(view.frames)), view.frames):
            if len(vals) != len(view.values):
                raise VisualSpecError("bar frame size mismatch")
            _finite(par, *vals)
            kfs.append(SweepKeyframe(param=float(par), u=u, bar_values=list(map(float, vals)),
                                     bar_highlight_indices=list(hi)))
        objs.append(SceneObject(id=pid(_check_id(view.id)), kind="bar_chart", persist=False, count=4,
                                values=list(map(float, view.values)), bar_labels=list(view.labels),
                                label=view.title, sweep_keyframes=kfs, param_name="u" if kfs else None,
                                panel_slot="left" if _has_steps(view) else "auto"))
        if kfs:
            frames[view.id] = len(kfs)
    elif isinstance(view, NetworkView):
        if len(view.nodes) != len(view.labels) or not 2 <= len(view.nodes) <= 24:
            raise VisualSpecError("network needs 2-24 nodes with labels")
        for a, b in view.edges:
            if not (0 <= a < len(view.nodes) and 0 <= b < len(view.nodes)):
                raise VisualSpecError("network edge references a missing node")
        _finite(*(v for n in view.nodes for v in n))
        kfs = []
        for u, fr in zip(_frames_u(len(view.frames)), view.frames):
            par = float(fr[0])
            active_edges = [int(ei) for ei in fr[1]]
            direction = str(fr[2]) if len(fr) > 2 else "forward"
            node_vals = [float(v) for v in fr[3]] if len(fr) > 3 else []
            if any(not (0 <= ei < len(view.edges)) for ei in active_edges):
                raise VisualSpecError("network frame edge index out of range")
            if node_vals and len(node_vals) != len(view.nodes):
                raise VisualSpecError("network node values must match node count")
            _finite(par, *node_vals)
            kfs.append(SweepKeyframe(
                param=par, u=u, bar_highlight_indices=active_edges,
                operation=direction, bar_values=node_vals,
            ))
        objs.append(SceneObject(id=pid(_check_id(view.id)), kind="graph_network", persist=False,
                                points_list=[list(map(float, n)) for n in view.nodes], node_labels=list(view.labels),
                                edge_pairs=[[str(a), str(b)] for a, b in view.edges], label=view.title,
                                x_range=[-3.2, 3.2], y_range=[-3.2, 3.2],
                                sweep_keyframes=kfs, param_name="u" if kfs else None,
                                panel_slot="left" if _has_steps(view) else "auto"))
        if kfs:
            frames[view.id] = len(kfs)
    else:  # pragma: no cover - typing guard
        raise VisualSpecError(f"unknown view type {type(view).__name__}")
    return objs, frames


def _has_steps(view: View) -> bool:
    return any(b.step for b in view.beats)


def compile_view(view: View, *, scene_id: str, lead: tuple[str, ...] = (),
                 claims: list[StructuredClaim] | None = None) -> SceneV3:
    """Compile a view to a SceneV3. ``lead`` sentences are spoken before the view's beats."""
    if not view.beats and not lead:
        raise VisualSpecError(f"{scene_id}: a view needs at least one beat")
    beats = [Beat(say=s) for s in lead] + list(view.beats)
    if len(beats) > MAX_BEATS:
        raise VisualSpecError(f"{scene_id}: at most {MAX_BEATS} beats per scene")
    prefix = re.sub(r"[^a-z0-9_]", "_", scene_id.lower())[:24]
    objs, frame_counts = view_elements(view, prefix)
    local_ids = {o.id[len(prefix) + 1:]: o.id for o in objs}
    events: list[AnimationEvent] = []
    shown: set[str] = set()
    for b in beats:
        for name in (*b.show, *b.hide):
            if name not in local_ids:
                raise VisualSpecError(f"{scene_id}: beat references unknown element {name!r}")
        anims_b = ([b.animate] if b.animate else []) + list(b.extra_animations)
        for name, _, _ in anims_b:
            if name not in frame_counts:
                raise VisualSpecError(f"{scene_id}: beat animates {name!r}, which has no computed frames")
        shown.update(b.show)

    # Elements not introduced by a beat are on screen from the first frame.
    axes_first = [o for o in objs if o.kind == "axes"]
    for o in axes_first:
        events.append(AnimationEvent(op="create", target_id=o.id))
    for local, gid in local_ids.items():
        obj = next(o for o in objs if o.id == gid)
        if obj.kind == "axes" or local in shown:
            continue
        events.append(AnimationEvent(op=_entry_op(obj), target_id=gid))

    parts: list[str] = []
    steps: list[str] = []
    step_marks: list[str] = []
    for i, b in enumerate(beats):
        mark = f"{prefix}_b{i}"
        parts.append(f"<bookmark mark='{mark}'/> {_clean_say(b.say)}")
        for name in b.show:
            gid = local_ids[name]
            obj = next(o for o in objs if o.id == gid)
            events.append(AnimationEvent(op=_entry_op(obj), target_id=gid, anchor_mark=mark))
        for name in b.hide:
            events.append(AnimationEvent(op="remove", target_id=local_ids[name], anchor_mark=mark))
        if b.step:
            steps.append(b.step)
            step_marks.append(mark)
        for name, f0, f1 in ([b.animate] if b.animate else []) + list(b.extra_animations):
            n = frame_counts[name]
            if not (0 <= f0 < n and 0 <= f1 < n and f0 != f1):
                raise VisualSpecError(f"{scene_id}: animation frames out of range for {name}")
            obj = next(o for o in objs if o.id == local_ids[name])
            u0, u1 = _frames_u(n)[f0], _frames_u(n)[f1]
            end_mark = f"{prefix}_b{i + 1}" if i + 1 < len(beats) else None
            events.append(AnimationEvent(
                op="animate_param", target_id=obj.id, anchor_mark=mark, param_range=[u0, u1],
                end_anchor_mark=end_mark,
                expected_end_param=obj.sweep_keyframes[f1].param if end_mark else None,
            ))
    if steps:
        card_id = f"{prefix}_steps"
        objs.append(SceneObject(id=card_id, kind="concept_card", persist=False, panel_slot="right",
                                label=view.panel_title or "Computed steps", steps_list=steps,
                                step_anchor_marks=step_marks, color_role="highlight", card_mode="panel"))
        events.append(AnimationEvent(op="reveal", target_id=card_id, anchor_mark=step_marks[0]))
    # Events must follow narration order: unanchored setup first, then by bookmark position.
    order = {f"{prefix}_b{i}": i for i in range(len(beats))}
    events.sort(key=lambda ev: -1 if ev.anchor_mark is None else order[ev.anchor_mark])
    composition = "plot_with_panel" if steps else _composition(view)
    return SceneV3(scene_id=scene_id, purpose=view.title, narration=" ".join(parts),
                   composition=composition, objects=objs, events=events, claims=list(claims or []),
                   sfx_cue="whoosh_soft" if any(b.animate for b in beats) else "pop_marimba")


def _entry_op(obj: SceneObject) -> str:
    if obj.kind in ("function_plot", "parametric_curve", "data_series", "bar_chart", "heatmap", "graph_network"):
        return "draw"
    if obj.kind in ("matrix", "table", "concept_card"):
        return "reveal"
    return "create"


def _composition(view: View) -> str:
    if isinstance(view, PlotView):
        return "vector_field_with_trajectory" if view.fields else "annotated_chart"
    if isinstance(view, (HeatmapView, MatrixView)):
        return "matrix_transform"
    if isinstance(view, NetworkView):
        return "diagram_with_text"
    return "data_visualization"


def view_object_ids(scene: SceneV3) -> list[str]:
    return [o.id for o in scene.objects if o.kind not in ("axes", "concept_card")]


def plot_marker_claims(view: View, scene: SceneV3) -> list[StructuredClaim]:
    """Verified point-on-curve claims for markers declared to lie on a curve."""
    if not isinstance(view, PlotView):
        return []
    prefix = scene.objects[0].id.rsplit("_axes", 1)[0] if scene.objects else ""
    by_expr: dict[str, list[str]] = {}
    for m in view.markers:
        if m.on_curve:
            by_expr.setdefault(m.on_curve, []).append(f"{prefix}_{m.id}")
    out = []
    for expr, ids in by_expr.items():
        curve = next((f"{prefix}_{c.id}" for c in view.curves if c.expr == expr), None)
        if curve:
            out.append(StructuredClaim(kind="point_on_function", expr=expr, object_ids=[curve, *ids], tolerance=1e-6))
    return out


def bars_claims(view: View, scene: SceneV3) -> list[StructuredClaim]:
    if isinstance(view, BarsView) and view.normalized:
        bid = next(o.id for o in scene.objects if o.kind == "bar_chart")
        return [StructuredClaim(kind="probability_normalization", object_ids=[bid], tolerance=1e-6)]
    return []


def frames_from_states(states: list[Any], param: list[float] | None = None) -> tuple[Any, ...]:
    """Helper: pair computed states with parameter values (defaults to iteration index)."""
    ps = param if param is not None else list(range(len(states)))
    return tuple((float(p), s) for p, s in zip(ps, states))


def padded_range(values: list[float], frac: float = 0.12, min_span: float = 1.0) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    span = max(hi - lo, min_span)
    mid = 0.5 * (lo + hi)
    lo, hi = min(lo, mid - span / 2), max(hi, mid + span / 2)
    pad = (hi - lo) * frac
    return (round(lo - pad, 6), round(hi + pad, 6))


__all__ = [
    "Beat", "Band", "Callout", "Curve", "Marker", "Segment", "Region", "Mover", "MovingVector", "Field", "PlotView",
    "HeatmapView", "MatrixView", "TableView", "BarsView", "NetworkView", "View", "VisualSpecError",
    "compile_view", "view_object_ids", "plot_marker_claims", "bars_claims", "frames_from_states",
    "padded_range", "field",
]
