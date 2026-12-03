"""Vectors, dot product, span, matmul, transforms, elimination, rank, and LU."""

from __future__ import annotations

import math
import numpy as np
from studio.advanced.capability import (
    Capability,
    Practice,
    Step,
    Teaching,
    all_close,
    close,
    fmt,
    holds,
    p_float,
    p_matrix,
    p_vector,
)
from studio.advanced.visuals import (
    Beat,
    HeatmapView,
    MatrixView,
    MovingVector,
    PlotView,
    Region,
    Segment,
    TableView,
)
from studio.mathcore import linalg as la
from studio.mathcore.reference import linalg_ref as ref
from studio.engineering_math.linear_algebra.common import (
    CAT,
    _mat_str,
    _vec,
    _square_range,
)


# ============================================================================ vectors


def _combo_compute(p):
    u, v, a, b = np.array(p["u"]), np.array(p["v"]), p["a"], p["b"]
    w = la.linear_combination([a, b], [u, v])
    return {"u": u, "v": v, "au": a * u, "bv": b * v, "w": w, "a": a, "b": b}


def _combo_oracle(p, e):
    return [all_close("sum_componentwise", e["w"], [p["a"] * p["u"][i] + p["b"] * p["v"][i] for i in range(2)],
                      method="component-wise arithmetic"),
            close("parallelogram_rule", math.hypot(*e["w"]) ** 2,
                  math.hypot(*e["au"]) ** 2 + math.hypot(*e["bv"]) ** 2 + 2 * float(np.dot(e["au"], e["bv"])),
                  method="law of cosines")]


def _combo_teach(p, e):
    au, bv, w = e["au"], e["bv"], e["w"]
    lim = _square_range([au, bv, w, p["u"], p["v"]])
    view = PlotView(
        title="Building a vector from two directions", x_range=lim, y_range=lim, equal_aspect=True,
        segments=(Segment("u", (0, 0), tuple(p["u"]), role="primary", label="u"),
                  Segment("v", (0, 0), tuple(p["v"]), role="secondary", label="v"),
                  Segment("au", (0, 0), tuple(au), role="primary", label="a·u"),
                  Segment("bv", tuple(au), tuple(w), role="secondary", label="b·v"),
                  Segment("w", (0, 0), tuple(w), role="highlight", label="w")),
        beats=(Beat(f"Start with u equal to {_vec(p['u'])} and v equal to {_vec(p['v'])}.", show=("u", "v")),
               Beat(f"Scaling u by {fmt(p['a'])} stretches it along its own line to {_vec(au)}.", show=("au",),
                    step=f"a·u = {_vec(au)}"),
               Beat(f"Scaling v by {fmt(p['b'])} gives {_vec(bv)}; place it tip to tail.", show=("bv",),
                    step=f"b·v = {_vec(bv)}"),
               Beat(f"The sum lands at {_vec(w)}: the vector w is a linear combination of u and v.", show=("w",),
                    step=f"w = {_vec(w)}")),
        panel_title="Linear combination", evidence=("au", "bv", "w"))
    return Teaching(
        hook="Every point of the plane can be reached by mixing just two arrows. How?",
        intuition="Scaling slides an arrow along its own line; adding chains arrows tip to tail.",
        steps=(Step("a·u scales every component of u by a", "Scalar multiplication multiplies each component."),
               Step("u + v adds component by component", "Vector addition adds matching components."),
               Step("w = a·u + b·v", "Together they form a linear combination.")),
        visuals=(view,),
        takeaway="Linear combinations are just scale-then-add, and geometrically tip-to-tail arrows.",
        misconception=("adding vectors means adding their lengths",
                       "lengths add only when the arrows point the same way; in general use components"),
        result_lines=(f"a·u + b·v = {_vec(w)}",),
        practice=(Practice(f"Compute {fmt(p['a'])}·u + {fmt(p['b'])}·v for u = {_vec(p['u'])}, v = {_vec(p['v'])}.",
                           _vec(w), "Scale each vector, then add components."),),
        application="Forces, velocities and feature vectors all combine this way.")


VECTORS = Capability(
    id="em.linear_algebra.linear_combinations", domain="engineering_math", category=CAT,
    title="Vector addition and scaling", summary="Scale and add 2D vectors; see the parallelogram rule.",
    objectives=("Add vectors component-wise", "Interpret scalar multiplication geometrically", "Form a linear combination"),
    topics=("Vector addition and scalar multiplication",),
    params=(p_vector("u", [2.0, 1.0], -5, 5, 2, 2, "First vector"), p_vector("v", [-1.0, 2.0], -5, 5, 2, 2, "Second vector"),
            p_float("a", 1.5, -3, 3, "Coefficient of u"), p_float("b", 1.0, -3, 3, "Coefficient of v")),
    examples=({"u": [2.0, 1.0], "v": [-1.0, 2.0], "a": 1.5, "b": 1.0}, {"u": [1.0, 0.0], "v": [0.5, 1.5], "a": -1.0, "b": 2.0},
              {"u": [3.0, -1.0], "v": [1.0, 1.0], "a": 0.5, "b": -1.5}),
    invalid_examples=({"u": [1.0, 2.0, 3.0]}, {"a": 9.0}),
    assumptions=("Vectors in the real plane",), limitations=("2D only for the geometric picture",),
    compute=_combo_compute, oracle=_combo_oracle, teach=_combo_teach,
    oracle_method="Component arithmetic and the law-of-cosines identity", result_kind="exact",
    difficulty="introductory", visual_family="vector_plot")


def _dot_compute(p):
    pr = la.projection(p["u"], p["v"])
    return {"dot": la.dot(p["u"], p["v"]), "coefficient": pr["coefficient"], "projection": pr["projection"],
            "residual": pr["residual"], "angle_deg": math.degrees(pr["angle_rad"]),
            "norm_u": float(np.linalg.norm(p["u"])), "norm_v": float(np.linalg.norm(p["v"]))}


def _dot_oracle(p, e):
    u, v = p["u"], p["v"]
    return [close("dot_by_components", e["dot"], u[0] * v[0] + u[1] * v[1], method="component sum"),
            close("dot_by_angle", e["dot"], e["norm_u"] * e["norm_v"] * math.cos(math.radians(e["angle_deg"])),
                  tol=1e-9, method="|u||v|cos θ"),
            close("residual_orthogonal", float(np.dot(e["residual"], v)), 0.0, tol=1e-10, method="(u − proj)·v = 0")]


def _dot_teach(p, e):
    u, v, pr = p["u"], p["v"], e["projection"]
    lim = _square_range([u, v, pr])
    view = PlotView(
        title="Projection is the shadow of u on v", x_range=lim, y_range=lim, equal_aspect=True,
        segments=(Segment("u", (0, 0), tuple(u), role="primary", label="u"),
                  Segment("v", (0, 0), tuple(v), role="secondary", label="v"),
                  Segment("drop", tuple(u), tuple(pr), role="tertiary", arrow=False, dashed=True),
                  Segment("proj", (0, 0), tuple(pr), role="highlight", label="proj")),
        beats=(Beat(f"Take u equal to {_vec(u)} and v equal to {_vec(v)}.", show=("u", "v")),
               Beat(f"Their dot product is {fmt(e['dot'])}: multiply matching components and add.",
                    step=f"u·v = {fmt(e['dot'])}"),
               Beat("Drop a perpendicular from the tip of u onto the line of v.", show=("drop",)),
               Beat(f"The foot of that perpendicular is the projection, {_vec(pr)}.", show=("proj",),
                    step=f"proj = (u·v / v·v) v = {_vec(pr)}"),
               Beat(f"The angle between them is about {fmt(e['angle_deg'], 3)} degrees.",
                    step=f"θ ≈ {fmt(e['angle_deg'], 3)}°")),
        panel_title="Dot product and projection", evidence=("dot", "projection"))
    return Teaching(
        hook="One number tells you how much two arrows agree. Which number?",
        intuition="Shine a light straight down onto v: the shadow of u is its projection, and the dot product measures it.",
        steps=(Step("u·v = u₁v₁ + u₂v₂", "Algebraically, multiply matching components and add."),
               Step("u·v = |u||v| cos θ", "Geometrically, it is the lengths times the cosine of the angle."),
               Step("proj_v u = (u·v / v·v) v", "Dividing by v·v turns that into the shadow vector.")),
        visuals=(view,),
        takeaway="The dot product measures alignment; projection keeps the aligned part and discards the perpendicular part.",
        misconception=("a negative dot product is an error", "it simply means the angle exceeds ninety degrees"),
        result_lines=(f"u·v = {fmt(e['dot'])}", f"projection = {_vec(pr)}"),
        practice=(Practice(f"Find u·v for u = {_vec(u)} and v = {_vec(v)}.", fmt(e["dot"]), "Multiply matching entries and add."),),
        application="Projections give least-squares fits, cosine similarity and work done by a force.")


DOT = Capability(
    id="em.linear_algebra.dot_projection", domain="engineering_math", category=CAT,
    title="Dot products and projections", summary="Compute a dot product two ways and project one vector onto another.",
    objectives=("Compute dot products", "Relate the dot product to angle", "Project onto a line"),
    topics=("Dot products and projections",),
    params=(p_vector("u", [3.0, 2.0], -5, 5, 2, 2, "Vector to project"), p_vector("v", [4.0, 1.0], -5, 5, 2, 2, "Direction vector")),
    examples=({"u": [3.0, 2.0], "v": [4.0, 1.0]}, {"u": [-2.0, 3.0], "v": [1.0, 1.0]}, {"u": [1.0, 4.0], "v": [3.0, -1.0]}),
    invalid_examples=({"v": [0.0, 0.0]}, {"u": [1.0]}),
    assumptions=("Standard Euclidean inner product",), limitations=("Planar picture",),
    compute=_dot_compute, oracle=_dot_oracle, teach=_dot_teach,
    oracle_method="Component sum, |u||v|cosθ identity, orthogonality of the residual", result_kind="exact",
    difficulty="introductory", prerequisites=("em.linear_algebra.linear_combinations",),
    cross_check=lambda p: _nonzero(p["v"], "v"), visual_family="vector_plot")


def _nonzero(v, name):
    if math.hypot(*v) < 1e-6:
        raise ValueError(f"{name} must be a nonzero vector")


# ============================================================================ spaces


def _span_compute(p):
    vecs = np.array(p["vectors"])
    ind = la.independence(vecs)
    basis = la.column_space_basis(vecs.T)
    return {"rank": ind["rank"], "independent": ind["independent"], "dimension": ind["dimension_of_span"],
            "dependency": ind["dependency"] if ind["dependency"] is not None else [], "basis": basis.T,
            "rref": la.rref(vecs.T).matrix}


def _span_oracle(p, e):
    vecs = np.array(p["vectors"])
    out = [holds("rank_exact", e["rank"] == ref.exact_rank(vecs.tolist()), f"engine {e['rank']} vs exact {ref.exact_rank(vecs.tolist())}", "exact rational rank")]
    if not e["independent"]:
        dep = np.array(e["dependency"])
        out.append(all_close("dependency_combination_is_zero", dep @ vecs, np.zeros(vecs.shape[1]), tol=1e-9,
                             method="nontrivial combination sums to zero"))
    return out


def _span_teach(p, e):
    vecs = p["vectors"]
    rows = tuple((f"v{i + 1}", *(fmt(x, 3) for x in v)) for i, v in enumerate(vecs))
    n = len(vecs[0])
    table = TableView(
        title="Are these vectors independent?", headers=("vector", *(f"x{j + 1}" for j in range(n))), rows=rows,
        beats=(Beat(f"Here are {len(vecs)} vectors in {n}-dimensional space."),
               Beat("Put them as columns and row-reduce to count pivots.", step="Row-reduce [v1 … vk]"),
               Beat(f"There are {e['rank']} pivots, so the span has dimension {e['dimension']}.",
                    step=f"rank = {e['rank']}"),
               Beat("Every column is a pivot column, so the vectors are independent and form a basis of their span."
                    if e["independent"] else
                    "Fewer pivots than vectors: at least one vector is a combination of the others.",
                    step="independent → basis" if e["independent"] else "dependent → drop redundant vectors")),
        panel_title="Span and dimension", evidence=("rank",))
    dep_line = ("independent: only the zero combination gives 0" if e["independent"] else
                "dependency: " + " + ".join(f"{fmt(c, 3)}·v{i + 1}" for i, c in enumerate(e["dependency"])) + " = 0")
    return Teaching(
        hook="Three arrows in space can still be flat. How do you tell?",
        intuition="Each genuinely new direction adds one dimension to what you can reach; a redundant one adds nothing.",
        steps=(Step("span = all combinations c1·v1 + … + ck·vk", "The span is everything you can build."),
               Step("independent ⇔ only c = 0 gives 0", "Independence means no vector is redundant."),
               Step("dimension = rank = number of pivots", "Row reduction counts the genuinely new directions.")),
        visuals=(table,),
        takeaway="Rank counts independent directions; a basis is a set with no redundancy that still spans.",
        misconception=("more vectors always means a bigger space", "redundant vectors leave the span unchanged"),
        result_lines=(f"rank = {e['rank']}", dep_line),
        practice=(Practice("What is the dimension of the span of these vectors?", str(e["dimension"]), "Count the pivots."),),
        application="Feature redundancy, degrees of freedom and controllability all reduce to rank.")


SPAN = Capability(
    id="em.linear_algebra.span_basis_dimension", domain="engineering_math", category=CAT,
    title="Span, independence, basis and dimension", summary="Decide independence by row reduction and find a basis.",
    objectives=("Define span and subspace", "Test linear independence", "Find a basis and the dimension"),
    topics=("Vector spaces and subspaces", "Linear independence, basis and dimension"),
    params=(p_matrix("vectors", [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]], -6, 6,
                     "Vectors as rows (2-4 vectors of length 2-4)", shape=None, max_size=4),),
    examples=({"vectors": [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 2.0]]},
              {"vectors": [[1.0, 2.0, 0.0], [0.0, 1.0, 3.0], [2.0, 0.0, 1.0]]},
              {"vectors": [[1.0, 2.0], [2.0, 4.0]]}),
    invalid_examples=({"vectors": [[1.0, 2.0, 3.0]]},),
    assumptions=("Real vector space R^n with n ≤ 4",), limitations=("Square sets of vectors only in this version",),
    compute=_span_compute, oracle=_span_oracle, teach=_span_teach,
    oracle_method="Exact rational rank (SymPy) and the explicit zero combination", result_kind="exact",
    difficulty="introductory", prerequisites=("em.linear_algebra.linear_combinations",), visual_family="table")


# ============================================================================ matrices as maps


def _matmul_compute(p):
    t = la.matmul_trace(p["A"], p["B"])
    return {"product": t["product"], "entries": [{"i": x["i"], "j": x["j"], "terms": x["terms"], "value": x["value"]}
                                                 for x in t["entries"]]}


def _matmul_oracle(p, e):
    a, b = np.array(p["A"]), np.array(p["B"])
    manual = [[sum(a[i, k] * b[k, j] for k in range(a.shape[1])) for j in range(b.shape[1])] for i in range(a.shape[0])]
    x = np.array([1.0, -2.0])[: b.shape[1]] if b.shape[1] <= 2 else np.ones(b.shape[1])
    return [all_close("triple_loop_product", e["product"], manual, method="explicit triple sum"),
            all_close("composition_of_maps", np.array(e["product"]) @ x, a @ (b @ x), method="(AB)x = A(Bx)")]


def _matmul_teach(p, e):
    prod = np.array(e["product"])
    n, m = prod.shape
    frames = []
    for k, ent in enumerate(e["entries"]):
        flat = [0.0] * (n * m)
        for prev in e["entries"][: k + 1]:
            flat[prev["i"] * m + prev["j"]] = prev["value"]
        frames.append((float(k + 1), tuple(flat), (ent["i"] * m + ent["j"],)))
    first = e["entries"][0]
    heat = HeatmapView(
        title="AB, one entry at a time", values=tuple(tuple(r) for r in prod), digits=2, diverging=True,
        row_labels=tuple(f"row {i + 1}" for i in range(n)), col_labels=tuple(f"col {j + 1}" for j in range(m)),
        frames=((0.0, tuple([0.0] * (n * m)), ()),) + tuple(frames),
        beats=(Beat("Each entry of the product pairs a row of A with a column of B."),
               Beat(f"Entry one-one is {' + '.join(fmt(x, 3) for x in first['terms'])}, which is {fmt(first['value'], 3)}.",
                    step=f"(AB)11 = {fmt(first['value'], 3)}", animate=("heatmap", 0, 1)),
               Beat("Repeat for every row and column pair until the grid is complete.",
                    animate=("heatmap", 1, len(frames)), step="all entries: row · column")),
        panel_title="Row times column", evidence=("product",))
    return Teaching(
        hook="Why is AB usually not equal to BA?",
        intuition="A matrix is a machine that moves space; multiplying matrices chains two machines, and order matters.",
        steps=(Step("(AB)ij = Σk Aik Bkj", "Each entry is a row of A dotted with a column of B."),
               Step("(AB)x = A(Bx)", "So AB means: first apply B, then apply A."),
               Step("inner sizes must match", "The columns of A must equal the rows of B.")),
        visuals=(heat, MatrixView(title="The product AB", rows=_mat_str(prod),
                                  beats=(Beat("Here is the finished product, entry by entry from the dot products."),),
                                  evidence=("product",))),
        takeaway="Matrix multiplication is composition of linear maps, computed as rows dotted with columns.",
        misconception=("matrix multiplication is entry-by-entry", "each entry is a whole dot product, and order matters"),
        result_lines=(f"(AB)11 = {fmt(first['value'], 3)}",),
        practice=(Practice("Compute entry (1,1) of AB.", fmt(first["value"], 3), "Dot row 1 of A with column 1 of B."),),
        application="Neural network layers, rotations in graphics and Markov transitions are all matrix products.")


MATMUL = Capability(
    id="em.linear_algebra.matrix_multiplication", domain="engineering_math", category=CAT,
    title="Matrix multiplication", summary="Build AB entry by entry and interpret it as composition.",
    objectives=("Compute products by row-column dot products", "Interpret AB as applying B then A"),
    topics=("Matrix multiplication",),
    params=(p_matrix("A", [[1.0, 2.0], [3.0, 4.0]], -6, 6, "Left matrix (square, up to 3x3)", max_size=3),
            p_matrix("B", [[0.0, 1.0], [1.0, -1.0]], -6, 6, "Right matrix (square, up to 3x3)", max_size=3)),
    examples=({"A": [[1.0, 2.0], [3.0, 4.0]], "B": [[0.0, 1.0], [1.0, -1.0]]},
              {"A": [[2.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 3.0, 1.0]], "B": [[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]]},
              {"A": [[0.5, -1.0], [2.0, 1.5]], "B": [[3.0, 1.0], [-2.0, 0.5]]}),
    invalid_examples=({"A": [[1.0, 2.0], [3.0, 4.0]], "B": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},),
    assumptions=("Square matrices of equal size",), limitations=("Up to 3x3 for legible animation",),
    compute=_matmul_compute, oracle=_matmul_oracle, teach=_matmul_teach,
    oracle_method="Explicit triple-sum product and the composition identity (AB)x = A(Bx)", result_kind="exact",
    difficulty="introductory", visual_family="heatmap",
    cross_check=lambda p: _same_shape(p["A"], p["B"]))


def _same_shape(a, b):
    if len(a) != len(b):
        raise ValueError("A and B must be the same size so that AB is defined")


def _transform_compute(p):
    a = np.array(p["A"])
    sq = la.unit_square_image(a)
    morph = la.interpolate_transform(a, 6)
    e1, e2 = a @ np.array([1.0, 0.0]), a @ np.array([0.0, 1.0])
    det = la.determinant(a)["determinant"]
    return {"image": sq["image"], "signed_area": sq["signed_area"], "determinant": det, "e1": e1, "e2": e2,
            "morph_e1": [m @ np.array([1.0, 0.0]) for m in morph], "morph_e2": [m @ np.array([0.0, 1.0]) for m in morph]}


def _transform_oracle(p, e):
    a = p["A"]
    return [close("area_equals_det", e["signed_area"], ref.leibniz_determinant(a), method="Leibniz determinant vs shoelace area"),
            all_close("columns_are_images", [e["e1"], e["e2"]], [[a[0][0], a[1][0]], [a[0][1], a[1][1]]],
                      method="columns of A are images of the basis vectors")]


def _transform_teach(p, e):
    img = [tuple(v) for v in e["image"]]
    lim = _square_range(img + [(1, 1)])
    det = e["determinant"]
    view = PlotView(
        title="Where the unit square goes", x_range=lim, y_range=lim, equal_aspect=True,
        regions=(Region("square", ((0, 0), (1, 0), (1, 1), (0, 1)), role="tertiary"),
                 Region("image", tuple(img), role="highlight")),
        vectors=(MovingVector("i_hat", tuple((float(k), tuple(v)) for k, v in enumerate(e["morph_e1"])), role="primary", label="A e1"),
                 MovingVector("j_hat", tuple((float(k), tuple(v)) for k, v in enumerate(e["morph_e2"])), role="secondary", label="A e2")),
        beats=(Beat("Start with the unit square and the two basis arrows.", show=("square", "i_hat", "j_hat")),
               Beat(f"Apply the matrix: the first basis arrow moves to {_vec(e['e1'])}.", animate=("i_hat", 0, 6),
                    step=f"A e1 = {_vec(e['e1'])}"),
               Beat(f"The second moves to {_vec(e['e2'])}; these are the columns of the matrix.", animate=("j_hat", 0, 6),
                    step=f"A e2 = {_vec(e['e2'])}"),
               Beat(f"The square becomes a parallelogram with signed area {fmt(det, 4)}, the determinant.", show=("image",),
                    step=f"det A = {fmt(det, 4)}")
               ) + ((Beat("The sign is negative, so orientation flips: the map includes a reflection."),) if det < 0 else
                    (Beat("Zero area means space is flattened onto a line: the matrix is not invertible."),) if abs(det) < 1e-9 else ()),
        panel_title="A as a map of the plane", evidence=("image", "determinant"))
    return Teaching(
        hook="A grid of four numbers can rotate, stretch, shear or flatten the whole plane.",
        intuition="Watch only where the two basis arrows land; everything else follows by linearity.",
        steps=(Step("A e1 = first column, A e2 = second column", "The columns record where the basis goes."),
               Step("A(x e1 + y e2) = x A e1 + y A e2", "Linearity moves every other point."),
               Step("det A = signed area of the image of the unit square", "The determinant is the area scale factor.")),
        visuals=(view,),
        takeaway="Read a 2x2 matrix through its columns; the determinant is how much it scales area, with a sign for orientation.",
        misconception=("the determinant is just a formula ad − bc", "it is the signed area scaling of the transformation"),
        result_lines=(f"det A = {fmt(det, 4)}", f"A e1 = {_vec(e['e1'])}, A e2 = {_vec(e['e2'])}"),
        practice=(Practice("By what factor does this matrix scale areas?", fmt(abs(det), 4), "Take the absolute determinant."),),
        application="Computer graphics, strain in materials and Jacobians in change of variables.")


TRANSFORM = Capability(
    id="em.linear_algebra.transformations_determinant", domain="engineering_math", category=CAT,
    title="Matrix transformations and the determinant",
    summary="Animate a 2x2 map on the unit square and read the determinant as signed area.",
    objectives=("Read a matrix through its columns", "Interpret the determinant as signed area", "Detect singular maps"),
    topics=("Matrix transformations", "Determinants and geometric interpretation"),
    params=(p_matrix("A", [[2.0, 1.0], [0.5, 1.5]], -3, 3, "2x2 matrix", shape=(2, 2)),),
    examples=({"A": [[2.0, 1.0], [0.5, 1.5]]}, {"A": [[0.0, -1.0], [1.0, 0.0]]}, {"A": [[1.0, 2.0], [2.0, 1.0]]},
              {"A": [[1.0, 2.0], [0.5, 1.0]]}),
    invalid_examples=({"A": [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.0, 0.0, 1.0]]}, {"A": [[9.0, 0.0], [0.0, 1.0]]}),
    assumptions=("Linear maps of the plane",), limitations=("2x2 picture; larger determinants are computed in elimination lessons",),
    compute=_transform_compute, oracle=_transform_oracle, teach=_transform_teach,
    oracle_method="Leibniz determinant vs shoelace area of the image; column identity", result_kind="exact",
    difficulty="introductory", prerequisites=("em.linear_algebra.matrix_multiplication",), visual_family="transform_plot")


# ============================================================================ elimination


def _elim_compute(p):
    s = la.solve_linear_system(p["A"], p["b"])
    ops = [{"op": op.describe(), "matrix": op.matrix} for op in s["ops"]]
    return {"status": s["status"], "solution": s["solution"] if s["solution"] is not None else [],
            "rank": s["rank"], "rref": s["rref"], "free_variables": s["free_variables"], "ops": ops[:12],
            "op_count": len(ops)}


def _elim_oracle(p, e):
    out = []
    exact = ref.exact_solve(p["A"], p["b"])
    if e["status"] == "unique":
        out.append(all_close("matches_exact_solution", e["solution"], exact, tol=1e-9, method="exact rational LU (SymPy)"))
        out.append(all_close("residual_zero", np.array(p["A"]) @ np.array(e["solution"]), p["b"], tol=1e-9, method="Ax − b"))
    else:
        out.append(holds("not_unique_exactly", exact is None, "exact determinant is zero", "exact determinant"))
        aug = [list(r) + [bi] for r, bi in zip(p["A"], p["b"])]
        consistent = ref.exact_rank(aug) == ref.exact_rank(p["A"])
        out.append(holds("consistency_by_rank", consistent == (e["status"] == "infinite"),
                         f"rank[A|b] {'=' if consistent else '>'} rank A", "Rouché–Capelli rank test"))
    return out


def _elim_teach(p, e):
    n = len(p["A"])
    heads = tuple(f"x{j + 1}" for j in range(n)) + ("b",)
    aug = tuple(tuple(fmt(v, 3) for v in (*row, bi)) for row, bi in zip(p["A"], p["b"]))
    final = tuple(tuple(fmt(v, 3) for v in row) for row in e["rref"])
    ops = e["ops"]
    beats = [Beat("Write the system as an augmented matrix: coefficients, then the right-hand side.")]
    for op in ops[:4]:
        beats.append(Beat(f"Row operation: {op['op'].replace('←', 'becomes')}.", step=op["op"]))
    if e["op_count"] > 4:
        beats.append(Beat(f"Continue the same way; {e['op_count']} row operations in total.", step="… continue to RREF"))
    verdict = {"unique": "Every column has a pivot, so there is exactly one solution: "
               + ", ".join(f"x{j + 1} equals {fmt(v, 4)}" for j, v in enumerate(e["solution"])) + ".",
               "infinite": f"Variable {', '.join(f'x{j + 1}' for j in e['free_variables'])} has no pivot: it is free, so infinitely many solutions.",
               "inconsistent": "A row reads zero equals a nonzero number: the system has no solution."}[e["status"]]
    t1 = TableView(title="Augmented matrix [A | b]", headers=heads, rows=aug, beats=tuple(beats),
                   panel_title="Row operations", evidence=("ops",))
    t2 = TableView(title="Reduced row echelon form", headers=heads, rows=final,
                   beats=(Beat("After elimination the matrix is in reduced row echelon form."),
                          Beat(verdict, step=e["status"] + " solution" if e["status"] != "inconsistent" else "no solution")),
                   panel_title="Read off the answer", evidence=("rref", "solution"))
    ans = _vec(e["solution"]) if e["status"] == "unique" else e["status"]
    return Teaching(
        hook="Three equations, three unknowns: is there one answer, none, or infinitely many?",
        intuition="Row operations never change the solution set; they just rewrite the equations until the answer is visible.",
        steps=(Step("swap rows, scale a row, add a multiple of a row", "Only three moves are allowed."),
               Step("pivot = first nonzero entry of a row", "Each pivot pins down one variable."),
               Step("no pivot in a column → free variable", "Missing pivots create families of solutions.")),
        visuals=(t1, t2),
        takeaway="Gaussian elimination classifies and solves any linear system by counting and using pivots.",
        misconception=("n equations in n unknowns always have exactly one solution",
                       "dependent equations give infinitely many or none; pivots decide"),
        result_lines=(f"status: {e['status']}", f"rank A = {e['rank']}"),
        practice=(Practice("How many solutions does this system have?",
                           {"unique": "exactly one", "infinite": "infinitely many", "inconsistent": "none"}[e["status"]],
                           "Compare pivots in A and in [A | b]."),
                  Practice("State the solution vector.", ans, "Read it from the reduced form.")),
        application="Circuit analysis, structural statics and balancing chemical equations are linear systems.")


ELIM = Capability(
    id="em.linear_algebra.gaussian_elimination", domain="engineering_math", category=CAT,
    title="Gaussian elimination and linear systems",
    summary="Row-reduce an augmented matrix and classify the solution set.",
    objectives=("Perform elementary row operations", "Reach reduced row echelon form", "Classify unique/infinite/no solutions"),
    topics=("Systems of linear equations", "Gaussian elimination"),
    params=(p_matrix("A", [[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]], -9, 9, "Coefficient matrix (2x2 to 4x4)", max_size=4),
            p_vector("b", [8.0, -11.0, -3.0], -20, 20, 2, 4, "Right-hand side")),
    examples=({"A": [[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]], "b": [8.0, -11.0, -3.0]},
              {"A": [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]], "b": [1.0, 2.0, 0.0]},
              {"A": [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]], "b": [1.0, 3.0, 0.0]},
              {"A": [[3.0, 2.0], [1.0, -1.0]], "b": [7.0, -1.0]}),
    invalid_examples=({"A": [[1.0, 2.0], [3.0, 4.0]], "b": [1.0, 2.0, 3.0]},),
    assumptions=("Square real systems up to 4x4", "Exact classification uses a pivot tolerance of 1e-12"),
    limitations=("Floating-point pivots; exact classification is cross-checked in rational arithmetic",),
    compute=_elim_compute, oracle=_elim_oracle, teach=_elim_teach,
    oracle_method="Exact rational solve (SymPy) and the Rouché–Capelli rank test", result_kind="exact",
    difficulty="introductory", visual_family="table",
    cross_check=lambda p: _len_match(p["A"], p["b"]))


def _len_match(a, b):
    if len(a) != len(b):
        raise ValueError("b must have one entry per row of A")


def _rank_compute(p):
    a = np.array(p["A"])
    ns = la.null_space(a)
    return {"rank": la.rank(a), "nullity": int(ns.shape[1]), "null_basis": ns.T, "rref": la.rref(a).matrix,
            "pivots": la.rref(a).pivots, "columns": a.shape[1]}


def _rank_oracle(p, e):
    a = np.array(p["A"])
    out = [holds("rank_exact", e["rank"] == ref.exact_rank(p["A"]), f"{e['rank']} vs {ref.exact_rank(p['A'])}", "exact rational rank"),
           holds("rank_nullity", e["rank"] + e["nullity"] == e["columns"], "rank + nullity = number of columns", "rank–nullity theorem")]
    if e["nullity"]:
        out.append(all_close("null_vectors_map_to_zero", a @ np.array(e["null_basis"]).T, np.zeros((a.shape[0], e["nullity"])),
                             tol=1e-9, method="A n = 0"))
    return out


def _rank_teach(p, e):
    heads = tuple(f"c{j + 1}" for j in range(e["columns"]))
    rows = tuple(tuple(fmt(v, 3) for v in r) for r in e["rref"])
    beats = [Beat("Row-reduce the matrix; the pivot columns carry independent information."),
             Beat(f"There are {e['rank']} pivots, so the rank is {e['rank']}.", step=f"rank = {e['rank']}"),
             Beat(f"With {e['columns']} columns, {e['nullity']} direction{'s' if e['nullity'] != 1 else ''} must be sent to zero.",
                  step=f"nullity = {e['columns']} − {e['rank']} = {e['nullity']}")]
    if e["nullity"]:
        beats.append(Beat(f"One such direction is {_vec(e['null_basis'][0])}: the matrix crushes it to the zero vector.",
                          step=f"null vector {_vec(e['null_basis'][0])}"))
    return Teaching(
        hook="A matrix can silently destroy information. How much?",
        intuition="Rank counts the directions that survive; the null space collects the ones flattened to zero.",
        steps=(Step("rank = number of pivots", "Rank is the dimension of the column space."),
               Step("null space = {x : Ax = 0}", "The null space is everything mapped to zero."),
               Step("rank + nullity = number of columns", "Together they account for every input direction.")),
        visuals=(TableView(title="Reduced row echelon form", headers=heads, rows=rows, beats=tuple(beats),
                           panel_title="Rank–nullity", evidence=("rank", "nullity")),),
        takeaway="Every input direction either survives (rank) or is annihilated (nullity); the counts always add to n.",
        misconception=("a nonzero matrix has a trivial null space", "nonzero matrices can still send whole directions to zero"),
        result_lines=(f"rank = {e['rank']}", f"nullity = {e['nullity']}"),
        practice=(Practice("What is the nullity?", str(e["nullity"]), "Columns minus rank."),),
        application="Underdetermined sensor systems and redundant constraints are diagnosed by rank and null space.")


RANK = Capability(
    id="em.linear_algebra.rank_null_space", domain="engineering_math", category=CAT,
    title="Rank and null space", summary="Find rank, nullity and a null-space basis; verify rank–nullity.",
    objectives=("Compute rank from pivots", "Find a null-space basis", "Apply the rank–nullity theorem"),
    topics=("Rank and null space",),
    params=(p_matrix("A", [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]], -9, 9, "Square matrix up to 4x4", max_size=4),),
    examples=({"A": [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]]}, {"A": [[1.0, 1.0], [2.0, 2.0]]},
              {"A": [[1.0, 0.0, 2.0, 1.0], [0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 3.0, 2.0], [2.0, 1.0, 5.0, 3.0]]}),
    invalid_examples=({"A": [[1.0]]},),
    assumptions=("Real square matrices",), limitations=("Numerical rank uses a relative singular-value tolerance",),
    compute=_rank_compute, oracle=_rank_oracle, teach=_rank_teach,
    oracle_method="Exact rational rank, rank–nullity count and A·n = 0", result_kind="exact",
    difficulty="intermediate", prerequisites=("em.linear_algebra.gaussian_elimination",), visual_family="table")


def _lu_compute(p):
    r = la.lu_decompose(p["A"])
    det = la.determinant(p["A"])
    return {"P": r.P, "L": r.L, "U": r.U, "stages": r.stages, "swaps": r.swaps, "determinant": det["determinant"]}


def _lu_oracle(p, e):
    a, P, L, U = (np.array(x) for x in (p["A"], e["P"], e["L"], e["U"]))
    return [all_close("PA_equals_LU", P @ a, L @ U, tol=1e-10, method="direct reconstruction"),
            holds("triangular", bool(np.allclose(np.tril(L), L) and np.allclose(np.triu(U), U)), "L lower, U upper", "structure"),
            close("det_from_pivots", e["determinant"], ref.leibniz_determinant(p["A"]), tol=1e-9, method="Leibniz formula")]


def _lu_teach(p, e):
    U = np.array(e["U"])
    n = U.shape[0]
    frames = tuple((float(k), tuple(np.array(s).reshape(-1)), ()) for k, s in enumerate(e["stages"]))
    heat = HeatmapView(
        title="Eliminating below the diagonal", values=tuple(tuple(r) for r in np.array(e["stages"][0])), diverging=True,
        frames=frames,
        beats=(Beat("Start from the matrix itself."),
               Beat("Each elimination step subtracts multiples of the pivot row, zeroing one column below the diagonal.",
                    animate=("heatmap", 0, len(frames) - 1), step="U: upper triangular"),
               Beat("The multipliers used are stored in L, below its unit diagonal.", step="L: multipliers"),
               Beat(f"Multiplying the pivots of U, with {e['swaps']} row swap{'s' if e['swaps'] != 1 else ''}, gives the determinant {fmt(e['determinant'], 4)}.",
                    step=f"det A = {fmt(e['determinant'], 4)}")),
        panel_title="PA = LU", evidence=("U", "L"))
    return Teaching(
        hook="Solving with the same matrix a thousand times? Do the hard work once.",
        intuition="Elimination is a recipe; LU just writes the recipe down so it can be replayed on any right-hand side.",
        steps=(Step("PA = LU", "Row swaps go in P, multipliers in L, the result in U."),
               Step("solve Ly = Pb, then Ux = y", "Two triangular solves replace a full elimination."),
               Step("det A = (−1)^swaps · Π Uii", "The pivots also give the determinant.")),
        visuals=(heat, MatrixView(title="U (upper triangular)", rows=_mat_str(U),
                                  beats=(Beat("Here is the final upper triangular factor."),), evidence=("U",))),
        takeaway="LU factorization stores Gaussian elimination so repeated solves cost only two triangular substitutions.",
        misconception=("LU always exists without row swaps", "a zero pivot forces a swap; partial pivoting also improves accuracy"),
        result_lines=(f"det A = {fmt(e['determinant'], 4)}", f"row swaps = {e['swaps']}"),
        practice=(Practice("What is det A from the pivots?", fmt(e["determinant"], 4), "Multiply the diagonal of U, flip sign per swap."),),
        application="Circuit simulators and finite-element codes factor once and solve many times.")


LU = Capability(
    id="em.linear_algebra.lu_decomposition", domain="engineering_math", category=CAT,
    title="LU decomposition", summary="Record elimination as PA = LU and reuse it.",
    objectives=("Factor PA = LU with partial pivoting", "Solve by forward and back substitution", "Read det from pivots"),
    topics=("LU decomposition",),
    params=(p_matrix("A", [[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 7.0, 2.0]], -9, 9, "Invertible square matrix up to 4x4", max_size=4),),
    examples=({"A": [[2.0, 1.0, 1.0], [4.0, -6.0, 0.0], [-2.0, 7.0, 2.0]]}, {"A": [[0.0, 2.0], [3.0, 1.0]]},
              {"A": [[4.0, 3.0, 2.0, 1.0], [3.0, 4.0, 3.0, 2.0], [2.0, 3.0, 4.0, 3.0], [1.0, 2.0, 3.0, 4.0]]}),
    invalid_examples=({"A": [[1.0, 2.0], [2.0, 4.0]]},),
    assumptions=("Invertible square matrix",), limitations=("Singular matrices are rejected",),
    compute=_lu_compute, oracle=_lu_oracle, teach=_lu_teach,
    oracle_method="Reconstruction PA = LU and the Leibniz determinant", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.linear_algebra.gaussian_elimination",), visual_family="heatmap",
    cross_check=lambda p: la.lu_decompose(p["A"]) and None)
