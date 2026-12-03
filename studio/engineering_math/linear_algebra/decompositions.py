"""Eigenvalues, diagonalization, orthogonalization, QR, SVD, pseudoinverse, quadratic forms, and conditioning."""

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
    p_int,
    p_matrix,
    p_vector,
)
from studio.advanced.visuals import (
    Beat,
    Curve,
    MatrixView,
    MovingVector,
    PlotView,
    Region,
    Segment,
    TableView,
    padded_range,
)
from studio.mathcore import linalg as la
from studio.mathcore.reference import linalg_ref as ref
from studio.engineering_math.linear_algebra.common import (
    CAT,
    _mat_str,
    _vec,
    _square_range,
)


# ============================================================================ eigen


def _eig_compute(p):
    e = la.eigen(p["A"])
    if not e.real:
        raise ValueError("this lesson needs real eigenvalues; complex ones are covered in complex analysis")
    pi = la.power_iteration(p["A"], p["start"], iterations=p["iterations"])
    a = np.array(p["A"])
    return {"eigenvalues": e.values, "eigenvectors": e.vectors.T, "images": (a @ e.vectors).T,
            "iterates": pi["iterates"], "rayleigh": pi["rayleigh"], "estimate": pi["estimate"],
            "trace": float(np.trace(a)), "det": la.determinant(a)["determinant"]}


def _eig_oracle(p, e):
    want = sorted((z.real for z in ref.characteristic_eigenvalues(p["A"])), reverse=True)
    a = np.array(p["A"])
    res = max(float(np.linalg.norm(a @ np.array(v) - lam * np.array(v))) for v, lam in zip(e["eigenvectors"], e["eigenvalues"]))
    return [all_close("eigenvalues_vs_characteristic_polynomial", e["eigenvalues"], want, tol=1e-8,
                      method="roots of det(λI − A) in exact arithmetic"),
            holds("eigen_residual", res < 1e-9, f"max ‖Av − λv‖ = {res:.2e}", "direct residual"),
            close("power_iteration_dominant", e["estimate"], max(want, key=abs), tol=1e-4, method="Rayleigh quotient vs exact")]


def _eig_teach(p, e):
    lam, vecs, iters = e["eigenvalues"], e["eigenvectors"], e["iterates"]
    r = 1.0
    lim = (-1.6, 1.6)
    dom = int(np.argmax(np.abs(lam)))
    lines = tuple(Segment(f"line_{k}", tuple(-1.5 * np.array(v)), tuple(1.5 * np.array(v)), role="tertiary", arrow=False, dashed=True)
                  for k, v in enumerate(vecs))
    mv = MovingVector("x", tuple((float(k), tuple(r * np.array(x))) for k, x in enumerate(iters)), role="highlight", label="x_k")
    n = len(iters) - 1
    view = PlotView(
        title="Repeated multiplication finds the dominant direction", x_range=lim, y_range=lim, equal_aspect=True,
        segments=lines, vectors=(mv,),
        beats=(Beat("Most vectors change direction when the matrix acts on them.", show=("x",)),
               Beat("The dashed lines are the eigen-directions, where the matrix only stretches.", show=tuple(l.id for l in lines),
                    step=f"λ = {', '.join(fmt(v, 4) for v in lam)}"),
               Beat(f"Multiply by A and renormalize, {n} times: the arrow swings onto the dominant line.",
                    animate=("x", 0, n), step="x_k+1 = A x_k / ‖A x_k‖"),
               Beat(f"The stretch factor it settles on is about {fmt(e['estimate'], 4)}, the largest eigenvalue in size.",
                    step=f"Rayleigh → {fmt(e['estimate'], 4)}")),
        panel_title="Av = λv", evidence=("eigenvalues", "iterates"))
    tbl = TableView(title="Checking Av = λv", headers=("λ", "v", "A v", "λ v"),
                    rows=tuple((fmt(l, 4), _vec(v), _vec(av), _vec(l * np.array(v))) for l, v, av in zip(lam, vecs, e["images"])),
                    beats=(Beat("For each eigenvector, A times v equals lambda times v, component by component."),
                           Beat(f"The eigenvalues sum to the trace, {fmt(e['trace'], 4)}, and multiply to the determinant, {fmt(e['det'], 4)}.",
                                step=f"Σλ = {fmt(e['trace'], 4)}, Πλ = {fmt(e['det'], 4)}")),
                    panel_title="Verification", evidence=("images",))
    return Teaching(
        hook="Some directions survive a matrix untouched except for stretching. Find them, and the matrix becomes simple.",
        intuition="Multiply any arrow by the matrix again and again: the strongest stretch wins and pulls it onto its line.",
        steps=(Step("A v = λ v, v ≠ 0", "An eigenvector keeps its direction; lambda is the stretch."),
               Step("det(A − λI) = 0", "Nonzero solutions exist exactly when A − λI is singular."),
               Step(f"λ² − {fmt(e['trace'], 4)}λ + {fmt(e['det'], 4)} = 0" if len(lam) == 2 else "characteristic polynomial of degree n",
                    "That gives the characteristic polynomial; its roots are the eigenvalues.")),
        visuals=(view, tbl),
        takeaway="Eigenvectors are the directions a matrix only stretches; power iteration finds the dominant one by repetition.",
        misconception=("every matrix has real eigenvectors", "rotations, for example, have complex eigenvalues and no real eigen-directions"),
        result_lines=("λ = " + ", ".join(fmt(v, 4) for v in lam), f"dominant ≈ {fmt(e['estimate'], 4)}"),
        practice=(Practice("Which eigenvalue does power iteration converge to?", fmt(lam[dom], 4), "The one largest in absolute value."),),
        application="PageRank, vibration modes and principal components are eigenvector problems.")


EIGEN = Capability(
    id="em.linear_algebra.eigenvectors_power_iteration", domain="engineering_math", category=CAT,
    title="Eigenvalues and eigenvectors", summary="Find eigen-directions and watch power iteration converge.",
    objectives=("Interpret Av = λv", "Form the characteristic polynomial", "Explain power iteration"),
    topics=("Eigenvalues and eigenvectors",),
    params=(p_matrix("A", [[2.0, 1.0], [1.0, 3.0]], -5, 5, "2x2 matrix with real eigenvalues", shape=(2, 2)),
            p_vector("start", [1.0, 0.0], -2, 2, 2, 2, "Start vector for power iteration"),
            p_int("iterations", 10, 3, 30, "Power-iteration steps")),
    examples=({"A": [[2.0, 1.0], [1.0, 3.0]], "start": [1.0, 0.0], "iterations": 10},
              {"A": [[4.0, 1.0], [2.0, 3.0]], "start": [0.0, 1.0], "iterations": 12},
              {"A": [[1.0, 2.0], [2.0, -2.0]], "start": [1.0, 1.0], "iterations": 20}),
    invalid_examples=({"A": [[0.0, -1.0], [1.0, 0.0]]}, {"iterations": 0}),
    assumptions=("Real distinct eigenvalues with a strictly dominant one",),
    limitations=("Complex eigenvalues are taught in complex analysis; defective matrices are rejected",),
    compute=_eig_compute, oracle=_eig_oracle, teach=_eig_teach,
    oracle_method="Exact characteristic-polynomial roots, Av−λv residual, Rayleigh vs exact dominant value",
    result_kind="numerical", difficulty="intermediate", prerequisites=("em.linear_algebra.transformations_determinant",),
    cross_check=lambda p: _dominance(p["A"], p["start"]), visual_family="vector_plot")


def _dominance(a, start):
    vals = ref.characteristic_eigenvalues(a)
    if any(abs(z.imag) > 1e-12 for z in vals):
        raise ValueError("matrix has complex eigenvalues")
    mags = sorted((abs(z.real) for z in vals), reverse=True)
    if mags[1] > 0.95 * mags[0]:
        raise ValueError("eigenvalues are too close in size for power iteration to converge visibly")
    if math.hypot(*start) < 1e-6:
        raise ValueError("start vector must be nonzero")


def _diag_compute(p):
    d = la.diagonalize(p["A"])
    k = p["power"]
    Ak = d["V"] @ np.diag(d["eigenvalues"] ** k) @ d["V_inv"]
    return {"V": d["V"], "D": d["D"], "V_inv": d["V_inv"], "eigenvalues": d["eigenvalues"], "power": k, "A_power": Ak,
            "orthogonal": d["orthogonal"], "condition_of_V": d["condition_of_V"]}


def _diag_oracle(p, e):
    a = np.array(p["A"])
    return [all_close("reconstruction", np.array(e["V"]) @ np.array(e["D"]) @ np.array(e["V_inv"]), a, tol=1e-9, method="V D V⁻¹ = A"),
            all_close("power_by_repeated_product", e["A_power"], np.linalg.matrix_power(a, p["power"]), tol=1e-7,
                      method="repeated multiplication"),
            all_close("eigenvalues_exact", sorted(e["eigenvalues"]), sorted(z.real for z in ref.characteristic_eigenvalues(p["A"])),
                      tol=1e-8, method="characteristic polynomial")]


def _diag_teach(p, e):
    k = p["power"]
    beats = (Beat("Change to the eigenvector basis and the matrix becomes diagonal."),
             Beat("V holds the eigenvectors as columns; D holds the eigenvalues.", step="A = V D V⁻¹"),
             Beat(f"Then A to the power {k} only needs each eigenvalue to the power {k}.", step=f"Aᵏ = V Dᵏ V⁻¹, k = {k}"),
             Beat("Directions with eigenvalues above one in size grow; those below one shrink away.",
                  step="λ = " + ", ".join(fmt(v, 4) for v in e["eigenvalues"])))
    return Teaching(
        hook="How do you raise a matrix to the fiftieth power without fifty multiplications?",
        intuition="In the right coordinates the matrix just scales each axis; powers then scale each axis repeatedly.",
        steps=(Step("A V = V D", "Stacking Av = λv for every eigenvector gives AV = VD."),
               Step("A = V D V⁻¹ (needs n independent eigenvectors)", "If V is invertible, A is diagonalizable."),
               Step("Aᵏ = V Dᵏ V⁻¹", "Powers telescope because V⁻¹V = I.")),
        visuals=(MatrixView(title="D = diagonal of eigenvalues", rows=_mat_str(e["D"]), beats=beats, panel_title="Eigen-decomposition",
                            evidence=("D",)),
                 MatrixView(title=f"A^{k} from the decomposition", rows=_mat_str(e["A_power"]),
                            beats=(Beat(f"Here is A to the power {k}, rebuilt from V, D to the {k}, and V inverse."),),
                            evidence=("A_power",))),
        takeaway="Diagonalization turns matrix powers and dynamics into independent scalar problems along eigenvectors.",
        misconception=("every square matrix is diagonalizable", "defective matrices lack enough independent eigenvectors"),
        result_lines=("eigenvalues " + ", ".join(fmt(v, 4) for v in e["eigenvalues"]),),
        practice=(Practice(f"Which eigenvalue dominates A^{k} for large k?", fmt(max(e["eigenvalues"], key=abs), 4),
                           "The one with largest magnitude."),),
        application="Population models, Markov chains and decoupling vibration modes use diagonalization.")


DIAG = Capability(
    id="em.linear_algebra.diagonalization", domain="engineering_math", category=CAT,
    title="Eigen-decomposition and diagonalization", summary="Write A = VDV⁻¹ and compute powers cheaply.",
    objectives=("Assemble V and D", "Decide diagonalizability", "Compute matrix powers via eigenvalues"),
    topics=("Eigenvalue decomposition", "Diagonalization"),
    params=(p_matrix("A", [[0.8, 0.3], [0.2, 0.7]], -4, 4, "Diagonalizable matrix up to 3x3", max_size=3),
            p_int("power", 5, 2, 20, "Exponent k")),
    examples=({"A": [[0.8, 0.3], [0.2, 0.7]], "power": 5}, {"A": [[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.0, 1.0, 1.0]], "power": 4},
              {"A": [[1.0, 2.0], [2.0, 1.0]], "power": 3}),
    invalid_examples=({"A": [[1.0, 1.0], [0.0, 1.0]]}, {"power": 1}),
    assumptions=("Real eigenvalues and an invertible eigenvector matrix",),
    limitations=("Defective and complex cases are rejected with an explanation",),
    compute=_diag_compute, oracle=_diag_oracle, teach=_diag_teach,
    oracle_method="Reconstruction, repeated multiplication and exact eigenvalues", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.linear_algebra.eigenvectors_power_iteration",), visual_family="matrix",
    cross_check=lambda p: la.diagonalize(p["A"]) and None)


# ============================================================================ orthogonality


def _orth_compute(p):
    th = math.radians(p["angle_deg"])
    q = la.rotation_2d(th) if p["kind_reflect"] < 0.5 else la.reflection_2d(th)
    pts = np.array(p["points"])
    img = la.transform_points(q, pts)
    return {"Q": q, "image": img, "lengths_before": np.linalg.norm(pts, axis=1), "lengths_after": np.linalg.norm(img, axis=1),
            "det": la.determinant(q)["determinant"], "is_orthogonal": la.is_orthogonal(q),
            "morph": [la.transform_points(m, pts) for m in la.interpolate_transform(q, 6)] if p["kind_reflect"] >= 0.5 else
            [la.transform_points(la.rotation_2d(th * s / 6), pts) for s in range(7)]}


def _orth_oracle(p, e):
    q = np.array(e["Q"])
    return [all_close("QtQ_identity", q.T @ q, np.eye(2), tol=1e-12, method="QᵀQ = I"),
            all_close("lengths_preserved", e["lengths_after"], e["lengths_before"], tol=1e-12, method="‖Qx‖ = ‖x‖"),
            close("det_is_pm_one", abs(ref.leibniz_determinant(q.tolist())), 1.0, tol=1e-12, method="Leibniz determinant")]


def _orth_teach(p, e):
    pts = [tuple(x) for x in p["points"]]
    lim = _square_range(pts)
    kind = "reflection" if p["kind_reflect"] >= 0.5 else "rotation"
    morph = e["morph"]
    vec = MovingVector("p", tuple((float(k), tuple(m[0])) for k, m in enumerate(morph)), role="highlight", label="Q p")
    view = PlotView(
        title=f"An orthogonal {kind} keeps every length", x_range=lim, y_range=lim, equal_aspect=True,
        regions=(Region("shape", tuple(pts), role="tertiary"), Region("moved", tuple(tuple(x) for x in e["image"]), role="primary")),
        vectors=(vec,),
        beats=(Beat("Here is a shape and one of its corner points.", show=("shape", "p")),
               Beat(f"Apply the {kind} by {fmt(p['angle_deg'], 3)} degrees.", animate=("p", 0, len(morph) - 1), show=("moved",),
                    step=f"det Q = {fmt(e['det'], 3)}"),
               Beat("Every length is unchanged: Q transpose times Q is the identity.", step="QᵀQ = I ⇒ ‖Qx‖ = ‖x‖"),
               Beat("A determinant of minus one means a reflection; plus one means a rotation.",
                    step="reflection" if e["det"] < 0 else "rotation")),
        panel_title="Orthogonal matrix", evidence=("Q", "image"))
    return Teaching(
        hook="Which matrices move things without ever distorting them?",
        intuition="Rigid motions about the origin keep lengths and angles; their columns stay perpendicular unit arrows.",
        steps=(Step("QᵀQ = I", "Orthogonal means the columns are orthonormal."),
               Step("‖Qx‖² = xᵀQᵀQx = ‖x‖²", "So lengths, and hence angles, are preserved."),
               Step("det Q = ±1", "Plus one is a rotation, minus one a reflection.")),
        visuals=(view,),
        takeaway="Orthogonal transformations are exactly the length-preserving linear maps: rotations and reflections.",
        misconception=("any matrix with determinant one preserves lengths", "shears have determinant one but distort lengths"),
        result_lines=(f"det Q = {fmt(e['det'], 3)}",),
        practice=(Practice("Is this map a rotation or a reflection?", kind, "Check the sign of the determinant."),),
        application="Camera rotations, QR algorithms and numerically stable least squares rely on orthogonal matrices.")


ORTH = Capability(
    id="em.linear_algebra.orthogonal_transformations", domain="engineering_math", category=CAT,
    title="Orthogonal transformations", summary="Rotations and reflections preserve lengths: QᵀQ = I.",
    objectives=("Recognize orthogonal matrices", "Prove length preservation", "Distinguish rotation from reflection"),
    topics=("Orthogonal transformations",),
    params=(p_float("angle_deg", 50.0, -180, 180, "Rotation angle, or reflection line angle", unit="degrees"),
            p_float("kind_reflect", 0.0, 0, 1, "0 = rotation, 1 = reflection"),
            p_matrix("points", [[1.0, 0.0], [2.0, 0.5], [1.5, 1.5]], -3, 3, "Triangle vertices", shape=(3, 2))),
    examples=({"angle_deg": 50.0, "kind_reflect": 0.0, "points": [[1.0, 0.0], [2.0, 0.5], [1.5, 1.5]]},
              {"angle_deg": 30.0, "kind_reflect": 1.0, "points": [[1.0, 0.2], [2.0, 0.5], [1.2, 1.4]]},
              {"angle_deg": -120.0, "kind_reflect": 0.0, "points": [[0.5, 0.5], [2.0, 0.0], [1.0, 2.0]]}),
    invalid_examples=({"angle_deg": 400.0},),
    assumptions=("Planar orthogonal maps about the origin",), limitations=("2D only",),
    compute=_orth_compute, oracle=_orth_oracle, teach=_orth_teach,
    oracle_method="QᵀQ = I, length comparison and the Leibniz determinant", result_kind="exact",
    difficulty="intermediate", prerequisites=("em.linear_algebra.transformations_determinant",), visual_family="transform_plot",
    cross_check=lambda p: _kind(p["kind_reflect"]))


def _kind(v):
    if v not in (0.0, 1.0):
        raise ValueError("kind_reflect must be 0 (rotation) or 1 (reflection)")


def _qr_compute(p):
    r = la.qr_decompose(p["A"])
    steps = [{"original": s["original"], "remainder": s["remainder"], "unit": s["unit"],
              "removed": s["removed"]} for s in r.steps]
    return {"Q": r.Q, "R": r.R, "steps": steps}


def _qr_oracle(p, e):
    a, q, r = np.array(p["A"]), np.array(e["Q"]), np.array(e["R"])
    return [all_close("QtQ_identity", q.T @ q, np.eye(q.shape[1]), tol=1e-10, method="orthonormal columns"),
            all_close("QR_reconstruction", q @ r, a, tol=1e-10, method="Q R = A"),
            all_close("abs_diag_R_vs_gram", np.abs(np.diag(r)) ** 2,
                      [ref.leibniz_determinant((a[:, : k + 1].T @ a[:, : k + 1]).tolist()) /
                       (ref.leibniz_determinant((a[:, :k].T @ a[:, :k]).tolist()) if k else 1.0) for k in range(a.shape[1])],
                      tol=1e-8, method="Gram determinants: R_kk² = G_k / G_(k−1)")]


def _qr_teach(p, e):
    a = np.array(p["A"])
    s1 = e["steps"][1] if len(e["steps"]) > 1 else e["steps"][0]
    q1 = e["steps"][0]["unit"]
    if a.shape[0] == 2:
        lim = _square_range([s["original"] for s in e["steps"]] + [s1["remainder"]])
        visual = PlotView(
            title="Subtract the shadow, keep the perpendicular part", x_range=lim, y_range=lim, equal_aspect=True,
            segments=(Segment("a1", (0, 0), tuple(e["steps"][0]["original"]), role="primary", label="a1"),
                      Segment("q1", (0, 0), tuple(q1), role="highlight", label="q1"),
                      Segment("a2", (0, 0), tuple(s1["original"]), role="secondary", label="a2"),
                      Segment("shadow", (0, 0), tuple(s1["removed"][0]), role="tertiary", dashed=True),
                      Segment("perp", (0, 0), tuple(s1["remainder"]), role="highlight", label="a2 − proj")),
            beats=(Beat("Normalize the first column to get the first unit vector q1.", show=("a1", "q1"),
                        step=f"q1 = {_vec(q1)}"),
                   Beat("Take the second column and find its shadow along q1.", show=("a2", "shadow")),
                   Beat(f"Subtracting the shadow leaves {_vec(s1['remainder'])}, perpendicular to q1.", show=("perp",),
                        step=f"a2 − (q1·a2) q1 = {_vec(s1['remainder'])}"),
                   Beat("Normalize it: q1 and q2 are now an orthonormal basis.", step=f"q2 = {_vec(np.array(e['Q'])[:, 1])}")),
            panel_title="Gram–Schmidt", evidence=("steps",))
    else:
        visual = MatrixView(title="Q (orthonormal columns)", rows=_mat_str(e["Q"]),
                            beats=(Beat("Each column of Q is a column of A with all earlier directions removed, then normalized."),
                                   Beat("The removed amounts are recorded in the upper triangular factor R.", step="A = Q R")),
                            panel_title="Gram–Schmidt", evidence=("Q",))
    return Teaching(
        hook="Turn any set of independent arrows into perfectly perpendicular ones, without changing what they span.",
        intuition="Keep the first direction, then for each new arrow subtract its shadows on the ones you already have.",
        steps=(Step("u_k = a_k − Σ (q_j·a_k) q_j", "Remove every earlier component."),
               Step("q_k = u_k / ‖u_k‖", "Normalize what remains."),
               Step("A = Q R, R upper triangular", "The removed coefficients form R.")),
        visuals=(visual, MatrixView(title="R (upper triangular)", rows=_mat_str(e["R"]),
                                    beats=(Beat("R holds the lengths on its diagonal and the removed shadows above it."),),
                                    evidence=("R",))),
        takeaway="Gram–Schmidt produces an orthonormal basis; recording its coefficients gives the QR factorization.",
        misconception=("Gram–Schmidt changes the span", "each q_k lies in the span of the first k columns, so the span is unchanged"),
        result_lines=(f"R11 = {fmt(e['R'][0][0], 4)}",),
        practice=(Practice("What is the length of the first column (R11)?", fmt(e["R"][0][0], 4), "R11 = ‖a1‖."),),
        application="QR gives stable least-squares fits and is the core of the QR eigenvalue algorithm.")


QR = Capability(
    id="em.linear_algebra.gram_schmidt_qr", domain="engineering_math", category=CAT,
    title="Gram–Schmidt and QR decomposition", summary="Orthonormalize columns and record A = QR.",
    objectives=("Apply Gram–Schmidt", "Interpret Q and R", "Relate QR to least squares"),
    topics=("Gram-Schmidt orthogonalization", "QR decomposition"),
    params=(p_matrix("A", [[3.0, 1.0], [1.0, 2.0]], -5, 5, "Matrix with independent columns (square up to 4x4)", max_size=4),),
    examples=({"A": [[3.0, 1.0], [1.0, 2.0]]}, {"A": [[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]},
              {"A": [[2.0, -1.0], [1.0, 3.0]]}),
    invalid_examples=({"A": [[1.0, 2.0], [2.0, 4.0]]},),
    assumptions=("Columns are linearly independent",), limitations=("Modified Gram–Schmidt in floating point",),
    compute=_qr_compute, oracle=_qr_oracle, teach=_qr_teach,
    oracle_method="Orthonormality, reconstruction, and Gram-determinant identity for diag(R)", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.linear_algebra.dot_projection",), visual_family="vector_plot",
    cross_check=lambda p: la.qr_decompose(p["A"]) and None)


def _svd_compute(p):
    a = np.array(p["A"])
    r = la.svd(a)
    t = np.linspace(0, 2 * math.pi, 73)
    circle = np.column_stack([np.cos(t), np.sin(t)])
    ellipse = la.transform_points(a, circle)
    return {"U": r.U, "S": r.S, "Vt": r.Vt, "ellipse": ellipse, "circle": circle,
            "axes": [(r.S[i] * r.U[:, i]) for i in range(2)], "inputs": [r.Vt[i] for i in range(2)],
            "low_rank": la.low_rank_approximation(a, 1)}


def _svd_oracle(p, e):
    a = np.array(p["A"])
    return [all_close("singular_values_from_gram", e["S"], ref.singular_values_from_gram(p["A"]), tol=1e-8,
                      method="sqrt of exact eigenvalues of AᵀA"),
            all_close("reconstruction", (np.array(e["U"]) * np.array(e["S"])) @ np.array(e["Vt"]), a, tol=1e-10, method="UΣVᵀ = A"),
            close("eckart_young", e["low_rank"]["error_fro"], float(e["S"][1]), tol=1e-9, method="rank-1 error = σ2")]


def _svd_teach(p, e):
    S, ax, inp = e["S"], e["axes"], e["inputs"]
    lim = _square_range(list(e["ellipse"]) + [(1, 1)])
    view = PlotView(
        title="A circle becomes an ellipse", x_range=lim, y_range=lim, equal_aspect=True,
        curves=(Curve("circle", points=tuple(tuple(x) for x in e["circle"]), role="tertiary"),
                Curve("ellipse", points=tuple(tuple(x) for x in e["ellipse"]), role="primary")),
        segments=(Segment("v1", (0, 0), tuple(inp[0]), role="secondary", label="v1"),
                  Segment("v2", (0, 0), tuple(inp[1]), role="secondary", label="v2"),
                  Segment("s1u1", (0, 0), tuple(ax[0]), role="highlight", label="σ1 u1"),
                  Segment("s2u2", (0, 0), tuple(ax[1]), role="highlight", label="σ2 u2")),
        beats=(Beat("Feed the unit circle through the matrix.", show=("circle",)),
               Beat("It always comes out as an ellipse.", show=("ellipse",)),
               Beat("Two perpendicular input directions, v1 and v2, land on the ellipse's axes.", show=("v1", "v2")),
               Beat(f"The axis lengths are the singular values, {fmt(S[0], 4)} and {fmt(S[1], 4)}.", show=("s1u1", "s2u2"),
                    step=f"σ = {fmt(S[0], 4)}, {fmt(S[1], 4)}"),
               Beat("So A is a rotation, a stretch along axes, and another rotation.", step="A = U Σ Vᵀ")),
        panel_title="Singular value decomposition", evidence=("S", "ellipse"))
    return Teaching(
        hook="Every matrix, however messy, is secretly just rotate, stretch, rotate.",
        intuition="Look for input directions that stay perpendicular after the map; they become the ellipse's axes.",
        steps=(Step("A = U Σ Vᵀ", "U and V are orthogonal, Sigma is diagonal and nonnegative."),
               Step("A v_i = σ_i u_i", "Each right singular vector maps to a scaled left singular vector."),
               Step("σ_i² = eigenvalues of AᵀA", "Singular values come from the symmetric matrix A transpose A.")),
        visuals=(view,),
        takeaway="The SVD exposes the principal stretches of any matrix; keeping the largest gives the best low-rank approximation.",
        misconception=("singular values are the eigenvalues", "they coincide only for symmetric positive semidefinite matrices"),
        result_lines=(f"σ1 = {fmt(S[0], 4)}, σ2 = {fmt(S[1], 4)}", f"best rank-1 error = {fmt(e['low_rank']['error_fro'], 4)}"),
        practice=(Practice("What is the largest stretch factor of A?", fmt(S[0], 4), "The largest singular value."),),
        application="Image compression, PCA, recommender systems and pseudoinverses all use the SVD.")


SVD = Capability(
    id="em.linear_algebra.svd_geometry", domain="engineering_math", category=CAT,
    title="Singular value decomposition", summary="See A = UΣVᵀ as circle-to-ellipse and low-rank approximation.",
    objectives=("Interpret U, Σ, V geometrically", "Relate σ to AᵀA", "State the best low-rank approximation"),
    topics=("Singular value decomposition",),
    params=(p_matrix("A", [[3.0, 1.0], [1.0, 2.0]], -4, 4, "2x2 matrix", shape=(2, 2)),),
    examples=({"A": [[3.0, 1.0], [1.0, 2.0]]}, {"A": [[2.0, 1.5], [-0.5, 1.0]]}, {"A": [[1.0, 2.0], [0.0, 1.0]]}),
    invalid_examples=({"A": [[5.0, 0.0], [0.0, 1.0]]},),
    assumptions=("Real 2x2 matrix",), limitations=("Geometric picture is 2D; engine supports up to 12x12",),
    compute=_svd_compute, oracle=_svd_oracle, teach=_svd_teach,
    oracle_method="Exact eigenvalues of AᵀA, reconstruction, Eckart–Young rank-1 error", result_kind="numerical",
    difficulty="advanced", prerequisites=("em.linear_algebra.eigenvectors_power_iteration", "em.linear_algebra.orthogonal_transformations"),
    visual_family="vector_plot")


def _pinv_compute(p):
    a, b = np.array(p["A"]), np.array(p["b"])
    pi = la.pseudoinverse(a)
    x = pi["pinv"] @ b
    return {"pinv": pi["pinv"], "x": x, "fitted": a @ x, "residual": b - a @ x, "rank": pi["rank"],
            "singular_values": pi["singular_values"], "residual_norm": float(np.linalg.norm(b - a @ x))}


def _pinv_oracle(p, e):
    a, b = np.array(p["A"]), np.array(p["b"])
    ata = (a.T @ a).tolist()
    normal = ref.exact_solve(ata, (a.T @ b).tolist())
    out = [all_close("residual_orthogonal_to_columns", a.T @ np.array(e["residual"]), np.zeros(a.shape[1]), tol=1e-9,
                     method="normal equations Aᵀr = 0")]
    if normal is not None:
        out.append(all_close("normal_equations_solution", e["x"], normal, tol=1e-8, method="exact solve of AᵀAx = Aᵀb"))
    p_ = np.array(e["pinv"])
    out.append(all_close("penrose_1", a @ p_ @ a, a, tol=1e-9, method="A A⁺ A = A"))
    return out


def _pinv_teach(p, e):
    a = np.array(p["A"])
    xs = a[:, 1] if a.shape[1] == 2 else a[:, 0]
    pts = [(float(x), float(y)) for x, y in zip(xs, p["b"])]
    c0, c1 = e["x"]
    lo, hi = min(xs) - 0.5, max(xs) + 0.5
    lim_y = padded_range([y for _, y in pts] + [c0 + c1 * lo, c0 + c1 * hi])
    view = PlotView(
        title="No exact solution, so take the closest one", x_range=(lo, hi), y_range=lim_y, x_label="t", y_label="y",
        curves=(Curve("fit", expr=f"({c0!r})+({c1!r})*x", role="primary", label="least-squares line"),),
        segments=tuple(Segment(f"r{i}", (x, y), (x, c0 + c1 * x), role="danger", arrow=False, dashed=True) for i, (x, y) in enumerate(pts)),
        beats=(Beat(f"We have {len(pts)} measurements but only two unknowns, so the system is overdetermined."),
               Beat(f"The pseudoinverse picks the coefficients {fmt(c0, 4)} and {fmt(c1, 4)}.", show=("fit",),
                    step=f"x = A⁺ b = ({fmt(c0, 4)}, {fmt(c1, 4)})"),
               Beat(f"The leftover errors are as small as possible: their total length is {fmt(e['residual_norm'], 4)}.",
                    show=tuple(f"r{i}" for i in range(len(pts))), step=f"‖b − Ax‖ = {fmt(e['residual_norm'], 4)}")),
        panel_title="Least squares via A⁺", evidence=("x", "residual"))
    return Teaching(
        hook="When equations contradict each other, what is the best possible answer?",
        intuition="Project the data onto everything the model can produce, then solve exactly for that projection.",
        steps=(Step("A⁺ = V Σ⁺ Uᵀ", "Invert the nonzero singular values; leave zeros as zeros."),
               Step("x = A⁺ b minimizes ‖Ax − b‖", "That gives the least-squares solution."),
               Step("Aᵀ(b − Ax) = 0", "The residual is perpendicular to every column of A.")),
        visuals=(view,),
        takeaway="The pseudoinverse gives the least-squares solution, and the smallest such solution when there are many.",
        misconception=("A⁺ is just A⁻¹ under another name", "it exists for every matrix, including rectangular and singular ones"),
        result_lines=(f"intercept = {fmt(c0, 4)}, slope = {fmt(c1, 4)}",),
        practice=(Practice("What is the fitted slope?", fmt(c1, 4), "Second entry of A⁺b."),),
        application="Sensor fusion, calibration and robot inverse kinematics use the pseudoinverse.")


def _design(p):
    a = p["A"]
    if any(len(r) != 2 for r in a) or any(r[0] != 1.0 for r in a):
        raise ValueError("rows must be [1, t] for a straight-line fit")
    if len(a) != len(p["b"]):
        raise ValueError("b must have one entry per row")


PINV = Capability(
    id="em.linear_algebra.pseudoinverse_least_squares", domain="engineering_math", category=CAT,
    title="Pseudoinverse and least squares", summary="Solve an overdetermined system in the least-squares sense.",
    objectives=("Build A⁺ from the SVD", "Interpret the least-squares residual", "Verify the normal equations"),
    topics=("Pseudoinverse",),
    params=(p_matrix("A", [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]], -10, 10,
                                                        "Design matrix rows [1, t]", shape=(4, 2)),
            p_vector("b", [1.0, 2.2, 2.8, 4.1], -20, 20, 4, 4, "Observations")),
    examples=({"A": [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]], "b": [1.0, 2.2, 2.8, 4.1]},
              {"A": [[1.0, -1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], "b": [3.0, 1.5, 1.2, -0.4]},
              {"A": [[1.0, 0.5], [1.0, 1.5], [1.0, 2.5], [1.0, 4.0]], "b": [2.0, 2.5, 4.0, 5.2]}),
    invalid_examples=({"A": [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [2.0, 0.0]]},),
    assumptions=("Straight-line model with intercept", "Four observations"),
    limitations=("Design matrix fixed to [1, t] rows for the picture",),
    compute=_pinv_compute, oracle=_pinv_oracle, teach=_pinv_teach,
    oracle_method="Exact normal-equation solve, residual orthogonality, Penrose condition", result_kind="numerical",
    difficulty="advanced", prerequisites=("em.linear_algebra.svd_geometry",), visual_family="plot", cross_check=_design)


def _quad_compute(p):
    a = np.array(p["A"])
    d = la.definiteness(a)
    t = np.linspace(0, 2 * math.pi, 97)
    level = 1.0
    curve = []
    for th in t:
        u = np.array([math.cos(th), math.sin(th)])
        q = la.quadratic_form(a, u)
        if q > 1e-9:
            curve.append(u / math.sqrt(q / level))
    return {"eigenvalues": d["eigenvalues"], "classification": d["classification"],
            "cholesky": d["cholesky"] if d["cholesky"] is not None else [], "level_curve": curve,
            "q_at_probe": la.quadratic_form(a, p["probe"])}


def _quad_oracle(p, e):
    a = np.array(p["A"])
    out = [holds("classification_sylvester", e["classification"] == ref.sylvester_definiteness(p["A"]),
                 f"{e['classification']} vs {ref.sylvester_definiteness(p['A'])}", "Sylvester's criterion / exact eigen signs"),
           close("quadratic_form_direct", e["q_at_probe"], float(np.array(p["probe"]) @ (0.5 * (a + a.T)) @ np.array(p["probe"])),
                 method="direct xᵀAx")]
    if e["cholesky"]:
        lch = np.array(e["cholesky"])
        out.append(all_close("cholesky_reconstruction", lch @ lch.T, 0.5 * (a + a.T), tol=1e-10, method="L Lᵀ"))
    return out


def _quad_teach(p, e):
    pts = [tuple(x) for x in e["level_curve"]]
    kind = e["classification"]
    lim = _square_range(pts if pts else [(1, 1)], pad=0.3)
    curves = (Curve("level", points=tuple(pts), role="primary", label="xᵀAx = 1"),) if len(pts) > 2 else ()
    beats = [Beat("A quadratic form assigns a number to every direction: x transpose A x.", step="q(x) = xᵀAx"),
             Beat("The eigenvalues of the symmetric matrix are " + " and ".join(fmt(v, 4) for v in e["eigenvalues"]) + ".",
                  step="λ = " + ", ".join(fmt(v, 4) for v in e["eigenvalues"])),
             Beat(f"Their signs say the form is {kind}.", step=kind)]
    if curves:
        beats.insert(2, Beat("Where the form equals one, we get this level curve.", show=("level",)))
    view = PlotView(title="Level set of a quadratic form", x_range=lim, y_range=lim, equal_aspect=True, curves=curves,
                    segments=(Segment("probe", (0, 0), tuple(p["probe"]), role="secondary", label="x"),),
                    beats=tuple(beats), panel_title="Definiteness", evidence=("eigenvalues", "level_curve"))
    return Teaching(
        hook="Is this bowl, this dome, or this saddle? Two eigenvalues decide.",
        intuition="Rotate to the eigenvector axes and the form becomes a weighted sum of squares.",
        steps=(Step("q(x) = xᵀAx with A symmetric", "Only the symmetric part of A matters."),
               Step("q = λ1 y1² + λ2 y2² in eigen-coordinates", "Diagonalizing removes the cross term."),
               Step("all λ > 0 ⇔ positive definite", "All positive means q is positive except at zero.")),
        visuals=(view,),
        takeaway="Definiteness is read from eigenvalue signs; positive definite forms are bowls with ellipse level sets.",
        misconception=("positive entries make a matrix positive definite", "it is the eigenvalues, not the entries, that decide"),
        result_lines=(f"classification: {kind}",),
        practice=(Practice("Classify this quadratic form.", kind, "Check the eigenvalue signs."),),
        application="Second-derivative tests, energy functions and covariance matrices are quadratic forms.")


QUAD = Capability(
    id="em.linear_algebra.quadratic_forms_definiteness", domain="engineering_math", category=CAT,
    title="Quadratic forms and positive definite matrices",
    summary="Classify a quadratic form by eigenvalues and draw its level set.",
    objectives=("Write a quadratic form as xᵀAx", "Classify definiteness", "Connect to Cholesky factorization"),
    topics=("Positive definite matrices", "Quadratic forms"),
    params=(p_matrix("A", [[2.0, -1.0], [-1.0, 2.0]], -5, 5, "Symmetric 2x2 matrix", shape=(2, 2)),
            p_vector("probe", [1.0, 0.5], -2, 2, 2, 2, "Probe vector x")),
    examples=({"A": [[2.0, -1.0], [-1.0, 2.0]], "probe": [1.0, 0.5]}, {"A": [[1.0, 2.0], [2.0, 1.0]], "probe": [1.0, -1.0]},
              {"A": [[3.0, 1.0], [1.0, 1.0]], "probe": [0.5, 1.0]}),
    invalid_examples=({"A": [[1.0, 2.0], [0.0, 1.0]]},),
    assumptions=("Symmetric real matrix",), limitations=("2D level sets only",),
    compute=_quad_compute, oracle=_quad_oracle, teach=_quad_teach,
    oracle_method="Sylvester's criterion / exact eigen signs, direct form evaluation, Cholesky reconstruction",
    result_kind="exact", difficulty="intermediate", prerequisites=("em.linear_algebra.eigenvectors_power_iteration",),
    visual_family="plot", cross_check=lambda p: _symmetric(p["A"]))


def _symmetric(a):
    if abs(a[0][1] - a[1][0]) > 1e-12:
        raise ValueError("A must be symmetric")


def _cond_compute(p):
    st = la.perturbation_study(p["A"], p["b"], p["delta_b"])
    c = la.condition_number(p["A"])
    return {**st, "singular_values": c["singular_values"], "b_perturbed": np.array(p["b"]) + np.array(p["delta_b"])}


def _cond_oracle(p, e):
    sv = ref.singular_values_from_gram(p["A"])
    return [close("condition_from_exact_singular_values", e["condition"], sv[0] / sv[-1], tol=1e-7, method="σmax/σmin from AᵀA"),
            holds("amplification_bounded", e["amplification"] <= e["condition"] * (1 + 1e-9),
                  f"{e['amplification']:.4g} ≤ κ = {e['condition']:.4g}", "perturbation bound ‖δx‖/‖x‖ ≤ κ‖δb‖/‖b‖"),
            all_close("solution_exact", e["x"], ref.exact_solve(p["A"], p["b"]), tol=1e-7, method="exact rational solve")]


def _cond_teach(p, e):
    rows = (("b", _vec(p["b"]), _vec(e["x"])), ("b + δb", _vec(e["b_perturbed"]), _vec(e["x_perturbed"])))
    t = TableView(title="A tiny change in data", headers=("right-hand side", "value", "solution x"), rows=rows,
                  beats=(Beat("Solve the system, then nudge the right-hand side slightly."),
                         Beat(f"The data changed by a relative {fmt(e['relative_input_change'], 3)}.",
                              step=f"‖δb‖/‖b‖ = {fmt(e['relative_input_change'], 3)}"),
                         Beat(f"The solution changed by a relative {fmt(e['relative_output_change'], 3)}.",
                              step=f"‖δx‖/‖x‖ = {fmt(e['relative_output_change'], 3)}"),
                         Beat(f"The amplification, {fmt(e['amplification'], 4)}, never exceeds the condition number {fmt(e['condition'], 4)}.",
                              step=f"κ(A) = {fmt(e['condition'], 4)}")),
                  panel_title="Sensitivity", evidence=("x", "x_perturbed", "condition"))
    return Teaching(
        hook="Change your data in the fourth decimal place, and the answer changes completely. Why?",
        intuition="When columns are nearly parallel, small pushes along the thin direction of the ellipse mean huge moves in x.",
        steps=(Step("κ(A) = σmax / σmin", "The condition number compares the largest and smallest stretch."),
               Step("‖δx‖/‖x‖ ≤ κ(A) ‖δb‖/‖b‖", "It bounds how much relative error can be amplified."),
               Step("κ ≈ 10ᵏ → lose about k digits", "Large condition numbers cost digits of accuracy.")),
        visuals=(t,),
        takeaway="The condition number measures sensitivity of the problem itself; no algorithm can beat it.",
        misconception=("a small determinant means ill-conditioned", "scaling changes the determinant but not the condition number"),
        result_lines=(f"κ(A) = {fmt(e['condition'], 4)}", f"amplification = {fmt(e['amplification'], 4)}"),
        practice=(Practice("Roughly how much can relative errors be amplified?", fmt(e["condition"], 4), "At most κ(A)."),),
        application="Ill-conditioning warns of unreliable fits, unstable controllers and noisy inverse problems.")


COND = Capability(
    id="em.linear_algebra.condition_number", domain="engineering_math", category=CAT,
    title="Condition numbers and numerical sensitivity",
    summary="Measure how data perturbations amplify into solution errors.",
    objectives=("Define κ(A) via singular values", "Apply the perturbation bound", "Recognize ill-conditioning"),
    topics=("Condition numbers and numerical sensitivity",),
    params=(p_matrix("A", [[1.0, 1.0], [1.0, 1.001]], -5, 5, "Invertible 2x2 matrix", shape=(2, 2)),
            p_vector("b", [2.0, 2.001], -10, 10, 2, 2, "Right-hand side"),
            p_vector("delta_b", [0.0, 0.001], -0.1, 0.1, 2, 2, "Perturbation of b")),
    examples=({"A": [[1.0, 1.0], [1.0, 1.001]], "b": [2.0, 2.001], "delta_b": [0.0, 0.001]},
              {"A": [[2.0, 0.0], [0.0, 1.0]], "b": [2.0, 1.0], "delta_b": [0.01, 0.0]},
              {"A": [[1.0, 2.0], [2.0, 4.01]], "b": [3.0, 6.01], "delta_b": [0.0, 0.01]}),
    invalid_examples=({"A": [[1.0, 1.0], [1.0, 1.0]]},),
    assumptions=("Invertible square system", "Euclidean norms"), limitations=("2x2 for display",),
    compute=_cond_compute, oracle=_cond_oracle, teach=_cond_teach,
    oracle_method="σmax/σmin from exact AᵀA eigenvalues, perturbation bound, exact solve", result_kind="numerical",
    difficulty="advanced", prerequisites=("em.linear_algebra.svd_geometry",), visual_family="table",
    cross_check=lambda p: _invertible(p["A"]))


def _invertible(a):
    if abs(ref.leibniz_determinant(a)) < 1e-12:
        raise ValueError("A must be invertible")
