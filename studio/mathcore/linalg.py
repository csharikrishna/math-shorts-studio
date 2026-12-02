"""Linear algebra engine: decompositions with recorded intermediate states.

Each factorization returns the factors *and* the steps a lesson animates (row
operations, Gram-Schmidt projections, power-iteration iterates).  Production numerics
(``numpy.linalg``) are used where the lesson is about interpretation (eig, SVD);
hand-written elimination is used where the lesson is about the algorithm itself.
Reference checks live in ``studio.mathcore.reference`` and use different methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from studio.mathcore._util import EngineError, as_matrix, as_vector, check_size, sign_normalize

PIVOT_TOL = 1e-12
RANK_TOL = 1e-10


# ----------------------------------------------------------------------------- vectors


def dot(u, v) -> float:
    a, b = as_vector(u), as_vector(v)
    if a.size != b.size:
        raise EngineError("dot product needs vectors of equal length")
    return float(a @ b)


def projection(u, onto) -> dict:
    """Orthogonal projection of u onto the line spanned by ``onto``."""
    a, b = as_vector(u), as_vector(onto)
    if a.size != b.size:
        raise EngineError("vectors must have equal length")
    bb = float(b @ b)
    if bb < PIVOT_TOL:
        raise EngineError("cannot project onto the zero vector")
    coef = float(a @ b) / bb
    proj = coef * b
    return {"coefficient": coef, "projection": proj, "residual": a - proj,
            "angle_rad": float(math.acos(max(-1.0, min(1.0, float(a @ b) / math.sqrt(bb * float(a @ a)))))) if float(a @ a) > 0 else 0.0}


def project_onto_subspace(u, basis) -> dict:
    """Least-squares projection of u onto span(columns of basis)."""
    b = as_matrix(basis, name="basis")
    x = as_vector(u, max_len=b.shape[0])
    if x.size != b.shape[0]:
        raise EngineError("vector length must equal basis row count")
    coef, *_ = np.linalg.lstsq(b, x, rcond=None)
    proj = b @ coef
    return {"coefficients": coef, "projection": proj, "residual": x - proj}


def linear_combination(coeffs, vectors) -> np.ndarray:
    c = as_vector(coeffs)
    v = as_matrix(vectors, name="vectors")
    if v.shape[0] != c.size:
        raise EngineError("one coefficient per vector")
    return c @ v


# ----------------------------------------------------------------------------- rank / spaces


def rank(a, tol: float = RANK_TOL) -> int:
    s = np.linalg.svd(as_matrix(a), compute_uv=False)
    return int(np.sum(s > tol * max(1.0, s[0] if s.size else 0.0)))


def null_space(a, tol: float = RANK_TOL) -> np.ndarray:
    """Orthonormal basis of the null space (columns), sign-normalized."""
    m = as_matrix(a)
    _, s, vt = np.linalg.svd(m)
    r = int(np.sum(s > tol * max(1.0, s[0] if s.size else 0.0)))
    basis = vt[r:].T
    return np.column_stack([sign_normalize(basis[:, j]) for j in range(basis.shape[1])]) if basis.size else np.zeros((m.shape[1], 0))


def column_space_basis(a, tol: float = RANK_TOL) -> np.ndarray:
    """Pivot columns of A (from RREF) form a basis of its column space."""
    m = as_matrix(a)
    pivots = rref(m, tol=tol).pivots
    return m[:, pivots]


def independence(vectors) -> dict:
    """Vectors as rows. Independent iff rank equals count; reports a dependency if one exists."""
    v = as_matrix(vectors, name="vectors")
    r = rank(v)
    dep = null_space(v.T) if r < v.shape[0] else np.zeros((v.shape[0], 0))
    return {"rank": r, "count": v.shape[0], "independent": r == v.shape[0],
            "dimension_of_span": r, "dependency": dep[:, 0] if dep.shape[1] else None}


# ----------------------------------------------------------------------------- elimination


@dataclass
class RowOp:
    kind: str          # "swap" | "scale" | "add"
    i: int
    j: int = -1
    factor: float = 0.0
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def describe(self) -> str:
        if self.kind == "swap":
            return f"swap R{self.i + 1} and R{self.j + 1}"
        if self.kind == "scale":
            return f"R{self.i + 1} ← {self.factor:.4g}·R{self.i + 1}"
        return f"R{self.i + 1} ← R{self.i + 1} {'-' if self.factor >= 0 else '+'} {abs(self.factor):.4g}·R{self.j + 1}"


@dataclass
class RrefResult:
    matrix: np.ndarray
    pivots: list[int]
    ops: list[RowOp]


def rref(a, *, tol: float = PIVOT_TOL, max_ops: int = 200) -> RrefResult:
    """Gauss-Jordan elimination with partial pivoting, recording every row operation."""
    m = as_matrix(a).copy()
    rows, cols = m.shape
    ops: list[RowOp] = []
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        p = r + int(np.argmax(np.abs(m[r:, c])))
        if abs(m[p, c]) <= tol * max(1.0, float(np.max(np.abs(m)))):
            continue
        if p != r:
            m[[r, p]] = m[[p, r]]
            ops.append(RowOp("swap", r, p, matrix=m.copy()))
        piv = m[r, c]
        if abs(piv - 1.0) > 1e-15:
            m[r] = m[r] / piv
            ops.append(RowOp("scale", r, factor=1.0 / piv, matrix=m.copy()))
        for i in range(rows):
            if i != r and abs(m[i, c]) > 0:
                f = m[i, c]
                m[i] = m[i] - f * m[r]
                ops.append(RowOp("add", i, r, factor=f, matrix=m.copy()))
        pivots.append(c)
        r += 1
        if len(ops) > max_ops:
            raise EngineError("elimination exceeded the bounded operation count")
    m[np.abs(m) < 1e-13] = 0.0
    return RrefResult(m, pivots, ops)


def solve_linear_system(a, b) -> dict:
    """Classify and solve Ax=b via elimination on [A|b]: unique, infinite, or inconsistent."""
    am = as_matrix(a)
    bv = as_vector(b, max_len=am.shape[0])
    if bv.size != am.shape[0]:
        raise EngineError("b must have one entry per row of A")
    aug = np.column_stack([am, bv])
    res = rref(aug)
    n = am.shape[1]
    inconsistent = any(p == n for p in res.pivots)
    rank_a = sum(1 for p in res.pivots if p < n)
    status = "inconsistent" if inconsistent else ("unique" if rank_a == n else "infinite")
    x = None
    if status == "unique":
        x = np.zeros(n)
        for row, p in enumerate(res.pivots):
            x[p] = res.matrix[row, n]
    elif status == "infinite":
        x = np.zeros(n)  # particular solution with free variables = 0
        for row, p in enumerate(res.pivots):
            if p < n:
                x[p] = res.matrix[row, n]
    return {"status": status, "solution": x, "rank": rank_a, "rref": res.matrix, "pivots": res.pivots,
            "ops": res.ops, "free_variables": [j for j in range(n) if j not in res.pivots]}


@dataclass
class LUResult:
    P: np.ndarray
    L: np.ndarray
    U: np.ndarray
    stages: list[np.ndarray]  # U after each elimination column
    swaps: int


def lu_decompose(a) -> LUResult:
    """Doolittle LU with partial pivoting: PA = LU."""
    m = as_matrix(a, square=True)
    n = m.shape[0]
    U = m.copy()
    L = np.eye(n)
    P = np.eye(n)
    stages = [U.copy()]
    swaps = 0
    for k in range(n - 1):
        p = k + int(np.argmax(np.abs(U[k:, k])))
        if abs(U[p, k]) <= PIVOT_TOL * max(1.0, float(np.max(np.abs(m)))):
            raise EngineError("matrix is singular to working precision; LU without a zero pivot does not exist")
        if p != k:
            U[[k, p]] = U[[p, k]]
            P[[k, p]] = P[[p, k]]
            L[[k, p], :k] = L[[p, k], :k]
            swaps += 1
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
            U[i, k] = 0.0
        stages.append(U.copy())
    if abs(U[n - 1, n - 1]) <= PIVOT_TOL * max(1.0, float(np.max(np.abs(m)))):
        raise EngineError("matrix is singular to working precision")
    return LUResult(P, L, U, stages, swaps)


def determinant(a) -> dict:
    """Determinant from LU: product of pivots times the permutation sign."""
    m = as_matrix(a, square=True)
    try:
        lu = lu_decompose(m)
    except EngineError:
        return {"determinant": 0.0, "pivots": [], "swaps": 0, "singular": True}
    piv = np.diag(lu.U)
    return {"determinant": float((-1) ** lu.swaps * np.prod(piv)), "pivots": piv, "swaps": lu.swaps,
            "singular": False}


# ----------------------------------------------------------------------------- orthogonality


@dataclass
class GramSchmidtResult:
    Q: np.ndarray
    R: np.ndarray
    steps: list[dict]  # per column: original, projections removed, orthogonal remainder, unit vector


def gram_schmidt(a, *, modified: bool = True) -> GramSchmidtResult:
    """(Modified) Gram-Schmidt on the columns of A, recording each projection removed."""
    m = as_matrix(a)
    rows, cols = m.shape
    if cols > rows:
        raise EngineError("more columns than dimension: columns cannot be independent")
    Q = np.zeros((rows, cols))
    R = np.zeros((cols, cols))
    steps = []
    for j in range(cols):
        v = m[:, j].copy()
        removed = []
        for i in range(j):
            coef = float(Q[:, i] @ (v if modified else m[:, j]))
            R[i, j] = coef
            removed.append(coef * Q[:, i])
            v = v - coef * Q[:, i]
        norm = float(np.linalg.norm(v))
        if norm <= RANK_TOL * max(1.0, float(np.linalg.norm(m[:, j]))):
            raise EngineError(f"column {j + 1} is linearly dependent on earlier columns")
        R[j, j] = norm
        Q[:, j] = v / norm
        steps.append({"original": m[:, j].copy(), "removed": removed, "remainder": v, "unit": Q[:, j].copy()})
    return GramSchmidtResult(Q, R, steps)


def qr_decompose(a) -> GramSchmidtResult:
    return gram_schmidt(a, modified=True)


def is_orthogonal(q, tol: float = 1e-9) -> bool:
    m = as_matrix(q, square=True)
    return bool(np.max(np.abs(m.T @ m - np.eye(m.shape[0]))) <= tol)


def rotation_2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def reflection_2d(theta: float) -> np.ndarray:
    """Reflection across the line through the origin at angle theta."""
    c, s = math.cos(2 * theta), math.sin(2 * theta)
    return np.array([[c, s], [s, -c]])


# ----------------------------------------------------------------------------- eigen / spectral


@dataclass
class EigenResult:
    values: np.ndarray           # real or complex
    vectors: np.ndarray          # columns, sign-normalized when real
    real: bool
    symmetric: bool


def eigen(a) -> EigenResult:
    m = as_matrix(a, square=True)
    sym = bool(np.allclose(m, m.T, atol=1e-12))
    if sym:
        vals, vecs = np.linalg.eigh(m)
        order = np.argsort(-vals)
        vals, vecs = vals[order], vecs[:, order]
        vecs = np.column_stack([sign_normalize(vecs[:, j]) for j in range(vecs.shape[1])])
        return EigenResult(vals, vecs, True, True)
    vals, vecs = np.linalg.eig(m)
    if np.all(np.abs(vals.imag) < 1e-12):
        vals = vals.real
        order = np.argsort(-vals)
        vals, vecs = vals[order], vecs[:, order].real
        vecs = np.column_stack([sign_normalize(vecs[:, j] / np.linalg.norm(vecs[:, j])) for j in range(vecs.shape[1])])
        return EigenResult(vals, vecs, True, False)
    order = np.lexsort((-vals.imag, -vals.real))
    return EigenResult(vals[order], vecs[:, order], False, False)


def diagonalize(a) -> dict:
    """A = V D V^-1 when V is well-conditioned; reports defectiveness honestly."""
    m = as_matrix(a, square=True)
    e = eigen(m)
    if not e.real:
        raise EngineError("complex eigenvalues: no real diagonalization (a complex one may exist)")
    cond = float(np.linalg.cond(e.vectors))
    if not math.isfinite(cond) or cond > 1e8:
        raise EngineError("eigenvectors are (nearly) dependent: matrix is defective or nearly so")
    vinv = np.linalg.inv(e.vectors)
    return {"V": e.vectors, "D": np.diag(e.values), "V_inv": vinv, "eigenvalues": e.values,
            "condition_of_V": cond, "orthogonal": e.symmetric}


def power_iteration(a, x0, *, iterations: int = 20) -> dict:
    """Dominant eigenpair by repeated multiplication; returns every normalized iterate."""
    m = as_matrix(a, square=True)
    x = as_vector(x0, max_len=m.shape[0])
    check_size(iterations, 200, "iterations")
    if x.size != m.shape[0] or np.linalg.norm(x) == 0:
        raise EngineError("start vector must be nonzero with matching dimension")
    x = x / np.linalg.norm(x)
    states, rayleigh = [x.copy()], [float(x @ m @ x)]
    for _ in range(iterations):
        y = m @ x
        ny = float(np.linalg.norm(y))
        if ny == 0:
            raise EngineError("iterate collapsed to zero (start vector in the null space)")
        x = y / ny
        if x @ states[-1] < 0:  # remove the sign flip of negative dominant eigenvalues for display
            x = -x
        states.append(x.copy())
        rayleigh.append(float(x @ m @ x))
    return {"iterates": states, "rayleigh": rayleigh, "estimate": rayleigh[-1], "vector": states[-1]}


@dataclass
class SVDResult:
    U: np.ndarray
    S: np.ndarray
    Vt: np.ndarray


def svd(a) -> SVDResult:
    m = as_matrix(a)
    U, S, Vt = np.linalg.svd(m)
    # Deterministic signs: make each right singular vector sign-normalized, adjust U to match.
    for i in range(min(m.shape)):
        if not np.array_equal(sign_normalize(Vt[i]), Vt[i]):
            Vt[i] = -Vt[i]
            U[:, i] = -U[:, i]
    return SVDResult(U, S, Vt)


def low_rank_approximation(a, k: int) -> dict:
    m = as_matrix(a)
    r = svd(m)
    check_size(k, min(m.shape), "rank k")
    approx = (r.U[:, :k] * r.S[:k]) @ r.Vt[:k]
    return {"approximation": approx, "error_fro": float(np.linalg.norm(m - approx)),
            "discarded_singular_values": r.S[k:], "energy_kept": float(np.sum(r.S[:k] ** 2) / max(np.sum(r.S ** 2), 1e-300))}


def pseudoinverse(a, tol: float = RANK_TOL) -> dict:
    m = as_matrix(a)
    r = svd(m)
    cutoff = tol * max(1.0, float(r.S[0]) if r.S.size else 0.0)
    s_inv = np.array([1.0 / s if s > cutoff else 0.0 for s in r.S])
    k = s_inv.size
    pinv = (r.Vt[:k].T * s_inv) @ r.U[:, :k].T
    return {"pinv": pinv, "singular_values": r.S, "inverted": s_inv, "rank": int(np.sum(r.S > cutoff))}


def condition_number(a) -> dict:
    m = as_matrix(a, square=True)
    s = np.linalg.svd(m, compute_uv=False)
    if s[-1] <= 0:
        return {"condition": math.inf, "singular_values": s}
    return {"condition": float(s[0] / s[-1]), "singular_values": s}


def perturbation_study(a, b, delta_b) -> dict:
    """Relative change in solution vs relative change in data: bounded by cond(A)."""
    am = as_matrix(a, square=True)
    bv, db = as_vector(b), as_vector(delta_b)
    x = np.linalg.solve(am, bv)
    x2 = np.linalg.solve(am, bv + db)
    rel_in = float(np.linalg.norm(db) / np.linalg.norm(bv))
    rel_out = float(np.linalg.norm(x2 - x) / np.linalg.norm(x))
    return {"x": x, "x_perturbed": x2, "relative_input_change": rel_in, "relative_output_change": rel_out,
            "amplification": rel_out / rel_in if rel_in > 0 else 0.0, "condition": condition_number(am)["condition"]}


# ----------------------------------------------------------------------------- quadratic forms


def quadratic_form(a, x) -> float:
    m = as_matrix(a, square=True)
    v = as_vector(x, max_len=m.shape[0])
    sym = 0.5 * (m + m.T)
    return float(v @ sym @ v)


def definiteness(a) -> dict:
    """Classify the symmetric part by its eigenvalues; also attempt Cholesky."""
    m = as_matrix(a, square=True)
    sym = 0.5 * (m + m.T)
    vals = np.linalg.eigvalsh(sym)
    tol = 1e-10 * max(1.0, float(np.max(np.abs(vals))))
    if np.all(vals > tol):
        kind = "positive definite"
    elif np.all(vals >= -tol):
        kind = "positive semidefinite"
    elif np.all(vals < -tol):
        kind = "negative definite"
    elif np.all(vals <= tol):
        kind = "negative semidefinite"
    else:
        kind = "indefinite"
    chol = None
    if kind == "positive definite":
        chol = np.linalg.cholesky(sym)
    return {"eigenvalues": vals, "classification": kind, "cholesky": chol}


# ----------------------------------------------------------------------------- transformations


def transform_points(a, points) -> np.ndarray:
    m = as_matrix(a)
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != m.shape[1]:
        raise EngineError("points must be rows with one coordinate per matrix column")
    return p @ m.T


def interpolate_transform(a, steps: int) -> list[np.ndarray]:
    """Matrices (1-t)I + tA for t in [0,1]: the straight-line morph used to animate a 2x2 map."""
    m = as_matrix(a, square=True)
    check_size(steps, 120, "steps")
    eye = np.eye(m.shape[0])
    return [(1 - t) * eye + t * m for t in np.linspace(0.0, 1.0, steps + 1)]


def matmul_trace(a, b) -> dict:
    """Matrix product with each entry's dot-product terms recorded (row i · column j)."""
    am, bm = as_matrix(a, name="A"), as_matrix(b, name="B")
    if am.shape[1] != bm.shape[0]:
        raise EngineError(f"inner dimensions differ: {am.shape} times {bm.shape}")
    entries = []
    for i in range(am.shape[0]):
        for j in range(bm.shape[1]):
            terms = am[i, :] * bm[:, j]
            entries.append({"i": i, "j": j, "terms": terms, "value": float(np.sum(terms))})
    return {"product": am @ bm, "entries": entries}


def unit_square_image(a) -> dict:
    """Image of the unit square under a 2x2 map and its signed area (= determinant)."""
    m = as_matrix(a, square=True)
    if m.shape != (2, 2):
        raise EngineError("unit-square picture is for 2x2 matrices")
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    img = transform_points(m, sq)
    x, y = img[:, 0], img[:, 1]
    area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return {"square": sq, "image": img, "signed_area": area}
