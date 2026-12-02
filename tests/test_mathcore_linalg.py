"""Linear-algebra engine versus independent exact oracles on many seeded inputs."""
from __future__ import annotations

import math
import unittest

import numpy as np

from studio.mathcore import linalg as la
from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.reference import linalg_ref as ref


def _matrices(n: int, count: int, seed: int) -> list[np.ndarray]:
    g = np.random.default_rng(seed)
    return [np.round(g.uniform(-4, 4, size=(n, n)), 2) for _ in range(count)]


class TestLinalgEngine(unittest.TestCase):
    def test_determinant_matches_leibniz(self):
        for n in (2, 3, 4):
            for m in _matrices(n, 15, n):
                self.assertAlmostEqual(la.determinant(m)["determinant"], ref.leibniz_determinant(m.tolist()),
                                       delta=1e-8 * max(1, abs(ref.leibniz_determinant(m.tolist()))))

    def test_lu_reconstructs_and_is_triangular(self):
        for m in _matrices(4, 15, 7):
            r = la.lu_decompose(m)
            np.testing.assert_allclose(r.P @ m, r.L @ r.U, atol=1e-10)
            self.assertTrue(np.allclose(np.triu(r.U), r.U) and np.allclose(np.tril(r.L), r.L))
            self.assertTrue(np.allclose(np.diag(r.L), 1))
        with self.assertRaises(EngineError):
            la.lu_decompose([[1, 2], [2, 4]])

    def test_rref_and_solve_match_exact(self):
        for m in _matrices(3, 12, 11):
            b = [1.5, -2.0, 0.25]
            got = la.solve_linear_system(m, b)
            exact = ref.exact_solve(m.tolist(), b)
            self.assertEqual(got["status"], "unique")
            np.testing.assert_allclose(got["solution"], exact, atol=1e-8)
        sing = [[1, 2, 3], [2, 4, 6], [1, 0, 1]]
        self.assertEqual(la.solve_linear_system(sing, [1, 2, 0])["status"], "infinite")
        self.assertEqual(la.solve_linear_system(sing, [1, 3, 0])["status"], "inconsistent")
        r, piv = ref.exact_rref(sing)
        np.testing.assert_allclose(la.rref(sing).matrix, r, atol=1e-12)
        self.assertEqual(tuple(la.rref(sing).pivots), piv)

    def test_rank_null_space_and_independence(self):
        a = [[1, 2, 3], [2, 4, 6], [0, 1, 1]]
        self.assertEqual(la.rank(a), ref.exact_rank(a))
        ns = la.null_space(a)
        self.assertEqual(ns.shape[1], 3 - ref.exact_rank(a))
        np.testing.assert_allclose(np.asarray(a) @ ns, 0, atol=1e-10)
        dep = la.independence([[1, 0, 1], [0, 1, 1], [1, 1, 2]])
        self.assertFalse(dep["independent"])
        np.testing.assert_allclose(dep["dependency"] @ np.array([[1, 0, 1], [0, 1, 1], [1, 1, 2]]), 0, atol=1e-10)

    def test_eigen_matches_characteristic_polynomial(self):
        for m in _matrices(3, 12, 3):
            got = sorted(la.eigen(m).values.astype(complex), key=lambda z: (round(z.real, 6), z.imag))
            want = sorted(ref.characteristic_eigenvalues(m.tolist()), key=lambda z: (round(z.real, 6), z.imag))
            np.testing.assert_allclose(got, want, atol=1e-7)
            e = la.eigen(m)
            if e.real:
                np.testing.assert_allclose(m @ e.vectors, e.vectors * e.values, atol=1e-8)

    def test_svd_and_pseudoinverse(self):
        for m in _matrices(3, 10, 5):
            r = la.svd(m)
            np.testing.assert_allclose(r.S, ref.singular_values_from_gram(m.tolist()), atol=1e-7)
            np.testing.assert_allclose((r.U * r.S) @ r.Vt, m, atol=1e-10)
            inv = ref.exact_inverse(m.tolist())
            np.testing.assert_allclose(la.pseudoinverse(m)["pinv"], inv, atol=1e-7)
        rect = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        p = la.pseudoinverse(rect)["pinv"]
        np.testing.assert_allclose(rect @ p @ rect, rect, atol=1e-10)  # Moore-Penrose condition 1
        np.testing.assert_allclose(p @ rect @ p, p, atol=1e-10)       # condition 2

    def test_gram_schmidt_qr(self):
        for m in _matrices(4, 10, 9):
            r = la.qr_decompose(m)
            self.assertTrue(la.is_orthogonal(r.Q))
            np.testing.assert_allclose(r.Q @ r.R, m, atol=1e-9)
            self.assertTrue(np.allclose(np.triu(r.R), r.R))

    def test_definiteness_matches_sylvester(self):
        cases = [[[2, -1], [-1, 2]], [[1, 2], [2, 1]], [[-3, 1], [1, -2]], [[1, 1], [1, 1]], [[4, 1, 0], [1, 3, 1], [0, 1, 2]]]
        for m in cases:
            self.assertEqual(la.definiteness(m)["classification"], ref.sylvester_definiteness(m))

    def test_condition_number_bounds_amplification(self):
        a = [[1, 1], [1, 1.0001]]
        st = la.perturbation_study(a, [2, 2.0001], [0, 0.0001])
        self.assertLessEqual(st["amplification"], st["condition"] * (1 + 1e-9))
        self.assertGreater(st["condition"], 1e4)

    def test_power_iteration_converges_to_dominant(self):
        m = [[2, 1], [1, 3]]
        r = la.power_iteration(m, [1, 0], iterations=40)
        self.assertAlmostEqual(r["estimate"], max(z.real for z in ref.characteristic_eigenvalues(m)), places=8)

    def test_unit_square_area_is_determinant(self):
        for m in _matrices(2, 10, 21):
            self.assertAlmostEqual(la.unit_square_image(m)["signed_area"], ref.leibniz_determinant(m.tolist()), places=9)

    def test_matmul_trace_and_bounds(self):
        a, b = [[1, 2], [3, 4]], [[0, 1], [1, 0]]
        t = la.matmul_trace(a, b)
        np.testing.assert_allclose(t["product"], [[2, 1], [4, 3]])
        self.assertEqual(len(t["entries"]), 4)
        with self.assertRaises(EngineError):
            la.matmul_trace([[1, 2]], [[1, 2]])
        with self.assertRaises(EngineError):
            la.determinant(np.ones((13, 13)))
        with self.assertRaises(EngineError):
            la.rank([[math.nan, 1], [1, 1]])

    def test_jsonable_rejects_non_finite(self):
        self.assertEqual(jsonable({"a": np.array([1.0, 2.0])}), {"a": [1.0, 2.0]})
        with self.assertRaises(EngineError):
            jsonable(float("inf"))


if __name__ == "__main__":
    unittest.main()
