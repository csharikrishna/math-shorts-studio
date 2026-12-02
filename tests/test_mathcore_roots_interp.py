"""Root-finding and interpolation engine versus independent oracles (mpmath solvers, exact SymPy interpolation)."""
from __future__ import annotations

import math
import unittest

import numpy as np

from studio.mathcore import roots_interp as ri
from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.reference import roots_interp_ref as ref


class TestBisection(unittest.TestCase):
    def test_root_error_bound_and_predicted_count(self):
        for f, a, b in (("x**3 - x - 2", 1.0, 2.0), ("cos(x) - x", 0.0, 1.0), ("exp(x) - 3", 0.0, 2.0)):
            r = ri.bisection(f, a, b, tol=1e-9)
            want = ref.root_in_bracket(f, a, b)
            self.assertEqual(r["status"], "converged")
            self.assertEqual(r["iterations"], r["predicted_iterations"])
            self.assertLessEqual(abs(r["root"] - want), r["error_bound"])
            for s in r["steps"]:
                self.assertLessEqual(s["f_a"] * ref.mp_value(f, s["b"]), 0.0)  # bracket keeps the sign change
                self.assertLessEqual(abs(s["m"] - want), s["error_bound"] + 1e-15)

    def test_no_sign_change_and_endpoint_root(self):
        with self.assertRaises(EngineError):
            ri.bisection("x**2 + 1", -1.0, 1.0)
        with self.assertRaises(EngineError):
            ri.bisection("x", 1.0, 0.0)
        r = ri.bisection("x - 1", 1.0, 3.0)
        self.assertEqual((r["status"], r["root"]), ("endpoint_root", 1.0))


class TestOpenMethods(unittest.TestCase):
    def test_newton_square_root_quadratic_convergence(self):
        r = ri.newton_raphson("x**2 - 2", 1.0)
        self.assertTrue(r["converged"])
        self.assertAlmostEqual(r["root"], math.sqrt(2), places=14)
        errs = [abs(x - math.sqrt(2)) for x in r["iterates"]]
        for e0, e1 in zip(errs[1:3], errs[2:4]):
            self.assertAlmostEqual(e1 / e0 ** 2, 1 / (2 * math.sqrt(2)), delta=0.05)  # C = f''/(2f')
        self.assertEqual(r["derivative"], "2*x")

    def test_newton_matches_mpmath_and_flags_zero_derivative(self):
        r = ri.newton_raphson("cos(x) - x", 1.0)
        self.assertAlmostEqual(r["root"], ref.root_near("cos(x) - x", 0.7), places=12)
        for s in r["steps"]:
            self.assertAlmostEqual(s["df"], ref.mp_derivative("cos(x) - x", s["x"]), places=10)
        self.assertEqual(ri.newton_raphson("x**2 - 1", 0.0)["status"], "zero_derivative")

    def test_secant_converges_superlinearly(self):
        r = ri.secant("x**3 - x - 2", 1.0, 2.0)
        want = ref.root_in_bracket("x**3 - x - 2", 1.0, 2.0)
        self.assertTrue(r["converged"])
        self.assertAlmostEqual(r["root"], want, places=12)
        self.assertLess(r["iterations"], 12)
        self.assertEqual(ri.secant("x**2 - 4", -1.0, 1.0)["status"], "flat_secant")
        with self.assertRaises(EngineError):
            ri.secant("x", 1.0, 1.0)

    def test_fixed_point_contraction_and_divergence(self):
        r = ri.fixed_point("cos(x)", 1.0, tol=1e-12, max_iter=200)
        want = ref.root_near("cos(x) - x", 0.74)
        self.assertTrue(r["converged"])
        self.assertAlmostEqual(r["limit"], want, places=10)
        self.assertAlmostEqual(r["g_prime_at_limit"], -math.sin(want), places=9)
        self.assertAlmostEqual(r["increment_ratios"][-5], math.sin(want), delta=1e-3)  # linear rate |g'(x*)|
        d = ri.fixed_point("x**2", 1.5, max_iter=60)
        self.assertEqual(d["status"], "diverged")
        self.assertFalse(d["converged"])
        self.assertEqual(ri.fixed_point("sqrt(x)", -4.0)["status"], "left_domain")
        jsonable(r)


class TestInterpolation(unittest.TestCase):
    NODES = ([-1.0, 0.0, 1.5, 2.0], [2.0, -1.0, 0.5, 3.0])

    def test_lagrange_matches_exact_interpolant(self):
        xs, ys = self.NODES
        r = ri.lagrange_interpolation(xs, ys, x_eval=0.75)
        np.testing.assert_allclose(r["coefficients"], ref.exact_interpolant(xs, ys), atol=1e-12)
        self.assertAlmostEqual(r["p_eval"], ref.exact_interpolant_value(xs, ys, 0.75), places=12)
        self.assertAlmostEqual(float(np.sum(r["basis_at_eval"])), 1.0, places=12)   # partition of unity
        np.testing.assert_allclose(r["basis_coefficients"] @ np.vander(xs, increasing=True).T, np.eye(4), atol=1e-12)
        self.assertLess(r["node_residual"], 1e-12)

    def test_newton_coefficients_and_nested_evaluation(self):
        xs, ys = self.NODES
        r = ri.newton_interpolation(xs, ys, x_eval=0.75)
        np.testing.assert_allclose(r["coefficients"], ref.newton_coefficients(xs, ys), atol=1e-12)
        self.assertAlmostEqual(r["p_eval"], ref.exact_interpolant_value(xs, ys, 0.75), places=12)
        lag = ri.lagrange_interpolation(xs, ys)
        np.testing.assert_allclose(r["p"], lag["p"], atol=1e-10)
        for k in range(4):   # p_k interpolates the first k+1 nodes
            np.testing.assert_allclose(np.interp(xs[: k + 1], r["x"], r["partial"][k]), ys[: k + 1], atol=0.05)

    def test_rejects_repeated_or_mismatched_nodes(self):
        with self.assertRaises(EngineError):
            ri.lagrange_interpolation([0.0, 1.0, 1.0], [1.0, 2.0, 3.0])
        with self.assertRaises(EngineError):
            ri.divided_differences([0.0, 1.0], [1.0])
        with self.assertRaises(EngineError):
            ri.newton_interpolation(list(range(13)), list(range(13)))


if __name__ == "__main__":
    unittest.main()
