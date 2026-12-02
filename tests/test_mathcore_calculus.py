"""Calculus engine versus independent oracles (mpmath differentiation, exact SymPy, Monte Carlo)."""
from __future__ import annotations

import math
import unittest

import numpy as np

from studio.mathcore import calculus as ca
from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.reference import calculus_ref as ref

XY = ("x", "y")
XYZ = ("x", "y", "z")
SCALARS_2D = [
    ("x**2*y + sin(y)", (1.0, 2.0)),
    ("exp(x*y) - 3*x", (0.3, -0.7)),
    ("log(1 + x**2 + y**2)*cos(x)", (-1.2, 0.4)),
    ("x**3 - 3*x*y**2 + sqrt(4 + x*y)", (0.5, 1.5)),
    ("arctan(y/(1 + x**2)) + tanh(x - y)", (0.8, -0.25)),
]
SCALARS_3D = [
    ("x*y*z + exp(z)", (1.0, -1.0, 0.5)),
    ("sin(x + 2*y)*cos(z) + x**2*z", (0.2, 0.3, -0.9)),
    ("sqrt(1 + x**2 + y**2 + z**2)", (1.5, -0.5, 2.0)),
]
SPHERE = ["sin(u)*cos(v)", "sin(u)*sin(v)", "cos(u)"]


class TestDifferentialCalculus(unittest.TestCase):
    def test_partials_and_gradient_match_numeric_differentiation(self):
        for f, p in SCALARS_2D:
            r = ca.partial_derivatives(f, XY, p)
            want = ref.mp_gradient(f, XY, p)
            self.assertAlmostEqual(r["partial_values"]["x"], want[0], places=9)
            self.assertAlmostEqual(r["partial_values"]["y"], want[1], places=9)
            self.assertAlmostEqual(r["value"], ref.mp_value(f, XY, p), places=12)
            g = ca.gradient(f, p, XY)
            np.testing.assert_allclose(g["gradient"], want, atol=1e-9)
            self.assertAlmostEqual(g["magnitude"], float(np.linalg.norm(want)), places=9)
        for f, p in SCALARS_3D:
            np.testing.assert_allclose(ca.gradient(f, p, XYZ)["gradient"], ref.mp_gradient(f, XYZ, p), atol=1e-9)

    def test_directional_derivative(self):
        for (f, p), d in zip(SCALARS_2D, [(1, 1), (3, -4), (0, 2), (-1, 0.5), (2, 7)]):
            r = ca.directional_derivative(f, p, d, XY)
            self.assertAlmostEqual(r["derivative"], ref.mp_directional(f, XY, p, d), places=9)
            self.assertAlmostEqual(np.linalg.norm(r["unit_direction"]), 1.0, places=12)
            self.assertLessEqual(abs(r["derivative"]), r["max_rate"] + 1e-12)  # |D_u f| <= |∇f|
            mid = len(r["slice_t"]) // 2
            self.assertAlmostEqual(r["slice_values"][mid], r["value"], places=12)
        f, p = SCALARS_3D[1]
        self.assertAlmostEqual(ca.directional_derivative(f, p, (1, 2, 2), XYZ)["derivative"],
                               ref.mp_directional(f, XYZ, p, (1, 2, 2)), places=9)
        with self.assertRaises(EngineError):
            ca.directional_derivative("x*y", (0, 0), (0, 0))

    def test_hessian_matches_numeric_and_is_symmetric(self):
        for f, p in SCALARS_2D[:4]:
            h = ca.hessian(f, p, XY)
            np.testing.assert_allclose(h["hessian"], ref.mp_hessian(f, XY, p), atol=1e-7)
            np.testing.assert_allclose(h["hessian"], h["hessian"].T)
        f, p = SCALARS_3D[0]
        np.testing.assert_allclose(ca.hessian(f, p, XYZ)["hessian"], ref.mp_hessian(f, XYZ, p), atol=1e-7)
        self.assertEqual(ca.hessian("x**2 - y**2", (0, 0))["classification"], "saddle")
        self.assertEqual(ca.hessian("-(x**2) - 2*y**2", (1, 1))["classification"], "maximum")

    def test_jacobian_matrix_and_determinant(self):
        cases = [(["x**2 - y", "x*y"], XY, (1.5, -0.5)),
                 (["exp(x)*cos(y)", "exp(x)*sin(y)"], XY, (0.3, 1.1)),
                 (["x*y*z", "x + y**2", "sin(z)*x"], XYZ, (0.4, 1.2, -0.6))]
        for comps, names, p in cases:
            j = ca.jacobian(comps, p, names)
            want = np.array(ref.mp_jacobian(comps, names, p))
            np.testing.assert_allclose(j["matrix"], want, atol=1e-9)
            self.assertAlmostEqual(j["determinant"], float(np.linalg.det(want)), places=8)
        rect = ca.jacobian(["x + y", "x*y", "x - y"], (1, 2), XY)
        self.assertEqual(rect["shape"], [3, 2])
        self.assertNotIn("determinant", rect)

    def test_coordinate_jacobians_match_closed_forms(self):
        self.assertEqual(ca.coordinate_jacobian("polar")["determinant"], "r")
        self.assertEqual(ca.coordinate_jacobian("cylindrical")["determinant"], "r")
        self.assertEqual(ca.coordinate_jacobian("spherical")["determinant"], "rho**2*sin(phi)")
        names, comps = ca.COORDINATE_SYSTEMS["spherical"]
        p = (2.0, 0.7, 1.3)
        got = ca.jacobian_determinant(comps, names, p)["value"]
        self.assertAlmostEqual(got, float(np.linalg.det(np.array(ref.mp_jacobian(comps, names, p)))), places=9)
        self.assertAlmostEqual(got, 4.0 * math.sin(0.7), places=12)
        # A shear-scale map has a constant determinant.
        self.assertEqual(ca.jacobian_determinant(["2*u + v", "u - 3*v"], ("u", "v"))["determinant"], "-7")

    def test_chain_rule_equals_direct_composition(self):
        cases = [("x**2*y", ["cos(t)", "sin(t)"], 0.7, XY),
                 ("exp(x)*sin(y)", ["t**2", "3*t - 1"], -0.4, XY),
                 ("x*y + z**2", ["cos(t)", "t", "exp(t)"], 1.1, XYZ)]
        for f, inner, t0, names in cases:
            r = ca.chain_rule(f, inner, t0, names)
            self.assertAlmostEqual(r["derivative"], ref.mp_composite_derivative(f, inner, t0, names), places=9)
            self.assertAlmostEqual(float(np.sum(r["gradient"] * r["velocity"])), r["derivative"], places=12)
        with self.assertRaises(EngineError):
            ca.chain_rule("x*y", ["t"], 0.0)

    def test_tangent_plane_and_quadratic_linearization_error(self):
        for f, p in SCALARS_2D[:3]:
            tp = ca.tangent_plane(f, p, radius=0.5)
            gx, gy = ref.mp_gradient(f, XY, p)
            self.assertAlmostEqual(tp["fx"], gx, places=9)
            self.assertAlmostEqual(tp["fy"], gy, places=9)
            # Linearization error is O(h^2).
            self.assertTrue(np.all(np.abs(tp["observed_orders"][-4:] - 2.0) < 0.15), tp["observed_orders"])
            c = tp["plane"].shape[0] // 2
            self.assertAlmostEqual(tp["plane"][c, c], tp["value"], places=12)

    def test_gradient_field_and_contours(self):
        f = "x**2 - x*y + sin(y)"
        gf = ca.gradient_field(f, (-1, 1), (-2, 2), n=7)
        for i, j in [(0, 0), (3, 4), (6, 2)]:
            p = (gf["X"][i, j], gf["Y"][i, j])
            want = ref.mp_gradient(f, XY, p)
            self.assertAlmostEqual(gf["U"][i, j], want[0], places=9)
            self.assertAlmostEqual(gf["V"][i, j], want[1], places=9)
        cg = ca.contour_grid("x**2 + y**2", (-1, 1), (-1, 1), n=41, levels=[0.25, 0.5])
        self.assertAlmostEqual(cg["Z"][20, 20], 0.0)
        self.assertTrue(np.all(cg["crossing_cells"] > 0))
        self.assertEqual(len(ca.contour_grid("x*y", (-1, 1), (-1, 1), levels=5)["levels"]), 5)
        with self.assertRaises(EngineError):
            ca.gradient_field(f, (-1, 1), (-1, 1), n=402)


class TestOptimization(unittest.TestCase):
    def test_critical_points_match_exact_solve_and_d_test(self):
        cases = [("x**3 - 3*x + y**2", (-2, 2), (-2, 2)),
                 ("x**3 + y**3 - 3*x*y", (-2, 2), (-2, 2)),
                 ("x**4 + y**4 - 4*x*y", (-2, 2), (-2, 2)),
                 ("x**2 + x*y + y**2 - 3*x", (-3, 3), (-3, 3)),
                 ("-(x**2) - y**2 + 2*x*y**2", (-2, 2), (-2, 2))]
        for f, xr, yr in cases:
            got = ca.critical_points(f, xr, yr, seeds_per_axis=10)["points"]
            want = [w for w in ref.exact_critical_points(f) if xr[0] <= w[0] <= xr[1] and yr[0] <= w[1] <= yr[1]]
            self.assertEqual(len(got), len(want), (f, [g["point"] for g in got], want))
            for g, w in zip(got, want):
                np.testing.assert_allclose(g["point"], w[:2], atol=1e-8)
                self.assertEqual(g["classification"], w[2], f)
                self.assertGreaterEqual(len(g["newton_path"]), 1)

    def test_degenerate_critical_point(self):
        pts = ca.critical_points("x**4 + y**4", (-1, 1.3), (-1, 1.2))["points"]
        self.assertEqual(len(pts), 1)
        np.testing.assert_allclose(pts[0]["point"], [0, 0], atol=1e-6)
        self.assertEqual(pts[0]["classification"], "degenerate")

    def test_lagrange_multipliers_match_exact_solve(self):
        cases = [("x*y", "x**2 + y**2 - 1"), ("x + 2*y", "x**2 + y**2 - 5"),
                 ("x**2 + y**2", "x + y - 2"), ("x**2*y", "x**2 + 2*y**2 - 6")]
        for f, g in cases:
            got = ca.lagrange_multipliers(f, g, (-4, 4), (-4, 4), seeds_per_axis=10)
            want = ref.exact_lagrange(f, g)
            got_sorted = sorted((tuple(c["point"]) + (c["lambda"], c["objective"]) for c in got["candidates"]))
            self.assertEqual(len(got_sorted), len(want), (f, g, got_sorted, want))
            np.testing.assert_allclose(got_sorted, want, atol=1e-8)
            for c in got["candidates"]:
                self.assertLess(abs(c["constraint_residual"]), 1e-10)
                np.testing.assert_allclose(c["grad_f"], c["lambda"] * c["grad_g"], atol=1e-8)
            self.assertAlmostEqual(got["maximum"]["objective"], max(w[3] for w in want), places=9)
            self.assertAlmostEqual(got["minimum"]["objective"], min(w[3] for w in want), places=9)


class TestIntegration(unittest.TestCase):
    def test_double_integrals_rectangle_and_variable_bounds(self):
        # sqrt(x) has an endpoint singularity in its derivative, so Gauss-Legendre converges algebraically.
        cases = [("x*y**2 + 1", (0, 2), (-1, 3), 10),
                 ("sin(x)*cos(y)", (0, 1.5), (0, 2.0), 10),
                 ("x*y", (0, 1), (0, "x"), 10),
                 ("x + y**2", (0, 2), ("x**2/4", "sqrt(x)"), 6),
                 ("exp(x)", (0, 1), ("-x", "x**2"), 10)]
        for f, xr, yb, places in cases:
            got = ca.double_integral(f, xr, yb, order=24)["value"]
            want = ref.exact_integral(f, [("y", yb[0], yb[1]), ("x", xr[0], xr[1])], XY)
            self.assertAlmostEqual(got, want, places=places, msg=f)
        mc, se = ref.monte_carlo_integral("exp(-x*y)", [(0, 1), (0, 1)], XY, samples=200_000, seed=3,
                                          indicator="y <= x")
        got = ca.double_integral("exp(-x*y)", (0, 1), (0, "x"))["value"]
        self.assertLess(abs(got - mc), 5 * se)

    def test_triple_integrals(self):
        cases = [("1", (0, 1), (0, "1 - x"), (0, "1 - x - y")),
                 ("x*y*z", (0, 1), (0, 2), (0, 3)),
                 ("x + z", (0, 1), (0, "x"), ("x*y", "1 + y"))]
        for f, xr, yb, zb in cases:
            got = ca.triple_integral(f, xr, yb, zb, order=12)["value"]
            want = ref.exact_integral(f, [("z", zb[0], zb[1]), ("y", yb[0], yb[1]), ("x", xr[0], xr[1])], XYZ)
            self.assertAlmostEqual(got, want, places=10, msg=f)
        mc, se = ref.monte_carlo_integral("exp(-(x**2 + y**2 + z**2))", [(-1, 1)] * 3, XYZ, samples=200_000, seed=5)
        got = ca.triple_integral("exp(-(x**2 + y**2 + z**2))", (-1, 1), (-1, 1), (-1, 1), order=16)["value"]
        self.assertLess(abs(got - mc), 5 * se)

    def test_polar_cylindrical_spherical_integrals(self):
        pi = math.pi
        # Disk area, Gaussian over a disk, cone-ish cylinder region, ball volume and moment.
        self.assertAlmostEqual(ca.coordinate_integral("1", "polar", [(0, 2), (0, 2 * pi)])["value"], 4 * pi, places=12)
        self.assertAlmostEqual(ca.coordinate_integral("exp(-(x**2 + y**2))", "polar", [(0, 1), (0, 2 * pi)])["value"],
                               pi * (1 - math.exp(-1)), places=12)
        self.assertAlmostEqual(ca.coordinate_integral("x**2", "polar", [(0, 1), (0, pi / 2)])["value"],
                               ref.exact_integral("r**3*cos(theta)**2", [("r", 0, 1), ("theta", 0, "pi/2")],
                                                  ("r", "theta")), places=12)
        self.assertAlmostEqual(ca.coordinate_integral("z*(x**2 + y**2)", "cylindrical",
                                                      [(0, 2), (0, 2 * pi), (0, 3)])["value"],
                               2 * pi * (2**4 / 4) * (9 / 2), places=10)
        self.assertAlmostEqual(ca.coordinate_integral("1", "spherical", [(0, 2), (0, pi), (0, 2 * pi)])["value"],
                               4 / 3 * pi * 8, places=11)
        self.assertAlmostEqual(ca.coordinate_integral("z**2", "spherical", [(0, 1), (0, pi), (0, 2 * pi)])["value"],
                               4 * pi / 15, places=12)
        self.assertAlmostEqual(ca.coordinate_integral("r", "polar", [(0, 1), (0, 2 * pi)], native=True)["value"],
                               2 * pi / 3, places=12)  # native integrand r times Jacobian r
        mc, se = ref.monte_carlo_integral("x**2 + y**2", [(-1, 1), (-1, 1)], XY, samples=200_000, seed=7,
                                          indicator="x**2 + y**2 <= 1")
        got = ca.coordinate_integral("x**2 + y**2", "polar", [(0, 1), (0, 2 * pi)])["value"]
        self.assertAlmostEqual(got, pi / 2, places=12)
        self.assertLess(abs(got - mc), 5 * se)
        with self.assertRaises(EngineError):
            ca.coordinate_integral("1", "spherical", [(0, 1), (0, 4), (0, 1)])
        with self.assertRaises(EngineError):
            ca.coordinate_integral("1", "toroidal", [(0, 1), (0, 1)])

    def test_gauss_legendre_exact_degree(self):
        gl = ca.gauss_legendre(5, 0.0, 2.0)
        for k in range(10):
            self.assertAlmostEqual(float(gl["weights"] @ gl["nodes"] ** k), 2 ** (k + 1) / (k + 1), places=10)
        self.assertNotAlmostEqual(float(gl["weights"] @ gl["nodes"] ** 10), 2**11 / 11, places=6)
        with self.assertRaises(EngineError):
            ca.gauss_legendre(65)


class TestTaylor(unittest.TestCase):
    def test_taylor_coefficients_match_mpmath(self):
        cases = [("exp(x)", 0.0, 8), ("sin(x)", 0.5, 7), ("log(1 + x)", 0.2, 6), ("1/(1 - x)", -0.5, 6),
                 ("sqrt(1 + x**2)", 1.0, 5), ("arctan(x)", 0.0, 9)]
        for f, x0, deg in cases:
            r = ca.taylor_polynomial(f, x0, deg)
            np.testing.assert_allclose(r["coefficients"], ref.mp_taylor_coefficients(f, x0, deg), atol=1e-10, rtol=1e-9)
            self.assertEqual(r["partial_sums"].shape, (deg + 1, 201))
        # Error shrinks as degree grows for an entire function.
        errs = [ca.taylor_polynomial("cos(x)", 0, d, x_range=(-1, 1))["max_error"] for d in (2, 4, 6, 8)]
        self.assertTrue(all(a > b for a, b in zip(errs, errs[1:])))
        self.assertLess(errs[-1], 1 / math.factorial(10) * 1.01)  # Lagrange remainder bound
        with self.assertRaises(EngineError):
            ca.taylor_polynomial("abs(x)", 0.0, 3)
        with self.assertRaises(EngineError):
            ca.taylor_polynomial("exp(x)", 0.0, 21)

    def test_second_order_taylor_in_two_variables(self):
        for f, p in SCALARS_2D[:3]:
            r = ca.taylor_2d(f, p, radius=0.4)
            np.testing.assert_allclose(r["gradient"], ref.mp_gradient(f, XY, p), atol=1e-9)
            np.testing.assert_allclose(r["hessian"], ref.mp_hessian(f, XY, p), atol=1e-7)
            self.assertTrue(np.all(np.abs(r["quadratic_orders"][-4:] - 3.0) < 0.2), r["quadratic_orders"])
            self.assertTrue(np.all(r["quadratic_errors"][2:] < r["linear_errors"][2:]))


class TestNumericalMethods(unittest.TestCase):
    def test_riemann_trapezoid_simpson_match_exact_rational_sums(self):
        for f, a, b, n in [("x**2", 0, 1, 4), ("x**3 - 2*x", -1, 2, 6), ("1/(1 + x)", 0, 2, 8)]:
            for rule in ("left", "right", "midpoint"):
                self.assertAlmostEqual(ca.riemann_sum(f, a, b, n, rule)["value"],
                                       ref.exact_riemann_sum(f, a, b, n, rule), places=12)
            self.assertAlmostEqual(ca.trapezoid(f, a, b, n)["value"], ref.exact_riemann_sum(f, a, b, n, "trapezoid"),
                                   places=12)
            self.assertAlmostEqual(ca.simpson(f, a, b, n)["value"], ref.exact_riemann_sum(f, a, b, n, "simpson"),
                                   places=12)
        r = ca.riemann_sum("x", 0, 1, 10, "left")
        self.assertAlmostEqual(float(np.sum(r["areas"])), r["value"], places=14)

    def test_simpson_exact_for_cubics(self):
        for f, a, b in [("x**3", 0, 2), ("4*x**3 - x**2 + 7", -1, 3), ("(x - 1)**3 + x", 0.5, 1.75)]:
            exact = ref.exact_integral(f, [("x", a, b)], ("x",))
            self.assertAlmostEqual(ca.simpson(f, a, b, 2)["value"], exact, places=11)
            self.assertAlmostEqual(ca.integrate_1d(f, a, b, order=2)["value"], exact, places=11)
        self.assertNotAlmostEqual(ca.simpson("x**4", 0, 1, 2)["value"], 0.2, places=4)
        with self.assertRaises(EngineError):
            ca.simpson("x", 0, 1, 3)

    def test_quadrature_convergence_orders(self):
        exact = ref.exact_integral("exp(x)*sin(x)", [("x", 0, 2)], ("x",))
        expect = {"left": 1.0, "right": 1.0, "midpoint": 2.0, "trapezoid": 2.0, "simpson": 4.0}
        for rule, order in expect.items():
            t = ca.quadrature_error_table("exp(x)*sin(x)", 0, 2, [8, 16, 32, 64], rule)
            self.assertAlmostEqual(t["exact"], exact, places=12)
            self.assertTrue(np.all(np.abs(t["observed_orders"] - order) < 0.15), (rule, t["observed_orders"]))
        with self.assertRaises(EngineError):
            ca.quadrature_error_table("x", 0, 1, [8, 4], "trapezoid")

    def test_numerical_differentiation_orders(self):
        hs = [0.1, 0.05, 0.025, 0.0125]
        for f, x0 in [("exp(x)", 1.0), ("sin(3*x)", 0.4), ("x**4 - x", -0.7)]:
            for scheme, order, deriv in [("forward", 1, 1), ("backward", 1, 1), ("central", 2, 1),
                                         ("second_central", 2, 2)]:
                t = ca.derivative_error_table(f, x0, hs, scheme)
                self.assertAlmostEqual(t["exact"], ref.exact_derivative(f, x0, deriv), places=9)
                self.assertTrue(np.all(np.abs(t["observed_orders"] - order) < 0.2), (f, scheme, t["observed_orders"]))
            nd = ca.numerical_derivative(f, x0, 1e-5, "central")
            self.assertAlmostEqual(nd["value"], ref.exact_derivative(f, x0), places=7)
        with self.assertRaises(EngineError):
            ca.numerical_derivative("x", 0, 0.0)


class TestVectorCalculus(unittest.TestCase):
    FIELDS_3D = [["x*y", "y*z**2", "sin(x*z)"], ["exp(x)*y", "x - z", "y**2*z"], ["x**2", "y**2", "z**2"]]
    FIELDS_2D = [["x*y**2", "x**3 + y"], ["sin(y)", "exp(x*y)"], ["-y", "x"]]

    def test_divergence_and_curl_match_numeric(self):
        p3 = (0.3, -1.2, 0.8)
        for F in self.FIELDS_3D:
            self.assertAlmostEqual(ca.divergence(F, p3)["value"], ref.mp_divergence(F, XYZ, p3), places=9)
            np.testing.assert_allclose(ca.curl(F, p3)["value"], ref.mp_curl(F, XYZ, p3), atol=1e-9)
        p2 = (0.6, -0.4)
        for F in self.FIELDS_2D:
            self.assertAlmostEqual(ca.divergence(F, p2)["value"], ref.mp_divergence(F, XY, p2), places=9)
            self.assertAlmostEqual(ca.curl(F, p2)["value"], ref.mp_curl(F, XY, p2), places=9)
        # div(curl F) = 0 identity, checked numerically on the engine's symbolic curl.
        for F in self.FIELDS_3D:
            c = ca.curl(F)["expression"]
            self.assertAlmostEqual(ref.mp_divergence(c, XYZ, p3), 0.0, places=8)

    def test_line_and_work_integrals_match_exact(self):
        pi = math.pi
        cases = [(["y", "x"], ["t", "t**2"], (0, 1), "0", "1", XY),
                 (["-y", "x"], ["cos(t)", "sin(t)"], (0, 2 * pi), "0", "2*pi", XY),
                 (["x*y", "z", "x**2"], ["cos(t)", "sin(t)", "t"], (0, pi), "0", "pi", XYZ),
                 (["y**2", "x*y"], ["t**3", "1 - t"], (-1, 1), "-1", "1", XY)]
        for F, curve, tr, lo, hi, names in cases:
            got = ca.work_integral(F, curve, tr)["value"]
            self.assertAlmostEqual(got, ref.exact_work(F, curve, (lo, hi), names), places=10, msg=str(F))
        self.assertAlmostEqual(ca.line_integral("x**2 + y**2", ["2*cos(t)", "2*sin(t)"], (0, 2 * pi))["value"],
                               ref.exact_scalar_line("x**2 + y**2", ["2*cos(t)", "2*sin(t)"], ("0", "2*pi"), XY),
                               places=10)
        seg = ca.line_integral("x + y", ["t", "2*t"], (0, 1))
        self.assertAlmostEqual(seg["value"], ref.exact_scalar_line("x + y", ["t", "2*t"], (0, 1), XY), places=12)
        self.assertAlmostEqual(seg["arc_length"], math.sqrt(5), places=12)
        helix = ca.line_integral("z", ["cos(t)", "sin(t)", "t"], (0, 2 * pi))
        self.assertAlmostEqual(helix["value"], math.sqrt(2) * 2 * pi**2, places=10)

    def test_flux_across_curve(self):
        pi = math.pi
        # Outward flux of (x, y) across circle radius 2 = ∬ div = 2 * area.
        self.assertAlmostEqual(ca.flux_across_curve(["x", "y"], ["2*cos(t)", "2*sin(t)"], (0, 2 * pi))["value"],
                               8 * pi, places=10)
        self.assertAlmostEqual(ca.flux_across_curve(["-y", "x"], ["cos(t)", "sin(t)"], (0, 2 * pi))["value"],
                               0.0, places=12)
        self.assertAlmostEqual(ca.flux_across_curve(["x**3", "y"], ["cos(t)", "sin(t)"], (0, 2 * pi))["value"],
                               ref.exact_integral("3*r**3*cos(th)**2 + r", [("r", 0, 1), ("th", 0, "2*pi")], ("r", "th")),
                               places=10)

    def test_surface_integrals_and_flux(self):
        pi = math.pi
        self.assertAlmostEqual(ca.surface_integral("1", SPHERE, (0, pi), (0, 2 * pi))["value"], 4 * pi, places=10)
        self.assertAlmostEqual(ca.surface_integral("z**2", SPHERE, (0, pi), (0, 2 * pi))["value"], 4 * pi / 3, places=10)
        graph = ["u", "v", "u**2 + v"]  # z = x^2 + y over the unit square
        cases = [(["x", "y", "z"], SPHERE, (0, pi), (0, 2 * pi), ("0", "pi"), ("0", "2*pi")),
                 (["0", "0", "z"], SPHERE, (0, pi / 2), (0, 2 * pi), ("0", "pi/2"), ("0", "2*pi")),
                 (["y", "-x", "1"], graph, (0, 1), (0, 1), (0, 1), (0, 1)),
                 (["x*z", "y", "z**2"], graph, (0, 1), (-1, 1), (0, 1), (-1, 1))]
        for F, S, ur, vr, ue, ve in cases:
            got = ca.surface_flux(F, S, ur, vr)["value"]
            self.assertAlmostEqual(got, ref.exact_surface_flux(F, S, ue, ve), places=10, msg=str(F))

    def test_potential_function_and_path_independence(self):
        fields = [(["2*x*y + z", "x**2", "x + 2*z"], XYZ),
                  (["y*cos(x*y)", "x*cos(x*y) + 2*y"], XY),
                  (["exp(x)*sin(y)", "exp(x)*cos(y)"], XY)]
        paths = {2: [["t", "t"], ["t**3", "sin(pi*t/2)"]], 3: [["t", "t", "t"], ["t**2", "t**3", "sin(pi*t/2)"]]}
        for F, names in fields:
            pot = ca.potential_function(F, names)
            self.assertTrue(pot["conservative"])
            dphi = ref.mp_value(pot["potential"], names, [1.0] * len(names)) - ref.mp_value(pot["potential"], names,
                                                                                             [0.0] * len(names))
            works = [ca.work_integral(F, c, (0, 1))["value"] for c in paths[len(names)]]
            for w in works:
                self.assertAlmostEqual(w, dphi, places=10)
            self.assertAlmostEqual(ref.exact_work(F, paths[len(names)][0], (0, 1), names), dphi, places=10)
            for p in [(0.3, -0.8, 1.1)[: len(names)], (1.4, 0.2, -0.5)[: len(names)]]:
                np.testing.assert_allclose(ref.mp_gradient(pot["potential"], names, p),
                                           [ref.mp_value(c, names, p) for c in F], atol=1e-9)
        self.assertFalse(ca.potential_function(["-y", "x"])["conservative"])
        self.assertFalse(ca.potential_function(["y", "z", "y"])["conservative"])

    def test_conservative_test_on_box(self):
        self.assertTrue(ca.conservative_test(["y*cos(x*y)", "x*cos(x*y)"], [(-1, 1), (-1, 1)])["conservative"])
        r = ca.conservative_test(["-y", "x", "0"], [(-1, 1)] * 3)
        self.assertFalse(r["conservative"])
        self.assertAlmostEqual(r["max_abs_curl"], 2.0)
        # The vortex field has zero curl away from the origin; on a box avoiding it the test passes.
        vortex = ["-y/(x**2 + y**2)", "x/(x**2 + y**2)"]
        self.assertTrue(ca.conservative_test(vortex, [(1, 2), (-1, 1)])["conservative"])
        with self.assertRaises(EngineError):
            ca.conservative_test(vortex, [(-1, 1), (-1, 1)], samples=9)  # grid hits the singularity

    def test_greens_theorem_both_sides(self):
        regions = [{"kind": "type1", "x_range": (0, 1), "y_bounds": ("x**2", "x")},
                   {"kind": "type1", "x_range": (-1, 2), "y_bounds": (0, 3)},
                   {"kind": "type1", "x_range": (0, math.pi), "y_bounds": ("-1", "sin(x)")},
                   {"kind": "disk", "center": (0.5, -0.3), "radius": 1.5}]
        for F in self.FIELDS_2D:
            for reg in regions:
                g = ca.greens_theorem(F, reg)
                self.assertAlmostEqual(g["line_integral"], g["double_integral"], places=9, msg=(F, reg))
                self.assertAlmostEqual(g["outward_flux"], g["divergence_integral"], places=9, msg=(F, reg))
        g = ca.greens_theorem(["x*y**2", "x**3 + y"], regions[0])
        self.assertAlmostEqual(g["double_integral"],
                               ref.exact_integral("3*x**2 - 2*x*y", [("y", "x**2", "x"), ("x", 0, 1)], XY), places=12)
        self.assertAlmostEqual(ca.greens_theorem(["-y", "x"], regions[3])["line_integral"], 2 * math.pi * 1.5**2,
                               places=10)
        with self.assertRaises(EngineError):
            ca.greens_theorem(["-y", "x"], {"kind": "type1", "x_range": (0, 1), "y_bounds": ("x", "x**2")})
        with self.assertRaises(EngineError):
            ca.greens_theorem(["-y", "x"], {"kind": "annulus"})

    def test_divergence_theorem_both_sides(self):
        box = {"kind": "box", "ranges": [(0, 1), (-1, 2), (0, 0.5)]}
        ball = {"kind": "sphere", "center": (1.0, -0.5, 0.2), "radius": 1.3}
        for F in self.FIELDS_3D:
            for reg in (box, ball):
                d = ca.divergence_theorem(F, reg)
                self.assertAlmostEqual(d["flux"], d["volume_integral"], places=8, msg=(F, reg["kind"]))
        d = ca.divergence_theorem(["x**2", "y**2", "z**2"], box)
        self.assertAlmostEqual(d["volume_integral"],
                               ref.exact_integral("2*x + 2*y + 2*z", [("z", 0, 0.5), ("y", -1, 2), ("x", 0, 1)], XYZ),
                               places=12)
        self.assertEqual(len(d["faces"]), 6)
        self.assertAlmostEqual(ca.divergence_theorem(["x", "y", "z"], {"kind": "sphere", "center": (0, 0, 0),
                                                                       "radius": 2})["flux"], 32 * math.pi, places=10)

    def test_stokes_theorem_both_sides(self):
        pi = math.pi
        surfaces = [(SPHERE, (0, pi / 2), (0, 2 * pi)),                                    # upper hemisphere
                    (["u", "v", "u**2 - v**2"], (-1, 1), (-1, 1)),                       # saddle graph
                    (["v*cos(u)", "v*sin(u)", "2 - v"], (0, 2 * pi), (0.5, 1.5))]        # conical band
        for F in self.FIELDS_3D + [["-y", "x", "z"], ["y*z", "x*z", "x*y"]]:
            for S, ur, vr in surfaces:
                s = ca.stokes_theorem(F, S, ur, vr)
                self.assertAlmostEqual(s["surface_integral"], s["line_integral"], places=8, msg=(F, S))
        s = ca.stokes_theorem(["-y", "x", "z"], SPHERE, (0, pi / 2), (0, 2 * pi))
        self.assertAlmostEqual(s["line_integral"], 2 * pi, places=10)
        curl_flux = ref.exact_surface_flux(["0", "0", "2"], SPHERE, ("0", "pi/2"), ("0", "2*pi"))
        self.assertAlmostEqual(s["surface_integral"], curl_flux, places=10)


class TestBoundsAndRejection(unittest.TestCase):
    def test_unsafe_or_invalid_expressions_rejected(self):
        for bad in ["__import__('os')", "x.real", "[x for x in y]", "lambda: 1", "x +", "", "foo(x)", "1/0"]:
            with self.assertRaises(EngineError, msg=bad):
                ca.partial_derivatives(bad, XY)
        with self.assertRaises(EngineError):
            ca.double_integral("os.system('x')", (0, 1), (0, 1))
        with self.assertRaises(EngineError):
            ca.gradient("x*y", (0, 0), ("x", "x"))
        with self.assertRaises(EngineError):
            ca.gradient("x*y", (0, 0), ("x", "pi"))
        with self.assertRaises(EngineError):
            ca.partial_derivatives("x" * 401, ("x",))

    def test_non_finite_and_out_of_bound_inputs(self):
        with self.assertRaises(EngineError):
            ca.gradient("log(x)", (-1.0, 0.0))
        with self.assertRaises(EngineError):
            ca.double_integral("log(x)", (-1, 1), (0, 1))
        with self.assertRaises(EngineError):
            ca.hessian("x*y", (math.nan, 0))
        with self.assertRaises(EngineError):
            ca.double_integral("x", (1, 0), (0, 1))
        with self.assertRaises(EngineError):
            ca.triple_integral("x", (0, 1), (0, 1), (0, 1), order=65)
        with self.assertRaises(EngineError):
            ca.critical_points("x**2 + y**2", (-1, 1), (-1, 1), seeds_per_axis=21)
        with self.assertRaises(EngineError):
            ca.riemann_sum("x", 0, 1, 5000)
        with self.assertRaises(EngineError):
            ca.riemann_sum("x", 0, 1, 4, "upper")
        with self.assertRaises(EngineError):
            ca.work_integral(["y", "x"], ["t", "t"], (0, 1), panels=65)
        with self.assertRaises(EngineError):
            ca.divergence(["x"], (0,))
        with self.assertRaises(EngineError):
            ca.integrate_1d("sqrt(x)", -1, 1)

    def test_results_are_jsonable(self):
        payloads = [ca.critical_points("x**3 - 3*x + y**2", (-2, 2), (-2, 2)),
                    ca.lagrange_multipliers("x*y", "x**2 + y**2 - 1", (-2, 2), (-2, 2)),
                    ca.greens_theorem(["-y", "x"], {"kind": "disk", "center": (0, 0), "radius": 1}),
                    ca.taylor_polynomial("sin(x)", 0, 5), ca.tangent_plane("x*y", (1, 1))]
        for p in payloads:
            jsonable({k: v for k, v in p.items() if k not in ("observed_orders",)})


if __name__ == "__main__":
    unittest.main()
