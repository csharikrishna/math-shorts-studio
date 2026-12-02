"""Complex-analysis engine versus independent SymPy / closed-form oracles."""
from __future__ import annotations

import cmath
import math
import unittest

import numpy as np
import sympy as sp

from studio.mathcore import complex_analysis as ca
from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.reference import complex_ref as ref

Z = sp.Symbol("z")


class TestComplexExpr(unittest.TestCase):
    def test_safe_evaluator_and_principal_branch(self):
        f = ca.compile_complex("exp(I*z) + z**2 - 3j")
        for z in (0.3 + 0.2j, -1.0, 2j):
            self.assertAlmostEqual(complex(f(z)), cmath.exp(1j * z) + z ** 2 - 3j, places=12)
        log = ca.compile_complex("log(z)")
        self.assertAlmostEqual(complex(log(-1 + 0j)), complex(0, math.pi))       # Arg in (-pi, pi]
        self.assertAlmostEqual(complex(log(complex(-1, -1e-12))).imag, -math.pi, places=6)  # jump across the cut
        self.assertTrue(log.multivalued and log.holomorphic_form)
        self.assertFalse(ca.compile_complex("conj(z)").holomorphic_form)
        self.assertTrue(ca.compile_complex("z**0.5").multivalued)
        for bad in ("__import__('os')", "z.real", "[z]", "lambda z: z", "foo(z)", "w + 1", "'a'", "z if z else 1",
                    "exp(z, 2)", "+".join(["z"] * 200)):
            with self.assertRaises(EngineError, msg=bad):
                ca.compile_complex(bad)

    def test_symbolic_conversion(self):
        expr, z = ca.compile_complex("exp(z)/(z**2 + 1) + 0.5*I").to_sympy()
        self.assertEqual(sp.simplify(expr - (sp.exp(z) / (z ** 2 + 1) + sp.I / 2)), 0)


class TestAlgebra(unittest.TestCase):
    def test_polar_euler_rotation(self):
        for z in (3 + 4j, -2 + 0j, -1 - 1j, 1e-3j):
            p = ca.polar_form(z)
            self.assertAlmostEqual(p["r"], abs(z))
            self.assertAlmostEqual(p["theta"], cmath.phase(z))
            self.assertLess(p["reconstruction_error"], 1e-12)
        self.assertFalse(ca.polar_form(0)["argument_defined"])
        self.assertLess(ca.euler_formula_check(np.linspace(-10, 10, 1001))["max_error"], 1e-14)
        for z, w in ((1 + 1j, 2j), (3 - 1j, -1 - 2j), (-2 + 0.5j, 0.5 + 0.5j)):
            r = ca.multiply_as_rotation(z, w)
            self.assertAlmostEqual(r["product"], z * w)
            self.assertAlmostEqual(r["modulus"], abs(z) * abs(w))
            diff = (r["argument_sum"] - r["principal_argument"]) / (2 * math.pi)
            self.assertAlmostEqual(diff, round(diff), places=12)  # args add modulo 2 pi
            self.assertLess(r["polar_error"], 1e-12)

    def test_roots_and_powers(self):
        for n in (1, 3, 5, 12):
            r = ca.roots_of_unity(n)
            np.testing.assert_allclose(r["roots"], ref.roots_of_unity_closed(n), atol=1e-14)
            self.assertLess(abs(r["sum"]) if n > 1 else abs(r["sum"] - 1), 1e-12)
        for w, n in ((1 + 1j, 5), (-8, 3), (2j, 4)):
            r = ca.nth_roots(w, n)
            self.assertLess(r["max_residual"], 1e-12)
            exact = [complex(sp.N(v)) for v in sp.solve(Z ** n - sp.nsimplify(w), Z)]
            for e in exact:
                self.assertLess(min(abs(e - g) for g in r["roots"]), 1e-10)
        for z, n in ((1 + 1j, 8), (0.9 * cmath.exp(0.3j), 20), (2 - 1j, -3)):
            r = ca.de_moivre_power(z, n)
            self.assertLess(r["error"], 1e-12)
            self.assertEqual(len(r["path"]), abs(n) + 1)
        with self.assertRaises(EngineError):
            ca.nth_roots(1, 0)
        with self.assertRaises(EngineError):
            ca.de_moivre_power(0, -1)

    def test_exp_taylor_partial_sums_spiral_to_euler(self):
        for theta in (0.5, math.pi / 2, 2.5):
            r = ca.exp_taylor_partial_sums(1j * theta, 25)
            self.assertAlmostEqual(r["limit"], complex(sp.N(sp.cos(theta) + sp.I * sp.sin(theta))), places=14)
            self.assertLess(r["errors"][-1], 1e-12)
            self.assertEqual(len(r["partial_sums"]), 26)
            ratio = r["terms"][1:] / r["terms"][:-1]  # each term turns a quarter turn
            np.testing.assert_allclose(np.angle(ratio), np.full(ratio.size, math.pi / 2), atol=1e-12)
        r = ca.exp_taylor_partial_sums(1 - 2j, 30)
        self.assertLess(abs(r["partial_sums"][-1] - cmath.exp(1 - 2j)), 1e-12)
        with self.assertRaises(EngineError):
            ca.exp_taylor_partial_sums(1j, 0)


class TestDifferentiability(unittest.TestCase):
    def test_directional_quotients_agree_only_when_analytic(self):
        phis = np.linspace(0, 2 * math.pi, 13)
        r = ca.directional_difference_quotients("z**3 + exp(z)", 0.4 - 0.7j, phis)
        exact = complex(sp.N(sp.diff(Z ** 3 + sp.exp(Z), Z).subs(Z, sp.Rational(2, 5) - sp.Rational(7, 10) * sp.I)))
        np.testing.assert_allclose(r["quotients"], np.full(phis.size, exact), atol=1e-8)
        self.assertLess(r["spread"], 1e-8)
        c = ca.directional_difference_quotients("conj(z)", 1 + 1j, phis)
        np.testing.assert_allclose(c["quotients"], np.exp(-2j * phis), atol=1e-9)
        self.assertGreater(c["spread"], 1.9)
        with self.assertRaises(EngineError):
            ca.directional_difference_quotients("z", 0, [])

    def test_cauchy_riemann_analytic_vs_conjugate(self):
        pts = [0.3 + 0.2j, -1 + 0.5j, 2 - 1j]
        for src in ("exp(z)", "z**3 - 2*z", "sin(z)*cosh(z)", "1/(z - 5)"):
            v = ca.analyticity_verdict(src, pts)
            self.assertTrue(v["cr_everywhere_sampled"], src)
        x, y = sp.symbols("x y", real=True)
        for p in pts:
            d = ca.cauchy_riemann("z**3 - 2*z", p)
            self.assertAlmostEqual(d["derivative"], 3 * p ** 2 - 2, places=7)
            r = ca.cauchy_riemann("conj(z)", p)
            self.assertFalse(r["satisfied"])
            self.assertAlmostEqual(r["residual_1"], ref.cauchy_riemann_symbolic(x, -y, x, y, p.real, p.imag)[0], places=7)
        # |z|^2 satisfies CR only at the origin
        self.assertTrue(ca.cauchy_riemann("abs(z)**2", 0)["satisfied"])
        self.assertFalse(ca.cauchy_riemann("abs(z)**2", 1 + 1j)["satisfied"])
        self.assertFalse(ca.cauchy_riemann("re(z)", 0.5j)["satisfied"])

    def test_conformal_angles(self):
        g = ca.conformal_grid_image("z**2", re_range=(-1, 1), im_range=(-1, 1), n_lines=9)
        crit = [c for c in g["crossings"] if c["status"] == "critical"]
        self.assertEqual([c["z"] for c in crit], [0j])  # f'(0) = 0: angles double there
        self.assertLess(g["max_angle_error_deg"], 1e-4)
        g = ca.conformal_grid_image("exp(z)", n_lines=7)
        self.assertLess(g["max_angle_error_deg"], 1e-4)
        g = ca.conformal_grid_image("z + 0.5*I*conj(z)", n_lines=5)
        self.assertGreater(g["max_angle_error_deg"], 10)
        grid = ca.evaluate_on_grid("1/z", n_re=21, n_im=21)
        self.assertLess(grid["finite_fraction"], 1.0)  # pole at 0 masked
        jsonable({"h": [line["w"] for line in g["horizontal"]]})


class TestContoursAndResidues(unittest.TestCase):
    def test_cauchy_integral_formula(self):
        for src, sym in (("exp(z)", sp.exp(Z)), ("sin(z) + z**4", sp.sin(Z) + Z ** 4), ("cos(2*z)", sp.cos(2 * Z))):
            for a, n in ((0.2 + 0.1j, 0), (-0.3j, 1), (0.1, 3)):
                integrand = f"({src})/(z - ({a.real} + {a.imag}*I))**{n + 1}"
                got = ca.contour_integral_circle(integrand, 0, 1.0, n=2048)["integral"]
                a_exact = sp.nsimplify(a.real) + sp.I * sp.nsimplify(a.imag)
                self.assertAlmostEqual(got, ref.cauchy_integral_formula(sym, Z, a_exact, n), places=9)
        # Cauchy's theorem on a polygon: analytic integrand integrates to zero
        sq = [1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]
        self.assertLess(abs(ca.contour_integral_polygon("exp(z)*z**2", sq)["integral"]), 1e-12)
        self.assertAlmostEqual(ca.contour_integral_polygon("1/z", sq)["integral"], 2j * math.pi, places=12)
        with self.assertRaises(EngineError):
            ca.contour_integral_circle("1/(z - 1)", 0, 1.0)

    def test_winding_numbers(self):
        loop = ca.circle_points(0, 1, 400)
        self.assertEqual(ca.winding_number(loop, 0.3)["winding_number"], 1)
        self.assertEqual(ca.winding_number(loop, 2.0)["winding_number"], 0)
        twice = np.concatenate([loop, loop])
        self.assertEqual(ca.winding_number(twice, 0)["winding_number"], 2)
        self.assertEqual(ca.winding_number(loop[::-1], 0)["winding_number"], -1)

    def test_residues_numeric_symbolic_and_sympy_agree(self):
        cases = [("1/(z**2*(z - 1))", 1 / (Z ** 2 * (Z - 1)), [0, 1]),
                 ("exp(z)/z**3", sp.exp(Z) / Z ** 3, [0]),
                 ("1/(z**2 + 1)", 1 / (Z ** 2 + 1), [1j, -1j]),
                 ("z/((z - 0.5)**2*(z + 2))", Z / ((Z - sp.Rational(1, 2)) ** 2 * (Z + 2)), [0.5, -2]),
                 ("1/sin(z)", 1 / sp.sin(Z), [0]),
                 ("cos(z)/z**2", sp.cos(Z) / Z ** 2, [0])]
        for src, sym, poles in cases:
            for p in poles:
                p_exact = sp.nsimplify(complex(p).real) + sp.I * sp.nsimplify(complex(p).imag)
                expected = ref.residue(sym, Z, p_exact)
                self.assertAlmostEqual(ca.residue_symbolic(src, p)["residue"], expected, places=12, msg=src)
                self.assertAlmostEqual(ca.residue_numeric(src, p, radius=0.2)["residue"], expected, places=10, msg=src)

    def test_residue_theorem(self):
        cases = [("1/(z*(z - 0.5)*(z - 3))", [0, 0.5, 3], 0, 1.0),
                 ("exp(z)/(z**2 + 1)", [1j, -1j], 0, 2.0),
                 ("exp(z)/(z**2 + 1)", [1j, -1j], 1j, 1.0),
                 ("exp(1/z)", [0], 0, 1.0)]
        for src, sing, c, r in cases:
            out = ca.residue_theorem(src, sing, center=c, radius=r)
            self.assertLess(out["difference"], 1e-9, src)
        self.assertAlmostEqual(ca.residue_theorem("exp(1/z)", [0])["contour_integral"], 2j * math.pi, places=10)

    def test_classification(self):
        expected = {("sin(z)/z", 0): ("removable", 0), ("z/(exp(z) - 1)", 0): ("removable", 0),
                    ("exp(z)", 0): ("regular", 0), ("1/(z**2*(z - 1))", 0): ("pole", 2),
                    ("1/(z**2*(z - 1))", 1): ("pole", 1), ("exp(z)/z**3", 0): ("pole", 3),
                    ("(cos(z) - 1)/z**4", 0): ("pole", 2), ("exp(1/z)", 0): ("essential", None),
                    ("sin(1/z)", 0): ("essential", None), ("z**3/(z - 2)**3", 2): ("pole", 3)}
        for (src, p), (kind, order) in expected.items():
            c = ca.classify_singularity(src, p)
            self.assertEqual((c["kind"], c["order"]), (kind, order), src)
        for src, sym, p in (("1/(z**2*(z - 1))", 1 / (Z ** 2 * (Z - 1)), 0), ("z**3/(z - 2)**3", Z ** 3 / (Z - 2) ** 3, 2),
                            ("(z - 1)/(z - 1)**2", (Z - 1) / (Z - 1) ** 2, 1)):
            self.assertEqual(ca.classify_singularity(src, p)["order"], ref.rational_pole_order(sym, Z, p))
        # essential: infinitely many negative Laurent coefficients (1/k! for exp(1/z))
        lc = ca.laurent_coefficients("exp(1/z)", 0, radius=1.0, k_max=6)
        neg = {int(k): c for k, c in zip(lc.k, lc.coefficients) if k < 0}
        for k in range(1, 7):
            self.assertAlmostEqual(neg[-k], 1 / math.factorial(k), places=12)
        lp = ca.laurent_coefficients("exp(z)/z**3", 0, radius=0.5, k_max=4)
        for k, c in zip(lp.k, lp.coefficients):
            self.assertAlmostEqual(c, ref.laurent_coefficient(sp.exp(Z) / Z ** 3, Z, 0, int(k)), places=10)

    def test_rejects_branch_points_and_non_holomorphic(self):
        for src, p in (("log(z)", 0), ("sqrt(z)", 0), ("z**0.5", 0), ("log(z)", -1), ("conj(z)/z", 0)):
            with self.assertRaises(EngineError, msg=src):
                ca.classify_singularity(src, p)
        with self.assertRaises(EngineError):
            ca.residue_symbolic("exp(1/z)", 0)
        with self.assertRaises(EngineError):
            ca.residue_theorem("1/(z - 1)", [1], radius=1.0)


if __name__ == "__main__":
    unittest.main()
