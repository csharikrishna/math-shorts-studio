"""ODE / PDE engine versus independent oracles (SymPy dsolve, matrix exponential, series, mpmath Taylor)."""
from __future__ import annotations

import math
import unittest

import mpmath
import numpy as np

from studio.mathcore import ode
from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.reference import ode_ref as ref


class TestFixedStepSolvers(unittest.TestCase):
    def test_methods_match_exponential_closed_form(self):
        tol = {"euler": 3e-2, "heun": 5e-4, "rk4": 1e-8}
        for k in (-1.5, 0.7, 2.0):
            sys_ = ode.make_system(["y"], ["k*y"], {"k": k})
            for m, tl in tol.items():
                tr = ode.solve_fixed(sys_, [2.0], (0.0, 1.0), 200, m)
                want = ref.exponential_values(k, 2.0, tr.t[::40])
                np.testing.assert_allclose(tr.x[::40, 0], want, rtol=tl)
                self.assertEqual(tr.evaluations, 200 * {"euler": 1, "heun": 2, "rk4": 4}[m])

    def test_rk4_oscillator_system_matches_dsolve(self):
        for a, b, c in ((1, 0.4, 4), (1, 4, 3), (1, 2, 1), (2, 0, 8)):
            sys_ = ode.make_system(["x", "v"], ["v", "-(b*v + c*x)/a"], {"a": a, "b": b, "c": c})
            tr = ode.solve_fixed(sys_, [1.0, 0.5], (0.0, 4.0), 400, "rk4")
            want = ref.second_order_values(a, b, c, 1.0, 0.5, tr.t[::50])
            np.testing.assert_allclose(tr.x[::50, 0], want, atol=1e-8)

    def test_nonlinear_pendulum_against_mpmath_taylor(self):
        sys_ = ode.make_system(["theta", "omega"], ["omega", "-0.3*omega - 9.81*sin(theta)"])
        tr = ode.solve_fixed(sys_, [2.5, 0.0], (0.0, 3.0), 1500, "rk4")
        want = ref.taylor_reference(lambda t, x: [x[1], -0.3 * x[1] - 9.81 * mpmath.sin(x[0])],
                                    0.0, [2.5, 0.0], 3.0)
        np.testing.assert_allclose(tr.final, want, atol=1e-8)
        ad = ode.adaptive_solve(sys_, [2.5, 0.0], (0.0, 3.0), samples=60)
        np.testing.assert_allclose(ad.final, want, atol=5e-6)  # adaptive path rounds to 6 decimals

    def test_recorded_stages_and_time_dependent_rhs(self):
        sys_ = ode.make_system(["y"], ["cos(t) - y"])
        tr = ode.solve_fixed(sys_, [0.0], (0.0, 2.0), 100, "heun", record_stages=3)
        self.assertEqual(len(tr.stages), 3)
        self.assertEqual(len(tr.stages[0]["slopes"]), 2)
        np.testing.assert_allclose(tr.stages[1]["x"], tr.x[1])
        exact = lambda t: 0.5 * (np.cos(t) + np.sin(t) - np.exp(-t))  # noqa: E731
        self.assertLess(np.max(np.abs(tr.x[:, 0] - exact(tr.t))), 1e-4)


class TestAccuracyAndStability(unittest.TestCase):
    def test_observed_orders_scalar(self):
        sys_ = ode.make_system(["y"], ["-2*y + t"])
        study = ode.convergence_study(sys_, [1.0], (0.0, 1.0), exact=["t/2 - 0.25 + 1.25*exp(-2*t)"])
        for m, p in (("euler", 1), ("heun", 2), ("rk4", 4)):
            r = study["methods"][m]
            self.assertTrue(r["matches_expected"], (m, r["observed_order"]))
            self.assertAlmostEqual(r["observed_order"], p, delta=0.2)
            self.assertTrue(np.all(np.diff(r["error"]) < 0))

    def test_observed_orders_system_and_self_convergence(self):
        sys_ = ode.make_system(["x", "v"], ["v", "-w*w*x"], {"w": 2.0})
        study = ode.convergence_study(sys_, [1.0, 0.0], (0.0, 2.0), exact=["cos(w*t)", "-w*sin(w*t)"],
                                      step_counts=(20, 40, 80, 160))
        for m, p in (("euler", 1), ("heun", 2), ("rk4", 4)):
            self.assertAlmostEqual(study["methods"][m]["observed_order"], p, delta=0.25)
        selfc = ode.convergence_study(sys_, [1.0, 0.0], (0.0, 2.0), methods=("rk4",), step_counts=(20, 40, 80))
        self.assertIn("self-convergence", selfc["reference"])
        self.assertAlmostEqual(selfc["methods"]["rk4"]["observed_order"], 4, delta=0.25)

    def test_amplification_factor_matches_butcher_tableau(self):
        g = np.random.default_rng(4)
        for m in ode.METHODS:
            for z in g.uniform(-3, 1, 6) + 1j * g.uniform(-3, 3, 6):
                self.assertAlmostEqual(abs(ode.amplification_factor(m, z) - ref.butcher_stability(m, z)), 0, places=10)
        self.assertAlmostEqual(ode.real_axis_stability_limit("euler"), 2.0, places=10)
        self.assertAlmostEqual(ode.real_axis_stability_limit("heun"), 2.0, places=10)
        self.assertAlmostEqual(ode.real_axis_stability_limit("rk4"), 2.785293563405282, places=9)
        boundary = ode.stability_region_boundary("rk4", 90)
        np.testing.assert_allclose([abs(ode.amplification_factor("rk4", z)) for z in boundary], 1.0, atol=1e-9)

    def test_dahlquist_verdicts_and_iterates(self):
        s = ode.dahlquist_test("euler", -10.0, 0.25, steps=10)
        self.assertFalse(s["stable"])          # |1 - 2.5| = 1.5
        self.assertAlmostEqual(s["abs_R"], 1.5)
        np.testing.assert_allclose(s["iterates"], (-1.5) ** np.arange(11))
        self.assertTrue(ode.dahlquist_test("euler", -10.0, 0.15)["stable"])
        self.assertTrue(ode.dahlquist_test("rk4", -10.0, 0.25)["stable"])   # |z| = 2.5 < 2.785
        self.assertFalse(ode.dahlquist_test("heun", 1j, 0.5)["stable"])     # Heun is unstable on the imaginary axis
        self.assertTrue(ode.dahlquist_test("rk4", 2j, 0.5)["stable"])

    def test_stiffness_demo(self):
        demo = ode.stiffness_demo(-50.0, t_end=1.0, step_counts=(10, 100))
        runs = {(r["method"], r["steps"]): r for r in demo["runs"]}
        self.assertFalse(runs[("euler", 10)]["predicted_stable"])
        self.assertGreater(runs[("euler", 10)]["max_error"], 1e3)
        self.assertTrue(runs[("euler", 100)]["predicted_stable"])
        self.assertLess(runs[("euler", 100)]["max_error"], 0.02)
        self.assertLess(runs[("backward_euler", 10)]["max_error"], 0.1)
        self.assertEqual(demo["min_stable_steps"]["euler"], 25)
        self.assertEqual(demo["min_stable_steps"]["rk4"], 18)


class TestScalarFirstOrder(unittest.TestCase):
    def test_linear_symbolic_matches_taylor(self):
        out = ode.solve_first_order_symbolic("-2*y + t", y0=1.0, t_span=(0, 2), samples=5)
        self.assertEqual(out["method"], "1st_linear")
        self.assertTrue(out["verified"])
        for tv, yv in zip(out["t"], out["y"]):
            self.assertAlmostEqual(yv, ref.taylor_reference(lambda t, y: [-2 * y[0] + t], 0.0, [1.0], tv)[0], places=12)

    def test_separable_symbolic_logistic_and_gaussian(self):
        out = ode.solve_first_order_symbolic("r*y*(1 - y/K)", y0=1.0, params={"r": 1.0, "K": 10.0},
                                             t_span=(0, 5), samples=6, method="separable")
        self.assertTrue(out["verified"])
        np.testing.assert_allclose(out["y"], ref.logistic_values(1.0, 10.0, 1.0, out["t"]), rtol=1e-12)
        g = ode.solve_first_order_symbolic("t*y", y0=2.0, t_span=(0, 1.5), samples=4)
        np.testing.assert_allclose(g["y"], 2 * np.exp(g["t"] ** 2 / 2), rtol=1e-12)
        eq = ode.solve_first_order_symbolic("y*(1 - y)", y0=0.0)
        self.assertEqual(eq["particular_solution"], "0")

    def test_unsupported_equation_rejected(self):
        with self.assertRaises(EngineError):
            ode.solve_first_order_symbolic("y**2 + t")
        with self.assertRaises(EngineError):
            ode.solve_first_order_symbolic("t*y", method="linear_algebra")
        with self.assertRaises(EngineError):
            ode.solve_first_order_symbolic("__import__('os')")

    def test_exponential_and_logistic_models(self):
        for k in (-0.8, 0.3):
            e = ode.exponential_model(k, 3.0, t_span=(0, 4), samples=9)
            np.testing.assert_allclose(e["y"], ref.exponential_values(k, 3.0, e["t"]), rtol=1e-13)
        self.assertAlmostEqual(ode.exponential_model(0.3, 1.0)["doubling_time"], math.log(2) / 0.3)
        self.assertAlmostEqual(ode.exponential_model(-0.5, 1.0)["half_life"], math.log(2) / 0.5)
        for r, K, y0 in ((1.0, 10.0, 1.0), (0.4, 50.0, 70.0), (2.5, 3.0, 0.1)):
            lg = ode.logistic_model(r, K, y0, t_span=(0, 6), samples=13)
            np.testing.assert_allclose(lg["y"], ref.logistic_values(r, K, y0, lg["t"]), rtol=1e-12)
            self.assertLess(lg["numeric_max_error"], 1e-5 * K)
        self.assertAlmostEqual(ode.logistic_model(1.0, 10.0, 1.0)["inflection_time"], math.log(9))


class TestSecondOrder(unittest.TestCase):
    CASES = [((1, 3, 2), "overdamped"), ((1, 2, 1), "critically damped"), ((1, 0.5, 4), "underdamped"),
             ((2, 0, 8), "undamped"), ((1, -0.2, 1), "underdamped"), ((1, 1, -2), "non-oscillator (c/a <= 0)")]

    def test_roots_regimes_and_closed_forms(self):
        for (a, b, c), regime in self.CASES:
            s = ode.second_order_homogeneous(a, b, c, 1.0, -0.5, t_span=(0, 3), samples=7)
            self.assertEqual(s["regime"], regime)
            np.testing.assert_allclose(sorted(s["roots"], key=lambda z: (z.real, z.imag)),
                                       ref.characteristic_roots(a, b, c), atol=1e-12)
            np.testing.assert_allclose(s["x"], ref.second_order_values(a, b, c, 1.0, -0.5, s["t"]), atol=1e-10)
        self.assertTrue(ode.second_order_homogeneous(1, -0.2, 1, 1, 0)["negatively_damped"])
        self.assertEqual(ode.second_order_homogeneous(1, -0.2, 1, 1, 0)["stability"], "unstable")
        self.assertEqual(ode.second_order_homogeneous(2, 0, 8, 1, 0)["stability"], "marginally stable")

    def test_simple_harmonic_motion_energy(self):
        s = ode.simple_harmonic_motion(0.5, 8.0, 0.3, -1.2, t_span=(0, 5), samples=101)
        self.assertAlmostEqual(s["omega"], 4.0)
        self.assertAlmostEqual(s["period"], math.pi / 2)
        np.testing.assert_allclose(s["kinetic"] + s["potential"], s["energy"], rtol=1e-12)
        amp_form = ode._eval_expr(s["amplitude_form"], s["t"], "amplitude form")
        np.testing.assert_allclose(amp_form, s["x"], atol=1e-12)

    def test_damped_oscillator_energy_decays(self):
        for c in (0.4, 4.0, 2 * math.sqrt(3.0)):
            d = ode.damped_oscillator(1.0, c, 3.0, 1.0, 0.0, t_span=(0, 8))
            self.assertTrue(d["energy_non_increasing"])
            self.assertAlmostEqual(d["zeta"], c / (2 * math.sqrt(3.0)))
            dE = np.gradient(d["energy"], d["t"])
            np.testing.assert_allclose(dE[5:-5], d["energy_dissipation_rate"][5:-5], atol=2e-3)

    def test_forced_steady_state_and_resonance(self):
        for c in (0.2, 1.0, 3.0):
            for w in (0.3, 1.9, 2.0, 4.5):
                got = ode.forced_steady_state(1.0, c, 4.0, 2.0, w)
                amp, lag = ref.steady_state_phasor(1.0, c, 4.0, 2.0, w)
                self.assertAlmostEqual(got["amplitude"], amp, places=12)
                self.assertAlmostEqual(got["phase_lag"], lag, places=12)
        for c in (0.4, 2.0):  # zeta = 0.1, 0.5 -> peak exists
            fr = ode.frequency_response(1.0, c, 4.0, 2.0)
            self.assertTrue(fr["resonance"]["exists"])
            w_ref, a_ref = ref.resonance_peak(1.0, c, 4.0, 2.0)
            self.assertAlmostEqual(fr["resonance"]["omega"], w_ref, places=9)
            self.assertAlmostEqual(fr["resonance"]["amplitude"], a_ref, places=9)
            self.assertLessEqual(float(np.max(fr["amplitude"])), a_ref + 1e-12)
        fr = ode.frequency_response(1.0, 3.2, 4.0, 2.0)   # zeta = 0.8 >= 1/sqrt(2): no peak
        self.assertFalse(fr["resonance"]["exists"])
        self.assertIsNone(ref.resonance_peak(1.0, 3.2, 4.0, 2.0))
        self.assertTrue(np.all(np.diff(fr["amplitude"]) <= 0))
        und = ode.frequency_response(1.0, 0.0, 4.0)
        self.assertTrue(und["resonance"]["unbounded"])
        self.assertTrue(np.all(np.isfinite(und["amplitude"])))
        with self.assertRaises(EngineError):
            ode.forced_steady_state(1.0, 0.0, 4.0, 1.0, 2.0)

    def test_forced_solution_decomposition_matches_dsolve(self):
        cases = [((1, 0.5, 4), {"kind": "sinusoid", "F0": 2.0, "G0": 1.0, "omega": 1.5}, ("sinusoid", 2.0, 1.0, 1.5)),
                 ((1, 0, 4), {"kind": "sinusoid", "F0": 1.0, "omega": 2.0}, ("sinusoid", 1.0, 0.0, 2.0)),
                 ((1, 1, 2), {"kind": "polynomial", "coefficients": [1.0, 0.0, 3.0]}, ("polynomial", 1.0, 0.0, 3.0)),
                 ((1, 2, 0), {"kind": "polynomial", "coefficients": [1.0, 1.0]}, ("polynomial", 1.0, 1.0)),
                 ((2, 0, 0), {"kind": "polynomial", "coefficients": [4.0]}, ("polynomial", 4.0))]
        for (a, b, c), forcing, ref_forcing in cases:
            s = ode.forced_oscillator_solution(a, b, c, forcing, 0.5, -1.0, t_span=(0, 4), samples=9)
            np.testing.assert_allclose(s["x"], ref.second_order_values(a, b, c, 0.5, -1.0, s["t"], ref_forcing), atol=1e-9)
            np.testing.assert_allclose(s["x"], s["x_h"] + s["x_p"])
            whole = ode._eval_expr(s["expression"], s["t"], "total")
            np.testing.assert_allclose(whole, s["x"], atol=1e-12)
        self.assertTrue(ode.forced_oscillator_solution(1, 0, 4, cases[1][1], 0, 0)["resonant_forcing"])


class TestSystems(unittest.TestCase):
    MATRICES = [[[0, 1], [-2, -3]], [[1, 2], [3, -1]], [[-1, 2], [-2, -1]], [[0, 1], [-4, 0]], [[2, 1], [0, 2]],
                [[-3, 0], [0, -3]], [[0.5, 1], [-1, 0.5]], [[1, 0, 0], [0, -2, 1], [0, -1, -2]]]

    def test_linear_system_matches_matrix_exponential(self):
        for A in self.MATRICES:
            x0 = [1.0, -0.5, 0.25][:len(A)]
            s = ode.linear_system_solution(A, x0, t_span=(0, 1.5), samples=4)
            for tv, xv in zip(s["t"], s["x"]):
                np.testing.assert_allclose(xv, ref.matrix_exponential_solution(A, x0, tv), atol=1e-9)

    def test_classification_matches_exact_eigenvalues(self):
        for A in self.MATRICES[:7] + [[[1, 0], [0, 3]], [[1, 1], [1, 1]], [[-1, 1], [0, -1]]]:
            self.assertEqual(ode.classify_linear_2d(A)["type"], ref.trace_determinant_type(A), A)

    def test_equilibria_of_lotka_volterra_and_duffing(self):
        p = {"alpha": 1.0, "beta": 0.5, "delta": 0.2, "gamma": 0.6}
        lv = ode.make_system(["x", "y"], ["alpha*x - beta*x*y", "delta*x*y - gamma*y"], p)
        eq = ode.find_equilibria(lv, [(-1, 6), (-1, 6)])
        got = [tuple(np.round(q["point"], 9)) for q in eq]
        want = [tuple(np.round(v, 9)) for v in ref.exact_equilibria(lv.rhs_exprs, ("x", "y"), p)]
        self.assertEqual(got, want)
        kinds = {tuple(np.round(q["point"], 6)): q["type"] for q in eq}
        self.assertEqual(kinds[(0.0, 0.0)], "saddle")
        self.assertEqual(kinds[(3.0, 2.0)], "center (linearization inconclusive)")
        duff = ode.make_system(["x", "y"], ["y", "x - x**3 - 0.3*y"])
        eq = ode.find_equilibria(duff, [(-2, 2), (-2, 2)])
        self.assertEqual([tuple(np.round(q["point"], 9)) for q in eq],
                         [tuple(np.round(v, 9)) for v in ref.exact_equilibria(duff.rhs_exprs, ("x", "y"))])
        self.assertEqual([q["type"] for q in eq], ["stable spiral", "saddle", "stable spiral"])
        self.assertTrue(all(len(q["newton_path"]) >= 1 and q["residual"] < 1e-9 for q in eq))

    def test_damped_pendulum_equilibria_and_energy(self):
        pend = ode.damped_pendulum(4.0, 0.5, 1.0, 0.0, t_end=10.0, steps=1000)
        kinds = {round(float(q["point"][0]), 6): q["type"] for q in pend["equilibria"]}
        self.assertEqual(kinds[0.0], "stable spiral")
        self.assertEqual(kinds[round(math.pi, 6)], "saddle")
        self.assertEqual(kinds[round(-math.pi, 6)], "saddle")
        self.assertTrue(pend["energy_non_increasing"])
        small = ode.damped_pendulum(4.0, 0.5, 0.01, 0.0, t_end=5.0, steps=500)
        self.assertLess(small["small_angle_max_difference"], 1e-6)

    def test_lotka_volterra_invariant_and_period(self):
        lv = ode.lotka_volterra(1.0, 0.5, 0.2, 0.6, 2.0, 1.0, t_end=30.0, steps=3000)
        self.assertLess(lv["invariant_drift"], 1e-7)
        x, y = lv["trajectory"].x[-1]
        self.assertAlmostEqual(lv["invariant"][-1], ref.lotka_volterra_invariant(1.0, 0.5, 0.2, 0.6, x, y), places=12)
        near = ode.lotka_volterra(1.0, 0.5, 0.2, 0.6, 3.01, 2.0, t_end=40.0, steps=4000)
        self.assertAlmostEqual(near["period_estimate"], near["small_oscillation_period"], delta=0.01)

    def test_phase_portrait_and_direction_field(self):
        sys_ = ode.make_system(["x", "y"], ["y", "-x - 0.2*y"])
        seeds = ode.seed_grid((-2, 2), (-2, 2), 3)
        pp = ode.phase_portrait(sys_, seeds, t_span=(0, 5), steps=200, x_range=(-2, 2), y_range=(-2, 2),
                                field_n=9, backward=True)
        self.assertEqual(len(pp["trajectories"]), 18)
        for tr in pp["trajectories"]:
            np.testing.assert_allclose(tr["x"][0], tr["seed"])
        f = pp["field"]
        self.assertEqual(f["x"].shape, (9, 9))
        mag = np.hypot(f["unit_u"], f["unit_v"])
        np.testing.assert_allclose(mag[f["magnitude"] > 0], 1.0)
        np.testing.assert_allclose(f["u"], f["y"])
        unstable = ode.make_system(["x", "y"], ["x", "y"])
        out = ode.phase_portrait(unstable, [[1.0, 1.0]], t_span=(0, 10), steps=200, x_range=(-2, 2), y_range=(-2, 2))
        self.assertTrue(out["trajectories"][0]["left_window"])


class TestPDEs(unittest.TestCase):
    def test_heat_ftcs_matches_series_and_discrete_modes(self):
        nx, L, alpha = 51, 1.0, 0.1
        dx = L / (nx - 1)
        dt = 0.4 * dx * dx / alpha
        res = ode.heat_equation_ftcs(alpha, L, nx, dt, 0.2, "sin(pi*x) + 0.5*sin(3*pi*x)", snapshots=12)
        self.assertTrue(res["stable"])
        self.assertAlmostEqual(res["r"], 0.4)
        self.assertLessEqual(len(res["snapshots"]), 12)
        cont = ref.heat_series(alpha, L, {1: 1.0, 3: 0.5}, res["x"], res["t_final"])
        np.testing.assert_allclose(res["final"], cont, atol=1e-3)   # O(dt + dx^2) truncation
        disc = sum(b * ref.heat_ftcs_mode_factor(res["r"], n, nx - 1) ** res["steps"] * np.sin(n * np.pi * res["x"])
                   for n, b in ((1, 1.0), (3, 0.5)))
        np.testing.assert_allclose(res["final"], disc, atol=1e-12)
        self.assertTrue(res["max_principle_ok"])

    def test_heat_ftcs_instability(self):
        dx = 1 / 40
        with self.assertRaises(EngineError):
            ode.heat_equation_ftcs(1.0, 1.0, 41, 0.6 * dx * dx, 0.1, "x*(1-x)")
        bad = ode.heat_equation_ftcs(1.0, 1.0, 41, 0.75 * dx * dx, 0.5, "x*(1-x)", allow_unstable=True)
        self.assertFalse(bad["stable"])
        self.assertTrue(bad["blew_up"])
        self.assertIsNone(bad["final"])
        ok = ode.heat_equation_ftcs(1.0, 1.0, 41, 0.5 * dx * dx, 0.5, "x*(1-x)")
        self.assertFalse(ok["blew_up"])
        self.assertTrue(np.all(np.diff(ok["max_amplitude"]) <= 1e-15))

    def test_wave_leapfrog_matches_series_and_cfl(self):
        for C in (0.5, 0.9, 1.0):
            nx, c, L = 101, 2.0, 1.0
            dt = C * (L / (nx - 1)) / c
            res = ode.wave_equation_leapfrog(c, L, nx, dt, 0.8, "sin(pi*x)", "3*sin(2*pi*x)", snapshots=20)
            self.assertAlmostEqual(res["courant"], C)
            want = ref.wave_series(c, L, {1: 1.0}, {2: 3.0}, res["x"], res["t_final"])
            np.testing.assert_allclose(res["final"], want, atol=2e-3)
        with self.assertRaises(EngineError):
            ode.wave_equation_leapfrog(2.0, 1.0, 101, 1.2 * 0.01 / 2.0, 1.0, "sin(pi*x)")
        bad = ode.wave_equation_leapfrog(2.0, 1.0, 101, 1.2 * 0.01 / 2.0, 2.0, "x*(1-x)", allow_unstable=True)
        self.assertTrue(bad["blew_up"])

    def test_laplace_residual_decreases_and_matches_analytic(self):
        top = "sin(pi*x) + 0.3*sin(2*pi*x)"
        runs = {m: ode.laplace_2d(31, 31, top=top, method=m, tol=1e-10, max_iter=5000)
                for m in ("jacobi", "gauss_seidel")}
        sor = ode.laplace_2d(31, 31, top=top, omega=1.8, tol=1e-10)
        for res in (*runs.values(), sor):
            self.assertTrue(res["converged"])
            h = res["residual_history"]
            self.assertTrue(np.all(np.diff(h) <= 1e-15), res["method"])
            X, Y = np.meshgrid(res["x"], res["y"])
            exact = np.vectorize(lambda x, y: ref.laplace_top_series(1.0, 1.0, {1: 1.0, 2: 0.3}, x, y))(X, Y)
            self.assertLess(float(np.max(np.abs(res["u"] - exact))), 3e-3)
            self.assertLess(res["laplacian_residual"], 1e-5)
            self.assertLessEqual(len(res["snapshots"]), 20)
            self.assertEqual(res["snapshot_iterations"][-1], res["iterations"])
        self.assertLess(runs["gauss_seidel"]["iterations"], 0.6 * runs["jacobi"]["iterations"])
        self.assertLess(sor["iterations"], 0.3 * runs["gauss_seidel"]["iterations"])
        capped = ode.laplace_2d(41, 41, top=1.0, method="jacobi", tol=1e-12, max_iter=50)
        self.assertFalse(capped["converged"])


class TestBoundsAndRejection(unittest.TestCase):
    def test_invalid_systems(self):
        bad = [(["t"], ["1"]), (["x"], ["__import__('os')"]), (["x"], ["x.real"]), (["x", "x"], ["1", "2"]),
               (["x"], ["foo(x)"]), (["x"], []), (["pi"], ["1"]), ([f"x{i}" for i in range(13)], ["1"] * 13)]
        for names, exprs in bad:
            with self.assertRaises(EngineError, msg=str((names, exprs))):
                ode.make_system(names, exprs)
        with self.assertRaises(EngineError):
            ode.make_system(["x"], ["k*x"], {"k": float("nan")})
        with self.assertRaises(EngineError):
            ode.make_system(["x"], ["k*x"], {"x": 1.0})

    def test_bounded_sizes_and_divergence(self):
        s = ode.make_system(["y"], ["y*y"])
        with self.assertRaises(EngineError):
            ode.solve_fixed(s, [1.0], (0, 2), 5001)
        with self.assertRaises(EngineError):
            ode.solve_fixed(s, [1.0], (0, 2), 400, "rk4")       # blows up at t = 1
        stopped = ode.solve_fixed(s, [1.0], (0, 2), 400, "rk4", on_divergence="stop")
        self.assertTrue(stopped.diverged)
        self.assertLess(stopped.t[-1], 1.05)
        with self.assertRaises(EngineError):
            ode.solve_fixed(s, [1.0, 2.0], (0, 1), 10)
        with self.assertRaises(EngineError):
            ode.solve_fixed(s, [1.0], (0, 1), 10, "rk5")
        with self.assertRaises(EngineError):
            ode.heat_equation_ftcs(1.0, 1.0, 202, 1e-6, 1e-5, "x")
        with self.assertRaises(EngineError):
            ode.heat_equation_ftcs(1.0, 1.0, 11, 1e-5, 1.0, "x")   # 100000 steps
        with self.assertRaises(EngineError):
            ode.heat_equation_ftcs(1.0, 1.0, 11, 1e-3, 0.01, "x", snapshots=61)
        with self.assertRaises(EngineError):
            ode.laplace_2d(11, 11, omega=2.5)
        with self.assertRaises(EngineError):
            ode.laplace_2d(11, 11, method="jacobi", omega=1.5)
        with self.assertRaises(EngineError):
            ode.phase_portrait(ode.make_system(["x", "y"], ["y", "-x"]), np.zeros((25, 2)))
        with self.assertRaises(EngineError):
            ode.second_order_homogeneous(0, 1, 1, 1, 0)
        with self.assertRaises(EngineError):
            ode.forced_oscillator_solution(1, 1, 1, {"kind": "square"}, 0, 0)
        with self.assertRaises(EngineError):
            ode.linear_system_solution([[1, 1, 0], [0, 1, 1], [0, 0, 1]], [1, 0, 0])
        with self.assertRaises(EngineError):
            ode.lotka_volterra(1, 1, 1, -1, 1, 1)

    def test_results_are_json_evidence(self):
        payloads = [ode.damped_oscillator(1, 0.5, 4, 1, 0, samples=21),
                    ode.lotka_volterra(1.0, 0.5, 0.2, 0.6, 2.0, 1.0, t_end=5.0, steps=200),
                    ode.frequency_response(1, 0, 4, points=21),
                    ode.linear_system_solution([[-1, 2], [-2, -1]], [1, 0], samples=5),
                    ode.heat_equation_ftcs(1.0, 1.0, 11, 1e-3, 0.01, "sin(pi*x)", snapshots=3)]
        for p in payloads:
            self.assertIsInstance(jsonable(p), dict)


if __name__ == "__main__":
    unittest.main()
