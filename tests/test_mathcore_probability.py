"""Probability engine versus independent exact / quadrature / brute-force oracles.

Simulation tolerances: every seeded Monte Carlo check uses a band of Z_TOL = 4.5 standard
errors of the simulated quantity (two-sided miss probability ~7e-6 for a fresh seed); the
seeds are fixed so results are deterministic.
"""
from __future__ import annotations

from fractions import Fraction
import math
import unittest

import numpy as np
import sympy as sp

from studio.mathcore import probability as pr
from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.reference import probability_ref as ref

Z_TOL = 4.5


class TestDiscreteDistributions(unittest.TestCase):
    def test_binomial_pmf_cdf_exact(self):
        for n in (1, 5, 12, 30):
            for p in (0.0, 0.1, 0.35, 0.5, 0.9, 1.0):
                d = pr.Binomial(n, p)
                ks = np.arange(n + 1, dtype=float)
                want_pmf = [float(ref.binomial_pmf_exact(n, k, p)) for k in range(n + 1)]
                np.testing.assert_allclose(d.pmf(ks), want_pmf, atol=1e-13, rtol=1e-10)
                for k in range(-1, n + 2):
                    self.assertAlmostEqual(d.cdf(k), float(ref.binomial_cdf_exact(n, k, p)) if k >= 0 else 0.0, delta=1e-12)
                self.assertAlmostEqual(float(d.pmf(ks).sum()), 1.0, delta=1e-12)
                m, v = ref.finite_moments_exact(list(range(n + 1)), [ref.binomial_pmf_exact(n, k, p) for k in range(n + 1)])
                self.assertAlmostEqual(d.mean(), float(m), delta=1e-12)
                self.assertAlmostEqual(d.variance(), float(v), delta=1e-10)

    def test_bernoulli_and_large_binomial(self):
        b = pr.Bernoulli(0.3)
        self.assertEqual((b.pmf(0.0), b.pmf(1.0), b.pmf(0.5)), (0.7, 0.3, 0.0))
        big = pr.Binomial(2000, 0.37)
        self.assertAlmostEqual(big.cdf(760), float(ref.binomial_cdf_exact(2000, 760, Fraction(37, 100))), delta=1e-10)

    def test_poisson_matches_mpmath_sums(self):
        for lam in (0.2, 1.0, 3.5, 12.0, 80.0, 400.0):
            d = pr.Poisson(lam)
            for k in sorted({0, 1, int(lam), int(lam + 2 * math.sqrt(lam)), int(lam + 6 * math.sqrt(lam)) + 3}):
                self.assertAlmostEqual(d.cdf(k), ref.poisson_cdf_mp(lam, k), delta=1e-11)
                self.assertAlmostEqual(d.pmf(k), ref.poisson_pmf_mp(lam, k), delta=1e-13 + 1e-10 * ref.poisson_pmf_mp(lam, k))
            self.assertAlmostEqual(float(d.pmf(np.arange(d.k_max + 1.0)).sum()), 1.0, delta=1e-12)
            self.assertEqual((d.mean(), d.variance()), (lam, lam))

    def test_geometric_closed_form_vs_sums(self):
        for p in (0.05, 0.2, 0.5, 0.9, 1.0):
            d = pr.Geometric(p)
            for k in (0, 1, 2, 5, 17):
                self.assertAlmostEqual(d.cdf(k), float(ref.geometric_cdf_exact(p, k)), delta=1e-12)
            pmf = {k: Fraction(p).limit_denominator(100) * (1 - Fraction(p).limit_denominator(100)) ** (k - 1) for k in range(1, 400)}
            for q in (0.1, 0.5, 0.75, 0.99):
                self.assertEqual(d.quantile(q), ref.discrete_quantile_bruteforce(pmf, q))
            self.assertAlmostEqual(d.mean(), 1 / p)
            self.assertAlmostEqual(d.variance(), (1 - p) / p ** 2)

    def test_discrete_quantiles_bruteforce(self):
        cases = [(pr.Binomial(10, 0.3), {k: ref.binomial_pmf_exact(10, k, 0.3) for k in range(11)}),
                 (pr.DiscreteUniform(-2, 7), {k: Fraction(1, 10) for k in range(-2, 8)}),
                 (pr.Bernoulli(0.5), {0: Fraction(1, 2), 1: Fraction(1, 2)})]
        for d, pmf in cases:
            for q in (0.01, 0.1, 0.25, 0.3, 0.5, 0.7, 0.9, 0.999):
                self.assertEqual(d.quantile(q), ref.discrete_quantile_bruteforce(pmf, q), (d.name, q))

    def test_discrete_uniform_moments(self):
        for a, b in ((1, 6), (-3, 3), (0, 0), (10, 99)):
            d = pr.DiscreteUniform(a, b)
            m, v = ref.finite_moments_exact(list(range(a, b + 1)), [Fraction(1, b - a + 1)] * (b - a + 1))
            self.assertAlmostEqual(d.mean(), float(m))
            self.assertAlmostEqual(d.variance(), float(v))

    def test_finite_discrete_and_dice(self):
        law = ref.two_dice_sum()
        d = pr.FiniteDiscrete(list(law), [float(v) for v in law.values()])
        m, v = ref.finite_moments_exact(list(law), list(law.values()))
        self.assertAlmostEqual(d.mean(), float(m), places=12)
        self.assertAlmostEqual(d.variance(), float(v), places=12)
        self.assertAlmostEqual(d.cdf(7), 21 / 36, places=12)
        self.assertEqual(d.quantile(0.5), ref.discrete_quantile_bruteforce(law, 0.5))
        tab = d.table()
        self.assertAlmostEqual(float(tab["xp"].sum()), d.mean())
        self.assertAlmostEqual(d.expectation_of(d.values ** 2), float(v + m * m), places=10)
        aff = pr.affine_moments(d, -2, 5)
        self.assertAlmostEqual(aff["E"], aff["E_direct"], places=10)
        self.assertAlmostEqual(aff["Var"], aff["Var_direct"], places=10)


class TestContinuousDistributions(unittest.TestCase):
    def test_moments_vs_symbolic_integration(self):
        cases = [("normal", {"mu": 1.5, "sigma": 0.5}), ("normal", {"mu": -2, "sigma": 3}),
                 ("exponential", {"rate": 0.25}), ("exponential", {"rate": 4}),
                 ("uniform", {"a": -1, "b": 3}), ("uniform", {"a": 0.5, "b": 0.75})]
        for name, params in cases:
            d = pr.make_distribution(name, **params)
            m, v = ref.continuous_moments_symbolic(name, **params)
            self.assertAlmostEqual(d.mean(), m, places=12)
            self.assertAlmostEqual(d.variance(), v, places=12)

    def test_cdfs_vs_oracles(self):
        for z in (-6.0, -2.5, -1.0, 0.0, 0.3, 1.96, 4.0):
            self.assertAlmostEqual(pr.normal_cdf(z), ref.normal_cdf_quad(z), delta=1e-15 + 1e-12 * ref.normal_cdf_quad(z))
        n = pr.Normal(10, 2)
        self.assertAlmostEqual(n.cdf(13.0), ref.normal_cdf_quad(1.5), places=13)
        for rate, x in ((0.5, 1.2), (3, 0.01), (1, 7)):
            self.assertAlmostEqual(pr.Exponential(rate).cdf(x), ref.continuous_cdf_symbolic("exponential", x, rate=rate), places=13)
        for x in (-2, 0, 1.5, 5):
            self.assertAlmostEqual(pr.Uniform(-1, 3).cdf(x), ref.continuous_cdf_symbolic("uniform", x, a=-1, b=3), places=13)

    def test_quantiles_invert_cdf(self):
        for q in (1e-8, 0.001, 0.025, 0.3, 0.5, 0.8, 0.975, 0.999999):
            self.assertAlmostEqual(pr.normal_quantile(q), ref.normal_quantile_root(q), places=10)
            for d in (pr.Normal(2, 3), pr.Exponential(0.7), pr.Uniform(-4, 1)):
                self.assertAlmostEqual(d.cdf(d.quantile(q)), q, delta=1e-12 + 1e-9 * q)

    def test_student_t_vs_quadrature(self):
        for df in (1, 2, 4.5, 9, 30, 200):
            for t in (-4.0, -1.3, 0.0, 0.7, 2.1, 6.0):
                self.assertAlmostEqual(pr.student_t_cdf(t, df), ref.t_cdf_quad(t, df), delta=1e-12)
            for q in (0.6, 0.9, 0.975, 0.995):
                self.assertAlmostEqual(pr.student_t_quantile(q, df), ref.t_quantile_root(q, df), delta=1e-9 * max(1, ref.t_quantile_root(q, df)))
                self.assertAlmostEqual(pr.student_t_quantile(1 - q, df), -ref.t_quantile_root(q, df), delta=1e-9 * max(1, ref.t_quantile_root(q, df)))
        self.assertAlmostEqual(pr.student_t_quantile(0.975, 1), math.tan(math.pi * 0.475), places=9)  # Cauchy

    def test_student_t_pdf_vs_reference_density(self):
        for df in (1, 3, 9.5, 40):
            for t in (-5.0, -1.0, 0.0, 0.4, 2.5):
                self.assertAlmostEqual(pr.student_t_pdf(t, df), float(ref._t_density(df)(t)), delta=1e-13)
        x = np.linspace(-60, 60, 20_000)
        y = pr.student_t_pdf(x, 5)
        self.assertAlmostEqual(float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x))), 1.0, delta=1e-4)

    def test_densities_normalize(self):
        for d in (pr.Normal(0, 1), pr.Normal(5, 0.2), pr.Exponential(2), pr.Uniform(1, 4)):
            lo, hi = d.plot_range()
            x = np.linspace(lo, hi, 19_999)
            y = d.pdf(x)
            area = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))
            self.assertAlmostEqual(area, 1.0, delta=2e-3)


class TestJointAndBayes(unittest.TestCase):
    TABLE = [[0.1, 0.2, 0.1], [0.05, 0.25, 0.3]]
    XS, YS = [0, 1], [-1, 0, 2]

    def test_joint_moments_vs_enumeration(self):
        j = pr.joint_distribution(self.TABLE, self.XS, self.YS)
        e = ref.joint_moments_bruteforce(self.TABLE, self.XS, self.YS)
        for key in ("E_X", "E_Y", "cov", "Var_X", "Var_Y"):
            self.assertAlmostEqual(j[key], float(e[key]), places=12)
        np.testing.assert_allclose(j["px"], [float(v) for v in e["px"]], atol=1e-14)
        self.assertAlmostEqual(j["corr"], float(e["cov"]) / math.sqrt(float(e["Var_X"] * e["Var_Y"])), places=12)
        self.assertFalse(j["independent"])
        ind = pr.joint_distribution(np.outer([0.4, 0.6], [0.2, 0.3, 0.5]), self.XS, self.YS)
        self.assertTrue(ind["independent"])
        self.assertAlmostEqual(ind["cov"], 0.0, places=14)

    def test_conditional_and_counts(self):
        c = pr.conditional_distribution(self.TABLE, given="y", index=1)
        np.testing.assert_allclose(c["conditional"], [0.2 / 0.45, 0.25 / 0.45])
        c = pr.conditional_distribution(self.TABLE, given="x", index=0)
        np.testing.assert_allclose(c["conditional"], [0.25, 0.5, 0.25])
        np.testing.assert_allclose(pr.joint_from_counts([[10, 30], [20, 40]]), [[0.1, 0.3], [0.2, 0.4]])
        with self.assertRaises(EngineError):
            pr.conditional_distribution([[0.5, 0.0], [0.5, 0.0]], given="y", index=1)
        with self.assertRaises(EngineError):
            pr.conditional_distribution(self.TABLE, given="y", index=7)

    def test_linearity_vs_bruteforce(self):
        for a, b, c in ((1, 1, 0), (2, -3, 1.5), (0.5, 0, -1), (-1, 4, 0)):
            r = pr.linear_combination_moments(self.TABLE, self.XS, self.YS, a, b, c)
            ez, vz = ref.combination_moments_bruteforce(self.TABLE, self.XS, self.YS, a, b, c)
            self.assertTrue(r["agrees"])
            self.assertAlmostEqual(r["E_direct"], float(ez), places=12)
            self.assertAlmostEqual(r["Var_formula"], float(vz), places=12)

    def test_sample_covariance(self):
        g = np.random.default_rng(3)
        x = g.normal(size=500)
        y = 2 * x + g.normal(size=500)
        s = pr.sample_covariance(x, y)
        self.assertAlmostEqual(s["cov"], float(np.cov(x, y)[0, 1]), places=12)
        self.assertAlmostEqual(s["corr"], float(np.corrcoef(x, y)[0, 1]), places=12)
        with self.assertRaises(EngineError):
            pr.sample_covariance([1.0], [2.0])

    def test_bayes_vs_population_counting(self):
        for prior, se, fpr in ((0.01, 0.9, 0.05), (0.3, 0.99, 0.2), (0.001, 0.999, 0.001), (0.5, 0.5, 0.5)):
            got = pr.bayes_theorem(prior, se, fpr, population=100_000)
            want = ref.bayes_by_population(prior, se, fpr)
            self.assertAlmostEqual(got["posterior"], float(want["posterior"]), places=12)
            self.assertAlmostEqual(got["p_positive"], float(want["p_positive"]), places=12)
            self.assertAlmostEqual(got["negative_predictive_value"], float(want["npv"]), places=12)
            nf = got["natural_frequencies"]
            self.assertEqual(nf["true_positive"] + nf["false_negative"] + nf["false_positive"] + nf["true_negative"], 100_000)
        nf = pr.bayes_theorem(0.01, 0.9, 0.05, population=10_000)["natural_frequencies"]
        self.assertEqual((nf["affected"], nf["true_positive"], nf["false_positive"]), (100, 90, 495))
        seq = pr.bayes_update_sequence(0.01, 0.9, 0.05, [True, True])
        self.assertAlmostEqual(seq[1], pr.bayes_theorem(0.01, 0.9, 0.05)["posterior"])
        self.assertAlmostEqual(seq[2], pr.bayes_theorem(seq[1], 0.9, 0.05)["posterior"])
        with self.assertRaises(EngineError):
            pr.bayes_theorem(1.2, 0.9, 0.1)
        with self.assertRaises(EngineError):
            pr.bayes_theorem(0.0, 0.9, 0.0)


class TestSamplingLimitTheorems(unittest.TestCase):
    ALL = [pr.Bernoulli(0.3), pr.Binomial(12, 0.4), pr.Poisson(4.0), pr.Geometric(0.25), pr.DiscreteUniform(1, 6),
           pr.Normal(2, 1.5), pr.Exponential(0.5), pr.Uniform(-1, 3), pr.FiniteDiscrete([0, 1, 5], [0.5, 0.3, 0.2])]

    def test_sample_moments_within_standard_errors(self):
        n = 20_000
        for i, d in enumerate(self.ALL):
            s = pr.sample_summary(d, n, 100 + i)
            se = d.sd() / math.sqrt(n)
            self.assertLess(abs(s["sample_mean"] - d.mean()), Z_TOL * se, d.name)
            self.assertAlmostEqual(float(s["histogram"]["relative"].sum()), 1.0, delta=1e-12)
            if d.discrete:  # empirical pmf vs model, binomial SE per cell
                for c, f, m in zip(s["histogram"]["centers"], s["histogram"]["relative"], s["model_density"]):
                    self.assertLess(abs(f - m), Z_TOL * math.sqrt(max(m * (1 - m), 1e-12) / n) + 1e-12, (d.name, c))

    def test_determinism_and_seed_validation(self):
        for d in self.ALL:
            np.testing.assert_array_equal(d.sample(50, 9), d.sample(50, 9))
        self.assertFalse(np.array_equal(pr.Normal().sample(50, 1), pr.Normal().sample(50, 2)))
        a = pr.random_walk_1d(100, 4, paths=3)["positions"]
        np.testing.assert_array_equal(a, pr.random_walk_1d(100, 4, paths=3)["positions"])
        with self.assertRaises(EngineError):
            pr.Normal().sample(10, -1)
        with self.assertRaises(EngineError):
            pr.Normal().sample(20_001, 1)

    def test_law_of_large_numbers(self):
        for d in (pr.Bernoulli(0.5), pr.Exponential(1.0), pr.DiscreteUniform(1, 6)):
            r = pr.law_of_large_numbers(d, 20_000, 11, delta=0.05)
            self.assertLess(abs(r["final_mean"] - d.mean()), Z_TOL * d.sd() / math.sqrt(20_000))
            self.assertGreaterEqual(r["fraction_inside_chebyshev"], 0.95)
            np.testing.assert_allclose(r["running_mean"][[0, 9]], [r["samples"][0], r["samples"][:10].mean()])

    def test_central_limit(self):
        for d, m in ((pr.Exponential(1.0), 50), (pr.Bernoulli(0.2), 100), (pr.Uniform(0, 1), 12)):
            reps = 20_000
            r = pr.central_limit(d, m, reps, 21)
            self.assertLess(abs(r["mean_of_means"] - d.mean()), Z_TOL * r["standard_error"] / math.sqrt(reps))
            # sd of the standardized means is ~1 with SE ~ 1/sqrt(2*reps)
            self.assertLess(abs(float(np.std(r["standardized"], ddof=1)) - 1.0), Z_TOL / math.sqrt(2 * reps) * 1.5)
            # mass within ±1.96 vs 0.95 (binomial SE)
            inside = float(np.mean(np.abs(r["standardized"]) <= 1.959963984540054))
            self.assertLess(abs(inside - 0.95), Z_TOL * math.sqrt(0.95 * 0.05 / reps) + 0.01)  # +0.01 for finite-m skew/lattice
        skew = pr.central_limit(pr.Exponential(1.0), 2, 20_000, 3)["skewness_of_means"]
        self.assertGreater(skew, 1.0)  # small m: still visibly skewed (theory 2/sqrt(2) ~ 1.41)


class TestInference(unittest.TestCase):
    def test_interval_formulas(self):
        z = pr.z_interval(50, 10, 25, 0.95)
        self.assertAlmostEqual(z["margin"], ref.normal_quantile_root(0.975) * 2, places=10)
        t = pr.t_interval(50, 10, 25, 0.90)
        self.assertAlmostEqual(t["critical"], ref.t_quantile_root(0.95, 24), places=9)
        self.assertGreater(pr.t_interval(0, 1, 5)["margin"], pr.z_interval(0, 1, 5)["margin"])
        x = [4.1, 5.0, 5.5, 3.9, 4.6, 5.2]
        s = pr.mean_interval_from_samples(x)
        self.assertAlmostEqual(s["low"] + s["high"], 2 * np.mean(x))
        w = pr.proportion_interval(0, 20, method="wald")
        self.assertEqual((w["low"], w["high"]), (0.0, 0.0))
        wi = pr.proportion_interval(0, 20, method="wilson")
        self.assertGreater(wi["high"], 0.1)
        self.assertAlmostEqual(wi["low"], 0.0, places=14)

    def test_proportion_coverage_vs_exact(self):
        for method, n, p in (("wald", 30, 0.1), ("wilson", 30, 0.1), ("wald", 50, 0.5), ("wilson", 15, 0.3)):
            reps = 20_000
            sim = pr.coverage_simulation(method, pr.Bernoulli(p), n, reps, 31, confidence=0.95)
            exact = ref.proportion_coverage_exact(n, p, 0.95, method)
            self.assertLess(abs(sim["coverage"] - exact), Z_TOL * math.sqrt(exact * (1 - exact) / reps), (method, n, p, exact))
        # Wald undercovers badly for small p; Wilson stays near nominal.
        self.assertLess(ref.proportion_coverage_exact(30, 0.1, 0.95, "wald"), 0.9)

    def test_mean_coverage(self):
        reps = 10_000
        for method, d, n in (("z", pr.Normal(5, 2), 10), ("t", pr.Normal(5, 2), 5), ("t", pr.Uniform(0, 1), 20)):
            r = pr.coverage_simulation(method, d, n, reps, 41, confidence=0.9, keep=20)
            self.assertLess(abs(r["coverage"] - 0.9), Z_TOL * math.sqrt(0.09 / reps) + (0.005 if d.name == "uniform" else 0))
            self.assertEqual(len(r["intervals"]), 20)
        # z with s plugged in at tiny n undercovers; t corrects it (seeded contrast)
        t_cov = pr.coverage_simulation("t", pr.Normal(0, 1), 3, reps, 5)["coverage"]
        self.assertGreater(t_cov, 0.93)

    def test_p_values_vs_quadrature(self):
        for xb, mu0, s, n in ((10.6, 10, 2, 16), (9.1, 10, 3, 40), (100.2, 100, 0.5, 9), (5, 5, 1, 4)):
            for alt in pr.ALTERNATIVES:
                zt = pr.z_test(xb, mu0, s, n, alternative=alt)
                self.assertAlmostEqual(zt["p_value"], ref.z_pvalue_quad(zt["statistic"], alt), delta=1e-11)
                tt = pr.t_test(xb, s, n, mu0, alternative=alt)
                self.assertAlmostEqual(tt["p_value"], ref.t_pvalue_quad(tt["statistic"], n - 1, alt), delta=1e-11)
                self.assertEqual(tt["reject"], tt["p_value"] <= 0.05)
        far = pr.t_test(20, 1, 30, 0)
        self.assertGreater(far["p_value"], 0)
        self.assertAlmostEqual(far["p_value"], ref.t_pvalue_quad(far["statistic"], 29, "two-sided"), delta=1e-25)
        st = pr.one_sample_test([1.0, 2.0, 3.0, 4.0], 2.0)
        self.assertEqual(st["test"], "t")

    def test_type_one_error(self):
        reps = 20_000
        for test, d, n, alt in (("z", pr.Normal(0, 1), 10, "two-sided"), ("t", pr.Normal(3, 2), 6, "two-sided"),
                                ("t", pr.Normal(0, 1), 15, "greater"), ("z", pr.Exponential(1), 100, "less")):
            r = pr.type_one_error_simulation(test, d, n, reps, 51, alpha=0.05, alternative=alt)
            slack = 0.01 if d.name == "exponential" else 0.0  # CLT approximation error for skewed data
            self.assertLess(abs(r["rejection_rate"] - 0.05), Z_TOL * r["monte_carlo_se"] + slack, (test, alt))


class TestMonteCarlo(unittest.TestCase):
    def test_integrals_and_areas(self):
        r = pr.monte_carlo_integral("x**2 + y**2 <= 1", [(-1, 1), (-1, 1)], 100_000, 61)
        self.assertLess(abs(r["estimate"] - math.pi), Z_TOL * r["standard_error"])
        self.assertTrue(r["band_95"][0] < r["estimate"] < r["band_95"][1])
        self.assertEqual(r["points"].shape, (2000, 2))
        for expr, build, box in (("x**2", lambda x, y: x ** 2, [(0, 1)]), ("exp(-x)", lambda x, y: sp.exp(-x), [(0, 2)]),
                                 ("x*y + 1", lambda x, y: x * y + 1, [(0, 2), (-1, 1)])):
            r = pr.monte_carlo_integral(expr, box, 50_000, 62)
            self.assertLess(abs(r["estimate"] - ref.integral_exact(build, box)), Z_TOL * r["standard_error"], expr)

    def test_probability_and_error_rate(self):
        r = pr.monte_carlo_probability("x > y", {"x": pr.Uniform(0, 1), "y": pr.Uniform(0, 1)}, 50_000, 71)
        self.assertLess(abs(r["estimate"] - 0.5), Z_TOL * r["standard_error"])
        r = pr.monte_carlo_probability("x > 1.96", {"x": pr.Normal()}, 100_000, 72)
        self.assertLess(abs(r["estimate"] - 0.025), Z_TOL * math.sqrt(0.025 * 0.975 / 100_000))
        st = pr.monte_carlo_error_study("x**2", [(0, 1)], 1 / 3, [100, 400, 1600, 6400], 200, 73)
        self.assertLess(abs(st["log_log_slope"] + 0.5), 0.1)  # RMSE ∝ n^{-1/2}
        with self.assertRaises(EngineError):
            pr.monte_carlo_probability("x + 1", {"x": pr.Normal()}, 100, 1)
        with self.assertRaises(EngineError):
            pr.monte_carlo_integral("__import__('os')", [(0, 1)], 100, 1)
        with self.assertRaises(EngineError):
            pr.monte_carlo_integral("log(x - 2)", [(0, 1)], 100, 1)


class TestMarkovAndProcesses(unittest.TestCase):
    P = [[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.25, 0.25, 0.5]]

    def test_evolution_and_stationary(self):
        ev = pr.markov_evolution(self.P, [1, 0, 0], 60)
        self.assertEqual(ev["distributions"].shape, (61, 3))
        np.testing.assert_allclose(ev["distributions"].sum(axis=1), 1, atol=1e-12)
        np.testing.assert_allclose(ev["distributions"][7], np.asarray(ref.n_step_exact(self.P, 7))[0], atol=1e-12)
        st = pr.stationary_distribution(self.P)
        np.testing.assert_allclose(st["pi"], ref.stationary_exact(self.P), atol=1e-12)
        np.testing.assert_allclose(ev["final"], st["pi"], atol=1e-10)
        np.testing.assert_allclose(pr.n_step_matrix(self.P, 5), ref.n_step_exact(self.P, 5), atol=1e-12)
        for P in ([[0, 1], [1, 0]], [[0.9, 0.1], [0.4, 0.6]], [[0.2, 0.8, 0], [0.1, 0.1, 0.8], [0.5, 0, 0.5]]):
            np.testing.assert_allclose(pr.stationary_distribution(P)["pi"], ref.stationary_exact(P), atol=1e-12)
        with self.assertRaises(EngineError):
            pr.stationary_distribution([[1, 0], [0, 1]])  # reducible: not unique

    def test_absorbing_chain_vs_first_step(self):
        gambler = [[1, 0, 0, 0, 0], [0.6, 0, 0.4, 0, 0], [0, 0.6, 0, 0.4, 0], [0, 0, 0.6, 0, 0.4], [0, 0, 0, 0, 1]]
        for P in (gambler, [[1, 0, 0], [0.3, 0.5, 0.2], [0, 0, 1]]):
            got = pr.absorbing_chain(P)
            want = ref.absorption_exact(P)
            self.assertEqual(got["absorbing"], want["absorbing"])
            np.testing.assert_allclose(got["absorption_probabilities"], want["B"], atol=1e-12)
            np.testing.assert_allclose(got["expected_steps"], want["steps"], atol=1e-10)
            np.testing.assert_allclose(got["absorption_probabilities"].sum(axis=1), 1, atol=1e-12)
        with self.assertRaises(EngineError):
            pr.absorbing_chain(self.P)

    def test_sample_path_frequencies(self):
        r = pr.markov_sample_path(self.P, 0, 20_000, 81)
        self.assertEqual(r["path"][0], 0)
        pi = np.asarray(ref.stationary_exact(self.P))
        # correlated samples: allow 4x the i.i.d. binomial SE
        np.testing.assert_array_less(np.abs(r["visit_frequency"] - pi), 4 * Z_TOL * np.sqrt(pi * (1 - pi) / 20_000))
        P = np.asarray(self.P)
        path = r["path"]
        self.assertTrue(all(P[a, b] > 0 for a, b in zip(path[:-1], path[1:])))

    def test_invalid_transition_matrices(self):
        for bad in ([[0.5, 0.6], [0.5, 0.5]], [[1.2, -0.2], [0.5, 0.5]], [[0.5, 0.5]], np.ones((13, 13)) / 13):
            with self.assertRaises(EngineError):
                pr.validate_transition_matrix(bad)
        with self.assertRaisesRegex(EngineError, "transpose"):
            pr.validate_transition_matrix([[0.9, 0.5], [0.1, 0.5]])
        with self.assertRaises(EngineError):
            pr.markov_evolution(self.P, [0.5, 0.5, 0.5], 3)

    def test_random_walk_distribution_vs_enumeration(self):
        for n, p in ((6, 0.5), (11, 0.3), (14, 0.75)):
            r = pr.walk_position_distribution(n, p=p)
            law = ref.walk_distribution_bruteforce(n, p)
            for pos, prob in zip(r["positions"], r["probs"]):
                self.assertAlmostEqual(prob, float(law.get(int(pos), 0)), places=13)
            m, v = ref.finite_moments_exact(list(law), list(law.values()))
            self.assertAlmostEqual(r["mean"], float(m), places=12)
            self.assertAlmostEqual(r["variance"], float(v), places=12)

    def test_walk_growth_and_2d(self):
        g = pr.walk_moment_growth(400, 400, 91, p=0.6)
        t = g["t"][-1]
        var = 4 * t * 0.6 * 0.4
        self.assertLess(abs(g["empirical_mean"][-1] - 0.2 * t), Z_TOL * math.sqrt(var / 400))
        self.assertLess(abs(g["empirical_variance"][-1] / var - 1), Z_TOL * math.sqrt(2 / 399))
        w = pr.random_walk_2d(500, 92)
        steps = np.abs(np.diff(w["points"], axis=0)).sum(axis=1)
        self.assertTrue(np.all(steps == 1))
        with self.assertRaises(EngineError):
            pr.random_walk_1d(10_000, 1, paths=100)

    def test_poisson_process(self):
        r = pr.poisson_process(2.0, 10.0, 101)
        self.assertTrue(np.all(np.diff(r["arrivals"]) > 0) and r["arrivals"][-1] <= 10.0)
        self.assertEqual(r["counting_process"][-1], r["count"])
        c = pr.poisson_process_counts(1.5, 4.0, 20_000, 102)
        lam = 6.0
        self.assertLess(abs(c["mean"] - lam), Z_TOL * math.sqrt(lam / 20_000))
        for k, f in enumerate(c["empirical_pmf"]):
            m = ref.poisson_pmf_mp(lam, k)
            self.assertLess(abs(f - m), Z_TOL * math.sqrt(m * (1 - m) / 20_000) + 1e-12, k)

    def test_brownian_motion(self):
        b = pr.brownian_motion(2.0, 199, 1000, 111, drift=0.5, sigma=1.5)
        self.assertEqual(b["paths"].shape, (1000, 200))
        np.testing.assert_array_equal(b["paths"][:, 0], 0)
        var_T = 1.5 ** 2 * 2.0
        self.assertLess(abs(b["empirical_mean"][-1] - 1.0), Z_TOL * math.sqrt(var_T / 1000))
        self.assertLess(abs(b["empirical_variance"][-1] / var_T - 1), Z_TOL * math.sqrt(2 / 999))
        g = pr.gaussian_random_walk(50, 10, 112)
        self.assertEqual(g["dt"], 1.0)


class TestValidationAndEvidence(unittest.TestCase):
    def test_rejects_invalid_parameters(self):
        bad = [lambda: pr.Binomial(10, 1.5), lambda: pr.Binomial(0, 0.5), lambda: pr.Binomial(10_001, 0.5),
               lambda: pr.Poisson(-1), lambda: pr.Poisson(5000), lambda: pr.Geometric(0), lambda: pr.Normal(0, 0),
               lambda: pr.Exponential(-2), lambda: pr.Uniform(3, 1), lambda: pr.DiscreteUniform(5, 1),
               lambda: pr.FiniteDiscrete([1, 2], [0.5, 0.6]), lambda: pr.FiniteDiscrete([1, 1], [0.5, 0.5]),
               lambda: pr.FiniteDiscrete([1, 2], [-0.1, 1.1]), lambda: pr.make_distribution("cauchy"),
               lambda: pr.make_distribution("normal", mean=0), lambda: pr.Normal().quantile(1.0),
               lambda: pr.Binomial(5, float("nan")), lambda: pr.z_test(1, 0, 1, 10, alternative="both"),
               lambda: pr.t_interval(0, 1, 1), lambda: pr.proportion_interval(11, 10),
               lambda: pr.coverage_simulation("wald", pr.Normal(), 10, 10, 1),
               lambda: pr.central_limit(pr.Normal(), 1000, 20_000, 1),
               lambda: pr.joint_distribution([[0.5, 0.6]], [0], [0, 1]),
               lambda: pr.poisson_process(1000, 100, 1)]
        for i, f in enumerate(bad):
            with self.assertRaises(EngineError, msg=str(i)):
                f()

    def test_results_are_jsonable(self):
        for obj in (pr.bayes_theorem(0.1, 0.8, 0.1, population=1000), pr.Binomial(5, 0.2).describe(),
                    pr.coverage_simulation("wilson", pr.Bernoulli(0.4), 20, 100, 1),
                    pr.stationary_distribution(TestMarkovAndProcesses.P)):
            jsonable(obj)


if __name__ == "__main__":
    unittest.main()
