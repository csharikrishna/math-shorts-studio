"""Signals engine versus independent oracles (numpy.fft, exact SymPy, closed-form pairs)."""
from __future__ import annotations

import math
import unittest

import numpy as np
import sympy as sp

from studio.mathcore import signals as sg
from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.reference import signals_ref as ref


class TestFourierSeries(unittest.TestCase):
    def test_coefficients_match_exact_integrals(self):
        x = sp.Symbol("x", real=True)
        cases = [
            ("x**2", x ** 2, -math.pi, 2 * math.pi),
            ("exp(x)", sp.exp(x), -math.pi, 2 * math.pi),
            ("x*(2 - x)", x * (2 - x), 0.0, 2.0),
            ("abs(x) + sin(3*x)", sp.Abs(x) + sp.sin(3 * x), -math.pi, 2 * math.pi),
        ]
        for src, sym, start, period in cases:
            got = sg.fourier_coefficients(src, period=period, n_harmonics=6, start=start, n_grid=8192)
            exact = ref.exact_fourier_coefficients(sym, x, start, period, 6)
            self.assertAlmostEqual(got.a0, exact["a0"], delta=1e-4 * max(1, abs(exact["a0"])), msg=src)
            np.testing.assert_allclose(got.a, exact["a"], atol=2e-4 * max(1, abs(exact["a0"])), err_msg=src)
            np.testing.assert_allclose(got.b, exact["b"], atol=2e-4 * max(1, abs(exact["a0"])), err_msg=src)

    def test_complex_coefficients_are_consistent(self):
        c = sg.fourier_coefficients("x + cos(2*x)", n_harmonics=4)
        cn = c.complex_coefficients()
        self.assertAlmostEqual(cn[2].real, 0.5, places=6)
        for n in range(1, 5):
            self.assertAlmostEqual(cn[-n], cn[n].conjugate())

    def test_standard_waves_closed_form_vs_quadrature(self):
        for kind in ("square", "sawtooth", "triangle"):
            for period in (2 * math.pi, 3.0):
                w = sg.standard_wave(kind, n_harmonics=9, amplitude=1.5, period=period)
                q = sg.fourier_coefficients(w["expression"], period=period, n_harmonics=9)
                np.testing.assert_allclose(q.a, w["coefficients"].a, atol=1e-5, err_msg=kind)
                np.testing.assert_allclose(q.b, w["coefficients"].b, atol=1e-5, err_msg=kind)

    def test_partial_sums_converge_and_expression_renders(self):
        r = sg.fourier_partial_sums("abs(x)", orders=(1, 3, 9, 27))
        errs = [r["rms_error"][n] for n in (1, 3, 9, 27)]
        self.assertTrue(all(a > b for a, b in zip(errs, errs[1:])))
        self.assertLess(errs[-1], 0.02)
        expr = sg.fourier_partial_sum_expression("x", n_harmonics=3)
        self.assertIn("sin", expr)

    def test_gibbs_overshoot_tends_to_constant(self):
        g = sg.gibbs_overshoot((5, 21, 101, 301))
        fr = [row["overshoot_fraction"] for row in g["rows"]]
        self.assertAlmostEqual(g["limit_fraction"], ref.gibbs_limit_exact(), places=12)
        self.assertAlmostEqual(fr[-1], ref.gibbs_limit_exact(), delta=2e-4)
        self.assertTrue(all(f > 0.085 for f in fr))  # does not vanish
        xs = [row["x_peak"] for row in g["rows"]]
        self.assertTrue(all(a > b for a, b in zip(xs, xs[1:])))  # but it narrows

    def test_rejects_invalid(self):
        for bad in (lambda: sg.fourier_coefficients("__import__('os')"),
                    lambda: sg.fourier_coefficients("x", period=-1),
                    lambda: sg.fourier_coefficients("x", n_harmonics=10_000),
                    lambda: sg.fourier_coefficients("1/x", n_grid=4),
                    lambda: sg.standard_wave("sine")):
            with self.assertRaises(EngineError):
                bad()


class TestTransforms(unittest.TestCase):
    def test_continuous_ft_of_pulses(self):
        f = np.linspace(-2, 2, 41)
        for a in (0.5, 1.0, 3.0):
            r = sg.continuous_fourier_transform(f"exp(-{a}*t**2)", f, window=(-12, 12))
            np.testing.assert_allclose(r["X"], ref.gaussian_ft(a, f), atol=1e-8)
        r = sg.continuous_fourier_transform("heaviside(t + 0.5) - heaviside(t - 0.5)", f, window=(-2, 2), n_grid=20001)
        np.testing.assert_allclose(r["X"], ref.rect_ft(1.0, f), atol=1e-3)
        r = sg.continuous_fourier_transform("heaviside(t)*exp(-2*t)", f, window=(-1, 20), n_grid=20001)
        np.testing.assert_allclose(r["X"], ref.one_sided_exp_ft(2.0, f), atol=2e-3)

    def test_dft_and_fft_match_numpy(self):
        g = np.random.default_rng(3)
        for n in (1, 2, 8, 64, 1024):
            x = g.normal(size=n) + 1j * g.normal(size=n)
            np.testing.assert_allclose(sg.fft_radix2(x).spectrum, ref.fft_oracle(x), atol=1e-9 * n)
        for n in (3, 12, 100):
            x = g.normal(size=n)
            np.testing.assert_allclose(sg.dft(x), ref.fft_oracle(x), atol=1e-9 * n)
            np.testing.assert_allclose(sg.idft(sg.dft(x)).real, x, atol=1e-10)

    def test_fft_records_stages(self):
        x = np.arange(16, dtype=float)
        r = sg.fft_radix2(x)
        self.assertEqual(len(r.stages), 5)
        self.assertEqual(len(r.butterflies), 4)
        self.assertEqual(list(r.bit_reversed_order[:4]), [0, 8, 4, 12])
        np.testing.assert_allclose(r.stages[-1], ref.fft_oracle(x), atol=1e-10)
        jsonable({"stages": [np.abs(s) for s in r.stages]})
        with self.assertRaises(EngineError):
            sg.fft_radix2(np.ones(12))
        with self.assertRaises(EngineError):
            sg.fft_radix2(np.ones(2048))

    def test_parseval_and_harmonics(self):
        g = np.random.default_rng(5)
        for n in (16, 100, 512):
            r = sg.parseval_energy(g.normal(size=n))
            self.assertLess(r["relative_error"], 1e-12)
        fs, n = 256.0, 512
        t = np.arange(n) / fs
        x = 2.0 * np.cos(2 * math.pi * 16 * t + 0.4) + 0.7 * np.cos(2 * math.pi * 40 * t - 1.0) + 0.3
        comps = sg.harmonic_decomposition(x, fs, top_k=2)["components"]
        self.assertEqual([c["freq"] for c in comps], [16.0, 40.0])
        self.assertAlmostEqual(comps[0]["amplitude"], 2.0, places=9)
        self.assertAlmostEqual(comps[0]["phase"], 0.4, places=9)
        self.assertAlmostEqual(comps[1]["phase"], -1.0, places=9)
        self.assertEqual(len(sg.frequency_bins(n, fs)), n // 2 + 1)


class TestConvolution(unittest.TestCase):
    def test_linear_convolution_and_correlation(self):
        g = np.random.default_rng(7)
        for m, n in ((5, 3), (3, 8), (64, 17), (1, 4)):
            x, h = g.normal(size=m), g.normal(size=n)
            for mode in ("full", "same", "valid"):
                np.testing.assert_allclose(sg.convolve(x, h, mode), ref.convolve_oracle(x, h, mode), atol=1e-12)
                np.testing.assert_allclose(sg.cross_correlate(x, h, mode)["values"], ref.correlate_oracle(x, h, mode),
                                           atol=1e-12)
        a = np.zeros(32); a[5:9] = [1, 2, 3, 2]
        b = np.roll(a, 7)
        self.assertEqual(sg.cross_correlate(b, a)["peak_lag"], 7)

    def test_convolution_theorem(self):
        g = np.random.default_rng(9)
        for n in (8, 12, 64):
            x, h = g.normal(size=n), g.normal(size=n // 2)
            r = sg.circular_convolution(x, h, n)
            self.assertLess(r["max_difference"], 1e-10)
        # circular with enough zero padding equals linear convolution
        x, h = g.normal(size=10), g.normal(size=7)
        r = sg.circular_convolution(x, h, 16)
        np.testing.assert_allclose(r["via_dft"], ref.convolve_oracle(x, h), atol=1e-10)
        with self.assertRaises(EngineError):
            sg.circular_convolution(x, h, 4)
        with self.assertRaises(EngineError):
            sg.convolve(x, h, "wrap")


class TestSampling(unittest.TestCase):
    def test_alias_formula_matches_spectrum(self):
        fs, n = 100.0, 1000
        for f in (10, 30, 60, 90, 130, 170, 250):
            self.assertAlmostEqual(sg.alias_frequency(f, fs), ref.alias_by_spectrum(f, fs, n), places=9)
        self.assertEqual(sg.alias_frequency(30, 100), 30)

    def test_reconstruction_error_depends_on_nyquist(self):
        comps = [(1.0, 3.0), (0.5, 7.0, 0.3)]
        good = sg.sampling_demo(comps, 40.0, duration=4.0)
        bad = sg.sampling_demo(comps, 10.0, duration=4.0)
        self.assertTrue(good["nyquist_satisfied"])
        self.assertFalse(bad["nyquist_satisfied"])
        self.assertLess(good["max_error"], 0.05)
        self.assertGreater(bad["max_error"], 0.3)
        self.assertEqual(bad["aliases"][1]["alias"], 3.0)
        with self.assertRaises(EngineError):
            sg.sampling_demo(comps, 1e6, duration=10)


class TestFilters(unittest.TestCase):
    def test_fir_attenuation_and_response(self):
        fs = 1000.0
        lp = sg.fir_design(101, 100.0, fs, kind="lowpass")
        r = sg.frequency_response(lp["taps"], n_points=1001, fs=fs)
        np.testing.assert_allclose(r["H"], ref.dtft_oracle(lp["taps"], [1.0], 1001), atol=1e-10)
        f = r["freqs_hz"]
        self.assertLess(np.max(np.abs(r["magnitude"][f < 60] - 1)), 0.01)
        self.assertLess(np.max(r["magnitude_db"][f > 160]), -45)  # Hamming stopband
        hp = sg.fir_design(101, 100.0, fs, kind="highpass", window_kind="hann")
        rh = sg.frequency_response(hp["taps"], n_points=1001, fs=fs)
        self.assertLess(np.max(rh["magnitude"][f < 40]), 0.01)
        self.assertLess(np.max(np.abs(rh["magnitude"][f > 160] - 1)), 0.01)
        bp = sg.fir_design(151, (100.0, 200.0), fs, kind="bandpass")
        rb = sg.frequency_response(bp["taps"], n_points=1001, fs=fs)
        self.assertAlmostEqual(float(np.interp(150, f, rb["magnitude"])), 1.0, places=3)
        self.assertLess(np.max(rb["magnitude"][(f < 50) | (f > 260)]), 0.01)
        t = np.arange(2000) / fs
        x = np.sin(2 * math.pi * 30 * t) + np.sin(2 * math.pi * 300 * t)
        y = sg.apply_filter(lp["taps"], [1.0], x)
        np.testing.assert_allclose(y, ref.filter_oracle(lp["taps"], [1.0], x), atol=1e-12)
        delay = 50
        np.testing.assert_allclose(y[300:], np.sin(2 * math.pi * 30 * (t[300:] - delay / fs)), atol=0.01)

    def test_iir_lowpass_and_difference_equations(self):
        iir = sg.first_order_lowpass(10.0, 1000.0)
        x = np.random.default_rng(1).normal(size=300)
        np.testing.assert_allclose(sg.apply_filter(iir["b"], iir["a"], x), ref.filter_oracle(iir["b"], iir["a"], x),
                                   atol=1e-12)
        step = sg.difference_equation_response(iir["b"], iir["a"], n_samples=2000, kind="step")
        self.assertAlmostEqual(step["y"][-1], 1.0, places=6)
        r = sg.frequency_response(iir["b"], iir["a"], n_points=513)
        np.testing.assert_allclose(r["H"], ref.dtft_oracle(iir["b"], iir["a"], 513), atol=1e-10)
        for b, a in (([1, 0.5], [1, -0.9, 0.2]), ([0.2, 0.3, 0.1], [1, 0.1, -0.3, 0.05])):
            x = np.random.default_rng(2).normal(size=100)
            np.testing.assert_allclose(sg.apply_filter(b, a, x), ref.filter_oracle(b, a, x), atol=1e-12)

    def test_rejects_invalid(self):
        for bad in (lambda: sg.fir_design(100, 50, 1000), lambda: sg.fir_design(51, 600, 1000),
                    lambda: sg.fir_design(51, (200, 100), 1000, kind="bandpass"),
                    lambda: sg.window("kaiser", 11), lambda: sg.apply_filter([1], [0, 1], [1, 2]),
                    lambda: sg.frequency_response([1], [1, -1])):
            with self.assertRaises(EngineError):
                bad()


class TestLaplaceAndZ(unittest.TestCase):
    def test_laplace_pairs_against_table(self):
        s_vals = [2.0 + 0.5j, 3.5, 5 - 2j]
        cases = [("exp(-2*t)", "exp", {"a": -2}), ("sin(3*t)", "sin", {"b": 3}), ("cos(2*t)", "cos", {"b": 2}),
                 ("t**2*exp(t)", "t_pow_exp", {"n": 2, "a": 1}), ("exp(-t)*sin(2*t)", "damped_sin", {"a": -1, "b": 2})]
        s = sp.Symbol("s")
        for src, kind, p in cases:
            F = sg.laplace_transform(src)["F"]
            for sv in s_vals:
                self.assertAlmostEqual(complex(F.subs(s, sv).evalf()), ref.laplace_table(kind, sv, **p), places=10,
                                       msg=src)

    def test_inverse_laplace_round_trip(self):
        t = sp.Symbol("t", positive=True)
        for F, f_expected in (("1/(s*(s + 1))", 1 - sp.exp(-t)), ("1/(s + 1)**2", t * sp.exp(-t)),
                              ("(s + 3)/(s**2 + 2*s + 5)", sp.exp(-t) * (sp.cos(2 * t) + sp.sin(2 * t)))):
            f = sg.inverse_laplace(F)["f"]
            for tv in (0.3, 1.0, 2.7):
                self.assertAlmostEqual(float(f.subs(t, tv)), float(f_expected.subs(t, tv)), places=10)
        with self.assertRaises(EngineError):
            sg.inverse_laplace("s**2/(s + 1)")
        with self.assertRaises(EngineError):
            sg.inverse_laplace("exp(-s)/s")

    def test_transfer_function_responses_match_sympy(self):
        ts = np.linspace(0, 6, 61)
        for num, den in (([1], [1, 3, 2]), ([2, 1], [1, 2, 5]), ([1], [1, 1]), ([1, 0, 4], [1, 3, 3, 1])):
            for kind in ("step", "impulse"):
                r = sg.time_response(num, den, kind=kind, t_end=6.0, n_points=61)
                exact = ref.inverse_laplace_values(num, den, ts, kind=kind)
                np.testing.assert_allclose(r["y"][1:], exact[1:], atol=1e-8, err_msg=f"{num}/{den} {kind}")

    def test_pole_stability_agrees_with_time_response(self):
        cases = {"stable": ([1], [1, 2, 2]), "unstable": ([1], [1, -1, 2]), "marginally stable": ([1], [1, 0, 4])}
        for verdict, (num, den) in cases.items():
            tf = sg.transfer_function(num, den)
            self.assertEqual(tf["stability"], verdict)
            y = sg.time_response(num, den, kind="impulse", t_end=40.0, n_points=2001)["y"]
            tail, head = np.max(np.abs(y[-200:])), np.max(np.abs(y[:400]))
            if verdict == "stable":
                self.assertLess(tail, 1e-6)
            elif verdict == "unstable":
                self.assertGreater(tail, 1e3 * head)
            else:
                self.assertAlmostEqual(tail, head, delta=0.05 * head)
        r = sg.time_response([4], [1, 2, 4], t_end=20.0)
        self.assertAlmostEqual(r["y"][-1], r["final_value"], places=6)
        np.testing.assert_allclose(sorted(sg.transfer_function([1, 1], [1, 5, 6])["poles"].real), [-3, -2])
        self.assertEqual(sg.transfer_function([1], [1, 0, 0])["stability"], "unstable")  # double pole at 0
        with self.assertRaises(EngineError):
            sg.transfer_function([1, 0, 0], [1, 1])

    def test_bode_first_order(self):
        b = sg.bode([1], [1, 1], w_min=0.01, w_max=100, n_points=201)
        i = int(np.argmin(np.abs(b["w"] - 1.0)))
        self.assertAlmostEqual(b["magnitude_db"][i], -10 * math.log10(2), places=6)
        self.assertAlmostEqual(b["phase_deg"][i], -45.0, places=6)
        self.assertAlmostEqual(b["phase_deg"][-1], -90.0, delta=1.0)

    def test_z_transforms(self):
        zs = [2.0, 1.5 + 1j, -3.0]
        for a in (0.5, -0.8, 0.25):
            X = sg.z_transform(f"({a})**n")["X"]
            Xs = sg.z_transform(f"1.5*({a})**n")["X"]
            Xr = sg.z_transform(f"n*({a})**n")["X"]
            for zv in zs:
                self.assertAlmostEqual(complex(X.subs(sp.Symbol("z"), zv).evalf()), ref.geometric_z_transform(a, zv),
                                       places=10)
                self.assertAlmostEqual(complex(Xs.subs(sp.Symbol("z"), zv).evalf()), 1.5 * ref.geometric_z_transform(a, zv),
                                       places=10)
                self.assertAlmostEqual(complex(Xr.subs(sp.Symbol("z"), zv).evalf()),
                                       ref.ramp_geometric_z_transform(a, zv), places=10)
        seq = [1.0, -2.0, 0.5, 3.0]
        r = sg.z_transform_sequence(seq, zs)
        for zv, val in zip(zs, r["values"]):
            self.assertAlmostEqual(val, sum(c * zv ** (-k) for k, c in enumerate(seq)), places=12)

    def test_discrete_system_stability_matches_impulse_response(self):
        for b, a, stable in (([1], [1, -0.5], True), ([1], [1, -1.2], False), ([1, 1], [1, -1.0, 0.5], True),
                             ([1], [1, 0.0, 1.21], False)):
            sys_ = sg.discrete_system(b, a)
            self.assertEqual(sys_["stable"], stable)
            y = sg.difference_equation_response(b, a, n_samples=200)["y"]
            if stable:
                self.assertLess(abs(y[-1]), 1e-6)
            else:
                self.assertGreater(np.max(np.abs(y[-20:])), 10)
        r = sg.discrete_system([1, -1], [1, -0.5])
        np.testing.assert_allclose(r["zeros"], [1.0])
        np.testing.assert_allclose(r["poles"], [0.5])


class TestTimeFrequency(unittest.TestCase):
    def test_chirp_ridge_tracks_instantaneous_frequency(self):
        c = sg.linear_chirp(50, 400, duration=1.0, fs=2000)
        st = sg.stft(c["x"], 2000, frame_len=256, hop=64)
        inst = 50 + 350 * st["times"]
        self.assertLess(np.max(np.abs(st["ridge_freqs"] - inst)), 2 * st["freq_resolution"])
        self.assertTrue(np.all(np.diff(st["ridge_freqs"]) >= 0))

    def test_two_tone_has_two_constant_ridges(self):
        fs = 1000
        t = np.arange(2048) / fs
        x = np.cos(2 * math.pi * 125 * t) + 0.5 * np.cos(2 * math.pi * 250 * t)
        st = sg.stft(x, fs, frame_len=128)
        self.assertTrue(np.allclose(st["ridge_freqs"], 125.0))
        col = st["freqs"].tolist().index(250.0)
        self.assertTrue(np.all(st["magnitude"][:, col] > 0.3 * st["magnitude"].max()))
        with self.assertRaises(EngineError):
            sg.stft(x, fs, frame_len=100)


if __name__ == "__main__":
    unittest.main()
