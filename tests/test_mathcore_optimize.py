"""Optimization engine versus closed forms, exact minimizers and finite differences."""
from __future__ import annotations

import math
import unittest

import numpy as np

from studio.mathcore import optimize as opt
from studio.mathcore._util import EngineError
from studio.mathcore.reference import ml_ref as ref


def _spd(n: int, seed: int) -> np.ndarray:
    g = np.random.default_rng(seed)
    m = np.round(g.uniform(-2, 2, size=(n, n)), 2)
    return m @ m.T + n * np.eye(n)


class TestOptimizers(unittest.TestCase):
    def test_every_method_reaches_exact_minimizer(self):
        settings = {"gd": (None, 600), "momentum": (None, 600), "nesterov": (None, 600),
                    "rmsprop": (0.003, 2000), "adam": (0.02, 2000), "adamw": (0.02, 2000)}
        for seed in range(4):
            A = _spd(3, seed)
            b = np.round(np.random.default_rng(100 + seed).uniform(-3, 3, 3), 2)
            bowl = opt.quadratic_bowl(A, b)
            exact = ref.exact_quadratic_minimizer(A.tolist(), b.tolist())
            np.testing.assert_allclose(bowl.minimizer, exact, atol=1e-10)
            for method, (lr, steps) in settings.items():
                kw = {"schedule": "cosine"} if method == "rmsprop" else {}
                tr = opt.minimize(bowl.value, bowl.grad, np.zeros(3), method=method,
                                  lr=lr or 1.0 / float(bowl.eigenvalues[0]), steps=steps, **kw)
                tol = 1e-6 if method in ("gd", "momentum", "nesterov") else 2e-3
                np.testing.assert_allclose(tr.final, exact, atol=tol, err_msg=method)
                self.assertEqual(len(tr.params), len(tr.loss))
                self.assertEqual(len(tr.grad_norm), len(tr.loss))
                self.assertEqual(len(tr.lr), len(tr.params) - 1)

    def test_gd_path_matches_closed_form_iteration(self):
        for seed in range(3):
            A = _spd(2, seed)
            bowl = opt.quadratic_bowl(A, [1.0, -2.0])
            lr = 0.5 / float(bowl.eigenvalues[0])
            x0 = np.array([2.0, 3.0])
            tr = opt.gradient_descent(bowl.value, bowl.grad, x0, lr=lr, steps=25)
            M = np.eye(2) - lr * A
            for t, p in enumerate(tr.params):
                np.testing.assert_allclose(p - bowl.minimizer, np.linalg.matrix_power(M, t) @ (x0 - bowl.minimizer),
                                           atol=1e-10)
            self.assertTrue(ref.is_non_increasing(tr.loss))

    def test_momentum_and_nesterov_first_steps_by_hand(self):
        bowl = opt.quadratic_bowl([[2.0, 0.0], [0.0, 1.0]])
        x0 = np.array([1.0, 1.0])
        lr, beta = 0.1, 0.9
        tr = opt.momentum(bowl.value, bowl.grad, x0, lr=lr, steps=2, beta=beta)
        v1 = -lr * bowl.grad(x0)
        x1 = x0 + v1
        v2 = beta * v1 - lr * bowl.grad(x1)
        np.testing.assert_allclose(tr.params[2], x1 + v2, atol=1e-14)
        tn = opt.nesterov(bowl.value, bowl.grad, x0, lr=lr, steps=2, beta=beta)
        x1n = x0 - lr * bowl.grad(x0)
        v1n = x1n - x0
        v2n = beta * v1n - lr * bowl.grad(x1n + beta * v1n)
        np.testing.assert_allclose(tn.params[2], x1n + v2n, atol=1e-14)

    def test_adam_first_step_is_sign_sized_and_adamw_decouples(self):
        bowl = opt.quadratic_bowl([[4.0, 0.0], [0.0, 0.25]])
        x0 = np.array([1.0, -1.0])
        tr = opt.adam(bowl.value, bowl.grad, x0, lr=0.1, steps=1)
        np.testing.assert_allclose(tr.params[1], x0 - 0.1 * np.sign(bowl.grad(x0)), atol=1e-6)
        plain = opt.adam(bowl.value, bowl.grad, x0, lr=0.05, steps=50)
        same = opt.adamw(bowl.value, bowl.grad, x0, lr=0.05, steps=50, weight_decay=0.0)
        np.testing.assert_allclose(plain.final, same.final, atol=0)
        coupled = opt.adam(bowl.value, bowl.grad, x0, lr=0.05, steps=50, weight_decay=0.5)
        decoupled = opt.adamw(bowl.value, bowl.grad, x0, lr=0.05, steps=50, weight_decay=0.5)
        self.assertGreater(float(np.linalg.norm(coupled.final - decoupled.final)), 1e-4)
        tw = opt.adamw(bowl.value, bowl.grad, x0, lr=0.1, steps=1, weight_decay=0.5)
        np.testing.assert_allclose(tw.params[1], tr.params[1] - 0.1 * 0.5 * x0, atol=1e-6)

    def test_gradients_match_central_differences(self):
        for seed in range(3):
            bowl = opt.quadratic_bowl(_spd(3, seed), [0.5, -1.0, 2.0], 1.5)
            x = np.random.default_rng(seed).normal(size=3)
            np.testing.assert_allclose(bowl.grad(x), ref.central_gradient(bowl.value, x), atol=1e-6)
        f, g = opt.rosenbrock()
        for p in ([-1.2, 1.0], [0.3, 0.7], [2.0, -1.0]):
            np.testing.assert_allclose(g(p), ref.central_gradient(f, p, h=1e-6), rtol=1e-6, atol=1e-4)
        self.assertEqual(f([1.0, 1.0]), 0.0)

    def test_learning_rate_schedules(self):
        np.testing.assert_allclose(opt.learning_rates(0.4, 5, "step", step_size=2, gamma=0.5), [0.4, 0.4, 0.2, 0.2, 0.1])
        np.testing.assert_allclose(opt.learning_rates(1.0, 4, "exponential", gamma=0.9), [1, 0.9, 0.81, 0.729])
        cos = opt.learning_rates(1.0, 11, "cosine", min_lr=0.1)
        self.assertAlmostEqual(cos[0], 1.0)
        self.assertAlmostEqual(cos[-1], 0.1)
        self.assertAlmostEqual(cos[5], 0.55)
        self.assertTrue(np.all(np.diff(cos) <= 1e-15))
        wc = opt.learning_rates(1.0, 10, "warmup_cosine", warmup_steps=4)
        np.testing.assert_allclose(wc[:4], [0.25, 0.5, 0.75, 1.0])
        self.assertAlmostEqual(wc[4], 1.0)
        self.assertAlmostEqual(wc[-1], 0.0)
        for bad in ({"schedule": "linear"}, {"schedule": "step", "gamma": 1.5}, {"schedule": "warmup_cosine"}):
            with self.assertRaises(EngineError):
                opt.learning_rates(0.1, 10, **bad)

    def test_divergence_raises_or_is_flagged(self):
        bowl = opt.bowl_2d(10.0)
        too_big = 1.05 * bowl.max_stable_lr
        with self.assertRaises(EngineError):
            opt.gradient_descent(bowl.value, bowl.grad, [1.0, 1.0], lr=too_big, steps=2000)
        tr = opt.gradient_descent(bowl.value, bowl.grad, [1.0, 1.0], lr=too_big, steps=2000, divergence="flag")
        self.assertTrue(tr.diverged)
        self.assertTrue(all(math.isfinite(v) for v in tr.loss))
        self.assertLess(tr.steps, 2000)
        ok = opt.gradient_descent(bowl.value, bowl.grad, [1.0, 1.0], lr=0.95 * bowl.max_stable_lr, steps=2000)
        self.assertFalse(ok.diverged)
        self.assertLess(ok.final_loss, 1e-8)

    def test_condition_number_slows_gradient_descent(self):
        study = opt.condition_number_study([1.0, 10.0, 100.0], tol=1e-8, steps=1000)
        steps = [s["steps_to_tolerance"] for s in study]
        self.assertTrue(steps[0] < steps[1] < steps[2])
        for s in study[1:]:
            self.assertAlmostEqual(s["predicted_contraction"], (s["kappa"] - 1) / (s["kappa"] + 1), places=12)
            ratio = s["loss"][41] / s["loss"][40]           # loss shrinks by contraction^2 per step
            self.assertAlmostEqual(ratio, s["predicted_contraction"] ** 2, delta=1e-6)

    def test_tolerance_stops_early(self):
        bowl = opt.bowl_2d(1.0)
        tr = opt.gradient_descent(bowl.value, bowl.grad, [1.0, 1.0], lr=1.0, steps=50, tol=1e-12)
        self.assertTrue(tr.converged)
        self.assertEqual(tr.steps, 1)


class TestStochastic(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(5)
        self.X = np.column_stack([np.ones(40), g.normal(size=40)])
        self.y = self.X @ np.array([1.0, -2.0]) + 0.1 * g.normal(size=40)

    def val(self, th, idx):
        return float(np.mean((self.X[idx] @ th - self.y[idx]) ** 2))

    def grad(self, th, idx):
        return 2 * self.X[idx].T @ (self.X[idx] @ th - self.y[idx]) / len(idx)

    def test_minibatches_partition_each_epoch_and_are_seeded(self):
        a = opt.stochastic_minimize(self.val, self.grad, [0, 0], 40, batch_size=8, epochs=3, seed=11, lr=0.05)
        b = opt.stochastic_minimize(self.val, self.grad, [0, 0], 40, batch_size=8, epochs=3, seed=11, lr=0.05)
        c = opt.stochastic_minimize(self.val, self.grad, [0, 0], 40, batch_size=8, epochs=3, seed=12, lr=0.05)
        self.assertEqual(a.steps, 15)
        for e in range(3):
            np.testing.assert_array_equal(np.sort(np.concatenate(a.batches[5 * e:5 * e + 5])), np.arange(40))
        for x, y in zip(a.params, b.params):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(all(np.array_equal(x, y) for x, y in zip(a.batches, c.batches)))

    def test_full_batch_equals_deterministic_descent(self):
        everything = np.arange(40)
        s = opt.stochastic_minimize(self.val, self.grad, [0, 0], 40, batch_size=40, epochs=30, seed=0, lr=0.1)
        d = opt.gradient_descent(lambda t: self.val(t, everything), lambda t: self.grad(t, everything), [0, 0],
                                 lr=0.1, steps=30)
        np.testing.assert_allclose(s.final, d.final, atol=1e-12)

    def test_sgd_converges_near_least_squares(self):
        exact = ref.exact_ols(self.X[:, 1:], self.y)
        for method, lr in (("gd", 0.05), ("momentum", 0.02), ("adam", 0.05)):
            tr = opt.stochastic_minimize(self.val, self.grad, [0, 0], 40, batch_size=10, epochs=100, seed=3,
                                         lr=lr, method=method, schedule="cosine")
            np.testing.assert_allclose(tr.final, exact, atol=0.03, err_msg=method)
            self.assertEqual(len(tr.batch_loss), tr.steps)


class TestValidation(unittest.TestCase):
    def test_bad_inputs_rejected(self):
        bowl = opt.bowl_2d(2.0)
        f, g = bowl.value, bowl.grad
        bad_calls = [
            lambda: opt.minimize(f, g, [1, 1], method="lbfgs"),
            lambda: opt.minimize(f, g, [1, 1], lr=0.0),
            lambda: opt.minimize(f, g, [1, 1], lr=float("nan")),
            lambda: opt.minimize(f, g, [1, 1], steps=0),
            lambda: opt.minimize(f, g, [1, 1], steps=5000),
            lambda: opt.minimize(f, g, [math.inf, 1]),
            lambda: opt.minimize(f, g, np.zeros(5000)),
            lambda: opt.minimize(f, lambda x: np.zeros(3), [1, 1]),
            lambda: opt.minimize(lambda x: np.ones(2), g, [1, 1]),
            lambda: opt.minimize(f, g, [1, 1], method="adam", beta1=1.0),
            lambda: opt.minimize(f, g, [1, 1], divergence="ignore"),
            lambda: opt.stochastic_minimize(lambda t, i: 0.0, lambda t, i: t, [1.0], 10, batch_size=20, epochs=1, seed=0),
            lambda: opt.stochastic_minimize(lambda t, i: 0.0, lambda t, i: t, [1.0], 10, batch_size=1, epochs=300, seed=0),
            lambda: opt.stochastic_minimize(lambda t, i: 0.0, lambda t, i: t, [1.0], 10, batch_size=2, epochs=1, seed=-1),
            lambda: opt.quadratic_bowl([[1, 0], [0, -1]]),
            lambda: opt.quadratic_bowl([[1, 2], [0, 1]]),
            lambda: opt.bowl_2d(0.5),
            lambda: opt.condition_number_study([1.0], lr_rule="guess"),
        ]
        for call in bad_calls:
            with self.assertRaises(EngineError):
                call()


if __name__ == "__main__":
    unittest.main()
