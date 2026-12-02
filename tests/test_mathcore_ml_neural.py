"""Neural-network engine versus finite differences, high-precision values and hand-derived rules."""
from __future__ import annotations

import math
import unittest

import numpy as np

from studio.mathcore._util import EngineError
from studio.mathcore.ml import datasets as ds
from studio.mathcore.ml import neural as N
from studio.mathcore.reference import ml_ref as ref


class TestActivations(unittest.TestCase):
    def test_derivatives_match_central_differences(self):
        z = np.linspace(-4, 4, 41) + 0.0123          # avoid the ReLU kink at exactly 0
        for name in N.ACTIVATIONS:
            np.testing.assert_allclose(N.activation_derivative(name, z, alpha=0.1),
                                       ref.central_derivative(lambda t: N.activate(name, t, alpha=0.1), z),
                                       atol=1e-7, err_msg=name)
        self.assertEqual(float(N.activation_derivative("relu", 0.0)), 0.0)
        self.assertEqual(float(N.activation_derivative("leaky_relu", 0.0, alpha=0.2)), 0.2)

    def test_values_against_high_precision_and_stability(self):
        for x in (-3.0, -0.5, 0.0, 0.7, 2.5):
            self.assertAlmostEqual(float(N.activate("gelu", x)), ref.mp_gelu(x), places=13)
            self.assertAlmostEqual(float(N.activate("gelu_tanh", x)), ref.mp_gelu(x), delta=1e-3)
        s = N.activate("sigmoid", np.array([-800.0, 800.0]))
        np.testing.assert_allclose(s, [0.0, 1.0])
        sm = N.stable_softmax(np.array([[1000.0, 1000.0, -1000.0]]))
        np.testing.assert_allclose(sm, [[0.5, 0.5, 0.0]])
        z = np.array([0.3, -1.2, 2.0, 0.1])
        J = N.softmax_jacobian(z)
        num = np.column_stack([ref.central_gradient(lambda v: N.stable_softmax(v)[i], z) for i in range(4)]).T
        np.testing.assert_allclose(J, num, atol=1e-8)
        with self.assertRaises(EngineError):
            N.activate("swish", z)
        with self.assertRaises(EngineError):
            N.activate("relu", [math.nan])

    def test_single_neuron(self):
        r = N.neuron([1.0, 2.0], [0.5, -0.25], 0.1, activation="tanh")
        self.assertAlmostEqual(r["z"], 0.1)
        self.assertAlmostEqual(r["a"], math.tanh(0.1))
        f = lambda w: float(N.neuron([1.0, 2.0], w, 0.1, activation="tanh")["a"])  # noqa: E731
        np.testing.assert_allclose(r["da_dw"], ref.central_gradient(f, [0.5, -0.25]), atol=1e-9)
        with self.assertRaises(EngineError):
            N.neuron([1.0], [1.0, 2.0], 0.0)


class TestComputationGraph(unittest.TestCase):
    def _net(self, W1, b1, W2, b2, X, y, loss):
        g = N.ComputationGraph()
        x = g.input(X, "x")
        w1, c1 = g.parameter(W1, "W1"), g.parameter(b1, "b1")
        w2, c2 = g.parameter(W2, "W2"), g.parameter(b2, "b2")
        h = g.activation(g.add(g.matmul(x, w1), c1), "tanh")
        out = g.add(g.matmul(h, w2), c2)
        if loss == "mse":
            L = g.mse_loss(out, g.input(y, "y"))
        elif loss == "bce":
            L = g.bce_with_logits_loss(out, g.input(y, "y"))
        else:
            L = g.softmax_cross_entropy_loss(out, y)
        return g, (w1, c1, w2, c2), L

    def test_backward_matches_finite_differences(self):
        gen = np.random.default_rng(1)
        X = gen.normal(size=(5, 3))
        for loss, k, y in (("mse", 2, gen.normal(size=(5, 2))), ("bce", 1, gen.integers(0, 2, (5, 1)).astype(float)),
                           ("ce", 3, gen.integers(0, 3, 5))):
            params = [gen.normal(size=(3, 4)), gen.normal(size=4), gen.normal(size=(4, k)), gen.normal(size=k)]
            g, ids, L = self._net(*params, X, y, loss)
            g.backward(L)
            for pos, node in enumerate(ids):
                def f(v, pos=pos):
                    ps = list(params)
                    ps[pos] = v
                    gg, _, LL = self._net(*ps, X, y, loss)
                    return float(gg.value(LL))
                np.testing.assert_allclose(g.grad(node), ref.central_gradient(f, params[pos]), atol=1e-7,
                                           err_msg=f"{loss} param {pos}")
            recs = g.records()
            self.assertEqual(recs[-1]["op"], {"mse": "mse", "bce": "bce", "ce": "softmax_ce"}[loss])
            self.assertEqual(float(recs[-1]["grad"]), 1.0)

    def test_scalar_expression_and_vector_matmul(self):
        g = N.ComputationGraph()
        a, b = g.input(2.0, "a"), g.input(-3.0, "b")
        c = g.mul(a, b)
        d = g.add(c, a)            # d = a b + a
        g.backward(d)
        self.assertEqual((float(g.grad(a)), float(g.grad(b))), (-2.0, 2.0))
        g2 = N.ComputationGraph()
        M = np.array([[1.0, 2.0], [3.0, 4.0]])
        v = np.array([0.5, -1.0])
        m_id, v_id = g2.parameter(M), g2.parameter(v)
        s = g2.sum(g2.matmul(m_id, v_id))
        g2.backward(s)
        np.testing.assert_allclose(g2.grad(m_id), np.outer([1, 1], v))
        np.testing.assert_allclose(g2.grad(v_id), M.T @ [1, 1])
        with self.assertRaises(EngineError):
            g2.matmul(m_id, g2.input(np.ones(3)))
        with self.assertRaises(EngineError):
            g2.backward(m_id)


class TestMLP(unittest.TestCase):
    def test_backprop_matches_finite_differences(self):
        gen = np.random.default_rng(2)
        X = gen.normal(size=(6, 3))
        cases = [("mse", [3, 5, 2], gen.normal(size=(6, 2))), ("bce", [3, 4, 4, 1], gen.integers(0, 2, 6)),
                 ("ce", [3, 6, 3], gen.integers(0, 3, 6))]
        for act in ("tanh", "sigmoid", "gelu", "leaky_relu", "relu"):
            for loss, sizes, y in cases:
                params = N.init_mlp(sizes, scheme="xavier", seed=3)
                for p in params:
                    p["b"] = gen.normal(size=p["b"].size) * 0.1
                r = N.mlp_loss_and_grads(params, X, y, loss=loss, activation=act, l2=0.05)
                theta = N.flatten_params(params)
                f = lambda t: N.mlp_loss_and_grads(N.unflatten_params(t, params), X, y, loss=loss,  # noqa: E731
                                                   activation=act, l2=0.05)["loss"]
                np.testing.assert_allclose(N.flatten_params(r["grads"]), ref.central_gradient(f, theta), atol=2e-7,
                                           err_msg=f"{act}/{loss}")
                self.assertEqual(len(r["layer_grad_norms"]), len(sizes) - 1)

    def test_training_learns_xor_and_is_deterministic(self):
        d = ds.xor(80, noise=0.2, seed=0)
        a = N.train_mlp(d.X, d.y, [2, 8, 1], activation="tanh", loss="bce", lr=0.05, steps=300, scheme="xavier", seed=1)
        b = N.train_mlp(d.X, d.y, [2, 8, 1], activation="tanh", loss="bce", lr=0.05, steps=300, scheme="xavier", seed=1)
        np.testing.assert_array_equal(a["trace"].final, b["trace"].final)
        self.assertGreaterEqual(a["accuracy"], 0.95)
        self.assertLess(a["final_loss"], a["trace"].loss[0])
        t = ds.three_blobs(60, seed=1)
        c = N.train_mlp(t.X, t.y, [2, 16, 3], loss="ce", lr=0.02, steps=30, batch_size=20, seed=2, method="adam")
        self.assertGreaterEqual(c["accuracy"], 0.9)
        r = ds.polynomial(40, [0, 0, 1], noise=0.0, seed=0)
        reg = N.train_mlp(r.X, r.y, [1, 16, 1], loss="mse", activation="tanh", lr=0.02, steps=600, scheme="xavier")
        self.assertLess(reg["final_loss"], 0.01)

    def test_initialization_schemes(self):
        gen = np.random.default_rng(0)
        self.assertTrue(np.all(N.init_weights(4, 3, "zeros", gen) == 0))
        x = N.init_weights(30, 20, "xavier", gen)
        self.assertLessEqual(float(np.max(np.abs(x))), math.sqrt(6 / 50))
        h = N.init_weights(32, 32, "he", np.random.default_rng(5))
        self.assertAlmostEqual(float(np.std(h)), math.sqrt(2 / 32), delta=0.03)
        u = N.init_weights(16, 8, "uniform", gen)
        self.assertLessEqual(float(np.max(np.abs(u))), 0.25)
        a, b = N.init_mlp([2, 4, 1], seed=7), N.init_mlp([2, 4, 1], seed=7)
        np.testing.assert_array_equal(a[0]["W"], b[0]["W"])
        for bad in (lambda: N.init_mlp([2, 4, 4, 4, 4, 1]), lambda: N.init_mlp([2, 33, 1]),
                    lambda: N.init_mlp([2]), lambda: N.init_mlp([2, 4, 1], scheme="orthogonal"),
                    lambda: N.train_mlp(np.zeros((4, 2)), [0, 1, 0, 1], [2, 4, 1], loss="hinge"),
                    lambda: N.train_mlp(np.zeros((4, 2)), [0, 1, 2, 1], [2, 4, 1], loss="bce"),
                    lambda: N.train_mlp(np.zeros((4, 3)), [0, 1, 0, 1], [2, 4, 1], loss="bce")):
            with self.assertRaises(EngineError):
                bad()

    def test_vanishing_and_exploding_gradients(self):
        sig = N.gradient_flow(10, activation="sigmoid", scheme="xavier", seed=0)
        relu = N.gradient_flow(10, activation="relu", scheme="he", seed=0)
        boom = N.gradient_flow(10, activation="relu", scheme="normal", seed=0)
        self.assertLess(sig["first_to_last_ratio"], 1e-3)
        self.assertGreater(relu["first_to_last_ratio"], 0.05)
        self.assertGreater(min(boom["layer_grad_norms"]), 1e3 * max(relu["layer_grad_norms"]))   # exploding
        self.assertGreater(boom["activation_std"][-2], 1e3 * boom["activation_std"][0])
        self.assertEqual(len(sig["layer_grad_norms"]), 10)
        with self.assertRaises(EngineError):
            N.gradient_flow(13)


class TestLayers(unittest.TestCase):
    def test_dropout_mask_scaling_and_backward(self):
        X = np.ones((50, 20))
        out, mask = N.dropout_forward(X, 0.3, seed=4)
        kept = mask > 0
        np.testing.assert_allclose(out[kept], 1 / 0.7)
        self.assertAlmostEqual(float(kept.mean()), 0.7, delta=0.05)
        self.assertAlmostEqual(float(out.mean()), 1.0, delta=0.08)
        np.testing.assert_array_equal(N.dropout_forward(X, 0.3, seed=4)[1], mask)
        np.testing.assert_allclose(N.dropout_backward(np.ones_like(X), mask), mask)
        same, _ = N.dropout_forward(X, 0.3, seed=4, training=False)
        np.testing.assert_array_equal(same, X)
        with self.assertRaises(EngineError):
            N.dropout_forward(X, 1.0, seed=0)

    def test_normalization_forward_and_backward(self):
        gen = np.random.default_rng(6)
        X = gen.normal(2, 3, size=(6, 4))
        gamma, beta = gen.normal(size=4), gen.normal(size=4)
        up = gen.normal(size=(6, 4))
        for fwd, bwd, axis in ((N.batch_norm_forward, N.batch_norm_backward, 0),
                               (N.layer_norm_forward, N.layer_norm_backward, 1)):
            out, cache = fwd(X, np.ones(4), np.zeros(4))
            np.testing.assert_allclose(out.mean(axis=axis), 0, atol=1e-12)
            np.testing.assert_allclose(out.var(axis=axis), 1, atol=1e-4)
            out, cache = fwd(X, gamma, beta)
            dX, dg, db = bwd(up, cache)
            np.testing.assert_allclose(dX, ref.central_gradient(lambda x: float(np.sum(fwd(x, gamma, beta)[0] * up)), X),
                                       atol=1e-6)
            np.testing.assert_allclose(dg, ref.central_gradient(lambda g: float(np.sum(fwd(X, g, beta)[0] * up)), gamma),
                                       atol=1e-6)
            np.testing.assert_allclose(db, up.sum(axis=0), atol=1e-12)
        with self.assertRaises(EngineError):
            N.batch_norm_forward(X, np.ones(3), np.zeros(4))

    def test_residual_block_backward(self):
        gen = np.random.default_rng(8)
        x = gen.normal(size=(4, 3))
        W1, b1, W2, b2 = gen.normal(size=(3, 5)), gen.normal(size=5), gen.normal(size=(5, 3)), gen.normal(size=3)
        up = gen.normal(size=(4, 3))
        out, cache = N.residual_block_forward(x, W1, b1, W2, b2, activation="tanh")
        g = N.residual_block_backward(up, cache)
        loss = lambda **kw: float(np.sum(N.residual_block_forward(  # noqa: E731
            kw.get("x", x), kw.get("W1", W1), kw.get("b1", b1), kw.get("W2", W2), kw.get("b2", b2),
            activation="tanh")[0] * up))
        np.testing.assert_allclose(g["dx"], ref.central_gradient(lambda v: loss(x=v), x), atol=1e-7)
        np.testing.assert_allclose(g["dW1"], ref.central_gradient(lambda v: loss(W1=v), W1), atol=1e-7)
        np.testing.assert_allclose(g["db1"], ref.central_gradient(lambda v: loss(b1=v), b1), atol=1e-7)
        np.testing.assert_allclose(g["dW2"], ref.central_gradient(lambda v: loss(W2=v), W2), atol=1e-7)
        np.testing.assert_allclose(g["identity_path"] + g["residual_path"], g["dx"])
        np.testing.assert_array_equal(g["identity_path"], up)
        with self.assertRaises(EngineError):
            N.residual_block_forward(x, W1, b1, W1.T, b1)

    def test_perceptron_rule(self):
        d = ds.two_blobs(40, separation=5.0, std=0.5, seed=3)
        r = N.perceptron(d.X, d.y, epochs=50)
        self.assertTrue(r["converged"])
        self.assertEqual(r["mistakes_per_epoch"][-1], 0)
        ys = 2 * d.y - 1
        self.assertTrue(np.all(ys * (d.X @ r["weights"] + r["bias"]) > 0))
        for u in r["updates"]:
            i = u["index"]
            np.testing.assert_allclose(u["w_after"], u["w_before"] + ys[i] * d.X[i])
            self.assertLessEqual(ys[i] * (d.X[i] @ u["w_before"] + u["b_before"]), 0)
        self.assertEqual(len(r["updates"]), sum(r["mistakes_per_epoch"]))
        x = ds.xor(20, seed=0)
        self.assertFalse(N.perceptron(x.X, x.y, epochs=10)["converged"])
        with self.assertRaises(EngineError):
            N.perceptron(d.X, d.y, lr=0)


if __name__ == "__main__":
    unittest.main()
