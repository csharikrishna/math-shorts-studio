"""Attention / transformer and generative-model engines versus independent oracles."""
from __future__ import annotations

import math
import unittest

import numpy as np

from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.ml import attention as at
from studio.mathcore.ml import generative as gn
from studio.mathcore.ml import text as tx
from studio.mathcore.reference import ml_seq_ref as ref


def _seq(n, d, seed):
    return np.random.default_rng(seed).normal(size=(n, d))


class TestAttention(unittest.TestCase):
    def test_softmax_exact_and_stable(self):
        for logits in ([1, 2, 3], [0.5, -0.25, 3.75, 1], [-2, -2, -2]):
            for T in (0.5, 1, 3):
                np.testing.assert_allclose(at.softmax(logits, temperature=T), ref.exact_softmax(logits, T), atol=1e-14)
        big = at.softmax([1000.0, 1001.0])
        np.testing.assert_allclose(big, ref.exact_softmax([0, 1]), atol=1e-14)
        np.testing.assert_allclose(at.softmax([0.0, -np.inf, 1.0]), [1 / (1 + math.e), 0, math.e / (1 + math.e)])
        with self.assertRaises(EngineError):
            at.softmax([1.0, 2.0], temperature=0)
        with self.assertRaises(EngineError):
            at.softmax([-np.inf, -np.inf])

    def test_attention_matches_loops_with_causal_mask(self):
        for seed in range(6):
            n, d = 2 + seed, 4
            Q, K, V = _seq(n, d, seed), _seq(n, d, seed + 10), _seq(n, 3, seed + 20)
            for causal in (False, True):
                r = at.scaled_dot_product_attention(Q, K, V, causal=causal)
                lo = ref.loop_attention(Q, K, V, causal)
                np.testing.assert_allclose(r["weights"], lo["weights"], atol=1e-12)
                np.testing.assert_allclose(r["output"], lo["output"], atol=1e-12)
                np.testing.assert_allclose(r["weights"].sum(axis=1), 1.0, atol=1e-12)
                np.testing.assert_allclose(r["scaled_scores"], Q @ K.T / math.sqrt(d))
                np.testing.assert_allclose(r["unnormalized"] / r["row_sums"][:, None], r["weights"], atol=1e-14)
                self.assertTrue(np.all(r["unnormalized"][~r["allowed"]] == 0))
                np.testing.assert_allclose(r["unnormalized"].max(axis=1), 1.0)
                if causal:
                    self.assertTrue(np.all(np.triu(r["weights"], 1) == 0))
                    self.assertTrue(np.all(~np.triu(np.ones((n, n), bool), 1) | ~r["allowed"]))

    def test_self_cross_and_multihead(self):
        for seed in range(4):
            x, enc = _seq(5, 8, seed), _seq(3, 8, seed + 50)
            p = at.init_attention_params(8, seed)
            for heads in (1, 2, 4):
                for causal in (False, True):
                    r = at.multi_head_attention(x, p, heads, causal=causal)
                    np.testing.assert_allclose(r["output"], ref.loop_multihead(x, p["w_q"], p["w_k"], p["w_v"], p["w_o"], heads, causal), atol=1e-12)
                    self.assertEqual(len(r["heads"]), heads)
                cr = at.multi_head_attention(x, p, heads, context=enc)
                np.testing.assert_allclose(cr["output"], ref.loop_multihead(x, p["w_q"], p["w_k"], p["w_v"], p["w_o"], heads, context=enc), atol=1e-12)
                self.assertEqual(cr["heads"][0]["weights"].shape, (5, 3))
            sa = at.self_attention(x, p)
            ca = at.cross_attention(x, enc, p)
            self.assertEqual((sa["kind"], ca["kind"]), ("self", "cross"))
            self.assertEqual(ca["weights"].shape, (5, 3))
        with self.assertRaises(EngineError):
            at.multi_head_attention(_seq(3, 8, 0), at.init_attention_params(8, 0), 3)
        with self.assertRaises(EngineError):
            at.scaled_dot_product_attention(_seq(3, 4, 0), _seq(2, 4, 1), _seq(2, 4, 2), causal=True)

    def test_positional_encodings_and_rope(self):
        pe = at.sinusoidal_positional_encoding(10, 6)
        for p in range(10):
            for i in range(6):
                self.assertAlmostEqual(pe[p, i], ref.sinusoid(p, i, 6), places=12)
        g = np.random.default_rng(3)
        for _ in range(5):
            q, k = g.normal(size=8), g.normal(size=8)
            out = at.rope(np.vstack([q, k]), [3, 7])["output"]
            np.testing.assert_allclose(out[0], ref.rope_rotate(q, 3), atol=1e-12)
            np.testing.assert_allclose(out[1], ref.rope_rotate(k, 7), atol=1e-12)
            self.assertAlmostEqual(float(np.linalg.norm(out[0])), float(np.linalg.norm(q)), places=12)
            rel = at.rope_relative_scores(q, k, [(0, 2), (5, 7), (9, 11), (0, 5), (4, 9)])
            self.assertAlmostEqual(rel[0]["score"], rel[1]["score"], places=10)
            self.assertAlmostEqual(rel[1]["score"], rel[2]["score"], places=10)
            self.assertAlmostEqual(rel[3]["score"], rel[4]["score"], places=10)
            self.assertAlmostEqual(rel[0]["score"], float(np.dot(q, ref.rope_rotate(k, 2))), places=10)
        with self.assertRaises(EngineError):
            at.rope(np.ones((2, 3)))

    def test_layernorm_gelu_ffn(self):
        x = _seq(4, 6, 1) * 3 + 2
        ln = at.layer_norm(x)
        np.testing.assert_allclose(ln["output"], ref.loop_layer_norm(x), atol=1e-12)
        np.testing.assert_allclose(ln["output"].mean(axis=1), 0, atol=1e-12)
        for v in (-3.0, -0.5, 0.0, 0.7, 2.5):
            self.assertAlmostEqual(float(at.gelu(v)), ref.exact_gelu(v), places=14)
        p = at.init_ffn_params(6, 12, 2)
        f = at.feedforward(x, p)
        np.testing.assert_allclose(f["output"][1], at.feedforward(x[1:2], p)["output"][0])  # position-wise

    def test_transformer_blocks_record_everything(self):
        x = _seq(5, 8, 7)
        p = at.init_transformer_params(8, 16, 3)
        b = at.transformer_block(x, p, 2, causal=True)
        np.testing.assert_allclose(b["residual_1"], x + b["attention"]["output"])
        np.testing.assert_allclose(b["output"], b["residual_1"] + b["ffn"]["output"])
        # causal: changing the last token leaves earlier outputs unchanged
        x2 = x.copy()
        x2[-1] += np.arange(8.0)          # not a uniform shift (layer norm would erase that)
        np.testing.assert_allclose(at.transformer_block(x2, p, 2, causal=True)["output"][:-1], b["output"][:-1], atol=1e-12)
        e = at.encoder_block(x, p, 2)
        self.assertFalse(np.allclose(at.encoder_block(x2, p, 2)["output"][0], e["output"][0]))
        pd = at.init_transformer_params(8, 16, 4, cross=True)
        enc = e["output"][:3]
        d = at.decoder_block(x, enc, pd, 2)
        np.testing.assert_allclose(d["output"], d["residual_2"] + d["ffn"]["output"])
        self.assertEqual(d["cross_attention"]["heads"][0]["weights"].shape, (5, 3))
        np.testing.assert_allclose(at.decoder_block(x2, enc, pd, 2)["output"][:-1], d["output"][:-1], atol=1e-12)
        np.testing.assert_array_equal(at.transformer_block(x, at.init_transformer_params(8, 16, 3), 2)["output"],
                                      at.transformer_block(x, p, 2)["output"])
        jsonable(b)
        jsonable(d)

    def test_next_token_head_cross_entropy(self):
        h = _seq(4, 6, 2)
        w = np.random.default_rng(5).normal(size=(6, 10))
        t = [1, 4, 9, 0]
        r = at.next_token_head(h, w, t)
        probs = [ref.exact_softmax(row.tolist()) for row in h @ w]
        self.assertAlmostEqual(r["loss"], float(np.mean([-math.log(probs[i][t[i]]) for i in range(4)])), places=12)

        def loss(z):
            m = z.max(axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.exp(z - m).sum(axis=1))
            return float(np.mean(lse - z[np.arange(4), t]))
        np.testing.assert_allclose(r["grad_logits"], ref.central_difference(loss, h @ w), atol=1e-7)
        with self.assertRaises(EngineError):
            at.next_token_head(h, w, [1, 2, 3, 10])

    def test_kv_cache_equals_full_recompute(self):
        for seed in range(4):
            for heads in (1, 2):
                x = _seq(3 + seed, 8, seed)
                p = at.init_attention_params(8, seed + 100)
                r = at.kv_cache_decode(x, p, heads)
                self.assertLess(r["max_abs_difference"], 1e-12)
                np.testing.assert_allclose(r["incremental_output"],
                                           ref.recompute_prefix_outputs(x, p["w_q"], p["w_k"], p["w_v"], p["w_o"], heads), atol=1e-12)
                self.assertLess(r["total_flops_cached"], r["total_flops_recompute"])
                self.assertEqual(r["cache_floats"], 2 * x.shape[0] * 8)

    def test_complexity_truncation_moe(self):
        c1, c2 = at.attention_complexity(1024, 64), at.attention_complexity(2048, 64)
        self.assertEqual(c2["score_flops"], 4 * c1["score_flops"])
        self.assertEqual(c2["projection_flops"], 2 * c1["projection_flops"])
        self.assertEqual(c1["score_flops"], 2 * 1024 * 1024 * 64)
        toks = list(range(10))
        self.assertEqual(at.truncate_context(toks, 4)["kept"], [6, 7, 8, 9])
        self.assertEqual(at.truncate_context(toks, 4, strategy="keep_first")["kept"], [0, 1, 2, 3])
        self.assertEqual(at.truncate_context(toks, 4, strategy="sink", keep_first=1)["kept"], [0, 7, 8, 9])
        self.assertFalse(at.truncate_context(toks, 20)["truncated"])
        p = at.init_moe_params(6, 8, 4, seed=1)
        x = _seq(5, 6, 9)
        m = at.mixture_of_experts(x, p, top_k=2)
        self.assertEqual(int(m["load"].sum()), 10)
        for r in m["routes"]:
            self.assertAlmostEqual(sum(e["weight"] for e in r["experts"]), 1.0)
            probs = m["gate_probabilities"][r["token"]]
            chosen = {e["expert"] for e in r["experts"]}
            self.assertTrue(all(probs[c] >= max(probs[j] for j in range(4) if j not in chosen) for c in chosen))
            want = sum(e["weight"] * at.feedforward(x[r["token"]:r["token"] + 1], p["experts"][e["expert"]])["output"][0]
                       for e in r["experts"])
            np.testing.assert_allclose(m["output"][r["token"]], want, atol=1e-12)
        one = at.mixture_of_experts(x, p, top_k=1)
        self.assertTrue(all(len(r["experts"]) == 1 for r in one["routes"]))

    def test_attention_rejects_invalid(self):
        with self.assertRaises(EngineError):
            at.as_sequence(np.ones((13, 4)))
        with self.assertRaises(EngineError):
            at.as_sequence(np.ones((3, 17)))
        with self.assertRaises(EngineError):
            at.as_sequence([[np.nan]])
        with self.assertRaises(EngineError):
            at.init_attention_params(8, -1)
        with self.assertRaises(EngineError):
            at.truncate_context([1, 2, 3], 2, strategy="middle")


class TestGenerative(unittest.TestCase):
    def _data(self, seed, n=30, d=4):
        g = np.random.default_rng(seed)
        return g.normal(size=(n, 2)) @ g.normal(size=(2, d)) + 0.05 * g.normal(size=(n, d))

    def test_linear_autoencoder_and_training(self):
        for seed in range(3):
            X = self._data(seed)
            ae = gn.linear_autoencoder(X, 2)
            self.assertAlmostEqual(ae["squared_error"], ae["discarded_energy"], places=8)
            Xc = X - X.mean(0)
            ev = sorted(np.linalg.eigvalsh(Xc.T @ Xc), reverse=True)
            self.assertAlmostEqual(ae["squared_error"], sum(ev[2:]), places=8)
        X = self._data(4, n=20, d=3)
        g = np.random.default_rng(0)
        We, Wd, b = g.normal(size=(3, 2)), g.normal(size=(2, 3)), g.normal(size=3)
        r = gn.autoencoder_loss_and_grads(X, We, Wd, b)
        np.testing.assert_allclose(r["grad_enc"], ref.central_difference(lambda w: gn.autoencoder_loss_and_grads(X, w, Wd, b)["loss"], We), atol=1e-5)
        np.testing.assert_allclose(r["grad_dec"], ref.central_difference(lambda w: gn.autoencoder_loss_and_grads(X, We, w, b)["loss"], Wd), atol=1e-5)
        np.testing.assert_allclose(r["grad_bias"], ref.central_difference(lambda w: gn.autoencoder_loss_and_grads(X, We, Wd, w)["loss"], b), atol=1e-5)
        t = gn.train_tiny_autoencoder(X / 3, 2, epochs=1500, learning_rate=0.05, seed=1)
        pca = gn.linear_autoencoder(X / 3, 2)["squared_error"] / 20
        self.assertLess(t["final_loss"], t["loss_history"][0])
        self.assertLess(t["final_loss"], pca + 0.05)
        li = gn.latent_interpolation([0, 0], [1, 2], 4, decoder=np.eye(2), offset=[1, 1])
        np.testing.assert_allclose(li["decoded"][2], [1.5, 2.0])
        sl = gn.latent_interpolation([1, 0], [0, 1], 2, spherical=True)
        np.testing.assert_allclose(np.linalg.norm(sl["latents"], axis=1), 1.0)

    def test_vae_pieces(self):
        r = gn.reparameterize([1.0, -2.0], [0.0, math.log(4)], eps=[0.5, -1.0])
        np.testing.assert_allclose(r["z"], [1.5, -4.0])
        np.testing.assert_array_equal(gn.reparameterize([0.0], [0.0], seed=3)["z"], gn.reparameterize([0.0], [0.0], seed=3)["z"])
        with self.assertRaises(EngineError):
            gn.reparameterize([0.0], [0.0])
        for mq, vq, mp, vp in (([0.5, -1], [0.5, 2.0], [0, 0], [1, 1]), ([1.0], [0.3], [2.0], [1.5])):
            self.assertAlmostEqual(gn.gaussian_kl(mq, vq, mp, vp), ref.kl_monte_carlo(mq, vq, mp, vp, seed=1), delta=0.02)
        self.assertEqual(gn.gaussian_kl([0, 0], [1, 1]), 0.0)
        for x, a, s2 in ((1.3, 2.0, 0.5), (-0.4, 0.7, 1.2)):
            post = gn.linear_gaussian_elbo(x, 0.0, 1.0, a=a, noise_var=s2)
            exact = gn.linear_gaussian_elbo(x, post["posterior_mean"], post["posterior_variance"], a=a, noise_var=s2)
            self.assertAlmostEqual(exact["gap"], 0.0, places=12)
            for mq, vq in ((0.0, 1.0), (1.0, 0.2), (-0.5, 2.0)):
                e = gn.linear_gaussian_elbo(x, mq, vq, a=a, noise_var=s2, mc_samples=20000, seed=2)
                self.assertGreaterEqual(e["gap"], -1e-12)
                self.assertAlmostEqual(e["gap"], e["kl_to_posterior"], places=10)
                self.assertAlmostEqual(e["elbo_monte_carlo"], e["elbo"], delta=max(0.05, 0.02 * abs(e["elbo"])))

    def test_gan_theory_and_training(self):
        for data, gen in (((0, 1), (1, 1)), ((2, 0.5), (0, 1.5)), ((0, 1), (0, 1))):
            dv = gn.gan_divergences(data, gen)
            self.assertAlmostEqual(dv["js"], ref.js_divergence_quad(data, gen), places=6)
            self.assertAlmostEqual(dv["value_at_optimal_d"], dv["minus_log4_plus_2js"], places=6)
            self.assertLessEqual(dv["js"], math.log(2) + 1e-9)
        self.assertAlmostEqual(float(gn.optimal_discriminator(0.3, (0, 1), (0, 1))), 0.5)
        g = np.random.default_rng(1)
        real, z = 2 + 0.5 * g.normal(size=16), g.normal(size=16)
        gp, dp = np.array([0.8, 0.3]), np.array([0.1, -0.2, 0.05])
        r = gn.gan_losses_and_grads(real, z, gp, dp)
        np.testing.assert_allclose(r["grad_disc"], ref.central_difference(lambda w: gn.gan_losses_and_grads(real, z, gp, w)["disc_objective"], dp), atol=1e-6)
        np.testing.assert_allclose(r["grad_gen"], ref.central_difference(lambda w: gn.gan_losses_and_grads(real, z, w, dp)["gen_loss"], gp), atol=1e-6)
        tr = gn.gan_train_1d(steps=300, seed=2)
        self.assertLess(abs(tr["history"][-1]["b"] - 2.0), abs(tr["history"][0]["b"] - 2.0))
        self.assertEqual(tr["history"][-1]["b"], gn.gan_train_1d(steps=300, seed=2)["history"][-1]["b"])

    def test_schedules_forward_and_posterior(self):
        lin = gn.noise_schedule("linear", 1000)
        cos = gn.noise_schedule("cosine", 100)
        for s in (lin, cos):
            self.assertTrue(np.all(np.diff(s["alpha_bar"]) < 0))
            np.testing.assert_allclose(s["alpha_bar"], np.cumprod(1 - s["betas"]))
            self.assertLess(s["alpha_bar"][-1], 0.05)
        f = gn.forward_diffuse(np.full(8000, 2.0), 50, lin, seed=3)
        ab = lin["alpha_bar"][49]
        self.assertAlmostEqual(float(f["x_t"].mean()), math.sqrt(ab) * 2, delta=0.04)
        self.assertAlmostEqual(float(f["x_t"].var()), 1 - ab, delta=0.05)
        for t in (1, 2, 30, 1000):
            for xt, x0 in ((0.3, 1.0), (-1.2, 0.5)):
                pm = gn.posterior_mean_variance(xt, x0, t, lin)
                m, v = ref.posterior_by_completing_square(xt, x0, float(lin["betas"][t - 1]),
                                                          1.0 if t == 1 else float(lin["alpha_bar"][t - 2]))
                self.assertAlmostEqual(float(pm["mean"]), m, places=10)
                self.assertAlmostEqual(pm["variance"], v, places=12)

    def test_mixture_score_and_samplers(self):
        mix = gn.make_mixture([0.3, 0.7], [[-2.0], [2.0]], [0.4, 0.6], labels=[0, 1])
        for ab in (1.0, 0.6, 0.1):
            for x in (-1.5, 0.2, 2.4):
                sc = gn.mixture_score([x], mix, ab)
                fd = ref.central_difference(lambda v: ref.mixture_log_density_loops(v, [0.3, 0.7], [[-2.0], [2.0]], [0.4, 0.6], ab), [x])
                np.testing.assert_allclose(sc["score"][0], fd, atol=1e-6)
        mix2 = gn.make_mixture([1, 1, 2], [[0, 0], [3, 1], [-1, 2]], [0.5, 0.3, 0.7])
        sc = gn.mixture_score([[0.5, 0.5]], mix2, 0.4)
        fd = ref.central_difference(lambda v: ref.mixture_log_density_loops(v, [1, 1, 2], [[0, 0], [3, 1], [-1, 2]], [0.5, 0.3, 0.7], 0.4), [0.5, 0.5])
        np.testing.assert_allclose(sc["score"][0], fd, atol=1e-6)
        sched = gn.noise_schedule("linear", 200, beta_end=0.05)
        mom = gn.mixture_moments(mix)
        dd = gn.ddpm_sample(mix, sched, 1500, seed=4, record_every=50)
        self.assertAlmostEqual(float(dd["samples"].mean()), float(mom["mean"][0]), delta=0.15)
        self.assertAlmostEqual(float(dd["samples"].var()), float(mom["covariance"][0, 0]), delta=0.35)
        self.assertEqual(dd["path"][-1]["t"], 0)
        di = gn.ddim_sample(mix, sched, 1500, steps=50, seed=4)
        self.assertAlmostEqual(float(di["samples"].mean()), float(mom["mean"][0]), delta=0.15)
        self.assertAlmostEqual(float(np.mean(di["samples"] > 0)), 0.7, delta=0.05)
        np.testing.assert_array_equal(di["samples"], gn.ddim_sample(mix, sched, 1500, steps=50, seed=4)["samples"])

    def test_classifier_free_guidance(self):
        mix = gn.make_mixture([0.5, 0.5], [[-2.0], [2.0]], [0.5, 0.5], labels=[0, 1])
        x = np.array([[0.3], [-1.0]])
        eu = gn.mixture_score(x, mix, 0.5)["eps_hat"]
        ec = gn.mixture_score(x, gn.make_mixture([1.0], [[2.0]], [0.5]), 0.5)["eps_hat"]
        np.testing.assert_allclose(gn.classifier_free_guidance(eu, ec, 0.0), eu)
        np.testing.assert_allclose(gn.classifier_free_guidance(eu, ec, 1.0), ec)
        sched = gn.noise_schedule("cosine", 100)
        cond = gn.ddim_sample(mix, sched, 800, steps=40, seed=5, label=1, guidance=1.0)["samples"]
        self.assertGreater(float(np.mean(cond > 0)), 0.97)
        strong = gn.ddim_sample(mix, sched, 800, steps=40, seed=5, label=1, guidance=3.0)["samples"]
        self.assertGreaterEqual(float(np.mean(strong > 0)), float(np.mean(cond > 0)) - 1e-9)
        unc = gn.ddim_sample(mix, sched, 800, steps=40, seed=5, label=1, guidance=0.0)["samples"]
        np.testing.assert_allclose(unc, gn.ddim_sample(mix, sched, 800, steps=40, seed=5)["samples"])
        with self.assertRaises(EngineError):
            gn.ddim_sample(mix, sched, 10, seed=1, label=7)

    def test_latent_diffusion_and_autoregressive_link(self):
        X = self._data(6, n=12, d=5)
        r = gn.latent_diffusion(X, 2, gn.noise_schedule("cosine", 100), 50, steps=25, bandwidth=0.2, seed=1)
        self.assertEqual(r["decoded"].shape, (50, 5))
        # decoded samples live in the PCA plane (affine rank-2 subspace through the data mean)
        V = r["autoencoder"]["components"]
        resid = (r["decoded"] - r["autoencoder"]["mean"]) - (r["decoded"] - r["autoencoder"]["mean"]) @ V @ V.T
        self.assertLess(float(np.abs(resid).max()), 1e-9)
        m = tx.ngram_model([["a", "b"], ["a", "c"]], 2)
        ar = gn.autoregressive_factorization(m, ["a", "b"])
        self.assertAlmostEqual(ar["probability"], 1 * 0.5 * 1)

    def test_generative_rejects_invalid(self):
        with self.assertRaises(EngineError):
            gn.noise_schedule("quadratic", 10)
        with self.assertRaises(EngineError):
            gn.make_mixture([1, -1], [[0], [1]], [1, 1])
        with self.assertRaises(EngineError):
            gn.gaussian_kl([0], [0])
        with self.assertRaises(EngineError):
            gn.linear_autoencoder(np.ones((3, 2)), 3)
        with self.assertRaises(EngineError):
            gn.posterior_mean_variance(0.0, 0.0, 0, gn.noise_schedule("linear", 10))


if __name__ == "__main__":
    unittest.main()
