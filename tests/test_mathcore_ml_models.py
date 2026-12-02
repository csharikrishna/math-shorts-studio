"""Supervised and unsupervised ML engines versus independent oracles (exact, brute force, mpmath)."""
from __future__ import annotations

import math
import unittest

import numpy as np

from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.ml import cluster as C
from studio.mathcore.ml import datasets as ds
from studio.mathcore.ml import models as M
from studio.mathcore.reference import ml_ref as ref


def _small_regression(seed: int, n: int = 8, d: int = 2):
    g = np.random.default_rng(seed)
    X = np.round(g.uniform(-3, 3, size=(n, d)), 2)
    y = np.round(X @ g.uniform(-2, 2, d) + 0.5 + g.normal(0, 0.3, n), 2)
    return X, y


class TestDatasets(unittest.TestCase):
    def test_generators_are_seeded_bounded_and_labelled(self):
        makers = [lambda s: ds.linear(50, seed=s), lambda s: ds.linear_multi(40, [1, -2, 0.5], seed=s),
                  lambda s: ds.polynomial(30, [0, 1, -2, 1], seed=s), lambda s: ds.two_blobs(41, seed=s),
                  lambda s: ds.three_blobs(60, seed=s), lambda s: ds.two_moons(51, seed=s),
                  lambda s: ds.circles(40, seed=s), lambda s: ds.xor(42, seed=s),
                  lambda s: ds.anomaly_with_outliers(50, 5, seed=s)]
        for make in makers:
            a, b, c = make(1), make(1), make(2)
            np.testing.assert_array_equal(a.X, b.X)
            np.testing.assert_array_equal(a.y, b.y)
            self.assertFalse(np.array_equal(a.X, c.X))
            self.assertEqual(a.X.shape[0], a.y.size)
            self.assertTrue(np.all(np.isfinite(a.X)))
            jsonable({"X": a.X, "y": a.y})
        self.assertEqual(np.bincount(ds.three_blobs(61, seed=0).y).tolist(), [21, 20, 20])
        circ = ds.circles(40, factor=0.4, noise=0.0, seed=0)
        np.testing.assert_allclose(np.linalg.norm(circ.X, axis=1), np.where(circ.y == 0, 1.0, 0.4))
        an = ds.anomaly_with_outliers(60, 6, seed=3)
        self.assertTrue(np.all(np.linalg.norm(an.X[an.y == 1], axis=1) >= 6.0))
        sp = ds.train_test_split(an.X, an.y, test_fraction=0.25, seed=0)
        self.assertEqual(len(sp["test_index"]) + len(sp["train_index"]), 60)
        self.assertEqual(len(np.intersect1d(sp["test_index"], sp["train_index"])), 0)
        for bad in (lambda: ds.linear(401), lambda: ds.linear(10, noise=-1), lambda: ds.blobs(10, np.zeros((2, 13))),
                    lambda: ds.anomaly_with_outliers(20, 10), lambda: ds.xor(10, seed=1.5),
                    lambda: ds.linear(10, x_range=(2, 1))):
            with self.assertRaises(EngineError):
                bad()


class TestRegression(unittest.TestCase):
    def test_ols_matches_exact_inverse(self):
        for seed in range(6):
            X, y = _small_regression(seed, d=1 + seed % 3)
            r = M.linear_regression(X, y)
            exact = ref.exact_ols(X, y)
            np.testing.assert_allclose([r["bias"], *r["weights"]], exact, atol=1e-9)
            self.assertTrue(r["unique"])
            np.testing.assert_allclose(r["XtX"] @ np.r_[r["bias"], r["weights"]], r["Xty"], atol=1e-8)
        self.assertIs(M.multiple_regression, M.linear_regression)

    def test_gradient_paths_converge_to_closed_form(self):
        d = ds.linear(60, slope=1.5, intercept=-0.5, noise=0.3, seed=4)
        exact = ref.exact_ols(d.X, d.y)
        r = M.linear_regression_gd(d.X, d.y, lr=0.05, steps=800)
        np.testing.assert_allclose([r["bias"], *r["weights"]], exact, atol=1e-6)
        self.assertTrue(ref.is_non_increasing(r["trace"].loss))
        s = M.linear_regression_gd(d.X, d.y, lr=0.02, steps=60, batch_size=10, seed=1, method="momentum",
                                   schedule="cosine")
        np.testing.assert_allclose([s["bias"], *s["weights"]], exact, atol=0.05)

    def test_polynomial_regression_and_degree_sweep(self):
        x = np.linspace(-1, 1, 15)
        y = 1 - 2 * x + 0.5 * x ** 3
        np.testing.assert_allclose(M.polynomial_regression(x, y, 3)["coefficients"], [1, -2, 0, 0.5], atol=1e-10)
        train = ds.polynomial(20, [0.2, 1.0, -3.0, 0.0, 2.0], noise=0.15, seed=7)
        test = ds.polynomial(80, [0.2, 1.0, -3.0, 0.0, 2.0], noise=0.15, seed=8)
        sw = M.degree_sweep(train.X, train.y, test.X, test.y, list(range(1, 13)))
        self.assertTrue(ref.is_non_increasing(sw["train_mse"], tol=1e-9))     # nested models
        self.assertGreater(sw["test_mse"][0], sw["test_mse"][3])               # underfit
        self.assertGreater(sw["test_mse"][-1], min(sw["test_mse"]))            # overfit
        self.assertIn(sw["best_degree"], range(3, 9))
        np.testing.assert_allclose(M.polynomial_features([2.0], 3), [[2, 4, 8]])

    def test_ridge_matches_exact_and_shrinks(self):
        for seed in range(5):
            X, y = _small_regression(seed, n=10, d=3)
            for lam in (0.0, 0.5, 3.0):
                r = M.ridge(X, y, lam)
                np.testing.assert_allclose([r["bias"], *r["weights"]], ref.exact_ridge(X, y, lam), atol=1e-9)
            if seed == 0:
                np.testing.assert_allclose(M.ridge(X, y, 0.0)["weights"], M.linear_regression(X, y)["weights"], atol=1e-9)
        X, y = _small_regression(1, n=12, d=3)
        path = M.regularization_path(X, y, [0.01, 0.1, 1, 10, 100], kind="ridge")
        self.assertTrue(ref.is_non_increasing(np.linalg.norm(path["coefficients"], axis=1).tolist()))

    def test_lasso_satisfies_kkt_and_sparsifies(self):
        for seed in range(5):
            X, y = _small_regression(seed, n=15, d=4)
            for lam in (0.01, 0.3, 1.0):
                r = M.lasso(X, y, lam)
                self.assertTrue(r["converged"])
                self.assertLess(ref.lasso_kkt_violation(X, y, r["weights"], r["bias"], lam), 1e-7)
                self.assertTrue(ref.is_non_increasing(r["objective"], tol=1e-12))
            Xc, yc = X - X.mean(0), y - y.mean()
            lam_max = float(np.max(np.abs(Xc.T @ yc)) / len(y))
            self.assertTrue(np.all(M.lasso(X, y, lam_max * 1.001)["weights"] == 0))
        X, y = _small_regression(2, n=15, d=4)
        path = M.regularization_path(X, y, [2.0, 0.5, 0.1, 0.001], kind="lasso")
        nnz = [int(np.count_nonzero(c)) for c in path["coefficients"]]
        self.assertLessEqual(nnz[0], nnz[-1])
        np.testing.assert_allclose(path["coefficients"][-1], M.linear_regression(X, y)["weights"], atol=0.02)

    def test_logistic_regression_matches_newton(self):
        for seed, maker in ((0, ds.two_blobs), (1, ds.two_moons), (2, ds.xor)):
            d = maker(60, seed=seed)
            for l2 in (0.05, 0.5):
                r = M.logistic_regression(d.X, d.y, l2=l2, lr=0.5, steps=2000, tol=1e-10)
                newton = ref.newton_logistic(d.X, d.y, l2)
                np.testing.assert_allclose([r["bias"], *r["weights"]], newton, atol=1e-5)
        r = M.logistic_regression(d.X, d.y, l2=0.1, method="adam", lr=0.05, steps=1500)
        np.testing.assert_allclose(M.logistic_predict_proba(r["weights"], r["bias"], d.X), r["probabilities"])


class TestLosses(unittest.TestCase):
    def test_loss_gradients_match_central_differences(self):
        g = np.random.default_rng(0)
        for _ in range(5):
            y = g.normal(size=7)
            yhat = y + g.choice([-1, 1], 7) * g.uniform(0.2, 2.5, 7)      # away from MAE/Huber kinks
            for name in ("mse", "mae", "huber"):
                f, df = M.LOSSES[name]
                np.testing.assert_allclose(df(y, yhat), ref.central_gradient(lambda p: f(y, p), yhat), atol=1e-7)
            yb = g.integers(0, 2, 7).astype(float)
            p = g.uniform(0.05, 0.95, 7)
            np.testing.assert_allclose(M.binary_cross_entropy_grad(yb, p),
                                       ref.central_gradient(lambda q: M.binary_cross_entropy(yb, q), p), atol=1e-6)
            z = g.normal(0, 3, 7)
            np.testing.assert_allclose(M.bce_with_logits_grad(yb, z),
                                       ref.central_gradient(lambda s: M.bce_with_logits(yb, s), z), atol=1e-7)
            logits = g.normal(0, 2, (5, 3))
            lab = g.integers(0, 3, 5)
            np.testing.assert_allclose(M.categorical_cross_entropy_grad(lab, logits),
                                       ref.central_gradient(lambda L: M.categorical_cross_entropy(lab, L), logits),
                                       atol=1e-7)

    def test_losses_are_stable_and_match_high_precision(self):
        y, z = [1, 0, 1, 0], [800.0, -750.0, -30.0, 40.0]
        self.assertAlmostEqual(M.bce_with_logits(y, z), ref.mp_bce_logits(y, z), places=9)
        logits = [[1000.0, 0.0, -1000.0], [2.0, 1.0, 0.5], [-500.0, 500.0, 499.0]]
        self.assertAlmostEqual(M.categorical_cross_entropy([0, 2, 2], logits), ref.mp_cross_entropy([0, 2, 2], logits),
                               places=9)
        self.assertAlmostEqual(M.huber([0, 0], [0.5, 3.0], delta=1.0), (0.125 + 2.5) / 2)
        self.assertAlmostEqual(M.categorical_cross_entropy(np.eye(3)[[0, 1]], [[1, 2, 3], [1, 2, 3]]),
                               M.categorical_cross_entropy([0, 1], [[1, 2, 3], [1, 2, 3]]))
        for bad in (lambda: M.mse([1, 2], [1]), lambda: M.binary_cross_entropy([1], [1.5]),
                    lambda: M.categorical_cross_entropy([3], [[0.0, 1.0]]), lambda: M.huber([1], [2], delta=0),
                    lambda: M.mae([math.nan], [1])):
            with self.assertRaises(EngineError):
                bad()


class TestClassifiers(unittest.TestCase):
    def test_knn_matches_brute_force(self):
        for seed in range(4):
            d = ds.three_blobs(45, std=1.2, seed=seed)
            q = np.random.default_rng(seed).uniform(-4, 4, (25, 2))
            for k in (1, 3, 4, 7):
                r = M.knn_classify(d.X, d.y, q, k)
                for i, point in enumerate(q):
                    idx, winner = ref.brute_knn(d.X.tolist(), d.y.tolist(), point.tolist(), k)
                    self.assertEqual(r["neighbors"][i].tolist(), idx)
                    self.assertEqual(int(r["predictions"][i]), winner)
                    self.assertEqual(int(r["votes"][i].sum()), k)
        grid = M.decision_grid(lambda P: M.knn_classify(d.X, d.y, P, 3)["predictions"], (-4, 4), (-4, 4), 21)
        self.assertEqual(grid["values"].shape, (21, 21))
        np.testing.assert_allclose(M.pairwise_distances([[0, 0]], [[3, 4]], metric="manhattan"), [[7]])

    def test_best_split_matches_brute_force(self):
        for seed in range(6):
            d = ds.three_blobs(30, std=1.5, seed=seed) if seed % 2 else ds.two_moons(30, noise=0.3, seed=seed)
            X = np.round(d.X, 1)
            for crit in ("gini", "entropy"):
                eng = M.best_split(X, d.y, criterion=crit)
                brute = ref.brute_best_split(X, d.y, crit)
                self.assertAlmostEqual(eng["gain"], brute["gain"], places=12)
                self.assertEqual((eng["feature"], eng["threshold"]), (brute["feature"], brute["threshold"]))
        self.assertAlmostEqual(M.gini([5, 5]), 0.5)
        self.assertAlmostEqual(M.entropy([2, 2, 4]), 1.5)

    def test_tree_and_forest(self):
        b = ds.three_blobs(90, seed=2)
        t = M.decision_tree(b.X, b.y, max_depth=2)
        self.assertLessEqual(t.depth, 2)
        self.assertGreaterEqual(np.mean(t.predict(b.X) == b.y), 0.9)
        d = ds.xor(80, noise=0.2, seed=1)
        t = M.decision_tree(d.X, d.y, max_depth=3)
        self.assertGreaterEqual(np.mean(t.predict(d.X) == d.y), 0.9)
        self.assertTrue(t.splits and all(s["gain"] > 0 for s in t.splits))
        deep = M.decision_tree(d.X, d.y, max_depth=10, criterion="entropy")
        self.assertEqual(float(np.mean(deep.predict(d.X) == d.y)), 1.0)
        for node in t.nodes:
            if node.feature is not None:
                np.testing.assert_array_equal(node.class_counts,
                                              t.nodes[node.left].class_counts + t.nodes[node.right].class_counts)
        f1 = M.random_forest(d.X, d.y, n_trees=15, max_depth=3, seed=4)
        f2 = M.random_forest(d.X, d.y, n_trees=15, max_depth=3, seed=4)
        np.testing.assert_array_equal(f1.votes(d.X), f2.votes(d.X))
        np.testing.assert_array_equal(f1.votes(d.X).sum(axis=1), 15)
        self.assertGreaterEqual(float(np.mean(f1.predict(d.X) == d.y)), 0.9)
        self.assertIsNotNone(f1.oob_accuracy)
        self.assertFalse(np.array_equal(f1.bootstrap_indices[0], M.random_forest(d.X, d.y, n_trees=2, seed=5).bootstrap_indices[0]))

    def test_linear_svm_reaches_dual_optimum(self):
        for seed in range(3):
            d = ds.two_blobs(80, separation=2.5, std=0.8, seed=seed)
            for lam in (0.01, 0.1):
                r = M.linear_svm(d.X, d.y, lam=lam, epochs=100, seed=seed)
                w = ref.svm_dual_coordinate_descent(d.X, 2 * d.y - 1, lam)
                opt_val = M.svm_objective(w[:-1], w[-1], d.X, d.y, lam)
                got = M.svm_objective(r["weights"], r["bias"], d.X, d.y, lam)
                self.assertGreaterEqual(got, opt_val - 1e-9)
                self.assertLess(got, opt_val * 1.02 + 1e-4)
                self.assertGreater(r["accuracy"], 0.9)
                self.assertGreater(len(r["support_vectors"]), 0)
                self.assertAlmostEqual(r["margin_width"], 2 / np.linalg.norm(r["weights"]))
        a = M.linear_svm(d.X, d.y, seed=9)
        b = M.linear_svm(d.X, d.y, seed=9)
        np.testing.assert_array_equal(a["weights"], b["weights"])

    def test_kernels(self):
        g = np.random.default_rng(3)
        A, B = g.normal(size=(6, 2)), g.normal(size=(4, 2))
        K = M.kernel_matrix(A, B, kind="rbf", gamma=0.7)
        for i in range(6):
            for j in range(4):
                self.assertAlmostEqual(K[i, j], math.exp(-0.7 * math.dist(A[i], B[j]) ** 2), places=12)
                self.assertAlmostEqual(M.kernel_matrix(A, B, kind="polynomial", gamma=0.5, degree=2, coef0=1)[i, j],
                                       (0.5 * float(A[i] @ B[j]) + 1) ** 2, places=12)
        self.assertGreater(np.linalg.eigvalsh(M.kernel_matrix(A, kind="rbf")).min(), -1e-12)
        x = ds.xor(40, noise=0.15, seed=2)
        kr = M.kernel_ridge(x.X, 2 * x.y - 1, lam=0.1, gamma=1.0)
        Kx = M.kernel_matrix(x.X, kind="rbf", gamma=1.0)
        np.testing.assert_allclose((Kx + 0.1 * np.eye(40)) @ kr.alpha, 2 * x.y - 1, atol=1e-9)
        self.assertGreaterEqual(np.mean(kr.predict(x.X) == 2 * x.y - 1), 0.95)
        kp = M.kernel_perceptron(x.X, x.y, epochs=50, gamma=1.0)
        self.assertEqual(kp.history[-1], 0)
        np.testing.assert_array_equal(kp.predict(x.X), 2 * x.y - 1)
        lin = M.logistic_regression(x.X, x.y, l2=0.01, steps=500)
        self.assertLess(lin["accuracy"], 0.8)               # XOR is not linearly separable

    def test_gaussian_naive_bayes_matches_formula(self):
        for seed in range(3):
            d = ds.three_blobs(45, std=1.0, seed=seed)
            nb = M.gaussian_naive_bayes(d.X, d.y)
            eps = 1e-9 * float(np.max(np.var(d.X, axis=0)))
            q = np.random.default_rng(seed).uniform(-3, 3, (6, 2))
            P = nb.predict_proba(q)
            for i, point in enumerate(q):
                post = ref.gnb_log_posterior(d.X, d.y, point.tolist(), eps)
                np.testing.assert_allclose(P[i], [post[c] for c in sorted(post)], atol=1e-10)
            self.assertGreater(np.mean(nb.predict(d.X) == d.y), 0.9)

    def test_adaboost_rounds_use_optimal_stumps(self):
        d = ds.two_moons(50, noise=0.2, seed=6)
        model = M.adaboost(d.X, d.y, rounds=8)
        ys = 2 * d.y - 1
        for s, w, e, a in zip(model.stumps, model.sample_weights, model.errors, model.alphas):
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertAlmostEqual(e, ref.brute_weighted_stump_error(d.X, ys, w), places=12)
            self.assertAlmostEqual(float(np.sum(w[M.stump_predict(s, d.X) != ys])), e, places=12)
            self.assertAlmostEqual(a, 0.5 * math.log((1 - e) / e))
        # after reweighting, the previous stump has weighted error exactly 1/2
        nxt = model.sample_weights[1]
        self.assertAlmostEqual(float(np.sum(nxt[M.stump_predict(model.stumps[0], d.X) != ys])), 0.5, places=12)
        self.assertGreaterEqual(model.train_accuracy[-1], model.train_accuracy[0])

    def test_cross_validation_and_bias_variance(self):
        folds = M.kfold_indices(23, 5, seed=3)
        tests = np.concatenate([te for _, te in folds])
        np.testing.assert_array_equal(np.sort(tests), np.arange(23))
        self.assertEqual(sorted(len(te) for _, te in folds), [4, 4, 5, 5, 5])
        for tr, te in folds:
            self.assertEqual(len(np.intersect1d(tr, te)), 0)
        self.assertEqual([te.tolist() for _, te in folds], [te.tolist() for _, te in M.kfold_indices(23, 5, seed=3)])
        d = ds.two_blobs(60, seed=1)
        cv = M.cross_validate(lambda a, b, c: M.knn_classify(a, b, c, 3)["predictions"], d.X, d.y, k=5, seed=0)
        self.assertEqual(len(cv["folds"]), 5)
        self.assertGreater(cv["mean"], 0.9)
        f = lambda x: np.sin(np.pi * x)  # noqa: E731
        lo = M.bias_variance_decomposition(f, 1, rounds=80, seed=0)
        hi = M.bias_variance_decomposition(f, 9, rounds=80, seed=0)
        for r in (lo, hi):
            self.assertAlmostEqual(r["mse_vs_truth"], r["bias_sq"] + r["variance"], places=10)
            self.assertAlmostEqual(r["expected_test_mse"], r["bias_sq"] + r["variance"] + r["noise_var"],
                                   delta=0.15 * r["expected_test_mse"])
        self.assertGreater(lo["bias_sq"], hi["bias_sq"])
        self.assertLess(lo["variance"], hi["variance"])

    def test_metrics_and_roc(self):
        g = np.random.default_rng(0)
        for _ in range(5):
            yt, yp = g.integers(0, 3, 40), g.integers(0, 3, 40)
            m = M.classification_metrics(yt, yp)
            self.assertEqual(m["confusion"].tolist(), ref.counted_confusion(yt.tolist(), yp.tolist(), [0, 1, 2]))
            self.assertAlmostEqual(m["accuracy"], float(np.mean(yt == yp)))
            for c in range(3):
                tp = np.sum((yt == c) & (yp == c))
                self.assertAlmostEqual(m["precision"][c], tp / max(np.sum(yp == c), 1))
                self.assertAlmostEqual(m["recall"][c], tp / max(np.sum(yt == c), 1))
            y = g.integers(0, 2, 50)
            y[:2] = [0, 1]
            s = np.round(g.normal(size=50) + y, 1)            # rounding creates ties
            r = M.roc_auc(y, s)
            self.assertAlmostEqual(r["auc"], ref.mann_whitney_auc(y.tolist(), s.tolist()), places=12)
            self.assertEqual((r["fpr"][0], r["tpr"][0], r["fpr"][-1], r["tpr"][-1]), (0.0, 0.0, 1.0, 1.0))
        self.assertEqual(M.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])["auc"], 1.0)
        with self.assertRaises(EngineError):
            M.roc_curve([1, 1], [0.2, 0.3])

    def test_invalid_inputs_rejected(self):
        X = np.zeros((5, 2))
        bad = [lambda: M.linear_regression(np.zeros((401, 1)), np.zeros(401)),
               lambda: M.linear_regression(np.zeros((5, 13)), np.zeros(5)),
               lambda: M.linear_regression(X, np.zeros(4)),
               lambda: M.linear_regression([[1.0, math.inf]], [1.0]),
               lambda: M.ridge(X, np.zeros(5), -1.0),
               lambda: M.ridge(X, np.zeros(5), 0.0),
               lambda: M.lasso(X, np.zeros(5), math.nan),
               lambda: M.logistic_regression(X, [0, 1, 2, 0, 1]),
               lambda: M.knn_classify(X, [0, 1, 0, 1, 0], X, k=6),
               lambda: M.knn_classify(X, [0.5, 1, 0, 1, 0], X, k=1),
               lambda: M.decision_tree(X, [0, 1, 0, 1, 0], max_depth=0),
               lambda: M.decision_tree(X, [0, 1, 0, 1, 0], max_features=1),
               lambda: M.best_split(X, [0, 1, 0, 1, 0], criterion="mse"),
               lambda: M.random_forest(X, [0, 1, 0, 1, 0], n_trees=51),
               lambda: M.linear_svm(X, [1, 1, 1, 1, 1]),
               lambda: M.linear_svm(X, [0, 1, 0, 1, 0], lam=0),
               lambda: M.kernel_matrix(X, kind="sigmoid"),
               lambda: M.kernel_matrix(X, np.zeros((2, 3))),
               lambda: M.adaboost(X, [0, 1, 0, 1, 0], rounds=0),
               lambda: M.kfold_indices(5, 6),
               lambda: M.polynomial_features([1.0, 2.0], 13),
               lambda: M.decision_grid(lambda P: np.zeros(3), (0, 1), (0, 1), 5),
               lambda: M.decision_grid(lambda P: np.zeros(len(P)), (0, 1), (0, 1), 500),
               lambda: M.cross_validate(lambda a, b, c: c[:, 0], X, np.zeros(5), metric="auc")]
        for call in bad:
            with self.assertRaises(EngineError):
                call()


class TestClustering(unittest.TestCase):
    def test_kmeans_objective_monotone_and_seeded(self):
        for seed in range(4):
            d = ds.three_blobs(90, std=0.9, seed=seed)
            r = C.kmeans(d.X, 3, seed=seed)
            inertia = [h["inertia"] for h in r["history"]]
            self.assertTrue(ref.is_non_increasing(inertia))
            for h in r["history"]:
                self.assertAlmostEqual(h["inertia"], ref.kmeans_objective(d.X, h["centroids"], h["assignments"]),
                                       places=8)
            self.assertTrue(r["converged"])
            np.testing.assert_array_equal(r["labels"], C.kmeans(d.X, 3, seed=seed)["labels"])
            for j in range(3):
                np.testing.assert_allclose(r["centroids"][j], d.X[r["labels"] == j].mean(axis=0), atol=1e-12)
        pp = C.kmeans_plus_plus(d.X, 3, seed=1)
        self.assertEqual(len(set(pp["indices"])), 3)
        self.assertEqual(pp["indices"], C.kmeans_plus_plus(d.X, 3, seed=1)["indices"])

    def test_agglomerative_heights_match_naive_merging(self):
        for seed in range(3):
            X = np.random.default_rng(seed).normal(size=(14, 2))
            for link in C.LINKAGES:
                r = C.agglomerative(X, linkage=link, n_clusters=3)
                np.testing.assert_allclose(r["heights"], ref.merge_pairs_brute(X, link, 13), atol=1e-12)
                self.assertEqual(int(r["merges"][-1][3]), 14)
                self.assertEqual(len(set(r["labels"].tolist())), 3)
                if link != "centroid":
                    self.assertTrue(ref.is_non_decreasing(r["heights"].tolist()))

    def test_dbscan_core_points_and_noise(self):
        d = ds.two_moons(80, noise=0.05, seed=0)
        X = np.vstack([d.X, [[3.0, 3.0]]])
        r = C.dbscan(X, eps=0.3, min_samples=4)
        self.assertEqual(r["core"].tolist(), ref.brute_dbscan_core(X.tolist(), 0.3, 4))
        self.assertEqual(r["labels"][-1], -1)
        self.assertEqual(r["kind"][-1], "noise")
        self.assertEqual(r["n_clusters"], 2)
        for i, k in enumerate(r["kind"]):
            if k == "border":
                self.assertGreaterEqual(r["labels"][i], 0)
                self.assertFalse(r["core"][i])

    def test_gmm_em_monotone_and_likelihood_exact(self):
        for seed in range(3):
            d = ds.three_blobs(90, std=0.7, seed=seed)
            r = C.gmm_em(d.X, 3, seed=seed)
            ll = [h["log_likelihood"] for h in r["history"]]
            self.assertTrue(ref.is_non_decreasing(ll, tol=1e-9))
            h = r["history"][-1]
            self.assertAlmostEqual(h["log_likelihood"],
                                   ref.mp_gmm_log_likelihood(d.X, h["weights"], h["means"], h["covariances"]), places=7)
            np.testing.assert_allclose(r["responsibilities"].sum(axis=1), 1.0)
            self.assertAlmostEqual(float(np.sum(r["weights"])), 1.0)
        with self.assertRaises(EngineError):
            C.gmm_em(d.X, 7)

    def test_pca_matches_characteristic_polynomial(self):
        for seed in range(5):
            X = np.round(np.random.default_rng(seed).normal(size=(12, 2)) @ [[2.0, 0.5], [0.0, 0.7]], 2)
            r = C.pca(X)
            exact = ref.exact_pca_2d(X.tolist())
            np.testing.assert_allclose(r["explained_variance"], exact["eigenvalues"], atol=1e-10)
            self.assertAlmostEqual(abs(float(r["components"][0] @ exact["top_direction"])), 1.0, places=9)
            np.testing.assert_allclose(r["reconstruction"], X, atol=1e-10)
            one = C.pca(X, 1)
            self.assertAlmostEqual(one["reconstruction_mse"] * 12 / 11, exact["eigenvalues"][1], places=9)
        X5 = np.random.default_rng(9).normal(size=(30, 5))
        r = C.pca(X5, 3)
        np.testing.assert_allclose(r["components"] @ r["components"].T, np.eye(3), atol=1e-12)
        self.assertTrue(ref.is_non_increasing(r["explained_variance"].tolist()))

    def test_anomaly_scores_flag_outliers(self):
        d = ds.anomaly_with_outliers(100, 5, seed=2)
        z = C.zscore_anomalies(d.X, threshold=3.0)
        mh = C.mahalanobis_anomalies(d.X, threshold=3.5)
        out = set(d.meta["outlier_indices"].tolist())
        self.assertTrue(out <= set(mh["anomalies"].tolist()))
        self.assertGreaterEqual(len(out & set(z["anomalies"].tolist())), 4)
        mu = d.X.mean(0)
        S = np.cov(d.X.T)
        x = d.X[7] - mu
        self.assertAlmostEqual(mh["score"][7], math.sqrt(float(x @ np.linalg.inv(S) @ x)), places=9)
        with self.assertRaises(EngineError):
            C.zscore_anomalies(np.ones((5, 2)))

    def test_tsne_gradient_perplexity_and_determinism(self):
        d = ds.three_blobs(30, seed=4)
        aff = C.tsne_affinities(d.X, perplexity=5.0)
        Pc = aff["conditional"]
        for i in range(0, 30, 7):
            p = Pc[i][Pc[i] > 0]
            self.assertAlmostEqual(math.exp(-np.sum(p * np.log(p))), 5.0, places=4)
        self.assertAlmostEqual(float(aff["P"].sum()), 1.0, places=9)
        Y = np.random.default_rng(0).normal(size=(30, 2))
        _, grad = C.tsne_kl_and_gradient(aff["P"], Y)
        num = ref.central_gradient(lambda y: C.tsne_kl_and_gradient(aff["P"], y)[0], Y, h=1e-6)
        np.testing.assert_allclose(grad, num, atol=1e-6)
        a = C.tsne(d.X, perplexity=5.0, n_iter=300, record_every=50, seed=1)
        b = C.tsne(d.X, perplexity=5.0, n_iter=300, record_every=50, seed=1)
        np.testing.assert_array_equal(a["embedding"], b["embedding"])
        self.assertLess(a["kl"][-1], a["kl"][0])
        self.assertEqual(len(a["frames"]), 6)
        km = C.kmeans(a["embedding"], 3, seed=0)
        self.assertGreaterEqual(M.classification_metrics(d.y, km["labels"])["accuracy"] + 0.0, 0.0)
        self.assertIn("umap", C.NOT_IMPLEMENTED)
        self.assertFalse(hasattr(C, "umap"))
        with self.assertRaises(EngineError):
            C.tsne(np.zeros((121, 2)))
        with self.assertRaises(EngineError):
            C.tsne_affinities(d.X, perplexity=20.0)


class TestDisplayGeometry(unittest.TestCase):
    """Plot geometry helpers used by lessons: checked against direct point evaluation."""

    def test_linear_boundary_geometry_clips_to_box(self):
        g = np.random.default_rng(0)
        for _ in range(20):
            w, b = g.normal(size=2), float(g.normal())
            r = M.linear_boundary_geometry(w, b, (-2.0, 3.0), (-1.0, 2.0))
            for p in r["positive_polygon"]:
                self.assertGreaterEqual(float(w @ np.array(p) + b), -1e-9)
                self.assertTrue(-2 - 1e-9 <= p[0] <= 3 + 1e-9 and -1 - 1e-9 <= p[1] <= 2 + 1e-9)
            if r["segment"] is not None:
                for p in r["segment"]:
                    self.assertAlmostEqual(float(w @ np.array(p) + b), 0.0, places=9)
        full = M.linear_boundary_geometry([1.0, 0.0], 10.0, (0.0, 1.0), (0.0, 1.0))
        self.assertIsNone(full["segment"])
        self.assertEqual(len(full["positive_polygon"]), 4)
        self.assertEqual(M.linear_boundary_geometry([1.0, 0.0], -10.0, (0.0, 1.0), (0.0, 1.0))["positive_polygon"], [])
        with self.assertRaises(EngineError):
            M.linear_boundary_geometry([0.0, 0.0], 1.0, (0.0, 1.0), (0.0, 1.0))

    def test_tree_leaf_boxes_tile_and_predict(self):
        d = ds.xor(60, noise=0.3, seed=3)
        t = M.decision_tree(d.X, d.y, max_depth=3)
        boxes = t.leaf_boxes((-3.0, 3.0), (-3.0, 3.0))
        area = sum((b["box"][1] - b["box"][0]) * (b["box"][3] - b["box"][2]) for b in boxes)
        self.assertAlmostEqual(area, 36.0, places=9)
        self.assertEqual(len(boxes), sum(1 for n in t.nodes if n.feature is None))
        for b in boxes:
            x0, x1, y0, y1 = b["box"]
            if x1 > x0 and y1 > y0:
                centre = np.array([[0.5 * (x0 + x1), 0.5 * (y0 + y1)]])
                self.assertEqual(int(t.predict(centre)[0]), b["prediction"])

    def test_covariance_ellipse_is_a_level_set(self):
        S = np.array([[2.0, 0.6], [0.6, 0.5]])
        pts = C.covariance_ellipse([1.0, -1.0], S, radius=2.0, n_points=30)
        self.assertEqual(pts.shape, (31, 2))
        diff = pts - np.array([1.0, -1.0])
        q = np.sum(diff * np.linalg.solve(S, diff.T).T, axis=1)
        np.testing.assert_allclose(q, 4.0, atol=1e-9)
        with self.assertRaises(EngineError):
            C.covariance_ellipse([0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]])

    def test_dendrogram_layout_matches_merges(self):
        X = np.random.default_rng(1).normal(size=(9, 2))
        r = C.agglomerative(X, linkage="average")
        lay = C.dendrogram_layout(r["merges"])
        self.assertEqual(sorted(lay["order"]), list(range(9)))
        self.assertEqual(len(lay["segments"]), 8)
        for t, segs in enumerate(lay["segments"]):
            self.assertAlmostEqual(segs[2][0][1], float(r["heights"][t]))
            self.assertAlmostEqual(segs[0][1][1], float(r["heights"][t]))
        # every cluster occupies a contiguous block of leaf positions
        members = {i: [i] for i in range(9)}
        for t, (a, b, _, _) in enumerate(r["merges"]):
            members[9 + t] = members[int(a)] + members[int(b)]
            xs = sorted(lay["leaf_x"][i] for i in members[9 + t])
            self.assertEqual(xs[-1] - xs[0], len(xs) - 1)


if __name__ == "__main__":
    unittest.main()
