"""Vision, text and retrieval ML engines versus independent loop / brute-force / exact oracles."""
from __future__ import annotations

from fractions import Fraction
import math
import unittest

import numpy as np

from studio.mathcore._util import EngineError, jsonable
from studio.mathcore.ml import retrieval as rt
from studio.mathcore.ml import text as tx
from studio.mathcore.ml import vision as vi
from studio.mathcore.reference import ml_seq_ref as ref


def _images(count: int, seed: int, size=(6, 7), channels=2):
    g = np.random.default_rng(seed)
    return [np.round(g.uniform(-2, 2, size=(*size, channels)), 2) for _ in range(count)]


class TestVision(unittest.TestCase):
    def test_conv2d_matches_loops_and_output_size(self):
        g = np.random.default_rng(1)
        for img in _images(6, 3):
            for pad, stride in ((0, 1), (1, 1), (1, 2), (2, 3)):
                k = np.round(g.uniform(-1, 1, size=(3, 2, 2)), 2)
                r = vi.conv2d(img, k, padding=pad, stride=stride, bias=0.5)
                np.testing.assert_allclose(r["output"], ref.loop_conv2d(img, k, pad, stride, 0.5), atol=1e-12)
                self.assertEqual(r["output_shape"], (ref.count_windows(6, 3, pad, stride), ref.count_windows(7, 2, pad, stride)))
                self.assertEqual(len(r["windows"]), r["output"].size)
                w0 = r["windows"][0]
                self.assertAlmostEqual(float(w0["products"].sum()) + 0.5, w0["sum"], places=12)
        for n, k, p, s, d in [(7, 3, 0, 1, 1), (16, 5, 2, 2, 1), (9, 3, 1, 3, 2), (5, 5, 0, 1, 1)]:
            self.assertEqual(vi.conv_output_size(n, k, padding=p, stride=s, dilation=d), ref.count_windows(n, k, p, s, d))

    def test_true_convolution_flips_kernel(self):
        img = vi.synthetic_image("glyph", 9, glyph="7")
        k = np.arange(9, dtype=float).reshape(3, 3)
        np.testing.assert_allclose(vi.conv2d(img, k, flip=True)["output"], ref.loop_conv2d(img, k[::-1, ::-1]), atol=1e-12)

    def test_standard_kernels_behave(self):
        edge = vi.synthetic_image("edges", 8)
        sx = vi.conv2d(edge, vi.STANDARD_KERNELS["sobel_x"])["output"]
        self.assertTrue(np.all(sx[:, 2] == 4) and np.all(sx[:, 0] == 0))   # responds only at the step
        self.assertTrue(np.allclose(vi.conv2d(edge, vi.STANDARD_KERNELS["sobel_y"])["output"], 0))
        const = np.full((5, 5), 3.0)
        self.assertTrue(np.allclose(vi.conv2d(const, vi.STANDARD_KERNELS["box_blur"])["output"], 3.0))
        self.assertTrue(np.allclose(vi.conv2d(const, vi.STANDARD_KERNELS["sharpen"])["output"], 3.0))
        for name, k in vi.STANDARD_KERNELS.items():
            if name in ("box_blur", "gaussian_blur", "sharpen", "identity"):
                self.assertAlmostEqual(float(k.sum()), 1.0, places=12)

    def test_pooling_and_argmax(self):
        for img in _images(5, 7, size=(6, 6), channels=1):
            r = vi.pool2d(img[:, :, 0], 2)
            np.testing.assert_allclose(r["output"], ref.loop_max_pool(img[:, :, 0], 2))
            for a in r["argmax"]:
                self.assertEqual(img[a["input"][0], a["input"][1], 0], r["output"][a["out"]])
            avg = vi.pool2d(img, 3, mode="average")["output"]
            self.assertAlmostEqual(float(avg[0, 0, 0]), float(img[:3, :3, 0].mean()), places=12)

    def test_receptive_field_matches_propagation(self):
        stacks = [[{"kernel": 3}] * 3, [{"kernel": 3, "stride": 2}, {"kernel": 3, "stride": 2}, {"kernel": 3}],
                  [{"kernel": 5, "stride": 1, "dilation": 2}, {"kernel": 2, "stride": 2}, {"kernel": 3, "dilation": 3}]]
        for st in stacks:
            self.assertEqual(vi.receptive_field(st)[-1]["receptive_field"], ref.brute_receptive_field(st))

    def test_iou_matches_pixel_masks(self):
        g = np.random.default_rng(5)
        for _ in range(40):
            a = sorted(g.integers(0, 20, 2)), sorted(g.integers(0, 20, 2))
            b = sorted(g.integers(0, 20, 2)), sorted(g.integers(0, 20, 2))
            if a[0][0] == a[0][1] or a[1][0] == a[1][1] or b[0][0] == b[0][1] or b[1][0] == b[1][1]:
                continue
            ba = [a[0][0] / 2, a[1][0] / 2, a[0][1] / 2, a[1][1] / 2]
            bb = [b[0][0] / 2, b[1][0] / 2, b[0][1] / 2, b[1][1] / 2]
            self.assertAlmostEqual(vi.iou(ba, bb)["iou"], ref.mask_iou(ba, bb), places=12)
            self.assertAlmostEqual(vi.iou(ba, bb)["iou"], ref.box_iou(ba, bb), places=12)
        with self.assertRaises(EngineError):
            vi.iou([0, 0, 0, 1], [0, 0, 1, 1])

    def test_nms_keeps_no_overlapping_pair(self):
        for seed in range(6):
            g = np.random.default_rng(seed)
            xy = g.uniform(0, 10, size=(12, 2))
            boxes = np.c_[xy, xy + g.uniform(1, 4, size=(12, 2))]
            scores = g.uniform(0, 1, 12)
            for thr in (0.3, 0.5):
                r = vi.non_max_suppression(boxes, scores, thr)
                keep = r["keep"]
                self.assertEqual(sorted(keep + [s["box"] for s in r["suppressed"]]), list(range(12)))
                for i in keep:
                    for j in keep:
                        if i < j:
                            self.assertLessEqual(ref.mask_iou(np.round(boxes[i] * 4) / 4, np.round(boxes[j] * 4) / 4, 4),
                                                 thr + 0.15)
                            self.assertLessEqual(vi.iou(boxes[i], boxes[j])["iou"], thr)
                for s in r["suppressed"]:
                    self.assertGreaterEqual(scores[s["by"]], scores[s["box"]])
                    self.assertGreater(s["iou"], thr)
                self.assertEqual(keep[0], int(np.argmax(scores)))

    def test_segmentation_metrics(self):
        g = np.random.default_rng(2)
        for _ in range(5):
            scores = g.uniform(size=(8, 8, 3))
            gt = g.integers(0, 3, size=(8, 8))
            r = vi.segmentation_toy(scores, gt)
            for c in range(3):
                self.assertEqual(r["iou_per_class"][c], ref.brute_segmentation_iou(np.argmax(scores, 2), gt, c))
            self.assertAlmostEqual(r["pixel_accuracy"], float(np.mean(np.argmax(scores, 2) == gt)))
        perfect = vi.segmentation_toy(np.eye(4), np.eye(4, dtype=int))
        self.assertEqual(perfect["pixel_accuracy"], 1.0)
        self.assertEqual(perfect["mean_iou"], 1.0)

    def test_tiny_cnn_and_vit(self):
        img = vi.synthetic_image("glyph", 8, channels=3, glyph="1", noise=0.05, seed=4)
        a, b = vi.tiny_cnn_forward(img, seed=1), vi.tiny_cnn_forward(img, seed=1)
        np.testing.assert_array_equal(a["logits"], b["logits"])
        self.assertEqual(a["conv1"].shape, (8, 8, 3))
        self.assertEqual(a["pool1"].shape, (4, 4, 3))
        self.assertAlmostEqual(float(a["probabilities"].sum()), 1.0, places=12)
        np.testing.assert_allclose(a["conv1"][:, :, 0], ref.loop_conv2d(img.mean(axis=2), vi.STANDARD_KERNELS["sobel_x"], 1))
        v = vi.vit_patch_embedding(img, 4, 8, seed=2)
        self.assertEqual(v["num_patches"], 4)
        self.assertEqual(v["tokens"].shape, (5, 8))
        np.testing.assert_allclose(v["flattened"][1], img[0:4, 4:8, :].reshape(-1))
        np.testing.assert_allclose(v["projected"], v["flattened"] @ v["projection"])
        self.assertAlmostEqual(v["positional"][3, 5], ref.sinusoid(3, 5, 8), places=12)
        with self.assertRaises(EngineError):
            vi.vit_patch_embedding(img, 3, 8)
        jsonable(a)

    def test_vision_rejects_invalid(self):
        with self.assertRaises(EngineError):
            vi.as_image(np.zeros((17, 4)))
        with self.assertRaises(EngineError):
            vi.conv2d(np.zeros((4, 4)), np.ones((5, 5)))
        with self.assertRaises(EngineError):
            vi.synthetic_image("noise")
        with self.assertRaises(EngineError):
            vi.non_max_suppression([[0, 0, 1, 1]], [0.5, 0.4])
        a = vi.synthetic_image("checker", 6, noise=0.1, seed=9)
        np.testing.assert_array_equal(a, vi.synthetic_image("checker", 6, noise=0.1, seed=9))


class TestText(unittest.TestCase):
    CORPUS = ["low lower lowest", "new newer newest", "low new wide wider widest", "the lowest newest wider"]

    def test_normalization_and_tokenization(self):
        r = tx.normalize_text("  Ｈello,  WORLD!  It's   fine. ")
        self.assertEqual(r["normalized"], "hello world it's fine")
        self.assertEqual([s["step"] for s in r["steps"]][-1], "collapse_whitespace")
        self.assertEqual(tx.word_tokenize("Don't stop, ok?"), ["Don't", "stop", ",", "ok", "?"])
        self.assertEqual(tx.char_tokenize("a b", include_spaces=False), ["a", "b"])

    def test_bpe_merges_are_most_frequent_pairs(self):
        r = tx.bpe_train(self.CORPUS, 12)
        freq = r["word_frequencies"]
        segs = {w: list(w) + [tx.END_OF_WORD] for w in freq}
        for m in r["merges"]:
            counts = {}
            for w, s in segs.items():
                for a, b in zip(s, s[1:]):
                    counts[(a, b)] = counts.get((a, b), 0) + freq[w]
            self.assertEqual(m["count"], max(counts.values()))
            self.assertEqual(m["count"], counts[m["pair"]])
            segs = {w: tx.bpe_encode(w, [mm for mm in r["merges"] if mm["step"] <= m["step"]]) for w in freq}
        for w, seg in r["segmentation"].items():
            self.assertEqual("".join(seg), w + tx.END_OF_WORD)
            self.assertEqual(tx.bpe_encode(w, r["merges"]), seg)
        self.assertEqual(r, tx.bpe_train(self.CORPUS, 12))

    def test_vocabulary_bow_tfidf(self):
        docs = [tx.word_tokenize(tx.normalize_text(d)["normalized"]) for d in self.CORPUS]
        v = tx.build_vocabulary(docs, min_freq=2)
        self.assertEqual(v["itos"][:2], ["<pad>", "<unk>"])
        self.assertTrue(all(v["counts"][t] >= 2 for t in v["itos"][2:]))
        self.assertEqual(tx.encode_tokens(["low", "zzz"], v), [v["stoi"]["low"], 1])
        bow = tx.bag_of_words(docs)
        self.assertEqual(bow["counts"].sum(), sum(len(d) for d in docs))
        t = tx.tfidf(docs)
        vocab, rows = ref.loop_tfidf(docs)
        self.assertEqual(t["vocab"], vocab)
        np.testing.assert_allclose(t["tfidf"], rows, atol=1e-12)
        self.assertAlmostEqual(tx.cosine_similarity([1, 0], [1, 1]), 1 / math.sqrt(2))
        with self.assertRaises(EngineError):
            tx.cosine_similarity([0, 0], [1, 1])

    def test_sgns_gradients_and_training(self):
        g = np.random.default_rng(3)
        for _ in range(4):
            vc, uo, un = g.normal(size=4), g.normal(size=4), g.normal(size=(3, 4))
            r = tx.sgns_pair_loss(vc, uo, un)
            np.testing.assert_allclose(r["grad_center"], ref.central_difference(lambda v: tx.sgns_pair_loss(v, uo, un)["loss"], vc), atol=1e-6)
            np.testing.assert_allclose(r["grad_context"], ref.central_difference(lambda u: tx.sgns_pair_loss(vc, u, un)["loss"], uo), atol=1e-6)
            np.testing.assert_allclose(r["grad_negatives"], ref.central_difference(lambda n: tx.sgns_pair_loss(vc, uo, n)["loss"], un), atol=1e-6)
        corpus = ["the cat sat on the mat", "the dog sat on the rug", "a cat and a dog played"]
        w = tx.word2vec_skipgram(corpus, dim=6, epochs=40, seed=1)
        self.assertLess(np.mean(w["loss_history"][-5:]), w["loss_history"][0])
        np.testing.assert_array_equal(w["center_embeddings"], tx.word2vec_skipgram(corpus, dim=6, epochs=40, seed=1)["center_embeddings"])
        self.assertEqual(len(tx.nearest_words(w["center_embeddings"], w["vocab"], "cat", 3)), 3)
        rec = tx.word2vec_skipgram(corpus, dim=6, epochs=40, seed=1, record_every=15)
        np.testing.assert_array_equal(rec["center_embeddings"], w["center_embeddings"])
        self.assertEqual([s["epoch"] for s in rec["snapshots"]], [0, 15, 30, 40])
        np.testing.assert_array_equal(rec["snapshots"][-1]["center_embeddings"], w["center_embeddings"])
        self.assertNotIn("snapshots", w)

    def test_static_vs_contextual(self):
        r = tx.static_vs_contextual(["the river bank flooded", "the bank approved my loan"], "bank", seed=2)
        self.assertEqual(len(r["contextual"]), 2)
        self.assertFalse(np.allclose(r["contextual"][0]["vector"], r["contextual"][1]["vector"]))
        self.assertLess(r["contextual_cosine"][0, 1], 1 - 1e-6)
        for c in r["contextual"]:
            self.assertAlmostEqual(float(c["attention_weights"].sum()), 1.0, places=12)
            pe = [ref.sinusoid(c["position"], i, 8) for i in range(8)]
            np.testing.assert_allclose(c["position_encoding"], pe, atol=1e-12)
            np.testing.assert_allclose(c["vector"], r["static_vector"] + c["position_encoding"] + c["attention_output"],
                                       atol=1e-12)

    def test_recurrent_cells(self):
        g = np.random.default_rng(4)
        xs = g.normal(size=(5, 3))
        rn = tx.recurrent_forward(xs, tx.init_recurrent_params("rnn", 3, 4, 1))
        p = tx.init_recurrent_params("rnn", 3, 4, 1)
        h = np.zeros(4)
        for x in xs:
            h = [math.tanh(sum(p["W_h"][i][j] * v for j, v in enumerate(list(x) + list(h)))) for i in range(4)]
        np.testing.assert_allclose(rn["final_hidden"], h, atol=1e-12)
        ls = tx.recurrent_forward(xs, tx.init_recurrent_params("lstm", 3, 4, 2))
        for s in ls["steps"]:
            for gate in ("input_gate", "forget_gate", "output_gate"):
                self.assertTrue(np.all((s[gate] > 0) & (s[gate] < 1)))
            np.testing.assert_allclose(s["hidden"], s["output_gate"] * np.tanh(s["cell"]), atol=1e-12)
        gr = tx.recurrent_forward(xs, tx.init_recurrent_params("gru", 3, 4, 3))
        prev = np.zeros(4)
        for s in gr["steps"]:
            np.testing.assert_allclose(s["hidden"], (1 - s["update_gate"]) * s["candidate"] + s["update_gate"] * prev, atol=1e-12)
            prev = s["hidden"]
        with self.assertRaises(EngineError):
            tx.init_recurrent_params("transformer", 3, 4, 0)

    def test_ngram_model_and_sampling(self):
        sents = [["i", "like", "math"], ["i", "like", "code"], ["you", "like", "math"]]
        m = tx.ngram_model(sents, 2)
        for prev, w in (("like", "math"), ("i", "like"), ("<s>", "i"), ("math", "</s>")):
            self.assertEqual(Fraction(tx.ngram_distribution(m, [prev] if prev != "<s>" else [])[w]).limit_denominator(100),
                             ref.bigram_probability(sents, prev, w))
        ms = tx.ngram_model(sents, 2, alpha=1.0)
        self.assertAlmostEqual(tx.ngram_distribution(ms, ["like"])["code"], ref.bigram_probability(sents, "like", "code", 1.0))
        self.assertAlmostEqual(sum(tx.ngram_distribution(ms, ["you"]).values()), 1.0)
        lp = tx.sentence_log_probability(m, ["i", "like", "math"])["log_probability"]
        self.assertAlmostEqual(lp, math.log(2 / 3 * 1 * 2 / 3 * 1))
        logits = [2.0, 1.0, 0.5, -1.0, 0.0]
        for T in (0.5, 1.0, 2.0):
            np.testing.assert_allclose(tx.filter_distribution(logits, temperature=T)["probabilities"],
                                       ref.exact_softmax(logits, T), atol=1e-14)
        f = tx.filter_distribution(logits, top_k=2)
        self.assertEqual(f["kept"], [0, 1])
        f = tx.filter_distribution(logits, top_p=0.8)
        p = ref.exact_softmax(logits)
        order = np.argsort(p)[::-1]
        need = int(np.searchsorted(np.cumsum(np.array(p)[order]), 0.8)) + 1
        self.assertEqual(f["kept"], sorted(order[:need].tolist()))
        self.assertAlmostEqual(float(f["filtered"].sum()), 1.0)
        draws = [tx.sample_next_token(logits, top_k=3, seed=s)["token"] for s in range(200)]
        self.assertTrue(set(draws) <= {0, 1, 2})
        a, b = tx.sample_next_token(logits, seed=7), tx.sample_next_token(logits, seed=7)
        self.assertEqual((a["token"], a["uniform"]), (b["token"], b["uniform"]))
        gen = tx.generate_from_ngram(m, ["i"], seed=3)
        self.assertEqual(gen["tokens"][:2], ["i", "like"])
        self.assertEqual(gen, tx.generate_from_ngram(m, ["i"], seed=3))

    def test_seq2seq_records_states(self):
        r = tx.seq2seq_toy([2, 3, 4], source_vocab=6, target_vocab=5, seed=1)
        self.assertEqual(r["encoder_states"].shape, (3, 6))
        np.testing.assert_array_equal(r["context_vector"], r["encoder_states"][-1])
        self.assertEqual(r["decoder_steps"][0]["input_token"], 0)
        for a, b in zip(r["decoder_steps"], r["decoder_steps"][1:]):
            self.assertEqual(b["input_token"], a["output_token"])
        with self.assertRaises(EngineError):
            tx.seq2seq_toy([9], source_vocab=6, target_vocab=5)


class TestRetrieval(unittest.TestCase):
    DOCS = ["the cat sat on the mat", "dogs chase cats in the park", "a cat and a dog are friends",
            "stock markets fell today", "the park has a small pond", "cats sleep most of the day"]

    def test_chunking(self):
        text = " ".join(f"w{i}" for i in range(23))
        ch = rt.chunk_fixed(text, 8, 3)
        self.assertEqual([c["start"] for c in ch], [0, 5, 10, 15])
        self.assertEqual(ch[-1]["end"], 23)
        for a, b in zip(ch, ch[1:]):
            self.assertEqual(a["end"] - b["start"], 3)
        s = rt.chunk_sentences("One two three. Four five! Six seven eight nine ten? Eleven.", 5)
        self.assertEqual([c["text"] for c in s], ["One two three. Four five!", "Six seven eight nine ten?", "Eleven."])
        with self.assertRaises(EngineError):
            rt.chunk_fixed(text, 4, 4)

    def test_embeddings_and_exact_search(self):
        e = np.array([rt.hashed_ngram_embedding(d, 32) for d in self.DOCS])
        np.testing.assert_allclose(np.linalg.norm(e, axis=1), 1.0)
        np.testing.assert_array_equal(e[0], rt.hashed_ngram_embedding(self.DOCS[0], 32))
        q = rt.hashed_ngram_embedding("cat on a mat", 32)
        nn = rt.exact_nearest_neighbors(q, e, 3)
        brute = sorted(range(6), key=lambda i: -float(q @ e[i]) / np.linalg.norm(q) / np.linalg.norm(e[i]))[:3]
        self.assertEqual(nn["indices"], brute)
        self.assertAlmostEqual(rt.similarity([3, 4], [0, 0], "euclidean"), -5.0)
        self.assertEqual(rt.similarity([1, 2], [3, 4], "dot"), 11.0)
        lsa = rt.tfidf_svd_embeddings(self.DOCS, 3)
        qv = rt.embed_query_lsa("cats in the park", lsa)
        self.assertAlmostEqual(float(np.linalg.norm(qv)), 1.0)

    def test_lsh_recall(self):
        g = np.random.default_rng(11)
        data = g.normal(size=(60, 16))
        idx = rt.lsh_index(data, 6, seed=3)
        recalls = []
        for s in range(10):
            q = data[s] + 0.05 * g.normal(size=16)
            r = rt.lsh_query(idx, q, 1, max_hamming=1)
            recalls.append(r["recall"])
            self.assertLessEqual(r["comparisons"], 60)
            full = rt.lsh_query(idx, q, 3, max_hamming=6)
            self.assertEqual(full["recall"], 1.0)           # all candidates -> exact
        self.assertGreaterEqual(np.mean(recalls), 0.8)

    def test_bm25_matches_formula(self):
        docs = [rt._words(d) for d in self.DOCS]
        for q in (["cat"], ["the", "park"], ["cats", "sleep", "day"], ["stock", "cat"]):
            for k1, b in ((1.5, 0.75), (1.2, 0.0), (2.0, 1.0)):
                np.testing.assert_allclose(rt.bm25(q, docs, k1=k1, b=b)["scores"], ref.loop_bm25(q, docs, k1, b), atol=1e-12)
        r = rt.bm25("park", self.DOCS)
        self.assertIn(r["ranking"][0], (1, 4))

    def test_fusion_and_rerank(self):
        rrf = rt.reciprocal_rank_fusion([[0, 1, 2], [2, 0, 3]], k=60)
        for d, v in ref.counter_rrf([[0, 1, 2], [2, 0, 3]], 60).items():
            self.assertAlmostEqual(rrf["scores"][d], v, places=14)
        self.assertEqual(rrf["ranking"][0], 0)
        f = rt.weighted_fusion({"bm25": [3, 1, 0], "dense": [0.1, 0.9, 0.5]}, {"bm25": 0.5, "dense": 0.5})
        np.testing.assert_allclose(f["fused"], [0.5, 0.5 * (1 / 3) + 0.5, 0.5 * 0.5])
        rr = rt.rerank("cat on mat", self.DOCS)
        self.assertEqual(rr["ranking"][0], 0)
        self.assertEqual(rr, rt.rerank("cat on mat", self.DOCS))

    def test_rank_metrics_bruteforce(self):
        g = np.random.default_rng(13)
        for _ in range(15):
            ranked = g.permutation(7).tolist()
            rel = set(g.choice(7, size=3, replace=False).tolist())
            for k in (1, 3, 5):
                p, r = ref.brute_precision_recall(ranked, rel, k)
                self.assertAlmostEqual(rt.precision_at_k(ranked, rel, k), p)
                self.assertAlmostEqual(rt.recall_at_k(ranked, rel, k), r)
            self.assertAlmostEqual(rt.reciprocal_rank(ranked, rel), ref.brute_reciprocal_rank(ranked, rel))
            gains = {d: int(g.integers(0, 4)) for d in range(7)}
            if any(gains.values()):
                for k in (3, 7):
                    self.assertAlmostEqual(rt.ndcg_at_k(ranked, gains, k), ref.brute_ndcg(ranked, gains, k), places=12)
                self.assertAlmostEqual(rt.ndcg_at_k(sorted(gains, key=lambda d: -gains[d]), gains, 7), 1.0)
        self.assertAlmostEqual(rt.mean_reciprocal_rank([([1, 2, 3], {3}), ([5, 6], {5})]), (1 / 3 + 1) / 2)

    def test_context_grounding_and_agent(self):
        chunks = [{"text": "the cat sat on the mat"}, {"text": "one two three four five six seven eight"},
                  {"text": "dogs bark"}]
        c = rt.build_context(chunks, 9)
        self.assertEqual(c["kept"], [0, 2])
        self.assertLessEqual(c["tokens_used"], 9)
        gs = rt.grounded_support_check("The cat sat on the mat. Paris is in France.", chunks)
        self.assertEqual(gs["unsupported"], ["Paris is in France."])
        self.assertFalse(gs["all_supported"])
        kb = {"apples": 3, "pears": 2.5}
        a = rt.tool_agent({"lookup": ["apples", "pears"], "operation": "add"}, kb)
        self.assertEqual(a["answer"], Fraction(11, 2))
        self.assertEqual([t["tool"] for t in a["trace"]], ["lookup", "lookup", "calculator"])
        self.assertIsNone(rt.tool_agent({"lookup": ["kiwis"], "operation": "add"}, kb)["answer"])
        self.assertEqual(rt.tool_agent({"operands": [1, 3], "operation": "divide"}, kb)["answer"], Fraction(1, 3))
        self.assertIsNone(rt.tool_agent({"operands": [1, 0], "operation": "divide"}, kb)["answer"])
        with self.assertRaises(EngineError):
            rt.tool_agent({"operands": [1], "operation": "pow"}, kb)

    def test_lora_quantization_qlora(self):
        g = np.random.default_rng(17)
        for r_ in (1, 2, 4):
            W = g.normal(size=(8, 12))
            ad = rt.init_lora(8, 12, r_, seed=r_, zero_b=False)
            lo = rt.lora(W, ad["A"], ad["B"], alpha=2 * r_, x=g.normal(size=(3, 12)))
            np.testing.assert_allclose(lo["merged"], ref.loop_lora_merge(W, ad["A"], ad["B"], 2.0), atol=1e-12)
            np.testing.assert_allclose(lo["merged_output"], lo["two_path_output"], atol=1e-12)
            self.assertEqual(lo["lora_params"], r_ * 20)
            self.assertLessEqual(lo["delta_rank"], r_)
        z = rt.init_lora(4, 4, 2, seed=0)
        self.assertTrue(np.allclose(rt.lora(np.eye(4), z["A"], z["B"])["merged"], np.eye(4)))
        for seed in range(4):
            W = np.random.default_rng(seed).normal(size=(6, 10))
            for bits in (8, 4):
                for scheme in ("symmetric", "asymmetric"):
                    for gran in ("per_tensor", "per_channel"):
                        q = rt.quantize(W, bits=bits, scheme=scheme, granularity=gran)
                        self.assertTrue(q["error_bound_ok"])
                        self.assertLessEqual(q["max_abs_error"], float(q["scales"].max()) / 2 + 1e-12)
            e8 = rt.quantize(W, bits=8)["mse"]
            e4 = rt.quantize(W, bits=4)["mse"]
            self.assertLess(e8, e4)
            self.assertLessEqual(rt.quantize(W, bits=4, granularity="per_channel")["mse"], e4 + 1e-15)
        ad = rt.init_lora(6, 10, 2, seed=1, zero_b=False)
        ql = rt.qlora(W, ad["A"], ad["B"], bits=4)
        base = rt.quantize(W, bits=4, granularity="per_channel")
        self.assertAlmostEqual(ql["max_abs_error"], base["max_abs_error"], places=12)
        self.assertLess(ql["total_bits"], ql["fp16_full_bits"])

    def test_distillation_and_throughput(self):
        g = np.random.default_rng(19)
        for T in (1.0, 2.0, 4.0):
            zt, zs = g.normal(size=5), g.normal(size=5)
            d = rt.distillation_loss(zt, zs, T)
            self.assertAlmostEqual(d["kl"], ref.loop_kl(ref.exact_softmax(zt.tolist(), T), ref.exact_softmax(zs.tolist(), T)), places=12)
            np.testing.assert_allclose(d["grad_student_logits"],
                                       ref.central_difference(lambda z: rt.distillation_loss(zt, z, T)["loss"], zs), atol=1e-6)
        self.assertAlmostEqual(rt.distillation_loss([1, 2, 3], [1, 2, 3])["loss"], 0.0)
        a = rt.serving_throughput(requests=32, batch_size=1, prompt_tokens=100, output_tokens=50)
        b = rt.serving_throughput(requests=32, batch_size=8, prompt_tokens=100, output_tokens=50)
        c = rt.serving_throughput(requests=32, batch_size=8, prompt_tokens=100, output_tokens=50, prefix_cache_hit_rate=0.5)
        self.assertLess(a["tokens_per_second"], b["tokens_per_second"])
        self.assertLess(b["tokens_per_second"], c["tokens_per_second"])
        self.assertEqual(b["batches"], 4)

    def test_lora_finetune_trains_only_adapters(self):
        task = rt.synthetic_adaptation_task(6, 8, 40, 1, shift=1.0, seed=2)
        W, X, Y = task["weight"], task["x"], task["y"]
        ad = rt.init_lora(6, 8, 2, seed=1, zero_b=False)
        g = rt.adapter_loss_and_grads(W, X, Y, ad["A"], ad["B"], scale=0.5)
        np.testing.assert_allclose(g["grad_A"], ref.central_difference(
            lambda a: rt.adapter_loss_and_grads(W, X, Y, a, ad["B"], scale=0.5)["loss"], ad["A"]), atol=1e-6)
        np.testing.assert_allclose(g["grad_B"], ref.central_difference(
            lambda b: rt.adapter_loss_and_grads(W, X, Y, ad["A"], b, scale=0.5)["loss"], ad["B"]), atol=1e-6)
        W0 = W.copy()
        ft = rt.lora_finetune(W, X, Y, 1, steps=300, learning_rate=0.05, seed=0)
        np.testing.assert_array_equal(W, W0)
        self.assertTrue(np.allclose(ft["initial_grad_A"], 0.0))
        self.assertLess(ft["final_loss"], 0.01 * ft["loss_history"][0])
        np.testing.assert_allclose(ft["merged"], ref.loop_lora_merge(W, ft["A"], ft["B"], ft["scale"]), atol=1e-12)
        self.assertEqual(ft["trainable_params"], 14)
        again = rt.lora_finetune(W, X, Y, 1, steps=300, learning_rate=0.05, seed=0)
        self.assertEqual(ft["loss_history"], again["loss_history"])
        with self.assertRaises(EngineError):
            rt.lora_finetune(W, X, Y, 1, learning_rate=2.0)

    def test_sliced_metrics_and_gate(self):
        yt = [1, 1, 1, 0, 0, 1, 1, 0, 0, 0]
        yp = [1, 1, 0, 0, 1, 0, 0, 0, 0, 1]
        gr = ["a"] * 5 + ["b"] * 5
        m = rt.sliced_binary_metrics(yt, yp, gr, min_metric=0.5, max_gap=0.2)
        a, b = m["groups"]["a"], m["groups"]["b"]
        self.assertEqual((a["tp"], a["fp"], a["fn"], a["tn"]), (2, 1, 1, 1))
        self.assertEqual((b["tp"], b["fp"], b["fn"], b["tn"]), (0, 1, 2, 2))
        self.assertAlmostEqual(a["recall"], 2 / 3)
        self.assertEqual(b["recall"], 0.0)
        self.assertAlmostEqual(m["overall"]["accuracy"], 0.5)
        self.assertAlmostEqual(m["overall"]["accuracy"], (a["accuracy"] * a["n"] + b["accuracy"] * b["n"]) / 10)
        self.assertFalse(m["gate_passed"])
        self.assertEqual(m["worst_group"], "b")
        ok = rt.sliced_binary_metrics([1, 0, 1, 0], [1, 0, 1, 0], ["x", "x", "y", "y"])
        self.assertTrue(ok["gate_passed"])
        with self.assertRaises(EngineError):
            rt.sliced_binary_metrics([1, 2], [1, 0], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
