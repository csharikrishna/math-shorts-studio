"""Shot-first content engine: derive the shot backlog and 36-month roadmap from the live registry.

    uv run --frozen python scripts/build_shot_catalog.py               (adults-first plan, default)
    uv run --frozen python scripts/build_shot_catalog.py --include-k12 (also plan the parked K-12 lane)

Every shot is grounded in a registered, verified capability (or a K-12 capability). Angles are
derived only from data the code already holds, so a shot is never a reworded duplicate:

    reveal     the capability's hook -> intuition -> takeaway on its main computed visual
    myth       its misconception, busted by the computed visual
    predict    a practice item: ask, pause, reveal the computed answer
    regime     a verified example whose categorical outcome differs from the default
               (e.g. "unique" vs "inconsistent", "stable" vs "saddle")
    versus     curated head-to-head of two methods with the same goal
    crossover  curated math -> AI link ("the math inside the model")
    objective  K-12: one shot per distinct learning objective / objective variant

The application and the prerequisite recap are the reveal shot's closing and opening lines, not
separate shots: a shot that replays another shot's middle and payoff is a reskin, and the build
fails if any two shots of one capability share a body.

Hooks for regime/versus/crossover/K-12 are drafts flagged ``needs_writer``; all others are derived
from the capability's own teaching content. Numbers in a final hook must come from that
shot's computed evidence (the same traceability rule as narration).

Writes docs/content/shot_catalog.json and docs/content/roadmap.json.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studio.advanced.registry import all_capabilities, resolve  # noqa: E402
from studio.advanced.shots import load_hooks  # noqa: E402
from studio.advanced.verification import verify_run  # noqa: E402
from studio.education.capabilities import MATH_CAPABILITIES  # noqa: E402
from studio.education.objective_variants import VARIANTS  # noqa: E402

OUT = ROOT / "docs" / "content"
TARGET_SHOTS, MONTHS, SHOTS_PER_MONTH, VIDEOS_PER_MONTH, SHOTS_PER_VIDEO = 2160, 36, 60, 5, 12
ANGLE_ORDER = ("reveal", "objective", "regime", "myth", "predict", "versus", "crossover")

# Same goal, different method: a genuine trade-off story, not a reworded repeat.
VERSUS = [
    ("em.numerical_methods.forward_euler", "em.numerical_methods.runge_kutta"),
    ("em.numerical_methods.bisection", "em.numerical_methods.newton_raphson"),
    ("em.numerical_methods.newton_raphson", "em.numerical_methods.secant"),
    ("em.numerical_methods.trapezoidal_rule", "em.numerical_methods.simpsons_rule"),
    ("em.numerical_methods.lagrange_interpolation", "em.numerical_methods.newton_interpolation"),
    ("em.linear_algebra.lu_decomposition", "em.linear_algebra.gram_schmidt_qr"),
    ("em.linear_algebra.eigenvectors_power_iteration", "em.linear_algebra.svd_geometry"),
    ("em.differential_equations.harmonic_damped_oscillators", "em.differential_equations.forced_resonance"),
    ("em.probability_statistics.binomial_and_poisson", "em.probability_statistics.normal_and_exponential"),
    ("ml.classical_ml.decision_trees", "ml.classical_ml.random_forest_ensemble"),
    ("ml.classical_ml.k_nearest_neighbors", "ml.classical_ml.support_vector_machines"),
    ("ml.classical_ml.gradient_descent", "ml.classical_ml.stochastic_minibatch_gd"),
    ("ml.classical_ml.precision_recall_f1", "ml.classical_ml.roc_auc"),
    ("ml.deep_learning.momentum_rmsprop_adam", "ml.deep_learning.adamw_decoupled_decay"),
    ("ml.unsupervised.kmeans_clustering", "ml.unsupervised.gmm_and_em"),
    ("ml.unsupervised.kmeans_clustering", "ml.unsupervised.dbscan_clustering"),
    ("ml.unsupervised.hierarchical_clustering", "ml.unsupervised.dbscan_clustering"),
    ("ml.unsupervised.pca_and_svd_reduction", "ml.unsupervised.tsne_visualization"),
    ("ml.applied_ai.bm25_ranking", "ml.applied_ai.embedding_similarity"),
    ("ml.applied_ai.lora_finetuning", "ml.applied_ai.qlora_memory"),
    ("ml.applied_ai.quantization", "ml.applied_ai.knowledge_distillation"),
    ("ml.transformers.sinusoidal_positional_encoding", "ml.transformers.rotary_positional_embeddings"),
    ("ml.generative_ai.gan_training", "ml.generative_ai.vae_elbo"),
    ("ml.nlp.bag_of_words_and_tfidf", "ml.nlp.word_embeddings_word2vec_contextual"),
    ("ml.nlp.rnn_lstm_gru_cells", "ml.transformers.scaled_dot_product_attention"),
    ("ml.computer_vision.conv2d_kernels", "ml.computer_vision.vision_transformer_patches"),
]

# The math inside the model: an engineering-math capability that a specific AI capability uses.
CROSSOVER = [
    ("em.linear_algebra.svd_geometry", "ml.unsupervised.pca_and_svd_reduction"),
    ("em.linear_algebra.svd_geometry", "ml.applied_ai.lora_finetuning"),
    ("em.linear_algebra.matrix_multiplication", "ml.deep_learning.forward_propagation"),
    ("em.linear_algebra.dot_projection", "ml.applied_ai.embedding_similarity"),
    ("em.linear_algebra.dot_projection", "ml.transformers.scaled_dot_product_attention"),
    ("em.linear_algebra.eigenvectors_power_iteration", "ml.unsupervised.pca_and_svd_reduction"),
    ("em.linear_algebra.pseudoinverse_least_squares", "ml.classical_ml.linear_regression"),
    ("em.linear_algebra.condition_number", "ml.deep_learning.initialization_gradient_flow"),
    ("em.linear_algebra.quadratic_forms_definiteness", "ml.classical_ml.kernel_methods"),
    ("em.multivariable_calculus.gradient_directional", "ml.classical_ml.gradient_descent"),
    ("em.multivariable_calculus.chain_rule", "ml.deep_learning.computational_graph_chain_rule"),
    ("em.multivariable_calculus.critical_points", "ml.deep_learning.momentum_rmsprop_adam"),
    ("em.multivariable_calculus.lagrange_multipliers", "ml.classical_ml.support_vector_machines"),
    ("em.multivariable_calculus.jacobian", "ml.deep_learning.backpropagation_weight_updates"),
    ("em.probability_statistics.bayes_theorem", "ml.classical_ml.naive_bayes"),
    ("em.probability_statistics.normal_and_exponential", "ml.unsupervised.gmm_and_em"),
    ("em.probability_statistics.monte_carlo", "ml.generative_ai.vae_elbo"),
    ("em.probability_statistics.markov_and_random_walks", "ml.generative_ai.forward_noise_schedules"),
    ("em.probability_statistics.expectation_variance", "ml.classical_ml.bias_variance"),
    ("em.probability_statistics.covariance_correlation", "ml.unsupervised.pca_and_svd_reduction"),
    ("em.transforms_signals.convolution", "ml.computer_vision.conv2d_kernels"),
    ("em.transforms_signals.fourier_series", "ml.transformers.sinusoidal_positional_encoding"),
    ("em.complex_analysis.eulers_formula", "ml.transformers.rotary_positional_embeddings"),
    ("em.numerical_methods.forward_euler", "ml.generative_ai.reverse_denoising"),
    ("em.numerical_methods.numerical_differentiation", "ml.deep_learning.backpropagation_weight_updates"),
    ("em.numerical_methods.numerical_stability", "ml.deep_learning.softmax"),
    ("em.differential_equations.exponential_logistic_growth", "ml.deep_learning.activation_functions"),
]

# Order in which subject lanes are introduced to an audience (foundations before applications).
LANE_ORDER = [
    ("engineering_math", "linear_algebra"), ("ai_ml", "classical_ml"),
    ("engineering_math", "multivariable_calculus"), ("ai_ml", "deep_learning"),
    ("engineering_math", "probability_statistics"), ("ai_ml", "unsupervised"),
    ("engineering_math", "numerical_methods"), ("ai_ml", "transformers"),
    ("engineering_math", "transforms_signals"), ("ai_ml", "computer_vision"),
    ("engineering_math", "differential_equations"), ("ai_ml", "nlp"),
    ("engineering_math", "vector_calculus"), ("ai_ml", "generative_ai"),
    ("engineering_math", "complex_analysis"), ("ai_ml", "applied_ai"),
    ("crossover", "math_inside_ai"), ("versus", "head_to_head"),
]


def _short(cid: str) -> str:
    return cid.split(".", 2)[-1]


def _clip(text: str, words: int = 24) -> str:
    w = " ".join(str(text).split()).split(" ")
    return " ".join(w[:words]) + ("…" if len(w) > words else "")


_ECHO_KEYS = {"f", "g", "expr", "expression", "function", "formula", "name", "label", "text", "title", "kind",
              "wave", "method", "rule", "scheme", "query", "document", "corpus", "sentence", "prompt",
              "generated_text", "contrast_scheme", "output_text", "completion", "probe_word", "normalized"}


def _signature(evidence: dict, inputs: dict | None = None) -> tuple:
    """Categorical OUTCOME of a run (e.g. status, regime, verdict, classification).

    Fields that merely echo an input (the function text, the chosen method) are not outcomes:
    a different input string must not count as a different story."""
    echoed = {v for v in (inputs or {}).values() if isinstance(v, str)}
    return tuple(sorted((k, v) for k, v in evidence.items()
                        if isinstance(v, bool) or (isinstance(v, str) and k not in _ECHO_KEYS and v not in echoed
                                                   and _CATEGORY_WORD.fullmatch(v))))


# An outcome category is a short plain word or phrase ("unique", "saddle", "positive definite"),
# never formula text such as a computed derivative "2*x*y".
import re as _re  # noqa: E402

_CATEGORY_WORD = _re.compile(r"[A-Za-z][A-Za-z _-]{0,30}")


def _topo(caps: list) -> list:
    ids = {c.id for c in caps}
    done, out = set(), []

    def visit(c):
        if c.id in done:
            return
        done.add(c.id)
        for p in c.prerequisites:
            if p in ids:
                visit(resolve(p))
        out.append(c)
    for c in sorted(caps, key=lambda c: ({"introductory": 0, "intermediate": 1, "advanced": 2}[c.difficulty], c.id)):
        visit(c)
    return out


def advanced_shots() -> tuple[list[dict], dict]:
    shots: list[dict] = []
    teach_cache: dict[str, object] = {}
    caps = all_capabilities()
    for cap in caps:
        base = verify_run(cap, None)
        t = cap.teach(base["inputs"], base["evidence"])
        teach_cache[cap.id] = t
        common = {"capability_id": cap.id, "domain": cap.domain, "category": cap.category,
                  "difficulty": cap.difficulty, "title": cap.title}
        prereq_titles = [resolve(pre).title for pre in cap.prerequisites]
        # Reveal: application and prerequisite recap are part of THIS story (closing / opening line),
        # not separate shots - a shot that replays the same middle and payoff is a reskin.
        shots.append({**common, "angle": "reveal", "example": None, "hook": t.hook,
                      "opening_recap": (f"Builds on: {', '.join(prereq_titles)}." if prereq_titles else ""),
                      "beginning": t.hook, "middle": t.intuition, "payoff": t.takeaway,
                      "closing_line": t.application, "authoring": "derived"})
        wrong, right = t.misconception
        why = t.steps[0].say if t.steps else t.formal_note or right
        shots.append({**common, "angle": "myth", "example": None, "hook": f"Most people think {wrong}.",
                      "beginning": f"Myth: {wrong}.",
                      "middle": f"Run the computation on a case where the belief would predict something else. {why}",
                      "payoff": f"Actually, {right}.", "authoring": "derived"})
        for i, pr in enumerate(t.practice):
            shots.append({**common, "angle": "predict", "example": None, "practice_index": i, "hook": pr.question,
                          "beginning": pr.question, "middle": "Pause and commit to an answer; then watch it computed.",
                          "payoff": f"{pr.answer}. {pr.explanation}".strip(), "authoring": "derived"})
        base_sig = _signature(base["evidence"], base["inputs"])
        seen = {base_sig}
        for idx, ex in enumerate(cap.examples):
            try:
                rep = verify_run(cap, ex)
            except ValueError:
                continue
            sig = _signature(rep["evidence"], rep["inputs"])
            if sig in seen or not rep["passed"]:
                continue
            seen.add(sig)
            diff = [f"{k} = {v}" for k, v in sig if dict(base_sig).get(k) != v][:2]
            if not diff:  # only a field disappeared; not a visible change of outcome
                continue
            te = cap.teach(rep["inputs"], rep["evidence"])
            computed = "; ".join(te.result_lines[:2]) if te.result_lines else te.takeaway
            shots.append({**common, "angle": "regime", "example": idx,
                          "hook": f"Same {cap.title.lower()}, new inputs, a different outcome: {', '.join(diff)}.",
                          "beginning": te.hook, "middle": f"Same visual, new inputs. Computed: {computed}",
                          "payoff": f"The outcome changed to {', '.join(diff)}; say why in one sentence.",
                          "authoring": "needs_writer"})
    for angle, pairs in (("versus", VERSUS), ("crossover", CROSSOVER)):
        for a, b in pairs:
            ca, cb = resolve(a), resolve(b)  # raises if a curated id is not real
            if angle == "versus":
                hook = f"{ca.title} or {cb.title}? Same goal, different trade-off."
                middle = f"Side by side on one problem: {ca.title} ({ca.summary}) against {cb.title} ({cb.summary})"
                payoff = "Writer: name the trade-off in one sentence, backed by both computed results."
            else:
                hook = f"The {ca.title.lower()} from your math course is running inside {cb.title.lower()}."
                middle = f"Show {ca.title.lower()} as the computation inside {cb.title.lower()}: {cb.summary}"
                payoff = f"Writer: one sentence naming exactly where {ca.title.lower()} appears in {cb.title.lower()}."
            shots.append({"capability_id": b, "from_capability": a, "domain": cb.domain if angle == "versus" else "crossover",
                          "category": cb.category if angle == "versus" else "math_inside_ai", "difficulty": cb.difficulty,
                          "title": f"{ca.title} / {cb.title}", "angle": angle, "example": None, "hook": hook,
                          "beginning": ca.summary, "middle": middle, "payoff": payoff, "authoring": "needs_writer"})
    return shots, teach_cache


def k12_shots() -> list[dict]:
    shots = []
    for cid, cap in MATH_CAPABILITIES.items():
        first_grade = min(int(b.split("-")[0]) for b in cap.supported_grade_bands)
        common = {"capability_id": f"k12.{cid}", "domain": "foundations", "category": "k12", "title": cap.title,
                  "difficulty": "introductory", "grade_bands": list(cap.supported_grade_bands), "first_grade": first_grade}
        objectives = list(dict.fromkeys(cap.learning_objectives))
        variants = list(VARIANTS.get(cid, ()))
        shots.append({**common, "angle": "reveal", "example": None, "hook": f"What is really going on in {cap.title.lower()}?",
                      "beginning": objectives[0] if objectives else cap.title, "middle": "Show it with the concrete visual model.",
                      "payoff": objectives[0] if objectives else cap.title, "authoring": "needs_writer"})
        for obj in objectives[1:] + [f"objective variant: {v}" for v in variants]:
            shots.append({**common, "angle": "objective", "example": None, "hook": obj, "beginning": obj,
                          "middle": "One exact worked example, computed.", "payoff": obj, "authoring": "needs_writer"})
    return shots


def assign_ids(shots: list[dict]) -> None:
    counts: Counter = Counter()
    for s in shots:
        key = f"{_short(s['capability_id'])}.{s['angle']}"
        counts[key] += 1
        s["shot_id"] = f"{key}.{counts[key]}"
        s["duration_s"] = 45 if s["angle"] in ("myth", "predict") else 60


def build_arcs(shots: list[dict]) -> list[dict]:
    """Group shots into long-form arcs per lane in prerequisite (or grade) order.

    A capability's shots stay together so each video tells whole stories; an arc targets
    12 shots and accepts 10-14. Lanes left with fewer than 10 shots carry over to a later
    supply refresh instead of producing a thin video."""
    by_lane: dict[tuple, list[dict]] = defaultdict(list)
    for s in shots:
        by_lane[(s["domain"], s["category"])].append(s)
    order_index: dict[str, float] = {}
    for dom in ("engineering_math", "ai_ml"):
        for i, c in enumerate(_topo(all_capabilities(dom))):
            order_index[c.id] = i
    for s in shots:
        if s["domain"] == "foundations":
            order_index[s["capability_id"]] = s["first_grade"] + 0.001 * sorted(MATH_CAPABILITIES).index(
                s["capability_id"].split(".", 1)[1])
    arcs = []
    for lane in LANE_ORDER:
        pool = sorted(by_lane.get(lane, []), key=lambda s: (order_index.get(s["capability_id"], 999),
                                                              s["capability_id"], ANGLE_ORDER.index(s["angle"])))
        groups: list[list[dict]] = []
        for s in pool:
            key = s["capability_id"] if s["angle"] not in ("versus", "crossover") else s["shot_id"]
            if groups and groups[-1][0]["_group"] == key:
                groups[-1].append(s)
            else:
                s_group = [s]
                groups.append(s_group)
            s["_group"] = key
        chunks: list[list[dict]] = [[]]
        for g in groups:
            while len(g) > 14:  # a very rich capability is split across videos at 12
                chunks[-1].extend(g[:12 - len(chunks[-1])] if len(chunks[-1]) < 12 else [])
                g = g[max(0, 12 - len(chunks[-1])):] if len(chunks[-1]) < 12 else g
                chunks.append([])
                if len(g) <= 14:
                    break
            if len(chunks[-1]) + len(g) <= 14 or len(chunks[-1]) < 10 and len(chunks[-1]) + len(g) <= 16:
                chunks[-1].extend(g)
            else:
                chunks.append(list(g))
            if len(chunks[-1]) >= 12:
                chunks.append([])
        part = 0
        for chunk in chunks:
            if not chunk:
                continue
            part += 1
            first, last = chunk[0]["title"], chunk[-1]["title"]
            arcs.append({"arc_id": f"{lane[1]}.{part}", "domain": lane[0], "lane": lane[1], "part": part,
                         "title": f"{lane[1].replace('_', ' ').title()} {part}: from {first} to {last}",
                         "opening_shot": chunk[0]["shot_id"], "closing_shot": chunk[-1]["shot_id"],
                         "shot_ids": [x["shot_id"] for x in chunk], "full": 10 <= len(chunk) <= 16})
    for s in shots:
        s.pop("_group", None)
    return arcs


def schedule(arcs: list[dict]) -> list[dict]:
    """Five full arcs per month, rotating lanes so every month mixes math, AI and bridges."""
    queues: dict[str, list[dict]] = defaultdict(list)
    for a in arcs:
        if a["full"]:
            queues[a["lane"]].append(a)
    lanes = [lane for _, lane in LANE_ORDER if queues.get(lane)]
    months, cursor = [], 0
    for m in range(1, MONTHS + 1):
        picked = []
        tries = 0
        while len(picked) < VIDEOS_PER_MONTH and tries < len(lanes) * 2:
            lane = lanes[cursor % len(lanes)]
            cursor += 1
            tries += 1
            if queues[lane] and lane not in {p["lane"] for p in picked}:
                picked.append(queues[lane].pop(0))
        if len(picked) < VIDEOS_PER_MONTH:
            break
        months.append({"month": m, "videos": [p["arc_id"] for p in picked],
                       "shots": sum(len(p["shot_ids"]) for p in picked)})
    return months


# The audience is adults watching on phones (18+), so K-12 is parked: its capabilities stay in the
# code and the K-12 studio, but its shots are only planned with --include-k12.
K12_LANE = ("foundations", "k12")


def _check_one_shot_renderable(shot_dict: dict) -> tuple[bool, str]:
    from studio.advanced.planner import build_shot
    from studio.advanced.shots import ShotSpec

    try:
        build_shot(ShotSpec.from_dict(shot_dict), format_name="shorts_hd", theme="dark")
        return True, ""
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def _check_renderability(shots: list[dict], *, workers: int = 1) -> tuple[dict[str, int], dict[str, int]]:
    by_angle_ok: Counter = Counter()
    by_angle_fail: Counter = Counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_check_one_shot_renderable, shots, chunksize=16))
    else:
        results = [_check_one_shot_renderable(s) for s in shots]
    for s, (ok, reason) in zip(shots, results, strict=True):
        s["renderable"] = ok
        s["renderable_reason"] = reason
        if ok:
            by_angle_ok[s["angle"]] += 1
        else:
            by_angle_fail[s["angle"]] += 1
    return dict(by_angle_ok), dict(by_angle_fail)


def main() -> None:
    include_k12 = "--include-k12" in sys.argv[1:]
    workers = 1
    for idx, arg in enumerate(sys.argv[1:]):
        if arg == "--workers" and idx + 1 < len(sys.argv[1:]):
            workers = max(1, int(sys.argv[1:][idx + 1]))
        elif arg.startswith("--workers="):
            workers = max(1, int(arg.split("=", 1)[1]))
    if include_k12:
        LANE_ORDER.insert(0, K12_LANE)
    adv, _ = advanced_shots()
    shots = adv + (k12_shots() if include_k12 else [])
    assign_ids(shots)
    hooks = load_hooks()
    for s in shots:
        ov = hooks.get(s["shot_id"])
        if not ov:
            continue
        if "hook" in ov:
            s["hook"] = ov["hook"]
            s["hook_overridden"] = True
        if "payoff_line" in ov:
            s["payoff"] = ov["payoff_line"]
            s["payoff_overridden"] = True
        if s["authoring"] == "needs_writer" and "hook" in ov and "payoff_line" in ov:
            s["authoring"] = "writer"
    ids = [s["shot_id"] for s in shots]
    assert len(ids) == len(set(ids)), "duplicate shot ids"
    bodies = Counter((s["capability_id"], s["middle"], s["payoff"]) for s in shots)
    repeats = [k for k, n in bodies.items() if n > 1]
    assert not repeats, f"{len(repeats)} shots repeat another shot's body (a reskin): {repeats[:3]}"
    renderable_by_angle, non_renderable_by_angle = _check_renderability(shots, workers=workers)
    arcs = build_arcs(shots)
    months = schedule(arcs)
    leftover = sum(len(a["shot_ids"]) for a in arcs if not a["full"])
    supply = len(shots)
    covered_months = len(months)
    summary = {
        "target_shots": TARGET_SHOTS, "supply_shots": supply, "gap_shots": max(0, TARGET_SHOTS - supply),
        "by_angle": Counter(s["angle"] for s in shots), "by_domain": Counter(s["domain"] for s in shots),
        "renderable_total": sum(renderable_by_angle.values()),
        "renderable_by_angle": renderable_by_angle,
        "non_renderable_by_angle": non_renderable_by_angle,
        "needs_writer": sum(s["authoring"] == "needs_writer" for s in shots),
        "writer_authored": sum(s["authoring"] == "writer" for s in shots),
        "full_arcs": sum(a["full"] for a in arcs), "shots_in_partial_arcs": leftover,
        "months_scheduled_from_current_supply": covered_months,
        "new_capabilities_needed_at_5_shots_each": -(-max(0, TARGET_SHOTS - supply) // 5),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shot_catalog.json").write_text(json.dumps({"summary": summary, "shots": shots}, indent=1, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
    (OUT / "roadmap.json").write_text(json.dumps({"summary": summary, "arcs": arcs, "months": months}, indent=1,
                                                 ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1, default=dict))


if __name__ == "__main__":
    main()
