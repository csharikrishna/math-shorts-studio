"""Unsupervised learning capabilities: thin teaching layers over ``studio.mathcore.ml.cluster``.

No clustering or manifold algorithm is implemented here. ``compute`` calls
``studio.mathcore.ml.cluster`` (and ``studio.mathcore.linalg``), ``oracle`` verifies against
``studio.mathcore.reference.ml_ref`` / ``ml_seq_ref`` or exact invariants, and ``teach`` renders
verified iterations into beats and animations.

Note on curriculum scope: UMAP fundamentals is intentionally left uncovered because UMAP's
fuzzy-simplicial-set and approximate nearest-neighbour graph are deliberately outside
``studio.mathcore.ml.cluster`` (``NOT_IMPLEMENTED = ("umap",)``).
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, Marker, Mover, PlotView, Segment, padded_range,
)
from studio.mathcore import linalg as la
from studio.mathcore.ml import cluster as cl
from studio.mathcore.reference import ml_ref as ref
from studio.mathcore.reference import ml_seq_ref as seq_ref

CAT = "unsupervised"


def _blob_data(k: int, spread: float, seed: int) -> tuple[np.ndarray, list[list[float]]]:
    gen = np.random.default_rng(seed)
    anchors = np.array([[-2.0, -1.2], [2.0, 1.3], [-1.6, 2.0], [1.8, -1.6]])[:k]
    pts = [a + gen.normal(0.0, spread, (5, 2)) for a in anchors]
    return np.vstack(pts), anchors.tolist()


# ============================================================================ k-means


def _km_compute(p):
    X, _ = _blob_data(p["k"], p["spread"], p["seed"])
    res = cl.kmeans(X, p["k"], seed=p["seed"], init="k-means++", max_iter=30)
    inertias = [float(h["inertia"]) for h in res["history"]]
    traj = [[h["centroids"][j].tolist() for h in res["history"]] for j in range(p["k"])]
    return {"X": X, "k": p["k"], "centroids": res["centroids"], "labels": res["labels"],
            "inertia": res["inertia"], "inertias": inertias, "init_inertia": inertias[0],
            "iterations": res["iterations"], "converged": res["converged"], "traj": traj,
            "n_pts": int(X.shape[0])}


def _km_oracle(p, e):
    X = np.asarray(e["X"], dtype=float)
    C = np.asarray(e["centroids"], dtype=float)
    lbl = np.asarray(e["labels"], dtype=int)
    wcss = ref.kmeans_objective(X, C, lbl)
    return [close("inertia_matches_formula", e["inertia"], wcss, tol=1e-9, method="sum ||x - c_label||^2"),
            holds("inertia_monotone_non_increasing", ref.is_non_increasing(e["inertias"], tol=1e-9),
                  f"inertia {e['init_inertia']:.3f} -> {e['inertia']:.3f}", "Lloyd descent monotonicity"),
            holds("all_clusters_populated", len(set(lbl.tolist())) == p["k"],
                  f"{len(set(lbl.tolist()))} active clusters of {p['k']}", "non-empty Voronoi cells")]


def _km_teach(p, e):
    pts = [tuple(float(v) for v in row) for row in e["X"]]
    xs = [pt[0] for pt in pts]
    ys = [pt[1] for pt in pts]
    roles = ("primary", "secondary", "highlight", "tertiary")
    marks = tuple(Marker(f"p{i}", pt, role=roles[int(e["labels"][i]) % len(roles)])
                  for i, pt in enumerate(pts))
    movers = tuple(Mover(f"c{j}", tuple((float(t), tuple(c)) for t, c in enumerate(e["traj"][j])),
                         role=roles[j % len(roles)], label="centroid", style="cross")
                   for j in range(p["k"]))
    tr_curves = tuple(Curve(f"tr{j}", points=tuple(tuple(c) for c in e["traj"][j]),
                            role=roles[j % len(roles)], label=f"cluster {j + 1}")
                      for j in range(p["k"]))
    iters = list(range(len(e["inertias"])))
    last_t = max(1, e["iterations"] - 1)
    scatter = PlotView(
        title=f"k-means clustering (k = {p['k']}, {e['iterations']} iterations)",
        x_range=padded_range(xs, 0.2), y_range=padded_range(ys, 0.2), equal_aspect=True,
        x_label="x1", y_label="x2", curves=tr_curves, markers=marks, movers=movers,
        beats=(Beat(f"Seed {p['k']} centroids across {e['n_pts']} points with k-means++; initial inertia is {fmt(e['init_inertia'], 3)}.",
                    show=tuple(m.id for m in marks) + tuple(mv.id for mv in movers),
                    step=f"start inertia = {fmt(e['init_inertia'], 3)}"),
               Beat(f"Alternating nearest-centroid assignment and cluster-mean updates drives inertia down to {fmt(e['inertia'], 3)} in {e['iterations']} iterations.",
                    show=tuple(c.id for c in tr_curves),
                    animate=("c0", 0, last_t) if e["iterations"] > 1 else None,
                    extra_animations=tuple((f"c{j}", 0, last_t) for j in range(1, p["k"])) if e["iterations"] > 1 else (),
                    step=f"final inertia = {fmt(e['inertia'], 3)}")),
        panel_title="Lloyd iterations", evidence=("init_inertia", "inertia", "iterations", "centroids"))
    loss_view = PlotView(
        title="Within-cluster sum of squares (inertia)",
        x_range=(0.0, float(max(1, e["iterations"] - 1))),
        y_range=padded_range(e["inertias"] + [0.0], 0.1),
        x_label="iteration", y_label="inertia",
        curves=(Curve("obj", points=tuple((float(t), float(v)) for t, v in zip(iters, e["inertias"])),
                      role="primary", label="WCSS"),),
        beats=(Beat(f"Each assign and update step lowers or preserves total squared distance, from {fmt(e['init_inertia'], 3)} to {fmt(e['inertia'], 3)}.",
                    show=("obj",), step="inertia is non-increasing"),),
        evidence=("inertias",))
    return Teaching(
        hook="How do you divide unlabeled points into k natural groups when neither the labels nor the centers are known?",
        intuition="Guess k centers via k-means++, then repeatedly assign each point to its nearest center and slide every center to its group mean.",
        steps=(Step("k-means++ seeding: sample next center proportional to D(x)^2", "Spreads starting centers apart."),
               Step("assign each x_i to argmin_j ||x_i - mu_j||^2", "Builds Voronoi partition."),
               Step("update mu_j = mean of assigned points", "Minimizes sum of squared distances for fixed labels.")),
        visuals=(scatter, loss_view),
        takeaway="Lloyd's k-means decreases within-cluster inertia monotonically by alternating Voronoi assignment and centroid averaging.",
        misconception=("k-means always finds the global minimum regardless of initialization",
                       "Lloyd's algorithm reaches a local minimum; k-means++ seeding avoids bad starts"),
        result_lines=(f"inertia: {fmt(e['init_inertia'], 3)} → {fmt(e['inertia'], 3)} ({e['iterations']} iters)",
                      f"converged = {e['converged']}"),
        practice=(Practice("What happens to total inertia during every valid k-means iteration?", "decreases or stays same",
                           "Both assignment and mean update minimize the same squared-error objective."),),
        application="Vector quantization, image color palette compression, customer segmentation.")


KMEANS = Capability(
    id="ml.unsupervised.kmeans_clustering", domain="ai_ml", category=CAT,
    title="k-means clustering and Lloyd's algorithm",
    summary="Cluster 2D points using k-means++ initialization and track centroid trajectories and inertia decay.",
    objectives=("Interpret k-means++ seeding", "Trace Voronoi assignment and mean updates", "Verify monotone inertia descent"),
    topics=("K-means clustering",),
    params=(p_int("k", 3, 2, 4, "Number of clusters k"),
            p_float("spread", 0.45, 0.25, 0.75, "Cluster standard deviation"),
            p_int("seed", 4, 0, 9999, "Random seed")),
    examples=({}, {"k": 2, "spread": 0.4, "seed": 1}, {"k": 4, "spread": 0.35, "seed": 7}),
    invalid_examples=({"k": 1}, {"spread": 1.5}),
    assumptions=("Spherical clusters around well-separated centers",),
    limitations=("2D clusters of 5 points each for clear centroid paths",),
    compute=_km_compute, oracle=_km_oracle, teach=_km_teach,
    oracle_method="Exact sum of squared deviations and monotone descent check",
    result_kind="exact", difficulty="introductory", visual_family="plot")


# ============================================================================ hierarchical clustering


def _hier_compute(p):
    gen = np.random.default_rng(p["seed"])
    X = np.vstack([gen.normal([-1.8, -0.5], 0.35, (3, 2)),
                   gen.normal([0.2, 1.5], 0.35, (3, 2)),
                   gen.normal([2.0, -0.6], 0.35, (3, 2))])
    agg = cl.agglomerative(X, linkage=p["linkage"], n_clusters=p["k"])
    dend = cl.dendrogram_layout(agg["merges"])
    h = agg["heights"].tolist()
    cut_y = 0.5 * (h[len(h) - p["k"]] + h[len(h) - p["k"] + 1]) if 1 < p["k"] < len(X) else h[-1] + 0.3
    return {"X": X, "linkage": p["linkage"], "k": p["k"], "merges": agg["merges"].tolist(),
            "heights": h, "labels": agg["labels"].tolist(), "order": dend["order"],
            "segments": dend["segments"], "cut_y": float(cut_y), "n_pts": int(X.shape[0]),
            "h_min": float(h[0]), "h_max": float(h[-1])}


def _hier_oracle(p, e):
    brute = ref.merge_pairs_brute(e["X"], p["linkage"], steps=len(e["heights"]))
    return [all_close("heights_match_brute_force", e["heights"], brute, tol=1e-9,
                      method=f"brute-force {p['linkage']} cluster distance scan"),
            holds("dendrogram_monotone", ref.is_non_decreasing(e["heights"], tol=1e-9),
                  f"merge heights increase {e['h_min']:.3f} -> {e['h_max']:.3f}", "monotone linkage tree")]


def _hier_teach(p, e):
    segs, step_ids = [], []
    for t, triad in enumerate(e["segments"]):
        ids = []
        for s_idx, (a, b) in enumerate(triad):
            sid = f"m{t}_{s_idx}"
            segs.append(Segment(sid, tuple(a), tuple(b), role="primary" if t < len(e["segments"]) - 1 else "highlight", arrow=False))
            ids.append(sid)
        step_ids.append(ids)
    n = e["n_pts"]
    cut_seg = Segment("cut", (-0.4, e["cut_y"]), (n - 0.6, e["cut_y"]), role="danger", arrow=False, dashed=True,
                      label=f"cut k={p['k']}")
    dend_view = PlotView(
        title=f"Agglomerative dendrogram ({p['linkage']} linkage)",
        x_range=(-0.5, n - 0.5), y_range=(0.0, e["h_max"] * 1.15),
        x_label="leaf order", y_label="merge distance",
        segments=tuple(segs) + (cut_seg,),
        beats=(Beat(f"Start with {n} singleton points; shortest {p['linkage']} distance merges first at height {fmt(e['h_min'], 3)}.",
                    show=tuple(step_ids[0]), step=f"first merge d = {fmt(e['h_min'], 3)}"),
               Beat(f"Each step merges the two closest clusters up to height {fmt(e['h_max'], 3)}; cutting horizontally at {fmt(e['cut_y'], 3)} produces {p['k']} clusters.",
                    show=tuple(sid for grp in step_ids for sid in grp) + ("cut",),
                    step=f"cut y={fmt(e['cut_y'], 2)} -> {p['k']} clusters")),
        panel_title="Dendrogram tree", evidence=("heights", "cut_y"))
    pts = [tuple(float(v) for v in row) for row in e["X"]]
    roles = ("primary", "secondary", "highlight", "tertiary")
    sc_marks = tuple(Marker(f"pt{i}", pt, role=roles[e["labels"][i] % len(roles)], label=str(i)) for i, pt in enumerate(pts))
    sc_view = PlotView(
        title=f"Clusters after cutting tree at k = {p['k']}",
        x_range=padded_range([pt[0] for pt in pts], 0.2), y_range=padded_range([pt[1] for pt in pts], 0.2),
        equal_aspect=True, x_label="x1", y_label="x2", markers=sc_marks,
        beats=(Beat(f"Labels from cutting the {p['linkage']} dendrogram into {p['k']} connected branches.",
                    show=tuple(m.id for m in sc_marks)),),
        evidence=("labels",))
    return Teaching(
        hook="What if you want a full hierarchy of clusterings at every scale instead of committing to one k upfront?",
        intuition="Agglomerative clustering merges the closest pair of clusters one by one into a dendrogram tree; any horizontal cut gives k clusters.",
        steps=(Step("start with n clusters of size 1", "Bottom-up hierarchy."),
               Step("merge pair minimizing linkage distance (single/complete/average)", "Lance-Williams updates distances."),
               Step("cut dendrogram at chosen height to obtain k clusters", "No need to rerun for new k.")),
        visuals=(dend_view, sc_view),
        takeaway="Hierarchical clustering builds a nested merge tree whose horizontal cuts yield clusterings at any chosen k.",
        misconception=("single, complete and average linkage always produce the same clusters",
                       "single linkage chains elongated clusters while complete linkage favors compact balls"),
        result_lines=(f"merge range: {fmt(e['h_min'], 3)} to {fmt(e['h_max'], 3)}", f"horizontal cut height = {fmt(e['cut_y'], 3)}"),
        practice=(Practice(f"For {e['n_pts']} leaves, how many merges complete the full dendrogram?", str(e["n_pts"] - 1),
                           "Each merge lowers cluster count by 1 from n to 1."),),
        application="Phylogenetic evolutionary trees, taxonomy discovery and document topic trees.")


HIERARCHICAL = Capability(
    id="ml.unsupervised.hierarchical_clustering", domain="ai_ml", category=CAT,
    title="Hierarchical clustering and dendrograms",
    summary="Build bottom-up agglomerative trees across linkage rules and inspect horizontal cuts.",
    objectives=("Compare single, complete and average linkage", "Read merge heights on a dendrogram", "Cut the tree into k clusters"),
    topics=("Hierarchical clustering",),
    params=(p_choice("linkage", "average", ("single", "complete", "average"), "Linkage rule"),
            p_int("k", 3, 2, 4, "Number of cut clusters k"),
            p_int("seed", 2, 0, 9999, "Random seed")),
    examples=({}, {"linkage": "single", "k": 3, "seed": 5}, {"linkage": "complete", "k": 2, "seed": 8}),
    invalid_examples=({"linkage": "ward"}, {"k": 1}),
    assumptions=("Euclidean pairwise point distances on 9 points",),
    limitations=("9 leaves for clean dendrogram readability",),
    compute=_hier_compute, oracle=_hier_oracle, teach=_hier_teach,
    oracle_method="Independent pairwise brute-force linkage scan and monotonicity check",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.unsupervised.kmeans_clustering",), visual_family="plot")


# ============================================================================ DBSCAN


def _db_compute(p):
    # Inner dense ring + outer arc + two isolated outliers
    th_in = np.linspace(0.0, 2 * math.pi, 9)[:-1]
    th_out = np.linspace(0.0, math.pi, 7)
    X = np.vstack([
        np.column_stack([0.45 * np.cos(th_in), 0.45 * np.sin(th_in)]),
        np.column_stack([2.0 * np.cos(th_out), 2.0 * np.sin(th_out)]),
        np.array([[0.0, -2.1], [-2.2, -1.6]]),
    ])
    res = cl.dbscan(X, eps=p["eps"], min_samples=p["min_samples"])
    noise_idx = [i for i, k in enumerate(res["kind"]) if k == "noise"]
    core_idx = [i for i, k in enumerate(res["kind"]) if k == "core"]
    border_idx = [i for i, k in enumerate(res["kind"]) if k == "border"]
    return {"X": X, "eps": p["eps"], "min_samples": p["min_samples"],
            "labels": res["labels"].tolist(), "kind": res["kind"], "core": res["core"].tolist(),
            "n_clusters": res["n_clusters"], "nbr_counts": res["neighbor_counts"].tolist(),
            "n_core": len(core_idx), "n_border": len(border_idx), "n_noise": len(noise_idx),
            "sample_core": core_idx[0] if core_idx else 0, "sample_noise": noise_idx[0] if noise_idx else len(X) - 1}


def _db_oracle(p, e):
    brute_core = ref.brute_dbscan_core(e["X"], p["eps"], p["min_samples"])
    lbl = e["labels"]
    nbr = e["nbr_counts"]
    noise_ok = all((nbr[i] < p["min_samples"]) for i, y in enumerate(lbl) if y == -1)
    return [holds("core_points_match", e["core"] == brute_core,
                  f"{e['n_core']} core points verified", "brute-force eps-neighborhood count"),
            holds("noise_below_min_samples", noise_ok,
                  f"all {e['n_noise']} noise points have neighbor count below min_samples", "DBSCAN density invariant")]


def _db_teach(p, e):
    pts = [tuple(float(v) for v in row) for row in e["X"]]
    role_map = {"core": "highlight", "border": "secondary", "noise": "danger"}
    marks = tuple(Marker(f"p{i}", pt, role=role_map[e["kind"][i]]) for i, pt in enumerate(pts))
    cx, cy = pts[e["sample_core"]]
    nx, ny = pts[e["sample_noise"]]
    c_circ = Curve("ceps", parametric=f"{cx!r} + {p['eps']!r}*cos(t); {cy!r} + {p['eps']!r}*sin(t)",
                   t_range=(0.0, 2 * math.pi), role="highlight", label=f"eps={fmt(p['eps'])}")
    n_circ = Curve("neps", parametric=f"{nx!r} + {p['eps']!r}*cos(t); {ny!r} + {p['eps']!r}*sin(t)",
                   t_range=(0.0, 2 * math.pi), role="danger", label="sparse eps-ball")
    view = PlotView(
        title=f"DBSCAN (eps = {fmt(p['eps'])}, min_samples = {p['min_samples']})",
        x_range=(-3.2, 3.2), y_range=(-3.0, 3.0), equal_aspect=True, x_label="x1", y_label="x2",
        curves=(c_circ, n_circ), markers=marks,
        beats=(Beat(f"Check every eps-ball of radius {fmt(p['eps'])}: points with at least {p['min_samples']} neighbors (like the highlighted circle) are core points.",
                    show=tuple(m.id for m in marks) + ("ceps",), step=f"{e['n_core']} core, {e['n_border']} border"),
               Beat(f"Density-reachable core points chain into {e['n_clusters']} non-spherical clusters, leaving {e['n_noise']} sparse outlier(s) labeled noise.",
                    show=("neps",), step=f"clusters = {e['n_clusters']}, noise = {e['n_noise']}")),
        panel_title="Density neighborhoods", evidence=("n_core", "n_border", "n_noise", "n_clusters"))
    return Teaching(
        hook="How can a clustering algorithm separate a ring inside a crescent and flag stray outliers without ever specifying k?",
        intuition="DBSCAN defines clusters as dense neighborhoods connected by overlapping eps-balls; anything stranded in low density becomes noise.",
        steps=(Step("core point: at least min_samples neighbors inside radius eps", "Forms cluster interior."),
               Step("border point: within eps of a core point, fewer than min_samples itself", "Attaches to cluster edge."),
               Step("noise (label -1): neither core nor reachable from core", "Automatic outlier rejection.")),
        visuals=(view,),
        takeaway="DBSCAN discovers arbitrary cluster shapes from density thresholds (eps, min_samples) and isolates outliers as noise.",
        misconception=("DBSCAN requires knowing the number of clusters k beforehand",
                       "the number of clusters emerges naturally from how many dense islands connect"),
        result_lines=(f"clusters found: {e['n_clusters']} (core {e['n_core']}, border {e['n_border']}, noise {e['n_noise']})",),
        practice=(Practice("What condition defines a core point in DBSCAN?", "at least min_samples neighbors in eps",
                           "Count neighbors including the point itself within distance eps."),),
        application="LiDAR point-cloud segmentation, GPS hotspot discovery and anomaly-tolerant spatial clustering.")


DBSCAN = Capability(
    id="ml.unsupervised.dbscan_clustering", domain="ai_ml", category=CAT,
    title="DBSCAN density-based clustering",
    summary="Separate non-convex shapes and detect noise points via eps-neighborhood core density.",
    objectives=("Classify core, border and noise points", "Grow density-connected non-convex clusters",
                "Reject isolated points without setting k"),
    topics=("DBSCAN",),
    params=(p_float("eps", 1.0, 0.45, 1.5, "Neighborhood radius eps"),
            p_int("min_samples", 3, 2, 5, "Minimum neighbors in eps-ball")),
    examples=({}, {"eps": 1.15, "min_samples": 3}, {"eps": 0.65, "min_samples": 4}),
    invalid_examples=({"eps": 0.0}, {"min_samples": 1}),
    assumptions=("Dense ring + arc + two outliers",),
    limitations=("Fixed 17-point synthetic geometry to illustrate core vs border vs noise",),
    compute=_db_compute, oracle=_db_oracle, teach=_db_teach,
    oracle_method="Brute-force pairwise distance neighbor counting for core and noise sets",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.unsupervised.kmeans_clustering",), visual_family="plot")


# ============================================================================ GMM & EM


def _gmm_compute(p):
    gen = np.random.default_rng(p["seed"])
    c0 = gen.normal(0.0, 1.0, (12, 2)) @ np.array([[0.7, 0.2], [0.0, 0.25]]) + np.array([-1.4, -0.4])
    c1 = gen.normal(0.0, 1.0, (12, 2)) @ np.array([[0.5, -0.35], [0.1, 0.45]]) + np.array([1.3, 0.6])
    X = np.vstack([c0, c1])
    res = cl.gmm_em(X, p["k"], seed=p["seed"], max_iter=40, reg_covar=1e-4)
    lls = [float(h["log_likelihood"]) for h in res["history"]]
    ellipses = [cl.covariance_ellipse(res["means"][j], res["covariances"][j], radius=1.5).tolist()
                for j in range(p["k"])]
    return {"X": X, "weights": res["weights"].tolist(), "means": res["means"].tolist(),
            "covs": res["covariances"].tolist(), "labels": res["labels"].tolist(),
            "ll_start": lls[0], "ll_end": lls[-1], "lls": lls, "ellipses": ellipses,
            "iterations": res["iterations"], "resp0": res["responsibilities"][0].tolist()}


def _gmm_oracle(p, e):
    ll_mp = ref.mp_gmm_log_likelihood(e["X"], e["weights"], e["means"], e["covs"])
    return [close("log_likelihood_mpmath", e["ll_end"], ll_mp, tol=1e-7, method="mpmath MVN mixture log-likelihood"),
            holds("em_monotone_ascent", ref.is_non_decreasing(e["lls"], tol=1e-7),
                  f"LL {e['ll_start']:.3f} -> {e['ll_end']:.3f}", "EM lower-bound ascent"),
            close("weights_sum_to_one", sum(e["weights"]), 1.0, tol=1e-9, method="sum(pi_j) = 1")]


def _gmm_teach(p, e):
    pts = [tuple(float(v) for v in row) for row in e["X"]]
    marks = tuple(Marker(f"x{i}", pt, role="primary" if e["labels"][i] == 0 else "secondary")
                  for i, pt in enumerate(pts))
    ell = tuple(Curve(f"el{j}", points=tuple(tuple(pt) for pt in e["ellipses"][j]),
                      role="highlight" if j == 0 else "secondary", label=f"w={fmt(e['weights'][j], 2)}")
                for j in range(p["k"]))
    mu_marks = tuple(Marker(f"mu{j}", tuple(float(v) for v in e["means"][j]),
                            role="highlight" if j == 0 else "secondary", style="cross")
                     for j in range(p["k"]))
    view = PlotView(
        title=f"Gaussian mixture model via EM (k = {p['k']})",
        x_range=padded_range([pt[0] for pt in pts], 0.35),
        y_range=padded_range([pt[1] for pt in pts], 0.35), equal_aspect=True,
        x_label="x1", y_label="x2", curves=ell, markers=marks + mu_marks,
        beats=(Beat(f"E-step assigns soft probabilities (e.g. point 0 gets responsibility {fmt(e['resp0'][0], 3)}) under current Gaussians.",
                    show=tuple(m.id for m in marks), step=f"LL start = {fmt(e['ll_start'], 3)}"),
               Beat(f"M-step updates means, full covariance ellipses and mixing weights over {e['iterations']} EM rounds, climbing to LL = {fmt(e['ll_end'], 3)}.",
                    show=tuple(c.id for c in ell) + tuple(m.id for m in mu_marks), step=f"LL end = {fmt(e['ll_end'], 3)}")),
        panel_title="EM ellipsoids", evidence=("ll_start", "ll_end", "weights", "resp0"))
    iters = list(range(len(e["lls"])))
    ll_view = PlotView(
        title="Log-likelihood ascent across EM steps", x_range=(0.0, float(max(1, len(iters) - 1))),
        y_range=padded_range(e["lls"], 0.1), x_label="EM iteration", y_label="log-likelihood",
        curves=(Curve("ll", points=tuple((float(t), float(v)) for t, v in zip(iters, e["lls"])), role="highlight", label="log P(X)"),),
        beats=(Beat("Each E-step and M-step pair strictly lifts or holds log-likelihood until convergence."),),
        evidence=("lls",))
    return Teaching(
        hook="k-means draws rigid round spheres around clusters. What if your clouds are tilted overlapping ellipses?",
        intuition="A Gaussian mixture models soft ellipses with covariance matrices; Expectation-Maximization iterates soft responsibilities (E-step) and weighted Gaussian fits (M-step).",
        steps=(Step("model: p(x) = sum_j pi_j N(x | mu_j, Sigma_j)", "Weighted sum of multivariate Gaussians."),
               Step("E-step: gamma_ij = P(component j | x_i)", "Posterior responsibility of each component."),
               Step("M-step: update pi_j, mu_j, Sigma_j weighted by gamma_ij", "Guaranteed non-decreasing log-likelihood.")),
        visuals=(view, ll_view),
        takeaway="GMMs generalize k-means to soft elliptical covariances fitted monotonically by Expectation-Maximization.",
        misconception=("GMMs require hard 0/1 cluster labels during fitting",
                       "EM uses fractional responsibilities between 0 and 1 to fit overlapping clusters"),
        result_lines=(f"log-likelihood: {fmt(e['ll_start'], 3)} → {fmt(e['ll_end'], 3)} ({e['iterations']} iters)",
                      f"mixing weights = ({', '.join(fmt(w, 3) for w in e['weights'])})"),
        practice=(Practice("In an E-step, what do a single point's responsibilities across all k components sum to?", "1",
                           "Responsibilities form a posterior probability distribution over components."),),
        application="Speaker identification, background subtraction, density estimation and semi-supervised clustering.")


GMM_EM = Capability(
    id="ml.unsupervised.gmm_and_em", domain="ai_ml", category=CAT,
    title="Gaussian mixture models and Expectation-Maximization",
    summary="Fit soft elliptical Gaussian mixtures with EM and verify monotone log-likelihood ascent.",
    objectives=("Represent soft cluster ownership via responsibilities", "Update weighted means and covariances in M-step",
                "Verify EM log-likelihood monotonicity"),
    topics=("Gaussian mixture models", "Expectation-maximization"),
    params=(p_int("k", 2, 2, 3, "Mixture components k"),
            p_int("seed", 3, 0, 9999, "Random seed")),
    examples=({}, {"k": 3, "seed": 5}, {"k": 2, "seed": 11}),
    invalid_examples=({"k": 1}, {"k": 7}),
    assumptions=("Two skewed elliptical synthetic point clouds (24 samples total)",),
    limitations=("2D geometry with tiny covariance ridge 1e-4",),
    compute=_gmm_compute, oracle=_gmm_oracle, teach=_gmm_teach,
    oracle_method="mpmath multivariate normal mixture density log-likelihood and ascent check",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.unsupervised.kmeans_clustering",), visual_family="plot")


# ============================================================================ PCA, SVD & dimensionality reduction


def _pca_compute(p):
    gen = np.random.default_rng(p["seed"])
    z = gen.normal(0.0, 1.0, (12, 2))
    th = math.radians(p["angle_deg"])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    X = z @ np.diag([2.0, p["minor_sd"]]) @ R.T
    res = cl.pca(X, n_components=1)
    Xc = X - res["mean"]
    svd_Xc = la.svd(Xc / math.sqrt(X.shape[0] - 1))
    s_vars = (np.asarray(svd_Xc.S) ** 2).tolist()
    v0 = res["components"][0]
    v1 = -np.array([-v0[1], v0[0]])
    return {"X": X, "mean": res["mean"].tolist(), "comp": v0.tolist(), "ortho": v1.tolist(),
            "variances": res["all_variances"].tolist(), "svd_vars": s_vars,
            "ratios": res["explained_variance_ratio"].tolist(),
            "var1_ratio": float(res["explained_variance_ratio"][0]),
            "recon": res["reconstruction"].tolist(), "mse": res["reconstruction_mse"],
            "total_var": float(sum(res["all_variances"]))}


def _pca_oracle(p, e):
    ref_p = ref.exact_pca_2d(e["X"])
    dot = abs(float(np.dot(e["comp"], ref_p["top_direction"])))
    return [all_close("variances_match_exact", e["variances"], ref_p["eigenvalues"], tol=1e-8, method="analytic 2x2 eigenvalues"),
            close("pc1_direction_matches", dot, 1.0, tol=1e-8, method="top eigenvector alignment"),
            all_close("svd_equals_cov_eigen", e["svd_vars"], e["variances"], tol=1e-9, method="S^2 of X_centered / sqrt(n-1)"),
            close("mse_from_discarded_pc", e["mse"], e["variances"][1] * (11.0 / 12.0), tol=1e-9,
                  method="mean squared orthogonal residual equals (n-1)/n * lam2")]


def _pca_teach(p, e):
    pts = [tuple(float(v) for v in row) for row in e["X"]]
    rec = [tuple(float(v) for v in row) for row in e["recon"]]
    mx, my = e["mean"]
    v0, v1 = e["comp"], e["ortho"]
    s0 = 2.4 * math.sqrt(max(e["variances"][0], 1e-6))
    s1 = 2.4 * math.sqrt(max(e["variances"][1], 1e-6))
    marks = tuple(Marker(f"x{i}", pt, role="primary") for i, pt in enumerate(pts))
    pmarks = tuple(Marker(f"r{i}", pt, role="highlight") for i, pt in enumerate(rec))
    drops = tuple(Segment(f"d{i}", pt, rp, role="tertiary", arrow=False, dashed=True)
                  for i, (pt, rp) in enumerate(zip(pts, rec)))
    pc1_seg = Segment("pc1", (mx - s0 * v0[0], my - s0 * v0[1]), (mx + s0 * v0[0], my + s0 * v0[1]),
                      role="highlight", arrow=True, label=f"PC1 ({fmt(100 * e['var1_ratio'], 1)}%)")
    pc2_seg = Segment("pc2", (mx - s1 * v1[0], my - s1 * v1[1]), (mx + s1 * v1[0], my + s1 * v1[1]),
                      role="secondary", arrow=True, label="PC2")
    all_x = [pt[0] for pt in pts] + [mx - s0 * v0[0], mx + s0 * v0[0]]
    all_y = [pt[1] for pt in pts] + [my - s0 * v0[1], my + s0 * v0[1]]
    view = PlotView(
        title="PCA projects onto the direction of maximum variance",
        x_range=padded_range(all_x, 0.15), y_range=padded_range(all_y, 0.15), equal_aspect=True,
        x_label="x1", y_label="x2", markers=marks + pmarks, segments=drops + (pc1_seg, pc2_seg),
        beats=(Beat(f"Point cloud has total variance {fmt(e['total_var'], 3)}; SVD finds orthogonal axes PC1 and PC2.",
                    show=tuple(m.id for m in marks) + ("pc1", "pc2"), step=f"PC1 captures {fmt(100 * e['var1_ratio'], 1)}% variance"),
               Beat(f"Dropping points perpendicularly onto PC1 yields 1D projections with reconstruction MSE = {fmt(e['mse'], 4)}.",
                    show=tuple(d.id for d in drops) + tuple(m.id for m in pmarks), step=f"MSE = {fmt(e['mse'], 4)}")),
        panel_title="PCA & SVD", evidence=("variances", "var1_ratio", "mse", "total_var"))
    bars = BarsView(
        title="Variance explained by principal component",
        values=tuple(v / e["total_var"] for v in e["variances"]), labels=("PC1", "PC2"), normalized=True,
        beats=(Beat("PC1 maximizes retained variance and equivalently minimizes squared orthogonal projection error."),),
        evidence=("variances",))
    return Teaching(
        hook="Why does the direction of widest cloud spread simultaneously give the smallest perpendicular projection error?",
        intuition="By Pythagoras, distance from the mean squared splits into projected variance along the line plus squared distance to the line—maximizing one minimizes the other.",
        steps=(Step("center data Xc = X - mean", "Covariance matrix C = Xc^T Xc / (n - 1)."),
               Step("SVD: Xc = U S V^T -> principal axes are rows of V^T", "Singular values squared equal eigenvalues times (n-1)."),
               Step("keep top k axes: projection Z = Xc V_k, MSE from discarded eigenvalues", "Optimal rank-k approximation.")),
        visuals=(view, bars),
        takeaway="PCA uses SVD of centered data to align axes with maximum variance, minimizing k-dimensional reconstruction error.",
        misconception=("PCA projects vertically like linear regression",
                       "OLS minimizes vertical y-residuals; PCA minimizes perpendicular distance"),
        result_lines=(f"variances: PC1={fmt(e['variances'][0], 3)} ({fmt(100 * e['var1_ratio'], 1)}%), PC2={fmt(e['variances'][1], 3)}",
                      f"1D reconstruction MSE = {fmt(e['mse'], 4)}"),
        practice=(Practice("How are singular values of X_centered related to covariance eigenvalues?", "lambda = s^2 / (n - 1)",
                           "Because covariance is X_c^T X_c / (n - 1)."),),
        application="Eigenfaces, word embedding compression, gene expression visualization and noise filtering.")


PCA_SVD = Capability(
    id="ml.unsupervised.pca_and_svd_reduction", domain="ai_ml", category=CAT,
    title="PCA, SVD and linear dimensionality reduction",
    summary="Compute principal axes via SVD, visualize perpendicular projections and verify Pythagoras variance optimality.",
    objectives=("Connect covariance eigenvectors to data-matrix SVD", "Project points orthogonally onto PC1",
                "Verify variance retained vs reconstruction error"),
    topics=("Principal component analysis", "Singular value decomposition (ML)", "Dimensionality reduction"),
    params=(p_float("angle_deg", 35.0, -75.0, 75.0, "Major-axis orientation (degrees)"),
            p_float("minor_sd", 0.4, 0.15, 1.2, "Minor-axis standard deviation"),
            p_int("seed", 1, 0, 9999, "Random seed")),
    examples=({}, {"angle_deg": -50.0, "minor_sd": 0.25, "seed": 4}, {"angle_deg": 10.0, "minor_sd": 0.9, "seed": 9}),
    invalid_examples=({"angle_deg": 120.0}, {"minor_sd": 0.05}),
    assumptions=("12 centered bivariate samples along rotated axes",),
    limitations=("2D-to-1D projection so perpendicular residuals are directly visible",),
    compute=_pca_compute, oracle=_pca_oracle, teach=_pca_teach,
    oracle_method="Exact 2x2 closed-form covariance eigendecomposition and SVD singular-value match",
    result_kind="exact", difficulty="intermediate", visual_family="plot")


# ============================================================================ anomaly detection


def _anom_compute(p):
    gen = np.random.default_rng(p["seed"])
    base = gen.normal(0.0, 1.0, (20, 2)) @ np.array([[1.1, 0.8], [0.8, 1.1]])
    outlier = np.array([[p["off_diag"], -p["off_diag"]]])
    X = np.vstack([base, outlier])
    z = cl.zscore_anomalies(X, threshold=p["threshold"])
    mah = cl.mahalanobis_anomalies(X, threshold=p["threshold"])
    ell = cl.covariance_ellipse(mah["mean"], mah["covariance"], radius=p["threshold"])
    return {"X": X, "outlier": outlier[0].tolist(), "threshold": p["threshold"],
            "z_scores": z["score"].tolist(), "m_scores": mah["score"].tolist(),
            "z_last": float(z["score"][-1]), "m_last": float(mah["score"][-1]),
            "z_flag": bool(z["flags"][-1]), "m_flag": bool(mah["flags"][-1]),
            "ellipse": ell.tolist(), "cov": mah["covariance"].tolist(), "mean": mah["mean"].tolist(),
            "n_mah_flags": int(len(mah["anomalies"])), "n_z_flags": int(len(z["anomalies"]))}


def _anom_oracle(p, e):
    X = np.asarray(e["X"], dtype=float)
    mu = np.asarray(e["mean"], dtype=float)
    S = np.asarray(e["cov"], dtype=float)
    diff = X[-1] - mu
    m_manual = math.sqrt(float(diff @ np.linalg.solve(S, diff)))
    return [close("mahalanobis_matches_inverse", e["m_last"], m_manual, tol=1e-9, method="sqrt((x-mu)^T S^-1 (x-mu))"),
            holds("mahalanobis_exceeds_z_off_diag", e["m_last"] >= e["z_last"] - 1e-9,
                  f"Mahalanobis {e['m_last']:.3f} vs marginal max |z| {e['z_last']:.3f}", "covariance ellipse sensitivity"),
            holds("flag_threshold_consistent", e["m_flag"] == (e["m_last"] > p["threshold"]),
                  "flag matches score vs threshold", "threshold classification")]


def _anom_teach(p, e):
    pts = [tuple(float(v) for v in row) for row in e["X"]]
    marks = tuple(Marker(f"p{i}", pt, role="danger" if i == len(pts) - 1 else "primary",
                         label="test pt" if i == len(pts) - 1 else "")
                  for i, pt in enumerate(pts))
    ell = Curve("ell", points=tuple(tuple(pt) for pt in e["ellipse"]), role="highlight",
                label=f"Mahalanobis r={fmt(p['threshold'])}")
    all_x = [pt[0] for pt in pts] + [pt[0] for pt in e["ellipse"]]
    all_y = [pt[1] for pt in pts] + [pt[1] for pt in e["ellipse"]]
    view = PlotView(
        title=f"Correlated anomaly detection (threshold = {fmt(p['threshold'])})",
        x_range=padded_range(all_x, 0.2), y_range=padded_range(all_y, 0.2), equal_aspect=True,
        x_label="x1", y_label="x2", curves=(ell,), markers=marks,
        beats=(Beat(f"Positively correlated cloud has test point {tuple(round(v, 2) for v in e['outlier'])}; marginal max |z| is only {fmt(e['z_last'], 3)} (flag={e['z_flag']}).",
                    show=tuple(m.id for m in marks), step=f"marginal z = {fmt(e['z_last'], 3)}"),
               Beat(f"The Mahalanobis threshold ellipse tightly hugs the diagonal, scoring that off-diagonal point at {fmt(e['m_last'], 3)} (flag={e['m_flag']}).",
                    show=("ell",), step=f"Mahalanobis = {fmt(e['m_last'], 3)}")),
        panel_title="Mahalanobis vs z-score", evidence=("z_last", "m_last", "z_flag", "m_flag"))
    return Teaching(
        hook="A sensor reading looks completely normal on both dials separately, yet the machine is failing. Why?",
        intuition="Each feature stays inside its individual bell curve, but breaking the joint correlation jumps straight outside the tilted Mahalanobis ellipse.",
        steps=(Step("z-score: |x_j - mu_j| / sigma_j ignores cross-feature correlation", "Axis-aligned rectangle."),
               Step("Mahalanobis: d(x) = sqrt((x - mu)^T S^(-1) (x - mu))", "Whitens data using full covariance S."),
               Step("flag anomaly whenever d(x) exceeds threshold tau", "Matches contours of a fitted Gaussian.")),
        visuals=(view,),
        takeaway="Mahalanobis distance respects feature correlations via S^-1, catching off-correlation anomalies missed by marginal z-scores.",
        misconception=("if every feature has small individual z-score, the point cannot be an outlier",
                       "correlated variables can pass marginal checks yet violate the joint pattern"),
        result_lines=(f"marginal max |z| = {fmt(e['z_last'], 3)} (flag={e['z_flag']})",
                      f"Mahalanobis distance = {fmt(e['m_last'], 3)} (flag={e['m_flag']})"),
        practice=(Practice("What matrix turns Euclidean distance into Mahalanobis distance?", "inverse covariance S^-1",
                           "Divide squared differences by directions of covariance."),),
        application="Fraud detection, industrial vibration monitoring, network intrusion alerts.")


ANOMALY_DETECTION = Capability(
    id="ml.unsupervised.anomaly_detection", domain="ai_ml", category=CAT,
    title="Anomaly detection: z-scores vs Mahalanobis distance",
    summary="Contrast coordinate-wise z-scores with covariance-aware Mahalanobis distance on correlated data.",
    objectives=("Compute marginal z-scores", "Compute Mahalanobis distance via S^-1",
                "Catch off-correlation outliers missed by z-scores"),
    topics=("Anomaly detection",),
    params=(p_float("off_diag", 1.5, 0.8, 2.5, "Off-diagonal test point (+c, -c)"),
            p_float("threshold", 2.8, 2.0, 4.0, "Anomaly threshold"),
            p_int("seed", 6, 0, 9999, "Random seed")),
    examples=({}, {"off_diag": 1.8, "threshold": 2.5, "seed": 2}, {"off_diag": 0.9, "threshold": 3.0, "seed": 9}),
    invalid_examples=({"threshold": 0.0}, {"off_diag": 5.0}),
    assumptions=("Correlated 2D normal inliers plus one test point",),
    limitations=("Small 21-point dataset for visual clarity",),
    compute=_anom_compute, oracle=_anom_oracle, teach=_anom_teach,
    oracle_method="Exact linear solve inverse covariance Mahalanobis quadratic form",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.unsupervised.pca_and_svd_reduction",), visual_family="plot")


# ============================================================================ t-SNE


def _tsne_compute(p):
    gen = np.random.default_rng(p["seed"])
    # 12 points in R^3 forming 3 distinct clusters
    centers = np.array([[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])
    X = np.vstack([c + gen.normal(0.0, 0.25, (4, 3)) for c in centers])
    aff = cl.tsne_affinities(X, perplexity=p["perplexity"])
    res = cl.tsne(X, n_components=2, perplexity=p["perplexity"], n_iter=200,
                  early_exaggeration=4.0, exaggeration_iters=60, record_every=40, seed=p["seed"])
    P = aff["P"]
    Y = res["embedding"]
    kl_end, grad_y = cl.tsne_kl_and_gradient(P, Y)
    grad_fd = seq_ref.central_difference(lambda y_flat: cl.tsne_kl_and_gradient(P, y_flat.reshape(Y.shape))[0],
                                         Y.reshape(-1), h=1e-5).reshape(Y.shape)
    ent_perp = [float(math.exp(-sum(pv * math.log(pv) for pv in row if pv > 0))) for row in aff["conditional"]]
    frames = [[[float(v) for v in pt] for pt in fr] for fr in res["frames"]]
    return {"X": X, "P_sum": float(P.sum()), "P_sym_err": float(np.max(np.abs(P - P.T))),
            "mean_perp": float(np.mean(ent_perp)), "frames": frames, "iters": res["iterations"],
            "kls": [float(v) for v in res["kl"]], "kl_start": float(res["kl"][0]), "kl_end": float(kl_end),
            "grad_err": float(np.max(np.abs(grad_y - grad_fd))), "n_pts": int(X.shape[0])}


def _tsne_oracle(p, e):
    return [close("perplexity_bisection_match", e["mean_perp"], p["perplexity"], tol=1e-5,
                  method="exp(Shannon entropy) matches target perplexity"),
            close("p_distribution_normalized", e["P_sum"], 1.0, tol=1e-9, method="sum(P_ij) = 1"),
            close("p_symmetric", e["P_sym_err"], 0.0, tol=1e-10, method="max |P - P^T|"),
            holds("kl_gradient_matches_fd", e["grad_err"] < 1e-4,
                  f"max gradient diff = {e['grad_err']:.2e}", "central-difference KL gradient"),
            holds("kl_reduced", e["kl_end"] <= e["kl_start"] + 1e-6,
                  f"KL {e['kl_start']:.3f} -> {e['kl_end']:.3f}", "KL optimization descent")]


def _tsne_teach(p, e):
    n_pts = e["n_pts"]
    roles = ("primary", "secondary", "highlight")
    movers = tuple(
        Mover(f"m{i}", tuple((float(t), tuple(fr[i])) for t, fr in zip(e["iters"], e["frames"])),
              role=roles[i // 4])
        for i in range(n_pts))
    all_x = [pt[0] for fr in e["frames"] for pt in fr]
    all_y = [pt[1] for fr in e["frames"] for pt in fr]
    last_f = len(e["frames"]) - 1
    emb_view = PlotView(
        title=f"t-SNE 2D embedding from 3D clusters (perplexity = {fmt(p['perplexity'], 1)})",
        x_range=padded_range(all_x, 0.2), y_range=padded_range(all_y, 0.2), equal_aspect=True,
        x_label="y1", y_label="y2", movers=movers,
        beats=(Beat(f"Compute Gaussian neighbor affinities in 3D matching perplexity {fmt(p['perplexity'], 1)}.",
                    show=tuple(mv.id for mv in movers), step=f"KL start = {fmt(e['kl_start'], 3)}"),
               Beat(f"Minimize KL(P || Q) using heavy-tailed Student-t affinities in 2D; three clusters pull apart as KL drops to {fmt(e['kl_end'], 4)}.",
                    animate=("m0", 0, last_f),
                    step=f"KL end = {fmt(e['kl_end'], 4)}")),
        panel_title="Student-t embedding", evidence=("kl_start", "kl_end", "mean_perp"))
    kl_view = PlotView(
        title="t-SNE KL(P || Q) divergence trajectory",
        x_range=(float(e["iters"][0]), float(e["iters"][-1])), y_range=padded_range(e["kls"] + [0.0], 0.1),
        x_label="iteration", y_label="KL(P || Q)",
        curves=(Curve("kl", points=tuple((float(it), float(k)) for it, k in zip(e["iters"], e["kls"])), role="highlight", label="KL"),),
        beats=(Beat("Early exaggeration lets clusters find global pockets before fine-tuning local neighbors."),),
        evidence=("kls",))
    return Teaching(
        hook="How do you flatten high-dimensional clusters onto a 2D sheet without squishing distant groups into a crowded blob at the origin?",
        intuition="t-SNE matches neighbor probabilities using Gaussians in high dimension and a heavy-tailed Student-t kernel in 2D so crowded pairs repel gently.",
        steps=(Step("fit high-D Gaussian precisions so exp(H(P_i)) = perplexity", "Adaptive local scale."),
               Step("model 2D similarity by Student-t: q_ij proportional to 1/(1 + ||y_i - y_j||^2)", "Heavy tails cure crowding."),
               Step("descend KL(P || Q) via exact gradient", "Preserves local neighborhoods faithfully.")),
        visuals=(emb_view, kl_view),
        takeaway="t-SNE preserves local neighborhood probabilities by minimizing KL(P || Q) between Gaussian and Student-t kernels.",
        misconception=("cluster sizes and between-cluster distances in t-SNE are exact geometric distances",
                       "t-SNE preserves local neighbor probabilities; far gaps and sizes depend on perplexity"),
        result_lines=(f"KL(P || Q): {fmt(e['kl_start'], 3)} → {fmt(e['kl_end'], 4)}",
                      f"mean achieved perplexity = {fmt(e['mean_perp'], 2)}"),
        practice=(Practice("Why does t-SNE use a Student-t kernel in 2D instead of a Gaussian?", "heavy tails prevent crowding",
                           "Longer 2D tails let moderate distances expand into the plane."),),
        application="Single-cell transcriptomics plots, embedding visualization and cluster inspection.")


TSNE = Capability(
    id="ml.unsupervised.tsne_visualization", domain="ai_ml", category=CAT,
    title="t-SNE manifold visualization",
    summary="Embed 3D clusters into 2D by bisection perplexity matching and Student-t KL gradient descent.",
    objectives=("Interpret perplexity via neighbor entropy", "Compare Gaussian P vs Student-t Q",
                "Track KL(P || Q) descent across optimization"),
    topics=("t-SNE fundamentals",),
    params=(p_float("perplexity", 3.0, 1.5, 3.6, "Target perplexity"),
            p_int("seed", 1, 0, 9999, "Random seed")),
    examples=({}, {"perplexity": 2.0, "seed": 4}, {"perplexity": 3.5, "seed": 8}),
    invalid_examples=({"perplexity": 0.5}, {"perplexity": 8.0}),
    assumptions=("12 points in 3 separated R^3 clusters", "Exact pairwise N=12 t-SNE (no Barnes-Hut)"),
    limitations=("UMAP fundamentals is omitted because UMAP is outside studio.mathcore",),
    compute=_tsne_compute, oracle=_tsne_oracle, teach=_tsne_teach,
    oracle_method="Bisection perplexity check and central-difference KL gradient verification",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("ml.unsupervised.pca_and_svd_reduction",), visual_family="plot")


CAPABILITIES = (
    KMEANS, HIERARCHICAL, DBSCAN, GMM_EM, PCA_SVD, ANOMALY_DETECTION, TSNE,
)
