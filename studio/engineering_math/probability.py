"""Probability and statistics capabilities: thin teaching layers over ``studio.mathcore.probability``.

No distribution or inference algorithm is implemented here. ``compute`` calls
``studio.mathcore.probability``, ``oracle`` verifies against ``studio.mathcore.reference.probability_ref``
(exact Fractions, mpmath 50-digit CDFs/quantiles, brute-force enumerations, SymPy integrals) or
direct invariants, and ``teach`` turns the verified numbers into beats and visuals.
"""

from __future__ import annotations

import math

import numpy as np
import sympy as sp

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int, p_vector,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, HeatmapView, Marker, Mover, PlotView, Region, Segment, TableView, padded_range,
)
from studio.mathcore import probability as pr
from studio.mathcore.reference import probability_ref as ref

CAT = "probability_statistics"


def _series(xs, ys, max_pts: int = 81) -> tuple[tuple[float, float], ...]:
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    idx = np.unique(np.linspace(0, xs.size - 1, min(max_pts, xs.size)).round().astype(int))
    return tuple((float(xs[i]), float(ys[i])) for i in idx)


def _sub(arr, max_pts: int = 81) -> list[float]:
    a = np.asarray(arr, dtype=float)
    idx = np.unique(np.linspace(0, a.size - 1, min(max_pts, a.size)).round().astype(int))
    return a[idx].tolist()


# ============================================================================ discrete & continuous RVs, PMF/PDF/CDF


def _rv_compute(p):
    # Discrete: Binomial(n, p); Continuous: Normal(0, sigma)
    b = pr.make_distribution("binomial", n=p["n"], p=p["p"])
    ks = np.arange(0, p["n"] + 1, dtype=float)
    pmf = b.pmf(ks)
    cdf_d = b.cdf(ks)
    g = pr.make_distribution("normal", mu=0.0, sigma=p["sigma"])
    xs = np.linspace(-3.5 * p["sigma"], 3.5 * p["sigma"], 81)
    pdf = g.pdf(xs)
    cdf_c = g.cdf(xs)
    k_q = min(p["n"], max(0, round(p["n"] * p["p"])))
    return {"ks": ks.tolist(), "pmf": pmf.tolist(), "cdf_d": cdf_d.tolist(), "k_q": int(k_q),
            "pmf_k": float(pmf[k_q]), "cdf_k": float(cdf_d[k_q]),
            "xs": _sub(xs, 81), "pdf": _sub(pdf, 81), "cdf_c": _sub(cdf_c, 81),
            "x_q": p["sigma"], "cdf_at_sigma": float(g.cdf(p["sigma"]))}


def _rv_oracle(p, e):
    kq = e["k_q"]
    exact_pmf = float(ref.binomial_pmf_exact(p["n"], kq, p["p"]))
    exact_cdf = float(ref.binomial_cdf_exact(p["n"], kq, p["p"]))
    exact_norm_cdf = ref.normal_cdf_quad(1.0)
    return [close("pmf_exact", e["pmf_k"], exact_pmf, tol=1e-9, method="exact binomial Fraction"),
            close("discrete_cdf_exact", e["cdf_k"], exact_cdf, tol=1e-9, method="exact binomial CDF sum"),
            close("pmf_sums_to_one", sum(e["pmf"]), 1.0, tol=1e-9, method="sum of PMF = 1"),
            close("normal_cdf_at_1sd", e["cdf_at_sigma"], exact_norm_cdf, tol=1e-9, method="mpmath quadrature")]


def _rv_teach(p, e):
    ks = [int(k) for k in e["ks"]]
    bars = BarsView(
        title=f"Discrete Binomial({p['n']}, {fmt(p['p'], 2)}) PMF vs CDF",
        values=tuple(e["pmf"]), labels=tuple(str(k) for k in ks), normalized=True,
        frames=((0.0, tuple(e["pmf"]), (e["k_q"],)), (1.0, tuple(e["cdf_d"]), (e["k_q"],))),
        beats=(Beat(f"For a discrete random variable, each outcome k has an exact mass P(X = k); at k = {e['k_q']} it is {fmt(e['pmf_k'], 3)}.",
                    step=f"PMF({e['k_q']}) = {fmt(e['pmf_k'], 3)}"),
               Beat(f"Summing probabilities up to k gives the cumulative distribution F(k); at k = {e['k_q']}, F(k) = {fmt(e['cdf_k'], 3)}.",
                    animate=("bars", 0, 1), step=f"CDF({e['k_q']}) = {fmt(e['cdf_k'], 3)}")),
        panel_title="Discrete PMF & CDF", evidence=("pmf_k", "cdf_k"))
    xs, pdf, cdf = e["xs"], e["pdf"], e["cdf_c"]
    cont = PlotView(
        title=f"Continuous Normal(0, {fmt(p['sigma'])}) density and CDF",
        x_range=padded_range(xs, 0.04), y_range=padded_range(pdf + cdf + [0.0], 0.08),
        x_label="x", y_label="value",
        curves=(Curve("pdf", points=_series(xs, pdf), role="primary", label="PDF f(x)"),
                Curve("cdf", points=_series(xs, cdf), role="highlight", label="CDF F(x)")),
        markers=(Marker("sig", (e["x_q"], e["cdf_at_sigma"]), role="secondary", label="x=sigma"),),
        beats=(Beat("For a continuous variable, point probability is zero; probability lives in area under the PDF.",
                    show=("pdf",), step="P(a <= X <= b) = int_a^b f(x) dx"),
               Beat(f"The CDF integrates the density: at x = {fmt(e['x_q'])}, F(sigma) equals {fmt(e['cdf_at_sigma'], 4)}.",
                    show=("cdf", "sig"), step=f"F(sigma) = {fmt(e['cdf_at_sigma'], 4)}")),
        panel_title="Continuous PDF & CDF", evidence=("cdf_at_sigma", "pdf", "cdf_c"))
    return Teaching(
        hook="Why can a discrete spinner hit 3 with positive probability, while a continuous temperature hits any exact value like 7 with probability zero?",
        intuition="Discrete variables place finite probability mass on isolated points; continuous variables spread total probability 1 smoothly as area under a curve.",
        steps=(Step("discrete: p(k) = P(X = k),  sum p(k) = 1", "Probability mass function."),
               Step("continuous: f(x) >= 0,  int f(x) dx = 1", "Probability density; intervals carry area."),
               Step("CDF: F(x) = P(X <= x)", "Non-decreasing from 0 to 1 for both types.")),
        visuals=(bars, cont),
        takeaway="PMFs assign mass to discrete points, PDFs assign area to intervals, and CDFs accumulate probability up to x.",
        misconception=("the PDF value f(x) can never exceed 1",
                       "a narrow density spike can exceed 1 as long as its total integral area equals 1"),
        result_lines=(f"Binomial F({e['k_q']}) = {fmt(e['cdf_k'], 3)}",
                      f"Normal F(sigma) = {fmt(e['cdf_at_sigma'], 4)}"),
        practice=(Practice(f"What is P(X <= {e['k_q']}) for Binomial({p['n']}, {fmt(p['p'], 2)})?",
                           fmt(e["cdf_k"], 3), "Sum PMF values from 0 to k."),),
        application="Queue arrivals, sensor noise models and quantile/percentile scoring.")


DISTRIBUTIONS_PMF_PDF_CDF = Capability(
    id="em.probability_statistics.pmf_pdf_cdf", domain="engineering_math", category=CAT,
    title="Random variables, PMF, PDF and CDF",
    summary="Contrast discrete mass functions with continuous densities and trace their cumulative distributions.",
    objectives=("Distinguish discrete PMF from continuous PDF", "Compute cumulative distribution values",
                "Verify total mass/area equals 1"),
    topics=("Discrete and continuous random variables", "Probability mass and density functions",
            "Cumulative distribution functions"),
    params=(p_int("n", 8, 4, 12, "Binomial trials n"),
            p_float("p", 0.4, 0.15, 0.85, "Success probability p"),
            p_float("sigma", 1.0, 0.4, 2.5, "Normal std sigma")),
    examples=({}, {"n": 10, "p": 0.25, "sigma": 0.6}, {"n": 6, "p": 0.7, "sigma": 2.0}),
    invalid_examples=({"n": 2}, {"p": 1.2}),
    assumptions=("Binomial discrete variable and zero-mean Normal continuous variable",),
    limitations=("One discrete and one continuous family for direct comparison",),
    compute=_rv_compute, oracle=_rv_oracle, teach=_rv_teach,
    oracle_method="Exact Fraction binomial PMF/CDF and mpmath Normal CDF quadrature",
    result_kind="exact", difficulty="introductory", visual_family="bars")


# ============================================================================ expectation & variance


def _ev_compute(p):
    probs = np.array(p["probs"], dtype=float)
    probs = probs / probs.sum()
    vals = [1.0, 2.0, 3.0, 4.0]
    d = pr.make_distribution("finite_discrete", support=vals, probs=probs.tolist())
    aff = pr.affine_moments(d, p["a"], p["b"])
    return {"vals": vals, "probs": probs.tolist(), "mu": d.mean(), "var": d.variance(), "sd": d.sd(),
            "E_aff": aff["E"], "Var_aff": aff["Var"], "E_aff_dir": aff["E_direct"], "Var_aff_dir": aff["Var_direct"]}


def _ev_oracle(p, e):
    mu, var = ref.finite_moments_exact(e["vals"], e["probs"])
    a, b = p["a"], p["b"]
    return [close("mean_exact", e["mu"], float(mu), tol=1e-9, method="exact Fraction sum x p(x)"),
            close("var_exact", e["var"], float(var), tol=1e-9, method="exact Fraction E[(X - mu)^2]"),
            close("affine_expectation", e["E_aff"], a * float(mu) + b, tol=1e-9, method="a E[X] + b"),
            close("affine_variance", e["Var_aff"], a * a * float(var), tol=1e-9, method="a^2 Var(X)")]


def _ev_teach(p, e):
    bars = BarsView(
        title="Weighted outcome probabilities", values=tuple(e["probs"]),
        labels=tuple(str(int(v)) for v in e["vals"]), normalized=True,
        beats=(Beat(f"Here is a 4-sided weighted die; its balance point, the expectation E[X], is {fmt(e['mu'], 4)}.",
                    step=f"E[X] = {fmt(e['mu'], 4)}"),
               Beat(f"Spread around the mean is variance {fmt(e['var'], 4)} (standard deviation {fmt(e['sd'], 4)}).",
                    step=f"Var(X) = {fmt(e['var'], 4)}"),
               Beat(f"Rescale Y = {fmt(p['a'])}X + {fmt(p['b'])}: E[Y] becomes {fmt(e['E_aff'], 4)} and Var(Y) scales by {fmt(p['a'])} squared to {fmt(e['Var_aff'], 4)}.",
                    step=f"E[Y]={fmt(e['E_aff'], 4)}, Var(Y)={fmt(e['Var_aff'], 4)}")),
        panel_title="Moments & scaling", evidence=("mu", "var", "E_aff", "Var_aff"))
    return Teaching(
        hook="If a rigged die lands on 4 half the time, what is its average roll, and how spread out are the rolls?",
        intuition="Expectation is the center of mass of the probability weights; variance is the moment of inertia around that center.",
        steps=(Step("E[X] = sum x p(x)", "Probability-weighted average outcome."),
               Step("Var(X) = E[(X - mu)^2] = E[X^2] - (E[X])^2", "Average squared deviation from the mean."),
               Step("E[aX + b] = a E[X] + b,  Var(aX + b) = a^2 Var(X)", "Shifts move the center; scaling squares variance.")),
        visuals=(bars,),
        takeaway="Expectation measures center linearly; variance measures squared spread and scales quadratically with multipliers.",
        misconception=("variance scales linearly like the mean: Var(2X) = 2 Var(X)",
                       "doubling X doubles deviations, so squared deviations multiply by 2^2 = 4"),
        result_lines=(f"E[X] = {fmt(e['mu'], 4)}, Var(X) = {fmt(e['var'], 4)}",
                      f"E[aX+b] = {fmt(e['E_aff'], 4)}, Var(aX+b) = {fmt(e['Var_aff'], 4)}"),
        practice=(Practice(f"What is Var({fmt(p['a'])}X + {fmt(p['b'])})?", fmt(e["Var_aff"], 4),
                           "Multiply Var(X) by a^2."),),
        application="Portfolio return vs risk, temperature unit conversions and feature standardization.")


EXPECTATION_VARIANCE = Capability(
    id="em.probability_statistics.expectation_variance", domain="engineering_math", category=CAT,
    title="Expectation, variance and affine scaling",
    summary="Compute exact expectation and variance of a finite variable and verify linear/quadratic scaling.",
    objectives=("Compute E[X] and Var(X)", "Verify E[aX + b] and Var(aX + b)", "Interpret mean as center of mass"),
    topics=("Expectation", "Variance"),
    params=(p_vector("probs", [0.1, 0.2, 0.3, 0.4], 0.05, 0.8, 4, 4, "Weights on {1, 2, 3, 4} (normalized)"),
            p_float("a", 2.0, -3.0, 3.0, "Scale factor a"),
            p_float("b", 1.0, -4.0, 4.0, "Shift b")),
    examples=({}, {"probs": [0.25, 0.25, 0.25, 0.25], "a": -2.0, "b": 3.5},
              {"probs": [0.5, 0.1, 0.1, 0.3], "a": 0.5, "b": -1.0}),
    invalid_examples=({"probs": [0.1, 0.2]}, {"a": 0.0}),
    assumptions=("Finite discrete support {1, 2, 3, 4}",),
    limitations=("Weights are normalized if their sum differs from 1",),
    compute=_ev_compute, oracle=_ev_oracle, teach=_ev_teach,
    oracle_method="Exact Fraction moment summation and affine scaling laws",
    result_kind="exact", difficulty="introductory",
    cross_check=lambda p: _nz_a(p["a"]), visual_family="bars")


def _nz_a(a: float):
    if abs(a) < 0.1:
        raise ValueError("choose |a| >= 0.1")


# ============================================================================ covariance & correlation


def _cov_compute(p):
    # 2x2 joint table parameterized by correlation bias d in [-0.2, 0.2]
    d = p["tilt"]
    tab = [[0.25 + d, 0.25 - d], [0.25 - d, 0.25 + d]]
    xs, ys = [0.0, 2.0], [0.0, 3.0]
    j = pr.joint_distribution(tab, xs, ys)
    lc = pr.linear_combination_moments(tab, xs, ys, 1.0, 1.0)
    return {"table": tab, "xs": xs, "ys": ys, "cov": j["cov"],
            "corr": j["corr"] if j["corr"] is not None else 0.0,
            "var_x": j["Var_X"], "var_y": j["Var_Y"],
            "var_sum": lc["Var_direct"], "var_sum_indep": j["Var_X"] + j["Var_Y"],
            "indep": j["independent"]}


def _cov_oracle(p, e):
    jm = ref.joint_moments_bruteforce(e["table"], e["xs"], e["ys"])
    _, vs = ref.combination_moments_bruteforce(e["table"], e["xs"], e["ys"], 1.0, 1.0, 0.0)
    vx, vy = float(jm["Var_X"]), float(jm["Var_Y"])
    corr_ref = float(jm["cov"]) / math.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.0
    return [close("cov_exact", e["cov"], float(jm["cov"]), tol=1e-9, method="exact joint sum"),
            close("corr_exact", e["corr"], corr_ref, tol=1e-9, method="cov / (sd_x * sd_y)"),
            close("var_sum_includes_2cov", e["var_sum"], float(vs), tol=1e-9, method="Var(X) + Var(Y) + 2 Cov(X,Y)"),
            holds("corr_in_unit_interval", -1.0 - 1e-9 <= e["corr"] <= 1.0 + 1e-9,
                  f"rho = {e['corr']:.4f}", "Cauchy-Schwarz bound")]


def _cov_teach(p, e):
    heat = HeatmapView(
        title="Joint probability table P(X, Y)",
        values=tuple(tuple(r) for r in e["table"]), digits=2,
        row_labels=("X=0", "X=2"), col_labels=("Y=0", "Y=3"),
        beats=(Beat(f"Look at how X and Y co-vary in this joint table: covariance is {fmt(e['cov'], 4)}.",
                    step=f"Cov(X, Y) = {fmt(e['cov'], 4)}"),
               Beat(f"Dividing by both standard deviations normalizes correlation to {fmt(e['corr'], 4)}.",
                    step=f"corr(X, Y) = {fmt(e['corr'], 4)}"),
               Beat(f"Because of covariance, Var(X + Y) is {fmt(e['var_sum'], 4)} rather than {fmt(e['var_sum_indep'], 4)}.",
                    step=f"Var(X+Y) = {fmt(e['var_sum'], 4)}")),
        panel_title="Joint dependence", evidence=("table", "cov", "corr", "var_sum"))
    return Teaching(
        hook="Adding two risky investments: can the combined variance be larger or smaller than the sum of their variances?",
        intuition="Covariance measures whether X and Y move together; positive covariance amplifies sum variance, negative covariance hedges it.",
        steps=(Step("Cov(X, Y) = E[(X - mu_X)(Y - mu_Y)] = E[XY] - E[X]E[Y]", "Signed linear co-movement."),
               Step("rho = Cov(X, Y) / (sigma_X sigma_Y) in [-1, 1]", "Scale-free correlation."),
               Step("Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y)", "Variances add only when uncorrelated.")),
        visuals=(heat,),
        takeaway="Covariance captures linear co-movement and adds a 2 Cov(X, Y) term to Var(X + Y); correlation normalizes it to [-1, 1].",
        misconception=("zero correlation implies X and Y are independent",
                       "correlation checks linear link; Y = X^2 has zero correlation yet exact link"),
        result_lines=(f"Cov(X, Y) = {fmt(e['cov'], 4)}, corr = {fmt(e['corr'], 4)}",
                      f"Var(X + Y) = {fmt(e['var_sum'], 4)}"),
        practice=(Practice("What is Var(X + Y)?", fmt(e["var_sum"], 4), "Compute Var(X) + Var(Y) + 2 Cov(X, Y)."),),
        application="Portfolio diversification, feature collinearity and Kalman filter covariance updates.")


COVARIANCE_CORRELATION = Capability(
    id="em.probability_statistics.covariance_correlation", domain="engineering_math", category=CAT,
    title="Covariance and Pearson correlation",
    summary="Compute joint covariance, correlation and Var(X + Y) from a bivariate distribution.",
    objectives=("Compute covariance from a joint table", "Normalize to Pearson correlation",
                "Apply Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y)"),
    topics=("Covariance", "Correlation (statistics)"),
    params=(p_float("tilt", 0.15, -0.22, 0.22, "Diagonal concentration tilt (0 = independent)"),),
    examples=({"tilt": 0.15}, {"tilt": -0.18}, {"tilt": 0.0}),
    invalid_examples=({"tilt": 0.3},),
    assumptions=("Symmetric 2x2 joint table with uniform marginals",),
    limitations=("2x2 binary support for transparent exact arithmetic",),
    compute=_cov_compute, oracle=_cov_oracle, teach=_cov_teach,
    oracle_method="Exact Fraction joint-table brute force and Cauchy-Schwarz bound",
    result_kind="exact", difficulty="introductory",
    prerequisites=("em.probability_statistics.expectation_variance",), visual_family="heatmap")


# ============================================================================ Binomial & Poisson


def _bp_compute(p):
    n, prob = p["n"], p["p"]
    lam = n * prob
    b = pr.make_distribution("binomial", n=n, p=prob)
    po = pr.make_distribution("poisson", lam=lam)
    k_show = min(14, n)
    ks = np.arange(0, k_show + 1, dtype=float)
    pmf_b = b.pmf(ks)
    pmf_p = po.pmf(ks)
    return {"ks": ks.tolist(), "pmf_b": pmf_b.tolist(), "pmf_p": pmf_p.tolist(), "lam": lam,
            "var_b": b.variance(), "var_p": po.variance(),
            "max_gap": float(np.max(np.abs(pmf_b - pmf_p))), "k1": float(pmf_b[1]), "p1": float(pmf_p[1])}


def _bp_oracle(p, e):
    b_ex = [float(ref.binomial_pmf_exact(p["n"], int(k), p["p"])) for k in e["ks"]]
    p_ex = [ref.poisson_pmf_mp(e["lam"], int(k)) for k in e["ks"]]
    return [all_close("binomial_pmf_exact", e["pmf_b"], b_ex, tol=1e-9, method="exact Fraction nCk p^k (1-p)^(n-k)"),
            all_close("poisson_pmf_mp", e["pmf_p"], p_ex, tol=1e-9, method="50-digit mpmath e^(-lam) lam^k / k!"),
            close("mean_equals_lambda", e["lam"], p["n"] * p["p"], tol=1e-9, method="n * p")]


def _bp_teach(p, e):
    labels = tuple(str(int(k)) for k in e["ks"])
    bars = BarsView(
        title=f"Binomial({p['n']}, {fmt(p['p'], 2)}) vs Poisson({fmt(e['lam'], 2)})",
        values=tuple(e["pmf_b"]), labels=labels,
        frames=((0.0, tuple(e["pmf_b"]), ()), (1.0, tuple(e["pmf_p"]), ())),
        beats=(Beat(f"Count successes in {p['n']} trials of probability {fmt(p['p'], 2)}: mean is lambda = {fmt(e['lam'], 2)}, variance {fmt(e['var_b'], 3)}.",
                    step=f"Binomial: P(X=1) = {fmt(e['k1'], 4)}"),
               Beat(f"Compare Poisson with the same rate lambda = {fmt(e['lam'], 2)}: max difference across bars is {fmt(e['max_gap'], 4)}.",
                    animate=("bars", 0, 1), step=f"Poisson: P(X=1) = {fmt(e['p1'], 4)}")),
        panel_title="Rare-events limit", evidence=("pmf_b", "pmf_p", "max_gap", "lam"))
    return Teaching(
        hook="Thousands of cars pass an intersection, each rarely crashing. Why does the crash count follow one simple parameter lambda?",
        intuition="When trials n grow huge and success probability p shrinks with n p = lambda fixed, Binomial probabilities converge to Poisson(lambda).",
        steps=(Step("Binomial(n, p): P(k) = C(n, k) p^k (1 - p)^(n - k)", "Fixed n trials; variance n p (1 - p)."),
               Step("Poisson(lam): P(k) = e^(-lam) lam^k / k!", "Count of rare events; mean = variance = lam."),
               Step("as n -> inf, p -> 0 with n p = lam: Binomial -> Poisson", "Law of rare events.")),
        visuals=(bars,),
        takeaway="Binomial counts successes in n trials; when p is small and n large, Poisson(np) closely approximates it.",
        misconception=("Poisson variance is always smaller than its mean like Binomial",
                       "Poisson variance equals its mean lambda; Binomial is np(1 - p) below np"),
        result_lines=(f"lambda = n p = {fmt(e['lam'], 3)}", f"max bar gap = {fmt(e['max_gap'], 4)}"),
        practice=(Practice(f"For Poisson({fmt(e['lam'], 2)}), what is the variance?", fmt(e["var_p"], 3),
                           "Poisson variance equals its mean lambda."),),
        application="Packet arrivals in networks, radioactive counts and web traffic modeling.")


BINOMIAL_POISSON = Capability(
    id="em.probability_statistics.binomial_and_poisson", domain="engineering_math", category=CAT,
    title="Binomial and Poisson distributions",
    summary="Compare Binomial(n, p) with its Poisson(np) rare-events approximation across k.",
    objectives=("Compute Binomial and Poisson PMFs", "Compare Binomial variance np(1-p) with Poisson variance np",
                "Observe Poisson convergence for small p"),
    topics=("Binomial distribution", "Poisson distribution"),
    params=(p_int("n", 20, 8, 40, "Number of trials n"),
            p_float("p", 0.08, 0.02, 0.4, "Per-trial probability p")),
    examples=({}, {"n": 30, "p": 0.05}, {"n": 10, "p": 0.3}),
    invalid_examples=({"n": 2}, {"p": 0.9}),
    assumptions=("Independent Bernoulli trials with constant probability p",),
    limitations=("Displays bins k = 0..min(14, n)",),
    compute=_bp_compute, oracle=_bp_oracle, teach=_bp_teach,
    oracle_method="Exact Fraction binomial PMF and 50-digit mpmath Poisson PMF",
    result_kind="exact", difficulty="introductory",
    prerequisites=("em.probability_statistics.pmf_pdf_cdf",), visual_family="bars")


# ============================================================================ Normal & Exponential


def _ne_compute(p):
    g = pr.make_distribution("normal", mu=p["mu"], sigma=p["sigma"])
    ex = pr.make_distribution("exponential", rate=p["rate"])
    xs_g = np.linspace(p["mu"] - 3.5 * p["sigma"], p["mu"] + 3.5 * p["sigma"], 81)
    xs_e = np.linspace(0.0, 5.0 / p["rate"], 81)
    p1 = float(g.cdf(p["mu"] + p["sigma"]) - g.cdf(p["mu"] - p["sigma"]))
    p2 = float(g.cdf(p["mu"] + 2 * p["sigma"]) - g.cdf(p["mu"] - 2 * p["sigma"]))
    s, t = 1.0 / p["rate"], 1.5 / p["rate"]
    p_s = 1.0 - float(ex.cdf(s))
    p_st = 1.0 - float(ex.cdf(s + t))
    p_t = 1.0 - float(ex.cdf(t))
    return {"xs_g": _sub(xs_g, 81), "pdf_g": _sub(g.pdf(xs_g), 81), "p1": p1, "p2": p2,
            "xs_e": _sub(xs_e, 81), "pdf_e": _sub(ex.pdf(xs_e), 81),
            "exp_mean": ex.mean(), "p_t": p_t, "p_cond": p_st / p_s, "s": s, "t": t}


def _ne_oracle(p, e):
    p1_ref = ref.normal_cdf_quad(1.0) - ref.normal_cdf_quad(-1.0)
    pt_ref = 1.0 - ref.continuous_cdf_symbolic("exponential", e["t"], rate=p["rate"])
    return [close("normal_1sd_band", e["p1"], p1_ref, tol=1e-9, method="mpmath Normal quadrature"),
            close("exponential_survival", e["p_t"], pt_ref, tol=1e-9, method="SymPy exact exponential survival"),
            close("memoryless_property", e["p_cond"], e["p_t"], tol=1e-9, method="P(T > s+t | T > s) = P(T > t)")]


def _ne_teach(p, e):
    nv = PlotView(
        title=f"Normal({fmt(p['mu'])}, {fmt(p['sigma'])}) bell curve",
        x_range=padded_range(e["xs_g"], 0.04), y_range=padded_range(e["pdf_g"] + [0.0], 0.1),
        x_label="x", y_label="density",
        curves=(Curve("norm", points=_series(e["xs_g"], e["pdf_g"]), role="primary", label="Normal PDF"),),
        segments=(Segment("s1", (p["mu"] - p["sigma"], 0.0), (p["mu"] + p["sigma"], 0.0), role="highlight", arrow=False, label="1 sd"),),
        beats=(Beat(f"Around mean {fmt(p['mu'])}, 68.3 percent ({fmt(100 * e['p1'], 3)}%) lies within 1 sigma, and {fmt(100 * e['p2'], 3)}% within 2 sigma.",
                    show=("norm", "s1"), step=f"+/-1 sd: {fmt(100 * e['p1'], 3)}%"),),
        panel_title="Empirical rule", evidence=("p1", "p2"))
    ev = PlotView(
        title=f"Exponential(rate={fmt(p['rate'])}) waiting time",
        x_range=padded_range(e["xs_e"], 0.04), y_range=padded_range(e["pdf_e"] + [0.0], 0.1),
        x_label="wait time t", y_label="density",
        curves=(Curve("exp", points=_series(e["xs_e"], e["pdf_e"]), role="secondary", label="Exponential PDF"),),
        beats=(Beat(f"Waiting for a Poisson event has mean {fmt(e['exp_mean'], 3)}; surviving another {fmt(e['t'], 3)} after waiting {fmt(e['s'], 3)} stays {fmt(e['p_cond'], 4)}.",
                    show=("exp",), step=f"memoryless: P(T>t) = {fmt(e['p_t'], 4)}"),),
        panel_title="Memoryless wait", evidence=("exp_mean", "p_t", "p_cond"))
    return Teaching(
        hook="Waiting for a bus that arrives randomly: does having already waited 10 minutes mean it is due any second?",
        intuition="No—the exponential waiting time has no memory; its remaining hazard rate stays constant, unlike the bell-shaped Normal distribution.",
        steps=(Step("Normal(mu, sigma): 68.3% in mu +/- sigma, 95.4% in +/- 2 sigma", "Symmetric bell curve."),
               Step("Exponential(rate): f(t) = rate * e^(-rate * t),  mean = 1/rate", "Time between Poisson arrivals."),
               Step("P(T > s + t | T > s) = P(T > t) = e^(-rate * t)", "Memoryless survival property.")),
        visuals=(nv, ev),
        takeaway="Normal distributions model symmetric averages via the empirical rule; Exponential distributions model memoryless waiting times.",
        misconception=("if a random arrival has not occurred yet, it becomes more likely soon",
                       "an exponential wait forgets elapsed time; only wear-out hazards increase over time"),
        result_lines=(f"Normal +/-1 sigma mass = {fmt(100 * e['p1'], 3)}%",
                      f"Exponential mean = {fmt(e['exp_mean'], 3)}, P(T exceeding {fmt(e['t'], 2)}) = {fmt(e['p_t'], 4)}"),
        practice=(Practice(f"With rate = {fmt(p['rate'])}, what is the mean exponential wait time?",
                           fmt(e["exp_mean"], 4), "Compute 1 / rate."),),
        application="Measurement errors and reliability / queueing inter-arrival times.")


NORMAL_EXPONENTIAL = Capability(
    id="em.probability_statistics.normal_and_exponential", domain="engineering_math", category=CAT,
    title="Normal and Exponential distributions",
    summary="Inspect Normal empirical bands and verify the Exponential memoryless property.",
    objectives=("Apply the Normal 1- and 2-sigma rule", "Compute Exponential mean and survival",
                "Verify the memoryless property"),
    topics=("Normal distribution", "Exponential distribution"),
    params=(p_float("mu", 2.0, -3.0, 5.0, "Normal mean mu"),
            p_float("sigma", 1.2, 0.4, 2.5, "Normal std sigma"),
            p_float("rate", 1.5, 0.5, 4.0, "Exponential rate lambda")),
    examples=({}, {"mu": 0.0, "sigma": 1.0, "rate": 2.0}, {"mu": -1.5, "sigma": 2.0, "rate": 0.8}),
    invalid_examples=({"sigma": 0.0}, {"rate": -1.0}),
    assumptions=("Positive sigma and rate",),
    limitations=("Univariate Normal and Exponential models",),
    compute=_ne_compute, oracle=_ne_oracle, teach=_ne_teach,
    oracle_method="mpmath Normal CDF quadrature and SymPy exponential survival",
    result_kind="exact", difficulty="introductory",
    prerequisites=("em.probability_statistics.pmf_pdf_cdf",), visual_family="plot")


# ============================================================================ conditional probability & Bayes' theorem


def _bayes_compute(p):
    bt = pr.bayes_theorem(p["prior"], p["sensitivity"], p["fpr"], population=10_000)
    seq = pr.bayes_update_sequence(p["prior"], p["sensitivity"], p["fpr"], [True, True, False])
    nf = bt["natural_frequencies"]
    return {"prior": p["prior"], "posterior": bt["posterior"], "p_pos": bt["p_positive"],
            "lr": bt["likelihood_ratio"], "seq": seq, "after_two_pos": seq[2], "pop": 10_000,
            "sens_pct": 100.0 * p["sensitivity"],
            "tp": nf["true_positive"], "fp": nf["false_positive"], "fn": nf["false_negative"], "tn": nf["true_negative"],
            "total_pos": nf["true_positive"] + nf["false_positive"], "pop_post": nf["posterior_from_counts"]}


def _bayes_oracle(p, e):
    bp = ref.bayes_by_population(p["prior"], p["sensitivity"], p["fpr"], population=1_000_000)
    return [close("posterior_matches_population", e["posterior"], bp["posterior"], tol=1e-9,
                  method="expected TP / (TP + FP) in 1M population"),
            close("p_pos_exact", e["p_pos"], p["prior"] * p["sensitivity"] + (1 - p["prior"]) * p["fpr"], tol=1e-9,
                  method="law of total probability")]


def _bayes_teach(p, e):
    bars = BarsView(
        title="Sequential belief update (+, +, -)",
        values=tuple(e["seq"]), labels=("prior", "+ #1", "+ #2", "- #3"),
        frames=tuple((float(k), tuple(e["seq"][:k + 1] + [0.0] * (3 - k)), (k,)) for k in range(4)),
        beats=(Beat(f"Start from base rate {fmt(100 * p['prior'], 2)}%; in 10,000 people that is {e['tp']} true positives and {e['fp']} false positives.",
                    step=f"TP={e['tp']}, FP={e['fp']}"),
               Beat(f"One positive test lifts belief to {fmt(100 * e['posterior'], 3)}%, and two positives to {fmt(100 * e['after_two_pos'], 3)}%.",
                    animate=("bars", 0, 3), step=f"posterior = {fmt(100 * e['posterior'], 3)}%")),
        panel_title="Bayesian updating", evidence=("seq", "posterior", "tp", "fp"))
    return Teaching(
        hook=f"Suppose a screening test is {fmt(e['sens_pct'], 0)}% accurate and you test positive. Why can your true chance still stay surprisingly low?",
        intuition="When the condition is rare, even a tiny false-positive rate over the huge healthy majority outnumbers the true positives.",
        steps=(Step("P(H | +) = P(+ | H) P(H) / P(+)", "Bayes' theorem flips the conditioning."),
               Step("P(+) = P(+ | H) P(H) + P(+ | not H) P(not H)", "Denominator adds true and false positives."),
               Step("yesterday's posterior is today's prior", "Sequential tests update beliefs multiplicatively.")),
        visuals=(bars,),
        takeaway="Bayes' theorem weighs the likelihood ratio against the prior base rate; ignoring the prior causes the base-rate fallacy.",
        misconception=("P(disease | +) equals P(+ | disease) (sensitivity)",
                       "those are opposite conditionals; rare cases are swamped by false positives"),
        result_lines=(f"P(H | +) = {fmt(100 * e['posterior'], 3)}% (from {fmt(100 * p['prior'], 2)}% prior)",
                      f"10,000 people: {e['tp']} TP vs {e['fp']} FP"),
        practice=(Practice("Out of 10,000 people, how many test positive in total (TP + FP)?",
                           str(e["tp"] + e["fp"]), "Add true positives and false positives."),),
        application="Diagnostic screening, spam filters, Kalman filtering and Bayesian A/B testing.")


BAYES_THEOREM = Capability(
    id="em.probability_statistics.bayes_theorem", domain="engineering_math", category=CAT,
    title="Conditional probability and Bayes' theorem",
    summary="Invert conditional probabilities via natural frequencies and sequential Bayesian updates.",
    objectives=("Apply the law of total probability", "Compute posterior belief via Bayes' theorem",
                "Avoid the base-rate fallacy"),
    topics=("Conditional probability", "Bayes' theorem"),
    params=(p_float("prior", 0.02, 0.005, 0.5, "Prior probability P(H)"),
            p_float("sensitivity", 0.95, 0.5, 0.99, "True positive rate P(+|H)"),
            p_float("fpr", 0.05, 0.01, 0.3, "False positive rate P(+|not H)")),
    examples=({}, {"prior": 0.01, "sensitivity": 0.98, "fpr": 0.04},
              {"prior": 0.25, "sensitivity": 0.85, "fpr": 0.1}),
    invalid_examples=({"prior": 1.5}, {"fpr": 0.0}),
    assumptions=("Conditionally independent repeated tests",),
    limitations=("Binary hypothesis and binary test outcome",),
    compute=_bayes_compute, oracle=_bayes_oracle, teach=_bayes_teach,
    oracle_method="Exact 1,000,000-population frequency ratio and total probability formula",
    result_kind="exact", difficulty="introductory", visual_family="bars")


# ============================================================================ Law of large numbers & CLT


def _clt_compute(p):
    d = pr.make_distribution("exponential", rate=p["rate"]) if p["dist"] == "exponential" \
        else pr.make_distribution("uniform", a=0.0, b=2.0 / p["rate"])
    lln = pr.law_of_large_numbers(d, 200, p["seed"], delta=0.05)
    clt = pr.central_limit(d, p["sample_size"], 400, p["seed"], bins=15)
    ks = list(range(1, 201, 4))
    running = [float(lln["running_mean"][k - 1]) for k in ks]
    h = clt["histogram"]
    return {"mu": d.mean(), "sd": d.sd(), "ks": ks, "running": running, "final_mean": lln["final_mean"], "reps": 400,
            "se": clt["standard_error"], "sd_means": clt["sd_of_means"], "mean_means": clt["mean_of_means"],
            "centers": h["centers"].tolist(), "density": h["density"].tolist(),
            "normal_pdf": clt["normal_pdf_at_centers"].tolist(), "max_gap": clt["max_density_gap"],
            "skew": clt["skewness_of_means"]}


def _clt_oracle(p, e):
    if p["dist"] == "exponential":
        mu, var = ref.continuous_moments_symbolic("exponential", rate=p["rate"])
    else:
        mu, var = ref.continuous_moments_symbolic("uniform", a=0.0, b=2.0 / p["rate"])
    se = math.sqrt(var / p["sample_size"])
    return [close("true_mean_symbolic", e["mu"], mu, tol=1e-9, method="SymPy continuous mean"),
            close("standard_error_formula", e["se"], se, tol=1e-9, method="sigma / sqrt(m)"),
            holds("empirical_se_close", abs(e["sd_means"] - se) < 0.25 * se + 0.05,
                  f"empirical SD of means {e['sd_means']:.4f} vs SE {se:.4f}", "CLT spread")]


def _clt_teach(p, e):
    ks, run = e["ks"], e["running"]
    lln_view = PlotView(
        title="Law of large numbers: running sample mean",
        x_range=(1.0, 200.0), y_range=padded_range(run + [e["mu"]], 0.12),
        x_label="samples n", y_label="running mean",
        curves=(Curve("run", points=_series(ks, run), role="primary", label="Xbar_n"),),
        segments=(Segment("mu", (1.0, e["mu"]), (200.0, e["mu"]), role="highlight", arrow=False, dashed=True, label="mu"),),
        beats=(Beat(f"Even for a skewed {p['dist']} variable with true mean {fmt(e['mu'], 3)}, the running average settles to {fmt(e['final_mean'], 3)}.",
                    show=("run", "mu"), step=f"LLN: Xbar_200 = {fmt(e['final_mean'], 3)}"),),
        panel_title="LLN convergence", evidence=("running", "mu", "final_mean"))
    bars = BarsView(
        title=f"Standardized sample means (m = {p['sample_size']}) vs N(0, 1)",
        values=tuple(e["density"]), labels=tuple(fmt(c, 1) for c in e["centers"]),
        frames=((0.0, tuple(e["density"]), ()), (1.0, tuple(e["normal_pdf"]), ())),
        beats=(Beat(f"Repeat averaging {p['sample_size']} draws 400 times: spread shrinks to SE = {fmt(e['se'], 4)} (empirical {fmt(e['sd_means'], 4)}).",
                    step=f"SE = sigma/sqrt({p['sample_size']}) = {fmt(e['se'], 4)}"),
               Beat("Compare the histogram bars against the standard Normal bell curve.",
                    animate=("bars", 0, 1), step=f"skewness = {fmt(e['skew'], 3)}")),
        panel_title="Central limit theorem", evidence=("density", "normal_pdf", "se", "sd_means"))
    return Teaching(
        hook="Flip coins, wait for buses, or roll skewed dice—why does the average of a sample always look like a bell curve?",
        intuition="LLN says the average settles onto mu; CLT says its random fluctuation around mu scales as 1/sqrt(m) and approaches a Normal bell.",
        steps=(Step("LLN: Xbar_n -> E[X] = mu as n -> inf", "Sample mean converges to population mean."),
               Step("SE = sigma / sqrt(m)", "Standard error shrinks with the square root of sample size."),
               Step("CLT: (Xbar_m - mu) / (sigma/sqrt(m)) -> Normal(0, 1)", "Even when X itself is skewed.")),
        visuals=(lln_view, bars),
        takeaway="The law of large numbers guarantees mean convergence; the central limit theorem makes standardized sample means Normal with spread sigma/sqrt(m).",
        misconception=("the CLT says individual data points become Normal when n is large",
                       "individual draws keep their shape; their sample average is what turns Normal"),
        result_lines=(f"running mean at 200 = {fmt(e['final_mean'], 3)} (true {fmt(e['mu'], 3)})",
                      f"SE = {fmt(e['se'], 4)} (empirical {fmt(e['sd_means'], 4)})"),
        practice=(Practice(f"With population SD {fmt(e['sd'], 3)} and m = {p['sample_size']}, what is the standard error?",
                           fmt(e["se"], 4), "Divide sigma by sqrt(m)."),),
        application="Polling error bars, Monte Carlo error bounds and A/B test z-statistics.")


LLN_CLT = Capability(
    id="em.probability_statistics.lln_and_clt", domain="engineering_math", category=CAT,
    title="Law of large numbers and central limit theorem",
    summary="Track running means converging to mu and watch standardized sample means approach N(0, 1).",
    objectives=("Observe LLN convergence", "Compute standard error sigma/sqrt(m)",
                "Verify CLT bell-curve convergence for non-normal parents"),
    topics=("Law of large numbers", "Central limit theorem"),
    params=(p_choice("dist", "exponential", ("exponential", "uniform"), "Parent distribution"),
            p_float("rate", 1.0, 0.5, 2.5, "Rate (mean = 1/rate)"),
            p_int("sample_size", 25, 4, 50, "Batch size m for CLT"),
            p_int("seed", 2, 0, 9999, "Random seed")),
    examples=({}, {"dist": "uniform", "rate": 1.0, "sample_size": 16, "seed": 5},
              {"dist": "exponential", "rate": 2.0, "sample_size": 40, "seed": 9}),
    invalid_examples=({"dist": "cauchy"}, {"sample_size": 1}),
    assumptions=("Independent identically distributed finite-variance draws",),
    limitations=("400 Monte Carlo repetitions per CLT histogram",),
    compute=_clt_compute, oracle=_clt_oracle, teach=_clt_teach,
    oracle_method="SymPy symbolic parent moments and theoretical SE = sigma/sqrt(m)",
    result_kind="sampled", difficulty="intermediate",
    prerequisites=("em.probability_statistics.normal_and_exponential",), visual_family="plot")


# ============================================================================ confidence intervals & hypothesis tests


def _inf_compute(p):
    ci = pr.t_interval(p["xbar"], p["sd"], p["n"], confidence=p["confidence"])
    tt = pr.t_test(p["xbar"], p["sd"], p["n"], p["mu0"], alternative="two-sided", alpha=1.0 - p["confidence"])
    return {"low": ci["low"], "high": ci["high"], "margin": ci["margin"], "crit": ci["critical"],
            "se": ci["standard_error"], "df": ci["df"],
            "t_stat": tt["statistic"], "p_val": tt["p_value"], "reject": tt["reject"],
            "inside": ci["low"] <= p["mu0"] <= ci["high"], "alpha": tt["alpha"]}


def _inf_oracle(p, e):
    q = 1.0 - (1.0 - p["confidence"]) / 2.0
    crit_ref = ref.t_quantile_root(q, p["n"] - 1)
    pval_ref = ref.t_pvalue_quad(e["t_stat"], p["n"] - 1, "two-sided")
    return [close("t_critical_mpmath", e["crit"], crit_ref, tol=1e-7, method="mpmath t-quantile root"),
            close("p_value_mpmath", e["p_val"], pval_ref, tol=1e-7, method="mpmath t-density quadrature"),
            holds("ci_test_duality", e["reject"] == (not e["inside"]),
                  f"reject={e['reject']} iff mu0 outside CI", "CI / hypothesis-test duality")]


def _inf_teach(p, e):
    xs = [e["low"], e["high"], p["xbar"], p["mu0"]]
    xr = padded_range(xs, 0.25)
    view = PlotView(
        title=f"{fmt(100 * p['confidence'], 1)}% t-interval vs null mu0 = {fmt(p['mu0'])}",
        x_range=xr, y_range=(-0.6, 0.6), x_label="mean value", y_label="",
        segments=(Segment("ci", (e["low"], 0.0), (e["high"], 0.0), role="highlight", arrow=False, label="95% CI"),),
        markers=(Marker("xb", (p["xbar"], 0.0), role="primary", label="xbar"),
                 Marker("m0", (p["mu0"], 0.0), role="danger" if e["reject"] else "success", label="mu0")),
        beats=(Beat(f"From sample mean {fmt(p['xbar'], 3)} (SE = {fmt(e['se'], 4)}, df = {e['df']}), the t-interval spans [{fmt(e['low'], 3)}, {fmt(e['high'], 3)}].",
                    show=("ci", "xb"), step=f"CI: [{fmt(e['low'], 3)}, {fmt(e['high'], 3)}]"),
               Beat(f"Compare null mu0 = {fmt(p['mu0'])}: t = {fmt(e['t_stat'], 3)}, p-value = {fmt(e['p_val'], 4)}, so we "
                    + ("reject H0." if e["reject"] else "do not reject H0."),
                    show=("m0",), step=f"p = {fmt(e['p_val'], 4)} ({'reject' if e['reject'] else 'keep'} H0)")),
        panel_title="CI & t-test duality", evidence=("low", "high", "t_stat", "p_val"))
    return Teaching(
        hook="Why does checking whether mu0 lies inside a 95% confidence interval give the exact same verdict as a two-sided t-test at alpha = 0.05?",
        intuition="Both invert the same t-pivot: values inside the interval are exactly those whose two-sided p-value exceeds alpha.",
        steps=(Step("CI: xbar +/- t*_{n-1} (s / sqrt(n))", "Uses Student-t because sigma is estimated by s."),
               Step("t = (xbar - mu0) / (s / sqrt(n))", "Distance from null in standard errors."),
               Step("reject H0 at alpha iff mu0 lies outside the (1 - alpha) CI", "Exact duality.")),
        visuals=(view,),
        takeaway="A (1 - alpha) confidence interval collects all null hypotheses mu0 not rejected at level alpha.",
        misconception=("a 95% CI means the true mu has 95% chance of falling in this fixed interval",
                       "mu is fixed; 95% of intervals built by this procedure from repeated samples cover mu"),
        result_lines=(f"CI = [{fmt(e['low'], 3)}, {fmt(e['high'], 3)}]",
                      f"t = {fmt(e['t_stat'], 3)}, p = {fmt(e['p_val'], 4)} ({'reject' if e['reject'] else 'fail to reject'})"),
        practice=(Practice("Does the confidence interval contain mu0?", "yes" if e["inside"] else "no",
                           "Equivalent to p-value exceeding alpha."),),
        application="Clinical trials, manufacturing quality control and A/B experimentation.")


INFERENCE_CI_TESTS = Capability(
    id="em.probability_statistics.confidence_intervals_tests", domain="engineering_math", category=CAT,
    title="Confidence intervals and hypothesis testing",
    summary="Build a one-sample t confidence interval and verify its duality with a two-sided t-test.",
    objectives=("Construct a t confidence interval", "Compute t-statistic and p-value",
                "Verify CI / hypothesis-test duality"),
    topics=("Confidence intervals", "Hypothesis testing"),
    params=(p_float("xbar", 10.6, -10.0, 30.0, "Sample mean"),
            p_float("sd", 1.2, 0.2, 10.0, "Sample standard deviation s"),
            p_int("n", 16, 4, 100, "Sample size n"),
            p_float("mu0", 10.0, -10.0, 30.0, "Null mean mu0"),
            p_float("confidence", 0.95, 0.8, 0.99, "Confidence level 1 - alpha")),
    examples=({}, {"xbar": 10.8, "sd": 1.0, "n": 16, "mu0": 10.0, "confidence": 0.95},
              {"xbar": 5.2, "sd": 2.0, "n": 25, "mu0": 5.0, "confidence": 0.90}),
    invalid_examples=({"n": 1}, {"sd": 0.0}),
    assumptions=("Normal or large-n sample with unknown population variance",),
    limitations=("One-sample two-sided t-test and interval",),
    compute=_inf_compute, oracle=_inf_oracle, teach=_inf_teach,
    oracle_method="mpmath Student-t quantile root, quadrature p-value and CI/test duality",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("em.probability_statistics.lln_and_clt",), visual_family="plot")


# ============================================================================ Monte Carlo simulation


def _mc_compute(p):
    # Estimate pi/4 = area of unit quarter circle in [0,1]^2, or integral of x^2 on [0,1]
    if p["problem"] == "quarter_circle":
        expr, bounds, exact = "(x**2 + y**2 <= 1)", [(0.0, 1.0), (0.0, 1.0)], math.pi / 4.0
    else:
        expr, bounds, exact = "exp(-x**2)", [(0.0, 1.0)], 0.5 * math.sqrt(math.pi) * math.erf(1.0)
    mc = pr.monte_carlo_integral(expr, bounds, p["n"], p["seed"], keep=120)
    st = pr.monte_carlo_error_study(expr, bounds, exact, [50, 200, 800, 3200], 60, p["seed"])
    idx = np.unique(np.linspace(0, p["n"] - 1, 50).round().astype(int))
    return {"exact": exact, "est": mc["estimate"], "se": mc["standard_error"], "band": mc["band_95"],
            "steps": (idx + 1).tolist(), "running": mc["running_estimate"][idx].tolist(),
            "sizes": st["sizes"], "rmse": st["rmse"], "slope": st["log_log_slope"],
            "pts": mc["points"][:80].tolist(), "vals": mc["values"][:80].tolist()}


def _mc_oracle(p, e):
    if p["problem"] == "quarter_circle":
        exact = math.pi / 4.0
        tol = 1e-9
    else:
        exact = ref.integral_exact(lambda x, y: sp.exp(-x * x), [(0.0, 1.0)])
        tol = 1e-8
    return [close("exact_benchmark", e["exact"], exact, tol=tol, method="SymPy / reference integral"),
            holds("within_3_se", abs(e["est"] - e["exact"]) <= 4.0 * e["se"] + 1e-6,
                  f"|est - exact| = {abs(e['est'] - e['exact']):.4f} vs SE {e['se']:.4f}", "4-SE Monte Carlo bound"),
            holds("sqrt_n_decay", -0.7 < e["slope"] < -0.3, f"log-log slope {e['slope']:.3f} near -0.5", "O(N^(-1/2)) law")]


def _mc_teach(p, e):
    view = PlotView(
        title="Monte Carlo convergence and O(1/sqrt(N)) error",
        x_range=(1.0, float(p["n"])), y_range=padded_range(e["running"] + [e["exact"]], 0.12),
        x_label="samples N", y_label="estimate",
        curves=(Curve("run", points=_series(e["steps"], e["running"]), role="primary", label="MC running estimate"),),
        segments=(Segment("ex", (1.0, e["exact"]), (float(p["n"]), e["exact"]), role="highlight", arrow=False, dashed=True, label="exact"),),
        beats=(Beat(f"Draw {p['n']} uniform random points: running estimate settles at {fmt(e['est'], 4)} vs exact {fmt(e['exact'], 4)}.",
                    show=("run", "ex"), step=f"est = {fmt(e['est'], 4)} +/- {fmt(e['se'], 4)}"),
               Beat(f"Increasing N by 4x halves RMSE: measured log-log slope is {fmt(e['slope'], 3)} (theory -0.5).",
                    step=f"log-log slope = {fmt(e['slope'], 3)}")),
        panel_title="Monte Carlo", evidence=("est", "exact", "se", "slope"))
    bars = BarsView(
        title="RMSE across sample sizes (60 runs each)", values=tuple(e["rmse"]),
        labels=tuple(f"N={s}" for s in e["sizes"]),
        beats=(Beat("4x more samples cuts root-mean-square error roughly in half, independent of dimension."),),
        evidence=("rmse",))
    return Teaching(
        hook="How can throwing random darts at a square compute integrals in 100 dimensions where grids collapse?",
        intuition="Average value over random samples estimates volume times expectation; standard error always drops as 1/sqrt(N), regardless of dimension.",
        steps=(Step("I approx V * (1/N) sum f(X_i),  X_i ~ Uniform(box)", "Unbiased estimator of the integral."),
               Step("standard error SE = V * std(f) / sqrt(N)", "100x more samples buys 10x better accuracy."),
               Step("dimension-free rate O(N^(-1/2))", "Beats deterministic grids in high dimensions.")),
        visuals=(view, bars),
        takeaway="Monte Carlo estimates integrals as box volume times sample mean, with error decaying as O(1/sqrt(N)) independent of dimension.",
        misconception=("Monte Carlo needs exponentially more samples in higher dimensions",
                       "its 1/sqrt(N) error rate depends only on integrand variance, not dimension"),
        result_lines=(f"estimate = {fmt(e['est'], 4)} (exact {fmt(e['exact'], 4)})",
                      f"SE = {fmt(e['se'], 4)}, error slope = {fmt(e['slope'], 3)}"),
        practice=(Practice("By what factor must N increase to cut Monte Carlo standard error by 2x?", "4",
                           "Error scales as 1/sqrt(N)."),),
        application="Ray tracing, option pricing, Bayesian MCMC and reinforcement learning rollouts.")


MONTE_CARLO = Capability(
    id="em.probability_statistics.monte_carlo", domain="engineering_math", category=CAT,
    title="Monte Carlo simulation and O(1/sqrt(N)) convergence",
    summary="Estimate integrals by seeded random sampling and measure the -1/2 log-log error slope.",
    objectives=("Estimate an integral by random sampling", "Compute standard error and 95% band",
                "Verify 1/sqrt(N) RMSE decay"),
    topics=("Monte Carlo simulation",),
    params=(p_choice("problem", "quarter_circle", ("quarter_circle", "gaussian_integral"), "Test integral"),
            p_int("n", 1000, 200, 5000, "Number of samples N"),
            p_int("seed", 3, 0, 9999, "Random seed")),
    examples=({}, {"problem": "gaussian_integral", "n": 1500, "seed": 7},
              {"problem": "quarter_circle", "n": 3000, "seed": 11}),
    invalid_examples=({"n": 10}, {"problem": "sin"}),
    assumptions=("Bounded integrand on unit interval or unit square",),
    limitations=("60-repetition error study up to N = 3200",),
    compute=_mc_compute, oracle=_mc_oracle, teach=_mc_teach,
    oracle_method="Reference integral check, 4-SE error bound and -0.5 log-log slope",
    result_kind="sampled", difficulty="intermediate",
    prerequisites=("em.probability_statistics.lln_and_clt",), visual_family="plot")


# ============================================================================ Markov chains, random walks & stochastic processes


def _stoch_compute(p):
    a, b = p["p_leave_0"], p["p_leave_1"]
    P = [[1.0 - a, a], [b, 1.0 - b]]
    ev = pr.markov_evolution(P, [1.0, 0.0], steps=12)
    st = pr.stationary_distribution(P)
    rw = pr.walk_moment_growth(steps=20, paths=150, seed=p["seed"], p=p["walk_p"])
    pp = pr.poisson_process(rate=2.0, horizon=5.0, seed=p["seed"], grid_points=51)
    return {"P": P, "dist_path": ev["distributions"].tolist(), "final_dist": ev["final"].tolist(),
            "pi": st["pi"].tolist(), "t_rw": rw["t"].tolist(), "emp_var": rw["empirical_variance"].tolist(),
            "theo_var": rw["variance"].tolist(), "var_20": float(rw["variance"][-1]), "paths": 150,
            "emp_var_20": float(rw["empirical_variance"][-1]),
            "pp_count": pp["count"], "pp_expected": pp["expected_count"]}


def _stoch_oracle(p, e):
    p12 = ref.n_step_exact(e["P"], 12)
    pi_ex = ref.stationary_exact(e["P"])
    return [all_close("markov_12step_exact", e["final_dist"], p12[0], tol=1e-9, method="exact Fraction P^12"),
            all_close("stationary_exact", e["pi"], pi_ex, tol=1e-9, method="exact Fraction pi P = pi"),
            close("walk_variance_20", e["var_20"], 4.0 * 20.0 * p["walk_p"] * (1.0 - p["walk_p"]), tol=1e-9,
                  method="4 n p (1 - p)")]


def _stoch_teach(p, e):
    steps = list(range(len(e["dist_path"])))
    p0_curve = [row[0] for row in e["dist_path"]]
    mk_view = PlotView(
        title="Markov chain converges to stationary distribution pi",
        x_range=(0.0, 12.0), y_range=(0.0, 1.0), x_label="step t", y_label="P(state 0)",
        curves=(Curve("p0", points=_series(steps, p0_curve), role="primary", label="P(X_t = 0)"),),
        segments=(Segment("pi", (0.0, e["pi"][0]), (12.0, e["pi"][0]), role="highlight", arrow=False, dashed=True, label="pi_0"),),
        beats=(Beat(f"Start in state 0: probability drifts toward stationary pi_0 = {fmt(e['pi'][0], 4)}, reaching {fmt(e['final_dist'][0], 4)} at step 12.",
                    show=("p0", "pi"), step=f"pi = ({fmt(e['pi'][0], 3)}, {fmt(e['pi'][1], 3)})"),),
        panel_title="Markov convergence", evidence=("dist_path", "pi", "final_dist"))
    rw_view = PlotView(
        title="Random walk variance grows linearly with time",
        x_range=(0.0, 20.0), y_range=padded_range(e["emp_var"] + e["theo_var"] + [0.0], 0.1),
        x_label="step t", y_label="Var(S_t)",
        curves=(Curve("theo", points=_series(e["t_rw"], e["theo_var"]), role="highlight", label="4tp(1-p)"),
                Curve("emp", points=_series(e["t_rw"], e["emp_var"]), role="secondary", label="150 paths")),
        beats=(Beat(f"Across 150 random walks, variance grows linearly to {fmt(e['var_20'], 3)} (empirical {fmt(e['emp_var_20'], 3)}), while a rate-2 Poisson process records {e['pp_count']} arrivals (expected {fmt(e['pp_expected'], 1)}).",
                    show=("theo", "emp"), step=f"Var(S_20) = {fmt(e['var_20'], 3)}"),),
        panel_title="Diffusive scaling", evidence=("theo_var", "emp_var", "var_20", "pp_count"))
    return Teaching(
        hook="Flip a coin every second to step left or right: why does your distance grow like sqrt(t) instead of t?",
        intuition="Independent steps make variances add linearly (Var = c t), so standard deviation grows as sqrt(t); meanwhile Markov chains forget their start and relax to pi.",
        steps=(Step("Markov: p_{t+1} = p_t P,  stationary pi P = pi", "Next state depends only on present state."),
               Step("1D random walk: Var(S_t) = 4 t p (1 - p)", "Variance grows linearly; spread grows as sqrt(t)."),
               Step("Poisson process: exponential gaps -> Poisson(rate * T) arrivals", "Continuous-time counting process.")),
        visuals=(mk_view, rw_view),
        takeaway="Markov chains evolve via matrix powers toward pi P = pi; random walks and stochastic counting processes exhibit linear variance growth.",
        misconception=("a random walk stays close to 0 because E[S_t] = 0",
                       "the mean is 0 for p = 0.5, yet typical excursions wander as +/- sqrt(t) without bound"),
        result_lines=(f"stationary pi = ({fmt(e['pi'][0], 3)}, {fmt(e['pi'][1], 3)})",
                      f"random walk Var(S_20) = {fmt(e['var_20'], 3)}"),
        practice=(Practice("What is the stationary probability pi_0?", fmt(e["pi"][0], 4),
                           "Solve b / (a + b) for the 2-state chain."),),
        application="PageRank, MCMC sampling, stock diffusion models and queuing theory.")


MARKOV_RANDOM_WALKS = Capability(
    id="em.probability_statistics.markov_and_random_walks", domain="engineering_math", category=CAT,
    title="Markov chains, random walks and stochastic processes",
    summary="Evolve a 2-state Markov chain to its stationary law and verify diffusive variance in random walks.",
    objectives=("Evolve p_t = p_0 P^t to stationary pi", "Verify linear variance growth in random walks",
                "Connect Poisson arrivals to exponential gaps"),
    topics=("Markov chains", "Random walks", "Introduction to stochastic processes"),
    params=(p_float("p_leave_0", 0.3, 0.05, 0.9, "Transition probability 0 -> 1"),
            p_float("p_leave_1", 0.2, 0.05, 0.9, "Transition probability 1 -> 0"),
            p_float("walk_p", 0.5, 0.1, 0.9, "Random walk P(+1)"),
            p_int("seed", 4, 0, 9999, "Random seed")),
    examples=({}, {"p_leave_0": 0.5, "p_leave_1": 0.25, "walk_p": 0.7, "seed": 2},
              {"p_leave_0": 0.1, "p_leave_1": 0.4, "walk_p": 0.3, "seed": 8}),
    invalid_examples=({"p_leave_0": 1.2}, {"walk_p": 0.0}),
    assumptions=("Irreducible aperiodic 2-state Markov chain", "Independent walk steps"),
    limitations=("2-state chain and 20-step 1D walk for clear plots",),
    compute=_stoch_compute, oracle=_stoch_oracle, teach=_stoch_teach,
    oracle_method="Exact Fraction matrix power P^12, exact stationary vector and 4np(1-p) variance",
    result_kind="sampled", difficulty="intermediate",
    prerequisites=("em.probability_statistics.binomial_and_poisson",), visual_family="plot")


CAPABILITIES = (
    DISTRIBUTIONS_PMF_PDF_CDF, EXPECTATION_VARIANCE, COVARIANCE_CORRELATION,
    BINOMIAL_POISSON, NORMAL_EXPONENTIAL, BAYES_THEOREM, LLN_CLT,
    INFERENCE_CI_TESTS, MONTE_CARLO, MARKOV_RANDOM_WALKS,
)
