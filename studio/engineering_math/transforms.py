"""Transforms and signals capabilities: thin teaching layers over ``studio.mathcore.signals``.

No algorithm is implemented here. ``compute`` arranges inputs and calls the engine, ``oracle``
re-derives the key facts with ``studio.mathcore.reference.signals_ref`` (numpy.fft, exact SymPy
integrals, closed-form transform pairs, an independent filter realization) or with a direct
invariant, and ``teach`` turns the verified numbers into beats and visuals.

Laplace / Z results contain SymPy objects; only their string forms and numeric evaluations are
stored as evidence.
"""

from __future__ import annotations

import math

import numpy as np
import sympy as sp

from studio.advanced.capability import (
    Capability, Check, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int,
    p_int_vector, p_vector,
)
from studio.advanced.visuals import (
    Band, Callout,
    Beat, BarsView, Curve, HeatmapView, Marker, Mover, PlotView, Region, Segment, TableView, padded_range,
)
from studio.ai.expr import compile_expr
from studio.mathcore import signals as sg
from studio.mathcore._util import rng
from studio.mathcore.reference import signals_ref as ref

CAT = "transforms_signals"


def _series(xs, ys, max_pts: int = 160) -> tuple[tuple[float, float], ...]:
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    idx = np.unique(np.linspace(0, xs.size - 1, min(max_pts, xs.size)).round().astype(int))
    return tuple((float(xs[i]), float(ys[i])) for i in idx)


def _sub(arr, max_pts: int = 160) -> list[float]:
    a = np.asarray(arr, dtype=float)
    idx = np.unique(np.linspace(0, a.size - 1, min(max_pts, a.size)).round().astype(int))
    return a[idx].tolist()


def _cpair(z) -> list[float]:
    return [float(np.real(z)), float(np.imag(z))]


def _cx(v) -> complex:
    """Evidence complex numbers are stored as [re, im]."""
    return complex(float(v[0]), float(v[1]))


def _poly_display(expr: str) -> str:
    return expr.replace("**", "^").replace("*", "·")


# ============================================================================ Fourier series

_WAVE_NAMES = {"square": "square wave", "sawtooth": "sawtooth wave", "triangle": "triangle wave"}


def _wave_sympy(kind: str, amp: float, period: float):
    x = sp.Symbol("x", real=True)
    A, P = sp.nsimplify(amp), sp.nsimplify(period)
    if kind == "square":
        f = sp.Piecewise((-A, x < 0), (A, True))
    elif kind == "sawtooth":
        f = 2 * A * x / P
    else:
        f = sp.Piecewise((A * (1 + 4 * x / P), x < 0), (A * (1 - 4 * x / P), True))
    return f, x


def _series_orders(n_max: int) -> list[int]:
    return sorted({1, 3, min(5, n_max), n_max})


def _fs_compute(p):
    kind, amp, period, n_max = p["wave"], p["amplitude"], p["period"], p["n_max"]
    sw = sg.standard_wave(kind, n_harmonics=n_max, amplitude=amp, period=period)
    co = sw["coefficients"]
    orders = _series_orders(n_max)
    ps = sg.fourier_partial_sums(sw["expression"], period=period, orders=orders, n_points=321)
    amps = np.hypot(co.a, co.b)
    return {"a": co.a, "b": co.b, "amplitudes": amps, "orders": orders, "x": _sub(ps["x"]), "f": _sub(ps["f"]),
            "sums": [_sub(ps["partial_sums"][n]) for n in orders],
            "rms_error": [ps["rms_error"][n] for n in orders], "mean_square": float(np.mean(ps["f"] ** 2)),
            "nonzero_harmonics": [int(k + 1) for k in np.flatnonzero(amps > 1e-12)],
            "gibbs": _square_gibbs(kind, amp, period, n_max)}


def _square_gibbs(kind: str, amp: float, period: float, n_max: int) -> dict:
    """Overshoot of the last partial sum next to the jump at x = 0 (square wave only), from the engine."""
    if kind != "square":
        return {}
    row = sg.gibbs_overshoot([n_max], amplitude=amp)["rows"][0]
    return {"x_peak": row["x_peak"] * period / (2 * math.pi), "peak": row["peak"],
            "percent_of_jump": 100 * row["overshoot_fraction"]}


def _fs_oracle(p, e):
    kind, amp, period = p["wave"], p["amplitude"], p["period"]
    f, x = _wave_sympy(kind, amp, period)
    n_chk = min(9, p["n_max"])
    exact = ref.exact_fourier_coefficients(f, x, -period / 2, period, n_chk)
    ms = {"square": amp ** 2, "sawtooth": amp ** 2 / 3, "triangle": amp ** 2 / 3}[kind]
    a, b = np.array(e["a"]), np.array(e["b"])
    n_top = e["orders"][-1]
    parseval_tail = ms - float(np.sum(a[:n_top] ** 2 + b[:n_top] ** 2)) / 2
    rms = e["rms_error"]
    return [all_close("a_n_exact", a[:n_chk], exact["a"], tol=1e-9, method="exact SymPy integrals of the wave"),
            all_close("b_n_exact", b[:n_chk], exact["b"], tol=1e-9, method="exact SymPy integrals of the wave"),
            close("mean_zero", exact["a0"], 0.0, tol=1e-9, method="exact a0"),
            close("parseval_error", rms[-1] ** 2, parseval_tail, tol=2e-2,
                  method="Parseval: mean square error = power left in the omitted harmonics"),
            holds("error_decreases", all(r2 <= r1 + 1e-12 for r1, r2 in zip(rms, rms[1:])),
                  f"RMS errors {[round(r, 4) for r in rms]}")]


def _fs_teach(p, e):
    kind, n_max = p["wave"], p["n_max"]
    orders, xs = e["orders"], e["x"]
    ys = [v for s in e["sums"] for v in s] + list(e["f"])
    yr = padded_range(ys, 0.08)
    curves = [Curve("wave", points=_series(xs, e["f"]), role="secondary", label=_WAVE_NAMES[kind])]
    beats = [Beat(f"Here is one period of a {_WAVE_NAMES[kind]} of amplitude {fmt(p['amplitude'])}.", show=("wave",))]
    roles = ("tertiary", "primary", "primary", "highlight")
    for i, (n, s, r) in enumerate(zip(orders, e["sums"], e["rms_error"])):
        cid = f"s{n}"
        curves.append(Curve(cid, points=_series(xs, s), role=roles[min(i, 3)], label=f"S{n}"))
        hide = (f"s{orders[i - 1]}",) if i > 0 else ()
        beats.append(Beat(f"Keeping harmonics up to {n}, the root mean square error is {fmt(r, 3)}.",
                          show=(cid,), hide=hide, step=f"S{n}: RMS error {fmt(r, 3)}"))
    odd_only = kind in ("square", "triangle")
    beats.append(Beat("Only odd harmonics appear, because the wave has half-wave symmetry." if odd_only else
                      "Every harmonic appears, with amplitudes shrinking like one over n."))
    callouts, bands = (), ()
    g = e.get("gibbs") or {}
    if g:
        last = e["sums"][-1]
        lo_hi = [(min(a, b), max(a, b)) for a, b in zip(e["f"], last)]
        bands = (Band("err", upper=tuple((x, h) for x, (_, h) in zip(xs, lo_hi)),
                      lower=tuple((x, l) for x, (l, _) in zip(xs, lo_hi)), role="danger", label="error"),)
        span = yr[1] - yr[0]
        callouts = (Callout("gibbs", target=(g["x_peak"], g["peak"]),
                            text_at=(g["x_peak"] + 0.22 * (xs[-1] - xs[0]), min(yr[1] - 0.06 * span, g["peak"] + 0.10 * span)),
                            text=f"≈ {fmt(g['percent_of_jump'], 3)}% overshoot (Gibbs)", role="highlight"),)
        beats.append(Beat("The shaded gap is the error that remains, and it crowds next to the jump.", show=("err",)))
        beats.append(Beat(f"There the sum overshoots by about {fmt(g['percent_of_jump'], 3)} percent of the jump, "
                          "and more harmonics do not remove it.", show=("gibbs",)))
    plot = PlotView(title="Building a wave from sinusoids", x_range=padded_range(xs, 0.02), y_range=yr,
                    x_label="x", y_label="f(x)", curves=tuple(curves), beats=tuple(beats), bands=bands, callouts=callouts,
                    panel_title="Partial sums", evidence=("sums", "rms_error", "gibbs"))
    amps = e["amplitudes"][:12]
    frames = [(float(k), tuple(amps[:k] + [0.0] * (len(amps) - k)), (k - 1,)) for k in range(1, len(amps) + 1)]
    bars = BarsView(title="Harmonic amplitudes", values=tuple(amps), labels=tuple(f"n={k}" for k in range(1, len(amps) + 1)),
                    frames=tuple(frames),
                    beats=(Beat("Each bar is the amplitude of one harmonic, the size of the sinusoid it adds."),
                           Beat(f"The first harmonic dominates with amplitude {fmt(amps[0], 4)}; the rest fall off.",
                                animate=("bars", 0, len(frames) - 1))),
                    evidence=("amplitudes",))
    first = e["b"][0] if kind != "triangle" else e["a"][0]
    coef = "b" if kind != "triangle" else "a"
    return Teaching(
        hook="How can smooth sine waves add up to a wave with sharp corners or jumps?",
        intuition="Each harmonic fixes the shape at a finer scale; adding more of them refines the outline.",
        steps=(Step(r"$f(x) \approx \tfrac{a_0}{2} + \sum_{n} \big(a_n \cos n\omega_0 x + b_n \sin n\omega_0 x\big)$",
                    "A periodic function is a sum of harmonics."),
               Step(r"$a_n = \tfrac{2}{P}\int_P f\,\cos(n\omega_0 x)\,dx$",
                    "Each cosine coefficient measures how much of that harmonic the wave contains."),
               Step(r"$b_n = \tfrac{2}{P}\int_P f\,\sin(n\omega_0 x)\,dx$",
                    "The sine coefficients do the same for the sine harmonics."),
               Step(r"$\overline{(f - S_N)^2} = \tfrac{1}{2}\sum_{n>N} (a_n^2 + b_n^2)$",
                    "Dropping harmonics loses exactly their share of the power.")),
        visuals=(plot, bars),
        takeaway="A Fourier series rebuilds a periodic wave harmonic by harmonic, and the error shrinks as more are kept.",
        misconception=("more harmonics make the partial sum match the wave everywhere",
                       "near a jump the partial sums keep overshooting; convergence there is not uniform"),
        result_lines=(f"{coef}₁ = {fmt(first, 4)}", f"RMS error with {orders[-1]} harmonics = {fmt(e['rms_error'][-1], 3)}"),
        practice=(Practice(f"What is the amplitude of the first harmonic of this {_WAVE_NAMES[kind]}?", fmt(amps[0], 4),
                           "Read it from the coefficient formula."),),
        formal_note="For piecewise smooth f the series converges to f at continuity points and to the jump midpoint at jumps.",
        application="Harmonic analysis of power systems, audio synthesis and vibration spectra.")


FOURIER_SERIES = Capability(
    id="em.transforms_signals.fourier_series", domain="engineering_math", category=CAT,
    title="Fourier series of standard waves",
    summary="Synthesize square, sawtooth and triangle waves from harmonics and watch the error fall.",
    objectives=("Compute Fourier coefficients of a periodic wave", "Interpret partial sums and odd harmonics",
                "Relate the approximation error to the omitted harmonics"),
    topics=("Fourier series",),
    params=(p_choice("wave", "square", ("square", "sawtooth", "triangle"), "Periodic wave"),
            p_float("amplitude", 1.0, 0.5, 3.0, "Wave amplitude"),
            p_float("period", 2.0, 1.0, 10.0, "Period", unit="s"),
            p_int("n_max", 15, 5, 25, "Highest harmonic kept")),
    examples=({"wave": "square", "amplitude": 1.0, "period": 2.0, "n_max": 15},
              {"wave": "sawtooth", "amplitude": 2.0, "period": 4.0, "n_max": 11},
              {"wave": "triangle", "amplitude": 1.5, "period": 6.0, "n_max": 9}),
    invalid_examples=({"wave": "sine"}, {"n_max": 200}),
    assumptions=("Zero-mean periodic waves", "Real trigonometric series over one period centred at zero"),
    limitations=("Three standard waves; arbitrary waveforms are not accepted here",),
    compute=_fs_compute, oracle=_fs_oracle, teach=_fs_teach,
    oracle_method="Exact SymPy coefficient integrals and the Parseval error identity", result_kind="exact",
    difficulty="introductory", visual_family="plot")


# ============================================================================ Gibbs phenomenon


def _gibbs_orders(n_max: int) -> list[int]:
    return sorted({max(5, (n_max // 8) | 1), max(7, (n_max // 4) | 1), max(9, (n_max // 2) | 1), n_max})


def _gibbs_compute(p):
    amp, n_max = p["amplitude"], p["n_max"]
    orders = _gibbs_orders(n_max)
    g = sg.gibbs_overshoot(orders, amplitude=amp)
    sw = sg.standard_wave("square", n_harmonics=n_max, amplitude=amp)
    x_hi = 4 * math.pi / (orders[0] + 1)
    xs = np.linspace(-0.25 * x_hi, x_hi, 241)
    sums = [_sub(sg.fourier_partial_sum(sw["coefficients"], xs, n)) for n in orders]
    rows = g["rows"]
    return {"orders": orders, "x": _sub(xs), "sums": sums, "x_peak": [r["x_peak"] for r in rows],
            "peak": [r["peak"] for r in rows], "overshoot_fraction": [r["overshoot_fraction"] for r in rows],
            "overshoot_percent": [100 * r["overshoot_fraction"] for r in rows], "limit_fraction": g["limit_fraction"],
            "limit_percent": 100 * g["limit_fraction"], "jump": 2 * amp}


def _gibbs_oracle(p, e):
    amp = p["amplitude"]
    out = [close("limit_is_si_pi", e["limit_fraction"], ref.gibbs_limit_exact(), tol=1e-9, method="Si(pi)/pi - 1/2 (SymPy)")]
    for n, xp, peak in zip(e["orders"], e["x_peak"], e["peak"]):
        x_exact = math.pi / (n + 1)  # S_N'(x) ∝ sin((N+1)x) / sin x vanishes first at π/(N+1)
        direct = 4 * amp / math.pi * sum(math.sin(k * x_exact) / k for k in range(1, n + 1, 2))
        out.append(close(f"peak_location_N{n}", xp, x_exact, tol=1e-4, method="first zero of the derivative"))
        out.append(close(f"peak_height_N{n}", peak, direct, tol=1e-8, method="direct sum at π/(N+1)"))
    out.append(holds("overshoot_persists", min(e["overshoot_fraction"]) > 0.08,
                     f"overshoot fractions {[round(v, 4) for v in e['overshoot_fraction']]}"))
    out.append(close("approaches_limit", e["overshoot_fraction"][-1], ref.gibbs_limit_exact(), tol=6e-3 / 0.09 * 0.09,
                     method="largest order within 0.006 of the limit"))
    return out


def _gibbs_teach(p, e):
    orders, xs = e["orders"], e["x"]
    ys = [v for s in e["sums"] for v in s] + list(e["peak"])
    curves, beats = [], []
    for i, (n, s) in enumerate(zip(orders, e["sums"])):
        curves.append(Curve(f"s{n}", points=_series(xs, s), role="highlight" if i == len(orders) - 1 else "primary",
                            label=f"S{n}"))
    mover = Mover("peak", tuple((float(n), (xp, pk)) for n, xp, pk in zip(orders, e["x_peak"], e["peak"])),
                  role="highlight", label="first peak")
    level = Segment("level", (xs[0], p["amplitude"]), (xs[-1], p["amplitude"]), role="tertiary", arrow=False,
                    dashed=True, label="wave level")
    beats.append(Beat(f"Zoom in next to the jump of a square wave of height {fmt(p['amplitude'])}.", show=("level",)))
    for i, (n, pct) in enumerate(zip(orders, e["overshoot_percent"])):
        beats.append(Beat(f"With harmonics up to {n}, the first peak overshoots by {fmt(pct, 3)} percent of the jump.",
                          show=(f"s{n}",) + (("peak",) if i == 0 else ()), hide=(f"s{orders[i - 1]}",) if i else (),
                          step=f"N = {n}: overshoot {fmt(pct, 3)}%"))
    beats.append(Beat("Follow the peak as harmonics are added: it slides toward the jump but never gets lower.",
                      animate=("peak", 0, len(orders) - 1)))
    beats.append(Beat(f"The overshoot tends to {fmt(e['limit_percent'], 3)} percent of the jump: the Gibbs phenomenon.",
                      step=f"limit: {fmt(e['limit_percent'], 3)}% of the jump"))
    plot = PlotView(title="The overshoot that never goes away", x_range=padded_range(xs, 0.02),
                    y_range=padded_range(ys + [0.0], 0.1), x_label="x", y_label="S_N(x)", curves=tuple(curves),
                    segments=(level,), movers=(mover,), beats=tuple(beats), panel_title="Gibbs phenomenon",
                    evidence=("overshoot_percent", "x_peak", "peak"))
    table = TableView(title="Overshoot versus number of harmonics", headers=("N", "peak position", "peak value", "overshoot"),
                      rows=tuple((str(n), fmt(xp, 4), fmt(pk, 4), f"{fmt(pct, 3)}%") for n, xp, pk, pct in
                                 zip(orders, e["x_peak"], e["peak"], e["overshoot_percent"])),
                      beats=(Beat("The table confirms it: the peak position shrinks, the overshoot height does not."),),
                      evidence=("x_peak", "peak", "overshoot_percent"))
    return Teaching(
        hook="Add more and more harmonics to a square wave. Does the wiggle next to the jump eventually disappear?",
        intuition="The partial sums converge at every fixed point, but the ripple squeezes toward the jump instead of shrinking.",
        steps=(Step("S_N(x) = (4A/π) Σ_{odd k ≤ N} sin(kx)/k", "Square-wave partial sums use odd sine harmonics."),
               Step("first peak at x = π/(N+1)", "The first maximum moves toward the jump as N grows."),
               Step("overshoot → Si(π)/π − 1/2 of the jump", "Its height tends to a fixed fraction of the jump.")),
        visuals=(plot, table),
        takeaway="Fourier partial sums converge pointwise but not uniformly at a jump: a fixed overshoot survives.",
        misconception=("the Gibbs overshoot is a rounding error that more harmonics remove",
                       "it is a property of truncated series: its height tends to a fixed fraction of the jump"),
        result_lines=(f"overshoot with {orders[-1]} harmonics = {fmt(e['overshoot_percent'][-1], 3)}% of the jump",
                      f"limit = {fmt(e['limit_percent'], 3)}% of the jump"),
        practice=(Practice(f"Where is the first peak of the partial sum with harmonics up to {orders[-1]}?",
                           fmt(e["x_peak"][-1], 4), "It sits at π divided by N plus one."),),
        formal_note="Convergence is uniform on closed intervals avoiding the jump; σ-factors or windows suppress the overshoot.",
        application="Ringing in truncated filters, MRI artifacts and band-limited digital audio near transients.")


GIBBS = Capability(
    id="em.transforms_signals.gibbs_phenomenon", domain="engineering_math", category=CAT,
    title="The Gibbs phenomenon",
    summary="Measure the square-wave overshoot near a jump and see it persist as harmonics are added.",
    objectives=("Locate the first overshoot of a partial sum", "Explain why the overshoot height does not vanish",
                "Distinguish pointwise from uniform convergence"),
    topics=("Gibbs phenomenon",),
    params=(p_float("amplitude", 1.0, 0.5, 3.0, "Square-wave amplitude"),
            p_int("n_max", 41, 9, 101, "Highest odd harmonic")),
    examples=({"amplitude": 1.0, "n_max": 41}, {"amplitude": 2.0, "n_max": 21}, {"amplitude": 0.5, "n_max": 101}),
    invalid_examples=({"n_max": 40}, {"amplitude": 9.0}),
    assumptions=("Unit-period-2π square wave A·sign(sin x)", "Partial sums over odd harmonics up to N"),
    limitations=("Square wave only; the limit fraction applies to any jump discontinuity",),
    compute=_gibbs_compute, oracle=_gibbs_oracle, teach=_gibbs_teach,
    oracle_method="Exact Si(π) limit, analytic peak location π/(N+1), direct sum at that point", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.transforms_signals.fourier_series",),
    cross_check=lambda p: _odd(p["n_max"]), visual_family="plot")


def _odd(n):
    if n % 2 == 0:
        raise ValueError("n_max must be odd (square waves contain only odd harmonics)")


# ============================================================================ continuous Fourier transform

_PULSES = {"gaussian": "Gaussian pulse", "rectangular": "rectangular pulse", "one_sided_exponential": "decaying exponential"}


def _pulse_expr(kind: str, w: float) -> tuple[str, tuple[float, float]]:
    if kind == "gaussian":
        return f"exp(-t**2/{w!r}**2)", (-10.0, 10.0)
    if kind == "rectangular":
        return f"(abs(t) <= {w / 2!r})", (-10.0, 10.0)
    return f"exp(-t/{w!r})*(t >= 0)", (-2.0, 40.0)


def _ft_compute(p):
    kind, w = p["pulse"], p["width"]
    out = {"widths": [w, w / 2], "spectra": [], "pulses": [], "areas": []}
    fmax = 3.0 / w * 2
    freqs = np.linspace(-fmax, fmax, 121)
    out["freqs"] = _sub(freqs, 121)
    for width in (w, w / 2):
        expr, win = _pulse_expr(kind, width)
        r = sg.continuous_fourier_transform(expr, freqs, window=win, n_grid=16001)
        out["spectra"].append([_cpair(z) for z in r["X"]])
        out["areas"].append(float(abs(r["X"][60])))
        tt = np.linspace(-2.5 * w, 2.5 * w, 201)
        out["pulses"].append(_sub(compile_expr(expr, ("t",))(t=tt), 201))
        out["t"] = _sub(tt, 201)
    out["magnitudes"] = [[math.hypot(*z) for z in s] for s in out["spectra"]]
    return out


def _ft_oracle(p, e):
    kind = p["pulse"]
    out = []
    f = np.array(e["freqs"])
    for width, spec, area in zip(e["widths"], e["spectra"], e["areas"]):
        X = np.array([_cx(z) for z in spec])
        if kind == "gaussian":
            exact = ref.gaussian_ft(1 / width ** 2, f)
            tol = 1e-6
        elif kind == "rectangular":
            exact = ref.rect_ft(width, f)
            tol = 2e-3
        else:
            exact = ref.one_sided_exp_ft(1 / width, f)
            tol = 2e-3
        out.append(all_close(f"spectrum_width_{fmt(width)}", np.c_[X.real, X.imag], np.c_[np.real(exact), np.imag(exact)],
                             tol=tol, method="closed-form transform pair"))
        out.append(close(f"dc_equals_area_{fmt(width)}", area, abs(complex(exact[60])), tol=tol, method="X(0) = ∫x(t)dt"))
    return out


def _ft_teach(p, e):
    kind, w = p["pulse"], p["width"]
    name = _PULSES[kind]
    t, (x1, x2) = e["t"], e["pulses"]
    f, (m1, m2) = e["freqs"], e["magnitudes"]
    time_view = PlotView(
        title=f"A {name} and a pulse half as wide", x_range=padded_range(t, 0.02), y_range=padded_range(x1 + x2, 0.1),
        x_label="t", y_label="x(t)",
        curves=(Curve("wide", points=_series(t, x1), role="primary", label=f"width {fmt(w)}"),
                Curve("narrow", points=_series(t, x2), role="highlight", label=f"width {fmt(w / 2)}")),
        beats=(Beat(f"Start with a {name} of width {fmt(w)} in time.", show=("wide",)),
               Beat(f"Now squeeze it to width {fmt(w / 2)}: the same shape, twice as fast.", show=("narrow",))),
        evidence=("pulses",))
    peak = Marker("dc", (0.0, e["areas"][0]), role="secondary", label="X(0)")
    spec_view = PlotView(
        title="Their spectra: magnitude |X(f)|", x_range=padded_range(f, 0.02), y_range=padded_range(m1 + m2 + [0.0], 0.08),
        x_label="frequency f", y_label="|X(f)|",
        curves=(Curve("wide_spec", points=_series(f, m1), role="primary", label=f"width {fmt(w)}"),
                Curve("narrow_spec", points=_series(f, m2), role="highlight", label=f"width {fmt(w / 2)}")),
        markers=(peak,),
        beats=(Beat("The Fourier transform measures how much of each frequency the pulse contains."),
               Beat(f"For the wider pulse the spectrum is tall and narrow; its value at zero, {fmt(e['areas'][0], 4)}, "
                    "is the area under the pulse.", show=("wide_spec", "dc"), step=f"X(0) = area = {fmt(e['areas'][0], 4)}"),
               Beat(f"The narrower pulse has half the area, {fmt(e['areas'][1], 4)}, and a spectrum spread twice as wide.",
                    show=("narrow_spec",), step=f"half width → X(0) = {fmt(e['areas'][1], 4)}, twice the spread"),
               Beat("Short in time means broad in frequency: that is time-frequency duality.",
                    step="x(at) ↔ (1/|a|) X(f/a)")),
        panel_title="Time-frequency duality", evidence=("magnitudes", "areas"))
    return Teaching(
        hook="Why does a short click contain every pitch, while a long hum contains only one?",
        intuition="The transform correlates the signal with every frequency; fast features need fast sinusoids to build them.",
        steps=(Step("X(f) = ∫ x(t) e^{−i2πft} dt", "The transform weighs the signal against each frequency."),
               Step("X(0) = ∫ x(t) dt", "At zero frequency it is simply the area."),
               Step("x(at) ↔ (1/|a|) X(f/a)", "Compressing time stretches frequency by the same factor.")),
        visuals=(spec_view, time_view),
        takeaway="The Fourier transform turns a pulse into a spectrum; narrower pulses have proportionally wider spectra.",
        misconception=("a pulse has a single frequency", "a finite pulse spreads over a continuous band of frequencies"),
        result_lines=(f"X(0) = {fmt(e['areas'][0], 4)} for width {fmt(w)}", f"X(0) = {fmt(e['areas'][1], 4)} for width {fmt(w / 2)}"),
        practice=(Practice(f"What is X(0) for the {name} of width {fmt(w)}?", fmt(e["areas"][0], 4),
                           "It equals the area under the pulse."),),
        formal_note="Computed by trapezoid quadrature on a finite window; rectangular edges add an O(Δt) error.",
        application="Radar pulse design, bandwidth of digital communications and the uncertainty principle.")


FOURIER_TRANSFORM = Capability(
    id="em.transforms_signals.fourier_transform", domain="engineering_math", category=CAT,
    title="The Fourier transform of a pulse",
    summary="Transform Gaussian, rectangular and exponential pulses and see time-frequency duality.",
    objectives=("Compute the spectrum of a pulse", "Interpret X(0) as the area", "Explain time-frequency scaling"),
    topics=("Fourier transform",),
    params=(p_choice("pulse", "gaussian", tuple(_PULSES), "Pulse shape"),
            p_float("width", 1.0, 0.25, 2.0, "Pulse width parameter", unit="s")),
    examples=({"pulse": "gaussian", "width": 1.0}, {"pulse": "rectangular", "width": 1.5},
              {"pulse": "one_sided_exponential", "width": 0.5}),
    invalid_examples=({"pulse": "triangle"}, {"width": 5.0}),
    assumptions=("Ordinary frequency convention X(f) = ∫x(t)e^{−i2πft}dt", "Pulses negligible outside the window"),
    limitations=("Numerical quadrature on a finite window",),
    compute=_ft_compute, oracle=_ft_oracle, teach=_ft_teach,
    oracle_method="Closed-form transform pairs (Gaussian, sinc, 1/(a+i2πf))", result_kind="numerical",
    difficulty="intermediate", prerequisites=("em.transforms_signals.fourier_series",), visual_family="plot")


# ============================================================================ DFT spectrum


def _dft_compute(p):
    n, comps = p["n"], [(p["a1"], p["f1"]), (p["a2"], p["f2"])]
    t = np.arange(n) / n
    x = sg.sum_of_sinusoids(comps, t)
    spec = sg.spectrum(x, fs=float(n))
    hd = sg.harmonic_decomposition(x, fs=float(n), top_k=2)
    pe = sg.parseval_energy(x)
    return {"t": t, "x": x, "freqs": spec["freqs"], "amplitude": spec["amplitude"],
            "components": [{"freq": c["freq"], "amplitude": c["amplitude"]} for c in hd["components"]],
            "time_energy": pe["time_energy"], "frequency_energy": pe["frequency_energy"]}


def _dft_oracle(p, e):
    x = np.array(e["x"])
    n = x.size
    X = ref.fft_oracle(x)
    amp = np.abs(X[: n // 2 + 1]) / n
    amp[1:] *= 2
    if n % 2 == 0:
        amp[-1] /= 2
    found = sorted((c["freq"], c["amplitude"]) for c in e["components"])
    truth = sorted([(float(p["f1"]), p["a1"]), (float(p["f2"]), p["a2"])])
    return [all_close("amplitude_spectrum", e["amplitude"], amp, tol=1e-9, method="numpy.fft"),
            all_close("recovered_components", found, truth, tol=1e-9, method="the frequencies and amplitudes synthesized"),
            close("parseval", e["frequency_energy"], float(np.sum(x ** 2)), tol=1e-9, method="Σx² directly")]


def _dft_teach(p, e):
    n, amps = p["n"], e["amplitude"]
    labels = tuple(f"{fmt(f)}" for f in e["freqs"])
    shown = len(amps)
    if shown > 16:
        amps, labels = amps[:16], labels[:16]
        shown = 16
    frames = [(float(k), tuple(amps[:k + 1] + [0.0] * (shown - k - 1)), (k,)) for k in range(shown)]
    c1, c2 = sorted(e["components"], key=lambda c: c["freq"])
    sig = PlotView(title="The sampled signal", x_range=(-0.02, 1.0), y_range=padded_range(e["x"], 0.1), x_label="t (s)",
                   y_label="x[n]", curves=(Curve("x", points=_series(e["t"], e["x"]), role="primary", label="x[n]"),),
                   beats=(Beat(f"Here are {n} samples taken over one second: a mixture of two tones."),),
                   evidence=("x",))
    bars = BarsView(
        title="Amplitude spectrum from the DFT", values=tuple(amps), labels=labels, frames=tuple(frames),
        beats=(Beat("The DFT compares the samples with a cosine and sine at every whole-number frequency."),
               Beat("Scan the frequencies one by one: most bins come out zero.", animate=("bars", 0, shown - 1)),
               Beat(f"Two bins light up: {fmt(c1['freq'])} hertz with amplitude {fmt(c1['amplitude'], 4)}.",
                    step=f"{fmt(c1['freq'])} Hz → amplitude {fmt(c1['amplitude'], 4)}"),
               Beat(f"And {fmt(c2['freq'])} hertz with amplitude {fmt(c2['amplitude'], 4)}: the recipe is recovered.",
                    step=f"{fmt(c2['freq'])} Hz → amplitude {fmt(c2['amplitude'], 4)}"),
               Beat(f"Energy agrees in both domains: {fmt(e['time_energy'], 5)} in time and in frequency.",
                    step=f"Parseval: Σx² = {fmt(e['time_energy'], 5)}")),
        panel_title="Harmonic decomposition", evidence=("amplitude", "components"))
    return Teaching(
        hook="Given only a list of numbers from a microphone, how can you tell which notes were played?",
        intuition="Hold up a sinusoid at each frequency and measure how well the samples line up with it.",
        steps=(Step("X[k] = Σ x[n] e^{−2πikn/N}", "Each bin correlates the samples with one frequency."),
               Step("amplitude = 2|X[k]|/N for 0 < k < N/2", "Scaling turns a bin into the sinusoid's amplitude."),
               Step("Σ|x[n]|² = (1/N) Σ|X[k]|²", "Parseval: energy is the same in both domains.")),
        visuals=(bars, sig),
        takeaway="The DFT splits sampled data into sinusoids; peaks reveal the frequencies and amplitudes present.",
        misconception=("the DFT returns the frequencies directly as numbers", "it returns bin weights; peaks must be read off and scaled"),
        result_lines=(f"{fmt(c1['freq'])} Hz: amplitude {fmt(c1['amplitude'], 4)}", f"{fmt(c2['freq'])} Hz: amplitude {fmt(c2['amplitude'], 4)}"),
        practice=(Practice("Which frequency carries the larger amplitude?",
                           f"{fmt(max(e['components'], key=lambda c: c['amplitude'])['freq'])} Hz", "Compare the two peaks."),),
        formal_note="Frequencies here fall exactly on bins; off-bin tones leak into neighbouring bins.",
        application="Spectrum analyzers, vibration diagnostics and audio equalizers.")


def _dft_check(p):
    if p["f1"] == p["f2"] or abs(p["f1"] - p["f2"]) < 2:
        raise ValueError("the two tones must differ by at least 2 Hz so their peaks are separate")
    if max(p["f1"], p["f2"]) >= p["n"] // 2:
        raise ValueError("tone frequencies must be below n/2 (the Nyquist frequency for one second of samples)")


DFT = Capability(
    id="em.transforms_signals.dft_spectrum", domain="engineering_math", category=CAT,
    title="The discrete Fourier transform and harmonic decomposition",
    summary="Recover the tones in a sampled signal from its DFT amplitude spectrum.",
    objectives=("Compute a DFT amplitude spectrum", "Read frequencies and amplitudes from peaks", "Check Parseval's identity"),
    topics=("Discrete Fourier transform", "Harmonic decomposition", "Frequency-domain interpretation"),
    params=(p_int("n", 24, 16, 30, "Samples in one second (sampling rate in Hz)"),
            p_int("f1", 3, 1, 14, "First tone frequency (Hz)"), p_float("a1", 1.0, 0.5, 2.5, "First tone amplitude"),
            p_int("f2", 7, 1, 14, "Second tone frequency (Hz)"), p_float("a2", 0.6, 0.5, 2.5, "Second tone amplitude")),
    examples=({"n": 24, "f1": 3, "a1": 1.0, "f2": 7, "a2": 0.6}, {"n": 30, "f1": 2, "a1": 2.0, "f2": 11, "a2": 1.5},
              {"n": 16, "f1": 5, "a1": 0.8, "f2": 1, "a2": 1.2}),
    invalid_examples=({"f1": 5, "f2": 5}, {"n": 16, "f1": 3, "f2": 9}),
    assumptions=("One-second record, tones on exact DFT bins", "Real cosine tones"),
    limitations=("On-bin tones only; leakage is not shown",),
    compute=_dft_compute, oracle=_dft_oracle, teach=_dft_teach,
    oracle_method="numpy.fft amplitude spectrum, the synthesized tone recipe, direct energy sum", result_kind="exact",
    difficulty="introductory", cross_check=_dft_check, visual_family="bars")


# ============================================================================ FFT


def _fft_compute(p):
    r = sg.fft_radix2(p["x"])
    n = len(p["x"])
    stages = [np.abs(s) for s in r.stages]
    return {"spectrum": [_cpair(z) for z in r.spectrum], "magnitude": np.abs(r.spectrum),
            "stage_magnitudes": stages, "bit_reversed_order": r.bit_reversed_order, "n": n,
            "n_stages": len(r.butterflies), "fft_mults": n // 2 * len(r.butterflies), "dft_mults": n * n}


def _fft_oracle(p, e):
    X = ref.fft_oracle(p["x"])
    got = np.array([_cx(z) for z in e["spectrum"]])
    n = len(p["x"])
    return [all_close("matches_numpy_fft", np.c_[got.real, got.imag], np.c_[X.real, X.imag], tol=1e-9, method="numpy.fft"),
            holds("log2_stages", 2 ** e["n_stages"] == n, f"{e['n_stages']} stages for N = {n}", "N = 2^stages"),
            close("dc_bin_is_sum", got[0].real, float(np.sum(p["x"])), tol=1e-9, method="X[0] = sum x[n]")]


def _fft_teach(p, e):
    n = e["n"]
    stages = e["stage_magnitudes"]
    frames = tuple((float(k), tuple(s), ()) for k, s in enumerate(stages))
    bars = BarsView(
        title="Magnitudes through the butterfly stages", values=tuple(stages[0]),
        labels=tuple(str(i) for i in range(n)), frames=frames,
        beats=(Beat(f"First reorder the {n} samples by reversing the bits of each index.",
                    step="bit-reversed order: " + ", ".join(str(i) for i in e["bit_reversed_order"])),
               Beat(f"Each stage combines pairs with a twiddle factor: {e['n_stages']} stages in total.",
                    animate=("bars", 0, len(stages) - 1), step=f"{e['n_stages']} stages of N/2 butterflies"),
               Beat(f"After the last stage the bars are the DFT magnitudes; bin zero is the sum of the samples, "
                    f"{fmt(e['magnitude'][0], 4)}.", step=f"|X[0]| = {fmt(e['magnitude'][0], 4)}")),
        panel_title="Radix-2 FFT", evidence=("stage_magnitudes", "magnitude"))
    table = TableView(title="Work needed", headers=("method", "complex multiplications"),
                      rows=(("direct DFT, N²", str(e["dft_mults"])), ("FFT, (N/2)·log₂N", str(e["fft_mults"]))),
                      beats=(Beat(f"A direct DFT needs {e['dft_mults']} multiplications; the FFT needs {e['fft_mults']}."),),
                      evidence=("dft_mults", "fft_mults"))
    return Teaching(
        hook="A direct DFT of a million samples needs a trillion multiplications. How does your phone do it instantly?",
        intuition="Split the samples into even and odd halves; two half-size DFTs plus a cheap combine give the full one.",
        steps=(Step("X[k] = E[k] + W^k O[k],  X[k + N/2] = E[k] − W^k O[k]",
                    "One butterfly reuses the two half-size transforms."),
               Step("repeat log₂N times", "Halving repeatedly gives log base two of N stages."),
               Step("cost ≈ (N/2)·log₂N multiplications", "Each stage needs N/2 twiddle multiplications.")),
        visuals=(bars, table),
        takeaway="The FFT computes the same DFT by recursive halving, cutting the cost from N² to about N log N.",
        misconception=("the FFT is an approximation of the DFT", "it gives exactly the same numbers, only faster"),
        result_lines=(f"N = {n}: {e['fft_mults']} versus {e['dft_mults']} multiplications",),
        practice=(Practice(f"How many butterfly stages does a length-{n} FFT need?", str(e["n_stages"]), "log base two of N."),),
        application="Every spectrum analyzer, OFDM modem (Wi-Fi, 4G/5G) and fast convolution routine.")


def _pow2(x):
    n = len(x)
    if n & (n - 1):
        raise ValueError("the radix-2 FFT needs a length of 4, 8 or 16")


FFT = Capability(
    id="em.transforms_signals.fft_butterflies", domain="engineering_math", category=CAT,
    title="The fast Fourier transform",
    summary="Follow the radix-2 butterfly stages and compare the cost with a direct DFT.",
    objectives=("Explain even/odd splitting", "Trace the butterfly stages", "Compare N² with N log N cost"),
    topics=("Fast Fourier transform",),
    params=(p_vector("x", [1.0, 2.0, 0.0, -1.0, 3.0, 0.0, 1.0, -2.0], -5, 5, 4, 16, "Samples (length 4, 8 or 16)"),),
    examples=({"x": [1.0, 2.0, 0.0, -1.0, 3.0, 0.0, 1.0, -2.0]}, {"x": [1.0, 0.0, -1.0, 0.0]},
              {"x": [0.5, 1.0, 1.5, 2.0, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0, -1.5, -1.0, -0.5]}),
    invalid_examples=({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, {"x": [1.0, 2.0]}),
    assumptions=("Radix-2 decimation in time",), limitations=("Lengths 4, 8 and 16 for display",),
    compute=_fft_compute, oracle=_fft_oracle, teach=_fft_teach,
    oracle_method="numpy.fft and the DC-bin identity", result_kind="exact", difficulty="intermediate",
    prerequisites=("em.transforms_signals.dft_spectrum",), cross_check=lambda p: _pow2(p["x"]), visual_family="bars")


# ============================================================================ convolution


def _conv_compute(p):
    x, h = p["x"], p["h"]
    y = sg.convolve(x, h)
    partial = []
    for k in range(len(x)):
        xk = [v if i <= k else 0.0 for i, v in enumerate(x)]
        partial.append(sg.convolve(xk, h))
    return {"y": y, "partial": partial, "sum_x": float(np.sum(x)), "sum_h": float(np.sum(h)), "sum_y": float(np.sum(y))}


def _conv_oracle(p, e):
    return [all_close("matches_numpy_convolve", e["y"], ref.convolve_oracle(p["x"], p["h"]), tol=1e-9, method="numpy.convolve"),
            close("sum_rule", e["sum_y"], e["sum_x"] * e["sum_h"], tol=1e-9, method="sum(y) = sum(x) * sum(h)"),
            all_close("superposition_complete", e["partial"][-1], e["y"], tol=1e-9, method="last partial = full output")]


def _conv_teach(p, e):
    x, h, y = p["x"], p["h"], e["y"]
    m = len(y)
    frames = ((0.0, tuple([0.0] * m), ()),) + tuple(
        (float(k + 1), tuple(s), tuple(range(k, k + len(h)))) for k, s in enumerate(e["partial"]))
    bars = BarsView(
        title="Output built from shifted copies of h", values=tuple(y), labels=tuple(f"y[{i}]" for i in range(m)),
        frames=frames,
        beats=(Beat(f"The input has {len(x)} samples and the impulse response has {len(h)}."),
               Beat(f"Sample zero, {fmt(x[0])}, launches a copy of h scaled by {fmt(x[0])}.", animate=("bars", 0, 1),
                    step=f"x[0]·h shifted by 0"),
               Beat("Every later sample launches its own scaled copy, shifted by its position; the copies add.",
                    animate=("bars", 1, len(frames) - 1), step="y = Σ x[k] · h shifted by k"),
               Beat(f"The finished output has {m} samples, and its sum {fmt(e['sum_y'], 4)} equals the product of the "
                    f"input sums.", step=f"Σy = {fmt(e['sum_x'], 4)} × {fmt(e['sum_h'], 4)} = {fmt(e['sum_y'], 4)}")),
        panel_title="Shift, scale, add", evidence=("y", "partial"))
    table = TableView(title="Input and impulse response", headers=("n", "x[n]", "h[n]"),
                      rows=tuple((str(i), fmt(x[i], 3) if i < len(x) else "", fmt(h[i], 3) if i < len(h) else "")
                                 for i in range(max(len(x), len(h)))),
                      beats=(Beat("Here are the two sequences being convolved."),), evidence=())
    return Teaching(
        hook="An echo in a hall, a blurred photo and a moving average: what single operation describes them all?",
        intuition="Every input sample triggers the system's response; the output is all those responses added up.",
        steps=(Step("y[n] = Σₖ x[k] h[n − k]", "Convolution sums scaled, shifted impulse responses."),
               Step("length(y) = length(x) + length(h) − 1", "The output is as long as both supports combined."),
               Step("Σy = (Σx)(Σh)", "Summing both sides gives the product of the sums.")),
        visuals=(bars, table),
        takeaway="A linear time-invariant system's output is the convolution of the input with its impulse response.",
        misconception=("convolution multiplies the sequences entry by entry",
                       "each output mixes many input samples through shifted copies of h"),
        result_lines=("y = (" + ", ".join(fmt(v, 3) for v in y) + ")",),
        practice=(Practice("What is y[0]?", fmt(y[0], 4), "Only x[0]·h[0] contributes to the first output."),
                  Practice("How many samples does the output have?", str(m), "Add the lengths and subtract one.")),
        application="Digital filters, reverb, image blurring and probability of sums of random variables.")


CONVOLUTION = Capability(
    id="em.transforms_signals.convolution", domain="engineering_math", category=CAT,
    title="Discrete convolution", summary="Build a convolution as a superposition of shifted, scaled impulse responses.",
    objectives=("Compute a discrete convolution", "Interpret it as superposition of impulse responses"),
    topics=("Convolution",),
    params=(p_vector("x", [1.0, 2.0, -1.0, 0.5], -4, 4, 2, 8, "Input sequence"),
            p_vector("h", [1.0, 0.5, 0.25], -4, 4, 2, 5, "Impulse response")),
    examples=({"x": [1.0, 2.0, -1.0, 0.5], "h": [1.0, 0.5, 0.25]}, {"x": [1.0, 1.0, 1.0, 1.0, 1.0], "h": [0.5, 0.5]},
              {"x": [2.0, -1.0, 0.0, 3.0], "h": [1.0, -1.0, 1.0]}),
    invalid_examples=({"x": [1.0]}, {"h": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}),
    assumptions=("Finite causal sequences starting at n = 0",), limitations=("Up to 8 input and 5 response samples",),
    compute=_conv_compute, oracle=_conv_oracle, teach=_conv_teach,
    oracle_method="numpy.convolve and the sum rule", result_kind="exact", difficulty="introductory", visual_family="bars")


# ============================================================================ correlation

_RX_LEN = 20


def _corr_compute(p):
    tpl = list(p["template"])
    d = p["delay"]
    rx = np.zeros(_RX_LEN)
    rx[d:d + len(tpl)] = tpl
    rx = rx + p["noise"] * rng(p["seed"]).normal(size=_RX_LEN)
    r = sg.cross_correlate(rx, tpl)
    keep = (r["lags"] >= 0) & (r["lags"] <= _RX_LEN - len(tpl))
    return {"received": rx, "lags": r["lags"][keep], "values": r["values"][keep], "peak_lag": r["peak_lag"],
            "peak_value": float(np.max(np.abs(r["values"]))), "found": r["peak_lag"] == d,
            "full_values": r["values"]}


def _corr_oracle(p, e):
    full = ref.correlate_oracle(e["received"], p["template"])
    lags = np.arange(full.size) - (len(p["template"]) - 1)
    return [all_close("matches_numpy_correlate", e["full_values"], full, tol=1e-10, method="numpy.correlate"),
            holds("peak_lag", e["peak_lag"] == int(lags[int(np.argmax(np.abs(full)))]),
                  f"engine {e['peak_lag']} vs oracle argmax", "argmax of the oracle correlation"),
            holds("delay_recovered_flag", e["found"] == (e["peak_lag"] == p["delay"]), "flag consistent with true delay")]


def _corr_teach(p, e):
    lags, vals = e["lags"], e["values"]
    peak_i = lags.index(e["peak_lag"]) if e["peak_lag"] in lags else int(np.argmax(vals))
    mover = Mover("probe", tuple((float(k), (float(k), float(v))) for k, v in zip(lags, vals)), role="highlight",
                  label="slide")
    rv = PlotView(
        title="Sliding the template along the received signal", x_range=padded_range(lags, 0.04),
        y_range=padded_range(vals + [0.0], 0.1), x_label="lag", y_label="correlation",
        curves=(Curve("corr", points=tuple((float(k), float(v)) for k, v in zip(lags, vals)), role="primary",
                      label="r[lag]"),),
        markers=(Marker("best", (float(lags[peak_i]), float(vals[peak_i])), role="highlight", label="peak"),),
        movers=(mover,),
        beats=(Beat("Slide a copy of the template along the received signal and multiply-add at every lag.", show=("probe",)),
               Beat("Most lags give small values: the shapes do not line up.", animate=("probe", 0, len(lags) - 1),
                    show=("corr",)),
               Beat(f"The largest value, {fmt(e['peak_value'], 4)}, occurs at lag {e['peak_lag']}.", show=("best",),
                    step=f"peak at lag {e['peak_lag']}"),
               Beat(f"The true delay was {p['delay']}, so the pulse was found." if e["found"] else
                    f"The true delay was {p['delay']}: the noise was strong enough to fool the detector.",
                    step="delay recovered" if e["found"] else "detection failed")),
        panel_title="Cross-correlation", evidence=("values", "peak_lag"))
    n = list(range(_RX_LEN))
    sig = PlotView(title="The received signal", x_range=(-0.5, _RX_LEN - 0.5), y_range=padded_range(e["received"], 0.1),
                   x_label="n", y_label="received",
                   curves=(Curve("rx", points=tuple((float(i), float(v)) for i, v in zip(n, e["received"])), role="primary",
                                 label="received"),),
                   beats=(Beat(f"The template is hidden somewhere in this noisy record of {_RX_LEN} samples."),),
                   evidence=("received",))
    return Teaching(
        hook="A radar echo comes back buried in noise. How do you find exactly when it arrived?",
        intuition="Slide the known pulse along the recording; where it lines up, every product is positive and the sum peaks.",
        steps=(Step("r[k] = Σₙ y[n + k] · s[n]", "Correlation measures similarity at each shift."),
               Step("delay estimate = argmax r[k]", "The best alignment marks the arrival."),
               Step("correlation = convolution with a reversed template", "It is a matched filter.")),
        visuals=(rv, sig),
        takeaway="Cross-correlation finds a known shape inside a signal by its peak over all shifts.",
        misconception=("correlation and convolution are the same", "correlation does not flip the template; convolution does"),
        result_lines=(f"peak lag = {e['peak_lag']} (true delay {p['delay']})",),
        practice=(Practice("At which lag does the correlation peak?", str(e["peak_lag"]), "Find the largest value."),),
        application="Radar and sonar ranging, GPS code acquisition and time-delay estimation.")


def _corr_check(p):
    if p["delay"] + len(p["template"]) > _RX_LEN:
        raise ValueError(f"delay plus template length must fit in {_RX_LEN} samples")


CORRELATION = Capability(
    id="em.transforms_signals.cross_correlation", domain="engineering_math", category=CAT,
    title="Cross-correlation and delay estimation",
    summary="Find a known pulse inside a noisy record from the peak of the cross-correlation.",
    objectives=("Compute a cross-correlation", "Estimate a delay from the correlation peak", "Contrast with convolution"),
    topics=("Correlation",),
    params=(p_vector("template", [1.0, 2.0, 3.0, 2.0, 1.0], -4, 4, 3, 6, "Known pulse shape"),
            p_int("delay", 7, 0, 16, "True delay in samples"), p_float("noise", 0.3, 0.0, 0.6, "Noise standard deviation"),
            p_int("seed", 3, 0, 9999, "Noise seed")),
    examples=({"template": [1.0, 2.0, 3.0, 2.0, 1.0], "delay": 7, "noise": 0.3, "seed": 3},
              {"template": [1.0, -1.0, 1.0, 1.0], "delay": 12, "noise": 0.2, "seed": 11},
              {"template": [2.0, 1.0, -1.0], "delay": 3, "noise": 0.0, "seed": 0}),
    invalid_examples=({"delay": 18}, {"noise": 2.0}),
    assumptions=("Additive white Gaussian noise", "Single delayed copy of the template"),
    limitations=("Seeded noise; large noise can hide the pulse (reported honestly)",),
    compute=_corr_compute, oracle=_corr_oracle, teach=_corr_teach,
    oracle_method="numpy.correlate and its argmax", result_kind="sampled", difficulty="intermediate",
    prerequisites=("em.transforms_signals.convolution",), cross_check=_corr_check, visual_family="plot")


# ============================================================================ sampling and aliasing


def _samp_compute(p):
    f, fs = p["f"], p["fs"]
    d = sg.sampling_demo([(1.0, f)], fs, duration=4.0, n_eval=201)
    alias = sg.alias_frequency(f, fs)
    t_show = 1.0
    tt = np.linspace(0, t_show, 400)
    ns = int(math.floor(t_show * fs)) + 1
    tn = np.arange(ns) / fs
    return {"t": _sub(tt), "true": _sub(sg.sum_of_sinusoids([(1.0, f)], tt)),
            "alias_curve": _sub(sg.sum_of_sinusoids([(1.0, alias)], tt)), "t_samples": tn,
            "samples": sg.sum_of_sinusoids([(1.0, f)], tn), "alias": alias, "nyquist_rate": d["nyquist_rate"],
            "satisfied": d["nyquist_satisfied"], "max_error": d["max_error"], "n_record": len(d["samples"])}


def _samp_oracle(p, e):
    f, fs = p["f"], p["fs"]
    n = e["n_record"]
    tn = np.array(e["t_samples"])
    out = [close("alias_by_spectrum", e["alias"], ref.alias_by_spectrum(f, fs, n), tol=fs / n / max(1.0, e["alias"]),
                 method="numpy.fft peak of the sampled cosine (within one bin)"),
           all_close("samples_coincide", np.cos(2 * math.pi * f * tn), np.cos(2 * math.pi * e["alias"] * tn), tol=1e-9,
                     method="cos(2πf n/fs) = cos(2πf_alias n/fs)"),
           holds("nyquist_flag", e["satisfied"] == (fs > 2 * f), f"fs = {fs}, 2f = {2 * f}")]
    if e["satisfied"]:
        out.append(holds("alias_is_true_frequency", abs(e["alias"] - f) < 1e-9, "no aliasing below Nyquist"))
    return out


def _samp_teach(p, e):
    f, fs, alias = p["f"], p["fs"], e["alias"]
    t, ts, xs = e["t"], e["t_samples"], e["samples"]
    mover = Mover("sampler", tuple((float(tk), (float(tk), float(v))) for tk, v in zip(ts, xs)), role="highlight",
                  label="sample")
    curves = [Curve("true", points=_series(t, e["true"]), role="primary", label=f"{fmt(f)} Hz")]
    if not e["satisfied"]:
        curves.append(Curve("ghost", points=_series(t, e["alias_curve"]), role="highlight", label=f"{fmt(alias, 4)} Hz"))
    beats = [Beat(f"A cosine at {fmt(f)} hertz, sampled {fmt(fs)} times per second.", show=("true",)),
             Beat("Take the samples one at a time.", show=("sampler",), animate=("sampler", 0, len(ts) - 1),
                  step=f"fs = {fmt(fs)} Hz, Nyquist rate 2f = {fmt(e['nyquist_rate'])} Hz")]
    if e["satisfied"]:
        beats.append(Beat(f"The sampling rate beats twice the frequency, so the samples pin down the wave uniquely.",
                          step="fs > 2f: no aliasing"))
        beats.append(Beat(f"Sinc interpolation rebuilds it with maximum error {fmt(e['max_error'], 3)} away from the edges.",
                          step=f"reconstruction error ≤ {fmt(e['max_error'], 3)}"))
    else:
        beats.append(Beat(f"Too slow: the same samples also fit a slower cosine at {fmt(alias, 4)} hertz.", show=("ghost",),
                          step=f"alias = |f − fs·round(f/fs)| = {fmt(alias, 4)} Hz"))
        beats.append(Beat("After sampling the two are indistinguishable: the high frequency has been aliased.",
                          step="fs < 2f: aliasing"))
    view = PlotView(title="Sampling a cosine", x_range=(-0.02, 1.02), y_range=(-1.3, 1.3), x_label="t (s)", y_label="x(t)",
                    curves=tuple(curves), movers=(mover,), beats=tuple(beats), panel_title="Sampling theorem",
                    evidence=("samples", "alias"))
    return Teaching(
        hook="Why do wagon wheels in films sometimes seem to spin backwards?",
        intuition="Samples only see snapshots; a wave that turns almost a full cycle between snapshots looks slow.",
        steps=(Step("x[n] = x(n/fs)", "Sampling keeps only the values at multiples of the sample period."),
               Step("fs > 2·f_max ⇒ exact reconstruction (Shannon)", "Above the Nyquist rate nothing is lost."),
               Step("f_alias = |f − fs·round(f/fs)|", "Below it, frequencies fold back into the band.")),
        visuals=(view,),
        takeaway="Sample faster than twice the highest frequency, or high frequencies masquerade as low ones.",
        misconception=("sampling at exactly the signal frequency captures it", "that gives a constant: at least twice is needed"),
        result_lines=(f"f = {fmt(f)} Hz, fs = {fmt(fs)} Hz → apparent {fmt(alias, 4)} Hz",),
        practice=(Practice(f"What frequency appears when a {fmt(f)} Hz cosine is sampled at {fmt(fs)} Hz?",
                           f"{fmt(alias, 4)} Hz", "Fold f into the band from zero to fs/2."),),
        formal_note="Reconstruction uses a finite Whittaker-Shannon series, so the error is measured away from the record edges.",
        application="Audio at 44.1 kHz, anti-aliasing filters in ADCs and stroboscopic measurement.")


def _samp_check(p):
    r = 2 * p["f"] / p["fs"]
    if abs(r - round(r)) < 0.02:
        raise ValueError("f must not be (nearly) a multiple of fs/2, where the apparent frequency is ambiguous")


SAMPLING = Capability(
    id="em.transforms_signals.sampling_aliasing", domain="engineering_math", category=CAT,
    title="Sampling theorem and aliasing", summary="Sample a cosine above and below the Nyquist rate and find its alias.",
    objectives=("State the sampling theorem", "Compute an alias frequency", "Explain reconstruction above Nyquist"),
    topics=("Sampling theorem", "Aliasing"),
    params=(p_float("f", 7.0, 0.5, 9.0, "Cosine frequency", unit="Hz"), p_float("fs", 9.0, 2.0, 30.0, "Sampling rate", unit="Hz")),
    examples=({"f": 7.0, "fs": 9.0}, {"f": 3.0, "fs": 20.0}, {"f": 5.5, "fs": 6.0}),
    invalid_examples=({"f": 3.0, "fs": 6.0}, {"fs": 100.0}),
    assumptions=("Single real cosine", "Ideal instantaneous sampling"), limitations=("One tone at a time",),
    compute=_samp_compute, oracle=_samp_oracle, teach=_samp_teach,
    oracle_method="numpy.fft peak of the sampled cosine and the sample-coincidence identity", result_kind="exact",
    difficulty="introductory", cross_check=_samp_check, visual_family="plot")


# ============================================================================ FIR filtering

_FS = 1000.0


def _fir_cutoff(p):
    return p["cutoff"] if p["kind"] != "bandpass" else [p["cutoff"], p["cutoff_high"]]


def _fir_compute(p):
    fd = sg.fir_design(p["num_taps"], _fir_cutoff(p), _FS, kind=p["kind"])
    taps = fd["taps"]
    resp = sg.frequency_response(taps, [1.0], n_points=501, fs=_FS)  # 1 Hz grid
    tones = list(p["tones"])
    gains = [float(resp["magnitude"][int(f)]) for f in tones]
    t = np.arange(300) / _FS
    x = sg.sum_of_sinusoids([(1.0, float(f)) for f in tones], t)
    y = sg.apply_filter(taps, [1.0], x)
    return {"taps": taps, "freqs_hz": _sub(resp["freqs_hz"], 126), "magnitude": _sub(resp["magnitude"], 126),
            "magnitude_full": resp["magnitude"], "tone_gains": gains, "x": x, "y": y, "edges": fd["cutoff_hz"],
            "group_delay": fd["group_delay_samples"],
            "passes": [g > 0.5 for g in gains]}


def _fir_oracle(p, e):
    taps = np.array(e["taps"])
    H = ref.dtft_oracle(taps, [1.0], 501)
    y_ref = ref.filter_oracle(taps, [1.0], e["x"])
    gains = e["tone_gains"]
    lo, hi = (e["edges"][0], e["edges"][-1])
    if p["kind"] == "lowpass":
        should = [f < lo for f in p["tones"]]
    elif p["kind"] == "highpass":
        should = [f > lo for f in p["tones"]]
    else:
        should = [lo < f < hi for f in p["tones"]]
    return [all_close("frequency_response", e["magnitude_full"], np.abs(H), tol=1e-9, method="zero-padded numpy FFT of the taps"),
            all_close("filter_output", e["y"], y_ref, tol=1e-9, method="transposed direct-form II recursion"),
            holds("linear_phase_symmetry", bool(np.allclose(taps, taps[::-1], atol=1e-9)), "taps are symmetric"),
            holds("pass_and_stop", all((g > 0.95) if s else (g < 0.05) for g, s in zip(gains, should)),
                  f"gains {[round(g, 4) for g in gains]} vs band membership {should}")]


def _fir_teach(p, e):
    kind = p["kind"]
    tones, gains = p["tones"], e["tone_gains"]
    f, m = e["freqs_hz"], e["magnitude"]
    lo, hi = e["edges"][0], e["edges"][-1]
    band = {"lowpass": (0.0, lo), "highpass": (lo, _FS / 2), "bandpass": (lo, hi)}[kind]
    region = Region("band", ((band[0], 0.0), (band[1], 0.0), (band[1], 1.05), (band[0], 1.05)), role="tertiary",
                    label="passband")
    markers = tuple(Marker(f"tone{i}", (float(t), float(g)), role="highlight" if g > 0.5 else "secondary",
                           label=f"{t} Hz") for i, (t, g) in enumerate(zip(tones, gains)))
    name = {"lowpass": "low-pass", "highpass": "high-pass", "bandpass": "band-pass"}[kind]
    beats = [Beat(f"This {name} filter has {p['num_taps']} taps; its gain is plotted against frequency.", show=("h",)),
             Beat("The shaded band is meant to pass; everything else should be blocked.", show=("band",),
                  step="edges: " + ", ".join(f"{fmt(v)} Hz" for v in e["edges"]))]
    for i, (t, g) in enumerate(zip(tones, gains)):
        beats.append(Beat(f"A tone at {t} hertz is multiplied by {fmt(g, 3)}.", show=(f"tone{i}",),
                          step=f"{t} Hz → gain {fmt(g, 3)}"))
    resp = PlotView(title=f"A {name} FIR filter", x_range=(0.0, _FS / 2), y_range=(-0.05, 1.2), x_label="frequency (Hz)",
                    y_label="|H(f)|", curves=(Curve("h", points=_series(f, m), role="primary", label="|H(f)|"),),
                    regions=(region,), markers=markers, beats=tuple(beats), panel_title="Frequency response",
                    evidence=("magnitude", "tone_gains"))
    frames = ((0.0, tuple(1.0 for _ in tones), ()), (1.0, tuple(gains), tuple(i for i, g in enumerate(gains) if g > 0.5)))
    bars = BarsView(title="Tone amplitudes before and after", values=tuple(gains), labels=tuple(f"{t} Hz" for t in tones),
                    frames=frames,
                    beats=(Beat("Feed in three tones of equal amplitude one."),
                           Beat("After filtering, only the tones inside the passband survive.", animate=("bars", 0, 1))),
                    evidence=("tone_gains",))
    return Teaching(
        hook="How does a noise-cancelling headset keep your voice but throw away the engine hum?",
        intuition="A filter is a weighted moving average; the weights decide which frequencies add up and which cancel.",
        steps=(Step("y[n] = Σₖ h[k] x[n − k]", "An FIR filter convolves the input with its taps."),
               Step("H(f) = Σₖ h[k] e^{−i2πfk/fs}", "Its frequency response is the transform of the taps."),
               Step("tone in → same tone out, scaled by |H(f)|", "Each sinusoid is simply rescaled.")),
        visuals=(resp, bars),
        takeaway="A filter rescales each frequency by its response: low-pass keeps slow content, high-pass fast, band-pass a window.",
        misconception=("a filter removes frequencies instantly and perfectly", "real filters have transition bands and a delay"),
        result_lines=tuple(f"{t} Hz → gain {fmt(g, 3)}" for t, g in zip(tones, gains))[:3],
        practice=(Practice(f"By what factor is the {tones[0]} Hz tone scaled?", fmt(gains[0], 3), "Read |H| at that frequency."),),
        formal_note=f"Windowed-sinc (Hamming) linear-phase design; group delay {fmt(e['group_delay'])} samples at fs = {fmt(_FS)} Hz.",
        application="Audio equalizers, ECG denoising, anti-aliasing and radio channel selection.")


def _fir_check(p):
    if p["num_taps"] % 2 == 0:
        raise ValueError("num_taps must be odd")
    edges = [p["cutoff"]] + ([p["cutoff_high"]] if p["kind"] == "bandpass" else [])
    if p["kind"] == "bandpass" and not p["cutoff_high"] > p["cutoff"]:
        raise ValueError("cutoff_high must exceed cutoff for a band-pass filter")
    guard = 3.5 * _FS / p["num_taps"]
    if any(abs(t - c) < guard for t in p["tones"] for c in edges):
        raise ValueError(f"tones must be at least {guard:.0f} Hz from every cutoff (outside the transition band)")


FILTERS = Capability(
    id="em.transforms_signals.fir_filtering", domain="engineering_math", category=CAT,
    title="Low-pass, high-pass and band-pass filtering",
    summary="Design a windowed-sinc FIR filter and see which tones pass.",
    objectives=("Read a frequency response", "Predict which tones pass a low, high or band-pass filter",
                "Explain transition bands and delay"),
    topics=("Low-pass filtering", "High-pass filtering", "Band-pass filtering"),
    params=(p_choice("kind", "lowpass", ("lowpass", "highpass", "bandpass"), "Filter type"),
            p_int("num_taps", 61, 21, 101, "Number of taps (odd)"),
            p_float("cutoff", 150.0, 20.0, 450.0, "Cutoff (low edge for band-pass)", unit="Hz"),
            p_float("cutoff_high", 300.0, 40.0, 480.0, "High edge (band-pass only)", unit="Hz"),
            p_int_vector("tones", [50, 220, 400], 5, 495, 3, 3, "Three test tones (Hz)")),
    examples=({"kind": "lowpass", "num_taps": 61, "cutoff": 150.0, "cutoff_high": 300.0, "tones": [50, 220, 400]},
              {"kind": "highpass", "num_taps": 81, "cutoff": 200.0, "cutoff_high": 300.0, "tones": [60, 120, 350]},
              {"kind": "bandpass", "num_taps": 101, "cutoff": 150.0, "cutoff_high": 300.0, "tones": [60, 220, 420]}),
    invalid_examples=({"num_taps": 60}, {"kind": "lowpass", "cutoff": 150.0, "tones": [50, 160, 400]},
                      {"kind": "bandpass", "cutoff": 300.0, "cutoff_high": 200.0}),
    assumptions=(f"Sampling rate {_FS:g} Hz", "Hamming-windowed sinc, linear phase"),
    limitations=("Tones must avoid the transition bands so pass/stop verdicts are unambiguous",),
    compute=_fir_compute, oracle=_fir_oracle, teach=_fir_teach,
    oracle_method="Zero-padded numpy FFT of the taps and an independent transposed direct-form II filter",
    result_kind="numerical", difficulty="intermediate", prerequisites=("em.transforms_signals.convolution",),
    cross_check=_fir_check, visual_family="plot")


# ============================================================================ Laplace transforms


_LAP_SIGNALS = {
    "exp": (lambda a, b: f"exp(({a!r})*t)", lambda a, b: f"e^({fmt(a)}t)"),
    "sin": (lambda a, b: f"sin(({b!r})*t)", lambda a, b: f"sin({fmt(b)}t)"),
    "cos": (lambda a, b: f"cos(({b!r})*t)", lambda a, b: f"cos({fmt(b)}t)"),
    "damped_sin": (lambda a, b: f"exp(({a!r})*t)*sin(({b!r})*t)", lambda a, b: f"e^({fmt(a)}t) sin({fmt(b)}t)"),
}


def _lap_compute(p):
    kind, a, b = p["signal"], float(p["a"]), float(p["b"])
    expr = _LAP_SIGNALS[kind][0](a, b)
    lt = sg.laplace_transform(expr)
    inv = sg.inverse_laplace(lt["expression"])
    s_grid = np.linspace(max(a, 0.0) + 0.5, max(a, 0.0) + 4.5, 41)
    F_expr = lt["F"]
    s_sym = sp.Symbol("s")
    F_vals = [float(sp.re(F_expr.subs(s_sym, sv).evalf())) for sv in s_grid]
    ts = np.linspace(0.0, 4.0, 61)
    f_vals = [float(v) for v in compile_expr(inv["expression"], ("t",))(t=ts)]
    s_probe = max(a, 0.0) + 2.0
    F_probe = float(sp.re(F_expr.subs(s_sym, s_probe).evalf()))
    return {"expr": expr, "F_str": lt["expression"], "inv_str": inv["expression"],
            "partial_fractions": inv["partial_fractions"], "region": lt["region"],
            "s_grid": _sub(s_grid, 41), "F_vals": F_vals, "t": _sub(ts, 61), "f_vals": f_vals,
            "s_probe": s_probe, "F_probe": F_probe, "f_at_1": f_vals[15]}


def _lap_oracle(p, e):
    kind, a, b = p["signal"], float(p["a"]), float(p["b"])
    ref_vals = [float(np.real(ref.laplace_table(kind, sv, a=a, b=b))) for sv in e["s_grid"]]
    ref_probe = float(np.real(ref.laplace_table(kind, e["s_probe"], a=a, b=b)))
    f_re = [float(v) for v in compile_expr(e["expr"], ("t",))(t=np.array(e["t"]))]
    return [all_close("F_s_matches_table", e["F_vals"], ref_vals, tol=1e-8, method="closed-form Laplace table"),
            close("F_probe_exact", e["F_probe"], ref_probe, tol=1e-9, method="closed-form value at probe s"),
            all_close("inverse_roundtrip", e["f_vals"], f_re, tol=1e-8, method="inverted f(t) matches original signal")]


def _lap_teach(p, e):
    name = _LAP_SIGNALS[p["signal"]][1](p["a"], p["b"])
    f_view = PlotView(
        title=f"Time-domain signal f(t) = {name}",
        x_range=(0.0, 4.0), y_range=padded_range(e["f_vals"] + [0.0], 0.1),
        x_label="t", y_label="f(t)",
        curves=(Curve("sig", points=_series(e["t"], e["f_vals"]), role="primary", label=name),),
        beats=(Beat(f"Start with the causal signal f(t) equal to {name} for t at least zero.", show=("sig",),
                    step=f"f(t) = {name}"),
               Beat(f"At t = 1, the signal evaluates to {fmt(e['f_at_1'], 4)}.",
                    step=f"f(1) = {fmt(e['f_at_1'], 4)}")),
        panel_title="Time domain", evidence=("f_vals", "f_at_1"))
    s_view = PlotView(
        title="Laplace transform F(s) on real s",
        x_range=padded_range(e["s_grid"], 0.04), y_range=padded_range(e["F_vals"] + [0.0], 0.1),
        x_label="s", y_label="F(s)",
        curves=(Curve("lap", points=_series(e["s_grid"], e["F_vals"]), role="highlight", label="F(s)"),),
        markers=(Marker("probe", (e["s_probe"], e["F_probe"]), role="secondary", label=f"s={fmt(e['s_probe'])}"),),
        beats=(Beat("The Laplace transform multiplies f(t) by e^(-st) and integrates from zero to infinity.",
                    show=("lap",), step=f"F(s) = {e['F_str']}"[:90]),
               Beat(f"At s = {fmt(e['s_probe'])}, F(s) equals {fmt(e['F_probe'], 4)}.", show=("probe",),
                    step=f"F({fmt(e['s_probe'])}) = {fmt(e['F_probe'], 4)}"),
               Beat(f"Partial-fraction inversion recovers {e['inv_str']} in the time domain.",
                    step=f"L^(-1){{F(s)}} = {e['inv_str']}"[:90])),
        panel_title="s-domain transform", evidence=("F_vals", "F_probe"))
    return Teaching(
        hook="Differential equations turn into plain algebra in another domain. How does the Laplace transform do that?",
        intuition="Weighting by e^(-st) makes derivatives multiply by s, turning calculus into rational functions of s.",
        steps=(Step("F(s) = integral_0^inf f(t) e^(-st) dt", "One-sided Laplace transform."),
               Step("L{f'(t)} = s F(s) - f(0)", "Differentiation becomes multiplication by s."),
               Step("invert rational F(s) by partial fractions", "Split into simple poles, invert each term.")),
        visuals=(s_view, f_view),
        takeaway="Laplace transforms convert linear ODEs into rational algebra in s, and partial fractions invert them back to time.",
        misconception=("Laplace transforms work on any function for all s",
                       "the integral only converges on a half-plane Re(s) past the rightmost pole"),
        result_lines=(f"F(s) = {e['F_str']}"[:96], f"F({fmt(e['s_probe'])}) = {fmt(e['F_probe'], 4)}"),
        practice=(Practice(f"What is F({fmt(e['s_probe'])}) for f(t) = {name}?", fmt(e["F_probe"], 4),
                           "Evaluate the closed-form transform F(s)."),),
        application="Control systems, RLC circuit analysis and transient ODE solving with initial conditions.")


LAPLACE_TRANSFORMS = Capability(
    id="em.transforms_signals.laplace_transforms", domain="engineering_math", category=CAT,
    title="Laplace and inverse Laplace transforms",
    summary="Compute rational Laplace transforms, probe F(s), and invert back to time via partial fractions.",
    objectives=("Compute Laplace transforms of exponential and trig signals", "Interpret region of convergence",
                "Invert rational F(s) back to f(t)"),
    topics=("Laplace transforms", "Inverse Laplace transforms"),
    params=(p_choice("signal", "damped_sin", tuple(_LAP_SIGNALS), "Signal family"),
            p_float("a", -0.8, -2.5, 0.5, "Exponential rate a"),
            p_float("b", 2.0, 0.5, 5.0, "Angular frequency b")),
    examples=({}, {"signal": "exp", "a": -1.5, "b": 1.0}, {"signal": "cos", "a": 0.0, "b": 3.0}),
    invalid_examples=({"signal": "step"}, {"b": 0.1}),
    assumptions=("Causal signals supported on non-negative t",),
    limitations=("Preset causal exponential and trigonometric families",),
    compute=_lap_compute, oracle=_lap_oracle, teach=_lap_teach,
    oracle_method="Closed-form Laplace transform table and time-domain round-trip evaluation",
    result_kind="exact", difficulty="intermediate", visual_family="plot")


# ============================================================================ transfer functions, poles & zeros


_TF_PRESETS = {
    "damped_2nd": ([2.0], [1.0, 1.2, 2.0], "2 / (s^2 + 1.2s + 2)"),
    "lead_lag": ([1.0, 2.0], [1.0, 3.0, 2.0], "(s + 2) / (s^2 + 3s + 2)"),
    "oscillatory": ([4.0], [1.0, 0.2, 4.0], "4 / (s^2 + 0.2s + 4)"),
    "unstable": ([1.0], [1.0, -0.4, 1.0], "1 / (s^2 - 0.4s + 1)"),
}


def _tf_compute(p):
    num, den, label = _TF_PRESETS[p["system"]]
    tf = sg.transfer_function(num, den)
    resp = sg.time_response(num, den, kind="step", t_end=p["t_end"], n_points=81)
    bd = sg.bode(num, den, w_min=0.1, w_max=20.0, n_points=61)
    poles = [[float(z.real), float(z.imag)] for z in tf["poles"]]
    zeros = [[float(z.real), float(z.imag)] for z in tf["zeros"]]
    return {"label": label, "num": list(num), "den": list(den), "poles": poles, "zeros": zeros,
            "stability": tf["stability"], "stable": tf["stable"], "dc_gain": tf["dc_gain"],
            "t": _sub(resp["t"], 81), "step_y": _sub(resp["y"], 81), "y_end": float(resp["y"][-1]),
            "peak_y": float(np.max(resp["y"])), "w": _sub(bd["w"], 61), "mag_db": _sub(bd["magnitude_db"], 61),
            "max_re_pole": float(max(z[0] for z in poles))}


def _tf_oracle(p, e):
    num, den = e["num"], e["den"]
    poles = [complex(r, i) for r, i in e["poles"]]
    zeros = [complex(r, i) for r, i in e["zeros"]]
    pole_res = max(abs(np.polyval(den, z)) for z in poles)
    zero_res = max(abs(np.polyval(num, z)) for z in zeros) if zeros else 0.0
    ts = np.array(e["t"])[1:]
    ref_step = ref.inverse_laplace_values(num, den, ts, kind="step")
    return [holds("poles_are_roots", pole_res < 1e-8, f"max |den(p)| = {pole_res:.2e}", "polynomial root check"),
            holds("zeros_are_roots", zero_res < 1e-8, f"max |num(z)| = {zero_res:.2e}", "numerator root check"),
            all_close("step_matches_inverse_laplace", e["step_y"][1:], ref_step, tol=1e-5,
                      method="SymPy inverse Laplace of H(s)/s"),
            holds("stability_matches_lhp", e["stable"] == (e["max_re_pole"] < -1e-9),
                  f"max Re(pole) = {e['max_re_pole']:.4f}, stable = {e['stable']}", "left-half-plane criterion")]


def _tf_teach(p, e):
    poles, zeros = e["poles"], e["zeros"]
    xs = [z[0] for z in poles + zeros] + [-1.5, 0.5]
    ys = [z[1] for z in poles + zeros] + [-2.0, 2.0]
    xr, yr = padded_range(xs, 0.15), padded_range(ys, 0.15)
    p_marks = tuple(Marker(f"p{i}", (z[0], z[1]), role="danger", label="pole") for i, z in enumerate(poles))
    z_marks = tuple(Marker(f"z{i}", (z[0], z[1]), role="success", label="zero") for i, z in enumerate(zeros))
    jw = Segment("jw", (0.0, yr[0]), (0.0, yr[1]), role="tertiary", arrow=False, dashed=True, label="Re(s)=0")
    pz_view = PlotView(
        title="Poles and zeros in the s-plane", x_range=xr, y_range=yr, equal_aspect=True,
        x_label="Re(s)", y_label="Im(s)", markers=p_marks + z_marks, segments=(jw,),
        beats=(Beat(f"Consider the transfer function H(s) equal to {e['label']}.", show=("jw",)),
               Beat(f"Denominator roots are the poles; the rightmost real part is {fmt(e['max_re_pole'], 4)}.",
                    show=tuple(m.id for m in p_marks) + tuple(m.id for m in z_marks),
                    step=f"max Re(pole) = {fmt(e['max_re_pole'], 4)}"),
               Beat("All poles sit strictly left of the dashed axis, so modes decay." if e["stable"] else
                    "A pole sits in the right half-plane, so the response grows without bound.",
                    step=f"system is {e['stability']}")),
        panel_title="s-plane map", evidence=("poles", "zeros", "max_re_pole"))
    step_view = PlotView(
        title="Step response y(t)", x_range=(0.0, p["t_end"]), y_range=padded_range(e["step_y"] + [0.0], 0.1),
        x_label="t", y_label="y(t)",
        curves=(Curve("step", points=_series(e["t"], e["step_y"]), role="primary", label="y(t)"),),
        beats=(Beat("Feed in a unit step input at t equal to zero.", show=("step",)),
               Beat(f"By t = {fmt(p['t_end'])}, the output reaches {fmt(e['y_end'], 4)} (peak {fmt(e['peak_y'], 4)}).",
                    step=f"y({fmt(p['t_end'])}) = {fmt(e['y_end'], 4)}")),
        panel_title="Time response", evidence=("step_y", "y_end", "peak_y"))
    return Teaching(
        hook="Without solving a differential equation, how can you tell at a glance if a bridge or circuit will blow up?",
        intuition="Poles are the system's natural exponential rates; left half-plane poles decay, right half-plane poles explode.",
        steps=(Step("H(s) = Y(s) / U(s) = num(s) / den(s)", "Transfer function is the output-to-input ratio in s."),
               Step("poles: den(p) = 0; zeros: num(z) = 0", "Poles govern modes; zeros shape their weights."),
               Step("stable iff every pole has Re(p) < 0", "Left half-plane guarantees decay.")),
        visuals=(pz_view, step_view),
        takeaway="Poles of H(s) determine stability and oscillation frequency directly from their location in the s-plane.",
        misconception=("zeros make a system unstable", "only poles affect natural stability; right-half-plane zeros cause inverse response"),
        result_lines=(f"H(s) = {e['label']} ({e['stability']})",
                      f"max Re(pole) = {fmt(e['max_re_pole'], 4)}, peak y = {fmt(e['peak_y'], 4)}"),
        practice=(Practice("Is this transfer function stable?", "yes" if e["stable"] else "no",
                           "Check whether every pole has negative real part."),),
        application="Feedback controller design, audio equalizers and aircraft stability margins.")


TRANSFER_POLES_ZEROS = Capability(
    id="em.transforms_signals.transfer_functions_poles_zeros", domain="engineering_math", category=CAT,
    title="Transfer functions, poles and zeros",
    summary="Inspect poles and zeros in the s-plane and connect them to stability and step response.",
    objectives=("Find poles and zeros of rational H(s)", "Decide stability from the left half-plane",
                "Connect complex poles to damped oscillation"),
    topics=("Transfer functions", "Poles and zeros"),
    params=(p_choice("system", "damped_2nd", tuple(_TF_PRESETS), "Preset transfer function"),
            p_float("t_end", 8.0, 3.0, 12.0, "Simulation horizon", unit="s")),
    examples=({}, {"system": "lead_lag", "t_end": 6.0}, {"system": "unstable", "t_end": 5.0}),
    invalid_examples=({"system": "nonexistent"}, {"t_end": 1.0}),
    assumptions=("Proper rational transfer functions with real coefficients",),
    limitations=("Second-order preset systems for legible pole-zero plots",),
    compute=_tf_compute, oracle=_tf_oracle, teach=_tf_teach,
    oracle_method="Direct polynomial root residuals and SymPy inverse Laplace step response",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("em.transforms_signals.laplace_transforms",), visual_family="plot")


# ============================================================================ Z-transforms


def _z_compute(p):
    a = p["pole"]
    b0 = p["gain"]
    expr = f"({b0!r})*({a!r})**n"
    zt = sg.z_transform(expr)
    sys_ = sg.discrete_system([b0], [1.0, -a])
    resp = sg.difference_equation_response([b0], [1.0, -a], n_samples=16, kind="impulse")
    z_probe = 2.0
    X_probe = float(sp.re(zt["X"].subs(sp.Symbol("z"), z_probe).evalf()))
    return {"expr": expr, "X_str": zt["expression"], "convergence": zt["convergence"],
            "poles": [[float(z.real), float(z.imag)] for z in sys_["poles"]],
            "spectral_radius": sys_["spectral_radius"], "stable": sys_["stable"],
            "n": resp["n"], "h": resp["y"], "z_probe": z_probe, "X_probe": X_probe,
            "h_last": float(resp["y"][-1])}


def _z_oracle(p, e):
    ref_probe = float(np.real(p["gain"] * ref.geometric_z_transform(p["pole"], e["z_probe"])))
    h_ref = ref.filter_oracle([p["gain"]], [1.0, -p["pole"]], [1.0] + [0.0] * 15)
    return [close("z_transform_at_probe", e["X_probe"], ref_probe, tol=1e-9, method="closed-form z/(z - a)"),
            all_close("impulse_response", e["h"], h_ref, tol=1e-9, method="direct recurrence h[n] = a h[n-1]"),
            holds("unit_circle_stability", e["stable"] == (abs(p["pole"]) < 1.0 - 1e-9),
                  f"|pole| = {abs(p['pole']):.4f}, stable = {e['stable']}", "unit circle criterion")]


def _z_teach(p, e):
    lim = max(1.5, abs(p["pole"]) + 0.4)
    pole_pt = (e["poles"][0][0], e["poles"][0][1])
    z_view = PlotView(
        title="Poles in the z-plane and the unit circle",
        x_range=(-lim, lim), y_range=(-lim, lim), equal_aspect=True, x_label="Re(z)", y_label="Im(z)",
        curves=(Curve("unit", parametric="cos(t); sin(t)", t_range=(0.0, 2 * math.pi), role="tertiary", label="|z|=1"),),
        markers=(Marker("pole", pole_pt, role="danger", label=f"p={fmt(p['pole'])}"),
                 Marker("zero", (0.0, 0.0), role="success", label="z=0")),
        beats=(Beat(f"Take h[n] = {fmt(p['gain'])} · ({fmt(p['pole'])})^n for n at least 0; its Z-transform is {e['X_str']}.",
                    show=("unit", "zero", "pole"), step=f"X(z) = {e['X_str']}"[:90]),
               Beat(f"The pole sits at radius {fmt(e['spectral_radius'], 3)}; "
                    + ("inside the unit circle, so the impulse response decays." if e["stable"] else
                       "on or outside the unit circle, so the response does not decay."),
                    step="stable iff |pole| < 1")),
        panel_title="z-plane", evidence=("spectral_radius", "X_probe"))
    bars = BarsView(
        title="Impulse response h[n]", values=tuple(float(v) for v in e["h"]),
        labels=tuple(str(i) for i in e["n"]),
        beats=(Beat("Each sample is the previous sample multiplied by the pole."),
               Beat(f"At n = 15, h[15] is {fmt(e['h_last'], 4)}, and X({fmt(e['z_probe'])}) equals {fmt(e['X_probe'], 4)}.",
                    step=f"h[15] = {fmt(e['h_last'], 4)}")),
        evidence=("h", "h_last"))
    return Teaching(
        hook="In digital audio, a single feedback multiplier can either fade smoothly or scream into overflow. What is the threshold?",
        intuition="Just as Re(s) = 0 separates decay from growth in continuous time, the unit circle |z| = 1 separates them in discrete time.",
        steps=(Step("X(z) = sum_{n>=0} x[n] z^(-n)", "One-sided Z-transform."),
               Step("Z{a^n u[n]} = z / (z - a),  |z| > |a|", "Geometric series sums to a rational function."),
               Step("BIBO stable iff every pole has |p| < 1", "Poles must sit strictly inside the unit circle.")),
        visuals=(z_view, bars),
        takeaway="The Z-transform turns difference equations into rational functions of z; stability requires all poles inside the unit circle.",
        misconception=("Z-transform stability uses negative Re(z) like Laplace",
                       "because z = e^(sT), the left half-plane maps inside the unit circle |z| below 1"),
        result_lines=(f"X(z) = {e['X_str']}"[:96], f"|pole| = {fmt(e['spectral_radius'], 3)} ({'stable' if e['stable'] else 'unstable'})"),
        practice=(Practice(f"What is X({fmt(e['z_probe'])})?", fmt(e["X_probe"], 4), "Evaluate b0*z / (z - a)."),),
        application="Digital IIR filters, audio delay/reverb loops and discrete-time control.")


Z_TRANSFORM = Capability(
    id="em.transforms_signals.z_transform", domain="engineering_math", category=CAT,
    title="The Z-transform and discrete stability",
    summary="Compute the Z-transform of a geometric sequence and test stability against the unit circle.",
    objectives=("Sum a geometric Z-transform", "Locate poles relative to the unit circle",
                "Connect pole radius to impulse-response decay"),
    topics=("Z-transforms",),
    params=(p_float("pole", 0.75, -1.15, 1.15, "Pole location a"),
            p_float("gain", 1.0, 0.5, 2.0, "Initial amplitude b0")),
    examples=({}, {"pole": -0.6, "gain": 1.5}, {"pole": 1.08, "gain": 0.5}),
    invalid_examples=({"pole": 2.0}, {"gain": 0.0}),
    assumptions=("Causal first-order sequence b0 * a^n u[n]",),
    limitations=("First-order real pole so the recurrence and z-plane stay transparent",),
    compute=_z_compute, oracle=_z_oracle, teach=_z_teach,
    oracle_method="Closed-form geometric Z-transform z/(z - a) and direct difference-equation recurrence",
    result_kind="exact", difficulty="intermediate",
    cross_check=lambda p: _nonzero_pole(p["pole"]), visual_family="plot")


def _nonzero_pole(a: float):
    if abs(a) < 0.05:
        raise ValueError("choose |pole| >= 0.05")


# ============================================================================ time-frequency STFT


def _tf_stft_compute(p):
    fs, dur = 256.0, 0.5
    ch = sg.linear_chirp(p["f0"], p["f1"], duration=dur, fs=fs)
    st = sg.stft(ch["x"], fs, frame_len=32, hop=12, window_kind=p["window"])
    # 9 frames x 12 bins (<= 12x12 for HeatmapView)
    mag = st["magnitude"][:, :12]
    freqs = st["freqs"][:12]
    times = st["times"]
    true_f = p["f0"] + (p["f1"] - p["f0"]) * times / dur
    return {"times": times, "freqs": freqs, "mag": mag, "ridge": st["ridge_freqs"],
            "true_f": true_f, "freq_res": st["freq_resolution"],
            "f_start_est": float(st["ridge_freqs"][0]), "f_end_est": float(st["ridge_freqs"][-1])}


def _tf_stft_oracle(p, e):
    dur = 0.5
    true_f = [p["f0"] + (p["f1"] - p["f0"]) * t / dur for t in e["times"]]
    max_err = max(abs(r - tf) for r, tf in zip(e["ridge"], true_f))
    return [all_close("instantaneous_freq_linear", e["true_f"], true_f, tol=1e-9,
                      method="f0 + (f1 - f0) * t / duration"),
            holds("ridge_tracks_chirp", max_err <= e["freq_res"] + 1e-6,
                  f"max ridge error {max_err:.2f} Hz <= bin width {e['freq_res']:.2f} Hz",
                  "spectrogram ridge within STFT frequency resolution")]


def _tf_stft_teach(p, e):
    mag = np.asarray(e["mag"], dtype=float)
    n_fr = mag.shape[0]
    frames = tuple((float(k), tuple(float(v) for row in mag[:k + 1] for v in row)
                    + (0.0,) * ((n_fr - k - 1) * mag.shape[1]), ()) for k in range(n_fr))
    heat = HeatmapView(
        title="Short-time Fourier spectrogram |X(t, f)|",
        values=tuple(tuple(float(v) for v in row) for row in mag), digits=1,
        row_labels=tuple(f"{fmt(t, 2)}s" for t in e["times"]),
        col_labels=tuple(f"{int(round(f))}" for f in e["freqs"]),
        frames=frames,
        beats=(Beat(f"Sweep a chirp from {fmt(p['f0'])} Hz to {fmt(p['f1'])} Hz over half a second.",
                    step=f"chirp: {fmt(p['f0'])} -> {fmt(p['f1'])} Hz"),
               Beat("Slide a windowed FFT frame by frame across time to build the spectrogram.",
                    animate=("heatmap", 0, n_fr - 1), step=f"window = {p['window']}, df = {fmt(e['freq_res'])} Hz"),
               Beat(f"The bright ridge climbs from {fmt(e['f_start_est'])} Hz to {fmt(e['f_end_est'])} Hz.",
                    step=f"ridge: {fmt(e['f_start_est'])} -> {fmt(e['f_end_est'])} Hz")),
        panel_title="STFT spectrogram", evidence=("mag", "ridge"))
    plot = PlotView(
        title="Tracked ridge frequency vs true chirp frequency",
        x_range=(0.0, 0.5), y_range=padded_range(list(e["true_f"]) + list(e["ridge"]), 0.12),
        x_label="time (s)", y_label="frequency (Hz)",
        curves=(Curve("true", points=_series(e["times"], e["true_f"]), role="tertiary", label="true f(t)"),
                Curve("ridge", points=_series(e["times"], e["ridge"]), role="highlight", label="STFT ridge")),
        beats=(Beat("Comparing the peak bin in each frame to the true frequency shows the discrete bin steps."),),
        evidence=("ridge", "true_f"))
    return Teaching(
        hook="A global FFT shows which notes were played, but not when. How do you see frequency changing over time?",
        intuition="Cut the signal into short overlapping windows and take the FFT of each slice, stacking the spectra side by side.",
        steps=(Step("STFT[m, k] = sum_n x[n] w[n - mH] e^(-i 2pi k n / N)", "Windowed local FFT at hop H."),
               Step("frequency bin width df = fs / N", "Longer windows sharpen frequency but blur time."),
               Step("ridge(t) = argmax_f |STFT(t, f)|", "Track the moving pitch across frames.")),
        visuals=(heat, plot),
        takeaway="The short-time Fourier transform trades time resolution against frequency resolution to map evolving spectra.",
        misconception=("you can make both time and frequency infinitely sharp in a spectrogram",
                       "short windows widen frequency bins; long windows blur fast changes in time"),
        result_lines=(f"ridge: {fmt(e['f_start_est'])} → {fmt(e['f_end_est'])} Hz",
                      f"bin spacing df = {fmt(e['freq_res'])} Hz"),
        practice=(Practice("What is the frequency spacing between adjacent STFT bins here?",
                           f"{fmt(e['freq_res'])} Hz", "Divide fs by frame length."),),
        application="Speech spectrograms, music transcription, radar Doppler and EEG analysis.")


TIME_FREQUENCY = Capability(
    id="em.transforms_signals.time_frequency_stft", domain="engineering_math", category=CAT,
    title="Time-frequency representations and the STFT",
    summary="Compute the spectrogram of a linear chirp and track its moving frequency ridge.",
    objectives=("Window a signal into overlapping frames", "Read a spectrogram", "Explain the time-frequency resolution tradeoff"),
    topics=("Time-frequency representations",),
    params=(p_float("f0", 16.0, 8.0, 88.0, "Start frequency", unit="Hz"),
            p_float("f1", 80.0, 16.0, 88.0, "End frequency", unit="Hz"),
            p_choice("window", "hann", ("hann", "hamming", "rectangular"), "Analysis window")),
    examples=({}, {"f0": 72.0, "f1": 16.0, "window": "hamming"}, {"f0": 24.0, "f1": 64.0, "window": "rectangular"}),
    invalid_examples=({"f0": 150.0}, {"window": "blackman"}),
    assumptions=("Sampling rate 256 Hz, duration 0.5 s, frame length 32",),
    limitations=("First 12 frequency bins (0 to 88 Hz) shown for legible spectrogram cells",),
    compute=_tf_stft_compute, oracle=_tf_stft_oracle, teach=_tf_stft_teach,
    oracle_method="Analytic instantaneous frequency f0 + (f1 - f0)*t/T and STFT bin-width bound",
    result_kind="numerical", difficulty="intermediate",
    prerequisites=("em.transforms_signals.dft_spectrum",),
    cross_check=lambda p: _chirp_span(p["f0"], p["f1"]), visual_family="heatmap")


def _chirp_span(f0: float, f1: float):
    if abs(f1 - f0) < 16.0:
        raise ValueError("choose |f1 - f0| >= 16 Hz so the frequency sweep spans multiple bins")


CAPABILITIES = (FOURIER_SERIES, GIBBS, FOURIER_TRANSFORM, DFT, FFT, CONVOLUTION, CORRELATION, SAMPLING, FILTERS,
                LAPLACE_TRANSFORMS, TRANSFER_POLES_ZEROS, Z_TRANSFORM, TIME_FREQUENCY)
