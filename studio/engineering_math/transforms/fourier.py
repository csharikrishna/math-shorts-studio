"""Fourier series, Gibbs phenomenon, continuous FT, DFT, and radix-2 FFT."""

from __future__ import annotations

import math
import numpy as np
import sympy as sp
from studio.advanced.capability import (
    Capability,
    Practice,
    Step,
    Teaching,
    all_close,
    close,
    fmt,
    holds,
    p_choice,
    p_float,
    p_int,
    p_vector,
)
from studio.advanced.visuals import (
    Band,
    Callout,
    Beat,
    BarsView,
    Curve,
    Marker,
    Mover,
    PlotView,
    Segment,
    TableView,
    padded_range,
)
from studio.ai.expr import compile_expr
from studio.mathcore import signals as sg
from studio.mathcore.reference import signals_ref as ref
from studio.engineering_math.transforms.common import (
    CAT,
    _series,
    _sub,
    _cpair,
    _cx,
)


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
