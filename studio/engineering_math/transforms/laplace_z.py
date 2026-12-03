"""Laplace transforms, s-plane poles/zeros, z-transforms, and STFT time-frequency."""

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
)
from studio.advanced.visuals import (
    Beat,
    BarsView,
    Curve,
    HeatmapView,
    Marker,
    PlotView,
    Segment,
    padded_range,
)
from studio.ai.expr import compile_expr
from studio.mathcore import signals as sg
from studio.mathcore.reference import signals_ref as ref
from studio.engineering_math.transforms.common import CAT, _series, _sub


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
