"""Discrete convolution, cross-correlation, sampling/aliasing, and FIR filtering."""

from __future__ import annotations

import math
import numpy as np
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
    p_int_vector,
    p_vector,
)
from studio.advanced.visuals import (
    Beat,
    BarsView,
    Curve,
    Marker,
    Mover,
    PlotView,
    Region,
    TableView,
    padded_range,
)
from studio.mathcore import signals as sg
from studio.mathcore._util import rng
from studio.mathcore.reference import signals_ref as ref
from studio.engineering_math.transforms.common import CAT, _series, _sub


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
