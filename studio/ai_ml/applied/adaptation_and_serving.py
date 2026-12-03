"""LoRA, quantization, QLoRA, distillation, KV serving, and structured outputs."""

from __future__ import annotations

from fractions import Fraction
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
    p_bool,
    p_choice,
    p_float,
    p_int,
    p_int_vector,
    p_vector,
)
from studio.advanced.visuals import (
    BarsView,
    Beat,
    Curve,
    HeatmapView,
    Mover,
    PlotView,
    TableView,
    padded_range,
)
from studio.mathcore.ml import retrieval as rt
from studio.mathcore.reference import ml_seq_ref as ref
from studio.ai_ml.applied.common import CAT, TOY


# ============================================================================ fine-tuning with LoRA


def _lora_compute(p):
    task = rt.synthetic_adaptation_task(p["d_out"], p["d_in"], 48, p["true_rank"], shift=1.0, seed=p["seed"])
    ft = rt.lora_finetune(task["weight"], task["x"], task["y"], p["rank"], steps=p["steps"], learning_rate=p["learning_rate"],
                          seed=p["seed"])
    a0 = rt.init_lora(p["d_out"], p["d_in"], p["rank"], seed=p["seed"])["A"]
    lo = rt.lora(task["weight"], ft["A"], ft["B"])
    h = ft["loss_history"]
    idx = sorted({int(round(i)) for i in np.linspace(0, len(h) - 1, 40)})
    return {"weight": task["weight"], "x": task["x"], "y": task["y"], "A0": a0, "A": ft["A"], "B": ft["B"],
            "merged": ft["merged"], "initial_grad_A": ft["initial_grad_A"], "initial_grad_B": ft["initial_grad_B"],
            "loss_curve": [[float(i), float(h[i])] for i in idx], "initial_loss": h[0], "final_loss": ft["final_loss"],
            "trainable": ft["trainable_params"], "frozen": ft["frozen_params"], "fraction_pct": 100 * lo["param_fraction"],
            "delta_rank": lo["delta_rank"], "shift_rank": p["true_rank"]}


def _lora_oracle(p, e):
    W, X, Y = (np.array(e[k]) for k in ("weight", "x", "y"))
    n = X.shape[0]
    B0 = np.zeros((p["d_out"], p["rank"]))
    A0 = np.array(e["A0"])

    def loss_b(B):
        return float(np.sum((X @ (W + B @ A0).T - Y) ** 2) / n)

    def loss_a(A):
        return float(np.sum((X @ (W + B0 @ A).T - Y) ** 2) / n)

    merged = ref.loop_lora_merge(W, e["A"], e["B"], 1.0)
    checks = [all_close("grad_B_fd", e["initial_grad_B"], ref.central_difference(loss_b, B0), tol=1e-5,
                        method="central differences of an independently written loss"),
              all_close("grad_A_zero_at_start", e["initial_grad_A"], ref.central_difference(loss_a, A0), tol=1e-5,
                        method="B = 0 makes the loss flat in A"),
              all_close("merge", e["merged"], merged, tol=1e-9, method="explicit-loop W + BA"),
              holds("rank_bound", int(np.linalg.matrix_rank(np.array(e["B"]) @ np.array(e["A"]))) <= p["rank"],
                    f"rank(BA) ≤ {p['rank']}", "numpy matrix_rank"),
              holds("loss_decreased", e["final_loss"] < e["initial_loss"], f"{e['initial_loss']:.4g} → {e['final_loss']:.4g}",
                    "training reduced the loss"),
              holds("param_count", e["trainable"] == p["rank"] * (p["d_in"] + p["d_out"]) and e["frozen"] == p["d_in"] * p["d_out"],
                    "r(d_in + d_out) trainable vs d_in·d_out frozen", "closed form")]
    if p["rank"] >= p["true_rank"]:
        checks.append(holds("fits_low_rank_shift", e["final_loss"] < 0.05 * e["initial_loss"],
                            "adapter rank ≥ shift rank: loss falls below 5% of its start", "expressiveness"))
    return checks


def _lora_teach(p, e):
    curve = e["loss_curve"]
    xr = (0.0, curve[-1][0] + 1.0)
    yr = padded_range([c[1] for c in curve] + [0.0])
    view = PlotView(
        title="Training only the adapter", x_range=xr, y_range=yr, x_label="step", y_label="loss",
        curves=(Curve("loss", points=tuple(tuple(c) for c in curve), role="primary", label="adapter-only training"),),
        movers=(Mover("it", tuple((c[0], tuple(c)) for c in curve), role="highlight"),),
        beats=(Beat(f"A pretrained layer with {e['frozen']} weights must adapt to a new task whose correction has rank {p['true_rank']}.",
                    step="W' = W + B A,  W frozen"),
               Beat(f"Freeze W. Train only B and A: {e['trainable']} numbers, {fmt(e['fraction_pct'], 3)} percent of the layer.",
                    show=("loss",), step=f"trainable = r(d_in + d_out) = {e['trainable']}"),
               Beat(f"B starts at zero, so the model starts exactly as pretrained, at loss {fmt(e['initial_loss'], 4)}.",
                    step="B₀ = 0 ⇒ W'₀ = W"),
               Beat(f"Gradient descent drives the loss to {fmt(e['final_loss'], 4)} in {p['steps']} steps.", show=("it",),
                    animate=("it", 0, len(curve) - 1), step=f"loss → {fmt(e['final_loss'], 4)}")),
        panel_title="LoRA fine-tuning", evidence=("loss_curve", "final_loss"))
    bars = BarsView(
        title="Trainable parameters", values=(float(e["frozen"]), float(e["trainable"])), labels=("full fine-tune", f"LoRA r={p['rank']}"),
        beats=(Beat(f"Full fine-tuning would update all {e['frozen']} weights; LoRA updates {e['trainable']}."),
               Beat(f"The learned update B A has rank {e['delta_rank']}, never more than {p['rank']}.")),
        evidence=("trainable", "frozen", "delta_rank"))
    return Teaching(
        hook="Fine-tuning a billion-parameter model means storing a billion new numbers per task. Or does it?",
        intuition="Task adaptations tend to be low-rank, so learn a thin correction B A next to frozen weights.",
        steps=(Step("fine-tuning: continue training pretrained weights on new data", "Adapt a general model to a task."),
               Step("LoRA: W' = W + B A,  B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k}", "Only the low-rank factors are trained."),
               Step("params: r(d + k) instead of d·k", "Far fewer trainable numbers when r is small."),
               Step("B₀ = 0 ⇒ training starts from the pretrained model", "No disruption at step zero.")),
        visuals=(view, bars),
        takeaway="LoRA fine-tunes by learning a low-rank update beside frozen weights, matching low-rank task shifts with a fraction of the parameters.",
        misconception=("LoRA changes the pretrained weights", "W stays frozen; the update B A can be merged or kept separate per task"),
        result_lines=(f"loss {fmt(e['initial_loss'], 4)} → {fmt(e['final_loss'], 4)}",
                      f"trainable {e['trainable']} of {e['frozen']} ({fmt(e['fraction_pct'], 3)}%)"),
        practice=(Practice(f"How many trainable parameters does rank {p['rank']} LoRA need for a {p['d_out']}×{p['d_in']} layer?",
                           str(e["trainable"]), "Compute r(d_in + d_out)."),),
        formal_note="Synthetic task: targets come from W plus a rank-limited shift; one linear layer, full-batch gradient descent.",
        application="Parameter-efficient fine-tuning of language and diffusion models, with one small adapter per task.")


LORA = Capability(
    id="ml.applied_ai.lora_finetuning", domain="ai_ml", category=CAT, title="Fine-tuning with LoRA adapters",
    summary="Fine-tune one linear layer by training only low-rank adapters on a synthetic task.",
    objectives=("Explain fine-tuning", "Count LoRA parameters", "Show why B = 0 initialization preserves the base model"),
    topics=("Fine-tuning", "LoRA"),
    params=(p_int("d_out", 8, 4, 12, "Layer output size"), p_int("d_in", 10, 4, 12, "Layer input size"),
            p_int("rank", 2, 1, 4, "Adapter rank r"), p_int("true_rank", 1, 1, 3, "Rank of the task shift"),
            p_int("steps", 300, 100, 600, "Gradient steps"), p_float("learning_rate", 0.05, 0.01, 0.1, "Learning rate"),
            p_int("seed", 2, 0, 9999, "Seed")),
    examples=({"d_out": 8, "d_in": 10, "rank": 2, "true_rank": 1, "steps": 300, "learning_rate": 0.05, "seed": 2},
              {"d_out": 6, "d_in": 6, "rank": 1, "true_rank": 2, "steps": 200, "learning_rate": 0.05, "seed": 5},
              {"d_out": 12, "d_in": 8, "rank": 3, "true_rank": 2, "steps": 500, "learning_rate": 0.08, "seed": 9}),
    invalid_examples=({"rank": 9}, {"learning_rate": 0.5}),
    assumptions=("One linear layer trained by full-batch gradient descent on 48 examples", "Scale α/r = 1"),
    limitations=(TOY, "Real fine-tuning uses stochastic optimizers on many layers"),
    compute=_lora_compute, oracle=_lora_oracle, teach=_lora_teach,
    oracle_method="Finite-difference gradients of an independently written loss, explicit-loop merge, rank and count formulas",
    result_kind="numerical", difficulty="intermediate", visual_family="plot", tags=("fine-tuning", "lora"))


# ============================================================================ quantization


def _weights(seed: int, rows: int, cols: int, outlier: bool) -> np.ndarray:
    g = np.random.default_rng(seed)
    W = g.normal(0, 0.5, (rows, cols)) * np.linspace(0.4, 1.6, rows)[:, None]
    if outlier:
        W[0, 0] = 4.0
    return np.round(W, 4)


def _ref_quant(W, bits: int, scheme: str, per_channel: bool):
    groups = [list(r) for r in W] if per_channel else [[v for r in W for v in r]]
    out, scales = [], []
    for gvals in groups:
        if scheme == "symmetric":
            qmax = 2 ** (bits - 1) - 1
            m = max(abs(v) for v in gvals)
            sc = m / qmax if m > 0 else 1.0
            deq = [min(max(round(v / sc), -qmax), qmax) * sc for v in gvals]
        else:
            qmax = 2 ** bits - 1
            lo, hi = min(min(gvals), 0.0), max(max(gvals), 0.0)
            sc = (hi - lo) / qmax if hi > lo else 1.0
            zp = min(max(round(-lo / sc), 0), qmax)
            deq = [(min(max(round(v / sc) + zp, 0), qmax) - zp) * sc for v in gvals]
        out.append(deq)
        scales.append(sc)
    flat = [v for gq in out for v in gq]
    cols = len(W[0])
    return [flat[i * cols:(i + 1) * cols] for i in range(len(W))], scales


def _q_compute(p):
    W = _weights(p["seed"], p["rows"], p["cols"], p["outlier"])
    gran = "per_channel" if p["per_channel"] else "per_tensor"
    q = rt.quantize(W, bits=p["bits"], scheme=p["scheme"], granularity=gran)
    by_bits = {b: rt.quantize(W, bits=b, scheme=p["scheme"], granularity=gran)["mse"] for b in (8, 4, 2)}
    other = rt.quantize(W, bits=p["bits"], scheme=p["scheme"], granularity="per_tensor" if p["per_channel"] else "per_channel")
    return {"weight": W, "q": q["q"], "dequantized": q["dequantized"], "error": W - q["dequantized"], "scales": q["scales"],
            "max_abs_error": q["max_abs_error"], "mse": q["mse"], "storage_bits": q["storage_bits"], "fp32_bits": q["fp32_bits"],
            "compression": q["fp32_bits"] / q["storage_bits"], "mse_by_bits": [by_bits[8], by_bits[4], by_bits[2]],
            "mse_other_granularity": other["mse"], "max_scale": float(np.max(q["scales"])),
            "half_max_scale": float(np.max(q["scales"])) / 2.0}


def _q_oracle(p, e):
    W = [list(map(float, r)) for r in e["weight"]]
    deq, scales = _ref_quant(W, p["bits"], p["scheme"], p["per_channel"])
    n_scales = len(W) if p["per_channel"] else 1
    bits = len(W) * len(W[0]) * p["bits"] + n_scales * 32 * (2 if p["scheme"] == "asymmetric" else 1)
    return [all_close("dequantized_loops", e["dequantized"], deq, tol=1e-9, method="scalar round-and-clip loops"),
            all_close("scales", e["scales"], scales, tol=1e-9, method="range / levels by hand"),
            holds("half_step_bound", all(abs(a - b) <= s / 2 + 1e-9 for ra, rb, s in
                                         zip(W, deq, scales * len(W) if n_scales == 1 else scales) for a, b in zip(ra, rb)),
                  "|w - w_hat| <= scale/2 everywhere", "rounding bound"),
            holds("storage_bits", e["storage_bits"] == bits, f"{bits} bits", "closed-form count"),
            holds("fewer_bits_more_error", e["mse_by_bits"][0] <= e["mse_by_bits"][1] <= e["mse_by_bits"][2],
                  "MSE grows as bits shrink", "monotonicity")]


def _q_teach(p, e):
    W, D, E = e["weight"], e["dequantized"], e["error"]
    rows, cols = len(W), len(W[0])
    flat = lambda m: tuple(float(v) for r in m for v in r)  # noqa: E731
    heat = HeatmapView(
        title="Weights, their quantized copy, and the error", values=tuple(tuple(r) for r in W), diverging=True, digits=2,
        row_labels=tuple(f"r{i}" for i in range(rows)), col_labels=tuple(f"c{j}" for j in range(cols)),
        frames=((0.0, flat(W), ()), (1.0, flat(D), ()), (2.0, flat(E), ())),
        beats=(Beat(f"Here is a {rows} by {cols} block of weights stored as 32-bit floats."),
               Beat(f"Snap each weight to one of the levels of a {p['bits']}-bit grid and store only the integer plus a scale.",
                    animate=("heatmap", 0, 1), step=f"ŵ = scale · round(w / scale), scale ≤ {fmt(e['max_scale'], 3)}"),
               Beat(f"What is left is rounding error, never more than half a step: here at most {fmt(e['max_abs_error'], 3)}.",
                    animate=("heatmap", 1, 2), step=f"max |w − ŵ| = {fmt(e['max_abs_error'], 3)}"),
               Beat(f"Storage drops from {e['fp32_bits']} to {e['storage_bits']} bits, {fmt(e['compression'], 3)} times smaller.",
                    step=f"compression = {fmt(e['compression'], 3)}×")),
        panel_title=f"{p['bits']}-bit {p['scheme']} quantization", evidence=("dequantized", "max_abs_error"))
    other = "per-tensor" if p["per_channel"] else "per-channel"
    bars = BarsView(
        title="Mean squared error by bit width", values=tuple(e["mse_by_bits"]), labels=("8-bit", "4-bit", "2-bit"),
        beats=(Beat(f"Each bit removed doubles the step size: errors grow from {fmt(e['mse_by_bits'][0], 3)} at eight bits to {fmt(e['mse_by_bits'][2], 3)} at two."),
               Beat(f"Switching to {other} scales would give error {fmt(e['mse_other_granularity'], 3)} instead of {fmt(e['mse'], 3)}: one large weight inflates a shared scale.")),
        evidence=("mse_by_bits", "mse_other_granularity"))
    return Teaching(
        hook="A model's weights take gigabytes in 32-bit floats. Can they survive being stored in four bits?",
        intuition="Replace each number by the nearest mark on a coarse ruler; a ruler scaled to the data loses little.",
        steps=(Step("symmetric: scale = max|w| / (2^(b−1) − 1)", "Fit the grid to the largest magnitude."),
               Step("q = clip(round(w / scale)),  ŵ = q · scale", "Store small integers, rebuild approximately."),
               Step("|w − ŵ| ≤ scale / 2", "Rounding error is at most half a step."),
               Step("per-channel: one scale per row", "Separate scales stop one outlier ruining every row.")),
        visuals=(heat, bars),
        takeaway="Quantization stores weights as low-bit integers plus scales; error is bounded by half a step, and finer-grained scales handle outliers.",
        misconception=("quantization error is random noise you cannot control", "it is bounded by half the step, which the scale choice sets"),
        result_lines=(f"max error = {fmt(e['max_abs_error'], 3)}", f"compression = {fmt(e['compression'], 3)}×"),
        practice=(Practice("What is the largest possible rounding error per weight?", fmt(e["half_max_scale"], 3),
                           "Half the largest scale."),),
        formal_note="Round-to-nearest uniform quantization; GPTQ/AWQ-style methods choose roundings to minimize output error.",
        application="Running large language models on laptops and phones; int8 and int4 inference kernels.")


QUANT = Capability(
    id="ml.applied_ai.quantization", domain="ai_ml", category=CAT, title="Weight quantization",
    summary="Quantize a weight block to 8, 4 or 2 bits and bound the rounding error.",
    objectives=("Compute scales and zero points", "Bound quantization error", "Compare per-tensor and per-channel scales"),
    topics=("Quantization",),
    params=(p_choice("bits", 4, (8, 4, 2), "Bit width") if False else p_int("bits", 4, 2, 8, "Bit width (2, 4 or 8)"),
            p_choice("scheme", "symmetric", ("symmetric", "asymmetric"), "Quantization scheme"),
            p_bool("per_channel", False, "One scale per row"), p_bool("outlier", True, "Insert one large outlier weight"),
            p_int("rows", 6, 2, 8, "Rows"), p_int("cols", 8, 2, 8, "Columns"), p_int("seed", 1, 0, 9999, "Seed")),
    examples=({"bits": 4, "scheme": "symmetric", "per_channel": False, "outlier": True, "rows": 6, "cols": 8, "seed": 1},
              {"bits": 8, "scheme": "asymmetric", "per_channel": True, "outlier": False, "rows": 4, "cols": 6, "seed": 3},
              {"bits": 2, "scheme": "symmetric", "per_channel": True, "outlier": True, "rows": 5, "cols": 5, "seed": 7}),
    invalid_examples=({"bits": 3}, {"rows": 20}),
    assumptions=("Round-to-nearest uniform grid", "Scales stored as 32-bit floats"),
    limitations=(TOY, "Activation quantization and calibration are not covered"),
    compute=_q_compute, oracle=_q_oracle, teach=_q_teach,
    oracle_method="Scalar round-and-clip loops, half-step bound, closed-form storage count",
    result_kind="exact", difficulty="intermediate", visual_family="heatmap",
    cross_check=lambda p: _bits_ok(p["bits"]), tags=("quantization", "efficiency"))


def _bits_ok(b: int) -> None:
    if b not in (2, 4, 8):
        raise ValueError("bits must be 2, 4 or 8")


# ============================================================================ QLoRA memory


def _ql_compute(p):
    g = np.random.default_rng(p["seed"])
    W = g.normal(0, 0.5, (p["d_out"], p["d_in"]))
    ad = rt.init_lora(p["d_out"], p["d_in"], p["rank"], seed=p["seed"], zero_b=False)
    r = rt.qlora(W, ad["A"], ad["B"], bits=p["bits"])
    base = rt.quantize(W, bits=p["bits"], granularity="per_channel")
    return {"base_bits": r["base_bits"], "adapter_bits": r["adapter_bits"], "total_bits": r["total_bits"],
            "fp16_full_bits": r["fp16_full_bits"], "max_abs_error": r["max_abs_error"], "base_max_error": base["max_abs_error"],
            "trainable": r["trainable_params"], "frozen": r["frozen_params"],
            "saving": r["fp16_full_bits"] / r["total_bits"], "weight": W, "A": ad["A"], "B": ad["B"],
            "effective": r["effective_weight"], "kib_full": r["fp16_full_bits"] / 8192, "kib_total": r["total_bits"] / 8192}


def _ql_oracle(p, e):
    W = [list(map(float, r)) for r in e["weight"]]
    deq, _ = _ref_quant(W, p["bits"], "symmetric", True)
    merged_delta = ref.loop_lora_merge(np.zeros_like(np.array(W)), e["A"], e["B"], 1.0)
    eff = np.array(deq) + np.array(merged_delta)
    d_out, d_in, r = p["d_out"], p["d_in"], p["rank"]
    return [all_close("effective_weight", e["effective"], eff, tol=1e-9, method="loop quantizer + loop LoRA merge"),
            holds("base_bits", e["base_bits"] == d_out * d_in * p["bits"] + d_out * 32, "d_out*d_in*b + d_out*32", "closed form"),
            holds("adapter_bits", e["adapter_bits"] == r * (d_in + d_out) * 16, "r(d_in + d_out)*16", "closed form"),
            holds("full_bits", e["fp16_full_bits"] == d_out * d_in * 16, "d_out*d_in*16", "closed form"),
            close("error_is_base_quantization_error", e["max_abs_error"],
                  float(np.max(np.abs(np.array(W) - np.array(deq)))), tol=1e-9, method="adapters add no error")]


def _ql_teach(p, e):
    bars = BarsView(
        title="Memory for one layer, in kibibytes", values=(e["kib_full"], e["base_bits"] / 8192, e["adapter_bits"] / 8192, e["kib_total"]),
        labels=("16-bit full", f"{p['bits']}-bit base", "16-bit adapters", "QLoRA total"),
        beats=(Beat(f"Fine-tuning this {p['d_out']} by {p['d_in']} layer in 16-bit needs {fmt(e['kib_full'], 4)} kibibytes just for weights.",
                    step="full: d_out·d_in·16 bits"),
               Beat(f"QLoRA freezes the base and stores it in {p['bits']} bits, plus one scale per row.",
                    step=f"base: d_out·d_in·{p['bits']} + d_out·32 bits"),
               Beat(f"Only the rank-{p['rank']} adapters stay in 16-bit and receive gradients: {e['trainable']} numbers.",
                    step="adapters: r(d_in + d_out)·16 bits"),
               Beat(f"Total: {fmt(e['kib_total'], 4)} kibibytes, {fmt(e['saving'], 3)} times less.",
                    step=f"saving = {fmt(e['saving'], 3)}×")),
        panel_title="QLoRA memory", evidence=("base_bits", "adapter_bits", "total_bits"))
    table = TableView(
        title="What does the compression cost?", headers=("quantity", "value"),
        rows=(("max error of effective weight", fmt(e["max_abs_error"], 3)), ("max error of quantized base", fmt(e["base_max_error"], 3)),
              ("trainable parameters", str(e["trainable"])), ("frozen parameters", str(e["frozen"]))),
        beats=(Beat("The only approximation is the base quantization; the adapters are exact, so both errors match."),
               Beat("Training then learns adapters that also compensate for that quantization error.")),
        evidence=("max_abs_error", "base_max_error"))
    return Teaching(
        hook="How do people fine-tune a large language model on a single consumer GPU?",
        intuition="Shrink the frozen part as much as possible, and keep only the small trainable part in higher precision.",
        steps=(Step("W_eff = dequant(Q_b(W)) + B A", "Quantized frozen base plus full-precision adapters."),
               Step("memory ≈ d_out·d_in·b + r(d_in + d_out)·16 bits", "Base memory scales with b, adapters with r."),
               Step("gradients flow only into A and B", "Optimizer state is needed only for the adapters.")),
        visuals=(bars, table),
        takeaway="QLoRA combines low-bit storage of the frozen base with small 16-bit adapters, cutting fine-tuning memory several-fold.",
        misconception=("QLoRA trains a 4-bit model", "the base is stored in low bits and frozen; training happens in the 16-bit adapters"),
        result_lines=(f"memory {fmt(e['kib_full'], 4)} → {fmt(e['kib_total'], 4)} KiB", f"saving {fmt(e['saving'], 3)}×"),
        practice=(Practice("How many bits do the adapters take?", str(e["adapter_bits"]), "r(d_in + d_out) parameters at 16 bits."),),
        formal_note="Dettmers et al. use NF4 with double quantization and paged optimizers; this lesson uses uniform symmetric integers.",
        application="Single-GPU fine-tuning of large language models.")


QLORA = Capability(
    id="ml.applied_ai.qlora_memory", domain="ai_ml", category=CAT, title="QLoRA: quantized base plus adapters",
    summary="Count the memory of a quantized frozen layer with 16-bit LoRA adapters and check the effective weight.",
    objectives=("Combine quantization with LoRA", "Count QLoRA memory", "Locate the approximation error"),
    topics=("QLoRA",),
    params=(p_int("d_out", 32, 8, 64, "Layer output size"), p_int("d_in", 32, 8, 64, "Layer input size"),
            p_int("rank", 4, 1, 8, "Adapter rank"), p_int("bits", 4, 4, 8, "Base bit width (4 or 8)"), p_int("seed", 0, 0, 9999, "Seed")),
    examples=({"d_out": 32, "d_in": 32, "rank": 4, "bits": 4, "seed": 0}, {"d_out": 64, "d_in": 48, "rank": 8, "bits": 4, "seed": 3},
              {"d_out": 16, "d_in": 24, "rank": 2, "bits": 8, "seed": 5}),
    invalid_examples=({"bits": 5}, {"rank": 20}),
    assumptions=("Per-channel symmetric quantization of the base", "Adapters and the full baseline in 16-bit"),
    limitations=(TOY, "Optimizer state and activations, which dominate real memory budgets, are not counted"),
    compute=_ql_compute, oracle=_ql_oracle, teach=_ql_teach,
    oracle_method="Closed-form bit counts; effective weight rebuilt with loop quantizer and loop LoRA merge",
    result_kind="exact", difficulty="advanced", prerequisites=("ml.applied_ai.lora_finetuning", "ml.applied_ai.quantization"),
    visual_family="bars", cross_check=lambda p: _bits48(p["bits"]), tags=("qlora", "efficiency"))


def _bits48(b: int) -> None:
    if b not in (4, 8):
        raise ValueError("bits must be 4 or 8")


# ============================================================================ distillation


def _kd_compute(p):
    zt, zs, T = p["teacher"], p["student"], p["temperature"]
    if len(zt) != len(zs):
        raise ValueError("teacher and student need the same number of classes")
    d = rt.distillation_loss(zt, zs, T)
    temps = sorted({1.0, T, 2.0 * T, 4.0})
    soft = [(t, rt.distillation_loss(zt, zs, t)["teacher_soft"].tolist()) for t in temps]
    hard = rt.distillation_loss(zt, zs, 1.0)
    return {"teacher_soft": d["teacher_soft"], "student_soft": d["student_soft"], "kl": d["kl"], "loss": d["loss"],
            "grad": d["grad_student_logits"], "temps": temps, "soft_frames": soft, "teacher_t1": hard["teacher_soft"],
            "top_class": int(np.argmax(zt)), "second_soft": float(sorted(d["teacher_soft"])[-2]),
            "second_t1": float(sorted(hard["teacher_soft"])[-2])}


def _kd_oracle(p, e):
    zt, zs, T = p["teacher"], p["student"], p["temperature"]
    pt, qs = ref.exact_softmax(zt, T), ref.exact_softmax(zs, T)

    def loss(z):
        m = max(z / T for z in z)
        q = [math.exp(v / T - m) for v in z]
        s = sum(q)
        return T * T * sum(a * math.log(a / (b / s)) for a, b in zip(pt, q) if a > 0)

    return [all_close("teacher_soft", e["teacher_soft"], pt, tol=1e-12, method="exact SymPy softmax"),
            close("kl", e["kl"], ref.loop_kl(pt, qs), tol=1e-10, method="loop KL of exact softmaxes"),
            close("loss", e["loss"], T * T * ref.loop_kl(pt, qs), tol=1e-10, method="T² KL"),
            all_close("gradient", e["grad"], ref.central_difference(lambda z: loss(list(z)), zs), tol=1e-6,
                      method="central differences"),
            holds("gradient_sums_to_zero", abs(sum(e["grad"])) < 1e-12, "Σ ∂L/∂z = 0", "softmax invariance")]


def _kd_teach(p, e):
    labels = tuple(f"class {i}" for i in range(len(p["teacher"])))
    frames = e["soft_frames"]
    bars = BarsView(
        title="Raising the temperature reveals the teacher's hints", values=tuple(e["teacher_soft"]), labels=labels,
        frames=tuple((t, tuple(v), (e["top_class"],)) for t, v in frames), normalized=True,
        beats=(Beat(f"At temperature one the teacher is confident: its runner-up class gets only {fmt(e['second_t1'], 3)}.",
                    step="p_T = softmax(z / T)"),
               Beat("Raise the temperature and probability spreads to the other classes.", animate=("bars", 0, len(frames) - 1)),
               Beat(f"At T equal to {fmt(p['temperature'], 3)} the runner-up gets {fmt(e['second_soft'], 3)}: which wrong answers are nearly right is now visible.",
                    step=f"runner-up at T = {fmt(p['temperature'], 3)}: {fmt(e['second_soft'], 3)}")),
        panel_title="Soft targets", evidence=("soft_frames", "teacher_soft"))
    rows = tuple((labels[i], fmt(a, 3), fmt(b, 3), fmt(g, 3)) for i, (a, b, g) in
                 enumerate(zip(e["teacher_soft"], e["student_soft"], e["grad"])))
    table = TableView(
        title="Matching the student to the teacher", headers=("class", "teacher p_T", "student q_T", "∂L/∂z"), rows=rows,
        beats=(Beat(f"The distillation loss is T squared times the KL divergence: {fmt(e['loss'], 4)}.",
                    step=f"L = T²·KL(p_T ‖ q_T) = {fmt(e['loss'], 4)}"),
               Beat("Its gradient is T times student minus teacher, so each logit moves toward the teacher's soft probability.",
                    step="∂L/∂z_s = T (q_T − p_T)")),
        panel_title="Distillation loss", evidence=("loss", "grad"))
    return Teaching(
        hook="How can a small model learn more from a big model than from the true labels alone?",
        intuition="The teacher's full probability list says which mistakes are reasonable; that is richer than a single right answer.",
        steps=(Step("p_T = softmax(z_teacher / T),  q_T = softmax(z_student / T)", "Soften both distributions."),
               Step("L = T² · KL(p_T ‖ q_T)", "Match the student to the teacher's soft targets."),
               Step("∂L/∂z_student = T (q_T − p_T)", "A simple, exact gradient.")),
        visuals=(bars, table),
        takeaway="Knowledge distillation trains a student on the teacher's temperature-softened probabilities, transferring 'dark knowledge' about similar classes.",
        misconception=("distillation just copies the teacher's top answer", "it matches the whole softened distribution, including runner-up classes"),
        result_lines=(f"KL = {fmt(e['kl'], 4)}", f"loss = {fmt(e['loss'], 4)}"),
        practice=(Practice("What is the distillation loss at this temperature?", fmt(e["loss"], 4), "Multiply the KL divergence by T²."),),
        formal_note="Hinton, Vinyals and Dean: the T² factor keeps gradient magnitudes comparable across temperatures.",
        application="Compressing large models into fast students for phones and low-latency serving.")


KD = Capability(
    id="ml.applied_ai.knowledge_distillation", domain="ai_ml", category=CAT, title="Knowledge distillation",
    summary="Soften teacher and student logits with temperature and compute the distillation loss and gradient.",
    objectives=("Compute temperature-softened probabilities", "Compute the distillation loss", "Interpret its gradient"),
    topics=("Knowledge distillation",),
    params=(p_vector("teacher", [4.0, 1.5, 0.5, -1.0], -8, 8, 3, 6, "Teacher logits"),
            p_vector("student", [2.0, 2.0, 0.0, 0.0], -8, 8, 3, 6, "Student logits"),
            p_float("temperature", 3.0, 1.0, 8.0, "Temperature T")),
    examples=({"teacher": [4.0, 1.5, 0.5, -1.0], "student": [2.0, 2.0, 0.0, 0.0], "temperature": 3.0},
              {"teacher": [6.0, 0.0, 3.0], "student": [1.0, 1.0, 1.0], "temperature": 2.0},
              {"teacher": [2.0, 1.0, 0.0, -1.0, -2.0], "student": [0.0, 0.5, 1.0, 0.0, -1.0], "temperature": 5.0}),
    invalid_examples=({"teacher": [1.0, 2.0, 3.0], "student": [1.0, 2.0]}, {"temperature": 0.5}),
    assumptions=("Single example, soft-target loss only",), limitations=(TOY, "The hard-label loss term is omitted"),
    compute=_kd_compute, oracle=_kd_oracle, teach=_kd_teach,
    oracle_method="Exact SymPy softmax, loop KL and finite-difference gradient",
    result_kind="numerical", difficulty="intermediate", visual_family="bars",
    cross_check=lambda p: _same_len(p["teacher"], p["student"]), tags=("distillation", "compression"))


def _same_len(a, b) -> None:
    if len(a) != len(b):
        raise ValueError("teacher and student need the same number of classes")


# ============================================================================ inference serving


def _srv_compute(p):
    kw = dict(requests=p["requests"], prompt_tokens=p["prompt_tokens"], output_tokens=p["output_tokens"],
              prefill_ms_per_token=p["prefill_ms"], decode_ms_per_step=p["decode_ms"], batch_overhead_ms=5.0)
    sizes = [1, 2, 4, 8, 16, 32]
    sweep = [rt.serving_throughput(batch_size=b, **kw) for b in sizes]
    mine = rt.serving_throughput(batch_size=p["batch_size"], **kw)
    cached = rt.serving_throughput(batch_size=p["batch_size"], prefix_cache_hit_rate=p["cache_hit_rate"], **kw)
    return {"sizes": sizes, "tps": [s["tokens_per_second"] for s in sweep], "latency": [s["mean_latency_ms"] for s in sweep],
            "tps_mine": mine["tokens_per_second"], "total_ms": mine["total_ms"], "batches": mine["batches"],
            "latency_mine": mine["mean_latency_ms"], "tps_cached": cached["tokens_per_second"], "total_ms_cached": cached["total_ms"],
            "cache_gain_pct": 100 * (cached["tokens_per_second"] / mine["tokens_per_second"] - 1),
            "batch_gain": sweep[-1]["tokens_per_second"] / sweep[0]["tokens_per_second"]}


def _srv_total(p, batch: int, hit: float) -> float:
    full, rem = divmod(p["requests"], batch)
    cost = lambda b: 5.0 + p["prefill_ms"] * p["prompt_tokens"] * b * (1 - hit) + p["output_tokens"] * p["decode_ms"]  # noqa: E731
    return full * cost(batch) + (cost(rem) if rem else 0.0)


def _srv_oracle(p, e):
    gen = p["requests"] * p["output_tokens"]
    tps = [gen / (_srv_total(p, b, 0.0) / 1000) for b in e["sizes"]]
    return [all_close("throughput_closed_form", e["tps"], tps, tol=1e-10, method="full batches + remainder by hand"),
            close("total_ms", e["total_ms"], _srv_total(p, p["batch_size"], 0.0), tol=1e-12, method="closed form"),
            close("cached_total_ms", e["total_ms_cached"], _srv_total(p, p["batch_size"], p["cache_hit_rate"]), tol=1e-12,
                  method="closed form with cache hits"),
            holds("batches", e["batches"] == math.ceil(p["requests"] / p["batch_size"]), "⌈requests / batch⌉", "closed form")]


def _srv_teach(p, e):
    labels = tuple(f"batch {b}" for b in e["sizes"])
    bars = BarsView(
        title="Throughput versus batch size (illustrative cost model)", values=tuple(e["tps"]), labels=labels,
        beats=(Beat(f"Serving {p['requests']} requests, each generating {p['output_tokens']} tokens.",
                    step="batch time = overhead + prefill + steps · decode"),
               Beat("Decoding is memory-bound: one decoding step costs about the same for one request or many, so batching shares it.",
                    step="decode cost shared across the batch"),
               Beat(f"In this model, going from batch one to thirty-two multiplies throughput by {fmt(e['batch_gain'], 3)}.",
                    step=f"× {fmt(e['batch_gain'], 3)} tokens per second")),
        panel_title="Batching", evidence=("tps",))
    table = TableView(
        title="Your setting, with and without a prefix cache", headers=("setting", "tokens / s", "total ms"),
        rows=((f"batch {p['batch_size']}", fmt(e["tps_mine"], 4), fmt(e["total_ms"], 4)),
              (f"batch {p['batch_size']} + {fmt(100 * p['cache_hit_rate'], 3)}% cache hits", fmt(e["tps_cached"], 4),
               fmt(e["total_ms_cached"], 4))),
        beats=(Beat("A prefix cache reuses the prompt computation shared by many requests, such as a common system prompt."),
               Beat(f"With {fmt(100 * p['cache_hit_rate'], 3)} percent of prompt tokens cached, throughput rises by {fmt(e['cache_gain_pct'], 3)} percent.",
                    step=f"+{fmt(e['cache_gain_pct'], 3)}% throughput"),
               Beat(f"The cost: each batch now takes {fmt(e['latency_mine'], 4)} milliseconds, so bigger batches raise per-request latency.")),
        panel_title="Inference caching", evidence=("tps_cached", "total_ms_cached"))
    return Teaching(
        hook="Why does a language-model server wait a moment to group requests instead of answering each one immediately?",
        intuition="Each decoding step reads all the weights from memory; reading them once for many requests is much cheaper per request.",
        steps=(Step("inference = prefill (read prompt) + decode (one token per step)", "Two phases with different costs."),
               Step("batch time = overhead + prefill·tokens·batch·(1 − hit) + steps·decode", "Our illustrative cost model."),
               Step("throughput = generated tokens / total time", "Batching amortizes decode; caching removes repeated prefill.")),
        visuals=(bars, table),
        takeaway="In a memory-bound model, batching multiplies throughput and prefix caching removes repeated prompt work, at the cost of latency.",
        misconception=("bigger batches make every request faster", "throughput rises, but each request waits for its whole batch"),
        result_lines=(f"batch {p['batch_size']}: {fmt(e['tps_mine'], 4)} tokens/s", f"with cache: {fmt(e['tps_cached'], 4)} tokens/s"),
        practice=(Practice(f"How many batches are needed for {p['requests']} requests at batch size {p['batch_size']}?",
                           str(e["batches"]), "Round requests / batch size up."),),
        formal_note="Illustrative arithmetic, not a benchmark: real servers use continuous batching and paged KV caches.",
        application="LLM serving systems such as vLLM and TGI; batch inference jobs over large datasets.")


SERVING = Capability(
    id="ml.applied_ai.inference_batching_caching", domain="ai_ml", category=CAT, title="Model inference: batching and caching",
    summary="Use an illustrative cost model to see how batching and prefix caching change throughput and latency.",
    objectives=("Separate prefill and decode costs", "Compute throughput under batching", "Quantify prefix-cache savings"),
    topics=("Model inference", "Batch processing", "Inference caching"),
    params=(p_int("requests", 64, 8, 512, "Requests to serve"), p_int("batch_size", 8, 1, 64, "Batch size"),
            p_int("prompt_tokens", 200, 10, 2000, "Prompt tokens per request"), p_int("output_tokens", 50, 5, 500, "Output tokens"),
            p_float("prefill_ms", 0.5, 0.05, 2.0, "Prefill milliseconds per prompt token"),
            p_float("decode_ms", 20.0, 5.0, 60.0, "Milliseconds per decoding step"),
            p_float("cache_hit_rate", 0.5, 0.0, 1.0, "Fraction of prompt tokens served from the prefix cache")),
    examples=({"requests": 64, "batch_size": 8, "prompt_tokens": 200, "output_tokens": 50, "prefill_ms": 0.5, "decode_ms": 20.0,
               "cache_hit_rate": 0.5},
              {"requests": 100, "batch_size": 16, "prompt_tokens": 1000, "output_tokens": 20, "prefill_ms": 0.3, "decode_ms": 25.0,
               "cache_hit_rate": 0.8},
              {"requests": 30, "batch_size": 4, "prompt_tokens": 50, "output_tokens": 200, "prefill_ms": 1.0, "decode_ms": 15.0,
               "cache_hit_rate": 0.2}),
    invalid_examples=({"batch_size": 0}, {"cache_hit_rate": 1.5}),
    assumptions=("Decode step cost independent of batch size (memory-bound)", "Fixed 5 ms overhead per batch"),
    limitations=("Conceptual system lesson: an illustrative arithmetic cost model, not a measured benchmark",
                 "Ignores KV-cache memory limits, continuous batching and network latency"),
    compute=_srv_compute, oracle=_srv_oracle, teach=_srv_teach,
    oracle_method="Closed-form batch arithmetic (full batches plus remainder) recomputed by hand",
    result_kind="conceptual", difficulty="introductory", visual_family="bars", tags=("inference", "serving"))


# ============================================================================ sliced evaluation & deployment gate


def _expand(counts):
    tp, fp, fn, tn = counts
    yt = [1] * tp + [0] * fp + [1] * fn + [0] * tn
    yp = [1] * tp + [1] * fp + [0] * fn + [0] * tn
    return yt, yp


def _sl_compute(p):
    ya, pa = _expand(p["group_a"])
    yb, pb = _expand(p["group_b"])
    m = rt.sliced_binary_metrics(ya + yb, pa + pb, ["A"] * len(ya) + ["B"] * len(yb), min_metric=p["min_recall"],
                                 max_gap=p["max_gap"], gate_metric="recall")
    ga, gb, ov = m["groups"]["A"], m["groups"]["B"], m["overall"]
    return {"A": ga, "B": gb, "overall": ov, "gap": m["gap"], "worst": m["worst_group"], "gate_passed": m["gate_passed"],
            "reasons": m["reasons"], "share_a_pct": 100 * ga["n"] / ov["n"]}


def _sl_oracle(p, e):
    def stats(c):
        tp, fp, fn, tn = (Fraction(v) for v in c)
        n = tp + fp + fn + tn
        return {"accuracy": (tp + tn) / n, "recall": tp / (tp + fn), "fpr": fp / (fp + tn) if fp + tn else Fraction(0),
                "precision": tp / (tp + fp) if tp + fp else Fraction(0)}
    a, b = stats(p["group_a"]), stats(p["group_b"])
    na, nb = sum(p["group_a"]), sum(p["group_b"])
    acc = (a["accuracy"] * na + b["accuracy"] * nb) / (na + nb)
    gap = abs(a["recall"] - b["recall"])
    gate = min(a["recall"], b["recall"]) >= Fraction(str(p["min_recall"])) and gap <= Fraction(str(p["max_gap"]))
    return [holds("group_metrics_exact", all(abs(float(s[k]) - e[g][k]) < 1e-12 for g, s in (("A", a), ("B", b)) for k in s),
                  "accuracy, recall, FPR and precision from exact fractions", "Fraction arithmetic"),
            close("overall_is_weighted_mean", e["overall"]["accuracy"], float(acc), tol=1e-12, method="n-weighted average of slices"),
            close("recall_gap", e["gap"], float(gap), tol=1e-12, method="exact difference"),
            holds("gate_decision", e["gate_passed"] == gate, f"gate {'passes' if gate else 'fails'}", "threshold logic by hand")]


def _sl_teach(p, e):
    A, B, O = e["A"], e["B"], e["overall"]
    bars = BarsView(
        title="One average hides two very different groups", values=(O["accuracy"], A["accuracy"], B["accuracy"], O["recall"], A["recall"], B["recall"]),
        labels=("acc all", "acc A", "acc B", "recall all", "recall A", "recall B"),
        frames=((0.0, (O["accuracy"], 0.0, 0.0, O["recall"], 0.0, 0.0), (0, 3)),
                (1.0, (O["accuracy"], A["accuracy"], B["accuracy"], O["recall"], A["recall"], B["recall"]), (2, 5))),
        beats=(Beat(f"On the whole test set the model looks fine: accuracy {fmt(O['accuracy'], 3)}, recall {fmt(O['recall'], 3)}.",
                    step=f"overall recall = {fmt(O['recall'], 3)}"),
               Beat(f"Now slice by group. Group A is {fmt(e['share_a_pct'], 3)} percent of the data.", animate=("bars", 0, 1)),
               Beat(f"Recall is {fmt(A['recall'], 3)} for A but {fmt(B['recall'], 3)} for B: the model misses B's positive cases far more often.",
                    step=f"recall gap = {fmt(e['gap'], 3)}")),
        panel_title="Sliced evaluation", evidence=("A", "B", "overall"))
    rows = tuple((g, str(s["tp"]), str(s["fp"]), str(s["fn"]), str(s["tn"]), fmt(s["recall"], 3), fmt(s["fpr"], 3))
                 for g, s in (("A", A), ("B", B), ("all", O)))
    verdict = "PASS" if e["gate_passed"] else "FAIL"
    table = TableView(
        title=f"Deployment gate: {verdict}", headers=("group", "TP", "FP", "FN", "TN", "recall", "FPR"), rows=rows,
        beats=(Beat(f"A release gate requires every group's recall to reach {fmt(p['min_recall'], 3)} and the gap to stay within {fmt(p['max_gap'], 3)}.",
                    step=f"min recall ≥ {fmt(p['min_recall'], 3)}, gap ≤ {fmt(p['max_gap'], 3)}"),
               Beat("The model passes the gate and may ship." if e["gate_passed"] else
                    f"The gate fails, driven by group {e['worst']}: fix the data or model before deploying.",
                    step=f"gate: {verdict}")),
        panel_title="Deployment decision", evidence=("gate_passed", "gap"))
    return Teaching(
        hook="A model scores well on the test set. Is it ready to ship to everyone it will affect?",
        intuition="An average can hide a group the model serves badly; evaluate each group separately before trusting the average.",
        steps=(Step("recall = TP / (TP + FN),  FPR = FP / (FP + TN)", "Per-group error rates from confusion counts."),
               Step("overall accuracy = Σ_g (n_g / n) · accuracy_g", "The average is weighted toward the larger group."),
               Step("gate: min_g recall_g ≥ τ  and  max gap ≤ δ", "Turn the evaluation into an explicit release rule.")),
        visuals=(bars, table),
        takeaway="Responsible deployment evaluates metrics per group and gates release on the worst group and the gap, not only on the average.",
        misconception=("good overall accuracy means the model is fair", "a large group can mask poor performance on a smaller one"),
        result_lines=(f"recall A {fmt(A['recall'], 3)}, B {fmt(B['recall'], 3)}", f"gate: {verdict}"),
        practice=(Practice("What is group B's recall?", fmt(B["recall"], 3), "TP / (TP + FN) for group B."),),
        formal_note="Equal-opportunity style check (recall parity). Which metric and threshold are appropriate is a context-specific policy choice.",
        application="Pre-deployment model cards, fairness audits and release gates in ML pipelines.")


def _sl_check(p):
    for g in ("group_a", "group_b"):
        tp, fp, fn, tn = p[g]
        if tp + fn == 0:
            raise ValueError(f"{g} needs at least one positive example")
        if tp + fp + fn + tn > 2000:
            raise ValueError(f"{g} has more than 2000 examples")


SLICED = Capability(
    id="ml.applied_ai.sliced_evaluation_gate", domain="ai_ml", category=CAT, title="Sliced model evaluation and deployment gates",
    summary="Compute per-group confusion metrics, expose a hidden recall gap, and apply a release gate.",
    objectives=("Compute per-group recall and false-positive rate", "Show how averages hide subgroup errors",
                "Apply an explicit deployment gate"),
    topics=("Model evaluation", "Responsible AI and deployment fundamentals"),
    params=(p_int_vector("group_a", [80, 10, 10, 300], 0, 2000, 4, 4, "Group A counts [TP, FP, FN, TN]"),
            p_int_vector("group_b", [12, 3, 18, 67], 0, 2000, 4, 4, "Group B counts [TP, FP, FN, TN]"),
            p_float("min_recall", 0.7, 0.0, 1.0, "Minimum recall required for every group"),
            p_float("max_gap", 0.1, 0.0, 1.0, "Largest allowed recall gap")),
    examples=({"group_a": [80, 10, 10, 300], "group_b": [12, 3, 18, 67], "min_recall": 0.7, "max_gap": 0.1},
              {"group_a": [45, 5, 5, 145], "group_b": [40, 6, 8, 146], "min_recall": 0.8, "max_gap": 0.1},
              {"group_a": [150, 40, 30, 780], "group_b": [20, 15, 5, 60], "min_recall": 0.75, "max_gap": 0.05}),
    invalid_examples=({"group_a": [0, 5, 0, 10]}, {"group_b": [1, 2, 3]}),
    assumptions=("Binary classifier with known group membership on a labelled test set",),
    limitations=("Covers one measurable slice of responsible AI (subgroup error rates); privacy, security, consent "
                 "and societal impact are not computed here",
                 "Counts are supplied by the user, not produced by a trained model"),
    compute=_sl_compute, oracle=_sl_oracle, teach=_sl_teach,
    oracle_method="Exact Fraction arithmetic for every rate, weighted-average identity and hand-evaluated gate logic",
    result_kind="exact", difficulty="introductory", cross_check=_sl_check, visual_family="bars",
    tags=("evaluation", "responsible ai", "deployment"))
