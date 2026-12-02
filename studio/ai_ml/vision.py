"""Computer vision capabilities: thin teaching layers over ``studio.mathcore.ml.vision``.

No convolution, pooling, NMS, or ViT algorithm is implemented here. ``compute`` calls
``studio.mathcore.ml.vision``, ``oracle`` verifies against ``studio.mathcore.reference.ml_seq_ref``
and direct structural invariants, and ``teach`` renders verified tensors, feature maps and boxes.
"""

from __future__ import annotations

import math

import numpy as np

from studio.advanced.capability import (
    Capability, Practice, Step, Teaching, all_close, close, fmt, holds, p_choice, p_float, p_int,
)
from studio.advanced.visuals import (
    BarsView, Beat, Curve, HeatmapView, PlotView, TableView, padded_range,
)
from studio.mathcore.ml import vision as vis
from studio.mathcore.reference import ml_seq_ref as seq_ref

CAT = "computer_vision"


# ============================================================================ image tensors & pixel channels


def _img_compute(p):
    img = vis.synthetic_image(p["pattern"], size=p["size"], channels=p["channels"], glyph="7", seed=0)
    ch0 = img[:, :, 0]
    ch_last = img[:, :, -1]
    scale_last = 1.0 - 0.25 * (p["channels"] - 1)
    max_diff_scaled = float(np.max(np.abs(ch_last - scale_last * ch0)))
    ch_means = [float(img[:, :, c].mean()) for c in range(p["channels"])]
    return {"img": img, "ch0": ch0, "ch_last": ch_last, "shape": list(img.shape),
            "height": int(img.shape[0]), "width": int(img.shape[1]), "channels": int(img.shape[2]),
            "n_elements": int(img.size), "scale_last": scale_last, "max_diff_scaled": max_diff_scaled,
            "ch_means": ch_means, "min_val": float(img.min()), "max_val": float(img.max())}


def _img_oracle(p, e):
    return [holds("tensor_shape_matches", e["shape"] == [p["size"], p["size"], p["channels"]],
                  f"shape = {tuple(e['shape'])}", "(H, W, C) tensor layout"),
            close("channel_scale_invariant", e["max_diff_scaled"], 0.0, tol=1e-9,
                  method="channel c equals (1 - 0.25 c) * channel 0"),
            close("element_count_matches", e["n_elements"], p["size"] * p["size"] * p["channels"], tol=1e-9,
                  method="H * W * C")]


def _img_teach(p, e):
    H, W, C = e["height"], e["width"], e["channels"]
    h0 = HeatmapView(
        title=f"Channel 0 of {H}x{W}x{C} {p['pattern']} image tensor",
        values=tuple(tuple(float(v) for v in row) for row in e["ch0"]), digits=2,
        row_labels=tuple(str(r) for r in range(H)), col_labels=tuple(str(c) for c in range(W)),
        beats=(Beat(f"An image is stored as a 3D float tensor of shape ({H}, {W}, {C}) holding {e['n_elements']} numbers.",
                    step=f"shape = ({H}, {W}, {C})"),
               Beat(f"Channel 0 intensities range from {fmt(e['min_val'], 2)} to {fmt(e['max_val'], 2)}; mean is {fmt(e['ch_means'][0], 3)}.",
                    step=f"mean intensity = {fmt(e['ch_means'][0], 3)}")),
        panel_title="Pixel tensor", evidence=("shape", "n_elements", "ch_means"))
    bars = BarsView(
        title="Mean pixel intensity across channels",
        values=tuple(e["ch_means"]), labels=tuple(f"ch {c}" for c in range(C)),
        beats=(Beat(f"Each color channel is its own {H}x{W} spatial slice stacked along the last axis."),),
        evidence=("ch_means",))
    return Teaching(
        hook="When a vision model sees a photograph, what mathematical object actually enters the first layer?",
        intuition="Every image is a 3D grid of numbers indexed by (row, column, color channel), turning visual patterns into linear-algebra arrays.",
        steps=(Step("image tensor shape = (height H, width W, channels C)", "Grayscale has C=1; RGB has C=3."),
               Step("total scalar entries = H * W * C", "Spatial resolution times spectral channels."),
               Step("normalized pixels lie in bounded range such as [0, 1]", "Keeps gradients well-conditioned.")),
        visuals=(h0, bars),
        takeaway="Digital images are rank-3 tensors (H, W, C) where each pixel channel forms a separate 2D spatial matrix.",
        misconception=("RGB images are 2D matrices where each entry holds three independent objects",
                       "an RGB image is a 3D array with a third axis of length 3 for pixel channels"),
        result_lines=(f"tensor shape = ({H}, {W}, {C}) holding {e['n_elements']} scalars",
                      f"last channel scale factor = {fmt(e['scale_last'], 2)}"),
        practice=(Practice(f"How many scalar numbers are inside a {H}x{W}x{C} image tensor?", str(e["n_elements"]),
                           "Multiply height by width by channels."),),
        application="Image preprocessing pipelines, camera Bayer demosaicing and CNN tensor batching.")


IMAGE_TENSORS = Capability(
    id="ml.computer_vision.image_tensors_channels", domain="ai_ml", category=CAT,
    title="Image representation as tensors and pixel channels",
    summary="Inspect how spatial pixels and multiple color channels pack into a 3D (H, W, C) tensor.",
    objectives=("Read an image as an (H, W, C) numerical array", "Compute tensor element counts",
                "Compare spatial distributions across pixel channels"),
    topics=("Image representation as tensors", "Pixel channels"),
    params=(p_choice("pattern", "glyph", ("edges", "checker", "glyph"), "Synthetic pattern"),
            p_int("size", 8, 7, 10, "Spatial resolution H = W"),
            p_int("channels", 3, 1, 3, "Channel depth C")),
    examples=({}, {"pattern": "edges", "size": 8, "channels": 2}, {"pattern": "checker", "size": 8, "channels": 3}),
    invalid_examples=({"size": 4}, {"channels": 5}),
    assumptions=("Channel-last (H, W, C) layout", "Synthetic spatial resolution 7..10 for clear grid cells"),
    limitations=("Up to 3 channels and 10x10 cells for crisp heatmap inspection",),
    compute=_img_compute, oracle=_img_oracle, teach=_img_teach,
    oracle_method="Exact shape, scalar count and channel-scaling identity checks",
    result_kind="exact", difficulty="introductory", visual_family="heatmap")


# ============================================================================ 2D convolution, kernels, padding, stride


def _conv_compute(p):
    img = vis.synthetic_image(p["pattern"], size=8, channels=1, glyph="7")
    ker = vis.STANDARD_KERNELS[p["kernel"]]
    out = vis.conv2d(img, ker, padding=p["padding"], stride=p["stride"], flip=False)
    oh, ow = out["output_shape"]
    wins = out["windows"]
    snaps = []
    for idx_f, frac in enumerate((0.15, 0.45, 0.75, 1.0)):
        k = max(1, min(len(wins), round(frac * len(wins))))
        grid = np.zeros((oh, ow), dtype=float)
        hi = []
        for wi, w in enumerate(wins[:k]):
            r, c = w["out"]
            grid[r, c] = w["sum"]
            if wi == k - 1:
                hi.append(r * ow + c)
        snaps.append((float(idx_f), [float(v) for v in grid.ravel()], hi))
    win0 = wins[0]
    w_last = wins[-1]
    return {"img": img[:, :, 0], "padded": out["padded"][:, :, 0], "kernel": ker, "output": out["output"],
            "snaps": snaps, "oh": oh, "ow": ow, "n_windows": len(wins),
            "win0_sum": win0["sum"], "wlast_sum": w_last["sum"],
            "out_min": float(out["output"].min()), "out_max": float(out["output"].max())}


def _conv_oracle(p, e):
    ref_out = seq_ref.loop_conv2d(e["img"], e["kernel"], padding=p["padding"], stride=p["stride"])
    oh_ref = seq_ref.count_windows(8, 3, p["padding"], p["stride"])
    return [all_close("conv2d_matches_loop", e["output"], ref_out, tol=1e-9,
                      method="independent nested-loop spatial dot product"),
            holds("output_shape_formula", e["oh"] == oh_ref and e["ow"] == oh_ref,
                  f"shape ({e['oh']}, {e['ow']}) == ({oh_ref}, {oh_ref})", "floor((n + 2p - k)/s) + 1"),
            holds("window_count_matches", e["n_windows"] == oh_ref * oh_ref,
                  f"{e['n_windows']} windows evaluated", "output pixel grid size")]


def _conv_teach(p, e):
    oh, ow = e["oh"], e["ow"]
    out_h = HeatmapView(
        id="fmap",
        title=f"3x3 {p['kernel']} feature map ({oh}x{ow}, pad={p['padding']}, stride={p['stride']})",
        values=tuple(tuple(float(v) for v in row) for row in e["output"]), digits=2,
        row_labels=tuple(str(r) for r in range(oh)), col_labels=tuple(str(c) for c in range(ow)),
        frames=tuple((float(t), tuple(float(v) for v in vals), tuple(int(i) for i in hi))
                     for t, vals, hi in e["snaps"]),
        beats=(Beat(f"Slide the 3x3 {p['kernel']} kernel across the 8x8 {p['pattern']} input with padding {p['padding']} and stride {p['stride']}; top-left sum is {fmt(e['win0_sum'], 3)}.",
                    step=f"top-left = {fmt(e['win0_sum'], 3)}"),
               Beat(f"Sweeping all {e['n_windows']} windows fills an {oh}x{ow} map spanning [{fmt(e['out_min'], 2)}, {fmt(e['out_max'], 2)}].",
                    animate=("fmap", 0, len(e["snaps"]) - 1), step=f"output shape = ({oh}, {ow})")),
        panel_title="Convolution sweep", evidence=("output", "oh", "ow", "win0_sum"))
    in_h = HeatmapView(
        title=f"Input 8x8 ({p['pattern']}) pixel intensities",
        values=tuple(tuple(float(v) for v in row) for row in e["img"]), digits=1,
        row_labels=tuple(str(r) for r in range(8)), col_labels=tuple(str(c) for c in range(8)),
        beats=(Beat(f"Zero-padding adds {p['padding']} border pixel(s) around this 8x8 grid before sliding the kernel."),),
        panel_title="Input image", evidence=("img",))
    return Teaching(
        hook="How can one tiny 3x3 weight template highlight every vertical edge across an entire image at once?",
        intuition="Sliding the same shared kernel across every patch computes local dot products everywhere; padding preserves borders while stride downsamples.",
        steps=(Step("pad borders by p zeros -> new size n + 2p", "Same-size conv uses p = 1 for 3x3."),
               Step("stride s advances window by s pixels per step", "Shrinks output spatially."),
               Step("output size = floor((n + 2p - k) / s) + 1", "Exact spatial dimension law.")),
        visuals=(out_h, in_h),
        takeaway="2D convolution slides a small shared kernel over padded windows at fixed stride to build spatially equivariant feature maps.",
        misconception=("using stride 2 cuts feature map size only at the edges",
                       "stride steps both axes by s, shrinking every spatial dimension roughly by factor s"),
        result_lines=(f"output size: floor((8 + 2*{p['padding']} - 3)/{p['stride']}) + 1 = {oh}",
                      f"response range = [{fmt(e['out_min'], 2)}, {fmt(e['out_max'], 2)}]"),
        practice=(Practice(f"With 8x8 input, 3x3 kernel, padding {p['padding']}, and stride {p['stride']}, what is output height?",
                           str(oh), "Apply floor((8 + 2p - 3)/s) + 1."),),
        application="Edge detectors, Gaussian denoising filters and CNN convolutional blocks.")


CONV2D = Capability(
    id="ml.computer_vision.conv2d_kernels", domain="ai_ml", category=CAT,
    title="2D convolution, kernels, padding and stride",
    summary="Sweep 3x3 kernels across synthetic patterns with configurable padding and stride.",
    objectives=("Apply a 3x3 kernel to extract feature maps", "Predict output size from padding and stride",
                "Verify sliding dot products against nested loops"),
    topics=("Convolution (vision)", "Kernels and feature maps", "Padding", "Stride"),
    params=(p_choice("pattern", "edges", ("edges", "checker", "glyph"), "Input pattern"),
            p_choice("kernel", "sobel_x", ("sobel_x", "sobel_y", "laplacian", "box_blur", "sharpen"), "3x3 kernel"),
            p_int("padding", 1, 0, 2, "Zero padding p"),
            p_int("stride", 1, 1, 2, "Stride s")),
    examples=({}, {"pattern": "glyph", "kernel": "laplacian", "padding": 0, "stride": 2},
              {"pattern": "checker", "kernel": "box_blur", "padding": 1, "stride": 1}),
    invalid_examples=({"kernel": "gabor"}, {"stride": 0}),
    assumptions=("Single-channel 8x8 synthetic input with standard 3x3 kernels",),
    limitations=("Cross-correlation convention standard in deep learning frameworks",),
    compute=_conv_compute, oracle=_conv_oracle, teach=_conv_teach,
    oracle_method="Independent loop convolution and window-count spatial formula",
    result_kind="exact", difficulty="introductory",
    prerequisites=("ml.computer_vision.image_tensors_channels",), visual_family="heatmap")


# ============================================================================ pooling & receptive fields


def _pool_compute(p):
    img = vis.synthetic_image("checker", size=8, channels=1)
    ker = vis.STANDARD_KERNELS["sobel_x"]
    fmap = vis.relu(vis.conv2d(img, ker, padding=1, stride=1, record=False)["output"])
    pooled = vis.pool2d(fmap, size=p["pool_size"], stride=p["pool_size"], mode=p["mode"])
    layers = [{"kernel": 3, "stride": 1, "dilation": 1},
              {"kernel": p["pool_size"], "stride": p["pool_size"], "dilation": 1}]
    for _ in range(p["extra_convs"]):
        layers.append({"kernel": 3, "stride": 1, "dilation": p["dilation"]})
    rf = vis.receptive_field(layers)
    return {"fmap": fmap, "pooled": pooled["output"], "pool_h": int(pooled["output"].shape[0]),
            "pool_size": p["pool_size"], "mode": p["mode"], "layers": layers, "rf": rf,
            "rf_vals": [r["receptive_field"] for r in rf], "rf_final": int(rf[-1]["receptive_field"]),
            "jump_final": int(rf[-1]["jump"]), "pooled_max": float(pooled["output"].max())}


def _pool_oracle(p, e):
    rf_ref = seq_ref.brute_receptive_field(e["layers"])
    checks = [holds("receptive_field_matches", e["rf_final"] == rf_ref,
                    f"RF {e['rf_final']} == {rf_ref}", "closed-form receptive field recursion")]
    if p["mode"] == "max":
        p_ref = seq_ref.loop_max_pool(e["fmap"], p["pool_size"])
        checks.append(all_close("max_pool_matches_loop", e["pooled"], p_ref, tol=1e-9,
                                method="independent max-pool loop"))
    else:
        s = p["pool_size"]
        fmap = np.asarray(e["fmap"], dtype=float)
        blocks = fmap[:e["pool_h"] * s, :e["pool_h"] * s].reshape(e["pool_h"], s, e["pool_h"], s).mean(axis=(1, 3))
        checks.append(all_close("avg_pool_matches_blocks", e["pooled"], blocks, tol=1e-9,
                                method="block-mean reshape check"))
    return checks


def _pool_teach(p, e):
    ph = e["pool_h"]
    hm = HeatmapView(
        title=f"{p['mode'].title()} pooling ({p['pool_size']}x{p['pool_size']}) -> {ph}x{ph} map",
        values=tuple(tuple(float(v) for v in row) for row in e["pooled"]), digits=2,
        row_labels=tuple(str(r) for r in range(ph)), col_labels=tuple(str(c) for c in range(ph)),
        beats=(Beat(f"Pooling downsamples the 8x8 ReLU feature map by taking each {p['pool_size']}x{p['pool_size']} block's {p['mode']} into a {ph}x{ph} grid.",
                    step=f"pooled shape = ({ph}, {ph}), max = {fmt(e['pooled_max'], 2)}"),),
        panel_title="Pooled features", evidence=("pooled", "pooled_max"))
    bars = BarsView(
        title="Cumulative receptive field across layers",
        values=tuple(float(v) for v in e["rf_vals"]),
        labels=tuple(f"L{i + 1}" for i in range(len(e["rf_vals"]))),
        beats=(Beat(f"Downsampling doubles the jump stride so deeper 3x3 convolutions with dilation {p['dilation']} expand receptive field to {e['rf_final']}x{e['rf_final']} pixels.",
                    step=f"final RF = {e['rf_final']} pixels"),),
        evidence=("rf_vals", "rf_final"))
    return Teaching(
        hook="After two tiny 3x3 layers and one 2x2 pooling step, how much of the original image does a single deep neuron actually see?",
        intuition="Pooling shrinks spatial size while multiplying the stride jump; every subsequent 3x3 kernel now spans a much wider region of input pixels.",
        steps=(Step("pool(size s): summarize each s x s window by max or mean", "Adds translation robustness."),
               Step("jump j_l = j_{l-1} * s_l", "Input pixel spacing between adjacent map cells."),
               Step("r_l = r_{l-1} + (k_eff - 1) * j_{l-1}", "Receptive field grows rapidly after pooling or dilation.")),
        visuals=(hm, bars),
        takeaway="Pooling compresses spatial dimensions while multiplying effective receptive field growth across deeper CNN layers.",
        misconception=("receptive field only depends on kernel size of the current layer",
                       "effective receptive field scales with accumulated strides from earlier pooling"),
        result_lines=(f"pooled grid = ({ph}, {ph}), mode = {p['mode']}",
                      f"final receptive field = {e['rf_final']}x{e['rf_final']} (jump {e['jump_final']})"),
        practice=(Practice("What happens to the receptive field step size (jump) after a stride-2 pooling layer?",
                           "doubles", "Each step in the pooled map moves 2 pixels further back in input space."),),
        application="Multi-scale pyramid backbones, dilated segmentation nets and spatial invariance.")


POOLING_RECEPTIVE = Capability(
    id="ml.computer_vision.pooling_and_receptive_fields", domain="ai_ml", category=CAT,
    title="Pooling and receptive fields",
    summary="Verify max/average spatial pooling and trace cumulative receptive-field expansion across layers.",
    objectives=("Compare max and average pooling", "Track jump stride accumulation", "Compute multi-layer receptive fields"),
    topics=("Pooling", "Receptive fields"),
    params=(p_choice("mode", "max", ("max", "average"), "Pooling mode"),
            p_choice("pool_size", 2, (2, 4), "Pool window size"),
            p_int("extra_convs", 2, 1, 3, "Deep 3x3 layers after pool"),
            p_int("dilation", 1, 1, 2, "Dilation of extra convs")),
    examples=({}, {"mode": "average", "pool_size": 2, "extra_convs": 2, "dilation": 2},
              {"mode": "max", "pool_size": 4, "extra_convs": 1, "dilation": 1}),
    invalid_examples=({"mode": "median"}, {"dilation": 5}),
    assumptions=("Channel-independent pooling without overlap (stride = pool_size)",),
    limitations=("Fixed 8x8 base feature map",),
    compute=_pool_compute, oracle=_pool_oracle, teach=_pool_teach,
    oracle_method="Nested-loop pooling verification and recursive receptive-field check",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.computer_vision.conv2d_kernels",), visual_family="bars")


# ============================================================================ tiny CNN forward pass


def _cnn_compute(p):
    img = vis.synthetic_image("glyph", size=8, channels=1, glyph=p["glyph"])
    res = vis.tiny_cnn_forward(img, seed=p["seed"])
    sobel_edge = res["relu1"][:, :, 0]
    probs = res["probabilities"].tolist()
    pred_cls = int(np.argmax(res["probabilities"]))
    return {"glyph": p["glyph"], "img": res["gray"], "edge_map": sobel_edge,
            "pool_shape": list(res["pool1"].shape), "gap": res["global_pool"].tolist(),
            "logits": res["logits"].tolist(), "probs": probs, "pred_cls": pred_cls,
            "max_prob": float(probs[pred_cls]), "n_params_fc": int(res["conv2_weights"].size + 6 + 3)}


def _cnn_oracle(p, e):
    sm_ref = seq_ref.exact_softmax(e["logits"])
    sobel_ref = np.maximum(np.asarray(seq_ref.loop_conv2d(e["img"], vis.STANDARD_KERNELS["sobel_x"], padding=1)), 0.0)
    return [all_close("softmax_matches_exact", e["probs"], sm_ref, tol=1e-9, method="exact exp(z)/sum exp(z)"),
            close("probs_sum_to_one", sum(e["probs"]), 1.0, tol=1e-9, method="simplex probability invariant"),
            all_close("sobel_relu_matches_loop", e["edge_map"], sobel_ref, tol=1e-9, method="ReLU(conv2d(sobel_x))")]


def _cnn_teach(p, e):
    inp = HeatmapView(
        title=f"Input glyph '{p['glyph']}' (8x8)",
        values=tuple(tuple(float(v) for v in row) for row in e["img"]), digits=1,
        row_labels=tuple(str(r) for r in range(8)), col_labels=tuple(str(c) for c in range(8)),
        beats=(Beat(f"Stage 1 converts glyph '{p['glyph']}' into local edges using Sobel-x, Sobel-y and Laplacian kernels.",
                    step="conv1 -> ReLU -> pool"),),
        evidence=("img",))
    fmap = HeatmapView(
        title="Extracted ReLU Sobel-x feature map (8x8)",
        values=tuple(tuple(float(v) for v in row) for row in e["edge_map"]), digits=2,
        row_labels=tuple(str(r) for r in range(8)), col_labels=tuple(str(c) for c in range(8)),
        beats=(Beat("ReLU keeps positive edge activations and drops negative responses before 2x2 pooling and 1x1 channel mixing.",
                    step=f"pooled shape = {tuple(e['pool_shape'])}"),),
        evidence=("edge_map",))
    bars = BarsView(
        title="Softmax class probabilities (untrained seeded head)",
        values=tuple(e["probs"]), labels=("class 0", "class 1", "class 2"), normalized=True,
        beats=(Beat(f"Global average pooling condenses spatial maps into 2 features; a linear head and softmax output probability {fmt(e['max_prob'], 3)} for class {e['pred_cls']}.",
                    step=f"top class = {e['pred_cls']} ({fmt(e['max_prob'], 3)})"),),
        panel_title="CNN classification", evidence=("probs", "logits", "max_prob"))
    return Teaching(
        hook="How does a convolutional neural network turn raw pixels into class probabilities in just a few stages?",
        intuition="Early convolutions extract local edges, pooling aggregates space, global average pooling summarizes the whole frame into a compact vector, and a linear softmax classifies it.",
        steps=(Step("stage 1: conv(sobel/laplacian) + ReLU + 2x2 pool", "Local feature extraction."),
               Step("stage 2: 1x1 conv + ReLU + global average pool", "Spatial invariance before classifier."),
               Step("head: logits = W * gap + b -> softmax probabilities", "Turns scores into simplex probabilities.")),
        visuals=(inp, fmap, bars),
        takeaway="CNNs compose spatial feature extraction, nonlinearities, pooling and a softmax head end-to-end.",
        misconception=("global average pooling requires big dense flatten layers",
                       "averaging each channel spatially reduces H x W x C straight down to C features"),
        result_lines=(f"class probabilities = ({', '.join(fmt(v, 3) for v in e['probs'])})",
                      f"predicted class {e['pred_cls']} (seeded random classifier weights)"),
        practice=(Practice("How many spatial dimensions remain immediately after global average pooling?", "0 spatial (only channels)",
                           "Height and width are averaged away into one vector per image."),),
        application="Medical imaging triage, defect inspection and mobile vision backbones.")


TINY_CNN = Capability(
    id="ml.computer_vision.tiny_cnn_classification", domain="ai_ml", category=CAT,
    title="Convolutional neural network architecture and classification",
    summary="Trace pixels through Sobel feature extraction, ReLU, pooling, global average pool and softmax.",
    objectives=("Trace every intermediate feature map of a CNN", "Understand 1x1 mixing and global average pooling",
                "Verify classification probabilities sum to 1"),
    topics=("Convolutional neural networks", "Feature extraction", "Image classification"),
    params=(p_choice("glyph", "7", ("0", "1", "7", "L", "T"), "Synthetic 8x8 glyph"),
            p_int("seed", 0, 0, 9999, "Classifier weight seed")),
    examples=({}, {"glyph": "0", "seed": 2}, {"glyph": "L", "seed": 5}),
    invalid_examples=({"glyph": "X"},),
    assumptions=("Seeded untrained classification head to inspect forward tensor flow",),
    limitations=("8x8 grayscale synthetic glyphs with 3 seeded output logits",),
    compute=_cnn_compute, oracle=_cnn_oracle, teach=_cnn_teach,
    oracle_method="Independent loop Sobel+ReLU check and exact softmax evaluation",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.computer_vision.pooling_and_receptive_fields",), visual_family="bars")


# ============================================================================ object detection: IoU & NMS


def _det_compute(p):
    # Four boxes around object 1 ([1,1,4,4]) and object 2 ([5,2,8,5])
    dx = p["shift"]
    boxes = [[1.0, 1.0, 4.0, 4.0],
             [1.0 + dx, 1.0 + 0.5 * dx, 4.0 + dx, 4.0 + 0.5 * dx],
             [2.5, 2.0, 5.5, 5.0],
             [5.5, 1.5, 8.5, 4.5]]
    scores = [0.92, 0.84, 0.71, 0.88]
    ov01 = vis.iou(boxes[0], boxes[1])
    nms = vis.non_max_suppression(boxes, scores, iou_threshold=p["iou_threshold"])
    ious_with_0 = [vis.iou(boxes[0], b)["iou"] for b in boxes]
    return {"boxes": boxes, "scores": scores, "keep": nms["keep"], "suppressed": nms["suppressed"],
            "ov01_iou": ov01["iou"], "ov01_inter": ov01["intersection"], "ov01_union": ov01["union"],
            "ious_0": ious_with_0, "n_keep": len(nms["keep"]), "n_supp": len(nms["suppressed"]),
            "threshold": p["iou_threshold"]}


def _det_oracle(p, e):
    m_iou = seq_ref.mask_iou(e["boxes"][0], e["boxes"][1], cells_per_unit=20)
    bs, tau = e["boxes"], p["iou_threshold"]
    kept_pairs_ok = all(seq_ref.box_iou(bs[i], bs[j]) <= tau + 1e-12
                        for idx_a, i in enumerate(e["keep"]) for j in e["keep"][idx_a + 1:])
    supp_ok = all(seq_ref.box_iou(bs[s["by"]], bs[s["box"]]) > tau for s in e["suppressed"])
    return [close("iou_matches_grid_mask", e["ov01_iou"], m_iou, tol=2e-2, method="fine 20x20 grid raster IoU"),
            holds("kept_boxes_disjoint_above_tau", kept_pairs_ok,
                  f"all kept pairs have IoU <= {tau:.2f}", "NMS survival condition (independent box_iou)"),
            holds("suppressed_boxes_exceed_tau", supp_ok,
                  f"{e['n_supp']} suppressed box(es) exceed threshold", "NMS suppression invariant (independent box_iou)")]


def _box_curve(cid: str, b: list[float], role: str, label: str) -> Curve:
    x1, y1, x2, y2 = b
    return Curve(cid, points=((x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)), role=role, label=label)


def _det_teach(p, e):
    keep_set = set(e["keep"])
    curves = tuple(
        _box_curve(f"b{i}", e["boxes"][i], role="highlight" if i in keep_set else "danger",
                   label=f"B{i} ({fmt(e['scores'][i], 2)})")
        for i in range(len(e["boxes"]))
    )
    view = PlotView(
        title=f"Detection boxes, IoU = {fmt(e['ov01_iou'], 3)} and NMS (tau = {fmt(p['threshold'], 2)})",
        x_range=(0.0, 9.5), y_range=(0.0, 6.0), equal_aspect=True, x_label="x", y_label="y",
        curves=curves,
        beats=(Beat(f"Detector proposes 4 boxes; boxes 0 and 1 overlap with intersection {fmt(e['ov01_inter'], 2)}, union {fmt(e['ov01_union'], 2)}, IoU = {fmt(e['ov01_iou'], 3)}.",
                    show=tuple(c.id for c in curves), step=f"IoU(B0, B1) = {fmt(e['ov01_iou'], 3)}"),
               Beat(f"Greedy NMS picks highest-scoring box 0 (0.92), removes overlaps above {fmt(p['threshold'], 2)}, and keeps {e['n_keep']} final detections.",
                    show=tuple(f"b{i}" for i in e["keep"]), step=f"kept indices: {e['keep']}")),
        panel_title="IoU & NMS", evidence=("ov01_iou", "keep", "ious_0", "scores"))
    rows = tuple((f"B{i}", fmt(e["scores"][i], 2), fmt(e["ious_0"][i], 3),
                  "KEEP" if i in keep_set else "DROP") for i in range(4))
    table = TableView(title="Candidate detections vs top box B0",
                      headers=("box", "score", "IoU(B0)", "NMS"), rows=rows,
                      beats=(Beat("Only non-overlapping boxes or distinct objects survive greedy suppression."),),
                      evidence=("ious_0",))
    return Teaching(
        hook="An object detector fires four overlapping boxes around the same car. How does it merge duplicates cleanly?",
        intuition="Measure box overlap using Intersection over Union (IoU), then greedily keep the top-scoring box and discard neighbors whose IoU exceeds the threshold.",
        steps=(Step("IoU = Area(A intersect B) / Area(A union B)", "Scale-free overlap in [0, 1]."),
               Step("sort candidate boxes by confidence score descending", "Most confident box wins locally."),
               Step("keep top box, suppress every box with IoU above tau, repeat", "Greedy non-maximum suppression.")),
        visuals=(view, table),
        takeaway="IoU quantifies bounding-box overlap cleanly, and NMS deduplicates crowded predictions by confidence priority.",
        misconception=("NMS averages overlapping bounding boxes together",
                       "greedy NMS keeps the top-scoring box and deletes overlapping neighbors"),
        result_lines=(f"IoU(B0, B1) = {fmt(e['ov01_iou'], 3)} (inter {fmt(e['ov01_inter'], 2)} / union {fmt(e['ov01_union'], 2)})",
                      f"NMS kept {e['n_keep']} boxes, suppressed {e['n_supp']}"),
        practice=(Practice("What happens if two boxes have IoU strictly below tau?",
                           "both are kept", "Suppression only triggers when IoU exceeds threshold."),),
        application="YOLO / Faster-RCNN post-processing, pedestrian tracking and text-box merging.")


DETECTION_IOU_NMS = Capability(
    id="ml.computer_vision.detection_iou_nms", domain="ai_ml", category=CAT,
    title="Object detection: IoU and non-maximum suppression",
    summary="Compute exact box Intersection over Union and trace greedy NMS suppression rounds.",
    objectives=("Compute Intersection over Union of boxes", "Trace greedy non-maximum suppression",
                "Inspect threshold trade-offs between duplicates and nearby objects"),
    topics=("Object detection fundamentals", "Intersection over union", "Non-maximum suppression"),
    params=(p_float("shift", 0.6, 0.2, 2.2, "Horizontal offset of box B1 relative to B0"),
            p_float("threshold", 0.4, 0.2, 0.75, "NMS IoU suppression threshold"),
            p_float("iou_threshold", 0.4, 0.2, 0.75, "Same threshold alias")),
    examples=({}, {"shift": 0.3, "threshold": 0.5, "iou_threshold": 0.5},
              {"shift": 1.8, "threshold": 0.4, "iou_threshold": 0.4}),
    invalid_examples=({"shift": 5.0}, {"iou_threshold": 1.5}),
    assumptions=("Axis-aligned [x1, y1, x2, y2] boxes",),
    limitations=("4 fixed-geometry candidate boxes with tunable overlap shift",),
    compute=lambda p: _det_compute({**p, "iou_threshold": p["threshold"]}),
    oracle=lambda p, e: _det_oracle({**p, "iou_threshold": p["threshold"]}, e),
    teach=_det_teach,
    oracle_method="Fine grid raster IoU and pairwise NMS survival invariants",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.computer_vision.tiny_cnn_classification",), visual_family="plot")


# ============================================================================ semantic segmentation


def _seg_compute(p):
    # 6x6 3-class segmentation toy: background(0), boundary(1), foreground(2)
    gt = np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0],
        [0, 1, 2, 2, 1, 0],
        [0, 1, 2, 2, 1, 0],
        [0, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0],
    ], dtype=int)
    logits = np.zeros((6, 6, 3))
    for r in range(6):
        for c in range(6):
            logits[r, c, gt[r, c]] = 1.6
    logits += np.random.default_rng(p["seed"]).normal(0.0, p["noise"], logits.shape)
    seg = vis.segmentation_toy(logits, gt)
    ious = [float(v) if v is not None else 0.0 for v in seg["iou_per_class"]]
    return {"gt": gt.tolist(), "pred": seg["prediction"].tolist(),
            "pix_acc": seg["pixel_accuracy"], "ious": ious, "mean_iou": float(seg["mean_iou"])}


def _seg_oracle(p, e):
    pred = np.asarray(e["pred"], dtype=int)
    gt = np.asarray(e["gt"], dtype=int)
    acc_ref = float(np.mean(pred == gt))
    iou_refs = [float(seq_ref.brute_segmentation_iou(pred, gt, c)) for c in range(3)]
    return [close("pixel_accuracy_exact", e["pix_acc"], acc_ref, tol=1e-9, method="matching pixel fraction"),
            all_close("per_class_iou_brute", e["ious"], iou_refs, tol=1e-9, method="explicit pixel set IoU per class"),
            close("mean_iou_matches", e["mean_iou"], sum(iou_refs) / 3.0, tol=1e-9, method="mean across classes")]


def _seg_teach(p, e):
    gt_h = HeatmapView(
        title="Ground-truth class mask (0=bg, 1=border, 2=object)",
        values=tuple(tuple(float(v) for v in row) for row in e["gt"]), digits=0,
        row_labels=tuple(str(r) for r in range(6)), col_labels=tuple(str(c) for c in range(6)),
        beats=(Beat("Dense segmentation assigns a class ID to every single pixel, not just one label per image."),),
        evidence=("gt",))
    pr_h = HeatmapView(
        title=f"Predicted class mask (pixel acc = {fmt(100 * e['pix_acc'], 1)}%)",
        values=tuple(tuple(float(v) for v in row) for row in e["pred"]), digits=0,
        row_labels=tuple(str(r) for r in range(6)), col_labels=tuple(str(c) for c in range(6)),
        beats=(Beat(f"Argmax across class channels hits {fmt(100 * e['pix_acc'], 1)}% pixel accuracy and {fmt(e['mean_iou'], 3)} mean IoU.",
                    step=f"mIoU = {fmt(e['mean_iou'], 3)}"),),
        panel_title="Segmentation mask", evidence=("pred", "pix_acc", "mean_iou"))
    bars = BarsView(
        title="Per-class segmentation IoU",
        values=tuple(e["ious"]), labels=("bg (0)", "border (1)", "object (2)"), normalized=False,
        beats=(Beat(f"Mean IoU averages class IoUs ({', '.join(fmt(v, 2) for v in e['ious'])}), treating small objects fairly alongside large background.",
                    step=f"mean IoU = {fmt(e['mean_iou'], 3)}"),),
        evidence=("ious", "mean_iou"))
    return Teaching(
        hook="Why can a road-segmentation model reach 95% pixel accuracy yet completely miss every pedestrian?",
        intuition="Background pixels dominate pixel accuracy; class-averaged Intersection over Union (mIoU) gives rare foreground classes equal voting weight.",
        steps=(Step("predict C class scores at every pixel (H, W, C)", "Dense per-pixel argmax mask."),
               Step("IoU_c = |pred = c and gt = c| / |pred = c or gt = c|", "Penalizes both false positives and misses."),
               Step("mean IoU = average of IoU_c across present classes", "Class-balanced accuracy metric.")),
        visuals=(gt_h, pr_h, bars),
        takeaway="Semantic segmentation classifies every pixel and evaluates region quality via class-balanced mean IoU.",
        misconception=("high pixel accuracy guarantees small object classes are well segmented",
                       "background pixels can dominate overall accuracy even when small-class IoU is near zero"),
        result_lines=(f"pixel accuracy = {fmt(100 * e['pix_acc'], 1)}%",
                      f"mean IoU = {fmt(e['mean_iou'], 3)} ({', '.join(fmt(v, 2) for v in e['ious'])})"),
        practice=(Practice("Which metric balances small foreground classes equally with background?", "mean IoU",
                           "IoU is computed per class first and then averaged."),),
        application="Autonomous lane/drivable masks, satellite land cover and tumor organ segmentation.")


SEGMENTATION = Capability(
    id="ml.computer_vision.semantic_segmentation", domain="ai_ml", category=CAT,
    title="Semantic segmentation and mean IoU",
    summary="Predict per-pixel class masks from dense score tensors and evaluate per-class and mean IoU.",
    objectives=("Interpret HxWxC pixel logits", "Compute per-class IoU from predicted masks",
                "Contrast pixel accuracy with class-balanced mean IoU"),
    topics=("Semantic segmentation",),
    params=(p_float("noise", 0.7, 0.2, 1.5, "Logit perturbation noise"),
            p_int("seed", 3, 0, 9999, "Random seed")),
    examples=({}, {"noise": 0.3, "seed": 1}, {"noise": 1.3, "seed": 8}),
    invalid_examples=({"noise": 3.0},),
    assumptions=("6x6 3-class concentric mask",),
    limitations=("Fixed 6x6 mask for readable cell-by-cell inspection",),
    compute=_seg_compute, oracle=_seg_oracle, teach=_seg_teach,
    oracle_method="Brute-force per-pixel set intersection and union counting per class",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.computer_vision.detection_iou_nms",), visual_family="heatmap")


# ============================================================================ Vision Transformer patch embedding


def _vit_compute(p):
    size = 8 if p["grid"] == "2x2" else 12
    patch = 4
    img = vis.synthetic_image(p["pattern"], size=size, channels=1, glyph="7")
    res = vis.vit_patch_embedding(img, patch=patch, d_model=p["d_model"], seed=p["seed"], cls_token=True)
    proj_manual = res["flattened"] @ res["projection"]
    max_proj_err = float(np.max(np.abs(res["projected"] - proj_manual)))
    return {"img": img[:, :, 0], "size": size, "patch": patch, "n_patches": res["num_patches"],
            "n_tokens": int(res["tokens"].shape[0]), "patch_dim": int(res["flattened"].shape[1]),
            "d_model": p["d_model"], "tokens": res["tokens"].tolist(), "pos0": res["positional"][0].tolist(),
            "max_proj_err": max_proj_err}


def _vit_oracle(p, e):
    expected_patches = (e["size"] // e["patch"]) ** 2
    d = p["d_model"]
    pos0_ref = [0.0 if j % 2 == 0 else 1.0 for j in range(d)]
    return [holds("patch_count_matches", e["n_patches"] == expected_patches,
                  f"{e['n_patches']} patches = ({e['size']}/{e['patch']})^2", "grid patch partition"),
            holds("cls_prepended", e["n_tokens"] == expected_patches + 1,
                  f"{e['n_tokens']} tokens (incl. CLS)", "[CLS] + patch sequence length"),
            close("linear_projection_exact", e["max_proj_err"], 0.0, tol=1e-9, method="flattened @ W"),
            all_close("pos_encoding_at_cls", e["pos0"], pos0_ref, tol=1e-9, method="sin(0)=0, cos(0)=1")]


def _vit_teach(p, e):
    sz, n_tok, dm = e["size"], e["n_tokens"], e["d_model"]
    img_h = HeatmapView(
        title=f"{sz}x{sz} image split into {e['n_patches']} patches of {e['patch']}x{e['patch']}",
        values=tuple(tuple(float(v) for v in row) for row in e["img"]), digits=1,
        row_labels=tuple(str(r) for r in range(sz)), col_labels=tuple(str(c) for c in range(sz)),
        beats=(Beat(f"Chop the {sz}x{sz} image into {e['n_patches']} non-overlapping {e['patch']}x{e['patch']} tiles of {e['patch_dim']} pixels each.",
                    step=f"{e['n_patches']} patches -> length {e['patch_dim']}"),),
        evidence=("img", "n_patches"))
    tok_h = HeatmapView(
        title=f"ViT input tokens ({n_tok}x{dm}): [CLS] + patches + PE",
        values=tuple(tuple(float(v) for v in row) for row in e["tokens"]), digits=2,
        row_labels=("CLS",) + tuple(f"P{i}" for i in range(e["n_patches"])),
        col_labels=tuple(f"d{j}" for j in range(dm)),
        beats=(Beat(f"Project each flattened patch into d_model = {dm}, prepend a learnable [CLS] token, and add positional encodings to get {n_tok} transformer tokens.",
                    step=f"token tensor = ({n_tok}, {dm})"),),
        panel_title="Patch token sequence", evidence=("tokens", "n_tokens"))
    return Teaching(
        hook="Transformers were built for lists of words—how can the exact same architecture process a 2D image without convolutions?",
        intuition="Slice the image into non-overlapping P x P square tiles, flatten and project each tile linearly into a word-like vector, add position coordinates, and prepend [CLS].",
        steps=(Step("patchify H x W image into N = (H/P)*(W/P) squares", "No sliding overlap."),
               Step("flatten each P x P x C patch -> project E = X_p W", "Equivalent to stride-P conv of size P."),
               Step("prepend [CLS] token and add positional encoding", "Produces standard sequence for self-attention.")),
        visuals=(img_h, tok_h),
        takeaway="Vision Transformers convert images into token sequences by projecting non-overlapping spatial patches plus a [CLS] summary token.",
        misconception=("self-attention knows spatial patch locations automatically from flattened pixels",
                       "attention is permutation-equivariant, so positional encodings are required"),
        result_lines=(f"{e['n_patches']} patches of size {e['patch']}x{e['patch']} give {e['n_tokens']} tokens x d={dm}",),
        practice=(Practice(f"How many transformer tokens leave this pipeline when {e['n_patches']} patches get a [CLS] token?",
                           str(e["n_tokens"]), "Add 1 for the [CLS] token."),),
        application="ViT classification backbones, CLIP vision encoders and multimodal document understanding.")


VIT_PATCHES = Capability(
    id="ml.computer_vision.vision_transformer_patches", domain="ai_ml", category=CAT,
    title="Vision transformer patch embeddings",
    summary="Turn a 2D image into [CLS] plus linearly projected P x P patches with positional encodings.",
    objectives=("Compute patch counts and flattened dimensions", "Verify linear patch projection",
                "Understand why [CLS] and positional encodings are added"),
    topics=("Vision transformer fundamentals",),
    params=(p_choice("grid", "2x2", ("2x2", "3x3"), "Patch grid (4x4 patches)"),
            p_choice("pattern", "glyph", ("edges", "checker", "glyph"), "Synthetic pattern"),
            p_int("d_model", 6, 4, 8, "Embedding dimension d_model"),
            p_int("seed", 0, 0, 9999, "Projection seed")),
    examples=({}, {"grid": "3x3", "pattern": "checker", "d_model": 8, "seed": 3},
              {"grid": "2x2", "pattern": "edges", "d_model": 4, "seed": 7}),
    invalid_examples=({"grid": "4x4"}, {"d_model": 2}),
    assumptions=("Non-overlapping 4x4 patches with even d_model",),
    limitations=("Even d_model enforced when required; works cleanly across d_model in 4..8",),
    compute=_vit_compute, oracle=_vit_oracle, teach=_vit_teach,
    oracle_method="Exact patch count, linear projection matrix product and sinusoidal zero-position formula",
    result_kind="exact", difficulty="intermediate",
    prerequisites=("ml.computer_vision.tiny_cnn_classification",),
    cross_check=lambda p: _even_dim(p["d_model"]), visual_family="heatmap")


def _even_dim(d: int):
    if d % 2 != 0:
        raise ValueError("d_model must be even for paired sin/cos positional encoding")


CAPABILITIES = (
    IMAGE_TENSORS, CONV2D, POOLING_RECEPTIVE, TINY_CNN, DETECTION_IOU_NMS, SEGMENTATION, VIT_PATCHES,
)
