"""Computer-vision engines on tiny synthetic images (at most 16x16 pixels, 1-3 channels).

Images are float arrays shaped (H, W, C). Convolutions record every window position and the
partial products so lessons can animate the kernel sweeping across the image. Detection and
segmentation utilities (IoU, NMS, pixel metrics) and ViT patch embedding are included. These
are educational models with fixed / seeded weights, not trained vision systems.
"""

from __future__ import annotations

import math

import numpy as np

from studio.mathcore._util import EngineError, check_size, rng
from studio.mathcore.ml.attention import MAX_MODEL_DIM, sinusoidal_positional_encoding, softmax

MAX_IMAGE = 16
MAX_CHANNELS = 3
MAX_KERNEL = 7
MAX_PADDING = 3
MAX_BOXES = 32

STANDARD_KERNELS: dict[str, np.ndarray] = {
    "identity": np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=float),
    "sobel_x": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float),
    "sobel_y": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float),
    "laplacian": np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=float),
    "box_blur": np.full((3, 3), 1 / 9),
    "gaussian_blur": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float) / 16,
    "sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float),
}

# 5x7 bitmaps (rows top to bottom) for glyph-like synthetic digits.
GLYPHS: dict[str, list[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
}


def as_image(x, name: str = "image") -> np.ndarray:
    """Validate and return an (H, W, C) float image (a 2D input gains C = 1)."""
    m = np.asarray(x, dtype=float)
    if m.ndim == 2:
        m = m[:, :, None]
    if m.ndim != 3 or min(m.shape) < 1:
        raise EngineError(f"{name} must be an (H, W) or (H, W, C) array")
    if m.shape[0] > MAX_IMAGE or m.shape[1] > MAX_IMAGE or m.shape[2] > MAX_CHANNELS:
        raise EngineError(f"{name} exceeds {MAX_IMAGE}x{MAX_IMAGE}x{MAX_CHANNELS}")
    if not np.all(np.isfinite(m)):
        raise EngineError(f"{name} contains non-finite values")
    return m


def synthetic_image(kind: str, size: int = 8, *, channels: int = 1, glyph: str = "7",
                    noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Seeded synthetic patterns: ``edges`` (vertical step), ``checker`` (2x2 blocks), ``glyph``
    (fixed 5x7 bitmap scaled into the frame). Channel c is the pattern scaled by (1 - 0.25 c)."""
    check_size(size, MAX_IMAGE, "size")
    check_size(channels, MAX_CHANNELS, "channels")
    if not (0 <= noise <= 1):
        raise EngineError("noise must be in [0, 1]")
    if kind == "edges":
        base = np.zeros((size, size))
        base[:, size // 2:] = 1.0
    elif kind == "checker":
        r, c = np.indices((size, size))
        base = ((r // 2 + c // 2) % 2).astype(float)
    elif kind == "glyph":
        if glyph not in GLYPHS:
            raise EngineError(f"glyph must be one of {sorted(GLYPHS)}")
        if size < 7:
            raise EngineError("glyph images need size >= 7")
        bm = np.array([[int(ch) for ch in row] for row in GLYPHS[glyph]], dtype=float)
        rows = (np.arange(size) * 7 // size)
        cols = (np.arange(size) * 5 // size)
        base = bm[np.ix_(rows, cols)]
    else:
        raise EngineError("kind must be edges, checker or glyph")
    img = np.stack([base * (1 - 0.25 * ch) for ch in range(channels)], axis=2)
    if noise:
        img = img + rng(seed).normal(0, noise, img.shape)
    return img


# ---------------------------------------------------------------------------- convolution

def conv_output_size(n: int, kernel: int, *, padding: int = 0, stride: int = 1, dilation: int = 1) -> int:
    """floor((n + 2p - d (k - 1) - 1) / s) + 1."""
    for v, nm in ((n, "n"), (kernel, "kernel"), (stride, "stride"), (dilation, "dilation")):
        check_size(v, 4096, nm)
    if type(padding) is not int or padding < 0:
        raise EngineError("padding must be a non-negative integer")
    span = dilation * (kernel - 1) + 1
    if n + 2 * padding < span:
        raise EngineError("kernel does not fit inside the padded input")
    return (n + 2 * padding - span) // stride + 1


def conv2d(image, kernel, *, bias: float = 0.0, padding: int = 0, stride: int = 1,
           flip: bool = False, record: bool = True) -> dict:
    """2D cross-correlation (``flip=True`` gives true convolution) summed over channels.

    out[r, c] = bias + sum_{i,j,ch} pad(x)[r s + i, c s + j, ch] * k[i, j, ch].
    Each window records its top-left (padded coordinates), the elementwise products and the sum.
    """
    x = as_image(image)
    k = np.asarray(kernel, dtype=float)
    if k.ndim == 2:
        k = np.repeat(k[:, :, None], x.shape[2], axis=2)  # same 2D kernel applied to every channel
    if k.ndim != 3 or k.shape[2] != x.shape[2] or not 1 <= k.shape[0] <= MAX_KERNEL or not 1 <= k.shape[1] <= MAX_KERNEL:
        raise EngineError("kernel must be (kh, kw) or (kh, kw, C) with kh, kw <= 7 and matching channels")
    if not np.all(np.isfinite(k)):
        raise EngineError("kernel contains non-finite values")
    if type(padding) is not int or not 0 <= padding <= MAX_PADDING:
        raise EngineError(f"padding must be an integer in [0, {MAX_PADDING}]")
    if flip:
        k = k[::-1, ::-1, :]
    kh, kw = k.shape[:2]
    oh = conv_output_size(x.shape[0], kh, padding=padding, stride=stride)
    ow = conv_output_size(x.shape[1], kw, padding=padding, stride=stride)
    xp = np.pad(x, ((padding, padding), (padding, padding), (0, 0)))
    out = np.zeros((oh, ow))
    windows = []
    for r in range(oh):
        for c in range(ow):
            patch = xp[r * stride:r * stride + kh, c * stride:c * stride + kw, :]
            prod = patch * k
            out[r, c] = prod.sum() + bias
            if record:
                windows.append({"out": (r, c), "top_left": (r * stride, c * stride), "products": prod.sum(axis=2),
                                "sum": float(out[r, c])})
    return {"padded": xp, "kernel_used": k, "output": out, "output_shape": (oh, ow), "windows": windows}


def relu(x) -> np.ndarray:
    return np.maximum(np.asarray(x, dtype=float), 0.0)


def pool2d(x, size: int = 2, *, stride: int | None = None, mode: str = "max") -> dict:
    """Max or average pooling per channel; max pooling records the argmax input position."""
    m = np.asarray(x, dtype=float)
    squeeze = m.ndim == 2
    m = as_image(m, "pool input")
    stride = size if stride is None else stride
    if mode not in ("max", "average"):
        raise EngineError("mode must be max or average")
    oh = conv_output_size(m.shape[0], size, stride=stride)
    ow = conv_output_size(m.shape[1], size, stride=stride)
    out = np.zeros((oh, ow, m.shape[2]))
    argmax = []
    for ch in range(m.shape[2]):
        for r in range(oh):
            for c in range(ow):
                win = m[r * stride:r * stride + size, c * stride:c * stride + size, ch]
                if mode == "max":
                    i = int(np.argmax(win))
                    out[r, c, ch] = win.flat[i]
                    argmax.append({"channel": ch, "out": (r, c),
                                   "input": (r * stride + i // win.shape[1], c * stride + i % win.shape[1])})
                else:
                    out[r, c, ch] = win.mean()
    return {"output": out[:, :, 0] if squeeze else out, "argmax": argmax}


def receptive_field(layers) -> list[dict]:
    """Receptive field of a stack: r_l = r_{l-1} + (k_eff - 1) j_{l-1}, j_l = j_{l-1} s_l,
    with k_eff = d (k - 1) + 1. ``layers`` is a list of {kernel, stride, dilation?}."""
    if not isinstance(layers, (list, tuple)) or not 1 <= len(layers) <= 32:
        raise EngineError("layers must be a list of 1 to 32 layer specs")
    r, j, out = 1, 1, []
    for i, L in enumerate(layers):
        k = check_size(L.get("kernel"), 64, "kernel")
        s = check_size(L.get("stride", 1), 64, "stride")
        d = check_size(L.get("dilation", 1), 64, "dilation")
        k_eff = d * (k - 1) + 1
        r = r + (k_eff - 1) * j
        j = j * s
        out.append({"layer": i, "kernel": k, "stride": s, "dilation": d, "receptive_field": r, "jump": j})
    return out


def tiny_cnn_forward(image, *, seed: int = 0) -> dict:
    """A fixed tiny CNN, recording every feature map:

    gray = channel mean -> conv{sobel_x, sobel_y, laplacian} (pad 1) -> ReLU -> 2x2 max pool ->
    1x1 conv (seeded 3->2) -> ReLU -> global average pool -> linear (seeded 2->3) -> softmax.
    """
    x = as_image(image)
    gray = x.mean(axis=2)
    names = ["sobel_x", "sobel_y", "laplacian"]
    c1 = np.stack([conv2d(gray, STANDARD_KERNELS[n], padding=1, record=False)["output"] for n in names], axis=2)
    a1 = relu(c1)
    if min(a1.shape[:2]) < 2:
        raise EngineError("image too small for 2x2 pooling")
    p1 = pool2d(a1, 2)["output"]
    g = rng(seed)
    w_mix = g.normal(0, 0.5, (3, 2))
    c2 = p1 @ w_mix
    a2 = relu(c2)
    gap = a2.mean(axis=(0, 1))
    w_fc = g.normal(0, 1.0, (2, 3))
    b_fc = g.normal(0, 0.1, 3)
    logits = gap @ w_fc + b_fc
    return {"gray": gray, "conv1": c1, "conv1_kernels": names, "relu1": a1, "pool1": p1, "conv2_weights": w_mix,
            "conv2": c2, "relu2": a2, "global_pool": gap, "logits": logits, "probabilities": softmax(logits)}


# ---------------------------------------------------------------------------- detection

def _box(b, name="box") -> np.ndarray:
    v = np.asarray(b, dtype=float).reshape(-1)
    if v.size != 4 or not np.all(np.isfinite(v)) or v[2] <= v[0] or v[3] <= v[1]:
        raise EngineError(f"{name} must be [x1, y1, x2, y2] with x2 > x1 and y2 > y1")
    return v


def iou(box_a, box_b) -> dict:
    """Intersection over union of axis-aligned boxes [x1, y1, x2, y2]."""
    a, b = _box(box_a, "box_a"), _box(box_b, "box_b")
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return {"intersection": inter, "union": union, "iou": inter / union}


def non_max_suppression(boxes, scores, iou_threshold: float = 0.5) -> dict:
    """Greedy NMS: take the highest score (ties -> lower index), suppress every remaining box with
    IoU > threshold against it, repeat. Records which kept box suppressed each removed box."""
    bs = [_box(b) for b in boxes]
    sc = np.asarray(scores, dtype=float).reshape(-1)
    if not 1 <= len(bs) <= MAX_BOXES or sc.size != len(bs) or not np.all(np.isfinite(sc)):
        raise EngineError(f"need 1 to {MAX_BOXES} boxes with one finite score each")
    if not 0 <= iou_threshold <= 1:
        raise EngineError("iou_threshold must be in [0, 1]")
    remaining = sorted(range(len(bs)), key=lambda i: (-sc[i], i))
    keep, suppressed, rounds = [], [], []
    while remaining:
        best = remaining.pop(0)
        keep.append(best)
        survivors, removed = [], []
        for i in remaining:
            ov = iou(bs[best], bs[i])["iou"]
            if ov > iou_threshold:
                suppressed.append({"box": i, "by": best, "iou": ov})
                removed.append(i)
            else:
                survivors.append(i)
        rounds.append({"selected": best, "suppressed": removed})
        remaining = survivors
    return {"keep": keep, "suppressed": suppressed, "rounds": rounds}


def segmentation_toy(scores, ground_truth, *, threshold: float = 0.5) -> dict:
    """Per-pixel prediction (threshold for an HxW score map, argmax for HxWxK) vs ground truth.

    pixel accuracy = correct / total; IoU_k = |pred=k and gt=k| / |pred=k or gt=k| (None when the
    class is absent from both); mean IoU averages the defined classes.
    """
    s = np.asarray(scores, dtype=float)
    gt = np.asarray(ground_truth)
    if s.ndim == 2:
        pred = (s >= threshold).astype(int)
        k = 2
    elif s.ndim == 3:
        pred = np.argmax(s, axis=2)
        k = s.shape[2]
    else:
        raise EngineError("scores must be HxW or HxWxK")
    if s.shape[0] > MAX_IMAGE or s.shape[1] > MAX_IMAGE or k > 8 or not np.all(np.isfinite(s)):
        raise EngineError("score map exceeds 16x16 with 8 classes or is non-finite")
    if gt.shape != pred.shape or not np.all((gt >= 0) & (gt < k) & (gt == np.round(gt))):
        raise EngineError("ground truth must be integer class ids with the prediction's shape")
    gt = gt.astype(int)
    ious = []
    for c in range(k):
        inter = int(np.sum((pred == c) & (gt == c)))
        union = int(np.sum((pred == c) | (gt == c)))
        ious.append(None if union == 0 else inter / union)
    defined = [v for v in ious if v is not None]
    return {"prediction": pred, "pixel_accuracy": float(np.mean(pred == gt)), "iou_per_class": ious,
            "mean_iou": float(np.mean(defined)) if defined else None}


# ---------------------------------------------------------------------------- ViT

def vit_patch_embedding(image, patch: int, d_model: int, *, seed: int = 0, cls_token: bool = True) -> dict:
    """Patchify (raster order) -> flatten (p*p*C) -> linear projection -> + sinusoidal positions.

    A seeded CLS vector is prepended when ``cls_token``; the output is the transformer input.
    """
    x = as_image(image)
    check_size(patch, MAX_IMAGE, "patch")
    check_size(d_model, MAX_MODEL_DIM, "d_model")
    H, W, C = x.shape
    if H % patch or W % patch:
        raise EngineError("image height and width must be divisible by the patch size")
    patches, positions = [], []
    for r in range(0, H, patch):
        for c in range(0, W, patch):
            patches.append(x[r:r + patch, c:c + patch, :])
            positions.append((r, c))
    flat = np.array([p.reshape(-1) for p in patches])
    g = rng(seed)
    w = g.normal(0, 1 / math.sqrt(flat.shape[1]), (flat.shape[1], d_model))
    b = np.zeros(d_model)
    proj = flat @ w + b
    tokens = proj
    if cls_token:
        tokens = np.vstack([g.normal(0, 0.02, d_model), proj])
    pos = sinusoidal_positional_encoding(tokens.shape[0], d_model)
    return {"patches": np.array(patches), "patch_positions": positions, "flattened": flat, "projection": w,
            "projected": proj, "positional": pos, "tokens": tokens + pos, "num_patches": len(patches)}
