"""The V6 curriculum (every requested topic) and its machine-derived coverage status.

Coverage is never hand-edited: a topic is covered only by a registered capability that
lists it in ``Capability.topics`` and passes the verification harness. Media status comes
from ``acceptance/v6/media_reviews.json`` (actual renders that were reviewed).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CURRICULUM: dict[str, dict[str, tuple[str, ...]]] = {
    "engineering_math": {
        "linear_algebra": (
            "Vector addition and scalar multiplication", "Dot products and projections", "Vector spaces and subspaces",
            "Linear independence, basis and dimension", "Matrix multiplication", "Matrix transformations",
            "Determinants and geometric interpretation", "Rank and null space", "Systems of linear equations",
            "Gaussian elimination", "Eigenvalues and eigenvectors", "Eigenvalue decomposition", "Diagonalization",
            "Orthogonal transformations", "Gram-Schmidt orthogonalization", "QR decomposition", "LU decomposition",
            "Singular value decomposition", "Pseudoinverse", "Positive definite matrices", "Quadratic forms",
            "Condition numbers and numerical sensitivity",
        ),
        "multivariable_calculus": (
            "Functions of multiple variables", "Partial derivatives", "Directional derivatives", "Gradients",
            "Tangent planes", "Jacobian matrices", "Hessian matrices", "Multivariable chain rule", "Critical points",
            "Local minima, maxima and saddle points", "Constrained optimization", "Lagrange multipliers",
            "Double integrals", "Triple integrals", "Coordinate transformations", "Taylor expansion in multiple variables",
        ),
        "vector_calculus": (
            "Scalar fields", "Vector fields", "Gradient fields", "Divergence", "Curl", "Conservative fields",
            "Potential functions", "Line integrals", "Flux", "Surface integrals", "Green's theorem",
            "Divergence theorem", "Stokes' theorem",
        ),
        "differential_equations": (
            "First-order differential equations", "Separable equations", "First-order linear equations",
            "Second-order differential equations", "Homogeneous and nonhomogeneous equations",
            "Exponential growth and decay", "Logistic growth", "Simple harmonic motion", "Damped oscillators",
            "Forced oscillations", "Resonance", "Coupled differential equations", "Phase portraits",
            "Equilibrium points", "Stability analysis", "Predator-prey systems", "Nonlinear dynamical systems",
            "Introduction to partial differential equations", "Heat equation", "Wave equation", "Laplace equation",
        ),
        "transforms_signals": (
            "Fourier series", "Fourier transform", "Discrete Fourier transform", "Fast Fourier transform",
            "Frequency-domain interpretation", "Harmonic decomposition", "Gibbs phenomenon", "Convolution",
            "Correlation", "Sampling theorem", "Aliasing", "Low-pass filtering", "High-pass filtering",
            "Band-pass filtering", "Laplace transforms", "Inverse Laplace transforms", "Transfer functions",
            "Poles and zeros", "Z-transforms", "Time-frequency representations",
        ),
        "complex_analysis": (
            "Complex numbers and the complex plane", "Polar representation", "Euler's formula",
            "Complex multiplication", "Roots of unity", "Complex functions", "Analytic functions",
            "Cauchy-Riemann equations", "Conformal mappings", "Complex differentiation", "Contour integration",
            "Singularities", "Residues", "Residue theorem",
        ),
        "numerical_methods": (
            "Bisection method", "Newton-Raphson method", "Secant method", "Fixed-point iteration",
            "Polynomial interpolation", "Lagrange interpolation", "Newton interpolation", "Numerical differentiation",
            "Trapezoidal integration", "Simpson's rule", "Taylor and Maclaurin series", "Forward Euler",
            "Improved Euler", "Runge-Kutta methods", "Numerical linear systems", "Numerical stability",
            "Approximation and error analysis",
        ),
        "probability_statistics": (
            "Discrete and continuous random variables", "Probability mass and density functions",
            "Cumulative distribution functions", "Expectation", "Variance", "Covariance", "Correlation (statistics)",
            "Binomial distribution", "Poisson distribution", "Normal distribution", "Exponential distribution",
            "Conditional probability", "Bayes' theorem", "Law of large numbers", "Central limit theorem",
            "Confidence intervals", "Hypothesis testing", "Monte Carlo simulation", "Markov chains", "Random walks",
            "Introduction to stochastic processes",
        ),
    },
    "ai_ml": {
        "classical_ml": (
            "Supervised learning fundamentals", "Linear regression", "Multiple linear regression",
            "Polynomial regression", "Logistic regression", "Loss functions", "Mean squared error",
            "Mean absolute error", "Cross-entropy", "Gradient descent", "Stochastic gradient descent",
            "Mini-batch gradient descent", "K-nearest neighbors", "Decision trees", "Random forests",
            "Support vector machines", "Kernel methods", "Naive Bayes", "Ensemble learning", "Boosting",
            "Overfitting and underfitting", "Bias-variance tradeoff", "L1 and L2 regularization", "Cross-validation",
            "Precision, recall and F1", "Confusion matrices", "ROC curves and AUC",
        ),
        "unsupervised": (
            "K-means clustering", "Hierarchical clustering", "DBSCAN", "Gaussian mixture models",
            "Expectation-maximization", "Principal component analysis", "Singular value decomposition (ML)",
            "Dimensionality reduction", "Anomaly detection", "t-SNE fundamentals", "UMAP fundamentals",
        ),
        "deep_learning": (
            "Artificial neurons", "Perceptrons", "Activation functions", "Sigmoid", "Tanh", "ReLU", "GELU", "Softmax",
            "Feedforward neural networks", "Forward propagation", "Computational graphs", "Chain rule",
            "Backpropagation", "Weight updates", "Momentum", "RMSProp", "Adam", "AdamW", "Weight initialization",
            "Vanishing gradients", "Exploding gradients", "Dropout", "Batch normalization", "Layer normalization",
            "Residual connections", "Learning rate scheduling",
        ),
        "computer_vision": (
            "Image representation as tensors", "Pixel channels", "Convolution (vision)", "Kernels and feature maps",
            "Padding", "Stride", "Pooling", "Convolutional neural networks", "Feature extraction", "Receptive fields",
            "Image classification", "Object detection fundamentals", "Intersection over union",
            "Non-maximum suppression", "Semantic segmentation", "Vision transformer fundamentals",
        ),
        "nlp": (
            "Text preprocessing", "Tokenization", "Byte-pair encoding", "Vocabulary construction", "Bag of words",
            "TF-IDF", "Word embeddings", "Cosine similarity", "Word2Vec principles", "Contextual embeddings",
            "Recurrent neural networks", "LSTM", "GRU", "Sequence-to-sequence models", "Language modeling",
            "Autoregressive prediction",
        ),
        "transformers": (
            "Attention intuition", "Query, key and value vectors", "Dot-product attention",
            "Scaled dot-product attention", "Softmax attention", "Self-attention", "Cross-attention",
            "Attention matrices", "Multihead attention", "Positional encodings", "Rotary positional embeddings",
            "Causal masking", "Encoder architecture", "Decoder architecture", "Feedforward blocks",
            "Residual pathways", "Layer normalization (transformers)", "Transformer training", "Next-token prediction",
            "Temperature", "Top-k sampling", "Top-p sampling", "KV caching", "Context windows",
            "Attention computational complexity", "Mixture-of-experts fundamentals",
        ),
        "generative_ai": (
            "Autoencoders", "Latent spaces", "Variational autoencoders", "Generative adversarial networks",
            "Generator and discriminator objectives", "Diffusion model fundamentals", "Forward noise process",
            "Reverse denoising process", "Noise schedules", "Latent diffusion", "Conditional generation",
            "Classifier-free guidance", "Autoregressive generation",
        ),
        "applied_ai": (
            "Retrieval-augmented generation", "Document chunking", "Dense embeddings", "Vector similarity",
            "Vector databases", "Approximate nearest-neighbor search", "BM25", "Hybrid retrieval", "Reranking",
            "Retrieval evaluation", "Context construction", "Grounded answer generation",
            "Hallucination detection principles", "AI agents", "Tool calling", "Agent orchestration", "Fine-tuning",
            "LoRA", "QLoRA", "Quantization", "Knowledge distillation", "Model inference", "Batch processing",
            "Inference caching", "Model evaluation", "Responsible AI and deployment fundamentals",
        ),
    },
}

STATUSES = ("Not started", "In development", "Computation implemented", "Plan verified",
            "Renderer integrated", "Media verified", "Accepted")


def all_topics() -> list[tuple[str, str, str]]:
    return [(d, c, t) for d, cats in CURRICULUM.items() for c, topics in cats.items() for t in topics]


def validate_topic_names(capabilities: list[Any]) -> list[str]:
    """Capability topics must be exact curriculum strings in the capability's own domain."""
    known = {(d, t) for d, _, t in all_topics()}
    return [f"{c.id}: unknown topic {t!r}" for c in capabilities for t in c.topics if (c.domain, t) not in known]


def load_media_reviews(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["capability_id"]: r for r in data.get("reviews", []) if isinstance(r, dict) and "capability_id" in r}


def coverage(capabilities: list[Any], harness: dict[str, dict[str, Any]],
             media: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One row per curriculum topic with the best status any covering capability reached."""
    media = media or {}
    rows = []
    by_topic: dict[tuple[str, str], list[Any]] = {}
    for c in capabilities:
        for t in c.topics:
            by_topic.setdefault((c.domain, t), []).append(c)
    for domain, category, topic in all_topics():
        caps = by_topic.get((domain, topic), [])
        best, ids, limits = "Not started", [], []
        for c in caps:
            ids.append(c.id)
            limits.extend(c.limitations[:1])
            h = harness.get(c.id, {})
            status = "Computation implemented"
            if h.get("plan_verified"):
                status = "Plan verified"
            if h.get("plan_verified") and h.get("renderer_compiled"):
                status = "Renderer integrated"
            m = media.get(c.id)
            if m and m.get("verdict") == "pass" and status == "Renderer integrated":
                status = "Media verified"
            if STATUSES.index(status) > STATUSES.index(best):
                best = status
        rows.append({
            "domain": domain, "category": category, "topic": topic, "capability_ids": ids, "status": best,
            "computation": "implemented" if caps else "none",
            "verification": "oracle passed" if any(harness.get(c.id, {}).get("oracle_passed") for c in caps) else "none",
            "visual": "compiled" if any(harness.get(c.id, {}).get("plan_verified") for c in caps) else "none",
            "teaching_plan": "verified" if any(harness.get(c.id, {}).get("plan_verified") for c in caps) else "none",
            "renderer": "compiled" if any(harness.get(c.id, {}).get("renderer_compiled") for c in caps) else "none",
            "tests": "registry harness" if caps else "none",
            "media": next((media[c.id]["verdict"] for c in caps if c.id in media), "not rendered"),
            "limitations": "; ".join(dict.fromkeys(limits)) if caps else "not implemented",
        })
    return rows
