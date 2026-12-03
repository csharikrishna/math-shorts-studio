"""Generative AI capabilities: thin teaching layers over ``studio.mathcore.ml.generative``.

Every model here is a deliberately small educational model with closed-form or analytic pieces
(PCA autoencoders, a 1D linear-Gaussian VAE, 1D Gaussian GANs, diffusion with the exact score of
a Gaussian mixture, bigram language models). ``compute`` only arranges inputs and calls the
engine; ``oracle`` re-derives the key facts with ``studio.mathcore.reference.ml_seq_ref``,
closed forms, or invariants; ``teach`` turns the verified numbers into beats and visuals."""

from __future__ import annotations

from studio.ai_ml.generative.latent_models import (
    AUTOENCODER,
    VAE,
    GAN_THEORY,
    GAN_TRAIN,
)
from studio.ai_ml.generative.diffusion_and_ar import (
    FORWARD,
    REVERSE,
    LATENT,
    CFG,
    AUTOREGRESSIVE,
)

CAPABILITIES = (
    AUTOENCODER,
    VAE,
    GAN_THEORY,
    GAN_TRAIN,
    FORWARD,
    REVERSE,
    LATENT,
    CFG,
    AUTOREGRESSIVE,
)

__all__ = [
    "AUTOENCODER",
    "VAE",
    "GAN_THEORY",
    "GAN_TRAIN",
    "FORWARD",
    "REVERSE",
    "LATENT",
    "CFG",
    "AUTOREGRESSIVE",
    "CAPABILITIES",
]
