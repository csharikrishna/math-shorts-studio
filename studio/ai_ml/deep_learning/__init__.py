"""Deep-learning capabilities: thin teaching layers over ``studio.mathcore.ml.neural`` and
``studio.mathcore.optimize``.

No algorithm is implemented here. ``compute`` calls the engines (and, for backpropagation
lessons, the reference finite-difference routine whose result is *displayed* as the gradient
check), ``oracle`` re-derives the key numbers from closed forms written out independently or from
``studio.mathcore.reference``, and ``teach`` turns the verified numbers into beats and visuals.
All networks are tiny, seeded educational models, not trained production systems."""

from __future__ import annotations

from studio.ai_ml.deep_learning.networks import (
    NEURON,
    PERCEPTRON,
    ACTIVATIONS,
    SOFTMAX,
    FORWARD,
    GRAPH,
)
from studio.ai_ml.deep_learning.optimization import (
    BACKPROP,
    OPTIMIZERS,
    ADAMW,
    SCHEDULES,
)
from studio.ai_ml.deep_learning.regularization import (
    INIT,
    DROPOUT,
    NORM,
    RESIDUAL,
)

CAPABILITIES = (
    NEURON,
    PERCEPTRON,
    ACTIVATIONS,
    SOFTMAX,
    FORWARD,
    GRAPH,
    BACKPROP,
    OPTIMIZERS,
    ADAMW,
    SCHEDULES,
    INIT,
    DROPOUT,
    NORM,
    RESIDUAL,
)

__all__ = [
    "NEURON",
    "PERCEPTRON",
    "ACTIVATIONS",
    "SOFTMAX",
    "FORWARD",
    "GRAPH",
    "BACKPROP",
    "OPTIMIZERS",
    "ADAMW",
    "SCHEDULES",
    "INIT",
    "DROPOUT",
    "NORM",
    "RESIDUAL",
    "CAPABILITIES",
]
