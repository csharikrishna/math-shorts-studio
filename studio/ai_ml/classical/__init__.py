"""Classical machine learning capabilities: thin teaching layers over ``studio.mathcore.ml``.

No learning algorithm is implemented here. ``compute`` generates a seeded toy dataset with
``studio.mathcore.ml.datasets`` and calls the model / optimizer engines, which record their
training states (gradient paths, split trees, boosting weights, votes). ``oracle`` re-derives
the key facts independently with ``studio.mathcore.reference.ml_ref`` (exact rational least
squares, Newton/IRLS, brute-force search, pair counting, dual coordinate descent) or a direct
invariant, and ``teach`` turns the verified numbers into beats, regions and animations."""

from __future__ import annotations

from studio.ai_ml.classical.regression_and_descent import (
    LINEAR_REGRESSION,
    MULTIPLE_REGRESSION,
    LOSS_FUNCTIONS,
    GRADIENT_DESCENT,
    MINIBATCH_SGD,
    POLYNOMIAL_OVERFITTING,
)
from studio.ai_ml.classical.classification import (
    BIAS_VARIANCE,
    LOGISTIC_REGRESSION,
    REGULARIZATION,
    KNN,
    DECISION_TREE,
    RANDOM_FOREST,
)
from studio.ai_ml.classical.ensembles_and_eval import (
    BOOSTING,
    SVM,
    KERNEL_METHODS,
    NAIVE_BAYES,
    CROSS_VALIDATION,
    CLASSIFICATION_METRICS,
    ROC_AUC,
)

CAPABILITIES = (
    LINEAR_REGRESSION,
    MULTIPLE_REGRESSION,
    LOSS_FUNCTIONS,
    GRADIENT_DESCENT,
    MINIBATCH_SGD,
    POLYNOMIAL_OVERFITTING,
    BIAS_VARIANCE,
    LOGISTIC_REGRESSION,
    REGULARIZATION,
    KNN,
    DECISION_TREE,
    RANDOM_FOREST,
    BOOSTING,
    SVM,
    KERNEL_METHODS,
    NAIVE_BAYES,
    CROSS_VALIDATION,
    CLASSIFICATION_METRICS,
    ROC_AUC,
)

__all__ = [
    "LINEAR_REGRESSION",
    "MULTIPLE_REGRESSION",
    "LOSS_FUNCTIONS",
    "GRADIENT_DESCENT",
    "MINIBATCH_SGD",
    "POLYNOMIAL_OVERFITTING",
    "BIAS_VARIANCE",
    "LOGISTIC_REGRESSION",
    "REGULARIZATION",
    "KNN",
    "DECISION_TREE",
    "RANDOM_FOREST",
    "BOOSTING",
    "SVM",
    "KERNEL_METHODS",
    "NAIVE_BAYES",
    "CROSS_VALIDATION",
    "CLASSIFICATION_METRICS",
    "ROC_AUC",
    "CAPABILITIES",
]
