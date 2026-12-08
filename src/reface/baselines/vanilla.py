"""Baseline vanilla counterfactuals.

This module implements the counterfactual explainer introduced in the
*Counterfactual explanations without opening the black box: Automated decisions
and the GDPR* paper by Wachter et al. (2017).
It generates explanations by optimising

.. math::

    \\arg\\min_{x'} (f_w(x') - 1)^2 + \\lambda \\, d(x, x'),

where :math:`f_w(x')` is the model's probability of the target class and
:math:`d` is the L1 distance weighted by the inverse median absolute
deviation (MAD) of every feature;
features whose MAD is 0 (e.g., binary features dominated by one value) are
weighted by 1 instead.
The explainer starts from the explained point and then takes normalised
gradient steps of size ``step_size`` on a perturbation :math:`\\delta` until
the model's probability of the target class reaches ``stop_probability``
(or ``n_steps`` steps were taken).
Where the model is confident, the gradient of the probability is tiny, so a
fixed penalty :math:`\\lambda` may keep the point from moving;
as suggested by Wachter et al., the penalty is therefore relaxed
(multiplied by ``penalty_decay``) after every ``steps_per_penalty`` steps
that did not reach ``stop_probability``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from ..labels import label_columns, model_classes

__all__ = [
    "VanillaCounterfactual",
    "VanillaResult",
    "median_absolute_deviation",
    "probability_gradient",
]

_ACTIVATIONS = {
    # activation: (function, derivative expressed with its input z)
    "identity": (lambda z: z, lambda z: np.ones_like(z)),
    "logistic": (expit, lambda z: expit(z) * (1 - expit(z))),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
}


def _is_sklearn_mlp(model) -> bool:
    return (
        hasattr(model, "coefs_")
        and hasattr(model, "intercepts_")
        and getattr(model, "activation", None) in _ACTIVATIONS
        and getattr(model, "out_activation_", None) in ("logistic", "softmax")
        and (model.out_activation_ == "softmax" or len(getattr(model, "classes_", [])) == 2)
    )


def _mlp_probability_gradient(model, x: np.ndarray, column: int):
    """Probability of a class and its input gradient for scikit-learn's MLPClassifier."""
    function, derivative = _ACTIVATIONS[model.activation]
    hidden, inputs = x, []
    for weights, bias in zip(model.coefs_[:-1], model.intercepts_[:-1], strict=True):
        inputs.append(hidden @ weights + bias)
        hidden = function(inputs[-1])
    output = hidden @ model.coefs_[-1] + model.intercepts_[-1]
    if model.out_activation_ == "logistic":  # binary: P(class 1) = sigmoid(output)
        p1 = float(expit(output[0]))
        p = p1 if column == 1 else 1 - p1
        d_output = np.array([p1 * (1 - p1) * (1 if column == 1 else -1)])
    else:
        exp = np.exp(output - output.max())
        probabilities = exp / exp.sum()
        p = probabilities[column]
        d_output = p * (np.eye(len(probabilities))[column] - probabilities)
    gradient = model.coefs_[-1] @ d_output
    for weights, z in zip(reversed(model.coefs_[:-1]), reversed(inputs), strict=True):
        gradient = weights @ (gradient * derivative(z))
    return float(p), gradient


def probability_gradient(model, x: np.ndarray, column: int, step: float = 1e-4):
    """The model's probability of a class at ``x`` and its gradient with respect to ``x``.

    ``column`` is the class's column of ``predict_proba``.
    The gradient is exact for scikit-learn's
    :class:`~sklearn.neural_network.MLPClassifier` and
    estimated with central finite differences of size ``step`` otherwise.
    """
    x = np.asarray(x, dtype=float).ravel()
    if _is_sklearn_mlp(model):
        return _mlp_probability_gradient(model, x, column)
    shifts = step * np.identity(len(x))
    up = model.predict_proba(x + shifts)[:, column]
    down = model.predict_proba(x - shifts)[:, column]
    p = float(model.predict_proba(x.reshape(1, -1))[0, column])
    return p, (up - down) / (2 * step)


def _nonzero(mad) -> np.ndarray:
    """The MAD with zeros replaced by 1."""
    mad = np.asarray(mad, dtype=float)
    return np.where(mad == 0, 1.0, mad)


def median_absolute_deviation(X: np.ndarray) -> np.ndarray:
    """Per-feature median absolute deviation, ``median(|X - median(X)|)``."""
    X = np.asarray(X, dtype=float)
    return np.median(np.abs(X - np.median(X, axis=0)), axis=0)


@dataclass
class VanillaResult:
    """Outcome of :meth:`VanillaCounterfactual.explain`."""

    x: np.ndarray
    counterfactual: np.ndarray
    prediction: float
    n_steps: int
    converged: bool
    penalty: float  # the penalty of the last step
    trajectory: list[np.ndarray] = field(default_factory=list)


class VanillaCounterfactual:
    """Gradient-based counterfactuals with a MAD-weighted L1 penalty.

    Parameters
    ----------
    model
        A fitted probabilistic classifier with ``predict_proba``.
        For scikit-learn's :class:`~sklearn.neural_network.MLPClassifier` the
        gradient of the probability is computed exactly
        (by backpropagation through its weights);
        for other models it is estimated with central finite differences.
    penalty
        Initial weight :math:`\\lambda` of the distance term.
    penalty_decay
        Factor applied to the penalty after every ``steps_per_penalty`` steps
        without reaching ``stop_probability`` (``1`` keeps the penalty fixed).
    steps_per_penalty
        Number of steps taken with every penalty value.
    stop_probability
        Stop once the target-class probability reaches this value.
    mad
        Per-feature MAD;
        computed from the data passed to :meth:`fit` if ``None``.
        Zeros are replaced by 1.
    step_size
        Length of every (normalised) gradient step.
    n_steps
        Maximum number of steps.
    record_every
        Store every ``record_every``-th iterate in ``trajectory`` (0 = never).
    finite_difference_step
        Step of the finite differences (models other than scikit-learn MLPs).
    """

    def __init__(
        self,
        model,
        penalty: float = 1.0,
        penalty_decay: float = 0.5,
        steps_per_penalty: int = 1000,
        stop_probability: float = 0.5,
        mad: np.ndarray | None = None,
        step_size: float = 1e-3,
        n_steps: int = 100_000,
        record_every: int = 0,
        finite_difference_step: float = 1e-4,
    ):
        self.model = model
        self.penalty = penalty
        self.penalty_decay = penalty_decay
        self.steps_per_penalty = steps_per_penalty
        self.stop_probability = stop_probability
        self.mad = mad
        self.step_size = step_size
        self.n_steps = n_steps
        self.record_every = record_every
        self.finite_difference_step = finite_difference_step

    def fit(self, X: np.ndarray) -> VanillaCounterfactual:
        """Compute the MAD from ``X`` (unless it was given) and store it in ``mad_``."""
        mad = median_absolute_deviation(X) if self.mad is None else self.mad
        self.mad_ = _nonzero(mad)
        return self

    def explain(self, x: np.ndarray, target_class) -> VanillaResult:
        """Search for a counterfactual of ``x`` in ``target_class`` (a class label)."""
        if not hasattr(self, "mad_"):
            if self.mad is None:
                raise RuntimeError("Call fit() or pass mad=... first.")
            self.mad_ = _nonzero(self.mad)
        x = np.asarray(x, dtype=float).reshape(1, -1)
        probabilities = self.model.predict_proba(x)
        classes = model_classes(self.model, probabilities.shape[1])
        column = int(label_columns(classes, target_class)[0])
        delta = np.zeros_like(x)
        probability = float(probabilities[0, column])
        trajectory = [x[0].copy()] if self.record_every else []
        n_step = 0
        penalty = self.penalty
        while probability < self.stop_probability:
            n_step += 1
            penalty = self.penalty * self.penalty_decay ** ((n_step - 1) // self.steps_per_penalty)
            p, grad_p = probability_gradient(
                self.model, (x + delta)[0], column, self.finite_difference_step
            )
            grad_fit = 2 * (p - 1) * grad_p  # gradient of (p - 1)^2
            # d/d(delta) of [-loss - penalty * sum(|delta| / mad)]
            ascent = -grad_fit - penalty * np.sign(delta) / self.mad_
            norm = np.linalg.norm(ascent)
            if norm == 0 or not np.isfinite(norm):
                break
            delta = delta + self.step_size * ascent / norm
            probability = float(self.model.predict_proba(x + delta)[0, column])
            if self.record_every and n_step % self.record_every == 0:
                trajectory.append((x + delta)[0].copy())
            if n_step >= self.n_steps:
                break
        return VanillaResult(
            x=x[0],
            counterfactual=(x + delta)[0],
            prediction=probability,
            n_steps=n_step,
            converged=probability >= self.stop_probability,
            penalty=penalty,
            trajectory=trajectory,
        )
