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
the model's probability of the target class reaches ``threshold``
(or ``max_iter`` steps were taken).
Where the model is confident, the gradient of the probability is tiny, so a
fixed penalty :math:`\\lambda` may keep the point from moving;
as suggested by Wachter et al., the penalty is therefore relaxed
(multiplied by ``penalty_decay``) after every ``steps_per_penalty`` steps
that did not reach the threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..labels import label_columns, model_classes

__all__ = ["VanillaCounterfactual", "VanillaResult", "median_absolute_deviation"]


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
    n_iter: int
    converged: bool
    penalty: float
    trajectory: list[np.ndarray] = field(default_factory=list)


class VanillaCounterfactual:
    """Gradient-based counterfactuals with a MAD-weighted L1 penalty.

    Parameters
    ----------
    model
        A model with ``predict_proba`` and
        ``probability_loss_gradient(X, column)``, e.g.,
        :class:`reface.models.MLPClassifier`.
    penalty
        Initial weight :math:`\\lambda` of the distance term.
    penalty_decay
        Factor applied to the penalty after every ``steps_per_penalty`` steps
        without reaching the threshold (``1`` keeps the penalty fixed).
    steps_per_penalty
        Number of steps taken with every penalty value.
    threshold
        Stop once the target-class probability reaches this value.
    mad
        Per-feature MAD;
        computed from the data passed to :meth:`fit` if ``None``.
        Zeros are replaced by 1.
    step_size
        Length of every (normalised) gradient step.
    max_iter
        Maximum number of steps.
    record_every
        Store every ``record_every``-th iterate in ``trajectory`` (0 = never).
    """

    def __init__(
        self,
        model,
        penalty: float = 1.0,
        penalty_decay: float = 0.5,
        steps_per_penalty: int = 1000,
        threshold: float = 0.5,
        mad: np.ndarray | None = None,
        step_size: float = 1e-3,
        max_iter: int = 100_000,
        record_every: int = 0,
    ):
        self.model = model
        self.penalty = penalty
        self.penalty_decay = penalty_decay
        self.steps_per_penalty = steps_per_penalty
        self.threshold = threshold
        self.mad = None if mad is None else _nonzero(mad)
        self.step_size = step_size
        self.max_iter = max_iter
        self.record_every = record_every

    def fit(self, X: np.ndarray) -> VanillaCounterfactual:
        """Compute the MAD from ``X`` (if it was not given)."""
        if self.mad is None:
            self.mad = _nonzero(median_absolute_deviation(X))
        return self

    def explain(self, x: np.ndarray, target_class) -> VanillaResult:
        """Search for a counterfactual of ``x`` in ``target_class`` (a class label)."""
        if self.mad is None:
            raise RuntimeError("Call fit() or pass mad=... first.")
        x = np.asarray(x, dtype=float).reshape(1, -1)
        probabilities = self.model.predict_proba(x)
        classes = model_classes(self.model, probabilities.shape[1])
        column = int(label_columns(classes, target_class)[0])
        delta = np.zeros_like(x)
        probability = float(probabilities[0, column])
        trajectory = [x[0].copy()] if self.record_every else []
        n_iter = 0
        penalty = self.penalty
        while probability < self.threshold:
            n_iter += 1
            _, grad_fit = self.model.probability_loss_gradient(x + delta, column)
            # d/d(delta) of [-loss - penalty * sum(|delta| / mad)]
            ascent = -grad_fit - penalty * np.sign(delta) / self.mad
            norm = np.linalg.norm(ascent)
            if norm == 0 or not np.isfinite(norm):
                break
            delta = delta + self.step_size * ascent / norm
            if n_iter % self.steps_per_penalty == 0:
                penalty *= self.penalty_decay
            probability = float(self.model.predict_proba(x + delta)[0, column])
            if self.record_every and n_iter % self.record_every == 0:
                trajectory.append((x + delta)[0].copy())
            if n_iter >= self.max_iter:
                break
        return VanillaResult(
            x=x[0],
            counterfactual=(x + delta)[0],
            prediction=probability,
            n_iter=n_iter,
            converged=probability >= self.threshold,
            penalty=penalty,
            trajectory=trajectory,
        )
