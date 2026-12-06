"""Baseline vanilla counterfactuals.

This module implements the counterfactual explainer introduced in the
*Counterfactual explanations without opening the black box: Automated decisions
and the GDPR* paper by Wachter et al. (2017).
It generates explanations by optimising

.. math::

    \\arg\\min_{x'} (f_w(x') - y')^2 + \\lambda \\, d(x, x'),

with :math:`d` the L1 distance weighted by the inverse median absolute
deviation (MAD) of every feature.
The explainer starts from the explained point and then takes normalised
gradient steps of size ``step_size`` on a perturbation :math:`\\delta` until
the model's probability of the target class reaches ``threshold``
(or ``max_iter`` steps were taken), using a fixed penalty
:math:`\\lambda` (``penalty``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["VanillaCounterfactual", "VanillaResult", "median_absolute_deviation"]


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
    trajectory: list[np.ndarray] = field(default_factory=list)


class VanillaCounterfactual:
    """Gradient-based counterfactuals with a MAD-weighted L1 penalty.

    Parameters
    ----------
    model
        A model with ``predict_proba`` and
        ``output_loss_gradient(X, target, output)``, e.g.,
        :class:`reface.models.MLPClassifier`.
    penalty
        Weight :math:`\\lambda` of the distance term.
    threshold
        Stop once the target-class probability reaches this value.
    mad
        Per-feature MAD;
        computed from the data passed to :meth:`fit` if ``None``.
    step_size
        Length of every (normalised) gradient step.
    max_iter
        Maximum number of steps.
    output
        ``"logits"`` (default) or ``"proba"``.
    record_every
        Store every ``record_every``-th iterate in ``trajectory`` (0 = never).
    """

    def __init__(
        self,
        model,
        penalty: float = 1.0,
        threshold: float = 0.5,
        mad: np.ndarray | None = None,
        step_size: float = 1e-3,
        max_iter: int = 100_000,
        output: str = "logits",
        record_every: int = 0,
    ):
        self.model = model
        self.penalty = penalty
        self.threshold = threshold
        self.mad = None if mad is None else np.asarray(mad, dtype=float)
        self.step_size = step_size
        self.max_iter = max_iter
        self.output = output
        self.record_every = record_every

    def fit(self, X: np.ndarray) -> VanillaCounterfactual:
        """Compute the MAD from ``X`` (if it was not given)."""
        if self.mad is None:
            self.mad = median_absolute_deviation(X)
        return self

    def explain(self, x: np.ndarray, target_class: int) -> VanillaResult:
        """Search for a counterfactual of ``x`` in ``target_class``."""
        if self.mad is None:
            raise RuntimeError("Call fit() or pass mad=... first.")
        x = np.asarray(x, dtype=float).reshape(1, -1)
        n_classes = self.model.predict_proba(x).shape[1]
        target = np.zeros((1, n_classes))
        target[0, target_class] = 1.0
        delta = np.zeros_like(x)
        probability = float(self.model.predict_proba(x)[0, target_class])
        trajectory = [x[0].copy()] if self.record_every else []
        n_iter = 0
        while probability < self.threshold:
            n_iter += 1
            _, grad_fit = self.model.output_loss_gradient(x + delta, target, self.output)
            # d/d(delta) of [-loss - penalty * sum(|delta| / mad)], as in adv2.py
            ascent = -grad_fit - self.penalty * np.sign(delta) / self.mad
            norm = np.linalg.norm(ascent)
            if norm == 0 or not np.isfinite(norm):
                break
            delta = delta + self.step_size * ascent / norm
            probability = float(self.model.predict_proba(x + delta)[0, target_class])
            if self.record_every and n_iter % self.record_every == 0:
                trajectory.append((x + delta)[0].copy())
            if n_iter > self.max_iter:
                break
        return VanillaResult(
            x=x[0],
            counterfactual=(x + delta)[0],
            prediction=probability,
            n_iter=n_iter,
            converged=probability >= self.threshold,
            trajectory=trajectory,
        )
