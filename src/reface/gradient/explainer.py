"""Experimental gradient-based counterfactual search.

Gradient-based counterfactual search moves the explained point along
(finite-difference) gradients of the model's target-class probability,
regularised by data density or similarity to the training data.
:class:`GradientExplainer` holds the model, the data and the finite-difference
gradients;
different variants of the explainer are implemented as :class:`Optimiser`s:
:class:`DensityWeightedAscent`, :class:`SimilarityProjectedAscent`,
:class:`LaplacianPreconditionedField` and :class:`LassoPath`.
Gradients are computed as central finite differences with step
``finite_difference_step`` so any model with ``predict_proba`` can be
explained.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "GradientExplainer",
    "GradientResult",
    "Optimiser",
    "DensityWeightedAscent",
    "SimilarityProjectedAscent",
    "LaplacianPreconditionedField",
    "LassoPath",
    "LassoPathResult",
]


@dataclass
class GradientResult:
    """Outcome of a gradient-based search."""

    x: np.ndarray
    counterfactual: np.ndarray
    prediction: float
    trajectory: list[np.ndarray] = field(default_factory=list)

    @property
    def n_steps(self) -> int:
        return max(len(self.trajectory) - 1, 0)


class GradientExplainer:
    """Holds the model, the data and the finite-difference gradients.

    Parameters
    ----------
    model
        Probabilistic classifier with ``predict_proba``
        (and ``predict`` for :class:`LassoPath`).
    X
        Training data (used by density/similarity terms).
    finite_difference_step
        Step of the central differences.
    """

    def __init__(self, model, X: np.ndarray, finite_difference_step: float = 1e-4):
        self.model = model
        self.X = np.asarray(X, dtype=float)
        self.n_samples, self.n_features = self.X.shape
        self.finite_difference_step = finite_difference_step

    # ------------------------------------------------------------------ #
    def probability(self, x: np.ndarray, class_index: int) -> float:
        """Model probability of ``class_index`` at ``x``.

        Raises
        ------
        ValueError
            If the model returns a probability that is not finite (e.g., NaN).
            A NaN would otherwise spread through the gradients into the
            trajectory or keep a search from ever meeting its stopping
            criterion.
        """
        probability = float(self.model.predict_proba(np.reshape(x, (1, -1)))[0, class_index])
        if not np.isfinite(probability):
            raise ValueError(
                f"The model returned the probability {probability} for class {class_index} "
                f"at {np.ravel(x)}. Check the model; for example, scikit-learn's "
                "GaussianProcessClassifier returns NaN on MacOS with SciPy 1.18.0--1.18.1 "
                "(https://github.com/scipy/scipy/issues/26388)."
            )
        return probability

    def probability_gradient(self, x: np.ndarray, class_index: int) -> np.ndarray:
        """Central-difference gradient of the class probability at ``x``."""
        return self.function_gradient(lambda z: self.probability(z, class_index), x)

    def function_gradient(self, function, x: np.ndarray) -> np.ndarray:
        """Central-difference gradient of a scalar ``function`` at ``x``."""
        x = np.asarray(x, dtype=float).ravel()
        h = self.finite_difference_step
        gradient = np.zeros(self.n_features)
        for i in range(self.n_features):
            up, down = x.copy(), x.copy()
            up[i] += h
            down[i] -= h
            gradient[i] = (function(up) - function(down)) / (2 * h)
        return gradient

    def kernel(self, x: np.ndarray, gamma: float) -> np.ndarray:
        """RBF similarities ``exp(-gamma ||X_i - x||^2)`` to all training points."""
        return np.exp(-gamma * np.sum((self.X - np.ravel(x)) ** 2, axis=1))

    # ------------------------------------------------------------------ #
    def explain(self, x: np.ndarray, target_class: int, optimiser: Optimiser) -> GradientResult:
        """Run ``optimiser`` from ``x`` towards ``target_class``."""
        x = np.asarray(x, dtype=float).ravel()
        trajectory = optimiser.run(self, x.copy(), target_class)
        counterfactual = trajectory[-1]
        return GradientResult(
            x=x,
            counterfactual=counterfactual,
            prediction=self.probability(counterfactual, target_class),
            trajectory=trajectory,
        )


class Optimiser(ABC):
    """A gradient-based search strategy."""

    @abstractmethod
    def run(self, explainer: GradientExplainer, x: np.ndarray, target_class: int) -> list:
        """Return the list of iterates, starting with ``x``."""


class DensityWeightedAscent(Optimiser):
    """Gradient ascent on the target probability, pulled towards dense regions.

    With :math:`p` the target probability and
    :math:`q` a KDE (bandwidth 0.3) the step direction is

    .. math:: q^{\\rho} \\nabla p + \\rho\\, q^{\\rho - 1} \\alpha\\, p\\, \\nabla q,

    i.e., the gradient of :math:`q^\\rho p` up to the factor ``alpha``.
    Where the density is flat (``||∇q|| <= flat_threshold``) the previous
    direction is added to ``∇p`` instead (momentum).
    The search stops when ``p >= stop_probability`` or after ``n_steps`` steps.
    """

    def __init__(
        self,
        n_steps: int = 1000,
        step_size: float = 0.01,
        alpha: float = 5.0,
        rho: float = 1.0,
        normalise: bool = True,
        stop_probability: float = 0.7,
        bandwidth: float = 0.3,
        flat_threshold: float = 0.05,
    ):
        self.n_steps = n_steps
        self.step_size = step_size
        self.alpha = alpha
        self.rho = rho
        self.normalise = normalise
        self.stop_probability = stop_probability
        self.bandwidth = bandwidth
        self.flat_threshold = flat_threshold

    def run(self, explainer, x, target_class):
        from sklearn.neighbors import KernelDensity

        kde = KernelDensity(bandwidth=self.bandwidth).fit(explainer.X)

        def density(z):
            return float(np.exp(kde.score_samples(np.reshape(z, (1, -1)))[0]))

        previous = np.zeros(explainer.n_features)
        trajectory = [x.copy()]
        for _ in range(self.n_steps):
            p = explainer.probability(x, target_class)
            q = density(x)
            if p >= self.stop_probability:
                break
            grad_p = explainer.probability_gradient(x, target_class)
            grad_q = explainer.function_gradient(density, x)
            if np.linalg.norm(grad_q) <= self.flat_threshold:
                direction = grad_p + previous
            else:
                direction = q**self.rho * grad_p + (
                    self.rho * q ** (self.rho - 1) * self.alpha * p * grad_q
                )
            if self.normalise:
                norm = np.linalg.norm(direction)
                if norm == 0 or not np.isfinite(norm):
                    break  # no direction to follow
                direction = direction / norm
            previous = direction
            x = x + self.step_size * direction
            trajectory.append(x.copy())
        return trajectory


class SimilarityProjectedAscent(Optimiser):
    """Gradient ascent with a projection back towards the data.

    After every normalised step along ``∇p`` the point is moved along
    the gradient of its mean RBF similarity to the data while its similarity
    to the *starting point*, ``k(x_0, x) / sqrt(s(x))``, is below
    ``epsilon * N * sqrt(s(x_0))`` (at most ``max_projection_steps`` times).

    Parameters
    ----------
    freeze_similarity_update
        If ``True``, compute the similarity once per outer step and do not
        update it inside the projection loop.
        (The loop always runs ``max_projection_steps`` times once triggered;
        it is triggered by the similarity *before* the gradient step.)
    """

    def __init__(
        self,
        n_steps: int = 500,
        step_size: float = 0.1,
        gamma: float = 0.01,
        epsilon: float = 0.01,
        similarity_step_size: float = 0.1,
        normalise: bool = True,
        stop_probability: float = 0.7,
        max_projection_steps: int = 10,
        freeze_similarity_update: bool = False,
    ):
        self.n_steps = n_steps
        self.step_size = step_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.similarity_step_size = similarity_step_size
        self.normalise = normalise
        self.stop_probability = stop_probability
        self.max_projection_steps = max_projection_steps
        self.freeze_similarity_update = freeze_similarity_update

    def _mean_similarity(self, explainer, x):
        return float(np.mean(explainer.kernel(x, self.gamma)))

    def _similarity_gradient(self, explainer, x, s):
        k = explainer.kernel(x, self.gamma)
        G = (explainer.X - x).T @ k
        return self.gamma * G / (2 * explainer.n_samples * s**2)

    def _start_similarity(self, explainer, x0, x, s):
        k = float(np.exp(-self.gamma * np.sum((x0 - x) ** 2)))
        return k / np.sqrt(s)

    def run(self, explainer, x, target_class):
        x0 = x.copy()
        bound = self.epsilon * np.sqrt(self._mean_similarity(explainer, x0)) * explainer.n_samples
        trajectory = [x.copy()]
        for _ in range(self.n_steps):
            if explainer.probability(x, target_class) > self.stop_probability:
                break
            grad_p = explainer.probability_gradient(x, target_class)
            s = self._mean_similarity(explainer, x)
            similarity = self._start_similarity(explainer, x0, x, s)
            if self.normalise:
                norm = np.linalg.norm(grad_p)
                if norm == 0 or not np.isfinite(norm):
                    break  # no direction to follow
                grad_p = grad_p / norm
            x = x + self.step_size * grad_p
            if not self.freeze_similarity_update:
                s = self._mean_similarity(explainer, x)
                similarity = self._start_similarity(explainer, x0, x, s)
            counter = 0
            while similarity < bound:
                counter += 1
                if counter > self.max_projection_steps:
                    break
                grad_s = self._similarity_gradient(explainer, x, s)
                norm = np.linalg.norm(grad_s)
                if norm == 0 or not np.isfinite(norm):
                    break  # no direction to follow
                x = x + self.similarity_step_size * grad_s / norm
                if not self.freeze_similarity_update:
                    s = self._mean_similarity(explainer, x)
                    similarity = self._start_similarity(explainer, x0, x, s)
            trajectory.append(x.copy())
        return trajectory


class LaplacianPreconditionedField(Optimiser):
    """Probability gradient preconditioned by a density-curvature term.

    With the RBF score
    :math:`g_i(x) = \\gamma \\sum_n (X_{n,i} - x_i) k(X_n, x)`
    the diagonal matrix
    :math:`D_{ii} = -\\log(1 + e^{\\delta \\, \\partial_i g_i(x)})`
    is formed and the direction
    :math:`M = (D + \\sigma I)^{-1} \\nabla p`
    is used;
    the point moves by ``-step_size * M / ||M||`` for ``n_steps`` steps
    (there is no stopping criterion).
    """

    def __init__(
        self,
        n_steps: int = 100,
        step_size: float = 0.1,
        gamma: float = 0.1,
        delta: float = 1.0,
        sigma: float = 1e-6,
    ):
        self.n_steps = n_steps
        self.step_size = step_size
        self.gamma = gamma
        self.delta = delta
        self.sigma = sigma

    def _score_component(self, explainer, x, i):
        k = explainer.kernel(x, self.gamma)
        return float(self.gamma * np.sum((explainer.X[:, i] - x[i]) * k))

    def direction(self, explainer, x, target_class) -> np.ndarray:
        """The (unnormalised) direction ``M`` at ``x``."""
        x = np.asarray(x, dtype=float).ravel()
        grad_p = explainer.probability_gradient(x, target_class)
        h = explainer.finite_difference_step
        diagonal = np.zeros(explainer.n_features)
        for i in range(explainer.n_features):
            up, down = x.copy(), x.copy()
            up[i] += h
            down[i] -= h
            derivative = (
                self._score_component(explainer, up, i) - self._score_component(explainer, down, i)
            ) / (2 * h)
            diagonal[i] = -np.log1p(np.exp(self.delta * derivative))
        matrix = np.diag(diagonal) + self.sigma * np.identity(explainer.n_features)
        return np.linalg.solve(matrix, grad_p)

    def run(self, explainer, x, target_class):
        trajectory = [x.copy()]
        for _ in range(self.n_steps):
            M = self.direction(explainer, x, target_class)
            norm = np.linalg.norm(M)
            if norm == 0 or not np.isfinite(norm):
                break  # no direction to follow
            x = x - self.step_size * M / norm
            trajectory.append(x.copy())
        return trajectory


@dataclass
class LassoPathResult:
    """Outcome of :meth:`LassoPath.path`.

    ``changes[k]`` is the counterfactual minus the explained point for
    ``regularisations[k]``;
    ``classes[k]`` the predicted class there; and
    ``breakpoint`` the first regularisation that needed a restart.
    """

    regularisations: np.ndarray
    changes: np.ndarray
    classes: np.ndarray
    breakpoint: float


class LassoPath(Optimiser):
    """Coordinate-wise search over a regularisation path with a soft threshold.

    Features are visited cyclically;
    a Newton-like step ``(1 - p) / (∂p/∂x_i)`` is taken only if
    ``|∂p/∂x_i (1 - p)| > reg`` so larger ``reg`` values change fewer
    features (as a lasso would).
    If the target probability stops improving the search restarts from
    the explained point moved ``1% * restarts`` of the way towards the nearest
    training point predicted as the target class.
    A run stops when ``1 - p < threshold``.

    Parameters
    ----------
    regularisations
        The path (default ``linspace(0.001, 0.5, 50)``).
    threshold
        Stopping threshold on ``1 - p`` (default 0.49).
    immutable
        Indices of features that must not change.
    max_iter
        Safety limit on coordinate steps per regularisation value.
    """

    def __init__(
        self,
        regularisations: Sequence[float] | None = None,
        threshold: float = 0.49,
        immutable: Sequence[int] = (),
        max_iter: int = 100_000,
    ):
        self.regularisations = (
            np.linspace(0.001, 0.50, 50) if regularisations is None else np.asarray(regularisations)
        )
        self.threshold = threshold
        self.immutable = list(immutable)
        self.max_iter = max_iter

    def _single(self, explainer, x0, target_class, reg, state):
        def satisfied(z):
            return 1 - explainer.probability(z, target_class) < self.threshold

        x = x0.copy()
        restart = 0
        previous_difference = 1.0
        nearest = None
        done = satisfied(x)
        iterations = 0
        h = explainer.finite_difference_step
        while not done and iterations < self.max_iter:
            iterations += 1
            state["counter"] = (state["counter"] + 1) % explainer.n_features
            i = state["counter"]
            if i in self.immutable:
                continue
            up, down = x.copy(), x.copy()
            up[i] += h
            down[i] -= h
            grad = (
                explainer.probability(up, target_class) - explainer.probability(down, target_class)
            ) / (2 * h)
            p = explainer.probability(x, target_class)
            numerator = grad * (1 - p)
            if abs(numerator) > reg:
                x[i] += numerator / grad**2
            difference = 1 - explainer.probability(x, target_class)
            done = difference < self.threshold
            if difference > previous_difference - 1e-6:
                restart += 1
                if nearest is None:
                    predicted = explainer.model.predict(explainer.X)
                    candidates = explainer.X[predicted == target_class]
                    nearest = candidates[np.argmin(np.linalg.norm(candidates - x0, axis=1))]
                x = x0 + restart * 0.01 * (nearest - x0)
                previous_difference = 1.0
                done = satisfied(x)
            else:
                previous_difference = difference
        return x, restart

    def path(
        self, explainer: GradientExplainer, x: np.ndarray, target_class: int
    ) -> LassoPathResult:
        """Run the search for every regularisation value."""
        x0 = np.asarray(x, dtype=float).ravel()
        state = {"counter": 0}
        changes, classes = [], []
        breakpoint = 0.0
        found = False
        for reg in self.regularisations:
            z, restart = self._single(explainer, x0, target_class, reg, state)
            changes.append(z - x0)
            classes.append(int(explainer.model.predict(z.reshape(1, -1))[0]))
            if restart > 0 and not found:
                breakpoint, found = float(reg), True
        return LassoPathResult(
            self.regularisations, np.array(changes), np.array(classes), breakpoint
        )

    def run(self, explainer, x, target_class):
        """Single run with the smallest regularisation value."""
        z, _ = self._single(
            explainer, x, target_class, float(self.regularisations[0]), {"counter": 0}
        )
        return [x.copy(), z]
