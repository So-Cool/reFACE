"""Density estimators used by FACE.

A density estimator plays two roles:
its (log-)density at edge midpoints is fed to the weight transform of
density-weighted graphs (:class:`~reface.face.weights.DensityWeight`); and
its density at the data points is compared with ``density_threshold`` when
selecting candidate counterfactuals.

Two estimators are available:
a kernel density estimate (:class:`KDEDensity`) and
a k-nearest-neighbour density estimate (:class:`KNNDensity`).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from scipy.spatial.distance import cdist

from .weights import log_unit_ball_volume

__all__ = ["DensityEstimator", "KDEDensity", "KNNDensity"]


class DensityEstimator(ABC):
    """Interface of density estimators used by :class:`~reface.face.FACE`.

    Subclasses implement :meth:`fit` and :meth:`log_density`.
    """

    @abstractmethod
    def fit(self, X: np.ndarray) -> DensityEstimator:
        """Fit the estimator to the data ``X`` and return ``self``."""

    @abstractmethod
    def log_density(self, X: np.ndarray) -> np.ndarray:
        """Return the log-density at the rows of ``X``."""

    def density(self, X: np.ndarray) -> np.ndarray:
        """Return the density at the rows of ``X``."""
        with np.errstate(over="ignore", under="ignore"):
            return np.exp(self.log_density(X))


class KDEDensity(DensityEstimator):
    """Kernel density estimate with an optional cross-validated bandwidth.

    Parameters
    ----------
    bandwidth
        Fixed bandwidth.
        If ``None``, the bandwidth is selected from ``bandwidths`` by
        :class:`~sklearn.model_selection.GridSearchCV`
        (maximising the held-out log-likelihood).
    bandwidths
        Grid of candidate bandwidths (default ``10 ** linspace(-2, 1, 31)``).
    cv
        Cross-validation folds passed to ``GridSearchCV`` (``None`` means 5).
    kernel
        Kernel name understood by :class:`~sklearn.neighbors.KernelDensity`.
    """

    def __init__(
        self,
        bandwidth: float | None = None,
        bandwidths: Sequence[float] | None = None,
        cv: int | None = None,
        kernel: str = "gaussian",
    ):
        self.bandwidth = bandwidth
        self.bandwidths = bandwidths
        self.cv = cv
        self.kernel = kernel

    def fit(self, X):
        # only load scikit-learn when needed
        from sklearn.model_selection import GridSearchCV
        from sklearn.neighbors import KernelDensity

        X = np.asarray(X, dtype=float)
        if self.bandwidth is not None:
            self.estimator_ = KernelDensity(kernel=self.kernel, bandwidth=self.bandwidth).fit(X)
        else:
            grid = (
                np.asarray(self.bandwidths, dtype=float)
                if self.bandwidths is not None
                else 10 ** np.linspace(-2, 1, 31)
            )
            search = GridSearchCV(
                KernelDensity(kernel=self.kernel), {"bandwidth": grid}, cv=self.cv
            )
            search.fit(X)
            self.estimator_ = search.best_estimator_
        self.bandwidth_ = float(self.estimator_.bandwidth)
        return self

    def log_density(self, X):
        """Return the log-density at the rows of ``X``."""
        return self.estimator_.score_samples(np.asarray(X, dtype=float))

    def __repr__(self) -> str:
        return f"KDEDensity(bandwidth={self.bandwidth!r}, cv={self.cv!r}, kernel={self.kernel!r})"


class KNNDensity(DensityEstimator):
    r"""k-nearest-neighbour density estimate.

    The density at a point is :math:`k / (N V_m r_k^m)`,
    where :math:`r_k` is the radius of the smallest ball around the point that
    contains ``k`` of the :math:`N` training points
    (a training point counts itself),
    :math:`V_m` is the volume of the :math:`m`-dimensional unit ball and
    :math:`m` is the number of features (or ``volume_dimension``).

    Parameters
    ----------
    k
        Number of training points in the ball.
    volume_dimension
        Dimension ``m`` of the ball;
        defaults to the number of features.
    """

    def __init__(self, k: int = 10, volume_dimension: int | None = None):
        self.k = k
        self.volume_dimension = volume_dimension

    def fit(self, X):
        self.X_ = np.asarray(X, dtype=float)
        if not 1 <= self.k <= len(self.X_):
            raise ValueError("k must be between 1 and the number of training points.")
        return self

    def log_density(self, X):
        distances = cdist(np.atleast_2d(np.asarray(X, dtype=float)), self.X_)
        radii = np.partition(distances, self.k - 1, axis=1)[:, self.k - 1]
        m = self.volume_dimension or self.X_.shape[1]
        log_scale = math.log(self.k) - math.log(len(self.X_)) - log_unit_ball_volume(m)
        with np.errstate(divide="ignore"):
            return log_scale - m * np.log(radii)

    def __repr__(self) -> str:
        return f"KNNDensity(k={self.k}, volume_dimension={self.volume_dimension})"
