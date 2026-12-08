"""Density estimators used by FACE.

A density estimator plays two roles:

* :meth:`DensityEstimator.density` supplies the value fed to the weight
  transform at edge midpoints (density-weighted graphs); and
* :meth:`DensityEstimator.threshold_statistic` supplies the value compared with
  ``density_threshold`` when selecting candidate counterfactuals.

For the KDE -- :class:`KDEDensity` -- both are the estimated density;
for the k-NN radius density proxy -- :class:`KNNDensity` -- the two statistics
differ.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from scipy.spatial.distance import cdist

__all__ = ["DensityEstimator", "KDEDensity", "KNNDensity"]


class DensityEstimator(ABC):
    """Interface of density estimators used by :class:`~reface.face.FACE`."""

    @abstractmethod
    def fit(self, X: np.ndarray) -> DensityEstimator:
        """Fit the estimator to the data ``X`` and return ``self``."""

    @abstractmethod
    def density(self, X: np.ndarray) -> np.ndarray:
        """Return the (proxy) density at the rows of ``X`` (fed to the transform)."""

    def threshold_statistic(self, X: np.ndarray) -> np.ndarray:
        """Return the statistic compared with ``density_threshold``."""
        return self.density(X)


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

    def density(self, X):
        return np.exp(self.log_density(X))

    def __repr__(self) -> str:
        return f"KDEDensity(bandwidth={self.bandwidth!r}, cv={self.cv!r}, kernel={self.kernel!r})"


class KNNDensity(DensityEstimator):
    """k-NN radius density proxy.

    The score of a point is :math:`-\\log d_{(k)}`, where :math:`d_{(k)}` is
    the ``k``-th smallest distance
    (0-based so for a training point the point itself is :math:`d_{(0)} = 0`)
    to the training data,
    i.e., the radius of the smallest ball around the point that contains
    ``k`` other training points.
    The k-NN density estimate is inversely proportional to the volume of this
    ball, so the score grows with the (log-)density.

    * :meth:`density` returns :math:`\\sigma(-\\log d_{(k)})`; and
    * :meth:`threshold_statistic` returns the raw score using ``k + 1``.
    """

    def __init__(self, k: int = 10):
        self.k = k

    def fit(self, X):
        self.X_ = np.asarray(X, dtype=float)
        return self

    def score(self, X, k: int | None = None) -> np.ndarray:
        """Return :math:`-\\log d_{(k)}` for every row of ``X``."""
        k = self.k if k is None else k
        distances = np.sort(cdist(np.atleast_2d(X), self.X_), axis=1)
        with np.errstate(divide="ignore"):
            return -np.log(distances[:, k])

    def density(self, X):
        return 1 / (1 + np.exp(-self.score(X)))

    def threshold_statistic(self, X):
        return self.score(X, self.k + 1)

    def __repr__(self) -> str:
        return f"KNNDensity(k={self.k})"
