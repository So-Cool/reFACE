"""Synthetic data sets."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

__all__ = [
    "TOY_SUBJECT",
    "TOY_TARGETS",
    "make_toy1_data",
    "make_toy2_data",
    "make_two_moons_data",
    "make_gradient_data",
]

#: The explained instance.
TOY_SUBJECT = np.array([0.20, 7.25])

#: Four hand-picked counterfactuals: A, B, C and D.
TOY_TARGETS = {
    "A": np.array([1.50, 6.57]),
    "B": TOY_SUBJECT + 2 * (np.array([1.50, 6.57]) - TOY_SUBJECT),
    "C": np.array([3.00, 7.80]),
    "D": np.array([1.43, -0.12]),
}


def _three_groups(t: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A vertical band (class 1), a horizontal band and a blob (class 0)."""
    band1 = np.column_stack([rng.normal(0, 0.40, 100 * t), rng.uniform(-0.50, 9.50, 100 * t)])
    band0 = np.column_stack([rng.uniform(-0.50, 5.50, 100 * t), rng.normal(0, 0.50, 100 * t)])
    blob = rng.multivariate_normal([3.50, 8.00], 0.50 * np.identity(2), 50 * t)
    X = np.concatenate((band1, band0, blob))
    y = np.concatenate((np.ones(100 * t), np.zeros(150 * t)))
    return X, y.astype(int)


def make_toy1_data(seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """First toy data set: the bands and blob of :func:`make_toy2_data` with 250 points."""
    return _three_groups(1, np.random.default_rng(seed))


def make_toy2_data(
    scale: int = 2, seed: int | None = 123, add_subject: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Second toy data set.

    A vertical band of class 1 (``100 * scale`` points), a horizontal band of
    class 0 (``100 * scale``) and a Gaussian blob of class 0 (``50 * scale``),
    followed by :data:`TOY_SUBJECT` with label 1 when ``add_subject``.
    ``seed=None`` draws a different data set every time.
    """
    X, y = _three_groups(scale, np.random.default_rng(seed))
    if add_subject:
        X = np.concatenate((X, TOY_SUBJECT.reshape(1, -1)))
        y = np.concatenate((y, [1]))
    return X, y


def make_two_moons_data(seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """Standardised two moons (200 points) plus three class-1 points."""
    X, y = make_moons(n_samples=200, noise=0.080, random_state=seed)
    X = StandardScaler().fit_transform(X)
    X = np.concatenate((X, np.array([[1.70, 0.45], [-0.55, 0.55], [0.50, 0.40]])))
    y = np.concatenate((y, np.array([1, 1, 1])))
    return X, y.astype(int)


def make_gradient_data(shift=(0.0, 1.0), seed: int = 99) -> tuple[np.ndarray, np.ndarray]:
    """Data set for the experimental gradient explainer with 750 points.

    The class-0 band starts at ``shift[1]`` on the first axis and lies at
    height 0.5;
    the blob is moved by ``shift[0]`` along the first axis.
    """
    rng = np.random.default_rng(seed)
    shift0, shift1 = shift
    n1, n2, n3 = 300, 300, 150
    band1 = np.column_stack([rng.normal(0, 0.40, n1), rng.uniform(-0.50, 9.50, n1)])
    band0 = np.column_stack([rng.uniform(shift1, shift1 + 6, n2), rng.normal(0.50, 0.50, n2)])
    blob = rng.multivariate_normal([3.50 + shift0, 8.00], 0.50 * np.identity(2), n3)
    X = np.concatenate((band1, band0, blob))
    y = np.concatenate((np.ones(n1), np.zeros(n2 + n3)))
    return X, y.astype(int)
