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


def _three_groups(t: int, rng) -> tuple[np.ndarray, np.ndarray]:
    t1 = 10 * rng.random_sample(100 * t) - 0.50
    t0 = rng.normal(0, 0.40, 100 * t)
    x1 = np.vstack((t0, t1)).T
    y1 = np.ones(100 * t)
    t1 = 6 * rng.random_sample(100 * t) - 0.50
    t0 = rng.normal(0, 0.50, 100 * t)
    x2 = np.vstack((t1, t0)).T
    y2 = np.zeros(100 * t)
    x3 = rng.multivariate_normal([3.50, 8.00], 0.50 * np.identity(2), 50 * t)
    y3 = np.zeros(50 * t)
    return np.concatenate((x1, x2, x3)), np.concatenate((y1, y2, y3))


def make_toy1_data(seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """First toy data set: 250 points, row 230 removed."""
    np.random.seed(seed)
    X, y = _three_groups(1, np.random)
    return np.delete(X, 230, axis=0), np.delete(y, 230).astype(int)


def make_toy2_data(
    scale: int = 2, seed: int | None = 123, add_subject: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Second toy data set.

    A vertical band of class 1 (``100 * scale`` points), a horizontal band of
    class 0 (``100 * scale``) and a Gaussian blob of class 0 (``50 * scale``),
    followed by :data:`TOY_SUBJECT` with label 1 when ``add_subject``.
    ``seed=None`` uses the current global random state.
    """
    if seed is not None:
        np.random.seed(seed)
    X, y = _three_groups(scale, np.random)
    if add_subject:
        X = np.concatenate((X, TOY_SUBJECT.reshape(1, -1)))
        y = np.concatenate((y, [1]))
    return X, y.astype(int)


def make_two_moons_data(seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """Standardised two moons plus three class-1 points."""
    np.random.seed(seed)
    X, y = make_moons(n_samples=200, noise=0.080)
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
    np.random.seed(seed)
    shift0, shift1 = shift
    n1, n2, n3 = 300, 300, 150
    t1 = 10 * np.random.random_sample(n1) - 0.50
    t0 = np.random.normal(0, 0.40, n1)
    x1 = np.vstack((t0, t1)).T
    t1 = 6 * np.random.random_sample(n2) + shift1
    t0 = np.random.normal(0.50, 0.50, n2)
    x2 = np.vstack((t1, t0)).T
    x3 = np.random.multivariate_normal([3.50, 8.00], 0.50 * np.identity(2), n3)
    x3 = x3 + np.array([shift0, 0])
    X = np.concatenate((x1, x2, x3))
    y = np.concatenate((np.ones(n1), np.zeros(n2), np.zeros(n3)))
    return X, y.astype(int)
