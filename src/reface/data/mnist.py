"""MNIST loaders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .catalogue import verify

__all__ = ["MnistSubset", "load_mnist_train", "load_mnist_subset"]


def load_mnist_train(path=None) -> tuple[np.ndarray, np.ndarray]:
    """Load ``mnist_train.csv``; return raw pixels ``(60000, 784)`` and labels.

    The rows are in the official MNIST order
    (the first 50,000 equal the training part of Nielsen's ``mnist.pkl.gz``).
    The function handles the CSV file with and without its header.
    """
    path = verify("mnist_train") if path is None else path
    with open(path) as handle:
        first = handle.readline()
    header = 0 if first.startswith("label") else None
    data = pd.read_csv(path, header=header).to_numpy(dtype=float)
    return data[:, 1:], data[:, 0]


@dataclass
class MnistSubset:
    """A two-digit MNIST subset; ``y`` is 0 for ``digits[0]`` and 1 for ``digits[1]``."""

    X: np.ndarray
    y: np.ndarray
    digits: tuple[int, int]
    source_rows: np.ndarray

    def image(self, index: int) -> np.ndarray:
        """The ``28 x 28`` image of a row."""
        return self.X[index].reshape(28, 28)


def load_mnist_subset(
    digits: tuple[int, int] = (0, 8),
    n_per_digit: int = 1000,
    order: str = "default",
    path=None,
) -> MnistSubset:
    """The first ``n_per_digit`` scaled images of two digits.

    Pixels are mapped to ``0.99 / 255 * pixel + 0.01``.

    Parameters
    ----------
    order
        ``"default"`` orders rows based on the iteration order of a Python set
        of integers;
        ``"sorted"`` orders rows as in the CSV file.
    """
    pixels, labels = load_mnist_train(path)
    images = pixels * (0.99 / 255) + 0.01
    first = np.flatnonzero(labels == digits[0])[:n_per_digit]
    second = np.flatnonzero(labels == digits[1])[:n_per_digit]
    if order == "default":
        rows = np.array(list({int(i) for i in first}.union({int(i) for i in second})))
    elif order == "sorted":
        rows = np.sort(np.concatenate([first, second]))
    else:
        raise ValueError("order must be 'default' or 'sorted'.")
    y = (labels[rows] == digits[1]).astype(int)
    return MnistSubset(images[rows], y, tuple(digits), rows)
