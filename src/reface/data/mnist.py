"""MNIST loaders."""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .catalogue import verify

__all__ = ["MnistSubset", "read_idx", "load_mnist_train", "load_mnist_subset"]

#: IDX data-type codes (third byte of the magic number) and their NumPy types.
_IDX_TYPES = {
    0x08: np.dtype(np.uint8),
    0x09: np.dtype(np.int8),
    0x0B: np.dtype(">i2"),
    0x0C: np.dtype(">i4"),
    0x0D: np.dtype(">f4"),
    0x0E: np.dtype(">f8"),
}


def read_idx(path: str | Path) -> np.ndarray:
    """Read an IDX file (optionally gzip-compressed, by its ``.gz`` suffix).

    The IDX format starts with a magic number (two zero bytes, a data-type
    code and the number of dimensions), followed by the size of every
    dimension as a big-endian 32-bit integer and the data in row-major order.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        payload = handle.read()
    if len(payload) < 4 or payload[:2] != b"\x00\x00" or payload[2] not in _IDX_TYPES:
        raise ValueError(f"{path} is not an IDX file.")
    dtype, ndim = _IDX_TYPES[payload[2]], payload[3]
    shape = tuple(int(n) for n in np.frombuffer(payload, ">u4", count=ndim, offset=4))
    data = np.frombuffer(payload, dtype, offset=4 + 4 * ndim)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"{path} holds {data.size} values; its header announces {shape}.")
    return data.reshape(shape)


def load_mnist_train(images_path=None, labels_path=None) -> tuple[np.ndarray, np.ndarray]:
    """Load the official MNIST training set; return raw pixels ``(60000, 784)`` and labels.

    Pixels (0-255) and labels are returned as floats.
    The rows are in the official MNIST order.
    """
    images_path = verify("mnist_train_images") if images_path is None else images_path
    labels_path = verify("mnist_train_labels") if labels_path is None else labels_path
    images, labels = read_idx(images_path), read_idx(labels_path)
    if images.shape[0] != labels.shape[0]:
        raise ValueError(f"{images.shape[0]} images but {labels.shape[0]} labels.")
    return images.reshape(images.shape[0], -1).astype(float), labels.astype(float)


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
    order: str = "set",
    images_path=None,
    labels_path=None,
) -> MnistSubset:
    """The first ``n_per_digit`` scaled images of two digits.

    Pixels are mapped to ``0.99 / 255 * pixel + 0.01``.

    Parameters
    ----------
    order
        ``"set"`` (default) orders rows as CPython iterates over the set of
        their row numbers in the MNIST training set
        (deterministic, but neither sorted nor grouped by digit);
        ``"sorted"`` orders rows as in the MNIST training set.
    images_path, labels_path
        IDX files to read instead of the catalogued ones.
    """
    pixels, labels = load_mnist_train(images_path, labels_path)
    images = pixels * (0.99 / 255) + 0.01
    first = np.flatnonzero(labels == digits[0])[:n_per_digit]
    second = np.flatnonzero(labels == digits[1])[:n_per_digit]
    if order == "set":
        rows = np.array(list({int(i) for i in first}.union({int(i) for i in second})))
    elif order == "sorted":
        rows = np.sort(np.concatenate([first, second]))
    else:
        raise ValueError("order must be 'set' or 'sorted'.")
    y = (labels[rows] == digits[1]).astype(int)
    return MnistSubset(images[rows], y, tuple(digits), rows)
