"""Matching class labels with the columns of ``predict_proba``."""

from __future__ import annotations

import numpy as np

__all__ = ["model_classes", "label_columns"]


def model_classes(model, n_columns: int) -> np.ndarray:
    """The class labels of ``predict_proba``'s columns.

    These are the model's ``classes_``;
    without them, the labels are assumed to be ``0, 1, ..., n_columns - 1``.
    """
    classes = np.asarray(getattr(model, "classes_", np.arange(n_columns)))
    if len(classes) != n_columns:
        raise ValueError(
            f"The model has {len(classes)} classes but predict_proba returns {n_columns} columns."
        )
    return classes


def label_columns(classes: np.ndarray, labels) -> np.ndarray:
    """The ``predict_proba`` columns of class labels."""
    index = {label: column for column, label in enumerate(np.asarray(classes).tolist())}
    labels = np.asarray(labels).tolist()
    labels = labels if isinstance(labels, list) else [labels]
    unknown = sorted({label for label in labels if label not in index}, key=str)
    if unknown:
        raise ValueError(f"Unknown class labels {unknown}; the model's classes are {list(index)}.")
    return np.array([index[label] for label in labels], dtype=int)
