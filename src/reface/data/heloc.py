"""FICO HELOC loaders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalogue import verify
from .table import Table, read_csv, to_int

__all__ = ["Heloc", "load_heloc", "heloc_subsample"]


@dataclass
class Heloc:
    """Encoded HELOC data.

    ``X``/``y`` are the model inputs and labels (``Good`` = 1, ``Bad`` = 0),
    ``columns`` the feature names, ``frame`` the raw data
    (``RiskPerformance`` and the 23 integer features, ``object`` dtype)
    and ``means``/``scales`` the mean and standard deviation of every
    standardised feature;
    ``X[:, columns.index(name)] * scales[name] + means[name]`` undoes the
    standardisation.
    """

    X: np.ndarray
    y: np.ndarray
    columns: list[str]
    frame: Table
    means: dict[str, float]
    scales: dict[str, float]


def load_heloc(path=None, variant: str = "special_values", scale: bool = True) -> Heloc:
    """Load the HELOC data.

    Parameters
    ----------
    variant
        ``"standardised"``: every feature is standardised.
        ``"special_values"``: for every feature with negative *special values*
        (-7, -8, -9: "no record", "no usable trades", ...) one indicator column
        per special value is inserted and the feature is standardised with
        the mean and standard deviation of its valid values, its special
        values becoming 0 (the mean);
        indicator columns are left unscaled.
    scale
        ``False`` keeps the original feature values
        (special values are still replaced by the mean of the valid values).
    """
    path = verify("heloc_data") if path is None else path
    header, records = read_csv(path)
    target = np.array([record[0] for record in records])
    features = {
        name: to_int([record[i] for record in records]) for i, name in enumerate(header) if i > 0
    }
    if any(values is None for values in features.values()):
        raise ValueError("The HELOC features must be integers.")
    frame = np.empty((len(records), len(header)), dtype=object)
    frame[:, 0] = target
    for i, values in enumerate(features.values(), start=1):
        frame[:, i] = values.tolist()
    frame = Table(frame, list(header), np.arange(len(records)))
    y = (target == "Good").astype(int)
    if variant not in ("standardised", "special_values"):
        raise ValueError("variant must be 'standardised' or 'special_values'.")
    names, encoded, means, scales = [], {}, {}, {}
    for column, values in features.items():
        names.append(column)
        values = values.astype(float)
        valid = np.ones(len(values), dtype=bool)
        if variant == "special_values":
            # Indicator columns (``<feature>_<special value>``) follow the feature.
            for special in np.unique(values[values < 0]):
                name = f"{column}_{int(special)}"
                names.append(name)
                encoded[name] = (values == special) * 1.0
            valid = values >= 0
        mean = float(values[valid].mean())
        values[~valid] = mean
        if scale:
            means[column] = mean
            scales[column] = float(values[valid].std()) or 1.0
            values = (values - mean) / scales[column]
        encoded[column] = values
    X = np.column_stack([encoded[name] for name in names])
    return Heloc(X, y, names, frame, means, scales)


def heloc_subsample(n_rows: int, size: int = 1000, seed: int = 123) -> np.ndarray:
    """Indices of ``size`` rows drawn at random (without replacement) from ``n_rows``."""
    return np.random.default_rng(seed).choice(n_rows, size, replace=False)
