"""FICO HELOC loaders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from .catalogue import verify
from .table import Table, read_csv, to_int

__all__ = ["Heloc", "load_heloc", "heloc_subsample"]


@dataclass
class Heloc:
    """Encoded HELOC data.

    ``X``/``y`` are the model inputs and labels (``Good`` = 1, ``Bad`` = 0),
    ``columns`` the feature names, ``frame`` the raw data
    (``RiskPerformance`` and the 23 integer features, ``object`` dtype)
    and ``scalers`` the fitted per-column scalers.
    """

    X: np.ndarray
    y: np.ndarray
    columns: list[str]
    frame: Table
    scalers: dict


def load_heloc(path=None, variant: str = "special_values") -> Heloc:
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
    if variant == "standardised":
        scalers = {}
        columns = []
        for column, values in features.items():
            scaler = StandardScaler()
            columns.append(scaler.fit_transform(values.reshape(-1, 1).astype(float)).ravel())
            scalers[column] = scaler
        return Heloc(np.column_stack(columns), y, list(features), frame, scalers)
    if variant == "special_values":
        names, encoded, scalers = _encode_special_values(features)
        X = np.column_stack([encoded[name] for name in names])
        return Heloc(X, y, names, frame, scalers)
    raise ValueError("variant must be 'standardised' or 'special_values'.")


def _encode_special_values(
    features: dict[str, np.ndarray],
) -> tuple[list[str], dict[str, np.ndarray], dict]:
    """Add indicator columns for the special values and standardise the features.

    The indicator columns of a feature (``<feature>_<special value>``) follow
    the feature.
    Every feature is standardised with the mean and standard deviation of its
    valid (non-negative) values;
    its special values become 0, i.e., the mean of the valid values.
    """
    names = []
    encoded = {}
    scalers = {}
    for column, values in features.items():
        names.append(column)
        values = values.astype(float)
        specials = np.unique(values[values < 0])
        for special in specials:
            name = f"{column}_{int(special)}"
            names.append(name)
            encoded[name] = (values == special) * 1.0
        valid = values >= 0
        scaler = StandardScaler().fit(values[valid].reshape(-1, 1))
        standardised = scaler.transform(values.reshape(-1, 1)).ravel()
        standardised[~valid] = 0.0
        encoded[column] = standardised
        scalers[column] = scaler
    return names, encoded, scalers


def heloc_subsample(n_rows: int, size: int = 1000, seed: int = 123) -> np.ndarray:
    """Indices of ``size`` rows drawn at random (without replacement) from ``n_rows``."""
    return np.random.default_rng(seed).choice(n_rows, size, replace=False)
