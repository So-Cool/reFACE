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
        per special value is inserted, the special values are replaced by 0 and
        the feature is standardised;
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
    """Insert indicator columns for the special values and standardise the features.

    The indicator columns of the feature at position ``p`` of the *original*.
    Features are inserted at positions ``p + 1, p + 2, ...`` of the growing
    list of columns;
    the column order therefore drifts after the first insertion.
    """
    names = list(features)
    encoded = {name: values.astype(float) for name, values in features.items()}
    scalers = {}
    for position, (column, values) in enumerate(features.items()):
        if values.min() < 0:
            for offset, special in enumerate(np.unique(values[values < 0]), start=1):
                name = f"{column}_{special}"
                names.insert(position + offset, name)
                encoded[name] = (values == special) * 1.0
            encoded[column][values < 0] = 0.0
        scaler = StandardScaler()
        encoded[column] = scaler.fit_transform(encoded[column].reshape(-1, 1)).ravel()
        scalers[column] = scaler
    return names, encoded, scalers


def heloc_subsample(n_rows: int, size: int = 1000, seed: int = 123) -> np.ndarray:
    """Row indices of the subsample.
    """
    state = np.random.RandomState(seed)
    return state.choice(n_rows, size, replace=False)
