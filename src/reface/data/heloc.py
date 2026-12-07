"""FICO HELOC loaders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .catalogue import verify

__all__ = ["Heloc", "load_heloc", "heloc_subsample"]


@dataclass
class Heloc:
    """Encoded HELOC data.

    ``X``/``y`` are the model inputs and labels (``Good`` = 1, ``Bad`` = 0),
    ``columns`` the feature names, ``frame`` the raw data and ``scalers`` the
    fitted per-column scalers.
    """

    X: np.ndarray
    y: np.ndarray
    columns: list[str]
    frame: pd.DataFrame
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
    frame = pd.read_csv(path, delimiter=",")
    y = (frame["RiskPerformance"] == "Good").to_numpy().astype(int)
    if variant == "standardised":
        X = frame.drop(columns=["RiskPerformance"]).copy()
        scalers = {}
        for column in X.columns:
            scaler = StandardScaler()
            X[column] = scaler.fit_transform(X[[column]].to_numpy()).ravel()
            scalers[column] = scaler
        return Heloc(X.to_numpy().astype(float), y, list(X.columns), frame, scalers)
    if variant == "special_values":
        encoded, scalers = _encode_special_values(frame[frame.columns[1:]])
        return Heloc(encoded.to_numpy().astype(float), y, list(encoded.columns), frame, scalers)
    raise ValueError("variant must be 'standardised' or 'special_values'.")


def _encode_special_values(inputs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    encoded = inputs.copy().astype(float)
    scalers = {}
    for position, column in enumerate(inputs.columns):
        values = inputs[column].to_numpy()
        if values.min() < 0:
            negatives = np.unique(values[values < 0])
            for offset, special in enumerate(negatives, start=1):
                name = f"{column}_{special}"
                encoded.insert(loc=position + offset, column=name, value=(values == special) * 1.0)
            encoded.loc[values < 0, column] = 0.0
        scaler = StandardScaler()
        encoded[column] = scaler.fit_transform(encoded[[column]].to_numpy()).ravel()
        scalers[column] = scaler
    return encoded, scalers


def heloc_subsample(n_rows: int, size: int = 1000, seed: int = 123) -> np.ndarray:
    """Row indices of the subsample.
    """
    state = np.random.RandomState(seed)
    return state.choice(n_rows, size, replace=False)
