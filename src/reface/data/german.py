"""German credit loaders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .catalogue import verify

__all__ = ["GermanCredit", "load_german_credit", "load_german_uci", "GERMAN_UCI_COLUMNS"]


@dataclass
class GermanCredit:
    """Encoded German credit data.

    Attributes
    ----------
    X
        Feature matrix (``Age, Sex, Job, Housing, Saving accounts, Checking
        account, Credit amount, Duration, Purpose``).
    y
        Labels (``Risk``).
    columns
        Column names of the encoded frame (features and ``Risk``).
    frame
        The encoded frame including ``Risk``.
    encoders, scalers
        Fitted ``LabelEncoder``/``StandardScaler`` per column, for decoding.
    """

    X: np.ndarray
    y: np.ndarray
    columns: pd.Index
    frame: pd.DataFrame
    encoders: dict
    scalers: dict


def load_german_credit(
    path=None, scale: bool = True, scale_labels: bool = False
) -> GermanCredit:
    """Load the German credit data.

    ``german_credit_data.csv`` is built from UCI's ``german.data``
    (see :func:`reface.data.catalogue.german_from_uci`).

    Missing values become the category ``'na'``;
    text columns are label encoded.
    With ``scale=True`` every integer column except ``Job`` is standardised.
    (Because the label encoding happens first,
    this *also* standardises the encoded categorical columns.)

    Parameters
    ----------
    scale
        ``False`` returns the label-encoded data without standardisation.
    scale_labels
        When ``True``, also standardise the encoded target ``Risk`` and then
        cast it to ``int``, turning the labels into ``{-1, 0}`` (bad, good);
        When ``False, ``Risk`` is never scaled (bad = 0, good = 1).
    """
    path = verify("german_credit") if path is None else path
    df = pd.read_csv(path)
    df = df.drop(columns=df.columns[0])
    df = df.astype({c: object for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])})
    df = df.fillna("na")
    encoders, scalers = {}, {}
    for column in df.columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            encoder = LabelEncoder()
            df[column] = encoder.fit_transform(df[column].astype(str)).astype(np.int64)
            encoders[column] = encoder
        if scale and df[column].dtype == np.int64:
            if column == "Job" or (column == "Risk" and not scale_labels):
                continue
            scaler = StandardScaler()
            df[column] = scaler.fit_transform(df[column].to_numpy().reshape(-1, 1)).ravel()
            scalers[column] = scaler
    y = df["Risk"].to_numpy().astype(int)
    X = df.drop(columns=["Risk"]).to_numpy().astype(float)
    return GermanCredit(X, y, df.columns, df, encoders, scalers)


#: Attribute names of ``german.data`` (UCI documentation).
GERMAN_UCI_COLUMNS = [
    "checking_status",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_commitment",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
    "class",
]


def load_german_uci(path=None) -> pd.DataFrame:
    """Load the raw UCI ``german.data`` (space separated, symbolic codes).

    ``class`` is 1 (good) or 2 (bad).
    """
    path = verify("german_uci") if path is None else path
    return pd.read_csv(path, sep=" ", header=None, names=GERMAN_UCI_COLUMNS)
