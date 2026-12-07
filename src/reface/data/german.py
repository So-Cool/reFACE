"""German credit loaders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .catalogue import verify
from .table import Table, read_csv, to_int

__all__ = ["GermanCredit", "load_german_credit", "load_german_uci", "GERMAN_UCI_COLUMNS"]

#: Strings read as missing values.
_MISSING = {
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
}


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
        Column names of the encoded table (features and ``Risk``).
    frame
        The encoded table including ``Risk``.
    encoders, scalers
        Fitted ``LabelEncoder``/``StandardScaler`` per column, for decoding.
    """

    X: np.ndarray
    y: np.ndarray
    columns: list[str]
    frame: Table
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
    header, records = read_csv(path)
    columns = header[1:]  # the first column is the row index
    encoded: dict[str, np.ndarray] = {}
    encoders, scalers = {}, {}
    for i, column in enumerate(columns, start=1):
        raw = [record[i] for record in records]
        values = None if any(value in _MISSING for value in raw) else to_int(raw)
        if values is None:  # a text column
            encoder = LabelEncoder()
            labels = np.array(["na" if value in _MISSING else value for value in raw])
            values = encoder.fit_transform(labels).astype(np.int64)
            encoders[column] = encoder
        if scale and column != "Job" and (column != "Risk" or scale_labels):
            scaler = StandardScaler()
            values = scaler.fit_transform(values.reshape(-1, 1)).ravel()
            scalers[column] = scaler
        encoded[column] = values
    y = encoded["Risk"].astype(int)
    X = np.column_stack([encoded[c] for c in columns if c != "Risk"]).astype(float)
    frame = Table(np.column_stack(list(encoded.values())), columns, np.arange(len(records)))
    return GermanCredit(X, y, columns, frame, encoders, scalers)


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


def load_german_uci(path=None) -> Table:
    """Load the raw UCI ``german.data`` (space separated, symbolic codes).

    Numeric attributes are converted to integers;
    the table has ``object`` dtype.
    ``class`` is 1 (good) or 2 (bad).
    """
    path = verify("german_uci") if path is None else path
    _, records = read_csv(path, delimiter=" ", header=False)
    values = np.empty((len(records), len(GERMAN_UCI_COLUMNS)), dtype=object)
    for i in range(len(GERMAN_UCI_COLUMNS)):
        raw = [record[i] for record in records]
        numbers = to_int(raw)
        values[:, i] = raw if numbers is None else numbers.tolist()
    return Table(values, list(GERMAN_UCI_COLUMNS), np.arange(len(records)))
