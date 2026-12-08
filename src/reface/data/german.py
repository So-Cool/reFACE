"""German credit loaders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalogue import verify
from .table import Table, read_csv, to_int

__all__ = ["GermanCredit", "load_german_credit", "load_german_uci", "GERMAN_UCI_COLUMNS"]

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

#: Attributes of the German credit data set:
#: name, ``german.data`` column and the meaning of its codes
#: (``None`` for numerical attributes).
_ATTRIBUTES: list[tuple[str, str, dict[str, str] | None]] = [
    ("Age", "age", None),
    (
        "Sex",
        "personal_status",
        {"A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female"},
    ),
    (
        "Job",
        "job",
        {
            "A171": "unskilled non-resident",
            "A172": "unskilled resident",
            "A173": "skilled",
            "A174": "highly skilled",
        },
    ),
    ("Housing", "housing", {"A151": "rent", "A152": "own", "A153": "free"}),
    (
        "Saving accounts",
        "savings_status",
        {
            "A61": "< 100 DM",
            "A62": "100-500 DM",
            "A63": "500-1000 DM",
            "A64": ">= 1000 DM",
            "A65": "unknown or none",
        },
    ),
    (
        "Checking account",
        "checking_status",
        {"A11": "< 0 DM", "A12": "0-200 DM", "A13": ">= 200 DM", "A14": "none"},
    ),
    ("Credit amount", "credit_amount", None),
    ("Duration", "duration", None),
    (
        "Purpose",
        "purpose",
        {
            "A40": "car (new)",
            "A41": "car (used)",
            "A42": "furniture/equipment",
            "A43": "radio/television",
            "A44": "domestic appliances",
            "A45": "repairs",
            "A46": "education",
            "A47": "vacation",
            "A48": "retraining",
            "A49": "business",
            "A410": "others",
        },
    ),
]

#: Ordinal attributes and the order of their categories.
_ORDINAL = {
    "Job": ["unskilled non-resident", "unskilled resident", "skilled", "highly skilled"],
}


@dataclass
class GermanCredit:
    """Encoded German credit data.

    Attributes
    ----------
    X
        Encoded features (see :func:`load_german_credit`).
    y
        Labels (``Risk``: bad = 0, good = 1).
    columns
        Names of the encoded features (columns of ``X``).
    frame
        The decoded attributes and ``Risk`` (``object`` dtype),
        one row per row of ``X``.
    means, scales
        Mean and standard deviation of every standardised feature;
        ``X[:, columns.index(name)] * scales[name] + means[name]`` undoes the
        standardisation.
    """

    X: np.ndarray
    y: np.ndarray
    columns: list[str]
    frame: Table
    means: dict[str, float]
    scales: dict[str, float]


def load_german_credit(path=None, scale: bool = True) -> GermanCredit:
    """Load the German credit data from UCI's ``german.data``.

    Nine attributes are used:
    ``Age, Sex, Job, Housing, Saving accounts, Checking account,
    Credit amount, Duration, Purpose``;
    ``Sex`` is derived from the personal status.
    The features are encoded as follows:

    * numerical attributes (``Age``, ``Credit amount``, ``Duration``) are
      standardised (unless ``scale=False``);
    * ``Job`` -- an ordinal attribute -- is coded 0 (unskilled non-resident)
      to 3 (highly skilled); and
    * the other categorical attributes are one-hot encoded, with one column
      ``"<attribute>=<category>"`` per category present in the data
      (``Saving accounts`` and ``Checking account`` have an *unknown or none*
      category, which does not fit their order).

    The target ``Risk`` is 1 for good and 0 for bad credit risk.
    """
    table = load_german_uci(path)
    frame_values, columns, features = [], [], []
    means, scales = {}, {}
    for name, source, codes in _ATTRIBUTES:
        raw = table[source]
        if codes is None:
            values = raw.astype(float)
            frame_values.append(raw)
            if scale:
                means[name], scales[name] = float(values.mean()), float(values.std()) or 1.0
                values = (values - means[name]) / scales[name]
            columns.append(name)
            features.append(values)
            continue
        decoded = np.array([codes[code] for code in raw], dtype=object)
        frame_values.append(decoded)
        if name in _ORDINAL:
            order = _ORDINAL[name]
            columns.append(name)
            features.append(np.array([order.index(value) for value in decoded], dtype=float))
        else:
            categories = [c for c in dict.fromkeys(codes.values()) if c in set(decoded)]
            for category in categories:
                columns.append(f"{name}={category}")
                features.append((decoded == category).astype(float))
    frame_columns = [name for name, _, _ in _ATTRIBUTES]
    y = (table["class"] == 1).astype(int)  # 1 = good, 2 = bad
    frame = Table(
        np.column_stack([*frame_values, np.where(y == 1, "good", "bad")]).astype(object),
        [*frame_columns, "Risk"],
        table.rows.copy(),
    )
    return GermanCredit(np.column_stack(features), y, columns, frame, means, scales)


def load_german_uci(path=None) -> Table:
    """Load the raw UCI ``german.data`` (space separated, symbolic codes).

    Numeric attributes are converted to integers;
    the table has ``object`` dtype.
    ``class`` is 1 (good) or 2 (bad).
    """
    path = verify("german") if path is None else path
    _, records = read_csv(path, delimiter=" ", header=False)
    values = np.empty((len(records), len(GERMAN_UCI_COLUMNS)), dtype=object)
    for i in range(len(GERMAN_UCI_COLUMNS)):
        raw = [record[i] for record in records]
        numbers = to_int(raw)
        values[:, i] = raw if numbers is None else numbers.tolist()
    return Table(values, list(GERMAN_UCI_COLUMNS), np.arange(len(records)))
