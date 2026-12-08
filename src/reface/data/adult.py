"""UCI Adult loader."""

from __future__ import annotations

import numpy as np

from .catalogue import verify
from .table import Table, read_csv, to_int

__all__ = ["load_adult", "ADULT_COLUMNS"]

#: Attribute names of ``adult.data`` (UCI documentation).
ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "country",
    "salary",
]
_MISSING = "?"
_SINGLE = ("Divorced", "Married-spouse-absent", "Never-married", "Separated", "Widowed")
_COUPLE = ("Married-AF-spouse", "Married-civ-spouse")
_RELATIONSHIP = {
    "Unmarried": 0,
    "Wife": 1,
    "Husband": 2,
    "Not-in-family": 3,
    "Own-child": 4,
    "Other-relative": 5,
}
_RACE = {"White": 0, "Amer-Indian-Eskimo": 1, "Asian-Pac-Islander": 2, "Black": 3, "Other": 4}


def _employment(workclass: str) -> int:
    if workclass in ("Federal-gov", "Local-gov", "State-gov"):
        return 0  # govt
    if workclass == "Private":
        return 1  # private
    if workclass in ("Self-emp-inc", "Self-emp-not-inc"):
        return 2  # self_employed
    return 3  # without_pay


def load_adult(path=None) -> Table:
    """Load and encode the Adult data.

    Steps:
    map the target ``salary`` to ``1`` for ``>50K`` and ``0`` for ``<=50K``;
    encode ``sex``;
    drop rows with missing ``country``/``workclass``/``occupation``;
    binarise ``country`` (US = 1), ``marital-status`` (Single = 1),
    ``capital-gain`` and ``capital-loss``;
    integer-code ``relationship`` and ``race``;
    derive ``employment_type`` from ``workclass``; and
    drop ``workclass``, ``education``, ``occupation`` and ``fnlwgt``.

    Returns
    -------
    Table
        Integer values (30,162 rows) of ``age, education-num, marital-status,
        relationship, race, sex, capital-gain, capital-loss, hours-per-week,
        country, salary, employment_type``;
        ``rows`` holds the row numbers in ``adult.data``.
    """
    path = verify("adult") if path is None else path
    _, records = read_csv(path, header=False)
    raw = {name: [record[i].strip() for record in records] for i, name in enumerate(ADULT_COLUMNS)}
    keep = np.array(
        [
            all(raw[column][i] != _MISSING for column in ("country", "workclass", "occupation"))
            for i in range(len(records))
        ]
    )
    raw = {
        name: [value for value, kept in zip(values, keep, strict=True) if kept]
        for name, values in raw.items()
    }

    encoded = {
        "age": to_int(raw["age"]),
        "education-num": to_int(raw["education-num"]),
        "marital-status": np.array(
            [1 if v in _SINGLE else 0 if v in _COUPLE else -1 for v in raw["marital-status"]]
        ),
        "relationship": np.array([_RELATIONSHIP[v] for v in raw["relationship"]]),
        "race": np.array([_RACE[v] for v in raw["race"]]),
        "sex": np.array([{"Male": 1, "Female": 0}[v] for v in raw["sex"]]),
        "capital-gain": (to_int(raw["capital-gain"]) > 0).astype(int),
        "capital-loss": (to_int(raw["capital-loss"]) > 0).astype(int),
        "hours-per-week": to_int(raw["hours-per-week"]),
        "country": np.array([1 if v == "United-States" else 0 for v in raw["country"]]),
        "salary": np.array([{"<=50K": 0, ">50K": 1}[v] for v in raw["salary"]]),
        "employment_type": np.array([_employment(v) for v in raw["workclass"]]),
    }
    if (encoded["marital-status"] < 0).any():
        raise ValueError("Unknown marital status in the Adult data.")
    values = np.column_stack(list(encoded.values())).astype(np.int64)
    return Table(values, list(encoded), np.flatnonzero(keep))
