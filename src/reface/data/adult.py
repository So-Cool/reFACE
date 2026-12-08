"""UCI Adult loader."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalogue import verify
from .table import Table, read_csv, to_int

__all__ = ["Adult", "load_adult", "ADULT_COLUMNS"]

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
_RELATIONSHIP = ["Unmarried", "Wife", "Husband", "Not-in-family", "Own-child", "Other-relative"]
_RACE = ["White", "Amer-Indian-Eskimo", "Asian-Pac-Islander", "Black", "Other"]
_EMPLOYMENT = ["govt", "private", "self_employed", "without_pay"]


def _employment(workclass: str) -> str:
    if workclass in ("Federal-gov", "Local-gov", "State-gov"):
        return "govt"
    if workclass == "Private":
        return "private"
    if workclass in ("Self-emp-inc", "Self-emp-not-inc"):
        return "self_employed"
    return "without_pay"


def _one_hot(name: str, values: list[str], categories: list[str]) -> dict[str, np.ndarray]:
    values = np.array(values)
    unknown = set(values.tolist()) - set(categories)
    if unknown:
        raise ValueError(f"Unknown {name} values in the Adult data: {sorted(unknown)}.")
    return {f"{name}={category}": (values == category).astype(int) for category in categories}


#: Numerical attributes, standardised by :func:`load_adult`.
_NUMERICAL = ("age", "education-num", "hours-per-week")


@dataclass
class Adult:
    """Encoded Adult data.

    Attributes
    ----------
    X
        Encoded features (see :func:`load_adult`).
    y
        Labels (``salary``: ``<=50K`` = 0, ``>50K`` = 1).
    columns
        Names of the encoded features (columns of ``X``).
    frame
        The attributes before encoding and ``salary`` (``object`` dtype),
        one row per row of ``X``;
        ``frame.rows`` holds the row numbers in ``adult.data``.
    means, scales
        Mean and standard deviation of every standardised feature.
    """

    X: np.ndarray
    y: np.ndarray
    columns: list[str]
    frame: Table
    means: dict[str, float]
    scales: dict[str, float]


def load_adult(path=None, scale: bool = True) -> Adult:
    """Load and encode the Adult data.

    Steps:
    drop rows with missing ``country``/``workclass``/``occupation``;
    map the target ``salary`` to ``1`` for ``>50K`` and ``0`` for ``<=50K``;
    standardise ``age``, ``education-num`` and ``hours-per-week``
    (unless ``scale=False``);
    binarise ``sex`` (male = 1), ``country`` (US = 1), ``marital-status``
    (single = 1), ``capital-gain`` and ``capital-loss`` (non-zero = 1);
    derive ``employment_type`` (``govt``, ``private``, ``self_employed`` or
    ``without_pay``) from ``workclass``;
    one-hot encode ``relationship``, ``race`` and ``employment_type``
    (columns ``"<attribute>=<category>"``); and
    drop ``workclass``, ``education``, ``occupation`` and ``fnlwgt``.
    The result has 30,162 rows and 23 features.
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
    raw["employment_type"] = [_employment(v) for v in raw["workclass"]]

    encoded = {
        "age": to_int(raw["age"]),
        "education-num": to_int(raw["education-num"]),
        "marital-status": np.array(
            [1 if v in _SINGLE else 0 if v in _COUPLE else -1 for v in raw["marital-status"]]
        ),
        **_one_hot("relationship", raw["relationship"], _RELATIONSHIP),
        **_one_hot("race", raw["race"], _RACE),
        "sex": np.array([{"Male": 1, "Female": 0}[v] for v in raw["sex"]]),
        "capital-gain": (to_int(raw["capital-gain"]) > 0).astype(int),
        "capital-loss": (to_int(raw["capital-loss"]) > 0).astype(int),
        "hours-per-week": to_int(raw["hours-per-week"]),
        "country": np.array([1 if v == "United-States" else 0 for v in raw["country"]]),
        **_one_hot("employment_type", raw["employment_type"], _EMPLOYMENT),
    }
    if (encoded["marital-status"] < 0).any():
        raise ValueError("Unknown marital status in the Adult data.")
    features = {name: values.astype(float) for name, values in encoded.items()}
    means, scales = {}, {}
    if scale:
        for name in _NUMERICAL:
            means[name], scales[name] = (
                float(features[name].mean()),
                float(features[name].std()) or 1.0,
            )
            features[name] = (features[name] - means[name]) / scales[name]
    y = np.array([{"<=50K": 0, ">50K": 1}[v] for v in raw["salary"]])

    frame_columns = [
        "age",
        "education-num",
        "marital-status",
        "relationship",
        "race",
        "sex",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "country",
        "employment_type",
        "salary",
    ]
    frame = np.empty((len(y), len(frame_columns)), dtype=object)
    for i, name in enumerate(frame_columns):
        values = raw[name]
        numbers = to_int(values)
        frame[:, i] = values if numbers is None else numbers.tolist()
    return Adult(
        np.column_stack(list(features.values())),
        y,
        list(features),
        Table(frame, frame_columns, np.flatnonzero(keep)),
        means,
        scales,
    )
