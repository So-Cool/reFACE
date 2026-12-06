"""UCI Adult loader."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .catalogue import verify

__all__ = ["load_adult"]


def load_adult(path=None) -> pd.DataFrame:
    """Load and encode the Adult data.

    Steps:
    map the target ``salary`` to ``1`` for ``<=50K`` and ``0`` for ``>50K``
    (note the inversion);
    encode ``sex``;
    drop rows with missing ``country``/``workclass``/``occupation``;
    binarise ``country`` (US = 1), ``marital-status`` (Single = 1),
    ``capital-gain`` and ``capital-loss``;
    integer-code ``relationship`` and ``race``;
    derive ``employment_type`` from ``workclass``; and
    drop ``workclass``, ``education``, ``occupation`` and ``fnlwgt``.
    """
    path = verify("adult") if path is None else path
    df = pd.read_csv(path, delimiter=",", dtype={"workclass": object})
    df = df.astype({c: object for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])})

    df["salary"] = df["salary"].map({" <=50K": 1, " >50K": 0}).astype(int)
    df["sex"] = df["sex"].map({" Male": 1, " Female": 0}).astype(int)
    for column in ("country", "workclass", "occupation"):
        df[column] = df[column].replace(" ?", np.nan)
    df = df.dropna(how="any").copy()

    df["country"] = np.where(df["country"] == " United-States", 1, 0).astype(int)
    single = [" Divorced", " Married-spouse-absent", " Never-married", " Separated", " Widowed"]
    couple = [" Married-AF-spouse", " Married-civ-spouse"]
    marital = df["marital-status"].replace(single, "Single").replace(couple, "Couple")
    df["marital-status"] = marital.map({"Couple": 0, "Single": 1})
    df["relationship"] = df["relationship"].map(
        {
            " Unmarried": 0,
            " Wife": 1,
            " Husband": 2,
            " Not-in-family": 3,
            " Own-child": 4,
            " Other-relative": 5,
        }
    )
    df["race"] = df["race"].map(
        {" White": 0, " Amer-Indian-Eskimo": 1, " Asian-Pac-Islander": 2, " Black": 3, " Other": 4}
    )

    def employment(workclass: str) -> int:
        if workclass in (" Federal-gov", " Local-gov", " State-gov"):
            return 0  # govt
        if workclass == " Private":
            return 1  # private
        if workclass in (" Self-emp-inc", " Self-emp-not-inc"):
            return 2  # self_employed
        return 3  # without_pay

    df["employment_type"] = df["workclass"].map(employment)
    df = df.drop(columns=["workclass", "education", "occupation"])
    df["capital-gain"] = (df["capital-gain"] > 0).astype(int)
    df["capital-loss"] = (df["capital-loss"] > 0).astype(int)
    df = df.drop(columns=["fnlwgt"])
    return df
