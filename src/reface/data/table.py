"""A minimal table of NumPy values and a CSV reader."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["Table", "read_csv", "to_int"]


@dataclass
class Table:
    """A 2-D array with named columns and the row numbers of its source.

    Attributes
    ----------
    values
        The data, one row per record (numeric or ``object`` dtype).
    columns
        The column names.
    rows
        The 0-based number of every row in the source file (header excluded);
        rows that were dropped while loading leave gaps.
    """

    values: np.ndarray
    columns: list[str]
    rows: np.ndarray

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or self.values.shape[1] != len(self.columns):
            raise ValueError(
                f"values of shape {self.values.shape} do not match {len(self.columns)} columns."
            )
        if len(self.rows) != self.values.shape[0]:
            raise ValueError(f"{len(self.rows)} row numbers for {self.values.shape[0]} rows.")

    @property
    def shape(self) -> tuple[int, int]:
        """The number of rows and columns."""
        return self.values.shape

    def __len__(self) -> int:
        return self.values.shape[0]

    def __getitem__(self, column: str) -> np.ndarray:
        """The values of a column."""
        if column not in self.columns:
            raise KeyError(f"Unknown column: {column!r}.")
        return self.values[:, self.columns.index(column)]

    def drop(self, *columns: str) -> Table:
        """A copy without the given columns."""
        unknown = set(columns) - set(self.columns)
        if unknown:
            raise KeyError(f"Unknown columns: {sorted(unknown)}.")
        keep = [i for i, name in enumerate(self.columns) if name not in columns]
        return Table(self.values[:, keep], [self.columns[i] for i in keep], self.rows.copy())

    def select(self, rows: Sequence[int] | np.ndarray) -> Table:
        """A copy with the given rows (positions in this table)."""
        rows = np.asarray(rows)
        return Table(self.values[rows], list(self.columns), self.rows[rows])


def read_csv(
    path: str | Path, delimiter: str = ",", header: bool = True
) -> tuple[list[str], list[list[str]]]:
    """Read a delimited text file; return the header and the rows as strings.

    Blank lines are skipped.
    Without a header, the first element is an empty list.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        records = [row for row in csv.reader(handle, delimiter=delimiter) if row]
    if not header:
        return [], records
    return records[0], records[1:]


def to_int(values: Sequence[str]) -> np.ndarray | None:
    """The values as 64-bit integers, or ``None`` if any is not an integer."""
    try:
        return np.array([int(value) for value in values], dtype=np.int64)
    except ValueError:
        return None
