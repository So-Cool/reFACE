"""Data: catalogue/download of data set files, loaders and synthetic generators.

Data sets are not part of the repository.
``python -m reface.data status`` lists the files, their state and where they
are obtained from;
``python -m reface.data fetch [KEY ...]`` downloads the data sets.
"""

from .adult import ADULT_COLUMNS, Adult, load_adult
from .catalogue import (
    FILES,
    GROUPS,
    ChecksumError,
    DataFile,
    MissingDataError,
    data_home,
    data_path,
    digest,
    fetch,
    project_root,
    resolve_keys,
    sha256,
    status,
    verify,
)
from .german import GERMAN_UCI_COLUMNS, GermanCredit, load_german_credit, load_german_uci
from .heloc import Heloc, heloc_subsample, load_heloc
from .mnist import MnistSubset, load_mnist_subset, load_mnist_train, read_idx
from .synthetic import (
    TOY_SUBJECT,
    TOY_TARGETS,
    make_gradient_data,
    make_toy2_data,
    make_two_moons_data,
)
from .table import Table, read_csv, to_int

__all__ = [
    "Table",
    "read_csv",
    "to_int",
    "FILES",
    "GROUPS",
    "DataFile",
    "MissingDataError",
    "ChecksumError",
    "data_home",
    "data_path",
    "project_root",
    "resolve_keys",
    "fetch",
    "verify",
    "status",
    "sha256",
    "digest",
    "Adult",
    "load_adult",
    "ADULT_COLUMNS",
    "GermanCredit",
    "load_german_credit",
    "load_german_uci",
    "GERMAN_UCI_COLUMNS",
    "Heloc",
    "load_heloc",
    "heloc_subsample",
    "MnistSubset",
    "load_mnist_train",
    "load_mnist_subset",
    "read_idx",
    "TOY_SUBJECT",
    "TOY_TARGETS",
    "make_toy2_data",
    "make_two_moons_data",
    "make_gradient_data",
]
