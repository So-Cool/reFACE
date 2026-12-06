"""Catalogue of data sets and tools to obtain and verify them.

Data sets are not distributed with reface.
Every file is identified by the SHA-256 checksum to guarantee reproducibility.

=====================  =================================  ======================================
Key                    File                               Downloaded from                       
=====================  =================================  ======================================
``adult``              ``adult.csv``                      UCI (converted)                       
``german_uci``         ``german.data``                    UCI                                   
``german_credit``      ``german_credit_data.csv``         UCI (converted)                       
``heloc``              ``heloc_dataset_v1.csv``           5teffen/FICO-xML-Challenge            
``heloc_dictionary``   ``heloc_data_dictionary-2.xlsx``   5teffen/FICO-xML-Challenge (optional) 
``mnist_train``        ``mnist_train.csv``                scikit-learn (converted)              
=====================  =================================  ======================================

Files live in ``<data home>/raw/``, where the data home is the ``REFACE_DATA``
environment variable or the ``data/`` folder in the repository root.
Use ``python -m reface.data status`` to see what is missing and how to get it;
use ``python -m reface.data fetch`` to download the data sets.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "DataFile",
    "FILES",
    "MissingDataError",
    "ChecksumError",
    "project_root",
    "data_home",
    "data_path",
    "sha256",
    "verify",
    "fetch",
    "status",
    "adult_from_uci",
]

_USER_AGENT = "reFACE (https://github.com/) data fetcher"


class MissingDataError(FileNotFoundError):
    """A data file is not available locally."""


class ChecksumError(ValueError):
    """A data file does not match the expected checksum."""


def adult_from_uci(raw: bytes) -> bytes:
    """Convert UCI's ``adult.data`` into ``adult.csv``."""
    header = (
        "age,workclass,fnlwgt,education,education-num,marital-status,occupation,"
        "relationship,race,sex,capital-gain,capital-loss,hours-per-week,country,salary"
    )

    def is_number(text: str) -> bool:
        try:
            float(text)
        except ValueError:
            return False
        return True

    lines = [header]
    for line in raw.decode("ascii").splitlines():
        if not line.strip():
            continue
        fields_ = [f.strip() for f in line.split(",")]
        lines.append(",".join(f if is_number(f) else " " + f for f in fields_))
    return ("\n".join(lines) + "\n").encode("ascii")


@dataclass(frozen=True)
class DataFile:
    """A data file used by the experiments."""

    key: str
    filename: str
    sha256: str
    description: str
    source: str  # "url"
    urls: tuple[str, ...] = ()
    zip_member: str | None = None
    convert: Callable[[bytes], bytes] | None = None
    homepage: str = ""
    instructions: str = ""
    used_by: tuple[str, ...] = field(default_factory=tuple)
    kaggle_dataset: str | None = None

    @property
    def path(self) -> Path:
        return data_path(self.filename)


FILES: dict[str, DataFile] = {
    f.key: f
    for f in [
        DataFile(
            key="adult",
            filename="adult.csv",
            sha256="99a6f1fc58e8ceb0abf2d2fbbbf6a694eebf648f542ac7af060f4e264d752410",
            description="UCI Adult (census income), training part, with a header row.",
            source="url",
            urls=(
                "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
                "https://archive.ics.uci.edu/static/public/2/adult.zip",
            ),
            zip_member="adult.data",
            convert=adult_from_uci,
            homepage="https://archive.ics.uci.edu/dataset/2/adult",
            used_by=("notebooks/post_paper/2019_adult_egraph.ipynb",),
        ),
        DataFile(
            key="german_uci",
            filename="german.data",
            sha256="b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871",
            description="UCI Statlog (German Credit Data), symbolic version.",
            source="url",
            urls=(
                "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
                "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
            ),
            zip_member="german.data",
            homepage="https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
            used_by=(),
        ),
        DataFile(
            key="german_credit",
            filename="german_credit_data.csv",
            sha256="42be3b82a2e5073bd5ca23bce1d1c31426b78f72d20cd892f3aacaa2ba30a075",
            description="German Credit Risk with the 'Risk' target.",
            source="kaggle",
            kaggle_dataset="kabure/german-credit-data-with-risk",
            homepage="https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk",
            instructions=(
                "Download 'german_credit_data.csv' from "
                "https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk "
                "(a free Kaggle account is required), unzip it if needed, and place it at "
                "{path}. Alternatively install the 'kaggle' extra, configure "
                "~/.kaggle/kaggle.json and run `python -m reface.data fetch german_credit`. "
                "Note: after processing, this data set is equivalent to the "
                "kabure/german-credit-data-with-risk Kaggle version."
            ),
            used_by=(
                "notebooks/post_paper/2019_german_credit_kde.ipynb",
                "notebooks/post_paper/2019_german_credit_knn.ipynb",
            ),
        ),
        DataFile(
            key="heloc",
            filename="heloc_dataset_v1.csv",
            sha256="3ac25654f80c5ce724e2a9528e3cf3bd3f9369e44b4a5f7723eff46c330c2dfb",
            description="FICO Home Equity Line of Credit (HELOC) dataset.",
            source="manual",
            homepage="https://community.fico.com/s/explainable-machine-learning-challenge",
            instructions=(
                "The HELOC data are distributed by FICO under a licence agreement. Request "
                "them on the FICO Explainable Machine Learning Challenge page "
                "(https://community.fico.com/s/explainable-machine-learning-challenge), then "
                "place 'heloc_dataset_v1.csv' at {path}."
            ),
            used_by=("notebooks/post_paper/2019_heloc_knn.ipynb",),
        ),
        DataFile(
            key="heloc_dictionary",
            filename="heloc_data_dictionary-2.xlsx",
            sha256="60887d67b108bfb0266e3bd32df011fe44847e3e6f12f7e1d6e735e4759c3770",
            description="Data dictionary of the HELOC dataset (optional, documentation only).",
            source="manual",
            homepage="https://community.fico.com/s/explainable-machine-learning-challenge",
            instructions=(
                "Optional. Obtained together with the HELOC data from FICO; place "
                "'heloc_data_dictionary-2.xlsx' at {path}."
            ),
        ),
        DataFile(
            key="mnist_train",
            filename="mnist_train.csv",
            sha256="06e64b0bf65de89c522348319ce5f63f43fb1cb40e1ce3c2ff43c1d3b8a0e14c",
            description="MNIST training set as CSV with a header row (Kaggle, oddrationale).",
            source="kaggle",
            kaggle_dataset="oddrationale/mnist-in-csv",
            homepage="https://www.kaggle.com/datasets/oddrationale/mnist-in-csv",
            instructions=(
                "Download 'mnist_train.csv' from "
                "https://www.kaggle.com/datasets/oddrationale/mnist-in-csv "
                "(a free Kaggle account is required), unzip it if needed, and place it at "
                "{path}. Alternatively install the 'kaggle' extra, configure "
                "~/.kaggle/kaggle.json and run `python -m reface.data fetch mnist_train`. "
                "Note: after processing, this data set is equivalent to the "
                "oddrationale/mnist-in-csv Kaggle version."
            ),
            used_by=(
                "notebooks/paper/fig6_mnist.ipynb",
                "notebooks/post_paper/2021_mnist.ipynb",
            ),
        ),
    ]
}


# --------------------------------------------------------------------------- #
def project_root() -> Path:
    """The reFACE repository root containing the current directory, if any.

    Found by walking up from the working directory to a folder holding
    ``pyproject.toml`` and ``src/reface``;
    falls back to the working directory.
    This lets notebooks (run from ``notebooks/<group>/``) share one data folder.
    """
    cwd = Path.cwd().resolve()
    for folder in (cwd, *cwd.parents):
        if (folder / "pyproject.toml").exists() and (folder / "src" / "reface").is_dir():
            return folder
    return cwd


def data_home() -> Path:
    """Root data directory: ``$REFACE_DATA`` or ``<project root>/data``."""
    if "REFACE_DATA" in os.environ:
        return Path(os.environ["REFACE_DATA"]).expanduser().resolve()
    return project_root() / "data"


def data_path(filename: str) -> Path:
    """Path of a file inside the data home."""
    return data_home() / "raw" / filename


def sha256(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get(key: str) -> DataFile:
    try:
        return FILES[key]
    except KeyError:
        raise KeyError(f"Unknown data file {key!r}; choose one of {sorted(FILES)}.") from None


def verify(key: str) -> Path:
    """Return the path of a file after checking it exists and its checksum.

    Raises
    ------
    MissingDataError
        If the file is missing (the message explains how to obtain it).
    ChecksumError
        If the file differs from the expected one.
    """
    spec = _get(key)
    path = spec.path
    if not path.exists():
        raise MissingDataError(_missing_message(spec))
    digest = sha256(path)
    if digest != spec.sha256:
        raise ChecksumError(
            f"{path} has SHA-256 {digest}, expected {spec.sha256}. It is not the expected file."
        )
    return path


def _missing_message(spec: DataFile) -> str:
    if spec.source == "url":
        how = f"Run `python -m reface.data fetch {spec.key}` to download it from {spec.homepage}."
    else:
        how = spec.instructions.format(path=spec.path)
    return f"Missing {spec.filename} ({spec.description}). {how}"


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        return response.read()


def _fetch_url(spec: DataFile) -> bytes:
    errors = []
    for url in spec.urls:
        try:
            payload = _download(url)
        except OSError as error:
            errors.append(f"{url}: {error}")
            continue
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                payload = archive.read(spec.zip_member)
        return payload
    raise MissingDataError(
        f"Could not download {spec.filename}:\n  " + "\n  ".join(errors) + "\n" + spec.homepage
    )


def _fetch_kaggle(spec: DataFile) -> bytes:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as error:  # pragma: no cover - optional dependency
        raise MissingDataError(
            "The Kaggle API is not installed (`uv sync --extra kaggle`). "
            + spec.instructions.format(path=spec.path)
        ) from error
    api = KaggleApi()
    api.authenticate()
    with tempfile.TemporaryDirectory() as tmp:
        api.dataset_download_file(
            spec.kaggle_dataset, spec.filename, path=tmp, force=True, quiet=True
        )
        plain = Path(tmp) / spec.filename
        zipped = Path(tmp) / (spec.filename + ".zip")
        if zipped.exists():
            with zipfile.ZipFile(zipped) as archive:
                return archive.read(spec.filename)
        if plain.exists():
            return plain.read_bytes()
        archives = list(Path(tmp).glob("*.zip"))
        if archives:
            with zipfile.ZipFile(archives[0]) as archive:
                return archive.read(spec.filename)
    raise MissingDataError(f"The Kaggle download of {spec.filename} produced no file.")


def fetch(key: str, force: bool = False) -> Path:
    """Download a file, verify it and return its path.

    A :class:`MissingDataError` with instructions is raised if a file is missing.
    """
    spec = _get(key)
    if spec.path.exists() and not force:
        return verify(key)
    if spec.source == "manual":
        raise MissingDataError(_missing_message(spec))
    payload = _fetch_url(spec) if spec.source == "url" else _fetch_kaggle(spec)
    if spec.convert is not None:
        payload = spec.convert(payload)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != spec.sha256:
        raise ChecksumError(
            f"The downloaded {spec.filename} has SHA-256 {digest}, expected {spec.sha256}; "
            "the upstream file may have changed. It was not saved."
        )
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=spec.path.parent, delete=False) as tmp:
        tmp.write(payload)
    shutil.move(tmp.name, spec.path)
    return spec.path


def status() -> list[dict[str, str]]:
    """Availability of every file (``ok``, ``missing`` or ``checksum mismatch``)."""
    rows = []
    for key, spec in FILES.items():
        if not spec.path.exists():
            state = "missing"
        else:
            state = "ok" if sha256(spec.path) == spec.sha256 else "checksum mismatch"
        rows.append({"key": key, "file": str(spec.path), "source": spec.source, "status": state})
    return rows
