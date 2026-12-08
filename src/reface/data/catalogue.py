"""Catalogue of data sets and tools to obtain and verify them.

Data sets are not distributed with reface.
Every file is identified by the SHA-256 checksum to guarantee reproducibility.

======================  =================================  ======================================
Key                     File                               Downloaded from
======================  =================================  ======================================
``adult``               ``adult.data``                     UCI
``german``              ``german.data``                    UCI
``heloc_data``          ``heloc_dataset_v1.csv``           5teffen/FICO-xML-Challenge
``heloc_dictionary``    ``heloc_data_dictionary-2.xlsx``   5teffen/FICO-xML-Challenge (optional)
``mnist_train_images``  ``train-images-idx3-ubyte.gz``     MNIST mirrors
``mnist_train_labels``  ``train-labels-idx1-ubyte.gz``     MNIST mirrors
======================  =================================  ======================================

The HELOC data set is distributed by FICO under a licence agreement;
here, it is downloaded from a public copy of the official release
(``5teffen/FICO-xML-Challenge`` on GitHub, pinned to a commit so that
later changes of the repository cannot affect the data set).
Checksums of text files ignore line endings (CRLF or LF);
downloaded text files are stored with LF line endings.

Files live in the data home, which is the ``REFACE_DATA``
environment variable or the ``data/`` folder in the repository root.
Use ``python -m reface.data status`` to see what is missing;
use ``python -m reface.data fetch`` to download the data sets
(optional files only when named, e.g., ``fetch heloc_dictionary``).
Groups of files can be addressed by a single name (see :data:`GROUPS`), e.g.,
``python -m reface.data fetch mnist``.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DataFile",
    "FILES",
    "GROUPS",
    "resolve_keys",
    "MissingDataError",
    "ChecksumError",
    "project_root",
    "data_home",
    "data_path",
    "sha256",
    "digest",
    "verify",
    "fetch",
    "status",
]

_USER_AGENT = "reFACE (https://github.com/So-Cool/reFACE) data fetcher"


class MissingDataError(FileNotFoundError):
    """A data file is not available locally."""


class ChecksumError(ValueError):
    """A data file does not match the expected checksum."""


@dataclass(frozen=True)
class DataFile:
    """A data file used by the experiments.

    The file is downloaded from ``urls``, tried in order;
    ``zip_member`` names the file inside the ``.zip`` archives among them.
    ``text`` files have their line endings normalised to LF before their
    checksum is computed (and when they are downloaded).
    ``sha256`` is the checksum of the file :func:`fetch` produces;
    ``also_accepted`` lists checksums of other copies that are accepted too.
    ``optional`` files are not needed by the loaders;
    they are fetched or verified only when named (by key or group).
    """

    key: str
    filename: str
    sha256: str
    description: str
    urls: tuple[str, ...]
    homepage: str
    zip_member: str | None = None
    text: bool = False
    also_accepted: tuple[str, ...] = ()
    optional: bool = False

    @property
    def path(self) -> Path:
        return data_path(self.filename)

    @property
    def accepted(self) -> tuple[str, ...]:
        """All accepted checksums."""
        return (self.sha256, *self.also_accepted)


#: A public copy of the official HELOC release, pinned to a commit.
_HELOC_REPO = (
    "https://raw.githubusercontent.com/5teffen/FICO-xML-Challenge/"
    "056ca9505910db184c10d20457551ab48925e317/"
    "xML%20Challenge%20Dataset%20and%20Data%20Dictionary/"
)

#: MNIST mirrors; the last one is a copy on GitHub, pinned to a commit.
_MNIST_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://yann.lecun.com/exdb/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/ae608a02b796c9ee908c082585a5f006fe05258e/",
)

FILES: dict[str, DataFile] = {
    f.key: f
    for f in [
        DataFile(
            key="adult",
            text=True,
            filename="adult.data",
            sha256="5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
            description="UCI Adult (census income), training part.",
            urls=(
                "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
                "https://archive.ics.uci.edu/static/public/2/adult.zip",
            ),
            zip_member="adult.data",
            homepage="https://archive.ics.uci.edu/dataset/2/adult",
        ),
        DataFile(
            key="german",
            text=True,
            filename="german.data",
            sha256="b21f3d81db8071257d5ff1deaeba1fd4303b62712e6fcc9715c7a86202cb5871",
            description="UCI Statlog (German Credit Data), symbolic version.",
            urls=(
                "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
                "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
            ),
            zip_member="german.data",
            homepage="https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
        ),
        DataFile(
            key="heloc_data",
            text=True,
            filename="heloc_dataset_v1.csv",
            sha256="3ac25654f80c5ce724e2a9528e3cf3bd3f9369e44b4a5f7723eff46c330c2dfb",
            description="FICO Home Equity Line of Credit (HELOC) dataset.",
            urls=(_HELOC_REPO + "heloc_dataset_v1.csv",),
            homepage="https://github.com/5teffen/FICO-xML-Challenge",
        ),
        DataFile(
            key="heloc_dictionary",
            filename="heloc_data_dictionary-2.xlsx",
            sha256="78beea047affca2d06c923c136441ffecce541ebd6bb9bbd9ca9bc26e767c983",
            also_accepted=("60887d67b108bfb0266e3bd32df011fe44847e3e6f12f7e1d6e735e4759c3770",),
            description="Data dictionary of the HELOC dataset (documentation only).",
            optional=True,
            urls=(_HELOC_REPO + "heloc_data_dictionary-2.xlsx",),
            homepage="https://github.com/5teffen/FICO-xML-Challenge",
        ),
        DataFile(
            key="mnist_train_images",
            filename="train-images-idx3-ubyte.gz",
            sha256="440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
            description="MNIST training set images (IDX format, gzip-compressed).",
            urls=tuple(mirror + "train-images-idx3-ubyte.gz" for mirror in _MNIST_MIRRORS),
            homepage="https://yann.lecun.com/exdb/mnist/",
        ),
        DataFile(
            key="mnist_train_labels",
            filename="train-labels-idx1-ubyte.gz",
            sha256="3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
            description="MNIST training set labels (IDX format, gzip-compressed).",
            urls=tuple(mirror + "train-labels-idx1-ubyte.gz" for mirror in _MNIST_MIRRORS),
            homepage="https://yann.lecun.com/exdb/mnist/",
        ),
    ]
}

#: Names that stand for several files (e.g., ``python -m reface.data fetch mnist``).
GROUPS: dict[str, tuple[str, ...]] = {
    "heloc": ("heloc_data", "heloc_dictionary"),
    "mnist": ("mnist_train_images", "mnist_train_labels"),
}


def resolve_keys(keys: Iterable[str] | None = None) -> list[str]:
    """Expand group names (see :data:`GROUPS`) into file keys, keeping order.

    Without ``keys`` (``None`` or empty) all files that are not optional are
    returned.
    """
    if not keys:
        return [key for key, spec in FILES.items() if not spec.optional]
    resolved: list[str] = []
    for key in keys:
        for item in GROUPS.get(key, (key,)):
            if item not in resolved:
                resolved.append(item)
    return resolved


# --------------------------------------------------------------------------- #
def project_root() -> Path:
    """The reFACE repository root containing the current directory, if any.

    Found by walking up from the working directory to a folder holding
    ``pyproject.toml`` and ``src/reface``;
    falls back to the working directory.
    This lets notebooks (run from ``notebooks/``) share the data folder.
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
    return data_home() / filename


def sha256(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_newlines(payload: bytes) -> bytes:
    """Replace CRLF line endings with LF."""
    return payload.replace(b"\r\n", b"\n")


def digest(key: str) -> str:
    """SHA-256 of a local file as compared with the catalogue.

    For text files the line endings are normalised to LF first.
    """
    spec = _get(key)
    if spec.text:
        return hashlib.sha256(_normalise_newlines(spec.path.read_bytes())).hexdigest()
    return sha256(spec.path)


def _get(key: str) -> DataFile:
    try:
        return FILES[key]
    except KeyError:
        raise KeyError(
            f"Unknown data file {key!r}; choose one of {sorted(FILES)} or a group "
            f"from {sorted(GROUPS)}."
        ) from None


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
    actual = digest(key)
    if actual not in spec.accepted:
        raise ChecksumError(
            f"{path} has SHA-256 {actual}, expected {spec.sha256}. It is not the expected file."
        )
    return path


def _missing_message(spec: DataFile) -> str:
    return (
        f"Missing {spec.filename} ({spec.description}). "
        f"Run `python -m reface.data fetch {spec.key}` to download it from {spec.homepage}."
    )


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        return response.read()


def _fetch_url(spec: DataFile) -> bytes:
    """Download the file from the first mirror whose copy has an accepted checksum."""
    errors = []
    for url in spec.urls:
        try:
            payload = _download(url)
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    payload = archive.read(spec.zip_member)
        except (OSError, zipfile.BadZipFile, KeyError) as error:
            errors.append(f"{url}: {error}")
            continue
        if spec.text:
            payload = _normalise_newlines(payload)
        actual = hashlib.sha256(payload).hexdigest()
        if actual in spec.accepted:
            return payload
        errors.append(f"{url}: SHA-256 {actual}, expected {spec.sha256}")
    raise MissingDataError(
        f"Could not download {spec.filename}:\n  " + "\n  ".join(errors) + "\n" + spec.homepage
    )


def fetch(key: str, force: bool = False) -> Path:
    """Download a file, verify it and return its path.

    The mirrors are tried in order until one provides the expected file;
    an existing file is only verified unless ``force`` is set.
    """
    spec = _get(key)
    if spec.path.exists() and not force:
        return verify(key)
    payload = _fetch_url(spec)
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=spec.path.parent, delete=False) as tmp:
        tmp.write(payload)
    shutil.move(tmp.name, spec.path)
    return spec.path


def status(keys: Iterable[str] | None = None) -> list[dict[str, str]]:
    """Availability of files (``ok``, ``missing`` or ``checksum mismatch``).

    ``keys`` are file keys or groups;
    by default every file, optional ones included, is listed.
    """
    rows = []
    for key in resolve_keys(keys) if keys else list(FILES):
        spec = _get(key)
        if not spec.path.exists():
            state = "missing"
        else:
            state = "ok" if digest(key) in spec.accepted else "checksum mismatch"
        if spec.optional:
            state += " (optional)"
        rows.append({"key": key, "file": str(spec.path), "status": state})
    return rows
