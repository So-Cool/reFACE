"""Catalogue of data sets and tools to obtain and verify them.

Data sets are not distributed with reface.
Every file is identified by the SHA-256 checksum to guarantee reproducibility.

======================  =================================  ======================================
Key                     File                               Downloaded from
======================  =================================  ======================================
``adult``               ``adult.csv``                      UCI (converted)
``german_uci``          ``german.data``                    UCI
``german_credit``       ``german_credit_data.csv``         UCI (converted from ``german_uci``)
``heloc_data``          ``heloc_dataset_v1.csv``           5teffen/FICO-xML-Challenge
``heloc_dictionary``    ``heloc_data_dictionary-2.xlsx``   5teffen/FICO-xML-Challenge (optional)
``mnist_train_images``  ``train-images-idx3-ubyte.gz``     official MNIST mirrors
``mnist_train_labels``  ``train-labels-idx1-ubyte.gz``     official MNIST mirrors
======================  =================================  ======================================

The HELOC data set is distributed by FICO under a licence agreement;
here, it is downloaded from a public copy of the official release
(``5teffen/FICO-xML-Challenge`` on GitHub, pinned to a commit so that
later changes of the repository cannot affect the data set).
Checksums of text files ignore line endings (CRLF or LF);
downloaded text files are stored with LF line endings.

Files live in ``<data home>/raw/``, where the data home is the ``REFACE_DATA``
environment variable or the ``data/`` folder in the repository root.
Use ``python -m reface.data status`` to see what is missing and how to get it;
use ``python -m reface.data fetch`` to download the data sets.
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
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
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
    "adult_from_uci",
    "german_from_uci",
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


#: Codes of ``german.data`` mapped to the values of the Kaggle German credit file.
_GERMAN_SEX = {"A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female"}
_GERMAN_JOB = {"A171": "0", "A172": "1", "A173": "2", "A174": "3"}
_GERMAN_HOUSING = {"A151": "rent", "A152": "own", "A153": "free"}
_GERMAN_SAVING = {
    "A61": "little",
    "A62": "moderate",
    "A63": "quite rich",
    "A64": "rich",
    "A65": "NA",
}
_GERMAN_CHECKING = {"A11": "little", "A12": "moderate", "A13": "rich", "A14": "NA"}
_GERMAN_PURPOSE = {
    "A40": "car",  # car (new)
    "A41": "car",  # car (used)
    "A42": "furniture/equipment",
    "A43": "radio/TV",
    "A44": "domestic appliances",
    "A45": "repairs",
    "A46": "education",
    "A47": "vacation/others",  # vacation (does not occur in the data)
    "A48": "education",  # retraining
    "A49": "business",
    "A410": "vacation/others",  # others
}
_GERMAN_RISK = {"1": "good", "2": "bad"}


def german_from_uci(raw: bytes) -> bytes:
    """Convert UCI's ``german.data`` into ``german_credit_data.csv``.

    The output is a pandas-style index column followed by ``Age, Sex, Job,
    Housing, Saving accounts, Checking account, Credit amount, Duration,
    Purpose, Risk``, decoded from the UCI attribute codes.
    ``Sex`` is derived from the personal status (A91, A93 and A94 are male),
    purpose A48 (retraining) is reported as ``education`` and
    the missing saving and checking accounts (A65, A14) become ``NA``.
    """
    lines = [
        ",Age,Sex,Job,Housing,Saving accounts,Checking account,Credit amount,Duration,Purpose,Risk"
    ]
    for index, line in enumerate(raw.decode("ascii").splitlines()):
        if not line.strip():
            continue
        f = line.split()
        lines.append(
            ",".join(
                [
                    str(index),
                    f[12],  # age
                    _GERMAN_SEX[f[8]],  # personal status and sex
                    _GERMAN_JOB[f[16]],
                    _GERMAN_HOUSING[f[14]],
                    _GERMAN_SAVING[f[5]],
                    _GERMAN_CHECKING[f[0]],
                    f[4],  # credit amount
                    f[1],  # duration
                    _GERMAN_PURPOSE[f[3]],
                    _GERMAN_RISK[f[20]],
                ]
            )
        )
    return ("\n".join(lines) + "\n").encode("ascii")


@dataclass(frozen=True)
class DataFile:
    """A data file used by the experiments.

    ``source`` is ``"url"`` (downloaded from ``urls``, tried in order),
    ``"derived"`` (converted from the file ``derived_from``, which is fetched
    first if needed) or ``"manual"`` (placed by hand, see ``instructions``).
    ``convert`` turns the downloaded (or parent) bytes into the stored file.
    ``text`` files have their line endings normalised to LF before their
    checksum is computed (and when they are downloaded).
    ``sha256`` is the checksum of the file :func:`fetch` produces;
    ``also_accepted`` lists checksums of other copies that are accepted too.
    """

    key: str
    filename: str
    sha256: str
    description: str
    source: str
    urls: tuple[str, ...] = ()
    zip_member: str | None = None
    convert: Callable[[bytes], bytes] | None = None
    derived_from: str | None = None
    text: bool = False
    also_accepted: tuple[str, ...] = ()
    homepage: str = ""
    instructions: str = ""
    used_by: tuple[str, ...] = field(default_factory=tuple)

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

FILES: dict[str, DataFile] = {
    f.key: f
    for f in [
        DataFile(
            key="adult",
            text=True,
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
            text=True,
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
            text=True,
            filename="german_credit_data.csv",
            sha256="42be3b82a2e5073bd5ca23bce1d1c31426b78f72d20cd892f3aacaa2ba30a075",
            description="German credit with the 'Risk' target.",
            source="derived",
            derived_from="german_uci",
            convert=german_from_uci,
            homepage="https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
            used_by=(
                "notebooks/post_paper/2019_german_credit_kde.ipynb",
                "notebooks/post_paper/2019_german_credit_knn.ipynb",
            ),
        ),
        DataFile(
            key="heloc_data",
            text=True,
            filename="heloc_dataset_v1.csv",
            sha256="3ac25654f80c5ce724e2a9528e3cf3bd3f9369e44b4a5f7723eff46c330c2dfb",
            description="FICO Home Equity Line of Credit (HELOC) dataset.",
            source="url",
            urls=(_HELOC_REPO + "heloc_dataset_v1.csv",),
            homepage="https://github.com/5teffen/FICO-xML-Challenge",
            used_by=("notebooks/post_paper/2019_heloc_knn.ipynb",),
        ),
        DataFile(
            key="heloc_dictionary",
            filename="heloc_data_dictionary-2.xlsx",
            sha256="78beea047affca2d06c923c136441ffecce541ebd6bb9bbd9ca9bc26e767c983",
            also_accepted=("60887d67b108bfb0266e3bd32df011fe44847e3e6f12f7e1d6e735e4759c3770",),
            description="Data dictionary of the HELOC dataset (optional, documentation only).",
            source="url",
            urls=(_HELOC_REPO + "heloc_data_dictionary-2.xlsx",),
            homepage="https://github.com/5teffen/FICO-xML-Challenge",
        ),
        DataFile(
            key="mnist_train_images",
            filename="train-images-idx3-ubyte.gz",
            sha256="440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
            description="Official MNIST training set images (IDX format, gzip-compressed).",
            source="url",
            urls=(
                "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
                "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
                "https://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz",
            ),
            homepage="https://yann.lecun.com/exdb/mnist/",
            used_by=(
                "notebooks/05_visualisations.ipynb",
                "notebooks/post_paper/2021_mnist.ipynb",
            ),
        ),
        DataFile(
            key="mnist_train_labels",
            filename="train-labels-idx1-ubyte.gz",
            sha256="3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
            description="Official MNIST training set labels (IDX format, gzip-compressed).",
            source="url",
            urls=(
                "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
                "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
                "https://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz",
            ),
            homepage="https://yann.lecun.com/exdb/mnist/",
            used_by=(
                "notebooks/05_visualisations.ipynb",
                "notebooks/post_paper/2021_mnist.ipynb",
            ),
        ),
    ]
}

#: Names that stand for several files (e.g., ``python -m reface.data fetch mnist``).
GROUPS: dict[str, tuple[str, ...]] = {
    "german": ("german_uci", "german_credit"),
    "heloc": ("heloc_data", "heloc_dictionary"),
    "mnist": ("mnist_train_images", "mnist_train_labels"),
}


def resolve_keys(keys: Iterable[str]) -> list[str]:
    """Expand group names (see :data:`GROUPS`) into file keys, keeping order."""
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


def _normalise_newlines(payload: bytes) -> bytes:
    """Replace CRLF line endings with LF."""
    return payload.replace(b"\r\n", b"\n")


def _payload_digest(spec: DataFile, payload: bytes) -> str:
    if spec.text:
        payload = _normalise_newlines(payload)
    return hashlib.sha256(payload).hexdigest()


def digest(key: str) -> str:
    """SHA-256 of a local file as compared with the catalogue.

    For text files the line endings are normalised to LF first.
    """
    spec = _get(key)
    if spec.text:
        return _payload_digest(spec, spec.path.read_bytes())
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
    if spec.source in ("url", "derived"):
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


def fetch(key: str, force: bool = False) -> Path:
    """Download a file, verify it and return its path.

    A derived file is converted from its parent file, which is downloaded
    first if it is not available locally.
    A :class:`MissingDataError` with instructions is raised if a file is missing.
    """
    spec = _get(key)
    if spec.path.exists() and not force:
        return verify(key)
    if spec.source == "manual":
        raise MissingDataError(_missing_message(spec))
    if spec.source == "derived":
        payload = fetch(spec.derived_from).read_bytes()
    else:
        payload = _fetch_url(spec)
    if spec.convert is not None:
        payload = spec.convert(payload)
    if spec.text:
        payload = _normalise_newlines(payload)
    actual = _payload_digest(spec, payload)
    if actual not in spec.accepted:
        raise ChecksumError(
            f"The downloaded {spec.filename} has SHA-256 {actual}, expected {spec.sha256}; "
            "the source file may have changed. It was not saved."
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
            state = "ok" if digest(key) in spec.accepted else "checksum mismatch"
        rows.append({"key": key, "file": str(spec.path), "source": spec.source, "status": state})
    return rows
