import dataclasses
import gzip
import hashlib
import shutil

import numpy as np
import pytest
from conftest import require_data

from reface.data import (
    TOY_SUBJECT,
    catalogue,
    heloc_subsample,
    load_adult,
    load_german_credit,
    load_heloc,
    load_mnist_subset,
    make_gradient_data,
    make_toy1_data,
    make_toy2_data,
    make_two_moons_data,
    read_idx,
)
from reface.data.catalogue import (
    FILES,
    GROUPS,
    ChecksumError,
    MissingDataError,
    adult_from_uci,
    fetch,
    german_from_uci,
    resolve_keys,
    status,
    verify,
)
from reface.data.table import Table, read_csv, to_int


def digest(array, decimals=10):
    return hashlib.sha256(np.round(np.asarray(array, dtype=float), decimals).tobytes()).hexdigest()[
        :16
    ]


def test_synthetic_shapes():
    X, y = make_toy2_data()
    assert X.shape == (501, 2) and np.array_equal(X[-1], TOY_SUBJECT) and y[-1] == 1
    assert make_toy2_data(scale=1)[0].shape == (251, 2)
    assert make_toy1_data()[0].shape == (249, 2)
    assert make_two_moons_data()[0].shape == (203, 2)
    assert make_gradient_data()[0].shape == (750, 2)


def test_toy_data_first_point():
    # The data are generated with the global NumPy random state seeded with 123.
    X, _ = make_toy2_data()
    assert np.allclose(X[0], [-0.29632551, 6.46469186], atol=1e-7)


def test_adult_conversion():
    uci = b"39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K\n\n"
    out = adult_from_uci(uci).decode().splitlines()
    assert out[0].startswith("age,workclass")
    assert (
        out[1]
        == "39, State-gov,77516, Bachelors,13, Never-married, Adm-clerical, Not-in-family, White, Male,2174,0,40, United-States, <=50K"
    )


def test_german_conversion():
    uci = (
        b"A11 6 A34 A43 1169 A65 A75 4 A93 A101 4 A121 67 A143 A152 2 A173 1 A192 A201 1\n"
        b"A14 12 A32 A48 932 A61 A74 3 A92 A101 2 A121 39 A143 A152 1 A172 1 A191 A201 2\n"
    )
    out = german_from_uci(uci).decode().splitlines()
    assert out[0] == (
        ",Age,Sex,Job,Housing,Saving accounts,Checking account,Credit amount,Duration,Purpose,Risk"
    )
    assert out[1] == "0,67,male,2,own,NA,little,1169,6,radio/TV,good"
    assert out[2] == "1,39,female,1,own,little,NA,932,12,education,bad"  # A48 -> education


def test_table():
    table = Table(np.array([[1, 2, 3], [4, 5, 6]]), ["a", "b", "c"], np.array([0, 2]))
    assert table.shape == (2, 3) and len(table) == 2
    assert np.array_equal(table["b"], [2, 5])
    dropped = table.drop("a", "c")
    assert dropped.columns == ["b"] and np.array_equal(dropped.values, [[2], [5]])
    assert table.columns == ["a", "b", "c"]  # drop returns a copy
    selected = table.select([1])
    assert np.array_equal(selected.values, [[4, 5, 6]]) and np.array_equal(selected.rows, [2])
    with pytest.raises(KeyError):
        table.drop("missing")
    with pytest.raises(ValueError):
        Table(np.zeros((2, 2)), ["a"], np.arange(2))


def test_read_csv(tmp_path):
    (tmp_path / "data.csv").write_bytes(b'a,b\r\n1," x, y"\r\n\r\n2,z\r\n')
    header, rows = read_csv(tmp_path / "data.csv")
    assert header == ["a", "b"] and rows == [["1", " x, y"], ["2", "z"]]
    assert np.array_equal(to_int(["1", "-9"]), [1, -9]) and to_int(["1", "NA"]) is None


def test_read_idx(tmp_path):
    images = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    header = bytes([0, 0, 0x08, 3]) + np.array([2, 3, 4], ">u4").tobytes()
    with gzip.open(tmp_path / "images.gz", "wb") as handle:
        handle.write(header + images.tobytes())
    assert np.array_equal(read_idx(tmp_path / "images.gz"), images)
    (tmp_path / "broken").write_bytes(header + images.tobytes()[:-1])
    with pytest.raises(ValueError, match="announces"):
        read_idx(tmp_path / "broken")
    (tmp_path / "text").write_bytes(b"not an idx file")
    with pytest.raises(ValueError, match="not an IDX file"):
        read_idx(tmp_path / "text")


def test_groups():
    assert resolve_keys(["mnist", "adult", "mnist_train_labels"]) == [
        "mnist_train_images",
        "mnist_train_labels",
        "adult",
    ]
    assert resolve_keys(["heloc"]) == ["heloc_data", "heloc_dictionary"]
    assert resolve_keys(["german"]) == ["german_uci", "german_credit"]
    assert all(key in FILES for keys in GROUPS.values() for key in keys)
    assert not set(GROUPS) & set(FILES)  # a group name would shadow a file key


def test_missing_file_message(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACE_DATA", str(tmp_path))
    with pytest.raises(MissingDataError, match="fetch german_credit"):
        verify("german_credit")
    assert {row["status"] for row in status()} == {"missing"}
    assert set(FILES) == {
        "adult",
        "german_uci",
        "german_credit",
        "heloc_data",
        "heloc_dictionary",
        "mnist_train_images",
        "mnist_train_labels",
    }
    assert not any(spec.source == "kaggle" for spec in FILES.values())
    assert all(spec.source != "manual" for spec in FILES.values())


def _fake_file(monkeypatch, tmp_path, content, **fields):
    """Register a catalogue entry for a local file with the given content."""
    monkeypatch.setenv("REFACE_DATA", str(tmp_path))
    spec = dataclasses.replace(FILES["heloc_data"], key="fake", filename="fake.csv", **fields)
    monkeypatch.setitem(FILES, "fake", spec)
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    spec.path.write_bytes(content)
    return spec


def test_text_checksum_ignores_line_endings(monkeypatch, tmp_path):
    content = b"a,b\n1,2\n"
    reference = hashlib.sha256(content).hexdigest()
    _fake_file(monkeypatch, tmp_path, content.replace(b"\n", b"\r\n"), sha256=reference, text=True)
    assert verify("fake")
    assert next(row for row in status() if row["key"] == "fake")["status"] == "ok"
    _fake_file(monkeypatch, tmp_path, content.replace(b"\n", b"\r\n"), sha256=reference, text=False)
    with pytest.raises(ChecksumError):
        verify("fake")


def test_also_accepted_checksums(monkeypatch, tmp_path):
    original, copy = b"original", b"re-saved copy"
    _fake_file(
        monkeypatch,
        tmp_path,
        original,
        sha256=hashlib.sha256(copy).hexdigest(),
        also_accepted=(hashlib.sha256(original).hexdigest(),),
        text=False,
    )
    assert verify("fake")
    _fake_file(monkeypatch, tmp_path, b"something else", text=False)
    with pytest.raises(ChecksumError):
        verify("fake")


def test_heloc_subsample():
    state = np.random.RandomState(123)
    assert np.array_equal(heloc_subsample(10459), state.choice(10459, 1000, replace=False))


# Expected digests of the loaded data arrays;
# the loaders must reproduce them exactly.
@pytest.mark.data
def test_adult_matches_reference():
    require_data("adult")
    adult = load_adult()
    assert adult.shape == (30162, 12)
    assert digest(adult.values) == ADULT
    assert len(adult.rows) == 30162 and adult.rows[-1] == 32560  # rows with "?" dropped


@pytest.mark.data
def test_german_matches_reference():
    require_data("german_credit")
    g = load_german_credit(scale_labels=True)
    assert digest(g.X) == GERMAN_X and set(np.unique(g.y)) == {-1, 0}
    assert set(np.unique(load_german_credit().y)) == {0, 1}


@pytest.mark.data
def test_heloc_matches_reference():
    require_data("heloc_data")
    assert digest(load_heloc(variant="standardised").X) == HELOC_STD
    special = load_heloc()
    assert special.X.shape == (10459, 57) and digest(special.X) == HELOC_SPECIAL


@pytest.mark.data
def test_heloc_with_crlf_line_endings(tmp_path, monkeypatch):
    """A HELOC copy with Windows line endings (as on GitHub) verifies and loads identically."""
    require_data("heloc_data")
    content = FILES["heloc_data"].path.read_bytes()
    monkeypatch.setenv("REFACE_DATA", str(tmp_path))
    FILES["heloc_data"].path.parent.mkdir(parents=True)
    FILES["heloc_data"].path.write_bytes(content.replace(b"\n", b"\r\n"))
    assert verify("heloc_data")
    assert digest(load_heloc(variant="standardised").X) == HELOC_STD


@pytest.mark.data
def test_german_derived_from_uci(tmp_path, monkeypatch):
    """german_credit is converted from a local german.data without downloading."""
    require_data("german_uci")
    source = FILES["german_uci"].path
    monkeypatch.setenv("REFACE_DATA", str(tmp_path))
    FILES["german_uci"].path.parent.mkdir(parents=True)
    shutil.copy(source, FILES["german_uci"].path)

    def offline(url):
        raise AssertionError(f"unexpected download of {url}")

    monkeypatch.setattr(catalogue, "_download", offline)
    path = fetch("german_credit")
    assert catalogue.sha256(path) == FILES["german_credit"].sha256


@pytest.mark.data
def test_mnist_matches_kaggle():
    """The official IDX files hold exactly the Kaggle oddrationale/mnist-in-csv data.

    MNIST_KAGGLE is the SHA-256 of the Kaggle CSV's content as a uint8 array
    (label followed by the 784 pixels of every row).
    """
    require_data("mnist_train_images", "mnist_train_labels")
    images = read_idx(FILES["mnist_train_images"].path).reshape(60000, -1)
    labels = read_idx(FILES["mnist_train_labels"].path)
    content = np.column_stack([labels, images]).astype(np.uint8)
    assert hashlib.sha256(content.tobytes()).hexdigest() == MNIST_KAGGLE


@pytest.mark.data
def test_mnist_default_order():
    require_data("mnist_train_images", "mnist_train_labels")
    d = load_mnist_subset()
    assert d.X.shape == (2000, 784) and d.y.sum() == 1000
    assert list(d.source_rows[:5]) == [1, 8193, 4100, 8197, 4103]
    assert np.isclose(d.X.min(), 0.01) and np.isclose(d.X.max(), 1.0)


ADULT = "defa12c8d4207124"
GERMAN_X = "381b1afd7f9434a0"
HELOC_STD = "fa8ae9f0ca591761"
HELOC_SPECIAL = "ae655ff56390c42b"
MNIST_KAGGLE = "baedb0edd00a28e97b281c967f6c7514bedfea1d17b30334caccd6ec0d75cf98"
