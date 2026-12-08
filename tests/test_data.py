import dataclasses
import gzip
import hashlib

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
    make_toy_data,
    make_two_moons_data,
    read_idx,
)
from reface.data.__main__ import main
from reface.data.catalogue import (
    FILES,
    GROUPS,
    ChecksumError,
    MissingDataError,
    fetch,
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
    X, y = make_toy_data()
    assert X.shape == (501, 2) and np.array_equal(X[-1], TOY_SUBJECT) and y[-1] == 1
    assert make_toy_data(scale=1)[0].shape == (251, 2)
    assert make_toy_data(scale=1, add_subject=False)[0].shape == (250, 2)
    assert make_two_moons_data()[0].shape == (203, 2)
    assert make_gradient_data()[0].shape == (750, 2)


def test_toy_data_is_reproducible():
    # The data are generated with numpy.random.default_rng(123).
    X, _ = make_toy_data()
    assert np.allclose(X[0], [-0.3956485401, 2.5968599214], atol=1e-9)
    state = np.random.get_state()[1].copy()  # noqa: NPY002
    make_two_moons_data(), make_gradient_data()
    assert np.array_equal(np.random.get_state()[1], state)  # noqa: NPY002 (untouched)
    assert not np.array_equal(make_toy_data(seed=None)[0], make_toy_data(seed=None)[0])


def test_adult_parsing(tmp_path):
    (tmp_path / "adult.data").write_text(
        "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, "
        "White, Male, 2174, 0, 40, United-States, <=50K\n"
        "50, ?, 83311, Bachelors, 13, Married-civ-spouse, ?, Husband, White, Male, 0, 0, 13, "
        "United-States, <=50K\n"
        "52, Self-emp-inc, 287927, HS-grad, 9, Married-civ-spouse, Exec-managerial, Wife, "
        "White, Female, 15024, 0, 40, Cuba, >50K\n\n"
    )
    adult = load_adult(tmp_path / "adult.data", scale=False)
    assert np.array_equal(adult.frame.rows, [0, 2])  # the row with "?" is dropped
    assert list(adult.y) == [0, 1]
    column = dict(zip(adult.columns, adult.X.T, strict=True))
    assert list(column["sex"]) == [1, 0] and list(column["country"]) == [1, 0]
    assert list(column["employment_type=govt"]) == [1, 0]
    assert list(column["employment_type=self_employed"]) == [0, 1]
    assert list(column["relationship=Wife"]) == [0, 1] and list(column["race=White"]) == [1, 1]
    assert list(column["age"]) == [39, 52] and list(column["capital-gain"]) == [1, 1]
    assert list(adult.frame.select([1]).values[0]) == [
        52, 9, "Married-civ-spouse", "Wife", "White", "Female", 15024, 0, 40, "Cuba",
        "self_employed", ">50K",
    ]  # fmt: skip
    scaled = load_adult(tmp_path / "adult.data")
    assert np.allclose(scaled.X[:, 0], [-1, 1]) and scaled.means["age"] == 45.5


def test_german_encoding(tmp_path):
    (tmp_path / "german.data").write_text(
        "A11 6 A34 A43 1169 A65 A75 4 A93 A101 4 A121 67 A143 A152 2 A173 1 A192 A201 1\n"
        "A14 12 A32 A48 932 A61 A74 3 A92 A101 2 A121 39 A143 A152 1 A172 1 A191 A201 2\n"
    )
    german = load_german_credit(tmp_path / "german.data")
    assert list(german.y) == [1, 0]
    assert german.columns == [
        "Age",
        "Sex=male",
        "Sex=female",
        "Job",
        "Housing=own",
        "Saving accounts=< 100 DM",
        "Saving accounts=unknown or none",
        "Checking account=< 0 DM",
        "Checking account=none",
        "Credit amount",
        "Duration",
        "Purpose=radio/television",
        "Purpose=retraining",
    ]
    row = dict(zip(german.columns, german.X[1], strict=True))
    assert row["Sex=female"] == 1 and row["Job"] == 1 and row["Purpose=retraining"] == 1
    assert np.isclose(row["Age"] * german.scales["Age"] + german.means["Age"], 39)
    assert list(german.frame.select([1]).values[0]) == [
        39,
        "female",
        "unskilled resident",
        "own",
        "< 100 DM",
        "none",
        932,
        12,
        "retraining",
        "bad",
    ]
    assert load_german_credit(tmp_path / "german.data", scale=False).X[1, 0] == 39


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
    # Without keys: every file that is not optional.
    assert resolve_keys() == [key for key in FILES if key != "heloc_dictionary"]
    assert FILES["heloc_dictionary"].optional
    assert all(key in FILES for keys in GROUPS.values() for key in keys)
    assert not set(GROUPS) & set(FILES)  # a group name would shadow a file key


def test_missing_file_message(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACE_DATA", str(tmp_path))
    with pytest.raises(MissingDataError, match="fetch german"):
        verify("german")
    assert {row["status"] for row in status()} == {"missing", "missing (optional)"}
    assert set(FILES) == {
        "adult",
        "german",
        "heloc_data",
        "heloc_dictionary",
        "mnist_train_images",
        "mnist_train_labels",
    }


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
    rows = heloc_subsample(10459)
    assert len(set(rows)) == 1000 and np.array_equal(rows, heloc_subsample(10459, seed=123))
    assert not np.array_equal(rows, heloc_subsample(10459, seed=0))


# Expected digests of the loaded data arrays;
# the loaders must reproduce them exactly.
@pytest.mark.data
def test_adult_matches_reference():
    require_data("adult")
    adult = load_adult()
    assert adult.X.shape == (30162, 23)
    assert digest(adult.X) == ADULT
    assert len(adult.frame) == 30162 and adult.frame.rows[-1] == 32560  # rows with "?" dropped
    assert adult.y.sum() == 7508  # >50K


@pytest.mark.data
def test_german_matches_reference():
    require_data("german")
    g = load_german_credit()
    assert g.X.shape == (1000, 28) and digest(g.X) == GERMAN_X
    assert g.y.sum() == 700  # good
    assert np.allclose(g.X[:, [0, 16, 17]].mean(axis=0), 0)  # standardised
    assert np.all(g.X[:, [1, 2]].sum(axis=1) == 1)  # one-hot


@pytest.mark.data
def test_heloc_matches_reference():
    require_data("heloc_data")
    assert digest(load_heloc(variant="standardised").X) == HELOC_STD
    special = load_heloc()
    assert special.X.shape == (10459, 57) and digest(special.X) == HELOC_SPECIAL
    assert special.columns[:5] == [
        "ExternalRiskEstimate",
        "ExternalRiskEstimate_-9",
        "MSinceOldestTradeOpen",
        "MSinceOldestTradeOpen_-9",
        "MSinceOldestTradeOpen_-8",
    ]


@pytest.mark.data
def test_heloc_with_crlf_line_endings(tmp_path, monkeypatch):
    """A HELOC copy with Windows line endings (as on GitHub) verifies and loads identically."""
    require_data("heloc_data")
    content = FILES["heloc_data"].path.read_bytes()
    monkeypatch.setenv("REFACE_DATA", str(tmp_path))
    FILES["heloc_data"].path.parent.mkdir(parents=True, exist_ok=True)
    FILES["heloc_data"].path.write_bytes(content.replace(b"\n", b"\r\n"))
    assert verify("heloc_data")
    assert digest(load_heloc(variant="standardised").X) == HELOC_STD


@pytest.mark.data
def test_mnist_content():
    """The IDX files hold the expected labels and images.

    MNIST_CONTENT is the SHA-256 of a uint8 array with one row per image:
    the label followed by the 784 pixels.
    """
    require_data("mnist_train_images", "mnist_train_labels")
    images = read_idx(FILES["mnist_train_images"].path).reshape(60000, -1)
    labels = read_idx(FILES["mnist_train_labels"].path)
    content = np.column_stack([labels, images]).astype(np.uint8)
    assert hashlib.sha256(content.tobytes()).hexdigest() == MNIST_CONTENT


@pytest.mark.data
def test_mnist_subset():
    require_data("mnist_train_images", "mnist_train_labels")
    d = load_mnist_subset()
    assert d.X.shape == (2000, 784) and d.y.sum() == 1000
    assert list(d.source_rows[:5]) == [1, 17, 21, 31, 34] and list(d.y[:5]) == [0, 1, 0, 1, 0]
    assert np.all(np.diff(d.source_rows) > 0)
    assert d.X.min() == 0 and d.X.max() == 1


ADULT = "5444fed9859627fd"
GERMAN_X = "e96d3536ae9adac1"
HELOC_STD = "fa8ae9f0ca591761"
HELOC_SPECIAL = "13c808d27751ad40"
MNIST_CONTENT = "baedb0edd00a28e97b281c967f6c7514bedfea1d17b30334caccd6ec0d75cf98"


@pytest.mark.data
def test_heloc_special_values_become_the_mean():
    require_data("heloc_data")
    heloc = load_heloc()
    column = heloc.columns.index("MSinceMostRecentDelq")
    special = heloc.X[:, heloc.columns.index("MSinceMostRecentDelq_-7")] == 1
    assert np.all(heloc.X[special, column] == 0)
    assert np.isclose(
        heloc.X[~special & (heloc.frame["MSinceMostRecentDelq"] >= 0), column].mean(), 0
    )


def test_fetch_falls_back_to_the_next_mirror(monkeypatch, tmp_path):
    content = b"a,b\n1,2\n"
    spec = _fake_file(monkeypatch, tmp_path, b"", sha256=hashlib.sha256(content).hexdigest())
    spec.path.unlink()
    monkeypatch.setitem(
        FILES,
        "fake",
        dataclasses.replace(spec, urls=("https://a/x.zip", "https://b/x", "https://c/x")),
    )
    downloads = {"https://a/x.zip": b"not a zip", "https://b/x": b"<html>", "https://c/x": content}
    monkeypatch.setattr(catalogue, "_download", downloads.__getitem__)
    assert fetch("fake").read_bytes() == content
    monkeypatch.setattr(catalogue, "_download", lambda url: b"<html>")
    with pytest.raises(MissingDataError, match="expected"):
        fetch("fake", force=True)


@pytest.mark.data
def test_heloc_means_and_scales_undo_the_standardisation():
    require_data("heloc_data")
    heloc, raw = load_heloc(), load_heloc(scale=False)
    assert raw.means == {} and raw.scales == {}
    name = "ExternalRiskEstimate"
    column = heloc.columns.index(name)
    restored = heloc.X[:, column] * heloc.scales[name] + heloc.means[name]
    assert np.allclose(restored, raw.X[:, column])
    valid = heloc.frame[name] >= 0
    assert np.array_equal(raw.X[valid, column], heloc.frame[name][valid].astype(float))


def test_table_unknown_column():
    table = Table(np.zeros((2, 1)), ["a"], np.arange(2))
    with pytest.raises(KeyError, match="Unknown column"):
        table["b"]


def test_status_and_cli_keys(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REFACE_DATA", str(tmp_path))
    assert [row["key"] for row in status(["mnist"])] == ["mnist_train_images", "mnist_train_labels"]
    assert main(["status", "adult"]) == 0
    assert capsys.readouterr().out.split()[:2] == ["adult", "missing"]
    assert main(["status", "bogus"]) == 1
    assert "unknown" in capsys.readouterr().err
    assert main(["verify"]) == 1
    assert "heloc_dictionary" not in capsys.readouterr().err  # optional files are skipped
