import hashlib

import numpy as np
import pytest
from conftest import require_data

from reface.data import (
    TOY_SUBJECT,
    heloc_subsample,
    load_adult,
    load_german_credit,
    load_heloc,
    load_mnist_subset,
    make_gradient_data,
    make_toy1_data,
    make_toy2_data,
    make_two_moons_data,
)
from reface.data.catalogue import FILES, MissingDataError, adult_from_uci, status, verify


def digest(array, decimals=10):
    return hashlib.sha256(np.round(
        np.asarray(array, dtype=float), decimals).tobytes()).hexdigest()[:16]


def test_synthetic_shapes():
    X, y = make_toy2_data()
    assert X.shape == (501, 2) and np.array_equal(X[-1], TOY_SUBJECT) and y[-1] == 1
    assert make_toy2_data(scale=1)[0].shape == (251, 2)
    assert make_toy1_data()[0].shape == (249, 2)
    assert make_two_moons_data()[0].shape == (203, 2)
    assert make_gradient_data()[0].shape == (750, 2)


def test_synthetic_reproduces_2019_values():
    # First point of play_data_example.get_data() with np.random.seed(123).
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


def test_missing_file_message(tmp_path, monkeypatch):
    monkeypatch.setenv("REFACE_DATA", str(tmp_path))
    with pytest.raises(MissingDataError, match="kaggle"):
        verify("german_credit")
    assert {row["status"] for row in status()} == {"missing"}
    assert set(FILES) == {
        "adult",
        "german_uci",
        "german_credit",
        "heloc",
        "heloc_dictionary",
        "mnist_train",
    }


def test_heloc_subsample():
    state = np.random.RandomState(123)
    assert np.array_equal(heloc_subsample(10459), state.choice(10459, 1000, replace=False))


# Digests of the arrays produced by the *original* loaders (pandas 2.2) on the
# archived raw files; the ports must reproduce them exactly.
@pytest.mark.data
def test_adult_matches_original():
    require_data("adult")
    df = load_adult()
    assert df.shape == (30162, 12)
    assert digest(df.to_numpy()) == ADULT


@pytest.mark.data
def test_german_matches_original():
    require_data("german_credit")
    g = load_german_credit(scale_labels=True)
    assert digest(g.X) == GERMAN_X and set(np.unique(g.y)) == {-1, 0}
    assert set(np.unique(load_german_credit().y)) == {0, 1}


@pytest.mark.data
def test_heloc_matches_original():
    require_data("heloc")
    assert digest(load_heloc(variant="standardised").X) == HELOC_STD
    special = load_heloc()
    assert special.X.shape == (10459, 57) and digest(special.X) == HELOC_SPECIAL


@pytest.mark.data
def test_mnist_default_order():
    require_data("mnist_train")
    d = load_mnist_subset()
    assert d.X.shape == (2000, 784) and d.y.sum() == 1000
    assert list(d.source_rows[:5]) == [1, 8193, 4100, 8197, 4103]
    assert np.isclose(d.X.min(), 0.01) and np.isclose(d.X.max(), 1.0)


ADULT = "defa12c8d4207124"
GERMAN_X = "381b1afd7f9434a0"
HELOC_STD = "fa8ae9f0ca591761"
HELOC_SPECIAL = "ae655ff56390c42b"
