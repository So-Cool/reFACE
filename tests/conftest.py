"""Shared fixtures."""

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from reface.data import make_toy2_data
from reface.data.catalogue import FILES


@pytest.fixture(scope="session")
def toy_data():
    return make_toy2_data()


@pytest.fixture(scope="session")
def sk_model(toy_data):
    X, y = toy_data
    return MLPClassifier(max_iter=2000, random_state=0).fit(X, y)


@pytest.fixture
def line_data():
    """Six points on a line; class 1 on the right."""
    X = np.array([[0.0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    return X, y


class StepModel:
    """predict_proba = [1 - s, s] with s = 1 if x0 >= 2.5 else 0."""

    def predict_proba(self, X):
        s = (np.atleast_2d(X)[:, 0] >= 2.5).astype(float)
        return np.c_[1 - s, s]

    def predict(self, X):
        return (np.atleast_2d(X)[:, 0] >= 2.5).astype(int)


@pytest.fixture
def step_model():
    return StepModel()


def require_data(*keys):
    """Skip a test if raw data files are missing or differ."""
    from reface.data.catalogue import digest

    for key in keys:
        path = FILES[key].path
        if not path.exists() or digest(key) not in FILES[key].accepted:
            pytest.skip(f"raw data '{key}' not available")
