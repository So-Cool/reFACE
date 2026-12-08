import numpy as np
import pytest

torch = pytest.importorskip("torch")

from reface.baselines import VanillaCounterfactual, median_absolute_deviation  # noqa: E402
from reface.models import EXTRA_HIDDEN_LAYERS, MLPClassifier  # noqa: E402


@pytest.fixture(scope="module")
def torch_model(toy_data):
    X, y = toy_data
    return MLPClassifier(n_epochs=30, test_size=0.25, random_state=0).fit(X, y)


def test_mlp_probabilities(torch_model, toy_data):
    X, _ = toy_data
    p = torch_model.predict_proba(X[:10])
    assert p.shape == (10, 2) and np.allclose(p.sum(axis=1), 1)
    assert torch_model.test_accuracy_ > 0.8


def test_mlp_reproducible(toy_data):
    X, y = toy_data
    a = MLPClassifier(n_epochs=3, random_state=1).fit(X, y).predict_proba(X)
    b = MLPClassifier(n_epochs=3, random_state=1).fit(X, y).predict_proba(X)
    assert np.allclose(a, b)


def test_mlp_extended_architecture(toy_data):
    X, y = toy_data
    model = MLPClassifier(EXTRA_HIDDEN_LAYERS, n_epochs=1, random_state=0).fit(X, y)
    assert sum(isinstance(m, torch.nn.Linear) for m in model.module_.modules()) == 6


def test_mlp_trains_on_all_data_by_default(toy_data):
    X, y = toy_data
    model = MLPClassifier(n_epochs=1, random_state=0).fit(X, y)
    assert not hasattr(model, "test_accuracy_")


@pytest.mark.parametrize("column", [0, 1])
def test_loss_gradient_matches_finite_differences(torch_model, column):
    x = np.array([[1.0, 2.0]])
    loss, grad = torch_model.probability_loss_gradient(x, column)
    assert np.isclose(loss[0], (torch_model.predict_proba(x)[0, column] - 1) ** 2, atol=1e-6)
    h = 1e-2
    numeric = []
    for i in range(2):
        up, down = x.copy(), x.copy()
        up[0, i] += h
        down[0, i] -= h
        numeric.append(
            (
                torch_model.probability_loss_gradient(up, column)[0][0]
                - torch_model.probability_loss_gradient(down, column)[0][0]
            )
            / (2 * h)
        )
    assert np.allclose(grad[0], numeric, rtol=0.05, atol=1e-3)


def test_vanilla_moves_towards_target(torch_model, toy_data):
    X, _ = toy_data
    start = np.array([0.2, 7.25])
    w = VanillaCounterfactual(torch_model, penalty=0.1, threshold=0.6, max_iter=20_000).fit(X)
    result = w.explain(start, 0)
    before = torch_model.predict_proba(start)[0, 0]
    assert result.prediction > before
    assert np.allclose(w.mad, median_absolute_deviation(X))
