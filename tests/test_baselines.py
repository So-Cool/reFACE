import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from reface.baselines import VanillaCounterfactual, median_absolute_deviation, probability_gradient


class StuckModel:
    """A model whose target probability never reaches the threshold."""

    def predict_proba(self, X):
        X = np.atleast_2d(X)
        p = 0.1 + 1e-3 * X.sum(axis=1)  # increases slowly along every feature
        return np.c_[1 - p, p]


def test_vanilla_takes_at_most_max_iter_steps():
    search = VanillaCounterfactual(StuckModel(), penalty=0.0, mad=np.ones(2), max_iter=7)
    result = search.explain(np.zeros(2), target_class=1)
    assert result.n_iter == 7 and not result.converged


def test_zero_mad_is_replaced():
    X = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 4.0], [1.0, 3.0]])  # MAD of feature 0 is 0
    search = VanillaCounterfactual(StuckModel(), penalty=0.5, max_iter=3).fit(X)
    assert np.allclose(search.mad_, [1.0, 1.0])
    assert search.explain(np.zeros(2), target_class=1).n_iter == 3  # the search runs


class LabelledModel(StuckModel):
    classes_ = np.array(["no", "yes"])


def test_vanilla_uses_class_labels():
    search = VanillaCounterfactual(LabelledModel(), penalty=0.0, mad=np.ones(2), max_iter=2)
    assert np.isclose(search.explain(np.zeros(2), target_class="yes").prediction, 0.1, atol=1e-4)
    with pytest.raises(ValueError, match="Unknown class labels"):
        search.explain(np.zeros(2), target_class=1)


def test_penalty_decays_while_the_threshold_is_not_reached():
    search = VanillaCounterfactual(
        StuckModel(),
        penalty=0.5,
        penalty_decay=0.5,
        steps_per_penalty=2,
        mad=np.ones(2),
        max_iter=6,
    )
    assert search.explain(np.zeros(2), target_class=1).penalty == 0.5 * 0.5**2


def finite_differences(model, x, column, h=1e-6):
    shifts = h * np.identity(len(x))
    return (
        model.predict_proba(x + shifts)[:, column] - model.predict_proba(x - shifts)[:, column]
    ) / (2 * h)


@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic", "identity"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_mlp_gradient_is_exact(activation, n_classes):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = np.arange(60) % n_classes
    model = MLPClassifier((5, 4), activation=activation, max_iter=50, random_state=0).fit(X, y)
    x = np.array([0.3, -0.2, 0.1])
    for column in range(n_classes):
        p, gradient = probability_gradient(model, x, column)
        assert np.isclose(p, model.predict_proba(x.reshape(1, -1))[0, column])
        assert np.allclose(gradient, finite_differences(model, x, column), atol=1e-6)


def test_other_models_use_finite_differences():
    p, gradient = probability_gradient(StuckModel(), np.zeros(2), 1)
    assert np.isclose(p, 0.1) and np.allclose(gradient, [1e-3, 1e-3])


def test_vanilla_moves_towards_target(toy_data, sk_model):
    X, _ = toy_data
    start = np.array([0.2, 7.25])
    search = VanillaCounterfactual(sk_model, threshold=0.6).fit(X)
    result = search.explain(start, 0)
    assert result.converged and result.prediction >= 0.6
    assert np.allclose(search.mad_, median_absolute_deviation(X))
    search.fit(10 * X)  # refitting recomputes the MAD
    assert np.allclose(search.mad_, 10 * median_absolute_deviation(X))
