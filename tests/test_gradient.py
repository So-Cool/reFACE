import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from reface.data import make_gradient_data
from reface.gradient import (
    DensityWeightedAscent,
    GradientExplainer,
    LaplacianPreconditionedField,
    LassoPath,
    SimilarityProjectedAscent,
)


def setup():
    X, y = make_gradient_data((0, 1))
    model = MLPClassifier(max_iter=2000, random_state=0).fit(X, y)
    return GradientExplainer(model, X), model


def test_gradient_matches_model():
    explainer, model = setup()
    g = explainer.probability_gradient(np.array([1.0, 2.0]), 0)
    assert g.shape == (2,) and np.all(np.isfinite(g))


def test_optimisers_increase_target_probability():
    explainer, model = setup()
    start = np.array([0.0, 8.0])
    before = explainer.probability(start, 0)
    for optimiser in [
        DensityWeightedAscent(n_steps=300, step_size=0.05),
        SimilarityProjectedAscent(n_steps=200),
    ]:
        result = explainer.explain(start, 0, optimiser)
        assert result.prediction > before
        assert len(result.trajectory) >= 2


def test_laplacian_field_direction():
    explainer, _ = setup()
    field = LaplacianPreconditionedField(gamma=0.1, delta=1.0)
    d = field.direction(explainer, np.array([0.0, 8.0]), 1)
    assert d.shape == (2,) and np.all(np.isfinite(d))
    field = LaplacianPreconditionedField(n_steps=5, stop_probability=1.1)
    result = explainer.explain(np.array([0.0, 8.0]), 1, field)
    assert len(result.trajectory) == 6


def test_lasso_path():
    explainer, _ = setup()
    path = LassoPath(np.linspace(0.001, 0.5, 5)).path(explainer, np.array([0.0, 8.0]), 0)
    assert path.changes.shape == (5, 2)
    assert np.all(path.classes == 0)


class NaNModel:
    """A classifier whose probabilities are NaN away from the origin."""

    def predict_proba(self, X):
        X = np.atleast_2d(X)
        p = np.where(np.abs(X).sum(axis=1) > 0.5, np.nan, 0.4)
        return np.c_[1 - p, p]

    def predict(self, X):
        return np.zeros(len(np.atleast_2d(X)), dtype=int)


def test_nan_probability_raises():
    X, _ = make_gradient_data((0, 1))
    explainer = GradientExplainer(NaNModel(), X)
    assert explainer.probability(np.zeros(2), 1) == 0.4
    with pytest.raises(ValueError, match="probability nan"):
        explainer.probability(np.ones(2), 1)
    start = np.array([0.0, 8.0])
    for optimiser in [
        SimilarityProjectedAscent(n_steps=10),
        DensityWeightedAscent(n_steps=10),
        LaplacianPreconditionedField(n_steps=10),
    ]:
        with pytest.raises(ValueError, match="probability nan"):
            explainer.explain(start, 1, optimiser)
    # Without the check the lasso path would run max_passes passes per value.
    with pytest.raises(ValueError, match="probability nan"):
        LassoPath(np.linspace(0.001, 0.5, 3)).path(explainer, start, 1)


class FlatModel:
    """A classifier whose probabilities never change."""

    def predict_proba(self, X):
        return np.tile([0.6, 0.4], (len(np.atleast_2d(X)), 1))

    def predict(self, X):
        return np.zeros(len(np.atleast_2d(X)), dtype=int)


def test_flat_model_stops_without_nan():
    X, _ = make_gradient_data((0, 1))
    explainer = GradientExplainer(FlatModel(), X)
    start = np.array([0.0, 8.0])
    for optimiser in [
        SimilarityProjectedAscent(n_steps=10),
        LaplacianPreconditionedField(n_steps=10),
    ]:
        result = explainer.explain(start, 1, optimiser)
        assert np.all(np.isfinite(result.trajectory)) and result.n_steps == 0


class LogisticModel:
    """P(class 1) = sigmoid(x_0)."""

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-np.atleast_2d(X)[:, 0]))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (np.atleast_2d(X)[:, 0] > 0).astype(int)


def test_lasso_path_restarts_only_without_progress():
    X = np.array([[-2.0, 0.0], [-1.0, 1.0], [1.0, 0.0], [2.0, 1.0]])
    explainer = GradientExplainer(LogisticModel(), X)
    start = np.array([-2.0, 0.0])
    x, restarts = LassoPath()._single(explainer, start, 1, 0.001)
    assert restarts == 0 and explainer.probability(x, 1) > 0.51 and x[1] == 0
    # With a large regularisation no feature changes, so the search restarts
    # and moves towards the nearest training point of the target class.
    x, restarts = LassoPath()._single(explainer, start, 1, 10.0)
    assert restarts > 0 and explainer.probability(x, 1) > 0.51
    path = LassoPath([0.001, 10.0]).path(explainer, start, 1)
    assert path.breakpoint == 10.0


def test_laplacian_field_stops_at_target():
    explainer, _ = setup()
    start = np.array([0.0, 8.0])
    result = explainer.explain(start, 1, LaplacianPreconditionedField(stop_probability=0.0))
    assert result.n_steps == 0


def test_gradient_explainer_uses_class_labels():
    X, y = make_gradient_data((0, 1))
    labels = np.where(y == 1, "one", "zero")
    model = MLPClassifier(max_iter=2000, random_state=0).fit(X, labels)
    explainer = GradientExplainer(model, X)
    result = explainer.explain(np.array([0.0, 8.0]), "zero", SimilarityProjectedAscent(n_steps=5))
    assert result.prediction == explainer.probability(
        result.counterfactual, 1
    )  # "zero" is column 1
    path = LassoPath(np.linspace(0.001, 0.5, 2)).path(explainer, np.array([0.0, 8.0]), "zero")
    assert set(path.classes) <= {"one", "zero"}


def test_lasso_path_without_target_points():
    X = np.array([[-2.0, 0.0], [-1.0, 1.0]])
    explainer = GradientExplainer(FlatModel(), X)
    x, restarts = LassoPath()._single(explainer, X[0], 1, 10.0)  # FlatModel predicts class 0
    assert restarts == 0 and np.array_equal(x, X[0])


def test_similarity_projection_steps():
    X, y = make_gradient_data()
    model = MLPClassifier(max_iter=2000, random_state=0).fit(X, y)
    explainer = GradientExplainer(model, X)
    start = np.array([0.0, 8.0])
    plain = explainer.explain(start, 0, SimilarityProjectedAscent(n_steps=3, projection_steps=0))
    projected = explainer.explain(start, 0, SimilarityProjectedAscent(n_steps=3))
    assert len(plain.trajectory) == len(projected.trajectory) == 4
    # Every step moves by step_size along the probability gradient without projection.
    assert np.allclose(np.linalg.norm(np.diff(plain.trajectory, axis=0), axis=1), 0.1)
    assert not np.allclose(plain.counterfactual, projected.counterfactual)
