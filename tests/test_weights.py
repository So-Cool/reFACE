import math

import numpy as np
import pytest

from reface.face.weights import (
    ConstantWeight,
    DensityWeight,
    NegLog,
    PaperEpsilonWeight,
    PaperKNNWeight,
    PlainWeight,
    SajamaEpsilonWeight,
    SajamaKNNWeight,
    WeightContext,
    as_transform,
    log_unit_ball_volume,
)


def ctx(**kw):
    base = dict(n_samples=100, n_features=2, transform=NegLog(), n_neighbours=10, epsilon=0.5)
    base.update(kw)
    return WeightContext(**base)


D = np.array([0.1, 0.3, 0.5])
P = np.zeros((3, 2))


def test_unit_ball_volume():
    assert math.isclose(math.exp(log_unit_ball_volume(2)), math.pi)
    assert math.isclose(math.exp(log_unit_ball_volume(3)), 4 / 3 * math.pi)
    assert np.isfinite(log_unit_ball_volume(784))


def test_paper_knn_matches_formula():
    r = 10 / (100 * math.pi)
    expected = -np.log(r / D) * D
    assert np.allclose(PaperKNNWeight().compute(D, P, P, ctx()), expected)


def test_paper_knn_volume_dimension_one_is_mnist_weight():
    r = 10 / (100 * 2.0)  # eta_1 = 2
    expected = -D * np.log(r / D)
    got = PaperKNNWeight(volume_dimension=1).compute(D, P, P, ctx())
    assert np.allclose(got, expected)


def test_paper_epsilon_matches_formula():
    expected = -np.log(0.5**2 / D) * D
    assert np.allclose(PaperEpsilonWeight().compute(D, P, P, ctx()), expected)


def test_sajama_formulas():
    c = (10 / (100 * math.pi)) ** 0.5
    assert np.allclose(SajamaKNNWeight().compute(D, P, P, ctx()), D * -np.log(c / D**2))
    assert np.allclose(SajamaEpsilonWeight().compute(D, P, P, ctx()), D * -np.log((0.5 / D) ** 2))


def test_plain_constant_and_callable_transform():
    assert np.allclose(PlainWeight().compute(D, P, P, ctx()), -np.log(D))
    assert np.allclose(ConstantWeight().compute(D, P, P, ctx()), 0.5)
    t = as_transform(lambda x: x**2)
    assert np.allclose(PlainWeight().compute(D, P, P, ctx(transform=t)), D**2)


def test_density_weight_uses_midpoints():
    src = np.array([[0.0, 0.0]])
    tgt = np.array([[2.0, 0.0]])
    seen = {}

    def density(points):
        seen["p"] = points
        return np.array([0.5])

    w = DensityWeight().compute(np.array([2.0]), src, tgt, ctx(midpoint_density=density))
    assert np.allclose(seen["p"], [[1.0, 0.0]])
    assert np.allclose(w, -np.log(0.5) * 2)
    with pytest.raises(ValueError):
        DensityWeight().compute(D, P, P, ctx())
