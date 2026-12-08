import math

import numpy as np
import pytest

from reface.face.weights import (
    ConstantWeight,
    DensityWeight,
    EpsilonWeight,
    KNNWeight,
    NegLog,
    PlainWeight,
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


def test_knn_weight_formula():
    density = 10 / (100 * math.pi * D**2)  # k / (N V_2 d^2)
    assert np.allclose(KNNWeight().compute(D, P, P, ctx()), -D * np.log(density))


def test_knn_weight_unit_volume_dimension():
    density = 10 / (100 * 2.0 * D)  # V_1 = 2
    got = KNNWeight(volume_dimension=1).compute(D, P, P, ctx())
    assert np.allclose(got, -D * np.log(density))
    assert np.allclose(
        KNNWeight(n_neighbours=1).compute(D, P, P, ctx()), EpsilonWeight().compute(D, P, P, ctx())
    )


def test_epsilon_weight_formula():
    density = 1 / (100 * math.pi * D**2)  # 1 / (N V_2 d^2)
    got = EpsilonWeight().compute(D, P, P, ctx())
    assert np.allclose(got, -D * np.log(density))
    assert np.allclose(got, EpsilonWeight().compute(D, P, P, ctx(epsilon=5.0)))  # ε-independent


def test_weights_in_high_dimensions():
    got = KNNWeight(volume_dimension=784).compute(D, P, P, ctx(n_features=784))
    assert np.all(np.isfinite(got))


def test_plain_constant_and_callable_transform():
    assert np.allclose(PlainWeight().compute(D, P, P, ctx()), D)
    assert np.allclose(PlainWeight(np.square).compute(D, P, P, ctx()), D**2)
    assert np.allclose(ConstantWeight().compute(D, P, P, ctx()), 0.5)
    t = as_transform(lambda x: x**2)
    assert np.allclose(t(D), D**2)


def test_density_weight_uses_midpoints():
    src = np.array([[0.0, 0.0]])
    tgt = np.array([[2.0, 0.0]])
    seen = {}

    def log_density(points):
        seen["p"] = points
        return np.log([0.5])

    w = DensityWeight().compute(np.array([2.0]), src, tgt, ctx(midpoint_log_density=log_density))
    assert np.allclose(seen["p"], [[1.0, 0.0]])
    assert np.allclose(w, -np.log(0.5) * 2)
    with pytest.raises(ValueError):
        DensityWeight().compute(D, P, P, ctx())


def test_relative_neglog():
    t = NegLog(relative=True)
    assert np.allclose(t(np.array([1.0, 2.0, 4.0])), -np.log([0.25, 0.5, 1.0]))
    assert np.allclose(t.from_log(np.log([1.0, 2.0, 4.0])), -np.log([0.25, 0.5, 1.0]))
    weights = KNNWeight().compute(D, P, P, ctx(transform=t))
    assert weights.min() >= 0 and np.isclose(weights[0], 0)  # the shortest edge is densest
