import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from reface.face import (
    FACE,
    PRESETS,
    ConstantWeight,
    FaceConf,
    NonDecreasing,
    PlainWeight,
    RadiusGraph,
    preset_kwargs,
)
from reface.face.presets import describe_preset


def test_explain_line(line_data, step_model):
    X, y = line_data
    face = FACE(
        step_model, "egraph", epsilon=1.0, edge_weight=PlainWeight(), weight_transform=lambda d: d
    ).fit(X, y)
    cfs = face.explain(0, target_class=1)
    assert [c.index for c in cfs] == [3, 4, 5]
    assert cfs[0].path == [0, 1, 2, 3] and np.isclose(cfs[0].distance, 3)
    assert face.explain(X[0], 1)[0].index == 3  # by point


def test_target_rules(line_data, step_model):
    X, y = line_data
    y_flipped = y.copy()
    y_flipped[3] = 0
    kw = dict(epsilon=1.0, edge_weight=PlainWeight(), weight_transform=lambda d: d)
    by_label = FACE(step_model, "egraph", target_rule="label", **kw).fit(X, y_flipped)
    assert [c.index for c in by_label.explain(0, 1)] == [4, 5]
    by_pred = FACE(step_model, "egraph", **kw).fit(X, y_flipped)
    assert [c.index for c in by_pred.explain(0, 1)] == [3, 4, 5]


def test_individual_conditions(line_data, step_model):
    X, y = line_data
    face = FACE(
        step_model, "egraph", epsilon=1.0, edge_weight=PlainWeight(), weight_transform=lambda d: d
    ).fit(X, y)
    assert face.explain(5, 0)  # can move left
    assert face.explain(5, 0, individual_conditions=NonDecreasing([0])) == []


def test_negative_weights_rejected(line_data, step_model):
    X, y = line_data
    with pytest.raises(ValueError, match="negative"):
        FACE(
            step_model,
            "egraph",
            epsilon=1.5,
            edge_weight=PlainWeight(),
            weight_transform=lambda d: -d,
        ).fit(X, y)


def test_requires_epsilon(step_model):
    with pytest.raises(ValueError):
        FACE(step_model, "egraph")


@pytest.mark.parametrize("preset", sorted(PRESETS))
@pytest.mark.parametrize("method", ["kde", "egraph", "knn"])
def test_presets_construct_and_run(preset, method, toy_data, sk_model):
    X, y = toy_data
    kw = dict(n_neighbours=10, epsilon=0.8) if method == "knn" else dict(epsilon=0.5)
    face = FACE.from_preset(
        preset,
        sk_model,
        method,
        prediction_threshold=0.75,
        config=FaceConf().but(reject_negative_weights=False),
        solver="python",
        **kw,
    )
    face.fit(X, y)
    face.explain(len(X) - 1, 0)


def test_knn_radius_method(toy_data, sk_model):
    X, y = toy_data
    face = FACE.from_preset(
        "2019v2", sk_model, "knn_radius", n_neighbours=5, epsilon=0.5, density_threshold=-0.5
    ).fit(X, y)
    assert face.explain(len(X) - 1, 0)


def test_kde_preset_is_deterministic(toy_data, sk_model):
    X, y = toy_data
    a = FACE.from_preset("2021v1", sk_model, "kde", epsilon=0.5).fit(X, y).explain(len(X) - 1, 0)
    b = (
        FACE.from_preset("2021v1", sk_model, "kde", epsilon=0.5, solver="scipy")
        .fit(X, y)
        .explain(len(X) - 1, 0)
    )
    assert [c.index for c in a][:5] == [c.index for c in b][:5]
    assert np.allclose([c.distance for c in a], [c.distance for c in b])


def test_clip_negative_weights(line_data, step_model):
    X, y = line_data
    kw = dict(epsilon=1.5, edge_weight=PlainWeight(), weight_transform=lambda d: d - 1.2)
    with pytest.warns(UserWarning, match="clipped"):
        face = FACE(step_model, "egraph", clip_negative_weights=1e-12, **kw).fit(X, y)
    assert face.n_clipped_ > 0 and face.graph_.min_weight() > 0
    assert face.explain(0, 1)
    with pytest.raises(ValueError):
        FACE(step_model, "egraph", clip_negative_weights=0, **kw)


@pytest.mark.parametrize("config", [FaceConf(), FaceConf.none()])
def test_individual_conditions_match_edge_conditions(line_data, step_model, config):
    """A condition removes the same edges whether given at fit time or per query."""
    X, y = line_data
    kw = dict(
        graph_builder=RadiusGraph(1.0, symmetric=True),
        edge_weight=ConstantWeight(1.0),
        config=config.but(personalised_graph_is_directed=True),
        solver="python",
    )
    condition = NonDecreasing([0])
    fixed = FACE(step_model, "egraph", edge_conditions=condition, **kw).fit(X, y)
    personalised = FACE(step_model, "egraph", **kw).fit(X, y).personalised_graph(condition)
    assert personalised.weights == fixed.graph_.weights


def test_reference_alias():
    assert describe_preset("reference") == describe_preset("2020v1") == PRESETS["2020v1"]
    assert preset_kwargs("reference", "knn").keys() == preset_kwargs("2020v1", "knn").keys()
    with pytest.raises(ValueError, match="Unknown preset"):
        describe_preset("1999v1")


def test_refit_recomputes_density_statistic(toy_data, sk_model):
    X, y = toy_data
    face = FACE(sk_model, "kde", epsilon=0.5, density_threshold=1e-3).fit(X, y)
    face.explain(0, 0)
    face.fit(X[:300], y[:300])
    assert face.density_statistic().shape == (300,)
    assert np.array_equal(
        face.candidate_mask(0),
        FACE(sk_model, "kde", epsilon=0.5, density_threshold=1e-3)
        .fit(X[:300], y[:300])
        .candidate_mask(0),
    )


def test_solvers_receive_include_sink_nodes(step_model):
    config = FaceConf().but(include_sink_nodes=False)
    for solver in ("scipy", "python"):
        face = FACE(step_model, "egraph", epsilon=1.0, solver=solver, config=config)
        assert face.solver.include_sink_nodes is False


def test_class_labels_are_mapped_to_columns(toy_data):
    """Labels other than 0, ..., n_classes - 1 are matched through ``classes_``."""
    X, y = toy_data
    labels = np.where(y == 1, "good", "bad")
    model = MLPClassifier(max_iter=2000, random_state=0).fit(X, labels)
    face = FACE(model, "kde", epsilon=0.5, target_rule="label").fit(X, labels)
    reference = FACE(
        MLPClassifier(max_iter=2000, random_state=0).fit(X, y),
        "kde",
        epsilon=0.5,
        target_rule="label",
    ).fit(X, y)
    found = face.explain(len(X) - 1, "bad")
    assert [c.index for c in found] == [c.index for c in reference.explain(len(X) - 1, 0)]
    assert all(labels[c.index] == "bad" for c in found)
    with pytest.raises(ValueError, match="Unknown class labels"):
        face.explain(len(X) - 1, 0)
