import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier

from reface.face import (
    FACE,
    PRESETS,
    KDEDensity,
    KNNDensity,
    KNNGraph,
    NegLog,
    NonDecreasing,
    PlainWeight,
    RadiusGraph,
    preset_kwargs,
)
from reface.face.presets import describe_preset


def test_explain_line(line_data, step_model):
    X, y = line_data
    face = FACE(step_model, "egraph", epsilon=1.0, edge_weight=PlainWeight()).fit(X, y)
    cfs = face.explain(0, target_class=1)
    assert [c.index for c in cfs] == [3, 4, 5]
    assert cfs[0].path == [0, 1, 2, 3] and np.isclose(cfs[0].distance, 3)
    assert face.explain(X[0], 1)[0].index == 3  # by point


def test_target_rules(line_data, step_model):
    X, y = line_data
    y_flipped = y.copy()
    y_flipped[3] = 0
    kw = dict(epsilon=1.0, edge_weight=PlainWeight())
    by_label = FACE(step_model, "egraph", target_rule="label", **kw).fit(X, y_flipped)
    assert [c.index for c in by_label.explain(0, 1)] == [4, 5]
    by_pred = FACE(step_model, "egraph", **kw).fit(X, y_flipped)
    assert [c.index for c in by_pred.explain(0, 1)] == [3, 4, 5]


def test_individual_conditions(line_data, step_model):
    X, y = line_data
    face = FACE(step_model, "egraph", epsilon=1.0, edge_weight=PlainWeight()).fit(X, y)
    assert face.explain(5, 0)  # can move left
    assert face.explain(5, 0, individual_conditions=NonDecreasing([0])) == []


def test_negative_weights_rejected(line_data, step_model):
    X, y = line_data
    with pytest.raises(ValueError, match="negative"):
        FACE(
            step_model,
            "egraph",
            epsilon=1.5,
            edge_weight=PlainWeight(lambda d: -d),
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
        preset, sk_model, method, prediction_threshold=0.75, clip_negative_weights=0.0, **kw
    )
    face.fit(X, y)
    assert face.explain(len(X) - 1, 0)


def test_preset_settings():
    knn = preset_kwargs("2019v1", "knn", n_neighbours=3, epsilon=0.5)
    assert knn["graph_builder"].epsilon is None and knn["symmetrise"] == "union"
    assert not knn["graph_builder"].conditions_before_selection
    kde = preset_kwargs("2020v1", "kde", epsilon=0.5, density_threshold=0.1)
    assert kde["density_threshold"] == 0.1 and kde["target_rule"] == "prediction"
    assert "density_quantile" not in kde  # an explicit threshold replaces the quantile
    assert preset_kwargs("2019v2", "kde", epsilon=0.5)["density_quantile"] == 0.1
    assert preset_kwargs("2020v1", "kde", epsilon=0.5)["density_quantile"] is None
    with pytest.raises(ValueError, match="requires epsilon"):
        preset_kwargs("2020v1", "egraph")


def test_knn_density(toy_data, sk_model):
    X, y = toy_data
    face = FACE(sk_model, "kde", epsilon=0.5, density=KNNDensity(5), density_threshold=0.05).fit(
        X, y
    )
    found = face.explain(len(X) - 1, 0)
    assert found and all(c.density >= 0.05 for c in found)


def test_builder_parameters(step_model):
    face = FACE(step_model, "knn", n_neighbours=3, epsilon=1.0)
    assert (face.n_neighbours, face.epsilon) == (3, 1.0)
    assert FACE(step_model).n_neighbours == 10
    with pytest.raises(ValueError, match="graph builder"):
        FACE(step_model, graph_builder=KNNGraph(3), epsilon=1.0)
    with pytest.raises(ValueError, match="n_neighbours"):
        FACE(step_model, "egraph", n_neighbours=3, epsilon=1.0)


def test_clip_negative_weights(line_data, step_model):
    X, y = line_data
    kw = dict(epsilon=1.5, edge_weight=PlainWeight(lambda d: d - 1.2))
    with pytest.warns(UserWarning, match="clipped"):
        face = FACE(step_model, "egraph", clip_negative_weights=0.0, **kw).fit(X, y)
    assert face.n_clipped_ > 0 and face.graph_.data.min() == 0
    assert face.explain(0, 1)
    with pytest.raises(ValueError):
        FACE(step_model, "egraph", clip_negative_weights=-1.0, **kw)


@pytest.mark.parametrize("symmetrise", [None, "union", "mutual"])
def test_individual_conditions_match_edge_conditions(line_data, step_model, symmetrise):
    """A condition removes the same edges whether given at fit time or per query.

    (kNN graphs may select different neighbours when conditions are known in
    advance, so the test uses an ε-graph.)
    """
    X, y = line_data
    kw = dict(epsilon=1.5, edge_weight=PlainWeight())
    condition = NonDecreasing([0])
    fixed = FACE(step_model, "egraph", edge_conditions=condition, symmetrise=symmetrise, **kw)
    fixed.fit(X, y)
    personalised = (
        FACE(step_model, "egraph", symmetrise=symmetrise, **kw)
        .fit(X, y)
        .personalised_graph(condition)
    )
    assert (fixed.graph_ != personalised).nnz == 0


def test_conditions_apply_after_symmetrising(line_data, step_model):
    X, y = line_data
    face = FACE(
        step_model,
        n_neighbours=1,
        symmetrise="union",
        edge_conditions=NonDecreasing([0]),
        edge_weight=PlainWeight(),
    ).fit(X, y)
    assert all(i < j for i, j in face.edges())  # no edge moves left


def test_symmetrise(line_data, step_model):
    X, y = line_data
    kw = dict(n_neighbours=1, edge_weight=PlainWeight())
    directed = {tuple(e) for e in FACE(step_model, **kw).fit(X, y).edges()}
    assert directed == {(0, 1), (1, 0), (2, 1), (3, 2), (4, 3), (5, 4)}
    union = {tuple(e) for e in FACE(step_model, symmetrise="union", **kw).fit(X, y).edges()}
    assert union == directed | {(j, i) for i, j in directed}
    mutual = {tuple(e) for e in FACE(step_model, symmetrise="mutual", **kw).fit(X, y).edges()}
    assert mutual == {(0, 1), (1, 0)}


def test_reference_alias():
    assert describe_preset("reference") == describe_preset("2020v1") == "reference implementation"
    assert preset_kwargs("reference", "knn").keys() == preset_kwargs("2020v1", "knn").keys()
    with pytest.raises(ValueError, match="Unknown preset"):
        describe_preset("1999v1")


def test_refit_recomputes_densities(toy_data, sk_model):
    X, y = toy_data
    face = FACE(sk_model, "kde", epsilon=0.5, density_threshold=1e-3).fit(X, y)
    face.explain(0, 0)
    face.fit(X[:300], y[:300])
    assert face.densities_.shape == (300,)
    assert np.array_equal(
        face.candidate_mask(0),
        FACE(sk_model, "kde", epsilon=0.5, density_threshold=1e-3)
        .fit(X[:300], y[:300])
        .candidate_mask(0),
    )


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


def test_density_quantile(toy_data, sk_model):
    X, y = toy_data
    face = FACE(sk_model, "kde", epsilon=0.5, density_quantile=0.5).fit(X, y)
    assert face.density_threshold_ == np.median(face.densities_)
    found = face.explain(len(X) - 1, 0)
    assert found and all(c.density >= face.density_threshold_ for c in found)
    preset = FACE.from_preset("2019v2", sk_model, "kde", epsilon=0.5, density_quantile=0.5)
    assert preset.density_threshold is None and preset.density_quantile == 0.5
    with pytest.raises(ValueError, match="not both"):
        FACE(sk_model, "kde", epsilon=0.5, density_threshold=0.1, density_quantile=0.5)


def test_relative_neglog_avoids_negative_weights(toy_data, sk_model):
    X, y = toy_data
    with pytest.raises(ValueError, match="negative"):
        FACE(sk_model, n_neighbours=10, epsilon=0.8).fit(X, y)
    face = FACE(sk_model, n_neighbours=10, epsilon=0.8, weight_transform=NegLog(relative=True))
    assert face.fit(X, y).graph_.data.min() >= 0 and face.explain(len(X) - 1, 0)


def test_counterfactuals_report_densities(toy_data, sk_model):
    X, y = toy_data
    face = FACE(sk_model, "kde", epsilon=0.5).fit(X, y)
    found = face.explain(len(X) - 1, 0)
    assert found and all(c.density == face.densities_[c.index] for c in found)
    assert (
        FACE(sk_model, epsilon=0.8, clip_negative_weights=0)
        .fit(X, y)
        .explain(len(X) - 1, 0)[0]
        .density
        is None
    )
    assert "density_quantile=None" in repr(face)


def test_duplicate_points_with_relative_neglog(line_data, step_model):
    X, y = line_data
    X, y = np.vstack([X, X[:1]]), np.append(y, y[0])  # a duplicate point
    for method in ("knn", "egraph"):
        kw = dict(n_neighbours=2) if method == "knn" else dict(epsilon=1.5)
        face = FACE(step_model, method, weight_transform=NegLog(relative=True), **kw).fit(X, y)
        assert np.all(np.isfinite(face.graph_.data)) and face.explain(0, 1)


def test_start_index(line_data, step_model):
    X, y = line_data
    face = FACE(step_model, "egraph", epsilon=1.0, edge_weight=PlainWeight()).fit(X, y)
    assert [c.index for c in face.explain(-6, 1)] == [c.index for c in face.explain(0, 1)]
    assert all(c.index != 5 and c.path[0] == 5 for c in face.explain(-1, 0))
    with pytest.raises(IndexError):
        face.explain(6, 1)
    with pytest.raises(TypeError):
        face.explain(0.7, 1)
    with pytest.raises(ValueError, match="row of the fitted data"):
        face.explain(np.array([0.5, 0.0]), 1)
    assert len(face.explain(0, 1, n_counterfactuals=2)) == 2
    many = face.explain_many([0, X[1], -6], 1)
    assert sorted(many) == [0, 1]
    assert [c.index for c in many[0]] == [c.index for c in face.explain(0, 1)]


def test_counterfactuals_do_not_share_the_data(line_data, step_model):
    X, y = line_data
    face = FACE(step_model, "egraph", epsilon=1.0, edge_weight=PlainWeight()).fit(X, y)
    counterfactual = face.explain(0, 1)[0]
    counterfactual.x[0] = 100
    assert face.X_[counterfactual.index, 0] != 100


def test_repeated_edges_are_dropped(line_data, step_model):
    class Repeating(RadiusGraph):
        def edges(self, X, condition=None):
            sources, targets, lengths = super().edges(X, condition)
            return (np.r_[sources, sources], np.r_[targets, targets], np.r_[lengths, lengths])

    X, y = line_data
    face = FACE(step_model, "egraph", graph_builder=Repeating(1.0), edge_weight=PlainWeight())
    assert np.allclose(face.fit(X, y).graph_.data, 1)  # not summed


def test_knn_density_values():
    X = np.array([[0.0], [1.0], [3.0]])
    density = KNNDensity(2).fit(X)
    # the ball around 0 holding 2 points has radius 1: 2 / (3 * V_1 * 1) with V_1 = 2
    assert np.isclose(density.density(np.array([[0.0]]))[0], 2 / 6)
    with pytest.raises(ValueError, match="between 2"):
        KNNDensity(1).fit(X)


def test_kde_bandwidth_does_not_depend_on_row_order(toy_data):
    X, _ = toy_data
    shuffled = X[np.random.default_rng(1).permutation(len(X))]
    assert KDEDensity().fit(X).bandwidth_ == KDEDensity().fit(shuffled).bandwidth_


def test_error_suggests_relative_neglog(toy_data, sk_model):
    X, y = toy_data
    with pytest.raises(ValueError, match="relative=True"):
        FACE(sk_model, n_neighbours=10, epsilon=0.8).fit(X, y)


def test_density_threshold_requires_a_density_estimator(step_model):
    with pytest.raises(ValueError, match="density estimator"):
        FACE(step_model, "knn", density_quantile=0.1)
    with pytest.raises(ValueError, match="density estimator"):
        FACE(step_model, "egraph", epsilon=1.0, density_threshold=0.1)
    FACE(step_model, "knn", density=KNNDensity(), density_quantile=0.1)


def test_preset_arguments_are_checked(step_model):
    with pytest.raises(ValueError, match="does not use n_neighbours"):
        preset_kwargs("2020v1", "egraph", n_neighbours=5, epsilon=1.0)
    with pytest.raises(ValueError, match="requires epsilon"):
        preset_kwargs("2020v1", "kde")
    with pytest.raises(ValueError, match="graph builder"):
        preset_kwargs("2020v1", "knn", n_neighbours=5, graph_builder=KNNGraph(3))
    # A graph builder replaces epsilon.
    kwargs = preset_kwargs("2020v1", "kde", graph_builder=RadiusGraph(2.0))
    assert kwargs["graph_builder"].epsilon == 2.0
    face = FACE.from_preset("2020v1", step_model, "egraph", graph_builder=RadiusGraph(1.0))
    assert face.epsilon == 1.0
