import numpy as np
import pytest

from reface.face import (
    ConstantWeight,
    Dijkstra,
    FaceConf,
    Immutable,
    KNNGraph,
    NonDecreasing,
    RadiusGraph,
    ScipyDijkstra,
    kernel_to_graph,
)
from reface.face.weights import NegLog, WeightContext


def ctx(X, k=None, eps=None, transform=None):
    return WeightContext(len(X), X.shape[1], transform or NegLog(), k, eps)


def identity_weight():
    from reface.face.weights import CallableWeight

    return CallableWeight(lambda d, s, t, c: d)


def test_knn_selects_nearest(line_data):
    X, _ = line_data
    K = KNNGraph(2).build(X, identity_weight(), ctx(X, 2))
    assert set(np.flatnonzero(K[0])) == {1, 2}
    assert set(np.flatnonzero(K[3])) == {2, 4}
    assert np.allclose(K[0, [1, 2]], [1, 2])


def test_knn_threshold_and_conditions(line_data):
    X, _ = line_data
    K = KNNGraph(3, epsilon=1.5).build(X, identity_weight(), ctx(X, 3, 1.5))
    assert set(np.flatnonzero(K[2])) == {1, 3}
    cond = NonDecreasing([0])
    K = KNNGraph(2).build(X, identity_weight(), ctx(X, 2), condition=cond)
    assert set(np.flatnonzero(K[2])) == {3, 4}  # only moves to the right


def test_knn_conditions_after_selection(line_data):
    X, _ = line_data
    builder = KNNGraph(2, conditions_before_selection=False)
    K = builder.build(X, identity_weight(), ctx(X, 2), condition=NonDecreasing([0]))
    assert set(np.flatnonzero(K[2])) == {3}  # nearest were 1 and 3; 1 removed


def test_knn_edges_are_epsilon(line_data):
    X, _ = line_data
    builder = KNNGraph(2, epsilon=10.0, edges_are_epsilon=True)
    fixed_graph = builder.build(X, identity_weight(), ctx(X, 2, 10.0), config=FaceConf.none())
    assert np.all(fixed_graph[fixed_graph != 0] == 10.0)  # every edge has the threshold as length
    fixed = builder.build(X, identity_weight(), ctx(X, 2, 10.0))
    assert set(np.flatnonzero(fixed[0])) == {1, 2}


def test_radius_graph_directional_conditions(line_data):
    X, _ = line_data
    cond = NonDecreasing([0])
    sym = RadiusGraph(1.0, symmetric=True)
    fixed = sym.build(X, ConstantWeight(1.0), ctx(X, eps=1.0), condition=cond)
    assert fixed[0, 1] == 1 and fixed[1, 0] == 0
    bidirectional = sym.build(
        X, ConstantWeight(1.0), ctx(X, eps=1.0), condition=cond, config=FaceConf.none()
    )
    # c(x_i, x_j) evaluated for i > j only (moving left: infeasible) -> both removed
    assert bidirectional[0, 1] == 0 and bidirectional[1, 0] == 0


def test_zero_egraph_distance(line_data):
    from reface.face import AltEpsilonWeight

    X, _ = line_data
    g = RadiusGraph(1.5, symmetric=True)
    empty = g.build(X, AltEpsilonWeight(), ctx(X, eps=1.5), config=FaceConf.none())
    assert np.count_nonzero(empty) == 0


def test_kernel_to_graph_semantics():
    K = np.array([[0, 2.0, 0], [3.0, 0, 0], [0, 4.0, 0]])
    directed = kernel_to_graph(K, undirected=False)
    assert directed.weights == {(0, 1): 2.0, (1, 0): 3.0, (2, 1): 4.0}
    undirected = kernel_to_graph(K, undirected=True)
    assert undirected.weights[(0, 1)] == undirected.weights[(1, 0)] == 3.0  # later overwrites
    lower = kernel_to_graph(K, undirected=True, lower_triangle_only=True)
    assert set(lower.weights) == {(1, 0), (0, 1), (2, 1), (1, 2)}


def random_graph(seed=0, n=40):
    rng = np.random.default_rng(seed)
    K = rng.random((n, n)) * (rng.random((n, n)) < 0.15)
    np.fill_diagonal(K, 0)
    return kernel_to_graph(K, undirected=False)


@pytest.mark.parametrize("seed", range(5))
def test_solvers_agree(seed):
    g = random_graph(seed)
    a = ScipyDijkstra().solve(g, 0)
    b = Dijkstra().solve(g, 0)
    assert np.allclose(a.distances, b.distances)
    for node in b.order:
        path = b.path(node)
        assert path[0] == 0 and path[-1] == node
        assert np.isclose(
            sum(g.weights[(i, j)] for i, j in zip(path, path[1:], strict=False)), b.distances[node]
        )


def test_sink_nodes():
    K = np.zeros((3, 3))
    K[0, 1] = 1.0
    K[1, 2] = 1.0  # node 2 has no outgoing edges
    g = kernel_to_graph(K, undirected=False)
    assert 2 in Dijkstra(include_sink_nodes=True).solve(g, 0).order
    assert 2 not in Dijkstra(include_sink_nodes=False).solve(g, 0).order


@pytest.mark.parametrize("include_sink_nodes", [True, False])
def test_solvers_agree_on_sink_nodes(include_sink_nodes):
    K = np.zeros((4, 4))
    K[0, 1] = K[1, 2] = K[0, 3] = K[3, 1] = 1.0  # node 2 has no outgoing edges
    g = kernel_to_graph(K, undirected=False)
    python = Dijkstra(include_sink_nodes=include_sink_nodes).solve(g, 0)
    scipy = ScipyDijkstra(include_sink_nodes=include_sink_nodes).solve(g, 0)
    assert np.array_equal(python.distances, scipy.distances)
    assert sorted(python.order) == scipy.order
    assert (2 in scipy.order) is include_sink_nodes


def test_scipy_rejects_negative_weights():
    K = np.array([[0, -1.0], [0, 0]])
    with pytest.raises(ValueError):
        ScipyDijkstra().solve(kernel_to_graph(K, undirected=False), 0)


def test_immutable_condition():
    c = Immutable([1])
    assert c([0, 1], [5, 1]) and not c([0, 1], [0, 2])
    both = c & NonDecreasing([0])
    assert both([0, 1], [5, 1]) and not both([5, 1], [0, 1])
    reversed_ = (lambda s, t: t[0] >= s[0]) & c  # a plain function on the left
    assert reversed_([0, 1], [5, 1]) and not reversed_([5, 1], [0, 1])


def test_duplicate_points_have_no_nan_edges():
    from reface.face import AltKNNWeight

    X = np.array([[0.0, 0], [0, 0], [1, 0], [2, 0]])
    K = KNNGraph(2).build(X, AltKNNWeight(), ctx(X, 2))
    assert not np.isnan(K).any() and K[0, 1] == 0 and K[1, 0] == 0
