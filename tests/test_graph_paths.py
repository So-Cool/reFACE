import numpy as np
import pytest
from scipy.sparse import csr_matrix

from reface.face import (
    Immutable,
    KNNGraph,
    NonDecreasing,
    RadiusGraph,
    shortest_paths,
    symmetrise,
)


def as_dict(edges):
    sources, targets, lengths = edges
    return {(int(i), int(j)): float(d) for i, j, d in zip(sources, targets, lengths, strict=True)}


def neighbours(edges, node):
    return {j for i, j in as_dict(edges) if i == node}


def test_knn_selects_nearest(line_data):
    X, _ = line_data
    edges = KNNGraph(2).edges(X)
    assert neighbours(edges, 0) == {1, 2}
    assert neighbours(edges, 3) == {2, 4}
    assert as_dict(edges)[(0, 1)] == 1 and as_dict(edges)[(0, 2)] == 2


def test_knn_ties_follow_row_order(line_data):
    X, _ = line_data
    assert neighbours(KNNGraph(1).edges(X), 2) == {1}  # 1 and 3 are equally close


def test_knn_needs_neighbours():
    with pytest.raises(ValueError):
        KNNGraph(0)


def test_knn_threshold_and_conditions(line_data):
    X, _ = line_data
    assert neighbours(KNNGraph(3, epsilon=1.5).edges(X), 2) == {1, 3}
    edges = KNNGraph(2).edges(X, NonDecreasing([0]))
    assert neighbours(edges, 2) == {3, 4}  # only moves to the right


def test_knn_conditions_after_selection(line_data):
    X, _ = line_data
    builder = KNNGraph(2, conditions_before_selection=False)
    edges = builder.edges(X, NonDecreasing([0]))
    assert neighbours(edges, 2) == {1, 3}  # selection ignores the condition


def test_radius_graph(line_data):
    X, _ = line_data
    edges = as_dict(RadiusGraph(1.0).edges(X))
    assert set(edges) == {(i, i + 1) for i in range(5)} | {(i + 1, i) for i in range(5)}
    assert len(as_dict(RadiusGraph().edges(X))) == 30


def test_symmetrise():
    edges = (np.array([0, 1, 2]), np.array([1, 0, 1]), np.array([1.0, 1.0, 2.0]))
    assert symmetrise(edges, None) is edges
    assert as_dict(symmetrise(edges, "union")) == {(0, 1): 1, (1, 0): 1, (1, 2): 2, (2, 1): 2}
    assert as_dict(symmetrise(edges, "mutual")) == {(0, 1): 1, (1, 0): 1}
    repeated = (np.array([0, 0]), np.array([1, 1]), np.array([1.0, 1.0]))
    assert as_dict(symmetrise(repeated, "mutual")) == {}  # 1 -> 0 does not exist
    with pytest.raises(ValueError):
        symmetrise(edges, "both")


def test_shortest_paths():
    graph = csr_matrix(
        (np.array([1.0, 1.0, 3.0, 0.0]), (np.array([0, 1, 0, 2]), np.array([1, 2, 2, 3]))),
        shape=(5, 5),
    )
    paths = shortest_paths(graph, 0)
    assert np.allclose(paths.distances[:4], [0, 1, 2, 2]) and np.isinf(paths.distances[4])
    assert list(paths.reachable()) == [1, 2, 3]
    assert paths.path(3) == [0, 1, 2, 3]  # the zero-weight edge 2 -> 3 is kept
    assert paths.path(4) == []


def test_shortest_paths_reject_negative_weights():
    graph = csr_matrix(np.array([[0, -1.0], [0, 0]]))
    with pytest.raises(ValueError):
        shortest_paths(graph, 0)


def test_immutable_condition():
    c = Immutable([1])
    assert c([0, 1], [5, 1]) and not c([0, 1], [0, 2])
    both = c & NonDecreasing([0])
    assert both([0, 1], [5, 1]) and not both([5, 1], [0, 1])
    reversed_ = (lambda s, t: t[0] >= s[0]) & c  # a plain function on the left
    assert reversed_([0, 1], [5, 1]) and not reversed_([5, 1], [0, 1])
