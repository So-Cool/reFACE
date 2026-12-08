"""Graph construction for FACE.

A :class:`GraphBuilder` turns data into a dense *kernel* matrix ``K``
where ``K[i, j] != 0`` is the weight of the directed edge ``i -> j``
(``0`` means the edge does not exist).
The kernel is then turned into a :class:`Graph` (adjacency lists plus weights)
on which shortest paths are computed.

Two builders are available:

* :class:`KNNGraph` implements the k-nearest-neighbour graph; and
* :class:`RadiusGraph` puts an edge between all pairs of points closer than
  ``epsilon``, giving rise to the ε-graph and KDE
  (:class:`~reface.face.weights.DensityWeight`) graphs.

The dense ``N x N`` representation needs ``O(N^2)`` memory
(about 32 MB for 2,000 points).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

from .conditions import evaluate_condition
from .config import FaceConf
from .weights import EdgeWeight, WeightContext

__all__ = ["GraphBuilder", "KNNGraph", "RadiusGraph", "Graph", "kernel_to_graph"]


class GraphBuilder(ABC):
    """Base class of graph builders.

    Subclasses implement :meth:`build`, which returns a dense kernel matrix.
    """

    #: Value passed to :class:`WeightContext` as ``n_neighbours``.
    n_neighbours: int | None = None
    #: Distance threshold (``None`` = unbounded).
    epsilon: float | None = None

    @abstractmethod
    def build(
        self,
        X: np.ndarray,
        weight: EdgeWeight,
        context: WeightContext,
        condition=None,
        config: FaceConf | None = None,
    ) -> np.ndarray:
        """Return the ``N x N`` kernel of edge weights (0 marks no edge)."""

    @staticmethod
    def _weights(X, sources, targets, distances, weight, context):
        """Weights of the given edges; zero-length edges (duplicate points) get 0."""
        with np.errstate(invalid="ignore", divide="ignore"):
            weights = np.asarray(weight.compute(distances, X[sources], X[targets], context), float)
        return np.where(distances == 0, 0.0, weights)

    @classmethod
    def _assign(cls, X, kernel, sources, targets, distances, weight, context):
        """Compute weights for the given edges and write them into ``kernel``."""
        if len(sources) == 0:
            return kernel
        kernel[sources, targets] = cls._weights(X, sources, targets, distances, weight, context)
        return kernel


class KNNGraph(GraphBuilder):
    """k-nearest-neighbour graph, optionally restricted to edges ``<= epsilon``.

    Each point gets directed edges to its ``n_neighbours`` nearest neighbours
    among the *candidates*:
    points within ``epsilon`` (if given) that satisfy the feasibility condition
    (if ``conditions_before_selection``).

    Parameters
    ----------
    n_neighbours
        Number of neighbours ``k``.
    epsilon
        Optional maximum edge length.
    conditions_before_selection
        If ``True``, infeasible points are excluded *before* choosing
        the nearest neighbours.
        If ``False``, the ``k`` nearest neighbours are chosen first and
        infeasible edges are removed afterwards.
    edges_are_epsilon
        Fix all graph edges to be epsilon (thus discarding the distances);
        this option applies only when both it is ``True`` *and*
        ``FaceConf.compute_knn_distance`` is disabled.
    """

    def __init__(
        self,
        n_neighbours: int = 10,
        epsilon: float | None = None,
        conditions_before_selection: bool = True,
        edges_are_epsilon: bool = False,
    ):
        self.n_neighbours = int(n_neighbours)
        self.epsilon = epsilon
        self.conditions_before_selection = conditions_before_selection
        self.edges_are_epsilon = edges_are_epsilon

    def build(self, X, weight, context, condition=None, config=None):
        config = config or FaceConf()
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        distances = cdist(X, X)
        within = np.ones((n, n), dtype=bool) if self.epsilon is None else distances <= self.epsilon
        sources, targets, lengths = [], [], []
        for i in range(n):
            if config.compute_knn_distance or not self.edges_are_epsilon:
                candidates = np.flatnonzero(within[i])
                candidates = candidates[candidates != i]
                if self.conditions_before_selection and condition is not None:
                    feasible = evaluate_condition(
                        condition, X, np.full(len(candidates), i), candidates
                    )
                    candidates = candidates[feasible]
                order = np.argsort(distances[i, candidates], kind="stable")
                chosen = candidates[order[: self.n_neighbours]]
                chosen_lengths = distances[i, chosen]
            else:
                chosen, chosen_lengths = self._select_constant_edges(i, X, within, condition)
            sources.append(np.full(len(chosen), i))
            targets.append(chosen)
            lengths.append(chosen_lengths)
        sources = np.concatenate(sources).astype(int)
        targets = np.concatenate(targets).astype(int)
        lengths = np.concatenate(lengths).astype(float)
        if not self.conditions_before_selection and condition is not None:
            keep = _feasible_edges(condition, X, sources, targets, config)
            sources, targets, lengths = sources[keep], targets[keep], lengths[keep]
        kernel = np.zeros((n, n))
        return self._assign(X, kernel, sources, targets, lengths, weight, context)

    def _select_constant_edges(self, i, X, within, condition):
        """Select neighbours when all are ``epsilon`` away (picked by ``argsort`` tie-breaking)."""
        n = X.shape[0]
        epsilon = self.epsilon if self.epsilon is not None else np.inf
        if condition is not None and self.conditions_before_selection:
            feasible = evaluate_condition(condition, X, np.full(n, i), np.arange(n))
        else:
            feasible = np.ones(n, dtype=bool)
        inside = within[i] & feasible
        row = np.where(inside, epsilon, 0.0)
        counter = int(np.count_nonzero(~inside))
        row[np.argsort(row)[(1 + counter + self.n_neighbours) :]] = 0
        chosen = np.flatnonzero(row)
        chosen = chosen[chosen != i]  # self-loops are irrelevant for shortest paths
        return chosen, row[chosen]

    def __repr__(self) -> str:
        return (
            f"KNNGraph(n_neighbours={self.n_neighbours}, epsilon={self.epsilon}, "
            f"conditions_before_selection={self.conditions_before_selection}, "
            f"edges_are_epsilon={self.edges_are_epsilon})"
        )


class RadiusGraph(GraphBuilder):
    """All edges of length ``<= epsilon`` (ε-graph; KDE graph with a density weight).

    Parameters
    ----------
    epsilon
        Maximum edge length (``None`` connects every pair).
    symmetric
        If ``True`` each unordered pair is processed once (as ``i -> j`` with
        ``i > j``) and the edge is added in both directions with the same
        weight;
        the feasibility condition is then evaluated for one direction only
        unless ``FaceConf.condition_is_directional`` is enabled.
    """

    def __init__(self, epsilon: float | None = None, symmetric: bool = False):
        self.epsilon = epsilon
        self.symmetric = symmetric

    def build(self, X, weight, context, condition=None, config=None):
        config = config or FaceConf()
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        distances = cdist(X, X)
        mask = np.ones((n, n), dtype=bool) if self.epsilon is None else distances <= self.epsilon
        np.fill_diagonal(mask, False)
        if self.symmetric:
            sources, targets = np.nonzero(np.tril(mask))  # i > j
        else:
            sources, targets = np.nonzero(mask)
        lengths = distances[sources, targets]
        if self.symmetric:
            # Both directions share one weight; the condition is evaluated per
            # direction only with the condition_is_directional option set.
            if condition is not None:
                forward = evaluate_condition(condition, X, sources, targets)
                if config.condition_is_directional:
                    backward = evaluate_condition(condition, X, targets, sources)
                else:
                    backward = forward
            else:
                forward = backward = np.ones(len(sources), dtype=bool)
            weights_length = self._weight_lengths(lengths, weight, config)
            weights = self._weights(X, sources, targets, weights_length, weight, context)
            weights[lengths == 0] = 0.0
            kernel = np.zeros((n, n))
            kernel[sources[forward], targets[forward]] = weights[forward]
            kernel[targets[backward], sources[backward]] = weights[backward]
            return kernel
        if condition is not None:
            keep = evaluate_condition(condition, X, sources, targets)
            sources, targets, lengths = sources[keep], targets[keep], lengths[keep]
        kernel = np.zeros((n, n))
        lengths = self._weight_lengths(lengths, weight, config)
        return self._assign(X, kernel, sources, targets, lengths, weight, context)

    def _weight_lengths(self, lengths, weight, config):
        if not config.compute_egraph_distance and getattr(weight, "zero_at_epsilon", False):
            return np.full_like(lengths, float(self.epsilon))
        return lengths

    def __repr__(self) -> str:
        return f"RadiusGraph(epsilon={self.epsilon}, symmetric={self.symmetric})"


def _feasible_edges(condition, X, sources, targets, config):
    """Feasibility of edges after neighbour selection.

    When the ``FaceConf.condition_is_directional`` option is set to ``False``,
    only evaluate ``c(x_i, x_j)`` for ``i > j`` and remove *both* directions.
    """
    if config.condition_is_directional:
        return evaluate_condition(condition, X, sources, targets)
    lo, hi = np.minimum(sources, targets), np.maximum(sources, targets)
    return evaluate_condition(condition, X, hi, lo)


class Graph:
    """Adjacency-list graph.

    With ``undirected=True`` adding ``i -> j`` also adds ``j -> i`` with the same
    weight;
    note that a later edge between the same pair overwrites the earlier weight in
    both directions.
    Adjacency lists keep insertion order, which determines tie-breaking in
    :class:`~reface.face.paths.Dijkstra`.
    """

    def __init__(self, n_nodes: int, undirected: bool = True):
        self.n_nodes = n_nodes
        self.undirected = undirected
        self.edges: defaultdict[int, list[int]] = defaultdict(list)
        self.weights: dict[tuple[int, int], float] = {}

    def add_edge(self, from_node: int, to_node: int, weight: float) -> None:
        self.edges[from_node].append(to_node)
        self.weights[(from_node, to_node)] = weight
        if self.undirected:
            self.edges[to_node].append(from_node)
            self.weights[(to_node, from_node)] = weight

    def to_csr(self) -> csr_matrix:
        """Return the weights as a sparse ``N x N`` matrix."""
        if not self.weights:
            return csr_matrix((self.n_nodes, self.n_nodes))
        keys = np.array(list(self.weights.keys()), dtype=int)
        values = np.fromiter(self.weights.values(), dtype=float, count=len(self.weights))
        return csr_matrix((values, (keys[:, 0], keys[:, 1])), shape=(self.n_nodes, self.n_nodes))

    def to_dense(self) -> np.ndarray:
        """Return the weights as a dense matrix (0 = no edge)."""
        return self.to_csr().toarray()

    @property
    def n_edges(self) -> int:
        return len(self.weights)

    def min_weight(self) -> float:
        return min(self.weights.values()) if self.weights else 0.0


def kernel_to_graph(
    kernel: np.ndarray, undirected: bool, lower_triangle_only: bool = False
) -> Graph:
    """Turn a kernel into a :class:`Graph`.

    Edges are added in row-major order for every non-zero ``kernel[i, j]``.
    ``lower_triangle_only`` uses only ``j < i``.
    """
    n = kernel.shape[0]
    graph = Graph(n, undirected=undirected)
    if lower_triangle_only:
        rows, cols = np.nonzero(np.tril(kernel, k=-1))
    else:
        rows, cols = np.nonzero(kernel)
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        graph.add_edge(i, j, float(kernel[i, j]))
    return graph
