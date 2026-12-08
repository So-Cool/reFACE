"""Graph construction for FACE.

A :class:`GraphBuilder` selects the edges of the graph:
it returns the source, target and length of every directed edge ``i -> j``.
:class:`~reface.face.FACE` then (optionally) makes the graph symmetric with
:func:`symmetrise`, removes infeasible edges, computes the edge weights and
stores the graph as a sparse matrix.

Two builders are available:

* :class:`KNNGraph` implements the k-nearest-neighbour graph; and
* :class:`RadiusGraph` puts an edge between all pairs of points closer than
  ``epsilon``, giving rise to the ε-graph and KDE
  (:class:`~reface.face.weights.DensityWeight`) graphs.

Pairwise distances are computed in full, which needs ``O(N^2)`` memory
(about 32 MB for 2,000 points);
the graph itself is sparse.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
from scipy.spatial.distance import cdist

from .conditions import EdgeCondition, evaluate_condition

__all__ = ["GraphBuilder", "KNNGraph", "RadiusGraph", "Edges", "symmetrise"]

#: Directed edges as ``(sources, targets, lengths)`` arrays.
Edges = tuple[np.ndarray, np.ndarray, np.ndarray]


class GraphBuilder(ABC):
    """Base class of graph builders.

    Subclasses implement :meth:`edges`.
    """

    #: ``k`` of a kNN graph (``None`` for other graphs);
    #: available to edge weights as ``WeightContext.n_neighbours``.
    n_neighbours: int | None = None
    #: Maximum edge length (``None`` = unbounded);
    #: available to edge weights as ``WeightContext.epsilon``.
    epsilon: float | None = None

    @abstractmethod
    def edges(self, X: np.ndarray, condition: EdgeCondition | Callable | None = None) -> Edges:
        """Return the directed edges of the graph over ``X``.

        ``condition`` is the feasibility condition;
        builders may use it to select edges,
        but :class:`~reface.face.FACE` removes infeasible edges in any case.
        """


class KNNGraph(GraphBuilder):
    """k-nearest-neighbour graph, optionally restricted to edges ``<= epsilon``.

    Each point gets directed edges to its ``n_neighbours`` nearest neighbours
    among the *candidates*:
    points within ``epsilon`` (if given) that satisfy the feasibility condition
    (if ``conditions_before_selection``).
    Ties are broken by the row order of the data.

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
        infeasible edges are removed afterwards
        (so points may end up with fewer than ``k`` neighbours).
    """

    def __init__(
        self,
        n_neighbours: int = 10,
        epsilon: float | None = None,
        conditions_before_selection: bool = True,
    ):
        if int(n_neighbours) < 1:
            raise ValueError("n_neighbours must be a positive integer.")
        self.n_neighbours = int(n_neighbours)
        self.epsilon = epsilon
        self.conditions_before_selection = conditions_before_selection

    def edges(self, X, condition=None):
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        distances = cdist(X, X)
        np.fill_diagonal(distances, np.inf)
        if self.epsilon is not None:
            distances[distances > self.epsilon] = np.inf
        check = self.conditions_before_selection and condition is not None
        sources, targets = [], []
        for i in range(n):  # row by row, so conditions are evaluated on O(N) edges at a time
            row = distances[i]
            if check:
                candidates = np.flatnonzero(np.isfinite(row))
                infeasible = ~evaluate_condition(
                    condition, X, np.full(len(candidates), i), candidates
                )
                row[candidates[infeasible]] = np.inf
            nearest = np.argsort(row, kind="stable")[: self.n_neighbours]
            nearest = nearest[np.isfinite(row[nearest])]
            sources.append(np.full(len(nearest), i))
            targets.append(nearest)
        sources = np.concatenate(sources) if n else np.zeros(0, dtype=int)
        targets = np.concatenate(targets) if n else np.zeros(0, dtype=int)
        return sources, targets, distances[sources, targets]

    def __repr__(self) -> str:
        return (
            f"KNNGraph(n_neighbours={self.n_neighbours}, epsilon={self.epsilon}, "
            f"conditions_before_selection={self.conditions_before_selection})"
        )


class RadiusGraph(GraphBuilder):
    """All edges of length ``<= epsilon`` (ε-graph; KDE graph with a density weight).

    Parameters
    ----------
    epsilon
        Maximum edge length (``None`` connects every pair).
    """

    def __init__(self, epsilon: float | None = None):
        self.epsilon = epsilon

    def edges(self, X, condition=None):
        X = np.asarray(X, dtype=float)
        distances = cdist(X, X)
        mask = np.ones(distances.shape, dtype=bool)
        if self.epsilon is not None:
            mask = distances <= self.epsilon
        np.fill_diagonal(mask, False)
        sources, targets = np.nonzero(mask)
        return sources, targets, distances[sources, targets]

    def __repr__(self) -> str:
        return f"RadiusGraph(epsilon={self.epsilon})"


def symmetrise(edges: Edges, how: str | None) -> Edges:
    """Make a set of directed edges symmetric.

    Parameters
    ----------
    edges
        Directed edges ``(sources, targets, lengths)``.
    how
        ``None`` keeps the edges as they are;
        ``"union"`` adds the reverse of every edge
        (``i -> j`` or ``j -> i`` gives both); and
        ``"mutual"`` keeps an edge only if its reverse exists as well
        (``i -> j`` and ``j -> i`` give both).

    Returns
    -------
    Edges
        The edges sorted by source and target.
    """
    if how is None:
        return edges
    if how not in ("union", "mutual"):
        raise ValueError("symmetrise must be None, 'union' or 'mutual'.")
    sources, targets, lengths = edges
    _, first = np.unique(np.stack([sources, targets]), axis=1, return_index=True)
    sources, targets, lengths = sources[first], targets[first], lengths[first]  # no repeats
    pairs = np.concatenate([np.stack([sources, targets]), np.stack([targets, sources])], axis=1)
    lengths = np.concatenate([lengths, lengths])
    unique, first, counts = np.unique(pairs, axis=1, return_index=True, return_counts=True)
    keep = np.ones(len(first), dtype=bool) if how == "union" else counts == 2
    return unique[0, keep], unique[1, keep], lengths[first[keep]]
