"""Shortest paths for FACE.

:func:`shortest_paths` runs Dijkstra's algorithm
(:func:`scipy.sparse.csgraph.dijkstra`) from one node of a graph stored as a
sparse matrix of non-negative edge weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

__all__ = ["ShortestPaths", "shortest_paths"]


@dataclass
class ShortestPaths:
    """Shortest paths from a source node.

    Attributes
    ----------
    source
        The source node.
    distances
        Path cost to every node (``inf`` if unreachable).
    predecessors
        Previous node on the shortest path (``-1`` for the source and for
        unreachable nodes).
    """

    source: int
    distances: np.ndarray
    predecessors: np.ndarray

    def reachable(self) -> np.ndarray:
        """Indices of the nodes reachable from the source (excluding it)."""
        nodes = np.flatnonzero(np.isfinite(self.distances))
        return nodes[nodes != self.source]

    def path(self, node: int) -> list[int]:
        """Nodes from the source to ``node`` (empty if unreachable)."""
        if not np.isfinite(self.distances[node]):
            return []
        path = [int(node)]
        while path[-1] != self.source:
            path.append(int(self.predecessors[path[-1]]))
        return path[::-1]


def shortest_paths(graph: csr_matrix, source: int) -> ShortestPaths:
    """Run Dijkstra's algorithm on ``graph`` from ``source``.

    ``graph[i, j]`` is the weight of the edge ``i -> j``;
    stored zeros are edges of weight 0.
    """
    if graph.nnz and graph.data.min() < 0:
        raise ValueError("Dijkstra's algorithm requires non-negative edge weights.")
    distances, predecessors = dijkstra(
        graph, directed=True, indices=int(source), return_predecessors=True
    )
    predecessors = predecessors.astype(int)
    predecessors[predecessors < 0] = -1
    return ShortestPaths(int(source), distances, predecessors)
