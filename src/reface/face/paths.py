"""Single-source shortest paths on FACE graphs.

Two interchangeable solvers are provided:

* :class:`ScipyDijkstra` (default) -- :func:`scipy.sparse.csgraph.dijkstra`.
* :class:`Dijkstra` -- pure-Python implementation of Dijkstra.
  It uses a heap keyed by ``(distance, insertion rank)`` to select nodes in
  ``O(E log V)``.

Both return a :class:`ShortestPaths` object.
Distances agree between the two solvers;
only the choice among equal-length paths may differ.
"""

from __future__ import annotations

import heapq
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra as _scipy_dijkstra

from .graph import Graph

__all__ = ["ShortestPaths", "PathSolver", "ScipyDijkstra", "Dijkstra", "get_solver"]


@dataclass
class ShortestPaths:
    """Shortest paths from one source node.

    Attributes
    ----------
    source
        Index of the source node.
    distances
        Path length to every node (``inf`` if unreachable).
    predecessors
        Predecessor of every node on its shortest path
        (``-1`` for the source and unreachable nodes).
    order
        Reached nodes (excluding the source):
        in index order for :class:`ScipyDijkstra` and
        in the order in which nodes are first reached for :class:`Dijkstra`;
        :class:`~reface.face.FACE` uses it to break ties when sorting.
    """

    source: int
    distances: np.ndarray
    predecessors: np.ndarray
    order: list[int]

    def path(self, node: int) -> list[int]:
        """Return the node sequence from the source to ``node`` (empty if unreachable)."""
        if node == self.source:
            return [node]
        if self.predecessors[node] < 0:
            return []
        path = [node]
        while path[-1] != self.source:
            path.append(int(self.predecessors[path[-1]]))
        return path[::-1]

    def reachable(self) -> np.ndarray:
        """Indices of reachable nodes other than the source."""
        return np.asarray(self.order, dtype=int)


class PathSolver(ABC):
    """Interface of single-source shortest-path solvers."""

    @abstractmethod
    def solve(self, graph: Graph, source: int) -> ShortestPaths:
        """Compute shortest paths from ``source`` to every node of ``graph``."""


class ScipyDijkstra(PathSolver):
    """Dijkstra's algorithm from :mod:`scipy.sparse.csgraph`.

    Parameters
    ----------
    include_sink_nodes
        ``True`` to report all reachable nodes;
        ``False`` to treat nodes without outgoing edges as unreachable
        (as :class:`Dijkstra` does).
    """

    def __init__(self, include_sink_nodes: bool = True):
        self.include_sink_nodes = include_sink_nodes

    def solve(self, graph, source):
        matrix = graph.to_csr()
        if matrix.nnz and matrix.data.min() < 0:
            # SciPy's Dijkstra can abort the interpreter on negative weights.
            raise ValueError(
                "ScipyDijkstra does not support negative edge weights; "
                "use solver='python' to work around this limitation."
            )
        distances, predecessors = _scipy_dijkstra(
            matrix, directed=True, indices=int(source), return_predecessors=True
        )
        predecessors = predecessors.astype(int)
        predecessors[predecessors < 0] = -1
        if not self.include_sink_nodes:
            # No path passes through a node without outgoing edges,
            # so dropping such nodes leaves the other paths unchanged.
            sinks = np.diff(matrix.indptr) == 0
            sinks[int(source)] = False
            distances[sinks] = np.inf
            predecessors[sinks] = -1
        order = [int(i) for i in np.flatnonzero(np.isfinite(distances)) if i != source]
        return ShortestPaths(int(source), distances, predecessors, order)

    def __repr__(self) -> str:
        return f"ScipyDijkstra(include_sink_nodes={self.include_sink_nodes})"


class Dijkstra(PathSolver):
    """Pure-Python implementation of Dijkstra.

    Parameters
    ----------
    include_sink_nodes
        ``True`` to track all nodes;
        ``False`` to only track nodes with at least one outgoing edge
        (nodes with incoming edges only are considered unreachable).
    """

    def __init__(self, include_sink_nodes: bool = True):
        self.include_sink_nodes = include_sink_nodes

    def solve(self, graph, source):
        source = int(source)
        # Node bookkeeping in insertion order:
        # keys of the adjacency dict (nodes with outgoing edges) ...
        nodes = [node for node in graph.edges.keys()]
        if self.include_sink_nodes:  # ... plus nodes that only receive edges
            seen = set(nodes)
            for neighbours in list(graph.edges.values()):
                for node in neighbours:
                    if node not in seen:
                        seen.add(node)
                        nodes.append(node)
        tracked = set(nodes)
        rank = {node: r for r, node in enumerate(n for n in nodes if n != source)}

        distance = {node: math.inf for node in nodes}
        distance[source] = 0.0
        permanent = {source}
        previous: dict[int, int] = {}
        heap: list[tuple[float, int, int]] = []

        current = source
        while True:
            base = distance[current]
            for neighbour in graph.edges.get(current, ()):
                if neighbour in tracked and neighbour not in permanent:
                    proposed = base + graph.weights[(current, neighbour)]
                    if proposed < distance[neighbour]:
                        distance[neighbour] = proposed
                        previous[neighbour] = current
                        heapq.heappush(heap, (proposed, rank[neighbour], neighbour))
            # Select the temporary node with the smallest distance,
            # ties broken by insertion order.
            while heap and (heap[0][2] in permanent or heap[0][0] != distance[heap[0][2]]):
                heapq.heappop(heap)
            if not heap:
                break  # all remaining temporary nodes are unreachable
            _, _, current = heapq.heappop(heap)
            permanent.add(current)

        n = graph.n_nodes
        distances = np.full(n, np.inf)
        predecessors = np.full(n, -1, dtype=int)
        for node, value in distance.items():
            distances[node] = value
        for node, parent in previous.items():
            predecessors[node] = parent
        return ShortestPaths(source, distances, predecessors, list(previous.keys()))

    def __repr__(self) -> str:
        return f"Dijkstra(include_sink_nodes={self.include_sink_nodes})"


def get_solver(solver: str | PathSolver, include_sink_nodes: bool = True) -> PathSolver:
    """Resolve ``"scipy"`` / ``"python"`` (pure-Python) or pass a solver through."""
    if isinstance(solver, PathSolver):
        return solver
    if solver == "scipy":
        return ScipyDijkstra(include_sink_nodes=include_sink_nodes)
    if solver == "python":
        return Dijkstra(include_sink_nodes=include_sink_nodes)
    raise ValueError(f"Unknown solver {solver!r}; use 'scipy' or 'python'.")
