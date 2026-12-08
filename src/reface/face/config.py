"""Switches to configure FACE.

===================================  ===============================================  ===============================================
Option                               ``False``                                        ``True``
===================================  ===============================================  ===============================================
``compute_knn_distance``             Fix the length of every kNN edge to ``epsilon``  Compute the distances.
                                     (paths count hops); only affects a
                                     ``KNNGraph`` with ``edges_are_epsilon=True``.

``compute_egraph_distance``          Fix the length of every ε-graph edge to          Compute the distances.
                                     ``epsilon``, which makes weights marked
                                     ``zero_at_epsilon`` (``AltEpsilonWeight``)
                                     zero and the graph empty.

``condition_is_directional``         Evaluate a condition once per pair of nodes,     Evaluate a condition separately for each
                                     as ``c(x_i, x_j)`` with ``i > j``, and keep or   direction ``i -> j`` of every edge.
                                     remove both directions of the edge.

``personalised_graph_is_directed``   Treat graphs built with individual conditions    Respect ``FACE(directed=...)`` for graphs built
                                     as undirected.                                   with individual conditions.

``include_sink_nodes``               Only track nodes with at least one outgoing      Reach all nodes, including those with incoming
                                     edge.                                            edges only.

``reject_negative_weights``          Run Dijkstra on negative edge weights.           Raise ``ValueError`` on negative edge weights.

===================================  ===============================================  ===============================================

Usage:
``FACE(..., config=FaceConf())`` (default) sets all configurable options to ``True``;
``config=FaceConf.none()`` sets them to ``False``; and
``config=FaceConf().but(include_sink_nodes=False)`` can be used to disable a single
configuration option.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

__all__ = ["FaceConf"]


@dataclass(frozen=True)
class FaceConf:
    """Which switches should be set to ``True`` in FACE configuration.

    Attributes
    ----------
    compute_knn_distance
        Compute the edge lengths of the kNN graph (``True``).
        Otherwise (``False``), fix every edge length to ``epsilon`` so that
        paths count hops;
        this only affects a :class:`~reface.face.graph.KNNGraph` built with
        ``edges_are_epsilon=True``.
    compute_egraph_distance
        Compute the edge lengths of the ε-graph (``True``).
        Otherwise (``False``), fix every edge length to ``epsilon``;
        this only affects weights marked ``zero_at_epsilon``
        (:class:`~reface.face.weights.AltEpsilonWeight`), which then become zero,
        leaving the graph empty.
    condition_is_directional
        Evaluate a feasibility condition separately for each direction
        ``i -> j`` of every edge (``True``).
        Otherwise (``False``), evaluate it once per pair of nodes, as
        ``c(x_i, x_j)`` with ``i > j``, and keep or remove both directions
        ``i -> j`` and ``j -> i`` together.
    personalised_graph_is_directed
        By default (``True``) graphs built with individual conditions
        (:meth:`~reface.face.FACE.personalised_graph`) respect
        ``FACE(directed=...)``.
        Otherwise (``False``), they are undirected.
        The base graph built by :meth:`~reface.face.FACE.fit` is not affected.
    include_sink_nodes
        By default (``True``) consider all nodes,
        including those with incoming edges only.
        Otherwise (``False``), only consider nodes with at least one outgoing
        edge.
    reject_negative_weights
        By default (``True``) raise ``ValueError`` on negative edge weights;
        otherwise (``False``), force Dijkstra to run on negative edge weights.
    """

    compute_knn_distance: bool = True
    compute_egraph_distance: bool = True
    condition_is_directional: bool = True
    personalised_graph_is_directed: bool = True
    include_sink_nodes: bool = True
    reject_negative_weights: bool = True

    @classmethod
    def all(cls) -> FaceConf:
        """Set all of the switches to ``True`` (default)."""
        return cls()

    @classmethod
    def none(cls) -> FaceConf:
        """Set all of the switches to ``False``."""
        return cls(**{f.name: False for f in fields(cls)})

    def but(self, **changes: bool) -> FaceConf:
        """Return a copy with some switches changed, e.g., ``FaceConf.none().but(include_sink_nodes=True)``."""
        return replace(self, **changes)
