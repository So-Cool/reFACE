"""Switches to configure FACE.

=============================  ================================================  ===============================================
Option                         ``False``                                          ``True``
=============================  ================================================  ===============================================

``compute_knn_distance``       Fix the distances, do not compute them;           Compute the distances.
                               paths count hops.

``compute_egraph_distance``    Set edges to 0 to produce an empty graph.         Compute edge weights.

``condition_is_directional``   Evaluate ``c(x_i, x_j)`` on ``i -> j``, apply     The constraints, e.g., "age may not decrease",
                               the result to ``i -> j`` and ``j -> i``.          are applied in one direction only.

``treat_as_directed``          Treat the graph as undirected.                    Treat the graph as directed.        

``include_sink_nodes``         Only track nodes with at least one outgoing       Reach all nodes, including those with incoming
                               edge.                                             edges only.

``reject_negative_weights``    Run Dijkstra on negative edge weights.            Raise ``ValueError`` on negative edge weights.

=============================  ================================================  ===============================================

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
        Compute the distances when building the kNN graph (``True``).
        When they are fixed, paths count hops.
    compute_egraph_distance
        Compute edge weights (``True``).
        Otherwise (``False``), set edges to 0 to produce an empty graph.        
    condition_is_directional
        Apply each constrain in its specific direction (``True``).
        Otherwise (``False``), evaluate a (directional) feasibility condition
        ``c(x_i, x_j)`` only for ``i -> j`` and apply the result to both edges
        ``i -> j`` and ``j -> i``.
    treat_as_directed
        By default (``True``) treat the graph as undirected.
        If desired (``False``), treat it as directed.        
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
    treat_as_directed: bool = True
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
