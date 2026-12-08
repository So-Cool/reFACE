"""Presets for various FACE implementations.

Four presets are available:
``"2019v1"``, ``"2019v2"``, ``"2020v1"`` (aliased as ``"reference"``) and
``"2021v1"``.
They differ in graph construction, edge weights (see :mod:`reface.face.weights`),
candidate selection and path solver:

* **kNN graph.**
  ``2020v1`` connects each point to its ``n_neighbours`` nearest feasible
  neighbours within ``epsilon`` and uses :class:`~reface.face.weights.KNNWeight`;
  ``2019v2`` uses the same neighbourhood with
  :class:`~reface.face.weights.AltKNNWeight`
  and fixes every edge length to ``epsilon`` when
  ``FaceConf.compute_knn_distance`` is disabled;
  ``2019v1`` picks the ``n_neighbours`` nearest neighbours *ignoring*
  ``epsilon``, applies the feasibility conditions after the selection and
  uses :class:`~reface.face.weights.AltKNNWeight`; and
  ``2021v1`` uses :class:`~reface.face.weights.PlainWeight`.
* **ε-graph.**
  ``2019v1`` uses :class:`~reface.face.weights.ConstantWeight`
  (i.e., paths count hops);
  ``2019v2`` uses :class:`~reface.face.weights.AltEpsilonWeight`;
  ``2020v1`` uses :class:`~reface.face.weights.EpsilonWeight`; and
  ``2021v1`` uses :class:`~reface.face.weights.PlainWeight`.
  ``2019v1``, ``2019v2`` and ``2021v1`` process each pair of points once and
  add the edge in both directions.
* **KDE graph.**
  All presets use :class:`~reface.face.weights.DensityWeight` with a
  :class:`~reface.face.density.KDEDensity` but different bandwidth grids;
  ``2019v1`` processes each pair of points once.
* **Candidates.**
  ``2020v1`` uses the model's prediction for the target class;
  whereas ``2019v1``, ``2019v2`` and ``2021v1`` require the *true label* to be
  the target class.
* **Graph and solver.**
  ``2019v1`` builds an undirected graph;
  whereas ``2019v2``, ``2020v1`` and ``2021v1`` build a directed one.
  ``2020v1`` uses :class:`~reface.face.paths.ScipyDijkstra`;
  ``2019v1``, ``2019v2`` and ``2021v1`` use the pure-Python
  :class:`~reface.face.paths.Dijkstra` (``solver="python"``).
* **Method.**
  ``2019v2`` additionally offers the ``"knn_radius"`` method:
  the KDE graph with the k-NN radius density proxy implemented by
  :class:`~reface.face.density.KNNDensity` in place of the KDE.

Each preset also comes with some default thresholds:
``prediction_threshold`` 0.6 for all methods;
``density_threshold`` ``1e-5`` for the KDE graph
(except ``2020v1``, which uses no density threshold); and
``density_threshold`` 1.10 for ``"knn_radius"``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .density import KDEDensity, KNNDensity
from .graph import KNNGraph, RadiusGraph
from .weights import (
    AltEpsilonWeight,
    AltKNNWeight,
    ConstantWeight,
    DensityWeight,
    EpsilonWeight,
    KNNWeight,
    PlainWeight,
)

__all__ = ["PRESETS", "ALIASES", "preset_kwargs", "describe_preset"]

PRESETS: dict[str, str] = {
    "2019v1": "early implementation",
    "2019v2": "candidate implementation",
    "2020v1": "reference implementation",
    "2021v1": "modified implementation",
}

_KDE_GRIDS = {
    "2019v1": dict(bandwidths=10 ** np.linspace(-2, 1, 100), cv=20),
    "2019v2": dict(bandwidths=10 ** np.linspace(0, 1, 10), cv=4),
    "2020v1": dict(bandwidths=None, cv=None),
    "2021v1": dict(bandwidths=np.logspace(-2, 0, 20), cv=None),
}


#: Alternative names of presets.
ALIASES: dict[str, str] = {"reference": "2020v1"}


def _resolve(preset: str) -> str:
    preset = ALIASES.get(preset, preset)
    if preset not in PRESETS:
        choices = sorted([*PRESETS, *ALIASES])
        raise ValueError(f"Unknown preset {preset!r}; choose one of {choices}.")
    return preset


def describe_preset(name: str) -> str:
    """One-line description of a preset (aliases are accepted)."""
    return PRESETS[_resolve(name)]


def preset_kwargs(preset: str, method: str, **overrides: Any) -> dict[str, Any]:
    """Keyword arguments for :class:`~reface.face.FACE` to select a ``preset``.

    ``method`` may be ``"knn"``, ``"egraph"``, ``"kde"`` or,
    for the ``2019v2`` preset, ``"knn_radius"``.
    The returned dict contains ``method`` as well.
    Overrides are applied last;
    ``n_neighbours`` and ``epsilon`` overrides are also used to configure the
    preset's graph builder.
    """
    preset = _resolve(preset)
    if method == "knn_radius" and preset != "2019v2":
        raise ValueError("The 'knn_radius' method only exists in the '2019v2' preset.")
    k = overrides.get("n_neighbours", 10)
    eps = overrides.get("epsilon")
    kwargs: dict[str, Any] = {
        "directed": preset != "2019v1",
        "target_rule": "prediction" if preset == "2020v1" else "label",
        "solver": "scipy" if preset == "2020v1" else "python",
    }
    face_method = "kde" if method == "knn_radius" else method

    if method == "knn":
        before = preset != "2019v1"
        knn_eps = None if preset == "2019v1" else eps
        kwargs["graph_builder"] = KNNGraph(
            k,
            knn_eps,
            conditions_before_selection=before,
            edges_are_epsilon=preset == "2019v2",
        )
        kwargs["edge_weight"] = {
            "2019v1": AltKNNWeight(),
            "2019v2": AltKNNWeight(),
            "2020v1": KNNWeight(),
            "2021v1": PlainWeight(),
        }[preset]
    elif method == "egraph":
        kwargs["graph_builder"] = RadiusGraph(eps, symmetric=preset != "2020v1")
        kwargs["edge_weight"] = {
            "2019v1": ConstantWeight(),
            "2019v2": AltEpsilonWeight(),
            "2020v1": EpsilonWeight(),
            "2021v1": PlainWeight(),
        }[preset]
    elif method in ("kde", "knn_radius"):
        kwargs["graph_builder"] = RadiusGraph(eps, symmetric=preset == "2019v1")
        kwargs["edge_weight"] = DensityWeight()
        if method == "knn_radius":
            kwargs["density"] = KNNDensity(k)
            kwargs["density_threshold"] = 1.10
        else:
            kwargs["density"] = KDEDensity(**_KDE_GRIDS[preset])
            if preset != "2020v1":
                kwargs["density_threshold"] = 1e-5
    else:
        raise ValueError(f"Unknown method {method!r}.")

    kwargs.update(overrides)
    kwargs["method"] = face_method
    return kwargs
