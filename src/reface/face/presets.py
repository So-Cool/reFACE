"""Presets for various FACE implementations.

Four presets are available:
``"2019v1"``, ``"2019v2"``, ``"2020v1"`` (aliased as ``"reference"``) and
``"2021v1"``.
They differ in the following parameters:
neighbours ``k``, distance threshold ``ε``, edge length ``d``,
number of features ``m`` and weight transform ``f``.
Specifically:

* **kNN graph.**
  ``2020v1`` uses k nearest feasible neighbours within ε and weight ``f(r/d)·d``;
  ``2019v2`` uses same neighbourhood and weight ``d·f(c/d^m)``,
  and fixes every edge length to ``ε`` when
  ``FaceConf.compute_knn_distance`` is disabled;
  ``2019v1`` uses k nearest neighbours *ignoring ε*, with
  conditions applied after selection and same weight as ``2019v2``; and
  ``2021v1`` uses weight ``f(d)``.
* **ε-graph.**
  ``2019v1`` uses constant ``ε`` (i.e., hop count);
  ``2019v2`` uses ``d·f((ε/d)^m)``;
  ``2020v1`` uses ``f(ε^m/d)·d``; and
  ``2021v1`` uses ``f(d)``.
  ``2019v1``, ``2019v2`` and ``2021v1`` process each pair once and
  add the edge in both directions.
* **KDE graph.**
  All presets use ``f(p̂(midpoint))·d`` but different bandwidth grids;
  ``2019v1`` processes each pair once.
* **Candidate.**
  ``2020v1`` uses the model's prediction for the target class;
  whereas ``2019v1``, ``2019v2`` and ``2021v1`` require the *true label* to be
  the target class.
* **Graph.**
  ``2019v1`` builds an undirected graph;
  whereas ``2019v2``, ``2020v1`` and ``2021v1`` build a directed one.
  ``2019v1``, ``2019v2`` and ``2021v1`` use the bespoke Dijkstra implementation
  (``solver="python"``).
* **Method.**
  ``2019v2`` additionally offers the ``"gs"`` method (i.e., Growing Spheres):
  the KDE graph with the k-NN distance density proxy implemented by
  :class:`~reface.face.density.KNNDensity`.

Each preset also comes with some default thresholds:
``prediction_threshold`` 0.6 for all methods;
``density_threshold`` ``1e-5`` for the KDE graph
(except ``2020v1``, which uses no density threshold); and
``density_threshold`` 1.10 for ``"gs"``.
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
    for the ``2019v2`` preset, ``"gs"``.
    The returned dict contains ``method`` as well.
    Overrides are applied last;
    ``n_neighbours`` and ``epsilon`` overrides are also used to configure the
    preset's graph builder.
    """
    preset = _resolve(preset)
    if method == "gs" and preset != "2019v2":
        raise ValueError("The 'gs' method only exists in the '2019v2' preset.")
    k = overrides.get("n_neighbours", 10)
    eps = overrides.get("epsilon")
    kwargs: dict[str, Any] = {
        "directed": preset != "2019v1",
        "target_rule": "prediction" if preset == "2020v1" else "label",
        "solver": "scipy" if preset == "2020v1" else "python",
    }
    face_method = "kde" if method == "gs" else method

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
    elif method in ("kde", "gs"):
        kwargs["graph_builder"] = RadiusGraph(eps, symmetric=preset == "2019v1")
        kwargs["edge_weight"] = DensityWeight()
        if method == "gs":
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
