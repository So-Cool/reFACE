"""Presets for various FACE implementations.

Four presets are available:
``"2019v1"``, ``"2019v2"``, ``"2020v1"`` (aliased as ``"reference"``) and
``"2021v1"``.
They differ in graph construction, edge weights (see :mod:`reface.face.weights`),
the KDE bandwidth search and candidate selection:

=================  =========  =========  =========  =========
Setting            2019v1     2019v2     2020v1     2021v1
=================  =========  =========  =========  =========
kNN weight         kNN        kNN        kNN        plain
kNN ``epsilon``    ignored    used       used       used
kNN conditions     after      before     before     before
ε-graph weight     constant   ε-graph    ε-graph    plain
symmetrise         union      --         --         --
KDE bandwidths     100, cv20  10, cv4    default    20, cv5
density quantile   0.1        0.1        --         0.1
candidates         label      label      predicted  label
=================  =========  =========  =========  =========

Here
*kNN*, *ε-graph*, *plain* and *constant* weights are
:class:`~reface.face.weights.KNNWeight`,
:class:`~reface.face.weights.EpsilonWeight`,
:class:`~reface.face.weights.PlainWeight` and
:class:`~reface.face.weights.ConstantWeight` (i.e., paths count hops);
the KDE graph always uses :class:`~reface.face.weights.DensityWeight`;
*kNN conditions* says whether feasibility conditions are applied before or
after choosing the nearest neighbours
(``conditions_before_selection`` of :class:`~reface.face.graph.KNNGraph`);
*KDE bandwidths* gives the size of the bandwidth grid and the number of
cross-validation folds of :class:`~reface.face.density.KDEDensity`; and
*candidates* refers to ``target_rule``.
Every preset uses ``prediction_threshold`` 0.6;
the density quantile (``density_quantile`` of :class:`~reface.face.FACE`)
only applies to the KDE graph:
counterfactuals may not be less dense than the least dense tenth of the data
points.
Passing ``density_threshold`` instead replaces the preset's quantile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .density import KDEDensity
from .graph import KNNGraph, RadiusGraph
from .weights import (
    ConstantWeight,
    DensityWeight,
    EdgeWeight,
    EpsilonWeight,
    KNNWeight,
    PlainWeight,
)

__all__ = ["Preset", "PRESETS", "ALIASES", "preset_kwargs", "describe_preset"]


@dataclass(frozen=True)
class Preset:
    """Settings of a FACE preset (see the module documentation)."""

    description: str
    knn_weight: type[EdgeWeight] = KNNWeight
    knn_uses_epsilon: bool = True
    conditions_before_selection: bool = True
    egraph_weight: type[EdgeWeight] = EpsilonWeight
    symmetrise: str | None = None
    kde: dict[str, Any] = field(default_factory=dict)
    kde_density_quantile: float | None = 0.1
    target_rule: str = "label"


#: The available presets.
PRESETS: dict[str, Preset] = {
    "2019v1": Preset(
        "early implementation",
        knn_uses_epsilon=False,
        conditions_before_selection=False,
        egraph_weight=ConstantWeight,
        symmetrise="union",
        kde=dict(bandwidths=10 ** np.linspace(-2, 1, 100), cv=20),
    ),
    "2019v2": Preset(
        "candidate implementation",
        kde=dict(bandwidths=10 ** np.linspace(0, 1, 10), cv=4),
    ),
    "2020v1": Preset(
        "reference implementation",
        kde_density_quantile=None,
        target_rule="prediction",
    ),
    "2021v1": Preset(
        "modified implementation",
        knn_weight=PlainWeight,
        egraph_weight=PlainWeight,
        kde=dict(bandwidths=np.logspace(-2, 0, 20)),
    ),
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
    return PRESETS[_resolve(name)].description


def preset_kwargs(preset: str, method: str, **overrides: Any) -> dict[str, Any]:
    """Keyword arguments for :class:`~reface.face.FACE` to select a ``preset``.

    ``method`` may be ``"knn"``, ``"egraph"`` or ``"kde"``.
    ``n_neighbours`` (kNN only, default 10) and ``epsilon`` (required by the
    ε-graph and KDE methods) configure the preset's graph builder,
    unless a ``graph_builder`` is given;
    other overrides replace the preset's values.
    """
    settings = PRESETS[_resolve(preset)]
    if method not in ("knn", "egraph", "kde"):
        raise ValueError(f"Unknown method {method!r}.")
    k = overrides.pop("n_neighbours", None)
    epsilon = overrides.pop("epsilon", None)
    if method != "knn" and k is not None:
        raise ValueError(f"method={method!r} does not use n_neighbours.")
    if "graph_builder" in overrides:
        if k is not None or epsilon is not None:
            raise ValueError("Pass n_neighbours and epsilon to the graph builder instead.")
    elif method != "knn" and epsilon is None:
        raise ValueError(f"method={method!r} requires epsilon (the distance threshold).")
    kwargs: dict[str, Any] = {
        "symmetrise": settings.symmetrise,
        "target_rule": settings.target_rule,
    }
    if method == "knn":
        kwargs["graph_builder"] = KNNGraph(
            10 if k is None else k,
            epsilon if settings.knn_uses_epsilon else None,
            conditions_before_selection=settings.conditions_before_selection,
        )
        kwargs["edge_weight"] = settings.knn_weight()
    elif method == "egraph":
        kwargs["graph_builder"] = RadiusGraph(epsilon)
        kwargs["edge_weight"] = settings.egraph_weight()
    else:
        kwargs["graph_builder"] = RadiusGraph(epsilon)
        kwargs["edge_weight"] = DensityWeight()
        kwargs["density"] = KDEDensity(**settings.kde)
        if "density_threshold" not in overrides:
            kwargs["density_quantile"] = settings.kde_density_quantile
    kwargs.update(overrides)
    return kwargs
