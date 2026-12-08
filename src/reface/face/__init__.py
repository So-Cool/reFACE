"""FACE: Feasible and Actionable Counterfactual Explanations.

The main entry point is :class:`FACE`;
various explainer configurations are available as
presets (:mod:`reface.face.presets`).
"""

from .conditions import (
    AllOf,
    EdgeCondition,
    FunctionCondition,
    Immutable,
    NonDecreasing,
    NonIncreasing,
)
from .core import FACE, Counterfactual
from .density import DensityEstimator, KDEDensity, KNNDensity
from .graph import GraphBuilder, KNNGraph, RadiusGraph, symmetrise
from .paths import ShortestPaths, shortest_paths
from .presets import PRESETS, Preset, preset_kwargs
from .weights import (
    BallDensityWeight,
    CallableWeight,
    ConstantWeight,
    DensityWeight,
    EdgeWeight,
    EpsilonWeight,
    KNNWeight,
    NegLog,
    PlainWeight,
    WeightContext,
    WeightTransform,
)

__all__ = [
    "FACE",
    "Counterfactual",
    "PRESETS",
    "Preset",
    "preset_kwargs",
    "EdgeCondition",
    "FunctionCondition",
    "Immutable",
    "NonDecreasing",
    "NonIncreasing",
    "AllOf",
    "DensityEstimator",
    "KDEDensity",
    "KNNDensity",
    "GraphBuilder",
    "KNNGraph",
    "RadiusGraph",
    "symmetrise",
    "ShortestPaths",
    "shortest_paths",
    "WeightTransform",
    "NegLog",
    "WeightContext",
    "EdgeWeight",
    "DensityWeight",
    "KNNWeight",
    "EpsilonWeight",
    "BallDensityWeight",
    "PlainWeight",
    "ConstantWeight",
    "CallableWeight",
]
