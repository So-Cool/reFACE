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
    evaluate_condition,
)
from .core import FACE, Counterfactual
from .density import DensityEstimator, KDEDensity, KNNDensity
from .graph import Edges, GraphBuilder, KNNGraph, RadiusGraph, symmetrise
from .paths import ShortestPaths, shortest_paths
from .presets import ALIASES, PRESETS, Preset, describe_preset, preset_kwargs
from .weights import (
    BallDensityWeight,
    CallableTransform,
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
    as_transform,
    log_unit_ball_volume,
)

__all__ = [
    "FACE",
    "Counterfactual",
    "PRESETS",
    "ALIASES",
    "Preset",
    "preset_kwargs",
    "describe_preset",
    "EdgeCondition",
    "FunctionCondition",
    "Immutable",
    "NonDecreasing",
    "NonIncreasing",
    "AllOf",
    "evaluate_condition",
    "DensityEstimator",
    "KDEDensity",
    "KNNDensity",
    "GraphBuilder",
    "KNNGraph",
    "RadiusGraph",
    "Edges",
    "symmetrise",
    "ShortestPaths",
    "shortest_paths",
    "WeightTransform",
    "NegLog",
    "CallableTransform",
    "as_transform",
    "log_unit_ball_volume",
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
