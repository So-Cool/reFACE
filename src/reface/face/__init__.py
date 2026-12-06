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
from .config import FaceConf
from .graph import Graph, GraphBuilder, KNNGraph, RadiusGraph, kernel_to_graph
from .paths import PathSolver, ScipyDijkstra, Dijkstra, ShortestPaths
from .presets import PRESETS, preset_kwargs
from .weights import (
    CallableWeight,
    ConstantWeight,
    DensityWeight,
    EdgeWeight,
    NegLog,
    PaperEpsilonWeight,
    PaperKNNWeight,
    PlainWeight,
    SajamaEpsilonWeight,
    SajamaKNNWeight,
    WeightContext,
    WeightTransform,
)

__all__ = [
    "FACE",
    "Counterfactual",
    "FaceConf",
    "PRESETS",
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
    "Graph",
    "GraphBuilder",
    "KNNGraph",
    "RadiusGraph",
    "kernel_to_graph",
    "PathSolver",
    "ScipyDijkstra",
    "Dijkstra",
    "ShortestPaths",
    "WeightTransform",
    "NegLog",
    "WeightContext",
    "EdgeWeight",
    "DensityWeight",
    "PaperKNNWeight",
    "PaperEpsilonWeight",
    "SajamaKNNWeight",
    "SajamaEpsilonWeight",
    "PlainWeight",
    "ConstantWeight",
    "CallableWeight",
]
