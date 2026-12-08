r"""Edge weights for FACE graphs.

FACE scores a path through the data by the sum of its edge weights;
the weight of an edge grows with its length and with the sparsity of the data
around it, so shortest paths prefer short steps through dense regions.
Two ingredients are needed to compute an edge weight:

1. A **weight transform** :math:`g` that maps a density (or a density
   proxy) to a cost;
   for example, :math:`g(z) = -\log(z)`, which is :class:`NegLog`.
   Any callable ``z -> cost`` can be used instead;
   wrap it in :class:`CallableTransform` (done automatically by :func:`as_transform`).
2. An **edge-weight formula** (subclasses of :class:`EdgeWeight`) that combines
   the transform with the edge length and the graph parameters.

Several formulas are implemented
(they are used by different presets in :mod:`reface.face.presets`):

==========================  =============================================  =====================
Formula                     Weight :math:`w_{ij}` (``d`` is edge length)   Used by
==========================  =============================================  =====================
:class:`ConstantWeight`     :math:`\epsilon` (hop count up to a constant)  ``2019v1`` (ε)

:class:`AltKNNWeight`       :math:`d \cdot g(c / d^m)`,                    ``2019v2`` (kNN)
                            :math:`c = (k / (N V_m))^{1/m}`
:class:`AltEpsilonWeight`   :math:`d \cdot g((\epsilon/d)^m)`              ``2019v2`` (ε-graph)

:class:`KNNWeight`          :math:`g(r / d) \cdot d`,                      ``2020v1`` (kNN)
                            :math:`r = k / (N V_m)`
:class:`EpsilonWeight`      :math:`g(\epsilon^m / d) \cdot d`              ``2020v1`` (ε-graph)

:class:`PlainWeight`        :math:`g(d)`                                   ``2021v1`` (kNN/ε)

:class:`DensityWeight`      :math:`g(\hat{p}((x_i+x_j)/2)) \cdot d`        KDE graph
==========================  =============================================  =====================

The symbols are:
:math:`d` -- the edge length;
:math:`g` -- the weight transform;
:math:`N` -- the number of data points;
:math:`k` -- the number of neighbours of the kNN graph;
:math:`\epsilon` -- the distance threshold of the graph;
:math:`\hat{p}` -- the density estimate at the midpoint of the edge
:math:`(x_i, x_j)`;
:math:`m` -- the dimension of the unit ball, which defaults to the number of
features; and
:math:`V_m` -- the volume of the :math:`m`-dimensional unit ball.
In high dimensions :math:`V_m` may underflow, producing negative weights;
:class:`KNNWeight` and :class:`EpsilonWeight` accept a ``volume_dimension``
override.
All computations are done in log space to avoid overflow.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = [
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
    "AltKNNWeight",
    "AltEpsilonWeight",
    "PlainWeight",
    "ConstantWeight",
    "CallableWeight",
]


# --------------------------------------------------------------------------- #
# Weight transforms
# --------------------------------------------------------------------------- #
class WeightTransform(ABC):
    """A monotone map :math:`g` from a (proxy) density to a cost.

    Subclasses implement :meth:`__call__`.
    :meth:`from_log` evaluates the transform on ``exp(log_value)`` and can be
    overridden for numerical stability (see :class:`NegLog`).
    """

    @abstractmethod
    def __call__(self, value: np.ndarray) -> np.ndarray:
        """Evaluate the transform on ``value``."""

    def from_log(self, log_value: np.ndarray) -> np.ndarray:
        """Evaluate the transform on ``exp(log_value)``."""
        with np.errstate(over="ignore", under="ignore"):
            return self(np.exp(log_value))


class NegLog(WeightTransform):
    """:math:`g(z) = -\\log z` transform."""

    def __call__(self, value: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return -np.log(value)

    def from_log(self, log_value: np.ndarray) -> np.ndarray:
        return -np.asarray(log_value, dtype=float)

    def __repr__(self) -> str:
        return "NegLog()"


class CallableTransform(WeightTransform):
    """Wrap an arbitrary callable ``z -> cost`` as a :class:`WeightTransform`."""

    def __init__(self, function: Callable[[np.ndarray], np.ndarray]):
        self.function = function

    def __call__(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(self.function(value), dtype=float)

    def __repr__(self) -> str:
        return f"CallableTransform({self.function!r})"


def as_transform(function: WeightTransform | Callable | None) -> WeightTransform:
    """Substitute ``None`` for :class:`NegLog` or a callable for a transform."""
    if function is None:
        return NegLog()
    if isinstance(function, WeightTransform):
        return function
    if callable(function):
        return CallableTransform(function)
    raise TypeError(f"Cannot use {function!r} as a weight transform.")


def log_unit_ball_volume(dimension: int) -> float:
    """Return :math:`\\log V_d`, the log-volume of the unit ball in R^d."""
    if dimension < 1:
        raise ValueError("The dimension must be a positive integer.")
    return (dimension / 2) * math.log(math.pi) - math.lgamma(dimension / 2 + 1)


# --------------------------------------------------------------------------- #
# Edge-weight formulas
# --------------------------------------------------------------------------- #
@dataclass
class WeightContext:
    """Information an :class:`EdgeWeight` may need besides edge lengths.

    Attributes
    ----------
    n_samples, n_features
        Shape of the data the graph is built on.
    transform
        The weight transform :math:`g`.
    n_neighbours
        ``k`` of a kNN graph (``None`` for other graphs).
    epsilon
        Distance threshold of the graph (``None`` if unbounded).
    midpoint_density
        Callable returning the (proxy) density at given points;
        only set for density-weighted graphs.
    """

    n_samples: int
    n_features: int
    transform: WeightTransform
    n_neighbours: int | None = None
    epsilon: float | None = None
    midpoint_density: Callable[[np.ndarray], np.ndarray] | None = None


class EdgeWeight(ABC):
    """Base class of edge-weight formulas.

    Subclasses implement :meth:`compute`, which receives the edge lengths
    ``distances`` (1-D), the endpoints ``source``/``target`` (2-D, one row per
    edge) and a :class:`WeightContext`, and returns one weight per edge.
    """

    #: Whether the formula needs ``WeightContext.midpoint_density``.
    requires_density: bool = False

    @abstractmethod
    def compute(
        self,
        distances: np.ndarray,
        source: np.ndarray,
        target: np.ndarray,
        context: WeightContext,
    ) -> np.ndarray:
        """Return the weight of every edge."""

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({params})"


class DensityWeight(EdgeWeight):
    """:math:`g(\\hat{p}(\\text{midpoint})) \\cdot d` KDE-style weight."""

    requires_density = True

    def compute(self, distances, source, target, context):
        if context.midpoint_density is None:
            raise ValueError("DensityWeight requires a density estimator.")
        midpoints = (source + target) / 2
        density = np.asarray(context.midpoint_density(midpoints), dtype=float)
        return context.transform(density) * distances


class _VolumeMixin:
    volume_dimension: int | None

    def _dimension(self, context: WeightContext) -> int:
        return self.volume_dimension or context.n_features


class KNNWeight(_VolumeMixin, EdgeWeight):
    """:math:`g(r/d) \\cdot d`, :math:`r = k/(N V_m)` kNN weight.

    Parameters
    ----------
    volume_dimension
        Dimension ``m`` of the unit ball volume :math:`V_m`;
        defaults to the number of features.
    n_neighbours
        Overrides the ``k`` used in ``r`` (by default the graph's ``k``).
    """

    def __init__(self, volume_dimension: int | None = None, n_neighbours: int | None = None):
        self.volume_dimension = volume_dimension
        self.n_neighbours = n_neighbours

    def compute(self, distances, source, target, context):
        k = self.n_neighbours or context.n_neighbours
        if k is None:
            raise ValueError("KNNWeight requires the number of neighbours.")
        log_r = math.log(k) - math.log(context.n_samples)
        log_r -= log_unit_ball_volume(self._dimension(context))
        with np.errstate(divide="ignore"):
            log_value = log_r - np.log(distances)
        return context.transform.from_log(log_value) * distances


class EpsilonWeight(_VolumeMixin, EdgeWeight):
    """:math:`g(\\epsilon^m/d) \\cdot d` ε-graph weight."""

    def __init__(self, volume_dimension: int | None = None):
        self.volume_dimension = volume_dimension

    def compute(self, distances, source, target, context):
        if context.epsilon is None:
            raise ValueError("EpsilonWeight requires epsilon.")
        m = self._dimension(context)
        with np.errstate(divide="ignore"):
            log_value = m * math.log(context.epsilon) - np.log(distances)
        return context.transform.from_log(log_value) * distances


class AltKNNWeight(_VolumeMixin, EdgeWeight):
    """Alternative kNN weight.

    Defined as :math:`d \\cdot g(c/d^m)`, :math:`c=(k/(N V_m))^{1/m}`.
    """

    def __init__(self, volume_dimension: int | None = None):
        self.volume_dimension = volume_dimension

    def compute(self, distances, source, target, context):
        k = context.n_neighbours
        if k is None:
            raise ValueError("AltKNNWeight requires the number of neighbours.")
        m = self._dimension(context)
        log_c = (math.log(k) - math.log(context.n_samples) - log_unit_ball_volume(m)) / m
        with np.errstate(divide="ignore"):
            log_value = log_c - m * np.log(distances)
        return distances * context.transform.from_log(log_value)


class AltEpsilonWeight(EdgeWeight):
    """Alternative ε-graph weight.

    Defined as :math:`d \\cdot g((\\epsilon/d)^m)`.
    """

    #: With :class:`NegLog` the weight is zero for edges of length ``epsilon``,
    #: so fixing every edge length to ``epsilon``
    #: (``FaceConf.compute_egraph_distance`` disabled) produces an empty graph.
    zero_at_epsilon = True

    def compute(self, distances, source, target, context):
        if context.epsilon is None:
            raise ValueError("AltEpsilonWeight requires epsilon.")
        with np.errstate(divide="ignore"):
            log_value = context.n_features * (math.log(context.epsilon) - np.log(distances))
        return distances * context.transform.from_log(log_value)


class PlainWeight(EdgeWeight):
    """Weight computed by the transform applied to the edge length, :math:`g(d)`.

    Note that with the default :class:`NegLog` transform short edges cost
    *more* than long ones and edges longer than 1 get negative weights;
    it is recommended to pass a custom transform, e.g.,
    ``lambda d: -d * np.log(r / d)``.
    """

    def compute(self, distances, source, target, context):
        return context.transform(distances)


class ConstantWeight(EdgeWeight):
    """Constant weight (``ε`` by default), i.e., shortest paths count hops."""

    def __init__(self, value: float | None = None):
        self.value = value

    def compute(self, distances, source, target, context):
        value = self.value if self.value is not None else context.epsilon
        if value is None:
            raise ValueError("ConstantWeight needs a value or epsilon.")
        return np.full_like(distances, float(value), dtype=float)


class CallableWeight(EdgeWeight):
    """Wrap ``function(distances, source, target, context) -> weights``."""

    def __init__(self, function: Callable, requires_density: bool = False):
        self.function = function
        self.requires_density = requires_density

    def compute(self, distances, source, target, context):
        return np.asarray(self.function(distances, source, target, context), dtype=float)
