r"""Edge weights for FACE graphs.

FACE scores a path through the data by the sum of its edge weights;
the weight of an edge grows with its length and with the sparsity of the data
around it, so shortest paths prefer short steps through dense regions.
Two ingredients are needed to compute an edge weight:

1. A **weight transform** :math:`g` that maps a density to a cost;
   for example, :math:`g(z) = -\log(z)`, which is :class:`NegLog`.
   Any callable ``z -> cost`` can be used instead;
   wrap it in :class:`CallableTransform` (done automatically by :func:`as_transform`).
2. An **edge-weight formula** (subclasses of :class:`EdgeWeight`) that combines
   the transform with the edge length and the graph parameters.

The following formulas are implemented:

=======================  ===============================================  ===================
Formula                  Weight :math:`w_{ij}`                            Default for
=======================  ===============================================  ===================
:class:`KNNWeight`       :math:`d \cdot g(k / (N V_m d^m))`               kNN graph
:class:`EpsilonWeight`   :math:`d \cdot g(1 / (N V_m d^m))`               ε-graph
:class:`DensityWeight`   :math:`d \cdot g(\hat{p}((x_i + x_j) / 2))`      KDE graph
:class:`ConstantWeight`  a constant (:math:`\epsilon` by default)
:class:`PlainWeight`     :math:`d` (or any function of :math:`d`)
=======================  ===============================================  ===================

The symbols are:
:math:`d` -- the edge length;
:math:`g` -- the weight transform;
:math:`N` -- the number of data points;
:math:`k` -- the number of neighbours of the kNN graph;
:math:`\epsilon` -- the distance threshold of the graph;
:math:`\hat{p}` -- a density estimate, here at the midpoint of the edge
:math:`(x_i, x_j)`;
:math:`m` -- the dimension of the unit ball, which defaults to the number of
features; and
:math:`V_m` -- the volume of the :math:`m`-dimensional unit ball.

:class:`KNNWeight` and :class:`EpsilonWeight` estimate the density along an
edge from the ball whose radius is the edge length:
a ball of volume :math:`V_m d^m` holding :math:`n` of the :math:`N` data points
gives the density :math:`n / (N V_m d^m)`.
For the kNN graph the ball reaching the ``k``-th neighbour holds ``k`` points
(:math:`n = k`);
for the ε-graph only the neighbour itself is known to be inside
(:math:`n = 1`), so ``epsilon`` limits the edges but not their weights.
With :class:`NegLog`, these weights are negative for edges so short that the
estimated density exceeds 1.
In high dimensions :math:`V_m` is tiny, so the estimated densities are huge;
both formulas accept a ``volume_dimension`` override.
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
    "BallDensityWeight",
    "PlainWeight",
    "ConstantWeight",
    "CallableWeight",
]


# --------------------------------------------------------------------------- #
# Weight transforms
# --------------------------------------------------------------------------- #
class WeightTransform(ABC):
    """A monotone map :math:`g` from a density to a cost.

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
    """:math:`g(z) = -\\log z` transform.

    Densities above 1 give negative costs, which shortest paths do not allow.
    With ``relative=True`` the densities are divided by the largest one among
    the edges of the graph, :math:`g(z) = -\\log(z / z_{max}) \\geq 0`;
    for edge weights of the form :math:`d \\cdot g(z)`, this adds
    :math:`\\log(z_{max})` times the Euclidean length to the cost of a path.

    Parameters
    ----------
    relative
        Divide the densities by their maximum (``False`` by default).
    """

    def __init__(self, relative: bool = False):
        self.relative = relative

    def __call__(self, value: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return self.from_log(np.log(value))

    def from_log(self, log_value: np.ndarray) -> np.ndarray:
        log_value = np.asarray(log_value, dtype=float)
        if self.relative and log_value.size:
            log_value = log_value - np.max(log_value)
        return -log_value

    def __repr__(self) -> str:
        return f"NegLog(relative={self.relative})"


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
    midpoint_log_density
        Callable returning the log-density at given points;
        only set when FACE has a density estimator.
    """

    n_samples: int
    n_features: int
    transform: WeightTransform
    n_neighbours: int | None = None
    epsilon: float | None = None
    midpoint_log_density: Callable[[np.ndarray], np.ndarray] | None = None


class EdgeWeight(ABC):
    """Base class of edge-weight formulas.

    Subclasses implement :meth:`compute`, which receives the edge lengths
    ``distances`` (1-D), the endpoints ``source``/``target`` (2-D, one row per
    edge) and a :class:`WeightContext`, and returns one weight per edge.
    """

    #: Whether the formula needs ``WeightContext.midpoint_log_density``.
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
    """:math:`d \\cdot g(\\hat{p}(\\text{midpoint}))` weight of density-weighted graphs."""

    requires_density = True

    def compute(self, distances, source, target, context):
        if context.midpoint_log_density is None:
            raise ValueError("DensityWeight requires a density estimator.")
        midpoints = (source + target) / 2
        log_density = np.asarray(context.midpoint_log_density(midpoints), dtype=float)
        return distances * context.transform.from_log(log_density)


class BallDensityWeight(EdgeWeight):
    r"""Weight :math:`d \cdot g(n / (N V_m d^m))` based on the ball reaching the neighbour.

    Subclasses define the number of points :math:`n` in the ball
    (:meth:`n_points`).

    Parameters
    ----------
    volume_dimension
        Dimension ``m`` of the ball;
        defaults to the number of features.
    """

    def __init__(self, volume_dimension: int | None = None):
        self.volume_dimension = volume_dimension

    @abstractmethod
    def n_points(self, context: WeightContext) -> int:
        """Return the number of data points in the ball."""

    def compute(self, distances, source, target, context):
        m = self.volume_dimension or context.n_features
        log_scale = math.log(self.n_points(context)) - math.log(context.n_samples)
        log_scale -= log_unit_ball_volume(m)
        with np.errstate(divide="ignore"):
            log_density = log_scale - m * np.log(distances)
        return distances * context.transform.from_log(log_density)


class KNNWeight(BallDensityWeight):
    r""":math:`d \cdot g(k / (N V_m d^m))` weight of kNN graphs.

    The ball whose radius is the length of an edge to the :math:`j`-th
    nearest neighbour holds :math:`j` data points;
    using :math:`k` for every edge approximates this.

    Parameters
    ----------
    volume_dimension
        Dimension ``m`` of the ball;
        defaults to the number of features.
    n_neighbours
        Overrides ``k`` (by default the graph's ``k``).
    """

    def __init__(self, volume_dimension: int | None = None, n_neighbours: int | None = None):
        super().__init__(volume_dimension)
        self.n_neighbours = n_neighbours

    def n_points(self, context):
        k = self.n_neighbours or context.n_neighbours
        if k is None:
            raise ValueError("KNNWeight requires the number of neighbours.")
        return k


class EpsilonWeight(BallDensityWeight):
    r""":math:`d \cdot g(1 / (N V_m d^m))` weight of ε-graphs.

    The ball whose radius is the edge length is taken to hold one data point,
    so the weight does not depend on ε.

    Parameters
    ----------
    volume_dimension
        Dimension ``m`` of the ball;
        defaults to the number of features.
    """

    def n_points(self, context):
        return 1


class PlainWeight(EdgeWeight):
    """Weight computed from the edge length alone, :math:`h(d)`.

    Parameters
    ----------
    function
        The function :math:`h` of the edge length
        (e.g., ``lambda d: d**2``);
        the edge length itself by default, i.e., shortest paths are the
        shortest Euclidean paths through the graph.
        (The weight transform of :class:`~reface.face.FACE` is not used.)
    """

    def __init__(self, function: Callable[[np.ndarray], np.ndarray] | None = None):
        self.function = function

    def compute(self, distances, source, target, context):
        if self.function is None:
            return np.asarray(distances, dtype=float)
        return np.asarray(self.function(distances), dtype=float)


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
