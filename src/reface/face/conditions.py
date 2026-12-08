"""Feasibility conditions on graph edges.

A *conditions function* :math:`c(x_i, x_j)` decides whether moving from
``x_i`` to its neighbour ``x_j`` is feasible, e.g., "age cannot change" or
"age cannot decrease".
Edges for which it returns ``False`` are removed from the graph.

Any callable ``condition(source, target) -> bool`` taking two 1-D arrays works.
Callables are evaluated pair by pair, which is slow for large graphs,
so this module also provides vectorised conditions
(subclasses of :class:`EdgeCondition`) that can be combined with ``&``.

Conditions are **directional** by default:
``c(x_i, x_j)`` refers to the edge ``i -> j``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable

import numpy as np

__all__ = [
    "EdgeCondition",
    "FunctionCondition",
    "Immutable",
    "NonDecreasing",
    "NonIncreasing",
    "AllOf",
    "evaluate_condition",
]


class EdgeCondition(ABC):
    """A vectorised feasibility condition.

    Subclasses implement :meth:`mask`, which receives the source and target
    points of many edges (one per row) and returns a boolean array.
    Instances are also callable on a single pair, like plain functions.
    """

    @abstractmethod
    def mask(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Return a boolean feasibility flag for every edge (row)."""

    def __call__(self, source, target) -> bool:
        source = np.asarray(source, dtype=float).reshape(1, -1)
        target = np.asarray(target, dtype=float).reshape(1, -1)
        return bool(self.mask(source, target)[0])

    def __and__(self, other: EdgeCondition | Callable) -> AllOf:
        return AllOf([self, other])

    def __rand__(self, other: Callable) -> AllOf:
        return AllOf([other, self])


class FunctionCondition(EdgeCondition):
    """Wrap a pairwise callable; evaluated pair by pair."""

    def __init__(self, function: Callable):
        self.function = function

    def mask(self, source, target):
        return np.fromiter(
            (bool(self.function(s, t)) for s, t in zip(source, target, strict=True)),
            dtype=bool,
            count=len(source),
        )

    def __call__(self, source, target) -> bool:
        return bool(self.function(source, target))


class Immutable(EdgeCondition):
    """The listed features must not change along an edge."""

    def __init__(self, features: Iterable[int]):
        self.features = list(features)

    def mask(self, source, target):
        return np.all(source[:, self.features] == target[:, self.features], axis=1)

    def __repr__(self) -> str:
        return f"Immutable({self.features})"


class NonDecreasing(EdgeCondition):
    """The listed features may only stay the same or increase (e.g., age)."""

    def __init__(self, features: Iterable[int]):
        self.features = list(features)

    def mask(self, source, target):
        return np.all(target[:, self.features] >= source[:, self.features], axis=1)

    def __repr__(self) -> str:
        return f"NonDecreasing({self.features})"


class NonIncreasing(EdgeCondition):
    """The listed features may only stay the same or decrease."""

    def __init__(self, features: Iterable[int]):
        self.features = list(features)

    def mask(self, source, target):
        return np.all(target[:, self.features] <= source[:, self.features], axis=1)

    def __repr__(self) -> str:
        return f"NonIncreasing({self.features})"


class AllOf(EdgeCondition):
    """Conjunction of conditions (vectorised or plain callables)."""

    def __init__(self, conditions: Iterable[EdgeCondition | Callable]):
        self.conditions = [_as_condition(c) for c in conditions]

    def mask(self, source, target):
        result = np.ones(len(source), dtype=bool)
        for condition in self.conditions:
            result &= condition.mask(source, target)
        return result

    def __repr__(self) -> str:
        return f"AllOf({self.conditions})"


def _as_condition(condition: EdgeCondition | Callable) -> EdgeCondition:
    if isinstance(condition, EdgeCondition):
        return condition
    if callable(condition):
        return FunctionCondition(condition)
    raise TypeError(f"{condition!r} is not a valid edge condition.")


def evaluate_condition(
    condition: EdgeCondition | Callable | None,
    X: np.ndarray,
    sources: np.ndarray,
    targets: np.ndarray,
) -> np.ndarray:
    """Evaluate ``condition`` on the edges ``sources[k] -> targets[k]`` of ``X``.

    Returns an all-``True`` mask when ``condition`` is ``None``.
    """
    sources = np.asarray(sources, dtype=int)
    targets = np.asarray(targets, dtype=int)
    if condition is None or len(sources) == 0:
        return np.ones(len(sources), dtype=bool)
    return _as_condition(condition).mask(X[sources], X[targets])
