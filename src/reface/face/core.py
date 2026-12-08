"""The FACE counterfactual explainer.

:class:`FACE` proceeds in four steps:

1. build a graph over the data
   (k-NN graph, ε-graph or KDE-weighted graph),
   optionally make it symmetric,
   remove infeasible edges (feasibility *conditions*) and
   compute density-aware edge weights;
2. find the shortest paths from the explained instance;
3. select candidate counterfactuals, i.e., points of the target class that the
   model predicts with confidence ``>= prediction_threshold`` and whose density
   is ``>= density_threshold``; and
4. return the candidates reachable from the explained instance,
   sorted by shortest-path distance, together with the paths themselves.

Various :class:`FACE` presets are available through :mod:`reface.face.presets`::

    face = FACE.from_preset("2019v2", predictor, method="knn",
                            n_neighbours=10, epsilon=0.8)
    face.fit(X, y)
    counterfactuals = face.explain(index, target_class=0)

The class is built from replaceable components (graph builder, edge-weight formula,
weight transform, density estimator and conditions)
so new variants can be assembled without subclassing;
see ``notebooks/04_extending_reface.ipynb`` for an example.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix

from ..labels import label_columns, model_classes
from .conditions import EdgeCondition, evaluate_condition
from .density import DensityEstimator, KDEDensity
from .graph import GraphBuilder, KNNGraph, RadiusGraph, symmetrise
from .paths import ShortestPaths, shortest_paths
from .weights import (
    DensityWeight,
    EdgeWeight,
    EpsilonWeight,
    KNNWeight,
    WeightContext,
    WeightTransform,
    as_transform,
)

__all__ = ["FACE", "Counterfactual"]

_METHODS = ("knn", "egraph", "kde")


@dataclass
class Counterfactual:
    """A counterfactual found by FACE.

    Attributes
    ----------
    index
        Row of the counterfactual in the data FACE was fitted on.
    x
        The counterfactual point.
    distance
        Cost of the shortest path from the explained instance.
    prediction
        Model confidence used for the prediction threshold (probability of the
        target class or of the true label under ``target_rule="label"``).
    density
        Density at the counterfactual
        (``None`` without a density estimator).
    path
        Node indices from the explained instance to the counterfactual.
    """

    index: int
    x: np.ndarray
    distance: float
    prediction: float
    density: float | None
    path: list[int] = field(default_factory=list)


class FACE:
    """Feasible and Actionable Counterfactual Explanations.

    Parameters
    ----------
    predictor
        Fitted probabilistic classifier with ``predict_proba``.
    method
        ``"knn"``, ``"egraph"`` or ``"kde"``;
        selects the default graph builder and edge weight.
    n_neighbours
        ``k`` of the default kNN graph (10 if not given).
    epsilon
        Maximum edge length of the default graph builder
        (required for ``"egraph"`` and ``"kde"``).
    weight_transform
        Maps a density to a cost;
        default :class:`~reface.face.weights.NegLog`.
        Any callable is accepted.
    edge_weight
        An :class:`~reface.face.weights.EdgeWeight`;
        By default :class:`~reface.face.weights.KNNWeight` for ``"knn"`` as ``method``,
        :class:`~reface.face.weights.EpsilonWeight` for ``"egraph"`` and
        :class:`~reface.face.weights.DensityWeight` for ``"kde"``.
    graph_builder
        A :class:`~reface.face.graph.GraphBuilder`
        replacing ``method``'s default
        (:class:`~reface.face.graph.KNNGraph` or
        :class:`~reface.face.graph.RadiusGraph` built from ``n_neighbours`` and
        ``epsilon``, which must then be left out).
    density
        A :class:`~reface.face.density.DensityEstimator`
        (fitted on the data in :meth:`fit`).
        Defaults to :class:`~reface.face.density.KDEDensity`
        for ``"kde"`` and to none otherwise.
    symmetrise
        ``None`` keeps the edges chosen by the graph builder;
        ``"union"`` adds the reverse of every edge; and
        ``"mutual"`` keeps only the edges whose reverse exists as well
        (see :func:`~reface.face.graph.symmetrise`).
    edge_conditions
        Feasibility condition ``c(x_i, x_j)``;
        infeasible edges are removed after symmetrising the graph.
    prediction_threshold
        Minimum model confidence of a counterfactual.
    density_threshold
        Minimum density of a counterfactual
        (only used when a density estimator is available).
    density_quantile
        Alternative to ``density_threshold`` that does not depend on the
        scale of the densities:
        a counterfactual's density must be at least the ``density_quantile``
        quantile of the densities of the data points (e.g., ``0.1``);
        the resulting threshold is stored in ``density_threshold_``.
    target_rule
        With ``"prediction"`` candidates are points whose predicted
        probability of the target class is ``>= prediction_threshold``.
        With ``"label"`` candidates must have the target class as their
        *true label* and the model's probability of that label must be
        ``>= prediction_threshold``.
    clip_negative_weights
        Shortest paths require non-negative edge weights,
        so negative weights raise ``ValueError`` by default (``None``).
        When set, negative weights are replaced by this (small,
        non-negative) value instead, with a warning.
    """

    def __init__(
        self,
        predictor,
        method: str = "knn",
        *,
        n_neighbours: int | None = None,
        epsilon: float | None = None,
        weight_transform: WeightTransform | Callable | None = None,
        edge_weight: EdgeWeight | None = None,
        graph_builder: GraphBuilder | None = None,
        density: DensityEstimator | None = None,
        symmetrise: str | None = None,
        edge_conditions: EdgeCondition | Callable | None = None,
        prediction_threshold: float = 0.6,
        density_threshold: float | None = None,
        density_quantile: float | None = None,
        target_rule: str = "prediction",
        clip_negative_weights: float | None = None,
    ):
        if method not in _METHODS:
            raise ValueError(f"Unknown method {method!r}; choose one of {_METHODS}.")
        if not hasattr(predictor, "predict_proba"):
            raise ValueError("The predictor needs a 'predict_proba' method.")
        if target_rule not in ("prediction", "label"):
            raise ValueError("target_rule must be 'prediction' or 'label'.")
        if symmetrise not in (None, "union", "mutual"):
            raise ValueError("symmetrise must be None, 'union' or 'mutual'.")
        if density_threshold is not None and density_quantile is not None:
            raise ValueError("Set density_threshold or density_quantile, not both.")
        if density_quantile is not None and not 0 <= density_quantile <= 1:
            raise ValueError("density_quantile must be between 0 and 1.")
        if clip_negative_weights is not None and clip_negative_weights < 0:
            raise ValueError("clip_negative_weights must not be negative.")
        if graph_builder is None:
            graph_builder = self._default_builder(method, n_neighbours, epsilon)
        elif n_neighbours is not None or epsilon is not None:
            raise ValueError("Pass n_neighbours and epsilon to the graph builder instead of FACE.")
        self.predictor = predictor
        self.method = method
        self.graph_builder = graph_builder
        self.weight_transform = as_transform(weight_transform)
        self.edge_weight = edge_weight or self._default_weight(method)
        if density is None and (method == "kde" or self.edge_weight.requires_density):
            density = KDEDensity()
        if density is None and (density_threshold is not None or density_quantile is not None):
            raise ValueError(
                "density_threshold and density_quantile require a density estimator (density=...)."
            )
        self.density = density
        self.symmetrise = symmetrise
        self.edge_conditions = edge_conditions
        self.prediction_threshold = prediction_threshold
        self.density_threshold = density_threshold
        self.density_quantile = density_quantile
        self.target_rule = target_rule
        self.clip_negative_weights = clip_negative_weights

    # ------------------------------------------------------------------ #
    # Construction helpers
    # ------------------------------------------------------------------ #
    @classmethod
    def from_preset(cls, preset: str, predictor, method: str = "knn", **overrides) -> FACE:
        """Create a preconfigured implementation of the explainer.

        See :data:`reface.face.presets.PRESETS` for the available presets
        (``"2019v1"``, ``"2019v2"``, ``"2020v1"`` and ``"2021v1"``;
        ``"reference"`` is an alias of ``"2020v1"``).
        Keyword arguments override preset values.
        """
        from .presets import preset_kwargs

        return cls(predictor, method, **preset_kwargs(preset, method, **overrides))

    @property
    def n_neighbours(self) -> int | None:
        """``k`` of the graph builder (``None`` if it has none)."""
        return self.graph_builder.n_neighbours

    @property
    def epsilon(self) -> float | None:
        """Maximum edge length of the graph builder (``None`` if unbounded)."""
        return self.graph_builder.epsilon

    @staticmethod
    def _default_weight(method: str) -> EdgeWeight:
        return {"knn": KNNWeight(), "egraph": EpsilonWeight(), "kde": DensityWeight()}[method]

    @staticmethod
    def _default_builder(method: str, n_neighbours: int | None, epsilon: float | None):
        if method == "knn":
            return KNNGraph(10 if n_neighbours is None else n_neighbours, epsilon)
        if n_neighbours is not None:
            raise ValueError(f"method={method!r} does not use n_neighbours.")
        if epsilon is None:
            raise ValueError(f"method={method!r} requires epsilon (the distance threshold).")
        return RadiusGraph(epsilon)

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> FACE:
        """Build the graph over ``X``.

        ``y`` (true labels) is required for ``target_rule="label"``.
        Labels are matched with the columns of ``predict_proba`` through the
        predictor's ``classes_`` attribute;
        without it, the labels must be ``0, 1, ..., n_classes - 1``.
        """
        self.X_ = np.asarray(X, dtype=float)
        self.n_samples_, self.n_features_ = self.X_.shape
        self.probabilities_ = np.asarray(self.predictor.predict_proba(self.X_), dtype=float)
        self.classes_ = model_classes(self.predictor, self.probabilities_.shape[1])
        if y is not None:
            y = np.asarray(y)
            if y.shape[0] != self.n_samples_:
                raise ValueError("X and y have inconsistent numbers of samples.")
            self.y_ = y
            self.y_columns_ = self._columns(y)
        elif self.target_rule == "label":
            raise ValueError("target_rule='label' requires the labels y.")
        else:
            self.y_ = self.y_columns_ = None
        self.densities_ = self.density_threshold_ = None
        if self.density is not None:
            self.density.fit(self.X_)
            self.densities_ = np.asarray(self.density.density(self.X_), dtype=float).ravel()
            self.density_threshold_ = self.density_threshold
            if self.density_quantile is not None:
                self.density_threshold_ = float(np.quantile(self.densities_, self.density_quantile))
        edges = self.graph_builder.edges(self.X_, self.edge_conditions)
        sources, targets, lengths = symmetrise(_unique_edges(edges), self.symmetrise)
        if self.edge_conditions is not None:
            keep = evaluate_condition(self.edge_conditions, self.X_, sources, targets)
            sources, targets, lengths = sources[keep], targets[keep], lengths[keep]
        weights = self._weights(sources, targets, lengths)
        self.graph_ = csr_matrix(
            (weights, (sources, targets)), shape=(self.n_samples_, self.n_samples_)
        )
        return self

    def _context(self) -> WeightContext:
        return WeightContext(
            n_samples=self.n_samples_,
            n_features=self.n_features_,
            transform=self.weight_transform,
            n_neighbours=self.graph_builder.n_neighbours,
            epsilon=self.graph_builder.epsilon,
            midpoint_log_density=self.density.log_density if self.density is not None else None,
        )

    def _weights(self, sources, targets, lengths) -> np.ndarray:
        """Edge weights; zero-length edges (duplicate points) cost 0."""
        weights = np.zeros(len(lengths))
        positive = lengths > 0
        if positive.any():
            with np.errstate(invalid="ignore", divide="ignore"):
                weights[positive] = self.edge_weight.compute(
                    lengths[positive],
                    self.X_[sources[positive]],
                    self.X_[targets[positive]],
                    self._context(),
                )
        if np.isnan(weights).any():
            raise ValueError("The edge-weight formula returned NaN.")
        negative = weights < 0
        self.n_clipped_ = int(negative.sum())
        if self.n_clipped_ and self.clip_negative_weights is None:
            raise ValueError(
                f"{self.n_clipped_} of {len(weights)} edge weights are negative, "
                "for which shortest paths are not defined. "
                "Use weight_transform=NegLog(relative=True), which keeps the weights "
                "non-negative, set clip_negative_weights (e.g., 0) or use a different "
                "edge-weight formula."
            )
        if self.n_clipped_:
            weights[negative] = self.clip_negative_weights
            warnings.warn(
                f"{self.n_clipped_} of {len(weights)} edge weights were negative "
                f"and were clipped to {self.clip_negative_weights}.",
                stacklevel=3,
            )
        return weights

    # ------------------------------------------------------------------ #
    # Candidate targets
    # ------------------------------------------------------------------ #
    def _columns(self, labels) -> np.ndarray:
        """The ``predict_proba`` columns of class labels."""
        return label_columns(self.classes_, labels)

    def candidate_mask(self, target_class) -> np.ndarray:
        """Boolean mask of the data points that qualify as counterfactuals."""
        self._check_fitted()
        column = int(self._columns([target_class])[0])
        if self.target_rule == "prediction":
            confidence = self.probabilities_[:, column]
            mask = confidence >= self.prediction_threshold
        else:
            labels = self.y_columns_
            confidence = self.probabilities_[np.arange(self.n_samples_), labels]
            mask = (labels == column) & (confidence >= self.prediction_threshold)
        if self.density_threshold_ is not None:
            mask &= self.densities_ >= self.density_threshold_
        return mask

    def _confidence(self, index: int, target_class) -> float:
        if self.target_rule == "prediction":
            column = int(self._columns([target_class])[0])
        else:
            column = self.y_columns_[index]
        return float(self.probabilities_[index, column])

    # ------------------------------------------------------------------ #
    # Explaining
    # ------------------------------------------------------------------ #
    def _index(self, start) -> int:
        """Index of the explained instance given as an index or a data point."""
        if isinstance(start, (int, np.integer)) and not isinstance(start, bool):
            index = int(start)
            if not -self.n_samples_ <= index < self.n_samples_:
                raise IndexError(f"Index {index} is out of range for {self.n_samples_} points.")
            return index % self.n_samples_
        if np.ndim(start) == 1:
            return self.index_of(start)
        raise TypeError("start must be an integer index or a data point (1-D array).")

    def index_of(self, point: np.ndarray) -> int:
        """Row index of ``point`` in the fitted data (it must be a data point)."""
        self._check_fitted()
        matches = np.flatnonzero(np.all(self.X_ == np.asarray(point, dtype=float), axis=1))
        if matches.size == 0:
            raise ValueError("The instance to explain must be a row of the fitted data.")
        return int(matches[0])

    def shortest_paths(
        self,
        start: int | np.ndarray,
        individual_conditions: EdgeCondition | Callable | None = None,
    ) -> ShortestPaths:
        """Shortest paths from ``start`` (index or data point) to all nodes."""
        self._check_fitted()
        index = self._index(start)
        graph = self.graph_
        if individual_conditions is not None:
            graph = self.personalised_graph(individual_conditions)
        return shortest_paths(graph, index)

    def personalised_graph(self, individual_conditions: EdgeCondition | Callable) -> csr_matrix:
        """Copy of the graph without the edges violating per-user conditions."""
        self._check_fitted()
        graph = self.graph_.tocoo()
        keep = evaluate_condition(individual_conditions, self.X_, graph.row, graph.col)
        return csr_matrix((graph.data[keep], (graph.row[keep], graph.col[keep])), shape=graph.shape)

    def explain(
        self,
        start: int | np.ndarray,
        target_class,
        *,
        individual_conditions: Callable | EdgeCondition | None = None,
        n_counterfactuals: int | None = None,
    ) -> list[Counterfactual]:
        """Find counterfactuals for a data point.

        Parameters
        ----------
        start
            Index of the explained instance in the fitted data
            (negative indices count from the end) or
            the instance itself (which must be a row of the data).
        target_class
            Desired class of the counterfactual
            (one of the predictor's ``classes_``).
        individual_conditions
            Extra per-user feasibility condition;
            infeasible edges are removed from a copy of the graph before searching.
        n_counterfactuals
            Return at most this many counterfactuals (all by default).

        Returns
        -------
        list of Counterfactual
            Reachable candidates sorted by path distance
            (ties are sorted by index).
        """
        paths = self.shortest_paths(start, individual_conditions)
        candidates = self.candidate_mask(target_class)
        nodes = paths.reachable()
        nodes = nodes[candidates[nodes]]
        nodes = nodes[np.argsort(paths.distances[nodes], kind="stable")]
        if n_counterfactuals is not None:
            nodes = nodes[:n_counterfactuals]
        return [
            Counterfactual(
                index=int(node),
                x=self.X_[node].copy(),
                distance=float(paths.distances[node]),
                prediction=self._confidence(node, target_class),
                density=None if self.densities_ is None else float(self.densities_[node]),
                path=paths.path(node),
            )
            for node in nodes
        ]

    def explain_many(self, starts, target_class, **kwargs) -> dict[int, list[Counterfactual]]:
        """Explain several instances; returns ``{index: counterfactuals}``."""
        out = {}
        self._check_fitted()
        for start in starts:
            index = self._index(start)
            out[index] = self.explain(index, target_class, **kwargs)
        return out

    # ------------------------------------------------------------------ #
    def edges(self) -> np.ndarray:
        """Edges of the fitted graph as an ``(E, 2)`` array of node indices."""
        self._check_fitted()
        graph = self.graph_.tocoo()
        return np.stack([graph.row, graph.col], axis=1).astype(int)

    def _check_fitted(self) -> None:
        if not hasattr(self, "graph_"):
            raise RuntimeError("Call fit() before using the explainer.")

    def __repr__(self) -> str:
        return (
            f"FACE(method={self.method!r}, graph_builder={self.graph_builder!r}, "
            f"edge_weight={self.edge_weight!r}, transform={self.weight_transform!r}, "
            f"density={self.density!r}, symmetrise={self.symmetrise!r}, "
            f"edge_conditions={self.edge_conditions!r}, "
            f"prediction_threshold={self.prediction_threshold}, "
            f"density_threshold={self.density_threshold}, "
            f"density_quantile={self.density_quantile}, target_rule={self.target_rule!r}, "
            f"clip_negative_weights={self.clip_negative_weights})"
        )


def _unique_edges(edges):
    """Drop repeated edges (keeping the first occurrence of every ``i -> j``)."""
    sources, targets, lengths = edges
    if len(sources) == 0:
        return edges
    _, first = np.unique(np.stack([sources, targets]), axis=1, return_index=True)
    first = np.sort(first)
    return sources[first], targets[first], lengths[first]
