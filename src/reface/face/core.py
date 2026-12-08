"""The FACE counterfactual explainer.

:class:`FACE` proceeds in four steps:

1. build a graph over the data with density-aware edge weights
   (k-NN graph, ε-graph or KDE-weighted graph);
2. optionally remove infeasible edges (feasibility *conditions*);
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
weight transform, density estimator, path solver and conditions)
so new variants can be assembled without subclassing;
see ``notebooks/04_extending_reface.ipynb`` for an example.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .conditions import EdgeCondition, evaluate_condition
from .config import FaceConf
from .density import DensityEstimator, KDEDensity
from .graph import Graph, GraphBuilder, KNNGraph, RadiusGraph, kernel_to_graph
from .paths import PathSolver, ShortestPaths, get_solver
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
        Density statistic compared with the density threshold
        (``None`` if no density threshold is used).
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
        ``k`` of the kNN graph.
    epsilon
        Maximum edge length (all methods; required for ``"egraph"`` and ``"kde"``).
    weight_transform
        Maps a (proxy) density to a cost;
        default :class:`~reface.face.weights.NegLog`.
        Any callable is accepted.
    edge_weight
        An :class:`~reface.face.weights.EdgeWeight`;
        By default :class:`~reface.face.weights.KNNWeight` for ``"knn"`` as ``method``,
        :class:`~reface.face.weights.EpsilonWeight` for ``"egraph"`` and
        :class:`~reface.face.weights.DensityWeight` for ``"kde"``.
    graph_builder
        A :class:`~reface.face.graph.GraphBuilder`;
        overrides ``method``'s default (``KNNGraph`` / ``RadiusGraph``).
    density
        A :class:`~reface.face.density.DensityEstimator`
        (fitted on the data in :meth:`fit`).
        Defaults to :class:`~reface.face.density.KDEDensity`
        for ``"kde"`` and to none otherwise.
    directed
        Build a directed graph.
        If ``False`` every edge is also added in the reverse direction
        (later edges overwrite earlier ones).
    lower_triangle_edges
        Only use kernel entries ``i > j`` when building the graph
        (implies ``directed=False`` semantics for those entries).
    edge_conditions
        Feasibility condition ``c(x_i, x_j)`` applied when building the graph.
    prediction_threshold
        Minimum model confidence of a counterfactual.
    density_threshold
        Minimum density statistic of a counterfactual
        (only used when a density estimator is available).
    target_rule
        With ``"prediction"`` candidates are points whose predicted
        probability of the target class is ``>= prediction_threshold``.
        With ``"label"`` candidates must have the target class as their
        *true label* and the model's probability of that label must be
        ``>= prediction_threshold``.
    solver
        ``"scipy"`` or ``"python"`` (pure-Python) implementation of
        Dijkstra;
        also accepts :class:`~reface.face.paths.PathSolver`.
    config
        :class:`~reface.face.config.FaceConf`;
        defaults to all the configuration options set to ``True``.
    clip_negative_weights
        When set, replace negative edge weights by this (small, positive) value
        and warn;
        with ``None`` (default) negative edge weights are left unchanged, so
        they raise ``ValueError`` unless
        ``FaceConf.reject_negative_weights`` is disabled.
    """

    def __init__(
        self,
        predictor,
        method: str = "knn",
        *,
        n_neighbours: int = 10,
        epsilon: float | None = None,
        weight_transform: WeightTransform | Callable | None = None,
        edge_weight: EdgeWeight | None = None,
        graph_builder: GraphBuilder | None = None,
        density: DensityEstimator | None = None,
        directed: bool = True,
        lower_triangle_edges: bool = False,
        edge_conditions: EdgeCondition | Callable | None = None,
        prediction_threshold: float = 0.6,
        density_threshold: float | None = None,
        target_rule: str = "prediction",
        solver: str | PathSolver = "scipy",
        config: FaceConf | None = None,
        clip_negative_weights: float | None = None,
    ):
        if method not in _METHODS:
            raise ValueError(f"Unknown method {method!r}; choose one of {_METHODS}.")
        if not hasattr(predictor, "predict_proba"):
            raise ValueError("The predictor needs a 'predict_proba' method.")
        if target_rule not in ("prediction", "label"):
            raise ValueError("target_rule must be 'prediction' or 'label'.")
        if method in ("egraph", "kde") and epsilon is None and graph_builder is None:
            raise ValueError(f"method={method!r} requires epsilon (the distance threshold).")
        self.predictor = predictor
        self.method = method
        self.n_neighbours = n_neighbours
        self.epsilon = epsilon
        self.weight_transform = as_transform(weight_transform)
        self.edge_weight = edge_weight or self._default_weight(method)
        self.graph_builder = graph_builder or self._default_builder(method)
        if density is None and (method == "kde" or self.edge_weight.requires_density):
            density = KDEDensity()
        self.density = density
        self.directed = directed
        self.lower_triangle_edges = lower_triangle_edges
        self.edge_conditions = edge_conditions
        self.prediction_threshold = prediction_threshold
        self.density_threshold = density_threshold
        self.target_rule = target_rule
        self.config = config or FaceConf()
        if clip_negative_weights is not None and clip_negative_weights <= 0:
            raise ValueError("clip_negative_weights must be positive (0 would remove the edge).")
        self.clip_negative_weights = clip_negative_weights
        self.solver = get_solver(solver, include_sink_nodes=self.config.include_sink_nodes)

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

        kwargs = preset_kwargs(preset, method, **overrides)
        face_method = kwargs.pop("method")
        return cls(predictor, face_method, **kwargs)

    @staticmethod
    def _default_weight(method: str) -> EdgeWeight:
        return {"knn": KNNWeight(), "egraph": EpsilonWeight(), "kde": DensityWeight()}[method]

    def _default_builder(self, method: str) -> GraphBuilder:
        if method == "knn":
            return KNNGraph(self.n_neighbours, self.epsilon)
        return RadiusGraph(self.epsilon)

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
        n_classes = self.probabilities_.shape[1]
        self.classes_ = np.asarray(getattr(self.predictor, "classes_", np.arange(n_classes)))
        if len(self.classes_) != n_classes:
            raise ValueError(
                f"The predictor has {len(self.classes_)} classes but predict_proba "
                f"returns {n_classes} columns."
            )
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
        self.__dict__.pop("_density_statistic", None)  # computed for the previous data
        if self.density is not None:
            self.density.fit(self.X_)
        self.kernel_ = self.graph_builder.build(
            self.X_,
            self.edge_weight,
            self._context(),
            condition=self.edge_conditions,
            config=self.config,
        )
        negative = self.kernel_ < 0
        self.n_clipped_ = 0
        if self.clip_negative_weights is not None and negative.any():
            self.n_clipped_ = int(negative.sum())
            self.kernel_[negative] = self.clip_negative_weights
            warnings.warn(
                f"{self.n_clipped_} of {np.count_nonzero(self.kernel_)} edge weights were negative "
                f"and were clipped to {self.clip_negative_weights}.",
                stacklevel=2,
            )
        self.graph_ = self._make_graph(self.kernel_, directed=self.directed)
        return self

    def _context(self) -> WeightContext:
        return WeightContext(
            n_samples=self.n_samples_,
            n_features=self.n_features_,
            transform=self.weight_transform,
            n_neighbours=getattr(self.graph_builder, "n_neighbours", None),
            epsilon=getattr(self.graph_builder, "epsilon", None),
            midpoint_density=self.density.density if self.density is not None else None,
        )

    def _make_graph(self, kernel: np.ndarray, directed: bool) -> Graph:
        graph = kernel_to_graph(
            kernel,
            undirected=not directed or self.lower_triangle_edges,
            lower_triangle_only=self.lower_triangle_edges,
        )
        if self.config.reject_negative_weights and graph.n_edges and graph.min_weight() < 0:
            raise ValueError(
                "The graph has negative edge weights, for which Dijkstra's algorithm is incorrect. "
                "Use a different weight transform/formula, opt in to clip_negative_weights=1e-12 or "
                "pass config=FaceConf().but(reject_negative_weights=False)."
            )
        return graph

    # ------------------------------------------------------------------ #
    # Candidate targets
    # ------------------------------------------------------------------ #
    def _columns(self, labels) -> np.ndarray:
        """The ``predict_proba`` columns of class labels."""
        index = {label: column for column, label in enumerate(self.classes_.tolist())}
        labels = np.asarray(labels).tolist()
        unknown = sorted({label for label in labels if label not in index}, key=str)
        if unknown:
            raise ValueError(
                f"Unknown class labels {unknown}; "
                f"the predictor's classes are {self.classes_.tolist()}."
            )
        return np.array([index[label] for label in labels], dtype=int)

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
        if self.density_threshold is not None and self.density is not None:
            mask &= self.density_statistic() >= self.density_threshold
        return mask

    def density_statistic(self) -> np.ndarray:
        """The density statistic of every data point (cached until the next :meth:`fit`)."""
        if not hasattr(self, "_density_statistic"):
            self._density_statistic = np.asarray(
                self.density.threshold_statistic(self.X_), dtype=float
            ).ravel()
        return self._density_statistic

    def _confidence(self, index: int, target_class) -> float:
        if self.target_rule == "prediction":
            column = int(self._columns([target_class])[0])
        else:
            column = self.y_columns_[index]
        return float(self.probabilities_[index, column])

    # ------------------------------------------------------------------ #
    # Explaining
    # ------------------------------------------------------------------ #
    def index_of(self, point: np.ndarray) -> int:
        """Row index of ``point`` in the fitted data (it must be a data point)."""
        self._check_fitted()
        matches = np.flatnonzero(np.all(self.X_ == np.asarray(point, dtype=float), axis=1))
        if matches.size == 0:
            raise ValueError("The instance to explain must be a row of the fitted data.")
        return int(matches[0])

    def shortest_paths(
        self, start: int | np.ndarray, individual_conditions: Callable | None = None
    ) -> ShortestPaths:
        """Shortest paths from ``start`` (index or data point) to all nodes."""
        self._check_fitted()
        index = start if np.isscalar(start) else self.index_of(start)
        graph = self.graph_
        if individual_conditions is not None:
            graph = self.personalised_graph(individual_conditions)
        return self.solver.solve(graph, int(index))

    def personalised_graph(self, individual_conditions: Callable | EdgeCondition) -> Graph:
        """Remove edges violating per-user conditions from the base graph."""
        kernel = self.kernel_.copy()
        sources, targets = np.nonzero(kernel)
        if self.config.condition_is_directional:
            keep = evaluate_condition(individual_conditions, self.X_, sources, targets)
            kernel[sources[~keep], targets[~keep]] = 0
        else:
            n = self.n_samples_
            hi, lo = np.tril_indices(n, k=-1)  # hi > lo
            nonzero = (kernel[hi, lo] != 0) | (kernel[lo, hi] != 0)
            hi, lo = hi[nonzero], lo[nonzero]
            # c(x_i, x_j) with i > j, as when building the graph
            keep = evaluate_condition(individual_conditions, self.X_, hi, lo)
            kernel[hi[~keep], lo[~keep]] = 0
            kernel[lo[~keep], hi[~keep]] = 0
        directed = self.directed if self.config.personalised_graph_is_directed else False
        return self._make_graph(kernel, directed=directed)

    def explain(
        self,
        start: int | np.ndarray,
        target_class: int,
        *,
        individual_conditions: Callable | EdgeCondition | None = None,
        n_counterfactuals: int | None = None,
    ) -> list[Counterfactual]:
        """Find counterfactuals for a data point.

        Parameters
        ----------
        start
            Index of the explained instance in the fitted data or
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
            (ties keep the order of :attr:`ShortestPaths.order`).
        """
        paths = self.shortest_paths(start, individual_conditions)
        candidates = self.candidate_mask(target_class)
        density = (
            self.density_statistic()
            if self.density_threshold is not None and self.density is not None
            else None
        )
        results = []
        for node in paths.order:
            if not candidates[node]:
                continue
            results.append(
                Counterfactual(
                    index=int(node),
                    x=self.X_[node],
                    distance=float(paths.distances[node]),
                    prediction=self._confidence(node, target_class),
                    density=None if density is None else float(density[node]),
                    path=paths.path(node),
                )
            )
        results.sort(key=lambda c: c.distance)
        return results[:n_counterfactuals] if n_counterfactuals is not None else results

    def explain_many(self, starts, target_class, **kwargs) -> dict[int, list[Counterfactual]]:
        """Explain several instances; returns ``{index: counterfactuals}``."""
        out = {}
        for start in starts:
            index = start if np.isscalar(start) else self.index_of(start)
            out[int(index)] = self.explain(index, target_class, **kwargs)
        return out

    # ------------------------------------------------------------------ #
    def edges(self) -> np.ndarray:
        """Edges of the fitted graph as an ``(E, 2)`` array of node indices."""
        self._check_fitted()
        return np.array(list(self.graph_.weights.keys()), dtype=int).reshape(-1, 2)

    def _check_fitted(self) -> None:
        if not hasattr(self, "graph_"):
            raise RuntimeError("Call fit() before using the explainer.")

    def __repr__(self) -> str:
        return (
            f"FACE(method={self.method!r}, graph_builder={self.graph_builder!r}, "
            f"edge_weight={self.edge_weight!r}, transform={self.weight_transform!r}, "
            f"density={self.density!r}, directed={self.directed}, "
            f"target_rule={self.target_rule!r}, solver={self.solver!r})"
        )
