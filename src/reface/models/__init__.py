"""Predictive models (requires the optional `torch` dependency)."""

from .mlp import DEFAULT_HIDDEN_LAYERS, EXTRA_HIDDEN_LAYERS, MLPClassifier

__all__ = ["DEFAULT_HIDDEN_LAYERS", "EXTRA_HIDDEN_LAYERS", "MLPClassifier"]
