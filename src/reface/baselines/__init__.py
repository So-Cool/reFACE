"""Baseline counterfactual methods."""

from .vanilla import VanillaCounterfactual, VanillaResult, median_absolute_deviation

__all__ = ["VanillaCounterfactual", "VanillaResult", "median_absolute_deviation"]
