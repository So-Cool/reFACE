"""Plotting functions and FACE visualisations."""

from .figures import (
    figure_density,
    figure_digit_path,
    figure_face_paths,
    figure_motivation,
    figure_vanilla,
)
from .plotting import (
    CLASS_COLOURS,
    grid_over,
    mark_point,
    plot_counterfactual_paths,
    plot_data,
    plot_decision_surface,
    plot_density_surface,
    plot_digit_path,
    plot_graph_edges,
    plot_path,
    plot_surface,
    plot_trajectory,
    save_figure,
)

__all__ = [
    "figure_motivation",
    "figure_face_paths",
    "figure_density",
    "figure_vanilla",
    "figure_digit_path",
    "CLASS_COLOURS",
    "grid_over",
    "plot_surface",
    "plot_decision_surface",
    "plot_density_surface",
    "plot_data",
    "plot_path",
    "plot_counterfactual_paths",
    "plot_graph_edges",
    "plot_trajectory",
    "mark_point",
    "plot_digit_path",
    "save_figure",
]
