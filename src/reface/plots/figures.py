"""Functions for plotting FACE figures and visualisations.

Each function takes pre-computed results and returns a Matplotlib figure.
Use :func:`reface.plots.plotting.save_figure` to write PDFs.

==========================  =====================================================
Function                    Figure
==========================  =====================================================
:func:`figure_motivation`   An explained point and hand-picked counterfactuals
:func:`figure_face_paths`   Shortest FACE paths over the model's decision surface
:func:`figure_density`      Density surface with optional FACE paths
:func:`figure_vanilla`      Baseline counterfactuals for several settings
:func:`figure_digit_path`   MNIST images along a FACE path
==========================  =====================================================

``notebooks/05_visualisations.ipynb`` demonstrates all of them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np

from .plotting import (
    mark_point,
    plot_counterfactual_paths,
    plot_decision_surface,
    plot_density_surface,
    plot_digit_path,
)

__all__ = [
    "figure_motivation",
    "figure_face_paths",
    "figure_density",
    "figure_vanilla",
    "figure_digit_path",
]


def _label(ax, point, text):
    label = ax.text(
        point[0] + 0.2, point[1] - 0.1, text, color="lightgreen", weight="bold", fontsize=15
    )
    label.set_path_effects(
        [path_effects.Stroke(linewidth=3, foreground="black"), path_effects.Normal()]
    )


def figure_motivation(
    X,
    y,
    model,
    subject,
    targets: Mapping[str, np.ndarray],
    title: str | None = None,
    figsize=(6.4, 4.8),
):
    """Plot the explained point and the hand-picked counterfactuals A, B, C & D."""
    fig, ax = plt.subplots(figsize=figsize)
    plot_decision_surface(ax, X, y, model, cmap="RdBu", title=title, point_alpha=0.5)
    mark_point(ax, subject)
    for name, target in targets.items():
        ax.arrow(
            subject[0],
            subject[1],
            target[0] - subject[0],
            target[1] - subject[1],
            head_width=0.2,
            head_length=0.1,
            width=0.02,
            fc="k",
            ec="k",
            length_includes_head=True,
        )
        _label(ax, target, name)
    return fig


def figure_face_paths(
    X, y, model, counterfactuals, n_paths: int = 5, title: str | None = None, figsize=(6.4, 4.8)
):
    """Plot the decision surface with the ``n_paths`` shortest FACE paths."""
    fig, ax = plt.subplots(figsize=figsize)
    plot_decision_surface(ax, X, y, model, title=title)
    plot_counterfactual_paths(ax, X, counterfactuals, n_paths)
    return fig


def figure_density(X, y, density, counterfactuals=(), n_paths: int = 5, figsize=(6.4, 4.8)):
    """Plot the density surface with optional FACE paths."""
    fig, ax = plt.subplots(figsize=figsize)
    plot_density_surface(ax, X, y, density)
    if counterfactuals:
        plot_counterfactual_paths(ax, X, list(counterfactuals), n_paths)
    return fig


def figure_vanilla(
    X, y, model, subject, results: Sequence[tuple[str, np.ndarray]], figsize=(6.4, 4.8)
):
    """Plot the baseline counterfactuals for several settings.

    ``results`` is a sequence of ``(label, counterfactual)`` pairs, e.g.,
    ``("p = 1, t = 0.7", point)``.
    """
    fig, ax = plt.subplots(figsize=figsize)
    plot_decision_surface(ax, X, y, model, step=0.25, colorbar=False)
    colours = plt.get_cmap("Purples")(np.linspace(0, 1, len(results)))
    handles = []
    for colour, (label, point) in zip(colours, results, strict=True):
        handles.append(
            ax.scatter(
                point[0],
                point[1],
                zorder=2,
                color=colour,
                marker="*",
                s=200,
                alpha=0.5,
                edgecolor="b",
                label=label,
            )
        )
    ax.legend(
        handles=handles,
        scatterpoints=1,
        loc=1,
        ncol=1,
        fontsize=10,
        frameon=True,
        edgecolor="b",
        framealpha=0.25,
    )
    ax.scatter(subject[0], subject[1], zorder=2, color="lightgreen", marker="x", s=200, alpha=0.5)
    return fig


def figure_digit_path(images, path):
    """Plot the MNIST images along the FACE path; white digits on black, no titles."""
    fig = plot_digit_path(images, path, cmap="gray")
    fig.subplots_adjust(wspace=0.05)
    return fig
