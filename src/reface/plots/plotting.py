"""Common plotting functions.

Plotting design language:
model confidence as a filled contour plot (``RdYlBu``, 20 levels);
data coloured red (class 0) / blue (class 1) with black edges;
FACE paths as black lines; and
counterfactuals marked by a green disc (darker green = longer path).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from ..labels import label_columns, model_classes

__all__ = [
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

#: Colours of class 0 and class 1.
CLASS_COLOURS = mpl.colors.ListedColormap(["#FF0000", "#0000FF"])


def grid_over(X: np.ndarray, step: float = 0.1, margin: float = 0.0):
    """Mesh grid covering the 2-D data; returns ``(xx, yy, points)``.

    The grid spans the data (plus ``margin``) with spacing of at most ``step``.
    """
    (xmin, ymin), (xmax, ymax) = X.min(axis=0) - margin, X.max(axis=0) + margin
    nx = int(np.ceil((xmax - xmin) / step)) + 1
    ny = int(np.ceil((ymax - ymin) / step)) + 1
    xx, yy = np.meshgrid(np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def plot_surface(
    ax,
    X: np.ndarray,
    function: Callable[[np.ndarray], np.ndarray],
    step: float = 0.1,
    cmap="RdYlBu",
    levels: int = 20,
    colorbar: bool = False,
    margin: float = 0.0,
):
    """Filled contour plot of ``function`` over the range of ``X``."""
    xx, yy, points = grid_over(X, step, margin)
    Z = np.asarray(function(points)).reshape(xx.shape)
    contour = ax.contourf(xx, yy, Z, levels=levels, cmap=cmap, alpha=0.8)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    if colorbar:
        ax.figure.colorbar(contour, ax=ax)
    return contour


def plot_data(ax, X: np.ndarray, y: np.ndarray, alpha: float = 1.0, size: float | None = None):
    """Scatter the data coloured by class, with a light grid."""
    ax.scatter(
        X[:, 0], X[:, 1], c=y, cmap=CLASS_COLOURS, edgecolors="k", zorder=1, alpha=alpha, s=size
    )
    ax.grid(color="k", linestyle="-", linewidth=0.50, alpha=0.75)


def plot_decision_surface(
    ax,
    X: np.ndarray,
    y: np.ndarray,
    model,
    target_class=None,
    step: float = 0.1,
    cmap="RdYlBu",
    colorbar: bool = True,
    title: str | None = None,
    point_alpha: float = 1.0,
):
    """Model probability of ``target_class`` over the data range with the data.

    ``target_class`` is a class label;
    by default, the class of ``predict_proba``'s second column.
    """
    column = 1
    if target_class is not None:
        classes = model_classes(model, np.asarray(model.predict_proba(X[:1])).shape[1])
        column = int(label_columns(classes, target_class)[0])
    plot_surface(ax, X, lambda P: model.predict_proba(P)[:, column], step, cmap, colorbar=colorbar)
    plot_data(ax, X, y, alpha=point_alpha)
    if title:
        ax.set_title(title)
    return ax


def plot_density_surface(ax, X, y, density: Callable, step: float = 0.1, colorbar: bool = True):
    """A density (e.g., ``KDEDensity.density``) over the data range with the data."""
    plot_surface(ax, X, density, step, cmap="Blues", colorbar=colorbar)
    plot_data(ax, X, y)
    return ax


def plot_path(ax, X: np.ndarray, path: Sequence[int], colour="lightgreen"):
    """Draw one path (black segments) and mark its end point."""
    path = list(path)
    for i, j in zip(path[:-1], path[1:], strict=True):
        ax.plot(X[[i, j], 0], X[[i, j], 1], "k", alpha=0.50)
    ax.scatter(
        X[path[-1], 0],
        X[path[-1], 1],
        marker="o",
        facecolors=colour,
        edgecolors=colour,
        alpha=0.50,
        zorder=2,
        s=150,
    )


def plot_counterfactual_paths(ax, X: np.ndarray, counterfactuals, n_paths: int = 5):
    """Draw the paths of the first ``n_paths`` counterfactuals."""
    colours = plt.cm.Greens(np.linspace(0.3, 1, n_paths))
    for colour, counterfactual in zip(colours, counterfactuals[:n_paths], strict=False):
        plot_path(ax, X, counterfactual.path, colour)
    return ax


def plot_graph_edges(ax, X: np.ndarray, edges: np.ndarray, alpha: float = 0.3, linewidth=0.5):
    """Draw graph edges given as an ``(E, 2)`` index array."""
    segments = np.stack([X[edges[:, 0]], X[edges[:, 1]]], axis=1)
    ax.add_collection(
        mpl.collections.LineCollection(segments, colors="k", alpha=alpha, linewidths=linewidth)
    )
    return ax


def plot_trajectory(ax, trajectory: Sequence[np.ndarray], cmap="Greens", marker="x", size=60):
    """Mark the iterates of a gradient-based search."""
    points = np.asarray(trajectory)
    colours = plt.get_cmap(cmap)(np.linspace(0.2, 1, len(points)))
    ax.scatter(points[:, 0], points[:, 1], c=colours, marker=marker, s=size, zorder=3)
    return ax


def mark_point(ax, x, colour="lightgreen", marker="x", size=200, label=None):
    """Mark a single point (e.g., the explained instance)."""
    filled = mpl.markers.MarkerStyle(marker).is_filled()
    ax.scatter(
        x[0],
        x[1],
        c=colour,
        edgecolor="k" if filled else None,
        s=size,
        marker=marker,
        alpha=0.75,
        zorder=3,
        label=label,
    )


def plot_digit_path(
    images: np.ndarray,
    path: Sequence[int],
    labels=None,
    title_prefix: str = "",
    ncols: int = 10,
    cmap="gray_r",
):
    """Show the images along a path, left to right (labels as titles if given)."""
    path = list(path)
    ncols = min(ncols, len(path))
    nrows = int(np.ceil(len(path) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, 1.9 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, index in zip(axes.ravel(), path, strict=False):
        ax.imshow(np.asarray(images[index]).reshape(28, 28), cmap=cmap, interpolation="nearest")
        if labels is not None:
            ax.set_title(f"{title_prefix}{labels[index]}", fontsize=9)
    fig.tight_layout()
    return fig


def save_figure(fig, name: str, directory: str | Path | None = None, formats=("pdf",)):
    """Save a figure as ``<directory>/<name>.<format>``; returns the paths.

    The default directory is ``figures`` in the repository root.
    """
    if directory is None:
        from ..data.catalogue import project_root

        directory = project_root() / "figures"
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = directory / f"{name}.{fmt}"
        fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    return paths
