import warnings

import matplotlib
import numpy as np
from sklearn.neural_network import MLPClassifier

from reface.plots import figure_motivation, mark_point, plot_decision_surface

matplotlib.use("Agg")


def test_decision_surface_uses_class_labels(toy_data):
    X, y = toy_data
    model = MLPClassifier(max_iter=200, random_state=0).fit(X, np.where(y == 1, "b", "a"))
    fig, ax = matplotlib.pyplot.subplots()
    contour = plot_decision_surface(ax, X, y, model, target_class="a", colorbar=False)
    assert contour is ax
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mark_point(ax, X[0])  # an "x" marker without an edge colour warning
    fig = figure_motivation(X, y, model, X[0], {"A": X[1]}, title="toy")
    assert fig.axes[0].get_title() == "toy"
    matplotlib.pyplot.close("all")


def test_grid_covers_the_data(toy_data):
    from reface.plots import grid_over

    X, _ = toy_data
    xx, yy, _ = grid_over(X, step=0.3)
    assert xx.max() >= X[:, 0].max() and yy.max() >= X[:, 1].max()
    assert np.all(np.diff(xx[0]) <= 0.3 + 1e-12)
