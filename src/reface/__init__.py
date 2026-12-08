"""reFACE: Reimplementation of the FACE counterfactual explainer.

FACE (Feasible and Actionable Counterfactual Explanations) finds counterfactual
explanations connected to the explained instance by high-density paths through
the data.

Subpackages
-----------
face
    The FACE explainer, its components and presets.
baselines
    The baseline counterfactuals used for comparison.
gradient
    Experimental gradient-based counterfactual search.
models
    An example PyTorch neural network with input gradients
    (requires the optional ``torch`` dependency).
data
    Data set catalogue/download, loaders and synthetic data generators.
plots
    Plotting functions.
"""

from importlib.metadata import PackageNotFoundError, version

from .face import FACE, Counterfactual, FaceConf

try:
    __version__ = version("reFACE")
except PackageNotFoundError:  # pragma: no cover (running from an uninstalled source tree)
    __version__ = "0+unknown"

__all__ = ["FACE", "FaceConf", "Counterfactual", "__version__"]
