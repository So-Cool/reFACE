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
    Gradient-based counterfactual search prototype.
models
    A NumPy MLP with input gradients.
data
    Data set catalogue/download, loaders and synthetic data generators.
plots
    Plotting functions.
"""

from .face import FACE, FaceConf, Counterfactual

__version__ = "0.1"

__all__ = ["FACE", "FaceConf", "Counterfactual", "__version__"]
