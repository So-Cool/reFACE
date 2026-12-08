import numpy as np

from reface.baselines import VanillaCounterfactual


class StuckModel:
    """A model whose target probability never reaches the threshold."""

    def predict_proba(self, X):
        return np.tile([0.9, 0.1], (len(np.atleast_2d(X)), 1))

    def output_loss_gradient(self, X, target, output="logits"):
        X = np.atleast_2d(X)
        return np.zeros(len(X)), np.ones_like(X)


def test_vanilla_takes_at_most_max_iter_steps():
    search = VanillaCounterfactual(StuckModel(), penalty=0.0, mad=np.ones(2), max_iter=7)
    result = search.explain(np.zeros(2), target_class=1)
    assert result.n_iter == 7 and not result.converged
