import numpy as np
import pytest

from reface.baselines import VanillaCounterfactual


class StuckModel:
    """A model whose target probability never reaches the threshold."""

    def predict_proba(self, X):
        return np.tile([0.9, 0.1], (len(np.atleast_2d(X)), 1))

    def probability_loss_gradient(self, X, column):
        X = np.atleast_2d(X)
        return np.zeros(len(X)), np.ones_like(X)


def test_vanilla_takes_at_most_max_iter_steps():
    search = VanillaCounterfactual(StuckModel(), penalty=0.0, mad=np.ones(2), max_iter=7)
    result = search.explain(np.zeros(2), target_class=1)
    assert result.n_iter == 7 and not result.converged


def test_zero_mad_is_replaced():
    X = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 4.0], [1.0, 3.0]])  # MAD of feature 0 is 0
    search = VanillaCounterfactual(StuckModel(), penalty=0.5, max_iter=3).fit(X)
    assert np.allclose(search.mad, [1.0, 1.0])
    assert search.explain(np.zeros(2), target_class=1).n_iter == 3  # the search runs


class LabelledModel(StuckModel):
    classes_ = np.array(["no", "yes"])


def test_vanilla_uses_class_labels():
    search = VanillaCounterfactual(LabelledModel(), penalty=0.0, mad=np.ones(2), max_iter=2)
    assert search.explain(np.zeros(2), target_class="yes").prediction == 0.1
    with pytest.raises(ValueError, match="Unknown class labels"):
        search.explain(np.zeros(2), target_class=1)


def test_penalty_decays_while_the_threshold_is_not_reached():
    search = VanillaCounterfactual(
        StuckModel(),
        penalty=0.5,
        penalty_decay=0.5,
        steps_per_penalty=2,
        mad=np.ones(2),
        max_iter=6,
    )
    assert search.explain(np.zeros(2), target_class=1).penalty == 0.5 * 0.5**3
