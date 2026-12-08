"""Toy neural network implemented in PyTorch for synthetic experiments.

The model implements scikit-learn-style interface so that it can be passed
to :class:`~reface.face.FACE` (needs ``predict_proba``) and
to :class:`~reface.baselines.VanillaCounterfactual` (needs input gradients).

The architecture consists of fully connected ReLU layers --
two for ``DEFAULT_HIDDEN_LAYERS`` or five for ``EXTRA_HIDDEN_LAYERS``,
each of length 10 -- and two output logits, initialised with
PyTorch's default ``nn.Linear``.
The training uses Adam (learning rate ``1e-3``), cross-entropy loss and
100 epochs of mini-batches of 50, applied to a random 75 % of the data
(``train_test_split`` default) with the remaining 25 % held out.

Requires the optional ``torch`` dependency (``uv sync --extra torch``).
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

try:
    import torch
    from torch import nn
except ImportError as error:  # pragma: no cover - optional dependency
    raise ImportError(
        "reface.models needs PyTorch; install it with `uv sync --extra torch` "
        "or `pip install 'reFACE[torch]'`."
    ) from error

__all__ = ["DEFAULT_HIDDEN_LAYERS", "EXTRA_HIDDEN_LAYERS", "MLPClassifier", "NeuralNet"]

#: Hidden layers of the default network.
DEFAULT_HIDDEN_LAYERS = (10, 10)
#: Hidden layers of a bigger network.
EXTRA_HIDDEN_LAYERS = (10, 10, 10, 10, 10)


class NeuralNet(nn.Module):
    """Fully connected ReLU network returning logits."""

    def __init__(self, input_size: int, hidden_layer_sizes, num_classes: int):
        super().__init__()
        sizes = [input_size, *hidden_layer_sizes]
        layers: list[nn.Module] = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
            layers += [nn.Linear(fan_in, fan_out), nn.ReLU()]
        layers.append(nn.Linear(sizes[-1], num_classes))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class MLPClassifier:
    """Scikit-learn-style wrapper around :class:`NeuralNet`.

    Parameters
    ----------
    hidden_layer_sizes
        Width of every hidden layer.
    n_epochs, batch_size, learning_rate
        Training settings.
    test_size
        Fraction of the data held out from training;
        its accuracy is stored in ``test_accuracy_``.
        Use ``0`` to train on all data.
    random_state
        Seed for the split, the initialisation and the mini-batch order.
    """

    def __init__(
        self,
        hidden_layer_sizes=DEFAULT_HIDDEN_LAYERS,
        n_epochs: int = 100,
        batch_size: int = 50,
        learning_rate: float = 1e-3,
        test_size: float = 0.25,
        random_state: int | None = None,
    ):
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.test_size = test_size
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    @staticmethod
    def _tensor(X) -> torch.Tensor:
        return torch.as_tensor(np.atleast_2d(np.asarray(X, dtype=np.float32)))

    def fit(self, X, y) -> MLPClassifier:
        """Train the network."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_, y_index = np.unique(y, return_inverse=True)
        seed = self.random_state
        if self.test_size:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_index, test_size=self.test_size, random_state=seed
            )
        else:
            X_train, y_train, X_test, y_test = X, y_index, None, None
        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)
        else:
            generator.seed()
        with torch.random.fork_rng():
            torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))
            self.module_ = NeuralNet(X.shape[1], self.hidden_layer_sizes, len(self.classes_))
        optimiser = torch.optim.Adam(self.module_.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        xs = torch.as_tensor(X_train)
        ys = torch.as_tensor(y_train, dtype=torch.long)
        self.module_.train()
        for _ in range(self.n_epochs):
            permutation = torch.randperm(len(xs), generator=generator)
            for start in range(0, len(xs), self.batch_size):
                batch = permutation[start : start + self.batch_size]
                optimiser.zero_grad()
                loss = criterion(self.module_(xs[batch]), ys[batch])
                loss.backward()
                optimiser.step()
        self.module_.eval()
        self.train_accuracy_ = float(np.mean(self.predict(X_train) == self.classes_[y_train]))
        if X_test is not None:
            self.test_accuracy_ = float(np.mean(self.predict(X_test) == self.classes_[y_test]))
        return self

    # ------------------------------------------------------------------ #
    def logits(self, X) -> np.ndarray:
        """Network outputs before the softmax."""
        with torch.no_grad():
            return self.module_(self._tensor(X)).numpy().astype(float)

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities (softmax over the classes)."""
        with torch.no_grad():
            return torch.softmax(self.module_(self._tensor(X)), dim=1).numpy().astype(float)

    def predict(self, X) -> np.ndarray:
        """Most probable class."""
        return self.classes_[np.argmax(self.logits(X), axis=1)]

    def output_loss_gradient(self, X, target, output: str = "logits"):
        """Squared error between the outputs and ``target`` and its input gradient.

        Parameters
        ----------
        X
            Inputs, shape ``(n, d)``.
        target
            Target output vectors, shape ``(n, n_classes)`` (e.g., one-hot).
        output
            ``"logits"`` or ``"proba"``.

        Returns
        -------
        loss : ndarray of shape (n,)
        gradient : ndarray of shape (n, d)
        """
        x = self._tensor(X).requires_grad_(True)
        out = self.module_(x)
        if output == "proba":
            out = torch.softmax(out, dim=1)
        elif output != "logits":
            raise ValueError("output must be 'logits' or 'proba'.")
        loss = ((out - torch.as_tensor(np.asarray(target, dtype=np.float32))) ** 2).sum(dim=1)
        loss.sum().backward()
        return loss.detach().numpy().astype(float), x.grad.numpy().astype(float)
