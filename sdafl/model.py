"""Multinomial logistic regression trained with mini-batch SGD.

Matches the paper's stated training configuration (Sec. IV-A): mini-batch
SGD, L2 regularization, gradient clipping and momentum. Implemented in plain
NumPy so the whole simulation has no deep-learning framework dependency.
"""
from __future__ import annotations

import numpy as np


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / ez.sum(axis=1, keepdims=True)


class SoftmaxClassifier:
    def __init__(self, n_features: int, n_classes: int, seed: int = 0):
        self.n_features = n_features
        self.n_classes = n_classes
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.01, size=(n_features, n_classes))
        self.b = np.zeros(n_classes)
        self._velocity = None

    # ---- parameter (de)serialization -------------------------------------------------
    def get_params(self) -> np.ndarray:
        return np.concatenate([self.W.ravel(), self.b.ravel()])

    def set_params(self, flat: np.ndarray) -> None:
        n_w = self.n_features * self.n_classes
        self.W = flat[:n_w].reshape(self.n_features, self.n_classes).copy()
        self.b = flat[n_w:].copy()

    def clone_params(self) -> np.ndarray:
        return self.get_params().copy()

    # ---- inference ---------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(X @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == y).mean())

    # ---- training ------------------------------------------------------------------------
    def local_train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 1,
        lr: float = 0.05,
        batch_size: int = 64,
        l2: float = 0.001,
        clip_norm: float = 5.0,
        momentum: float = 0.9,
        seed: int = 0,
    ) -> np.ndarray:
        """Runs K local SGD steps (Eq. 4) and returns the updated flat parameter vector."""
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        if self._velocity is None:
            self._velocity = np.zeros_like(self.get_params())

        y_onehot = np.eye(self.n_classes)[y]
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                xb, yb = X[idx], y_onehot[idx]
                probs = _softmax(xb @ self.W + self.b)
                grad_logits = (probs - yb) / len(idx)
                grad_W = xb.T @ grad_logits + l2 * self.W
                grad_b = grad_logits.sum(axis=0)

                grad = np.concatenate([grad_W.ravel(), grad_b.ravel()])
                grad_norm = np.linalg.norm(grad)
                if grad_norm > clip_norm:
                    grad = grad * (clip_norm / (grad_norm + 1e-12))

                self._velocity = momentum * self._velocity - lr * grad
                flat = self.get_params() + self._velocity
                self.set_params(flat)

        return self.get_params()
