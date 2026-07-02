"""Shared federated-partitioning utilities and dataset container.

None of the three benchmark datasets used in the paper (Stafford
Environmental Sensor Telemetry, HCRL IoT-Environment, IoT Mental Health) are
bundled here -- they are third-party Kaggle/HKSecurity downloads. To keep
the simulation runnable offline and deterministic, each dataset module
synthesizes data that mirrors the paper's described structure (client count,
feature count, class count, per-device heterogeneity, straggler multiplier).
If real CSVs are dropped into ``data/raw/`` (see each module's docstring),
the loader will use them instead of the synthetic generator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClientData:
    client_id: int
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    delay: int = 1


@dataclass
class FederatedDataset:
    clients: list[ClientData]
    n_features: int
    n_classes: int

    def global_test_set(self) -> tuple[np.ndarray, np.ndarray]:
        X = np.concatenate([c.X_test for c in self.clients])
        y = np.concatenate([c.y_test for c in self.clients])
        return X, y


def dirichlet_label_partition(y: np.ndarray, n_clients: int, alpha: float, rng: np.random.Generator) -> list[np.ndarray]:
    """Partitions sample indices across clients with a Dirichlet label-skew of concentration `alpha`.

    Smaller alpha -> more non-IID (label distributions differ sharply across clients).
    """
    n_classes = int(y.max()) + 1
    client_indices: list[list[int]] = [[] for _ in range(n_clients)]
    for c in range(n_classes):
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(alpha * np.ones(n_clients))
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for client_id, part in enumerate(np.split(idx_c, splits)):
            client_indices[client_id].extend(part.tolist())
    return [np.array(sorted(idx)) for idx in client_indices]


def fit_global_scaler(train_arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Fits mean/std on the pooled training data across ALL clients.

    Deliberately global rather than per-client: standardizing each client
    independently would force every client's local mean/variance to ~(0, 1),
    which erases exactly the cross-client heterogeneity signal that Phase-1
    summaries (Sec. III-E) and the relevance metric (Def. III.5) are meant to
    detect. A single shared scaler keeps genuine non-IID differences visible.
    """
    pooled = np.concatenate(train_arrays)
    return pooled.mean(axis=0), pooled.std(axis=0) + 1e-8


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def train_test_split_indices(n: int, test_frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    idx = rng.permutation(n)
    n_test = max(1, int(n * test_frac))
    return idx[n_test:], idx[:n_test]
