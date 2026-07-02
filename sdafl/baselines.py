"""Baseline aggregators: FedAvg, FedAsync (Eq. 5-6), Krum [35], Trimmed Mean [36]."""
from __future__ import annotations

import numpy as np

from .weighting import staleness_weight_fedasync


def fedavg_aggregate(global_params: np.ndarray, client_params: list[np.ndarray], sample_counts: list[int]) -> np.ndarray:
    """Standard FedAvg: weighted average of local models by dataset size (Eq. 2)."""
    total = sum(sample_counts)
    return sum(n * p for n, p in zip(sample_counts, client_params)) / total


def fedasync_update(global_params: np.ndarray, client_update: np.ndarray, delta: int, alpha: float = 0.5) -> np.ndarray:
    """FedAsync single-update mixing rule (Eq. 5): w(t+1) = (1 - a*s)w(t) + a*s*w_i(t)."""
    s = staleness_weight_fedasync(delta)
    return (1 - alpha * s) * global_params + alpha * s * client_update


def krum_select(updates: list[np.ndarray], num_byzantine: int) -> np.ndarray:
    """Krum [35]: pick the update with smallest sum of squared distances to its
    n - f - 2 nearest neighbours (robust to up to `num_byzantine` malicious updates)."""
    n = len(updates)
    f = min(num_byzantine, max(0, (n - 3) // 2))
    k = max(1, n - f - 2)
    stacked = np.stack(updates)
    dists = np.linalg.norm(stacked[:, None, :] - stacked[None, :, :], axis=2) ** 2
    scores = np.zeros(n)
    for i in range(n):
        nearest = np.sort(dists[i])[1:k + 1]  # exclude self-distance (0)
        scores[i] = nearest.sum()
    best = int(np.argmin(scores))
    return updates[best]


def trimmed_mean(updates: list[np.ndarray], trim_fraction: float = 0.2) -> np.ndarray:
    """Coordinate-wise trimmed mean [36]: drop the top/bottom trim_fraction per dimension."""
    stacked = np.stack(updates)  # (n_clients, n_params)
    n = stacked.shape[0]
    k = int(np.floor(trim_fraction * n))
    sorted_vals = np.sort(stacked, axis=0)
    trimmed = sorted_vals[k:n - k] if n - 2 * k > 0 else sorted_vals
    return trimmed.mean(axis=0)
