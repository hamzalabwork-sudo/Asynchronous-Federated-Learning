"""Phase-2 aggregation protocol pi_agg (Sec. III-H, Eq. 16)."""
from __future__ import annotations

import numpy as np


def weighted_aggregate(global_params: np.ndarray, updates: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """w^(t+1) = w^(t) + sum_i w_i (w_i_update - w^(t)) / sum_i w_i (Eq. 16)."""
    if not updates:
        return global_params
    total_w = sum(weights)
    if total_w <= 0:
        return global_params
    delta = sum(w * (u - global_params) for u, w in zip(updates, weights)) / total_w
    return global_params + delta


def normalize_weights(weights: list[float]) -> list[float]:
    """Property III.7: sum_i w_tilde_i = 1."""
    total = sum(weights)
    if total <= 0:
        return [1.0 / len(weights)] * len(weights)
    return [w / total for w in weights]
