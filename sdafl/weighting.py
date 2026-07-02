"""Phase-2 relevance-weighted staleness protocol (Sec. III-G, Def. III.5-III.6)."""
from __future__ import annotations

import numpy as np


def staleness_weight_exponential(delta: int, lam: float) -> float:
    """s(Delta) = exp(-lambda * Delta), used by SDA-FL."""
    return float(np.exp(-lam * delta))


def staleness_weight_fedasync(delta: int) -> float:
    """s(Delta) = 1 / (Delta + 1) (Eq. 6), used by the FedAsync baseline."""
    return 1.0 / (delta + 1)


def relevance_cosine(sigma_i: np.ndarray, G: np.ndarray) -> float:
    """r(sigma_i, G) via cosine similarity (Eq. 13)."""
    denom = (np.linalg.norm(sigma_i) * np.linalg.norm(G)) + 1e-12
    return float(np.dot(sigma_i, G) / denom)


def relevance_emd(sigma_i: np.ndarray, G: np.ndarray, gamma: float = 1.0) -> float:
    """r(sigma_i, G) = exp(-gamma * EMD(sigma_i, G)) (Eq. 14).

    Uses the 1-D Wasserstein distance on the summary vectors as a lightweight
    stand-in for a full Earth Mover's Distance between distributions.
    """
    from scipy.stats import wasserstein_distance

    dist = wasserstein_distance(sigma_i, G)
    return float(np.exp(-gamma * dist))


def composite_weight(delta: int, lam: float, sigma_i: np.ndarray, G: np.ndarray, beta: float) -> float:
    """w_i = beta * s(Delta_i) + (1 - beta) * r(sigma_i, G) (Def. III.6, Eq. 15)."""
    s = staleness_weight_exponential(delta, lam)
    r = relevance_cosine(sigma_i, G)
    return beta * s + (1 - beta) * r
