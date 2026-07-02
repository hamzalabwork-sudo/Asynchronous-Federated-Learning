"""Phase-1 summary generation protocol pi_gen (Sec. III-E).

We implement the Statistical Moment Summary variant: sigma_i = {mu_i, sigma_i^2, h_i}
i.e. per-feature mean, per-feature variance and the normalized class histogram.
This is the cheapest of the three variants described in the paper and is the
one whose byte footprint (~68 bytes for the Mental-Health dataset in the
paper) is reported in Fig. 4(c).
"""
from __future__ import annotations

import numpy as np


def generate_summary(X: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """pi_gen(D_i) -> sigma_i, Statistical Moment Summary variant (Sec. III-E)."""
    mu = X.mean(axis=0)
    var = X.var(axis=0)
    hist = np.bincount(y, minlength=n_classes).astype(float)
    hist = hist / max(hist.sum(), 1.0)
    return np.concatenate([mu, var, hist])


def summary_bytes(summary_dim: int, dtype_bytes: int = 4) -> int:
    """Communication efficiency check: |sigma_i| <= eps * |w| (Sec. III-E)."""
    return summary_dim * dtype_bytes


def update_global_distribution(history: list[np.ndarray], ema_alpha: float | None = None) -> np.ndarray:
    """G^(t): global summary distribution from trusted history (Eq. 17), optionally EMA-smoothed."""
    if not history:
        raise ValueError("history must contain at least one trusted summary")
    if ema_alpha is None:
        return np.mean(history, axis=0)
    g = history[0].copy()
    for sigma in history[1:]:
        g = ema_alpha * g + (1 - ema_alpha) * sigma
    return g
