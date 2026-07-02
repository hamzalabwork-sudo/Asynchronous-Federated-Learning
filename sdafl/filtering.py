"""Phase-1 Byzantine filtering protocol pi_filter (Sec. III-F), Eq. 8-9.

Implemented with scikit-learn's IsolationForest, exactly as described in
Sec. IV-A (150 trees, adaptive contamination nu >= B/N per Theorem III.8).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


def isolation_forest_filter(
    summaries: np.ndarray,
    contamination: float,
    n_estimators: int = 150,
    seed: int = 0,
) -> np.ndarray:
    """pi_filter(S^(t), G^(t-1)) -> F^(t): boolean mask, True = flagged as Byzantine.

    `contamination` should be set to nu >= B/N (Theorem III.8) with a small
    floor/ceiling to keep IsolationForest numerically well-behaved.
    """
    n = summaries.shape[0]
    contamination = float(np.clip(contamination, 1.0 / n, 0.5))
    if n < 3:
        return np.zeros(n, dtype=bool)
    forest = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed,
    )
    labels = forest.fit_predict(summaries)  # -1 = anomaly (Byzantine), 1 = inlier
    return labels == -1
