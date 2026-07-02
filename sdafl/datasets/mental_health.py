"""IoT-Based Environmental / Mental-Health dataset (Sec. IV-B.3, Sec. IV-E).

Real source: https://www.kaggle.com/datasets/ziya07/iot-based-environmental-dataset
(environmental readings + mental-health indicators from campus locations, 3
classes, 11 features).

Synthesized here as a 3-class classification problem partitioned across 5
"campus locations" with a mild Dirichlet label skew, matching the paper's
use of this dataset for hyperparameter ablation (beta, lambda) rather than
staleness or Byzantine robustness. Drop a real CSV at
data/raw/mental_health.csv with a `location_id` column and a `label` column
(0-2) to use real data instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification

from .base import ClientData, FederatedDataset, apply_scaler, dirichlet_label_partition, fit_global_scaler, train_test_split_indices

N_CLIENTS = 5
N_CLASSES = 3
N_FEATURES = 11
SAMPLES_PER_CLIENT = 600  # matches "600 samples per client" (Sec. IV-E)


def load_mental_health(
    samples_per_client: int = SAMPLES_PER_CLIENT,
    test_frac: float = 0.2,
    dirichlet_alpha: float = 3.0,
    seed: int = 123,
    csv_path: str | Path = "data/raw/mental_health.csv",
) -> FederatedDataset:
    csv_path = Path(csv_path)
    if csv_path.exists():
        return _load_from_csv(csv_path, test_frac, seed)

    n_samples = samples_per_client * N_CLIENTS
    # class_sep tuned so a converged logistic-regression model lands near the
    # paper's reported ~0.89 accuracy on this task.
    X, y = make_classification(
        n_samples=n_samples,
        n_features=N_FEATURES,
        n_informative=6,
        n_redundant=3,
        n_repeated=0,
        n_classes=N_CLASSES,
        n_clusters_per_class=1,
        class_sep=1.4,
        flip_y=0.03,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    partitions = dirichlet_label_partition(y, N_CLIENTS, dirichlet_alpha, rng)

    per_client = []
    for idx in partitions:
        Xc, yc = X[idx], y[idx]
        train_idx, test_idx = train_test_split_indices(len(Xc), test_frac, rng)
        per_client.append((Xc, yc, train_idx, test_idx))
    mean, std = fit_global_scaler([Xc[train_idx] for Xc, _, train_idx, _ in per_client])

    clients = []
    for cid, (Xc, yc, train_idx, test_idx) in enumerate(per_client):
        clients.append(ClientData(
            client_id=cid, name=f"location-{cid}",
            X_train=apply_scaler(Xc[train_idx], mean, std), y_train=yc[train_idx],
            X_test=apply_scaler(Xc[test_idx], mean, std), y_test=yc[test_idx],
            delay=1,
        ))
    return FederatedDataset(clients=clients, n_features=N_FEATURES, n_classes=N_CLASSES)


def _load_from_csv(csv_path: Path, test_frac: float, seed: int) -> FederatedDataset:
    import pandas as pd

    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ("location_id", "label")]
    rng = np.random.default_rng(seed)
    raw = []
    for loc, group in df.groupby("location_id"):
        X = group[feature_cols].to_numpy(dtype=float)
        y = group["label"].to_numpy(dtype=int)
        train_idx, test_idx = train_test_split_indices(len(X), test_frac, rng)
        raw.append((str(loc), X, y, train_idx, test_idx))

    mean, std = fit_global_scaler([X[train_idx] for _, X, _, train_idx, _ in raw])
    clients = []
    for cid, (loc, X, y, train_idx, test_idx) in enumerate(raw):
        clients.append(ClientData(
            cid, loc, apply_scaler(X[train_idx], mean, std), y[train_idx],
            apply_scaler(X[test_idx], mean, std), y[test_idx], delay=1,
        ))
    return FederatedDataset(clients=clients, n_features=len(feature_cols), n_classes=int(df["label"].max()) + 1)
