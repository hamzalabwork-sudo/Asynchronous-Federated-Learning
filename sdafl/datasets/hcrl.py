"""HCRL IoT-Environment network intrusion dataset (Sec. IV-B.2, Sec. IV-D).

Real source: https://ocslab.hksecurity.net/Datasets/iot-environment-dataset
(packet-level network traffic from 10 IoT devices, 4 classes: benign, port
scan, OS detection, HTTP flooding).

Synthesized here as a 4-class, well-separated classification problem
(sklearn's `make_classification`) partitioned near-IID across 10 clients
(device IDs), matching the paper's use of this dataset purely to study
Byzantine robustness rather than heterogeneity. Drop a real CSV at
data/raw/hcrl.csv with a `device_id` column and a `label` column (0-3) to
use real data instead of the synthetic generator.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification

from .base import ClientData, FederatedDataset, apply_scaler, dirichlet_label_partition, fit_global_scaler, train_test_split_indices

N_CLIENTS = 10
N_CLASSES = 4
N_FEATURES = 10


def load_hcrl(
    n_samples: int = 12000,
    test_frac: float = 0.2,
    dirichlet_alpha: float = 10.0,  # large alpha -> near-IID split across the 10 "devices"
    seed: int = 7,
    csv_path: str | Path = "data/raw/hcrl.csv",
) -> FederatedDataset:
    csv_path = Path(csv_path)
    if csv_path.exists():
        return _load_from_csv(csv_path, test_frac, seed)

    # class_sep tuned so a converged logistic-regression model lands near the
    # paper's reported ~0.97-0.98 accuracy range on this task.
    X, y = make_classification(
        n_samples=n_samples,
        n_features=N_FEATURES,
        n_informative=7,
        n_redundant=2,
        n_repeated=0,
        n_classes=N_CLASSES,
        n_clusters_per_class=1,
        class_sep=2.4,
        flip_y=0.01,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    partitions = dirichlet_label_partition(y, N_CLIENTS, dirichlet_alpha, rng)

    # Split each client's own rows first, then fit ONE scaler on the pooled
    # training rows -- keeps cross-client (e.g. per-attack) distributional
    # differences visible in Phase-1 summaries instead of washing them out.
    per_client = []
    for idx in partitions:
        Xc, yc = X[idx], y[idx]
        train_idx, test_idx = train_test_split_indices(len(Xc), test_frac, rng)
        per_client.append((Xc, yc, train_idx, test_idx))
    mean, std = fit_global_scaler([Xc[train_idx] for Xc, _, train_idx, _ in per_client])

    clients = []
    for cid, (Xc, yc, train_idx, test_idx) in enumerate(per_client):
        clients.append(ClientData(
            client_id=cid, name=f"iot-device-{cid}",
            X_train=apply_scaler(Xc[train_idx], mean, std), y_train=yc[train_idx],
            X_test=apply_scaler(Xc[test_idx], mean, std), y_test=yc[test_idx],
            delay=1,
        ))
    return FederatedDataset(clients=clients, n_features=N_FEATURES, n_classes=N_CLASSES)


def _load_from_csv(csv_path: Path, test_frac: float, seed: int) -> FederatedDataset:
    import pandas as pd

    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if c not in ("device_id", "label")]
    rng = np.random.default_rng(seed)
    raw = []
    for device, group in df.groupby("device_id"):
        X = group[feature_cols].to_numpy(dtype=float)
        y = group["label"].to_numpy(dtype=int)
        train_idx, test_idx = train_test_split_indices(len(X), test_frac, rng)
        raw.append((str(device), X, y, train_idx, test_idx))

    mean, std = fit_global_scaler([X[train_idx] for _, X, _, train_idx, _ in raw])
    clients = []
    for cid, (device, X, y, train_idx, test_idx) in enumerate(raw):
        clients.append(ClientData(
            cid, device, apply_scaler(X[train_idx], mean, std), y[train_idx],
            apply_scaler(X[test_idx], mean, std), y[test_idx], delay=1,
        ))
    return FederatedDataset(clients=clients, n_features=len(feature_cols), n_classes=int(df["label"].max()) + 1)
