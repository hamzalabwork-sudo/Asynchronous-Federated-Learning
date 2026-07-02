"""Stafford Environmental Sensor Telemetry (Sec. IV-B.1, Sec. IV-C).

Real source: https://www.kaggle.com/datasets/garystafford/environmental-sensor-data-132k
(three Raspberry-Pi sensor arrays, ~405K rows, 7 numeric channels: temperature,
humidity, CO, LPG, smoke, light, motion).

No network/Kaggle access is available in this environment, so we synthesize
three client populations with the same qualitative structure described in
the paper: three physical devices with distinct micro-climates (stable-cool,
stable-warm, highly variable) sharing one global "motion event" labeling
function, plus a per-device straggler multiplier (Device 2 = 6x delay,
matching Fig. 2's legend). Drop the real CSV at data/raw/stafford.csv with
columns [device, temp, humidity, co, lpg, smoke, light, motion] to use real
data instead -- see `load_stafford`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import ClientData, FederatedDataset, apply_scaler, fit_global_scaler, train_test_split_indices

DEVICE_PROFILES = [
    # name, delay, (temp_mu, temp_sd), (hum_mu, hum_sd), (co_mu,co_sd), (lpg_mu,lpg_sd), (smoke_mu,smoke_sd), (light_mu,light_sd)
    dict(name="device-0-stable-cool", delay=1,
         temp=(19.0, 1.2), hum=(45.0, 4.0), co=(0.0040, 0.0008), lpg=(0.0050, 0.0008), smoke=(0.0070, 0.0009), light=(0.30, 0.12)),
    dict(name="device-1-stable-warm", delay=2,
         temp=(26.0, 1.2), hum=(35.0, 4.0), co=(0.0050, 0.0008), lpg=(0.0060, 0.0008), smoke=(0.0080, 0.0009), light=(0.60, 0.12)),
    dict(name="device-2-highly-variable", delay=6,
         temp=(22.0, 4.5), hum=(50.0, 13.0), co=(0.0060, 0.0025), lpg=(0.0070, 0.0020), smoke=(0.0090, 0.0025), light=(0.50, 0.28)),
]

# Shared global labeling function (so there is a real cross-client pattern to learn).
# Scale/noise tuned so a converged logistic-regression model lands near the
# paper's reported ~0.86 pooled test accuracy on this task.
_TRUE_WEIGHTS = np.array([1.1, -0.7, 0.8, 0.6, 0.5, 1.4])
_LABEL_NOISE_SD = 1.0


def _synthesize_device_features(profile: dict, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    temp = rng.normal(*profile["temp"], n_samples)
    hum = rng.normal(*profile["hum"], n_samples)
    co = rng.normal(*profile["co"], n_samples)
    lpg = rng.normal(*profile["lpg"], n_samples)
    smoke = rng.normal(*profile["smoke"], n_samples)
    light = np.clip(rng.normal(*profile["light"], n_samples), 0, 1)
    return np.column_stack([temp, hum, co, lpg, smoke, light])


def load_stafford(
    n_samples_per_device: int = 4000,
    test_frac: float = 0.2,
    seed: int = 42,
    csv_path: str | Path = "data/raw/stafford.csv",
) -> FederatedDataset:
    csv_path = Path(csv_path)
    if csv_path.exists():
        return _load_from_csv(csv_path, test_frac, seed)

    rng = np.random.default_rng(seed)
    per_device_X = [_synthesize_device_features(p, n_samples_per_device, rng) for p in DEVICE_PROFILES]

    # Labels come from ONE global labeling function evaluated in a shared,
    # population-level standardized frame -- so heterogeneity across devices
    # shows up as different raw feature distributions (and thus different
    # label base rates / summary statistics) rather than as a different
    # decision boundary per device, which would make the task unlearnable by
    # a single global model.
    X_pool = np.concatenate(per_device_X)
    pool_mean, pool_std = X_pool.mean(axis=0), X_pool.std(axis=0) + 1e-8
    z_pool = (X_pool - pool_mean) / pool_std
    logit = z_pool @ _TRUE_WEIGHTS + rng.normal(0, _LABEL_NOISE_SD, len(z_pool))
    prob = 1 / (1 + np.exp(-logit))
    y_pool = (rng.uniform(size=len(z_pool)) < prob).astype(int)

    raw, offset = [], 0
    for X in per_device_X:
        y = y_pool[offset:offset + len(X)]
        offset += len(X)
        train_idx, test_idx = train_test_split_indices(len(X), test_frac, rng)
        raw.append((X, y, train_idx, test_idx))

    mean, std = fit_global_scaler([X[train_idx] for X, _, train_idx, _ in raw])
    clients = []
    for cid, (profile, (X, y, train_idx, test_idx)) in enumerate(zip(DEVICE_PROFILES, raw)):
        clients.append(ClientData(
            client_id=cid, name=profile["name"],
            X_train=apply_scaler(X[train_idx], mean, std), y_train=y[train_idx],
            X_test=apply_scaler(X[test_idx], mean, std), y_test=y[test_idx],
            delay=profile["delay"],
        ))
    return FederatedDataset(clients=clients, n_features=6, n_classes=2)


def _load_from_csv(csv_path: Path, test_frac: float, seed: int) -> FederatedDataset:
    import pandas as pd

    df = pd.read_csv(csv_path)
    feature_cols = ["temp", "humidity", "co", "lpg", "smoke", "light"]
    rng = np.random.default_rng(seed)
    raw = []
    for device, group in df.groupby("device"):
        X = group[feature_cols].to_numpy(dtype=float)
        y = group["motion"].to_numpy(dtype=int)
        train_idx, test_idx = train_test_split_indices(len(X), test_frac, rng)
        raw.append((str(device), X, y, train_idx, test_idx))

    mean, std = fit_global_scaler([X[train_idx] for _, X, _, train_idx, _ in raw])
    clients = []
    for cid, (device, X, y, train_idx, test_idx) in enumerate(raw):
        delay = DEVICE_PROFILES[cid % len(DEVICE_PROFILES)]["delay"]
        clients.append(ClientData(
            cid, device, apply_scaler(X[train_idx], mean, std), y[train_idx],
            apply_scaler(X[test_idx], mean, std), y[test_idx], delay=delay,
        ))
    return FederatedDataset(clients=clients, n_features=len(feature_cols), n_classes=2)
