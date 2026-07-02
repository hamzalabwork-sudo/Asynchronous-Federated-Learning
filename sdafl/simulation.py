"""Simulation engines tying together clients, server and baselines.

Two execution modes are provided, matching how each experiment is framed in
the paper:

* ``run_stafford_async`` -- a genuine event-driven asynchronous simulation
  with per-device straggler multipliers (Sec. IV-C / Fig. 2). FedAvg is
  simulated as truly synchronous: it only produces a new global model once
  every ``max(delay)`` rounds (it must wait for the straggler), so its
  accuracy curve is flat between synchronization points. FedAsync and
  SDA-FL aggregate every round from whichever clients' local jobs complete.

* ``run_sync_rounds`` -- a synchronous-round simulation (no stragglers) used
  for the HCRL Byzantine-robustness experiment and the Mental-Health
  ablation, where every client participates every round and methods differ
  only in how they aggregate / filter.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .baselines import fedavg_aggregate, fedasync_update, krum_select, trimmed_mean
from .client import Client
from .datasets.base import FederatedDataset
from .model import SoftmaxClassifier
from .server import SDAFLServer
from .weighting import relevance_cosine


def _init_model(n_features: int, n_classes: int, seed: int = 0) -> np.ndarray:
    return SoftmaxClassifier(n_features, n_classes, seed=seed).clone_params()


def _eval(params: np.ndarray, n_features: int, n_classes: int, X: np.ndarray, y: np.ndarray) -> float:
    model = SoftmaxClassifier(n_features, n_classes)
    model.set_params(params)
    return model.accuracy(X, y)


def convergence_round(acc_curve: list[float], tolerance: float = 0.99, window: int = 3) -> int:
    """First round index (1-based) at which the smoothed curve reaches `tolerance` * final value."""
    arr = np.array(acc_curve, dtype=float)
    if len(arr) == 0:
        return -1
    smoothed = np.convolve(arr, np.ones(window) / window, mode="valid")
    target = tolerance * smoothed[-1]
    hits = np.where(smoothed >= target)[0]
    return int(hits[0] + window) if len(hits) else len(arr)


def make_clients_from_dataset(dataset: FederatedDataset, seed: int = 0) -> list[Client]:
    clients = []
    for cd in dataset.clients:
        clients.append(Client(
            client_id=cd.client_id, X=cd.X_train, y=cd.y_train,
            n_classes=dataset.n_classes, delay=cd.delay,
            rng=np.random.default_rng(seed + cd.client_id),
        ))
    return clients


# ---------------------------------------------------------------------------------------
# Stafford: asynchronous staleness/heterogeneity simulation (Fig. 2, Table III)
# ---------------------------------------------------------------------------------------

@dataclass
class AsyncRunResult:
    accuracy_curve: list[float]
    relevance_curves: dict[int, list[float]] = field(default_factory=dict)


def run_stafford_async(
    dataset: FederatedDataset,
    method: str,  # "fedavg" | "fedasync" | "sdafl"
    rounds: int = 100,
    local_epochs: int = 1,
    lr: float = 0.05,
    beta: float = 0.6,
    lam: float = 0.3,
    fedasync_alpha: float = 0.5,
    seed: int = 0,
) -> AsyncRunResult:
    clients = make_clients_from_dataset(dataset, seed=seed)
    n_features, n_classes = dataset.n_features, dataset.n_classes
    X_test, y_test = dataset.global_test_set()

    global_params = _init_model(n_features, n_classes, seed=seed)
    max_delay = max(c.delay for c in clients)

    t_i = {c.client_id: 0 for c in clients}
    next_ready = {c.client_id: c.delay for c in clients}
    last_summary = {c.client_id: c.compute_summary() for c in clients}
    global_summary = np.mean(list(last_summary.values()), axis=0)
    last_relevance = {c.client_id: relevance_cosine(last_summary[c.client_id], global_summary) for c in clients}

    result = AsyncRunResult(accuracy_curve=[], relevance_curves={c.client_id: [] for c in clients})

    for tau in range(1, rounds + 1):
        if method == "fedavg":
            if tau % max_delay == 0:
                updates, counts = [], []
                for c in clients:
                    u = c.local_train(global_params, n_features, epochs=local_epochs, lr=lr)
                    updates.append(u)
                    counts.append(c.n_samples)
                    t_i[c.client_id] = tau
                global_params = fedavg_aggregate(global_params, updates, counts)
        else:
            arriving = [c for c in clients if next_ready[c.client_id] == tau]
            for c in arriving:
                last_summary[c.client_id] = c.compute_summary()
            # G^(t): plain mean over the latest known summary per client (Eq. 17),
            # NOT an arrival-frequency-weighted EMA -- otherwise a fast client that
            # arrives every round would silently dominate the "honest majority"
            # reference and the relevance metric would just measure recency.
            global_summary = np.mean(list(last_summary.values()), axis=0)

            if method == "fedasync":
                order = sorted(arriving, key=lambda c: c.client_id)
                for c in order:
                    delta = tau - t_i[c.client_id]
                    u = c.local_train(global_params, n_features, epochs=local_epochs, lr=lr)
                    global_params = fedasync_update(global_params, u, delta, alpha=fedasync_alpha)
                    t_i[c.client_id] = tau
                    next_ready[c.client_id] = tau + c.delay
            elif method == "sdafl":
                updates, weights = [], []
                for c in arriving:
                    delta = tau - t_i[c.client_id]
                    u = c.local_train(global_params, n_features, epochs=local_epochs, lr=lr)
                    r = relevance_cosine(last_summary[c.client_id], global_summary)
                    last_relevance[c.client_id] = r
                    s = np.exp(-lam * delta)
                    w = beta * s + (1 - beta) * r
                    updates.append(u)
                    weights.append(w)
                    t_i[c.client_id] = tau
                    next_ready[c.client_id] = tau + c.delay
                if updates:
                    total_w = sum(weights)
                    d = sum(w * (u - global_params) for u, w in zip(updates, weights)) / total_w
                    global_params = global_params + d
            else:
                raise ValueError(method)

        acc = _eval(global_params, n_features, n_classes, X_test, y_test)
        result.accuracy_curve.append(acc)
        for c in clients:
            result.relevance_curves[c.client_id].append(last_relevance.get(c.client_id, np.nan))

    return result


# ---------------------------------------------------------------------------------------
# Generic synchronous-round simulation (HCRL Byzantine robustness, MH ablation)
# ---------------------------------------------------------------------------------------

@dataclass
class SyncRunResult:
    accuracy_curve: list[float]
    detection_rate: float = 0.0


def run_sync_rounds(
    dataset: FederatedDataset,
    method: str,  # "fedavg" | "fedasync" | "krum" | "trimmed_mean" | "sdafl"
    byzantine_ids: set[int] | None = None,
    attack_assignment: dict[int, str] | None = None,
    rounds: int = 60,
    local_epochs: int = 1,
    lr: float = 0.05,
    beta: float = 0.6,
    lam: float = 0.3,
    theta: int = 8,
    t_ban: int = 8,
    trim_fraction: float = 0.2,
    seed: int = 0,
) -> SyncRunResult:
    byzantine_ids = byzantine_ids or set()
    attack_assignment = attack_assignment or {}
    clients = make_clients_from_dataset(dataset, seed=seed)
    for c in clients:
        if c.client_id in byzantine_ids:
            c.is_byzantine = True
            c.attack_type = attack_assignment.get(c.client_id, "label_flip")

    n_features, n_classes = dataset.n_features, dataset.n_classes
    X_test, y_test = dataset.global_test_set()
    global_params = _init_model(n_features, n_classes, seed=seed)

    server = SDAFLServer(
        n_clients=len(clients), beta=beta, lam=lam, theta=theta, t_ban=t_ban, seed=seed,
    ) if method == "sdafl" else None
    byz_frac = len(byzantine_ids) / max(len(clients), 1)

    detections, total_byz_rounds = 0, 0
    acc_curve = []

    for tau in range(1, rounds + 1):
        if method in ("fedavg", "fedasync"):
            updates, counts = [], []
            for c in clients:
                updates.append(c.local_train(global_params, n_features, epochs=local_epochs, lr=lr))
                counts.append(c.n_samples)
            if method == "fedavg":
                global_params = fedavg_aggregate(global_params, updates, counts)
            else:
                # With no stragglers in this synchronous setting, every update has
                # Delta=0, so FedAsync's staleness weight s(0)=1 for everyone and
                # Eq. 5 degenerates to an equally-weighted average -- consistent
                # with Table VI: FedAsync has no Byzantine defense, so it should
                # degrade in proportion to the corrupted fraction, not by
                # whatever order clients happen to be processed in.
                global_params = fedavg_aggregate(global_params, updates, [1] * len(updates))

        elif method == "krum":
            updates = [c.local_train(global_params, n_features, epochs=local_epochs, lr=lr) for c in clients]
            n_byz_assumed = max(1, int(round(byz_frac * len(clients))))
            global_params = krum_select(updates, n_byz_assumed)

        elif method == "trimmed_mean":
            updates = [c.local_train(global_params, n_features, epochs=local_epochs, lr=lr) for c in clients]
            global_params = trimmed_mean(updates, trim_fraction=trim_fraction)

        elif method == "sdafl":
            summaries = {c.client_id: c.compute_summary() for c in clients}
            admitted, filtered = server.phase1_filter(summaries, tau, expected_byzantine_frac=max(byz_frac, 1e-3))

            if byzantine_ids:
                total_byz_rounds += len(byzantine_ids)
                detections += len(set(filtered) & byzantine_ids)

            updates, deltas_map, sums_map = {}, {}, {}
            for c in clients:
                if c.client_id not in admitted:
                    continue
                updates[c.client_id] = c.local_train(global_params, n_features, epochs=local_epochs, lr=lr)
                deltas_map[c.client_id] = 0
                sums_map[c.client_id] = summaries[c.client_id]
            global_params = server.phase2_aggregate(global_params, updates, deltas_map, sums_map)
        else:
            raise ValueError(method)

        acc_curve.append(_eval(global_params, n_features, n_classes, X_test, y_test))

    det_rate = detections / total_byz_rounds if total_byz_rounds else 0.0
    return SyncRunResult(accuracy_curve=acc_curve, detection_rate=det_rate)
