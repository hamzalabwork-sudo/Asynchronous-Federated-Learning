"""Reproduces Sec. IV-D (HCRL dataset): Byzantine robustness under mixed attacks.

Generates:
  results/hcrl_accuracy_vs_attack.png  -- Fig. 3(a) analogue
  results/hcrl_convergence_30pct.png   -- Fig. 3(b) analogue
  results/hcrl_detection_rate.png      -- Fig. 3(c) analogue
  results/hcrl_table.csv               -- Table III HCRL columns
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import numpy as np
import matplotlib.pyplot as plt

from experiments.plotting import apply_style, method_color
from sdafl.attacks import ATTACK_TYPES
from sdafl.datasets.hcrl import load_hcrl
from sdafl.simulation import run_sync_rounds

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
BYZANTINE_FRACTIONS = [0.10, 0.20, 0.30]
METHODS = ["FedAsync", "Krum", "Trimmed Mean", "SDA-FL"]
METHOD_KEY = {"FedAsync": "fedasync", "Krum": "krum", "Trimmed Mean": "trimmed_mean", "SDA-FL": "sdafl"}


def pick_byzantine(n_clients: int, frac: float, seed: int) -> tuple[set[int], dict[int, str]]:
    rng = np.random.default_rng(seed)
    n_byz = max(1, int(round(frac * n_clients))) if frac > 0 else 0
    ids = set(rng.choice(n_clients, size=n_byz, replace=False).tolist()) if n_byz else set()
    assignment = {cid: ATTACK_TYPES[i % len(ATTACK_TYPES)] for i, cid in enumerate(sorted(ids))}
    return ids, assignment


def main(rounds: int = 60, seed: int = 7) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    apply_style()
    dataset = load_hcrl(seed=seed)
    n_clients = len(dataset.clients)

    acc_by_method_frac: dict[str, list[float]] = {m: [] for m in METHODS}
    det_rate_by_frac: list[float] = []
    conv30_curves: dict[str, list[float]] = {}

    for frac in BYZANTINE_FRACTIONS:
        byz_ids, attack_map = pick_byzantine(n_clients, frac, seed)
        for method in METHODS:
            result = run_sync_rounds(
                dataset, METHOD_KEY[method], byzantine_ids=byz_ids, attack_assignment=attack_map,
                rounds=rounds, seed=seed,
            )
            acc_by_method_frac[method].append(result.accuracy_curve[-1])
            if method == "SDA-FL" and frac == 0.30:
                det_rate_by_frac.append(result.detection_rate)
            if frac == 0.30:
                conv30_curves[method] = result.accuracy_curve
            print(f"{method:14s} byz={frac:.0%}  final_acc={result.accuracy_curve[-1]:.4f}"
                  + (f"  det_rate={result.detection_rate:.3f}" if method == 'SDA-FL' else ""))

    # --- Fig. 3(a): accuracy vs. Byzantine fraction ------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for method in METHODS:
        ax.plot([f * 100 for f in BYZANTINE_FRACTIONS], acc_by_method_frac[method],
                marker="o", label=method, color=method_color(method))
    ax.set_xlabel("Byzantine Fraction (%)")
    ax.set_ylabel("Final Test Accuracy")
    ax.set_title("HCRL: Accuracy vs. Attack Fraction")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "hcrl_accuracy_vs_attack.png", dpi=150)
    plt.close(fig)

    # --- Fig. 3(b): convergence at 30% Byzantine ---------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for method, curve in conv30_curves.items():
        ax.plot(range(1, rounds + 1), curve, label=method, color=method_color(method))
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("HCRL: Convergence Under 30% Byzantine Attack")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "hcrl_convergence_30pct.png", dpi=150)
    plt.close(fig)

    # --- Fig. 3(c): SDA-FL detection rate ------------------------------------------------
    det_rates = []
    for frac in BYZANTINE_FRACTIONS:
        byz_ids, attack_map = pick_byzantine(n_clients, frac, seed)
        result = run_sync_rounds(dataset, "sdafl", byzantine_ids=byz_ids, attack_assignment=attack_map,
                                  rounds=rounds, seed=seed)
        det_rates.append(result.detection_rate * 100)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar([f"{int(f*100)}%" for f in BYZANTINE_FRACTIONS], det_rates, color=method_color("SDA-FL"))
    ax.set_xlabel("Byzantine Fraction")
    ax.set_ylabel("Detection Rate (%)")
    ax.set_title("SDA-FL: Byzantine Detection Rate")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "hcrl_detection_rate.png", dpi=150)
    plt.close(fig)

    # --- Table III (HCRL columns) --------------------------------------------------------
    with open(RESULTS_DIR / "hcrl_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method"] + [f"HCRL {int(f*100)}%" for f in BYZANTINE_FRACTIONS] + ["Det. Rate @30%"])
        for method in METHODS:
            row = [method] + [f"{a:.4f}" for a in acc_by_method_frac[method]]
            row.append(f"{det_rates[-1]:.1f}%" if method == "SDA-FL" else "N/A")
            writer.writerow(row)

    print(f"\nSaved plots and table to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
