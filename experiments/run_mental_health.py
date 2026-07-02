"""Reproduces Sec. IV-E (Mental Health dataset): hyperparameter ablation + communication cost.

Generates:
  results/mh_beta_sweep.png     -- Fig. 4(a) analogue
  results/mh_lambda_sweep.png   -- Fig. 4(b) analogue
  results/mh_communication.png  -- Fig. 4(c) analogue
  results/mh_table.csv          -- Table IV
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import numpy as np
import matplotlib.pyplot as plt

from experiments.plotting import CATEGORICAL, apply_style
from sdafl.datasets.mental_health import load_mental_health
from sdafl.simulation import run_sync_rounds

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

BETAS = [0.0, 0.25, 0.5, 0.75, 1.0]
LAMBDAS = [0.1, 0.3, 0.5, 0.7, 1.0]
DEFAULT_BETA, DEFAULT_LAMBDA = 0.6, 0.3

# Communication-cost reconstruction of Theorem III.10 / Fig. 4(c), using the
# paper's own reported constants (68-byte summary, 2 MB model, M=10 clients)
# rather than our smaller synthetic model, so this panel reproduces the
# paper's reported 20.0 MB -> 14.1 MB figure directly.
COMM_M_CLIENTS = 10
COMM_SUMMARY_BYTES = 68
COMM_MODEL_BYTES = 2_000_000
FILTERED_FRACTIONS = [0.0, 0.10, 0.20, 0.30]


def sweep(dataset, param_name: str, values: list[float], rounds: int) -> list[list[float]]:
    curves = []
    for v in values:
        kwargs = {"beta": DEFAULT_BETA, "lam": DEFAULT_LAMBDA}
        kwargs[param_name] = v
        result = run_sync_rounds(dataset, "sdafl", rounds=rounds, seed=123, **kwargs)
        curves.append(result.accuracy_curve)
    return curves


def main(rounds: int = 60) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    apply_style()
    dataset = load_mental_health(seed=123)

    beta_curves = sweep(dataset, "beta", BETAS, rounds)
    lambda_curves = sweep(dataset, "lam", LAMBDAS, rounds)

    blue_ramp = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#0d366b"]

    # --- Fig. 4(a): beta sweep -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for beta, curve, color in zip(BETAS, beta_curves, blue_ramp):
        ax.plot(range(1, rounds + 1), curve, label=f"beta={beta}", color=color)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Mental Health: beta Sweep (lambda=0.3 fixed)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mh_beta_sweep.png", dpi=150)
    plt.close(fig)

    # --- Fig. 4(b): lambda sweep ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for lam, curve, color in zip(LAMBDAS, lambda_curves, blue_ramp):
        ax.plot(range(1, rounds + 1), curve, label=f"lambda={lam}", color=color)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Mental Health: lambda Sweep (beta=0.6 fixed)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mh_lambda_sweep.png", dpi=150)
    plt.close(fig)

    # --- Fig. 4(c): communication cost (Theorem III.10) -----------------------------------
    fedasync_mb = [COMM_M_CLIENTS * COMM_MODEL_BYTES / 1e6] * len(FILTERED_FRACTIONS)
    sdafl_mb = [
        (COMM_M_CLIENTS * COMM_SUMMARY_BYTES + COMM_M_CLIENTS * (1 - f) * COMM_MODEL_BYTES) / 1e6
        for f in FILTERED_FRACTIONS
    ]
    x = np.arange(len(FILTERED_FRACTIONS))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(x - width / 2, fedasync_mb, width, label="FedAsync", color=CATEGORICAL["violet"])
    ax.bar(x + width / 2, sdafl_mb, width, label="SDA-FL", color=CATEGORICAL["blue"])
    ax.set_xticks(x, [f"{int(f*100)}%" for f in FILTERED_FRACTIONS])
    ax.set_xlabel("Filtered Client Fraction")
    ax.set_ylabel("Upload Cost per Round (MB)")
    ax.set_title("Communication Cost Analysis (Theorem III.10)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "mh_communication.png", dpi=150)
    plt.close(fig)

    # --- Table IV --------------------------------------------------------------------------
    beta_finals = [c[-1] for c in beta_curves]
    lambda_finals = [c[-1] for c in lambda_curves]
    with open(RESULTS_DIR / "mh_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["beta"] + [str(b) for b in BETAS] + ["Delta Range"])
        writer.writerow(["beta sweep"] + [f"{a:.4f}" for a in beta_finals] + [f"{max(beta_finals)-min(beta_finals):.4f}"])
        writer.writerow(["lambda"] + [str(lam) for lam in LAMBDAS] + ["Delta Range"])
        writer.writerow(["lambda sweep"] + [f"{a:.4f}" for a in lambda_finals] + [f"{max(lambda_finals)-min(lambda_finals):.4f}"])

    print("beta sweep final accuracies:", [f"{a:.4f}" for a in beta_finals],
          "range=", f"{max(beta_finals)-min(beta_finals):.4f}")
    print("lambda sweep final accuracies:", [f"{a:.4f}" for a in lambda_finals],
          "range=", f"{max(lambda_finals)-min(lambda_finals):.4f}")
    print("communication (MB/round) FedAsync:", fedasync_mb)
    print("communication (MB/round) SDA-FL:  ", sdafl_mb)
    print(f"\nSaved plots and table to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
