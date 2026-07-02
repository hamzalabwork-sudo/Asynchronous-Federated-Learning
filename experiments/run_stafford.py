"""Reproduces Sec. IV-C (Stafford dataset): staleness/heterogeneity handling.

Generates:
  results/stafford_convergence.png   -- Fig. 2(a) analogue
  results/stafford_relevance.png     -- Fig. 2(b) analogue
  results/stafford_table.csv         -- Table III Stafford columns
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import matplotlib.pyplot as plt

from experiments.plotting import DEVICE_COLOR, apply_style, method_color
from sdafl.datasets.stafford import load_stafford
from sdafl.simulation import convergence_round, run_stafford_async

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main(rounds: int = 100, seed: int = 0) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    apply_style()
    dataset = load_stafford(seed=seed)

    runs = {
        "FedAvg": run_stafford_async(dataset, "fedavg", rounds=rounds, seed=seed),
        "FedAsync": run_stafford_async(dataset, "fedasync", rounds=rounds, seed=seed),
        "SDA-FL": run_stafford_async(dataset, "sdafl", rounds=rounds, beta=0.6, lam=0.3, seed=seed),
        "SDA-FL (beta=1)": run_stafford_async(dataset, "sdafl", rounds=rounds, beta=1.0, lam=0.3, seed=seed),
    }

    # --- Fig. 2(a): convergence curves ------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, run in runs.items():
        ax.plot(range(1, rounds + 1), run.accuracy_curve, label=name, color=method_color(name),
                linestyle="--" if name == "FedAvg" else "-")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Stafford (Non-IID): Convergence")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stafford_convergence.png", dpi=150)
    plt.close(fig)

    # --- Fig. 2(b): per-device relevance scores (SDA-FL default run) -----------------
    sdafl_run = runs["SDA-FL"]
    device_names = {c.client_id: c.name for c in dataset.clients}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (cid, curve) in enumerate(sdafl_run.relevance_curves.items()):
        ax.plot(range(1, rounds + 1), curve, label=device_names[cid], color=DEVICE_COLOR[i % len(DEVICE_COLOR)])
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Relevance Score r(sigma_i, G)")
    ax.set_title("Stafford: Per-Device Relevance Scores")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "stafford_relevance.png", dpi=150)
    plt.close(fig)

    # --- Table III (Stafford columns) --------------------------------------------------
    rows = []
    for name, run in runs.items():
        final_acc = run.accuracy_curve[-1]
        peak_acc = max(run.accuracy_curve)
        conv = convergence_round(run.accuracy_curve)
        rows.append([name, f"{final_acc:.4f}", f"{peak_acc:.4f}", conv])
        print(f"{name:22s} final={final_acc:.4f}  peak={peak_acc:.4f}  conv_round={conv}")

    with open(RESULTS_DIR / "stafford_table.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Final Accuracy", "Peak Accuracy", "Convergence Round"])
        writer.writerows(rows)

    print(f"\nSaved plots and table to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
