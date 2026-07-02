"""Runs all three SDA-FL experiments end-to-end."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments import run_hcrl, run_mental_health, run_stafford


def main() -> None:
    print("=" * 70, "\nStafford: heterogeneity & staleness\n", "=" * 70, sep="")
    run_stafford.main()
    print("\n" + "=" * 70, "\nHCRL: Byzantine robustness\n", "=" * 70, sep="")
    run_hcrl.main()
    print("\n" + "=" * 70, "\nMental Health: ablation + communication cost\n", "=" * 70, sep="")
    run_mental_health.main()


if __name__ == "__main__":
    main()
