"""
Task 4 hyperparameter sweeps for Adam.

Drop this file in the repo root next to main.py and run:

    python run_sweeps.py --epochs 20                # all four sweeps
    python run_sweeps.py --epochs 20 --only beta1   # just one sweep
    python run_sweeps.py --epochs 2 --dry-run       # print the commands, run nothing

Each configuration runs the normal pipeline for Adam only, then copies
results/optimizer_comparison.csv to results/sweep_<label>.csv so runs never
overwrite each other. Per-run logs already land in logs/<run_id>.csv.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SUMMARY = RESULTS / "optimizer_comparison.csv"

SWEEPS = {
    "lr": [(f"lr_{v}", ["--lr", v]) for v in ("0.0001", "0.001", "0.01")],
    "beta1": [(f"beta1_{v}", ["--opt-param", f"Adam.beta1={v}"]) for v in ("0.5", "0.9", "0.99")],
    "beta2": [(f"beta2_{v}", ["--opt-param", f"Adam.beta2={v}"]) for v in ("0.9", "0.999", "0.9999")],
    "eps": [(f"eps_{v}", ["--opt-param", f"Adam.eps={v}"]) for v in ("1e-8", "1e-6", "1e-4")],
}


def build_experiments(only: str | None):
    groups = [only] if only else list(SWEEPS)
    out = []
    for group in groups:
        if group not in SWEEPS:
            raise SystemExit(f"Unknown sweep '{group}'. Choose from: {', '.join(SWEEPS)}")
        out.extend(SWEEPS[group])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Adam hyperparameter sweeps.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--only", default=None, help="lr | beta1 | beta2 | eps")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    experiments = build_experiments(args.only)
    RESULTS.mkdir(parents=True, exist_ok=True)

    for label, extra in experiments:
        cmd = [
            sys.executable, "main.py",
            "--optimizers", "Adam",
            "--epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            *extra,
        ]
        print("\n" + "=" * 70)
        print(f"[{label}]  {' '.join(cmd)}")
        print("=" * 70, flush=True)

        if args.dry_run:
            continue

        completed = subprocess.run(cmd, cwd=ROOT)
        if completed.returncode != 0:
            print(f"[{label}] FAILED with exit code {completed.returncode}", file=sys.stderr)
            return completed.returncode

        if not SUMMARY.exists():
            print(f"[{label}] missing {SUMMARY}", file=sys.stderr)
            return 1
        target = RESULTS / f"sweep_{label}.csv"
        shutil.copyfile(SUMMARY, target)
        print(f"[{label}] saved -> {target}")

    print("\nAll sweeps finished. CSVs are in results/ (sweep_*.csv).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
