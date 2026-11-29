"""
Task 4 analysis: turns results/sweep_*.csv into report-ready figures and tables.

Drop in the repo root and run from there:

    python analyse_sweeps.py

Writes:
    results/analysis/val_vs_<sweep>.png     one figure per hyperparameter
    results/analysis/summary.md             one markdown table for the report
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "analysis"

SWEEP_ORDER = ["lr", "beta1", "beta2", "eps"]
SWEEP_LABEL = {
    "lr": "Learning rate",
    "beta1": "beta1 (first moment decay)",
    "beta2": "beta2 (second moment decay)",
    "eps": "epsilon",
}
PATTERN = re.compile(r"^sweep_(lr|beta1|beta2|eps)_(.+)\.csv$")


def load_sweeps() -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {k: [] for k in SWEEP_ORDER}
    for path in sorted(RESULTS.glob("sweep_*.csv")):
        match = PATTERN.match(path.name)
        if not match:
            continue
        sweep, raw_value = match.group(1), match.group(2)
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            print(f"  skip empty {path.name}")
            continue
        row = dict(rows[0])
        row["_value"] = float(raw_value)
        row["_file"] = path.name
        groups[sweep].append(row)
    for sweep in groups:
        groups[sweep].sort(key=lambda r: r["_value"])
    return groups


def _f(row: dict, key: str) -> float:
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def plot_sweep(sweep: str, rows: list[dict]) -> Path:
    labels = [f"{r['_value']:g}" for r in rows]
    val_acc = [_f(r, "final_val_acc") * 100 for r in rows]
    test_acc = [_f(r, "test_acc") * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = range(len(labels))
    ax.plot(x, val_acc, marker="o", linewidth=2, label="Validation accuracy")
    ax.plot(x, test_acc, marker="s", linewidth=2, linestyle="--", label="Locked test accuracy")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel(SWEEP_LABEL[sweep])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Adam: accuracy vs {SWEEP_LABEL[sweep]}")
    ax.grid(alpha=0.3)
    ax.legend()

    best = max(range(len(rows)), key=lambda i: val_acc[i])
    ax.annotate(
        f"best {labels[best]}",
        xy=(best, val_acc[best]),
        xytext=(0, -20),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=9,
    )

    fig.tight_layout()
    out = OUT / f"val_vs_{sweep}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def write_summary(groups: dict[str, list[dict]]) -> Path:
    lines = ["# Adam hyperparameter sweeps", ""]
    lines.append(
        "| Sweep | Value | Val acc | Test acc | Best val epoch | Epochs to 85% val | Time (s) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sweep in SWEEP_ORDER:
        rows = groups[sweep]
        if not rows:
            continue
        best = max(rows, key=lambda r: _f(r, "final_val_acc"))
        for row in rows:
            marker = " **<- best**" if row is best else ""
            lines.append(
                "| {sweep} | `{value:g}` | {val:.2f}% | {test:.2f}% | {ep} | {conv} | {time:.1f} |{marker}".format(
                    sweep=sweep,
                    value=row["_value"],
                    val=_f(row, "final_val_acc") * 100,
                    test=_f(row, "test_acc") * 100,
                    ep=row.get("best_val_epoch", "?"),
                    conv=row.get("epochs_to_85pct_val", "?"),
                    time=_f(row, "total_time_sec"),
                    marker=marker,
                )
            )
        lines.append("")
    out = OUT / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    groups = load_sweeps()

    total = sum(len(v) for v in groups.values())
    if total == 0:
        raise SystemExit("No results/sweep_*.csv found. Run the sweeps first.")

    for sweep in SWEEP_ORDER:
        rows = groups[sweep]
        if not rows:
            print(f"[{sweep}] no files, skipped")
            continue
        path = plot_sweep(sweep, rows)
        best = max(rows, key=lambda r: _f(r, "final_val_acc"))
        print(
            f"[{sweep}] best {best['_value']:g} -> val {_f(best, 'final_val_acc')*100:.2f}% "
            f"(test {_f(best, 'test_acc')*100:.2f}%)  -> {path.name}"
        )

    summary = write_summary(groups)
    print(f"\nSummary table -> {summary}")
    print(f"{total} configurations analysed")


if __name__ == "__main__":
    main()
