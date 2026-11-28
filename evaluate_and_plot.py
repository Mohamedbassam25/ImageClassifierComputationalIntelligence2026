"""
Phase 5: Final Locked Test Set Evaluation, Automated Comparison Tables, and
Overlaid Matplotlib Learning Curves.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")  # Headless rendering for deterministic CLI & CI execution
import matplotlib.pyplot as plt
import numpy as np

from config import (
    BATCH_SIZE,
    DATASET_NAME,
    LAYER_DIMS,
    NUM_EPOCHS,
    PLOTS_DIR,
    SEED,
    SUMMARY_CSV_PATH,
    SUMMARY_JSON_PATH,
    SUMMARY_MD_PATH,
)
from model import FixedBenchmarkMLP
from trainer import evaluate_model

CONVERGENCE_VAL_ACC_TARGET: float = 0.85


def evaluate_suite_on_locked_test_set(
    model: FixedBenchmarkMLP,
    test_data: Tuple[np.ndarray, np.ndarray, np.ndarray],
    run_artifacts: Dict[str, Dict[str, Any]],
    convergence_target: float = CONVERGENCE_VAL_ACC_TARGET,
) -> List[Dict[str, Any]]:
    """
    Evaluates each optimizer's trained checkpoints ONCE on the locked 10,000-image
    Test Set (both final-epoch weights and best-validation checkpoint) and compiles
    unified performance, speed, and convergence metrics.
    """
    X_test, y_test_oh, _ = test_data
    summary_rows: List[Dict[str, Any]] = []

    print("\n[Phase 5] Evaluating trained optimizers on Locked Test Set...")
    for run_id, artifact in run_artifacts.items():
        optimizer = artifact["optimizer"]
        history: List[Dict[str, Any]] = artifact["history"]
        final_record = history[-1]

        # Evaluate final-epoch model on locked test set
        model.load_weights(artifact["final_checkpoint"])
        final_test_loss, final_test_acc = evaluate_model(model, X_test, y_test_oh)

        # Evaluate best-validation checkpoint on locked test set
        model.load_weights(artifact["best_checkpoint"])
        best_ckpt_test_loss, best_ckpt_test_acc = evaluate_model(model, X_test, y_test_oh)

        # Epoch-to-threshold convergence metric
        epochs_to_target: Optional[int] = next(
            (int(r["epoch"]) for r in history if float(r["val_acc"]) >= convergence_target),
            None,
        )

        total_time = float(final_record["cumulative_time_sec"])
        mean_epoch_time = total_time / max(len(history), 1)
        gen_gap = float(final_record["train_acc"]) - final_test_acc

        row = {
            "rank": 0,  # Populated after sorting
            "run_id": run_id,
            "optimizer": optimizer.name,
            "lr": float(optimizer.lr),
            "hyperparameters": json.dumps(
                {k: v for k, v in optimizer.get_config().items() if k not in ("optimizer_name", "lr")}
            ),
            "final_train_loss": round(float(final_record["train_loss"]), 6),
            "final_train_acc": round(float(final_record["train_acc"]), 6),
            "final_val_loss": round(float(final_record["val_loss"]), 6),
            "final_val_acc": round(float(final_record["val_acc"]), 6),
            "best_val_acc": round(float(artifact["best_val_acc"]), 6),
            "best_val_epoch": int(artifact["best_val_epoch"]),
            "test_loss": round(final_test_loss, 6),
            "test_acc": round(final_test_acc, 6),
            "best_ckpt_test_loss": round(best_ckpt_test_loss, 6),
            "best_ckpt_test_acc": round(best_ckpt_test_acc, 6),
            "generalization_gap": round(gen_gap, 6),
            "epochs_to_85pct_val": epochs_to_target if epochs_to_target is not None else "N/A",
            "mean_epoch_time_sec": round(mean_epoch_time, 4),
            "total_time_sec": round(total_time, 4),
        }
        summary_rows.append(row)

        print(
            f"  [{optimizer.name:<12}] Locked Test Acc (Final): {final_test_acc*100:6.2f}% | "
            f"Test Loss: {final_test_loss:.4f} | "
            f"Test Acc (Best-Val Ep {artifact['best_val_epoch']:02d}): {best_ckpt_test_acc*100:6.2f}%"
        )

    # Sort descending by Locked Test Accuracy, breaking ties by lower Test Loss
    summary_rows.sort(key=lambda r: (-float(r["test_acc"]), float(r["test_loss"])))
    for idx, row in enumerate(summary_rows, start=1):
        row["rank"] = idx

    return summary_rows


def export_comparison_tables(
    summary_rows: List[Dict[str, Any]],
    csv_path: Union[str, Path] = SUMMARY_CSV_PATH,
    md_path: Union[str, Path] = SUMMARY_MD_PATH,
    json_path: Union[str, Path] = SUMMARY_JSON_PATH,
    experiment_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path, Path]:
    """Exports CSV, GitHub-Flavored Markdown, and JSON benchmark comparison tables."""
    csv_path = Path(csv_path)
    md_path = Path(md_path)
    json_path = Path(json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. CSV Table
    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # 2. JSON Summary
    meta = experiment_meta or {
        "dataset": DATASET_NAME,
        "architecture": list(LAYER_DIMS),
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
    }
    with open(json_path, "w", encoding="utf-8") as f_json:
        json.dump({"experiment_metadata": meta, "leaderboard": summary_rows}, f_json, indent=2)

    # 3. Markdown Report Table
    lines = [
        "# Optimizer Benchmark Final Comparison Report",
        "",
        "## Controlled Experimental Setup",
        f"- **Dataset**: `{meta.get('dataset', DATASET_NAME)}` "
        f"(Train: `{meta.get('train_samples', 51000):,}`, "
        f"Val: `{meta.get('val_samples', 9000):,}`, "
        f"Locked Test: `{meta.get('test_samples', 10000):,}`)",
        f"- **Architecture**: Fixed MLP `{' -> '.join(str(d) for d in meta.get('architecture', LAYER_DIMS))}` "
        "(He Normal ReLU hidden layers, Xavier Normal Softmax output, Categorical Cross-Entropy)",
        f"- **Deterministic Seed**: `{meta.get('seed', SEED)}` "
        "(identical split, identical initial weights, identical per-epoch mini-batch permutations)",
        f"- **Batch Size**: `{meta.get('batch_size', BATCH_SIZE)}` | "
        f"**Epochs**: `{meta.get('num_epochs', NUM_EPOCHS)}`",
        "",
        "## Leaderboard (Ranked by Locked Test Accuracy)",
        "",
        "| Rank | Optimizer | LR | Final Train Loss | Final Val Loss | Best Val Acc (Ep) | Locked Test Loss | Locked Test Acc | Best-Ckpt Test Acc | Ep to >=85% Val | Total Time (s) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in summary_rows:
        lines.append(
            f"| {r['rank']} | **{r['optimizer']}** | `{r['lr']:g}` | "
            f"{r['final_train_loss']:.4f} | {r['final_val_loss']:.4f} | "
            f"{r['best_val_acc']*100:.2f}% (Ep {r['best_val_epoch']}) | "
            f"{r['test_loss']:.4f} | **{r['test_acc']*100:.2f}%** | "
            f"{r['best_ckpt_test_acc']*100:.2f}% | "
            f"{r['epochs_to_85pct_val']} | {r['total_time_sec']:.2f}s |"
        )

    lines.append("")
    md_content = "\n".join(lines)
    with open(md_path, "w", encoding="utf-8") as f_md:
        f_md.write(md_content)

    print(f"\n[Phase 5] Exported summary tables:\n  - CSV: {csv_path}\n  - Markdown: {md_path}\n  - JSON: {json_path}")
    print("\n" + md_content)
    return csv_path, md_path, json_path


def generate_learning_curves(
    run_artifacts: Dict[str, Dict[str, Any]],
    summary_rows: List[Dict[str, Any]],
    plots_dir: Union[str, Path] = PLOTS_DIR,
) -> Dict[str, Path]:
    """
    Generates publication-quality overlaid matplotlib figures comparing all
    benchmarked optimizers across epochs and wall-clock time.
    """
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 150,
        }
    )
    palette = plt.cm.tab10.colors
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    # --------------------------------------------------------------------------
    # 1. 2x2 Master Learning Curves Dashboard
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    ax_tr_loss, ax_va_loss = axes[0, 0], axes[0, 1]
    ax_tr_acc, ax_va_acc = axes[1, 0], axes[1, 1]

    for idx, (run_id, artifact) in enumerate(run_artifacts.items()):
        history = artifact["history"]
        opt_name = artifact["optimizer"].name
        lr = artifact["optimizer"].lr
        label = f"{opt_name} (lr={lr:g})"
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]

        epochs = [int(r["epoch"]) for r in history]
        tr_loss = [float(r["train_loss"]) for r in history]
        va_loss = [float(r["val_loss"]) for r in history]
        tr_acc = [float(r["train_acc"]) * 100.0 for r in history]
        va_acc = [float(r["val_acc"]) * 100.0 for r in history]

        mark_every = max(1, len(epochs) // 10)
        plot_kw = dict(color=color, marker=marker, markevery=mark_every, linewidth=2.0, markersize=5, label=label)

        ax_tr_loss.plot(epochs, tr_loss, **plot_kw)
        ax_va_loss.plot(epochs, va_loss, **plot_kw)
        ax_tr_acc.plot(epochs, tr_acc, **plot_kw)
        ax_va_acc.plot(epochs, va_acc, **plot_kw)

    ax_tr_loss.set_title("Training Cross-Entropy Loss")
    ax_tr_loss.set_ylabel("Loss")
    ax_tr_loss.legend(loc="upper right")

    ax_va_loss.set_title("Validation Cross-Entropy Loss")
    ax_va_loss.set_ylabel("Loss")
    ax_va_loss.legend(loc="upper right")

    ax_tr_acc.set_title("Training Classification Accuracy")
    ax_tr_acc.set_xlabel("Epoch")
    ax_tr_acc.set_ylabel("Accuracy (%)")
    ax_tr_acc.legend(loc="lower right")

    ax_va_acc.set_title("Validation Classification Accuracy")
    ax_va_acc.set_xlabel("Epoch")
    ax_va_acc.set_ylabel("Accuracy (%)")
    ax_va_acc.legend(loc="lower right")

    fig.suptitle(
        f"Optimizer Benchmarking Learning Curves — {DATASET_NAME} (Seed={SEED}, Batch={BATCH_SIZE})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    dashboard_path = plots_dir / "learning_curves_dashboard.png"
    fig.savefig(dashboard_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # 2. Overlaid Train (solid) vs. Validation (dashed) Loss Trajectories
    # --------------------------------------------------------------------------
    fig_loss, ax_loss = plt.subplots(figsize=(10, 6))
    for idx, (run_id, artifact) in enumerate(run_artifacts.items()):
        history = artifact["history"]
        opt_name = artifact["optimizer"].name
        color = palette[idx % len(palette)]
        epochs = [int(r["epoch"]) for r in history]
        ax_loss.plot(
            epochs,
            [float(r["train_loss"]) for r in history],
            color=color,
            linestyle="-",
            linewidth=2.0,
            label=f"{opt_name} — Train",
        )
        ax_loss.plot(
            epochs,
            [float(r["val_loss"]) for r in history],
            color=color,
            linestyle="--",
            linewidth=1.8,
            alpha=0.85,
            label=f"{opt_name} — Val",
        )
    ax_loss.set_title(f"Overlaid Train vs. Validation Loss ({DATASET_NAME})")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Categorical Cross-Entropy Loss")
    ax_loss.legend(ncol=2, fontsize=9)
    fig_loss.tight_layout()
    loss_path = plots_dir / "loss_curves.png"
    fig_loss.savefig(loss_path, dpi=300, bbox_inches="tight")
    plt.close(fig_loss)

    # --------------------------------------------------------------------------
    # 3. Overlaid Train (solid) vs. Validation (dashed) Accuracy Trajectories
    # --------------------------------------------------------------------------
    fig_acc, ax_acc = plt.subplots(figsize=(10, 6))
    for idx, (run_id, artifact) in enumerate(run_artifacts.items()):
        history = artifact["history"]
        opt_name = artifact["optimizer"].name
        color = palette[idx % len(palette)]
        epochs = [int(r["epoch"]) for r in history]
        ax_acc.plot(
            epochs,
            [float(r["train_acc"]) * 100.0 for r in history],
            color=color,
            linestyle="-",
            linewidth=2.0,
            label=f"{opt_name} — Train",
        )
        ax_acc.plot(
            epochs,
            [float(r["val_acc"]) * 100.0 for r in history],
            color=color,
            linestyle="--",
            linewidth=1.8,
            alpha=0.85,
            label=f"{opt_name} — Val",
        )
    ax_acc.set_title(f"Overlaid Train vs. Validation Accuracy ({DATASET_NAME})")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.legend(ncol=2, fontsize=9, loc="lower right")
    fig_acc.tight_layout()
    acc_path = plots_dir / "accuracy_curves.png"
    fig_acc.savefig(acc_path, dpi=300, bbox_inches="tight")
    plt.close(fig_acc)

    # --------------------------------------------------------------------------
    # 4. Wall-Clock Efficiency & Locked Test Accuracy Comparison
    # --------------------------------------------------------------------------
    fig_eff, (ax_time, ax_bar) = plt.subplots(1, 2, figsize=(14, 5.5))
    for idx, (run_id, artifact) in enumerate(run_artifacts.items()):
        history = artifact["history"]
        opt_name = artifact["optimizer"].name
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]
        cum_t = [float(r["cumulative_time_sec"]) for r in history]
        va_acc = [float(r["val_acc"]) * 100.0 for r in history]
        ax_time.plot(
            cum_t,
            va_acc,
            color=color,
            marker=marker,
            markevery=max(1, len(cum_t) // 10),
            linewidth=2.0,
            label=opt_name,
        )

    ax_time.set_title("Validation Accuracy vs. Wall-Clock Time")
    ax_time.set_xlabel("Cumulative Training Time (seconds)")
    ax_time.set_ylabel("Validation Accuracy (%)")
    ax_time.legend(loc="lower right")

    names = [str(r["optimizer"]) for r in summary_rows]
    test_accs = [float(r["test_acc"]) * 100.0 for r in summary_rows]
    bar_colors = [palette[idx % len(palette)] for idx in range(len(names))]
    bars = ax_bar.bar(names, test_accs, color=bar_colors, edgecolor="black", alpha=0.88)
    ax_bar.set_title("Locked Test Set Accuracy (%)")
    ax_bar.set_ylabel("Test Accuracy (%)")
    ymin = max(0.0, min(test_accs) - 8.0)
    ax_bar.set_ylim(ymin, min(100.0, max(test_accs) + 4.0))
    for bar, val in zip(bars, test_accs):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.35,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9,
        )

    fig_eff.tight_layout()
    eff_path = plots_dir / "convergence_and_test_comparison.png"
    fig_eff.savefig(eff_path, dpi=300, bbox_inches="tight")
    plt.close(fig_eff)

    saved_plots = {
        "dashboard": dashboard_path,
        "loss_curves": loss_path,
        "accuracy_curves": acc_path,
        "efficiency_and_test": eff_path,
    }
    print("[Phase 5] Saved matplotlib figures:")
    for name, p in saved_plots.items():
        print(f"  - {name}: {p}")
    return saved_plots
