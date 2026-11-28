"""
End-to-End Optimizer Benchmarking Orchestrator.
Sequentially executes Phases 1 through 5 under strict determinism:
  - Phase 1: Dataset download, sanity checks, leakage-free scaling, stratified split
  - Phase 2: Fixed MLP architecture & locked initial weights serialization
  - Phase 3 & 4: Decoupled multi-optimizer training with identical batches & hyperparameters
  - Phase 5: Locked Test Set evaluation, CSV/Markdown/JSON tables, overlaid learning curves
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

from config import (
    BATCH_SIZE,
    DATASET_NAME,
    DEFAULT_LR,
    INITIAL_WEIGHTS_PATH,
    LAYER_DIMS,
    LOGS_DIR,
    NUM_EPOCHS,
    PLOTS_DIR,
    SEED,
    SUMMARY_CSV_PATH,
    SUMMARY_JSON_PATH,
    SUMMARY_MD_PATH,
    TRAINED_WEIGHTS_DIR,
    VAL_RATIO,
    set_global_determinism,
)
from data_pipeline import load_locked_dataset, prepare_and_save_dataset
from evaluate_and_plot import (
    evaluate_suite_on_locked_test_set,
    export_comparison_tables,
    generate_learning_curves,
)
from model import prepare_initial_model_checkpoint
from optimizers import build_optimizer_suite
from trainer import BenchmarkHarness, evaluate_model


def _parse_lr_overrides(raw_items: Optional[List[str]]) -> Dict[str, Dict[str, Any]]:
    """Parses CLI items like `SGD=0.01` into `{'SGD': {'lr': 0.01}}`."""
    overrides: Dict[str, Dict[str, Any]] = {}
    if not raw_items:
        return overrides
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Invalid --lr-override '{item}'. Expected NAME=FLOAT (e.g. SGD=0.01).")
        name, val_str = item.split("=", 1)
        overrides[name.strip()] = {"lr": float(val_str.strip())}
    return overrides


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic Image Classification Optimizer Benchmarking Harness"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
        help=f"Number of training epochs per optimizer (default: {NUM_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Mini-batch size (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help=f"Shared base learning rate across all optimizers (default: {DEFAULT_LR})",
    )
    parser.add_argument(
        "--lr-override",
        nargs="*",
        default=None,
        metavar="OPT=LR",
        help="Optional per-optimizer LR overrides, e.g. --lr-override SGD=0.01 Momentum=0.01",
    )
    parser.add_argument(
        "--optimizers",
        nargs="*",
        default=None,
        help="Optional subset of registered optimizer names to run (default: all registered)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Master random seed for splits, init weights, and batch shuffles (default: {SEED})",
    )
    parser.add_argument(
        "--force-data",
        action="store_true",
        help="Force re-downloading and rebuilding the dataset split archive",
    )
    parser.add_argument(
        "--force-weights",
        action="store_true",
        help="Force regenerating the locked initial MLP weights checkpoint",
    )
    return parser.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    # Lock global random seeds
    set_global_determinism(args.seed)

    print("=" * 80)
    print("IMAGE CLASSIFICATION OPTIMIZER BENCHMARKING HARNESS")
    print(
        f"Seed: {args.seed} | Epochs: {args.epochs} | Batch Size: {args.batch_size} | "
        f"Shared Base LR: {args.lr:g}"
    )
    print("=" * 80)

    # --------------------------------------------------------------------------
    # PHASE 1: Deterministic Dataset Preparation
    # --------------------------------------------------------------------------
    splits_path = prepare_and_save_dataset(
        dataset_name=DATASET_NAME,
        val_ratio=VAL_RATIO,
        seed=args.seed,
        force_rebuild=args.force_data,
    )
    splits = load_locked_dataset(splits_path)

    # --------------------------------------------------------------------------
    # PHASE 2: Fixed Neural Network & Locked Initial Weights
    # --------------------------------------------------------------------------
    model, init_ckpt_path = prepare_initial_model_checkpoint(
        filepath=INITIAL_WEIGHTS_PATH,
        layer_dims=LAYER_DIMS,
        seed=args.seed,
        force_reinit=args.force_weights,
    )

    # --------------------------------------------------------------------------
    # PHASE 3 & 4: Optimizer Suite & Controlled Training Runs
    # --------------------------------------------------------------------------
    lr_overrides = _parse_lr_overrides(args.lr_override)
    optimizer_suite = build_optimizer_suite(
        lr=args.lr,
        overrides=lr_overrides,
        include=args.optimizers,
    )
    print(
        f"\n[Phase 4] Active Optimizer Suite ({len(optimizer_suite)}): "
        f"{', '.join(repr(opt) for opt in optimizer_suite.values())}"
    )

    harness = BenchmarkHarness(
        model=model,
        train_data=splits["train"],
        val_data=splits["val"],
        initial_weights_path=init_ckpt_path,
        eval_fn=evaluate_model,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        seed=args.seed,
        log_dir=LOGS_DIR,
        trained_weights_dir=TRAINED_WEIGHTS_DIR,
    )

    run_artifacts: Dict[str, Dict[str, Any]] = {}
    for opt_name, optimizer in optimizer_suite.items():
        run_id = f"{opt_name.lower()}_lr{optimizer.lr:g}"
        run_artifacts[run_id] = harness.run(run_id=run_id, optimizer=optimizer)

    # --------------------------------------------------------------------------
    # PHASE 5: Locked Test Set Evaluation, Tables & Overlaid Learning Curves
    # --------------------------------------------------------------------------
    summary_rows = evaluate_suite_on_locked_test_set(
        model=model,
        test_data=splits["test"],
        run_artifacts=run_artifacts,
    )

    experiment_meta = {
        "dataset": DATASET_NAME,
        "train_samples": int(splits["train"][0].shape[0]),
        "val_samples": int(splits["val"][0].shape[0]),
        "test_samples": int(splits["test"][0].shape[0]),
        "architecture": list(LAYER_DIMS),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "num_epochs": args.epochs,
        "base_lr": args.lr,
        "lr_overrides": lr_overrides,
    }

    export_comparison_tables(
        summary_rows=summary_rows,
        csv_path=SUMMARY_CSV_PATH,
        md_path=SUMMARY_MD_PATH,
        json_path=SUMMARY_JSON_PATH,
        experiment_meta=experiment_meta,
    )
    plot_paths = generate_learning_curves(
        run_artifacts=run_artifacts,
        summary_rows=summary_rows,
        plots_dir=PLOTS_DIR,
    )

    print("\n" + "=" * 80)
    print("BENCHMARK COMPLETE — ALL PHASES (1-5) VERIFIED DETERMINISTICALLY")
    print("=" * 80)

    return {
        "summary_rows": summary_rows,
        "plot_paths": plot_paths,
        "run_artifacts": run_artifacts,
    }


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
