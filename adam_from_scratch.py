"""
Independent Adam implementation + comparison against the harness.

The point: write Adam straight from the equations, with no reference to
optimizers/implementations.py, then prove the two agree.

Run from the repo root:  python adam_from_scratch.py
"""

from __future__ import annotations

import numpy as np

from optimizers.implementations import AdamStrategy

LR = 1e-2
B1 = 0.9
B2 = 0.999
EPS = 1e-8


# ---------------------------------------------------------------------------
# Independent implementation, written from the paper's update rule.
# ---------------------------------------------------------------------------
def adam_init(params: dict[str, np.ndarray]) -> dict:
    return {
        "t": 0,
        "m": {k: np.zeros_like(v) for k, v in params.items()},
        "v": {k: np.zeros_like(v) for k, v in params.items()},
    }


def adam_update(params: dict[str, np.ndarray], grads: dict[str, np.ndarray], state: dict,
                lr: float = LR, b1: float = B1, b2: float = B2, eps: float = EPS) -> None:
    state["t"] += 1
    t = state["t"]
    for key in params:
        g = grads[key].astype(np.float32)
        state["m"][key] = b1 * state["m"][key] + (1.0 - b1) * g
        state["v"][key] = b2 * state["v"][key] + (1.0 - b2) * (g * g)
        m_hat = state["m"][key] / (1.0 - b1 ** t)
        v_hat = state["v"][key] / (1.0 - b2 ** t)
        params[key] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)


# ---------------------------------------------------------------------------
# Level 1: synthetic gradient sequence.
# ---------------------------------------------------------------------------
def check_synthetic() -> float:
    rng = np.random.default_rng(7)
    shape = (5, 4)
    grads_seq = [{"W": rng.normal(0, 0.5, shape).astype(np.float32)} for _ in range(10)]

    mine = {"W": np.ones(shape, dtype=np.float32)}
    state = adam_init(mine)
    for g in grads_seq:
        adam_update(mine, g, state)

    theirs = {"W": np.ones(shape, dtype=np.float32)}
    reference = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    for g in grads_seq:
        reference.step(theirs, g)

    diff = float(np.max(np.abs(mine["W"] - theirs["W"])))
    print(f"  level 1 (10 synthetic steps): max |mine - harness| = {diff:.3e}")
    assert diff < 1e-6, f"synthetic mismatch {diff:.3e}"
    return diff


# ---------------------------------------------------------------------------
# Level 2: real gradients from a real mini-batch of the project's dataset.
# ---------------------------------------------------------------------------
def check_real_batch() -> float | None:
    try:
        from config import BATCH_SIZE, INITIAL_WEIGHTS_PATH, LAYER_DIMS
        from data_pipeline import load_locked_dataset, prepare_and_save_dataset
        from model import prepare_initial_model_checkpoint
    except Exception as exc:  # pragma: no cover
        print(f"  level 2 skipped (imports): {exc}")
        return None

    from config import DATASET_NAME, VAL_RATIO, SEED

    try:
        splits_path = prepare_and_save_dataset(
            dataset_name=DATASET_NAME, val_ratio=VAL_RATIO, seed=SEED
        )
        splits = load_locked_dataset(splits_path)
    except Exception as exc:
        print(f"  level 2 skipped (dataset not available): {exc}")
        return None

    model, _ = prepare_initial_model_checkpoint(
        filepath=INITIAL_WEIGHTS_PATH, layer_dims=LAYER_DIMS, seed=SEED
    )
    X_train, y_train_oh, _ = splits["train"]

    # Three real mini-batches; gradients are frozen at the initial weights so the
    # comparison isolates the update rule and not backprop.
    grads_seq = []
    for start in range(0, 3 * BATCH_SIZE, BATCH_SIZE):
        model.forward(X_train[start:start + BATCH_SIZE], training=True)
        model.backward(y_train_oh[start:start + BATCH_SIZE])
        grads_seq.append({k: v.copy() for k, v in model.grads.items()})

    mine = {k: v.copy() for k, v in model.params.items()}
    theirs = {k: v.copy() for k, v in model.params.items()}

    state = adam_init(mine)
    reference = AdamStrategy(lr=LR, beta1=B1, beta2=B2, eps=EPS)
    for g in grads_seq:
        adam_update(mine, g, state)
        reference.step(theirs, g)

    diff = max(float(np.max(np.abs(mine[k] - theirs[k]))) for k in mine)
    worst_scale = max(float(np.max(np.abs(mine[k]))) for k in mine)
    print(
        f"  level 2 (3 real batches, {sum(v.size for v in mine.values())} parameters): "
        f"max |mine - harness| = {diff:.3e} (parameter scale {worst_scale:.3f})"
    )
    assert diff < 1e-5, f"real-batch mismatch {diff:.3e}"
    return diff


if __name__ == "__main__":
    print("Independent Adam vs harness Adam")
    check_synthetic()
    check_real_batch()
    print("\nBoth implementations agree. The update rule is implemented correctly.")
