# Image Classification Optimizer Benchmarking Harness

Modular, deterministic, and strictly reproducible Python benchmarking framework for **Task 1 (Experimental Setup, Integration & Final Comparison)** — Computational Intelligence 2026.

Evaluates multiple first-order and adaptive optimization algorithms (**SGD**, **Momentum**, **RMSprop**, **Adam**, and custom teammate variants) under **identical experimental conditions**:
- **Identical Dataset Partitions**: Fashion-MNIST (`51,000` stratified train / `9,000` stratified validation / `10,000` locked test) standardized with zero-mean, unit-variance statistics fitted strictly on the training split (zero validation/test leakage).
- **Identical Initial Model Weights**: Fixed 3-layer NumPy MLP (`784 -> 256 -> 128 -> 10`, He Normal ReLU hidden layers, Xavier Normal Softmax output, Categorical Cross-Entropy loss) serialized to `checkpoints/initial_mlp_weights.npz` and verified via L2 checksum before every run.
- **Identical Mini-Batch Ordering**: Seeded `np.random.default_rng(42)` reset prior to each optimizer run so Epoch `e`, Batch `b` is identical across every algorithm.
- **Identical Hyperparameters**: Controlled shared base learning rate (`lr = 0.001`), batch size (`64`), and training budget (`20` epochs), with CLI support for custom overrides.

---

## Project Architecture

```text
ImageClassifierComputationalIntelligence2026/
├── config.py                  # Global constants: SEED=42, BATCH_SIZE=64, NUM_EPOCHS=20, dataset & paths
├── data_pipeline.py           # Phase 1: Download, sanity checks, zero-mean/unit-variance scaling, stratified train/val/test split, disk serialization
├── model.py                   # Phase 2: Fixed NN architecture (ReLU hidden layers, Softmax output, Categorical Cross-Entropy), He/Xavier init, weight checkpoint serialization
├── optimizers/
│   ├── __init__.py
│   ├── base.py                # Phase 4: Abstract BaseOptimizer class enforcing step(params, grads) and reset()
│   ├── implementations.py     # Concrete strategies (SGD, Momentum, RMSprop, Adam) + registry hook for teammate plugins
│   └── plugins/
│       └── _template_plugin.py # Drop-in template for custom teammate optimizer variants
├── trainer.py                 # Phase 3 & 4: Decoupled training loop, inference-mode validation, schema-enforced CSV/JSON telemetry logger
├── evaluate_and_plot.py       # Phase 5: Locked Test Set evaluation, summary comparison tables (CSV/Markdown/JSON), and overlaid matplotlib learning curves
├── main.py                    # End-to-end orchestrator running Phases 1 through 5 sequentially
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

### Optional CLI Arguments

```bash
# Run with a different shared learning rate or epoch budget
python main.py --lr 0.001 --epochs 20 --batch-size 64

# Override specific optimizers while keeping everything else identical
python main.py --lr 0.001 --lr-override SGD=0.01 Momentum=0.01

# Run only a subset of registered optimizers
python main.py --optimizers SGD Adam
```

---

## Integrating a Custom Teammate Optimizer

Teammates can plug in new optimizers **without modifying `model.py`, `trainer.py`, or `main.py`**:

1. Create a new file in `optimizers/plugins/` (e.g., `optimizers/plugins/adamw.py`, without a leading underscore).
2. Subclass `BaseOptimizer`, implement `step(self, params, grads)` (in-place update) and `reset(self)`, and decorate with `@register_optimizer("YourOptimizerName")`:

```python
from optimizers.base import BaseOptimizer
from optimizers.implementations import register_optimizer
from config import DEFAULT_LR

@register_optimizer("SignSGD")
class SignSGDStrategy(BaseOptimizer):
    def __init__(self, lr: float = DEFAULT_LR) -> None:
        super().__init__(name="SignSGD", lr=lr)

    def step(self, params, grads) -> None:
        for key in params:
            params[key] -= self.lr * np.sign(grads[key])

    def reset(self) -> None:
        pass
```

3. Run `python main.py` — the harness automatically discovers your plugin, trains it from the exact locked initial weights and batch sequence, logs telemetry to `logs/`, evaluates it on the locked Test Set, and adds it to the Markdown/CSV leaderboard and learning curve figures in `results/`.
