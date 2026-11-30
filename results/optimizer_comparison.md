# Optimizer Benchmark Final Comparison Report

## Controlled Experimental Setup
- **Dataset**: `Fashion-MNIST` (Train: `51,000`, Val: `9,000`, Locked Test: `10,000`)
- **Architecture**: Fixed MLP `784 -> 256 -> 128 -> 10` (He Normal ReLU hidden layers, Xavier Normal Softmax output, Categorical Cross-Entropy)
- **Deterministic Seed**: `42` (identical split, identical initial weights, identical per-epoch mini-batch permutations)
- **Batch Size**: `64` | **Epochs**: `20`

## Leaderboard (Ranked by Locked Test Accuracy)

| Rank | Optimizer | LR | Final Train Loss | Final Val Loss | Best Val Acc (Ep) | Locked Test Loss | Locked Test Acc | Best-Ckpt Test Acc | Ep to >=85% Val | Total Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **RMSprop** | `0.001` | 0.3302 | 0.8792 | 88.68% (Ep 5) | 0.9471 | **86.18%** | 87.06% | 1 | 143.41s |
