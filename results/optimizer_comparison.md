# Optimizer Benchmark Final Comparison Report

## Controlled Experimental Setup
- **Dataset**: `Fashion-MNIST` (Train: `51,000`, Val: `9,000`, Locked Test: `10,000`)
- **Architecture**: Fixed MLP `784 -> 256 -> 128 -> 10` (He Normal ReLU hidden layers, Xavier Normal Softmax output, Categorical Cross-Entropy)
- **Deterministic Seed**: `42` (identical split, identical initial weights, identical per-epoch mini-batch permutations)
- **Batch Size**: `64` | **Epochs**: `20`

## Leaderboard (Ranked by Locked Test Accuracy)

| Rank | Optimizer | LR | Final Train Loss | Final Val Loss | Best Val Acc (Ep) | Locked Test Loss | Locked Test Acc | Best-Ckpt Test Acc | Ep to >=85% Val | Total Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Adam** | `0.001` | 0.0794 | 0.4888 | 90.09% (Ep 17) | 0.5519 | **88.54%** | 88.65% | 1 | 104.71s |
