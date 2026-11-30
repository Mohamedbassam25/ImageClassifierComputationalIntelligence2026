# Optimizer Benchmark Final Comparison Report

## Controlled Experimental Setup
- **Dataset**: `Fashion-MNIST` (Train: `51,000`, Val: `9,000`, Locked Test: `10,000`)
- **Architecture**: Fixed MLP `784 -> 256 -> 128 -> 10` (He Normal ReLU hidden layers, Xavier Normal Softmax output, Categorical Cross-Entropy)
- **Deterministic Seed**: `42` (identical split, identical initial weights, identical per-epoch mini-batch permutations)
- **Batch Size**: `64` | **Epochs**: `20`

## Leaderboard (Ranked by Locked Test Accuracy)

| Rank | Optimizer | LR | Final Train Loss | Final Val Loss | Best Val Acc (Ep) | Locked Test Loss | Locked Test Acc | Best-Ckpt Test Acc | Ep to >=85% Val | Total Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Adam** | `0.001` | 0.0829 | 0.4631 | 90.42% (Ep 19) | 0.5470 | **89.23%** | 88.64% | 1 | 203.56s |
| 2 | **Nesterov** | `0.001` | 0.1991 | 0.3084 | 89.39% (Ep 17) | 0.3456 | **87.97%** | 87.88% | 2 | 185.38s |
| 3 | **Momentum** | `0.001` | 0.2002 | 0.3090 | 89.44% (Ep 20) | 0.3456 | **87.95%** | 87.95% | 2 | 189.13s |
| 4 | **RMSprop** | `0.001` | 0.1415 | 0.6713 | 89.57% (Ep 10) | 0.7322 | **87.86%** | 87.87% | 2 | 166.07s |
| 5 | **AdaGrad** | `0.001` | 0.2899 | 0.3254 | 88.37% (Ep 19) | 0.3665 | **86.74%** | 86.77% | 1 | 211.52s |
| 6 | **SGD** | `0.001` | 0.3961 | 0.3986 | 85.89% (Ep 20) | 0.4417 | **84.55%** | 84.55% | 14 | 204.06s |
