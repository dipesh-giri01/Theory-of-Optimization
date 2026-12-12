# Sparse Decentralized Training with Consensus ADMM

One neural network trained over 4 nodes that share weights, never data. An L1 prox step makes the model sparse.

$$\min_{W_i, Z} \frac{1}{N}\sum_{i=1}^{N} f_i(W_i) + \lambda \|Z\|_1 \quad \text{s.t. } W_i = Z$$

Setup follows the course sample project: synthetic binary data (2,000 × 20, 500 rows per server, 500 validation rows), network 20 → 64 → 32 → 2 (3,490 weights), mini-batch local steps.

Result (4 processes, λ = 0.003, 200 rounds): **94.0% validation accuracy, 69.1% of weights exactly zero, 0.37 s, 0 raw rows shared.**

## Folder structure

```
sparse-admm/
├── README.md
├── requirements.txt
├── run_example.py          # example run: 4 processes, 20-64-32-2 network
├── sparse_admm/            # the engine
│   ├── data.py             # synthetic data and the split across nodes
│   ├── mlp.py              # ParamVector and MLP
│   ├── admm.py             # serial ADMM, prox step, baselines
│   └── distributed.py      # one OS process per node
├── tests/
│   └── test_engine.py      # 12 unit tests
├── week3_framework.ipynb ... week8_rates.ipynb   # weekly notebooks
└── figures/                # plots made by the notebooks
```

## Quick start

```bash
pip install -r requirements.txt
python run_example.py               # 4 nodes, λ = 0.003, 200 rounds
python -m unittest -v               # 12 unit tests, about 3 s
```

`run_example.py` takes `--nodes`, `--lam` and `--rounds`.

## The engine: `sparse_admm/`

| File | What it does |
|---|---|
| `data.py` | Synthetic binary data (2,000 × 20), validation split, equal split of training rows across nodes |
| `mlp.py` | `ParamVector` (all layers in one flat vector) and `MLP` (any number of layers, ReLU or tanh) |
| `admm.py` | Serial consensus ADMM with the L1 prox step, mini-batch local steps, optional momentum and noise kick, subgradient baseline, centralized prox-GD baseline |
| `distributed.py` | The same ADMM with one OS process per node. Only weights cross the pipes |

```python
from sparse_admm import MLP, admm, admm_distributed, load_parts

X_tr, y_tr, X_val, y_val, parts = load_parts(4)
net = MLP([20, 64, 32, 2], "relu")
z, log = admm([net.on(X_tr[p], y_tr[p]) for p in parts], net.init(0), lam=3e-3)            # one process
z, log = admm_distributed([20, 64, 32, 2], "relu", net.init(0), n_nodes=4, lam=3e-3)     # 4 processes
```

## Weekly notebooks

| Notebook | Week | What |
|---|---|---|
| `week3_framework.ipynb` | 3 | ParamVector, test losses, gradient checker, baseline GD |
| `week4_admm.ipynb` | 4 | Consensus ADMM loop, convex benchmarks, digits MLP, λ sweep |
| `week5_saddle.ipynb` | 5 | Sample network 20-64-32-2 and deeper, saddle escape with momentum and noise (GD and ADMM) |
| `week6_prox.ipynb` | 6 | L1 prox step vs. no L1 and vs. subgradient L1 |
| `week7_distributed.ipynb` | 7 | 4 processes, centralized baseline, communication, scaling to 8 nodes |
| `week8_rates.ipynb` | 8 | Convergence rates for the final paper |

Weeks 3–4 are self-contained (digits data). Weeks 5–8 import `sparse_admm`. Weeks 6–8 still use the old digits network sizes and must be ported to the new data before they run. Run every notebook from this folder. Plots go to `figures/`.

## Tests: `tests/test_engine.py`

- pack/unpack round trip, soft threshold, no overlap in the data split
- the sample network has 3,490 weights, 500 rows per server
- gradients of 2-, 3- and 4-layer networks against finite differences
- ADMM reaches the closed-form answer of a small L1 problem
- prox step gives exact zeros, subgradient does not
- the noise kick escapes the saddle point, momentum alone does not
- momentum reaches the same answer on a convex problem
- 4 processes give the same answer as the serial engine
