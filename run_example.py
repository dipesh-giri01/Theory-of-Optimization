"""Example run: train the sparse 20-64-32-2 network on 4 processes with consensus ADMM.

    python run_example.py              # 4 nodes, lambda = 0.003, 200 rounds
    python run_example.py --nodes 8 --lam 0.001 --rounds 100
"""
import argparse

from sparse_admm import MLP, admm_distributed, load_parts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", type=int, default=4)
    ap.add_argument("--lam", type=float, default=3e-3)
    ap.add_argument("--rounds", type=int, default=200)
    a = ap.parse_args()

    _, _, X_val, y_val, _ = load_parts(a.nodes)
    net = MLP([20, 64, 32, 2], "relu")
    z, log = admm_distributed(net.sizes, net.act, net.init(0), n_nodes=a.nodes, lam=a.lam, rounds=a.rounds,
                              metric=lambda z: net.accuracy(z, X_val, y_val))
    print(f"nodes = {a.nodes}   lambda = {a.lam:g}   rounds = {a.rounds}")
    print(f"val accuracy    = {log['metric'][-1]:.3f}")
    print(f"exact zeros     = {log['zeros'][-1]:.1%}  ({int((z != 0).sum())} of {net.dim} weights kept)")
    print(f"consensus error = {log['consensus'][-1]:.1e}")
    print(f"time            = {log['seconds'][-1]:.2f} s")
    print(f"weights sent    = {log['bytes'][-1] / 1e6:.1f} MB   (raw data sent: 0 rows)")


if __name__ == "__main__":
    main()
