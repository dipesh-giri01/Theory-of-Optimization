"""Consensus ADMM over real OS processes (Week 7).

Each node is its own process. It loads the data itself and keeps only its own rows.
Only weight vectors cross the pipes: Z goes down, W_i + U_i goes up. Raw data never moves.
"""
import os
import time
import multiprocessing as mp
import numpy as np

from .admm import ADMM, EPS, local_grad, soft_threshold


def _node(conn, i, n_nodes, sizes, act, c, seed):
    """One node: owns rows parts[i], its local weights W_i, its dual U_i and its momentum v_i."""
    from .data import load_parts
    from .mlp import MLP
    X_tr, y_tr, _, _, parts = load_parts(n_nodes)
    fn = MLP(sizes, act).on(X_tr[parts[i]], y_tr[parts[i]])   # this node's data stays here
    rng = np.random.default_rng([seed, i])                     # same mini-batch stream as the serial engine
    theta = u = v = None
    while True:
        msg = conn.recv()
        if msg is None:
            break
        z, local = msg
        if theta is None:
            theta, u, v = z.copy(), np.zeros_like(z), np.zeros_like(z)
        else:
            u += theta - z                                     # dual update with the new z
        loss, gap = fn(z)[0], float(np.linalg.norm(theta - z))
        if local:
            for _ in range(c["K"]):                            # local steps
                v = c["beta"] * v + local_grad(fn, theta, c["batch"], rng) / n_nodes + c["rho"] * (theta - z + u)
                theta -= c["alpha"] * v
        conn.send((theta + u if local else None, loss, gap))


def admm_distributed(sizes, act, theta0, n_nodes=4, lam=3e-3, metric=None, seed=0, **settings):
    """Same algorithm as admm(..., penalty="prox") with one process per node. Returns (z, log)."""
    c = {**ADMM, **settings}
    kappa = lam / (n_nodes * c["rho"])
    old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({k: "1" for k in old})                   # one BLAS thread per node
    ctx = mp.get_context("spawn")
    pipes = [ctx.Pipe() for _ in range(n_nodes)]
    procs = [ctx.Process(target=_node, args=(child, i, n_nodes, sizes, act, c, seed), daemon=True)
             for i, (_, child) in enumerate(pipes)]
    for p in procs:
        p.start()
    for k, v in old.items():                                   # restore the parent's settings
        os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)

    log = dict(obj=[], loss=[], primal=[], consensus=[], zeros=[], metric=[], seconds=[], bytes=[])
    z, sent = theta0.copy(), 0
    try:
        for conn, _ in pipes:                                  # warm-up: start-up and data loading not timed
            conn.send((z, False))
        [conn.recv() for conn, _ in pipes]
        tic = time.perf_counter()
        for k in range(c["rounds"] + 1):
            local = k < c["rounds"]
            for conn, _ in pipes:
                conn.send((z, local))                          # down: z to every node
            replies = [conn.recv() for conn, _ in pipes]       # up: W_i + U_i from every node
            sent += n_nodes * z.nbytes * (2 if local else 1)
            if k > 0:                                          # replies describe the z of the previous round
                gaps = np.array([r[2] for r in replies])
                loss = float(np.mean([r[1] for r in replies]))
                log["obj"].append(loss + lam * np.abs(z).sum())
                log["loss"].append(loss)
                log["primal"].append(float(np.linalg.norm(gaps)))
                log["consensus"].append(float(gaps.mean()))
                log["zeros"].append(float(np.mean(np.abs(z) <= EPS)))
                log["metric"].append(metric(z) if metric else np.nan)
                log["seconds"].append(time.perf_counter() - tic)
                log["bytes"].append(sent)
            if local:
                z = soft_threshold(np.mean([r[0] for r in replies], axis=0), kappa)   # consensus (prox step)
    finally:
        for conn, _ in pipes:
            conn.send(None)
        for p in procs:
            p.join(timeout=10)
    return z, log
