"""Consensus ADMM for  min (1/N) sum_i f_i(W_i) + lam * ||Z||_1  s.t. W_i = Z  (sample project, Section 9)."""
import time
import numpy as np

# rho, local step alpha, K local steps per round, rounds, mini-batch size (None = all rows), momentum beta
ADMM = dict(rho=1.0, alpha=0.5, K=10, rounds=200, batch=50, beta=0.0)
EPS = 1e-8   # sparsity tolerance: |Z_j| <= EPS counts as zero


def soft_threshold(v, kappa):
    """Proximal operator of kappa * ||.||_1 (L1 shrinkage). Sets small entries to exactly 0."""
    return np.sign(v) * np.maximum(np.abs(v) - kappa, 0)


def ball(rng, d, r):
    """A random point inside a ball of radius r in d dimensions."""
    v = rng.normal(size=d)
    return r * rng.random() ** (1 / d) * v / np.linalg.norm(v)


def saddle_point(dim, y):
    """All weights 0, output bias = log(class share): the gradient of the MLP loss is exactly 0 here."""
    n_classes = int(y.max()) + 1
    theta = np.zeros(dim)
    theta[-n_classes:] = np.log(np.bincount(y, minlength=n_classes) / len(y))
    return theta


def local_grad(fn, theta, batch, rng):
    """Gradient of one server's loss, on all its rows or on one mini-batch."""
    return fn(theta)[1] if batch is None else fn(theta, batch, rng)[1]


def admm(fns, theta0, lam=3e-3, penalty="prox", noise=None, metric=None, seed=0, **settings):
    """Serial consensus ADMM. One fn per server: fn(theta) -> (loss, grad) on that server's rows.

    Local step (Section 9.2):  W_i -= alpha * v_i,  v_i = beta * v_i + [ (1/N) grad f_i(W_i) + rho (W_i - Z + U_i) ]
    (beta = 0 is plain gradient descent, beta > 0 is momentum, Section 12).
    penalty="prox": the coordinator applies soft-thresholding with lam / (N rho) to Z (exact zeros, Week 6).
    penalty="subgradient": each server adds lam/N * sign(W_i) to its gradient instead (baseline).
    noise: dict(tol, g_thres, r, t_thres, f_thres) adds a random kick to Z when the servers are stuck (Week 5).
    metric: optional Z -> number (for example validation accuracy), logged every round.
    """
    c = {**ADMM, **settings}
    N = len(fns)
    rngs = [np.random.default_rng([seed, i]) for i in range(N)]       # one mini-batch stream per server
    kick_rng = np.random.default_rng(seed)
    theta, u, z = np.tile(theta0, (N, 1)), np.zeros((N, theta0.size)), theta0.copy()
    v = np.zeros_like(theta)
    kappa = lam / (N * c["rho"]) if penalty == "prox" else 0.0
    sub = lam / N if penalty == "subgradient" else 0.0
    log = dict(obj=[], loss=[], primal=[], consensus=[], dual=[], zeros=[], metric=[], kicks=[], seconds=[])
    last, tic = None, time.perf_counter()
    for k in range(c["rounds"]):
        for i, fn in enumerate(fns):                                   # 1. local steps on each server
            for _ in range(c["K"]):
                g = local_grad(fn, theta[i], c["batch"], rngs[i]) / N + sub * np.sign(theta[i])
                v[i] = c["beta"] * v[i] + g + c["rho"] * (theta[i] - z + u[i])
                theta[i] -= c["alpha"] * v[i]
        z_old = z
        z = soft_threshold((theta + u).mean(axis=0), kappa)            # 2. consensus (prox step)
        u += theta - z                                                 # 3. dual update
        loss = float(np.mean([fn(z)[0] for fn in fns]))                # F(Z), Section 14.1
        obj = loss + lam * np.abs(z).sum()
        gaps = np.linalg.norm(theta - z, axis=1)
        if noise:                                                      # 4. kick Z if the servers are stuck
            # at consensus rho * sum_i U_i = -grad F(Z), so this estimates the gradient for free
            stuck = gaps.mean() < noise["tol"] and np.linalg.norm(c["rho"] * u.sum(axis=0)) < noise["g_thres"]
            if stuck and (last is None or (k - last[0] >= noise["t_thres"] and obj > last[1] - noise["f_thres"])):
                z = z + ball(kick_rng, z.size, noise["r"])
                last = (k, obj)
                log["kicks"].append(k)
        log["obj"].append(obj)
        log["loss"].append(loss)
        log["primal"].append(float(np.linalg.norm(gaps)))
        log["consensus"].append(float(gaps.mean()))                    # Section 14.4
        log["dual"].append(float(c["rho"] * np.sqrt(N) * np.linalg.norm(z - z_old)))
        log["zeros"].append(float(np.mean(np.abs(z) <= EPS)))          # Section 14.3
        log["metric"].append(metric(z) if metric else np.nan)
        log["seconds"].append(time.perf_counter() - tic)
    return z, log


def centralized_prox_gd(fns, theta0, lam=3e-3, step=0.5, iters=2000, every=10, metric=None):
    """Centralized baseline: all data on one machine, proximal gradient descent on the same objective.

    One iteration uses one gradient per server, so 10 iterations cost the same as one ADMM round (K = 10).
    Logged every `every` iterations so the x-axis lines up with ADMM rounds.
    """
    z = theta0.copy()
    log = dict(obj=[], loss=[], zeros=[], metric=[], seconds=[])
    tic = time.perf_counter()
    for t in range(1, iters + 1):
        g = np.mean([fn(z)[1] for fn in fns], axis=0)
        z = soft_threshold(z - step * g, step * lam)
        if t % every == 0:
            loss = float(np.mean([fn(z)[0] for fn in fns]))
            log["obj"].append(loss + lam * np.abs(z).sum())
            log["loss"].append(loss)
            log["zeros"].append(float(np.mean(np.abs(z) <= EPS)))
            log["metric"].append(metric(z) if metric else np.nan)
            log["seconds"].append(time.perf_counter() - tic)
    return z, log
