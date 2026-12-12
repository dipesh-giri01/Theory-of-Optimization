"""A fully connected network with any number of layers, stored as one flat weight vector."""
import numpy as np


class ParamVector:
    """Packs a list of arrays into one flat vector and back (Week 3)."""

    def __init__(self, shapes):
        self.shapes = shapes
        self.sizes = [int(np.prod(s)) for s in shapes]
        self.dim = sum(self.sizes)

    def pack(self, arrays):
        return np.concatenate([a.ravel() for a in arrays])

    def unpack(self, theta):
        out, i = [], 0
        for shape, n in zip(self.shapes, self.sizes):
            out.append(theta[i:i + n].reshape(shape))
            i += n
        return out


class MLP:
    """MLP(sizes=[20, 64, 32, 2], act="relu" or "tanh") with a softmax cross-entropy loss (Week 5)."""

    def __init__(self, sizes, act="relu"):
        self.sizes, self.L, self.act = list(sizes), len(sizes) - 1, act
        shapes = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            shapes += [(n_out, n_in), (n_out,)]
        self.pv = ParamVector(shapes)
        self.dim = self.pv.dim

    def init(self, seed=0):
        rng = np.random.default_rng(seed)
        return self.pv.pack([rng.normal(0, 0.1, s) if len(s) == 2 else np.zeros(s) for s in self.pv.shapes])

    def forward(self, theta, X):
        P = self.pv.unpack(theta)
        hs = [X]
        for l in range(self.L):
            a = hs[-1] @ P[2 * l].T + P[2 * l + 1]
            hs.append(a if l == self.L - 1 else (np.maximum(a, 0) if self.act == "relu" else np.tanh(a)))
        return P, hs

    def loss_grad(self, theta, X, y):
        P, hs = self.forward(theta, X)
        z = hs[-1] - hs[-1].max(axis=1, keepdims=True)
        prob = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        loss = -np.mean(np.log(prob[np.arange(len(y)), y] + 1e-12))
        d = prob.copy()
        d[np.arange(len(y)), y] -= 1
        d /= len(y)
        grads = [None] * len(P)
        for l in range(self.L - 1, -1, -1):          # backprop, last layer first
            grads[2 * l], grads[2 * l + 1] = d.T @ hs[l], d.sum(axis=0)
            if l > 0:
                h = hs[l]
                d = (d @ P[2 * l]) * ((h > 0) if self.act == "relu" else 1 - h * h)
        return loss, self.pv.pack(grads)

    def accuracy(self, theta, X, y):
        return float(np.mean(self.forward(theta, X)[1][-1].argmax(axis=1) == y))

    def on(self, X, y):
        """The local objective of one server: fn(theta) -> (loss, gradient) on all its rows.
        fn(theta, batch, rng) uses `batch` random rows instead (mini-batch)."""
        def fn(theta, batch=None, rng=None):
            if batch is None:
                return self.loss_grad(theta, X, y)
            idx = rng.integers(0, len(y), batch)
            return self.loss_grad(theta, X[idx], y[idx])
        return fn
