"""Unit tests for the engine. Run from the project folder:  python -m unittest -v"""
import unittest
import numpy as np

from sparse_admm import MLP, ParamVector, admm, admm_distributed, load_parts, saddle_point, soft_threshold


def quadratic(a):
    """f(theta) = 0.5 * ||theta - a||^2, so the gradient is theta - a."""
    return lambda th: (0.5 * float(np.sum((th - a) ** 2)), th - a)


def grad_error(fn, theta, n=40, eps=1e-5):
    idx = np.random.default_rng(0).choice(theta.size, n, replace=False)
    g, fd = fn(theta)[1][idx], []
    for j in idx:
        e = np.zeros_like(theta)
        e[j] = eps
        fd.append((fn(theta + e)[0] - fn(theta - e)[0]) / (2 * eps))
    fd = np.array(fd)
    return np.linalg.norm(g - fd) / (np.linalg.norm(g) + np.linalg.norm(fd))


class TestParts(unittest.TestCase):
    def test_pack_unpack_round_trip(self):
        pv = ParamVector([(3, 2), (3,), (1, 3)])
        theta = np.arange(pv.dim, dtype=float)
        self.assertTrue(np.array_equal(pv.pack(pv.unpack(theta)), theta))

    def test_soft_threshold(self):
        out = soft_threshold(np.array([-2.0, -0.5, 0.0, 0.3, 1.5]), 0.5)
        self.assertTrue(np.allclose(out, [-1.5, 0.0, 0.0, 0.0, 1.0]))

    def test_data_split_has_no_overlap(self):
        X_tr, y_tr, X_val, _, parts = load_parts(4)
        rows = np.concatenate(parts)
        self.assertEqual(X_tr.shape, (2000, 20))
        self.assertEqual(len(X_val), 500)
        self.assertEqual([len(p) for p in parts], [500] * 4)
        self.assertEqual(len(np.unique(rows)), len(y_tr))

    def test_sample_network_has_3490_parameters(self):
        self.assertEqual(MLP([20, 64, 32, 2]).dim, 3490)


class TestMLP(unittest.TestCase):
    def test_gradients_for_2_3_4_layers(self):
        X_tr, y_tr, *_ = load_parts()
        for sizes, act in [([20, 32, 2], "relu"), ([20, 64, 32, 2], "tanh"), ([20, 64, 64, 32, 2], "relu")]:
            net = MLP(sizes, act)
            self.assertLess(grad_error(net.on(X_tr[:64], y_tr[:64]), net.init(1)), 1e-4, sizes)

    def test_saddle_point_has_zero_gradient(self):
        X_tr, y_tr, *_ = load_parts()
        net = MLP([20, 64, 32, 2], "tanh")
        self.assertLess(np.linalg.norm(net.loss_grad(saddle_point(net.dim, y_tr), X_tr, y_tr)[1]), 1e-12)


class TestADMM(unittest.TestCase):
    def setUp(self):
        self.a = np.random.default_rng(0).normal(size=(4, 6))
        self.fns = [quadratic(a) for a in self.a]

    def test_no_penalty_reaches_the_average(self):
        z, _ = admm(self.fns, np.zeros(6), lam=0.0, alpha=0.3, rounds=300, batch=None)
        self.assertTrue(np.allclose(z, self.a.mean(axis=0), atol=1e-6))

    def test_l1_matches_closed_form(self):
        # min (1/N) sum_i 0.5||z - a_i||^2 + lam||z||_1  has the answer  soft_threshold(mean(a), lam)
        z, log = admm(self.fns, np.zeros(6), lam=0.25, alpha=0.3, rounds=300, batch=None)
        self.assertTrue(np.allclose(z, soft_threshold(self.a.mean(axis=0), 0.25), atol=1e-6))
        self.assertLess(log["primal"][-1], 1e-6)

    def test_prox_gives_exact_zeros_and_subgradient_does_not(self):
        z_prox, _ = admm(self.fns, np.zeros(6), lam=1.0, alpha=0.3, rounds=300, batch=None)
        z_sub, _ = admm(self.fns, np.zeros(6), lam=1.0, alpha=0.3, rounds=300, batch=None, penalty="subgradient")
        self.assertGreater(np.sum(z_prox == 0), 0)
        self.assertEqual(np.sum(z_sub == 0), 0)

    def test_noise_kick_escapes_the_saddle_and_momentum_does_not(self):
        X_tr, y_tr, X_val, y_val, parts = load_parts()
        net = MLP([20, 64, 32, 2], "tanh")
        fns = [net.on(X_tr[p], y_tr[p]) for p in parts]
        noise = dict(tol=5e-2, g_thres=5e-2, r=2.0, t_thres=30, f_thres=0.05)
        th0, acc = saddle_point(net.dim, y_tr), lambda z: net.accuracy(z, X_val, y_val)
        _, plain = admm(fns, th0, lam=1e-3, rounds=40, metric=acc)
        _, mom = admm(fns, th0, lam=1e-3, rounds=40, beta=0.9, metric=acc)
        _, kicked = admm(fns, th0, lam=1e-3, rounds=60, noise=noise, metric=acc)
        self.assertLess(plain["metric"][-1], 0.55)     # stuck: about 50%, a constant guess
        self.assertLess(mom["metric"][-1], 0.55)       # momentum alone cannot leave a zero gradient
        self.assertGreater(kicked["metric"][-1], 0.65)  # escaped

    def test_momentum_matches_plain_on_convex_problem(self):
        z, _ = admm(self.fns, np.zeros(6), lam=0.25, alpha=0.1, beta=0.5, rounds=300, batch=None)
        self.assertTrue(np.allclose(z, soft_threshold(self.a.mean(axis=0), 0.25), atol=1e-6))


class TestDistributed(unittest.TestCase):
    def test_processes_match_serial_admm(self):
        X_tr, y_tr, _, _, parts = load_parts(4)
        net = MLP([20, 64, 32, 2], "relu")
        z_serial, log_s = admm([net.on(X_tr[p], y_tr[p]) for p in parts], net.init(0), rounds=5, beta=0.5)
        z_dist, log_d = admm_distributed([20, 64, 32, 2], "relu", net.init(0), n_nodes=4, rounds=5, beta=0.5)
        self.assertTrue(np.allclose(z_serial, z_dist, atol=1e-10))
        self.assertTrue(np.allclose(log_s["obj"], log_d["obj"], atol=1e-10))
        self.assertTrue(np.allclose(log_s["primal"], log_d["primal"], atol=1e-10))
        self.assertTrue(np.allclose(log_s["consensus"], log_d["consensus"], atol=1e-10))


if __name__ == "__main__":
    unittest.main()
