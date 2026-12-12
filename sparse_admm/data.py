"""Synthetic binary data (sample project, Section 6): 2,000 training rows x 20 features, 500 per server,
plus a separate validation set that no server trains on."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_parts(n_servers=4, n_train=2000, n_val=500, seed=0):
    """Return (X_tr, y_tr, X_val, y_val, parts). parts[i] holds the row indices of server i."""
    X, y = make_classification(n_samples=n_train + n_val, n_features=20, n_informative=10, n_redundant=4,
                               flip_y=0.02, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, train_size=n_train, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)                     # fit on training rows only
    parts = np.array_split(np.random.default_rng(seed).permutation(n_train), n_servers)
    return scaler.transform(X_tr), y_tr, scaler.transform(X_val), y_val, parts


def load_digits_parts(n_servers=4, seed=0):
    """Weeks 4 and 6 data: sklearn digits (64 features, 10 classes), 80/20 split, rows split over the servers."""
    from sklearn.datasets import load_digits
    d = load_digits()
    X = StandardScaler().fit_transform(d.data.astype(np.float64))
    X_tr, X_te, y_tr, y_te = train_test_split(X, d.target, test_size=0.2, random_state=seed, stratify=d.target)
    parts = np.array_split(np.random.default_rng(seed).permutation(len(y_tr)), n_servers)
    return X_tr, y_tr, X_te, y_te, parts
