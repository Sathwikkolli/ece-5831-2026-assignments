"""Load the Iris and MNIST datasets as NumPy arrays with one-hot labels."""

import gzip
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

IRIS_CLASSES = ["Setosa", "Versicolor", "Virginica"]
MNIST_CLASSES = [str(d) for d in range(10)]


def load_iris(test_ratio=0.2, seed=42):
    """Read data/iris.csv and split it 80/20 with a fixed seed (same split for train and test)."""
    path = os.path.join(DATA_DIR, "iris.csv")
    raw = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=str)
    X = raw[:, :4].astype(np.float64)
    names = np.char.strip(raw[:, 4], '"')
    labels = np.array([IRIS_CLASSES.index(n) for n in names])
    y = np.eye(len(IRIS_CLASSES))[labels]

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_train = int((1 - test_ratio) * len(X))
    train_idx, test_idx = idx[:n_train], idx[n_train:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx], IRIS_CLASSES


def _read_images(path):
    with gzip.open(path, "rb") as f:
        # 16-byte header, then one byte per pixel. Scale pixels to [0, 1].
        return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28 * 28) / 255.0


def _read_labels(path):
    with gzip.open(path, "rb") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)  # 8-byte header
    return np.eye(10)[labels]


def load_mnist():
    """Read the four MNIST .gz files in data/mnist/."""
    d = os.path.join(DATA_DIR, "mnist")
    X_train = _read_images(os.path.join(d, "train-images-idx3-ubyte.gz"))
    y_train = _read_labels(os.path.join(d, "train-labels-idx1-ubyte.gz"))
    X_test = _read_images(os.path.join(d, "t10k-images-idx3-ubyte.gz"))
    y_test = _read_labels(os.path.join(d, "t10k-labels-idx1-ubyte.gz"))
    return X_train, y_train, X_test, y_test, MNIST_CLASSES


def load_dataset(name):
    if name == "iris":
        return load_iris()
    if name == "mnist":
        return load_mnist()
    raise ValueError(f"Unknown dataset: {name!r} (use 'iris' or 'mnist')")
