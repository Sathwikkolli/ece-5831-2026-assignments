"""Load a trained TwoLayerNet and report actual vs predicted class for N test samples per class."""

import argparse

import numpy as np

from data_loader import load_dataset
from train import model_file
from two_layer_net import TwoLayerNet


def pick_per_class(y_test, per_class):
    """Indices of the first `per_class` test samples of every class."""
    labels = np.argmax(y_test, axis=1)
    picked = []
    for c in range(y_test.shape[1]):
        picked.extend(np.where(labels == c)[0][:per_class])
    return np.array(picked)


def test(dataset, model_path=None, per_class=5):
    """Return a list of (index, actual, predicted, correct) rows and the full-test accuracy."""
    model_path = model_path or model_file(dataset)
    net = TwoLayerNet.load(model_path)
    _, _, X_test, y_test, class_names = load_dataset(dataset)
    print(f"Loaded {model_path} | test set {X_test.shape}")

    idx = pick_per_class(y_test, per_class)
    actual = np.argmax(y_test[idx], axis=1)
    predicted = net.predict_class(X_test[idx])

    print(f"\n{'#':>4} {'test idx':>8}  {'Actual':<12} {'Predicted':<12} Result")
    print("-" * 50)
    rows = []
    for n, (i, a, p) in enumerate(zip(idx, actual, predicted), start=1):
        ok = a == p
        rows.append((int(i), class_names[a], class_names[p], bool(ok)))
        print(f"{n:>4} {i:>8}  {class_names[a]:<12} {class_names[p]:<12} "
              f"{'correct' if ok else 'INCORRECT'}")

    sample_acc = np.mean(actual == predicted)
    full_acc = net.accuracy(X_test, y_test)
    print("-" * 50)
    print(f"Accuracy on these {len(idx)} samples: {sample_acc:.4f} "
          f"({int(np.sum(actual == predicted))}/{len(idx)})")
    print(f"Accuracy on the full test set ({len(X_test)} samples): {full_acc:.4f}")
    return rows, full_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["iris", "mnist"], required=True)
    parser.add_argument("--model", help="path to the .pkl file (default: kolli_<dataset>_nn_model.pkl)")
    parser.add_argument("--per-class", type=int, default=5, help="test samples per class")
    args = parser.parse_args()
    test(args.dataset, args.model, args.per_class)
