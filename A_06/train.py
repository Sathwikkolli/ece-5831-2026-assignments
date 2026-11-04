"""Train a TwoLayerNet with numerical gradients and save it as a pickle file."""

import argparse
import time

import numpy as np

from data_loader import load_dataset
from two_layer_net import TwoLayerNet

LAST_NAME = "kolli"

# Default settings (MNIST is kept small because numerical gradients are slow)
DEFAULTS = {
    "iris": dict(hidden=10, iters=10000, batch=32, lr=0.1, print_every=1000),
    "mnist": dict(hidden=10, iters=500, batch=32, lr=1.0, print_every=25),
}


def model_file(dataset):
    return f"{LAST_NAME}_{dataset}_nn_model.pkl"


def train(dataset, hidden=None, iters=None, batch=None, lr=None, print_every=None, seed=0):
    """Train on `dataset` ('iris' or 'mnist'), save the model, return the network."""
    cfg = dict(DEFAULTS[dataset])
    for key, value in dict(hidden=hidden, iters=iters, batch=batch, lr=lr,
                           print_every=print_every).items():
        if value is not None:
            cfg[key] = value

    np.random.seed(seed)
    X_train, y_train, X_test, y_test, class_names = load_dataset(dataset)
    print(f"Dataset: {dataset} | train {X_train.shape} | test {X_test.shape}")
    print(f"Settings: {cfg}")

    net = TwoLayerNet(input_size=X_train.shape[1], hidden_size=cfg["hidden"],
                      output_size=y_train.shape[1])
    net.class_names = class_names

    start = time.time()
    for i in range(1, cfg["iters"] + 1):
        # 1. random mini-batch
        batch_mask = np.random.choice(X_train.shape[0], cfg["batch"])
        x_batch, y_batch = X_train[batch_mask], y_train[batch_mask]

        # 2. slopes of the loss  3. update weights
        grads = net.numerical_gradient(x_batch, y_batch)
        for key in net.params:
            net.params[key] -= cfg["lr"] * grads[key]

        net.train_loss_history.append(net.loss(x_batch, y_batch))

        if i % cfg["print_every"] == 0 or i == cfg["iters"]:
            print(f"iter {i:6d}/{cfg['iters']} | batch loss {net.train_loss_history[-1]:.4f}"
                  f" | {time.time() - start:7.1f}s")

    print(f"Train accuracy: {net.accuracy(X_train, y_train):.4f}")
    print(f"Test accuracy:  {net.accuracy(X_test, y_test):.4f}")

    out = model_file(dataset)
    net.save(out)
    print(f"Saved model to {out}")
    return net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["iris", "mnist"], required=True)
    parser.add_argument("--hidden", type=int, help="hidden layer size")
    parser.add_argument("--iters", type=int, help="number of training iterations")
    parser.add_argument("--batch", type=int, help="mini-batch size")
    parser.add_argument("--lr", type=float, help="learning rate")
    parser.add_argument("--print-every", type=int, help="print progress every N iterations")
    args = parser.parse_args()
    train(args.dataset, args.hidden, args.iters, args.batch, args.lr, args.print_every)
