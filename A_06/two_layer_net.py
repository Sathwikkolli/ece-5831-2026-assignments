"""TwoLayerNet (input -> sigmoid hidden -> softmax output) trained with numerical gradients."""

import pickle

import numpy as np


class TwoLayerNet:
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params = {
            "w1": weight_init_std * np.random.randn(input_size, hidden_size),
            "b1": np.zeros(hidden_size),
            "w2": weight_init_std * np.random.randn(hidden_size, output_size),
            "b2": np.zeros(output_size),
        }
        # Filled in by training so the saved model also records how it was trained.
        self.train_loss_history = []
        self.class_names = None

    # ---------- activation functions ----------
    def sigmoid(self, s):
        return 1 / (1 + np.exp(-s))

    def softmax(self, s):
        # Subtract the max before exp() for numerical stability.
        if s.ndim == 1:  # a single sample
            s = s - np.max(s)
            exp_s = np.exp(s)
            return exp_s / np.sum(exp_s)
        s = s - np.max(s, axis=1, keepdims=True)  # a batch of samples
        exp_s = np.exp(s)
        return exp_s / np.sum(exp_s, axis=1, keepdims=True)

    # ---------- forward pass ----------
    def predict(self, x):
        """Return class probabilities, shape (n_classes,) or (batch, n_classes)."""
        w1, b1 = self.params["w1"], self.params["b1"]
        w2, b2 = self.params["w2"], self.params["b2"]
        a1 = x @ w1 + b1
        z1 = self.sigmoid(a1)
        a2 = z1 @ w2 + b2
        return self.softmax(a2)

    def predict_class(self, x):
        """Return the predicted class index (or indices for a batch)."""
        return np.argmax(self.predict(x), axis=-1)

    # ---------- loss and accuracy ----------
    def cross_entropy_error(self, y, yhat):
        if y.ndim == 1:
            y = y.reshape(1, y.size)
            yhat = yhat.reshape(1, yhat.size)
        batch_size = y.shape[0]
        return -np.sum(y * np.log(yhat + 1e-7)) / batch_size

    def loss(self, x, y):
        """y is one-hot encoded."""
        return self.cross_entropy_error(y, self.predict(x))

    def accuracy(self, x, y):
        """y is one-hot encoded."""
        return np.mean(self.predict_class(x) == np.argmax(y, axis=-1))

    # ---------- numerical gradient ----------
    def numerical_gradient(self, x, y, h=1e-4):
        """Slope of the loss w.r.t. every weight, by central difference."""
        grads = {}
        for key, param in self.params.items():
            grad = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                original = param[idx]

                param[idx] = original + h
                loss_plus = self.loss(x, y)  # f(w + h)
                param[idx] = original - h
                loss_minus = self.loss(x, y)  # f(w - h)

                grad[idx] = (loss_plus - loss_minus) / (2 * h)
                param[idx] = original  # restore the weight
                it.iternext()
            grads[key] = grad
        return grads

    # ---------- save / load ----------
    def save(self, file_name):
        """Pickle the whole trained network."""
        with open(file_name, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(file_name):
        with open(file_name, "rb") as f:
            return pickle.load(f)
