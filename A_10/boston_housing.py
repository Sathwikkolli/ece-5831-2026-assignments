"""BostonHousing: house-price regression on the Boston Housing dataset with Keras.

Follows the 11/30 lecture: standardise the 13 features with training-set statistics,
then Dense(64, relu) -> Dense(64, relu) -> Dense(1), trained with MSE loss.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import boston_housing
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense


class BostonHousing:
    """Load, preprocess, train, evaluate and use a price model for Boston Housing."""

    FEATURE_NAMES = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE",
                     "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"]

    def __init__(self, seed=42):
        self.seed = seed
        self.model = None
        self.history = None
        tf.keras.utils.set_random_seed(seed)

    # ------------------------------------------------------------------ data
    def load_data(self):
        """404 training and 102 test houses, 13 features each. Prices are in $1000s."""
        (self.X_train, self.y_train), (self.X_test, self.y_test) = boston_housing.load_data()
        return (self.X_train, self.y_train), (self.X_test, self.y_test)

    def train_frame(self):
        df = pd.DataFrame(self.X_train, columns=self.FEATURE_NAMES)
        df["Price"] = self.y_train
        return df

    def preprocess(self):
        """Standardise each feature with the TRAINING mean and std (no test-set leakage)."""
        self.mean = self.X_train.mean(axis=0)
        self.std = self.X_train.std(axis=0)
        self.X_train_norm = (self.X_train - self.mean) / self.std
        self.X_test_norm = (self.X_test - self.mean) / self.std
        return self.X_train_norm, self.X_test_norm

    # ----------------------------------------------------------------- model
    def build_model(self):
        self.model = Sequential([
            Input(shape=(len(self.FEATURE_NAMES),)),
            Dense(64, activation="relu"),
            Dense(64, activation="relu"),
            Dense(1),                      # linear output: a price, not a class
        ])
        self.model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        return self.model

    def train(self, epochs=100, batch_size=16, validation_split=0.2, verbose=0):
        if self.model is None:
            self.build_model()
        self.history = self.model.fit(self.X_train_norm, self.y_train, epochs=epochs,
                                      batch_size=batch_size, validation_split=validation_split,
                                      verbose=verbose)
        return self.history

    def plot_history(self):
        h = self.history.history
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(h["loss"], label="Training MSE")
        ax[0].plot(h["val_loss"], label="Validation MSE")
        ax[0].set(xlabel="Epoch", ylabel="MSE ($1000s²)", title="Training and validation loss", ylim=(0, 100))
        ax[1].plot(h["mae"], label="Training MAE")
        ax[1].plot(h["val_mae"], label="Validation MAE")
        ax[1].set(xlabel="Epoch", ylabel="MAE ($1000s)", title="Training and validation MAE", ylim=(0, 8))
        for a in ax:
            a.legend()
            a.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------ evaluation
    def evaluate(self):
        test_mse, test_mae = self.model.evaluate(self.X_test_norm, self.y_test, verbose=0)
        return test_mse, test_mae

    def predict(self, X_norm=None):
        X_norm = self.X_test_norm if X_norm is None else X_norm
        return self.model.predict(X_norm, verbose=0).flatten()

    def results_frame(self):
        y_pred = self.predict()
        df = pd.DataFrame({"Actual": self.y_test, "Predicted": y_pred})
        df["Error"] = df["Actual"] - df["Predicted"]
        df["AbsError"] = df["Error"].abs()
        return df

    @staticmethod
    def r2(y_true, y_pred):
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - ss_res / ss_tot


if __name__ == "__main__":
    m = BostonHousing()
    m.load_data()
    m.preprocess()
    m.train()
    print("Test MSE / MAE:", m.evaluate())
