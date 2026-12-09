"""Imdb: binary sentiment classification of IMDB movie reviews with Keras.

Follows the 11/30 lecture: word-ID sequences -> padding -> Embedding ->
GlobalAveragePooling1D -> Dense -> Dense(1, sigmoid).
"""
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, GlobalAveragePooling1D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


class Imdb:
    """Load, preprocess, train, evaluate and use a sentiment model for IMDB reviews."""

    # indices 0-3 are reserved by keras.datasets.imdb; real words are offset by 3
    PAD, START, UNK, UNUSED = 0, 1, 2, 3
    INDEX_FROM = 3

    def __init__(self, num_words=10000, max_length=250, embedding_dim=32, seed=42):
        self.num_words = num_words          # keep only the 10,000 most frequent words
        self.max_length = max_length        # every review becomes exactly 250 word IDs
        self.embedding_dim = embedding_dim
        self.seed = seed
        self.model = None
        self.history = None
        tf.keras.utils.set_random_seed(seed)

    # ------------------------------------------------------------------ data
    def load_data(self):
        """Download the dataset (25,000 train / 25,000 test reviews) and the word index."""
        (self.X_train_raw, self.y_train), (self.X_test_raw, self.y_test) = \
            imdb.load_data(num_words=self.num_words)
        self.word_index = imdb.get_word_index()
        self.reverse_word_index = {value + self.INDEX_FROM: key for key, value in self.word_index.items()}
        self.reverse_word_index[self.PAD] = "<PAD>"
        self.reverse_word_index[self.START] = "<START>"
        self.reverse_word_index[self.UNK] = "<UNK>"
        self.reverse_word_index[self.UNUSED] = "<UNUSED>"
        return (self.X_train_raw, self.y_train), (self.X_test_raw, self.y_test)

    def decode_review(self, encoded_review):
        """Word IDs -> text. Padding is dropped so the text stays readable."""
        return " ".join(self.reverse_word_index.get(i, "?") for i in encoded_review if i != self.PAD)

    def encode_review(self, text):
        """Text -> word IDs, using the same index and vocabulary limit as the dataset."""
        encoded = [self.START]
        for word in text.lower().replace(".", " ").replace(",", " ").replace("!", " ").split():
            index = self.word_index.get(word)
            if index is not None and index + self.INDEX_FROM < self.num_words:
                encoded.append(index + self.INDEX_FROM)
            else:
                encoded.append(self.UNK)  # unknown word, or too rare to be in the vocabulary
        return encoded

    @staticmethod
    def label_name(label):
        return "Positive" if label == 1 else "Negative"

    def pad(self, sequences):
        return pad_sequences(sequences, maxlen=self.max_length, padding="post", truncating="post")

    def preprocess(self, val_size=5000):
        """Pad every review to max_length and hold out the first val_size training reviews."""
        self.X_train = self.pad(self.X_train_raw)
        self.X_test = self.pad(self.X_test_raw)
        self.X_val, self.y_val = self.X_train[:val_size], self.y_train[:val_size]
        self.X_train_new, self.y_train_new = self.X_train[val_size:], self.y_train[val_size:]
        return self.X_train_new, self.X_val, self.X_test

    # ----------------------------------------------------------------- model
    def build_model(self):
        """250 word IDs -> Embedding (250 x 32) -> average (32) -> Dense(64) -> Dense(1, sigmoid)."""
        self.model = Sequential([
            Input(shape=(self.max_length,)),
            Embedding(input_dim=self.num_words, output_dim=self.embedding_dim),
            GlobalAveragePooling1D(),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(1, activation="sigmoid"),
        ])
        self.model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return self.model

    def train(self, epochs=10, batch_size=32, patience=2, verbose=2):
        """Train with early stopping on validation loss; the best epoch's weights are kept."""
        if self.model is None:
            self.build_model()
        stop = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
        self.history = self.model.fit(self.X_train_new, self.y_train_new, epochs=epochs,
                                      batch_size=batch_size, validation_data=(self.X_val, self.y_val),
                                      callbacks=[stop], verbose=verbose)
        return self.history

    def plot_history(self):
        h = self.history.history
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(h["accuracy"], label="Training accuracy")
        ax[0].plot(h["val_accuracy"], label="Validation accuracy")
        ax[0].set(xlabel="Epoch", ylabel="Accuracy", title="Training and validation accuracy")
        ax[1].plot(h["loss"], label="Training loss")
        ax[1].plot(h["val_loss"], label="Validation loss")
        ax[1].set(xlabel="Epoch", ylabel="Binary cross-entropy", title="Training and validation loss")
        for a in ax:
            a.legend()
            a.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------ evaluation
    def evaluate(self):
        test_loss, test_accuracy = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        return test_loss, test_accuracy

    def predict(self, X):
        """Probability that each review is positive."""
        return self.model.predict(X, verbose=0).flatten()

    def predict_text(self, text):
        prob = float(self.predict(self.pad([self.encode_review(text)]))[0])
        return prob, self.label_name(int(prob >= 0.5))


if __name__ == "__main__":
    m = Imdb()
    m.load_data()
    m.preprocess()
    m.train()
    print("Test loss / accuracy:", m.evaluate())
