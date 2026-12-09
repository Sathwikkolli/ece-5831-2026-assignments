# Assignment 10: Binary classification and regression

| File | What it is |
|---|---|
| `imdb.py` | `Imdb` class: loads IMDB, encodes and decodes reviews, pads to 250 words, builds and trains an Embedding + GlobalAveragePooling1D sentiment model, evaluates and predicts |
| `imdb.ipynb` | Part 1: trains the model, evaluates on the 25,000 test reviews (84.9% accuracy) and discusses correct and wrong predictions, including new reviews |
| `boston_housing.py` | `BostonHousing` class: loads the data, standardises features, builds and trains a 64-64-1 regression network, evaluates and predicts |
| `boston_housing.ipynb` | Part 2: trains the model, evaluates on the 102 test houses (MAE $2,989, R² 0.73) and compares predicted and actual prices |

Run either notebook from this folder. Both need `tensorflow`, `numpy`, `pandas` and `matplotlib`; the Boston notebook also uses `scikit-learn` for a comparison.
