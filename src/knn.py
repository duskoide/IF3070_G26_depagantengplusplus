import pickle

import numpy as np


# Alur KNN diadaptasi dari Harry Connor AI, bagian "Coding it up" (9:10).
# https://www.youtube.com/watch?v=V33JX4cFls4&t=550s
def euclidean_distances(points, query):
    return np.sqrt(np.sum((points - query) ** 2, axis=1))


def manhattan_distances(points, query):
    return np.sum(np.abs(points - query), axis=1)


DISTANCES = {"euclidean": euclidean_distances, "manhattan": manhattan_distances}


class KNNScratch:
    def __init__(self, k=5, weights="uniform", metric="euclidean"):
        if weights not in ("uniform", "distance"):
            raise ValueError("weights harus 'uniform' atau 'distance'.")
        if metric not in DISTANCES:
            raise ValueError("metric harus 'euclidean' atau 'manhattan'.")
        self.k = k
        self.weights = weights
        self.metric = metric

    def fit(self, X, y):
        # Tambahkan validasi bentuk X dan y, label 0/1, serta 1 <= k <= len(X).
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)

        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X harus berupa matriks dengan satu label per baris.")
        if self.k > len(X):
            raise ValueError("k melebihi jumlah sampel latih.")
        if not np.isfinite(X).all():
            raise ValueError("Fitur latih masih mengandung NaN atau infinity.")
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Label untuk tugas ini harus 0 atau 1.")

        self.X_train = np.asarray(X, dtype=float).copy()
        self.y_train = np.asarray(y, dtype=int).copy()
        return self

    def _proba_one(self, sample):
        distances = DISTANCES[self.metric](self.X_train, sample)
        nearest_indices = np.argsort(distances, kind="stable")[:self.k]
        nearest_labels = self.y_train[nearest_indices]

        # Bobot 1/jarak membuat tetangga yang lebih dekat berpengaruh lebih besar.
        if self.weights == "distance":
            vote_weights = 1.0 / np.maximum(distances[nearest_indices], 1e-12)
        else:
            vote_weights = np.ones(self.k)
        return np.sum(vote_weights * nearest_labels) / np.sum(vote_weights)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Input harus berupa matriks dengan jumlah fitur yang sama dengan data latih.")
        if not np.isfinite(X).all():
            raise ValueError("Fitur prediksi harus berhingga.")

        return np.array([self._proba_one(sample) for sample in X])

    def predict(self, X):
        # Dengan k ganjil dan vote seragam, ini sama dengan mayoritas vote.
        return (self.predict_proba(X) >= 0.5).astype(int)

    def save(self, path):
        # Data latih ikut disimpan, karena KNN memprediksi langsung dari data latih.
        with open(path, "wb") as file:
            pickle.dump({"k": self.k, "weights": self.weights, "metric": self.metric, "X_train": self.X_train, "y_train": self.y_train}, file)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as file:
            data = pickle.load(file)
        model = cls(k=data["k"], weights=data.get("weights", "uniform"), metric=data.get("metric", "euclidean"))
        model.X_train, model.y_train = data["X_train"], data["y_train"]
        return model
