import numpy as np


# Alur KNN diadaptasi dari Harry Connor AI, bagian "Coding it up" (9:10).
# https://www.youtube.com/watch?v=V33JX4cFls4&t=550s
def euclidean_distances(points, query):
    return np.sqrt(np.sum((points - query) ** 2, axis=1))


class KNNScratch:
    def __init__(self, k=5):
        self.k = k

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

    def _predict_one(self, sample):
        distances = euclidean_distances(self.X_train, sample)
        nearest_indices = np.argsort(distances, kind="stable")[:self.k]
        nearest_labels = self.y_train[nearest_indices]

        votes = np.bincount(nearest_labels, minlength=2)
        return np.argmax(votes)

    def predict(self, X):
        # if not hasattr(self, "X_train"):
        #     raise ValueError("Panggil fit sebelum predict.")

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Input harus berupa matriks dengan jumlah fitur yang sama dengan data latih.")
        if not np.isfinite(X).all():
            raise ValueError("Fitur prediksi harus berhingga.")

        return np.array([self._predict_one(sample) for sample in X], dtype=int)


knn_k = 5
knn_scratch = KNNScratch(k=knn_k).fit(X_train_prep, y_train)
pred_scratch = knn_scratch.predict(X_val_prep)