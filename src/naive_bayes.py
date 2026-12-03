
import pickle

import numpy as np


class NaiveBayes:

    def __init__(self, alpha=1):
        self.alpha = alpha

        self.classes = None
        self.priors = {}

        self.numeric_features = []
        self.binary_features = []

        self.means = {}
        self.variances = {}
        self.bernoulli_probs = {}

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.numeric_features = []
        self.binary_features = []
        self.priors = {}
        self.means = {}
        self.variances = {}
        self.bernoulli_probs = {}

        self.classes = np.unique(y)

        for j in range(X.shape[1]):
            values = X[:, j]
            unique_values = np.unique(values)

            is_binary = True

            for value in unique_values:
                if value not in [0, 1]:
                    is_binary = False
                    break

            if is_binary:
                self.binary_features.append(j)
            else:
                self.numeric_features.append(j)

        epsilon = 1e-9 * np.var(X[:, self.numeric_features], axis=0).max()

        for c in self.classes:
            X_c = X[y == c]

            self.priors[c] = X_c.shape[0] / X.shape[0]

            self.means[c] = np.mean(X_c[:, self.numeric_features], axis=0)
            self.variances[c] = np.var(X_c[:, self.numeric_features], axis=0) + epsilon

            self.bernoulli_probs[c] = []

            for j in self.binary_features:
                count_one = np.sum(X_c[:, j] == 1)
                probability = (count_one + self.alpha) / (len(X_c) + 2 * self.alpha)

                self.bernoulli_probs[c].append(probability)
        return self

    def _calculate_probability(self, x, mean, var):
        return -0.5 * np.log(2 * np.pi * var) - ((x - mean) ** 2) / (2 * var)

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        predictions = []

        for sample in X:
            scores = []

            for c in self.classes:
                score = np.log(self.priors[c])

                for j in range(len(self.numeric_features)):
                    feature_index = self.numeric_features[j]
                    value = sample[feature_index]
                    variance = self.variances[c][j]

                    score += self._calculate_probability(value, self.means[c][j], variance)

                for j in range(len(self.binary_features)):
                    feature_index = self.binary_features[j]
                    value = sample[feature_index]
                    probability = self.bernoulli_probs[c][j]

                    if value == 1:
                        score += np.log(probability)
                    else:
                        score += np.log(1 - probability)
                scores.append(score)
            predictions.append(self.classes[np.argmax(scores)])
        return np.array(predictions)

    def save(self, path):
        with open(path, "wb") as file:
            pickle.dump(self.__dict__, file)

    @classmethod
    def load(cls, path):
        model = cls()
        with open(path, "rb") as file:
            model.__dict__.update(pickle.load(file))
        return model
