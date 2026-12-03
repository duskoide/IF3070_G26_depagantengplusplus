from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

class LinearRegression:
    def __init__(
        self,
        learning_rate: float | str = "auto",
        n_epochs: int = 12000,
        batch_size: int | None = None,
        l1: float = 0.0,
        l2: float = 0.0,
        tol: float = 1e-9,
        random_state: int | None = 42,
        optimizer: str = "gd",
        beta1: float = 0.9,
        beta2: float = 0.999,
    ):
        if l1 < 0 or l2 < 0:
            raise ValueError("l1 and l2 must be >= 0")
        if optimizer not in ("gd", "adam"):
            raise ValueError("optimizer must be 'gd' or 'adam'")
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.l1 = l1
        self.l2 = l2
        self.tol = tol
        self.random_state = random_state
        self.optimizer = optimizer
        self.beta1 = beta1
        self.beta2 = beta2

        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.learning_rate_: float | None = None  # step size actually used
        self.loss_history: list[float] = []
        self.n_epochs_run: int = 0

    @staticmethod
    def _as_arrays(X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if y is None:
            return X, None
        y = np.asarray(y, dtype=float).ravel()
        if len(y) != len(X):
            raise ValueError("X and y have a different number of rows")
        return X, y

    def compute_cost(self, X, y) -> float:
        if self.weights is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        X, y = self._as_arrays(X, y)
        residual = X @ self.weights + self.bias - y
        return float(
            0.5 * np.mean(residual ** 2)
            + self.l1 * np.sum(np.abs(self.weights))
            + 0.5 * self.l2 * np.sum(self.weights ** 2)
        )

    loss = compute_cost 

    def compute_gradients(self, Xb, yb):
        m = len(yb)
        residual = Xb @ self.weights + self.bias - yb
        grad_w = (Xb.T @ residual) / m + self.l2 * self.weights
        grad_b = float(np.mean(residual))
        return grad_w, grad_b

    def _resolve_learning_rate(self, X) -> float:
        if self.learning_rate != "auto":
            return float(self.learning_rate)
        if self.optimizer == "adam":
            return 0.01
        Xa = np.hstack([X, np.ones((len(X), 1))])
        lipschitz = np.linalg.eigvalsh(Xa.T @ Xa / len(X)).max() + self.l2
        return float(1.0 / lipschitz)

    def fit(self, X, y):
        X, y = self._as_arrays(X, y)
        X = np.ascontiguousarray(X)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)

        self.weights = np.zeros(d)
        self.bias = float(np.mean(y))  # start the bias at the target mean
        self.loss_history = [self.compute_cost(X, y)]

        batch = n if not self.batch_size else min(self.batch_size, n)
        lr = self.learning_rate_ = self._resolve_learning_rate(X)
        # Adam state: running mean and variance of the gradient, per weight and for the bias.
        m_w, v_w, m_b, v_b, step = np.zeros(d), np.zeros(d), 0.0, 0.0, 0

        for epoch in range(1, self.n_epochs + 1):
            if batch < n:
                order = rng.permutation(n)
                batches = ((X[idx], y[idx]) for idx in
                           (order[s:s + batch] for s in range(0, n, batch)))
            else:
                batches = [(X, y)]  # full batch: no copy of X
            for Xb, yb in batches:
                grad_w, grad_b = self.compute_gradients(Xb, yb)
                grad_w = grad_w + self.l1 * np.sign(self.weights)  # L1 subgradient
                if self.optimizer == "adam":
                    # Adam (Kingma & Ba, 2015, Algorithm 1): https://arxiv.org/abs/1412.6980
                    step += 1
                    m_w = self.beta1 * m_w + (1 - self.beta1) * grad_w
                    v_w = self.beta2 * v_w + (1 - self.beta2) * grad_w ** 2
                    m_b = self.beta1 * m_b + (1 - self.beta1) * grad_b
                    v_b = self.beta2 * v_b + (1 - self.beta2) * grad_b ** 2
                    m_w_hat, v_w_hat = m_w / (1 - self.beta1 ** step), v_w / (1 - self.beta2 ** step)
                    m_b_hat, v_b_hat = m_b / (1 - self.beta1 ** step), v_b / (1 - self.beta2 ** step)
                    self.weights = self.weights - lr * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
                    self.bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)
                else:
                    self.weights = self.weights - lr * grad_w
                    self.bias -= lr * grad_b

            current = self.compute_cost(X, y)
            if not np.isfinite(current):
                raise FloatingPointError(
                    f"Loss diverged at epoch {epoch}. Lower the learning rate "
                    "or check that the features are standardized."
                )
            self.loss_history.append(current)
            self.n_epochs_run = epoch
            if abs(self.loss_history[-2] - current) < self.tol:
                break
        return self

    def fit_normal_equation(self, X, y):
        X, y = self._as_arrays(X, y)
        n, d = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        A = Xc.T @ Xc + n * self.l2 * np.eye(d)
        self.weights = np.linalg.lstsq(A, Xc.T @ yc, rcond=None)[0]  # stable even if A is singular
        self.bias = float(y_mean - x_mean @ self.weights)
        self.loss_history = [self.compute_cost(X, y)]
        self.n_epochs_run = 0
        return self

    def predict(self, X) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Call fit() first")
        X, _ = self._as_arrays(X)
        return X @ self.weights + self.bias

    def score(self, X, y) -> float:
        X, y = self._as_arrays(X, y)
        pred = self.predict(X)
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1.0 - ss_res / ss_tot)

    def get_params(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "l1": self.l1,
            "l2": self.l2,
            "tol": self.tol,
            "random_state": self.random_state,
            "optimizer": self.optimizer,
            "beta1": self.beta1,
            "beta2": self.beta2,
        }

    def save(self, path) -> Path:
        if self.weights is None:
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "class": type(self).__name__,
            "params": self.get_params(),
            "weights": self.weights,
            "bias": self.bias,
            "loss_history": self.loss_history,
            "n_epochs_run": self.n_epochs_run,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        return path

    @classmethod
    def load(cls, path) -> "LinearRegression":
        with open(path, "rb") as f:
            state = pickle.load(f)
        if state.get("class") != cls.__name__:
            raise ValueError(f"{path} does not hold a {cls.__name__} model")
        model = cls(**state["params"])
        model.weights = np.asarray(state["weights"], dtype=float)
        model.bias = float(state["bias"])
        model.loss_history = list(state["loss_history"])
        model.n_epochs_run = int(state["n_epochs_run"])
        return model