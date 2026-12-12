"""Gradient descent written from scratch, for a linear model with squared error. No library does the learning."""

from __future__ import annotations

import numpy as np


def cost(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """The cost function: the loss (squared error of one row) averaged over all rows. Also called the empirical risk."""
    return float(np.mean((X @ w - y) ** 2) / 2)


def gradient(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The slope of the cost at `w`: which way, and how steeply, each weight should move to raise the cost."""
    return X.T @ (X @ w - y) / len(y)


def descend(X: np.ndarray, y: np.ndarray, learning_rate: float, epochs: int, batch_size: int | None = None, seed: int = 0) -> dict:
    """Start from zero weights and repeatedly step against the gradient.

    batch_size=None uses every row for each step (batch gradient descent); 1 is stochastic gradient descent (SGD);
    anything in between is mini-batch. An epoch is one full pass over the rows.
    Returns the weights, the cost after every step and the number of rows touched before each recorded cost."""
    rng = np.random.default_rng(seed)
    n = len(y)
    size = n if batch_size is None else batch_size
    w = np.zeros(X.shape[1])
    costs, rows_seen, seen = [cost(w, X, y)], [0], 0
    record_every = max(1, (n // size) // 40)  # at most about 40 recorded points per epoch
    for _ in range(epochs):
        order = rng.permutation(n) if size < n else np.arange(n)
        for step, start in enumerate(range(0, n, size)):
            rows = order[start : start + size]
            w = w - learning_rate * gradient(w, X[rows], y[rows])
            seen += len(rows)
            if step % record_every == 0 or start + size >= n:
                c = cost(w, X, y)
                costs.append(c if np.isfinite(c) else np.inf)
                rows_seen.append(seen)
        if not np.isfinite(costs[-1]):
            break
    return {"w": w, "cost": np.array(costs), "rows_seen": np.array(rows_seen)}
