"""Ways of dealing with a rare class: resampling the training rows, weighting them, or changing the loss."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def undersample(X: np.ndarray, y: np.ndarray, ratio: float = 10.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Keep every rare row and only `ratio` common rows per rare one."""
    rng = np.random.default_rng(seed)
    rare, common = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep = np.r_[rare, rng.choice(common, min(len(common), int(ratio * len(rare))), replace=False)]
    return X[keep], y[keep]


def oversample(X: np.ndarray, y: np.ndarray, ratio: float = 10.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Repeat rare rows (drawn with replacement) until there is one for every `ratio` common rows."""
    rng = np.random.default_rng(seed)
    rare, common = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    extra = rng.choice(rare, max(int(len(common) / ratio) - len(rare), 0), replace=True)
    keep = np.r_[common, rare, extra]
    return X[keep], y[keep]


def smote(X: np.ndarray, y: np.ndarray, ratio: float = 10.0, k: int = 5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """SMOTE: invent new rare rows on the segment between a rare row and one of its k nearest rare neighbours.
    Only meaningful on numeric, scaled columns; it must be applied to training rows only."""
    rng = np.random.default_rng(seed)
    rare = X[y == 1]
    wanted = max(int((y == 0).sum() / ratio) - len(rare), 0)
    scale = rare.std(0) + 1e-9
    _, neighbours = NearestNeighbors(n_neighbors=k + 1).fit(rare / scale).kneighbors(rare / scale)
    base = rng.integers(0, len(rare), wanted)
    other = neighbours[base, rng.integers(1, k + 1, wanted)]
    new = rare[base] + rng.uniform(size=(wanted, 1)) * (rare[other] - rare[base])
    return np.vstack([X, new]), np.r_[y, np.ones(wanted, y.dtype)]


def focal_objective(gamma: float = 2.0, alpha: float = 0.25):
    """Focal loss as a custom objective for XGBoost: -alpha_t (1 - p_t)^gamma log(p_t).

    p_t is the probability given to the true class. The factor (1 - p_t)^gamma shrinks the loss of rows the model
    already gets right, so training concentrates on the hard ones. With gamma = 0 and alpha = 0.5 it is half the usual log-loss.
    """

    def objective(y: np.ndarray, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = 1 / (1 + np.exp(-raw))
        pt = np.clip(np.where(y == 1, p, 1 - p), 1e-7, 1 - 1e-7)
        at, sign = np.where(y == 1, alpha, 1 - alpha), np.where(y == 1, 1.0, -1.0)
        g = gamma * pt * (1 - pt) ** gamma * np.log(pt) - (1 - pt) ** (gamma + 1)  # dL/dz = alpha_t * sign * g(p_t)
        dg = (
            gamma * ((1 - pt) ** gamma * np.log(pt) - gamma * pt * (1 - pt) ** (gamma - 1) * np.log(pt) + (1 - pt) ** gamma)
            + (gamma + 1) * (1 - pt) ** gamma
        )
        return at * sign * g, np.maximum(at * dg * pt * (1 - pt), 1e-6)

    return objective


def focal_loss(y: np.ndarray, raw: np.ndarray, gamma: float = 2.0, alpha: float = 0.25) -> np.ndarray:
    p = 1 / (1 + np.exp(-raw))
    pt = np.where(y == 1, p, 1 - p)
    return -np.where(y == 1, alpha, 1 - alpha) * (1 - pt) ** gamma * np.log(pt)
