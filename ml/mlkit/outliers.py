"""Three classical tests for outliers in a sample that is otherwise roughly normal: Grubbs, Dixon's Q and Rosner's ESD."""

from __future__ import annotations

import numpy as np
from scipy import stats as st


def grubbs(x, alpha: float = 0.05) -> dict:
    """Is the single most extreme value an outlier? Tests one value, once."""
    x = np.asarray(x, dtype=float)
    n, mean, sd = len(x), x.mean(), x.std(ddof=1)
    i = int(np.argmax(np.abs(x - mean)))
    g = float(abs(x[i] - mean) / sd)
    t = st.t.ppf(1 - alpha / (2 * n), n - 2)
    critical = (n - 1) / np.sqrt(n) * np.sqrt(t**2 / (n - 2 + t**2))
    inside = (n - 1) ** 2 - n * g**2  # turns G back into a t value to get a p-value
    p = 0.0 if inside <= 0 else min(1.0, 2 * n * st.t.sf(np.sqrt(n * (n - 2) * g**2 / inside), n - 2))
    return {"index": i, "value": float(x[i]), "G": g, "critical": float(critical), "p": float(p), "outlier": g > critical}


def dixon_q(x) -> dict:
    """Dixon's Q for very small samples: the gap between the most extreme value and its neighbour, over the range."""
    s = np.sort(np.asarray(x, dtype=float))
    low, high = (s[1] - s[0]) / (s[-1] - s[0]), (s[-1] - s[-2]) / (s[-1] - s[0])
    return {"Q": float(max(low, high)), "value": float(s[0] if low > high else s[-1]), "side": "lowest" if low > high else "highest", "n": len(s)}


def dixon_critical(n: int, alpha: float = 0.05, draws: int = 200_000, seed: int = 0) -> float:
    """The value Q exceeds only `alpha` of the time when all `n` values come from one normal distribution.
    Obtained by simulation, which is all a table of critical values ever is."""
    s = np.sort(np.random.default_rng(seed).normal(size=(draws, n)), axis=1)
    q = np.maximum(s[:, 1] - s[:, 0], s[:, -1] - s[:, -2]) / (s[:, -1] - s[:, 0])
    return float(np.quantile(q, 1 - alpha))


def rosner_esd(x, max_outliers: int = 10, alpha: float = 0.05) -> dict:
    """Generalised ESD: up to `max_outliers` outliers at once, removing the most extreme value at each step and
    raising the bar accordingly. Returns the positions flagged, in the order they were removed."""
    x = np.asarray(x, dtype=float)
    idx, n = np.arange(len(x)), len(x)
    removed, stats_, limits = [], [], []
    for i in range(1, max_outliers + 1):
        mean, sd = x[idx].mean(), x[idx].std(ddof=1)
        j = int(np.argmax(np.abs(x[idx] - mean)))
        stats_.append(float(abs(x[idx][j] - mean) / sd))
        t = st.t.ppf(1 - alpha / (2 * (n - i + 1)), n - i - 1)
        limits.append(float((n - i) * t / np.sqrt((n - i - 1 + t**2) * (n - i + 1))))
        removed.append(int(idx[j]))
        idx = np.delete(idx, j)
    found = max((i + 1 for i in range(max_outliers) if stats_[i] > limits[i]), default=0)
    return {"n_outliers": found, "index": removed[:found], "statistics": stats_, "limits": limits}
