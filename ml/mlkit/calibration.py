"""Is a predicted probability a probability? Reliability table, ECE, Platt scaling, isotonic regression and Hosmer-Lemeshow."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .stats import Result, magnitude


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10, quantile: bool = True) -> pd.DataFrame:
    """One row per group of predictions: what was predicted on average, and what happened."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1))) if quantile else np.linspace(0, 1, bins + 1)
    group = np.clip(np.searchsorted(edges, p, "right") - 1, 0, len(edges) - 2)
    table = (
        pd.DataFrame({"group": group, "p": p, "y": y})
        .groupby("group")
        .agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    )
    return table.assign(gap=lambda d: d["observed"] - d["predicted"])


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the average gap between predicted and observed, weighting each group by its size."""
    table = reliability(y, p, bins)
    return float((table["n"] * table["gap"].abs()).sum() / table["n"].sum())


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def platt(y: np.ndarray, p: np.ndarray):
    """Platt scaling: a logistic regression with one input, the model's own log-odds. Returns a function that recalibrates."""
    fit = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
    return lambda q: fit.predict_proba(_logit(q).reshape(-1, 1))[:, 1]


def isotonic(y: np.ndarray, p: np.ndarray):
    """Isotonic regression: any non-decreasing step function from score to probability."""
    fit = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)
    return fit.predict


def hosmer_lemeshow(y: np.ndarray, p: np.ndarray, groups: int = 10) -> Result:
    """Hosmer-Lemeshow goodness of fit: do the defaults observed in each tenth of predictions match the defaults predicted?"""
    table = reliability(y, p, groups)
    expected_bad, expected_good = table["n"] * table["predicted"], table["n"] * (1 - table["predicted"])
    observed_bad = table["n"] * table["observed"]
    stat = float(
        (
            (observed_bad - expected_bad) ** 2 / expected_bad
            + ((table["n"] - observed_bad) - expected_good) ** 2 / expected_good
        ).sum()
    )
    df = len(table) - 2
    gap = float((table["n"] * table["gap"].abs()).sum() / table["n"].sum())
    size = "negligible" if gap < 0.01 else "small" if gap < 0.03 else "medium" if gap < 0.06 else "large"
    checks = [
        (
            "at least 5 expected cases in every cell",
            bool(min(expected_bad.min(), expected_good.min()) >= 5),
            f"the smallest expects {min(expected_bad.min(), expected_good.min()):.0f}",
        ),
        (
            "groups of similar size",
            bool(table["n"].max() / table["n"].min() < 1.5),
            f"{int(table['n'].min()):,} to {int(table['n'].max()):,} per group",
        ),
    ]
    return Result(
        "Hosmer-Lemeshow",
        stat,
        float(st.chi2.sf(stat, df)),
        "average gap between predicted and observed (ECE)",
        gap,
        size,
        assumptions=checks,
        extra={"df": df, "table": table},
    )


__all__ = ["reliability", "ece", "platt", "isotonic", "hosmer_lemeshow", "magnitude"]
