"""Two groups compared on several measurements at once: Hotelling's T-squared and what goes with it.

A t-test compares two groups on one number. Asked of six numbers one after another it ignores that the numbers move
together, and it runs six chances of a false alarm. Hotelling's T-squared asks one question of the whole profile: is
the vector of means the same in both groups? It assumes that both groups share one covariance matrix (checked with
Box's M) and that the profile is roughly multivariate normal (Henze-Zirkler). When those fail there are two ways
out, both here: a version that lets each group keep its own covariance matrix, and a permutation test that assumes
nothing about shapes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from .groups import box_m, henze_zirkler
from .stats import Result


def _p(p: float) -> str:
    """A p-value as it is read in a sentence."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _clean(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a[~np.isnan(a).any(1)], b[~np.isnan(b).any(1)]


def mahalanobis(a, b) -> float:
    """Distance between the two mean profiles in units of the common spread, taking correlations into account (the
    multivariate cousin of Cohen's d)."""
    a, b = _clean(a, b)
    pooled = ((len(a) - 1) * np.cov(a, rowvar=False) + (len(b) - 1) * np.cov(b, rowvar=False)) / (len(a) + len(b) - 2)
    d = a.mean(0) - b.mean(0)
    return float(np.sqrt(d @ np.linalg.solve(pooled, d)))


def distance_size(d: float) -> str:
    return "negligible" if d < 0.2 else "small" if d < 0.5 else "medium" if d < 0.8 else "large"


def hotelling(a, b, normality_sample: int = 1500, seed: int = 0) -> Result:
    """Two-sample Hotelling's T-squared with a pooled covariance matrix. Null hypothesis: the two mean vectors are equal."""
    a, b = _clean(a, b)
    n1, n2, p = len(a), len(b), a.shape[1]
    pooled = ((n1 - 1) * np.cov(a, rowvar=False) + (n2 - 1) * np.cov(b, rowvar=False)) / (n1 + n2 - 2)
    d = a.mean(0) - b.mean(0)
    t2 = n1 * n2 / (n1 + n2) * d @ np.linalg.solve(pooled, d)
    f = t2 * (n1 + n2 - p - 1) / (p * (n1 + n2 - 2))
    df2 = n1 + n2 - p - 1
    rng = np.random.default_rng(seed)
    hz = [henze_zirkler(g[rng.choice(len(g), min(len(g), normality_sample), replace=False)]) for g in (a, b)]
    box = box_m({"a": a, "b": b})
    dist = mahalanobis(a, b)
    return Result(
        "Hotelling's T-squared",
        float(t2),
        float(st.f.sf(f, p, df2)),
        "Mahalanobis distance",
        dist,
        distance_size(dist),
        assumptions=[
            (
                "each profile is multivariate normal",
                bool(min(h["p"] for h in hz) > 0.05),
                f"Henze-Zirkler p {_p(min(h['p'] for h in hz))} in the less normal group, on up to {normality_sample:,} rows of each",
            ),
            (
                "both groups share one covariance matrix",
                bool(box["p"] > 0.001),
                f"Box's M {box['M']:,.0f}, p {_p(box['p'])}; the usual bar is 0.001 because the test is very sensitive",
            ),
            (
                "more rows than measurements in each group",
                bool(min(n1, n2) > p + 1),
                f"{min(n1, n2):,} rows in the smaller group, {p} measurements",
            ),
        ],
        extra={"F": float(f), "df1": p, "df2": int(df2), "n": (n1, n2), "box": box, "hz": hz},
    )


def hotelling_unequal(a, b) -> Result:
    """T-squared when each group keeps its own covariance matrix (the multivariate Welch test). The reference distribution is
    an F with degrees of freedom approximated as in Krishnamoorthy and Yu (2004)."""
    a, b = _clean(a, b)
    n1, n2, p = len(a), len(b), a.shape[1]
    s1, s2 = np.cov(a, rowvar=False) / n1, np.cov(b, rowvar=False) / n2
    s = s1 + s2
    d = a.mean(0) - b.mean(0)
    inv = np.linalg.inv(s)
    t2 = float(d @ inv @ d)
    parts = sum((np.trace(si @ inv @ si @ inv) + np.trace(si @ inv) ** 2) / (ni - 1) for si, ni in ((s1, n1), (s2, n2)))
    nu = (p + p**2) / parts
    f = t2 * (nu - p + 1) / (nu * p)
    dist = mahalanobis(a, b)
    return Result("Hotelling's T-squared, unequal covariances", t2, float(st.f.sf(f, p, nu - p + 1)), "Mahalanobis distance", dist, distance_size(dist),
                  assumptions=[("the mean of each group is close to normal", bool(min(n1, n2) >= 30 * p), f"{min(n1, n2):,} rows in the smaller group for {p} measurements")],
                  extra={"F": float(f), "df1": p, "df2": float(nu - p + 1)})  # fmt: skip


def permutation_t2(a, b, n_perm: int = 2000, seed: int = 0) -> dict:
    """The same statistic with no assumption about shapes: the group labels are shuffled and T-squared is computed again."""
    a, b = _clean(a, b)
    both, n1 = np.vstack([a, b]), len(a)
    rng = np.random.default_rng(seed)

    def statistic(x, y):
        s = np.cov(x, rowvar=False) / len(x) + np.cov(y, rowvar=False) / len(y)
        d = x.mean(0) - y.mean(0)
        return d @ np.linalg.solve(s, d)

    observed = statistic(a, b)
    hits = 0
    for _ in range(n_perm):
        order = rng.permutation(len(both))
        hits += statistic(both[order[:n1]], both[order[n1:]]) >= observed
    return {"T2": float(observed), "p": float((hits + 1) / (n_perm + 1)), "permutations": n_perm, "as extreme": int(hits)}


def profile(a, b, names: list[str], alpha: float = 0.05) -> pd.DataFrame:
    """Which measurements carry the difference: each difference of means with an interval that holds for all of them at
    once (Bonferroni), its Cohen's d, and its weight in the direction that separates the groups best."""
    a, b = _clean(a, b)
    n1, n2, p = len(a), len(b), a.shape[1]
    v1, v2 = a.var(0, ddof=1), b.var(0, ddof=1)
    pooled = ((n1 - 1) * np.cov(a, rowvar=False) + (n2 - 1) * np.cov(b, rowvar=False)) / (n1 + n2 - 2)
    d = a.mean(0) - b.mean(0)
    se = np.sqrt(v1 / n1 + v2 / n2)
    df = se**4 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    half = st.t.ppf(1 - alpha / (2 * p), df) * se
    direction = np.linalg.solve(pooled, d) * np.sqrt(np.diag(pooled))  # weights for standardised measurements
    return pd.DataFrame({"measurement": names, "first group": a.mean(0), "second group": b.mean(0), "difference": d, "low": d - half, "high": d + half,
                         "Cohen's d": d / np.sqrt(np.diag(pooled)), "weight in the separating direction": direction / np.abs(direction).max()})  # fmt: skip
