"""Comparing measurements taken on the same subjects: every model forecasts the same series, so its errors are paired.

Paired data needs its own tests. With two models: the sign test (who wins more often) and Wilcoxon's signed-rank test
(who wins, weighing by how much). With three or more: the repeated-measures ANOVA, which compares means and needs
sphericity (checked with Mauchly's test and repaired with the Greenhouse-Geisser correction), and Friedman's test, which
compares ranks and needs neither. After Friedman, Nemenyi's test says which pairs of models differ.

Tables are (subjects x conditions): one row per series, one column per model.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import ALPHA, Result, fmt_p, magnitude


def _eta_size(value: float) -> str:
    return "negligible" if value < 0.01 else "small" if value < 0.06 else "medium" if value < 0.14 else "large"


# ----------------------------------------------------------------------------------------------------------- two models
def sign_test(a, b) -> Result:
    """Sign test. Null hypothesis: each of the two is ahead in half of the pairs. Only the direction of each difference counts."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    lower = int((d < 0).sum())
    p = float(st.binomtest(lower, len(d), 0.5).pvalue)
    share = lower / len(d)
    g = abs(share - 0.5)  # Cohen's g
    return Result(
        "Sign test",
        float(lower),
        p,
        "share of pairs where the first is lower",
        float(share),
        "negligible" if g < 0.05 else "small" if g < 0.15 else "medium" if g < 0.25 else "large",
        extra={"pairs": int(len(d)), "ties dropped": int(len(np.asarray(a)) - len(d))},
    )


def wilcoxon_signed(a, b) -> Result:
    """Wilcoxon signed-rank test. Null hypothesis: the differences are centred on zero. The differences are ranked by size,
    so a big win counts more than a small one; it assumes the differences are roughly symmetric around their centre."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    ranks = st.rankdata(np.abs(d))
    positive, negative = float(ranks[d > 0].sum()), float(ranks[d < 0].sum())
    p = float(st.wilcoxon(d).pvalue)
    r = (positive - negative) / (positive + negative)  # matched-pairs rank-biserial correlation
    skew = float(st.skew(d))
    return Result(
        "Wilcoxon signed-rank",
        min(positive, negative),
        p,
        "rank-biserial r",
        float(r),
        magnitude(r, "r"),
        assumptions=[("differences roughly symmetric", abs(skew) < 1.0, f"skewness {skew:.2f}")],
        extra={"pairs": int(len(d)), "median difference": float(np.median(d))},
    )


# ------------------------------------------------------------------------------------------------ three or more: means
def _contrasts(k: int) -> np.ndarray:
    """k - 1 orthonormal contrasts between k conditions (Helmert), rows of length k."""
    c = np.zeros((k - 1, k))
    for i in range(k - 1):
        c[i, : i + 1], c[i, i + 1] = 1.0, -(i + 1.0)
        c[i] /= np.linalg.norm(c[i])
    return c


def mauchly(table) -> dict:
    """Mauchly's test of sphericity. Null hypothesis: the differences between every pair of conditions have the same variance."""
    x = np.asarray(table, float)
    n, k = x.shape
    c = _contrasts(k)
    s = c @ np.cov(x, rowvar=False) @ c.T
    w = float(np.linalg.det(s) / (np.trace(s) / (k - 1)) ** (k - 1))
    df = k * (k - 1) // 2 - 1
    chi2 = -(n - 1 - (2 * (k - 1) ** 2 + (k - 1) + 2) / (6 * (k - 1))) * np.log(w)
    return {"W": w, "chi2": float(chi2), "df": df, "p": float(st.chi2.sf(chi2, df)) if df > 0 else 1.0}


def greenhouse_geisser(table) -> float:
    """Greenhouse-Geisser epsilon: 1 when sphericity holds, down to 1 / (k - 1) when it fails completely."""
    x = np.asarray(table, float)
    k = x.shape[1]
    s = _contrasts(k) @ np.cov(x, rowvar=False) @ _contrasts(k).T
    return float(np.trace(s) ** 2 / ((k - 1) * np.trace(s @ s)))


def rm_anova(table) -> Result:
    """Repeated-measures ANOVA. Null hypothesis: all conditions have the same mean.
    Each subject is its own control: the differences between subjects are removed before comparing the conditions."""
    x = np.asarray(table, float)
    n, k = x.shape
    grand = x.mean()
    ss_conditions = n * ((x.mean(0) - grand) ** 2).sum()
    ss_subjects = k * ((x.mean(1) - grand) ** 2).sum()
    ss_error = ((x - grand) ** 2).sum() - ss_conditions - ss_subjects
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f = (ss_conditions / df1) / (ss_error / df2)
    p = float(st.f.sf(f, df1, df2))
    eta = float(ss_conditions / (ss_conditions + ss_error))  # partial eta squared
    sphericity, eps = mauchly(x), greenhouse_geisser(x)
    p_gg = float(st.f.sf(f, df1 * eps, df2 * eps))
    resid = x - x.mean(0, keepdims=True) - x.mean(1, keepdims=True) + grand
    normal_p = float(st.shapiro(resid.ravel()[:5000]).pvalue)
    return Result(
        "Repeated-measures ANOVA",
        float(f),
        p,
        "partial eta squared",
        eta,
        _eta_size(eta),
        assumptions=[
            ("sphericity", sphericity["p"] >= ALPHA, f"Mauchly W {sphericity['W']:.3f}, p {fmt_p(sphericity['p'])}"),
            ("residuals close to normal", normal_p >= ALPHA, f"Shapiro-Wilk p {fmt_p(normal_p)}"),
        ],
        extra={
            "df": (df1, df2),
            "epsilon": eps,
            "p corrected": p_gg,
            "df corrected": (df1 * eps, df2 * eps),
            "mauchly": sphericity,
            "means": x.mean(0),
        },
    )


# ------------------------------------------------------------------------------------------------ three or more: ranks
def friedman(table) -> Result:
    """Friedman test. Null hypothesis: no condition tends to rank above another. Each subject ranks the conditions, so the
    size of the differences and the scale of each subject do not matter."""
    x = np.asarray(table, float)
    n, k = x.shape
    statistic, p = st.friedmanchisquare(*x.T)
    w = float(statistic / (n * (k - 1)))  # Kendall's W: 0 = the subjects rank at random, 1 = they all rank alike
    ranks = st.rankdata(x, axis=1).mean(0)
    return Result(
        "Friedman",
        float(statistic),
        float(p),
        "Kendall's W",
        w,
        "negligible" if w < 0.1 else "small" if w < 0.3 else "medium" if w < 0.5 else "large",
        extra={"mean ranks": ranks, "n": n, "k": k},
    )


def nemenyi(table, names: list[str] | None = None, alpha: float = ALPHA) -> pd.DataFrame:
    """Nemenyi's test after Friedman: every pair of conditions, compared through their mean ranks.
    Two conditions differ when their mean ranks are further apart than the critical difference (in `attrs`)."""
    x = np.asarray(table, float)
    n, k = x.shape
    names = list(names) if names is not None else [str(i) for i in range(k)]
    ranks = st.rankdata(x, axis=1).mean(0)
    se = np.sqrt(k * (k + 1) / (6 * n))
    rows = []
    for i, j in combinations(range(k), 2):
        gap = abs(ranks[i] - ranks[j])
        p = float(st.studentized_range.sf(gap / se * np.sqrt(2), k, np.inf))
        rows.append(
            {
                "a": names[i],
                "b": names[j],
                "mean rank a": ranks[i],
                "mean rank b": ranks[j],
                "gap": gap,
                "p": p,
                "differs": p < alpha,
            }
        )
    pairs = pd.DataFrame(rows)
    pairs.attrs["critical difference"] = float(st.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2) * se)
    pairs.attrs["mean ranks"] = dict(zip(names, ranks))
    return pairs
