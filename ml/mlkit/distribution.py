"""Tests about the shape and spread of one variable: normality, equal variances, one-sample means, correlation.

Each function returns plain tables or a `stats.Result`, so the notebook can print them and explain them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.diagnostic import lilliefors

from .stats import Result, magnitude


def anderson_darling(x) -> tuple[float, float]:
    """Anderson-Darling statistic for normality and its p-value (D'Agostino and Stephens' approximation).
    Probabilities are kept away from exactly 0 and 1 so that one far-out value cannot turn the statistic into infinity."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    cdf = np.clip(st.norm.cdf((x - x.mean()) / x.std(ddof=1)), 1e-15, 1 - 1e-15)
    i = np.arange(1, n + 1)
    a2 = float(-n - np.mean((2 * i - 1) * (np.log(cdf) + np.log(1 - cdf[::-1]))))
    a = a2 * (1 + 0.75 / n + 2.25 / n**2)
    if a < 0.2:
        p = 1 - np.exp(-13.436 + 101.14 * a - 223.73 * a**2)
    elif a < 0.34:
        p = 1 - np.exp(-8.318 + 42.796 * a - 59.938 * a**2)
    elif a < 0.6:
        p = np.exp(0.9177 - 4.279 * a - 1.38 * a**2)
    else:
        p = np.exp(1.2937 - 5.709 * a + 0.0186 * a**2) if a < 150 else 0.0
    return a2, float(p)


def normality(x, seed: int = 0, shapiro_max: int = 5000) -> pd.DataFrame:
    """Five normality tests on the same values. Shapiro-Wilk runs on a random sample when there are more than 5,000
    values, because its p-value is only calibrated up to that size."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    sample = np.random.default_rng(seed).choice(x, shapiro_max, replace=False) if len(x) > shapiro_max else x
    sw, lf, ad, jb, dp = (
        st.shapiro(sample),
        lilliefors(x, dist="norm"),
        anderson_darling(x),
        st.jarque_bera(x),
        st.normaltest(x),
    )
    rows = [
        (
            "Shapiro-Wilk",
            sw.statistic,
            sw.pvalue,
            "how straight the Q-Q plot is; the most powerful of the five for small samples",
            len(sample),
        ),
        (
            "Kolmogorov-Smirnov / Lilliefors",
            lf[0],
            lf[1],
            "the largest gap between the data's cumulative curve and the normal one",
            len(x),
        ),
        ("Anderson-Darling", ad[0], ad[1], "the same gap, giving more weight to the tails", len(x)),
        ("Jarque-Bera", jb.statistic, jb.pvalue, "skewness and kurtosis together; meant for large samples", len(x)),
        (
            "D'Agostino-Pearson",
            dp.statistic,
            dp.pvalue,
            "skewness and kurtosis together, corrected for sample size",
            len(x),
        ),
    ]
    out = pd.DataFrame(rows, columns=["test", "statistic", "p", "what it looks at", "n used"])
    out.attrs.update(skew=float(st.skew(x)), kurtosis=float(st.kurtosis(x)), n=len(x))
    return out


def f_two_variances(a, b) -> tuple[float, float]:
    """The classic F test: the ratio of two sample variances. Two-sided p-value. Assumes both samples are normal."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    f = float(np.var(a, ddof=1) / np.var(b, ddof=1))
    tail = st.f.sf(f, len(a) - 1, len(b) - 1) if f > 1 else st.f.cdf(f, len(a) - 1, len(b) - 1)
    return f, float(min(1.0, 2 * tail))


def equal_variances(groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Levene, Brown-Forsythe and Bartlett on any number of groups, plus the F test when there are exactly two."""
    values = [np.asarray(g, dtype=float) for g in groups.values()]
    lev, bf, bart = st.levene(*values, center="mean"), st.levene(*values, center="median"), st.bartlett(*values)
    rows = [
        ("Levene", lev.statistic, lev.pvalue, "distances to each group's mean", "tolerates mild non-normality"),
        (
            "Brown-Forsythe",
            bf.statistic,
            bf.pvalue,
            "distances to each group's median",
            "the most robust to skew and heavy tails",
        ),
        ("Bartlett", bart.statistic, bart.pvalue, "the log of the variances", "needs normal data"),
    ]
    if len(values) == 2:
        f, p = f_two_variances(*values)
        rows.append(("F of two variances", f, p, "the ratio of the two variances", "needs normal data"))
    out = pd.DataFrame(rows, columns=["test", "statistic", "p", "compares", "assumption"])
    sds = {name: float(np.std(v, ddof=1)) for name, v in zip(groups, values)}
    out.attrs.update(sd=sds, ratio=max(sds.values()) ** 2 / min(sds.values()) ** 2)
    return out


def one_sample(x, reference: float, sigma: float | None = None) -> Result:
    """Is the mean of `x` different from a reference value? z-test when the population standard deviation `sigma`
    is known, t-test when it has to be estimated from the sample."""
    x = np.asarray(x, dtype=float)
    n, mean, sd = len(x), float(x.mean()), float(x.std(ddof=1))
    skew = float(st.skew(x))
    # the skewness of a mean of n values is the skewness of one value divided by the square root of n
    checks = [
        (
            "the mean is close to normal",
            n >= 30 and abs(skew) / np.sqrt(n) < 0.5,
            f"n = {n:,}; the sales have a skewness of {skew:.2f}, their mean about {skew / np.sqrt(n):.2f}",
        )
    ]
    if sigma is not None:
        se = sigma / np.sqrt(n)
        stat = (mean - reference) / se
        p, half, name = 2 * st.norm.sf(abs(stat)), st.norm.ppf(0.975) * se, "One-sample z-test"
        checks.append(
            (
                "the population standard deviation is known",
                True,
                f"{sigma:,.1f} taken as given, against {sd:,.1f} in the sample",
            )
        )
    else:
        se = sd / np.sqrt(n)
        stat = (mean - reference) / se
        p, half, name = 2 * st.t.sf(abs(stat), n - 1), st.t.ppf(0.975, n - 1) * se, "One-sample t-test"
    d = (mean - reference) / sd
    return Result(
        name,
        float(stat),
        float(p),
        "Cohen's d",
        float(d),
        magnitude(d, "d"),
        assumptions=checks,
        ci=(mean - half, mean + half),
        extra={"mean": mean, "sd": sd, "n": n, "se": float(se)},
    )


def correlations(x, y) -> pd.DataFrame:
    """Pearson, Spearman and Kendall for the same pair of columns."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = ~(np.isnan(x) | np.isnan(y))
    x, y = x[keep], y[keep]
    pe, sp, ke = st.pearsonr(x, y), st.spearmanr(x, y), st.kendalltau(x, y)
    return pd.DataFrame(
        [
            ("Pearson r", pe.statistic, pe.pvalue, "a straight-line relation between the values"),
            ("Spearman rho", sp.statistic, sp.pvalue, "any relation that only goes up (or only down), using ranks"),
            (
                "Kendall tau",
                ke.statistic,
                ke.pvalue,
                "the share of pairs of properties ordered the same way by both columns",
            ),
        ],
        columns=["coefficient", "value", "p", "what it measures"],
    )
