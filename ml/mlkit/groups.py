"""Comparing three or more groups: the overall tests, the tests that say which pairs differ, and their assumptions.

One question, several tests, because each needs something different from the data:

- one-way ANOVA compares means and needs every group to have the same variance;
- Welch's ANOVA compares means without that requirement;
- Kruskal-Wallis compares ranks and needs neither normal data nor equal variances;
- MANOVA compares several outcomes at once and needs equal covariance matrices (Box's M) and
  multivariate normality (Henze-Zirkler).

An overall test only says "at least one group differs". The post hoc tests say which pairs: Tukey HSD (equal
variances), Games-Howell (unequal variances), Scheffé (the most cautious, valid for any contrast) and Dunn (ranks).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import ALPHA, Result, fmt_p


def eta_magnitude(value: float) -> str:
    """Name a share of variance explained (Cohen, 1988): under 1% negligible, 1-6% small, 6-14% medium, above large."""
    v = abs(value)
    return "negligible" if v < 0.01 else "small" if v < 0.06 else "medium" if v < 0.14 else "large"


def _arrays(groups: dict[str, np.ndarray]) -> list[np.ndarray]:
    return [np.asarray(g, dtype=float) for g in groups.values()]


def _sums_of_squares(values: list[np.ndarray]) -> tuple[float, float, int, int]:
    grand = np.concatenate(values).mean()
    between = sum(len(v) * (v.mean() - grand) ** 2 for v in values)
    within = sum(((v - v.mean()) ** 2).sum() for v in values)
    return float(between), float(within), len(values) - 1, sum(len(v) for v in values) - len(values)


def eta_squared(groups: dict[str, np.ndarray]) -> tuple[float, float]:
    """Eta squared (share of the variance that lies between the groups) and omega squared (the same, less optimistic)."""
    between, within, df_b, df_w = _sums_of_squares(_arrays(groups))
    ms_within = within / df_w
    return between / (between + within), (between - df_b * ms_within) / (between + within + ms_within)


def _mean_is_normal(values: list[np.ndarray]) -> tuple[bool, str]:
    """A test of means needs each group *mean* to be roughly normal: true for large groups unless the skew is extreme."""
    ok = all(len(v) >= 30 and abs(st.skew(v)) < 2 * np.sqrt(len(v) / 30) for v in values)
    return (
        ok,
        f"smallest group {min(len(v) for v in values):,}, largest skewness {max(abs(st.skew(v)) for v in values):.2f}",
    )


def _same_variance(values: list[np.ndarray]) -> tuple[bool, str]:
    lev = st.levene(*values, center="median")
    variances = [np.var(v, ddof=1) for v in values]
    return (
        bool(lev.pvalue >= ALPHA),
        f"Brown-Forsythe p {fmt_p(lev.pvalue)}, largest variance {max(variances) / min(variances):.1f} times the smallest",
    )


# ------------------------------------------------------------------------------------------------ overall tests
def anova(groups: dict[str, np.ndarray]) -> Result:
    """One-way ANOVA: are the means of the groups equal? F = variance between groups / variance within groups."""
    values = _arrays(groups)
    between, within, df_b, df_w = _sums_of_squares(values)
    f = (between / df_b) / (within / df_w)
    eta, omega = eta_squared(groups)
    normal, same = _mean_is_normal(values), _same_variance(values)
    return Result(
        "One-way ANOVA",
        float(f),
        float(st.f.sf(f, df_b, df_w)),
        "eta squared",
        eta,
        eta_magnitude(eta),
        assumptions=[
            ("group means are close to normal", *normal),
            ("the groups have the same variance", *same),
            ("observations are independent", True, "one row per member"),
        ],
        extra={"df": (df_b, df_w), "omega_squared": omega, "ms_within": within / df_w},
    )


def welch_anova(groups: dict[str, np.ndarray]) -> Result:
    """Welch's ANOVA: the same question as ANOVA, with each group weighted by its own variance."""
    values = _arrays(groups)
    k = len(values)
    n = np.array([len(v) for v in values])
    mean, var = np.array([v.mean() for v in values]), np.array([v.var(ddof=1) for v in values])
    w = n / var
    grand = (w * mean).sum() / w.sum()
    lack = (((1 - w / w.sum()) ** 2) / (n - 1)).sum()
    f = ((w * (mean - grand) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k**2 - 1) * lack)
    df2 = (k**2 - 1) / (3 * lack)
    eta, _ = eta_squared(groups)
    return Result(
        "Welch's ANOVA",
        float(f),
        float(st.f.sf(f, k - 1, df2)),
        "eta squared",
        eta,
        eta_magnitude(eta),
        assumptions=[
            ("group means are close to normal", *_mean_is_normal(values)),
            ("observations are independent", True, "one row per member"),
        ],
        extra={"df": (k - 1, float(df2))},
    )


def kruskal_wallis(groups: dict[str, np.ndarray]) -> Result:
    """Kruskal-Wallis: do the groups tend to have larger or smaller values? Works on ranks. Effect size: epsilon squared."""
    values = _arrays(groups)
    h, p = st.kruskal(*values)
    n = sum(len(v) for v in values)
    eps = float(h / (n - 1))
    return Result(
        "Kruskal-Wallis test",
        float(h),
        float(p),
        "epsilon squared",
        eps,
        eta_magnitude(eps),
        assumptions=[
            ("observations are independent", True, "one row per member"),
            ("values can be ranked", True, "numeric"),
        ],
        extra={"df": len(values) - 1},
    )


# ----------------------------------------------------------------------------------------------- which pairs differ
def _pairs(groups: dict[str, np.ndarray]):
    names, values = list(groups), _arrays(groups)
    for i, j in combinations(range(len(names)), 2):
        yield f"{names[i]} vs {names[j]}", values[i], values[j]


def _table(rows: list[tuple]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=["pair", "difference", "lower", "upper", "p"])
    out["differs"] = out["p"] < ALPHA
    return out


def tukey_hsd(groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Tukey's honestly significant difference (Tukey-Kramer for unequal sizes). Assumes one common variance."""
    values = _arrays(groups)
    _, within, _, df = _sums_of_squares(values)
    k, mse = len(values), within / df
    crit = st.studentized_range.ppf(1 - ALPHA, k, df)
    rows = []
    for pair, a, b in _pairs(groups):
        diff, se = a.mean() - b.mean(), np.sqrt(mse / 2 * (1 / len(a) + 1 / len(b)))
        rows.append((pair, diff, diff - crit * se, diff + crit * se, float(st.studentized_range.sf(abs(diff) / se, k, df))))
    return _table(rows)


def games_howell(groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Games-Howell: Tukey's idea with each pair's own variances and degrees of freedom. For unequal variances."""
    k = len(groups)
    rows = []
    for pair, a, b in _pairs(groups):
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        diff, se = a.mean() - b.mean(), np.sqrt((va + vb) / 2)
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        crit = st.studentized_range.ppf(1 - ALPHA, k, df)
        rows.append((pair, diff, diff - crit * se, diff + crit * se, float(st.studentized_range.sf(abs(diff) / se, k, df))))
    return _table(rows)


def scheffe(groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Scheffé: valid for every possible contrast between groups, so it is the most cautious for simple pairs."""
    values = _arrays(groups)
    _, within, df_b, df_w = _sums_of_squares(values)
    mse = within / df_w
    crit = np.sqrt(df_b * st.f.ppf(1 - ALPHA, df_b, df_w))
    rows = []
    for pair, a, b in _pairs(groups):
        diff, se = a.mean() - b.mean(), np.sqrt(mse * (1 / len(a) + 1 / len(b)))
        rows.append((pair, diff, diff - crit * se, diff + crit * se, float(st.f.sf((diff / se) ** 2 / df_b, df_b, df_w))))
    return _table(rows)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm's step-down correction for several p-values: the smallest is multiplied by m, the next by m - 1, and so on."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(p)
    out[order] = adjusted
    return out


def dunn(groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Dunn's test: pairwise comparison of mean ranks after Kruskal-Wallis, with Holm's correction."""
    names, values = list(groups), _arrays(groups)
    everything = np.concatenate(values)
    ranks, n = st.rankdata(everything), len(everything)
    _, ties = np.unique(everything, return_counts=True)
    spread = n * (n + 1) / 12 - (ties**3 - ties).sum() / (12 * (n - 1))
    edges = np.cumsum([0] + [len(v) for v in values])
    mean_rank = [ranks[edges[i] : edges[i + 1]].mean() for i in range(len(values))]
    rows = []
    for i, j in combinations(range(len(names)), 2):
        z = (mean_rank[i] - mean_rank[j]) / np.sqrt(spread * (1 / len(values[i]) + 1 / len(values[j])))
        rows.append((f"{names[i]} vs {names[j]}", mean_rank[i] - mean_rank[j], z, float(2 * st.norm.sf(abs(z)))))
    out = pd.DataFrame(rows, columns=["pair", "difference in mean rank", "z", "p"])
    out["p (Holm)"] = holm(out["p"].to_numpy())
    out["differs"] = out["p (Holm)"] < ALPHA
    return out


# ------------------------------------------------------------------------------------------- several outcomes at once
def box_m(groups: dict[str, np.ndarray]) -> dict:
    """Box's M: do the groups share one covariance matrix? Chi-square approximation. Very sensitive: the usual bar is p < 0.001."""
    values = [np.asarray(g, dtype=float) for g in groups.values()]
    k, p = len(values), values[0].shape[1]
    n = np.array([len(v) for v in values])
    covs = [np.cov(v, rowvar=False) for v in values]
    pooled = sum((ni - 1) * c for ni, c in zip(n, covs)) / (n.sum() - k)
    m = (n.sum() - k) * np.linalg.slogdet(pooled)[1] - sum((ni - 1) * np.linalg.slogdet(c)[1] for ni, c in zip(n, covs))
    c = ((1 / (n - 1)).sum() - 1 / (n.sum() - k)) * (2 * p**2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))
    chi2, df = m * (1 - c), p * (p + 1) * (k - 1) / 2
    return {"M": float(m), "chi2": float(chi2), "df": float(df), "p": float(st.chi2.sf(chi2, df))}


def henze_zirkler(x: np.ndarray) -> dict:
    """Henze-Zirkler test of multivariate normality (the statistic is compared with a log-normal distribution)."""
    x = np.asarray(x, dtype=float)
    n, p = x.shape
    centred = x - x.mean(0)
    inv = np.linalg.pinv(centred.T @ centred / n)
    gram = centred @ inv @ centred.T
    d_i = np.diag(gram)
    d_ij = d_i[:, None] + d_i[None, :] - 2 * gram  # squared Mahalanobis distance between every two rows
    b2 = (1 / np.sqrt(2) * ((2 * p + 1) * n / 4) ** (1 / (p + 4))) ** 2
    hz = n * (
        np.exp(-b2 / 2 * d_ij).sum() / n**2
        - 2 * (1 + b2) ** (-p / 2) * np.exp(-b2 / (2 * (1 + b2)) * d_i).sum() / n
        + (1 + 2 * b2) ** (-p / 2)
    )
    a, w = 1 + 2 * b2, (1 + b2) * (1 + 3 * b2)
    mu = 1 - a ** (-p / 2) * (1 + p * b2 / a + p * (p + 2) * b2**2 / (2 * a**2))
    var = (
        2 * (1 + 4 * b2) ** (-p / 2)
        + 2 * a ** (-p) * (1 + 2 * p * b2**2 / a**2 + 3 * p * (p + 2) * b2**4 / (4 * a**4))
        - 4 * w ** (-p / 2) * (1 + 3 * p * b2**2 / (2 * w) + p * (p + 2) * b2**4 / (2 * w**2))
    )
    log_mean, log_sd = np.log(np.sqrt(mu**4 / (var + mu**2))), np.sqrt(np.log((var + mu**2) / mu**2))
    return {"hz": float(hz), "p": float(st.lognorm.sf(hz, log_sd, scale=np.exp(log_mean))), "n": n}


def manova(groups: dict[str, np.ndarray], normality_sample: int = 1500, seed: int = 0) -> Result:
    """One-way MANOVA: do the groups differ on several outcomes taken together? Reports Pillai's trace (the most robust
    of the four classic statistics) with its F approximation, and Wilks' lambda next to it."""
    values = [np.asarray(g, dtype=float) for g in groups.values()]
    k, p, n = len(values), values[0].shape[1], sum(len(v) for v in values)
    grand = np.concatenate(values).mean(0)
    hyp = sum(len(v) * np.outer(v.mean(0) - grand, v.mean(0) - grand) for v in values)
    err = sum((v - v.mean(0)).T @ (v - v.mean(0)) for v in values)
    roots = np.clip(np.linalg.eigvals(np.linalg.solve(err, hyp)).real, 0, None)
    pillai, wilks = float((roots / (1 + roots)).sum()), float(np.prod(1 / (1 + roots)))
    q, v = k - 1, n - k
    s, m_, n_ = min(p, q), (abs(p - q) - 1) / 2, (v - p - 1) / 2
    f = (2 * n_ + s + 1) / (2 * m_ + s + 1) * pillai / (s - pillai)
    df1, df2 = s * (2 * m_ + s + 1), s * (2 * n_ + s + 1)
    t = np.sqrt((p**2 * q**2 - 4) / (p**2 + q**2 - 5)) if p**2 + q**2 - 5 > 0 else 1.0
    r, u = v - (p - q + 1) / 2, (p * q - 2) / 4
    wilks_f = (1 - wilks ** (1 / t)) / wilks ** (1 / t) * (r * t - 2 * u) / (p * q)
    box = box_m(groups)
    residuals = np.concatenate([g - g.mean(0) for g in values])
    rng = np.random.default_rng(seed)
    hz = henze_zirkler(residuals[rng.choice(len(residuals), min(normality_sample, len(residuals)), replace=False)])
    effect = pillai / s
    return Result(
        "MANOVA (Pillai's trace)",
        float(f),
        float(st.f.sf(f, df1, df2)),
        "partial eta squared",
        effect,
        eta_magnitude(effect),
        assumptions=[
            (
                "the groups share one covariance matrix",
                box["p"] >= 0.001,
                f"Box's M {box['M']:,.1f}, p {fmt_p(box['p'])}; the bar for this test is 0.001",
            ),
            (
                "the outcomes are jointly normal within groups",
                hz["p"] >= ALPHA,
                f"Henze-Zirkler {hz['hz']:.2f}, p {fmt_p(hz['p'])} on {hz['n']:,} residuals",
            ),
            ("observations are independent", True, "one row per member"),
        ],
        extra={
            "pillai": pillai,
            "wilks": wilks,
            "wilks_f": float(wilks_f),
            "wilks_p": float(st.f.sf(wilks_f, p * q, r * t - 2 * u)),
            "df": (float(df1), float(df2)),
            "box": box,
            "hz": hz,
        },
    )
