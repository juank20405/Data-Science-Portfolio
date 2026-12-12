"""Designing and reading an online experiment: who goes in which arm, how many accounts are needed, and the tests.

The functions follow the order of an experiment. Before: `bucket` assigns accounts to arms, `sample_size`, `mde` and
`power` say what the experiment will be able to see. During: `chi2_gof` checks that the arms have the sizes they
should (sample ratio mismatch). After: `two_proportions` compares a rate between two arms, `dunnett` compares every
variant with the control at once, and `adjust` corrects a family of p-values (Bonferroni, Holm, Benjamini-Hochberg).
Every test returns a `stats.Result`, with its assumptions checked and an effect size next to the p-value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import Result

ALPHA = 0.05


# ------------------------------------------------------------------------------------------------------ assignment
def bucket(ids: np.ndarray, salt: int, arms: int) -> np.ndarray:
    """Arm of each account: a hash of (account id, experiment salt), so it is random-like, stable and needs no storage.

    The same account always lands in the same arm of one experiment, and a different salt reshuffles everybody, so
    two experiments do not share their groups. The mixing function is SplitMix64.
    """
    with np.errstate(over="ignore"):
        x = np.asarray(ids, dtype=np.uint64) + np.uint64(salt) * np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(arms)).astype(int)


# ------------------------------------------------------------------------------------------------- before: the design
def cohen_h(p1: float, p2: float) -> float:
    """Effect size for two proportions: difference of their arcsine-transformed values (0.2 small, 0.5 medium, 0.8 large)."""
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))


def _z(alpha: float, two_sided: bool) -> float:
    return float(st.norm.ppf(1 - alpha / 2 if two_sided else 1 - alpha))


def power(p0: float, p1: float, n: float, alpha: float = ALPHA, two_sided: bool = True) -> float:
    """Chance that a z-test of two proportions with n accounts per arm declares a difference, when the rates are p0 and p1."""
    pooled = (p0 + p1) / 2
    se0 = np.sqrt(2 * pooled * (1 - pooled) / n)  # spread of the difference if there were none
    se1 = np.sqrt(p0 * (1 - p0) / n + p1 * (1 - p1) / n)  # spread of the difference as it is
    z = _z(alpha, two_sided)
    upper = 1 - st.norm.cdf((z * se0 - abs(p1 - p0)) / se1)
    lower = st.norm.cdf((-z * se0 - abs(p1 - p0)) / se1) if two_sided else 0.0
    return float(upper + lower)


def sample_size(p0: float, lift: float, alpha: float = ALPHA, power_target: float = 0.80, two_sided: bool = True) -> int:
    """Accounts needed PER ARM to detect an absolute lift over a base rate p0 with the given power."""
    p1 = p0 + lift
    pooled = (p0 + p1) / 2
    za, zb = _z(alpha, two_sided), float(st.norm.ppf(power_target))
    n = (za * np.sqrt(2 * pooled * (1 - pooled)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2 / lift**2
    return int(np.ceil(n))


def mde(p0: float, n: float, alpha: float = ALPHA, power_target: float = 0.80, two_sided: bool = True) -> float:
    """Minimum detectable effect: the smallest absolute lift that n accounts per arm detect with the given power."""
    low, high = 1e-6, 1 - p0 - 1e-6
    for _ in range(60):  # the power grows with the lift, so the answer is found by halving the interval
        mid = (low + high) / 2
        if power(p0, p0 + mid, n, alpha, two_sided) < power_target:
            low = mid
        else:
            high = mid
    return float(high)


def sample_size_mean(sd: float, lift: float, alpha: float = ALPHA, power_target: float = 0.80) -> int:
    """Accounts needed per arm to detect a difference of means `lift` when the measure has standard deviation `sd`."""
    return int(np.ceil(2 * (sd * (_z(alpha, True) + st.norm.ppf(power_target)) / lift) ** 2))


# ---------------------------------------------------------------------------------------------- during: sanity checks
def chi2_gof(observed: np.ndarray, expected_share: np.ndarray | None = None, name: str = "Chi-square goodness of fit") -> Result:
    """Do the counts follow the planned shares? For an experiment: do the arms have the sizes the split promised?"""
    observed = np.asarray(observed, dtype=float)
    share = np.full(len(observed), 1 / len(observed)) if expected_share is None else np.asarray(expected_share, float)
    expected = observed.sum() * share
    chi2, p = st.chisquare(observed, expected)
    w = float(np.sqrt(chi2 / observed.sum()))  # Cohen's w: 0.1 small, 0.3 medium, 0.5 large
    size = "negligible" if w < 0.1 else "small" if w < 0.3 else "medium" if w < 0.5 else "large"
    return Result(
        name,
        float(chi2),
        float(p),
        "Cohen's w",
        w,
        size,
        assumptions=[
            ("every expected count is at least 5", bool(expected.min() >= 5), f"smallest is {expected.min():,.0f}"),
            ("each account counted once", True, "one row per account"),
        ],
        extra={"expected": expected, "largest gap": float(np.abs(observed / expected - 1).max())},
    )


# -------------------------------------------------------------------------------------------------- after: the tests
def two_proportions(x_control: int, n_control: int, x_variant: int, n_variant: int, name: str = "Two-proportion z-test") -> Result:
    """Is a rate different in the variant? z-test with the pooled rate; the interval is for the difference (variant - control)."""
    p0, p1 = x_control / n_control, x_variant / n_variant
    pooled = (x_control + x_variant) / (n_control + n_variant)
    se0 = np.sqrt(pooled * (1 - pooled) * (1 / n_control + 1 / n_variant))
    z = (p1 - p0) / se0
    p = 2 * st.norm.sf(abs(z))
    se1 = np.sqrt(p0 * (1 - p0) / n_control + p1 * (1 - p1) / n_variant)
    h = cohen_h(p1, p0)
    size = "negligible" if abs(h) < 0.2 else "small" if abs(h) < 0.5 else "medium" if abs(h) < 0.8 else "large"
    smallest = min(x_control, n_control - x_control, x_variant, n_variant - x_variant)
    return Result(
        name,
        float(z),
        float(p),
        "Cohen's h",
        h,
        size,
        assumptions=[
            ("at least 10 accounts with and without the outcome in each arm", bool(smallest >= 10), f"smallest count is {smallest:,.0f}"),
            ("accounts are independent", True, "one row per account, assigned at random"),
        ],
        ci=(float(p1 - p0 - 1.96 * se1), float(p1 - p0 + 1.96 * se1)),
        extra={"control": p0, "variant": p1, "difference": float(p1 - p0), "se": float(se1), "relative": float(p1 / p0 - 1), "risk ratio": float(p1 / p0), "odds ratio": float(p1 / (1 - p1) / (p0 / (1 - p0)))},
    )


def ratio_z(num_a: np.ndarray, den_a: np.ndarray, num_b: np.ndarray, den_b: np.ndarray) -> dict:
    """Compare a ratio of totals (clicks / visits) between two arms when the unit that was randomised is the account.

    Visits of one account are not independent, so the spread is computed over accounts with the delta method:
    var(sum num / sum den) ~ (var(num) - 2 r cov(num, den) + r^2 var(den)) / (n mean(den)^2).
    """

    def one(num, den):
        n, r = len(num), num.sum() / den.sum()
        cov = np.cov(num, den)
        return r, (cov[0, 0] - 2 * r * cov[0, 1] + r * r * cov[1, 1]) / (n * den.mean() ** 2)

    (ra, va), (rb, vb) = one(np.asarray(num_a, float), np.asarray(den_a, float)), one(np.asarray(num_b, float), np.asarray(den_b, float))
    z = (rb - ra) / np.sqrt(va + vb)
    return {"control": float(ra), "variant": float(rb), "difference": float(rb - ra), "se": float(np.sqrt(va + vb)), "z": float(z), "p": float(2 * st.norm.sf(abs(z)))}


def naive_ratio_z(num_a: np.ndarray, den_a: np.ndarray, num_b: np.ndarray, den_b: np.ndarray) -> dict:
    """The same comparison done wrong: every visit treated as an independent trial."""
    xa, na, xb, nb = num_a.sum(), den_a.sum(), num_b.sum(), den_b.sum()
    pooled = (xa + xb) / (na + nb)
    z = (xb / nb - xa / na) / np.sqrt(pooled * (1 - pooled) * (1 / na + 1 / nb))
    return {"z": float(z), "p": float(2 * st.norm.sf(abs(z)))}


def dunnett(groups: dict[str, np.ndarray], control: str, seed: int = 0) -> pd.DataFrame:
    """Every variant against the control, with ONE error rate for the whole family (Dunnett, 1955).

    It uses the fact that all comparisons share the same control: their statistics are correlated, so the correction
    needed is smaller than Bonferroni's. Assumes roughly normal group means and similar variances.
    """
    names = [g for g in groups if g != control]
    result = st.dunnett(*[np.asarray(groups[g], float) for g in names], control=np.asarray(groups[control], float), random_state=seed)
    ci = result.confidence_interval(0.95)
    base = np.asarray(groups[control], float)
    rows = []
    for k, g in enumerate(names):
        x = np.asarray(groups[g], float)
        rows.append({"variant": g, "difference": x.mean() - base.mean(), "low": ci.low[k], "high": ci.high[k], "statistic": result.statistic[k], "p (Dunnett)": result.pvalue[k]})
    table = pd.DataFrame(rows)
    variances = np.array([np.var(np.asarray(v, float), ddof=1) for v in groups.values()])
    table.attrs["variance ratio"] = float(variances.max() / variances.min())
    return table


def adjust(p: np.ndarray, method: str) -> np.ndarray:
    """Adjusted p-values for a family of tests: compare them with alpha as usual.

    bonferroni: p x m. Controls the chance of ANY false positive; the most conservative.
    holm:       the smallest p x m, the next x (m - 1), ... kept increasing. Same guarantee, never less powerful.
    bh:         Benjamini-Hochberg, p x m / rank, kept increasing from the top. Controls the SHARE of false
                positives among the discoveries (false discovery rate), not the chance of having one.
    """
    p = np.asarray(p, dtype=float)
    m, order = len(p), np.argsort(p)
    out = np.empty(m)
    if method == "bonferroni":
        return np.minimum(p * m, 1.0)
    if method == "holm":
        out[order] = np.maximum.accumulate(p[order] * (m - np.arange(m)))
    elif method == "bh":
        out[order] = np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    else:
        raise ValueError(method)
    return np.minimum(out, 1.0)
