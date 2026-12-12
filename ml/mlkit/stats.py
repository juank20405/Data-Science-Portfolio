"""Statistical tests that report what a reader needs: assumptions checked, statistic, p-value, effect size, verdict.

Every function returns a `Result`. `Result.show(...)` prints it as a reading card. The effect size is always
reported next to the p-value, because with tens of thousands of rows almost every p-value is tiny.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as st

from . import story

ALPHA = 0.05
# conventional cut-offs (Cohen, 1988); "small" is not "unimportant", it depends on what the effect costs
_SCALE = {"d": (0.2, 0.5, 0.8), "v": (0.1, 0.3, 0.5), "r": (0.1, 0.3, 0.5)}


def magnitude(value: float, kind: str) -> str:
    """Name an effect size: negligible, small, medium or large."""
    small, medium, large = _SCALE[kind]
    v = abs(value)
    return "negligible" if v < small else "small" if v < medium else "medium" if v < large else "large"


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


@dataclass
class Result:
    """Outcome of one test, with the checks that make it trustworthy."""

    test: str
    statistic: float
    p: float
    effect_name: str
    effect: float
    effect_size: str
    assumptions: list[tuple[str, bool, str]] = field(default_factory=list)
    ci: tuple[float, float] | None = None
    extra: dict = field(default_factory=dict)

    @property
    def significant(self) -> bool:
        return self.p < ALPHA

    @property
    def assumptions_hold(self) -> bool:
        return all(ok for _, ok, _ in self.assumptions)

    def line(self) -> str:
        """One sentence with the numbers."""
        ci = f", 95% interval {self.ci[0]:,.3g} to {self.ci[1]:,.3g}" if self.ci else ""
        return (f"{self.test}: statistic {self.statistic:,.3g}, p {fmt_p(self.p)}, "
                f"{self.effect_name} {self.effect:.3f} ({self.effect_size}){ci}.")

    def checks(self) -> str:
        return " ".join(f"{'✓' if ok else '✗'} {name} ({detail})." for name, ok, detail in self.assumptions)

    def show(self, title: str, why: str, here: str = "", plain: str = "", good: str = "", bad: str = "",
             topics: tuple[str, ...] | list[str] = ()) -> None:
        good = good or "a p-value below 0.05 together with an effect size that is at least small: the difference is real and big enough to act on."
        bad = bad or ("a p-value below 0.05 with a negligible effect (real but irrelevant), a p-value above 0.05 (no evidence of a difference), "
                      "or a failed assumption (the p-value cannot be trusted and another test is needed).")
        story.explain(title, why=why, good=good, bad=bad,
                      here=f"Assumptions: {self.checks() or 'none needed.'} Result: {self.line()} {here}", plain=plain, topics=topics)


# ----------------------------------------------------------------------------------------------- effect sizes
def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    """Difference of means in units of the pooled standard deviation."""
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return float((np.mean(a) - np.mean(b)) / pooled)


def cramers_v(table: pd.DataFrame | np.ndarray) -> float:
    """Strength of association in a contingency table, from 0 (none) to 1 (perfect); bias-corrected (Bergsma, 2013)."""
    obs = np.asarray(table, dtype=float)
    n = obs.sum()
    chi2 = st.chi2_contingency(obs, correction=False)[0]
    r, k = obs.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_corr, k_corr = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(k_corr - 1, r_corr - 1)))


def rank_biserial(u: float, na: int, nb: int) -> float:
    """From the Mann-Whitney U: P(a > b) - P(a < b), between -1 and 1."""
    return float(2 * u / (na * nb) - 1)


def odds_ratio(table: pd.DataFrame | np.ndarray) -> tuple[float, float, float, float]:
    """Odds ratio of a 2x2 table [[a, b], [c, d]] with its 95% interval, and the risk ratio."""
    (a, b), (c, d) = np.asarray(table, dtype=float)
    ratio = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    lo, hi = np.exp(np.log(ratio) - 1.96 * se), np.exp(np.log(ratio) + 1.96 * se)
    risk = (a / (a + b)) / (c / (c + d))
    return float(ratio), float(lo), float(hi), float(risk)


# ----------------------------------------------------------------------------------------------- tests
def chi2_independence(table: pd.DataFrame) -> Result:
    """Are two categorical variables related? Pearson chi-square on their contingency table."""
    chi2, p, dof, expected = st.chi2_contingency(table.to_numpy(), correction=False)
    v = cramers_v(table)
    low = float(expected.min())
    return Result("Chi-square test of independence", float(chi2), float(p), "Cramér's V", v, magnitude(v, "v"),
                  assumptions=[("every expected count is at least 5", low >= 5, f"smallest is {low:,.0f}"),
                               ("each customer counted once", True, "one row per customer")],
                  extra={"dof": int(dof), "expected": expected})


def _normal_enough(x: np.ndarray) -> tuple[bool, str]:
    """A t-test needs the *mean* to be roughly normal: fine for any shape when the group is large and not wildly skewed."""
    skew, n = float(st.skew(x)), len(x)
    ok = n >= 30 and abs(skew) < 2 * np.sqrt(n / 30)        # the larger the group, the more skew the mean tolerates
    return ok, f"n = {n:,}, skewness {skew:.2f}"


def two_means(a: np.ndarray, b: np.ndarray, equal_var: bool) -> Result:
    """Compare two means: Student's t (equal_var=True, pooled variance) or Welch's t (equal_var=False)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    res = st.ttest_ind(a, b, equal_var=equal_var)
    lev = st.levene(a, b, center="median")
    ok_a, det_a = _normal_enough(a)
    ok_b, det_b = _normal_enough(b)
    checks = [("means are close to normal", ok_a and ok_b, f"{det_a}; {det_b}")]
    if equal_var:
        ratio = float(np.var(a, ddof=1) / np.var(b, ddof=1))
        checks.append(("the two groups have the same variance", lev.pvalue >= ALPHA, f"Levene p {fmt_p(lev.pvalue)}, variance ratio {ratio:.2f}"))
    ci = res.confidence_interval(0.95)
    d = cohen_d(a, b)
    return Result("Student's t-test" if equal_var else "Welch's t-test", float(res.statistic), float(res.pvalue), "Cohen's d", d,
                  magnitude(d, "d"), assumptions=checks, ci=(float(ci.low), float(ci.high)),
                  extra={"diff": float(a.mean() - b.mean()), "levene_p": float(lev.pvalue), "df": float(res.df)})


def mann_whitney(a: np.ndarray, b: np.ndarray) -> Result:
    """Does one group tend to have larger values than the other? Uses ranks, so it needs no normality."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    res = st.mannwhitneyu(a, b, alternative="two-sided")
    r = rank_biserial(res.statistic, len(a), len(b))
    return Result("Mann-Whitney U test", float(res.statistic), float(res.pvalue), "rank-biserial r", r, magnitude(r, "r"),
                  assumptions=[("observations are independent", True, "one row per customer"),
                               ("values can be ranked", True, "numeric")],
                  extra={"p_a_greater": float(res.statistic / (len(a) * len(b)))})


def permutation_mean_diff(a: np.ndarray, b: np.ndarray, n_perm: int = 5000, seed: int = 0) -> Result:
    """Difference of means tested by shuffling the group labels: no distribution is assumed."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    both, na = np.concatenate([a, b]), len(a)
    observed = a.mean() - b.mean()
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(both)
        null[i] = perm[:na].mean() - perm[na:].mean()
    p = (np.sum(np.abs(null) >= abs(observed)) + 1) / (n_perm + 1)
    d = cohen_d(a, b)
    return Result("Permutation test (difference of means)", float(observed), float(p), "Cohen's d", d, magnitude(d, "d"),
                  assumptions=[("labels are exchangeable if there is no difference", True, "customers are independent")],
                  extra={"null": null, "n_perm": n_perm})


def bootstrap_ci(stat, *arrays: np.ndarray, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float, np.ndarray]:
    """Percentile bootstrap interval for any statistic of row-aligned arrays: resample rows with replacement, recompute."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[i] = stat(*(arr[idx] for arr in arrays))
    lo, hi = np.percentile(draws, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(lo), float(hi), draws
