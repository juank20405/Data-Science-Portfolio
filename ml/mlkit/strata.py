"""Stratified 2x2 tables: one treated-versus-control comparison per segment, and how to put them together.

Each table is [[treated responders, treated non-responders], [control responders, control non-responders]].
The functions answer three questions in order:

1. `cmh`: taking the segments into account, is there an effect at all? (Cochran-Mantel-Haenszel)
2. `breslow_day`: is the effect the same in every segment, so that one number can describe it? (Breslow-Day)
3. `standardised_difference`: what is the effect on the whole customer base, in percentage points?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from . import stats


def tables(frame: pd.DataFrame, stratum: str, group: str, outcome: str, treated) -> dict[str, np.ndarray]:
    """One 2x2 table per value of `stratum`, in the order the values first appear in a sorted list."""
    out = {}
    for name, part in frame.groupby(stratum, sort=True):
        is_treated, responded = (part[group] == treated).to_numpy(), part[outcome].to_numpy().astype(bool)
        out[str(name)] = np.array(
            [[np.sum(is_treated & responded), np.sum(is_treated & ~responded)], [np.sum(~is_treated & responded), np.sum(~is_treated & ~responded)]], dtype=float
        )
    return out


def by_stratum(tabs: dict[str, np.ndarray]) -> pd.DataFrame:
    """Response rates, difference, risk ratio and odds ratio of every stratum, with the 95% interval of the odds ratio."""
    rows = []
    for name, tab in tabs.items():
        (a, b), (c, d) = tab
        ratio, lo, hi, risk = stats.odds_ratio(tab)
        rows.append(
            {"stratum": name, "treated": a + b, "control": c + d, "rate treated": a / (a + b), "rate control": c / (c + d), "difference": a / (a + b) - c / (c + d),
             "risk ratio": risk, "odds ratio": ratio, "OR low": lo, "OR high": hi}
        )  # fmt: skip
    return pd.DataFrame(rows).set_index("stratum")


def pooled(tabs: dict[str, np.ndarray]) -> np.ndarray:
    """All strata added into a single 2x2 table: what an analysis that ignores the segments would use."""
    return np.sum(list(tabs.values()), axis=0)


def common_odds_ratio(tabs: dict[str, np.ndarray]) -> tuple[float, float, float]:
    """Mantel-Haenszel estimate of one odds ratio shared by all strata, with the Robins-Breslow-Greenland interval."""
    stack = np.array(list(tabs.values()))
    a, b, c, d = stack[:, 0, 0], stack[:, 0, 1], stack[:, 1, 0], stack[:, 1, 1]
    n = a + b + c + d
    r, s = a * d / n, b * c / n
    p, q = (a + d) / n, (b + c) / n
    ratio = r.sum() / s.sum()
    var = (p * r).sum() / (2 * r.sum() ** 2) + (p * s + q * r).sum() / (2 * r.sum() * s.sum()) + (q * s).sum() / (2 * s.sum() ** 2)
    half = 1.96 * np.sqrt(var)
    return float(ratio), float(np.exp(np.log(ratio) - half)), float(np.exp(np.log(ratio) + half))


def common_risk_ratio(tabs: dict[str, np.ndarray]) -> float:
    """Mantel-Haenszel estimate of one risk ratio shared by all strata."""
    stack = np.array(list(tabs.values()))
    a, b, c, d = stack[:, 0, 0], stack[:, 0, 1], stack[:, 1, 0], stack[:, 1, 1]
    n = a + b + c + d
    return float((a * (c + d) / n).sum() / (c * (a + b) / n).sum())


def cmh(tabs: dict[str, np.ndarray]) -> stats.Result:
    """Cochran-Mantel-Haenszel test. Null hypothesis: inside every stratum, treated and control respond alike.

    In each stratum it compares the treated responders seen with those expected if the treatment did nothing, adds
    the gaps over the strata, and divides by their variance. One degree of freedom; no continuity correction.
    """
    stack = np.array(list(tabs.values()))
    a, b, c, d = stack[:, 0, 0], stack[:, 0, 1], stack[:, 1, 0], stack[:, 1, 1]
    n = a + b + c + d
    expected = (a + b) * (a + c) / n
    variance = (a + b) * (c + d) * (a + c) * (b + d) / (n**2 * (n - 1))
    chi2 = float((a - expected).sum() ** 2 / variance.sum())
    p = float(st.chi2.sf(chi2, 1))
    ratio, lo, hi = common_odds_ratio(tabs)
    # Mantel-Fleiss rule of thumb: the test's chi-square approximation needs room between the total and its limits
    low_limit, high_limit = np.maximum(0, (a + b) - (b + d)).sum(), np.minimum(a + b, a + c).sum()
    room = float(min(expected.sum() - low_limit, high_limit - expected.sum()))
    homogeneity = breslow_day(tabs)
    size = stats.magnitude(np.log(ratio) / 1.81, "d")  # log odds ratio / 1.81 is close to Cohen's d (Chinn, 2000)
    return stats.Result(
        "Cochran-Mantel-Haenszel test", chi2, p, "common odds ratio", ratio, size, ci=(lo, hi),
        assumptions=[("each customer counted once, in one stratum", True, f"{len(tabs)} strata, {int(n.sum()):,} customers"),
                     ("enough responders for the chi-square approximation (Mantel-Fleiss: at least 5)", room >= 5, f"room of {room:,.0f}"),
                     ("the odds ratio is the same in every stratum (needed to read ONE odds ratio, not for the test)", homogeneity.p >= stats.ALPHA,
                      f"Breslow-Day p {stats.fmt_p(homogeneity.p)}")],
        extra={"expected": expected, "variance": variance, "risk ratio": common_risk_ratio(tabs), "homogeneity p": homogeneity.p},
    )  # fmt: skip


def breslow_day(tabs: dict[str, np.ndarray], tarone: bool = True) -> stats.Result:
    """Breslow-Day test. Null hypothesis: the odds ratio is the same in every stratum.

    For each stratum it finds how many treated responders there would be if the odds ratio were exactly the common
    one (keeping the stratum's totals), and compares with those seen. Tarone's correction makes the statistic
    follow its chi-square distribution exactly when the common odds ratio is the Mantel-Haenszel estimate.
    """
    psi = common_odds_ratio(tabs)[0]
    stack = np.array(list(tabs.values()))
    a = stack[:, 0, 0]
    row1, row2, col1 = stack[:, 0].sum(1), stack[:, 1].sum(1), stack[:, :, 0].sum(1)
    # expected count A solves A (row2 - col1 + A) = psi (row1 - A) (col1 - A): a quadratic, take the root inside the table
    qa, qb, qc = 1 - psi, row2 - col1 + psi * (row1 + col1), -psi * row1 * col1
    root = np.sqrt(qb**2 - 4 * qa * qc)
    fitted = np.where(np.isclose(qa, 0), -qc / qb, (-qb + root) / (2 * qa))
    variance = 1 / (1 / fitted + 1 / (row1 - fitted) + 1 / (col1 - fitted) + 1 / (row2 - col1 + fitted))
    chi2 = float(((a - fitted) ** 2 / variance).sum())
    if tarone:
        chi2 -= float((a - fitted).sum() ** 2 / variance.sum())
    dof = len(tabs) - 1
    p = float(st.chi2.sf(chi2, dof))
    log_or = np.log([stats.odds_ratio(tab)[0] for tab in tabs.values()])
    spread = float(np.exp(log_or.max() - log_or.min()))
    smallest = float(np.minimum.reduce([fitted, row1 - fitted, col1 - fitted, row2 - col1 + fitted]).min())
    size = "negligible" if spread < 1.1 else "small" if spread < 1.3 else "medium" if spread < 1.7 else "large"
    return stats.Result(
        "Breslow-Day test" + (" (Tarone's correction)" if tarone else ""), chi2, p, "largest / smallest odds ratio", spread, size,
        assumptions=[("each customer counted once, in one stratum", True, f"{len(tabs)} strata"),
                     ("every expected count is at least 5", smallest >= 5, f"smallest is {smallest:,.0f}")],
        extra={"dof": dof, "fitted": fitted, "common": psi},
    )  # fmt: skip


def standardised_difference(tabs: dict[str, np.ndarray]) -> tuple[float, float, float, float]:
    """Effect on the whole base, in rate difference: each stratum's difference weighted by the stratum's share of customers.

    Returns (difference, low, high, standard error). This is the number to use when the effect differs by stratum:
    it says what would change if everybody were treated instead of nobody.
    """
    stack = np.array(list(tabs.values()))
    a, b, c, d = stack[:, 0, 0], stack[:, 0, 1], stack[:, 1, 0], stack[:, 1, 1]
    n1, n0 = a + b, c + d
    weight = (n1 + n0) / (n1 + n0).sum()
    p1, p0 = a / n1, c / n0
    diff = float((weight * (p1 - p0)).sum())
    se = float(np.sqrt((weight**2 * (p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)).sum()))
    return diff, diff - 1.96 * se, diff + 1.96 * se, se
