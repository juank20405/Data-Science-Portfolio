"""Shop-floor arithmetic: how well a line runs (OEE), how well a process fits its tolerance (Cp, Cpk),
whether a defect rate respects a specification (exact binomial test), whether a weekly rate has moved (p-chart),
and whether several inspectors or models are equally often right on the same pieces (Cochran's Q).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import Result, magnitude


def oee(planned_min: float, run_min: float, produced: float, good: float, ideal_cycle_min: float) -> dict:
    """Overall equipment effectiveness = availability x performance x quality: the share of the planned time that made good pieces at full speed."""
    availability = run_min / planned_min  # of the time we planned to run, how much did we run
    performance = ideal_cycle_min * produced / run_min  # while running, how close to the ideal pace
    quality = good / produced  # of what was made, how much was good first time
    return {"availability": availability, "performance": performance, "quality": quality, "OEE": availability * performance * quality}


def capability(x: np.ndarray, low: float, high: float) -> dict:
    """Cp compares the tolerance with the spread of the process; Cpk also penalises a process that is off-centre.

    Both assume a stable process whose values follow a bell curve; the caller checks that before quoting them.
    """
    x = np.asarray(x, dtype=float)
    mean, sigma = float(x.mean()), float(x.std(ddof=1))
    cp = (high - low) / (6 * sigma)
    upper, lower = (high - mean) / (3 * sigma), (mean - low) / (3 * sigma)
    expected = st.norm.sf((high - mean) / sigma) + st.norm.cdf((low - mean) / sigma)
    return {"mean": mean, "sigma": sigma, "Cp": cp, "Cpk": min(upper, lower), "Cpu": upper, "Cpl": lower, "expected_out_ppm": 1e6 * expected, "observed_out_ppm": 1e6 * float(((x < low) | (x > high)).mean()), "n": len(x)}


def cohen_h(p1: float, p0: float) -> float:
    """Effect size for two proportions: the difference after an arcsine transformation, so that 1% vs 2% counts for more than 50% vs 51%."""
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p0)))


def exact_binomial(k: int, n: int, p0: float, alternative: str = "greater") -> Result:
    """Is the true rate above (or below, or different from) p0, given k hits in n independent pieces?

    Exact means the probabilities are summed from the binomial law itself, with no bell-curve approximation, which
    matters when the expected number of hits (n x p0) is small. The interval is Clopper-Pearson.
    """
    test = st.binomtest(int(k), int(n), p0, alternative=alternative)
    lo, hi = test.proportion_ci(0.95, method="exact")
    two_sided = st.binomtest(int(k), int(n), p0).proportion_ci(0.95, method="exact")
    h = cohen_h(k / n, p0)
    expected = n * p0
    checks = [("pieces drawn independently, each either defective or not", True, f"{n:,} pieces, {k:,} defective"),
              ("no approximation needed", True, f"expected defectives under the specification: {expected:.1f}; the normal approximation would want at least 10 here and 10 non-defectives")]
    return Result(f"Exact binomial test ({alternative} than {p0:.1%})", float(k), float(test.pvalue), "Cohen's h", h, magnitude(h, "d"), checks, ci=(float(two_sided.low), float(two_sided.high)),
                  extra={"rate": k / n, "one_sided_ci": (float(lo), float(hi)), "normal_approx_p": float(st.norm.sf((k / n - p0) / np.sqrt(p0 * (1 - p0) / n)))})


def cochran_q(right: np.ndarray, names: list[str] | None = None) -> Result:
    """Cochran's Q: k inspectors (or models) judged the same pieces; each cell says whether that judge was right (1) or wrong (0).

    Null hypothesis: all judges are right equally often. Only the pieces on which the judges disagree carry information.
    Effect size: eta squared of Q (Serlin, Carr and Marascuilo), the share of the disagreement explained by which judge it was.
    """
    right = np.asarray(right, dtype=float)
    n, k = right.shape
    columns, rows = right.sum(0), right.sum(1)
    total = right.sum()
    q = (k - 1) * (k * (columns**2).sum() - total**2) / (k * total - (rows**2).sum())
    p = float(st.chi2.sf(q, k - 1))
    informative = int(((rows > 0) & (rows < k)).sum())
    eta = float(q / (informative * (k - 1))) if informative else 0.0
    checks = [("the same pieces judged by every judge", True, f"{n:,} pieces, {k} judges"),
              ("enough pieces on which the judges disagree", informative * k >= 24, f"{informative:,} pieces with disagreement; the chi-square approximation wants disagreements x judges >= 24")]
    size = "negligible" if eta < 0.01 else "small" if eta < 0.06 else "medium" if eta < 0.14 else "large"
    return Result("Cochran's Q", float(q), p, "eta squared (Q)", eta, size, checks, extra={"right": dict(zip(names or range(k), (columns / n).tolist())), "informative": informative, "df": k - 1})


def p_chart(defective: np.ndarray, checked: np.ndarray, baseline: slice | np.ndarray | None = None) -> pd.DataFrame:
    """Control chart for a proportion: the centre line is the rate of the baseline period, the limits are three standard errors wide for each week's sample size."""
    defective, checked = np.asarray(defective, dtype=float), np.asarray(checked, dtype=float)
    base = slice(None) if baseline is None else baseline
    centre = defective[base].sum() / checked[base].sum()
    sigma = np.sqrt(centre * (1 - centre) / checked)
    rate = defective / checked
    return pd.DataFrame({"rate": rate, "centre": centre, "upper": centre + 3 * sigma, "lower": np.maximum(centre - 3 * sigma, 0), "out": rate > centre + 3 * sigma})
