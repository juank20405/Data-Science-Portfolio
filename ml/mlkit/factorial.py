"""Two factors at once: two-way analysis of variance with interaction, its assumptions and what to do when they fail.

One-way ANOVA asks whether the means of several groups differ. With two ways of grouping the same rows (hotel and
season, say) there are three questions, and they are asked together because the answers depend on each other:

- does the first factor matter, averaged over the second (its main effect)?
- does the second factor matter, averaged over the first?
- does the effect of one depend on the level of the other (the interaction)? If it does, the two "main effects" are
  averages of different stories, and the honest reading is one factor inside each level of the other (simple effects).

The sums of squares are Type III, computed by comparing the full model with the model that lacks one term, with the
factors coded so that each coefficient is a deviation from the unweighted mean (sum-to-zero coding). With the same
number of rows in every cell all the types coincide; with unequal cells Type III tests each term given the other two.

`two_way` returns one `stats.Result` per term with partial eta squared as the effect size, after checking that the
residuals are close to normal, that the cells have the same variance and that one residual does not predict the
next. `robust` repeats the three tests with standard errors that do not need equal variances (HC3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as st

from . import groups
from .stats import ALPHA, Result, fmt_p


def _codes(values: pd.Series) -> tuple[np.ndarray, list]:
    """Sum-to-zero columns for one factor: one per level but the last, which is coded -1 in all of them."""
    levels = list(pd.unique(values))
    position = values.map({level: i for i, level in enumerate(levels)}).to_numpy()
    eye = np.vstack([np.eye(len(levels) - 1), -np.ones(len(levels) - 1)])
    return eye[position], levels


def _design(frame: pd.DataFrame, a: str, b: str) -> tuple[np.ndarray, dict[str, list[int]], list, list]:
    """The model matrix (intercept, A, B, A×B) and which columns belong to each term."""
    xa, levels_a = _codes(frame[a])
    xb, levels_b = _codes(frame[b])
    xab = np.einsum("ij,ik->ijk", xa, xb).reshape(len(frame), -1)
    X = np.column_stack([np.ones(len(frame)), xa, xb, xab])
    ia = list(range(1, 1 + xa.shape[1]))
    ib = list(range(ia[-1] + 1, ia[-1] + 1 + xb.shape[1]))
    iab = list(range(ib[-1] + 1, X.shape[1]))
    return X, {a: ia, b: ib, f"{a} × {b}": iab}, levels_a, levels_b


def _rss(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(((y - X @ beta) ** 2).sum())


def cells(frame: pd.DataFrame, y: str, a: str, b: str) -> pd.DataFrame:
    """Rows, mean and standard deviation of every combination of the two factors."""
    return frame.groupby([a, b], sort=False)[y].agg(n="size", mean="mean", sd="std").reset_index()


def means(frame: pd.DataFrame, y: str, a: str, b: str) -> pd.DataFrame:
    """Mean of each cell as a table (rows: levels of a, columns: levels of b): the numbers behind an interaction plot."""
    return frame.pivot_table(index=a, columns=b, values=y, aggfunc="mean", sort=False)


@dataclass
class TwoWay:
    """A fitted two-way ANOVA: the table, one Result per term, the residuals and the cell statistics."""

    table: pd.DataFrame
    results: dict[str, Result]
    residuals: np.ndarray
    fitted: np.ndarray
    cells: pd.DataFrame
    assumptions: list[tuple[str, bool, str]] = field(default_factory=list)

    @property
    def assumptions_hold(self) -> bool:
        return all(ok for _, ok, _ in self.assumptions)


def _checks(frame: pd.DataFrame, residuals: np.ndarray, a: str, b: str, order: str | None) -> list[tuple[str, bool, str]]:
    """Normal residuals (Shapiro-Wilk), equal variances across cells (Brown-Forsythe), no link between neighbours (lag 1)."""
    sample = residuals if len(residuals) <= 5000 else np.random.default_rng(0).choice(residuals, 5000, replace=False)
    shapiro = st.shapiro(sample)
    skew, kurt = float(st.skew(residuals)), float(st.kurtosis(residuals))
    by_cell = [residuals[idx] for idx in frame.reset_index(drop=True).groupby([a, b], sort=False).indices.values()]
    levene = st.levene(*by_cell, center="median")
    spread = [np.var(v, ddof=1) for v in by_cell]
    out = [
        ("residuals are close to normal", bool(shapiro.pvalue >= ALPHA), f"Shapiro-Wilk p {fmt_p(shapiro.pvalue)}, skewness {skew:.2f}, excess kurtosis {kurt:.2f}"),
        ("the cells have the same variance", bool(levene.pvalue >= ALPHA), f"Brown-Forsythe p {fmt_p(levene.pvalue)}, largest variance {max(spread) / min(spread):.1f} times the smallest"),
    ]
    if order is not None:  # rows of the same unit follow each other in time: does a residual predict the next one?
        local = frame.reset_index(drop=True).assign(_res=residuals).sort_values([a, order])
        pairs = local.assign(_next=local.groupby(a, sort=False)["_res"].shift(-1)).dropna(subset=["_next"])
        r = float(np.corrcoef(pairs["_res"], pairs["_next"])[0, 1])
        z = r * np.sqrt(len(pairs))
        p = float(2 * st.norm.sf(abs(z)))
        out.append(("one row does not predict the next", bool(p >= ALPHA), f"lag-1 correlation of the residuals {r:+.2f}, p {fmt_p(p)}"))
    return out


def two_way(frame: pd.DataFrame, y: str, a: str, b: str, order: str | None = None) -> TwoWay:
    """Two-way ANOVA with interaction (Type III sums of squares). `order` names a time column to check independence."""
    frame = frame.reset_index(drop=True)
    values = frame[y].to_numpy(float)
    X, terms, _, _ = _design(frame, a, b)
    beta, *_ = np.linalg.lstsq(X, values, rcond=None)
    fitted = X @ beta
    residuals = values - fitted
    rss, df_resid = float((residuals**2).sum()), len(values) - X.shape[1]
    ms_resid = rss / df_resid
    total = float(((values - values.mean()) ** 2).sum())
    checks = _checks(frame, residuals, a, b, order)
    rows, results = [], {}
    for name, columns in terms.items():
        keep = [j for j in range(X.shape[1]) if j not in columns]
        ss = _rss(X[:, keep], values) - rss
        df = len(columns)
        f = (ss / df) / ms_resid
        p = float(st.f.sf(f, df, df_resid))
        partial = ss / (ss + rss)
        omega = (ss - df * ms_resid) / (ss + (len(values) - df) * ms_resid)  # partial omega squared: the same share, less optimistic
        rows.append((name, ss, df, ss / df, f, p, ss / total, partial, omega))
        results[name] = Result(
            f"Two-way ANOVA · {name}", float(f), p, "partial eta squared", float(partial), groups.eta_magnitude(partial), assumptions=checks,
            extra={"df": (df, df_resid), "ss": float(ss), "eta_squared": float(ss / total), "omega_squared": float(omega)},
        )  # fmt: skip
    rows.append(("Residual", rss, df_resid, ms_resid, np.nan, np.nan, rss / total, np.nan, np.nan))
    table = pd.DataFrame(rows, columns=["term", "sum of squares", "df", "mean square", "F", "p", "eta squared", "partial eta squared", "partial omega squared"])
    return TwoWay(table, results, residuals, fitted, cells(frame, y, a, b), checks)


def robust(frame: pd.DataFrame, y: str, a: str, b: str) -> dict[str, Result]:
    """The same three questions with heteroscedasticity-consistent (HC3) standard errors: no need for equal variances."""
    frame = frame.reset_index(drop=True)
    values = frame[y].to_numpy(float)
    X, terms, _, _ = _design(frame, a, b)
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ values
    residuals = values - X @ beta
    leverage = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    meat = (X * (residuals / (1 - leverage))[:, None] ** 2).T @ X
    cov = xtx_inv @ meat @ xtx_inv
    df_resid = len(values) - X.shape[1]
    rss = float((residuals**2).sum())
    out = {}
    for name, columns in terms.items():
        b_term = beta[columns]
        wald = float(b_term @ np.linalg.solve(cov[np.ix_(columns, columns)], b_term))
        f = wald / len(columns)
        keep = [j for j in range(X.shape[1]) if j not in columns]
        ss = _rss(X[:, keep], values) - rss
        partial = ss / (ss + rss)
        out[name] = Result(
            f"Robust two-way ANOVA (HC3) · {name}", float(f), float(st.f.sf(f, len(columns), df_resid)), "partial eta squared", float(partial), groups.eta_magnitude(partial),
            assumptions=[("no need for equal variances", True, "each row's own squared residual is used, corrected for its leverage")], extra={"df": (len(columns), df_resid)},
        )  # fmt: skip
    return out


def simple_effects(frame: pd.DataFrame, y: str, within: str, across: str) -> pd.DataFrame:
    """The effect of `across` inside each level of `within` (Welch's ANOVA, which does not need equal variances), Holm-adjusted."""
    rows = []
    for level, part in frame.groupby(within, sort=False):
        data = {str(k): v[y].to_numpy(float) for k, v in part.groupby(across, sort=False)}
        res = groups.welch_anova(data)
        eta, _ = groups.eta_squared(data)
        averages = {k: v.mean() for k, v in data.items()}
        rows.append((level, res.statistic, res.p, eta, groups.eta_magnitude(eta), max(averages, key=averages.get), min(averages, key=averages.get), max(averages.values()) - min(averages.values())))
    out = pd.DataFrame(rows, columns=[within, "Welch F", "p", "eta squared", "size", "highest", "lowest", "gap"])
    out.insert(3, "p (Holm)", groups.holm(out["p"].to_numpy()))
    return out
