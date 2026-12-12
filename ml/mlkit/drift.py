"""Has the data changed? Stability indices and two-sample tests, the same for every project.

PSI (population stability index) compares two distributions of one quantity bucket by bucket:
sum over buckets of (share now - share before) x ln(share now / share before). The usual reading: below 0.10
nothing to see, 0.10 to 0.25 look closer, above 0.25 the population has changed. Applied to the model's score it is
called PSI; applied to each input column it is called CSI (characteristic stability index). Both need no labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

FLOOR = 1e-4      # a bucket that is empty on one side would make the logarithm infinite
WATCH, ALARM = 0.10, 0.25


def _index(before: np.ndarray, now: np.ndarray) -> float:
    before, now = np.clip(before, FLOOR, None), np.clip(now, FLOOR, None)
    return float(((now - before) * np.log(now / before)).sum())


def psi(reference, current, bins: int = 10) -> float:
    """Stability index of a numeric quantity; buckets are the deciles of the reference. Missing values get their own bucket."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(ref[~np.isnan(ref)], np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    share = lambda x: np.append(np.histogram(x[~np.isnan(x)], edges)[0], np.isnan(x).sum()) / len(x)  # noqa: E731
    return _index(share(ref), share(cur))


def psi_categorical(reference, current) -> float:
    """Stability index of a category: one bucket per value seen on either side."""
    ref, cur = pd.Series(reference).astype(str).value_counts(normalize=True), pd.Series(current).astype(str).value_counts(normalize=True)
    keys = ref.index.union(cur.index)
    return _index(ref.reindex(keys, fill_value=0).to_numpy(), cur.reindex(keys, fill_value=0).to_numpy())


def csi(reference: pd.DataFrame, current: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.Series:
    """Characteristic stability index: the PSI of every input column."""
    out = {c: psi(reference[c], current[c]) for c in numeric}
    out.update({c: psi_categorical(reference[c], current[c]) for c in categorical})
    return pd.Series(out, name="CSI")


def level(value: float) -> str:
    return "stable" if value < WATCH else "watch" if value < ALARM else "changed"


def tests(reference: pd.DataFrame, current: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """A test and an effect size per column: two-sample Kolmogorov-Smirnov with Cohen's d for numbers,
    chi-square with Cramér's V for categories. With tens of thousands of rows the p-value is almost always tiny;
    the effect size says whether the change is large enough to matter."""
    rows = []
    for c in numeric:
        a, b = reference[c].dropna().to_numpy(float), current[c].dropna().to_numpy(float)
        ks = st.ks_2samp(a, b)
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        rows.append({"column": c, "test": "Kolmogorov-Smirnov", "statistic": ks.statistic, "p": ks.pvalue, "effect": "Cohen's d",
                     "size": (b.mean() - a.mean()) / pooled if pooled > 0 else 0.0})
    for c in categorical:
        table = pd.concat([reference[c].astype(str).value_counts(), current[c].astype(str).value_counts()], axis=1).fillna(0).to_numpy()
        chi2, p, _, expected = st.chi2_contingency(table)
        rows.append({"column": c, "test": "chi-square", "statistic": chi2, "p": p, "effect": "Cramér's V",
                     "size": np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))), "smallest expected count": expected.min()})
    return pd.DataFrame(rows).set_index("column")
