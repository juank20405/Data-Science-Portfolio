"""Auditing a yes/no selection for fairness across groups, when the selection hands out something people want.

`selected` is who the rule picked, `positive` is who really had the outcome the rule is looking for, and `group` is a
sensitive attribute the rule never saw. Three questions, one per column:

- demographic parity: is each group picked at the same rate?
- disparate impact: the same, as a ratio to the most-picked group; below 0.8 is the four-fifths screening rule;
- equal opportunity: among the people who really had the outcome, is each group picked at the same rate (recall)?
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def audit(selected, positive, group, reference: str | None = None) -> pd.DataFrame:
    """One row per group: size, selection rate, its ratio to the reference group (the most selected one by default),
    recall among true positives, false alarm rate among the rest, and precision."""
    f = pd.DataFrame({"selected": np.asarray(selected, bool), "positive": np.asarray(positive, bool), "group": np.asarray(group)}).dropna(subset=["group"])
    g = f.groupby("group", observed=True)
    out = pd.DataFrame({"people": g.size(), "selected": g["selected"].sum(), "selection rate": g["selected"].mean(), "base rate": g["positive"].mean()})
    out["true positives"] = f[f["positive"]].groupby("group", observed=True).size()
    out["recall"] = f[f["positive"]].groupby("group", observed=True)["selected"].mean()
    out["false alarm rate"] = f[~f["positive"]].groupby("group", observed=True)["selected"].mean()
    out["precision"] = f[f["selected"]].groupby("group", observed=True)["positive"].mean()
    ref = reference if reference is not None else out["selection rate"].idxmax()
    out["impact ratio"] = out["selection rate"] / out.loc[ref, "selection rate"]
    out["parity difference"] = out["selection rate"] - out.loc[ref, "selection rate"]
    out["opportunity difference"] = out["recall"] - out.loc[ref, "recall"]
    out.attrs["reference"] = ref
    return out


def gaps(selected, positive, group) -> dict:
    """The three headline numbers for one attribute: the widest parity gap, the lowest impact ratio and the widest recall gap."""
    a = audit(selected, positive, group)
    return {"parity gap": float(a["selection rate"].max() - a["selection rate"].min()), "impact ratio": float(a["selection rate"].min() / a["selection rate"].max()),
            "opportunity gap": float(a["recall"].max() - a["recall"].min())}  # fmt: skip


def bootstrap_gaps(selected, positive, group, cluster, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Intervals for the three numbers by resampling whole clusters (people, when a person appears on several dates)."""
    f = pd.DataFrame({"selected": np.asarray(selected, bool), "positive": np.asarray(positive, bool), "group": np.asarray(group), "cluster": np.asarray(cluster)}).dropna(subset=["group"])
    codes, _ = pd.factorize(f["cluster"])
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    rng = np.random.default_rng(seed)
    sel, pos, grp = f["selected"].to_numpy(), f["positive"].to_numpy(), f["group"].to_numpy()
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, codes.max() + 1, codes.max() + 1)
        rows = np.concatenate([order[starts[c] : starts[c + 1]] for c in pick]) if len(pick) < 5000 else order[np.concatenate([np.arange(starts[c], starts[c + 1]) for c in pick])]
        draws.append(gaps(sel[rows], pos[rows], grp[rows]))
    d = pd.DataFrame(draws)
    point = gaps(sel, pos, grp)
    return pd.DataFrame({"value": point, "low": d.quantile(0.025), "high": d.quantile(0.975)})


def equalising_thresholds(score, positive, group, share: float, what: str = "selection") -> dict:
    """One cut-off per group so that every group gets the same selection rate ('selection') or the same recall ('recall'),
    keeping the total number selected at `share` of everybody. Shown as an option; it uses the attribute to decide."""
    score, positive, group = np.asarray(score, float), np.asarray(positive, bool), np.asarray(group)
    names = [g for g in pd.unique(group) if g == g]
    if what == "selection":
        return {g: float(np.quantile(score[group == g], 1 - share)) for g in names}
    lo, hi = 0.0, 1.0
    for _ in range(40):  # find the common recall that uses up the same number of places
        mid = (lo + hi) / 2
        cuts = {g: float(np.quantile(score[(group == g) & positive], 1 - mid)) for g in names}
        used = sum((score[group == g] >= cuts[g]).sum() for g in names) / np.isin(group, names).sum()
        lo, hi = (mid, hi) if used < share else (lo, mid)
    return cuts
