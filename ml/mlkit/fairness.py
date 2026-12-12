"""Group fairness measures for a yes/no decision, and the test that goes with them."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import Result


def two_proportions(yes_a: int, n_a: int, yes_b: int, n_b: int) -> Result:
    """Two-proportion z-test. Effect size: Cohen's h."""
    pa, pb = yes_a / n_a, yes_b / n_b
    pooled = (yes_a + yes_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (pa - pb) / se
    h = 2 * np.arcsin(np.sqrt(pa)) - 2 * np.arcsin(np.sqrt(pb))
    size = "negligible" if abs(h) < 0.2 else "small" if abs(h) < 0.5 else "medium" if abs(h) < 0.8 else "large"
    half = st.norm.ppf(0.975) * np.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    smallest = min(n_a * pooled, n_a * (1 - pooled), n_b * pooled, n_b * (1 - pooled))
    return Result(
        "Two-proportion z-test",
        float(z),
        float(2 * st.norm.sf(abs(z))),
        "Cohen's h",
        float(h),
        size,
        assumptions=[
            (
                "at least 10 expected yes and no in each group",
                bool(smallest >= 10),
                f"the smallest cell expects {smallest:,.0f}",
            )
        ],
        ci=(pa - pb - half, pa - pb + half),
        extra={"pa": pa, "pb": pb},
    )


def report(approved: np.ndarray, group: np.ndarray, good: np.ndarray, reference: str = "A") -> pd.DataFrame:
    """Approval rate per group (demographic parity) and approval rate among those who would repay (equal opportunity)."""
    frame = pd.DataFrame(
        {"approved": np.asarray(approved, bool), "group": np.asarray(group), "good": np.asarray(good, bool)}
    )
    out = frame.groupby("group").agg(applicants=("approved", "size"), approval_rate=("approved", "mean"))
    out["approval rate among good payers"] = frame[frame["good"]].groupby("group")["approved"].mean()
    out["default rate of those approved"] = 1 - frame[frame["approved"]].groupby("group")["good"].mean()
    out["ratio to the reference group"] = out["approval_rate"] / out.loc[reference, "approval_rate"]
    return out.rename(columns={"approval_rate": "approval rate"})


def summary(approved: np.ndarray, group: np.ndarray, good: np.ndarray, reference: str = "A", other: str = "B") -> dict:
    r = report(approved, group, good, reference)
    return {
        "parity difference": float(r.loc[other, "approval rate"] - r.loc[reference, "approval rate"]),
        "disparate impact ratio": float(r.loc[other, "approval rate"] / r.loc[reference, "approval rate"]),
        "equal opportunity difference": float(
            r.loc[other, "approval rate among good payers"] - r.loc[reference, "approval rate among good payers"]
        ),
    }
