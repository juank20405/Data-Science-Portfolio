"""From a churn score to dollars: what a retention contact is worth, and what a contact policy earns.

Uses the simulator's truth (who would leave, who can be persuaded, what each customer is worth), which is
exactly what a real campaign never has. That is the point: here a policy can be scored against the truth.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data_gen.simulate import CONTACT_COST, OFFER_MONTHS


def contact_value(truth: pd.DataFrame, churned: np.ndarray, contact_cost: float = CONTACT_COST, offer_months: float = OFFER_MONTHS,
                  save_scale: float = 1.0, value_scale: float = 1.0) -> np.ndarray:
    """Expected net dollars from contacting each customer.

    A leaver stays with probability `persuadable`; that keeps `value_if_saved` of margin and costs the free months.
    A customer who was staying anyway takes the free months with probability `accepts_anyway`: pure cost.
    Every contact costs agent time.
    """
    offer = offer_months * truth["charge_true"].to_numpy()
    saved = np.clip(save_scale * truth["persuadable"].to_numpy(), 0, 1)
    gain = churned * saved * (value_scale * truth["value_if_saved"].to_numpy() - offer)
    waste = (1 - churned) * truth["accepts_anyway"].to_numpy() * offer
    return gain - waste - contact_cost


def policy_curve(score: np.ndarray, value: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Net dollars earned by contacting the `k` customers with the highest score, for each k in `sizes`."""
    order = np.argsort(-score, kind="stable")
    cumulative = np.concatenate([[0.0], np.cumsum(value[order])])
    return cumulative[np.asarray(sizes, dtype=int)]
