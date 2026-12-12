"""From a purchase price to an investment result: cash flow, cap rate, NPV, IRR, payback and gross margin.

The fund buys a property, rents it for `years` years and sells it. All amounts are per property, in dollars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def invest(price, monthly_rent, repairs, value_now, *, closing: float, vacancy: float, operating: float, appreciation: float,
           years: int, selling: float) -> dict:
    """The money in and out of each purchase.

    outlay: price plus closing costs, paid today. income: net operating income of each year (rent actually collected,
    minus operating costs and repairs). sale: what is left after selling at the end. flows: the three together, one
    column per year from 0 to `years`."""
    price, rent, repairs, value = (np.asarray(a, dtype=float) for a in (price, monthly_rent, repairs, value_now))
    growth = (1 + appreciation) ** np.arange(years)  # rents and repair bills rise with the market
    income = (12 * rent * (1 - vacancy) * (1 - operating) - repairs)[:, None] * growth
    outlay = price * (1 + closing)
    sale = value * (1 + appreciation) ** years * (1 - selling)
    flows = np.column_stack([-outlay, income])
    flows[:, -1] += sale
    return {"outlay": outlay, "income": income, "sale": sale, "flows": flows, "price": price}


def npv(flows: np.ndarray, rate: float) -> np.ndarray:
    """Net present value: every future dollar is shrunk by `rate` per year of waiting, then everything is added up."""
    return (flows / (1 + rate) ** np.arange(flows.shape[1])).sum(axis=1)


def irr(flows: np.ndarray, low: float = -0.9, high: float = 1.5, steps: int = 60) -> np.ndarray:
    """Internal rate of return: the discount rate at which the NPV is exactly zero, found by halving the interval."""
    lo, hi = np.full(len(flows), low), np.full(len(flows), high)
    for _ in range(steps):
        mid = (lo + hi) / 2
        positive = (flows / (1 + mid[:, None]) ** np.arange(flows.shape[1])).sum(axis=1) > 0
        lo, hi = np.where(positive, mid, lo), np.where(positive, hi, mid)
    return (lo + hi) / 2


def kpis(deal: dict, rate: float) -> pd.DataFrame:
    """The six KPIs of chapter 10 for each purchase."""
    first = deal["income"][:, 0]
    return pd.DataFrame(
        {
            "cash flow, year 1": first,
            "cap rate": first / deal["price"],
            "NPV": npv(deal["flows"], rate),
            "IRR": irr(deal["flows"]),
            "payback, years of rent": deal["outlay"] / first,
            "gross margin": (deal["income"].sum(axis=1) + deal["sale"] - deal["outlay"]) / deal["outlay"],
        }
    )
