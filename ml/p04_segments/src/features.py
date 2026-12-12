"""From till lines to one row per member, using only what was known at the end of the window."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data_gen import simulate as sim

WINDOW = sim.WINDOW_DAYS
MAX_BASKETS = 150  # a card with more receipts than this in a year is a card kept at the till, not a person
LOGGED = ["visits", "spend", "aov", "lines_per_basket", "units_per_line"]  # long right tails: taken in logs
SHARES = ["promo_share", "weekend_share", "morning_share", "premium_share", "value_share", "margin_rate"]
DEPT_SHARES = [f"share: {d}" for d in sim.DEPARTMENTS if d != "Bakery"]  # the twelve shares add up to 1, so one is left out
MODEL = LOGGED + ["recency"] + SHARES + DEPT_SHARES  # what the segmentation looks at: behaviour only
RFM_GROUPS = ["Champions", "Loyal", "Promising", "At risk", "Hibernating"]


def clean(
    lines: pd.DataFrame, products: pd.DataFrame, max_baskets: int = MAX_BASKETS
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Repair the till file. Returns the purchases (with amount and margin per line), the returns, and what was fixed."""
    out = lines.drop_duplicates(
        ["basket_id", "product_id"]
    ).copy()  # the same product twice on one receipt is a double scan
    doubles = len(lines) - len(out)
    list_price = out["product_id"].map(products.set_index("product_id")["list_price"]).to_numpy()
    no_price = out["unit_price"].isna().to_numpy()
    out["unit_price"] = np.where(no_price, np.round(list_price * np.where(out["on_promo"], 0.8, 1.0), 2), out["unit_price"])
    receipts = out.groupby("member_id")["basket_id"].nunique()
    shared = receipts.index[receipts > max_baskets]
    on_shared = out["member_id"].isin(shared).to_numpy()
    out = out[~on_shared]
    out["amount"] = out["quantity"] * out["unit_price"]
    out["margin"] = (
        out["amount"] - out["quantity"] * out["product_id"].map(products.set_index("product_id")["unit_cost"]).to_numpy()
    )
    returns, purchases = out[out["quantity"] < 0], out[out["quantity"] > 0]
    report = {
        "lines": len(lines),
        "double scans": doubles,
        "prices filled in": int(no_price.sum()),
        "shared cards": [int(c) for c in shared],
        "lines on shared cards": int(on_shared.sum()),
        "return lines": len(returns),
        "purchase lines kept": len(purchases),
    }
    return purchases, returns, report


def member_table(
    purchases: pd.DataFrame, returns: pd.DataFrame, products: pd.DataFrame, since: int = 0, until: int = WINDOW
) -> pd.DataFrame:
    """One row per member who bought between `since` and `until`: how much, how often, when, and what."""
    w = purchases[(purchases["day"] >= since) & (purchases["day"] < until)]
    tier = products["tier"].to_numpy()[w["product_id"].to_numpy()]
    w = w.assign(
        promo=w["amount"] * w["on_promo"], premium=w["amount"] * (tier == "premium"), value=w["amount"] * (tier == "value")
    )
    receipts = w.drop_duplicates("basket_id")
    receipts = receipts.assign(weekend=receipts["day"] % 7 >= 5, morning=receipts["hour"] < 12)
    by_receipt, by_line = receipts.groupby("member_id"), w.groupby("member_id")
    t = pd.DataFrame(
        {
            "visits": by_receipt.size(),
            "recency": until - 1 - by_receipt["day"].max(),
            "first_day": by_receipt["day"].min(),
            "weekend_share": by_receipt["weekend"].mean(),
            "morning_share": by_receipt["morning"].mean(),
        }
    )
    sums = by_line[["amount", "margin", "quantity", "promo", "premium", "value"]].sum()
    back = (
        returns[(returns["day"] >= since) & (returns["day"] < until)]
        .groupby("member_id")[["amount", "margin"]]
        .sum()
        .reindex(t.index)
        .fillna(0.0)
    )
    t["spend"] = (sums["amount"] + back["amount"]).clip(lower=1.0)  # returns carry negative amounts
    t["gross_margin"] = sums["margin"] + back["margin"]
    t["lines"], t["units"] = by_line.size(), sums["quantity"]
    t["aov"], t["lines_per_basket"], t["units_per_line"] = (
        t["spend"] / t["visits"],
        t["lines"] / t["visits"],
        t["units"] / t["lines"],
    )
    for col in ("promo", "premium", "value"):
        t[f"{col}_share"] = sums[col] / sums["amount"]
    t["margin_rate"] = sums["margin"] / sums["amount"]
    dept = (
        pd.crosstab(w["member_id"], w["department"], values=w["amount"], aggfunc="sum")
        .reindex(columns=sim.DEPARTMENTS)
        .fillna(0.0)
    )
    for d in sim.DEPARTMENTS:
        t[f"share: {d}"] = dept[d] / sums["amount"]
    channel = pd.crosstab(receipts["member_id"], receipts["channel"])
    t["preferred_channel"] = channel.idxmax(axis=1)
    t["delivery_share"] = channel["delivery"] / channel.sum(axis=1)
    return t


def outcomes(
    purchases: pd.DataFrame, returns: pd.DataFrame, members: pd.Index, since: int = WINDOW, until: int = sim.DAYS
) -> pd.DataFrame:
    """What each member did AFTER the window: spend, visits and gross margin of the next quarter (zero if they did not come)."""
    w = purchases[(purchases["day"] >= since) & (purchases["day"] < until)]
    back = returns[(returns["day"] >= since) & (returns["day"] < until)].groupby("member_id")[["amount", "margin"]].sum()
    out = (
        pd.DataFrame(
            {
                "next_spend": w.groupby("member_id")["amount"].sum(),
                "next_margin": w.groupby("member_id")["margin"].sum(),
                "next_visits": w.groupby("member_id")["basket_id"].nunique(),
            }
        )
        .reindex(members)
        .fillna(0.0)
    )
    back = back.reindex(members).fillna(0.0)
    out["next_spend"], out["next_margin"] = (out["next_spend"] + back["amount"]).clip(lower=0.0), out["next_margin"] + back[
        "margin"
    ]
    out["came_back"] = out["next_visits"] > 0
    return out


def rfm(table: pd.DataFrame) -> pd.DataFrame:
    """The grid marketing uses today: recency, frequency and monetary value scored 1-5 by fifths, then five named groups."""
    fifth = lambda s, rising=True: pd.qcut(s.rank(method="first", ascending=rising), 5, labels=False) + 1  # noqa: E731
    out = pd.DataFrame(
        {"R": fifth(table["recency"], rising=False), "F": fifth(table["visits"]), "M": fifth(table["spend"])}
    )
    r, f, m = out["R"], out["F"], out["M"]
    out["group"] = np.select(
        [(r >= 4) & (f >= 4) & (m >= 4), (r >= 3) & (f >= 3), r >= 4, f >= 3], RFM_GROUPS[:4], RFM_GROUPS[4]
    )
    return out


def transform(table: pd.DataFrame) -> pd.DataFrame:
    """The columns the segmentation uses, with the long-tailed ones in logs. Scaling comes after, inside the pipeline."""
    out = table[MODEL].copy()
    out[LOGGED] = np.log(out[LOGGED])
    return out


def baskets(
    purchases: pd.DataFrame, n_products: int, since: int = 0, until: int = WINDOW
) -> tuple[np.ndarray, pd.DataFrame]:
    """Receipts x products table of True/False for the period, and one row of facts per receipt (member, day)."""
    w = purchases[(purchases["day"] >= since) & (purchases["day"] < until)]
    code, ids = pd.factorize(w["basket_id"])
    has = np.zeros((len(ids), n_products), dtype=bool)
    has[code, w["product_id"].to_numpy()] = True
    facts = w.drop_duplicates("basket_id").set_index("basket_id").loc[ids, ["member_id", "day"]]
    return has, facts
