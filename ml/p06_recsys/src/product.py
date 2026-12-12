"""Product KPIs computed from the logs: how many accounts use the app, how fast new ones get value, and who pays."""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTH = 28


def activity(sessions: pd.DataFrame, n_users: int, days: int) -> pd.DataFrame:
    """DAU, MAU and stickiness for every day. MAU counts the accounts seen in the 28 days ending that day."""
    seen = np.zeros((n_users, days), dtype=bool)
    seen[sessions["user_id"].to_numpy(), sessions["day"].to_numpy()] = True
    running = np.cumsum(seen, axis=1, dtype=np.int32)
    window = running.copy()
    window[:, MONTH:] -= running[:, :-MONTH]
    out = pd.DataFrame({"day": np.arange(days), "DAU": seen.sum(0), "MAU": (window > 0).sum(0)})
    out["stickiness"] = out["DAU"] / out["MAU"]
    return out


def first_value(users: pd.DataFrame, log: pd.DataFrame, last_day: int, within: int = 7) -> pd.DataFrame:
    """For accounts opened while the log runs: days from opening the account to the first finished title.

    `activated` is True when that happens within `within` days. Only accounts with `within` full days in the log
    are returned, so that late sign-ups do not look inactive for lack of time.
    """
    new = users[(users["signup_day"] >= 0) & (users["signup_day"] <= last_day - within)].copy()
    first = log[log["completed"]].groupby("user_id")["day"].min()
    new["days_to_first_value"] = new["user_id"].map(first) - new["signup_day"]
    new["activated"] = new["days_to_first_value"] <= within
    return new


def mrr(subscriptions: pd.DataFrame, month_ends: list[int]) -> pd.DataFrame:
    """Monthly recurring revenue at each month end, with what moved it: new, cancelled, and the count of paying accounts."""
    rows = []
    for end in month_ends:
        live = (subscriptions["start_day"] <= end) & ((subscriptions["end_day"] < 0) | (subscriptions["end_day"] > end))
        new = subscriptions["start_day"].between(end - MONTH + 1, end)
        gone = subscriptions["end_day"].between(end - MONTH + 1, end)
        rows.append({"month": (end + 1) // MONTH, "paying accounts": int(live.sum()), "MRR": float(subscriptions.loc[live, "monthly_fee"].sum()),
                     "new MRR": float(subscriptions.loc[new, "monthly_fee"].sum()), "churned MRR": float(subscriptions.loc[gone, "monthly_fee"].sum()),
                     "new subscribers": int(new.sum()), "cancellations": int(gone.sum())})  # fmt: skip
    out = pd.DataFrame(rows)
    out["ARR"] = 12 * out["MRR"]
    return out


def paying_on(subscriptions: pd.DataFrame, day: int, n_users: int) -> np.ndarray:
    """Which accounts have a live subscription on a given day."""
    live = subscriptions[(subscriptions["start_day"] <= day) & ((subscriptions["end_day"] < 0) | (subscriptions["end_day"] > day))]
    out = np.zeros(n_users, dtype=bool)
    out[live["user_id"].to_numpy()] = True
    return out
