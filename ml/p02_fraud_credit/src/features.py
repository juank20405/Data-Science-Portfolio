"""Features for the card model. Every column uses only what the bank knows at the moment of the purchase:
the purchase itself, the account's earlier purchases, and frauds confirmed at least 14 days before."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRAIN_END, VALID_END = 120, 150  # days: months 1-4 train, month 5 validation, month 6 test (out-of-time)
LABEL_DELAY = 14
TABULAR = [
    "log_amount",
    "amount_vs_usual",
    "hour",
    "night",
    "foreign",
    "new_device",
    "online",
    "contactless",
    "device_age",
    "account_age",
    "count_1h",
    "count_24h",
    "spent_24h",
    "minutes_since_last",
    "purchases_so_far",
    "merchant_risk",
    "category_code",
]
NUMERIC = [c for c in TABULAR if c != "category_code"]  # what a distance-based method can use
LABELS = {
    "log_amount": "amount (log)",
    "amount_vs_usual": "amount against the account's usual",
    "hour": "hour of the day",
    "night": "between midnight and 6",
    "foreign": "made abroad",
    "new_device": "new device",
    "online": "online",
    "contactless": "contactless",
    "device_age": "age of the device",
    "account_age": "age of the account",
    "count_1h": "purchases in the last hour",
    "count_24h": "purchases in the last 24 hours",
    "spent_24h": "dollars in the last 24 hours",
    "minutes_since_last": "minutes since the last purchase",
    "purchases_so_far": "purchases so far",
    "merchant_risk": "confirmed fraud rate of the merchant",
    "category_code": "merchant category",
}


def period(time: pd.Series | np.ndarray) -> np.ndarray:
    return np.where(np.asarray(time) < TRAIN_END, "train", np.where(np.asarray(time) < VALID_END, "validation", "test"))


def build(tx: pd.DataFrame) -> pd.DataFrame:
    """One row of features per transaction, in the order of `tx` (which is in time order)."""
    n = len(tx)
    t, a, m, amount, fraud = (tx[c].to_numpy() for c in ("time", "account", "merchant", "amount", "is_fraud"))
    # --- the account's own past: sort by account then time, so each account is one block
    order = np.lexsort((t, a))
    key, amt = a[order] * 1000.0 + t[order], amount[order]
    position, running = np.arange(n), np.concatenate([[0.0], np.cumsum(amt)])
    first = np.searchsorted(key, a[order] * 1000.0, "left")
    past = position - first
    usual = np.where(past > 0, (running[position] - running[first]) / np.maximum(past, 1), np.nan)
    hour_ago, day_ago = np.searchsorted(key, key - 1 / 24, "left"), np.searchsorted(key, key - 1.0, "left")
    gap = np.where(past > 0, (t[order] - np.roll(t[order], 1)) * 1440, np.nan)
    by_account = pd.DataFrame(
        {
            "amount_vs_usual": np.log(amt / np.where(np.isnan(usual), amt, usual)),
            "count_1h": position - hour_ago,
            "count_24h": position - day_ago,
            "spent_24h": np.log1p(running[position] - running[day_ago]),
            "minutes_since_last": np.log1p(np.where(np.isnan(gap), 60 * 24 * 30, gap)),
            "purchases_so_far": np.log1p(past),
        },
        index=order,
    ).sort_index()
    # --- the merchant's confirmed frauds: only those at least LABEL_DELAY days old
    order_m = np.lexsort((t, m))
    key_m, confirmed = m[order_m] * 1000.0 + t[order_m], np.concatenate([[0.0], np.cumsum(fraud[order_m])])
    start, known = np.searchsorted(key_m, m * 1000.0, "left"), np.searchsorted(key_m, m * 1000.0 + t - LABEL_DELAY, "right")
    known = np.maximum(known, start)
    risk = (confirmed[known] - confirmed[start] + 0.003 * 30) / (known - start + 30)  # shrunk towards the overall rate
    hour = (t % 1) * 24
    out = pd.DataFrame(
        {
            "log_amount": np.log(amount),
            "hour": hour,
            "night": (hour < 6).astype(int),
            "foreign": tx["foreign"].to_numpy(),
            "new_device": tx["new_device"].to_numpy(),
            "online": (tx["channel"] == "online").astype(int).to_numpy(),
            "contactless": (tx["channel"] == "contactless").astype(int).to_numpy(),
            "device_age": np.log1p(tx["device_age_days"].fillna(-0.5).to_numpy() + 0.5),
            "account_age": np.log1p(tx["account_age_days"].to_numpy()),
            "merchant_risk": risk,
            "category_code": tx["category"].astype("category").cat.codes.to_numpy(),
        },
        index=tx.index,
    )
    return pd.concat([out, by_account.set_index(tx.index)], axis=1)[TABULAR]


def todays_rule(tx: pd.DataFrame) -> np.ndarray:
    """The rule the fraud desk uses today: block large purchases that are abroad or at night, and large ones from a new device."""
    hour = (tx["time"].to_numpy() % 1) * 24
    amount = tx["amount"].to_numpy()
    return ((amount > 400) & ((tx["foreign"].to_numpy() == 1) | (hour < 6))) | (
        (amount > 250) & (tx["new_device"].to_numpy() == 1)
    )
