"""Simulator for ML-02: a digital bank with a card product and a personal-loan product.

Everything is synthetic and generated here from a fixed seed. Nothing comes from an employer or a client.

Two tables, each with a truth table that only the simulator knows:

- **Card transactions** (500,000 over 180 days, about 0.3% fraudulent) between 30,000 accounts and about 2,550 merchants.
  Three kinds of fraud are planted:
  - *stolen card*: bursts of unusual purchases (large for the account, online, new device, at night, abroad);
  - *ring*: twelve rings of complicit accounts and short-lived collusive merchants. Each purchase looks ordinary; the
    pattern only exists in who buys where. Rings replace their merchants every 16 days and their accounts every 12;
  - *takeover with small test amounts*: a new tactic that only appears from day 120, so a model trained before then
    has never seen it (concept drift).
  A fraud is confirmed 14 days after it happens (the chargeback arrives), so recent labels are never available.
- **Loan applications** (40,000 over 12 quarters) with a simulated sensitive attribute (`group`), a column that is a
  proxy for it (`district`), a hidden driver of default (a savings cushion that is not in the data) and a downturn in
  the last four quarters: more defaults, lower incomes, and a column whose definition changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 20261211
# ---- card transactions
N_TX, DAYS, N_ACCOUNTS, N_MERCHANTS = 500_000, 180, 30_000, 2_500
MONTH = 30  # days; months 1-4 train, month 5 validation, month 6 test
LABEL_DELAY = 14  # days until a fraud is confirmed
COST_FALSE_BLOCK = 12.0  # dollars lost when a good purchase is blocked: the call, the retry, the goodwill
N_RINGS, RING_MERCHANTS, MERCHANT_LIFE, MULES_PER_RING, MULE_LIFE = 12, 4, 16, 14, 12
TAKEOVER_FROM = 120  # first day of the new tactic
CATEGORIES = {  # name: (typical amount, share bought online, how attractive to a card thief)
    "groceries": (45, 0.08, 0.3),
    "restaurants": (30, 0.05, 0.3),
    "fuel": (40, 0.0, 0.3),
    "clothing": (70, 0.45, 1.0),
    "electronics": (180, 0.60, 4.0),
    "travel": (320, 0.70, 3.0),
    "digital goods": (15, 0.98, 3.0),
    "home": (90, 0.35, 0.8),
    "health": (40, 0.15, 0.3),
    "entertainment": (35, 0.50, 1.0),
    "jewellery": (260, 0.30, 4.0),
    "services": (60, 0.40, 0.8),
}
CATEGORY_SHARE = [0.20, 0.16, 0.09, 0.09, 0.05, 0.03, 0.08, 0.08, 0.07, 0.07, 0.02, 0.06]
# ---- loans
N_APPLICATIONS, QUARTERS, DRIFT_FROM = 40_000, 12, 9  # quarters 9-12 are the downturn
LGD, MARGIN_RATE, AVERAGE_BALANCE = (
    0.60,
    0.07,
    0.55,
)  # loss given default; yearly net margin; average balance as a share of the loan
PD_WEIGHTS = {  # the planted log-odds of default (the truth every model is checked against)
    "intercept": -3.25,
    "debt_to_income (per 0.1)": 0.30,
    "utilisation above 60% (per 0.1)": 0.45,
    "one past delinquency": 0.70,
    "two or more past delinquencies": 1.25,
    "credit history under 2 years": 0.55,
    "log income (per unit)": -0.50,
    "employed under 1 year": 0.40,
    "three or more inquiries": 0.45,
    "60-month term": 0.30,
    "savings cushion (hidden)": -0.70,
    "downturn (quarters 9-12)": 0.45,
}
TX_DICTIONARY = {
    "tx_id": "transaction number, in time order",
    "time": "days since the start, with decimals (0 to 180)",
    "account": "account id",
    "merchant": "merchant id",
    "category": "merchant category (2% unknown)",
    "amount": "dollars",
    "channel": "online, chip or contactless",
    "foreign": "1 if made abroad",
    "new_device": "1 if the online purchase came from a device never seen on the account",
    "device_age_days": "days the device has been known (online only; empty for card-present purchases)",
    "account_age_days": "age of the account on the day of the purchase",
    "is_fraud": "1 if later confirmed as fraud (known 14 days later)",
}
LOAN_DICTIONARY = {
    "quarter": "quarter of the application (1 to 12)",
    "income": "yearly income, dollars",
    "employment_years": "years in the current job",
    "debt_to_income": "monthly debt payments / monthly income",
    "credit_history_months": "months since the first credit line",
    "past_delinquencies": "payments 30+ days late in the last 2 years",
    "utilisation": "share of revolving credit in use",
    "inquiries_6m": "credit inquiries in the last 6 months",
    "home": "rent, mortgage or own",
    "loan_amount": "dollars requested",
    "term_months": "24, 36 or 60",
    "district": "central, suburban or outer (a proxy for the sensitive attribute)",
    "group": "simulated sensitive attribute, A or B: never given to a model",
    "default": "1 if the loan went 90+ days past due",
}


@dataclass
class Bank:
    transactions: pd.DataFrame
    tx_truth: pd.DataFrame  # fraud_type, ring, per transaction
    merchants: pd.DataFrame  # category, opened, closed, collusive, ring
    accounts: pd.DataFrame
    applications: pd.DataFrame
    loan_truth: pd.DataFrame  # true PD, hidden cushion, realised LGD and EAD


def _time_of_day(rng: np.random.Generator, n: int, online: np.ndarray) -> np.ndarray:
    hour = np.where(online, rng.normal(17, 4.5, n), rng.normal(13.5, 3.8, n)) % 24
    return hour / 24


def _legit(rng: np.random.Generator, n: int, acc: pd.DataFrame, mer: pd.DataFrame, favourites: np.ndarray) -> pd.DataFrame:
    a = rng.choice(len(acc), n, p=acc["activity"] / acc["activity"].sum())
    general = rng.choice(len(mer), n, p=mer["popularity"] / mer["popularity"].sum())
    slot = np.minimum(rng.geometric(0.35, n) - 1, 7)  # favourite merchants: the first is used most
    m = np.where(rng.uniform(size=n) < 0.6, favourites[a, slot], general)
    opened, closed = mer["opened"].to_numpy()[m], mer["closed"].to_numpy()[m]
    day = np.floor(opened + rng.uniform(size=n) * (closed - opened))
    cat = mer["category"].to_numpy()[m]
    typical = np.array([CATEGORIES[c][0] for c in cat])
    online = rng.uniform(size=n) < np.clip(
        mer["online_share"].to_numpy()[m] * (0.6 + 0.8 * acc["online_share"].to_numpy()[a]), 0, 1
    )
    amount = typical * acc["spend"].to_numpy()[a] * np.exp(rng.normal(0, 0.55, n))
    foreign = rng.uniform(size=n) < np.where(acc["traveller"].to_numpy()[a], 0.25, 0.008)
    new_device = online & (rng.uniform(size=n) < 0.04)
    return pd.DataFrame(
        {
            "time": day + _time_of_day(rng, n, online),
            "account": a,
            "merchant": m,
            "amount": amount,
            "online": online,
            "foreign": foreign,
            "new_device": new_device,
            "fraud_type": "legit",
            "ring": -1,
        }
    )


def _stolen(rng: np.random.Generator, acc: pd.DataFrame, mer: pd.DataFrame, bursts: int = 235) -> pd.DataFrame:
    rows = []
    risk = (
        mer["popularity"] * mer["category"].map(lambda c: CATEGORIES[c][2]) * (mer["closed"] >= DAYS) * (mer["opened"] <= 0)
    )
    for _ in range(bursts):
        a, size = int(rng.integers(len(acc))), int(rng.integers(2, 6))
        start = rng.integers(0, DAYS) + (rng.uniform(0, 6) if rng.uniform() < 0.45 else rng.uniform(6, 24)) / 24
        times = start + np.cumsum(rng.exponential(20 / 1440, size))
        m = rng.choice(len(mer), size, p=risk / risk.sum())
        typical = np.array([CATEGORIES[c][0] for c in mer["category"].to_numpy()[m]])
        online = rng.uniform(size=size) < 0.85
        rows.append(
            pd.DataFrame(
                {
                    "time": times,
                    "account": a,
                    "merchant": m,
                    "amount": typical * acc["spend"].iloc[a] * np.exp(rng.normal(1.0, 0.6, size)),
                    "online": online,
                    "foreign": rng.uniform(size=size) < 0.35,
                    "new_device": online & (rng.uniform(size=size) < 0.8),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).assign(fraud_type="stolen card", ring=-1)


def _takeover(rng: np.random.Generator, acc: pd.DataFrame, mer: pd.DataFrame, bursts: int = 34) -> pd.DataFrame:
    rows = []
    digital = np.flatnonzero((mer["category"] == "digital goods") & (mer["opened"] <= 0) & (mer["closed"] >= DAYS))
    weight = mer["popularity"].to_numpy()[digital]
    for _ in range(bursts):
        a, size = int(rng.integers(len(acc))), int(rng.integers(3, 7))
        times = rng.uniform(TAKEOVER_FROM, DAYS - 0.1) + np.cumsum(rng.exponential(2 / 1440, size))
        rows.append(
            pd.DataFrame(
                {
                    "time": times,
                    "account": a,
                    "merchant": rng.choice(digital, size, p=weight / weight.sum()),
                    "amount": rng.uniform(1, 15, size),
                    "online": True,
                    "foreign": False,
                    "new_device": rng.uniform(size=size) < 0.6,
                }
            )
        )
    return pd.concat(rows, ignore_index=True).assign(fraud_type="takeover", ring=-1)


def _rings(rng: np.random.Generator, acc: pd.DataFrame, mer: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Twelve rings. Returns their purchases and the collusive merchants to append to the merchant table."""
    young = np.where(acc["age_days"] < 150, 6.0, 1.0)
    starts = np.linspace(2, 150, N_RINGS) + rng.uniform(-2, 2, N_RINGS)
    rows, shops, next_id = [], [], len(mer)
    for r, start in enumerate(starts):
        cats = rng.choice(["services", "clothing", "home", "electronics", "entertainment"], RING_MERCHANTS)
        ids = np.arange(next_id, next_id + RING_MERCHANTS)
        next_id += RING_MERCHANTS
        opened = start + MERCHANT_LIFE * np.arange(RING_MERCHANTS)
        shops.append(
            pd.DataFrame(
                {
                    "category": cats,
                    "popularity": np.where(opened < DAYS - 1, rng.uniform(0.02, 0.06, RING_MERCHANTS), 0.0),
                    "online_share": 0.3,
                    "opened": np.floor(opened),
                    "closed": np.maximum(np.minimum(np.floor(opened) + MERCHANT_LIFE + 3, DAYS), np.floor(opened) + 1),
                    "collusive": True,
                    "ring": r,
                },
                index=ids,
            )
        )
        mules = rng.choice(len(acc), MULES_PER_RING, replace=False, p=young / young.sum())
        for a in mules:
            first = start + rng.uniform(0, MERCHANT_LIFE * RING_MERCHANTS - MULE_LIFE)
            times = np.sort(first + rng.uniform(0, MULE_LIFE, int(rng.integers(3, 6))))
            times = times[times < DAYS - 0.01]
            which = np.minimum(((times - start) // MERCHANT_LIFE).astype(int), RING_MERCHANTS - 1)
            typical = np.array([CATEGORIES[c][0] for c in cats[which]])
            online = rng.uniform(size=len(times)) < 0.3
            rows.append(
                pd.DataFrame(
                    {
                        "time": np.floor(times) + _time_of_day(rng, len(times), online),
                        "account": a,
                        "merchant": ids[which],
                        "amount": typical * np.exp(rng.normal(0.3, 0.4, len(times))),
                        "online": online,
                        "foreign": False,
                        "new_device": online & (rng.uniform(size=len(times)) < 0.04),
                        "ring": r,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True).assign(fraud_type="ring"), pd.concat(shops)


def _transactions(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    acc = pd.DataFrame(
        {
            "spend": np.exp(rng.normal(0, 0.45, N_ACCOUNTS)),
            "activity": rng.gamma(2.0, 1.0, N_ACCOUNTS),
            "age_days": rng.integers(5, 2500, N_ACCOUNTS),
            "traveller": rng.uniform(size=N_ACCOUNTS) < 0.05,
            "online_share": rng.beta(2, 4, N_ACCOUNTS),
        }
    )
    cats = rng.choice(list(CATEGORIES), N_MERCHANTS, p=CATEGORY_SHARE)
    mer = pd.DataFrame(
        {
            "category": cats,
            "popularity": rng.pareto(1.6, N_MERCHANTS) + 0.05,
            "online_share": np.clip(np.array([CATEGORIES[c][1] for c in cats]) + rng.normal(0, 0.1, N_MERCHANTS), 0, 1),
            "opened": np.where(rng.uniform(size=N_MERCHANTS) < 0.85, 0.0, np.floor(rng.uniform(0, 170, N_MERCHANTS))),
            "closed": float(DAYS),
            "collusive": False,
            "ring": -1,
        }
    )
    ring_tx, ring_shops = _rings(rng, acc, mer)
    mer = pd.concat([mer, ring_shops])
    usual = mer["popularity"].to_numpy()[:N_MERCHANTS] * (mer["opened"].to_numpy()[:N_MERCHANTS] <= 0)
    favourites = rng.choice(N_MERCHANTS, (N_ACCOUNTS, 8), p=usual / usual.sum())  # the eight shops each account returns to
    fraud = pd.concat([_stolen(rng, acc, mer), ring_tx, _takeover(rng, acc, mer)], ignore_index=True)
    fraud = fraud[fraud["time"] < DAYS - 1e-4]
    tx = (
        pd.concat([_legit(rng, N_TX - len(fraud), acc, mer, favourites), fraud], ignore_index=True)
        .sort_values("time", kind="stable")
        .reset_index(drop=True)
    )
    n = len(tx)
    online = tx["online"].to_numpy()
    typical_small = tx["amount"].to_numpy() < 60
    channel = np.where(online, "online", np.where(typical_small & (rng.uniform(size=n) < 0.6), "contactless", "chip"))
    device_age = np.where(online, np.where(tx["new_device"], rng.uniform(0, 2, n), rng.exponential(300, n)), np.nan)
    category = mer["category"].to_numpy()[tx["merchant"].to_numpy()].astype(object)
    category[rng.uniform(size=n) < 0.02] = np.nan
    seen = pd.DataFrame(
        {
            "tx_id": np.arange(n),
            "time": tx["time"].round(5),
            "account": tx["account"],
            "merchant": tx["merchant"],
            "category": category,
            "amount": tx["amount"].clip(lower=1).round(2),
            "channel": channel,
            "foreign": tx["foreign"].astype(int),
            "new_device": tx["new_device"].astype(int),
            "device_age_days": np.round(device_age, 1),
            "account_age_days": acc["age_days"].to_numpy()[tx["account"].to_numpy()] + np.floor(tx["time"]).astype(int),
            "is_fraud": (tx["fraud_type"] != "legit").astype(int),
        }
    )
    truth = pd.DataFrame({"fraud_type": tx["fraud_type"], "ring": tx["ring"]})
    return seen, truth, mer.drop(columns="popularity").rename_axis("merchant"), acc.rename_axis("account")


def _loans(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = N_APPLICATIONS
    quarter = np.sort(rng.integers(1, QUARTERS + 1, n))
    late = quarter >= DRIFT_FROM
    group = np.where(rng.uniform(size=n) < 0.30, "B", "A")
    b = group == "B"
    district = np.where(
        b,
        rng.choice(["central", "suburban", "outer"], n, p=[0.15, 0.25, 0.60]),
        rng.choice(["central", "suburban", "outer"], n, p=[0.40, 0.42, 0.18]),
    )
    cushion = (
        rng.normal(0, 1, n) - 0.55 * b - 0.35 * (district == "outer") + 0.2 * (district == "central")
    )  # months of savings, standardised: not in the data
    income = np.exp(rng.normal(10.95, 0.45, n) - 0.12 * b - 0.05 * late)
    employment = np.clip(rng.gamma(2.0, 3.0, n), 0, 40).round(1)
    dti = np.clip(rng.beta(2.2, 5.0, n) + 0.02 * late, 0.01, 0.95).round(3)
    history = np.clip(rng.gamma(2.5, 32, n) - 18 * b, 3, 480).round()
    delinq = np.minimum(rng.poisson(0.28 + 0.10 * (cushion < -0.8), n), 5)
    util = np.clip(rng.beta(2.0, 3.0, n) + 0.05 * late - 0.04 * cushion, 0, 1).round(3)
    inquiries = rng.poisson(1.0, n) + np.where(
        late, rng.poisson(1.5, n), 0
    )  # from quarter 9 the bureau also counts soft checks: more inquiries, same risk
    true_inquiries = inquiries - np.where(
        late, inquiries - rng.binomial(inquiries, 0.4), 0
    )  # the hard inquiries that matter
    home = rng.choice(["rent", "mortgage", "own"], n, p=[0.45, 0.38, 0.17])
    term = rng.choice([24, 36, 60], n, p=[0.25, 0.45, 0.30])
    amount = (np.clip(income * rng.uniform(0.08, 0.45, n), 1500, 60000) / 100).round() * 100
    w = PD_WEIGHTS
    z = (
        w["intercept"]
        + w["debt_to_income (per 0.1)"] * (dti - 0.3) * 10
        + w["utilisation above 60% (per 0.1)"] * np.clip(util - 0.6, 0, None) * 10
        + w["one past delinquency"] * (delinq == 1)
        + w["two or more past delinquencies"] * (delinq >= 2)
        + w["credit history under 2 years"] * (history < 24)
        + w["log income (per unit)"] * (np.log(income) - 10.95)
        + w["employed under 1 year"] * (employment < 1)
        + w["three or more inquiries"] * (true_inquiries >= 3)
        + w["60-month term"] * (term == 60)
        + w["savings cushion (hidden)"] * cushion
        + w["downturn (quarters 9-12)"] * late
    )
    pd_true = 1 / (1 + np.exp(-z))
    default = (rng.uniform(size=n) < pd_true).astype(int)
    seen = pd.DataFrame(
        {
            "quarter": quarter,
            "income": income.round(-2),
            "employment_years": employment,
            "debt_to_income": dti,
            "credit_history_months": history,
            "past_delinquencies": delinq,
            "utilisation": util,
            "inquiries_6m": inquiries,
            "home": home,
            "loan_amount": amount,
            "term_months": term,
            "district": district,
            "group": group,
            "default": default,
        }
    )
    seen.loc[rng.uniform(size=n) < 0.04, "employment_years"] = np.nan  # not stated on the form
    truth = pd.DataFrame(
        {
            "pd": pd_true,
            "cushion": cushion,
            "lgd": np.clip(rng.beta(6, 4, n), 0.05, 1.0),
            "ead": amount * rng.uniform(0.6, 0.95, n),
        }
    )
    return seen, truth


def simulate(seed: int = SEED) -> Bank:
    rng = np.random.default_rng(seed)
    tx, tx_truth, merchants, accounts = _transactions(rng)
    applications, loan_truth = _loans(rng)
    return Bank(tx, tx_truth, merchants, accounts, applications, loan_truth)
