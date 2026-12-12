"""Synthetic subscribers of a video-streaming service, for the retention project.

Nothing here is real. Every customer is drawn from the distributions below, and whether a customer cancels in
the next 90 days is decided by a formula written in this file (`_log_odds`). Because the formula is known,
the notebook can check whether each model and each test recovers it.

The data is made deliberately untidy, the way a real extract is:
* three kinds of missing values (at random, depending on other columns, depending on the missing value itself),
* a few impossible values (account sharing, a misplaced decimal point),
* 15% of customers cancel, so the classes are unbalanced,
* one column, `final_invoice_adjustment`, is written by the billing system AFTER a cancellation: a leak.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20261209
N = 50_000
CHURN_RATE = 0.15
PLAN_PRICE = {"Basic": 8.99, "Standard": 13.99, "Premium": 18.99}
CAC = {"Organic": 18.0, "Referral": 25.0, "Partner bundle": 35.0, "Paid social": 62.0, "TV promo": 80.0}   # cost to acquire one customer
MARGIN = 0.60            # share of the monthly charge that is gross margin
CONTACT_COST = 4.0       # agent time and channel cost of one retention contact
OFFER_MONTHS = 2         # the offer: this many months free
NOISE = ["app_version_minor", "signup_weekday"]      # columns with no effect at all, to see who is fooled by them
LEAK = "final_invoice_adjustment"

DICTIONARY = pd.DataFrame(
    [
        ("tenure_months", "number", "Months since signing up", "before"),
        ("contract", "category", "Monthly or Annual billing commitment", "before"),
        ("plan", "ordered category", "Basic < Standard < Premium", "before"),
        ("monthly_charge", "number", "Amount billed per month, in dollars", "before"),
        ("price_increase_pct", "number", "Price increase applied in the last 90 days: 0, 5 or 10 percent", "before"),
        ("discount_pct", "number", "Promotional discount currently applied: 0, 25 or 50 percent", "before"),
        ("hours_watched_30d", "number", "Hours watched in the last 30 days", "before"),
        ("hours_change_pct", "number", "Change in hours watched against the previous 30 days (0.10 = +10%)", "before"),
        ("days_since_last_login", "number", "Days since the last session", "before"),
        ("support_tickets_90d", "count", "Support tickets opened in the last 90 days", "before"),
        ("payment_failures_6m", "count", "Failed payments in the last 6 months", "before"),
        ("satisfaction_score", "number", "Last survey answer, 1 to 10 (only surveyed customers have one)", "before"),
        ("n_profiles", "count", "Profiles created in the account", "before"),
        ("has_kids_profile", "yes/no", "The account has a kids profile", "before"),
        ("payment_method", "category", "Card, Direct debit, Wallet or Prepaid", "before"),
        ("autopay", "yes/no", "Automatic payment is on", "before"),
        ("acquisition_channel", "category", "How the customer was acquired", "before"),
        ("city", "category (40 levels)", "City of the billing address", "before"),
        ("device_main", "category", "Device used most", "before"),
        ("email_engagement", "ordered category", "Low < Medium < High: how often marketing email is opened", "before"),
        ("age", "number", "Age of the account holder", "before"),
        ("household_income_k", "number", "Self-reported household income, thousands of dollars (optional field)", "before"),
        ("app_version_minor", "number", "Last digit of the app version (pure noise)", "before"),
        ("signup_weekday", "category", "Weekday of signing up (pure noise)", "before"),
        (LEAK, "number", "Refund or adjustment on the final invoice", "AFTER the cancellation"),
        ("churned", "target", "1 if the customer cancelled within 90 days of the scoring date", "the outcome"),
    ],
    columns=["column", "type", "meaning", "recorded"],
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _log_odds(c: dict[str, np.ndarray]) -> pd.DataFrame:
    """The planted truth: each column's contribution to the log-odds of cancelling. Interactions are split evenly."""
    monthly, basic = c["contract"] == "Monthly", c["plan"] == "Basic"
    new_hit = monthly & (c["price_increase_pct"] >= 10) & (c["tenure_months"] < 6)       # a three-way interaction
    promo = (c["discount_pct"] > 0) & (c["tenure_months"] <= 6)                           # promo hunters
    price = 0.07 * c["price_increase_pct"]
    parts = {
        "contract": 1.05 * monthly + 0.30 * new_hit,
        "tenure_months": -0.85 * np.log1p(c["tenure_months"] / 12) + 0.30 * new_hit + 0.125 * promo,
        "hours_watched_30d": -0.55 * np.log1p(c["hours_watched_30d"]) + 0.90 * (c["hours_watched_30d"] < 3),
        "hours_change_pct": -1.10 * c["hours_change_pct"],
        "days_since_last_login": 0.03 * np.minimum(c["days_since_last_login"], 30),
        "support_tickets_90d": 0.22 * c["support_tickets_90d"],
        "payment_failures_6m": 0.55 * np.minimum(c["payment_failures_6m"], 3),
        "price_increase_pct": price * (1 + 0.4 * basic) + 0.30 * new_hit,
        "plan": 0.4 * price * basic,
        "satisfaction_score": -0.20 * (c["satisfaction_score"] - 7),
        "has_kids_profile": -0.35 * c["has_kids_profile"],
        "n_profiles": -0.10 * (c["n_profiles"] - 1),
        "payment_method": 0.45 * (c["payment_method"] == "Prepaid") - 0.20 * (c["payment_method"] == "Direct debit"),
        "acquisition_channel": 0.30 * (c["acquisition_channel"] == "Paid social") + 0.25 * (c["acquisition_channel"] == "Partner bundle")
        - 0.25 * (c["acquisition_channel"] == "Referral"),
        "age": 0.012 * np.abs(c["age"] - 45),
        "discount_pct": 0.125 * promo,
        "city": c["city_effect"],
    }
    return pd.DataFrame(parts)


def simulate(n: int = N, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (observed, truth, contributions).

    observed       what the analyst receives: 25 columns plus the id and the outcome, with gaps and bad values.
    truth          what only the simulator knows: the true probability of cancelling, who can be saved, what each is worth.
    contributions  each column's planted contribution to the log-odds, one row per customer.
    """
    rng = np.random.default_rng(seed)
    pick = lambda options, probs: rng.choice(options, size=n, p=probs)                    # noqa: E731

    channel = pick(list(CAC), [0.34, 0.14, 0.16, 0.24, 0.12])
    age = np.clip(rng.normal(41, 14, n) - 6 * (channel == "Paid social") + 8 * (channel == "TV promo"), 18, 85).round()
    kids = rng.random(n) < 0.42 * _sigmoid((age - 28) / 5) * _sigmoid((58 - age) / 6)
    plan = np.where(rng.random(n) < 0.20 + 0.10 * kids, "Premium", np.where(rng.random(n) < 0.52, "Standard", "Basic"))
    profiles = 1 + rng.binomial(4, np.clip(0.15 + 0.25 * kids + 0.10 * (plan == "Premium"), 0, 1))
    annual = rng.random(n) < 0.24 + 0.14 * (plan != "Basic") + 0.10 * (channel == "Referral") - 0.10 * (channel == "Paid social")
    contract = np.where(annual, "Annual", "Monthly")
    tenure = np.clip(np.ceil(rng.gamma(1.3, 14, n) + 6 * annual), 1, 84)
    pay_method = pick(["Card", "Direct debit", "Wallet", "Prepaid"], [0.52, 0.22, 0.16, 0.10])
    autopay = (rng.random(n) < 0.80) & (pay_method != "Prepaid")
    price_inc = np.where(rng.random(n) < 0.30 + 0.20 * (tenure > 12), np.where(rng.random(n) < 0.45, 10, 5), 0)
    discount = np.where((tenure <= 6) & (rng.random(n) < 0.45), np.where(rng.random(n) < 0.4, 50, 25), 0)
    charge = np.array([PLAN_PRICE[p] for p in plan]) * (1 + price_inc / 100) * (1 - discount / 100) + 3.0 * rng.poisson(0.4, n)

    disengaged = rng.random(n) < 0.18                      # hidden state: the customer is drifting away. Never observed directly.
    hours = rng.lognormal(np.log(22) + 0.25 * kids + 0.15 * (plan == "Premium") - 0.20 * (age > 60), 0.8) * np.where(disengaged, 0.40, 1.0)
    hours = np.minimum(np.where(rng.random(n) < 0.04, rng.uniform(0, 1.5, n), hours), 400).round(1)
    hours_change = rng.normal(0.0, 0.22, n) - 0.30 * disengaged
    days_login = np.clip(rng.exponential(3 + 11 * disengaged + 18 * (hours < 2)), 0, 60).round()
    pay_fail = rng.poisson(0.08 + 0.50 * (pay_method == "Prepaid") + 0.22 * (~autopay))
    tickets = rng.poisson(0.35 + 0.45 * (pay_fail > 0) + 0.30 * (price_inc > 0))
    satisfaction = np.clip(np.round(7.3 - 0.85 * tickets - 1.2 * disengaged - 0.05 * price_inc + rng.normal(0, 1.3, n)), 1, 10)
    email = np.where(rng.random(n) < 0.25 + 0.30 * disengaged, "Low", np.where(rng.random(n) < 0.6, "Medium", "High"))
    device = pick(["TV", "Mobile", "Web", "Console"], [0.45, 0.30, 0.15, 0.10])
    income = rng.lognormal(np.log(62) + 0.18 * (plan == "Premium"), 0.45)
    sizes = 1 / np.arange(1, 41) ** 0.8
    city_id = rng.choice(40, size=n, p=sizes / sizes.sum())
    city_effect = rng.normal(0, 0.22, 40)[city_id]

    clean = dict(contract=contract, plan=plan, tenure_months=tenure, hours_watched_30d=hours, hours_change_pct=hours_change,
                 days_since_last_login=days_login, support_tickets_90d=tickets, payment_failures_6m=pay_fail, price_increase_pct=price_inc,
                 satisfaction_score=satisfaction, has_kids_profile=kids, n_profiles=profiles, payment_method=pay_method,
                 acquisition_channel=channel, age=age, discount_pct=discount, city_effect=city_effect)
    contributions = _log_odds(clean)
    lin = contributions.sum(axis=1).to_numpy()
    lo, hi = -10.0, 10.0                                   # intercept that makes exactly 15% cancel on average
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _sigmoid(mid + lin).mean() < CHURN_RATE else (lo, mid)
    p_true = _sigmoid(lo + lin)
    churned = rng.random(n) < p_true

    # what a retention contact can do. A customer who leaves over price or a failed payment can often be kept;
    # one who has stopped watching mostly cannot.
    persuadable = _sigmoid(-0.9 + 1.2 * (price_inc > 0) + 0.8 * (pay_fail > 0) - 1.4 * disengaged - 0.8 * (hours < 3) + 0.3 * (plan == "Basic"))
    accepts_anyway = 0.25 + 0.20 * (discount > 0)           # a customer who was staying may still take the free months
    months_kept = 6 + 0.25 * np.minimum(tenure, 48) + 4 * annual
    value_if_saved = MARGIN * charge * months_kept
    ltv = MARGIN * charge * np.minimum(3 / p_true, 60)      # expected margin over the customer's remaining life
    truth = pd.DataFrame({"p_true": p_true, "persuadable": persuadable, "accepts_anyway": accepts_anyway, "value_if_saved": value_if_saved,
                          "ltv": ltv, "cac": np.array([CAC[c] for c in channel]), "disengaged": disengaged,
                          "satisfaction_true": satisfaction, "income_true": income, "hours_true": hours, "charge_true": charge})

    # ---- what the analyst actually receives
    leak = np.where(churned, np.where(rng.random(n) < 0.93, np.abs(rng.normal(0.5 * charge, 3)), 0.0),
                    np.where(rng.random(n) < 0.012, rng.uniform(1, 10, n), 0.0)).round(2)
    hours_obs = np.where(rng.random(n) < 0.003, np.minimum(hours * rng.uniform(8, 15, n) + 200, 720), hours)       # account sharing
    charge_obs = np.where(rng.random(n) < 0.001, charge * 10, charge).round(2)                                     # misplaced decimal
    change_obs = np.where(rng.random(n) < 0.03, np.nan, hours_change.round(3))                                     # missing completely at random
    surveyed = rng.random(n) < np.clip(0.25 + 0.45 * (tickets > 0) + 0.25 * (tenure > 12), 0, 0.95)                # missing at random: depends on columns we see
    sat_obs = np.where(surveyed, satisfaction, np.nan)
    income_obs = np.where(rng.random(n) < _sigmoid(-2.2 + 0.03 * (income - 60)), np.nan, income.round(1))          # missing not at random: the rich do not say

    observed = pd.DataFrame({
        "customer_id": np.arange(100_000, 100_000 + n), "tenure_months": tenure.astype(int), "contract": contract, "plan": plan,
        "monthly_charge": charge_obs, "price_increase_pct": price_inc, "discount_pct": discount, "hours_watched_30d": hours_obs,
        "hours_change_pct": change_obs, "days_since_last_login": days_login.astype(int), "support_tickets_90d": tickets,
        "payment_failures_6m": pay_fail, "satisfaction_score": sat_obs, "n_profiles": profiles, "has_kids_profile": kids.astype(int),
        "payment_method": pay_method, "autopay": autopay.astype(int), "acquisition_channel": channel,
        "city": np.char.add("City ", (city_id + 1).astype(str)), "device_main": device, "email_engagement": email, "age": age.astype(int),
        "household_income_k": income_obs, "app_version_minor": rng.integers(0, 10, n),
        "signup_weekday": pick(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], [1 / 7] * 7), LEAK: leak, "churned": churned.astype(int),
    })
    return observed, truth, contributions
