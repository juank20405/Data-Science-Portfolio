"""Twelve months in production for the churn model of ML-01: the customers it scores, what happens to them, and the service log.

Nothing here is real. Every month a new batch of subscribers comes up for renewal; it is drawn with the simulator of
ML-01 (same columns, same planted truth) and then changed on purpose in three ways a production year changes data:

1. Gradual data drift. Month after month the company raises more prices, buys more customers through paid social,
   more of them watch on a phone and they watch a little less. Who the customers are changes; what makes a customer
   leave does not.
2. One upstream fault. From 10 to 18 May the mobile app reports hours watched in minutes.
3. Abrupt concept drift. On 1 August a competitor launches a cheap plan: from then on a price increase, the Basic
   plan and a long monthly contract mean something different for the chance of leaving. Same inputs, new answer.

The outcome of a customer scored in month m is only known a month later (he has 30 days to cancel), so the company
learns what happened in month m during month m + 1. The simulator also writes the daily log of the scoring service
(requests, failures, minutes down) with two planted incidents, and a price list for running it. Seed fixed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from p01_retention.data_gen import simulate as p1

SEED = 20270104
YEAR = 2027
MONTHS = list(range(1, 13))
BATCH = 20_000                # customers scored each month
REQUESTS_PER_CUSTOMER = 3     # the app asks for a customer's score about three times in the month he is up for renewal
CONTACT_SHARE = 0.10          # the retention desk can call one customer in ten (as in ML-01)
LABEL_DELAY_MONTHS = 1        # the outcome of month m is complete at the end of month m + 1
EVENTS = {
    "unit_bug": {"start": pd.Timestamp(YEAR, 5, 10), "end": pd.Timestamp(YEAR, 5, 18), "what": "the mobile app sends hours watched in minutes"},
    "bad_deploy": {"day": pd.Timestamp(YEAR, 3, 14), "minutes_down": 47, "what": "a release pointed the service at the wrong feature table; rolled back"},
    "store_outage": {"day": pd.Timestamp(YEAR, 9, 2), "minutes_down": 190, "what": "the feature store was unreachable"},
    "competitor": {"start": pd.Timestamp(YEAR, 8, 1), "month": 8, "what": "a competitor launches a cheap plan"},
}
# How the customer mix tilts by December (log-weights at full strength; month m uses (m - 1) / 11 of them).
TILT = {"price_10": 1.3, "price_5": 0.65, "paid_social": 1.0, "mobile": 1.6, "hours": -0.25}
# What the competitor changes in the log-odds of leaving, from August on. None of it is visible in the inputs.
CONCEPT = {"price_increase": 0.75, "basic": 0.55, "long_monthly": 0.9, "annual": -0.45, "intercept": -0.35}
# The price list of running the model. These are assumptions of the project, written down before anything is measured.
COST = {
    "online_instance_hour": 0.052, "online_instances": 2,      # two small machines, always on
    "batch_machine_hour": 0.21, "batch_minutes_per_month": 20,  # one larger machine, twenty minutes a month
    "store_and_registry_month": 25.0, "monitoring_month": 15.0,
    "retrain_compute": 0.5, "retrain_review_hours": 3, "analyst_hour": 70.0,
    "downtime_hour": 400.0,                                     # engineer time and contacts lost while the service is down
    "slo_availability": 0.995,
}


@dataclass
class Year:
    """Everything the notebook receives. `truth` is what only the simulator knows."""

    batches: dict[int, pd.DataFrame]     # month -> the customers scored, as the service received them (bug included)
    clean: dict[int, pd.DataFrame]       # month -> the same rows with the May fault repaired
    outcome: dict[int, np.ndarray]       # month -> 1 if the customer cancelled within 30 days (known a month later)
    truth: dict[int, pd.DataFrame]       # month -> true probability, persuadability, value, and the flags of what was planted
    ops: pd.DataFrame                    # one row per day: requests, failures, minutes down
    later: pd.DataFrame                  # March customers seen again 30 days after scoring (for the feature-store chapter)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def concept_shift(frame: pd.DataFrame) -> np.ndarray:
    """What the competitor adds to each customer's log-odds of leaving."""
    long_monthly = (frame["contract"] == "Monthly") & (frame["tenure_months"] >= 24)
    return (CONCEPT["intercept"] + CONCEPT["price_increase"] * (frame["price_increase_pct"] > 0) + CONCEPT["basic"] * (frame["plan"] == "Basic")
            + CONCEPT["long_monthly"] * long_monthly + CONCEPT["annual"] * (frame["contract"] == "Annual")).to_numpy(float)


def month_batch(month: int, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame]:
    """One month of customers: (as received, repaired, outcome, truth)."""
    rng = np.random.default_rng([seed, month])
    observed, truth, _ = p1.simulate(3 * BATCH, seed + 1000 * month)
    strength = (month - 1) / 11
    tilt = strength * (TILT["price_10"] * (observed["price_increase_pct"] == 10) + TILT["price_5"] * (observed["price_increase_pct"] == 5)
                       + TILT["paid_social"] * (observed["acquisition_channel"] == "Paid social") + TILT["mobile"] * (observed["device_main"] == "Mobile")
                       + TILT["hours"] * (np.log1p(truth["hours_true"]) - 3.0))
    weight = np.exp(tilt.to_numpy(float))
    keep = np.sort(rng.choice(len(observed), BATCH, replace=False, p=weight / weight.sum()))
    clean = observed.iloc[keep].drop(columns=[p1.LEAK, "churned"]).reset_index(drop=True)   # the leaked column does not exist on scoring day
    hidden = truth.iloc[keep].reset_index(drop=True)
    clean["customer_id"] = 1_000_000 * month + np.arange(BATCH)
    first = pd.Timestamp(YEAR, month, 1)
    clean.insert(1, "scored_on", first + pd.to_timedelta(rng.integers(0, first.days_in_month, BATCH), unit="D"))
    shift = concept_shift(clean) if month >= EVENTS["competitor"]["month"] else np.zeros(BATCH)
    p_now = 1 / (1 + np.exp(-(_logit(hidden["p_true"].to_numpy()) + shift)))
    outcome = (rng.random(BATCH) < p_now).astype(int)
    hidden = hidden.assign(p_now=p_now, p_before=hidden["p_true"], concept_shift=shift)
    bug = (clean["device_main"] == "Mobile") & clean["scored_on"].between(EVENTS["unit_bug"]["start"], EVENTS["unit_bug"]["end"])
    received = clean.copy()
    received.loc[bug, "hours_watched_30d"] = (received.loc[bug, "hours_watched_30d"] * 60).round(1)
    hidden["unit_bug"] = bug.to_numpy()
    return received, clean, outcome, hidden


def _ops(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng([seed, 99])
    days = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D")
    requests = rng.poisson(BATCH * REQUESTS_PER_CUSTOMER / 30.4, len(days))
    down = np.zeros(len(days))
    for name in ("bad_deploy", "store_outage"):
        down[days == EVENTS[name]["day"]] = EVENTS[name]["minutes_down"]
    failed = rng.binomial(requests, 0.0002) + np.round(requests * down / 1440).astype(int)      # a trickle of timeouts, plus everything during an outage
    return pd.DataFrame({"day": days, "requests": requests, "minutes_down": down, "failed": failed})


def _later(clean: pd.DataFrame, outcome: np.ndarray, seed: int) -> pd.DataFrame:
    """The March customers 30 days after they were scored: a leaver has stopped watching and logging in."""
    rng = np.random.default_rng([seed, 7])
    after = clean.copy()
    gone = outcome == 1
    after["scored_on"] = clean["scored_on"] + pd.Timedelta(days=30)
    after.loc[gone, "hours_watched_30d"] = (clean.loc[gone, "hours_watched_30d"] * rng.uniform(0.0, 0.15, gone.sum())).round(1)
    after.loc[gone, "days_since_last_login"] = np.minimum(clean.loc[gone, "days_since_last_login"] + rng.integers(18, 31, gone.sum()), 60)
    after.loc[~gone, "hours_watched_30d"] = (clean.loc[~gone, "hours_watched_30d"] * rng.lognormal(0, 0.15, (~gone).sum())).round(1)
    return after


def simulate(seed: int = SEED) -> Year:
    batches, clean, outcome, truth = {}, {}, {}, {}
    for month in MONTHS:
        batches[month], clean[month], outcome[month], truth[month] = month_batch(month, seed)
    return Year(batches, clean, outcome, truth, _ops(seed), _later(clean[3], outcome[3], seed))
