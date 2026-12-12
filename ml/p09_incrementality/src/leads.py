"""The sales pipeline: cleaning the CRM export, the funnel, the lead score and the order in which leads are called."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..data_gen import simulate as sim

CHANNEL_FIX = {"ppc": "Paid search", "paid search": "Paid search", "seo": "Organic search", "organic search": "Organic search", "social ads": "Paid social",
               "trade show": "Events"}  # fmt: skip
STAGE_DATES = ["created_at", "mql_at", "sql_at", "opportunity_at", "proposal_at"]
STAGE_NAMES = ["Lead", "Marketing qualified", "Sales accepted", "Opportunity", "Proposal", "Won"]
SIZE_BANDS = ["1-9", "10-19", "20-49", "50-199", "200-999", "1,000+", "Unknown"]
NUMERIC = ["employees", "requested_demo", "pricing_page_views", "pages_viewed", "uses_starter"]
CATEGORICAL = ["channel", "region", "job_level", "email_type", "current_tool"]
FEATURES = NUMERIC + CATEGORICAL  # everything here is known the minute the lead is created
AFTER_CONTACT = ["first_touch_hours", "owner", "meetings", "mql_at", "sql_at", "opportunity_at", "proposal_at", "closed_at", "amount", "lost_reason"]

TRAIN_END, VALID_END = "2026-01-01", "2026-05-01"  # train on 2025, tune on January-April 2026, test on what follows
LABEL_END = pd.Timestamp(sim.AS_OF) - pd.Timedelta(days=sim.MATURITY_DAYS)  # leads created later are too young to be labelled


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The export as an analysis table, and a log of every repair with the number of rows it touched."""
    log = []
    frame = raw.copy()
    tidy = frame["channel"].str.strip()
    fixed = tidy.str.lower().map(CHANNEL_FIX).fillna(tidy)
    log.append(("channel written in several ways", int((fixed != frame["channel"]).sum()), "mapped to the eight official names"))
    frame["channel"] = fixed
    frame = frame.sort_values("created_at")
    repeated = frame.duplicated("email_hash", keep="first")
    log.append(("the same person entered twice", int(repeated.sum()), "kept the first form; the second is not a new lead"))
    frame = frame[~repeated].reset_index(drop=True)
    swapped = frame["closed_at"] < frame["proposal_at"]
    frame.loc[swapped, ["proposal_at", "closed_at"]] = frame.loc[swapped, ["closed_at", "proposal_at"]].to_numpy()
    log.append(("closed before the proposal was sent (dates typed in each other's box)", int(swapped.sum()), "swapped back"))
    log.append(("company size missing", int(frame["employees"].isna().sum()), "left missing; its own band 'Unknown'"))
    frame["won"] = (frame["outcome"] == "Won").astype(int)
    frame["age_days"] = (pd.Timestamp(sim.AS_OF) - frame["created_at"]).dt.days
    frame["mature"] = frame["created_at"] < LABEL_END  # old enough for its outcome to be final
    log.append(("leads still open on the day of the export", int((frame["outcome"] == "Open").sum()), "kept, but never counted as lost"))
    frame["cycle_days"] = (frame["closed_at"] - frame["created_at"].dt.floor("D")).dt.days.where(frame["outcome"] != "Open")
    frame["month"] = frame["created_at"].dt.to_period("M").astype(str)
    frame["size_band"] = size_band(frame["employees"])
    frame["fold"] = np.select(
        [frame["created_at"] < TRAIN_END, frame["created_at"] < VALID_END, frame["mature"]], ["train", "validation", "test"], default="too young"
    )
    return frame, pd.DataFrame(log, columns=["problem", "rows", "what was done"])


def size_band(employees: pd.Series) -> pd.Series:
    band = pd.cut(employees, [0, 9, 19, 49, 199, 999, np.inf], labels=SIZE_BANDS[:-1]).astype(object)
    return pd.Categorical(band.where(employees.notna(), "Unknown"), categories=SIZE_BANDS)


def funnel(frame: pd.DataFrame) -> pd.DataFrame:
    """How many leads reached each stage, the share of the previous stage that moved on, and the share of all leads."""
    reached = [len(frame)] + [int(frame[c].notna().sum()) for c in STAGE_DATES[1:]] + [int(frame["won"].sum())]
    table = pd.DataFrame({"stage": STAGE_NAMES, "leads": reached})
    table["of the previous stage"] = table["leads"] / table["leads"].shift(1)
    table["of all leads"] = table["leads"] / len(frame)
    return table.set_index("stage")


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """The inputs of the lead score for the tree model: only what is known when the lead is created."""
    X = frame[FEATURES].copy()
    for column in CATEGORICAL:
        X[column] = pd.Categorical(X[column], categories=sorted(frame[column].unique()))
    return X


def features_linear(frame: pd.DataFrame) -> pd.DataFrame:
    """The same for the logistic regression: company size as bands, because its relation with winning is a hump, not a line."""
    X = frame[FEATURES].drop(columns="employees").copy()
    X["size_band"] = np.asarray(size_band(frame["employees"]))
    X["pricing_page_views"] = np.minimum(X["pricing_page_views"], 4)
    X["pages_viewed"] = np.log1p(X["pages_viewed"])
    return X


def logistic(C: float = 1.0):
    numbers = ["requested_demo", "pricing_page_views", "pages_viewed", "uses_starter"]
    prepare = make_column_transformer((StandardScaler(), numbers), (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL + ["size_band"]))
    return make_pipeline(prepare, LogisticRegression(C=C, max_iter=1000))


def boosted(**changes):
    settings = dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=0)  # fmt: skip
    return LGBMClassifier(**(settings | changes))


POINTS = {"asked for a demo": 20, "owner, executive or director": 20, "200 employees or more": 20, "50 to 199 employees": 10, "came from an event or a webinar": 10,
          "each pricing page view (up to 3)": 5, "student or other": -20}  # fmt: skip


def points(frame: pd.DataFrame) -> np.ndarray:
    """The score a team writes on a whiteboard: points for what sounds like a good lead (big company, senior title, met in person)."""
    return (
        POINTS["asked for a demo"] * frame["requested_demo"]
        + POINTS["owner, executive or director"] * frame["job_level"].isin(sim.JOB_LEVELS[:2])
        + POINTS["200 employees or more"] * (frame["employees"] >= 200)
        + POINTS["50 to 199 employees"] * frame["employees"].between(50, 199)
        + POINTS["came from an event or a webinar"] * frame["channel"].isin(["Events", "Webinar"])
        + POINTS["each pricing page view (up to 3)"] * np.minimum(frame["pricing_page_views"], 3)
        + POINTS["student or other"] * (frame["job_level"] == sim.JOB_LEVELS[-1])
    ).to_numpy(dtype=float)


def replay(day: np.ndarray, score: np.ndarray, win_if_fast: np.ndarray, amount: np.ndarray, capacity: float = sim.FAST_SHARE, seed: int = 0) -> dict:
    """What the same qualified leads would have produced if the fast calls had gone to the best-scored leads of each day.

    Every day the team can call `capacity` of that day's qualified leads within four working hours; the rest are
    called late and convert `SLOW_FACTOR` as often. Returns expected wins and expected first-year revenue, using the
    true chance of winning each lead (which only the simulator knows).
    """
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(day)), -np.asarray(score, dtype=float), day))  # by day, best score first, ties at random
    day_sorted = np.asarray(day)[order]
    start = np.r_[0, np.flatnonzero(day_sorted[1:] != day_sorted[:-1]) + 1]
    size = np.diff(np.r_[start, len(day_sorted)])
    budget = np.floor(np.cumsum(size) * capacity + 1e-9)
    fast_calls = np.diff(np.r_[0, budget]).astype(int)  # whole calls per day that add up to the capacity over the period
    rank = np.arange(len(day_sorted)) - np.repeat(start, size)
    fast_sorted = rank < np.repeat(fast_calls, size)
    fast = np.zeros(len(day), dtype=bool)
    fast[order] = fast_sorted
    chance = np.where(fast, 1.0, sim.SLOW_FACTOR) * np.asarray(win_if_fast)
    return {"wins": float(chance.sum()), "revenue": float((chance * np.asarray(amount)).sum()), "fast": fast, "fast_calls": int(fast.sum())}
