"""From the reservations export to a table a model can learn from, and the models that say who will not arrive.

The hotels' question about a booking is not asked once. It is asked again every morning until the guest arrives:
"this booking is still on the books and there are d days to go; what is the chance the guest does not come?".
So the learning table has one row for the day each booking was made and one more for every checkpoint at which it
was still alive (`landmarks`), each with the days left at that moment and the same answer: did the guest arrive?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data_gen import simulate as sim

VALIDATION_FROM, TEST_FROM = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-01-01")  # stays before, between and after
LEAKS = ["status", "status_date", "room_number", "cancellation_fee"]  # filled in after the outcome: never an input
CHECKPOINTS = sim.GRID  # days before arrival at which a booking on the books is scored again
NUMERIC = ["days_left", "nights", "adults", "children", "repeat_guest", "previous_cancellations", "special_requests", "adr"]
CATEGORICAL = ["hotel", "channel", "deposit_type", "month", "weekday"]
FEATURES = NUMERIC + CATEGORICAL
BUCKETS = [-1, 1, 3, 7, 14, 30, 60, 120, 365]  # days left, as a revenue manager would group them in a spreadsheet
BUCKET_NAMES = ["0-1", "2-3", "4-7", "8-14", "15-30", "31-60", "61-120", "121-365"]


# ------------------------------------------------------------------------------------------------------ cleaning
def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per booking with its final status, rates and lead times repaired; and a count of what was repaired."""
    frame = raw.copy()
    report = {"rows exported": len(frame)}
    # a booking changed at the agency is exported twice; the older copy still says "Due in"
    report["bookings exported twice"] = int(frame["booking_id"].duplicated().sum())
    frame = frame.sort_values("status", key=lambda s: s.eq("Due in"), kind="stable").drop_duplicates("booking_id", keep="first")
    # a rate typed without its decimal point is a hundred times too large
    typical = frame.groupby("hotel")["adr"].transform("median")
    typo = frame["adr"] > 10 * typical
    report["rates without decimal point"] = int(typo.sum())
    frame.loc[typo, "adr"] = frame.loc[typo, "adr"] / 100
    # the lead time is recomputed from the two dates
    lead = (frame["arrival_date"] - frame["booked_on"]).dt.days
    report["lead times that disagree with the dates"] = int((frame["lead_time"] != lead).sum())
    frame["lead_time"] = lead
    report["bookings without a number of children"] = int(frame["children"].isna().sum())
    frame["children"] = frame["children"].fillna(0).astype(int)
    frame["cancelled"] = frame["status"].eq("Cancelled")
    frame["no_show"] = frame["status"].eq("No-show")
    frame["gone"] = (frame["cancelled"] | frame["no_show"]).astype(int)  # the target: the guest did not arrive
    frame["month"] = frame["arrival_date"].dt.month
    frame["weekday"] = frame["arrival_date"].dt.dayofweek
    frame["season"] = frame["month"].map(sim.SEASON_OF_MONTH)
    frame["year"] = frame["arrival_date"].dt.year
    frame["part"] = np.where(frame["arrival_date"] < VALIDATION_FROM, "train", np.where(frame["arrival_date"] < TEST_FROM, "validation", "test"))
    report["bookings"] = len(frame)
    return frame.sort_values("booking_id").reset_index(drop=True), report


# ---------------------------------------------------------------------------------------------- nights and KPIs
def stays(bookings: pd.DataFrame) -> pd.DataFrame:
    """One row per room and night actually occupied (guests who arrived), with the rate paid."""
    came = bookings[bookings["status"] == "Checked out"]
    length = came["nights"].to_numpy()
    row = np.repeat(np.arange(len(came)), length)
    offset = np.arange(length.sum()) - np.repeat(np.cumsum(length) - length, length)
    return pd.DataFrame(
        {"hotel": came["hotel"].to_numpy()[row], "date": came["arrival_date"].to_numpy()[row] + offset.astype("timedelta64[D]"), "adr": came["adr"].to_numpy()[row],
         "channel": came["channel"].to_numpy()[row]}
    )  # fmt: skip


def nightly(bookings: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """The night log of each hotel with what the bookings say happened: rooms occupied, revenue, commissions, occupancy, ADR, RevPAR."""
    slept = stays(bookings)
    slept["commission"] = slept["adr"] * slept["channel"].map(dict(zip(sim.CHANNELS, sim.COMMISSION)))
    used = slept.groupby(["hotel", "date"], as_index=False).agg(occupied=("adr", "size"), room_revenue=("adr", "sum"), commission=("commission", "sum"))
    out = log.merge(used, on=["hotel", "date"], how="left").fillna({"occupied": 0, "room_revenue": 0.0, "commission": 0.0})
    out["occupancy"] = out["occupied"] / out["rooms"]
    out["adr"] = out["room_revenue"] / out["occupied"].where(out["occupied"] > 0)
    out["revpar"] = out["room_revenue"] / out["rooms"]
    return out


def kpis(bookings: pd.DataFrame, night: pd.DataFrame) -> pd.Series:
    """The scorecard of a hotel, a season or the whole company: pass the rows that belong to it."""
    return pd.Series(
        {
            "occupancy": night["occupied"].sum() / night["rooms"].sum(),
            "ADR": night["room_revenue"].sum() / night["occupied"].sum(),
            "RevPAR": night["room_revenue"].sum() / night["rooms"].sum(),
            "revenue per night": night["room_revenue"].sum() / night["date"].nunique(),
            "booking lead time (median days)": bookings["lead_time"].median(),
            "cancellation rate": bookings["cancelled"].mean(),
            "no-show rate": bookings["no_show"].mean(),
            "did not arrive": bookings["gone"].mean(),
        }
    )


# ------------------------------------------------------------------------------------------------ learning table
def landmarks(bookings: pd.DataFrame, checkpoints=CHECKPOINTS) -> pd.DataFrame:
    """The learning table: every booking on the day it was made and again at each checkpoint at which it was still alive.

    A booking made 40 days ahead and cancelled 12 days before arrival appears with 40 days left (the day it was made)
    and at the checkpoints 30, 21 and 14; at 10 days it was no longer on the books. Its answer is the same in every
    row: the guest did not arrive.
    """
    lead = bookings["lead_time"].to_numpy()
    ahead = np.where(bookings["cancelled"], (bookings["arrival_date"] - bookings["status_date"]).dt.days, -1)  # days before arrival at which it was cancelled
    position, days, made = [np.arange(len(bookings))], [lead], [np.ones(len(bookings), dtype=bool)]
    for g in checkpoints:
        alive = np.flatnonzero((lead > g) & (ahead < g))
        position.append(alive), days.append(np.full(len(alive), g)), made.append(np.zeros(len(alive), dtype=bool))
    position = np.concatenate(position)
    out = bookings.iloc[position][["booking_id", "arrival_date", "part", "lead_time", "hotel", "channel", "deposit_type", "nights", "adults", "children", "repeat_guest", "previous_cancellations",
                                   "special_requests", "adr", "month", "weekday", "season", "gone"]].reset_index(drop=True)  # fmt: skip
    out.insert(1, "days_left", np.concatenate(days))
    out.insert(2, "at_booking", np.concatenate(made))
    return out


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """The inputs, all of them known on the day the question is asked. Categories as text, for CatBoost."""
    X = frame[FEATURES].copy()
    for column in CATEGORICAL:
        X[column] = X[column].astype(str)
    return X


def design(frame: pd.DataFrame) -> pd.DataFrame:
    """The same inputs as numbers a logistic regression can use: logs, yes/no columns and the few products that matter."""
    d = frame["days_left"].to_numpy(float)
    flexible = frame["deposit_type"].eq("Flexible").to_numpy(float)
    out = pd.DataFrame(
        {
            "log of days left": np.log1p(d),
            "days left (hundreds)": d / 100,
            "last two days": np.minimum(d, 2.0),
            "log of the rate": np.log(frame["adr"].clip(lower=20).to_numpy(float)),
            "nights": frame["nights"].to_numpy(float),
            "guests": (frame["adults"] + frame["children"]).to_numpy(float),
            "repeat guest": frame["repeat_guest"].to_numpy(float),
            "previous cancellations": frame["previous_cancellations"].clip(upper=3).to_numpy(float),
            "special requests": frame["special_requests"].to_numpy(float),
            "airport hotel": frame["hotel"].eq("Airport").to_numpy(float),
            "weekend arrival": (frame["weekday"] >= 4).to_numpy(float),
        },
        index=frame.index,
    )
    for season in sim.SEASONS[1:]:
        out[f"season {season}"] = frame["month"].map(sim.SEASON_OF_MONTH).eq(season).to_numpy(float)
    for deposit in sim.DEPOSITS[1:]:
        out[f"deposit {deposit}"] = frame["deposit_type"].eq(deposit).to_numpy(float)
    for channel in sim.CHANNELS:
        is_channel = frame["channel"].eq(channel).to_numpy(float)
        if channel != "Direct":
            out[f"channel {channel}"] = is_channel
            out[f"log of days left × {channel}"] = np.log1p(d) * is_channel
        out[f"last two days × flexible × {channel}"] = np.minimum(d, 2.0) * flexible * is_channel
    out["log of days left × flexible"] = np.log1p(d) * flexible
    out["days left (hundreds) × flexible"] = d / 100 * flexible
    return out


def rule_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The benchmark a revenue manager can build in a spreadsheet: share that did not arrive by deposit type and days left."""
    bucket = pd.cut(rows["days_left"], BUCKETS, labels=BUCKET_NAMES)
    return rows.assign(bucket=bucket).pivot_table(index="deposit_type", columns="bucket", values="gone", aggfunc="mean", observed=False)


def rule_predict(table: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    bucket = pd.cut(rows["days_left"], BUCKETS, labels=BUCKET_NAMES).astype(str)
    lookup = table.stack().to_dict()
    return np.array([lookup[key] for key in zip(rows["deposit_type"], bucket)])


def fit_logistic(rows: pd.DataFrame):
    """Logistic regression on the engineered inputs, standardised so that the coefficients can be compared."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    return model.fit(design(rows), rows["gone"])


def fit_catboost(rows: pd.DataFrame, iterations: int = 300) -> CatBoostClassifier:
    """Gradient-boosted symmetric trees that take the categories as they are and find the products between inputs alone."""
    model = CatBoostClassifier(iterations=iterations, depth=6, learning_rate=0.12, border_count=32, one_hot_max_size=12, random_seed=sim.SEED, verbose=0, thread_count=2, cat_features=CATEGORICAL)
    return model.fit(features(rows), rows["gone"])


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class ChannelCalibrator:
    """Platt scaling with one line per sales channel: p -> 1 / (1 + exp(-(a + b·logit p))), fitted on the validation stays.

    A single line for everybody assumes the model is wrong in the same way for every guest. It is not when one
    channel changed its rules after the model was trained."""

    def fit(self, p: np.ndarray, channel: np.ndarray, y: np.ndarray) -> "ChannelCalibrator":
        self.lines = {}
        for name in np.unique(channel):
            rows = channel == name
            line = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p[rows]).reshape(-1, 1), y[rows])
            self.lines[name] = (float(line.intercept_[0]), float(line.coef_[0, 0]))
        return self

    def __call__(self, p: np.ndarray, channel: np.ndarray) -> np.ndarray:
        out = np.empty(len(p))
        for name, (a, b) in self.lines.items():
            rows = channel == name
            out[rows] = 1 / (1 + np.exp(-(a + b * logit(p[rows]))))
        return out


def snapshot(bookings: pd.DataFrame, hotel: str, night: pd.Timestamp, days_before: int = 2) -> pd.DataFrame:
    """The bookings a hotel holds for one night, as its books stood `days_before` days earlier.

    A booking is on the books if it was made by then, covers the night and had not been cancelled. Guests who
    arrived earlier and are staying over are in the house; guests due earlier who never came have been released."""
    today = night - pd.Timedelta(days=days_before)
    covers = (bookings["hotel"] == hotel) & (bookings["arrival_date"] <= night) & (bookings["arrival_date"] + pd.to_timedelta(bookings["nights"], unit="D") > night)
    known = bookings["booked_on"] <= today
    alive = ~(bookings["cancelled"] & (bookings["status_date"] <= today)) & ~(bookings["no_show"] & (bookings["arrival_date"] < today))
    out = bookings[covers & known & alive].copy()
    out["in_house"] = (out["arrival_date"] < today) & out["status"].eq("Checked out")
    out["days_left"] = (out["arrival_date"] - today).dt.days.clip(lower=0)
    return out


def night_counts(rows: pd.DataFrame, p_gone: np.ndarray) -> pd.DataFrame:
    """Arrivals per hotel and night: how many guests the probabilities expect to come, and how many came."""
    return (
        rows.assign(expected=1 - p_gone, came=1 - rows["gone"], spread=p_gone * (1 - p_gone))
        .groupby(["hotel", "arrival_date"], as_index=False)
        .agg(bookings=("came", "size"), expected=("expected", "sum"), came=("came", "sum"), variance=("spread", "sum"))
    )
