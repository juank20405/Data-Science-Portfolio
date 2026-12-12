# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Production and fulfilment report
#
# **Question.** At what point does a busy plant start shipping late, what do late orders cost, and when is
# overtime worth paying for?
#
# **Why the obvious analysis fails.**
#
# - **"On-time delivery breaks above 85% utilisation."** A break point read off 24 monthly averages comes with an
#   uncertainty nobody reports, and it answers the wrong question. A plant does not ship late because it is busy
#   today. It ships late because work has piled up, and how much has piled up depends on how long it has been
#   busy. The same utilisation gives different results in different months.
# - **"Late orders are returned more often, so lateness causes returns."** Late orders are not a random sample
#   of orders. If the customers whose orders wait longest also return more for their own reasons, part of that
#   gap is not the plant's doing. It has to be checked before it is priced.
# - **"Overtime is expensive."** Compared with what? The question is which rule for calling overtime costs least
#   once late orders are priced, and that needs a model of the plant that can be replayed.
#
# **Approach.**
#
# 1. Simulate the plant as a queue: orders arrive, rush orders go first, a fixed number of hours is worked each
#    day. Lateness comes out of the queue; it is not drawn from a formula.
# 2. Write the monthly report, then try to find the break point on its 24 numbers, with an interval.
# 3. Fit three shapes to weekly data and test each on a year it has not seen.
# 4. Replace utilisation with the backlog, at week and at order level.
# 5. Price a late order, with the return effect adjusted for who orders.
# 6. Rebuild the plant from the report's own data, check the replica against history, and use it to compare
#    overtime rules.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from collections import deque
from importlib.metadata import version
from pathlib import Path

import duckdb
import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 190)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The plant
#
# One plant, 1,000 standard hours of work a day. Orders arrive every day with a work content in hours and a
# promise: rush orders ship within 1 day, standard orders within 3. Rush orders are worked first; within a class,
# first come, first served. What is planted:
#
# | Planted | Detail |
# |---|---|
# | Two seasons | Load peaks in late spring and again, lower, in November. 2025 carries 6% more work than 2024. |
# | Breakdowns | On 3% of days the plant works at 60% of its hours. |
# | Delays that have nothing to do with load | 4% of orders wait 2 to 5 extra days for materials. |
# | Online orders | Small, rarely rush, more of them in the peaks, and returned more often whatever happens. |
# | The true effect of lateness on returns | A late order is 3.5 points more likely to be returned. |

# %%
DAYS = pd.date_range("2024-01-01", "2025-12-31")
NOMINAL, TAIL = 1000.0, 60  # hours a day; extra days simulated after the last order so that every order is finished
CLIENTS, CLIENT_HOURS, RUSH_SHARE = ["Retail", "Wholesale", "Online"], [14.0, 31.0, 7.0], [0.25, 0.25, 0.08]
PROMISE = {True: 1, False: 3}
RATE_PER_HOUR, EXPEDITE, CREDIT, RETURN_LOSS = 95.0, 140.0, 0.03, 0.35
OVERTIME_BOOST, OVERTIME_COST_PER_HOUR = 0.25, 58.0


def load_factor(days: pd.DatetimeIndex) -> np.ndarray:
    """Work arriving as a share of nominal capacity, by day."""
    doy = days.dayofyear.to_numpy()
    peak = 0.30 * np.exp(-(((doy - 160) / 28) ** 2)) + 0.16 * np.exp(-(((doy - 320) / 18) ** 2))
    weekday = np.array([1.22, 1.08, 1.02, 1.0, 0.98, 0.90, 0.80])[days.dayofweek]  # Mondays are heavy, weekends light
    return (0.74 + peak) * weekday * np.where(days.year == 2025, 1.06, 1.0)


def make_orders(seed: int = 404) -> tuple[pd.DataFrame, np.ndarray]:
    """Every order with its work content and promise, and the plant's available hours by day."""
    rng = np.random.default_rng(seed)
    load = load_factor(DAYS)
    doy = DAYS.dayofyear.to_numpy()
    peakness = np.exp(-(((doy - 160) / 28) ** 2)) + 0.5 * np.exp(-(((doy - 320) / 18) ** 2))
    rows = []
    for t in range(len(DAYS)):
        p_online = 0.20 + 0.15 * peakness[t]
        share = np.array([0.52 * (1 - p_online), 0.48 * (1 - p_online), p_online])
        mean_hours = float(share @ np.array(CLIENT_HOURS))
        n = rng.poisson(load[t] * NOMINAL / mean_hours)
        client = rng.choice(3, n, p=share)
        rows.append(
            pd.DataFrame(
                {
                    "day": t,
                    "client": client,
                    "hours": rng.gamma(4.0, np.array(CLIENT_HOURS)[client] / 4.0),
                    "rush": rng.random(n) < np.array(RUSH_SHARE)[client],
                }
            )
        )
    o = pd.concat(rows, ignore_index=True)
    o["materials_delay"] = np.where(rng.random(len(o)) < 0.04, rng.integers(2, 6, len(o)), 0)
    o["u_return"] = rng.random(len(o))  # each order's own luck with returns, kept so that the plant can be replayed
    capacity = NOMINAL * np.where(rng.random(len(DAYS) + TAIL) < 0.03, 0.60, 1.0)
    return o, capacity


def run_plant(
    orders: pd.DataFrame, capacity: np.ndarray, trigger: float = np.inf
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Work the queue day by day: rush first, then first come first served. Overtime adds 25% on days that start with more than `trigger` days of backlog.

    Returns the day each order leaves production, the backlog (in days of nominal capacity) each order found on arrival, and the overtime days.
    """
    hours, rush, day = orders.hours.to_numpy(), orders.rush.to_numpy(), orders.day.to_numpy()
    starts = np.searchsorted(day, np.arange(len(capacity) + 1))
    left, finished, found = hours.copy(), np.full(len(orders), -1), np.zeros(len(orders))
    queues, queued, overtime = (deque(), deque()), 0.0, np.zeros(len(capacity), bool)
    for t in range(len(capacity)):
        backlog = queued / NOMINAL
        for i in range(starts[t], starts[t + 1]):
            found[i] = backlog
            queues[0 if rush[i] else 1].append(i)
            queued += hours[i]
        available = capacity[t]
        if backlog > trigger:
            available, overtime[t] = available + OVERTIME_BOOST * NOMINAL, True
        for q in queues:
            while q and available > 1e-9:
                i = q[0]
                used = min(left[i], available)
                left[i], available, queued = left[i] - used, available - used, queued - used
                if left[i] <= 1e-9:
                    finished[i] = t
                    q.popleft()
    return finished, found, overtime


def outcome(orders: pd.DataFrame, finished: np.ndarray) -> pd.DataFrame:
    """Lead time, lateness and returns that follow from the day each order left production."""
    out = orders.copy()
    out["lead_days"] = finished - out.day + out.materials_delay
    out["late"] = out.lead_days > np.where(out.rush, PROMISE[True], PROMISE[False])
    out["returned"] = out.u_return < 0.02 + 0.05 * (out.client == 2) + 0.035 * out.late
    return out


raw_orders, CAPACITY = make_orders()
finished, found, _ = run_plant(raw_orders, CAPACITY)
orders = outcome(raw_orders, finished)
orders["backlog_days"] = found
orders["date"] = DAYS[orders.day]
orders["month"] = orders.date.dt.to_period("M").astype(str)
orders["week"] = orders.date.dt.to_period("W-SUN").dt.start_time
orders["value"] = orders.hours * RATE_PER_HOUR
orders["client"] = np.array(CLIENTS)[orders.client]
daily = pd.DataFrame(
    {
        "date": DAYS,
        "arrived_hours": orders.groupby("day").hours.sum().reindex(range(len(DAYS)), fill_value=0).to_numpy(),
        "capacity": CAPACITY[: len(DAYS)],
    }
)
daily["utilisation"] = daily.arrived_hours / NOMINAL
print(
    f"{len(orders):,} orders, {orders.hours.sum():,.0f} hours of work over {len(DAYS)} days | on time {1 - orders.late.mean():.1%} | returned {orders.returned.mean():.1%} | all orders finished: {(finished >= 0).all()}"
)
print(
    orders.groupby("client")
    .agg(
        orders=("hours", "size"),
        hours=("hours", "mean"),
        rush=("rush", "mean"),
        late=("late", "mean"),
        returned=("returned", "mean"),
    )
    .reindex(CLIENTS)
    .to_string(float_format=lambda v: f"{v:,.3f}" if v < 1 else f"{v:,.1f}")
)

# %% [markdown]
# ## 2 · The monthly report
#
# The report a plant manager receives: orders, load and on-time delivery by month. Utilisation is the work that
# arrived in the month divided by the plant's nominal hours.

# %%
MONTHLY_SQL = """
SELECT o.month,
       count(*)                                         AS orders,
       sum(o.hours)                                     AS hours,
       avg(CASE WHEN o.late THEN 0.0 ELSE 1.0 END)      AS on_time,
       avg(o.lead_days)                                 AS lead_days,
       avg(CASE WHEN o.returned THEN 1.0 ELSE 0.0 END)  AS returned,
       avg(o.backlog_days)                              AS backlog_days
FROM orders o GROUP BY 1 ORDER BY 1
"""
monthly = duckdb.sql(MONTHLY_SQL).df().set_index("month")
monthly["utilisation"] = monthly.hours / (pd.PeriodIndex(monthly.index, freq="M").days_in_month * NOMINAL)
print(
    monthly[["orders", "utilisation", "on_time", "lead_days", "backlog_days", "returned"]].to_string(
        float_format=lambda v: f"{v:,.3f}" if v < 10 else f"{v:,.0f}"
    )
)

# %% [markdown]
# > **Insight.** The report shows a plant that ships 97% to 98% on time for twenty months out of twenty-four, and
# > collapses twice. June 2024, at 103% of nominal hours, shipped 86% on time. June 2025, at 113%, shipped 49%.
# >
# > **Insight.** July 2025 is the month that does not fit any rule about utilisation. The plant ran at 84%, a
# > comfortable month by the report's standard, and shipped 36% on time. May 2025 ran at 96% and shipped 96% on
# > time. In July the plant was working through June: orders arrived to find 4.1 days of work ahead of them.

# %% [markdown]
# ## 3 · Looking for the break point on 24 numbers
#
# The usual model is a hockey stick: flat up to a break point $b$, then falling in a straight line,
#
# $$\text{on time} = a - c \,\max(u - b,\, 0)$$
#
# fitted by trying every $b$ on a grid and keeping the one with the smallest squared error. The uncertainty of
# $b$ comes from refitting on 2,000 bootstrap resamples of the months.


# %%
def hockey_stick(u: np.ndarray, y: np.ndarray, grid: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """Least-squares break point, plateau, slope after the break, and sum of squared errors."""
    grid = np.linspace(np.quantile(u, 0.1), np.quantile(u, 0.95), 61) if grid is None else grid
    best = None
    for b in grid:
        X = np.column_stack([np.ones(len(u)), np.maximum(u - b, 0)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((y - X @ beta) ** 2).sum())
        if best is None or sse < best[3]:
            best = (float(b), float(beta[0]), float(-beta[1]), sse)
    return best


def break_interval(u: np.ndarray, y: np.ndarray, draws: int = 2000, seed: int = 3) -> tuple[float, float, np.ndarray]:
    """Bootstrap 95% interval for the break point."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(np.quantile(u, 0.1), np.quantile(u, 0.95), 61)
    b = np.array([hockey_stick(u[i], y[i], grid)[0] for i in (rng.integers(0, len(u), len(u)) for _ in range(draws))])
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), b


um, ym = monthly.utilisation.to_numpy(), monthly.on_time.to_numpy()
b_m, a_m, c_m, sse_m = hockey_stick(um, ym)
lo_m, hi_m, draws_m = break_interval(um, ym)
print(
    f"24 months: break at {b_m:.1%} utilisation, plateau {a_m:.1%}, then minus {c_m:.1f} points of on-time delivery per point of utilisation"
)
print(
    f"95% interval for the break: {lo_m:.1%} to {hi_m:.1%}, {(hi_m - lo_m) * 100:.0f} points wide; months above the upper end: {(um > hi_m).sum()}, below the lower end: {(um < lo_m).sum()}"
)
same = monthly[(monthly.utilisation > 0.86) & (monthly.utilisation < 0.96)].sort_values("utilisation")
print("\nmonths between 86% and 96% utilisation:")
print(same[["utilisation", "on_time", "backlog_days"]].to_string(float_format=lambda v: f"{v:,.3f}"))

# %% [markdown]
# > **Insight.** The best-fitting break is at 101% utilisation, and its 95% interval runs from 73% to 102%. Nineteen
# > of the twenty-four months lie inside that interval. Twenty-four points, two of them carrying all the
# > information, cannot place a threshold, and a threshold that might be anywhere between "always" and "almost
# > never" is not a planning rule.

# %% [markdown]
# ## 4 · Weeks, three shapes, and a year not seen
#
# Weekly data gives 105 points instead of 24. Three shapes are fitted to the weeks of 2024 and asked to predict
# the weeks of 2025:
#
# - a **straight line** in utilisation;
# - the **hockey stick**;
# - a **queueing curve**: in a queue, waiting grows like $\rho^2/(1-\rho)$ as the load $\rho$ approaches 1, so
#   on-time delivery is modelled as $a - c\,\rho^2/(1-\rho)$, with $\rho$ capped at 0.985.
#
# A fourth model uses none of them: a hockey stick in the **backlog** at the start of the week, measured in days
# of work.

# %%
weekly = orders.groupby("week").agg(
    orders=("late", "size"),
    hours=("hours", "sum"),
    on_time=("late", lambda s: 1 - s.mean()),
    backlog_days=("backlog_days", "first"),
    days=("day", "nunique"),
)
weekly = weekly[weekly.days == 7]
weekly["utilisation"] = weekly.hours / (7 * NOMINAL)
weekly["year"] = weekly.index.year
queue_term = lambda u: np.minimum(u, 0.985) ** 2 / (1 - np.minimum(u, 0.985))


def fit_shapes(train: pd.DataFrame) -> dict:
    """Fit the four models on `train` and return a predictor for each."""
    u, y, k = train.utilisation.to_numpy(), train.on_time.to_numpy(), train.backlog_days.to_numpy()
    line = np.linalg.lstsq(np.column_stack([np.ones(len(u)), u]), y, rcond=None)[0]
    b, a, c, _ = hockey_stick(u, y)
    q = np.linalg.lstsq(np.column_stack([np.ones(len(u)), queue_term(u)]), y, rcond=None)[0]
    bk, ak, ck, _ = hockey_stick(k, y, np.linspace(0, max(np.quantile(k, 0.98), 0.5), 81))
    return {
        "Straight line in utilisation": lambda d: line[0] + line[1] * d.utilisation,
        "Hockey stick in utilisation": lambda d: a - c * np.maximum(d.utilisation - b, 0),
        "Queueing curve in utilisation": lambda d: q[0] + q[1] * queue_term(d.utilisation),
        "Hockey stick in the backlog": lambda d: ak - ck * np.maximum(d.backlog_days - bk, 0),
    }, {"break, utilisation": b, "break, backlog days": bk, "plateau, backlog model": ak, "slope, backlog model": ck}


w24, w25 = weekly[weekly.year == 2024], weekly[weekly.year == 2025]
models, fitted = fit_shapes(w24)
rmse = lambda y, p: float(np.sqrt(np.mean((y - np.clip(p, 0, 1)) ** 2)))
shapes = pd.DataFrame(
    {
        name: {
            "error on 2024 (fitted)": rmse(w24.on_time, f(w24)),
            "error on 2025 (not seen)": rmse(w25.on_time, f(w25)),
            "worst week of 2025: predicted": float(np.clip(np.asarray(f(w25)), 0, 1)[w25.on_time.to_numpy().argmin()]),
        }
        for name, f in models.items()
    }
).T
shapes["worst week of 2025: actual"] = w25.on_time.min()
print(shapes.to_string(float_format=lambda v: f"{v:.3f}"))
lo_w, hi_w, _ = break_interval(weekly.utilisation.to_numpy(), weekly.on_time.to_numpy(), draws=1000)
print(
    f"\nbreak fitted on 2024 weeks: {fitted['break, utilisation']:.1%} utilisation; on all {len(weekly)} weeks the interval is {lo_w:.1%} to {hi_w:.1%}"
)
print(
    f"backlog model: on-time delivery holds at {fitted['plateau, backlog model']:.1%} until the week starts with {fitted['break, backlog days']:.2f} days of work waiting, then loses {fitted['slope, backlog model'] * 100:.0f} points per extra day"
)
hot = weekly[(weekly.utilisation > 0.92) & (weekly.utilisation < 1.02)]
print(
    f"\nweeks between 92% and 102% utilisation: {len(hot)}; their on-time delivery runs from {hot.on_time.min():.1%} to {hot.on_time.max():.1%}; its correlation with the backlog at the start of the week is {np.corrcoef(hot.on_time, hot.backlog_days)[0, 1]:.2f}"
)

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7), sharey=True)
for yr, colour in ((2024, "C0"), (2025, "C1")):
    sel = weekly[weekly.year == yr]
    axes[0].scatter(100 * sel.utilisation, 100 * sel.on_time, s=14, color=colour, label=str(yr))
    axes[1].scatter(sel.backlog_days, 100 * sel.on_time, s=14, color=colour, label=str(yr))
grid_u = pd.DataFrame(
    {"utilisation": np.linspace(weekly.utilisation.min(), weekly.utilisation.max(), 100), "backlog_days": 0.0}
)
axes[0].plot(
    100 * grid_u.utilisation,
    100 * np.clip(models["Hockey stick in utilisation"](grid_u), 0, 1),
    color=INK,
    lw=1.2,
    label="hockey stick, fitted on 2024",
)
grid_k = pd.DataFrame({"backlog_days": np.linspace(0, weekly.backlog_days.max(), 100), "utilisation": 0.0})
axes[1].plot(
    grid_k.backlog_days,
    100 * np.clip(models["Hockey stick in the backlog"](grid_k), 0, 1),
    color=INK,
    lw=1.2,
    label="hockey stick, fitted on 2024",
)
axes[0].set(title="On time (%) against the week's utilisation (%)", xlabel="Work arrived / nominal hours")
axes[1].set(title="On time (%) against the backlog at the week's start", xlabel="Days of work waiting")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** All three shapes in utilisation fit 2024 and fail on 2025 in the same way and to the same degree:
# > a typical error of 24 to 25 points. For the worst week of 2025, when 19% of orders shipped on time, they
# > predict 89% to 93%. The shape was never the problem.
# >
# > **Insight (an expectation that failed).** The queueing curve, the one shape with theory behind it, did no
# > better than a straight line. The theory describes a queue in a steady state, and a plant in its peak season is
# > not in one: the queue it has today was built over the previous weeks.
# >
# > **Insight.** The backlog model cuts the error on the unseen year from 24 points to 10 and predicts 29% for the
# > worst week. It says on-time delivery holds at 97% until a week starts with 1.8 days of work waiting and then
# > loses 55 points per extra day. Among the seven weeks that ran between 92% and 102% utilisation, on-time
# > delivery ranged from 68% to 97%, and its correlation with the backlog at the start of the week is −0.83.
# >
# > **Decision.** The report's headline measure of load changes from utilisation to days of backlog. Utilisation
# > says how fast the queue is growing; the backlog says how long it already is, and the customer waits in the
# > queue.

# %% [markdown]
# ## 5 · Order by order: what a customer service desk could know on the day
#
# The same comparison at the level where promises are made. A logistic model predicts whether an order will be
# late from what is known when it arrives. One model is given the day's utilisation and the order's class; the
# other is given the backlog the order finds. Both are fitted on 2024 and scored on 2025.

# %%
orders["utilisation_today"] = daily.utilisation.to_numpy()[orders.day]
orders["utilisation_7d"] = daily.utilisation.rolling(7, min_periods=1).mean().to_numpy()[orders.day]
train, test = orders[orders.date.dt.year == 2024], orders[orders.date.dt.year == 2025]
FEATURES = {
    "Today's utilisation, rush": ["utilisation_today", "rush"],
    "Last 7 days' utilisation, rush": ["utilisation_7d", "rush"],
    "Backlog on arrival, rush": ["backlog_days", "rush"],
}
order_level = {}
for name, cols in FEATURES.items():
    m = LogisticRegression(C=1e6, max_iter=2000).fit(train[cols].astype(float), train.late)
    p = m.predict_proba(test[cols].astype(float))[:, 1]
    order_level[name] = {
        "AUC on 2025": roc_auc_score(test.late, p),
        "late orders predicted for 2025": p.sum(),
        "late orders in 2025": test.late.sum(),
    }
order_level = pd.DataFrame(order_level).T
print(order_level.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"))
bands = pd.cut(
    orders.backlog_days,
    [-0.01, 0.25, 0.5, 1, 2, 3, 100],
    labels=["under ¼ day", "¼ to ½", "½ to 1", "1 to 2", "2 to 3", "over 3 days"],
)
by_backlog = orders.groupby([bands, "rush"], observed=True).late.agg(["size", "mean"]).unstack("rush")
by_backlog.columns = ["standard: orders", "rush: orders", "standard: late", "rush: late"]
print()
print(by_backlog.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"))

# %% [markdown]
# > **Insight.** Knowing the backlog an order finds, a model fitted on 2024 ranks the late orders of 2025 with an
# > AUC of 0.91 and expects 1,876 of the 2,214 that occurred. Knowing the day's utilisation instead, the AUC is
# > 0.64 and it expects 712. A week of utilisation history gets to 0.76.
# >
# > **Insight.** The promise explains the shape. A standard order has three days: it is late 2% of the time when it
# > finds less than a quarter day of work ahead, 6% at one to two days, 36% at two to three days and always
# > beyond three. Rush orders go to the front and are late 4% to 5% of the time whatever the backlog.
# >
# > **Decision.** Customer service quotes from the backlog. Above two days of work waiting, standard orders are
# > promised five days instead of three, or offered the rush price. A promise that will be broken costs more than
# > a longer one that is kept.

# %% [markdown]
# ## 6 · What a late order costs
#
# Three costs follow a late order: the freight upgrade the company pays to make up time (\$140), a 3% credit on
# wholesale orders, and returns. The first two are accounting. The third needs care: the raw comparison of
# return rates is set against one that compares late and on-time orders of the same client.

# %%
raw_gap = orders[orders.late].returned.mean() - orders[~orders.late].returned.mean()
X = np.column_stack(
    [np.ones(len(orders)), orders.late, orders.client == "Wholesale", orders.client == "Online", orders.rush]
).astype(float)
beta = np.linalg.lstsq(X, orders.returned.to_numpy(float), rcond=None)[0]
resid = orders.returned.to_numpy(float) - X @ beta
bread = np.linalg.inv(X.T @ X)
se_late = float(np.sqrt((bread @ (X.T * resid**2) @ X @ bread)[1, 1]))
returns = pd.DataFrame(
    {
        "share of late orders": orders[orders.late].client.value_counts(normalize=True),
        "share of all orders": orders.client.value_counts(normalize=True),
        "returned, on time": orders[~orders.late].groupby("client").returned.mean(),
        "returned, late": orders[orders.late].groupby("client").returned.mean(),
    }
).reindex(CLIENTS)
print(returns.to_string(float_format=lambda v: f"{v:.3f}"))
print(
    f"\nreturn rate, late minus on time: raw {raw_gap:+.3f} | same client and class {beta[1]:+.3f} (SE {se_late:.3f}) | planted {0.035:+.3f}"
)
late = orders[orders.late]
cost_parts = pd.Series(
    {
        "freight upgrade": EXPEDITE,
        "wholesale credit": float((CREDIT * late.value * (late.client == "Wholesale")).mean()),
        "extra returns": float(beta[1] * RETURN_LOSS * late.value.mean()),
    }
)
LATE_COST = float(cost_parts.sum())
print(f"cost of one late order: " + " + ".join(f"${v:,.0f} {k}" for k, v in cost_parts.items()) + f" = ${LATE_COST:,.0f}")
yearly = orders.groupby(orders.date.dt.year).agg(orders=("late", "size"), late=("late", "sum"))
yearly["late cost"] = yearly.late * LATE_COST
print(yearly.to_string(float_format=lambda v: f"{v:,.0f}"))

# %% [markdown]
# > **Insight.** Late orders are returned 4.8 points more often than on-time ones. Comparing within the same client
# > and class gives 4.5 points, with a standard error of 0.5: online orders, which are returned three times as
# > often whatever happens, are 30% of late orders against 23% of all orders, so the confounding is real and
# > small. The check confirms the raw figure here. That is a result too, and the adjusted number is the one that
# > can be defended.
# >
# > **Insight (the estimate against the truth).** The simulator's effect is 3.5 points. The estimate is two
# > standard errors above it, which happens by chance about one time in twenty, and this is that time. The cost
# > of a late order below uses the estimate, as an analyst without the simulator would.
# >
# > **Insight.** A late order costs about \$195: \$140 of freight upgrade, \$29 of wholesale credit on average and
# > \$26 of extra returns. That is \$123,000 for the 630 late orders of 2024 and \$432,000 for the 2,214 of 2025.

# %% [markdown]
# ## 7 · A replica of the plant, and the overtime rule
#
# To compare overtime rules the plant has to be run again under each of them, which the report cannot do and a
# model can. The replica is built only from what the plant's records contain: the orders with their hours and
# class, and a capacity estimated as the hours completed on days when work was waiting. Before it is used, it
# is checked against history: does it reproduce the on-time delivery of each of the 24 months?
#
# The rule tested: work 25% more hours on any day that starts with more than $k$ days of backlog, at \$58 an hour.

# %%
done_by_day = (
    pd.Series(orders.hours.to_numpy(), index=finished).groupby(level=0).sum().reindex(range(len(DAYS)), fill_value=0)
)
busy_days = (orders.groupby("day").backlog_days.first().reindex(range(len(DAYS))) > 0.5).fillna(False).to_numpy()
first_guess = float(
    done_by_day[busy_days].mean()
)  # hours of finished orders per day, on days that started with work waiting


def replica_fit(hours_a_day: float) -> tuple[float, pd.Series]:
    """Typical monthly error (points of on-time delivery) of a plant with constant capacity against history."""
    rep = outcome(raw_orders, run_plant(raw_orders, np.full(len(CAPACITY), hours_a_day))[0])
    by_month = (1 - rep.late).groupby(orders.month).mean()
    return float(np.abs(by_month - monthly.on_time).mean() * 100), by_month


calibration = pd.Series({h: replica_fit(h)[0] for h in np.arange(first_guess - 20, first_guess + 22.5, 2.5)})
capacity_hat = float(calibration.idxmin())
replica_capacity = np.full(len(CAPACITY), capacity_hat)
replica = outcome(raw_orders, run_plant(raw_orders, replica_capacity)[0])
check = pd.DataFrame(
    {"actual": monthly.on_time, "replica": replica_fit(capacity_hat)[1], "first guess": replica_fit(first_guess)[1]}
)
print(
    f"capacity read off the records: {first_guess:,.0f} hours a day, typical monthly error {calibration.loc[first_guess]:.1f} points | calibrated to history: {capacity_hat:,.0f} hours, error {calibration.min():.1f} points | the plant's true average: {CAPACITY[: len(DAYS)].mean():,.0f}"
)
print(
    f"calibrated replica against history, 24 months: correlation {np.corrcoef(check.actual, check.replica)[0, 1]:.3f}, worst month {np.abs(check.actual - check.replica).max() * 100:.1f} points ({(check.actual - check.replica).abs().idxmax()})"
)
print(f"on time overall: actual {1 - orders.late.mean():.1%}, replica {1 - replica.late.mean():.1%}")
print(
    check.loc[["2024-06", "2024-07", "2025-05", "2025-06", "2025-07", "2025-08"]].T.to_string(
        float_format=lambda v: f"{v:.3f}"
    )
)

TRIGGERS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, np.inf]


def policy(trigger: float, capacity: np.ndarray) -> dict:
    """Two years under an overtime rule: service, overtime and cost per year."""
    fin, _, ot = run_plant(raw_orders, capacity, trigger)
    out = outcome(raw_orders, fin)
    return {
        "on time": 1 - out.late.mean(),
        "late orders a year": out.late.sum() / 2,
        "overtime days a year": ot[: len(DAYS)].sum() / 2,
        "overtime cost a year": ot[: len(DAYS)].sum() / 2 * OVERTIME_BOOST * NOMINAL * OVERTIME_COST_PER_HOUR,
        "late cost a year": out.late.sum() / 2 * LATE_COST,
    }


rules = pd.DataFrame({k: policy(k, replica_capacity) for k in TRIGGERS}).T
rules["total cost a year"] = rules["overtime cost a year"] + rules["late cost a year"]
rules.index = ["never" if np.isinf(k) else k for k in TRIGGERS]
rules.index.name = "overtime when backlog exceeds (days)"
print()
print(rules.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"))
best_rule = rules["total cost a year"].astype(float).idxmin()
within = rules.index[rules["total cost a year"].astype(float) <= 1.05 * rules["total cost a year"].min()]
chosen_rule = min(
    k for k in within if k != "never"
)  # the most cautious rule within 5% of the cheapest: late overtime costs far more than early overtime
print(
    f"\ncheapest rule on the replica: overtime above {best_rule} days of backlog, ${rules.loc[best_rule, 'total cost a year']:,.0f} a year | most cautious rule within 5% of it: {chosen_rule} days, ${rules.loc[chosen_rule, 'total cost a year']:,.0f} | no overtime: ${rules.loc['never', 'total cost a year']:,.0f}"
)

# What only the simulator can do: run every rule on the true plant, breakdowns included.
true_plant = pd.DataFrame({k: policy(k, CAPACITY) for k in TRIGGERS}).T
true_plant["total cost a year"] = true_plant["overtime cost a year"] + true_plant["late cost a year"]
true_plant.index = rules.index
print()
print(true_plant.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"))
true_best = true_plant["total cost a year"].astype(float).idxmin()
saving_replica = rules.loc["never", "total cost a year"] - rules.loc[chosen_rule, "total cost a year"]
saving_true = true_plant.loc["never", "total cost a year"] - true_plant.loc[chosen_rule, "total cost a year"]
saving_cheapest = true_plant.loc["never", "total cost a year"] - true_plant.loc[best_rule, "total cost a year"]
print(
    f"\non the true plant: the {chosen_rule}-day rule saves ${saving_true:,.0f} a year (the replica promised ${saving_replica:,.0f}); the replica's cheapest rule, {best_rule} days, saves ${saving_cheapest:,.0f}; the true optimum is {true_best} days"
)
floor = rules.loc[TRIGGERS[0], "late orders a year"]
print(
    f"late orders that no overtime rule removes (materials, breakdowns, rush orders on a full day): about {floor:,.0f} a year of {rules.loc['never', 'late orders a year']:,.0f}"
)

# %% [markdown]
# > **Insight.** The replica needs one number, the plant's hours a day. Read off the records it is 979; calibrated
# > against the 24 months of history it is 989, and the plant's true average is 987. The calibrated replica
# > follows history with a typical error of 0.8 points a month. Its worst month is July 2025, where it says 51%
# > on time against an actual 36%: it has no breakdowns, and a breakdown during a backlog is when one hurts.
# >
# > **Insight.** On the replica the cheapest rule is overtime on any day that starts with more than 2.5 days of
# > backlog: \$193,000 a year in overtime and late orders together, against \$260,000 with none. The curve around
# > it is lopsided. Calling overtime half a day earlier costs \$7,000 more; half a day later costs \$42,000 more,
# > because three days is the promise. Calling it much earlier buys nothing: about 400 late orders a year come
# > from materials, breakdowns and rush orders on a full day, and no extra hours remove them. With a curve like
# > that, the rule to adopt is the most cautious one within 5% of the cheapest: two days.
# >
# > **Insight (the replica against the true plant).** On the true plant, breakdowns included, two days is the best
# > rule: on-time delivery goes from 91.2% to 97.2% and \$44,000 a year is saved. The replica promised \$60,000.
# > Its own cheapest rule, 2.5 days, saves \$26,000 on the true plant, and a three-day rule costs more than no
# > overtime at all. A model with no breakdowns cuts it too fine, for the same reason it misses July 2025.
# >
# > **Decision.** Adopt the two-day rule and budget the saving at \$44,000, not \$60,000. When a model is known to
# > be optimistic, choose on the safe side of its optimum. Add the breakdown log to the replica before it is used
# > for anything larger, such as the case for a second line.

# %% [markdown]
# ## 8 · The dashboard's data

# %%
orders["priority"] = np.where(orders.rush, "Rush", "Standard")
orders["year"] = orders.date.dt.year.astype(str)
CUBE_SQL = """
SELECT year, month, client, priority,
       count(*)                                          AS orders,
       count(*) FILTER (WHERE NOT late)                  AS on_time,
       count(*) FILTER (WHERE late)                      AS late,
       count(*) FILTER (WHERE returned)                  AS returned,
       sum(lead_days)                                    AS lead_days,
       sum(hours)                                        AS hours
FROM orders GROUP BY ALL ORDER BY ALL
"""
cube = duckdb.sql(CUBE_SQL).df()
print(f"{len(cube):,} rows for {len(orders):,} orders")

# %% [markdown]
# ## 9 · Tests


# %%
def toy(hours, days, rush=None):
    return pd.DataFrame(
        {"day": days, "hours": np.array(hours, float), "rush": rush if rush is not None else [False] * len(hours)}
    )


def test_queue_on_cases_worked_by_hand():
    fin, found, ot = run_plant(toy([6, 6, 6], [0, 0, 0]), np.full(5, 10.0))
    assert fin.tolist() == [0, 1, 1] and found.tolist() == [0, 0, 0] and not ot.any()
    fin, found, _ = run_plant(toy([15, 5, 5], [0, 1, 1], [False, False, True]), np.full(5, 10.0))
    assert fin.tolist() == [1, 2, 1]  # the rush order of day 1 goes ahead of the work left over from day 0
    assert found[1] == pytest.approx(5 / NOMINAL)


def test_work_is_conserved_and_never_done_before_it_arrives():
    assert (finished >= raw_orders.day).all() and (finished >= 0).all()
    done = (
        pd.Series(raw_orders.hours.to_numpy(), index=finished)
        .groupby(level=0)
        .sum()
        .reindex(range(len(CAPACITY)), fill_value=0)
    )
    assert (done.cumsum() <= np.cumsum(CAPACITY) + 1e-6).all() and done.sum() == pytest.approx(raw_orders.hours.sum())


def test_overtime_only_ever_helps_and_is_only_called_above_the_trigger():
    fin, _, ot = run_plant(raw_orders, CAPACITY, 1.0)
    assert (fin <= finished).all() and ot.any()
    assert outcome(raw_orders, fin).late.sum() < orders.late.sum()
    assert not run_plant(raw_orders, CAPACITY, np.inf)[2].any()


def test_hockey_stick_recovers_a_planted_break():
    rng = np.random.default_rng(1)
    u = rng.uniform(0.6, 1.0, 400)
    y = 0.95 - 2.0 * np.maximum(u - 0.85, 0) + rng.normal(0, 0.01, 400)
    b, a, c, _ = hockey_stick(u, y)
    assert b == pytest.approx(0.85, abs=0.01) and a == pytest.approx(0.95, abs=0.005) and c == pytest.approx(2.0, abs=0.15)
    lo, hi, _ = break_interval(u, y, draws=300)
    assert lo - 0.005 < 0.85 < hi + 0.005 and hi - lo < 0.03


def test_monthly_report_matches_pandas():
    g = orders.groupby("month")
    assert (
        np.allclose(monthly.orders, g.size())
        and np.allclose(monthly.on_time, 1 - g.late.mean())
        and np.allclose(monthly.hours, g.hours.sum())
    )
    assert monthly.utilisation.between(0.6, 1.2).all()


def test_lateness_follows_from_the_queue_and_the_promise():
    lead = finished - raw_orders.day.to_numpy() + raw_orders.materials_delay.to_numpy()
    assert np.array_equal(orders.late.to_numpy(), lead > np.where(raw_orders.rush, 1, 3))
    assert orders[orders.backlog_days < 0.1].late.mean() < 0.08


def test_cube_reproduces_the_report():
    assert (
        cube.orders.sum() == len(orders)
        and cube.late.sum() == orders.late.sum()
        and cube.returned.sum() == orders.returned.sum()
    )
    assert np.allclose(cube.groupby("month").on_time.sum() / cube.groupby("month").orders.sum(), monthly.on_time)


# The tests below pin the claims made in the text.


def test_claim_the_same_utilisation_gives_different_months():
    may, july = monthly.loc["2025-05"], monthly.loc["2025-07"]
    assert july.utilisation < may.utilisation - 0.08 and july.on_time < 0.5 < 0.9 < may.on_time and july.backlog_days > 3
    assert (monthly.on_time > 0.95).sum() >= 19


def test_claim_the_break_point_cannot_be_placed_on_24_months():
    assert hi_m - lo_m > 0.15 and ((um > lo_m) & (um < hi_m)).sum() >= 15


def test_claim_every_shape_in_utilisation_fails_on_the_unseen_year_and_the_backlog_does_not():
    unseen = shapes["error on 2025 (not seen)"]
    assert (unseen.iloc[:3] > 2 * unseen["Hockey stick in the backlog"]).all() and unseen.iloc[:3].max() - unseen.iloc[
        :3
    ].min() < 0.02
    assert (shapes["worst week of 2025: predicted"].iloc[:3] > 0.8).all() and shapes["worst week of 2025: actual"].iloc[
        0
    ] < 0.3
    assert hot.on_time.max() - hot.on_time.min() > 0.2 and np.corrcoef(hot.on_time, hot.backlog_days)[0, 1] < -0.6


def test_claim_the_backlog_predicts_late_orders_and_utilisation_does_not():
    auc = order_level["AUC on 2025"]
    assert auc["Backlog on arrival, rush"] > 0.85 > auc["Last 7 days' utilisation, rush"] > auc["Today's utilisation, rush"]
    assert (
        order_level.loc["Today's utilisation, rush", "late orders predicted for 2025"]
        < 0.5 * test.late.sum()
        < order_level.loc["Backlog on arrival, rush", "late orders predicted for 2025"]
    )
    assert (
        by_backlog["standard: late"].iloc[0] < 0.05
        and by_backlog["standard: late"].iloc[-1] > 0.95
        and by_backlog["rush: late"].max() < 0.1
    )


def test_claim_the_return_gap_survives_the_adjustment():
    assert abs(raw_gap - beta[1]) < 0.01 and abs(beta[1] - 0.035) < 3 * se_late and beta[1] > 3 * se_late
    assert 150 < LATE_COST < 250


def test_claim_calibration_halves_the_replicas_error_and_july_2025_is_its_worst_month():
    assert calibration.min() < 0.6 * calibration.loc[first_guess] and abs(capacity_hat - CAPACITY[: len(DAYS)].mean()) < 5
    assert (check.actual - check.replica).abs().idxmax() == "2025-07" and np.corrcoef(check.actual, check.replica)[
        0, 1
    ] > 0.95


def test_claim_the_cautious_rule_wins_on_the_true_plant_and_the_replica_overstates_the_saving():
    assert best_rule == 2.5 and chosen_rule == 2.0 and true_best == chosen_rule
    assert 0 < saving_cheapest < saving_true < saving_replica and true_plant.loc[chosen_rule, "on time"] > 0.95
    assert true_plant.loc[3.0, "total cost a year"] > true_plant.loc["never", "total cost a year"]
    cost = rules["total cost a year"]
    assert cost[3.0] - cost[2.5] > 4 * (cost[2.0] - cost[2.5]) and rules.loc[0.25, "late orders a year"] > 300


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 10 · Limitations
#
# - **One line, one queue.** The plant is a single resource with two classes of order. A real plant has stages,
#   changeovers and materials that arrive late for their own reasons; the backlog would then be measured per
#   stage, and the bottleneck's backlog is the one that matters.
# - **The data and the replica share a structure.** Both are queues worked rush-first. The check against history
#   therefore tests the capacity number and not the model's form. With real records the form has to be earned
#   the same way: by reproducing months the model was not fitted to.
# - **Overtime is assumed available on the day.** In practice it needs notice. A rule with one or two days of
#   notice would trigger earlier, and the replica can test that.
# - **A late order's cost leaves out the customer.** Freight, credits and returns are counted. Orders lost
#   because a customer was let down are not, so the saving is a floor.
# - **Two peaks.** Everything about behaviour above capacity rests on two seasons. The break-point interval says
#   so honestly; the backlog model is better supported because every order contributes to it.
# - **Demand is taken as given.** Quoting longer lead times above two days of backlog will lose some orders,
#   and that trade is not priced here.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
pred25 = {name: np.clip(np.asarray(f(w25)), 0, 1).tolist() for name, f in models.items()}
results = {
    "orders": int(len(orders)),
    "hours": float(orders.hours.sum()),
    "on_time": float(1 - orders.late.mean()),
    "monthly": records(monthly[["orders", "utilisation", "on_time", "lead_days", "backlog_days", "returned"]], "month"),
    "break": {
        "point": b_m,
        "plateau": a_m,
        "slope": c_m,
        "low": lo_m,
        "high": hi_m,
        "inside": int(((um > lo_m) & (um < hi_m)).sum()),
    },
    "weekly": {
        "week": [str(w.date()) for w in weekly.index],
        "year": weekly.year.tolist(),
        "utilisation": weekly.utilisation.tolist(),
        "on_time": weekly.on_time.tolist(),
        "backlog_days": weekly.backlog_days.tolist(),
    },
    "shapes": records(shapes, "model"),
    "fitted": fitted,
    "predicted_2025": pred25,
    "hot_weeks": {
        "n": int(len(hot)),
        "low": float(hot.on_time.min()),
        "high": float(hot.on_time.max()),
        "corr": float(np.corrcoef(hot.on_time, hot.backlog_days)[0, 1]),
    },
    "order_level": records(order_level, "model"),
    "by_backlog": records(by_backlog, "backlog"),
    "returns": {
        "raw": float(raw_gap),
        "adjusted": float(beta[1]),
        "se": se_late,
        "planted": 0.035,
        "online_share_late": float(returns.loc["Online", "share of late orders"]),
        "online_share_all": float(returns.loc["Online", "share of all orders"]),
    },
    "late_cost": {"total": LATE_COST, **{k: float(v) for k, v in cost_parts.items()}},
    "yearly": records(yearly, "year"),
    "replica": {
        "first_guess": first_guess,
        "first_error": float(calibration.loc[first_guess]),
        "capacity": capacity_hat,
        "error": float(calibration.min()),
        "true_capacity": float(CAPACITY[: len(DAYS)].mean()),
        "corr": float(np.corrcoef(check.actual, check.replica)[0, 1]),
        "worst_month": (check.actual - check.replica).abs().idxmax(),
        "worst_actual": float(check.actual["2025-07"]),
        "worst_replica": float(check.replica["2025-07"]),
    },
    "check": records(check, "month"),
    "rules": records(rules, "trigger"),
    "best_rule": float(best_rule),
    "chosen_rule": float(chosen_rule),
    "true_plant": records(true_plant, "trigger"),
    "saving": {"replica": float(saving_replica), "true": float(saving_true), "cheapest_on_true": float(saving_cheapest)},
    "cube": {c: cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da04_production.results.json").write_text(json.dumps(results, default=str))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | duckdb {version('duckdb')} | ran in {time.time() - T0:.0f} s"
)
