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
# # Help desk operations dashboard
#
# **Question.** Where does a support team lose time, which agents need help, and what does slow service cost
# in customer satisfaction?
#
# **Why the obvious analysis fails.**
#
# - **"Average hours to resolve, by week."** The average is computed over tickets that are closed. In the most
#   recent weeks the slow tickets are still open, so the latest points on every dashboard look better than
#   they will once the data is complete, and each Monday someone concludes that things improved.
# - **"Average hours to resolve, by agent."** Tickets are not assigned at random. The agents trusted with the
#   hardest category have the worst averages, and the league table punishes them for it.
# - **"Satisfaction falls as tickets take longer, so speed is worth X points."** Complaints are slow and unhappy
#   whatever is done, which inflates the slope. And the people who answer the survey are not the people who
#   were served: unhappy customers answer about twice as often.
# - **"Technical tickets miss their deadline most often, so fix Technical."** Perhaps. A rate is not a count, and
#   the lever that removes the most missed deadlines has to be worked out, not read off the worst bar.
#
# **Approach.**
#
# 1. Simulate three years of tickets with timestamps, including tickets still open at the cut-off, non-random
#    routing, and a survey that unhappy customers answer more often.
# 2. Define the KPIs once, in SQL, and check them against an independent calculation.
# 3. Correct the recent weeks for open tickets with a Kaplan-Meier estimate written here.
# 4. Find where the missed deadlines are, by count.
# 5. Compare agents on the tickets they actually had: observed against expected, with shrinkage and limits that
#    account for looking at eight agents at once.
# 6. Estimate what an hour costs in satisfaction, within category, and say what the survey cannot tell.
# 7. Price three levers by missed deadlines avoided.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import duckdb
import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.duration.survfunc import SurvfuncRight

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 180)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · Three years of tickets
#
# An online retailer's support desk: eight agents, five categories of ticket, three priorities with deadlines of
# 48, 24 and 8 hours. Hours to resolve are log-normal around
#
# $$\text{typical hours} = \underbrace{b_{\text{category}}}_{6 \text{ to } 20} \times \underbrace{f_{\text{priority}}}_{1.2,\ 0.9,\ 0.55} \times \underbrace{s_{\text{agent}}}_{0.85 \text{ to } 1.45}$$
#
# and 6% of tickets escalate and take eight times as long. What is planted:
#
# | Planted | Detail |
# |---|---|
# | Two slow agents | Carla M. and Grace W. take 45% and 35% longer than a typical agent on the same ticket. |
# | Routing by trust | The two fastest agents, Diego S. and Ana R., are given three times their share of Technical tickets, the slowest category. |
# | Open tickets | The extract is cut on 31 December 2025. Tickets not resolved by then have no resolution time. |
# | A survey that is not a sample | A customer who rated the service 1 or 2 answers the survey 55% of the time; one who rated it 4 or 5, 28%. |
# | Complaints | Customers who write to complain are 0.6 points less satisfied at any speed. |

# %%
CATEGORIES = ["Orders and delivery", "Billing", "Technical", "Account access", "Complaints"]
BASE_HOURS = dict(zip(CATEGORIES, [6.0, 9.0, 20.0, 5.0, 14.0]))
PRIORITIES, SLA, PRIORITY_FACTOR = (
    ["Low", "Medium", "High"],
    {"Low": 48, "Medium": 24, "High": 8},
    {"Low": 1.2, "Medium": 0.9, "High": 0.55},
)
AGENTS = ["Ana R.", "Ben K.", "Carla M.", "Diego S.", "Emma L.", "Farid T.", "Grace W.", "Hugo P."]
SKILL = dict(zip(AGENTS, [0.90, 1.00, 1.45, 0.85, 1.05, 0.95, 1.35, 1.00]))
CUTOFF = pd.Timestamp("2026-01-01")


def make_tickets(n: int = 60_000, seed: int = 202) -> pd.DataFrame:
    """Every ticket created in 2023-2025 with its true resolution time and rating; `resolved_at` is blank if still open at the cut-off."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-01", "2025-12-31")
    weight = (1 + 0.45 * (days.month <= 3)) * np.linspace(1, 1.35, len(days)) * np.where(days.dayofweek < 5, 1.0, 0.45)
    created = days[rng.choice(len(days), n, p=weight / weight.sum())] + pd.to_timedelta(
        np.clip(rng.normal(13, 3.5, n), 0, 23.9), unit="h"
    )
    category = rng.choice(CATEGORIES, n, p=[0.32, 0.22, 0.18, 0.16, 0.12])
    priority = rng.choice(PRIORITIES, n, p=[0.50, 0.35, 0.15])
    trusted = np.where(np.isin(AGENTS, ["Diego S.", "Ana R."]), 3.0, 1.0)
    agent = np.where(category == "Technical", rng.choice(AGENTS, n, p=trusted / trusted.sum()), rng.choice(AGENTS, n))
    typical = (
        pd.Series(category).map(BASE_HOURS).to_numpy()
        * pd.Series(priority).map(PRIORITY_FACTOR).to_numpy()
        * pd.Series(agent).map(SKILL).to_numpy()
    )
    hours = rng.lognormal(np.log(typical), 0.7) * np.where(rng.random(n) < 0.06, 8.0, 1.0)
    rating = np.clip(
        np.rint(4.6 - 1.3 * np.log10(1 + hours / 6) - 0.6 * (category == "Complaints") + rng.normal(0, 0.7, n)), 1, 5
    )
    answers = rng.random(n) < np.select([rating <= 2, rating == 3], [0.55, 0.35], 0.28)
    d = pd.DataFrame(
        {
            "created_at": created,
            "category": category,
            "priority": priority,
            "agent": agent,
            "true_hours": hours,
            "true_rating": rating,
        }
    )
    resolved = d.created_at + pd.to_timedelta(d.true_hours, unit="h")
    d["resolved_at"] = resolved.where(resolved < CUTOFF)
    d["hours"] = d.true_hours.where(d.resolved_at.notna())
    d["rating"] = d.true_rating.where(answers & d.resolved_at.notna())
    d["deadline"] = d.priority.map(SLA).astype(float)
    return d.sort_values("created_at").reset_index(drop=True)


tickets = make_tickets()
closed = tickets[tickets.resolved_at.notna()]
print(
    f"{len(tickets):,} tickets, {tickets.resolved_at.isna().sum():,} still open at the cut-off | {tickets.rating.notna().mean():.0%} have a survey answer"
)
print(
    f"hours to resolve (closed tickets): median {closed.hours.median():.1f}, mean {closed.hours.mean():.1f}, 90th percentile {closed.hours.quantile(0.9):.1f}, longest {closed.hours.max():,.0f}"
)
print(
    "share of each agent's tickets that are Technical: "
    + ", ".join(
        f"{a} {v:.0%}" for a, v in tickets.groupby("agent").category.apply(lambda s: (s == "Technical").mean()).items()
    )
)

# %% [markdown]
# ## 2 · The KPIs, defined once
#
# A dashboard is only as good as the agreement on what each number means. The definitions live in one SQL
# query, run here with DuckDB on the ticket table, and every chart reads from it.
#
# - **Resolved within the deadline.** A ticket is judged once its deadline has passed, whether or not it is
#   closed: by then the answer is known. Counting only closed tickets would reward leaving the slow ones open,
#   and counting a ticket before its deadline would credit the fast ones early.
# - **Typical time** is the median and the 90th percentile, not the mean: 6% of tickets escalate, and one of
#   them can move a weekly mean by hours.

# %%
KPI_SQL = """
SELECT date_trunc('quarter', created_at)                                              AS quarter,
       count(*)                                                                       AS tickets,
       count(*) FILTER (WHERE resolved_at IS NULL)                                    AS still_open,
       median(hours)                                                                  AS median_hours,
       quantile_cont(hours, 0.9)                                                      AS p90_hours,
       avg(CASE WHEN epoch(TIMESTAMP '2026-01-01' - created_at) / 3600.0 < deadline THEN NULL  -- deadline not reached: not judged yet
                WHEN hours <= deadline THEN 1.0
                ELSE 0.0 END)                                                         AS within_deadline,
       avg(rating)                                                                    AS survey_rating,
       count(rating) * 1.0 / count(*)                                                 AS survey_response
FROM tickets
GROUP BY 1
ORDER BY 1
"""
kpis = duckdb.sql(KPI_SQL).df()
kpis["quarter"] = kpis.quarter.dt.to_period("Q").astype(str)
print(kpis.set_index("quarter").to_string(float_format=lambda v: f"{v:,.3f}" if v < 10 else f"{v:,.0f}"))

tickets["judged"] = (CUTOFF - tickets.created_at).dt.total_seconds() / 3600 >= tickets.deadline
tickets["missed"] = (~(tickets.hours <= tickets.deadline)).astype(
    float
)  # an open ticket past its deadline has no hours and counts as missed
tickets["week"] = tickets.created_at.dt.to_period("W-SUN").dt.start_time
closed, J = tickets[tickets.resolved_at.notna()], tickets[tickets.judged]
overall_sla = 1 - J.missed.mean()
print(
    f"\nresolved within the deadline, all three years: {overall_sla:.1%} | missed: {int(J.missed.sum()):,} of {len(J):,} judged tickets ({int(J.missed.sum()) / 36:,.0f} a month)"
)

# %% [markdown]
# > **Insight.** Three flat years. Every quarter resolves between 83% and 86% of its tickets within the deadline,
# > with a median a little over 9 hours and a 90th percentile near 37. In total 8,895 deadlines were missed, 247 a
# > month. The quarterly view says the team is stable and says nothing about where to act; the rest of the
# > notebook does.

# %% [markdown]
# ## 3 · Why the latest week always looks good
#
# Hours to resolve are computed over the tickets that are closed. For a week that has just ended, the tickets
# that are closed are the fast ones.
#
# The correction treats an open ticket as what it is, a ticket known to take **at least** as long as it has been
# open: a right-censored observation. The Kaplan-Meier estimator uses it up to that point. With $d_j$ tickets
# resolved at time $t_j$ out of $n_j$ still open just before:
#
# $$\hat S(t) = \prod_{t_j \le t} \Bigl(1 - \frac{d_j}{n_j}\Bigr), \qquad \text{median} = \min\{t : \hat S(t) \le 0.5\}$$
#
# To measure the problem the notebook goes back in time: on each Monday of 2025 it builds the extract as it was
# that morning, computes the figures for the week just ended, and compares them with the final values.


# %%
def kaplan_meier(duration: np.ndarray, resolved: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct resolution times and the share of tickets still open just after each."""
    order = np.argsort(duration)
    t, e = np.asarray(duration, float)[order], np.asarray(resolved, bool)[order]
    times = np.unique(t[e])
    at_risk = len(t) - np.searchsorted(t, times, side="left")
    events = np.searchsorted(t[e], times, side="right") - np.searchsorted(t[e], times, side="left")
    return times, np.cumprod(1 - events / at_risk)


def km_quantile(duration: np.ndarray, resolved: np.ndarray, q: float = 0.5) -> float:
    """Time by which a share q of tickets is resolved; NaN if the curve has not got there yet."""
    times, open_share = kaplan_meier(duration, resolved)
    hit = np.flatnonzero(open_share <= 1 - q)
    return float(times[hit[0]]) if len(hit) else float("nan")


def as_of(snapshot: pd.Timestamp, weeks) -> pd.DataFrame:
    """The weekly figures a dashboard would show for `weeks` from an extract cut at `snapshot`."""
    seen = tickets[tickets.created_at < snapshot]
    age = ((snapshot - seen.created_at).dt.total_seconds() / 3600).to_numpy()
    done = seen.true_hours.to_numpy() < age
    duration, deadline, week = np.where(done, seen.true_hours, age), seen.deadline.to_numpy(), seen.week.to_numpy()
    rows = []
    for w in weeks:
        m = week == np.datetime64(w)
        d, e, dl, due = duration[m], done[m], deadline[m], age[m] >= deadline[m]
        rows.append(
            {
                "week": w,
                "open": 1 - e.mean(),
                "mean, closed": d[e].mean(),
                "median, closed": np.median(d[e]),
                "p90, closed": np.quantile(d[e], 0.9),
                "median, KM": km_quantile(d, e, 0.5),
                "p90, KM": km_quantile(d, e, 0.9),
                "in time, closed": np.mean(d[e] <= dl[e]),
                "in time, deadline passed": np.mean((e & (d <= dl))[due]),
            }
        )
    return pd.DataFrame(rows).set_index("week")


def final_values(weeks) -> pd.DataFrame:
    """The same figures once every ticket of the week is closed (the simulator knows the true hours)."""
    f = tickets[tickets.week.isin(weeks)]
    g = f.groupby("week").true_hours
    return pd.DataFrame(
        {
            "mean": g.mean(),
            "median": g.median(),
            "p90": g.quantile(0.9),
            "in time": (f.true_hours <= f.deadline).groupby(f.week).mean(),
        }
    )


mondays = pd.date_range("2025-01-06", "2025-12-01", freq="7D")
first = pd.concat([as_of(s, [s - pd.Timedelta(weeks=1)]) for s in mondays])
truth = final_values(first.index)
PAIRS = {
    "Mean hours, closed tickets": ("mean, closed", "mean"),
    "Median hours, closed tickets": ("median, closed", "median"),
    "90th percentile, closed tickets": ("p90, closed", "p90"),
    "Median hours, Kaplan-Meier": ("median, KM", "median"),
    "90th percentile, Kaplan-Meier": ("p90, KM", "p90"),
    "Within deadline, closed tickets": ("in time, closed", "in time"),
    "Within deadline, deadline passed": ("in time, deadline passed", "in time"),
}
bias = pd.DataFrame(
    {
        name: {
            "first report": first[a].mean(),
            "final": truth[b].mean(),
            "average error": (first[a] / truth[b] - 1).mean(),
            "typical size of error": (first[a] / truth[b] - 1).abs().median(),
            "weeks too optimistic": ((first[a] > truth[b]) if b == "in time" else (first[a] < truth[b])).mean(),
            "weeks with no estimate": first[a].isna().mean(),
        }
        for name, (a, b) in PAIRS.items()
    }
).T
print(f"the week just ended, as reported on each of {len(mondays)} Monday mornings of 2025, against its final value")
print(f"(on average {first['open'].mean():.1%} of the week's tickets are still open that morning)\n")
print(bias.to_string(float_format=lambda v: f"{v:,.3f}"))

# %% [markdown]
# > **Insight.** On the Monday after a week ends, 6.5% of its tickets are still open, and they are the slow ones.
# > Computed over closed tickets, the week's average hours come out 25% too low (13.7 against a final 18.4), its
# > 90th percentile 19% too low (30 against 37) and its share within the deadline three points too high (88.5%
# > against 85.4%). The direction is the same in all 48 weeks. Every Monday the latest point says service got
# > better, and every Monday it is revised away.
# >
# > **Insight.** Kaplan-Meier, from the same Monday extract, lands within 0.1% of the final median on average and
# > within about 1.5% of the final 90th percentile, too high as often as too low.

# %% [markdown]
# **How long until a week can be trusted?** The same 48 weeks, pooled, as they look from extracts taken 0, 1, 2,
# 3, 5, 7 and 14 days after the week ended. The left-hand chart is the estimated share of tickets resolved
# within a given number of hours, on the first Monday: the closed tickets alone, Kaplan-Meier, and the final
# curve.

# %%
pool = tickets[tickets.week.isin(mondays - pd.Timedelta(weeks=1))]
GRID = np.arange(0, 121, 2.0)
DAYS = [0, 1, 2, 3, 5, 7, 14]


def matured(days: float) -> tuple[np.ndarray, np.ndarray]:
    """Duration and closed flag of every pooled ticket, as seen `days` after the Monday that follows its week."""
    age = ((pool.week + pd.Timedelta(days=7 + days) - pool.created_at).dt.total_seconds() / 3600).to_numpy()
    done = pool.true_hours.to_numpy() < age
    return np.where(done, pool.true_hours, age), done


def resolved_by(duration: np.ndarray, done: np.ndarray, grid: np.ndarray, method: str) -> np.ndarray:
    """Share resolved within each number of hours in `grid`: among closed tickets, or by Kaplan-Meier (NaN past the last observation)."""
    if method == "closed":
        return np.searchsorted(np.sort(duration[done]), grid, side="right") / done.sum()
    times, open_share = kaplan_meier(duration, done)
    idx = np.searchsorted(times, grid, side="right") - 1
    curve = np.where(idx >= 0, 1 - open_share[np.clip(idx, 0, None)], 0.0)
    return np.where(grid <= duration.max(), curve, np.nan)


maturity, CURVES = {}, {}
for days in DAYS:
    d, e = matured(days)
    maturity[days] = {
        "still open": 1 - e.mean(),
        "mean, closed": d[e].mean(),
        "median, closed": np.median(d[e]),
        "p90, closed": np.quantile(d[e], 0.9),
        "median, Kaplan-Meier": km_quantile(d, e, 0.5),
        "p90, Kaplan-Meier": km_quantile(d, e, 0.9),
        "within deadline, closed": np.mean(d[e] <= pool.deadline.to_numpy()[e]),
    }
    CURVES[days] = {"closed": resolved_by(d, e, GRID, "closed"), "km": resolved_by(d, e, GRID, "km")}
FINAL_CURVE = np.searchsorted(np.sort(pool.true_hours.to_numpy()), GRID, side="right") / len(pool)
maturity = pd.DataFrame(maturity).T
maturity.loc["final"] = [
    0.0,
    pool.true_hours.mean(),
    pool.true_hours.median(),
    pool.true_hours.quantile(0.9),
    pool.true_hours.median(),
    pool.true_hours.quantile(0.9),
    (pool.true_hours <= pool.deadline).mean(),
]
maturity.index.name = "days after the week ended"
print(maturity.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.1f}"))

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
axes[0].plot(GRID, CURVES[0]["closed"], color="C1", label="closed tickets only")
axes[0].plot(GRID, CURVES[0]["km"], color="C0", label="Kaplan-Meier")
axes[0].plot(GRID, FINAL_CURVE, ":", color=INK, lw=1.4, label="final")
axes[0].set(title="Share resolved within x hours, first Monday", xlabel="Hours since the ticket was opened", ylim=(0, 1.02))
axes[0].legend(fontsize=8)
axes[1].plot(DAYS, maturity["p90, closed"].iloc[:-1], "o-", color="C1", label="closed tickets only")
axes[1].plot(DAYS, maturity["p90, Kaplan-Meier"].iloc[:-1], "o-", color="C0", label="Kaplan-Meier")
axes[1].axhline(maturity.loc["final", "p90, closed"], ls=":", color=INK, lw=1.4, label="final")
axes[1].set(title="90th percentile of hours to resolve", xlabel="Days after the week ended")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** How long a week takes to settle depends on the statistic. The median of closed tickets is within
# > 2% of its final value after two days. The 90th percentile needs a week. The average is still 2% short after
# > two weeks (18.0 against 18.4), because it is made by the few tickets that take a month.
# >
# > **Decision.** Three rules for the dashboard. Report the median and the 90th percentile from Kaplan-Meier and
# > drop the average of closed tickets. Count a ticket against its deadline once the deadline has passed, open
# > or not: on the first Monday that rule gives 84.9% against a final 85.4%, half a point low because the
# > weekend's low-priority tickets are not yet judged, where the closed-ticket figure is three points high. Mark
# > the latest week as provisional.

# %% [markdown]
# ## 4 · Where the missed deadlines are
#
# A miss rate says where service is worst. A count of misses says where improving it would matter most. Both
# are shown, by category and by priority.


# %%
def misses(by) -> pd.DataFrame:
    """Tickets judged, miss rate, misses and share of all misses, grouped by `by`."""
    t = J.groupby(by).agg(tickets=("missed", "size"), miss_rate=("missed", "mean"), missed=("missed", "sum"))
    return t.assign(share_of_misses=t.missed / t.missed.sum())


fmt = lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"
by_cat, by_prio, cell = (
    misses("category").reindex(CATEGORIES),
    misses("priority").reindex(PRIORITIES),
    misses(["category", "priority"]),
)
print(by_cat.to_string(float_format=fmt), "\n")
print(by_prio.to_string(float_format=fmt))
cell["median_hours"] = closed.groupby(["category", "priority"]).hours.median()
cell["deadline"] = [SLA[p] for _, p in cell.index]
print("\nthe five category-priority cells with the most missed deadlines:")
print(cell.sort_values("missed", ascending=False).head(5).to_string(float_format=fmt))
typical_closed = closed.category.map(BASE_HOURS) * closed.priority.map(PRIORITY_FACTOR)
runaway = closed.hours > 4 * typical_closed
print(
    f"\ntickets that ran past four times the typical time for their kind: {runaway.mean():.1%} of closed tickets, {closed.missed[runaway].sum() / closed.missed.sum():.0%} of their missed deadlines"
)

# %% [markdown]
# > **Insight.** By category, the worst rate is also the biggest count: Technical misses 34% of its deadlines and
# > holds 41% of all misses with 18% of the tickets. By priority the rate misleads. High-priority tickets miss
# > most often (32.5%), yet the misses are split almost evenly: 30% Low, 37% Medium, 33% High.
# >
# > **Insight.** Technical tickets of high priority miss their deadline 69% of the time, and no amount of effort
# > explains that: their median is 11.4 hours against a deadline of 8. The typical ticket of that kind
# > cannot meet the promise made for it.
# >
# > **Insight.** Tickets that run past four times the typical time for their kind are 7.9% of tickets and 44% of
# > missed deadlines.
# >
# > **Decision.** Two separate questions go to the operations lead before any lever is chosen. Is the 8-hour
# > promise on Technical-High one the team intends to keep, given that it needs the typical ticket to be 30%
# > faster? And is the tail worth its own process? Section 7 sizes both.

# %% [markdown]
# ## 5 · Comparing agents on the tickets they actually had
#
# The raw league table averages each agent's hours. It answers "whose tickets took longest", which depends on
# which tickets they were given. Three ways of asking the question, in order of care:
#
# 1. **Raw average hours.**
# 2. **Same-work comparison.** For each ticket, the expected log-hours are the average of its category and
#    priority. An agent's score is the average of (log hours − expected). In theory this is biased when the
#    agents who get the hard tickets are also the fast ones: they pull the benchmark for the hard tickets down
#    and are then compared with a benchmark they set themselves. Whether that matters here is checked.
# 3. **A model with both.** Least squares of log hours on ticket kind and agent together,
#    $\log h_i = \kappa_{\text{kind}(i)} + \alpha_{\text{agent}(i)} + \varepsilon_i$ with $\sum_a \alpha_a = 0$,
#    so that $e^{\alpha_a}$ reads "takes this many times as long as a team-average agent on the same ticket".
#
# With eight agents, someone falls outside a 95% band by chance one time in three. The limits are widened so
# that the chance of any false flag among the eight is 5% (Bonferroni).


# %%
def fair_effects(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Least squares of log hours on ticket kind and agent. Returns agent effects (summing to zero) with standard errors, and the effect of each kind."""
    cell_id, kinds = pd.factorize(frame.category + " | " + frame.priority)
    a = pd.Categorical(frame.agent, AGENTS).codes
    n, k, m = len(frame), len(kinds), len(AGENTS)
    X = np.zeros((n, k + m - 1))
    X[np.arange(n), cell_id] = 1.0
    last = a == m - 1
    X[np.flatnonzero(~last), k + a[~last]] = 1.0
    X[last, k:] = -1.0  # the last agent's effect is minus the sum of the others
    y = np.log(frame.hours.to_numpy())
    inv = np.linalg.inv(X.T @ X)
    beta = inv @ (X.T @ y)
    s2 = np.sum((y - X @ beta) ** 2) / (n - X.shape[1])
    contrast = np.vstack([np.eye(m - 1), -np.ones(m - 1)])
    se = np.sqrt(np.diag(contrast @ (inv[k:, k:] * s2) @ contrast.T))
    return pd.DataFrame({"effect": contrast @ beta[k:], "se": se}, index=AGENTS), pd.Series(beta[:k], index=kinds)


work = closed.assign(log_hours=np.log(closed.hours))
work["excess"] = work.log_hours - work.groupby(["category", "priority"]).log_hours.transform("mean")
fair, kind_effect = fair_effects(work)
Z95, ZB = stats.norm.ppf(0.975), stats.norm.ppf(1 - 0.05 / (2 * len(AGENTS)))
true_rel = np.log(pd.Series(SKILL)) - np.log(pd.Series(SKILL)).mean()
league = (
    work.groupby("agent")
    .agg(
        tickets=("hours", "size"),
        technical=("category", lambda s: (s == "Technical").mean()),
        raw_hours=("hours", "mean"),
        same_work=("excess", "mean"),
    )
    .reindex(AGENTS)
)
league["raw vs team"] = league.raw_hours / league.raw_hours.mean()
league["same-work comparison"] = np.exp(league.same_work - league.same_work.mean())
league["model"] = np.exp(fair.effect)
league["low"], league["high"] = np.exp(fair.effect - ZB * fair.se), np.exp(fair.effect + ZB * fair.se)
league["flag"] = np.where(league.low > 1, "slower", np.where(league.high < 1, "faster", ""))
league["truth"] = np.exp(true_rel)
for col in ("raw vs team", "same-work comparison", "model", "truth"):
    league[f"rank: {col}"] = league[col].rank(ascending=False).astype(int)
print(
    league[
        [
            "tickets",
            "technical",
            "raw_hours",
            "raw vs team",
            "same-work comparison",
            "model",
            "low",
            "high",
            "flag",
            "truth",
        ]
    ].to_string(float_format=lambda v: f"{v:,.3f}")
)
print("\nrank, 1 = slowest:")
print(league[[c for c in league if c.startswith("rank")]].to_string())
err = {
    c: float(np.abs(np.log(league[c]) - np.log(league.truth)).mean())
    for c in ("raw vs team", "same-work comparison", "model")
}
print("\naverage error against the planted speed (log points): " + ", ".join(f"{k} {v:.3f}" for k, v in err.items()))

# %% [markdown]
# > **Insight.** Over three years the raw table gets the two slowest agents right and the top of the table wrong.
# > Ana R. appears third-slowest, 2% faster than the team; on the same tickets she is 15% faster (planted: 14%).
# > Diego S. is the fastest agent, 20% faster than the team on the same tickets (planted: 19%), and sits fourth
# > of eight in the raw table, whose best performer is Farid T. Ana and Diego are given 30% Technical tickets;
# > everyone else, 13%.
# >
# > **Insight (an expectation that failed).** The same-work comparison was expected to be visibly biased by the
# > routing. It is not. Its average error against the planted speeds is 0.006 log points, against 0.008 for the
# > model: a tie. Worked out for this routing, the theoretical bias is about 1%, the size of the standard error.
# > The model is kept for two reasons that are not accuracy on this data: it gives the standard errors the flags
# > need, and its answer does not depend on how the tickets were routed.
# >
# > **Insight.** With the limits adjusted for eight comparisons, two agents are flagged slower (Carla M., 38% and
# > Grace W., 29%) and five faster. Only Emma L. cannot be told from the team average.

# %% [markdown]
# **How much history does a fair comparison need?** The same model is refitted on every window of 1, 2, 4, 8,
# 13 and 26 weeks in the three years, and each window is scored on what it would have told a manager.

# %%
week_no = ((work.created_at - pd.Timestamp("2023-01-02")).dt.days // 7).to_numpy()
SLOW = ["Carla M.", "Grace W."]
OTHERS = [a for a in AGENTS if a not in SLOW]
rows = []
for L in (1, 2, 4, 8, 13, 26):
    block, out = week_no // L, []
    for b in range(int((week_no.max() + 1) // L)):
        f = work[block == b]
        eff, _ = fair_effects(f)
        raw = f.groupby("agent").hours.mean().reindex(AGENTS)
        out.append(
            {
                "Carla M. flagged": eff.effect["Carla M."] - ZB * eff.se["Carla M."] > 0,
                "Grace W. flagged": eff.effect["Grace W."] - ZB * eff.se["Grace W."] > 0,
                "someone else flagged, adjusted limits": bool((eff.effect[OTHERS] - ZB * eff.se[OTHERS] > 0).any()),
                "someone else flagged, 95% limits": bool((eff.effect[OTHERS] - Z95 * eff.se[OTHERS] > 0).any()),
                "raw average: slowest two are the right two": set(raw.nlargest(2).index) == set(SLOW),
                "model: slowest two are the right two": set(eff.effect.nlargest(2).index) == set(SLOW),
                "raw average: fastest is Diego S.": raw.idxmin() == "Diego S.",
                "model: fastest is Diego S.": eff.effect.idxmin() == "Diego S.",
                "tickets per agent": len(f) / len(AGENTS),
            }
        )
    rows.append(pd.DataFrame(out).mean().rename(L).to_frame().T.assign(windows=len(out)))
windows = pd.concat(rows)
windows.index.name = "weeks of history"
print(windows.T.to_string(float_format=lambda v: f"{v:,.2f}"))

# %% [markdown]
# > **Insight.** A week is not enough and eight weeks are. On one week of tickets (48 per agent) the model flags
# > Carla M. in 47% of weeks and Grace W. in 26%. On four weeks, 97% and 92%. On eight weeks, always. With the
# > adjusted limits a third agent is wrongly flagged in at most 3% of windows; with ordinary 95% limits, in 5 to
# > 8%.
# >
# > **Insight.** The raw table needs a quarter to do what the model does in a month. Its two slowest agents are the
# > right two in 20% of single weeks, 46% of four-week windows and 79% of eight-week windows. It names Diego S.
# > as fastest in at most 18% of windows, and never once on 26 weeks: more data makes the raw table more
# > confidently wrong about him.
# >
# > **Decision.** Review agents on a rolling eight weeks, with the model and the adjusted limits, and never from a
# > weekly table of averages. Coaching goes to Carla M. and Grace W. Ana R. and Diego S. are the two fastest
# > agents doing the hardest work, and a raw table would have passed both over.

# %% [markdown]
# ## 6 · What an hour costs in satisfaction
#
# The survey has two problems, and the simulator lets both be measured: complaints are slow and unhappy for
# their own reasons, and the customers who answer are not a sample of the customers served.

# %%
R = closed[closed.rating.notna()]
BUCKETS, LABELS = [0, 4, 12, 24, 48, 1e9], [
    "Under 4 hours",
    "4 to 12 hours",
    "12 to 24 hours",
    "1 to 2 days",
    "Over 2 days",
]
bucket_all, bucket_r = pd.cut(closed.hours, BUCKETS, labels=LABELS), pd.cut(R.hours, BUCKETS, labels=LABELS)
speed = pd.DataFrame(
    {
        "survey answers": R.groupby(bucket_r, observed=True).size(),
        "response rate": closed.rating.notna().groupby(bucket_all, observed=True).mean(),
        "rating, survey": R.groupby(bucket_r, observed=True).rating.mean(),
        "rating, everyone (simulator)": closed.groupby(bucket_all, observed=True).true_rating.mean(),
        "rated 1 or 2, survey": (R.rating <= 2).groupby(bucket_r, observed=True).mean(),
        "rated 1 or 2, everyone (simulator)": (closed.true_rating <= 2).groupby(bucket_all, observed=True).mean(),
    }
)
print(speed.to_string(float_format=lambda v: f"{v:,.3f}" if v < 10 else f"{v:,.0f}"))
print(
    f"\noverall: the survey says {R.rating.mean():.2f} with {(R.rating <= 2).mean():.1%} rating 1 or 2; over all customers the simulator has {closed.true_rating.mean():.2f} and {(closed.true_rating <= 2).mean():.1%}"
)


def slope(frame: pd.DataFrame, rating: str, by_category: bool, weights: np.ndarray | None = None) -> tuple[float, float]:
    """Points of rating per doubling of hours to resolve, by (weighted) least squares, optionally within category."""
    cols = [np.ones(len(frame)), np.log2(frame.hours.to_numpy())] + (
        [(frame.category == c).to_numpy(float) for c in CATEGORIES[1:]] if by_category else []
    )
    X, y = np.column_stack(cols), frame[rating].to_numpy()
    w = np.ones(len(frame)) if weights is None else np.asarray(weights, float)
    inv = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = inv @ (X.T @ (w * y))
    meat = X.T @ (X * (w * (y - X @ beta))[:, None] ** 2)
    return float(beta[1]), float(np.sqrt((inv @ meat @ inv)[1, 1]))  # robust (sandwich) standard error


slopes = pd.DataFrame(
    {
        "Survey answers, all categories pooled": slope(R, "rating", False),
        "Survey answers, within category": slope(R, "rating", True),
        "Every customer, within category (simulator)": slope(closed, "true_rating", True),
    },
    index=["points per doubling of hours", "standard error"],
).T
print("\nwhat a doubling of the time to resolve does to the rating:")
print(slopes.to_string(float_format=lambda v: f"{v:+.3f}"))

# %% [markdown]
# > **Insight.** The survey says 3.76 out of 5, with 8.6% of answers at 1 or 2. Over all customers, which only the
# > simulator knows, the figures are 3.89 and 4.9%. The survey overstates the share of unhappy customers by three
# > quarters, because they answer about twice as often. One symptom is visible in real data: the response rate
# > rises from 29% for tickets closed within 4 hours to 39% for tickets that took more than two days.
# >
# > **Insight.** Speed does cost satisfaction. Among tickets that took more than two days, 41% of survey answers
# > are 1 or 2 (29% of all such customers), against 1% for tickets closed within 4 hours. Per doubling of the
# > time to resolve, the rating falls 0.29 points if categories are pooled and 0.27 within category: complaints,
# > slow and unhappy for their own reasons, account for the difference. The true figure is 0.24. Even within
# > category the survey overstates the cost of slowness by 13%, because who answers depends on the answer.

# %% [markdown]
# Nothing in the data says how much more often an unhappy customer answers. What can be done honestly is a
# sensitivity analysis: assume customers who rate 1 or 2 answer $k$ times as often as those who rate 4 or 5
# (and those who rate 3, a quarter of the way between), weight each answer by the inverse, and see how far the
# conclusions move.


# %%
def reweighted(k: float) -> dict:
    """Survey figures if a customer rating 1 or 2 answers k times as often as one rating 4 or 5."""
    w = np.select([R.rating <= 2, R.rating == 3], [1 / k, 1 / (1 + (k - 1) / 4)], 1.0)
    b, se = slope(R, "rating", True, w)
    return {
        "average rating": float(np.average(R.rating, weights=w)),
        "rated 1 or 2": float(np.average(R.rating <= 2, weights=w)),
        "points per doubling of hours": b,
        "standard error": se,
    }


sensitivity = pd.DataFrame({k: reweighted(k) for k in (1.0, 1.5, 2.0, 2.5, 3.0)}).T
sensitivity.index.name = "k"
print(sensitivity.to_string(float_format=lambda v: f"{v:,.3f}"))
print(
    f"\nin the simulator k is {0.55 / 0.28:.2f}; the true figures are {closed.true_rating.mean():.3f}, {(closed.true_rating <= 2).mean():.3f} and {slopes.iloc[2, 0]:+.3f}"
)
p_plan = float((R.rating <= 2).mean())
n_follow_up = int(np.ceil(p_plan * (1 - p_plan) * (stats.norm.ppf(0.975) / 0.02) ** 2))
print(
    f"calls to non-responders needed to measure their share of 1-or-2 ratings within 2 points, planning at the survey's {p_plan:.1%}: {n_follow_up:,}"
)

# %% [markdown]
# > **Insight.** At $k = 2$ the reweighted survey gives 3.89, 4.8% and −0.24: the true values, because in the
# > simulator $k$ is 1.96. Nothing in a help desk's data says which row is the right one. What the table does
# > show is which conclusions depend on it. Across $k$ from 1.5 to 3 the slope moves between −0.25 and −0.22, so
# > "a doubling of the time costs about a quarter of a point" holds whatever $k$ is. The level does not: 3.84 to
# > 3.97.
# >
# > **Decision.** Report the survey as the opinion of those who answered, use its slope and not its level, and
# > measure $k$ once: about 750 calls to a random sample of customers who did not answer give their share of 1
# > and 2 ratings within two points.

# %% [markdown]
# ## 7 · Three levers, compared
#
# Each lever is applied to the closed tickets as a change to their hours, and the missed deadlines are counted
# again. Section 5 gives the size of the first lever, section 4 the scope of the other two. The data has no
# costs, so the comparison is in deadlines and unhappy customers, with "per 100 tickets touched" as a measure of
# how concentrated each lever is.
#
# 1. **Coaching.** The agents flagged as slower are brought to the speed of a team-average agent.
# 2. **A specialist line for Technical.** Technical tickets take 25% less time.
# 3. **An escalation desk.** A ticket that runs past four times the typical time for its kind is picked up and
#    the rest of it takes half as long.

# %%
typical = typical_closed.to_numpy()
hours0, deadline = closed.hours.to_numpy(), closed.deadline.to_numpy()
slow_agents = league.index[league.flag == "slower"].tolist()
coach = closed.agent.map(lambda a: float(np.exp(-fair.effect[a])) if a in slow_agents else 1.0).to_numpy()
LEVERS = {
    "Today": hours0,
    "Coaching the flagged agents": hours0 * coach,
    "Specialist line: Technical 25% faster": np.where(closed.category == "Technical", 0.75 * hours0, hours0),
    "Escalation desk for runaway tickets": np.where(
        hours0 > 4 * typical, 4 * typical + 0.5 * (hours0 - 4 * typical), hours0
    ),
}
LEVERS["All three"] = np.where(
    hours0 * coach * np.where(closed.category == "Technical", 0.75, 1.0) > 4 * typical,
    4 * typical + 0.5 * (hours0 * coach * np.where(closed.category == "Technical", 0.75, 1.0) - 4 * typical),
    hours0 * coach * np.where(closed.category == "Technical", 0.75, 1.0),
)
per_doubling = slopes.loc["Survey answers, within category", "points per doubling of hours"]
unhappy_by_band = (R.rating <= 2).groupby(bucket_r, observed=True).mean().to_numpy()


def unhappy(h: np.ndarray) -> float:
    """Customers expected to rate 1 or 2 if tickets took `h` hours, from the survey's rate in each speed band."""
    return float(unhappy_by_band[np.searchsorted(BUCKETS[1:-1], h, side="left")].sum())


levers = pd.DataFrame(
    {
        name: {
            "resolved within the deadline": float(np.mean(h <= deadline)),
            "missed deadlines avoided a month": float((np.sum(hours0 > deadline) - np.sum(h > deadline)) / 36),
            "tickets touched": float(np.mean(h != hours0)),
            "avoided per 100 tickets touched": float(
                100 * (np.sum(hours0 > deadline) - np.sum(h > deadline)) / max(np.sum(h != hours0), 1)
            ),
            "median hours": float(np.median(h)),
            "90th percentile of hours": float(np.quantile(h, 0.9)),
            "rating, estimated change": float(per_doubling * np.mean(np.log2(h / hours0))),
            "ratings of 1 or 2 avoided a month": float((unhappy(hours0) - unhappy(h)) / 36),
        }
        for name, h in LEVERS.items()
    }
).T
print(
    f"flagged as slower: {', '.join(slow_agents)} | today: {np.sum(hours0 > deadline) / 36:,.0f} missed deadlines and {unhappy(hours0) / 36:,.0f} ratings of 1 or 2 expected a month"
)
print(levers.T.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 2 else f"{v:,.1f}"))

SPEEDUPS = np.arange(0, 55, 5) / 100
technical = (closed.category == "Technical").to_numpy()
sizing = pd.DataFrame(
    {
        s: {
            "resolved within the deadline": np.mean(np.where(technical, (1 - s) * hours0, hours0) <= deadline),
            "Technical within the deadline": np.mean((1 - s) * hours0[technical] <= deadline[technical]),
            "missed deadlines avoided a month": (
                np.sum(hours0 > deadline) - np.sum(np.where(technical, (1 - s) * hours0, hours0) > deadline)
            )
            / 36,
        }
        for s in SPEEDUPS
    }
).T
sizing.index.name = "Technical faster by"
print("\nhow much faster Technical has to be:")
print(sizing.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.1f}"))

# %% [markdown]
# > **Insight.** The specialist line avoids the most missed deadlines: 31 a month, from 85.2% to 87.1% within the
# > deadline, by touching 18% of tickets. Coaching two agents avoids 23 a month. The escalation desk avoids 10,
# > although runaway tickets are 44% of all misses: by the time a ticket can be recognised as runaway, its
# > deadline has usually gone. The desk shortens the tail (90th percentile from 36.7 to 35.0 hours) and rescues
# > few deadlines. All three together reach 89.0%, 64 of the 247 monthly misses.
# >
# > **Insight.** Speed on Technical pays in a straight line, with no threshold to aim for: each 5% is worth about 6
# > missed deadlines a month. At 25% faster, a quarter of Technical tickets still miss (76.6% within the
# > deadline, from 66.0%). Halving the time of every Technical ticket brings them to 86.8% and the desk to
# > 88.9%. No realistic speed-up makes the problem go away; it buys deadlines at a steady price.
# >
# > **Insight.** None of this moves satisfaction much. The estimated gain in the average rating is 0.03, 0.02 and
# > 0.01 points, 0.05 for all three, which by the survey's own rates is 21 of the 129 ratings of 1 or 2
# > expected each month. Speed is a real cause of dissatisfaction and a weak lever on its average.
# >
# > **Decision.** Start coaching now: it needs no budget and is worth 23 deadlines a month. Pilot the specialist
# > line on Technical tickets of medium and high priority, where 2,516 of the 8,895 misses are. Decide the 8-hour
# > promise on Technical-High on its own. Fund the escalation desk only as a customer-experience measure for the
# > longest waits, and promise no satisfaction gain from any of the three.

# %% [markdown]
# **The dashboard's data.** The page's live dashboard is fed by one table: tickets grouped by quarter, category,
# priority and agent, with the sums it needs to recompute every KPI under any filter. The agent chart uses the
# model of section 5: each ticket's log-hours minus the model's benchmark for its kind, so the comparison stays
# fair whatever is filtered.

# %%
tickets["quarter"] = tickets.created_at.dt.year.astype(str) + " Q" + tickets.created_at.dt.quarter.astype(str)
tickets["benchmark"] = (tickets.category + " | " + tickets.priority).map(kind_effect)
CUBE_SQL = """
SELECT CAST(year(created_at) AS VARCHAR)                             AS year,
       quarter, category, priority, agent,
       count(*)                                                      AS tickets,
       count(*) FILTER (WHERE judged)                                AS judged,
       coalesce(sum(missed) FILTER (WHERE judged), 0)                AS missed,
       count(hours)                                                  AS closed,
       coalesce(sum(ln(hours)), 0)                                   AS log_hours,
       coalesce(sum(benchmark) FILTER (WHERE hours IS NOT NULL), 0)  AS log_benchmark,
       count(rating)                                                 AS rated,
       coalesce(sum(rating), 0)                                      AS rating_points
FROM tickets
GROUP BY ALL
ORDER BY ALL
"""
cube = duckdb.sql(CUBE_SQL).df()
cube["met"] = cube.judged - cube.missed
print(f"{len(cube):,} rows for {len(tickets):,} tickets")
print(cube.head(4).to_string(float_format=lambda v: f"{v:,.2f}"))

# %% [markdown]
# ## 8 · Tests


# %%
def test_sql_kpis_match_an_independent_pandas_calculation():
    q = tickets.assign(quarter=tickets.created_at.dt.to_period("Q").astype(str)).groupby("quarter")
    assert (
        np.allclose(kpis.tickets, q.size())
        and np.allclose(kpis.median_hours, q.hours.median())
        and np.allclose(kpis.p90_hours, q.hours.quantile(0.9))
    )
    assert np.allclose(kpis.survey_rating, q.rating.mean()) and np.allclose(
        kpis.still_open, q.resolved_at.apply(lambda s: s.isna().sum())
    )
    expected = J.assign(quarter=J.created_at.dt.to_period("Q").astype(str)).groupby("quarter").missed.mean()
    assert np.allclose(1 - kpis.within_deadline, expected, atol=1e-12)


def test_kaplan_meier_matches_statsmodels_and_a_hand_calculation():
    times, open_share = kaplan_meier(np.array([2.0, 3.0, 3.0, 5.0, 8.0]), np.array([1, 1, 0, 1, 0]))
    assert times.tolist() == [2.0, 3.0, 5.0] and open_share.tolist() == pytest.approx([0.8, 0.6, 0.3])
    rng = np.random.default_rng(0)
    t, c = rng.lognormal(2, 1, 3000), rng.lognormal(2.5, 1, 3000)
    ours_t, ours_s = kaplan_meier(np.minimum(t, c), t <= c)
    ref = SurvfuncRight(np.minimum(t, c), (t <= c).astype(int))
    assert np.allclose(ours_t, ref.surv_times) and np.allclose(ours_s, ref.surv_prob)
    assert km_quantile(np.minimum(t, c), t <= c) == pytest.approx(
        np.exp(2), rel=0.08
    )  # the true median, despite the censoring


def test_without_censoring_kaplan_meier_is_the_empirical_distribution():
    x = np.random.default_rng(1).exponential(5, 999)
    assert km_quantile(x, np.ones(999, bool)) == pytest.approx(np.sort(x)[499])


def test_open_tickets_are_handled_as_stated():
    assert (
        tickets.hours.isna().sum() == tickets.resolved_at.isna().sum() > 0 and (tickets.resolved_at.dropna() < CUTOFF).all()
    )
    assert tickets.rating[tickets.resolved_at.isna()].isna().all()
    open_and_judged = tickets[tickets.hours.isna() & tickets.judged]
    assert (open_and_judged.missed == 1).all() and len(open_and_judged) > 0
    young = tickets[~tickets.judged]
    assert ((CUTOFF - young.created_at).dt.total_seconds() / 3600 < young.deadline).all()


def test_a_week_seen_long_after_is_the_final_value():
    d, e = matured(400)
    assert e.all() and np.allclose(np.sort(d), np.sort(pool.true_hours))
    assert np.allclose(resolved_by(d, e, GRID, "closed"), FINAL_CURVE) and np.allclose(
        resolved_by(d, e, GRID, "km"), FINAL_CURVE
    )
    gaps = (maturity["mean, closed"].iloc[:-1] - maturity.loc["final", "mean, closed"]).abs().to_numpy()
    assert (np.diff(gaps) <= 1e-9).all() and gaps[0] > 10 * gaps[-1]


def test_speed_bands_are_assigned_like_the_table():
    h = np.array([1.0, 4.0, 4.1, 12.0, 30.0, 48.0, 500.0])
    assert np.searchsorted(BUCKETS[1:-1], h, side="left").tolist() == pd.cut(h, BUCKETS, labels=False).tolist()
    assert unhappy(hours0) == pytest.approx(
        len(hours0)
        * np.average(unhappy_by_band, weights=pd.cut(closed.hours, BUCKETS, labels=LABELS).value_counts().reindex(LABELS))
    )


def test_fair_model_matches_statsmodels():
    import statsmodels.formula.api as smf

    ref = smf.ols(
        "log_hours ~ kind + agent",
        work.assign(kind=work.category + " | " + work.priority, agent=pd.Categorical(work.agent, AGENTS)),
    ).fit()
    names = [f"agent[T.{a}]" for a in AGENTS[1:]]
    centre = np.vstack([np.zeros(7), np.eye(7)]) - 1 / 8  # from "against the first agent" to "against the team average"
    assert np.allclose(fair.effect, centre @ ref.params[names].to_numpy(), atol=1e-8) and abs(fair.effect.sum()) < 1e-10
    assert np.allclose(
        fair.se, np.sqrt(np.diag(centre @ ref.cov_params().loc[names, names].to_numpy() @ centre.T)), rtol=1e-6
    )


def test_fair_model_recovers_the_planted_speeds():
    assert ((fair.effect - true_rel).abs() < 4 * fair.se).all()


def test_same_work_scores_centre_on_zero_within_each_kind():
    assert work.groupby(["category", "priority"]).excess.mean().abs().max() < 1e-9


def test_levers_only_ever_shorten_tickets():
    for name, h in LEVERS.items():
        assert (h <= hours0 + 1e-9).all(), name
    assert levers.loc["Today", "missed deadlines avoided a month"] == 0 and levers.loc["Today", "tickets touched"] == 0


def test_slope_recovers_a_planted_effect_and_weights_of_one_change_nothing():
    rng = np.random.default_rng(2)
    f = pd.DataFrame({"hours": rng.lognormal(2, 1, 20_000), "category": rng.choice(CATEGORIES, 20_000)})
    f["r"] = 4 - 0.3 * np.log2(f.hours) - 0.5 * (f.category == "Complaints") + rng.normal(0, 0.5, len(f))
    b, se = slope(f, "r", True)
    assert b == pytest.approx(-0.3, abs=4 * se) and se < 0.01
    assert slope(f, "r", True, np.ones(len(f)))[0] == pytest.approx(b)
    assert reweighted(1.0)["average rating"] == pytest.approx(R.rating.mean())


# The tests below pin the claims made in the text, so that a change to the data or the code that breaks a claim breaks the build.


def test_claim_closed_ticket_figures_flatter_the_latest_week_every_week():
    assert (
        bias.loc["Mean hours, closed tickets", "average error"] < -0.20
        and bias.loc["90th percentile, closed tickets", "average error"] < -0.15
    )
    for row in (
        "Mean hours, closed tickets",
        "Median hours, closed tickets",
        "90th percentile, closed tickets",
        "Within deadline, closed tickets",
    ):
        assert bias.loc[row, "weeks too optimistic"] == 1.0, row
    assert (
        abs(bias.loc["Median hours, Kaplan-Meier", "average error"]) < 0.01
        and bias.loc["90th percentile, Kaplan-Meier", "typical size of error"] < 0.03
    )
    assert 0.25 < bias.loc["90th percentile, Kaplan-Meier", "weeks too optimistic"] < 0.75
    assert (
        abs(bias.loc["Within deadline, deadline passed", "average error"])
        < 0.01
        < bias.loc["Within deadline, closed tickets", "average error"]
    )


def test_claim_the_average_settles_last():
    final = maturity.loc["final"]
    assert (
        maturity.loc[2, "median, closed"] > 0.97 * final["median, closed"]
        and maturity.loc[7, "p90, closed"] > 0.97 * final["p90, closed"]
    )
    assert maturity.loc[14, "mean, closed"] < 0.99 * final["mean, closed"]
    assert abs(maturity.loc[0, "median, Kaplan-Meier"] / final["median, closed"] - 1) < 0.01


def test_claim_where_the_misses_are():
    assert by_cat.miss_rate.idxmax() == by_cat.missed.idxmax() == "Technical" and by_cat.share_of_misses["Technical"] > 0.35
    assert (
        by_prio.miss_rate.idxmax() == "High"
        and by_prio.missed.idxmax() == "Medium"
        and by_prio.share_of_misses.between(0.28, 0.38).all()
    )
    hard = cell.loc[("Technical", "High")]
    assert hard.median_hours > hard.deadline and hard.miss_rate > 0.6
    assert runaway.mean() < 0.10 and closed.missed[runaway].sum() / closed.missed.sum() > 0.40


def test_claim_the_raw_table_misplaces_the_trusted_agents():
    assert league.loc["Ana R.", "rank: raw vs team"] <= 4 and league.loc["Ana R.", "rank: truth"] >= 7
    assert league["raw vs team"].idxmin() != "Diego S." and league.model.idxmin() == league.truth.idxmin() == "Diego S."
    assert set(league.index[league.flag == "slower"]) == set(SLOW) and league.loc["Emma L.", "flag"] == ""


def test_claim_the_same_work_comparison_is_as_accurate_as_the_model_here():
    assert (
        abs(err["same-work comparison"] - err["model"]) < 0.01
        and max(err["same-work comparison"], err["model"]) < 0.02 < err["raw vs team"]
    )


def test_claim_eight_weeks_are_enough_and_one_is_not():
    assert (
        windows.loc[8, "Carla M. flagged"] == 1
        and windows.loc[8, "Grace W. flagged"] == 1
        and windows.loc[1, "Grace W. flagged"] < 0.5
    )
    assert (windows["someone else flagged, adjusted limits"] <= 0.05).all()
    assert (
        windows.loc[4, "raw average: slowest two are the right two"]
        < 0.6
        < 0.9
        < windows.loc[4, "model: slowest two are the right two"]
    )
    assert windows.loc[26, "raw average: fastest is Diego S."] == 0 and windows.loc[26, "model: fastest is Diego S."] == 1


def test_claim_the_survey_overstates_unhappy_customers_and_the_cost_of_slowness():
    assert (R.rating <= 2).mean() > 1.5 * (closed.true_rating <= 2).mean() and R.rating.mean() < closed.true_rating.mean()
    assert speed["response rate"].is_monotonic_increasing
    pooled, within, everyone = slopes["points per doubling of hours"]
    assert pooled < within < everyone < 0 and everyone - within > 2 * slopes["standard error"].iloc[1]


def test_claim_the_reweighting_recovers_the_truth_only_at_the_right_k():
    right, naive = reweighted(0.55 / 0.28), reweighted(1.0)
    assert (
        abs(right["average rating"] - closed.true_rating.mean())
        < 0.02
        < abs(naive["average rating"] - closed.true_rating.mean())
    )
    assert abs(right["points per doubling of hours"] - slopes.iloc[2, 0]) < 0.01
    assert sensitivity["points per doubling of hours"].loc[1.5:3.0].between(-0.26, -0.21).all()


def test_claim_the_ranking_of_the_levers():
    avoided = levers["missed deadlines avoided a month"]
    assert (
        avoided["Specialist line: Technical 25% faster"]
        > avoided["Coaching the flagged agents"]
        > 2 * avoided["Escalation desk for runaway tickets"]
    )
    assert avoided["All three"] < avoided.iloc[1:4].sum() and levers.loc["All three", "rating, estimated change"] < 0.1


def test_dashboard_cube_reproduces_the_notebook():
    assert (
        cube.tickets.sum() == len(tickets)
        and cube.missed.sum() == J.missed.sum()
        and 1 - cube.missed.sum() / cube.judged.sum() == pytest.approx(overall_sla)
    )
    by_agent = cube.groupby("agent")[["log_hours", "log_benchmark", "closed"]].sum().reindex(AGENTS)
    assert np.allclose(
        (by_agent.log_hours - by_agent.log_benchmark) / by_agent.closed, fair.effect, atol=1e-9
    )  # the dashboard's agent chart is the model
    assert cube.rating_points.sum() / cube.rated.sum() == pytest.approx(R.rating.mean())


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **Simulated tickets.** Times are log-normal, an agent's speed is the same in every category and in every
#   month, and tickets do not queue behind each other. Real agents specialise, learn and have bad quarters; the
#   model of section 5 would need an agent-by-category term and a time window, and more tickets to estimate them.
# - **Routing on what the data does not record.** Here tickets are routed on category alone, which the model
#   sees. If the trusted agents also get the harder tickets *within* a category, no adjustment on recorded
#   fields is fair to them. Assigning a share of tickets at random is the only clean fix.
# - **The levers are arithmetic, not experiments.** Each one rewrites the hours of past tickets and leaves the
#   others alone. With a real queue, time saved on one ticket shortens the wait of the next, so the levers are
#   understated; and none has a cost in this data, so the ranking is by deadlines avoided, not by return.
# - **Kaplan-Meier assumes that open tickets are open only because the extract was cut.** It holds here by
#   construction. It fails if tickets are parked, merged or closed administratively: those are not ordinary
#   tickets seen early.
# - **The survey cannot be corrected from inside.** The sensitivity analysis assumes how the response rate
#   depends on the rating, including an arbitrary rule for ratings of 3, and it returns the truth only because
#   the simulator's rule is close to it. The rating also depends on things not simulated: the answer itself,
#   the tone, whether the problem came back.
# - **Calendar hours.** Deadlines and times ignore nights and weekends. A desk that works business hours needs a
#   working calendar before any of these figures means what it says.
# - **Bonferroni is conservative** and treats the eight comparisons as unrelated. With eighty agents a false
#   discovery rate would be the better control.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
clean = lambda values: [None if np.isnan(v) else float(v) for v in values]
results = {
    "n": int(len(tickets)),
    "open": int(tickets.resolved_at.isna().sum()),
    "survey_share": float(tickets.rating.notna().mean()),
    "median": float(closed.hours.median()),
    "mean": float(closed.hours.mean()),
    "p90": float(closed.hours.quantile(0.9)),
    "sla": float(overall_sla),
    "missed": int(J.missed.sum()),
    "missed_month": float(J.missed.sum() / 36),
    "quarters": kpis.to_dict("records"),
    "open_first_monday": float(first["open"].mean()),
    "weeks": int(len(mondays)),
    "bias": records(bias, "figure"),
    "maturity": [{"days": str(k), **{c: float(v) for c, v in row.items()}} for k, row in maturity.iterrows()],
    "grid": GRID.tolist(),
    "curves": {str(d): {"closed": clean(c["closed"]), "km": clean(c["km"])} for d, c in CURVES.items()},
    "final_curve": FINAL_CURVE.tolist(),
    "by_category": records(by_cat, "category"),
    "by_priority": records(by_prio, "priority"),
    "cells": cell.reset_index().to_dict("records"),
    "runaway": {"share": float(runaway.mean()), "misses": float(closed.missed[runaway].sum() / closed.missed.sum())},
    "league": records(league.assign(se=fair.se), "agent"),
    "error": err,
    "windows": records(windows, "weeks"),
    "speed": records(speed, "band"),
    "survey": {
        "rating": float(R.rating.mean()),
        "unhappy": float((R.rating <= 2).mean()),
        "true_rating": float(closed.true_rating.mean()),
        "true_unhappy": float((closed.true_rating <= 2).mean()),
    },
    "slopes": records(slopes, "sample"),
    "sensitivity": records(sensitivity, "k"),
    "follow_up": n_follow_up,
    "levers": records(levers, "lever"),
    "today": {"missed_month": float(np.sum(hours0 > deadline) / 36), "unhappy_month": float(unhappy(hours0) / 36)},
    "sizing": records(sizing, "faster"),
    "slow": slow_agents,
    "cube": {c: cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da02_helpdesk.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | duckdb {version('duckdb')} | statsmodels {version('statsmodels')} | ran in {time.time() - T0:.0f} s"
)
