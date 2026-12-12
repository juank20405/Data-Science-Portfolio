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
# # Bookings performance review, 2023 to 2025
#
# **Question.** Where is a home-services marketplace growing, where is it leaking revenue, and what should it
# fix first?
#
# **Why the obvious analysis fails.**
#
# - **"We booked $19 million, and the average ticket is flat, so prices are holding."** A booking is a promise.
#   Some are cancelled, some have not been served yet, and the marketplace keeps a commission, not the ticket.
#   And an average ticket is a mix of services: it can fall while every price rises.
# - **"Mobile converts at half the rate of desktop; closing the gap is worth millions."** Mobile visitors are
#   not desktop visitors on a smaller screen. They are newer and arrive from different sources. Most of the gap
#   is who they are, and no redesign closes that part.
# - **"Customers who came through the app repeat less."** The app is new, so its customers have had less time
#   to come back. Counting who has "ever" repeated compares cohorts of different ages. And once they are
#   compared fairly, the opposite mistake is waiting: crediting the app with customers it merely attracted.
#
# **Approach.**
#
# 1. Simulate three tables: customers, bookings and a web-analytics funnel. The business exists before 2023; the
#    tables start then.
# 2. Define revenue once, in SQL: booked, served, and the commission kept.
# 3. Decompose revenue growth exactly into volume, mix and price.
# 4. Compare devices on the same visitors (direct standardisation) and find the step that leaks.
# 5. Measure repeat business on cohorts of the same age, and say what the data cannot attribute.
# 6. Put the candidate fixes in the same unit, commission per year, and rank them.
#
# Every query runs in DuckDB and is checked against an independent pandas calculation. All data is simulated;
# nothing comes from an employer or a client.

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
sql = lambda q: duckdb.sql(q).df()

# %% [markdown]
# ## 1 · Three tables
#
# A marketplace that connects households with vetted professionals. Customers book a service for a date, the
# professional does the job, and the marketplace keeps a 20% commission. What is planted:
#
# | Planted | Detail |
# |---|---|
# | Growth in the cheapest service | Cleaning goes from 30% to 46% of first bookings; Moving, the most expensive, from 12% to 6%. Every price rises 4% a year. |
# | Cancellations that depend on the wait | The chance of cancelling grows with the days between booking and service. |
# | A leak on mobile web | At the payment step mobile web completes 60% of attempts; desktop 80%, the app 82%. |
# | Different visitors by device | Mobile web is 70% new visitors, many from paid social. Desktop is 45% new. |
# | A new channel | The app launches in January 2024, so its customers are the youngest. People who will book often anyway are more likely to install it, and the app itself raises repeat bookings by 15%. |
# | Partners who send movers | Referral partners are mostly estate agents. Their customers start with a house move four times as often, and a move is rarely followed by a second booking. |

# %%
CATEGORIES = ["Cleaning", "Plumbing", "Electrical", "Gardening", "Moving", "Handyman"]
PRICE = dict(zip(CATEGORIES, [95.0, 180.0, 210.0, 120.0, 480.0, 140.0]))
MIX0, MIX_SLOPE = np.array([0.30, 0.16, 0.12, 0.14, 0.12, 0.16]), np.array([0.16, -0.03, -0.02, -0.02, -0.06, -0.03])
LEAD_MEAN = dict(zip(CATEGORIES, [5.0, 6.0, 8.0, 9.0, 21.0, 7.0]))
REPEAT_BY_FIRST = dict(zip(CATEGORIES, [1.8, 0.8, 0.7, 1.2, 0.5, 1.0]))
CHANNELS = ["Web", "App", "Phone", "Partner"]
CITIES, SEGMENTS = ["Northport", "Riverton", "Eastfield", "Lakeside", "Hillcrest"], [
    "Household",
    "Landlord",
    "Small business",
]
START, CUTOFF, TAKE_RATE = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-01-01"), 0.20
DAYS = (CUTOFF - START).days


WARMUP, APP_LAUNCH = 730, 1 / 3  # customers acquired in 2021-22 are already there; the app launches in January 2024


def make_marketplace(n: int = 64_000, seed: int = 11) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Customers, their bookings in 2023-2025 as the tables stand on the cut-off date, and what only the simulator knows."""
    rng = np.random.default_rng(seed)
    calendar = pd.date_range(START - pd.Timedelta(days=WARMUP), periods=WARMUP + DAYS)
    weight = np.concatenate([np.full(WARMUP, 0.8), np.linspace(1.0, 1.6, DAYS)]) * (
        1 + 0.25 * np.isin(calendar.month, [3, 4, 5, 9])
    )
    day = rng.choice(WARMUP + DAYS, n, p=weight / weight.sum()) - WARMUP
    t = np.clip(day / DAYS, 0, 1)
    appetite = rng.normal(0, 1, n)  # how often this customer needs help at home: unobserved
    app = np.where(t >= APP_LAUNCH, 0.12 + 0.30 * (t - APP_LAUNCH) / (1 - APP_LAUNCH), 1e-12)
    rest = 1 - np.where(t >= APP_LAUNCH, app, 0.0)
    logits = np.column_stack([np.log(0.50 * rest), np.log(app) + 0.5 * appetite, np.log(0.30 * rest), np.log(0.20 * rest)])
    channel = (logits + rng.gumbel(size=logits.shape)).argmax(1)
    segment = rng.choice(3, n, p=[0.88, 0.07, 0.05])
    customers = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "acquired_at": START + pd.to_timedelta(day, unit="D"),
            "first_channel": np.array(CHANNELS)[channel],
            "city": rng.choice(CITIES, n, p=[0.30, 0.24, 0.18, 0.16, 0.12]),
            "segment": np.array(SEGMENTS)[segment],
        }
    )

    def category_at(tt: np.ndarray, from_partner: np.ndarray) -> np.ndarray:
        p = MIX0 + np.outer(tt, MIX_SLOPE)
        p[:, 4] *= np.where(from_partner, 4.0, 1.0)  # partners are mostly estate agents: they send people who are moving
        return (np.log(p) + rng.gumbel(size=p.shape)).argmax(1)

    first_cat = category_at(t, channel == 3)
    base_rate = (
        0.9
        * np.exp(0.6 * appetite)
        * np.array([REPEAT_BY_FIRST[CATEGORIES[c]] for c in first_cat])
        * np.array([1.0, 3.5, 5.0])[segment]
    )
    rate = base_rate * np.where(channel == 1, 1.15, 1.0)  # the app itself raises repeat bookings by 15%
    repeats = rng.poisson(rate * (DAYS - day) / 365)
    who = np.repeat(np.arange(n), repeats)
    rep_day = day[who] + rng.random(len(who)) * (DAYS - day[who])
    rep_t = np.clip(rep_day / DAYS, 0, 1)
    rep_cat = np.where(rng.random(len(who)) < 0.7, first_cat[who], category_at(rep_t, np.zeros(len(who), bool)))
    rep_channel = np.where(rng.random(len(who)) < 0.65, channel[who], rng.choice(4, len(who), p=[0.40, 0.30, 0.18, 0.12]))
    rep_channel = np.where((rep_channel == 1) & (rep_t < APP_LAUNCH), 0, rep_channel)
    b = pd.DataFrame(
        {
            "customer_id": np.concatenate([np.arange(n), who]),
            "day": np.concatenate([day + rng.random(n), rep_day]),
            "cat": np.concatenate([first_cat, rep_cat]),
            "ch": np.concatenate([channel, rep_channel]),
            "is_first": np.concatenate([np.ones(n, bool), np.zeros(len(who), bool)]),
        }
    )
    b = b[b.day >= 0].reset_index(drop=True)  # the tables start in January 2023
    m = len(b)
    category = np.array(CATEGORIES)[b.cat]
    lead = np.ceil(rng.exponential(pd.Series(category).map(LEAD_MEAN).to_numpy())).astype(int)
    discount = np.where(
        b.is_first & (rng.random(m) < 0.40),
        0.10,
        np.where(rng.random(m) < np.array([0.08, 0.12, 0.05, 0.30])[b.ch], 0.20, 0.0),
    )
    list_price = pd.Series(category).map(PRICE).to_numpy() * 1.04 ** (b.day.to_numpy() / 365) * rng.lognormal(0, 0.35, m)
    p_cancel = np.clip(0.04 + 0.012 * lead, None, 0.45) * np.array([1.0, 1.1, 0.8, 1.0])[b.ch]
    cancels = rng.random(m) < p_cancel
    booked_at = START + pd.to_timedelta(b.day.to_numpy(), unit="D")
    service_date = (booked_at + pd.to_timedelta(lead, unit="D")).normalize()
    cancelled_at = booked_at + pd.to_timedelta(rng.random(m) * lead, unit="D")
    status = np.where(
        cancels & (cancelled_at < CUTOFF), "cancelled", np.where(service_date < CUTOFF, "completed", "upcoming")
    )
    bookings = pd.DataFrame(
        {
            "booking_id": np.arange(m),
            "customer_id": b.customer_id.to_numpy(),
            "booked_at": booked_at,
            "service_date": service_date,
            "category": category,
            "channel": np.array(CHANNELS)[b.ch],
            "lead_days": lead,
            "discount": discount,
            "amount": np.round(list_price * (1 - discount), 2),
            "status": status,
        }
    )
    bookings = bookings[bookings.booked_at < CUTOFF].sort_values("booked_at").reset_index(drop=True)
    truth = pd.DataFrame({"customer_id": np.arange(n), "rate": rate, "rate_without_the_app": base_rate})
    return (
        customers,
        bookings.merge(customers[["customer_id", "city", "segment", "first_channel"]], on="customer_id"),
        truth,
    )


DEVICES, VISITORS, SOURCES = (
    ["Desktop", "Mobile web", "App"],
    ["New", "Returning"],
    ["Organic", "Paid search", "Paid social", "Email", "Direct"],
)
NEW_SHARE = {"Desktop": 0.45, "Mobile web": 0.70, "App": 0.15}
SOURCE_SHARE = {  # within device and visitor type
    ("Desktop", "New"): [0.34, 0.30, 0.12, 0.04, 0.20],
    ("Desktop", "Returning"): [0.25, 0.12, 0.03, 0.20, 0.40],
    ("Mobile web", "New"): [0.22, 0.18, 0.46, 0.03, 0.11],
    ("Mobile web", "Returning"): [0.24, 0.10, 0.14, 0.22, 0.30],
    ("App", "New"): [0.20, 0.10, 0.30, 0.05, 0.35],
    ("App", "Returning"): [0.05, 0.02, 0.03, 0.25, 0.65],
}
P_VIEW = dict(zip(SOURCES, [0.21, 0.25, 0.12, 0.30, 0.275]))
P_PAY_STEP = {"Desktop": 0.80, "Mobile web": 0.60, "App": 0.82}


def make_funnel(monthly_sessions: float, seed: int = 12) -> pd.DataFrame:
    """Web analytics: one row per month, device, visitor type and source, with counts at each funnel step."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, month in enumerate(pd.period_range("2023-01", "2025-12", freq="M")):
        t = k / 35
        app = 0.10 + 0.15 * (k - 12) / 23 if k >= 12 else 0.0
        web = np.array([0.42 - 0.12 * t, 0.48 - 0.03 * t])
        device_share = np.append(web / web.sum() * (1 - app), app)
        for d, device in enumerate(DEVICES):
            for visitor in VISITORS:
                v_share = NEW_SHARE[device] if visitor == "New" else 1 - NEW_SHARE[device]
                for s, source in enumerate(SOURCES):
                    sessions = rng.poisson(
                        monthly_sessions * (1 + 0.5 * t) * device_share[d] * v_share * SOURCE_SHARE[(device, visitor)][s]
                    )
                    viewed = rng.binomial(
                        sessions,
                        P_VIEW[source] * (1.25 if visitor == "Returning" else 1.0) * (1.05 if device == "App" else 1.0),
                    )
                    started = rng.binomial(
                        viewed, (0.30 if visitor == "New" else 0.44) * (0.95 if device == "Mobile web" else 1.0)
                    )
                    payment = rng.binomial(
                        started, (0.55 if visitor == "New" else 0.66) * (0.93 if device == "Mobile web" else 1.0)
                    )
                    booked = rng.binomial(payment, P_PAY_STEP[device])
                    rows.append((month.to_timestamp(), device, visitor, source, sessions, viewed, started, payment, booked))
    return pd.DataFrame(
        rows, columns=["month", "device", "visitor", "source", "sessions", "viewed", "started", "payment", "booked"]
    )


customers, bookings, truth = make_marketplace()
digital_2025 = int(((bookings.booked_at.dt.year == 2025) & bookings.channel.isin(["Web", "App"])).sum())
trial = make_funnel(100_000)
funnel = make_funnel(
    100_000 * digital_2025 / trial[trial.month.dt.year == 2025].booked.sum()
)  # sized so that the funnel's 2025 bookings are the digital bookings of the bookings table
print(
    f"{len(customers):,} customers | {len(bookings):,} bookings | funnel table: {len(funnel):,} rows, {funnel.sessions.sum() / 1e6:.1f} million sessions"
)
print(bookings.status.value_counts(normalize=True).round(3).to_dict())
print(bookings.head(3).drop(columns=["booking_id"]).to_string(index=False))

# %% [markdown]
# ## 2 · Revenue, defined once
#
# Four numbers are routinely called "revenue" in a marketplace, and they differ by a factor of six:
#
# - **Booked value**: the ticket of everything booked in the period, whatever happened next.
# - **Served value**: the ticket of jobs done in the period.
# - **Commission**: the 20% of served value the marketplace keeps. This is its revenue.
# - **Pipeline**: bookings made and neither served nor cancelled yet. It is not revenue of any period so far.
#
# The year of a booking is the year it was made; the year of served value and commission is the year of the job.

# %%
KPI_SQL = f"""
WITH booked AS (
    SELECT year(booked_at) AS year,
           count(*)                                        AS bookings,
           count(DISTINCT customer_id)                     AS customers,
           sum(amount)                                     AS booked_value,
           avg(CASE WHEN status = 'cancelled' THEN 1.0 ELSE 0.0 END) FILTER (WHERE status <> 'upcoming') AS cancel_rate,
           sum(amount) FILTER (WHERE status = 'upcoming')  AS pipeline
    FROM bookings GROUP BY 1
), served AS (
    SELECT year(service_date) AS year,
           count(*)                                        AS jobs,
           sum(amount)                                     AS served_value,
           sum(amount) * {TAKE_RATE}                       AS commission,
           avg(amount)                                     AS average_ticket
    FROM bookings WHERE status = 'completed' GROUP BY 1
)
SELECT * FROM booked JOIN served USING (year) ORDER BY year
"""
kpis = sql(KPI_SQL)
print(kpis.to_string(index=False, float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"))
growth = (
    kpis.set_index("year")[["bookings", "booked_value", "served_value", "commission", "average_ticket"]]
    .pct_change()
    .dropna()
)
print("\ngrowth on the year before:")
print(growth.to_string(float_format=lambda v: f"{v:+.1%}"))

# %% [markdown]
# > **Insight.** In 2025 the marketplace booked \$19.4 million, served \$16.5 million and kept \$3.3 million. The
# > first number is the one on the sales dashboard and the last is the revenue: a factor of six. Another
# > \$0.49 million is booked for dates after the cut-off and belongs to no period yet.
# >
# > **Insight.** Commission grew 51% and then 41%, in step with bookings. The average ticket slipped from \$168 to
# > \$167 to \$166, which reads as prices standing still. They are not standing still, as the next section shows.

# %% [markdown]
# ## 3 · Why the average ticket falls while every price rises
#
# Served value is jobs times average ticket, and the average ticket is a mix of services. The change between
# two years splits exactly into three parts. With $Q$ jobs, $s_i$ the share of service $i$ and $p_i$ its average
# ticket:
#
# $$\Delta R = \underbrace{(Q_1 - Q_0)\,\bar p_0}_{\text{volume}} + \underbrace{Q_1 \sum_i (s_{1i} - s_{0i})\,p_{0i}}_{\text{mix}} + \underbrace{Q_1 \sum_i s_{1i}\,(p_{1i} - p_{0i})}_{\text{price}}$$
#
# The three terms add up to the change with nothing left over, which is what makes the decomposition worth
# doing in SQL next to the KPIs.

# %%
PVM_SQL = """
WITH by_cat AS (
    SELECT category,
           count(*) FILTER (WHERE year(service_date) = {y0})     AS q0,
           count(*) FILTER (WHERE year(service_date) = {y1})     AS q1,
           avg(amount) FILTER (WHERE year(service_date) = {y0})  AS p0,
           avg(amount) FILTER (WHERE year(service_date) = {y1})  AS p1
    FROM bookings WHERE status = 'completed' GROUP BY 1
), shares AS (
    SELECT *, q0 / sum(q0) OVER () AS s0, q1 / sum(q1) OVER () AS s1,
           sum(q0) OVER () AS jobs0, sum(q1) OVER () AS jobs1, sum(q0 * p0) OVER () / sum(q0) OVER () AS pbar0
    FROM by_cat
)
SELECT category, q0, q1, p0, p1, s0, s1,
       (jobs1 - jobs0) * pbar0 * s0      AS volume,   -- the volume effect, allocated to services by their old share
       jobs1 * (s1 - s0) * p0            AS mix,
       jobs1 * s1 * (p1 - p0)            AS price,
       q1 * p1 - q0 * p0                 AS change
FROM shares ORDER BY q1 DESC
"""


def pvm(y0: int, y1: int) -> pd.DataFrame:
    """Volume, mix and price effects on served value between two years, by service."""
    return sql(PVM_SQL.format(y0=y0, y1=y1)).set_index("category")


pvm_25 = pvm(2024, 2025)
done_by_year = bookings[bookings.status == "completed"].groupby(bookings.service_date.dt.year).size()
print(pvm_25.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 2 else f"{v:,.0f}"))
effects = pd.DataFrame(
    {f"{y0} to {y1}": pvm(y0, y1)[["volume", "mix", "price", "change"]].sum() for y0, y1 in ((2023, 2024), (2024, 2025))}
).T
effects["jobs"] = [done_by_year[y1] / done_by_year[y0] - 1 for y0, y1 in ((2023, 2024), (2024, 2025))]
effects["served value"] = [
    (pvm(y0, y1).q1 * pvm(y0, y1).p1).sum() / (pvm(y0, y1).q0 * pvm(y0, y1).p0).sum() - 1
    for y0, y1 in ((2023, 2024), (2024, 2025))
]
effects["mix, per job"], effects["price, per job"] = effects.mix / [
    done_by_year[2024],
    done_by_year[2025],
], effects.price / [done_by_year[2024], done_by_year[2025]]
print("\nserved value, change on the year before:")
print(effects.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 2 else f"{v:,.0f}"))
ticket = (
    bookings[bookings.status == "completed"]
    .assign(year=lambda d: d.service_date.dt.year)
    .pivot_table(index="year", columns="category", values="amount", aggfunc="mean")[CATEGORIES]
)
ticket["All services"] = bookings[bookings.status == "completed"].groupby(bookings.service_date.dt.year).amount.mean()
print("\naverage ticket by service and year:")
print(ticket.to_string(float_format=lambda v: f"{v:,.0f}"))

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))
e25 = effects.loc["2024 to 2025"]
base = (pvm_25.q0 * pvm_25.p0).sum()
levels = np.cumsum([base, e25.volume, e25.mix, e25.price])
axes[0].bar(
    ["2024", "Volume", "Mix", "Price", "2025"],
    [base, e25.volume, e25.mix, e25.price, levels[-1]],
    bottom=[0, base, levels[1], levels[2], 0],
    color=["C4", "C0", "C1", "C0", "C4"],
)
axes[0].set(title="Served value, 2024 to 2025 ($)", ylim=(0.6 * base, 1.06 * levels[-1]))
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v / 1e6:.0f}M")
index = ticket / ticket.iloc[0] * 100
for c in CATEGORIES:
    axes[1].plot(index.index, index[c], color="C0", alpha=0.45, lw=1.2)
axes[1].plot(index.index, index["All services"], color="C1", lw=2.4, marker="o")
axes[1].annotate(
    "each service",
    (2025, index[CATEGORIES].iloc[-1].mean()),
    xytext=(6, 0),
    textcoords="offset points",
    va="center",
    fontsize=8,
    color="C0",
)
axes[1].annotate(
    "all services",
    (2025, index["All services"].iloc[-1]),
    xytext=(6, 0),
    textcoords="offset points",
    va="center",
    fontsize=8,
    color="C1",
)
axes[1].set(title="Average ticket, 2023 = 100", xticks=[2023, 2024, 2025], xlim=(2022.8, 2025.6))
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** Every service raised its average ticket by about 4% a year, and the average ticket of the business
# > fell. From 2024 to 2025 served value grew \$4.78 million: \$4.91 million from more jobs, \$0.68 million from
# > higher prices, and minus \$0.82 million from the mix. The mix cost \$8 per job and price added \$7.
# >
# > **Insight.** The mix effect is almost one service. Cleaning went from 45% to 49% of jobs and house moves, at
# > \$541 a job, from 7.4% to 5.8%. Moves alone account for minus \$0.80 million.
# >
# > **Decision.** Report price and mix separately every quarter, next to the average ticket. And put one
# > question to the commercial team: is the fall in the share of moves a choice, a supply problem or lost demand?
# > At 20% commission it is worth \$160,000 a year, the size of the largest fix in section 7.

# %% [markdown]
# ## 4 · The mobile gap, on the same visitors
#
# The raw comparison takes all sessions of each device. The fair one asks what each device's conversion would be
# **if it received desktop's visitors**: the same proportions of new and returning visitors from each source.
# That is direct standardisation, with desktop's mix as the reference:
#
# $$\text{standardised rate}_d = \sum_{c} w_c \, r_{d,c}, \qquad w_c = \frac{\text{desktop sessions in cell } c}{\text{desktop sessions}}$$
#
# where a cell $c$ is a visitor type and a source, and $r_{d,c}$ is device $d$'s conversion in that cell.

# %%
FUNNEL_SQL = """
WITH cells AS (
    SELECT device, visitor, source, sum(sessions) AS sessions, sum(viewed) AS viewed, sum(started) AS started,
           sum(payment) AS payment, sum(booked) AS booked
    FROM funnel WHERE year(month) = 2025 GROUP BY ALL
), reference AS (
    SELECT visitor, source, sessions / sum(sessions) OVER () AS w FROM cells WHERE device = 'Desktop'
)
SELECT device,
       sum(sessions)                                   AS sessions,
       sum(booked) / sum(sessions)                     AS raw_conversion,
       sum(w * booked / sessions)                      AS standardised_conversion,
       sum(viewed) / sum(sessions)                     AS step_view,
       sum(started) / sum(viewed)                      AS step_start,
       sum(payment) / sum(started)                     AS step_reach_payment,
       sum(booked) / sum(payment)                      AS step_pay,
       sum(w * viewed / sessions)                      AS std_view,
       sum(w * started / viewed)                       AS std_start,
       sum(w * payment / started)                      AS std_reach_payment,
       sum(w * booked / payment)                       AS std_pay
FROM cells JOIN reference USING (visitor, source)
GROUP BY device ORDER BY sessions DESC
"""
dev = sql(FUNNEL_SQL).set_index("device").reindex(DEVICES)
print(
    dev[["sessions", "raw_conversion", "standardised_conversion"]].to_string(
        float_format=lambda v: f"{v:,.4f}" if v < 2 else f"{v:,.0f}"
    )
)
gap_raw = dev.raw_conversion["Desktop"] - dev.raw_conversion["Mobile web"]
gap_std = dev.standardised_conversion["Desktop"] - dev.standardised_conversion["Mobile web"]
print(
    f"\nmobile web against desktop: raw gap {gap_raw:.2%} points, on the same visitors {gap_std:.2%} points ({gap_std / gap_raw:.0%} of the raw gap)"
)
steps = dev[["std_view", "std_start", "std_reach_payment", "std_pay"]].rename(
    columns=lambda c: c.replace("std_", "").replace("_", " ")
)
print("\nstep-by-step completion on desktop's visitors:")
print(steps.to_string(float_format=lambda v: f"{v:.3f}"))
mix = (
    funnel[funnel.month.dt.year == 2025]
    .groupby(["device", "visitor"])
    .sessions.sum()
    .unstack()
    .pipe(lambda d: d.div(d.sum(1), axis=0))
    .reindex(DEVICES)
)
social = (
    funnel[funnel.month.dt.year == 2025]
    .groupby(["device", "source"])
    .sessions.sum()
    .unstack()
    .pipe(lambda d: d.div(d.sum(1), axis=0))
    .reindex(DEVICES)["Paid social"]
)
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.4))
x = np.arange(3)
axes[0].bar(x - 0.2, 100 * dev.raw_conversion, 0.4, color="C4", label="all sessions")
axes[0].bar(x + 0.2, 100 * dev.standardised_conversion, 0.4, color="C0", label="on desktop's visitors")
axes[0].set(title="Sessions that end in a booking (%)", xticks=x, xticklabels=DEVICES)
axes[0].legend(fontsize=8)
for i, (d, colour) in enumerate(zip(DEVICES, ["C4", "C1", "C0"])):
    axes[1].bar(np.arange(4) + 0.27 * (i - 1), 100 * steps.loc[d], 0.27, color=colour, label=d)
axes[1].set(
    title="Completion of each step, same visitors (%)",
    xticks=np.arange(4),
    xticklabels=["views a service", "starts", "reaches payment", "pays"],
)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print("\nwho visits: " + ", ".join(f"{d} {mix.loc[d, 'New']:.0%} new, {social[d]:.0%} from paid social" for d in DEVICES))

# %% [markdown]
# > **Insight.** Mobile web converts 2.5% of sessions against 5.4% on desktop, a gap of 2.9 points. On desktop's
# > visitors mobile web would convert 3.6%: the gap is 1.8 points. So 38% of the gap is who the visitors are (70%
# > new, 36% from paid social, against 45% and 7% on desktop), and no redesign closes that part.
# >
# > **Insight.** The app looks 44% better than desktop (7.8% against 5.4%). On the same visitors it is 8% better
# > (5.8%). Its headline conversion is mostly its audience: 85% returning visitors.
# >
# > **Insight.** The part that is the device sits in one step. On the same visitors, mobile web matches desktop at
# > viewing a service, and is a little behind at starting a booking (0.36 against 0.38) and at reaching payment
# > (0.57 against 0.61). At the payment step it completes 60% of attempts against 80%.
# >
# > **Decision.** The work is the mobile payment step, not "mobile conversion". Section 7 sizes it.

# %% [markdown]
# ## 5 · Do app customers come back?
#
# Three ways of asking, by the channel of a customer's first booking:
#
# 1. **Ever repeated**: the share with more than one booking to date. Cohorts of different ages are compared.
# 2. **Repeated within 180 days**, for customers acquired at least 180 days before the cut-off. Every customer
#    is given the same time.
# 3. **The same, on the same first service**: standardised to the overall mix of first services, since a first
#    booking for cleaning leads to a second far more often than one for a house move.

# %%
COHORT_SQL = """
WITH ordered AS (
    SELECT b.customer_id, c.first_channel, c.acquired_at, b.category, b.booked_at,
           row_number() OVER (PARTITION BY b.customer_id ORDER BY b.booked_at)      AS n,
           lead(b.booked_at) OVER (PARTITION BY b.customer_id ORDER BY b.booked_at) AS next_at
    FROM bookings b JOIN customers c USING (customer_id)
    WHERE c.acquired_at >= TIMESTAMP '2023-01-01'            -- customers whose first booking is in the table
), firsts AS (
    SELECT *, next_at IS NOT NULL AS ever, coalesce(next_at <= booked_at + INTERVAL 180 DAY, false) AS within_180,
           acquired_at <= TIMESTAMP '2026-01-01' - INTERVAL 181 DAY AS full_window
    FROM ordered WHERE n = 1
), mix AS (
    SELECT category, count(*) / sum(count(*)) OVER () AS w FROM firsts WHERE full_window GROUP BY 1
), by_cat AS (
    SELECT first_channel, category, avg(CASE WHEN within_180 THEN 1.0 ELSE 0.0 END) AS r
    FROM firsts WHERE full_window GROUP BY ALL
), standardised AS (
    SELECT first_channel, sum(w * r) AS within_180_same_first_service FROM by_cat JOIN mix USING (category) GROUP BY 1
)
SELECT first_channel,
       count(*)                                                                   AS customers,
       avg(date_diff('day', acquired_at, TIMESTAMP '2026-01-01')) / 30.4          AS months_since_first,
       avg(CASE WHEN category = 'Moving' THEN 1.0 ELSE 0.0 END)                   AS first_booking_is_a_move,
       avg(CASE WHEN ever THEN 1.0 ELSE 0.0 END)                                  AS ever_repeated,
       avg(CASE WHEN within_180 THEN 1.0 ELSE 0.0 END) FILTER (WHERE full_window) AS within_180_days,
       any_value(within_180_same_first_service)                                   AS within_180_same_first_service
FROM firsts JOIN standardised USING (first_channel)
GROUP BY first_channel ORDER BY customers DESC
"""
cohort = sql(COHORT_SQL).set_index("first_channel").reindex(CHANNELS)
print(cohort.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.1f}"))

# What only the simulator can say: how much of the app's advantage the app causes.
full_window = customers.acquired_at.between(START, CUTOFF - pd.Timedelta(days=181))
is_app = (customers.first_channel == "App") & full_window
p180 = lambda rate: 1 - np.exp(-rate * 180 / 365)
app_truth = {
    "app customers, as they are": float(p180(truth.rate[is_app]).mean()),
    "the same customers without the app's effect": float(p180(truth.rate_without_the_app[is_app]).mean()),
}
print("\nsimulator, expected 180-day repeat rate: " + " | ".join(f"{k} {v:.3f}" for k, v in app_truth.items()))

# %% [markdown]
# > **Insight.** "Ever repeated" ranks the app last: 61% against 69% for web and phone. Its customers have had 9.5
# > months on average and the others 18.6. Given the same 180 days, the app is first by ten points (56% against
# > 46%).
# >
# > **Insight.** Partners look worst on the fair measure too (41%), and that is not about partners: 28% of their
# > customers start with a house move, against 8 to 9% elsewhere. On the same first service partners are level
# > with web and phone (45%), and the app's lead narrows to nine points.
# >
# > **Insight (what the data cannot say).** Nine points is not what the app does. In the simulator the same app
# > customers would repeat at 53% without the app's effect, against 57% with it: four points are caused by the
# > app and the rest is who installs it. Nothing in these three tables separates the two.
# >
# > **Decision.** Report repeat business on a fixed window and on the same first service, and do not fund app
# > installs on the strength of the nine points. The effect of the app is a question for an experiment: offer
# > the install to a random half of new web customers and compare.

# %% [markdown]
# ## 6 · Who the revenue comes from, and where bookings are lost
#
# Two short queries that size the remaining candidates: how concentrated the commission is, and how
# cancellations depend on the wait between booking and service.

# %%
CONCENTRATION_SQL = f"""
WITH per_customer AS (
    SELECT customer_id, any_value(segment) AS segment, sum(amount) * {TAKE_RATE} AS commission
    FROM bookings WHERE status = 'completed' GROUP BY 1
), ranked AS (
    SELECT *, ntile(10) OVER (ORDER BY commission DESC) AS decile FROM per_customer
)
SELECT decile, count(*) AS customers, sum(commission) AS commission,
       sum(commission) / sum(sum(commission)) OVER () AS share,
       avg(CASE WHEN segment <> 'Household' THEN 1.0 ELSE 0.0 END) AS landlords_and_businesses
FROM ranked GROUP BY 1 ORDER BY 1
"""
deciles = sql(CONCENTRATION_SQL).set_index("decile")
print(deciles.head(3).to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"))
by_segment = (
    bookings[bookings.status == "completed"]
    .groupby("segment")
    .agg(customers=("customer_id", "nunique"), commission=("amount", lambda a: a.sum() * TAKE_RATE))
    .reindex(SEGMENTS)
)
by_segment["share of customers"], by_segment["share of commission"] = (
    by_segment.customers / by_segment.customers.sum(),
    by_segment.commission / by_segment.commission.sum(),
)
print()
print(by_segment.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"))

CANCEL_SQL = """
SELECT CASE WHEN lead_days <= 3 THEN '1 to 3 days' WHEN lead_days <= 7 THEN '4 to 7 days' WHEN lead_days <= 14 THEN '8 to 14 days'
            WHEN lead_days <= 28 THEN '15 to 28 days' ELSE 'Over 28 days' END  AS wait,
       min(lead_days)                                                          AS first_day,
       count(*)                                                                AS bookings,
       avg(CASE WHEN status = 'cancelled' THEN 1.0 ELSE 0.0 END)               AS cancel_rate,
       sum(amount) FILTER (WHERE status = 'cancelled')                         AS value_cancelled
FROM bookings
WHERE service_date < TIMESTAMP '2026-01-01' AND year(booked_at) = 2025   -- only bookings whose service date has passed: the outcome is known
GROUP BY 1 ORDER BY first_day
"""
cancel = sql(CANCEL_SQL).set_index("wait").drop(columns="first_day")
cancel["share of value cancelled"] = cancel.value_cancelled / cancel.value_cancelled.sum()
print()
print(cancel.to_string(float_format=lambda v: f"{v:,.3f}" if v < 2 else f"{v:,.0f}"))

# %% [markdown]
# > **Insight.** A tenth of the customers bring 37% of the commission, and more than half of that tenth are
# > landlords and small businesses, who are 13% of customers and 32% of commission.
# >
# > **Insight.** Cancellations climb with the wait: 6% for jobs booked one to three days ahead, 17% at one to two
# > weeks, 41% beyond four weeks. Bookings made more than two weeks ahead are 13% of bookings and 42% of the value
# > cancelled.

# %% [markdown]
# ## 7 · What to fix first
#
# Each candidate is put in the same unit: commission per year at 2025 volumes. A booking gained is worth the 2025
# average ticket of digital bookings, times the share of bookings that end up served, times the commission.
#
# - **Mobile payment step.** In each cell of visitor type and source, mobile web completes the payment step at
#   desktop's rate. The naive version, "mobile web converts like desktop", is shown beside it.
# - **Long waits.** Bookings made more than 14 days ahead cancel at the rate of those made 8 to 14 days ahead,
#   as a deposit or a reminder sequence might achieve. This is an assumption about what such a measure can do,
#   stated as one, and shown at half that effect too.

# %%
f25 = funnel[funnel.month.dt.year == 2025]
cells = f25.groupby(["device", "visitor", "source"])[["sessions", "viewed", "started", "payment", "booked"]].sum()
desk, mob = cells.loc["Desktop"], cells.loc["Mobile web"]
extra_step = float((mob.payment * (desk.booked / desk.payment - mob.booked / mob.payment)).sum())
extra_naive = float(mob.sessions.sum() * (desk.booked.sum() / desk.sessions.sum() - mob.booked.sum() / mob.sessions.sum()))
digital25 = bookings[
    (bookings.booked_at.dt.year == 2025) & bookings.channel.isin(["Web", "App"]) & (bookings.status != "upcoming")
]
value_per_booking = float(digital25.amount.mean() * (digital25.status == "completed").mean() * TAKE_RATE)
b25 = bookings[(bookings.booked_at.dt.year == 2025) & (bookings.service_date < CUTOFF)]
long_wait = b25[b25.lead_days > 14]
target_rate = float((b25[(b25.lead_days >= 8) & (b25.lead_days <= 14)].status == "cancelled").mean())
saved_value = float(long_wait.amount.sum() * ((long_wait.status == "cancelled").mean() - target_rate))
commission_2025 = float(kpis.set_index("year").commission[2025])
fixes = pd.DataFrame(
    {
        "Mobile payment step at desktop's rate, same visitors": {
            "bookings a year": extra_step,
            "commission a year": extra_step * value_per_booking,
        },
        "Half of that": {"bookings a year": extra_step / 2, "commission a year": extra_step / 2 * value_per_booking},
        'Naive: "mobile web converts like desktop"': {
            "bookings a year": extra_naive,
            "commission a year": extra_naive * value_per_booking,
        },
        "Long waits cancel like 8-to-14-day bookings": {
            "bookings a year": len(long_wait) * ((long_wait.status == "cancelled").mean() - target_rate),
            "commission a year": saved_value * TAKE_RATE,
        },
        "Half of that ": {
            "bookings a year": len(long_wait) * ((long_wait.status == "cancelled").mean() - target_rate) / 2,
            "commission a year": saved_value * TAKE_RATE / 2,
        },
    }
).T
fixes["share of 2025 commission"] = fixes["commission a year"] / commission_2025
print(
    f"a digital booking gained is worth ${value_per_booking:,.2f} of commission | 2025 commission ${commission_2025:,.0f}"
)
print(fixes.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 2 else f"{v:,.0f}"))
CLOSED = np.arange(0, 101, 10) / 100
closing = pd.DataFrame(
    {
        "bookings a year": CLOSED * extra_step,
        "commission a year": CLOSED * extra_step * value_per_booking,
        "mobile web conversion": mob.booked.sum() / mob.sessions.sum() + CLOSED * extra_step / mob.sessions.sum(),
    },
    index=CLOSED,
)

# %% [markdown]
# > **Insight.** Fixing the mobile payment step is worth about \$177,000 of commission a year, 5.4% of 2025
# > commission. The naive sizing, "mobile web converts like desktop", promises \$609,000: 3.4 times as much, and
# > two thirds of it is not a fix anyone can ship.
# >
# > **Insight.** Bringing long-wait cancellations down to the level of one-to-two-week bookings is worth \$95,000,
# > and that figure rests on an assumption about what a deposit or reminders can do. At half its effect, the
# > mobile fix (\$88,000) is still level with the cancellation measure at full effect.
# >
# > **Decision.** First the mobile payment step, measured with an A/B test on that step alone. Then a deposit
# > trial on bookings made more than two weeks ahead, in one city. Neither figure includes the cost of the work.

# %% [markdown]
# **The dashboard's data.** The page's live dashboard reads one table: bookings grouped by the quarter they were
# made, service, channel and city, with the sums it needs to recompute every figure under any filter.

# %%
CUBE_SQL = f"""
SELECT CAST(year(booked_at) AS VARCHAR)                                              AS year,
       CAST(year(booked_at) AS VARCHAR) || ' Q' || CAST(quarter(booked_at) AS VARCHAR) AS quarter,
       category, channel, city,
       count(*)                                                                      AS bookings,
       count(*) FILTER (WHERE status <> 'upcoming')                                  AS decided,
       count(*) FILTER (WHERE status = 'cancelled')                                  AS cancelled,
       count(*) FILTER (WHERE status = 'completed')                                  AS jobs,
       coalesce(sum(amount) FILTER (WHERE status = 'completed'), 0)                  AS served,
       coalesce(sum(amount) FILTER (WHERE status = 'completed'), 0) * {TAKE_RATE}    AS commission
FROM bookings
GROUP BY ALL
ORDER BY ALL
"""
cube = sql(CUBE_SQL)
print(f"{len(cube):,} rows for {len(bookings):,} bookings")

# %% [markdown]
# ## 8 · Tests


# %%
done = bookings[bookings.status == "completed"]


def test_kpis_match_pandas():
    k = kpis.set_index("year")
    by_booked = bookings.groupby(bookings.booked_at.dt.year)
    assert (
        np.allclose(k.bookings, by_booked.size())
        and np.allclose(k.booked_value, by_booked.amount.sum())
        and np.allclose(k.customers, by_booked.customer_id.nunique())
    )
    known = bookings[bookings.status != "upcoming"]
    assert np.allclose(k.cancel_rate, (known.status == "cancelled").groupby(known.booked_at.dt.year).mean())
    by_served = done.groupby(done.service_date.dt.year).amount
    assert (
        np.allclose(k.served_value, by_served.sum())
        and np.allclose(k.commission, TAKE_RATE * by_served.sum())
        and np.allclose(k.average_ticket, by_served.mean())
    )


def test_volume_mix_and_price_add_up_exactly():
    for y0, y1 in ((2023, 2024), (2024, 2025)):
        t = pvm(y0, y1)
        served = done.groupby(done.service_date.dt.year).amount.sum()
        assert (t.volume + t.mix + t.price).sum() == pytest.approx(served[y1] - served[y0], rel=1e-10)
        assert t.change.sum() == pytest.approx(served[y1] - served[y0], rel=1e-10) and t.mix.sum() != 0


def test_pvm_on_a_case_worked_by_hand():
    global bookings
    keep = bookings
    try:  # two services; 10 jobs become 20; the cheap one goes from half to three quarters; prices up 10%
        rows = [("A", 2024, 100.0)] * 5 + [("B", 2024, 300.0)] * 5 + [("A", 2025, 110.0)] * 15 + [("B", 2025, 330.0)] * 5
        bookings = pd.DataFrame(rows, columns=["category", "y", "amount"]).assign(
            status="completed", service_date=lambda d: pd.to_datetime(d.y.astype(str) + "-06-01")
        )
        t = pvm(2024, 2025)
        assert (
            t.volume.sum() == pytest.approx(2000)
            and t.mix.sum() == pytest.approx(-1000)
            and t.price.sum() == pytest.approx(20 * (0.75 * 10 + 0.25 * 30))
        )
    finally:
        bookings = keep


def test_standardised_conversion_matches_pandas_and_is_raw_for_the_reference():
    assert dev.standardised_conversion["Desktop"] == pytest.approx(dev.raw_conversion["Desktop"])
    w = desk.sessions / desk.sessions.sum()
    for d in DEVICES:
        c = cells.loc[d]
        assert dev.standardised_conversion[d] == pytest.approx(float((w * c.booked / c.sessions).sum()))
        assert dev.raw_conversion[d] == pytest.approx(c.booked.sum() / c.sessions.sum())


def test_funnel_counts_only_ever_shrink():
    assert (
        (funnel.sessions >= funnel.viewed).all()
        and (funnel.viewed >= funnel.started).all()
        and (funnel.started >= funnel.payment).all()
        and (funnel.payment >= funnel.booked).all()
    )


def test_cohort_query_matches_pandas():
    recent = customers[customers.acquired_at >= START].set_index("customer_id")
    b = bookings[bookings.customer_id.isin(recent.index)].sort_values("booked_at")
    first = b.groupby("customer_id").head(1).set_index("customer_id")
    second = b[b.groupby("customer_id").cumcount() == 1].set_index("customer_id").booked_at.reindex(first.index)
    within = (second - first.booked_at) <= pd.Timedelta(days=180)
    full = recent.acquired_at.reindex(first.index) <= CUTOFF - pd.Timedelta(days=181)
    assert np.allclose(cohort.ever_repeated, second.notna().groupby(first.first_channel).mean().reindex(CHANNELS))
    assert np.allclose(cohort.within_180_days, within[full].groupby(first.first_channel[full]).mean().reindex(CHANNELS))
    w = first.category[full].value_counts(normalize=True)
    r = within[full].groupby([first.first_channel[full], first.category[full]]).mean().unstack()
    assert np.allclose(cohort.within_180_same_first_service, (r * w).sum(axis=1).reindex(CHANNELS))


def test_the_funnel_is_sized_to_the_bookings_table_and_the_app_starts_in_2024():
    assert funnel[funnel.month.dt.year == 2025].booked.sum() == pytest.approx(digital_2025, rel=0.03)
    assert funnel[(funnel.device == "App") & (funnel.month < "2024-01-01")].sessions.sum() == 0
    assert not ((bookings.channel == "App") & (bookings.booked_at < "2024-01-01")).any()


def test_deciles_and_cancellations_match_pandas():
    per = done.groupby("customer_id").amount.sum().sort_values(ascending=False) * TAKE_RATE
    top = per.iloc[: int(np.ceil(len(per) / 10))]
    assert deciles.share[1] == pytest.approx(top.sum() / per.sum(), rel=1e-9) and deciles.share.sum() == pytest.approx(1)
    assert cancel.loc["Over 28 days", "cancel_rate"] == pytest.approx(
        (b25[b25.lead_days > 28].status == "cancelled").mean()
    )
    assert cancel.bookings.sum() == len(b25)


def test_statuses_are_consistent_with_the_cut_off():
    assert (bookings.booked_at < CUTOFF).all() and (bookings[bookings.status == "completed"].service_date < CUTOFF).all()
    assert (bookings[bookings.status == "upcoming"].service_date >= CUTOFF).all() and set(bookings.status) == {
        "completed",
        "cancelled",
        "upcoming",
    }


# The tests below pin the claims made in the text.


def test_claim_four_numbers_called_revenue_and_a_ticket_that_hides_price_rises():
    k = kpis.set_index("year")
    assert 5.5 < k.booked_value[2025] / k.commission[2025] < 6.5 and k.pipeline[2025] > 0
    assert (growth.average_ticket < 0).all() and (ticket[CATEGORIES].pct_change().dropna() > 0.01).all().all()


def test_claim_the_mix_cancels_the_price_rise_and_is_mostly_moves():
    e = effects.loc["2024 to 2025"]
    assert e.mix < 0 < e.price < -e.mix and e.volume + e.mix + e.price == pytest.approx(e.change)
    assert pvm_25.mix["Moving"] < 0.9 * e.mix < 0 and pvm_25.s1["Cleaning"] > pvm_25.s0["Cleaning"]


def test_claim_the_mobile_gap_is_part_audience_and_one_step():
    assert 0.5 < gap_std / gap_raw < 0.75
    assert steps.loc["Mobile web", "pay"] < 0.65 < 0.78 < steps.loc["Desktop", "pay"]
    assert (
        steps.loc["Desktop", ["view", "start", "reach payment"]]
        - steps.loc["Mobile web", ["view", "start", "reach payment"]]
    ).abs().max() < 0.05
    assert (
        dev.raw_conversion["App"] > 1.3 * dev.raw_conversion["Desktop"]
        and dev.standardised_conversion["App"] < 1.15 * dev.raw_conversion["Desktop"]
    )


def test_claim_the_app_is_last_on_the_naive_measure_and_first_on_the_fair_one():
    assert (
        cohort.ever_repeated.idxmin() == "App"
        and cohort.within_180_days.idxmax() == "App"
        and cohort.within_180_days.idxmin() == "Partner"
    )
    assert abs(cohort.within_180_same_first_service["Partner"] - cohort.within_180_same_first_service["Web"]) < 0.015
    caused = app_truth["app customers, as they are"] - app_truth["the same customers without the app's effect"]
    observed = cohort.within_180_same_first_service["App"] - cohort.within_180_same_first_service["Web"]
    assert 0.25 < caused / observed < 0.65


def test_claim_concentration_and_cancellations():
    assert deciles.share[1] > 0.33 and deciles.landlords_and_businesses[1] > 0.5
    assert (
        by_segment["share of customers"].iloc[1:].sum() < 0.15 and by_segment["share of commission"].iloc[1:].sum() > 0.28
    )
    assert cancel.cancel_rate.is_monotonic_increasing
    long = cancel.loc[["15 to 28 days", "Over 28 days"]]
    assert long.bookings.sum() / cancel.bookings.sum() < 0.15 and long["share of value cancelled"].sum() > 0.38


def test_claim_the_order_of_the_fixes():
    c = fixes["commission a year"]
    assert c.iloc[0] > c.iloc[3] > 0 and c.iloc[1] > 0.85 * c.iloc[3] and c.iloc[2] > 3 * c.iloc[0]


def test_dashboard_cube_reproduces_the_kpis():
    k = kpis.set_index("year")
    by_year = cube.groupby("year")[["bookings", "decided", "cancelled", "served"]].sum()
    assert np.allclose(by_year.bookings, k.bookings) and np.allclose(by_year.cancelled / by_year.decided, k.cancel_rate)
    assert cube.served.sum() == pytest.approx(done.amount.sum()) and cube.commission.sum() == pytest.approx(
        done.amount.sum() * TAKE_RATE
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **Two systems that are not joined.** The funnel comes from web analytics and the bookings from the order
#   system. The sizing multiplies a count from one by an average value from the other; it cannot follow a
#   session to its commission.
# - **Standardisation removes only what is recorded.** Visitor type and source are adjusted for. Intent is not:
#   someone on a phone on a bus is not the same visitor as the same person at a desk. The standardised gap is
#   therefore the most a redesign could close, and an A/B test of the payment step is what measures it.
# - **Who installs the app is not random.** The fair comparison still mixes the app's effect with its
#   customers' appetite. The simulator puts the causal share near 40%; real data cannot, without an experiment.
# - **The long-wait measure is an assumption.** Nothing here shows that a deposit brings a five-week booking down
#   to the cancellation rate of a ten-day one, and in real data the wait is tangled with the service (moves are
#   booked far ahead). A trial in one city is the honest next step.
# - **Volume, mix and price depend on the level of detail.** At the level of six services, "price" still
#   contains the mix of job sizes within a service. A finer breakdown moves value from price to mix.
# - **A flat 20% commission, no refunds, no shortage of professionals, no costs.** The ranking is by commission
#   gained, not by return on the work.
# - **The 180-day window drops the newest customers**, six months of them, which is exactly the group a growing
#   channel cares about. A survival curve would use them; the fixed window is the version a sales team can read.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
by_quarter = done.assign(quarter=done.service_date.dt.year.astype(str) + " Q" + done.service_date.dt.quarter.astype(str))
share_q = (
    by_quarter.groupby(["quarter", "category"]).size().unstack()[CATEGORIES].pipe(lambda d: d.div(d.sum(axis=1), axis=0))
)
ticket_q = by_quarter.pivot_table(index="quarter", columns="category", values="amount", aggfunc="mean")[CATEGORIES]
monthly = done.groupby(done.service_date.dt.to_period("M")).amount.sum() * TAKE_RATE
results = {
    "customers": int(len(customers)),
    "bookings": int(len(bookings)),
    "sessions": int(funnel.sessions.sum()),
    "take_rate": TAKE_RATE,
    "kpis": kpis.to_dict("records"),
    "growth": records(growth, "year"),
    "pvm": records(pvm_25, "category"),
    "effects": records(effects, "years"),
    "ticket": records(ticket, "year"),
    "quarters": share_q.index.tolist(),
    "share_by_quarter": {c: share_q[c].tolist() for c in CATEGORIES},
    "ticket_by_quarter": {c: ticket_q[c].tolist() for c in CATEGORIES},
    "ticket_all_by_quarter": by_quarter.groupby("quarter").amount.mean().tolist(),
    "monthly_commission": monthly.tolist(),
    "devices": records(dev, "device"),
    "gap": {"raw": float(gap_raw), "standardised": float(gap_std)},
    "visitors": {d: {"new": float(mix.loc[d, "New"]), "paid_social": float(social[d])} for d in DEVICES},
    "cohort": records(cohort, "channel"),
    "app_truth": app_truth,
    "deciles": records(deciles, "decile"),
    "segments": records(by_segment, "segment"),
    "cancel": records(cancel, "wait"),
    "fixes": records(fixes, "fix"),
    "value_per_booking": value_per_booking,
    "commission_2025": commission_2025,
    "closing": records(closing, "closed"),
    "cube": {c: cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da01_bookings.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | duckdb {version('duckdb')} | ran in {time.time() - T0:.0f} s"
)
