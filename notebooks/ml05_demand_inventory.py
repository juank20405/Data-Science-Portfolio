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
# # Demand forecast and replenishment: how much to order for every product in every store
#
# **Question.** A chain of 20 convenience stores restocks 25 products from one warehouse. Every Monday each store
# orders enough to last until the following week's lorry. Order too little and the shelf is empty on Saturday; order
# too much and the back room fills with stock that costs money to keep. How much should each store order of each
# product?
#
# **How this notebook is written.** It is a story in 15 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# The project is also a tour of forecasting: sixteen ways of forecasting a series, from "tomorrow will be like
# today" to three recurrent neural networks, are each applied to the same series, compared with a test, and kept or
# discarded with a stated reason. The same is done with three ways of deciding an order: the rule of thumb, the
# classic (s, S) rule and two agents that learn by trial and error. Chapter 14 is a glossary of all 79 terms, defined
# by what they did here.
#
# All data is simulated. The simulator is part of the project, so what customers really wanted on a day when the
# shelf was empty, the true effect of a promotion and the date a competitor opened next door are known, and every
# method can be checked against them. Nothing comes from an employer or a client.

# %% tags=["setup"]
import json
import logging
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as st
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p05_demand)
from mlkit import forecast as fc  # noqa: E402
from mlkit import groups, recurrent, stats, story  # noqa: E402
from mlkit import inventory as inv  # noqa: E402
from mlkit import repeated as rep  # noqa: E402
from mlkit import timeseries as ts  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p05_demand.data_gen import simulate as sim  # noqa: E402
from p05_demand.src import features as F  # noqa: E402
from p05_demand.src import league as L  # noqa: E402
from p05_demand.src import prepare as P  # noqa: E402
from p05_demand.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
for noisy in ("cmdstanpy", "prophet"):
    logging.getLogger(noisy).setLevel(logging.ERROR)
ipytest.autoconfig()
pd.set_option("display.width", 170, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
WEEK, HORIZON, PROTECTION = 7, F.HORIZON, sim.PROTECTION
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

chain = sim.simulate()  # the whole chain: the till file, stores, products, prices, the calendar, and the truth behind them
hidden = chain.arrays  # what only the simulator knows; never used to build anything, only to score
truth = hidden["demand"].astype(float)  # what customers wanted, every store-product and day
VALID, TEST, END = (
    sim.split_days()[k] for k in ("valid", "test", "end")
)  # first day of the validation weeks, of the test weeks, and the end
dates = pd.DatetimeIndex(chain.calendar["date"])

# %% [markdown]
# ## 1 · Executive summary
#
# - **The decision.** Order from a forecast that knows the promotion plan (LightGBM), with a safety stock sized from the
#   forecast's own misses, instead of today's rule of 13 days of the 28-day average. Over 25 test weeks that no model saw,
#   the two ways of being wrong cost **$1,571** a week instead of **$2,994**: **$1,423** a week less (95% interval $1,257
#   to $1,609), about **$74,019** a year for the 20 stores.
# - **Both mistakes shrink at once.** The fill rate goes from **97.1%** to **99.4%** while the stock held falls from
#   **7.6** to **5.7** days of sales. A saving that traded one for the other would not count.
# - **How good the forecast is.** For one product in one store on one day, LightGBM misses by **29.9%** of the units
#   (WAPE) and the 28-day average behind today's rule by **40.5%**. No forecast can go below **28.7%** here: that much is
#   the randomness of customers.
# - **Information beat sophistication.** Sixteen ways of forecasting were run on the same series. The seven that are told
#   the promotion plan score a MASE of **0.73 to 0.77**; the nine that are not, **0.88 to 1.11**. Exponential smoothing
#   and ARIMA do no better than the 28-day average, and three recurrent networks (RNN, LSTM, GRU) land inside the leading
#   group, not ahead of it.
# - **The simplest good model nearly won.** Series by series, the tests cannot separate LightGBM from a Poisson regression
#   fitted one product at a time. The rule stated before looking was: keep the more complex model only if its orders are
#   cheaper by more than chance. They are, by **$103** a week, so LightGBM stays and the regression is the second opinion.
# - **The till does not record demand.** A shelf that sells out records what was sold, not what was wanted. Taking sales
#   as demand puts a promotion at **1.76** times normal sales; treating a sold-out day as "at least this much" gives
#   **2.03**; the simulator planted **2.04**. Every model learned from the repaired history.
# - **Reinforcement learning was tried and not adopted.** In a one-product shop small enough to solve exactly, a
#   Q-learning agent needed two million simulated days to end **0.7%** cheaper than the classic (s, S) rule, which is two
#   numbers a store manager can read. Two policy-gradient agents did not reach the rule at all.
# - **What this does not show.** The data is simulated and the two costs are assumptions. With the cost of keeping stock
#   halved or doubled, or the goodwill lost on an empty shelf removed or doubled, the saving runs from **$943** to
#   **$1,937** a week. The method transfers; the dollar figures do not.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **The decision.** Every Monday morning each store sends one order per product to the warehouse. The lorry arrives
# on Wednesday morning, and the next one a week later, so an order has to cover nine days of sales: the two days
# until it arrives and the seven until the next delivery. The decision is one number per store, product and week:
# the stock to order up to.
#
# **Today's rule.** Take the average daily sales of the last 28 days and order up to 13 days of it: 9 days of cover
# plus 4 days of safety, the same for every product. It needs no model, and it is the baseline to beat.
#
# **The KPI.** The cost of the two ways of being wrong, in dollars per week: the margin and goodwill lost on empty
# shelves, plus the cost of keeping stock. Along the way the usual operations KPIs are reported: fill rate, OTIF,
# inventory turnover, days of inventory and forecast accuracy.

# %%
chapter("2 · Business understanding")
costs = pd.DataFrame(
    {
        "the mistake": ["ordering too little", "ordering too much"],
        "what happens": [
            "the shelf is empty before the next lorry; the customer buys the product somewhere else, and some of the rest of the basket with it",
            "the stock sits in a small back room: money tied up, shelf space taken, handling, and some of it written off",
        ],
        "what it costs here": [
            f"the margin of the unit plus {sim.GOODWILL:.0%} of its price in goodwill: about $1.50 for a $2.20 bottle of cola",
            f"{sim.HOLDING_RATE:.1%} of what the unit cost, per day it stays: half a cent a day for the same bottle",
        ],
        "who notices": ["the customer, at once", "the finance team, at the end of the quarter"],
    }
)
guide(costs)
explain(
    "What success looks like, decided before looking at the data",
    why="a forecasting project can report a better error and change nothing in the stores. Fixing the yardstick first avoids that: a forecast is only "
    "worth having if the orders it produces cost less than the orders of today's rule.",
    good="the new orders lower the weekly cost of empty shelves plus stock by an amount whose 95% interval excludes zero, on weeks the model has never seen, "
    "and the fill rate does not fall.",
    bad="a forecast that is more accurate on average and still orders too little before a promotion, or a saving that comes only from carrying less stock "
    "while more customers find the shelf empty.",
    here="an empty shelf costs about 300 times more per unit than a day of storage, so the two mistakes are far from symmetric: the chain should run out rarely, "
    "and the question is how little stock that takes. The baseline is the rule the chain uses today. Because the data is simulated, one more yardstick exists that "
    "no real project has: what customers wanted on the days the shelf was empty. It is used only to score.",
    plain="the test is not whether the forecast is close. It is whether the orders that come out of it leave fewer empty shelves and less money sitting in the back room.",
    topics=["CRISP-DM", "baseline"],
)

# %% [markdown]
# ## 3 · The data: a simulator with a known truth
#
# The chain is generated by `data_gen/simulate.py`. It first builds what customers wanted to buy each day from causes
# it knows exactly, then runs today's ordering rule for three years, and hands over what the till recorded. What it
# plants, and what a good method should therefore find, is listed below.

# %%
chapter("3 · The data: a simulator with a known truth")
planted = pd.DataFrame(
    [
        (
            "a level for each store and product",
            "store size, and how well each product does in each store",
            "20 stores x 25 products = 500 series",
        ),
        (
            "growth",
            f"each series grows by about {sim.GROWTH[0]:.0%} a year, some more and some less",
            "a different trend per series",
        ),
        (
            "local conditions that wander",
            "road works, a new office nearby, a manager who cares: nobody records them",
            "about ±12%, fading over months",
        ),
        (
            "a weekly rhythm",
            "snacks and soft drinks peak on Saturday, hot drinks on weekdays; city-centre stores are quiet at weekends",
            "three profiles x three kinds of location",
        ),
        (
            "a yearly rhythm",
            "ice cream peaks in July and almost stops in January; soup does the opposite",
            "from none (household) to x5 (ice cream)",
        ),
        (
            "public holidays",
            "drinks and snacks sell more on a holiday and the day before; Christmas Day has short opening hours",
            "six holidays a year",
        ),
        (
            "promotions",
            f"a price cut of {sim.PROMO_CUT:.0%} for a week with a display at the entrance, then a quieter week",
            f"{sim.PROMO_SHARE:.0%} of weeks for 19 of the 25 products",
        ),
        (
            "the shelf price and the competitor's",
            "the chain follows the competitor's price: the gap between them never lasts",
            "both wander; the gap comes back within weeks",
        ),
        (
            "a competitor opens next door",
            f"five stores lose {sim.BREAK_DROP:.0%} of their sales from one Monday on",
            f"week {sim.BREAK_WEEK} of 156",
        ),
        (
            "products that sell rarely",
            "phone cables, batteries, motor oil: nothing on most days; umbrellas sell when it rains",
            "4 of the 25 products",
        ),
    ],
    columns=["what moves the demand", "how", "how much"],
)
guide(planted)
flaws = pd.DataFrame(
    [
        (
            "sales stop when the shelf is empty",
            "what customers wanted beyond the stock is never recorded; the till only shows what was sold",
            f"{(hidden['lost'] > 0).mean():.1%} of store-product-days",
            "chapter 6",
        ),
        (
            "records lost in transfer",
            "the nightly file misses some records for no reason (MCAR)",
            f"{sim.P_MCAR:.1%} of records",
            "chapter 6",
        ),
        (
            "old tills",
            f"{sim.OLD_TILLS} stores have old tills that drop records at weekends, when the shop is busy (MAR)",
            f"{sim.P_MAR:.0%} of their weekend records",
            "chapter 6",
        ),
        (
            "rows loaded twice",
            "the nightly load ran twice for a few rows",
            f"{sim.P_DUPLICATE:.1%} of rows",
            "chapter 4: removed",
        ),
        (
            "rain",
            "umbrellas sell on rainy days and the file has no weather column",
            "a cause that stays unknown",
            "chapters 4 and 8",
        ),
    ],
    columns=["flaw of the file", "what happens", "how much", "where it is dealt with"],
)
guide(flaws)
for name, dictionary in (
    ("sales", sim.SALES_DICTIONARY),
    ("stores", sim.STORE_DICTIONARY),
    ("products", sim.PRODUCT_DICTIONARY),
    ("market", sim.MARKET_DICTIONARY),
):
    guide(pd.DataFrame({f"column ({name})": list(dictionary), "what it is": list(dictionary.values())}))
explain(
    "The truth the simulator plants",
    why="with real sales nobody knows what would have been sold had the shelf been full, or what a promotion truly added, so methods can only be compared "
    "by indirect signs. Here the right answers exist, and each method can be marked against them. That is the one advantage of simulated data, and the "
    "notebook uses it all the time.",
    good="a simulator realistic enough to be hard: effects that multiply each other, counts more scattered than the textbook distribution, causes nobody "
    "recorded, and a till file with the flaws of a real one.",
    bad="smooth curves with a little noise on top, which any method forecasts well and which teach nothing about which method to trust.",
    here=f"{sim.N_STORES} stores, {sim.N_PRODUCTS} products and {sim.DAYS:,} days ({sim.WEEKS} whole weeks from {dates[0]:%d %B %Y} to {dates[-1]:%d %B %Y}). "
    f"The last {sim.TEST_WEEKS} weeks are the test: nothing is fitted, chosen or tuned on them. The {sim.VALID_WEEKS} weeks before are for tuning. "
    f"The seed is {SEED}: the same chain comes out on every run.",
    plain="the answers are in a sealed envelope. The methods work from the till file alone, and at the end the envelope is opened to see who was right.",
    topics=["seed", "reproducibility"],
)
show_source(
    sim.simulate,
    "The generator: stores, products, prices, the expected demand, what customers wanted, what the till recorded, and the flaws",
)
print(
    f"{len(chain.sales):,} rows in the till file · {sim.N_SERIES} store-products · {sim.DAYS:,} days · {int(truth.sum()):,} units wanted · {int(hidden['sold'].sum()):,} sold"
)
chain.sales.head(5)
# %% [markdown]
# ## 4 · A first look: rhythm, promotions and products that sell rarely
#
# Before any model, the till file is looked at as it is: what is plainly wrong, how sales move through the week and
# the year, what a promotion does, and which products hardly sell. Each of these will come back as a modelling choice.
# Only the first 130 weeks are looked at. The last 26 are the test, and a pattern seen there would no longer be a
# forecast.

# %%
chapter("4 · A first look: rhythm, promotions and products that sell rarely")
tidy, report = P.clean(chain.sales)  # rows loaded twice are dropped; nothing else is touched yet
panel = P.to_panel(
    tidy, chain.stores, chain.products, chain.calendar, chain.market
)  # one row per store-product, one column per day
series, units = panel.series, panel.units  # units: recorded sales, empty (NaN) where the record was lost
N = len(series)
family_of = series["family"].to_numpy()
FAMILIES = list(sim.FAMILIES)
weekday, week_of = panel.calendar["weekday"].to_numpy(), panel.calendar["week"].to_numpy()
recorded = np.nan_to_num(units)[
    :, :TEST
]  # lost records count as zero in this first look only; the test weeks are not looked at
weekday_past, PAST_WEEKS = weekday[:TEST], TEST // WEEK
guide(pd.DataFrame({"the file as it arrived": list(report), "rows": [f"{v:,}" for v in report.values()]}))

weekly_chain = recorded.sum(0).reshape(-1, WEEK).sum(1)
smooth = pd.Series(weekly_chain).rolling(13, center=True).mean()
week_start = dates[:TEST:WEEK]
fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.25})
ax = axes[0]
ax.plot(week_start, weekly_chain / 1_000, color=GREY, lw=1.1, label="units sold per week")
ax.plot(week_start, smooth / 1_000, color=BLUE, lw=2.2, label="moving average of 13 weeks")
ax.set_ylabel("thousand units a week")
ax.set_title("The whole chain, week by week")
ax.set_xticks(
    pd.to_datetime(["2023-01-01", "2023-07-01", "2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01"])
)
ax.set_xticklabels(["Jan 23", "Jul 23", "Jan 24", "Jul 24", "Jan 25", "Jul 25", "Jan 26"])
ax.legend(loc="lower right")
ax = axes[1]
year_week = np.arange(PAST_WEEKS) % 52
for family, colour in zip(("Soft drinks", "Ice cream", "Hot drinks", "Household"), (BLUE, ORANGE, GREEN, GREY)):
    by_week = recorded[family_of == family].sum(0).reshape(-1, WEEK).sum(1)
    profile = pd.Series(by_week).groupby(year_week).mean()
    ax.plot(profile.index + 1, 100 * profile / profile.mean(), color=colour, label=family)
ax.axhline(100, color=INK, lw=0.8, ls=":")
ax.set_xlabel("week of the year")
ax.set_ylabel("index (average week = 100)")
ax.set_title("The year, by product family")
ax.set_ylim(20, 300)
ax.legend(ncol=2, fontsize=8, loc="upper left")
plt.show()
first_year, second_year, third_half, second_half = (
    weekly_chain[:52].sum(),
    weekly_chain[52:104].sum(),
    weekly_chain[104:130].sum(),
    weekly_chain[52:78].sum(),
)
explain(
    "The first chart of any forecasting project: the series itself",
    why="a forecast model can only use patterns that are there. Plotting the total shows which ones to expect: a trend, a rhythm that repeats every year, "
    "weeks that stand out. The moving average is the simplest tool for it: averaging 13 weeks cancels what changes from week to week and leaves what changes slowly.",
    good="patterns that repeat (they can be learned) and few surprises that do not (they cannot).",
    bad="a series that changes level for reasons nobody can name, or a history too short to see a full year twice.",
    here=f"the chain sells about {weekly_chain.mean() / 1_000:.0f} thousand units a week. The moving average shows a summer peak every year (drinks and ice cream) and "
    f"a level that rose {second_year / first_year - 1:.1%} from the first year to the second. The first half of the third year is {abs(third_half / second_half - 1):.1%} "
    f"{'above' if third_half > second_half else 'below'} the first half of the second, for a reason the chart does not give (chapter 5 finds it). Families do not share the year: ice cream sells "
    f"{recorded[family_of == 'Ice cream'].sum(0).reshape(-1, WEEK).sum(1)[[26, 78]].mean() / recorded[family_of == 'Ice cream'].sum(0).reshape(-1, WEEK).sum(1)[[1, 53, 105]].mean():.1f} "
    "times more in the first week of July than in the second week of January, hot drinks do the opposite, and household products ignore the calendar. "
    "One model for the whole chain would average those away, so the forecast has to be made product by product.",
    plain="sales breathe with the seasons, each product in its own way. Whatever forecasts them has to know what time of year it is.",
    topics=["EDA", "moving averages"],
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.5), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})
ax = axes[0]
weekday_share = {}
for family, colour in zip(("Soft drinks", "Snacks", "Hot drinks", "Household"), (BLUE, ORANGE, GREEN, GREY)):
    by_day = recorded[family_of == family].sum(0)
    profile = np.array([by_day[weekday_past == d].mean() for d in range(WEEK)])
    ax.plot(WEEKDAYS, 100 * profile / profile.mean(), marker="o", color=colour, label=family)
ax.axhline(100, color=INK, lw=0.8, ls=":")
ax.set_ylabel("index (average day = 100)")
ax.set_title("The week, by product family")
ax.legend(ncol=2, fontsize=8)
for (
    family
) in FAMILIES:  # how much of the day-to-day variation does the weekday explain, once the slow movements are removed?
    by_day = pd.Series(recorded[family_of == family].sum(0))
    ratio = (by_day / by_day.rolling(28, center=True, min_periods=14).mean()).to_numpy()
    weekday_share[family] = groups.eta_squared({WEEKDAYS[d]: ratio[weekday_past == d] for d in range(WEEK)})[0]
weekday_share = pd.Series(weekday_share).sort_values()
ax = axes[1]
ax.barh(weekday_share.index, weekday_share.values, color=BLUE)
for y, v in enumerate(weekday_share.values):
    ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=8.5)
ax.set_xlim(0, 1)
ax.set_xlabel("eta squared: share of the daily variation explained by the weekday")
ax.set_title("How much the weekday explains")
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "The weekly rhythm, and eta squared to say how strong it is",
    why="daily sales repeat every seven days. Eta squared puts a number on it: of all the variation from one day to the next, the share that disappears once "
    "the day of the week is known. It tells how much a model gains from knowing the weekday, family by family.",
    good="a high eta squared: the weekday alone removes most of the uncertainty, and even the simplest seasonal forecast will do well.",
    bad="an eta squared near zero: the weekday tells nothing, so a model that insists on a weekly pattern only copies noise.",
    here=f"snacks and soft drinks peak on Saturday, hot drinks on weekdays (commuters). At the level of a whole family the weekday explains "
    f"{weekday_share['Soft drinks']:.0%} of the daily variation of soft drinks and {weekday_share['Hot drinks']:.0%} of hot drinks, against "
    f"{weekday_share['Household']:.0%} for household products and {weekday_share['Occasional']:.0%} for products that sell occasionally. "
    "These figures are for a family summed over 20 stores. For one product in one store the same rhythm is there, buried under much more noise, "
    "which is why the forecasts of chapter 8 will find it harder than this chart suggests.",
    plain="knowing that tomorrow is Saturday is most of what there is to know about tomorrow's cola sales, and almost nothing about tomorrow's toilet paper.",
    topics=["eta squared"],
)

# %%
promoted = series["family"].map(lambda f: sim.FAMILIES[f]["promoted"]).to_numpy()
week_units = recorded.reshape(N, -1, WEEK).sum(2)  # (series, weeks)
week_promo, week_after = (a[:, :TEST].reshape(N, -1, WEEK)[:, :, 0] == 1 for a in (panel.promo, panel.after_promo))
normal = ~week_promo & ~week_after
usual = np.array([np.median(week_units[i, normal[i]]) for i in range(N)])  # a normal week of each series
index = week_units / np.maximum(usual[:, None], 1e-9)
fast = promoted & (usual >= 20)  # enough volume for a ratio to mean something
kinds = {
    "normal week": index[fast][normal[fast]],
    "promotion week": index[fast][week_promo[fast]],
    "week after": index[fast][week_after[fast]],
}
effect = stats.cohen_d(kinds["promotion week"], kinds["normal week"])
empty = panel.stockout[:, :TEST] == 1
on_promo = panel.promo[:, :TEST] == 1
table = np.array(
    [
        [(empty & on_promo)[promoted].sum(), (~empty & on_promo)[promoted].sum()],
        [(empty & ~on_promo)[promoted].sum(), (~empty & ~on_promo)[promoted].sum()],
    ]
)
odds, odds_lo, odds_hi, risk = stats.odds_ratio(table)
risk_promo, risk_normal = table[0, 0] / table[0].sum(), table[1, 0] / table[1].sum()

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.4), gridspec_kw={"wspace": 0.3})
ax = axes[0]
means = [np.mean(v) for v in kinds.values()]
ax.bar(list(kinds), means, color=[GREY, BLUE, ORANGE], width=0.6)
for x, v in enumerate(means):
    ax.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=9)
ax.axhline(1, color=INK, lw=0.8, ls=":")
ax.set_ylabel("recorded sales (normal week = 1)")
ax.set_title("What a promotion does to recorded sales")
ax.grid(axis="x", visible=False)
ax = axes[1]
ax.bar(["normal day", "promotion day"], [risk_normal, risk_promo], color=[GREY, AMBER], width=0.5)
for x, v in enumerate([risk_normal, risk_promo]):
    ax.text(x, v + 0.004, f"{v:.1%}", ha="center", fontsize=9)
ax.set_ylabel("share of days that end with an empty shelf")
ax.set_title("And what it does to the shelf")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.grid(axis="x", visible=False)
plt.show()
explain(
    "Promotions: Cohen's d for the size of the lift, odds ratio and relative risk for the empty shelves",
    why="a promotion is the largest planned disturbance of demand, and the planners know it in advance. Three numbers describe it. Cohen's d measures the "
    "lift in units of the usual week-to-week spread, so it can be compared across products. The relative risk says how many times more often a shelf ends "
    "the day empty on a promotion day; the odds ratio says the same in odds, the form a logistic regression would report.",
    good="a lift that is large against the usual spread (d above 0.8), and shelves that hold as well on promotion as off it (relative risk near 1).",
    bad="a promotion that empties the shelves: the chain pays for the price cut and the display, and then has nothing to sell.",
    here=f"recorded sales are {means[1]:.2f} times those of a normal week during a promotion (Cohen's d {effect:.1f}, {stats.magnitude(effect, 'd')}) and "
    f"{means[2]:.2f} in the week after. But a shelf ends the day empty on {risk_promo:.1%} of promotion days against {risk_normal:.1%} of normal days: "
    f"a relative risk of {risk:.1f} and an odds ratio of {odds:.1f} (95% interval {odds_lo:.1f} to {odds_hi:.1f}). Today's rule orders from the average "
    "of the last four weeks, so it never sees a promotion coming. Two consequences follow. The recorded lift understates what customers wanted, because "
    "sales stopped when the stock did. And part of the dip of the week after may be shelves still waiting for the lorry, not customers who stocked up. "
    "Chapter 6 separates the two.",
    plain="a promotion nearly doubles sales, and it would sell more if the shelves did not run out. The till cannot show sales that did not happen.",
    topics=["Cohen's d", "odds ratio and relative risk"],
)

# %%
classes = fc.demand_class(recorded)
class_count = classes["class"].value_counts()
rare = np.isin(classes["class"], ["intermittent", "lumpy"])
pick_smooth = int(series.index[(series["product"] == "Cola 500 ml")][3])
pick_rare = int(series.index[(series["product"] == "AA batteries 4-pack")][3])
fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.6), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.25})
ax = axes[0]
for kind, colour in zip(("smooth", "erratic", "intermittent", "lumpy"), (BLUE, GREEN, ORANGE, PINK)):
    rows = classes["class"] == kind
    ax.scatter(
        classes.loc[rows, "ADI"], classes.loc[rows, "CV2"], s=12, color=colour, alpha=0.75, label=f"{kind} ({rows.sum()})"
    )
ax.axvline(1.32, color=INK, lw=0.8, ls=":")
ax.axhline(0.49, color=INK, lw=0.8, ls=":")
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10, 30])
ax.set_xticklabels(["1", "2", "5", "10", "30"])
ax.minorticks_off()
ax.set_xlabel("average days between two sales (ADI, log scale)")
ax.set_ylabel("how uneven the sale sizes are (CV²)")
ax.set_title("500 store-products by how they sell")
ax.legend(fontsize=8)
ax = axes[1]
shown = slice(TEST - 84, TEST)
ax.bar(
    np.arange(84) - 0.2,
    recorded[pick_smooth, shown],
    width=0.4,
    color=BLUE,
    label=f"{series.loc[pick_smooth, 'product']} (sells every day)",
)
ax.bar(
    np.arange(84) + 0.2,
    recorded[pick_rare, shown] * 10,
    width=0.4,
    color=ORANGE,
    label=f"{series.loc[pick_rare, 'product']}, units x 10 (sells some days)",
)
ax.set_xlabel("day (the 12 weeks before the test period)")
ax.set_ylabel("units sold")
ax.set_title("Two products of the same store")
ax.legend(fontsize=8, loc="upper left")
ax.grid(axis="x", visible=False)
plt.show()
zero_days = float((recorded[rare] == 0).mean())
explain(
    "Intermittent demand: not every product sells every day",
    why="most forecasting methods assume a product sells something every day and ask how much. For a product that sells a unit now and then, the question "
    "changes to when the next sale comes and how big it is. Two numbers sort the series: the average number of days between sales (ADI) and how uneven the "
    "sizes are (CV²), with the customary cut-offs of 1.32 and 0.49.",
    good="mostly smooth series: frequent sales of similar size, which standard methods handle.",
    bad="lumpy series (rare and uneven sales): no method forecasts them well, and the stock has to be decided by other means.",
    here=f"{class_count.get('smooth', 0)} series are smooth, {class_count.get('erratic', 0)} erratic (they sell daily but very unevenly), "
    f"{class_count.get('intermittent', 0)} intermittent and {class_count.get('lumpy', 0)} lumpy. The {int(rare.sum())} intermittent and lumpy series sell "
    f"nothing on {zero_days:.0%} of days. They are almost all cables, batteries, motor oil and umbrellas, plus household products in the smallest stores. "
    "They matter for two reasons: percentage errors are undefined on a day that sold zero (chapter 7), and they have a method of their own, Croston's (chapter 8).",
    plain="a bottle of cola is sold every few minutes; a phone cable, once a week if that. The same forecasting recipe cannot serve both.",
    topics=["intermittent demand"],
)
# %% [markdown]
# ## 5 · What the tests say about the series
#
# Four questions decide how the series may be modelled, and each has a test. Does a series wander, or is it pulled
# back to a level? Do two series that wander stay together? Does one series announce another? Did a series change its
# behaviour at some date? All of this chapter uses the weeks before the test period only.

# %%
chapter("5 · What the tests say about the series")
market = chain.market
of_product = lambda column, product_id: market.loc[market["product_id"] == product_id, column].to_numpy()[
    :PAST_WEEKS
]  # noqa: E731
cola_id = series.loc[series["product"] == "Cola 500 ml", "product_id"].iat[0]
own, competitor, fuel = (np.log(of_product(c, cola_id)) for c in ("regular_price", "competitor_price", "fuel_index"))
soft = recorded[family_of == "Soft drinks"].sum(0)  # units of soft drinks sold by the whole chain, day by day
looked_at = {
    "soft drinks sold per day": soft,
    "the same, minus the same weekday a week earlier": soft[WEEK:] - soft[:-WEEK],
    "competitor's price of cola (weekly, in logs)": competitor,
    "its change from one week to the next": np.diff(competitor),
    "gap between own and competitor's price": own - competitor,
    "price index of diesel (weekly, in logs)": fuel,
}
verdicts = {name: ts.stationarity(x) for name, x in looked_at.items()}
stationarity = pd.DataFrame(
    [
        {
            "series": name,
            "points": len(looked_at[name]),
            "ADF p": stats.fmt_p(v["ADF"].p),
            "Phillips-Perron p": stats.fmt_p(v["Phillips-Perron"].p),
            "KPSS p": v["KPSS"].extra["bound"] or f"{v['KPSS'].p:.3f}",
            "read together": v["verdict"],
        }
        for name, v in verdicts.items()
    ]
)
guide(
    pd.DataFrame(
        {
            "test": ["ADF (augmented Dickey-Fuller)", "Phillips-Perron", "KPSS"],
            "it assumes, until shown otherwise": [
                "the series wanders (unit root)",
                "the series wanders (unit root)",
                "the series is stationary",
            ],
            "a small p-value therefore says": [
                "it is pulled back to a level",
                "it is pulled back to a level",
                "it is not stationary",
            ],
            "how it copes with autocorrelation": [
                "adds lagged changes to its regression",
                "corrects the statistic afterwards (Newey-West)",
                "long-run variance in its denominator",
            ],
        }
    )
)
guide(stationarity)

fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.2), gridspec_kw={"wspace": 0.3})
ax = axes[0]
ax.plot(np.arange(TEST) / WEEK, soft, color=BLUE, lw=0.7)
ax.set_title("Soft drinks sold per day")
ax.set_xlabel("week")
ax.set_ylabel("units")
ax = axes[1]
ax.plot(np.exp(competitor), color=ORANGE, label="competitor")
ax.plot(np.exp(own), color=BLUE, label="own shelf price")
ax.set_title("Price of cola")
ax.set_xlabel("week")
ax.set_ylabel("$")
ax.legend(fontsize=8)
ax = axes[2]
ax.plot(100 * (own - competitor), color=GREEN)
ax.axhline(100 * (own - competitor).mean(), color=INK, lw=0.8, ls=":")
ax.set_title("Gap between the two prices")
ax.set_xlabel("week")
ax.set_ylabel("% (own minus competitor)")
plt.show()
soft_v, diff_v, price_v, diesel_v = (
    verdicts[k]
    for k in (
        "soft drinks sold per day",
        "the same, minus the same weekday a week earlier",
        "competitor's price of cola (weekly, in logs)",
        "price index of diesel (weekly, in logs)",
    )
)
explain(
    "Stationarity: three tests, two opposite starting assumptions",
    why="a stationary series keeps returning to the same level and the same spread, so its past is a guide to its future. A series that wanders (a random walk) "
    "has no level to return to: the best forecast of tomorrow is today, and regressions between two such series find relations that are not there. The ADF and "
    "Phillips-Perron tests assume wandering and look for evidence against it; KPSS assumes stationarity and looks for evidence against that. A test that fails "
    "to reject has shown nothing, so the three are read together.",
    good="the tests agree: ADF and Phillips-Perron reject and KPSS does not (stationary), or the other way round (wandering: work with its changes).",
    bad="reading one test alone, or reading 'not rejected' as 'proven'. With a short series none of them has much power.",
    here=f"the six series show the three possible outcomes. Daily sales of soft drinks split the tests: Phillips-Perron rejects wandering (p {stats.fmt_p(soft_v['Phillips-Perron'].p)}), "
    f"the ADF stops just short of it (p {soft_v['ADF'].p:.3f}, root {soft_v['ADF'].effect:.2f}, where 1 would be a random walk) and KPSS sits on its 5% line (p {soft_v['KPSS'].p:.3f}). "
    "The series is pulled back from one day to the next, but its level moves through the year with the summer peak, and each test reacts to that in its own way. "
    "Subtracting the same weekday of the week before removes the weekly rhythm and most of the slow movement: all three tests call the result stationary. "
    "That is the seasonal difference the SARIMA model of chapter 8 uses. The competitor's price and the price of diesel are the opposite case: "
    f"neither the ADF nor Phillips-Perron rejects wandering (ADF p {price_v['ADF'].p:.2f} and {diesel_v['ADF'].p:.2f}) and KPSS rejects stationarity, while the "
    "week-to-week change of the price is stationary. A future price level cannot be forecast; the forecasts will use the last price collected. "
    "The gap between the chain's price and the competitor's is stationary, which the next card turns into a statement about the two prices.",
    plain="some series are on a leash and some are not. Sales are on a leash: they come back to their usual level for the time of year. Prices are not: wherever they are today is the best guess for next month.",
    topics=["ADF test (augmented Dickey-Fuller)", "KPSS", "Phillips-Perron"],
)

# %%
product_ids = list(series["product_id"].unique())
together = []
for product_id in product_ids:
    p_own, p_competitor = np.log(of_product("regular_price", product_id)), np.log(
        of_product("competitor_price", product_id)
    )
    pair = pd.DataFrame({"own": p_own, "competitor": p_competitor})
    with_competitor, with_fuel = ts.engle_granger(p_own, p_competitor), ts.engle_granger(p_own, fuel)
    together.append(
        {
            "product_id": product_id,
            "p, own ~ competitor": with_competitor.p,
            "gap left after a week": with_competitor.effect,
            "half-life (weeks)": with_competitor.extra["half-life"],
            "p, own ~ diesel": with_fuel.p,
            "R² of own on diesel": with_fuel.extra["r2"],
            "correlation own, competitor": float(np.corrcoef(p_own, p_competitor)[0, 1]),
            "Johansen, no drift": ts.johansen(pair).attrs["rank"],
            "Johansen, with a constant": ts.johansen(pair, deterministic="constant").attrs["rank"],
        }
    )
together = pd.DataFrame(together).set_index("product_id")
tied, tied_fuel = int((together["p, own ~ competitor"] < 0.05).sum()), int((together["p, own ~ diesel"] < 0.05).sum())
rank_right, rank_constant = (
    together["Johansen, no drift"].value_counts(),
    together["Johansen, with a constant"].value_counts(),
)


def simulated_pair(rng, weeks: int = PAST_WEEKS) -> np.ndarray:
    """Two prices built the way the simulator builds them: one wanders without drift, the other follows it."""
    walk, gap = np.cumsum(rng.normal(0, 0.012, weeks)), np.zeros(weeks)
    for w in range(1, weeks):
        gap[w] = 0.7 * gap[w - 1] + rng.normal(0, 0.015)
    return np.column_stack([walk + gap, walk])


rng = np.random.default_rng(SEED)
trial_pairs = [
    pd.DataFrame(simulated_pair(rng)) for _ in range(300)
]  # the right answer for every one of them is: exactly one relation
right_answer = {
    kind: float(np.mean([ts.johansen(pair, deterministic=kind).attrs["rank"] == 1 for pair in trial_pairs]))
    for kind in ("none", "constant")
}
cola_pair = pd.DataFrame({"own": own, "competitor": competitor})
guide(ts.johansen(cola_pair).assign(**{"trace statistic": lambda t: t["trace statistic"].round(2)}))

fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.4), gridspec_kw={"wspace": 0.3})
ax = axes[0]
counts = [tied, tied_fuel, int(rank_right.get(1, 0)), int(rank_constant.get(1, 0))]
labels = ["Engle-Granger\nwith competitor", "Engle-Granger\nwith diesel", "Johansen\nno drift", "Johansen\nwith constant"]
ax.bar(labels, counts, color=[BLUE, GREY, BLUE, AMBER], width=0.6)
for x, v in enumerate(counts):
    ax.text(x, v + 0.4, f"{v} of {len(product_ids)}", ha="center", fontsize=9)
ax.set_ylim(0, len(product_ids) + 3)
ax.set_ylabel("products")
ax.set_title("In how many products the prices are found tied")
ax.tick_params(axis="x", labelsize=8)
ax.grid(axis="x", visible=False)
ax = axes[1]
ax.scatter(together["correlation own, competitor"] ** 2, together["R² of own on diesel"], s=18, color=BLUE)
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
ax.set_xlabel("R² of own price on the competitor's price (tied)")
ax.set_ylabel("R² of own price on diesel (unrelated)")
ax.set_title("A high R² between two wandering series proves little")
plt.show()
worst_fuel = together["R² of own on diesel"].idxmax()
explain(
    "Cointegration: do two wandering series stay together? Engle-Granger and Johansen",
    why="two series that both wander will often look related by accident: a regression of one on the other gives a high R² that means nothing (a spurious "
    "regression). Cointegration is the real thing: the two wander, but the gap between them is stationary, so they cannot drift apart. Engle-Granger tests it in two "
    "steps (regress one on the other, then test whether the residual is stationary). Johansen tests it for several series at once and counts the relations.",
    good="the test finds the relation that is there (own price and competitor's price) and does not find the one that is not (own price and diesel).",
    bad="taking a high correlation between two trending series as a relation, or using a version of the test whose assumptions the series do not meet.",
    here=f"the simulator makes the chain follow the competitor's price, and nothing ties the shelf price to diesel. Engle-Granger finds the first relation in {tied} of "
    f"{len(product_ids)} products; on average {together['gap left after a week'].mean():.0%} of a gap is still there a week later, so half of it is gone in "
    f"{together['half-life (weeks)'].median():.1f} weeks. It finds the false relation in {tied_fuel} of {len(product_ids)} (a 5% test is expected to be wrong in one or two), even though the "
    f"regression of one product's price on diesel reaches an R² of {together.loc[worst_fuel, 'R² of own on diesel']:.2f}. Johansen needed care. Its usual version, with a "
    f"constant, is built for series that drift; on these prices, which wander without drift, it finds exactly one relation in {int(rank_constant.get(1, 0))} products and declares both "
    f"prices stationary in {int(rank_constant.get(2, 0))}, against what the three tests above said. On 300 simulated pairs with one true relation it gave the right answer {right_answer['constant']:.0%} of the time; "
    f"the version without drift, {right_answer['none']:.0%}. With that version it finds one relation in {int(rank_right.get(1, 0))} of {len(product_ids)} products. "
    "Two consequences for the models. The competitor's price cannot be forecast, but the gap can be relied on to close. And because the two prices move almost as one, "
    "no model will be able to say how much of a change in sales is due to one and how much to the other (chapter 6 runs into exactly that).",
    plain="the chain's price and the competitor's are two dogs on the same leash: each wanders, but never far from the other. The price of diesel walks its own way, "
    "and any resemblance over three years is coincidence.",
    topics=["Engle-Granger cointegration", "Johansen cointegration"],
)

# %%
past_week = np.arange(PAST_WEEKS)
wave = 2 * np.pi * (past_week % 52) / 52
season = np.column_stack(
    [np.ones(PAST_WEEKS), past_week / 52, np.sin(wave), np.cos(wave), np.sin(2 * wave), np.cos(2 * wave)]
)
announce = []
for product_id in series.loc[promoted, "product_id"].unique():
    rows = series.index[series["product_id"] == product_id].to_numpy()
    weekly = np.log(recorded[rows].sum(0).reshape(-1, WEEK).sum(1))
    cleaned = weekly - season @ np.linalg.lstsq(season, weekly, rcond=None)[0]  # trend and yearly wave removed
    on_offer = panel.promo[rows[0], :TEST:WEEK].astype(float)
    daily = recorded[rows].sum(0)
    profile = np.array([daily[weekday_past == d].mean() for d in range(WEEK)])
    daily_clean = np.log(daily / profile[weekday_past] * profile.mean() + 1)
    forward, backward = ts.granger(on_offer, cleaned, 2), ts.granger(cleaned, on_offer, 2)
    announce.append(
        {
            "product_id": product_id,
            "promotion -> sales, p": forward.p,
            "error removed": forward.effect,
            "sales -> promotion, p": backward.p,
            "error removed (reverse)": backward.effect,
            "stationary (ADF p)": ts.adf(cleaned).p,
            "daily: promotion -> sales, p": ts.granger(panel.promo[rows[0], :TEST].astype(float), daily_clean, 14).p,
            "daily: sales -> promotion, p": ts.granger(daily_clean, panel.promo[rows[0], :TEST].astype(float), 14).p,
        }
    )
announce = pd.DataFrame(announce).set_index("product_id")
n_promoted = len(announce)
found = {c: int((announce[c] < 0.05).sum()) for c in announce.columns if c.endswith(", p")}
cola_rows = series.index[series["product_id"] == cola_id].to_numpy()
cola_weekly = np.log(recorded[cola_rows].sum(0).reshape(-1, WEEK).sum(1))
cola_clean = cola_weekly - season @ np.linalg.lstsq(season, cola_weekly, rcond=None)[0]
cola_offer = panel.promo[cola_rows[0], :TEST:WEEK].astype(float)
cola_granger = ts.granger(cola_offer, cola_clean, 2)
cola_adf = ts.adf(cola_clean)
cola_granger.assumptions = [("the cleaned sales are stationary", cola_adf.significant, f"ADF p {stats.fmt_p(cola_adf.p)}")]
steady = (
    announce["stationary (ADF p)"] < 0.05
)  # the products whose cleaned sales pass the ADF test: only there is the Granger test on firm ground
cola_granger.show(
    "Granger test: does last week's promotion help forecast this week's sales of cola?",
    why="the Granger test asks a forecasting question: once the past of a series is known, does the past of another series improve its forecast? Here: knowing "
    "the sales of the last two weeks, does it help to also know whether those weeks were on promotion? It needs both series to be stationary, so the weekly sales "
    "are first cleaned of their trend and yearly wave.",
    good="a small p-value and a sizeable share of the remaining error removed: the past of the promotion calendar carries information that past sales alone do not.",
    bad="reading the result as proof of cause. The test only sees which series moves first.",
    here=f"For cola the past of the promotion calendar removes {cola_granger.effect:.0%} of the error left by past sales. Across the {n_promoted} promoted products the "
    f"test is significant in {found['promotion -> sales, p']}: the week after a promotion is quieter than its own sales history would suggest, which is the hangover the simulator "
    f"plants. In the other direction (do past sales announce a promotion?) it is significant in {found['sales -> promotion, p']} of {n_promoted}, about what chance gives: the "
    f"simulator draws promotion weeks at random, so there is nothing to find. The stationarity check passes in {int(steady.sum())} of the {n_promoted} products; in the others the cleaned sales "
    f"still wander (they inherit it from the prices), and the p-values are only indicative. Among the {int(steady.sum())} that pass, the count is {int((announce.loc[steady, 'promotion -> sales, p'] < 0.05).sum())} "
    f"in the forward direction and {int((announce.loc[steady, 'sales -> promotion, p'] < 0.05).sum())} in the reverse. A warning comes with the daily version of the same test. With 14 daily lags, promotions announce sales in "
    f"{found['daily: promotion -> sales, p']} products and sales announce promotions in {found['daily: sales -> promotion, p']}. Sales do not cause promotions; a promotion lasts seven days, so high sales "
    "yesterday say that today is probably still a promotion day. The test found an order in time, which is all it can find.",
    plain="what happened with promotions last week tells you something about this week's sales that last week's sales do not. And a test that sees which thing "
    "comes first can be fooled by anything that lasts more than a day.",
    topics=["Granger causality"],
)

# %%
store_ids = list(chain.stores["store_id"])
store_weekly = np.log(
    np.stack([recorded[(series["store_id"] == s).to_numpy()].sum(0).reshape(-1, WEEK).sum(1) for s in store_ids])
)  # (store, week), in logs
indexed = store_weekly - store_weekly[:, :52].mean(1, keepdims=True)  # each store against its own first year
peers = np.stack(
    [np.median(np.delete(indexed, i, axis=0), axis=0) for i in range(len(store_ids))]
)  # the typical other store, week by week
against_peers = (
    indexed - peers
)  # what is particular to a store once promotions, prices and seasons, which hit all stores, are removed
level_and_wave = season[:, :4]  # level, trend and one yearly wave: what the Chow test lets change
FIRST, LAST = 26, PAST_WEEKS - 13  # candidate weeks: not too close to either end
scan = ts.chow_scan(against_peers, level_and_wave, FIRST, LAST)
scan.columns = store_ids
by_chance = {
    block: ts.scan_threshold(against_peers, level_and_wave, FIRST, LAST, block=block, draws=500, seed=SEED)
    for block in (8, 13, 26)
}
THRESHOLD = by_chance[26]  # blocks of half a year: long enough to keep the slow wandering of local conditions
breaks = []
for i, store in enumerate(store_ids):
    at = int(scan[store].idxmax())
    chow_at_peak = ts.chow(against_peers[i], level_and_wave, at)
    step = np.linalg.lstsq(np.column_stack([level_and_wave, past_week >= at]), against_peers[i], rcond=None)[0][
        -1
    ]  # size of a step at that week
    breaks.append(
        {
            "store": store,
            "week of the largest F": at,
            "largest F": float(scan[store].max()),
            "above what chance gives": bool(scan[store].max() > THRESHOLD),
            "p read from the F table": chow_at_peak.p,
            "step at that week": float(np.exp(step) - 1),
            "residuals still autocorrelated": not chow_at_peak.assumptions[1][1],
        }
    )
breaks = pd.DataFrame(breaks).set_index("store")
changed = breaks[breaks["above what chance gives"]]
BREAK_WEEK = int(changed["week of the largest F"].mode().iat[0])
opened = {
    store: BREAK_WEEK * WEEK for store in changed.index[changed["week of the largest F"] == BREAK_WEEK]
}  # store -> first day after the change
naive_flags = int((breaks["p read from the F table"] < 0.05).sum())
planted_stores = set(
    chain.series.loc[chain.series["competitor_opened"], "store_id"]
)  # the simulator's truth, to mark the result
unchanged = breaks.drop(index=list(opened))

fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.5), gridspec_kw={"wspace": 0.25})
ax = axes[0]
shown_store = list(opened)[0]
ax.plot(
    past_week,
    100 * np.exp(pd.Series(indexed[store_ids.index(shown_store)]).rolling(4, center=True).mean()),
    color=AMBER,
    label=f"store {shown_store}",
)
ax.plot(
    past_week,
    100 * np.exp(pd.Series(peers[store_ids.index(shown_store)]).rolling(4, center=True).mean()),
    color=GREY,
    label="the typical other store (median)",
)
ax.axvline(BREAK_WEEK, color=INK, lw=0.8, ls=":")
ax.set_xlabel("week")
ax.set_ylabel("sales, 4-week average (first year = 100)")
ax.set_title("A store that changed, against its peers")
ax.legend(fontsize=8, loc="upper left")
ax = axes[1]
for store in store_ids:
    ax.plot(
        scan.index,
        scan[store],
        color=AMBER if store in opened else GREY,
        lw=1.6 if store in opened else 0.8,
        alpha=1 if store in opened else 0.7,
    )
ax.axhline(THRESHOLD, color=INK, lw=0.9, ls="--", label="largest F expected by chance (95%)")
ax.legend(fontsize=8, loc="upper left")
ax.set_xlabel("candidate week for the change")
ax.set_ylabel("Chow F statistic")
ax.set_title(f"The scan: {len(opened)} stores peak at week {BREAK_WEEK}")
plt.show()
guide(
    breaks.reset_index().assign(
        **{
            "largest F": lambda t: t["largest F"].round(1),
            "p read from the F table": lambda t: t["p read from the F table"].map(stats.fmt_p),
            "step at that week": lambda t: t["step at that week"].map("{:+.0%}".format),
        }
    )
)
explain(
    "Chow test: did the series change at some date?",
    why="a model fitted on three years assumes the three years obey the same rules. The Chow test compares one regression for the whole period with two, one on "
    "each side of a date; a large F says the two halves differ. When the date is not known, the test is run at every candidate week and the largest F marks the "
    "most likely date. Two things then break its p-value: taking the largest of many tests, and residuals that remember their past (the test assumes they do not).",
    good="a peak far above anything chance produces, at the same week in the stores that share a cause, with a change of level large enough to matter.",
    bad="declaring a break wherever the F table gives p below 0.05 after scanning a hundred dates: almost every series would have one.",
    here=f"promotions, prices and seasons move all stores at once, so each store is first measured against the typical other store (its sales as an index of its own first year, "
    f"over the median index of the other {len(store_ids) - 1}). The regression then has a level, a trend and a yearly wave. Read from the F table, the scan would declare a break in "
    f"{naive_flags} of the {len(store_ids)} stores. That cannot be trusted: the largest of {LAST - FIRST} tests is not one test, and local conditions wander, which a scan easily "
    f"mistakes for a break (residuals are still autocorrelated in {int(breaks['residuals still autocorrelated'].sum())} stores). The yardstick is therefore simulated: series with no break "
    f"are built from half-year blocks of the residuals, long enough to keep that wandering, and their largest F stays below {THRESHOLD:.1f} in 95% of cases. "
    f"{len(changed)} stores are above it, with F from {changed['largest F'].min():.0f} to {changed['largest F'].max():.0f}; no other store goes above {unchanged['largest F'].max():.0f}. "
    f"All {len(opened)} peak at the same week, {BREAK_WEEK} ({dates[BREAK_WEEK * WEEK]:%d %B %Y}), with a step of {changed.loc[list(opened), 'step at that week'].mean():.0%} against their peers on average, "
    f"while the peaks of the other stores are scattered between weeks {unchanged['week of the largest F'].min()} and {unchanged['week of the largest F'].max()}. "
    f"The yardstick depends on how much memory is assumed: with blocks of 13 weeks it is {by_chance[13]:.1f} and with blocks of 8 weeks {by_chance[8]:.1f}, low enough for "
    f"{int((unchanged['largest F'] > by_chance[13]).sum())} and {int((unchanged['largest F'] > by_chance[8]).sum())} more stores to cross it with steps of a few percent. The five do not depend on that choice. "
    f"Opening the simulator's envelope: a competitor opened next to {'exactly those' if set(opened) == planted_stores else 'these'} {len(planted_stores)} stores that Monday and took {sim.BREAK_DROP:.0%} of their sales. "
    "This is the fall of the third year seen in chapter 4. From here on the models are told about it: a step from that week on for those stores.",
    plain="five stores lost about a fifth of their sales from one Monday to the next and did not get them back. A model that does not know will keep expecting the old level for months.",
    topics=["Chow test (structural break in a series)"],
)
# %% [markdown]
# ## 6 · Preparing the history: lost records and empty shelves
#
# The till file understates what customers wanted in two ways: some records never arrived, and on some days the shelf
# was empty before the day was over. The two are different problems. A lost record is a hole; a sold-out day is a
# number that is too low. Both have to be repaired before a model learns from the history, and how they are repaired
# depends on why the data is missing.

# %%
chapter("6 · Preparing the history: lost records and empty shelves")
lost = panel.missing[:, :TEST]
old_tills = (series["tills"] == "old").to_numpy()
weekend = weekday_past >= 5
cells = {
    "old tills, weekend": lost[old_tills][:, weekend],
    "old tills, weekday": lost[old_tills][:, ~weekend],
    "new tills, weekend": lost[~old_tills][:, weekend],
    "new tills, weekday": lost[~old_tills][:, ~weekend],
}
where_lost = pd.DataFrame(
    {"records": {k: v.size for k, v in cells.items()}, "lost": {k: int(v.sum()) for k, v in cells.items()}}
)
where_lost["share lost"] = where_lost["lost"] / where_lost["records"]
lost_test = stats.chi2_independence(
    pd.DataFrame({"lost": where_lost["lost"], "kept": where_lost["records"] - where_lost["lost"]})
)
level_group = pd.qcut(
    pd.Series(np.nanmean(units[:, :TEST], axis=1)), 4, labels=["lowest sellers", "low", "high", "highest sellers"]
)
by_level = pd.Series(lost[~old_tills].mean(1)).groupby(level_group[~old_tills].reset_index(drop=True), observed=True).mean()
level_table = pd.DataFrame(
    {
        "lost": [int(lost[~old_tills][(level_group[~old_tills] == g).to_numpy()].sum()) for g in by_level.index],
        "kept": [int((~lost[~old_tills][(level_group[~old_tills] == g).to_numpy()]).sum()) for g in by_level.index],
    },
    index=by_level.index,
)
level_test = stats.chi2_independence(level_table)


def average_bias(rows: np.ndarray) -> float:
    """How far the plain average of the recorded days of these series is from their true average."""
    wanted = truth[rows][:, :TEST]
    return float(np.nanmean(np.where(lost[rows], np.nan, wanted)) / wanted.mean() - 1)


setting = series["setting"].to_numpy()
bias_all = average_bias(old_tills)
bias_weekend_heavy = average_bias(
    old_tills & (setting == "roadside") & np.isin(family_of, ["Soft drinks", "Snacks"])
)  # busiest at weekends
bias_weekend_light = average_bias(
    old_tills & (setting == "city centre") & (family_of == "Hot drinks")
)  # quietest at weekends
lost_test.assumptions[1] = level_test.assumptions[1] = (
    "each record counted once",
    True,
    "one row per store, product and day",
)
sold_out = (panel.stockout[:, :TEST] == 1) & ~lost
wanted_when_empty, sold_when_empty = truth[:, :TEST][sold_out].mean(), recorded[sold_out].mean()

guide(
    pd.DataFrame(
        {
            "why a value is missing": [
                "completely at random (MCAR)",
                "at random given what is observed (MAR)",
                "not at random (MNAR)",
            ],
            "what it means": [
                "the chance of losing a record has nothing to do with anything",
                "the chance depends on things that are in the data, and not on the lost value itself",
                "the chance depends on the value that is missing",
            ],
            "in this file": [
                "the nightly transfer fails now and then",
                "old tills drop records at weekends, when the shop is busy",
                "on a sold-out day the demand above the stock was never recorded, because it was high",
            ],
            "what it does to a plain average": [
                "nothing: fewer data, same answer",
                "biases it, unless the comparison is made within till and weekday",
                "biases it, and nothing in the file can fully correct it",
            ],
            "what is done about it": [
                "fill the hole",
                "fill the hole using the weekday and the store",
                "model the day as 'at least this many'",
            ],
        }
    )
)
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.3), gridspec_kw={"wspace": 0.32})
ax = axes[0]
ax.barh(where_lost.index[::-1], where_lost["share lost"][::-1], color=[GREY, GREY, BLUE, AMBER])
for y, v in enumerate(where_lost["share lost"][::-1]):
    ax.text(v + 0.002, y, f"{v:.1%}", va="center", fontsize=9)
ax.set_xlim(0, where_lost["share lost"].max() * 1.2)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Share of records lost")
ax.grid(axis="y", visible=False)
ax = axes[1]
ax.bar(
    ["what the till\nrecorded", "what customers\nwanted"],
    [sold_when_empty, wanted_when_empty],
    color=[GREY, AMBER],
    width=0.5,
)
for x, v in enumerate([sold_when_empty, wanted_when_empty]):
    ax.text(x, v + 0.2, f"{v:.1f}", ha="center", fontsize=9)
ax.set_ylabel("units per store-product-day")
ax.set_title("On the days that ended with an empty shelf")
ax.grid(axis="x", visible=False)
plt.show()
lost_test.show(
    "Why records are missing: MCAR, MAR and MNAR, and Cramér's V to tell the first two apart",
    why="what may be done with a hole depends on why it is there. If records are lost for no reason, the rest of the data still tells the truth. If they are lost "
    "more often in some situations, an average over what is left leans towards the situations that were kept. A chi-square test of 'lost or kept' against till and "
    "weekday shows whether the losses depend on something observed, and Cramér's V says how strongly.",
    good="losses that do not depend on anything (MCAR), or that depend only on columns that are in the file (MAR) and can be controlled for.",
    bad="losses that depend on the lost value itself (MNAR). The data alone cannot show it, because the evidence is exactly what is missing.",
    here=f"New tills lose {where_lost.loc['new tills, weekday', 'share lost']:.1%} of records on weekdays and {where_lost.loc['new tills, weekend', 'share lost']:.1%} at weekends, and the "
    f"loss does not depend on how much a product sells (chi-square p {stats.fmt_p(level_test.p)}, Cramér's V {level_test.effect:.3f}): that is what MCAR looks like. Old tills lose "
    f"{where_lost.loc['old tills, weekend', 'share lost']:.1%} of weekend records, {where_lost.loc['old tills, weekend', 'share lost'] / where_lost.loc['new tills, weekend', 'share lost']:.0f} times more: "
    "the loss depends on till and weekday, both in the file, so it is MAR. In principle that biases any plain average, because the days kept are not like the days lost. How much depends on how "
    f"different a weekend is: over all products of the stores with old tills the average of the recorded days is off by {bias_all:+.1%}; for soft drinks and snacks in roadside stores, which sell most at "
    f"weekends, by {bias_weekend_heavy:+.1%}; for hot drinks in city centres, which sell least at weekends, by {bias_weekend_light:+.1%}. With one weekend record in ten lost, the bias is about one percent at most. "
    f"Knowing the mechanism matters more for how the holes are filled: with the weekday in mind. The third mechanism is the one that hurts, and no test on the file can show it. On the days that ended with an empty shelf the till recorded {sold_when_empty:.1f} units on average and customers wanted "
    f"{wanted_when_empty:.1f}, which only the simulator knows. The file does carry the clue, the sold-out flag, and the rest of this chapter uses it.",
    plain="some records were lost by bad luck, some because old tills choke on busy days, and some sales are missing because there was nothing left to sell. Only the first kind is harmless.",
    topics=["missing completely at random (MCAR)", "missing at random (MAR)", "missing not at random (MNAR)", "Cramér's V"],
)

# %%
# One Poisson regression per product, three ways of treating a sold-out day, and the fit on the true demand that only the simulator has
planted = chain.series.drop_duplicates("product_id").set_index("product_id")[["beta", "eps", "kappa"]]
CUT = -np.log(1 - sim.PROMO_CUT)  # a promotion lowers the log price by this much
models = P.fit_products(
    panel, TEST, opened
)  # all 25 products, sold-out days as "at least this many"; this is the regression used from here on
AT_LEAST = "sold-out days as 'at least'"
recovered = []
for product_id in series.loc[promoted, "product_id"].unique():
    for how, label in (
        ("ignore", "sales taken as demand"),
        ("drop", "sold-out days left out"),
        ("censored", AT_LEAST),
        ("truth", "true demand (simulator only)"),
    ):
        if how == "censored":
            fit = models.fits[product_id]
        else:
            fit = P.fit_product(
                panel,
                product_id,
                TEST,
                opened,
                how="drop" if how == "truth" else how,
                target=truth if how == "truth" else None,
                start=models.fits[product_id].params,
            )[0]
        recovered.append(
            {
                "product_id": product_id,
                "treatment": label,
                "promotion week": float(np.exp(fit.params["promo"] - CUT * fit.params["log_price"])),
                "week after": float(np.exp(fit.params["after_promo"])),
                "own price": float(-fit.params["log_price"]),
                "competitor's price": float(fit.params["log_competitor"]),
            }
        )
recovered = pd.DataFrame(recovered)
planted_lift = np.exp(planted["beta"] + CUT * planted["eps"])
recovered["planted promotion week"] = recovered["product_id"].map(planted_lift)
by_treatment = recovered.groupby("treatment", sort=False)[["promotion week", "week after"]].mean()
lift_error = (
    recovered.assign(miss=lambda r: r["promotion week"] / r["planted promotion week"] - 1)
    .groupby("treatment", sort=False)["miss"]
    .mean()
)
cola_fit = models.fits[cola_id]
price_tie = float(
    np.mean(
        [
            np.corrcoef(np.log(of_product("regular_price", p)), np.log(of_product("competitor_price", p)))[0, 1]
            for p in product_ids
        ]
    )
)
real = recovered[recovered["treatment"] == "true demand (simulator only)"].set_index("product_id")

fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.5), gridspec_kw={"wspace": 0.38})
shades = [GREY, AMBER, BLUE, GREEN]
ax = axes[0]
ax.bar(range(4), by_treatment["promotion week"], color=shades, width=0.65)
ax.axhline(planted_lift.loc[real.index].mean(), color=INK, lw=1, ls="--")
ax.text(-0.45, planted_lift.loc[real.index].mean() + 0.04, "planted", ha="left", fontsize=8)
for x, v in enumerate(by_treatment["promotion week"]):
    ax.text(x, v / 2, f"x{v:.2f}", ha="center", fontsize=8.5, color="white")
ax.set_xticks(range(4), ["as\ndemand", "left\nout", "'at\nleast'", "true\ndemand"], fontsize=8)
ax.set_ylabel("sales multiplied by")
ax.set_title("A promotion week")
ax.grid(axis="x", visible=False)
ax = axes[1]
ax.bar(range(4), by_treatment["week after"] - 1, color=shades, width=0.65)
ax.axhline(np.exp(-sim.HANGOVER) - 1, color=INK, lw=1, ls="--")
for x, v in enumerate(by_treatment["week after"] - 1):
    ax.text(x, v - 0.02, f"{v:+.0%}", ha="center", fontsize=8.5)
ax.set_xticks(range(4), ["as\ndemand", "left\nout", "'at\nleast'", "true\ndemand"], fontsize=8)
ax.set_ylim((by_treatment["week after"].min() - 1) * 1.18, 0)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
ax.set_title("The week after")
ax.grid(axis="x", visible=False)
ax = axes[2]
ax.scatter(
    planted.loc[real.index, "eps"] + np.linspace(-0.04, 0.04, len(real)),
    real["own price"],
    s=16,
    color=BLUE,
    label="own price",
)
ax.scatter(
    planted.loc[real.index, "kappa"] + np.linspace(-0.04, 0.04, len(real)),
    real["competitor's price"],
    s=16,
    color=ORANGE,
    label="competitor's price",
)
ax.plot([0.3, 2.3], [0.3, 2.3], color=INK, lw=0.8, ls=":")
ax.set_xlabel("planted elasticity")
ax.set_ylabel("estimated, even on true demand")
ax.set_title("What cannot be recovered")
ax.legend(fontsize=8)
plt.show()
guide(
    pd.DataFrame(
        {
            "effect on cola (multiplies the expected units)": [
                "a promotion week (display and price cut)",
                "the week after a promotion",
                "the competitor opening next door",
                "a holiday or its eve",
            ],
            "estimated": [
                f"x{np.exp(cola_fit.params['promo'] - CUT * cola_fit.params['log_price']):.2f}",
                f"x{np.exp(cola_fit.params['after_promo']):.2f}",
                f"x{np.exp(cola_fit.params['competitor_opened']):.2f}",
                f"x{np.exp(cola_fit.params['holiday_or_eve']):.2f}",
            ],
            "planted": [
                f"x{planted_lift[cola_id]:.2f}",
                f"x{np.exp(-sim.HANGOVER):.2f}",
                f"x{1 - sim.BREAK_DROP:.2f}",
                f"x{np.exp(sim.FAMILIES['Soft drinks']['holiday']):.2f}",
            ],
        }
    )
)
explain(
    "A Poisson regression for counts, and three ways of treating a sold-out day",
    why="units sold are counts: whole numbers, never negative, more scattered when they are large. A Poisson regression models the logarithm of the expected count, "
    "so every effect multiplies: a promotion multiplies sales by a factor, whatever the store. It serves three purposes here: it repairs the history, it shows whether the "
    "planted effects can be recovered, and it is a forecasting model in its own right (chapter 11). How it treats sold-out days decides whether it learns the truth. "
    "They can be taken at face value, left out, or entered as what they are: 'at least this many were wanted'.",
    good="coefficients close to the planted ones, and a dispersion near 1 (the counts are no more scattered than a Poisson allows).",
    bad="taking sales on sold-out days as demand: every effect that empties shelves is underestimated, and the model then orders too little exactly when it matters.",
    here=f"across the {len(real)} promoted products the simulator plants a promotion week that multiplies sales by {planted_lift.loc[real.index].mean():.2f} on average. Taking sales as demand, the regression "
    f"finds {by_treatment.loc['sales taken as demand', 'promotion week']:.2f} ({lift_error['sales taken as demand']:+.0%}); leaving sold-out days out, {by_treatment.loc['sold-out days left out', 'promotion week']:.2f} "
    f"({lift_error['sold-out days left out']:+.0%}); treating them as 'at least', {by_treatment.loc[AT_LEAST, 'promotion week']:.2f}; on the true demand, "
    f"{by_treatment.loc['true demand (simulator only)', 'promotion week']:.2f}. The week after a promotion tells the same story from the other side: the planted hangover is "
    f"{np.exp(-sim.HANGOVER) - 1:+.0%}, and sales taken as demand show {by_treatment.loc['sales taken as demand', 'week after'] - 1:+.0%}. More than half of that apparent hangover is shelves still empty after the "
    f"promotion, which is the suspicion of chapter 4 confirmed. The counts of the products that sell every day are more scattered than a Poisson allows (dispersion up to {models.dispersion.max():.1f}, above 1.5 for "
    f"{int((models.dispersion > 1.5).sum())} of the {len(models.dispersion)} products), so the standard errors are widened accordingly. "
    f"One thing is not recovered even on the true demand: the two price elasticities, taken separately (right-hand chart). The chain's price and the competitor's move together "
    f"(correlation {price_tie:.2f}, the cointegration of chapter 5), so the data cannot say which of the two a change in sales answers to. Their combined effect is what the model uses, and that is enough to forecast.",
    plain="if you count only what was sold, a promotion looks smaller than it is, because part of it never reached the till. Telling the model 'at least this many' gives the promotion its real size back.",
    topics=["Poisson GLM"],
)

# %%
# Imputation: six ways of filling a lost record, scored on the records that were really lost (the simulator knows what they held)
from dataclasses import replace  # noqa: E402

methods = {
    "zero": "write 0",
    "mean": "average of the series",
    "forward": "repeat the last day",
    "linear": "straight line between neighbours",
    "seasonal": "same weekday of nearby weeks",
}
filled = {label: fc.impute(units[:, :TEST], how) for how, label in methods.items()}
demand = P.repair(
    panel, models.expected
)  # the repaired history, all days; a lost record becomes what the regression expects, scaled to the series' recent level
filled["regression x recent level"] = demand[:, :TEST]
really_lost = lost
fill_error = pd.Series(
    {label: float(np.abs(values[really_lost] - truth[:, :TEST][really_lost]).mean()) for label, values in filled.items()}
)
rng = np.random.default_rng(SEED)
candidates = ~lost & (panel.stockout[:, :TEST] == 0)
hidden_cells = candidates & (
    rng.random(candidates.shape) < 0.02
)  # what a real project can do: hide records that are known, fill them, compare
masked = replace(panel, units=np.where(np.pad(hidden_cells, ((0, 0), (0, END - TEST))), np.nan, units))
refilled = {label: fc.impute(masked.units[:, :TEST], how) for how, label in methods.items()}
refilled["regression x recent level"] = P.repair(masked, models.expected)[:, :TEST]
hide_error = pd.Series(
    {
        label: float(np.abs(values[hidden_cells] - units[:, :TEST][hidden_cells]).mean())
        for label, values in refilled.items()
    }
)

fig, ax = plt.subplots(figsize=(8.6, 3.3))
order = fill_error.sort_values(ascending=False).index
y = np.arange(len(order))
ax.barh(y + 0.2, fill_error[order], height=0.38, color=BLUE, label="records really lost (truth from the simulator)")
ax.barh(y - 0.2, hide_error[order], height=0.38, color=GREY, label="known records hidden on purpose")
for i, name in enumerate(order):
    ax.text(fill_error[name] + 0.1, i + 0.2, f"{fill_error[name]:.2f}", va="center", fontsize=8.5)
ax.set_yticks(y, order)
ax.set_xlabel("average miss of the filled value, in units")
ax.set_title("Six ways of filling a lost day")
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", visible=False)
plt.show()
best_fill, worst_fill = fill_error.idxmin(), fill_error.idxmax()
explain(
    "Imputation in a time series: filling a lost day",
    why="a series with holes breaks most models, and every way of filling a hole is a small forecast with its own assumption. Writing zero assumes nothing was sold; "
    "the mean assumes every day is alike; repeating the last day assumes yesterday and today are alike; a straight line assumes a smooth path; the same weekday of nearby "
    "weeks assumes the weekly rhythm; a regression assumes its own structure. The way to choose is to hide values that are known, fill them, and measure the miss.",
    good="a fill that respects what the series is known to do (here: a weekly rhythm, promotions) and whose miss is close to the day-to-day noise of the series itself.",
    bad="writing zero, which a model will read as a day without customers; or filling with something that looks at the future when the fill has to run every morning.",
    here=f"on the {int(really_lost.sum()):,} records that were really lost, the average miss goes from {fill_error[worst_fill]:.2f} units ({worst_fill}) to {fill_error[best_fill]:.2f} ({best_fill}). "
    f"Hiding {int(hidden_cells.sum()):,} known records gives the same ranking, which is what a project without a simulator would rely on. The simple fills rank as their "
    f"assumptions suggest: the same weekday of nearby weeks ({fill_error['same weekday of nearby weeks']:.2f}) beats a straight line ({fill_error['straight line between neighbours']:.2f}) and repeating "
    f"the last day ({fill_error['repeat the last day']:.2f}), because the series has a weekly rhythm. The regression does better still because it knows about promotions and holidays, and it has one "
    "more property the others lack: it uses the past only, so the same fill can run every morning. That is the one kept.",
    plain="to guess what a lost Saturday sold, look at other Saturdays, not at the Friday before. And never write zero.",
    topics=["imputation in time series"],
)

# %%
past_truth, past_demand = truth[:, :TEST], demand[:, :TEST]
promo_past = panel.promo[:, :TEST] == 1
repair_check = pd.DataFrame(
    {
        "what customers wanted": [past_truth.sum(), past_truth[sold_out].sum(), past_truth[promo_past].sum()],
        "what the till recorded": [recorded.sum(), recorded[sold_out].sum(), recorded[promo_past].sum()],
        "the repaired history": [past_demand.sum(), past_demand[sold_out].sum(), past_demand[promo_past].sum()],
    },
    index=["all days", "days that ended with an empty shelf", "promotion days"],
)
repair_check["till, short by"] = 1 - repair_check["what the till recorded"] / repair_check["what customers wanted"]
repair_check["repaired, short by"] = 1 - repair_check["the repaired history"] / repair_check["what customers wanted"]
example = int(
    series.index[(series["product"] == "Cola 500 ml")][np.argmax(hidden["lost"][cola_rows, :TEST].sum(1))]
)  # the cola series that lost the most sales
worst_day = int(np.argmax(pd.Series(hidden["lost"][example, :TEST]).rolling(14).sum().to_numpy()[14:])) + 14
window = slice(worst_day - 21, worst_day + 7)
fig, ax = plt.subplots(figsize=(9.6, 3.4))
x = np.arange(window.stop - window.start)
ax.bar(x, recorded[example, window], color=GREY, width=0.75, label="recorded sales")
ax.plot(x, past_truth[example, window], color=INK, lw=1.2, marker="o", ms=3, label="what customers wanted (simulator)")
ax.plot(x, past_demand[example, window], color=BLUE, lw=1.6, ls="--", label="repaired history")
for i in x[panel.stockout[example, window] == 1]:
    ax.axvspan(i - 0.5, i + 0.5, color=AMBER, alpha=0.18, lw=0)
ax.set_xlabel("day (shaded: the shelf was empty at closing time)")
ax.set_ylabel("units")
ax.set_title(f"Four weeks of {series.loc[example, 'product']} in store {series.loc[example, 'store_id']}")
ax.set_ylim(0, past_truth[example, window].max() * 1.25)
ax.legend(fontsize=8, ncol=3, loc="upper left")
ax.grid(axis="x", visible=False)
plt.show()
guide(
    repair_check.reset_index(names="").assign(
        **{c: (lambda t, c=c: t[c].map("{:,.0f}".format)) for c in repair_check.columns[:3]},
        **{c: (lambda t, c=c: t[c].map("{:.1%}".format)) for c in repair_check.columns[3:]},
    )
)
explain(
    "The repaired history, checked against what customers really wanted",
    why="everything downstream learns from this history. If it is short, every model learns to forecast sales, not demand, and orders too little again: the stock-outs of "
    "the past would be built into the orders of the future. The repair replaces a sold-out day by the expected demand given that at least what was sold was wanted.",
    good="totals close to the true demand, above all on promotion days, where the till is furthest off.",
    bad="a history that still equals recorded sales on the days that mattered most.",
    here=f"the till is short of true demand by {repair_check.loc['all days', 'till, short by']:.1%} overall, by {repair_check.loc['promotion days', 'till, short by']:.1%} on promotion days and by "
    f"{repair_check.loc['days that ended with an empty shelf', 'till, short by']:.0%} on days that ended with an empty shelf. The repaired history is short by {repair_check.loc['all days', 'repaired, short by']:.1%}, "
    f"{repair_check.loc['promotion days', 'repaired, short by']:.1%} and {repair_check.loc['days that ended with an empty shelf', 'repaired, short by']:.1%}. It is a model's guess, not the truth: on a single sold-out day it misses by "
    f"{np.abs(past_demand[sold_out] - past_truth[sold_out]).mean():.1f} units on average, against {np.abs(recorded[sold_out] - past_truth[sold_out]).mean():.1f} for the recorded sales. From here on "
    "'the history' means this repaired series. The test weeks are scored against the true demand, which a real project would not have; chapter 11 checks that the ranking of the models is the same without it.",
    plain="the till says what was sold. The repaired history says what would have been sold had the shelf been full, as well as a model can tell.",
)
# %% [markdown]
# ## 7 · How a forecast is judged
#
# Two decisions are taken before any model is fitted, so that no result can influence them: which days a model may
# learn from and which it is scored on, and which measure of error counts.

# %%
chapter("7 · How a forecast is judged")
TEST_ORIGINS = F.origins(TEST, END - HORIZON, 28)  # seven Mondays, four weeks apart, each followed by 14 days to forecast
VALID_ORIGINS = F.origins(VALID, TEST - HORIZON, WEEK)  # the Mondays of the validation weeks: for tuning only
actual = np.stack(
    [truth[:, o : o + HORIZON] for o in TEST_ORIGINS], axis=1
)  # (series, origin, day ahead): what customers wanted
scale = fc.seasonal_scale(demand[:, :TEST])  # the yardstick of the MASE, one per series, measured on the history
forecasts: dict[str, np.ndarray] = {}  # every model of the notebook ends up here, as (series, origin, day ahead)


def at_origins(method, *args) -> np.ndarray:
    """Run a benchmark at every test origin, each time on the history before it."""
    return np.stack([method(demand[:, :o], HORIZON, *args) for o in TEST_ORIGINS], axis=1)


def score(forecast: np.ndarray, rows=slice(None)) -> dict[str, float]:
    """All error measures of a forecast (series, origin, day ahead) over the series in `rows`."""
    y, f = actual[rows], forecast
    return fc.scores(y.reshape(len(y), -1), f.reshape(len(f), -1), scale[rows])


fig, ax = plt.subplots(figsize=(10.4, 2.3))
for start, stop, colour, label in (
    (0, VALID, BLUE, "training: 117 weeks"),
    (VALID, TEST, GREEN, "validation: 13 weeks (tuning)"),
    (TEST, END, GREY, "test: 26 weeks (scored once)"),
):
    ax.barh(
        1,
        (stop - start) / WEEK,
        left=start / WEEK,
        color=colour,
        height=0.5,
        label=label,
        alpha=0.9 if colour != GREY else 0.35,
    )
for i, origin in enumerate(TEST_ORIGINS):
    ax.barh(
        0.3,
        HORIZON / WEEK,
        left=origin / WEEK,
        color=AMBER,
        height=0.3,
        label="14 days forecast from each test origin" if i == 0 else None,
    )
    ax.plot([origin / WEEK] * 2, [0.1, 1.3], color=INK, lw=0.7)
ax.set_yticks([])
ax.set_ylim(-0.1, 1.9)
ax.set_xlabel("week")
ax.set_title("What each week is used for")
ax.legend(ncol=4, fontsize=8, loc="upper left")
ax.grid(axis="y", visible=False)
plt.show()

# The same model, scored three ways: the Poisson regression of cola, refitted for the purpose on the weeks before the test
cola_design, cola_row_series = P.design(panel, cola_id, opened)
cola_X = cola_design.to_numpy()[:, np.abs(cola_design.to_numpy()).sum(0) > 0]
cola_day = np.tile(np.arange(END), len(cola_rows))
cola_y = demand[cola_rows].ravel()
before_test = cola_day < TEST
wape_rows = lambda fit_rows, score_rows: fc.wape(
    cola_y[score_rows], np.exp(cola_X[score_rows] @ P.poisson_irls(cola_X[fit_rows], cola_y[fit_rows])[0])
)  # noqa: E731
shuffled = np.random.default_rng(SEED).random(len(cola_day)) < 0.2
random_split = wape_rows(before_test & ~shuffled, before_test & shuffled)
cut = int(TEST * 0.8)
time_split = wape_rows(cola_day < cut, (cola_day >= cut) & before_test)
rolling = pd.Series(
    {o: wape_rows(cola_day < o, (cola_day >= o) & (cola_day < o + 28)) for o in range(TEST - 26 * WEEK, TEST, 28)}
)
guide(
    pd.DataFrame(
        {
            "term": ["time-based split", "out-of-sample", "out-of-time", "backtesting"],
            "what it means": [
                "the model learns from the past and is scored on what came after",
                "scored on rows the model did not see when it was fitted",
                "scored on a period later than every row it was fitted on",
                "repeating the forecast from several past dates (rolling origins) and scoring each one",
            ],
            "here": [
                f"training up to week {VALID // WEEK}, tuning on weeks {VALID // WEEK + 1} to {TEST // WEEK}, test on weeks {TEST // WEEK + 1} to {END // WEEK}",
                f"a random fifth of the days held out: WAPE {random_split:.1%}",
                f"the last fifth of the days held out: WAPE {time_split:.1%}",
                f"seven origins, four weeks apart: WAPE from {rolling.min():.1%} to {rolling.max():.1%}",
            ],
        }
    )
)
explain(
    "Time-based split, out-of-sample, out-of-time and backtesting",
    why="a forecast is used on days that have not happened. The only honest rehearsal is to hide the latest days, forecast them from what came before, and compare. "
    "Holding out days at random does not rehearse that: every hidden day has known days on both sides, and anything that drifts slowly (a store that is doing a little "
    "better this season) is read off its neighbours. And one split is one draw: repeating the forecast from several dates shows how much the score depends on the date.",
    good="a score measured out-of-time, on several origins, that changes little from one origin to the next.",
    bad="a random split (out-of-sample but not out-of-time), a single origin, or any choice made after looking at the test weeks.",
    here=f"the same regression of cola scores a WAPE of {random_split:.1%} on a random fifth of the days and {time_split:.1%} on the last fifth: the random split flatters it by "
    f"{100 * (time_split - random_split):.1f} points, because the level of each store wanders and a random split lets the model read it from both sides. Across seven origins the "
    f"score runs from {rolling.min():.1%} to {rolling.max():.1%}, so a single origin could have said either. In this notebook nothing is fitted, tuned or chosen on the last {sim.TEST_WEEKS} weeks. "
    f"Every model forecasts 14 days from each of {len(TEST_ORIGINS)} test origins, {len(TEST_ORIGINS) * HORIZON} days in all, and is scored against what customers wanted.",
    plain="to know whether a forecast works, forecast days you already know the answer to, without peeking, and from more than one starting date.",
    topics=["time-based split", "out-of-sample", "out-of-time", "backtesting"],
)

# %%
forecasts["Naive"] = at_origins(fc.naive)
forecasts["Seasonal naive"] = at_origins(fc.seasonal_naive)
daily_sellers = ~rare
rule_fast, rule_rare = score(forecasts["Seasonal naive"][daily_sellers], daily_sellers), score(
    forecasts["Seasonal naive"][rare], rare
)
all_or_nothing = float(
    np.mean((actual[rare] == 0) != (forecasts["Seasonal naive"][rare] == 0))
)  # days on which the sMAPE can only say 200%
low_volume = fc.mape(actual[daily_sellers & (scale < 2.0)], forecasts["Seasonal naive"][daily_sellers & (scale < 2.0)])[0]
high_volume = fc.mape(actual[daily_sellers & (scale > 6.0)], forecasts["Seasonal naive"][daily_sellers & (scale > 6.0)])[0]
show = lambda value, kind: (
    f"{value:.2f}" if kind == "units" else f"{value:.0%}" if kind == "share" else f"{value:+.1%}"
)  # noqa: E731
measures = pd.DataFrame(
    [
        (
            "MAE",
            "how many units is the forecast off, on average?",
            "in units, so a cola and a phone cable cannot be compared or added",
            "MAE",
            "units",
        ),
        (
            "RMSE",
            "the same, with large misses counting more",
            "one promotion day missed dominates the score",
            "RMSE",
            "units",
        ),
        (
            "MAPE",
            "by what percentage is the forecast off?",
            "undefined when nothing was sold, and inflated on low sellers",
            "MAPE",
            "share",
        ),
        (
            "sMAPE",
            "a percentage that stays between 0 and 200%",
            "200% whenever the actual is zero and the forecast is not, however close",
            "sMAPE",
            "share",
        ),
        (
            "WAPE",
            "what share of the units sold is missed?",
            "big sellers dominate; says nothing about one slow product",
            "WAPE",
            "share",
        ),
        (
            "MASE",
            "is the forecast better than repeating last week, on the history?",
            "needs a history; a level, not a percentage",
            "MASE",
            "units",
        ),
        (
            "bias",
            "does the forecast run high or low on the whole?",
            "says nothing about accuracy: large errors can cancel out",
            "bias",
            "signed",
        ),
    ],
    columns=["measure", "the question it answers", "where it fails", "key", "kind"],
)
measures["products that sell daily"] = [show(rule_fast[k], kind) for k, kind in zip(measures["key"], measures["kind"])]
measures["products that sell rarely"] = [show(rule_rare[k], kind) for k, kind in zip(measures["key"], measures["kind"])]
guide(measures.drop(columns=["key", "kind"]))
explain(
    "Seven measures of error, on the same forecast",
    why="'How wrong is the forecast?' has no single answer. Each measure weighs the misses differently, and a model can win on one and lose on another. "
    "The table scores one forecast, the seasonal naive one (each day like the same weekday of last week), separately for the products that sell every day and "
    "for those that sell rarely, to show what each measure does when the series has zeros.",
    good="a measure that stays defined on every series, can be compared across products, and that the business can read.",
    bad="choosing the measure after seeing which one flatters the model, or averaging percentage errors over products that sell one unit a week.",
    here=f"for the products that sell rarely the MAPE has to leave out {rule_rare['MAPE leaves out']:.0%} of the days, those on which nothing was sold. The sMAPE is defined on those days but says little: "
    f"when one of forecast and actual is zero and the other is not, it scores 200% whether the miss is one unit or ten, and that is the case on {all_or_nothing:.0%} of these days. "
    f"Even among products that sell daily the MAPE depends on volume: {low_volume:.0%} for the slowest of them and {high_volume:.0%} for the fastest, for the same method. "
    f"The WAPE and the MASE stay defined everywhere. The MASE of the seasonal naive forecast is close to 1 by construction ({rule_fast['MASE']:.2f} on daily sellers), which is what makes it "
    "the benchmark: a model is worth having when its MASE is well below 1. From here on models are ranked by MASE (every series counts the same) and reported in WAPE "
    "(what share of the units is missed), with the bias next to them because an order follows the sum of the forecast, not its accuracy.",
    plain="a percentage error is meaningless for a product that sells nothing most days. The measures that survive ask 'how many units are missed out of those sold' and "
    "'is this better than repeating last week'.",
    topics=["MAE (forecast)", "RMSE (forecast)", "MAPE (forecast)", "sMAPE", "WAPE", "MASE", "forecast bias", "benchmark"],
)

# %% [markdown]
# ## 8 · The classical models: one series at a time
#
# Ten ways of forecasting a series from its own past, from the simplest to the most elaborate. The four benchmarks
# and Croston's method cost nothing and are run on all 500 series. The six statistical models are fitted series by
# series, which takes time, so they are run on a panel of 40 series chosen to represent the three ways of selling.

# %%
chapter("8 · The classical models: one series at a time")
forecasts["Moving average, 7 days"] = at_origins(fc.moving_average, 7)
forecasts["Moving average, 28 days"] = at_origins(fc.moving_average, 28)
BENCHMARKS = ["Naive", "Seasonal naive", "Moving average, 7 days", "Moving average, 28 days"]
bench_scores = pd.DataFrame({name: score(forecasts[name]) for name in BENCHMARKS}).T[
    ["MASE", "WAPE", "bias", "MAE", "RMSE"]
]
shown_origin = TEST_ORIGINS[3]
back = np.arange(shown_origin - 28, shown_origin)
ahead = np.arange(shown_origin, shown_origin + HORIZON)
fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.5})
ax = axes[0]
ax.plot(back - shown_origin, demand[pick_smooth, back], color=INK, lw=1.2, label="history")
ax.plot(
    ahead - shown_origin, truth[pick_smooth, ahead], color=INK, lw=1.2, ls=":", marker="o", ms=3, label="what happened next"
)
ax.set_ylim(0, max(demand[pick_smooth, back].max(), truth[pick_smooth, ahead].max()) * 1.4)
for name, colour in zip(BENCHMARKS, (PINK, ORANGE, GREEN, BLUE)):
    ax.plot(ahead - shown_origin, forecasts[name][pick_smooth, 3], color=colour, lw=1.6, label=name.lower())
ax.axvline(-0.5, color=INK, lw=0.7)
ax.set_xlabel("days from the forecast origin")
ax.set_ylabel("units")
ax.set_title(f"Four benchmarks on {series.loc[pick_smooth, 'product']}, store {series.loc[pick_smooth, 'store_id']}")
ax.legend(fontsize=7.5, ncol=3, loc="upper left")
ax = axes[1]
ax.barh(bench_scores.index[::-1], bench_scores["MASE"][::-1], color=[BLUE, GREEN, ORANGE, PINK])
ax.axvline(1, color=INK, lw=0.8, ls=":")
for y, v in enumerate(bench_scores["MASE"][::-1]):
    ax.text(v - 0.03, y, f"{v:.2f}", va="center", ha="right", fontsize=9, color="white")
ax.set_xlim(0, bench_scores["MASE"].max() * 1.08)
ax.set_xlabel("MASE over all 500 series (lower is better)")
ax.set_title("And over every series")
ax.grid(axis="y", visible=False)
plt.show()
guide(
    bench_scores.reset_index(names="benchmark").assign(
        MASE=lambda t: t["MASE"].round(3),
        WAPE=lambda t: t["WAPE"].map("{:.1%}".format),
        bias=lambda t: t["bias"].map("{:+.1%}".format),
        MAE=lambda t: t["MAE"].round(2),
        RMSE=lambda t: t["RMSE"].round(2),
    )
)
best_benchmark = bench_scores["MASE"].idxmin()
explain(
    "The benchmarks: naive, seasonal naive and moving averages",
    why="before any model, the forecasts that need none. The naive forecast repeats the last day. The seasonal naive forecast repeats the last week, day for day. "
    "A moving average repeats the average of the last 7 or 28 days. They set the floor: a model that cannot beat them is not worth its complexity, and the best of them "
    "is the baseline of the business, because today's ordering rule is a 28-day average.",
    good="a model that beats the best benchmark by a margin a test can tell from chance.",
    bad="comparing a model only with the naive forecast, the weakest of the four, or not comparing at all.",
    here=f"the 28-day average is the best of the four (MASE {bench_scores.loc['Moving average, 28 days', 'MASE']:.2f}, WAPE {bench_scores.loc['Moving average, 28 days', 'WAPE']:.0%}), and the seasonal naive "
    f"forecast is no better than the naive one ({bench_scores.loc['Seasonal naive', 'MASE']:.2f} against {bench_scores.loc['Naive', 'MASE']:.2f}). The reason is in the chart: one day of one product in one "
    "store is mostly noise, and repeating a noisy day copies its noise into the forecast, while an average of 28 days cancels it. The weekly rhythm that was so clear for a "
    "whole family in chapter 4 is worth less than that cancelling when the series is this small. All four share one blind spot: none knows that a promotion starts next Monday.",
    plain="for a single product in a single store, 'the average of the last four weeks' is a better guess than 'the same as last Saturday'. Today's rule is not stupid; it is just blind to the calendar.",
    topics=["naive forecast", "seasonal naive forecast", "moving averages"],
)

# %%
rng = np.random.default_rng(SEED)
kind = classes["class"].to_numpy()
free = lambda mask, n: list(
    rng.choice(np.where(mask & ~np.isin(np.arange(N), [pick_smooth, pick_rare]))[0], n, replace=False)
)  # noqa: E731
PANEL = np.array(
    sorted([pick_smooth, pick_rare] + free(kind == "smooth", 23) + free(kind == "erratic", 8) + free(rare, 7))
)  # 24 smooth, 8 erratic, 8 that sell rarely
festive = np.maximum(panel.calendar["is_holiday"], panel.calendar["is_eve"]).to_numpy().astype(float)
known = np.stack(
    [
        panel.promo.astype(float),
        panel.after_promo.astype(float),
        np.tile(festive, (N, 1)),
        np.log(panel.price / series["ref_price"].to_numpy()[:, None]),
    ],
    axis=2,
)
holiday_table = (
    panel.calendar.loc[panel.calendar["holiday"] != "", ["date", "holiday"]]
    .rename(columns={"date": "ds"})
    .assign(lower_window=-1, upper_window=0)
)
started = time.time()
classic, notes = L.classical(
    demand[PANEL], known[PANEL], dates, holiday_table, TEST_ORIGINS, HORIZON
)  # six models x 40 series x 7 origins
classical_seconds = time.time() - started
in_panel = {int(s): i for i, s in enumerate(PANEL)}
panel_score = lambda forecast: score(forecast, PANEL)  # noqa: E731
panel_scores = pd.DataFrame(
    {name: panel_score(forecasts[name][PANEL]) for name in BENCHMARKS}
    | {name: panel_score(classic[name]) for name in L.CLASSICAL}
).T[["MASE", "WAPE", "bias"]]
forms = notes["ets form"].value_counts()

i = in_panel[pick_smooth]
fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.22})
ax = axes[0]
ax.plot(back - shown_origin, demand[pick_smooth, back], color=INK, lw=1.2, label="history")
ax.plot(
    ahead - shown_origin, truth[pick_smooth, ahead], color=INK, lw=1.2, ls=":", marker="o", ms=3, label="what happened next"
)
ax.set_ylim(0, max(demand[pick_smooth, back].max(), truth[pick_smooth, ahead].max()) * 1.4)
for name, colour, dash in (
    ("Holt-Winters", ORANGE, "-"),
    ("ETS", GREEN, (0, (3, 3))),
    ("SARIMA", BLUE, "-"),
):  # ETS is dashed: on this series it chose the same form as Holt-Winters
    ax.plot(ahead - shown_origin, classic[name][i, 3], color=colour, lw=1.6, ls=dash, label=name)
ax.axvline(-0.5, color=INK, lw=0.7)
ax.set_xlabel("days from the forecast origin")
ax.set_ylabel("units")
ax.set_title("Exponential smoothing and SARIMA on the same series")
ax.legend(fontsize=7.5, ncol=5, loc="upper left")
ax = axes[1]
constants = notes[["smoothing_level", "smoothing_seasonal", "smoothing_trend"]].rename(
    columns={"smoothing_level": "level", "smoothing_seasonal": "week", "smoothing_trend": "trend"}
)
ax.boxplot(
    [constants[c] for c in constants],
    tick_labels=list(constants),
    widths=0.5,
    patch_artist=True,
    boxprops={"facecolor": "none", "edgecolor": BLUE},
    medianprops={"color": ORANGE},
    flierprops={"markersize": 3},
)
ax.set_ylabel("weight given to the newest day")
ax.set_title("Holt-Winters: how fast each part learns")
ax.grid(axis="x", visible=False)
plt.show()
explain(
    "Exponential smoothing: ETS and Holt-Winters",
    why="a moving average gives the same weight to each of the last 28 days and none to the 29th. Exponential smoothing gives the newest day a weight, the day before a "
    "little less, and so on without a cliff. Holt-Winters keeps three such running estimates, a level, a trend and a profile of the week, each updated a little every day. "
    "ETS is the same idea written as a statistical model with a likelihood, so that different forms (with or without trend, with or without a weekly profile) "
    "can be compared with an information criterion and the best one kept for each series.",
    good="smoothing weights that are small but not zero: the model learns steadily and is not thrown by one odd day.",
    bad="a level weight near 1 (the model has become the naive forecast) or a form with more parts than the series can support.",
    here=f"across the {len(PANEL)} series of the panel Holt-Winters gives the newest day a median weight of {constants['level'].median():.2f} for the level and "
    f"{constants['week'].median():.2f} for the weekly profile: it averages over many weeks, which is right for series this noisy. ETS chose a form with a weekly profile for "
    f"{int(forms.drop('level only (A,N,N)', errors='ignore').sum())} series and a level alone for {int(forms.get('level only (A,N,N)', 0))}, all of them products that sell rarely, where there is no rhythm to estimate; "
    f"only {int(forms.get('level + damped trend + week (A,Ad,A)', 0))} wanted a trend. Holt-Winters is given a trend whether it wants one or not, and estimates its weight at "
    f"{constants['trend'].median():.2f} for the typical series: it ends up as the same model, and the two forecasts differ by {np.abs(classic['ETS'] - classic['Holt-Winters']).mean():.2f} units a day on average. "
    f"On the panel ETS reaches a MASE of {panel_scores.loc['ETS', 'MASE']:.2f} and Holt-Winters {panel_scores.loc['Holt-Winters', 'MASE']:.2f}, against "
    f"{panel_scores.loc['Moving average, 28 days', 'MASE']:.2f} for the 28-day average: no better than the benchmark. Choosing the form per series, as ETS does, is Occam's razor applied "
    "inside one family of models: the simplest form the data supports.",
    plain="these models are a smarter moving average: recent days count more, and each weekday has its own usual level. On a single product in a single store, the smart "
    "average and the plain one end up in the same place.",
    topics=["ETS", "Holt-Winters"],
)

# %%
y_example = demand[pick_smooth, : TEST_ORIGINS[0]]
x_example = known[pick_smooth, : TEST_ORIGINS[0]]
fitted = {
    "ARIMA(1,1,1)": SARIMAX(y_example, order=L.ARIMA_ORDER, concentrate_scale=True).fit(disp=False, maxiter=40),
    "SARIMA(1,0,1)(0,1,1)7": SARIMAX(
        y_example, order=L.SEASONAL_ORDER[0], seasonal_order=L.SEASONAL_ORDER[1], concentrate_scale=True
    ).fit(disp=False, maxiter=40),
    "ARIMAX: the same + promotion, holiday, price": SARIMAX(
        y_example, exog=x_example, order=L.SEASONAL_ORDER[0], seasonal_order=L.SEASONAL_ORDER[1], concentrate_scale=True
    ).fit(disp=False, maxiter=40),
}
left_over = {
    name: ts.ljung_box(fit.resid[WEEK:], lags=L.LB_LAGS, model_df=2 if "ARIMA(1,1,1)" in name else 3)
    for name, fit in fitted.items()
}
fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.0), sharey=True, gridspec_kw={"wspace": 0.08})
band = 1.96 / np.sqrt(len(y_example))
for ax, (name, check), colour in zip(axes, left_over.items(), (PINK, BLUE, GREEN)):
    ax.bar(np.arange(1, L.LB_LAGS + 1), check.extra["acf"], color=colour, width=0.7)
    ax.axhspan(-band, band, color=GREY, alpha=0.25, lw=0)
    ax.set_title(f"{name.split(':')[0]}\nLjung-Box p {stats.fmt_p(check.p)}", fontsize=9.5)
    ax.set_xlabel("lag (days)")
    ax.set_xticks([1, 7, 14])
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("autocorrelation of the residuals")
plt.show()
passing = {
    name: float((notes[f"Ljung-Box p, {name}"] > 0.05).mean())
    for name in ("ETS", "Holt-Winters", "ARIMA", "SARIMA", "ARIMAX")
}
exog_names = ["promotion", "week after a promotion", "holiday or eve", "log price"]
arimax_fit = fitted["ARIMAX: the same + promotion, holiday, price"]
guide(
    pd.DataFrame(
        {
            "what the ARIMAX of this series learned": exog_names,
            "units added per day": [f"{v:+.1f}" for v in arimax_fit.params[:4]],
            "standard error": [f"{v:.1f}" for v in arimax_fit.bse[:4]],
        }
    )
)
left_over["SARIMA(1,0,1)(0,1,1)7"].show(
    "ARIMA, SARIMA and ARIMAX, and Ljung-Box to see what each leaves unexplained",
    why="an ARIMA model forecasts a series from its own recent values and its own recent errors, after differencing it if it wanders. SARIMA adds the same idea at the "
    "seasonal lag: today is compared with seven days ago, as the stationarity tests of chapter 5 suggested. ARIMAX adds what is known from outside: promotions, holidays "
    "and the price. The Ljung-Box test then looks at what a model leaves behind. If the residuals are still correlated with their own past, there was a pattern "
    "the model did not use.",
    good="residuals that are noise: no autocorrelation outside the grey band, a Ljung-Box p-value above 0.05.",
    bad="a spike at lags 7 and 14 (the model missed the week), or residuals that look like noise only because the test has little power on a short series.",
    here=f"On this series the plain ARIMA leaves the week in its residuals: autocorrelation {left_over['ARIMA(1,1,1)'].extra['acf'][6]:.2f} at lag 7 and Ljung-Box p {stats.fmt_p(left_over['ARIMA(1,1,1)'].p)}. "
    f"SARIMA removes it (largest autocorrelation {abs(left_over['SARIMA(1,0,1)(0,1,1)7'].effect):.2f}, p {stats.fmt_p(left_over['SARIMA(1,0,1)(0,1,1)7'].p)}), and ARIMAX has p {stats.fmt_p(left_over[list(fitted)[2]].p)}. "
    f"Across the panel the residuals pass the test in {passing['ARIMA']:.0%} of series for ARIMA, {passing['SARIMA']:.0%} for SARIMA and {passing['ARIMAX']:.0%} for ARIMAX "
    f"({passing['ETS']:.0%} for ETS, {passing['Holt-Winters']:.0%} for Holt-Winters). Clean residuals do not make a model accurate, though. What moves the accuracy is the last step: SARIMA reaches a MASE of "
    f"{panel_scores.loc['SARIMA', 'MASE']:.2f} on the panel, level with the 28-day average ({panel_scores.loc['Moving average, 28 days', 'MASE']:.2f}), and ARIMAX {panel_scores.loc['ARIMAX', 'MASE']:.2f}. "
    "The gain comes from knowing the promotion plan, not from modelling the series' memory.",
    plain="a model can describe the past rhythm of a series perfectly and still be caught out by next week's promotion. Being told about the promotion is worth more than any amount of cleverness about the past.",
    topics=["ARIMA", "SARIMA", "ARIMAX", "Ljung-Box"],
)

# %%
from prophet import Prophet  # noqa: E402

from cmdstanpy.utils import get_logger  # noqa: E402

get_logger().setLevel(logging.ERROR)  # its first call sets the level to DEBUG: without this every fit prints two lines

prophet_model = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=True,
    daily_seasonality=False,
    holidays=holiday_table,
    seasonality_mode="additive",
    uncertainty_samples=0,
)
prophet_model.add_regressor("promo")
prophet_model.fit(pd.DataFrame({"ds": dates[: TEST_ORIGINS[0]], "y": y_example, "promo": x_example[:, 0]}))
parts = prophet_model.predict(pd.DataFrame({"ds": dates[: TEST_ORIGINS[0]], "promo": x_example[:, 0]}))
fig, axes = plt.subplots(1, 4, figsize=(12.0, 2.8), gridspec_kw={"wspace": 0.42})
axes[0].plot(np.arange(len(parts)) / WEEK, parts["trend"], color=BLUE)
axes[0].set_title("trend")
axes[0].set_xlabel("week")
axes[0].set_ylabel("units a day")
week_part = parts.groupby(parts["ds"].dt.weekday)["weekly"].mean()
axes[1].bar(WEEKDAYS, week_part, color=ORANGE)
axes[1].set_title("+ day of the week")
axes[1].tick_params(axis="x", labelsize=7.5)
year_part = parts.iloc[-364:]
axes[2].plot(
    year_part["ds"].dt.dayofyear.to_numpy()[np.argsort(year_part["ds"].dt.dayofyear.to_numpy())],
    year_part["yearly"].to_numpy()[np.argsort(year_part["ds"].dt.dayofyear.to_numpy())],
    color=GREEN,
)
axes[2].set_title("+ time of year")
axes[2].set_xlabel("day of the year")
promo_part = float(parts.loc[x_example[:, 0] == 1, "promo"].mean())
holiday_part = float(parts.loc[parts["holidays"] != 0, "holidays"].mean())
axes[3].bar(["promotion\nday", "holiday\nor eve"], [promo_part, holiday_part], color=[AMBER, PINK], width=0.5)
axes[3].set_title("+ events")
for ax in axes[1:]:
    ax.axhline(0, color=INK, lw=0.7)
    ax.grid(axis="x", visible=False)
plt.show()
explain(
    "Prophet: a forecast built from parts that can be read",
    why="Prophet does not model the memory of a series at all. It adds up a trend that is allowed to bend at a few dates, a profile of the week, a wave for the year, "
    "the effect of each holiday and the effect of whatever extra columns it is given. Each part can be drawn and discussed with someone who is not a statistician, "
    "which is its main attraction.",
    good="parts that match what is known about the business, and an accuracy close to models that are harder to explain.",
    bad="a trend that bends to follow noise, or a business that needs the forecast to react to last week (Prophet has no way to).",
    here=f"for this cola series the parts are what chapter 4 showed for the family: a Saturday peak ({week_part.max():+.1f} units against {week_part.min():+.1f} on the quietest day), a summer "
    f"wave of {year_part['yearly'].max() - year_part['yearly'].min():.0f} units from trough to peak, {promo_part:+.0f} units on a promotion day and {holiday_part:+.0f} on a holiday. "
    f"On the panel Prophet reaches a MASE of {panel_scores.loc['Prophet', 'MASE']:.2f}, level with ARIMAX ({panel_scores.loc['ARIMAX', 'MASE']:.2f}): the two models that know the promotion plan "
    "stand together, well ahead of those that do not. Its parts add where the simulator multiplies (a promotion adds the same number of units in January and in July), "
    "which costs it accuracy on products with a strong season.",
    plain="Prophet says: sales are the usual level, plus what a Saturday adds, plus what July adds, plus what a promotion adds. Easy to explain, and nearly as good as anything else that is told about promotions.",
    topics=["Prophet"],
)

# %%
forecasts["Croston"] = np.stack(
    [np.repeat(fc.croston(demand[:, :o], 0.1)[:, None], HORIZON, axis=1) for o in TEST_ORIGINS], axis=1
)
croston_sba = np.stack(
    [np.repeat(fc.croston(demand[:, :o], 0.1, "sba")[:, None], HORIZON, axis=1) for o in TEST_ORIGINS], axis=1
)
rare_scores = pd.DataFrame(
    {
        "Zero (never sells)": score(np.zeros_like(actual[rare]), rare),
        "Naive": score(forecasts["Naive"][rare], rare),
        "Seasonal naive": score(forecasts["Seasonal naive"][rare], rare),
        "Moving average, 28 days": score(forecasts["Moving average, 28 days"][rare], rare),
        "Croston": score(forecasts["Croston"][rare], rare),
        "Croston, corrected (SBA)": score(croston_sba[rare], rare),
    }
).T[["MASE", "RMSE", "bias"]]
croston_daily = score(forecasts["Croston"][daily_sellers], daily_sellers)["MASE"]
fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.4), gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.55})
ax = axes[0]
last_weeks = np.arange(TEST_ORIGINS[3] - 84, TEST_ORIGINS[3])
ax.bar(last_weeks - TEST_ORIGINS[3], demand[pick_rare, last_weeks], color=GREY, width=0.8, label="units sold")
ax.bar(ahead - TEST_ORIGINS[3], truth[pick_rare, ahead], color=INK, width=0.8, alpha=0.5, label="what happened next")
ax.plot(ahead - TEST_ORIGINS[3], forecasts["Croston"][pick_rare, 3], color=BLUE, lw=2, label="Croston: units per day")
ax.plot(ahead - TEST_ORIGINS[3], forecasts["Seasonal naive"][pick_rare, 3], color=ORANGE, lw=1.4, label="seasonal naive")
ax.axvline(-0.5, color=INK, lw=0.7)
ax.set_xlabel("days from the forecast origin")
ax.set_ylabel("units")
ax.set_title(f"{series.loc[pick_rare, 'product']}, store {series.loc[pick_rare, 'store_id']}")
ax.set_ylim(0, 6)
ax.legend(fontsize=7.5, loc="upper left", ncol=2)
ax.grid(axis="x", visible=False)
ax = axes[1]
ax.barh(rare_scores.index[::-1], rare_scores["RMSE"][::-1], color=[BLUE, BLUE, GREY, GREY, GREY, GREY])
for y, v in enumerate(rare_scores["RMSE"][::-1]):
    ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=8.5)
ax.set_xlim(0, rare_scores["RMSE"].max() * 1.15)
ax.set_xlabel(f"RMSE on the {int(rare.sum())} series that sell rarely")
ax.set_title("Forecasting products that rarely sell")
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", visible=False)
plt.show()
guide(
    rare_scores.reset_index(names="forecast").assign(
        MASE=lambda t: t["MASE"].round(3), RMSE=lambda t: t["RMSE"].round(3), bias=lambda t: t["bias"].map("{:+.1%}".format)
    )
)
explain(
    "Croston's method for intermittent demand",
    why="a series that is mostly zeros defeats the usual methods: the naive forecasts copy zeros, and smoothing the daily series mixes 'no sale today' with 'the product is dying'. "
    "Croston's method smooths two things separately, and only on the days with a sale: how many units a sale has, and how many days pass between two sales. Their ratio is a rate "
    "in units per day. The rate is known to run a little high; the Syntetos-Boylan correction (SBA) shrinks it.",
    good="a steady rate that is right on average (bias near zero): for a product that sells rarely, the order depends on the rate over nine days, not on guessing the day of the next sale.",
    bad="judging these forecasts by the absolute error alone. Forecasting zero every day wins that contest on a series that is zero four days in five, and the shelf stays empty forever.",
    here=f"on the {int(rare.sum())} series that sell rarely, forecasting zero has the lowest MASE ({rare_scores.loc['Zero (never sells)', 'MASE']:.2f}) and a bias of -100%: it is the best forecast of the typical day "
    f"and useless for ordering. Measured by RMSE, which rewards being right on average, Croston ({rare_scores.loc['Croston', 'RMSE']:.3f}) and its corrected version ({rare_scores.loc['Croston, corrected (SBA)', 'RMSE']:.3f}) "
    f"are level with the 28-day average ({rare_scores.loc['Moving average, 28 days', 'RMSE']:.3f}) and well ahead of the naive forecasts ({rare_scores.loc['Seasonal naive', 'RMSE']:.3f}). The correction does what it promises to the bias: "
    f"{rare_scores.loc['Croston', 'bias']:+.1%} without it, {rare_scores.loc['Croston, corrected (SBA)', 'bias']:+.1%} with it. Croston has no notion of weekday or season, so on the products that sell every day it is no better than a "
    f"long moving average (MASE {croston_daily:.2f}). It is a tool for one job.",
    plain="for a product that sells once a week, do not try to guess the day. Estimate how many sell per week and stock for that.",
    topics=["Croston's method"],
)
# %% [markdown]
# ## 9 · One model for all series: gradient boosting on lags and rolling windows
#
# The classical models learn each series alone: 500 small models, each with a few hundred noisy days. The opposite
# idea is one model trained on all the series at once. It never sees a series as such. It sees rows, one per store,
# product, forecast origin and day ahead, described by the recent past of that series and by what is known about the
# day to forecast. What it learns from cola in one store it can use for lemon soda in another.

# %%
chapter("9 · One model for all series: gradient boosting on lags and rolling windows")
forecasts["Poisson regression"] = np.stack(
    [models.at_origin(panel, o, np.arange(o, o + HORIZON)) for o in TEST_ORIGINS], axis=1
)  # the regression of chapter 6, used as a forecast
TRAIN_ORIGINS = F.origins(63, VALID - HORIZON, 14)  # every second Monday of the training weeks
train_table, valid_table = F.table(panel, demand, TRAIN_ORIGINS), F.table(panel, demand, VALID_ORIGINS)
scoring_table = F.table(
    panel, demand, TEST_ORIGINS, target=truth
)  # features from the history as recorded; scored against what customers wanted
FEATURES = F.feature_names(train_table)
groups_of_features = {
    "the last days and their averages": [
        f
        for f in FEATURES
        if f.startswith(
            ("lag_", "mean_", "std_", "same_weekday", "zero_share", "days_since", "stockout_share", "log_level")
        )
    ],
    "the promotion plan": ["promo", "after_promo", "promo_share_7", "promo_share_28"],
    "prices": ["price_ratio", "price_change", "competitor_ratio"],
    "the calendar": ["weekday", "year_sin", "year_cos", "holiday_or_eve", "h"],
    "which product, which store": F.STATIC,
}
guide(
    pd.DataFrame(
        {
            "group of columns": list(groups_of_features),
            "columns": [len(v) for v in groups_of_features.values()],
            "what they are": [
                "each of the last 7 days; averages of the last 7, 14, 28 and 56 days; the last four values of the same weekday; how often the series sells nothing",
                "is the day to forecast on promotion, or in the week after one; how much of the recent past was on promotion (so that the averages can be read correctly)",
                "the planned shelf price against the reference price and against the last four weeks; the competitor's last known price",
                "weekday, time of year (as a sine and a cosine), holiday or eve, how many days ahead",
                "product, family, kind of location, floor area, reference price",
            ],
            "known on the morning of the forecast?": [
                "yes: the past",
                "yes: promotions are planned weeks ahead",
                "yes for the chain's own price; the competitor's is the last one collected",
                "yes",
                "yes",
            ],
        }
    )
)
print(
    f"{len(train_table):,} training rows from {len(TRAIN_ORIGINS)} origins · {len(valid_table):,} validation rows · {len(scoring_table):,} test rows · {len(FEATURES)} columns"
)
train_table[
    ["series", "origin", "h", "lag_1", "mean_28", "same_weekday_4", "promo", "price_ratio", "weekday", "target"]
].sample(5, random_state=SEED).round(2)

# %%
LGB_PARAMS = dict(objective="poisson", learning_rate=0.12, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.5, bagging_freq=1, lambda_l2=1.0, max_bin=63,
                  seed=SEED, deterministic=True, force_col_wise=True, num_threads=2, verbose=-1)  # fmt: skip
dataset = lambda frame: lgb.Dataset(
    frame[FEATURES],
    label=frame["target"],
    init_score=frame["offset"],
    categorical_feature=F.CATEGORICAL,
    free_raw_data=False,
)  # noqa: E731
predict = lambda model, frame, rounds=None: np.exp(
    model.predict(frame[FEATURES], raw_score=True, num_iteration=rounds) + frame["offset"].to_numpy()
)  # noqa: E731
to_cube = lambda values, n_origins, horizon=HORIZON: values.reshape(n_origins, horizon, N).transpose(
    2, 0, 1
)  # rows of a table -> (series, origin, day ahead)  # noqa: E731

unseen_stores = sorted(
    np.random.default_rng(SEED).choice(store_ids, 2, replace=False)
)  # two stores the first model never sees, to test it on series it has not met
unseen = series["store_id"].isin(unseen_stores).to_numpy()
started = time.time()
first = lgb.train(
    LGB_PARAMS,
    dataset(train_table[~unseen[train_table["series"]]]),
    num_boost_round=600,
    valid_sets=[dataset(valid_table)],
    callbacks=[lgb.early_stopping(25, verbose=False)],
)
ROUNDS = first.best_iteration
valid_actual = valid_table["target"].to_numpy()
checkpoints = sorted({1, 3, 6, 12, 25, 50, 75, 100, ROUNDS, ROUNDS + 25})
learning = pd.Series({k: fc.wape(valid_actual, predict(first, valid_table, k)) for k in checkpoints})
valid_forecast = predict(first, valid_table)
unseen_rows = unseen[valid_table["series"]]
wape_seen, wape_unseen = fc.wape(valid_actual[~unseen_rows], valid_forecast[~unseen_rows]), fc.wape(
    valid_actual[unseen_rows], valid_forecast[unseen_rows]
)
rule_seen, rule_unseen = (
    fc.wape(valid_actual[rows], np.exp(valid_table["offset"].to_numpy()[rows])) for rows in (~unseen_rows, unseen_rows)
)  # the 28-day average on the same rows
booster = lgb.train(
    LGB_PARAMS, dataset(pd.concat([train_table, valid_table], ignore_index=True)), num_boost_round=ROUNDS
)  # all stores, training and validation weeks, the tuned number of trees
boosting_seconds = time.time() - started
forecasts["LightGBM"] = to_cube(predict(booster, scoring_table), len(TEST_ORIGINS))
gain = pd.Series(booster.feature_importance("gain"), index=FEATURES)
gain_by_group = pd.Series({name: gain[columns].sum() for name, columns in groups_of_features.items()}) / gain.sum()
global_scores = pd.DataFrame(
    {name: score(forecasts[name]) for name in ("Moving average, 28 days", "Poisson regression", "LightGBM")}
).T
ceiling = score(
    np.stack([hidden["expected"][:, o : o + HORIZON] for o in TEST_ORIGINS], axis=1)
)  # a forecast that knows the true expected demand: nothing can beat it

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4), gridspec_kw={"wspace": 0.5, "width_ratios": [1, 1.05, 1]})
ax = axes[0]
ax.plot(learning.index, learning.values, marker="o", color=BLUE)
ax.axvline(ROUNDS, color=INK, lw=0.8, ls=":")
ax.text(ROUNDS - 4, learning.max() * 0.985, f"stopped at {ROUNDS} trees", ha="right", fontsize=8)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("trees")
ax.set_ylabel("WAPE on the validation weeks")
ax.set_title("Learning, tree by tree")
ax = axes[1]
wrapped = {
    "the last days and their averages": "the last days\nand their averages",
    "which product, which store": "which product,\nwhich store",
}
ax.barh([wrapped.get(k, k) for k in gain_by_group.sort_values().index], gain_by_group.sort_values().values, color=BLUE)
for y, v in enumerate(gain_by_group.sort_values().values):
    ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=8.5)
ax.set_xlim(0, gain_by_group.max() * 1.2)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("What the trees split on (share of gain)")
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", visible=False)
ax = axes[2]
names = ["Moving average, 28 days", "Poisson regression", "LightGBM"]
ax.bar(
    ["28-day\naverage", "Poisson\nregression", "LightGBM", "true mean\n(ceiling)"],
    [global_scores.loc[n, "WAPE"] for n in names] + [ceiling["WAPE"]],
    color=[GREY, GREEN, BLUE, AMBER],
    width=0.6,
)
for x, v in enumerate([global_scores.loc[n, "WAPE"] for n in names] + [ceiling["WAPE"]]):
    ax.text(x, v + 0.005, f"{v:.1%}", ha="center", fontsize=8.5)
ax.set_ylim(0, global_scores.loc[names[0], "WAPE"] * 1.14)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("WAPE on the test origins, all series")
ax.tick_params(axis="x", labelsize=8)
ax.grid(axis="x", visible=False)
plt.show()
explain(
    "Gradient boosting on lags and rolling windows (LightGBM): one model for 500 series",
    why="a boosted model adds small decision trees one after another, each correcting what the previous ones got wrong. It has no notion of time: the past reaches it only "
    "as columns (yesterday's sales, the average of the last four weeks), and the future as other columns (weekday, promotion, price). Trained on every series at once, "
    "it has hundreds of thousands of rows to learn what a promotion or a holiday does, where a model fitted to one series has a handful of examples. Every quantity is "
    "divided by the recent level of its series, and the model predicts a multiple of that level, so that large and small sellers can share what they learn.",
    good="an error well below the benchmarks, close to the floor that the randomness of customers allows, and that holds on series the model has never seen.",
    bad="columns that look at the future (the model would be superb in validation and useless in the stores), or more trees than the validation weeks justify.",
    here=f"the model stops improving at {ROUNDS} trees. On the validation weeks its WAPE is {wape_seen:.1%} on the stores it was trained on and {wape_unseen:.1%} on the two stores it never saw "
    f"({', '.join(unseen_stores)}). Those two happen to be harder stores for any method: the 28-day average scores {rule_seen:.1%} and {rule_unseen:.1%} on the same rows, so the model removes "
    f"{100 * (rule_seen - wape_seen):.1f} points of error where it was trained and {100 * (rule_unseen - wape_unseen):.1f} where it was not. It learned how series behave, not which series they are, and can forecast a new store from its first weeks. "
    f"Refitted on all stores and scored on the test origins it reaches a WAPE of {global_scores.loc['LightGBM', 'WAPE']:.1%} and a MASE of {global_scores.loc['LightGBM', 'MASE']:.2f}, against "
    f"{global_scores.loc['Moving average, 28 days', 'WAPE']:.1%} and {global_scores.loc['Moving average, 28 days', 'MASE']:.2f} for the 28-day average. Two reference points put that in context. "
    f"The Poisson regression of chapter 6, which has no memory at all, scores {global_scores.loc['Poisson regression', 'WAPE']:.1%}. And a forecast that knew the true expected demand of every day "
    f"would still score {ceiling['WAPE']:.1%}: customers are random, and that part of a day's sales of one product in one store cannot be forecast by anyone. Of the {100 * (global_scores.loc['Moving average, 28 days', 'WAPE'] - ceiling['WAPE']):.1f} "
    f"points that separate the 28-day average from that floor, the model recovers {(global_scores.loc['Moving average, 28 days', 'WAPE'] - global_scores.loc['LightGBM', 'WAPE']) / (global_scores.loc['Moving average, 28 days', 'WAPE'] - ceiling['WAPE']):.0%}. "
    f"The trees split mostly on {gain_by_group.sort_values().index[-1]} ({gain_by_group.max():.0%} of the gain), then on {gain_by_group.sort_values().index[-2]} ({gain_by_group.sort_values().iloc[-2]:.0%}). The recent days count for less than their name suggests "
    f"({gain_by_group['the last days and their averages']:.0%}) because their main message, the level, is already given to the model as its starting point. Training took {boosting_seconds:.0f} seconds for both fits.",
    plain="one model that has watched all 500 series learns what a promotion does far better than 500 models that each watched one. It gets as close to the truth as the randomness of shoppers allows.",
    topics=["boosting on lags and rolling windows (LightGBM)"],
)

# %% [markdown]
# ## 10 · Recurrent networks: RNN, LSTM and GRU
#
# A boosted model is handed the past already summarised: someone decided that the average of 28 days matters. A
# recurrent network is handed the raw sequence of the last 28 days and has to work out its own summary. The three
# classic designs are trained here on the same windows, with the same size and the same training loop, so that only
# the design differs.

# %%
chapter("10 · Recurrent networks: RNN, LSTM and GRU")
NET_ORIGINS = F.origins(63, VALID - HORIZON, WEEK)  # every Monday of the training weeks
net_train, net_valid = F.windows(panel, demand, NET_ORIGINS), F.windows(panel, demand, VALID_ORIGINS)
net_test = F.windows(panel, demand, TEST_ORIGINS, target=truth)
sample = np.random.default_rng(SEED).choice(
    len(net_train[0]), 24_000, replace=False
)  # a fixed sample of the training windows keeps an epoch short
fit_on, tune_on = tuple(a[sample] for a in net_train[:3]), net_valid[:3]
BATCH, RATE, MAX_EPOCHS, PATIENCE = 256, 1e-2, 30, 3


def net_forecast(fit: dict) -> np.ndarray:
    """Forecasts of a trained network at the test origins, back from multiples of the level to units."""
    scaled = np.maximum(recurrent.predict(fit["net"], net_test[0], net_test[1]), 0.0) * net_test[3][:, None]
    return scaled.reshape(len(TEST_ORIGINS), N, HORIZON).transpose(1, 0, 2)


nets = {
    cell: recurrent.fit(cell, fit_on, tune_on, rate=RATE, batch=BATCH, epochs=MAX_EPOCHS, patience=PATIENCE, seed=SEED)
    for cell in ("RNN", "LSTM", "GRU")
}
rnn_small_steps = recurrent.fit(
    "RNN", fit_on, tune_on, rate=RATE * 0.3, batch=BATCH, epochs=MAX_EPOCHS, patience=PATIENCE, seed=SEED
)  # the plain RNN again, with smaller steps
rnn_entry = (
    rnn_small_steps if rnn_small_steps["best validation loss"] < nets["RNN"]["best validation loss"] else nets["RNN"]
)  # chosen on the validation weeks
for cell, fit in (("RNN", rnn_entry), ("LSTM", nets["LSTM"]), ("GRU", nets["GRU"])):
    forecasts[cell] = net_forecast(fit)
runs = {"RNN": nets["RNN"], f"RNN, learning rate {RATE * 0.3:g}": rnn_small_steps, "LSTM": nets["LSTM"], "GRU": nets["GRU"]}
net_scores = pd.DataFrame(
    {
        name: {
            "weights": fit["weights"],
            "epochs run": len(fit["history"]),
            "best epoch": fit["best epoch"],
            "stopped early": "yes" if fit["stopped early"] else "no",
            "seconds": round(fit["history"]["seconds"].iat[-1], 1),
            "validation loss": round(fit["best validation loss"], 4),
            "test MASE": round(score(net_forecast(fit))["MASE"], 3),
            "test WAPE": f"{score(net_forecast(fit))['WAPE']:.1%}",
        }
        for name, fit in runs.items()
    }
).T
fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (cell, fit) in zip(axes, nets.items()):
    history = fit["history"]
    ax.plot(history["epoch"], history["train loss"], color=GREY, marker="o", ms=3, label="training windows")
    ax.plot(history["epoch"], history["validation loss"], color=BLUE, marker="o", ms=3, label="validation weeks")
    ax.axvline(fit["best epoch"], color=INK, lw=0.8, ls=":")
    ax.set_title(f"{cell}: best at epoch {fit['best epoch']} of {len(history)}", fontsize=10)
    ax.set_xlabel("epoch")
    ax.set_xlim(0.5, max(len(f["history"]) for f in runs.values()) + 0.5)
axes[0].plot(
    rnn_small_steps["history"]["epoch"],
    rnn_small_steps["history"]["validation loss"],
    color=ORANGE,
    marker="o",
    ms=3,
    label="validation, smaller steps",
)
axes[0].set_ylabel("loss (squared error, in multiples of the level)")
axes[0].set_ylim(0.2, 0.3)
axes[0].legend(fontsize=7.5)
plt.show()
guide(net_scores.reset_index(names="network"))
guide(
    pd.DataFrame(
        {
            "network": ["RNN", "LSTM", "GRU"],
            "how it keeps a summary of the days it has read": [
                "one hidden state, rewritten at every day from the previous state and the new day",
                "a hidden state and a separate memory; three gates decide what to forget, what to add and what to show",
                "one state and two gates: how much of the old state to keep, and how much of it to use when reading the new day",
            ],
            "the usual argument": [
                "simplest and fastest, but it forgets: after 20 days little of day 1 is left",
                "can carry something for a long time, at the price of more weights",
                "nearly the memory of an LSTM with fewer weights",
            ],
        }
    )
)
small_name = f"RNN, learning rate {RATE * 0.3:g}"
net_mase = {cell: score(forecasts[cell])["MASE"] for cell in ("RNN", "LSTM", "GRU")}
net_valid_loss = {
    "RNN": rnn_entry["best validation loss"],
    "LSTM": nets["LSTM"]["best validation loss"],
    "GRU": nets["GRU"]["best validation loss"],
}  # of the runs entered
nets_agree = sorted(net_valid_loss, key=net_valid_loss.get) == sorted(net_mase, key=net_mase.get)
explain(
    "RNN, LSTM and GRU on the same windows",
    why="a recurrent network reads a sequence in order and keeps a running summary, the hidden state, which is all it remembers. A plain RNN rewrites that summary at every "
    "step, so early days fade quickly. The LSTM and the GRU add gates, small learned switches that decide what to keep and what to overwrite, so that something seen three "
    "weeks ago can survive. Each network here reads 28 days of sales (as multiples of the series' level), with their promotion and sold-out flags. Its summary is joined to what is "
    "known about the next 14 days and a dense layer outputs 14 forecasts at once.",
    good="a validation loss that falls and flattens, close to the training loss, and a test error that justifies the extra cost over simpler models.",
    bad="a training loss that keeps falling while the validation loss rises (the network is memorising), or three networks that differ by less than the noise between two runs.",
    here=f"with the same learning rate for all three, the plain RNN stops improving first: its validation loss is lowest at epoch {nets['RNN']['best epoch']} ({nets['RNN']['best validation loss']:.4f}), while the LSTM and the GRU "
    f"go on to epochs {nets['LSTM']['best epoch']} and {nets['GRU']['best epoch']} ({nets['LSTM']['best validation loss']:.4f} and {nets['GRU']['best validation loss']:.4f}). Given steps three times smaller the RNN reaches "
    f"{rnn_small_steps['best validation loss']:.4f}, and {'that run' if rnn_entry is rnn_small_steps else 'the first run'} is the one entered in the comparison, because its validation loss is the lower of the two. "
    f"So what looked like a gap between the designs was a matter of tuning: the gates make training less sensitive to the learning rate, and once each design has a rate that suits it the three validation losses are within "
    f"{max(net_valid_loss.values()) - min(net_valid_loss.values()):.4f} of each other. On the test weeks the three score a MASE of {net_mase['RNN']:.3f} (RNN), {net_mase['LSTM']:.3f} (LSTM) and {net_mase['GRU']:.3f} (GRU), "
    f"{max(net_mase.values()) - min(net_mase.values()):.3f} apart, "
    f"{'in the same order as their validation losses' if nets_agree else 'and not in the order of their validation losses: which of the three is best is not something these weeks can settle'}. They have "
    f"{net_scores.loc['RNN', 'weights']:,}, {net_scores.loc['LSTM', 'weights']:,} and {net_scores.loc['GRU', 'weights']:,} weights. There is little far back to remember here: the level is in the last few weeks, and "
    f"the season is given to the network as an input. All three are behind gradient boosting ({global_scores.loc['LightGBM', 'MASE']:.3f}) and the Poisson regression ({global_scores.loc['Poisson regression', 'MASE']:.3f}), "
    f"and the four runs took {net_scores['seconds'].astype(float).sum():.0f} seconds on a sample of {len(sample):,} windows, against {boosting_seconds:.0f} for the two boosting fits on all rows. "
    "Recurrent networks earn their place on long sequences with structure nobody knows how to summarise by hand. Fourteen days of sales of a product are not that.",
    plain="three kinds of neural network that read the last four weeks day by day. They work, they end up agreeing with each other, and they are beaten by simpler models that were told what to look at.",
    topics=["RNN", "LSTM", "GRU"],
)

# %%
rates = {}
for rate in (3e-4, RATE, 1e-1, 3e-1):
    rates[rate] = (
        nets["LSTM"]["history"]
        if rate == RATE
        else recurrent.fit("LSTM", fit_on, tune_on, rate=rate, batch=BATCH, epochs=8, patience=8, seed=SEED)["history"]
    )
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.4), gridspec_kw={"wspace": 0.25})
ax = axes[0]
for (rate, history), colour in zip(rates.items(), (GREY, BLUE, GREEN, AMBER)):
    ax.plot(
        history["epoch"][:8],
        history["validation loss"][:8].clip(upper=0.45),
        marker="o",
        ms=3,
        color=colour,
        label=f"learning rate {rate:g}",
    )
ax.set_ylim(0.24, 0.46)
ax.set_xlabel("epoch")
ax.set_ylabel("loss on the validation weeks")
ax.set_title("Four learning rates, the same LSTM")
ax.legend(fontsize=8)
ax = axes[1]
history = nets["LSTM"]["history"]
ax.plot(history["epoch"], history["validation loss"], color=BLUE, marker="o", ms=3, label="validation weeks")
ax.plot(history["epoch"], history["train loss"], color=GREY, marker="o", ms=3, label="training windows")
ax.axvline(nets["LSTM"]["best epoch"], color=INK, lw=0.8, ls=":")
ax.annotate(
    "best epoch:\nthese weights are kept",
    (nets["LSTM"]["best epoch"], history["validation loss"].min()),
    xytext=(-90, 30),
    textcoords="offset points",
    fontsize=8,
    arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.6},
)
ax.set_xlabel("epoch")
ax.set_title("Early stopping")
ax.legend(fontsize=8)
plt.show()
batches = int(nets["LSTM"]["history"]["batches"].iat[0])
after_8 = {rate: float(history["validation loss"].iloc[:8].min()) for rate, history in rates.items()}
last_8 = {rate: float(history["validation loss"].iloc[min(7, len(history) - 1)]) for rate, history in rates.items()}
lstm = nets["LSTM"]
explain(
    "Epoch, batch, learning rate, convergence and early stopping, on the LSTM",
    why="a network learns by small corrections. It forecasts a batch of windows, measures its error, and moves every weight a little in the direction that would have "
    "reduced it. The size of the move is the learning rate. One pass over all the training windows is an epoch. Training has converged when further epochs no longer "
    "lower the error. Early stopping watches the error on later weeks the network does not train on, and stops when it has not improved for a few epochs, keeping the best weights.",
    good="a validation loss that falls steadily and flattens; a learning rate one step below the largest one that still trains smoothly.",
    bad="a loss that jumps up and down or explodes (rate too high), or one that is still crawling down when the budget runs out (rate too low).",
    here=f"an epoch is {len(sample):,} windows in batches of {BATCH}: {batches} corrections of the weights. After 8 epochs the best validation loss is {after_8[3e-4]:.3f} with a learning rate of 0.0003 "
    f"(still falling: too slow), {after_8[RATE]:.3f} with {RATE:g}, {after_8[1e-1]:.3f} with 0.1 and {after_8[3e-1]:.3f} with 0.3, whose loss stands at {last_8[3e-1]:.2f} at the eighth epoch: steps that large "
    f"keep throwing the weights past the point they were heading for. The rate of {RATE:g} was kept. With it the LSTM ran {len(lstm['history'])} epochs of a budget of {MAX_EPOCHS}: its validation loss was lowest at epoch "
    f"{lstm['best epoch']} and did not improve in the following {PATIENCE}, so training stopped and the weights of epoch {lstm['best epoch']} were restored. "
    "The training loss was still inching down at that point, which is the usual picture: a network keeps getting better at the windows it has seen after it has stopped getting better at the future.",
    plain="training a network is like tuning a radio by turning the knob a little at a time. Turn too timidly and it takes all day; turn too hard and you keep overshooting the station. "
    "And you stop when the sound stops getting clearer, not when your hand is tired.",
    topics=["epoch", "batch", "learning rate", "convergence", "early stopping in neural networks"],
)
# %% [markdown]
# ## 11 · Which model, and is the difference real?
#
# Sixteen forecasts of the same days are now on the table. A league table ranks them, and a ranking always exists,
# even between models that are equally good. The tests of this chapter ask the next question: which differences would
# still be there with other series or other weeks?

# %%
chapter("11 · Which model, and is the difference real?")
EVERYWHERE = [
    "Naive",
    "Seasonal naive",
    "Moving average, 7 days",
    "Moving average, 28 days",
    "Croston",
    "Poisson regression",
    "LightGBM",
    "RNN",
    "LSTM",
    "GRU",
]  # forecast all 500 series
on_panel = {name: forecasts[name][PANEL] for name in EVERYWHERE} | classic  # all 16 models on the 40 series of the panel
series_mase = lambda forecast, rows=slice(None): fc.mase(
    actual[rows].reshape(len(actual[rows]), -1), forecast.reshape(len(forecast), -1), scale[rows]
)  # noqa: E731
panel_mase = pd.DataFrame(
    {name: series_mase(f, PANEL) for name, f in on_panel.items()}
)  # one row per series of the panel, one column per model
all_mase = pd.DataFrame({name: series_mase(forecasts[name]) for name in EVERYWHERE})  # the same for all 500 series
KNOWS_PLAN = {"ARIMAX", "Prophet", "Poisson regression", "LightGBM", "RNN", "LSTM", "GRU"}
HOW_FITTED = {
    name: "nothing to fit"
    for name in ("Naive", "Seasonal naive", "Moving average, 7 days", "Moving average, 28 days", "Croston")
} | {name: "one series at a time" for name in L.CLASSICAL}
HOW_FITTED |= {
    "Poisson regression": "one product at a time (20 stores)",
    "LightGBM": "all series at once",
    "RNN": "all series at once",
    "LSTM": "all series at once",
    "GRU": "all series at once",
}
league = pd.DataFrame(
    {
        "MASE, panel": panel_mase.mean(),
        "WAPE, panel": {name: score(f, PANEL)["WAPE"] for name, f in on_panel.items()},
        "bias, panel": {name: score(f, PANEL)["bias"] for name, f in on_panel.items()},
        "MASE, all 500": all_mase.mean(),
        "WAPE, all 500": {name: score(forecasts[name])["WAPE"] for name in EVERYWHERE},
        "told the promotion plan": {name: "yes" if name in KNOWS_PLAN else "no" for name in on_panel},
        "fitted": HOW_FITTED,
    }
).sort_values("MASE, panel")
ceiling_panel = score(np.stack([hidden["expected"][PANEL][:, o : o + HORIZON] for o in TEST_ORIGINS], axis=1), PANEL)[
    "MASE"
]

fig, ax = plt.subplots(figsize=(9.6, 4.6))
order = league.index[::-1]
ax.barh(order, league.loc[order, "MASE, panel"], color=[BLUE if name in KNOWS_PLAN else GREY for name in order])
for y, name in enumerate(order):
    ax.text(
        league.loc[name, "MASE, panel"] - 0.012,
        y,
        f"{league.loc[name, 'MASE, panel']:.3f}",
        va="center",
        ha="right",
        fontsize=8.5,
        color="white",
    )
ax.axvline(1, color=INK, lw=0.8, ls=":")
ax.axvline(ceiling_panel, color=AMBER, lw=1.2, ls="--")
ax.set_ylim(-0.6, len(order) + 0.7)
ax.text(
    ceiling_panel - 0.01,
    len(order) - 0.25,
    "a forecast that knew the true mean",
    ha="right",
    va="bottom",
    fontsize=8,
    color=INK,
)
ax.set_xlim(0, league["MASE, panel"].max() * 1.08)
ax.set_xlabel("MASE on the 40 series of the panel, 7 origins x 14 days (blue: the model is told the promotion plan)")
ax.set_title("Sixteen forecasts of the same days")
ax.grid(axis="y", visible=False)
plt.show()
guide(
    league.reset_index(names="model").assign(
        **{
            c: (lambda t, c=c: t[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}"))
            for c in ("MASE, panel", "MASE, all 500")
        },
        **{
            c: (lambda t, c=c: t[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}"))
            for c in ("WAPE, panel", "WAPE, all 500")
        },
        **{"bias, panel": lambda t: t["bias, panel"].map("{:+.1%}".format)},
    )
)
top, runner_up = league.index[0], league.index[1]
told, not_told = league[league["told the promotion plan"] == "yes"], league[league["told the promotion plan"] == "no"]
explain(
    "The league table",
    why="every model has forecast the same 98 days of the same series from the same information, so their errors can be laid side by side. The table is read in "
    "three steps: who beats the benchmarks, what the best models have in common, and how far the best is from what is possible at all.",
    good="a group of models clearly ahead of the benchmarks, for a reason that can be named.",
    bad="crowning the first of the table without asking whether the second would have been first on another sample.",
    here=f"the sixteen models fall into two groups, and what separates them is not sophistication. The {len(told)} models that are told the promotion plan score a MASE between "
    f"{told['MASE, panel'].min():.2f} and {told['MASE, panel'].max():.2f}; the {len(not_told)} that are not, between {not_told['MASE, panel'].min():.2f} and {not_told['MASE, panel'].max():.2f}. "
    f"ETS, Holt-Winters and ARIMA, for all their machinery, are behind a 28-day average ({league.loc['Moving average, 28 days', 'MASE, panel']:.3f}), and SARIMA is level with it ({league.loc['SARIMA', 'MASE, panel']:.3f}). "
    f"Inside the leading group the order is {', '.join(told.index)}: the first two are {told['MASE, panel'].iloc[2] - told['MASE, panel'].iloc[1]:.3f} ahead of the third, and the other five, networks and models fitted "
    f"one series at a time alike, are within {told['MASE, panel'].iloc[-1] - told['MASE, panel'].iloc[2]:.3f} of each other. "
    f"{top} leads with {league.loc[top, 'MASE, panel']:.3f}, {league.loc[runner_up, 'MASE, panel'] - league.loc[top, 'MASE, panel']:.3f} ahead of {runner_up}, "
    f"and a forecast that knew the true mean would score {ceiling_panel:.3f}. Whether a lead of that size means anything is the subject of the rest of the chapter.",
    plain="what a model knows matters more than how clever it is. The ones that are told about promotions win; among those, the differences are small.",
)

# %%
SIX = [
    "Moving average, 28 days",
    "ARIMAX",
    "Prophet",
    "Poisson regression",
    "LightGBM",
    "LSTM",
]  # the benchmark and one model of each kind that knows the plan
anova = rep.rm_anova(panel_mase[SIX].to_numpy())
sphericity = anova.extra["mauchly"]
anova.show(
    "Repeated-measures ANOVA on six models, with Mauchly's test and the Greenhouse-Geisser correction",
    why="the six models were scored on the same 40 series, and some series are simply harder than others for every model. A repeated-measures ANOVA removes that "
    "difference between series before asking whether the models' mean errors differ, which makes it far more sensitive than comparing six independent groups. It assumes "
    "sphericity: the difference between any two models should vary as much as the difference between any other two. Mauchly's test checks it. When it fails, the test "
    "is too confident, and the Greenhouse-Geisser correction shrinks its degrees of freedom by a factor epsilon (1 = no correction needed).",
    good="sphericity holds, or the conclusion survives the correction; and a large share of the variation between a series' scores is explained by the model (partial eta squared).",
    bad="reporting the uncorrected p-value when Mauchly's test has failed, or trusting a test of means on errors that are far from normal.",
    here=f"Both assumptions fail. Sphericity is rejected (Mauchly W {sphericity['W']:.3f}): the benchmark differs from the models far more erratically than the models differ among themselves. "
    f"Epsilon is {anova.extra['epsilon']:.2f}, so the degrees of freedom go from ({anova.extra['df'][0]}, {anova.extra['df'][1]}) to ({anova.extra['df corrected'][0]:.1f}, {anova.extra['df corrected'][1]:.1f}) "
    f"and the corrected p-value is {stats.fmt_p(anova.extra['p corrected'])}: the models differ, and the choice of model explains {anova.effect:.0%} of the variation that is left once the series are accounted for. "
    "The residuals are not normal either (a few series are much harder than the rest), so the same question is asked next with a test on ranks, which needs neither assumption.",
    plain="the models are not all equally good, even allowing for some products being harder to forecast than others. But the test that says so rests on assumptions the data does not meet, so it is asked again in a safer way.",
    topics=["repeated-measures ANOVA", "Mauchly's sphericity test", "Greenhouse-Geisser correction"],
)

# %%
ranked = rep.friedman(panel_mase.to_numpy())
pairs = rep.nemenyi(panel_mase.to_numpy(), list(panel_mase.columns))
mean_rank = pd.Series(pairs.attrs["mean ranks"]).sort_values()
critical = pairs.attrs["critical difference"]
tied_with_best = list(mean_rank.index[mean_rank - mean_rank.iloc[0] < critical])
fig, ax = plt.subplots(figsize=(9.6, 4.4))
order = mean_rank.index[::-1]
ax.barh(order, mean_rank[order], color=[BLUE if name in tied_with_best else GREY for name in order])
ax.axvspan(mean_rank.iloc[0], mean_rank.iloc[0] + critical, color=AMBER, alpha=0.18, lw=0)
ax.text(mean_rank.iloc[0] + critical / 2, -1.15, f"critical difference {critical:.2f}", ha="center", fontsize=8)
for y, name in enumerate(order):
    ax.text(mean_rank[name] + 0.12, y, f"{mean_rank[name]:.1f}", va="center", fontsize=8.5)
ax.set_ylim(-1.6, len(order) - 0.4)
ax.set_xlabel("mean rank over the 40 series (1 = best on every series); blue: cannot be told from the best")
ax.set_title("Friedman ranks and Nemenyi's critical difference")
ax.grid(axis="y", visible=False)
plt.show()
ranked.show(
    "Friedman test on all sixteen models, and Nemenyi's test for the pairs",
    why="the Friedman test replaces each series' sixteen errors by their ranks, 1 for the best model on that series to 16 for the worst, and asks whether some models rank "
    "consistently better. Ranks ignore how hard a series is and how skewed the errors are, so nothing is assumed about their distribution. Like any overall test it only "
    "says that some models differ. Nemenyi's test then compares every pair and gives one number, the critical difference: two models whose mean ranks are closer than that "
    "cannot be told apart, with the 120 comparisons accounted for.",
    good="a clear verdict overall (Kendall's W well above 0), and a critical difference small enough to separate the groups that matter.",
    bad="reading the order inside a group whose mean ranks are all within the critical difference of each other.",
    here=f"The series agree on the ranking to a large degree (Kendall's W {ranked.effect:.2f}). With 40 series and 16 models the critical difference is {critical:.2f} ranks. "
    f"{len(tied_with_best)} models are within it of the best: {', '.join(tied_with_best)}. So on this panel the test cannot separate {mean_rank.index[0]} (mean rank {mean_rank.iloc[0]:.1f}) from "
    f"{tied_with_best[-1]} ({mean_rank[tied_with_best[-1]]:.1f}); what it does establish is that all of them rank better than the models that ignore the promotion plan, from "
    f"{mean_rank.index[len(tied_with_best)]} ({mean_rank.iloc[len(tied_with_best)]:.1f}) down. Forty series are enough to tell the two groups apart and too few to rank the leaders. "
    "For that the two finalists are compared on all 500.",
    plain="ask each of 40 products to rank the 16 forecasts. They agree on which forecasts are bad. They do not agree enough on the best one for the difference to be trusted.",
    topics=["Friedman test", "Nemenyi post hoc test"],
)

# %%
A, B, RULE = "LightGBM", "Poisson regression", "Moving average, 28 days"
duel = rep.wilcoxon_signed(all_mase[A], all_mase[B])
duel_sign = rep.sign_test(all_mase[A], all_mase[B])
against_rule, against_rule_sign = rep.wilcoxon_signed(all_mase[A], all_mase[RULE]), rep.sign_test(
    all_mase[A], all_mase[RULE]
)
daily_miss = (
    lambda name: np.abs(forecasts[name] - actual).sum(0).ravel()
)  # units missed by the whole chain on each of the 98 test days, in time order  # noqa: E731
dm = ts.diebold_mariano(daily_miss(A), daily_miss(B), horizon=HORIZON)
dm_rule = ts.diebold_mariano(daily_miss(A), daily_miss(RULE), horizon=HORIZON)
worst = int(np.argmin(daily_miss(B) - daily_miss(A)))  # the test day on which boosting is furthest behind the regression
worst_date = dates[TEST_ORIGINS[worst // HORIZON] + worst % HORIZON]
by_kind = pd.DataFrame(
    {
        name: all_mase[name]
        .groupby(np.where(rare, "sell rarely", np.where(kind == "erratic", "sell daily, unevenly", "sell daily, evenly")))
        .mean()
        for name in (RULE, B, A)
    }
)
fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.4), gridspec_kw={"wspace": 0.28})
ax = axes[0]
gap = (all_mase[A] - all_mase[B]).clip(-0.4, 0.4)
ax.hist(gap, bins=41, color=BLUE)
ax.axvline(0, color=INK, lw=0.9)
ax.set_xlabel(f"MASE of {A} minus MASE of {B}, per series")
ax.set_ylabel("series")
ax.set_title(f"500 series: {duel_sign.effect:.0%} favour {A}")
ax = axes[1]
days = np.arange(len(daily_miss(A)))
ax.bar(
    days, daily_miss(B) - daily_miss(A), color=[BLUE if v > 0 else AMBER for v in daily_miss(B) - daily_miss(A)], width=0.9
)
for edge in range(HORIZON, len(days), HORIZON):
    ax.axvline(edge - 0.5, color=GREY, lw=0.6)
ax.set_xlabel("test day (7 origins of 14 days)")
ax.set_ylabel("regression's miss minus LightGBM's, units")
ax.set_title("Day by day, over the whole chain")
ax.grid(axis="x", visible=False)
plt.show()
guide(by_kind.round(3).reset_index(names="MASE by kind of series"))
duel.show(
    "The two finalists on all 500 series: sign test, Wilcoxon signed-rank and Diebold-Mariano",
    why="three paired tests, three different questions. The sign test asks in how many series one model beats the other, ignoring by how much. Wilcoxon's signed-rank test "
    "also ranks the size of each win, so a large win counts more than a narrow one; its effect size is the rank-biserial r, from -1 (the first model wins everywhere) to 1. "
    "Both treat the 500 series as the sample. The Diebold-Mariano test treats the days as the sample: it compares the total units missed by each model day after day, "
    "allowing for the errors of neighbouring days being correlated because they come from the same 14-day forecast.",
    good="the tests agree, and the effect is large enough to matter for the orders.",
    bad="quoting whichever of the three is significant. They can disagree for a good reason, and the reason says where the difference is.",
    here=f"Series by series the two models are tied: {A} has the lower MASE in {duel_sign.effect:.0%} of the series (sign test p {stats.fmt_p(duel_sign.p)}), and the signed-rank test finds no "
    f"systematic difference either. In units it is not a tie: over the 98 test days {A} misses {-dm.effect:.1%} fewer units than {B}, on {int((daily_miss(A) < daily_miss(B)).sum())} days out of {len(days)} "
    f"(Diebold-Mariano statistic {dm.statistic:.1f}, p {stats.fmt_p(dm.p)}). Both results are true. {A} is better on the series that sell every day and evenly (MASE {by_kind.loc['sell daily, evenly', A]:.3f} against "
    f"{by_kind.loc['sell daily, evenly', B]:.3f}), which carry most of the units, and the regression is as good or better on the uneven and the rare ones ({by_kind.loc['sell rarely', B]:.3f} against {by_kind.loc['sell rarely', A]:.3f}), "
    f"which are many series and few units. Against the 28-day average there is nothing to discuss: {A} wins in {against_rule_sign.effect:.0%} of the series (rank-biserial r {against_rule.effect:.2f}) "
    f"and misses {-dm_rule.effect:.0%} fewer units. The right-hand chart also shows the one day on which boosting is far behind: {worst_date:%d %B}, "
    f"{'Christmas Day. The regression has a term for its short opening hours; the boosted model was only told that it is a holiday, and forecast a busy one' if worst_date.month == 12 and worst_date.day == 25 else 'a day the regression happened to read better'}. "
    "A caveat belongs here: the Poisson regression has the same multiplicative form as the simulator, an advantage real data would not hand it. "
    "The decision between the two is left to what the forecast is for: chapter 12 turns both into orders and counts the cost.",
    plain="count products, and the two best models each win half the time. Count units, and one of them is ahead by a small, steady margin, because it is better on the big sellers.",
    topics=["Wilcoxon signed-rank test", "sign test", "rank-biserial r", "Diebold-Mariano test"],
)

# %%
# What a real project has: recorded sales, on the days that were neither lost nor sold out. Does it rank the models as the true demand does?
clean_days = np.stack([((~panel.missing) & (panel.stockout == 0))[:, o : o + HORIZON] for o in TEST_ORIGINS], axis=1)
till = np.stack([np.nan_to_num(units)[:, o : o + HORIZON] for o in TEST_ORIGINS], axis=1)
without_truth = pd.Series(
    {name: float(np.abs(forecasts[name] - till)[clean_days].sum() / till[clean_days].sum()) for name in EVERYWHERE}
)
with_truth = league.loc[EVERYWHERE, "WAPE, all 500"]
same_order = float(st.spearmanr(with_truth, without_truth[EVERYWHERE]).statistic)
SIMPLICITY = [RULE, B, A, "LSTM"]  # from the simplest to run and explain to the least
explain(
    "The ranking without the simulator's truth, and the rule for choosing (Occam's razor)",
    why="two loose ends. First, the models were scored against what customers wanted, which only a simulator knows; a real project would score them against recorded sales "
    "on the days that were neither lost nor sold out, and the conclusions should not depend on which is used. Second, the rule for choosing a model has to be stated before the "
    "money is counted, or any choice can be argued afterwards.",
    good="the same ranking with and without the truth, and a rule that prefers the simpler model unless the more complex one earns its keep.",
    bad="a ranking that changes with the yardstick, or a model chosen because it is the most impressive.",
    here=f"scored on recorded sales over the {clean_days.mean():.0%} of test days that were neither lost nor sold out, the ten models that forecast all series come out in the same order "
    f"(rank correlation {same_order:.2f}); {A} scores {without_truth[A]:.1%} that way and {with_truth[A]:.1%} against true demand. The rule for the choice: candidates are ordered from the "
    "simplest to run and explain (the 28-day average, the Poisson regression, gradient boosting, a recurrent network); a more complex candidate replaces a simpler one only if its "
    "orders cost less by a margin whose 95% interval excludes zero. The networks are out already: more complex than boosting and less accurate than both finalists. "
    "The 28-day average is out as a forecast: it loses to both by a wide and significant margin. That leaves the regression against boosting, on money.",
    plain="when two models are close, keep the simpler one unless the complicated one saves real money. That is the rule; the next chapter applies it.",
    topics=["Occam's razor"],
)
# %% [markdown]
# ## 12 · From a forecast to an order
#
# A forecast does not fill a shelf. The order does, and it needs two numbers the daily forecast does not give directly:
# how much will be wanted over the nine days the order has to cover, and how much to add on top because that figure
# will be wrong. This chapter builds both, turns them into orders, runs the orders through the 25 test weeks and counts
# the money.

# %%
chapter("12 · From a forecast to an order")
ORDER_VALID = F.origins(VALID, TEST - PROTECTION, WEEK)  # the Mondays of the validation weeks: for sizing the safety stock
ORDER_TEST = [
    o for o in F.origins(TEST, END - WEEK, WEEK) if o + PROTECTION <= END
]  # the 25 Mondays of the test weeks whose nine days are fully observed
WEEKS_RUN = len(ORDER_TEST)
models_before = P.fit_products(
    panel, VALID, opened, start=models
)  # the regression as it would have been on the first validation Monday


def nine_days(values: np.ndarray, origin_days: list[int]) -> np.ndarray:
    """Total of the nine days from each origin on: (series, origin)."""
    return np.stack([values[:, o : o + PROTECTION].sum(1) for o in origin_days], axis=1)


def boosted_totals(model, origin_days: list[int]) -> np.ndarray:
    return to_cube(
        predict(model, F.table(panel, demand, origin_days, horizon=PROTECTION)), len(origin_days), PROTECTION
    ).sum(2)


regression_totals = lambda fitted, origin_days: np.stack(
    [fitted.at_origin(panel, o, np.arange(o, o + PROTECTION)).sum(1) for o in origin_days], axis=1
)  # noqa: E731
average_totals = lambda origin_days: np.stack(
    [PROTECTION * demand[:, o - 28 : o].mean(1) for o in origin_days], axis=1
)  # noqa: E731
# for each forecaster: its nine-day totals on the validation Mondays (made without having seen those weeks) and on the test Mondays
totals = {
    RULE: (average_totals(ORDER_VALID), average_totals(ORDER_TEST)),
    B: (regression_totals(models_before, ORDER_VALID), regression_totals(models, ORDER_TEST)),
    A: (boosted_totals(first, ORDER_VALID), boosted_totals(booster, ORDER_TEST)),
}
wanted_valid, wanted_test = nine_days(demand, ORDER_VALID), nine_days(
    truth, ORDER_TEST
)  # validation: the repaired history; test: what customers wanted
nine_day = pd.DataFrame(
    {
        name: {
            "WAPE of one day": league.loc[name, "WAPE, all 500"],
            "WAPE of the nine-day total": fc.wape(wanted_test, test),
            "bias of the nine-day total": fc.bias(wanted_test, test),
        }
        for name, (_, test) in totals.items()
    }
).T
guide(
    nine_day.reset_index(names="forecast").assign(
        **{c: (lambda t, c=c: t[c].map("{:.1%}".format)) for c in nine_day.columns[:2]},
        **{"bias of the nine-day total": lambda t: t["bias of the nine-day total"].map("{:+.1%}".format)},
    )
)
explain(
    "The number an order needs: the total of the next nine days",
    why="an order placed on Monday has to last until the following week's lorry is on the shelf, nine days later. What matters to it is the total wanted over those nine "
    "days, not each day. Errors that cancel out within the nine days do no harm, and errors that all lean the same way add up.",
    good="measuring the forecast at the level at which the decision is taken.",
    bad="choosing a model on its daily error when the decision uses a sum of days: the two can rank models differently.",
    here=f"over nine days the randomness of single days largely cancels: the WAPE of {A} falls from {nine_day.loc[A, 'WAPE of one day']:.1%} per day to {nine_day.loc[A, 'WAPE of the nine-day total']:.1%} for the total. "
    f"The gap between the two finalists does the opposite. Per day it was {100 * (nine_day.loc[B, 'WAPE of one day'] - nine_day.loc[A, 'WAPE of one day']):.1f} points; on the nine-day total it is "
    f"{100 * (nine_day.loc[B, 'WAPE of the nine-day total'] - nine_day.loc[A, 'WAPE of the nine-day total']):.1f} ({nine_day.loc[B, 'WAPE of the nine-day total']:.1%} against {nine_day.loc[A, 'WAPE of the nine-day total']:.1%}). "
    "The regression has no memory: when a store is running above what its coefficients expect, it is wrong in the same direction on all nine days. Boosting sees the last weeks and corrects for it. "
    f"The 28-day average is at {nine_day.loc[RULE, 'WAPE of the nine-day total']:.1%}, and runs {nine_day.loc[RULE, 'bias of the nine-day total']:+.1%} high over these weeks, which go from summer into winter.",
    plain="for an order, being a bit high on Tuesday and a bit low on Wednesday does not matter. Being a bit low every day for nine days does. The model that remembers how the store has been doing lately avoids that.",
)

# %%
BUCKETS = 5


def spread(forecast_valid: np.ndarray, actual_valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How wrong the nine-day totals were on the validation Mondays, by size of the forecast.
    The miss is divided by the square root of the forecast (+1), because larger totals miss by more units. Returns the edges of
    the size buckets and the standardised misses."""
    return np.quantile(forecast_valid, np.linspace(0, 1, BUCKETS + 1)[1:-1]), (actual_valid - forecast_valid) / np.sqrt(
        forecast_valid + 1
    )


def quantile_forecast(name: str, tau: float, on_test: bool = True) -> np.ndarray:
    """The level that the nine-day demand should stay below with probability `tau`: forecast + the tau-quantile of past misses for totals of that size."""
    forecast_valid, forecast_test = totals[name]
    edges, misses = spread(forecast_valid, wanted_valid)
    at = np.array([np.quantile(misses[np.digitize(forecast_valid, edges) == b], tau) for b in range(BUCKETS)])
    forecast = forecast_test if on_test else forecast_valid
    return np.maximum(forecast + at[np.digitize(forecast, edges)] * np.sqrt(forecast + 1), 0.0)


low, high = quantile_forecast(A, 0.10), quantile_forecast(A, 0.90)
inside = fc.coverage(wanted_test, low, high)
poisson_low, poisson_high = st.poisson.ppf(0.10, totals[A][1]), st.poisson.ppf(
    0.90, totals[A][1]
)  # what a textbook Poisson would give
inside_poisson = fc.coverage(wanted_test, poisson_low, poisson_high)
pinball = pd.DataFrame(
    {
        tau: {name: fc.pinball(wanted_test, quantile_forecast(name, tau), tau) for name in totals}
        for tau in (0.5, 0.9, 0.975)
    }
).T
by_bucket = pd.Series(
    {
        b: fc.coverage(
            wanted_test[np.digitize(totals[A][1], spread(*[totals[A][0], wanted_valid])[0]) == b],
            low[np.digitize(totals[A][1], spread(totals[A][0], wanted_valid)[0]) == b],
            high[np.digitize(totals[A][1], spread(totals[A][0], wanted_valid)[0]) == b],
        )
        for b in range(BUCKETS)
    }
)
fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.5), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.25})
ax = axes[0]
weeks_axis = np.arange(1, WEEKS_RUN + 1)
ax.fill_between(
    weeks_axis, low[pick_smooth], high[pick_smooth], color=BLUE, alpha=0.18, lw=0, label="80% prediction interval"
)
ax.plot(weeks_axis, totals[A][1][pick_smooth], color=BLUE, label="forecast of the nine-day total")
ax.plot(weeks_axis, quantile_forecast(A, 0.975)[pick_smooth], color=AMBER, ls="--", lw=1.3, label="97.5% level")
ax.plot(weeks_axis, wanted_test[pick_smooth], color=INK, lw=0, marker="o", ms=4, label="what customers wanted")
ax.set_xlabel("test week (order placed on its Monday)")
ax.set_ylabel("units over nine days")
ax.set_title(
    f"{series.loc[pick_smooth, 'product']}, store {series.loc[pick_smooth, 'store_id']}: forecast, interval and outcome"
)
ax.legend(fontsize=7.5, ncol=2, loc="upper right")
ax = axes[1]
ax.bar(["Poisson\nassumed", "from past\nmisses"], [inside_poisson, inside], color=[GREY, BLUE], width=0.5)
ax.axhline(0.8, color=INK, lw=0.9, ls="--")
ax.text(1.3, 0.82, "promised: 80%", ha="right", fontsize=8)
for x, v in enumerate([inside_poisson, inside]):
    ax.text(x, v - 0.07, f"{v:.0%}", ha="center", fontsize=10, color="white")
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("How often the interval held")
ax.grid(axis="x", visible=False)
plt.show()
guide(pinball.rename_axis("pinball loss at quantile").reset_index().round(3))
explain(
    "Prediction intervals and the pinball loss",
    why="an order needs more than the expected demand: it needs a level that demand will rarely exceed. That is a quantile, and a pair of quantiles is a prediction interval. "
    "Here the quantiles come from the model's own past misses on the validation weeks, grouped by the size of the forecast (large totals miss by more units), which needs "
    "no assumption about the shape of the errors. An interval is judged by counting: an 80% interval should contain the outcome 80% of the time. A single quantile is "
    "judged by the pinball loss, which charges each unit below the outcome at the quantile's rate and each unit above it at the complement: at 97.5%, being short costs 39 times more than being long.",
    good="coverage close to what the interval promises, in every size of series, and the lowest pinball loss at the quantile the decision uses.",
    bad="intervals from a convenient formula that nobody checked. They are usually too narrow, and the safety stock built on them too small.",
    here=f"on the {wanted_test.size:,} nine-day totals of the test weeks the 80% interval of {A} contains the outcome {inside:.0%} of the time, {'a little under' if inside < 0.795 else 'in line with'} the 80% it promises (from {by_bucket.min():.0%} to {by_bucket.max():.0%} across the five size groups). "
    f"An interval that assumed Poisson noise around the same forecast would contain it {inside_poisson:.0%} of the time: the real spread is wider than the textbook's, as the dispersion of chapter 6 said. "
    f"At the 97.5% quantile, the one closest to what the costs call for, the pinball loss is {pinball.loc[0.975, A]:.3f} for {A}, {pinball.loc[0.975, B]:.3f} for {B} and {pinball.loc[0.975, RULE]:.3f} for the 28-day average: "
    "a sharper forecast needs a thinner cushion to reach the same safety.",
    plain="the forecast says 'about 150'. The interval says 'between 120 and 185, four times out of five', and it was checked: it held four times out of five.",
    topics=["prediction intervals", "quantile (pinball) loss"],
)

# %%
unit_cost = series["unit_cost"].to_numpy()
days_run = slice(TEST, TEST + WEEKS_RUN * WEEK)
stock_at_start = hidden["on_hand"][:, TEST - 1]  # every rule starts the test weeks from the shelves as they were


def run(
    levels: np.ndarray, wanted: np.ndarray = hidden["demand"], days: slice = days_run, start: np.ndarray = stock_at_start
) -> dict:
    """Orders up to `levels` every Monday, lorry on Wednesday, sales that find an empty shelf are lost."""
    return inv.run_order_up_to(wanted[:, days], np.maximum(levels, sim.MIN_SHELF), start, sim.LEAD_TIME, sim.REVIEW)


def account(
    result: dict, days: slice = days_run, holding: float = sim.HOLDING_RATE, goodwill: float = sim.GOODWILL
) -> dict:
    return inv.kpis(result, panel.price[:, days], unit_cost, holding, goodwill)


# How much safety? Tried on the validation weeks, where the repaired history stands in for demand
valid_days = slice(VALID, VALID + len(ORDER_VALID) * WEEK)
valid_wanted = np.rint(demand).astype(np.int64)
safety_curve = {}
for tau in (0.80, 0.85, 0.90, 0.925, 0.95, 0.965, 0.975, 0.985, 0.99, 0.995):
    result = run(quantile_forecast(A, tau, on_test=False), valid_wanted, valid_days, hidden["on_hand"][:, VALID - 1])
    safety_curve[tau] = account(result, valid_days)
safety_curve = pd.DataFrame(safety_curve).T
TAU = float(safety_curve["total cost"].idxmin())
critical_ratio = (panel.price[:, :TEST].mean(1) * (1 + sim.GOODWILL) - unit_cost) / (
    panel.price[:, :TEST].mean(1) * (1 + sim.GOODWILL) - unit_cost + unit_cost * sim.HOLDING_RATE * sim.REVIEW
)

today_levels = np.stack(
    [
        np.ceil((PROTECTION + sim.SAFETY_DAYS_TODAY) * hidden["sold"][:, o - sim.WINDOW_TODAY : o].mean(1))
        for o in ORDER_TEST
    ],
    axis=1,
)  # the rule as the chain runs it
POLICIES = {
    "Today's rule: 13 days of the 28-day average": today_levels,
    "28-day average + safety sized from its misses": quantile_forecast(RULE, TAU),
    f"{B} + safety sized from its misses": quantile_forecast(B, TAU),
    f"{A} + 4 days of cover, as today": totals[A][1] * (PROTECTION + sim.SAFETY_DAYS_TODAY) / PROTECTION,
    f"{A} + safety sized from its misses": quantile_forecast(A, TAU),
    "Knowing the next nine days exactly": wanted_test,
}
TODAY, CHOSEN, RIVAL, PERFECT = list(POLICIES)[0], list(POLICIES)[4], list(POLICIES)[2], list(POLICIES)[5]
runs = {name: run(levels) for name, levels in POLICIES.items()}
outcome = pd.DataFrame({name: account(result) for name, result in runs.items()}).T
outcome["cost per week"] = outcome["total cost"] / WEEKS_RUN
per_series = {
    name: inv.cost_per_series(result, panel.price[:, days_run], unit_cost, sim.HOLDING_RATE, sim.GOODWILL) / WEEKS_RUN
    for name, result in runs.items()
}  # $ per week, per store-product
total = lambda *arrays: float(np.sum(arrays[0] - arrays[1]))  # noqa: E731
saving = total(per_series[TODAY], per_series[CHOSEN])
saving_lo, saving_hi, _ = stats.bootstrap_ci(total, per_series[TODAY], per_series[CHOSEN], n_boot=2_000, seed=SEED)
edge = total(per_series[RIVAL], per_series[CHOSEN])
edge_lo, edge_hi, _ = stats.bootstrap_ci(total, per_series[RIVAL], per_series[CHOSEN], n_boot=2_000, seed=SEED)
assert np.array_equal(
    runs[TODAY]["sold"], hidden["sold"][:, days_run]
)  # running today's rule here reproduces what the till recorded

fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.7), gridspec_kw={"width_ratios": [1, 1.2], "wspace": 0.62})
ax = axes[0]
ax.plot(
    safety_curve.index,
    safety_curve["cost of stock-outs"] / len(ORDER_VALID),
    color=AMBER,
    marker="o",
    ms=3,
    label="empty shelves",
)
ax.plot(
    safety_curve.index,
    safety_curve["cost of holding stock"] / len(ORDER_VALID),
    color=GREY,
    marker="o",
    ms=3,
    label="stock kept",
)
ax.plot(
    safety_curve.index, safety_curve["total cost"] / len(ORDER_VALID), color=BLUE, marker="o", ms=3, lw=2.2, label="total"
)
ax.axvline(TAU, color=INK, lw=0.8, ls=":")
ax.set_xlabel("safety level: share of nine-day periods the stock should cover")
ax.set_ylabel("$ per week, validation weeks")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title(f"How much safety: cheapest at {TAU:.1%}")
ax.legend(fontsize=8)
ax = axes[1]
short = [
    "today's rule",
    "28-day average + sized safety",
    "regression + sized safety",
    "LightGBM + 4 days of cover",
    "LightGBM + sized safety",
    "next nine days known exactly",
][::-1]
ax.barh(short, outcome["cost of holding stock"][::-1] / WEEKS_RUN, color=GREY, height=0.62, label="stock kept")
ax.barh(
    short,
    outcome["cost of stock-outs"][::-1] / WEEKS_RUN,
    left=outcome["cost of holding stock"][::-1] / WEEKS_RUN,
    color=AMBER,
    height=0.62,
    label="empty shelves",
)
for y, v in enumerate(outcome["cost per week"][::-1]):
    ax.text(v + 40, y, usd(v), va="center", fontsize=8.5)
ax.set_xlim(0, outcome["cost per week"].max() * 1.15)
ax.set_xlabel("$ per week, 500 store-products, test weeks")
ax.set_title("What each way of ordering costs")
ax.tick_params(axis="y", labelsize=8)
ax.legend(fontsize=8, loc="lower right")
ax.grid(axis="y", visible=False)
plt.show()
kpi_table = outcome[
    [
        "fill rate",
        "OTIF",
        "inventory turnover",
        "days of inventory",
        "cost of stock-outs",
        "cost of holding stock",
        "cost per week",
    ]
].copy()
guide(
    kpi_table.reset_index(names="how the order is decided").assign(
        **{
            "fill rate": lambda t: t["fill rate"].map("{:.1%}".format),
            "OTIF": lambda t: t["OTIF"].map("{:.1%}".format),
            "inventory turnover": lambda t: t["inventory turnover"].map("{:.0f} a year".format),
        },
        **{"days of inventory": lambda t: t["days of inventory"].map("{:.1f}".format)},
        **{c: (lambda t, c=c: t[c].map(usd)) for c in ("cost of stock-outs", "cost of holding stock", "cost per week")},
    )
)
guide(
    pd.DataFrame(
        {
            "KPI": [
                "fill rate",
                "OTIF (on time, in full)",
                "inventory turnover",
                "days of inventory",
                "cost of stock-outs",
            ],
            "what it measures": [
                "units sold over units customers wanted",
                "share of demand lines (a product, a store, a day with at least one customer) served completely that day",
                "how many times a year the stock is sold: yearly cost of goods sold over the average value of the stock",
                "how many days of sales the average stock covers: 365 over the turnover",
                "margin of the lost sales plus the goodwill lost with the customer",
            ],
            "good": [
                "close to 100%",
                "close to 100%; always at or below the fill rate of a busy product",
                "high: money is not sitting on shelves",
                "low, as long as the fill rate holds",
                "low",
            ],
            "bad": [
                "a high average that hides promotion weeks at 85%",
                "one missing unit fails the whole line",
                "high because the shelves are empty",
                "low because the shelves are empty",
                "invisible in the accounts: nobody invoices a sale that did not happen",
            ],
        }
    )
)
explain(
    "The orders, run through 25 weeks: fill rate, OTIF, turnover, days of inventory and the cost of stock-outs",
    why="this is where the forecast is turned into the KPI of chapter 2. Each way of deciding the order is run through the same 25 test weeks, from the same shelves, "
    "against what customers wanted, with the same lorry on Wednesday. The safety level was chosen on the validation weeks by trying ten of them and keeping the cheapest; "
    "the theory of the newsvendor says where it should land: at the share of the cost of running out in the cost of both mistakes.",
    good="a lower total cost with a fill rate that does not fall: fewer empty shelves and less stock at the same time, which only a better forecast can give.",
    bad="a saving obtained by trading one KPI for the other: less stock and more empty shelves, or full shelves and a back room that overflows.",
    here=f"today's rule costs {usd(outcome.loc[TODAY, 'cost per week'])} a week: a fill rate of {outcome.loc[TODAY, 'fill rate']:.1%}, {outcome.loc[TODAY, 'days of inventory']:.1f} days of inventory, and almost as much lost on empty shelves "
    f"({usd(outcome.loc[TODAY, 'cost of stock-outs'] / WEEKS_RUN)}) as spent on stock ({usd(outcome.loc[TODAY, 'cost of holding stock'] / WEEKS_RUN)}). Ordering from {A} with safety sized from its own misses costs "
    f"{usd(outcome.loc[CHOSEN, 'cost per week'])}: {usd(saving)} a week less (95% interval {usd(saving_lo)} to {usd(saving_hi)}), {saving / outcome.loc[TODAY, 'cost per week']:.0%} of today's cost, with a fill rate of "
    f"{outcome.loc[CHOSEN, 'fill rate']:.1%}, an OTIF of {outcome.loc[CHOSEN, 'OTIF']:.1%} against {outcome.loc[TODAY, 'OTIF']:.1%}, and {outcome.loc[CHOSEN, 'days of inventory']:.1f} days of inventory "
    f"(the stock turns {outcome.loc[CHOSEN, 'inventory turnover']:.0f} times a year instead of {outcome.loc[TODAY, 'inventory turnover']:.0f}). Both mistakes shrink at once. The steps in between say where the saving comes from. "
    f"Keeping the 28-day average and only sizing its safety properly saves {usd(outcome.loc[TODAY, 'cost per week'] - outcome.loc[list(POLICIES)[1], 'cost per week'])} a week: little, because a cushion cannot make up for "
    f"a forecast that does not see promotions. The forecast alone, with today's four days of cover, saves {usd(outcome.loc[TODAY, 'cost per week'] - outcome.loc[list(POLICIES)[3], 'cost per week'])}; sizing the safety adds the rest. "
    f"The safety level that was cheapest on the validation weeks is {TAU:.1%}; the newsvendor ratio for the typical product is {np.median(critical_ratio):.1%}. "
    f"And the open question of chapter 11: orders from {B} cost {usd(outcome.loc[RIVAL, 'cost per week'])} a week, {usd(edge)} more than those from {A} (95% interval {usd(edge_lo)} to {usd(edge_hi)}). "
    f"{'The interval excludes zero, so by the rule stated there the more complex model has earned its place.' if edge_lo > 0 else 'The interval includes zero, so by the rule stated there the simpler model is kept.'} "
    f"Knowing the next nine days exactly would cost {usd(outcome.loc[PERFECT, 'cost per week'])}: of the distance between today's rule and that, the chosen orders cover {saving / (outcome.loc[TODAY, 'cost per week'] - outcome.loc[PERFECT, 'cost per week']):.0%}.",
    plain="the new orders put less stock in the back room and leave fewer shelves empty, both at once. On 20 stores that is about half of what bad orders cost today.",
    topics=["OTIF", "fill rate", "inventory turnover", "days of inventory", "cost of stock-outs"],
)

# %%
FINAL = A if edge_lo > 0 else B  # Occam's razor, as stated in chapter 11
FINAL_POLICY = CHOSEN if FINAL == A else RIVAL
promo_weeks = panel.promo[:, days_run] == 1
lost_today, lost_new = runs[TODAY]["lost"], runs[FINAL_POLICY]["lost"]
wanted_run = hidden["demand"][:, days_run]
fill = lambda lost, mask: float(1 - lost[mask].sum() / wanted_run[mask].sum())  # noqa: E731
where_saved = pd.DataFrame(
    {
        "share of the units wanted": [
            promo_weeks.mean() * 0 + wanted_run[promo_weeks].sum() / wanted_run.sum(),
            wanted_run[~promo_weeks].sum() / wanted_run.sum(),
        ],
        "fill rate, today's rule": [fill(lost_today, promo_weeks), fill(lost_today, ~promo_weeks)],
        "fill rate, new orders": [fill(lost_new, promo_weeks), fill(lost_new, ~promo_weeks)],
    },
    index=["promotion days", "all other days"],
)
by_family = pd.DataFrame(
    {
        "today's rule": pd.Series(per_series[TODAY]).groupby(family_of).sum(),
        "new orders": pd.Series(per_series[FINAL_POLICY]).groupby(family_of).sum(),
    }
).loc[FAMILIES]
by_family["saved"] = 1 - by_family["new orders"] / by_family["today's rule"]


def scenario(holding: float, goodwill: float) -> dict:
    """Cost per week of today's rule and of the new orders if a day of storage or an empty shelf cost something else.
    The safety level is chosen again on the validation weeks for those costs."""
    best_tau = min(
        safety_curve.index,
        key=lambda tau: account(
            run(quantile_forecast(FINAL, tau, on_test=False), valid_wanted, valid_days, hidden["on_hand"][:, VALID - 1]),
            valid_days,
            holding,
            goodwill,
        )["total cost"],
    )
    new = account(run(quantile_forecast(FINAL, best_tau)), holding=holding, goodwill=goodwill)["total cost"] / WEEKS_RUN
    old = account(runs[TODAY], holding=holding, goodwill=goodwill)["total cost"] / WEEKS_RUN
    return {
        "safety level": f"{best_tau:.1%}",
        "today's rule, $ a week": usd(old),
        "new orders, $ a week": usd(new),
        "saved": f"{1 - new / old:.0%}",
        "saving": old - new,
    }


sensitivity = pd.DataFrame(
    {
        "as assumed": scenario(sim.HOLDING_RATE, sim.GOODWILL),
        "keeping stock costs half": scenario(sim.HOLDING_RATE / 2, sim.GOODWILL),
        "keeping stock costs double": scenario(sim.HOLDING_RATE * 2, sim.GOODWILL),
        "an empty shelf loses only the margin (no goodwill)": scenario(sim.HOLDING_RATE, 0.0),
        "an empty shelf loses twice the goodwill": scenario(sim.HOLDING_RATE, sim.GOODWILL * 2),
    }
).T
SAVING_YEAR = (
    saving * 52 if FINAL == A else (outcome.loc[TODAY, "cost per week"] - outcome.loc[RIVAL, "cost per week"]) * 52
)
guide(
    where_saved.reset_index(names="").assign(**{c: (lambda t, c=c: t[c].map("{:.1%}".format)) for c in where_saved.columns})
)
guide(
    by_family.reset_index(names="family").assign(
        **{
            "today's rule": lambda t: t["today's rule"].map(usd),
            "new orders": lambda t: t["new orders"].map(usd),
            "saved": lambda t: t["saved"].map("{:.0%}".format),
        }
    )
)
guide(sensitivity.drop(columns="saving").reset_index(names="if..."))
explain(
    "Where the saving comes from, and what it depends on",
    why="a single total hides who gains. Splitting it by promotion and by family shows whether the model fixes the problem identified at the start, and re-running "
    "the count under other cost assumptions shows whether the conclusion depends on two numbers the finance team would have to supply.",
    good="a saving concentrated where today's rule was known to fail, and that keeps its sign and most of its size when the costs are doubled or halved.",
    bad="a saving that exists only for one particular price of storage or of an empty shelf.",
    here=f"promotion days are {where_saved.loc['promotion days', 'share of the units wanted']:.0%} of the units wanted. On those days today's rule serves {where_saved.loc['promotion days', 'fill rate, today' + chr(39) + 's rule']:.1%} of them and the new orders "
    f"{where_saved.loc['promotion days', 'fill rate, new orders']:.1%}; on the other days, {where_saved.loc['all other days', 'fill rate, today' + chr(39) + 's rule']:.1%} and {where_saved.loc['all other days', 'fill rate, new orders']:.1%}. "
    f"The empty shelves of chapter 4 were promotion shelves, and they are mostly gone. Every family costs less, from {by_family['saved'].min():.0%} ({by_family['saved'].idxmin()}) to {by_family['saved'].max():.0%} ({by_family['saved'].idxmax()}). "
    f"Under the five cost scenarios the saving goes from {usd(sensitivity['saving'].min())} to {usd(sensitivity['saving'].max())} a week and never changes sign; what changes is the safety level worth carrying. "
    f"At the costs assumed, {usd(saving if FINAL == A else outcome.loc[TODAY, 'cost per week'] - outcome.loc[RIVAL, 'cost per week'])} a week is {usd(SAVING_YEAR)} a year for the 20 stores. "
    "One thing this count leaves out: the forecasts of the test weeks were made from the till as it recorded sales under today's rule. Once the new orders run, the till will see fewer sold-out days, "
    "and the history the model learns from will be a little cleaner than the one it was tested on.",
    plain="most of the money comes from promotion weeks, where today the shelves run dry. And the conclusion does not hinge on the exact price put on an empty shelf.",
)

# %%
chain_day = lambda values: values.sum(0).ravel()  # noqa: E731
levels_of_detail = {
    "one product, one store, one day": (actual, forecasts[FINAL]),
    "one product, one store, a week": (
        actual.reshape(N, len(TEST_ORIGINS), 2, WEEK).sum(3),
        forecasts[FINAL].reshape(N, len(TEST_ORIGINS), 2, WEEK).sum(3),
    ),
    "one product, the whole chain, a week": tuple(
        pd.DataFrame(v.reshape(N, len(TEST_ORIGINS), 2, WEEK).sum(3).reshape(N, -1))
        .groupby(series["product_id"].to_numpy())
        .sum()
        .to_numpy()
        for v in (actual, forecasts[FINAL])
    ),
    "the whole chain, two weeks": (actual.sum((0, 2)), forecasts[FINAL].sum((0, 2))),
}
accuracy = pd.Series({name: 1 - fc.wape(y, f) for name, (y, f) in levels_of_detail.items()})
accuracy_rule = pd.Series(
    {
        name: 1 - fc.wape(y, f)
        for name, (y, f) in {
            k: (v[0], forecasts[RULE] if i == 0 else None) for i, (k, v) in enumerate(levels_of_detail.items())
        }.items()
        if f is not None
    }
)
fig, ax = plt.subplots(figsize=(8.4, 2.9))
ax.barh(accuracy.index[::-1], accuracy[::-1], color=BLUE)
for y, v in enumerate(accuracy[::-1]):
    ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=9)
ax.set_xlim(0, 1.1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("forecast accuracy (1 - WAPE), the same forecasts added up")
ax.set_title("The accuracy of a forecast depends on what is being forecast")
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "Sales forecast accuracy, the KPI, and why one figure is not enough",
    why="commercial teams report forecast accuracy as one minus the WAPE. The figure is only meaningful together with the level at which it is measured: the same "
    "forecasts, added up over stores or over days, become more accurate, because individual errors cancel.",
    good="accuracy reported at the level of the decision it serves: store, product and nine days for an order; chain and month for a budget.",
    bad="quoting the chain-level figure to the people who restock one shelf, or judging a store-level forecast by a budget-level standard.",
    here=f"the same forecasts of {FINAL} are {accuracy['one product, one store, one day']:.0%} accurate for one product in one store on one day, {accuracy['one product, one store, a week']:.0%} for a week of that product in that store, "
    f"{accuracy['one product, the whole chain, a week']:.0%} for a week of a product over the whole chain, and {accuracy['the whole chain, two weeks']:.0%} for the chain's total over two weeks. "
    f"A headline of '{accuracy['the whole chain, two weeks']:.0%} accurate' and a store manager's experience of a forecast that is off by a third every day describe the same model. "
    f"For reference, the 28-day average is {accuracy_rule.iloc[0]:.0%} accurate at the finest level.",
    plain="a forecast of the whole company's month can be nearly perfect while the forecast of one shelf tomorrow is off by a third. Always ask: accuracy of what?",
    topics=["sales forecast accuracy"],
)
# %% [markdown]
# ## 13 · Can an agent learn to order? Reinforcement learning against the (s, S) rule
#
# So far the order followed a fixed recipe: forecast, add safety, order up to that level. Reinforcement learning
# removes the recipe. An agent is put in front of a shop, tries orders, is told what each day cost, and has to work out
# a rule by itself. It needs millions of days of experience, so it is trained in a small simulated shop: one product,
# an order every evening in whole cases, a delivery charge whatever the size of the order. That shop is small enough
# to be solved exactly, which gives something no real application has: the true best policy to measure the agents against.

# %%
chapter("13 · Can an agent learn to order? Reinforcement learning against the (s, S) rule")
shop = inv.Shop()
cost_of, move_to = (
    shop.tables()
)  # expected cost and where the stock goes next, for every stock level, weekday and order: the whole world of the agent
best_policy = inv.optimal_policy(
    cost_of, move_to
)  # by value iteration; possible only because this world is small and fully known
OPTIMUM = inv.average_cost(best_policy, cost_of, move_to)
s_level, S_level, s_S_cost, s_S_grid = inv.tune_s_S(shop, cost_of, move_to)
every_evening = inv.average_cost(
    np.ones((shop.max_stock + 1, WEEK), dtype=int), cost_of, move_to
)  # the habit of ordering one case a day whatever the stock
guide(
    pd.DataFrame(
        {
            "term": ["environment", "state", "action", "reward", "policy", "agent"],
            "in general": [
                "the world the agent acts in, which answers each action with a new situation and a reward",
                "what the agent can observe before acting",
                "what the agent can do",
                "the number the agent is told after each action; all it ever learns from",
                "the agent's rule: which action in which state",
                "the program that follows a policy and improves it from the rewards",
            ],
            "in this shop": [
                f"one product; customers arrive at random, {shop.mean:.0f} a day on average, more on Friday and Saturday; unsold stock stays",
                f"units on the shelf at closing time (0 to {shop.max_stock}) and the day of the week: {(shop.max_stock + 1) * WEEK} situations",
                f"how many cases of {shop.pack} to order tonight for tomorrow morning: 0 to {shop.max_packs}",
                f"a cost to keep low: ${shop.order_cost:.0f} per delivery, {100 * shop.holding:.0f} cents per unit left overnight, ${shop.penalty:.2f} per customer who finds no stock",
                f"a table of {(shop.max_stock + 1) * WEEK} orders, one per situation",
                "Q-learning and a policy-gradient learner, below",
            ],
        }
    )
)
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.5), gridspec_kw={"wspace": 0.3})
ax = axes[0]
image = ax.imshow(
    np.where(np.isnan(s_S_grid), np.nan, np.minimum(s_S_grid, 4.0))[:31, :], origin="lower", aspect="auto", cmap="Blues_r"
)
ax.scatter([S_level], [s_level], color=AMBER, s=40, zorder=3)
ax.annotate(
    f"s = {s_level}, S = {S_level}\n${s_S_cost:.2f} a day",
    (S_level, s_level),
    xytext=(-95, 12),
    textcoords="offset points",
    fontsize=8.5,
)
ax.set_xlabel("S: order up to")
ax.set_ylabel("s: reorder when stock is at or below")
ax.set_title("Every (s, S) rule and what it costs")
ax.grid(False)
fig.colorbar(image, ax=ax, label="$ per day (capped at 4)")
ax = axes[1]
shown_stock = np.arange(0, 41)
ax.step(
    shown_stock,
    inv.s_S_policy(s_level, S_level, shop)[:41, 0] * shop.pack,
    where="mid",
    color=GREY,
    lw=2,
    label=f"(s, S) = ({s_level}, {S_level}), every day",
)
ax.step(
    shown_stock, best_policy[:41, 0] * shop.pack, where="mid", color=BLUE, lw=1.6, label="exact optimum, Monday evening"
)
ax.step(
    shown_stock, best_policy[:41, 4] * shop.pack, where="mid", color=AMBER, lw=1.6, label="exact optimum, Friday evening"
)
ax.set_xlabel("units on the shelf at closing time")
ax.set_ylabel("units ordered for the next morning")
ax.set_title("The classic rule and the exact optimum")
ax.legend(fontsize=8)
plt.show()
explain(
    "The (s, S) rule: the classic answer, and the exact optimum to measure everything against",
    why="when every delivery has a fixed charge, ordering a little every day is wasteful, and the classic answer has two numbers: when the stock falls to s or below, "
    "order up to S; otherwise order nothing. The theory of inventory proves that a rule of this shape is optimal when demand is the same every day. The rule of chapter 12 "
    "is its simpler cousin, for a lorry that comes every week whatever happens. The exact optimum is computed here by working backwards through every situation "
    "(value iteration), which only a toy world allows; in a real shop nobody knows it.",
    good="a rule with few numbers, each of which a store manager can understand, that costs close to the optimum.",
    bad="a habit (the same order every evening) that ignores the stock.",
    here=f"ordering one case every evening costs ${every_evening:.2f} a day. The best (s, S) rule, found by trying every pair, is s = {s_level} and S = {S_level}: when {s_level} units or fewer are left, order up to {S_level}. It costs "
    f"${s_S_cost:.3f} a day. The exact optimum costs ${OPTIMUM:.3f}: the two-number rule is {s_S_cost / OPTIMUM - 1:.1%} above the best that any policy could do. The small gap comes from the week: "
    "demand is higher on Friday and Saturday, and the optimum orders a little earlier before a busy day (right-hand chart), which a rule with the same two numbers every day cannot do.",
    plain="the textbook rule, 'when you are down to ten, top up to forty-seven', is within one percent of perfection here. That is the bar the learning agents have to clear.",
    topics=["(s, S) inventory policy", "agent (RL)", "reward (RL)", "policy (RL)"],
)

# %%
Q_STEPS, PG_EPISODES, EPISODE_DAYS, SNAPSHOTS = 2_000_000, 100_000, 28, 40
started = time.time()
q_table, q_policies, q_visits = inv.q_learning(
    shop, steps=Q_STEPS, snapshots=SNAPSHOTS, seed=SEED
)  # starts from a rough guess of the cost to come
q_cold = inv.q_learning(shop, steps=Q_STEPS, gamma=0.98, start_value=0.0, snapshots=SNAPSHOTS, seed=SEED)[
    1
]  # starts from zero and looks further ahead
gradient_runs = {
    rate: inv.policy_gradient(shop, episodes=PG_EPISODES, length=EPISODE_DAYS, rate=rate, snapshots=SNAPSHOTS, seed=SEED)
    for rate in (0.005, 0.02, 0.1)
}
critic_run = inv.policy_gradient(
    shop, episodes=PG_EPISODES, length=EPISODE_DAYS, rate=0.02, critic=True, snapshots=SNAPSHOTS, seed=SEED
)
learning_seconds = time.time() - started
# the classic rule, given what the agent found out for itself: a second pair of numbers for the evenings before the two busiest days
busy_eves = [int(d) for d in np.argsort(shop.week)[-2:]]
two_pair_cost, two_pair = s_S_cost, (s_level, S_level)
for s_busy in range(0, shop.max_stock // 2 + 1):
    for S_busy in range(s_busy + 1, shop.max_stock + 1):
        candidate = inv.s_S_policy(s_level, S_level, shop)
        candidate[:, busy_eves] = inv.s_S_policy(s_busy, S_busy, shop)[:, busy_eves]
        cost = inv.average_cost(candidate, cost_of, move_to)
        if cost < two_pair_cost:
            two_pair_cost, two_pair = cost, (s_busy, S_busy)
cost_curve = lambda policies: np.array(
    [inv.average_cost(p, cost_of, move_to) for p in policies]
)  # the long-run cost of the policy at each moment of the training, computed exactly  # noqa: E731
curves = {
    "Q-learning": cost_curve(q_policies),
    "Q-learning, started from zero": cost_curve(q_cold),
    "Policy gradient (REINFORCE)": cost_curve(gradient_runs[0.005][1]),
    "Policy gradient with a critic": cost_curve(critic_run[1]),
}
experience = {
    "Q-learning": Q_STEPS,
    "Q-learning, started from zero": Q_STEPS,
    "Policy gradient (REINFORCE)": PG_EPISODES * EPISODE_DAYS,
    "Policy gradient with a critic": PG_EPISODES * EPISODE_DAYS,
}
by_rate = {rate: float(cost_curve(trial[1][-1:])[0]) for rate, trial in gradient_runs.items()}
verdict = pd.DataFrame(
    [
        ("One case every evening (a habit)", every_evening, "nothing", "-"),
        (f"(s, S) rule, s = {s_level}, S = {S_level}", s_S_cost, "2 numbers, found by trying every pair", "-"),
        (
            f"(s, S) rule with a second pair, s = {two_pair[0]}, S = {two_pair[1]}, before the two busiest days",
            two_pair_cost,
            "4 numbers",
            "-",
        ),
        ("Q-learning", curves["Q-learning"][-1], f"a table of {q_table.size:,} numbers", f"{Q_STEPS:,}"),
        (
            "Policy gradient (REINFORCE)",
            curves["Policy gradient (REINFORCE)"][-1],
            f"a table of {q_table.size:,} preferences",
            f"{PG_EPISODES * EPISODE_DAYS:,}",
        ),
        (
            "Policy gradient with a critic",
            curves["Policy gradient with a critic"][-1],
            f"{q_table.size:,} preferences and {q_table.shape[0] * WEEK} values",
            f"{PG_EPISODES * EPISODE_DAYS:,}",
        ),
        ("Exact optimum (needs the full model of the shop)", OPTIMUM, "value iteration", "-"),
    ],
    columns=["policy", "cost per day", "what it consists of", "simulated days of experience"],
).set_index("policy")
verdict["above the optimum"] = verdict["cost per day"] / OPTIMUM - 1

fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.7), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.25})
ax = axes[0]
for (name, curve), colour, style in zip(curves.items(), (BLUE, BLUE, GREEN, ORANGE), ("-", ":", "-", "-")):
    ax.plot(
        np.arange(1, SNAPSHOTS + 1) / SNAPSHOTS * experience[name] / 365_000,
        np.minimum(curve, 3.6),
        color=colour,
        ls=style,
        lw=1.8,
        label=name,
    )
ax.axhline(OPTIMUM, color=INK, lw=0.9, ls="--")
ax.axhline(s_S_cost, color=GREY, lw=0.9, ls="--")
ax.text(5.45, OPTIMUM - 0.09, "exact optimum", ha="right", fontsize=8)
ax.text(5.45, s_S_cost + 0.04, "(s, S) rule", ha="right", fontsize=8, color=INK)
ax.set_ylim(1.9, 3.65)
ax.set_xlabel("experience, in thousands of simulated years")
ax.set_ylabel("long-run cost of the current policy, $ per day")
ax.set_title("Learning to order by trial and error")
ax.legend(fontsize=8, loc="upper right")
ax = axes[1]
shown = {
    "exact optimum": best_policy,
    "Q-learning": q_policies[-1],
    "policy gradient": gradient_runs[0.005][0].argmax(2),
    "(s, S) rule": inv.s_S_policy(s_level, S_level, shop),
}
strip = np.concatenate([np.vstack([p[:31].T, np.full((1, 31), np.nan)]) for p in shown.values()])[:-1]
image = ax.imshow(strip, aspect="auto", cmap="Blues", vmin=0, vmax=shop.max_packs)
ax.set_yticks([3 + 8 * i for i in range(len(shown))], list(shown), fontsize=8)
ax.set_xlabel("units on the shelf at closing time")
ax.set_title("Cases ordered, by stock (across) and weekday (down)")
ax.grid(False)
fig.colorbar(image, ax=ax, label="cases ordered", ticks=range(shop.max_packs + 1))
plt.show()
guide(
    verdict.reset_index().assign(
        **{
            "cost per day": lambda t: t["cost per day"].map("${:.3f}".format),
            "above the optimum": lambda t: t["above the optimum"].map("{:+.1%}".format),
        }
    )
)
agreement = float((q_policies[-1][:31] == best_policy[:31]).mean())
explain(
    "Q-learning: learning the value of every order in every situation",
    why="Q-learning keeps a table with one number per situation and order: its estimate of the cost from here on if that order is placed now and the best orders after. "
    "The agent knows nothing about customers. Each evening it places an order (mostly the one its table thinks best, sometimes a random one, to explore), sees what the next day cost, "
    "and moves one number of the table a little towards 'the cost just paid plus the best number of the situation it landed in'. Repeated millions of times, the table converges, "
    "and the policy is to pick the cheapest order of each row.",
    good="a learning curve that comes down to the optimum and stays there, and a policy that agrees with the exact one where it matters.",
    bad="a curve that is still moving when the budget ends, or a result that depends on how the table was initialised.",
    here=f"after {Q_STEPS:,} simulated days ({Q_STEPS / 365:,.0f} years) Q-learning costs ${curves['Q-learning'][-1]:.3f} a day, {curves['Q-learning'][-1] / OPTIMUM - 1:.2%} above the exact optimum and below the (s, S) rule "
    f"(${s_S_cost:.3f}): it discovered by itself that the day of the week matters. Its orders agree with the optimal ones in {agreement:.0%} of the situations with up to 30 units in stock, and the rest are situations "
    f"it hardly ever meets. Two choices made that possible. Its table started from a rough guess of the cost to come and it looked about 20 days ahead (a discount of 0.95). Started from zero and made to look 50 days ahead, "
    f"the same algorithm with the same experience ends at ${curves['Q-learning, started from zero'][-1]:.2f} (dotted line): every order it has not tried looks free, so it keeps being drawn to them. "
    "The convergence that the theory promises is a statement about unlimited experience.",
    plain="the agent keeps a notebook: 'with 12 left on a Friday, ordering 3 cases ended up costing about this much'. After five thousand years of evenings its notebook is as good as the mathematician's answer.",
    topics=["Q-learning"],
)

# %%
fig, ax = plt.subplots(figsize=(8.4, 3.2))
for (rate, trial), colour in zip(gradient_runs.items(), (GREEN, AMBER, PINK)):
    ax.plot(
        np.arange(1, SNAPSHOTS + 1) / SNAPSHOTS * PG_EPISODES / 1_000,
        np.minimum(cost_curve(trial[1]), 6.5),
        color=colour,
        label=f"REINFORCE, learning rate {rate:g}",
    )
ax.plot(
    np.arange(1, SNAPSHOTS + 1) / SNAPSHOTS * PG_EPISODES / 1_000,
    curves["Policy gradient with a critic"],
    color=ORANGE,
    ls="--",
    label="with a critic, learning rate 0.02",
)
ax.axhline(OPTIMUM, color=INK, lw=0.9, ls="--")
ax.set_xlabel("episodes of 28 days, in thousands")
ax.set_ylabel("long-run cost, $ per day")
ax.set_title("Policy gradient: the learning rate decides where it ends")
ax.legend(fontsize=8)
plt.show()
explain(
    "Policy gradients: adjusting the policy directly",
    why="a policy-gradient agent keeps no table of costs. It keeps a preference for each order in each situation, turns the preferences into probabilities, and draws its "
    "orders from them. After each four-week episode it looks back: orders that were followed by a lower cost than usual from that situation become more likely, the others less. "
    "'Than usual' is the baseline, a running average that removes most of the luck. The version with a critic judges each order by the next day's cost plus a learned estimate of "
    "what follows, which is less noisy than waiting for the end of the episode.",
    good="a curve that comes down steadily. Policy gradients shine when the choice is continuous (how many units, any number) or the situation too rich for a table.",
    bad="preferences that harden too early: once one order has almost all the probability, the others are no longer tried and the agent cannot learn that they were better.",
    here=f"with {PG_EPISODES * EPISODE_DAYS:,} days of experience, more than Q-learning had, the plain version ends at ${by_rate[0.005]:.2f} a day with a learning rate of 0.005, ${by_rate[0.02]:.2f} with 0.02 and ${by_rate[0.1]:.2f} with 0.1: "
    f"the larger the step, the sooner it locks itself into a mediocre habit, the same lesson as the learning rate of the LSTM in chapter 10. Its best run is {by_rate[0.005] / OPTIMUM - 1:.1%} above the optimum, and the version "
    f"with a critic {curves['Policy gradient with a critic'][-1] / OPTIMUM - 1:.1%}. Both are behind Q-learning and behind the two-number rule. "
    "In a world this small, where every situation can be listed, learning the value of each order is simply the more efficient use of experience.",
    plain="this agent does not keep accounts; it just leans towards whatever seemed to work. It gets there more slowly, and if it leans too hard too early it settles for second best.",
    topics=["policy gradients"],
)
explain(
    "The verdict on reinforcement learning for this problem",
    why="the question was whether an agent that learns from experience would order better than the rule from the textbook.",
    good="a learned policy that beats the classic rule by enough to justify training and maintaining it.",
    bad="adopting the learned policy because it is the more modern answer.",
    here=f"Q-learning beats the (s, S) rule by {s_S_cost / curves['Q-learning'][-1] - 1:.1%}, about {100 * (s_S_cost - curves['Q-learning'][-1]):.1f} cents a day for this product, and needed {Q_STEPS / 365:,.0f} simulated years, "
    f"a table of {q_table.size:,} numbers and a simulator of the shop to do it. Its advantage is that it noticed the week. Part of that can be handed to the classic rule: with a second pair of numbers "
    f"for the evenings before the two busiest days (s = {two_pair[0]}, S = {two_pair[1]}) it costs ${two_pair_cost:.3f}, which closes {(s_S_cost - two_pair_cost) / (s_S_cost - curves['Q-learning'][-1]):.0%} of the gap to the agent "
    f"(${curves['Q-learning'][-1]:.3f}). The policy-gradient agents did not reach the classic rule at all. For the chain's 500 products the fixed recipe of chapter 12 stays. Reinforcement learning would earn a second look "
    "where the recipe runs out of answers: orders that share one lorry, products that spoil, prices set together with orders. That is a different project.",
    plain="the learning agent matched the mathematician and beat the textbook by less than one percent, after five thousand years of practice. For restocking cola, the textbook will do.",
)
# %% [markdown]
# ## 14 · Glossary: every term, as it was used here
#
# Each term below was applied in this notebook. The last column says where.

# %%
chapter("14 · Glossary: every term, as it was used here")
cover("applied glossary")
seen_topics = covered()
glossary = pd.DataFrame(
    [
        {
            "term": en,
            "what it meant in this project": MEANING[en],
            "chapter": seen_topics.get(en, "NOT COVERED").split(" · ")[0],
        }
        for _, en, _ in TOPICS
    ]
)
guide(glossary.sort_values("term", key=lambda s: s.str.lower()))
not_covered = [en for _, en, _ in TOPICS if en not in seen_topics]
print(f"{len(TOPICS)} terms, {len(TOPICS) - len(not_covered)} demonstrated in this notebook")

# %% [markdown]
# ## 15 · Decision and insights: what to do on Monday

# %%
chapter("15 · Decision and insights: what to do on Monday")
ls_fill = AT_LEAST
told_range = (told["MASE, panel"].min(), told["MASE, panel"].max())
not_told_range = (not_told["MASE, panel"].min(), not_told["MASE, panel"].max())
decisions = [
    f"**Order from the forecast of {FINAL}, with safety sized from its own misses.** Over the 25 test weeks the 500 store-products cost {usd(outcome.loc[CHOSEN, 'cost per week'])} a week in empty shelves and stock, against "
    f"{usd(outcome.loc[TODAY, 'cost per week'])} with today's rule: {usd(saving)} less (95% interval {usd(saving_lo)} to {usd(saving_hi)}), about {usd(SAVING_YEAR)} a year. The fill rate goes from "
    f"{outcome.loc[TODAY, 'fill rate']:.1%} to {outcome.loc[CHOSEN, 'fill rate']:.1%} with {outcome.loc[CHOSEN, 'days of inventory']:.1f} days of inventory instead of {outcome.loc[TODAY, 'days of inventory']:.1f}.",
    f"**Give the model the promotion plan before anything else.** The seven models that are told about promotions score a MASE of {told_range[0]:.2f} to {told_range[1]:.2f}; the nine that are not, {not_told_range[0]:.2f} to {not_told_range[1]:.2f}, "
    f"whatever their sophistication. On promotion days today's rule serves {where_saved.loc['promotion days', 'fill rate, today' + chr(39) + 's rule']:.0%} of what customers want; the new orders, {where_saved.loc['promotion days', 'fill rate, new orders']:.1%}.",
    f"**Repair the history before learning from it.** The till is short of true demand by {repair_check.loc['promotion days', 'till, short by']:.0%} on promotion days. A model that takes sales as demand learns that a promotion multiplies sales by "
    f"{by_treatment.loc['sales taken as demand', 'promotion week']:.2f}; told that a sold-out day means 'at least this many', it learns {by_treatment.loc[ls_fill, 'promotion week']:.2f}, and the planted figure is {planted_lift.loc[real.index].mean():.2f}.",
    f"**Size the safety stock by measurement, not by days of cover.** The cheapest level on the validation weeks is {TAU:.1%}, close to the {np.median(critical_ratio):.1%} that the costs of the two mistakes imply for the typical product. The intervals were checked: an 80% interval held "
    f"{inside:.0%} of the time, where one that assumed Poisson noise would have held {inside_poisson:.0%}.",
    f"**Keep the Poisson regression as the second opinion.** Its orders cost {usd(edge)} a week more than those of {A} (95% interval {usd(edge_lo)} to {usd(edge_hi)}), but every coefficient can be read: a promotion week multiplies cola sales by "
    f"{np.exp(cola_fit.params['promo'] - CUT * cola_fit.params['log_price']):.2f}, the competitor next door by {np.exp(cola_fit.params['competitor_opened']):.2f}. It is the model to show when someone asks why.",
    f"**Tell the model what the tests found, and what it missed.** A competitor opened next to {len(opened)} stores in week {BREAK_WEEK} and took a fifth of their sales; the break scan dated it to the week. And the one day on which {A} was badly wrong was "
    f"{worst_date:%d %B}: it was told 'holiday', not 'short opening hours'. Both are one column each.",
    f"**For the products that sell rarely, forecast a rate and judge it by its bias.** On {int(rare.sum())} series the MAPE cannot be computed on {rule_rare['MAPE leaves out']:.0%} of the days, and forecasting zero has the best MASE. "
    f"Croston's corrected rate has a bias of {rare_scores.loc['Croston, corrected (SBA)', 'bias']:+.1%}.",
    f"**Do not deploy the recurrent networks or the learning agents.** The networks are behind gradient boosting (MASE {net_mase['LSTM']:.3f} against {global_scores.loc['LightGBM', 'MASE']:.3f}) at several times the training cost. "
    f"Q-learning beat the (s, S) rule by {s_S_cost / curves['Q-learning'][-1] - 1:.1%} in a toy shop after {Q_STEPS / 365:,.0f} simulated years; the policy-gradient agents did not reach it.",
    f"**Watch three numbers every week once it runs:** the bias of the nine-day forecasts (it should stay near zero), how often demand exceeds the safety level (it should stay near {1 - TAU:.1%}), and the fill rate on promotion days. "
    "Refit the models every quarter and re-run the break scan with them.",
]
say("\n".join(f"{i}. {d}" for i, d in enumerate(decisions, 1)))
findings = [
    f"What a model knows mattered more than what kind of model it is. ETS, Holt-Winters and ARIMA did not beat a 28-day average, and SARIMA only matched it ({league.loc['SARIMA', 'MASE, panel']:.3f} against {league.loc['Moving average, 28 days', 'MASE, panel']:.3f}); "
    f"adding the promotion plan to SARIMA took it to {league.loc['ARIMAX', 'MASE, panel']:.2f}.",
    f"The seasonal naive forecast, a favourite benchmark, was the worst forecast of all on single store-products ({league.loc['Seasonal naive', 'MASE, all 500']:.2f}): repeating one noisy day copies its noise.",
    f"Series by series {A} and the Poisson regression are tied (sign test p {stats.fmt_p(duel_sign.p)}); in units {A} misses {-dm.effect:.1%} fewer (Diebold-Mariano p {stats.fmt_p(dm.p)}). On the nine-day total that an order uses the gap widens "
    f"to {100 * (nine_day.loc[B, 'WAPE of the nine-day total'] - nine_day.loc[A, 'WAPE of the nine-day total']):.1f} points, because a model without memory is wrong in the same direction nine days running.",
    f"No forecast can do better than a WAPE of {ceiling['WAPE']:.1%} on one product, one store, one day: that much is the randomness of customers. {A} is at {global_scores.loc['LightGBM', 'WAPE']:.1%}.",
    f"More than half of the apparent dip after a promotion was shelves still empty: {by_treatment.loc['sales taken as demand', 'week after'] - 1:+.0%} when sales are taken as demand, {np.exp(-sim.HANGOVER) - 1:+.0%} planted.",
    f"The chain's price and the competitor's are cointegrated (Engle-Granger: {tied} of {len(product_ids)} products), so their separate effects on demand cannot be recovered even from the true demand. "
    f"The usual version of the Johansen test gave the right answer on {right_answer['constant']:.0%} of simulated pairs; the version that matches series without drift, {right_answer['none']:.0%}.",
    f"Read from the F table, a scan for breaks flagged {naive_flags} of {len(store_ids)} stores. Against a simulated yardstick, {len(changed)}: the five that have one.",
    f"At the daily level sales 'Granger-cause' promotions in {found['daily: sales -> promotion, p']} of {n_promoted} products. Promotions are planned weeks ahead; the test only sees that a promotion lasts seven days.",
    f"A random split flattered the regression by {100 * (time_split - random_split):.1f} points of WAPE against a split in time.",
    f"The same forecasts are {accuracy['one product, one store, one day']:.0%} accurate for a product, a store and a day, and {accuracy['the whole chain, two weeks']:.0%} for the chain over two weeks.",
]
say("**What else came out, including what was tried and discarded**\n\n" + "\n".join(f"- {f}" for f in findings))
limits = [
    "The data is simulated. The method transfers; the dollar figures need the chain's own costs and a trial in a few stores before a roll-out.",
    "The Poisson regression has the same multiplicative form as the simulator. On real sales it would not start with that advantage, and its gap to gradient boosting would likely be wider.",
    "The test forecasts were made from the till as it recorded sales under today's rule. Under the new orders the till will record fewer sold-out days; the first weeks after the change should be watched for that.",
    f"The 80% interval held {inside:.0%} of the time, a little under its promise: the test weeks ran from summer into the holidays, the validation weeks from spring into summer. The safety level should be re-measured through the year.",
    "The lorry is assumed to arrive on Wednesday, complete. The warehouse's own stock, late deliveries and minimum order sizes are outside this project.",
    "Rain sells umbrellas and the till has no weather column. A cause nobody records stays noise, whatever the model.",
]
say("**What this does not show**\n\n" + "\n".join(f"- {text}" for text in limits))
explain(
    "The decision, in one card",
    why="a project ends with what will be done differently, and with what would change that decision.",
    good="a recommendation with its size in money, its uncertainty, and the conditions under which it should be revisited.",
    bad="a list of models and scores with no order placed differently on Monday.",
    here=f"replace '13 days of the 28-day average' by 'the forecast of the next nine days plus a cushion sized from how wrong that forecast has been'. On simulated data that cuts the weekly cost of bad orders by {saving / outcome.loc[TODAY, 'cost per week']:.0%} "
    f"({usd(outcome.loc[TODAY, 'cost per week'])} to {usd(outcome.loc[CHOSEN, 'cost per week'])}) and the conclusion holds when the cost of storage is halved or doubled, or the goodwill lost on an empty shelf is removed or doubled "
    f"(saving between {usd(sensitivity['saving'].min())} and {usd(sensitivity['saving'].max())} a week). The first step that costs nothing is to hand the promotion plan to whoever places the orders.",
    plain="order for what is coming, not for what happened last month, and keep a cushion that matches how wrong you tend to be.",
)

# %% [markdown]
# ## Tests
#
# The checks below run every time the notebook is built. If one fails, the page is not published.


# %%
def test_the_simulator_is_reproducible_and_has_the_flaws_it_documents():
    again = sim.simulate()
    assert np.array_equal(again.arrays["demand"], hidden["demand"]) and again.sales.equals(chain.sales)
    assert (
        report["rows loaded twice"] == round(sim.P_DUPLICATE * sim.N_SERIES * sim.DAYS)
        and abs(hidden["mcar"].mean() - sim.P_MCAR) < 0.001
    )
    assert (
        set(chain.series.loc[chain.series["competitor_opened"], "store_id"]) == planted_stores
        and len(planted_stores) == sim.N_BREAK_STORES
    )


def test_today_s_rule_run_again_reproduces_what_the_till_recorded():
    assert np.array_equal(runs[TODAY]["sold"], hidden["sold"][:, days_run]) and np.array_equal(
        runs[TODAY]["on_hand"], hidden["on_hand"][:, days_run]
    )


def test_an_ordering_run_keeps_its_accounts():
    result = runs[CHOSEN]
    assert np.array_equal(result["sold"] + result["lost"], hidden["demand"][:, days_run]) and result["on_hand"].min() >= 0
    assert outcome.loc[PERFECT, "total cost"] < outcome["total cost"].drop(PERFECT).min()


def test_the_poisson_fit_matches_statsmodels():
    fit, design, row_series = P.fit_product(panel, cola_id, TEST, opened, how="drop")
    rows = np.unique(row_series)
    use = ((~panel.missing) & (panel.stockout == 0))[rows].ravel() & np.tile(np.arange(END) < TEST, len(rows))
    reference = sm.GLM(np.nan_to_num(units[rows]).ravel()[use], design[use], family=sm.families.Poisson()).fit(scale="X2")
    assert np.allclose(fit.params, reference.params, atol=1e-8) and np.allclose(fit.bse, reference.bse, rtol=1e-6)


def test_sold_out_days_as_at_least_recover_the_planted_promotion():
    miss = lambda label: abs(
        by_treatment.loc[label, "promotion week"] / planted_lift.loc[real.index].mean() - 1
    )  # noqa: E731
    assert miss(AT_LEAST) < miss("sold-out days left out") < miss("sales taken as demand") and miss(AT_LEAST) < 0.02


def test_the_repair_and_the_features_use_the_past_only():
    day = TEST_ORIGINS[2]
    later = replace(
        panel,
        units=np.where(np.arange(END)[None, :] >= day, 0.0, units),
        stockout=np.where(np.arange(END)[None, :] >= day, 0, panel.stockout),
    )
    assert np.allclose(P.repair(later, models.expected)[:, :day], demand[:, :day])
    changed_future = demand.copy()
    changed_future[:, day:] = 999.0
    assert F.table(panel, changed_future, [day])[FEATURES].equals(F.table(panel, demand, [day])[FEATURES])


def test_error_measures_and_croston_on_cases_worked_by_hand():
    y, f = np.array([[0.0, 2.0, 4.0, 0.0]]), np.array([[1.0, 2.0, 2.0, 0.0]])
    assert (
        fc.mae(y, f) == 0.75
        and fc.wape(y, f) == 0.5
        and fc.bias(y, f) == pytest.approx(-1 / 6)
        and fc.mape(y, f) == (0.25, 0.5)
    )
    assert fc.smape(y, f) == pytest.approx((2 + 0 + 2 * 2 / 6 + 0) / 4) and fc.pinball(
        np.array([10.0]), np.array([8.0]), 0.9
    ) == pytest.approx(1.8)
    history = np.array([[0, 0, 3, 0, 0, 0, 2, 0, 1, 0, 0, 4, 0, 0, 0, 0, 2, 0]], dtype=float)
    assert fc.croston(history, 0.1)[0] == pytest.approx(2.7551 / 3.1919, abs=1e-4) and fc.croston(history, 0.1, "sba")[
        0
    ] == pytest.approx(0.95 * 2.7551 / 3.1919, abs=1e-4)
    assert fc.mase(history, fc.seasonal_naive(history[:, :7], 18), fc.seasonal_scale(history)).shape == (1,)


def test_time_series_tests_against_other_implementations():
    rng = np.random.default_rng(1)
    walk = np.cumsum(rng.normal(size=400))
    x = rng.normal(size=400)
    y = np.zeros(400)
    for t in range(2, 400):
        y[t] = 0.3 * y[t - 1] + 0.5 * x[t - 2] + rng.normal()
    from statsmodels.tsa.stattools import grangercausalitytests

    reference = grangercausalitytests(np.column_stack([y, x]), [3])[3][0]["ssr_ftest"]
    ours = ts.granger(x, y, 3)
    assert ours.statistic == pytest.approx(reference[0]) and ours.p == pytest.approx(reference[1])
    assert (
        ts.stationarity(walk)["verdict"].startswith("not stationary")
        and ts.stationarity(np.diff(walk))["verdict"] == "stationary"
    )
    arch = pytest.importorskip("arch.unitroot")  # only needed for this cross-check
    assert ts.phillips_perron(walk).statistic == pytest.approx(
        arch.PhillipsPerron(walk, trend="c", test_type="tau").stat, abs=1e-6
    )


def test_paired_tests_against_other_implementations():
    rng = np.random.default_rng(2)
    table = (
        rng.normal(size=(40, 4)) * np.array([1, 1.5, 2, 3]) + np.array([0, 0.2, 0.5, 1.0]) + rng.normal(size=(40, 1)) * 2
    )
    ours = rep.rm_anova(table)
    assert ours.extra["mauchly"]["W"] == pytest.approx(rep.mauchly(table)["W"]) and 1 / 3 <= ours.extra["epsilon"] <= 1
    assert rep.friedman(table).statistic == pytest.approx(st.friedmanchisquare(*table.T).statistic)
    pg = pytest.importorskip("pingouin")  # only needed for this cross-check
    long = pd.DataFrame(table, columns=list("ABCD")).reset_index().melt("index")
    reference = pg.rm_anova(data=long, dv="value", within="variable", subject="index", correction=True)
    assert (
        ours.statistic == pytest.approx(float(reference["F"].iat[0]))
        and ours.extra["epsilon"] == pytest.approx(float(reference["eps"].iat[0]))
        and ours.extra["p corrected"] == pytest.approx(float(reference["p_GG_corr"].iat[0]), rel=1e-3)
    )
    sp = pytest.importorskip("scikit_posthocs")
    assert np.allclose(
        rep.nemenyi(table)["p"], sp.posthoc_nemenyi_friedman(table).to_numpy()[np.triu_indices(4, 1)], atol=1e-6
    )


def test_the_tests_of_chapter_5_say_what_the_text_says():
    assert (
        verdicts["soft drinks sold per day"]["verdict"] == "the tests disagree or lack evidence"
        and diff_v["verdict"] == "stationary"
    )
    assert (
        price_v["verdict"].startswith("not stationary")
        and diesel_v["verdict"].startswith("not stationary")
        and verdicts["gap between own and competitor's price"]["verdict"] == "stationary"
    )
    assert tied >= 23 and tied_fuel <= 4 and right_answer["none"] > right_answer["constant"] + 0.15
    assert (
        set(opened) == planted_stores and BREAK_WEEK == sim.BREAK_WEEK and len(changed) == len(opened) and naive_flags > 10
    )


def test_what_the_league_says():
    assert told["MASE, panel"].max() < not_told["MASE, panel"].min() and league.index[0] == A and league.index[1] == B
    assert (
        league.loc[["ETS", "Holt-Winters", "ARIMA"], "MASE, panel"].min() > league.loc[RULE, "MASE, panel"]
        and abs(league.loc["SARIMA", "MASE, panel"] - league.loc[RULE, "MASE, panel"]) < 0.02
    )
    assert max(net_mase.values()) > league.loc[B, "MASE, all 500"] > league.loc[A, "MASE, all 500"] > ceiling["MASE"]
    assert not duel_sign.significant and dm.significant and dm.effect < 0 and same_order > 0.95
    assert nets["LSTM"]["stopped early"] and after_8[3e-1] > after_8[RATE] and after_8[3e-4] > after_8[RATE]


def test_the_choice_follows_the_stated_rule_and_the_saving_is_real():
    assert (
        (FINAL == A) == (edge_lo > 0)
        and saving_lo > 0
        and outcome.loc[CHOSEN, "fill rate"] > outcome.loc[TODAY, "fill rate"]
    )
    assert (
        outcome.loc[CHOSEN, "days of inventory"] < outcome.loc[TODAY, "days of inventory"]
        and (sensitivity["saving"] > 0).all()
    )
    assert 0.7 < inside < 0.85 and inside_poisson < inside and TAU in safety_curve.index


def test_the_small_shop_is_solved_and_the_agents_are_ranked_as_the_text_says():
    assert (
        OPTIMUM <= curves["Q-learning"][-1] < s_S_cost < curves["Policy gradient (REINFORCE)"][-1] < every_evening
        and OPTIMUM <= two_pair_cost <= s_S_cost
    )
    assert np.allclose(move_to.sum(3), 1.0) and inv.average_cost(best_policy, cost_of, move_to) <= inv.average_cost(
        q_policies[-1], cost_of, move_to
    )
    assert (
        by_rate[0.005] < by_rate[0.02] < by_rate[0.1]
        and curves["Q-learning, started from zero"][-1] > curves["Q-learning"][-1]
    )


def test_every_topic_of_the_contract_is_demonstrated():
    assert not not_covered, f"not demonstrated: {not_covered}"


def test_the_summary_at_the_top_matches_the_results():
    assert (
        usd(outcome.loc[TODAY, "cost per week"]),
        usd(outcome.loc[CHOSEN, "cost per week"]),
        usd(saving),
        usd(SAVING_YEAR),
    ) == PINS["money"]
    assert (
        f"{outcome.loc[TODAY, 'fill rate']:.1%}",
        f"{outcome.loc[CHOSEN, 'fill rate']:.1%}",
        f"{outcome.loc[TODAY, 'days of inventory']:.1f}",
        f"{outcome.loc[CHOSEN, 'days of inventory']:.1f}",
    ) == PINS["service"]
    assert (
        f"{global_scores.loc['LightGBM', 'WAPE']:.1%}",
        f"{global_scores.loc['Moving average, 28 days', 'WAPE']:.1%}",
        f"{ceiling['WAPE']:.1%}",
    ) == PINS["accuracy"]
    assert (f"{told_range[0]:.2f}", f"{told_range[1]:.2f}", f"{not_told_range[0]:.2f}", f"{not_told_range[1]:.2f}") == PINS[
        "groups"
    ]
    assert (
        f"{by_treatment.loc['sales taken as demand', 'promotion week']:.2f}",
        f"{by_treatment.loc[AT_LEAST, 'promotion week']:.2f}",
        f"{planted_lift.loc[real.index].mean():.2f}",
    ) == PINS["promotion"]
    assert (usd(edge), f"{s_S_cost / curves['Q-learning'][-1] - 1:.1%}") == PINS["rivals"]
    assert (usd(saving_lo), usd(saving_hi), usd(sensitivity["saving"].min()), usd(sensitivity["saving"].max())) == PINS[
        "range"
    ]


# %%
PINS = {
    "money": ("$2,994", "$1,571", "$1,423", "$74,019"),
    "service": ("97.1%", "99.4%", "7.6", "5.7"),
    "accuracy": ("29.9%", "40.5%", "28.7%"),
    "groups": ("0.73", "0.77", "0.88", "1.11"),
    "promotion": ("1.76", "2.03", "2.04"),
    "rivals": ("$103", "0.7%"),
    "range": ("$1,257", "$1,609", "$943", "$1,937"),
}  # the figures quoted in the summary at the top; the last test fails if the code no longer produces them
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "a test failed: the page must not be built"
# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
series_of = lambda values, nd=3: [round(float(v), nd) for v in np.asarray(values).ravel()]  # noqa: E731
i_example = in_panel[pick_smooth]
by_origin = []
for k, origin in enumerate(TEST_ORIGINS):  # one series, seven forecast origins: what each model said and what happened
    lines = {
        "28-day average": forecasts[RULE][pick_smooth, k],
        "SARIMA": classic["SARIMA"][i_example, k],
        "Poisson regression": forecasts[B][pick_smooth, k],
        "LightGBM": forecasts[A][pick_smooth, k],
    }
    by_origin.append(
        {
            "date": f"{dates[origin]:%d %b %Y}",
            "history": series_of(demand[pick_smooth, origin - 28 : origin], 1),
            "actual": series_of(actual[pick_smooth, k], 0),
            "promo": [int(v) for v in panel.promo[pick_smooth, origin : origin + HORIZON]],
            "forecast": {name: series_of(values, 1) for name, values in lines.items()},
            "wape": {name: float(fc.wape(actual[pick_smooth, k], values)) for name, values in lines.items()},
        }
    )
safety_test = {}
for tau in safety_curve.index:  # the same safety levels, on the test weeks, for the slider of the page
    result = account(run(quantile_forecast(FINAL, tau)))
    safety_test[float(tau)] = {k: float(result[k]) for k in ("fill rate", "OTIF", "days of inventory")} | {
        "cost per week": result["total cost"] / WEEKS_RUN,
        "empty shelves": result["cost of stock-outs"] / WEEKS_RUN,
        "stock kept": result["cost of holding stock"] / WEEKS_RUN,
    }
moments = [0, 1, 2, 3, 5, 8, 12, 18, 26, SNAPSHOTS - 1]
results = {
    "seed": SEED,
    "data": {
        "rows": len(chain.sales), "series": N, "stores": sim.N_STORES, "products": sim.N_PRODUCTS, "days": sim.DAYS, "weeks": sim.WEEKS, "test_weeks": sim.TEST_WEEKS, "valid_weeks": sim.VALID_WEEKS,
        "units_wanted": int(truth.sum()), "units_sold": int(hidden["sold"].sum()), "report": report, "rare": int(rare.sum()), "classes": {k: int(v) for k, v in class_count.items()},
        "till_short": {k: float(v) for k, v in repair_check["till, short by"].items()}, "repaired_short": {k: float(v) for k, v in repair_check["repaired, short by"].items()},
        "first": f"{dates[0]:%d %B %Y}", "last": f"{dates[-1]:%d %B %Y}", "origins": len(TEST_ORIGINS), "horizon": HORIZON, "protection": PROTECTION, "panel": len(PANEL),
    },  # fmt: skip
    "first_look": {
        "promo_index": [float(v) for v in means],
        "promo_d": effect,
        "risk": [risk_normal, risk_promo, risk, odds, odds_lo, odds_hi],
        "weekday_share": {k: float(v) for k, v in weekday_share.items()},
    },
    "tests": {
        "stationarity": stationarity.to_dict("records"), "tied": tied, "tied_fuel": tied_fuel, "products": len(product_ids), "johansen": {k: float(v) for k, v in right_answer.items()},
        "johansen_rank": {"none": int(rank_right.get(1, 0)), "constant": int(rank_constant.get(1, 0))}, "granger": found, "promoted": n_promoted,
        "break": {"week": BREAK_WEEK, "date": f"{dates[BREAK_WEEK * WEEK]:%d %B %Y}", "stores": sorted(opened), "threshold": THRESHOLD, "naive_flags": naive_flags, "f_min": float(changed["largest F"].min()), "f_max": float(changed["largest F"].max()),
                  "others_max": float(unchanged["largest F"].max()), "step": float(changed.loc[list(opened), "step at that week"].mean()), "planted": sim.BREAK_DROP},
    },  # fmt: skip
    "missing": {
        "where": {k: float(v) for k, v in where_lost["share lost"].items()},
        "v": lost_test.effect,
        "sold_when_empty": float(sold_when_empty),
        "wanted_when_empty": float(wanted_when_empty),
        "fill": {k: float(v) for k, v in fill_error.items()},
        "hide": {k: float(v) for k, v in hide_error.items()},
    },
    "promotion": {
        "by_treatment": {
            k: {"week": float(by_treatment.loc[k, "promotion week"]), "after": float(by_treatment.loc[k, "week after"])}
            for k in by_treatment.index
        },
        "planted": float(planted_lift.loc[real.index].mean()),
        "planted_after": float(np.exp(-sim.HANGOVER)),
        "cola": {
            "promo": float(np.exp(cola_fit.params["promo"] - CUT * cola_fit.params["log_price"])),
            "opened": float(np.exp(cola_fit.params["competitor_opened"])),
        },
        "price_tie": price_tie,
        "dispersion_max": float(models.dispersion.max()),
    },
    "split": {"random": random_split, "time": time_split, "rolling": [float(rolling.min()), float(rolling.max())]},
    "league": {
        name: {
            "mase_panel": float(league.loc[name, "MASE, panel"]),
            "wape_panel": float(league.loc[name, "WAPE, panel"]),
            "bias_panel": float(league.loc[name, "bias, panel"]),
            "mase_all": None if pd.isna(league.loc[name, "MASE, all 500"]) else float(league.loc[name, "MASE, all 500"]),
            "wape_all": None if pd.isna(league.loc[name, "WAPE, all 500"]) else float(league.loc[name, "WAPE, all 500"]),
            "told": name in KNOWS_PLAN,
            "fitted": HOW_FITTED[name],
        }
        for name in league.index
    },
    "ceiling": {"panel_mase": ceiling_panel, "wape": ceiling["WAPE"], "mase": ceiling["MASE"]},
    "classical": {
        "seconds": classical_seconds,
        "forms": {k: int(v) for k, v in forms.items()},
        "white": passing,
        "rare": {k: {c: float(rare_scores.loc[k, c]) for c in rare_scores.columns} for k in rare_scores.index},
    },
    "boosting": {
        "rounds": ROUNDS,
        "learning": {int(k): float(v) for k, v in learning.items()},
        "gain": {k: float(v) for k, v in gain_by_group.items()},
        "seen": wape_seen,
        "unseen": wape_unseen,
        "rule_seen": rule_seen,
        "rule_unseen": rule_unseen,
        "unseen_stores": unseen_stores,
        "seconds": boosting_seconds,
        "rows": len(train_table),
        "columns": len(FEATURES),
    },
    "nets": {
        "table": net_scores.to_dict("index"),
        "mase": net_mase,
        "rates": {
            f"{rate:g}": series_of(history["validation loss"].iloc[:8].clip(upper=0.45), 4)
            for rate, history in rates.items()
        },
        "rate": RATE,
        "batch": BATCH,
        "batches": batches,
        "windows": len(sample),
        "lstm": {
            "epochs": len(lstm["history"]),
            "best": lstm["best epoch"],
            "train": series_of(lstm["history"]["train loss"], 4),
            "valid": series_of(lstm["history"]["validation loss"], 4),
        },
    },
    "compare": {
        "anova": {
            "f": anova.statistic,
            "eta": anova.effect,
            "w": sphericity["W"],
            "epsilon": anova.extra["epsilon"],
            "p_corrected": anova.extra["p corrected"],
        },
        "friedman": {
            "w": ranked.effect,
            "cd": critical,
            "ranks": {k: float(v) for k, v in mean_rank.items()},
            "tied": tied_with_best,
        },
        "duel": {
            "sign_share": duel_sign.effect,
            "sign_p": duel_sign.p,
            "wilcoxon_p": duel.p,
            "r": duel.effect,
            "dm": dm.statistic,
            "dm_p": dm.p,
            "dm_effect": dm.effect,
            "days_ahead": int((daily_miss(A) < daily_miss(B)).sum()),
            "rule_share": against_rule_sign.effect,
            "rule_r": against_rule.effect,
            "rule_dm": dm_rule.effect,
            "worst_day": f"{worst_date:%d %B}",
        },
        "same_order": same_order,
        "by_kind": by_kind.round(4).to_dict("index"),
    },
    "nine_day": nine_day.to_dict("index"),
    "interval": {
        "inside": inside,
        "poisson": inside_poisson,
        "pinball": {str(k): {n: float(v) for n, v in row.items()} for k, row in pinball.iterrows()},
    },
    "safety": {
        "tau": TAU,
        "critical_ratio": float(np.median(critical_ratio)),
        "valid": {
            float(t): {
                "empty shelves": float(safety_curve.loc[t, "cost of stock-outs"] / len(ORDER_VALID)),
                "stock kept": float(safety_curve.loc[t, "cost of holding stock"] / len(ORDER_VALID)),
                "total": float(safety_curve.loc[t, "total cost"] / len(ORDER_VALID)),
            }
            for t in safety_curve.index
        },
        "test": safety_test,
    },
    "policies": {
        name: {
            k: float(outcome.loc[name, k])
            for k in ("fill rate", "OTIF", "inventory turnover", "days of inventory", "cost per week")
        }
        | {
            "empty shelves": float(outcome.loc[name, "cost of stock-outs"] / WEEKS_RUN),
            "stock kept": float(outcome.loc[name, "cost of holding stock"] / WEEKS_RUN),
        }
        for name in outcome.index
    },
    "names": {
        "today": TODAY,
        "chosen": CHOSEN,
        "rival": RIVAL,
        "perfect": PERFECT,
        "final": FINAL,
        "a": A,
        "b": B,
        "rule": RULE,
    },
    "money": {
        "saving": [saving, saving_lo, saving_hi],
        "edge": [edge, edge_lo, edge_hi],
        "year": SAVING_YEAR,
        "weeks": WEEKS_RUN,
    },
    "where_saved": {"promo": where_saved.to_dict("index"), "family": by_family.to_dict("index")},
    "sensitivity": sensitivity.drop(columns="saving").reset_index(names="scenario").to_dict("records"),
    "sensitivity_range": [float(sensitivity["saving"].min()), float(sensitivity["saving"].max())],
    "accuracy": {k: float(v) for k, v in accuracy.items()},
    "rl": {
        "optimum": OPTIMUM,
        "s": s_level,
        "S": S_level,
        "s_S": s_S_cost,
        "two_pair": two_pair_cost,
        "habit": every_evening,
        "steps": Q_STEPS,
        "episodes": PG_EPISODES,
        "episode_days": EPISODE_DAYS,
        "table": int(q_table.size),
        "curves": {name: series_of(np.minimum(curve, 3.6), 3) for name, curve in curves.items()},
        "experience": experience,
        "by_rate": {f"{k:g}": v for k, v in by_rate.items()},
        "agreement": agreement,
        "moments": [
            {
                "days": int((m + 1) / SNAPSHOTS * Q_STEPS),
                "cost": float(curves["Q-learning"][m]),
                "policy": [[int(v) for v in row] for row in q_policies[m][:31].T],
            }
            for m in moments
        ],
        "best": [[int(v) for v in row] for row in best_policy[:31].T],
        "pack": shop.pack,
        "verdict": verdict.reset_index().to_dict("records"),
    },
    "example": {
        "product": series.loc[pick_smooth, "product"],
        "store": series.loc[pick_smooth, "store_id"],
        "origins": by_origin,
    },
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {
        p: version(p)
        for p in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "lightgbm", "torch", "prophet", "numba")
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml05_demand_inventory.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
print(f"{len(results['covered'])} topics demonstrated · {results['seconds']} s · results written")
