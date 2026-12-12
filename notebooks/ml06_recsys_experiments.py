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
# # Recommender and product experiments: what to put on the home page, and how to prove it converts
#
# **Question.** A subscription app for short online courses shows every account the same row of ten popular titles
# on its home page. Which ten titles should each account see instead, and how can the team prove that a new
# recommender makes more free accounts subscribe, before it is given to everybody?
#
# **How this notebook is written.** It is a story in 15 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# The project has two halves. The first builds recommenders: neighbours, matrix factorisation, content, a hybrid
# and a learning-to-rank model, each compared with today's row on the same accounts. The second is about proof:
# a shadow deployment, an A/A test, an experiment with a control and three variants, and bandits as the
# alternative to a fixed split. Chapter 14 is a glossary of all 56 terms, defined by what they did here.
#
# All data is simulated. The simulator is part of the project, so how much every account would like every title
# and the true effect of every home page are known, and every method can be checked against them. Nothing comes
# from an employer or a client.

# %% tags=["setup"]
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy import stats as st

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p06_recsys)
from mlkit import bandit, groups, stats, story  # noqa: E402
from mlkit import experiment as ex  # noqa: E402
from mlkit import ranking as rk  # noqa: E402
from mlkit import repeated as rep  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p06_recsys.data_gen import simulate as sim  # noqa: E402
from p06_recsys.src import product as prod  # noqa: E402
from p06_recsys.src import ranker as rnk  # noqa: E402
from p06_recsys.src import recommend as rec  # noqa: E402
from p06_recsys.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.width", 170, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
pts = lambda v: f"{100 * v:+.2f} points"  # noqa: E731  a difference between two rates, in percentage points
N_USERS, N_ITEMS, K, MONTH = sim.N_USERS, sim.N_ITEMS, sim.K, sim.MONTH
HISTORY = sim.HISTORY  # 196 days of log: seven four-week months

world = sim.simulate()  # accounts, catalogue, the log of started titles, visits, subscriptions, and the truth behind them
users, items, log, sessions, subs = world.users, world.items, world.interactions, world.sessions, world.subscriptions
hidden = world.truth  # what only the simulator knows; never used to build anything, only to score
taste = sim.Taste(hidden)
everyone = hidden["all_users"]  # every account that will ever exist, including those opened after the log ends

# %% [markdown]
# ## 1 · Executive summary
#
# - **The decision.** Replace today's row of ten popular titles with a row chosen for each account by a hybrid
#   recommender: two matrix-factorisation models for accounts with history, the sign-up form and popularity for those
#   without.
# - **The evidence.** In a randomised experiment over four weeks, with a control and three variants, conversion to paid
#   went from **4.75%** to **5.89%**: **+1.14** percentage points (95% interval +0.56 to +1.71, significant after
#   correcting for three variants; 46,466 accounts). That is about **559** extra subscribers a month and about
#   **$74,000** of extra monthly recurring revenue after a year ($36,000 to $111,000 over the interval).
# - **The offline winner did not win.** A learning-to-rank model (LambdaMART) had the best score on held-out weeks: an
#   NDCG of **0.299**, against **0.282** for the hybrid and **0.032** for today's row. In the experiment its lift was
#   **+0.99** points, which cannot be told apart from the hybrid's. By the rule written before the experiment, the
#   simpler of the two ships.
# - **Clicks did not tell the variants apart.** All three took the use of the row from **13%** of visits to **25%-27%**.
#   What separated them was whether the titles they got people to start were finished: **28%** with today's row,
#   **86%** with the hybrid.
# - **The experiment had to be repaired before it could be read.** One arm was missing **1,368** accounts (a sample
#   ratio mismatch): on the day of a newsletter its logging only kept the visitors who used the row. As logged, the
#   weakest variant showed a lift of **+0.51** points; after the repair, **+0.35**, not significant.
# - **'Not significant' did not mean 'no effect'.** The experiment could only detect lifts of about **0.94** points.
#   The simulator knows the true effect of every variant, and the weakest one does help: an experiment of this size
#   simply could not see it.
# - **How the project is built.** 100,000 simulated accounts, 5,000 titles and seven months of logs. Five families of
#   recommender, eight ranking measures, a shadow deployment, an A/A test, an experiment with a planted logging fault,
#   and three bandit policies. **56** topics, each applied, compared and explained; 14 tests run on every build.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **The product.** An app that sells access to 5,000 short online courses. Opening an account is free and gives a
# limited experience; a subscription costs \$14.99 a month or \$119.88 a year. The company grows by turning free
# accounts into subscribers, and free accounts subscribe after they have finished a few titles they liked.
#
# **The decision.** The first thing an account sees is a row of ten titles. Today it is the ten most popular titles
# of the week, the same for everybody. The team wants to replace it with a row chosen for each account. Two
# questions follow: which recommender, and how to know that it works before every account gets it.
#
# **The KPI.** Conversion: the share of free accounts that start paying within four weeks. It is what moves the
# monthly recurring revenue (MRR). Clicks on the row are easy to raise and easy to measure, and they are not the goal.

# %%
chapter("2 · Business understanding")
plan = pd.DataFrame(
    {
        "step (CRISP-DM)": [
            "Business understanding",
            "Data understanding",
            "Data preparation",
            "Modelling",
            "Evaluation",
            "Deployment",
        ],
        "chapters": ["2", "3 and 4", "5", "6", "7 (offline), 8 to 10 (online)", "11 to 13"],
        "what is decided there": [
            "the KPI (conversion to paid), the baseline (today's row) and the rule for shipping a variant",
            "what the logs contain, what the product looks like in numbers, and what the logs cannot say",
            "a split in time, the interaction matrix, and what counts as a good recommendation",
            "five families of recommender, from neighbours to learning to rank",
            "ranking measures on held-out weeks, then a shadow deployment, an A/A test and an experiment with three variants",
            "bandits as an alternative to the fixed split, the result in MRR and ARR, risks and monitoring",
        ],
    }
)
guide(plan, topics=["CRISP-DM"])
explain(
    "What would count as success, decided before looking",
    why="a recommender can be judged in three ways that do not have to agree: how well it predicts the past (ranking measures on held-out weeks), how much it is "
    "clicked, and how many free accounts it turns into subscribers. Only the third pays, and only an experiment measures it. Fixing the rule first keeps the "
    "analysis from drifting towards whichever number looks best.",
    good="a rule that names the measure, the comparison and the threshold before any result exists.",
    bad="choosing the winner by clicks because clicks moved, or testing twenty measures and reporting the one that came out significant.",
    here="the baseline is today's row of ten popular titles. A variant ships if, in a randomised experiment, its conversion to paid is higher than the control's with a "
    "p-value below 0.05 after correcting for three variants, the arms have the sizes they should, and no guardrail measure gets worse. If several variants pass and "
    "the experiment cannot tell them apart, the simplest one ships. Because the data is simulated, one more yardstick exists that no real team has: the true effect "
    "of every home page. It is used only to check the methods.",
    plain="the new row has to bring more subscribers than the old one in a fair test, not just more clicks. And the rules of the test are written down before it starts.",
    topics=["baseline"],
)


# %% [markdown]
# ## 3 · The data: a simulator with a known truth
#
# A real product team has logs: who opened the app, what they started, what they finished, who pays. It does not
# have the thing a recommender is trying to guess, which is how much each account would like each title it has
# never seen. The simulator starts from that hidden table and produces the logs from it, so both exist here.

# %%
chapter("3 · The data: a simulator with a known truth")
tables = pd.DataFrame(
    {
        "table": ["accounts", "titles", "log", "visits", "subscriptions", "My list", "home page"],
        "rows": [len(users), len(items), len(log), len(sessions), len(subs), len(world.saves), len(world.home)],
        "one row is": [
            "an account that exists when the log ends",
            "a course in the catalogue",
            "a title an account started, once",
            "a day on which an account opened the app",
            "a period during which an account paid",
            "a month in which an account saved titles for later",
            "a slot of the weekly row of popular titles",
        ],
        "columns": [
            ", ".join(users.columns[1:]),
            ", ".join(items.columns[1:]),
            ", ".join(log.columns),
            ", ".join(sessions.columns),
            ", ".join(subs.columns),
            ", ".join(world.saves.columns),
            ", ".join(world.home.columns),
        ],
    }
)
guide(tables.assign(rows=tables["rows"].map("{:,}".format)))
from_row = (log["source"] == "home").mean()
finish_by_source = log.groupby("source")["completed"].mean()
no_history = int((~users["user_id"].isin(log["user_id"])).sum())
later = len(everyone) - len(users)
planted = pd.DataFrame(
    {
        "what the simulator knows": [
            "how much every account would like every title (500 million numbers)",
            "a famous title is clicked more; whether it is finished depends on taste and on how well it is made",
            "the row shows the same ten titles to everybody, week after week",
            "what an account ticked when it signed up, and how true that was",
            "what any home page would do to clicks, finished titles and subscriptions",
            "on one day of the experiment, one variant loses the visitors who did not touch the row",
        ],
        "what the logs show": [
            f"the {len(log) / len(users):.0f} titles an average account started: what it searched for, or what the row put in front of it",
            f"{finish_by_source['home']:.0%} of the titles started from the row are finished, against {finish_by_source['search']:.0%} of those found by search",
            f"{from_row:.0%} of all started titles come from the row, and they are always the same few titles",
            f"two interests and a level per account; {no_history:,} accounts have no other information, and {later:,} more will open after the log ends",
            "nothing: only an experiment can measure it",
            "an arm with fewer accounts than it should have",
        ],
    }
)
guide(planted)
explain(
    "Why a simulator, and what makes the results repeatable",
    why="a recommender is trained on what accounts did and judged on what they would have done with a different page, which no log contains. With a simulator that "
    "second thing can be computed, so every claim of the notebook (this recommender is better, this test detects the effect, this bug biases the result) can be "
    "checked against the truth. The simulator is a module of the project, documented and started from a fixed seed.",
    good="the same tables and the same results on every run, and an analysis that never reads the hidden truth except to score itself.",
    bad="results that change from run to run, or a model that is given, by accident, a column only the simulator should know.",
    here=f"the seed is {SEED}. The world has {len(everyone):,} accounts ({len(users):,} exist when the log ends) and {N_ITEMS:,} titles in {items['topic'].nunique()} topics. "
    f"The log covers {HISTORY} days, seven four-week months, with {len(log):,} started titles and {len(sessions):,} visits. The hidden truth (`hidden`, `taste`) is used "
    "in two ways only: to draw what visitors do during the live periods, which is the simulator's job, and to score the methods afterwards. A test at the end "
    "checks that the world is the same on every run.",
    plain="the data is invented by a program that is part of the project. Run it again and you get exactly the same accounts, titles and results.",
    topics=["reproducibility", "seed"],
)

# %% [markdown]
# ## 4 · A first look: the product in numbers
#
# Before any model, the product is described with the measures a product team watches: how many accounts use the
# app, how quickly new ones get something out of it, who pays, and what the home page contributes today.

# %%
chapter("4 · A first look: the product in numbers")
usage = prod.activity(sessions, N_USERS, HISTORY)
last_month = usage[usage["day"] >= HISTORY - MONTH]
dau, mau, sticky = last_month["DAU"].mean(), usage["MAU"].iloc[-1], last_month["DAU"].mean() / usage["MAU"].iloc[-1]
weekday_dau = last_month.groupby(last_month["day"] % 7)["DAU"].mean()
visits_per_account = sessions[sessions["day"] >= HISTORY - MONTH].groupby("user_id").size()

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.3), gridspec_kw={"wspace": 0.32, "width_ratios": [1.5, 1, 1]})
ax = axes[0]
ax.plot(usage["day"], usage["DAU"] / 1e3, color=BLUE, lw=1.0, label="DAU: accounts that open the app that day")
shown = usage[usage["day"] >= MONTH - 1]
ax.plot(shown["day"], shown["MAU"] / 1e3, color=ORANGE, lw=1.8, label="MAU: accounts seen in the last 28 days")
ax.set_ylim(0, usage["MAU"].max() / 1e3 * 1.25)
ax.set_xlabel("day of the log")
ax.set_ylabel("thousand accounts")
ax.set_title("Daily and monthly active accounts")
ax.legend(fontsize=8, loc="upper left")
ax = axes[1]
ax.plot(shown["day"], shown["stickiness"], color=GREEN, lw=1.2)
ax.set_ylim(0, 0.3)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("day of the log")
ax.set_title("Stickiness: DAU / MAU")
ax = axes[2]
bins = [1, 2, 3, 5, 9, 15, 29]
labels = ["1", "2", "3-4", "5-8", "9-14", "15+"]
share = pd.cut(visits_per_account, bins, right=False, labels=labels).value_counts(normalize=True).reindex(labels)
ax.bar(labels, share.values, color=BLUE, width=0.7)
for x, v in enumerate(share.values):
    ax.text(x, v + 0.008, f"{v:.0%}", ha="center", fontsize=8.5)
ax.set_ylim(0, share.max() * 1.18)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("days in the app during the last month")
ax.set_title("Most active accounts come rarely")
ax.grid(axis="x", visible=False)
plt.show()
explain(
    "DAU, MAU and stickiness",
    why="they say how large the audience of the home page is and how often it comes back. DAU counts the accounts that open the app on a day; MAU those that open it "
    "at least once in a month; their ratio, stickiness, is the share of the month's users who show up on a typical day. An experiment on the home page can only "
    "reach accounts that visit, so these numbers decide how long it has to run.",
    good="a MAU that grows with the number of accounts and a stickiness that holds: the product is used as a habit.",
    bad="a MAU held up by sign-ups while stickiness falls: new accounts arrive and do not come back.",
    here=f"in the last month {dau:,.0f} accounts open the app on an average day and {mau:,.0f} at least once, of {len(users):,} that exist: a stickiness of {sticky:.0%}. "
    f"The app is used on working days ({weekday_dau.iloc[:5].mean():,.0f} accounts on a weekday, {weekday_dau.iloc[5:].mean():,.0f} at the weekend), which is the weekly wave of the left chart. "
    f"Half of the month's users come on {visits_per_account.median():.0f} days or fewer. For the experiment this means that most of the accounts it reaches will see the new row "
    "only a few times, and that every extra week brings in accounts that had not visited yet.",
    plain="about one account in six opens the app on a given day, and most people who use it in a month open it only a handful of times.",
    topics=["DAU (daily active users)", "MAU (monthly active users)", "stickiness"],
)

# %%
new = prod.first_value(users, log, HISTORY - 1)  # accounts opened during the log, with at least a week of it
activated = new["activated"].mean()
days_to_value = new["days_to_first_value"].dropna()
paying_now = prod.paying_on(subs, HISTORY - 1, N_USERS)
first_paid = subs.groupby("user_id")["start_day"].min()
cohort = new[new["signup_day"] <= HISTORY - 1 - 2 * MONTH].copy()  # eight weeks of log after signing up
cohort["subscribed"] = (cohort["user_id"].map(first_paid) - cohort["signup_day"]).between(0, 2 * MONTH)
cross = pd.crosstab(cohort["activated"], cohort["subscribed"]).reindex(index=[True, False], columns=[True, False])
odds, odds_lo, odds_hi, risk = stats.odds_ratio(cross.to_numpy())
by_activation = cohort.groupby("activated")["subscribed"].mean()
rate_yes, rate_no = by_activation.loc[True], by_activation.loc[False]
saved_share = world.saves.groupby("month")["user_id"].nunique() / np.array(
    [usage["MAU"].iloc[(m + 1) * MONTH - 1] for m in range(HISTORY // MONTH)]
)

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.3), gridspec_kw={"wspace": 0.34})
ax = axes[0]
counts = days_to_value.clip(upper=28).value_counts().sort_index()
ax.bar(counts.index, counts.values / len(new), color=[GREEN if d <= 7 else GREY for d in counts.index], width=0.85)
ax.axvline(7.5, color=INK, lw=0.8, ls=":")
ax.text(8, counts.max() / len(new) * 0.9, f"finished a first title\nwithin 7 days: {activated:.0%}", fontsize=8.5)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("days from opening the account to the first finished title (28 = later)")
ax.set_ylabel("share of new accounts")
ax.set_title("Time to first value")
ax = axes[1]
ax.bar(["finished a title\nin the first week", "did not"], [rate_yes, rate_no], color=[GREEN, GREY], width=0.55)
for x, v in enumerate([rate_yes, rate_no]):
    ax.text(x, v + 0.004, f"{v:.1%}", ha="center", fontsize=9)
ax.set_ylim(0, rate_yes * 1.22)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Subscribed within eight weeks")
ax.grid(axis="x", visible=False)
ax = axes[2]
ax.bar(saved_share.index + 1, saved_share.values, color=BLUE, width=0.65)
for x, v in zip(saved_share.index + 1, saved_share.values):
    ax.text(x, v + 0.004, f"{v:.0%}", ha="center", fontsize=8.5)
ax.set_ylim(0, saved_share.max() * 1.25)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("month of the log")
ax.set_title("Adoption of 'My list' (share of MAU)")
ax.grid(axis="x", visible=False)
plt.show()
explain(
    "Activation, time to first value, feature adoption, and what an odds ratio says",
    why="a new account is worth something to the company only if it finds a title it likes. Time to first value measures how long that takes (here, days from "
    "opening the account to the first finished title), and activation is the share that gets there quickly (within seven days). Feature adoption is the share of "
    "active accounts that use a given feature, here 'My list'. To say how much more often activated accounts subscribe, two ratios are used: the relative risk "
    "divides the two rates; the odds ratio divides the two odds (rate over one minus rate). They are close when the outcome is rare and drift apart when it is common.",
    good="most new accounts activated in their first days, and a clear gap in subscriptions between those that were and those that were not.",
    bad="reading that gap as the effect of activation: accounts that finish a title early are keener to begin with.",
    here=f"of the {len(new):,} accounts opened during the log, {activated:.0%} finish a first title within a week; half of those that ever finish one do so within "
    f"{days_to_value.median():.0f} days of signing up, and {new['days_to_first_value'].isna().mean():.0%} had not finished any by the end of the log. Of the accounts activated in their first week, {rate_yes:.1%} "
    f"subscribe within eight weeks, against {rate_no:.1%} of the others: a relative risk of {risk:.1f} and an odds ratio of {odds:.1f} (95% interval {odds_lo:.1f} to {odds_hi:.1f}). "
    f"That is an association. Whether helping an account to its first title makes it subscribe is a causal question, and the experiment of chapter 10 is what answers it. "
    f"'My list' is used by {saved_share.iloc[-1]:.0%} of the month's active accounts; over the seven months the share stayed between {saved_share.min():.0%} and {saved_share.max():.0%}.",
    plain=f"new accounts that finish a course in their first week subscribe {risk:.1f} times as often as the rest. That is a hint that a better first page could help, not yet a proof.",
    topics=["user activation", "time to first value", "feature adoption", "odds ratio and relative risk"],
)


# %%
# the last month of the log, free accounts only: what happened between a visit and a subscription
month7 = slice(HISTORY - MONTH, HISTORY)
free_start = ~prod.paying_on(subs, HISTORY - MONTH - 1, N_USERS)
in_month = sessions[sessions["day"] >= HISTORY - MONTH]
visitors = np.zeros(N_USERS, bool)
visitors[in_month["user_id"].unique()] = True
audience = visitors & free_start  # free accounts that opened the app in the month
log7 = log[log["day"] >= HISTORY - MONTH]
flag = lambda ids: np.isin(np.arange(N_USERS), ids)  # noqa: E731
clicked_row = flag(log7.loc[log7["source"] == "home", "user_id"].unique())
started_any = flag(log7["user_id"].unique())
finished_any = flag(log7.loc[log7["completed"], "user_id"].unique())
subscribed = flag(subs.loc[subs["start_day"] >= HISTORY - MONTH, "user_id"].unique())
stages = pd.Series(
    {
        "opened the app": audience.sum(),
        "started a title": (audience & started_any).sum(),
        "finished a title": (audience & finished_any).sum(),
        "subscribed": (audience & finished_any & subscribed).sum(),
    }
)
step = stages / stages.shift(1)
conversion = (audience & subscribed).sum() / audience.sum()
row_visits = log7[log7["source"] == "home"].drop_duplicates(["user_id", "day"])
ctr_row = len(row_visits) / len(in_month)
row_finish = log7.loc[log7["source"] == "home", "completed"].mean()
search_finish = log7.loc[log7["source"] == "search", "completed"].mean()
revenue = prod.mrr(subs, [(m + 1) * MONTH - 1 for m in range(HISTORY // MONTH)])

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4), gridspec_kw={"wspace": 0.42, "width_ratios": [1.25, 0.9, 1.15]})
ax = axes[0]
ax.barh(stages.index[::-1], stages.values[::-1] / 1e3, color=[GREEN, BLUE, BLUE, BLUE])
for y, (name, v) in enumerate(stages.iloc[::-1].items()):
    note = "" if name == stages.index[0] else f" · {step[name]:.1%}" if step[name] < 0.2 else f" · {step[name]:.0%}"
    ax.text(v / 1e3 + 0.6, y, f"{v:,.0f}{note}", va="center", fontsize=8.5)
ax.set_xlim(0, stages.max() / 1e3 * 1.45)
ax.set_xlabel("thousand free accounts, last month (and share of the step before)")
ax.set_title("The funnel, stage by stage")
ax.grid(axis="y", visible=False)
ax = axes[1]
ax.bar(
    ["titles started\nfrom the row", "titles found\nby search"],
    [row_finish, search_finish],
    color=[AMBER, BLUE],
    width=0.55,
)
for x, v in enumerate([row_finish, search_finish]):
    ax.text(x, v + 0.015, f"{v:.0%}", ha="center", fontsize=9)
ax.set_ylim(0, 1.05)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Share that is finished")
ax.grid(axis="x", visible=False)
ax = axes[2]
ax.bar(revenue["month"], revenue["MRR"] / 1e3, color=BLUE, width=0.65)
for x, v in zip(revenue["month"], revenue["MRR"]):
    ax.text(x, v / 1e3 + 4, f"{v / 1e3:,.0f}", ha="center", fontsize=8.5)
ax.set_ylim(0, revenue["MRR"].max() / 1e3 * 1.14)
ax.set_xlabel("month of the log")
ax.set_ylabel("MRR, thousand $")
ax.set_title("Monthly recurring revenue")
ax.grid(axis="x", visible=False)
plt.show()
guide(
    revenue.assign(
        **{c: revenue[c].map(usd) for c in ("MRR", "new MRR", "churned MRR", "ARR")},
        **{c: revenue[c].map("{:,}".format) for c in ("paying accounts", "new subscribers", "cancellations")},
    )
)
last, first = revenue.iloc[-1], revenue.iloc[0]
explain(
    "The funnel, conversion, the click-through rate of the row, MRR and ARR",
    why="the funnel follows a free account from opening the app to subscribing and shows where accounts are lost. The conversion rate is its end-to-end result: "
    "the share of free accounts active in a month that start paying. The click-through rate (CTR) of the row is the share of visits in which a title of the row "
    "is started. MRR is what all live subscriptions bill per month, with an annual plan counted at a twelfth of its price; ARR is twelve times the MRR. The "
    "experiment will be judged on conversion because conversion is what feeds the MRR.",
    good="a row whose clicks lead to finished titles, and an MRR whose new subscriptions outweigh the cancellations.",
    bad="a row that collects clicks on titles nobody finishes: the CTR looks healthy and the funnel gains nothing.",
    here=f"of {stages.iloc[0]:,.0f} free accounts that opened the app in the last month, {step.iloc[1]:.0%} started a title, {step.iloc[2]:.0%} of those finished one, and "
    f"{step.iloc[3]:.1%} of those subscribed. End to end, {conversion:.1%} of the month's free visitors became subscribers: that is the conversion rate the experiment will "
    f"try to raise. The row is clicked in {ctr_row:.1%} of visits, but only {row_finish:.0%} of the titles started from it are finished, against {search_finish:.0%} of the titles "
    f"accounts find by themselves. The row shows what is famous, and fame gets a click, not an hour of attention. MRR grew from {usd(first['MRR'])} to {usd(last['MRR'])} in seven "
    f"months (ARR {usd(last['ARR'])}): in the last month {last['new subscribers']:,.0f} new subscriptions added {usd(last['new MRR'])} and {last['cancellations']:,.0f} cancellations "
    f"took away {usd(last['churned MRR'])}.",
    plain=f"about one free visitor in {1 / conversion:.0f} subscribes each month. Today's row gets clicked, but {1 - row_finish:.0%} of the time the title is abandoned, so it does little to move that number.",
    topics=[
        "conversion by funnel stage",
        "conversion rate",
        "CTR (click-through rate)",
        "MRR (monthly recurring revenue)",
        "ARR (annual recurring revenue)",
    ],
)

# %%
starts = np.bincount(log["item_id"], minlength=N_ITEMS)
order = np.argsort(-starts)
cumulative = np.cumsum(starts[order]) / starts.sum()
row_titles = world.home.loc[world.home["week"] < HISTORY // 7, "item_id"].unique()
top_share = {p: cumulative[int(N_ITEMS * p) - 1] for p in (0.01, 0.10, 0.50)}
paying_table = pd.crosstab(users["device"], np.where(paying_now[users["user_id"]], "pays", "free"))
device_test = stats.chi2_independence(paying_table)
pay_share = (paying_table["pays"] / paying_table.sum(1)).sort_values()

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.3), gridspec_kw={"wspace": 0.4})
ax = axes[0]
ax.plot(np.arange(1, N_ITEMS + 1) / N_ITEMS, cumulative, color=BLUE)
ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":")
ax.scatter([0.01, 0.10], [top_share[0.01], top_share[0.10]], color=AMBER, zorder=3, s=22)
ax.annotate(
    f"the top 1% of titles:\n{top_share[0.01]:.0%} of all starts",
    (0.01, top_share[0.01]),
    (0.16, top_share[0.01] - 0.17),
    fontsize=8.5,
    arrowprops={"arrowstyle": "-", "lw": 0.6},
)
ax.annotate(
    f"top 10%: {top_share[0.10]:.0%}",
    (0.10, top_share[0.10]),
    (0.3, top_share[0.10] - 0.1),
    fontsize=8.5,
    arrowprops={"arrowstyle": "-", "lw": 0.6},
)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("titles, from most to least started")
ax.set_ylabel("share of all started titles")
ax.set_title("A long tail")
ax = axes[1]
ranks = np.empty(N_ITEMS, int)
ranks[order] = np.arange(1, N_ITEMS + 1)
ax.scatter(ranks, starts, s=4, color=GREY, label="a title")
ax.scatter(ranks[row_titles], starts[row_titles], s=22, color=AMBER, label="has been on the row")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("rank of the title (log scale)")
ax.set_ylabel("accounts that started it (log scale)")
ax.set_title("What the row does to a title")
ax.legend(fontsize=8)
ax = axes[2]
ax.barh([d.replace(" (", "\n(") for d in pay_share.index], pay_share.values, color=BLUE)
for y, v in enumerate(pay_share.values):
    ax.text(v + 0.004, y, f"{v:.0%}", va="center", fontsize=9)
ax.set_xlim(0, pay_share.max() * 1.2)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Share of accounts that pay, by device")
ax.grid(axis="y", visible=False)
plt.show()
never = int((starts == 0).sum())
device_test.show(
    "Who pays, by device: chi-square test of independence and Cramér's V",
    why="the experiment will compare groups of accounts, and anything that is linked to paying has to be spread evenly over those groups. The chi-square test asks "
    "whether paying depends on the device; Cramér's V says how strongly, from 0 (no link) to 1. With ninety thousand accounts almost any link is significant, "
    "so the V is the number to read.",
    here=f"The share of accounts that pay goes from {pay_share.iloc[0]:.0%} ({pay_share.index[0]}) to {pay_share.iloc[-1]:.0%} ({pay_share.index[-1]}): a real difference, and {device_test.effect_size} on the usual scale for a V. "
    f"It still matters for the experiment: the arms must have the same mix of devices, which chapter 9 checks. The catalogue is very unequal: the top 1% "
    f"of titles (50 titles) collect {top_share[0.01]:.0%} of all starts and the top 10% collect {top_share[0.10]:.0%}; {never} titles were never started. The {len(row_titles)} titles "
    f"that have been on the row are the amber dots of the middle chart: they sit at the very top, partly because they are good and partly because every account "
    f"was shown them. A model trained on these counts will learn that those titles are what people want.",
    plain="a handful of courses get most of the attention, and the ones on the home page get the most of all, because that is where everybody looks. "
    "Accounts on the old Android app pay less often than the rest.",
    topics=["EDA", "Cramér's V"],
)


# %% [markdown]
# ## 5 · Preparing the data: a split in time, and what counts as a good recommendation
#
# A recommender is always used on the future: it is trained on what accounts did up to today and has to guess what
# they will want next. The preparation respects that. The log is cut by date, every model and every summary is
# built from the days before the cut, and the days after it are used only to check.

# %%
chapter("5 · Preparing the data: a split in time, and what counts as a good recommendation")
A_END, B_END = HISTORY - 42, HISTORY - 21  # the last six weeks are held out: three to tune, three to test


def snapshot(day: int) -> dict:
    """Everything a model may know on the morning of `day`: the log before it, as matrices of accounts x titles."""
    part = log[log["day"] < day]
    started = rec.matrix(part, N_USERS, N_ITEMS)
    finished = rec.matrix(part[part["completed"]], N_USERS, N_ITEMS)
    return {
        "day": day,
        "log": part,
        "started": started,
        "finished": finished,
        "graded": rec.matrix(part, N_USERS, N_ITEMS, finished_counts=2.0),
        "n_started": np.diff(started.indptr),
        "counts": np.asarray(started.sum(0)).ravel(),
        "released": items["release_day"].to_numpy() < day,
    }


def window(first: int, last: int) -> dict:
    """What accounts went on to do between two days: the titles they started, and those they finished."""
    part = log[(log["day"] >= first) & (log["day"] < last)]
    return {
        "started": rec.matrix(part, N_USERS, N_ITEMS),
        "finished": rec.matrix(part[part["completed"]], N_USERS, N_ITEMS),
        "log": part,
    }


fit_day, tune_day, live_day = snapshot(A_END), snapshot(B_END), snapshot(HISTORY)
tune_weeks, exam_weeks = window(A_END, B_END), window(B_END, HISTORY)
exam_log = exam_weeks["log"]
density = fit_day["started"].nnz / (N_USERS * N_ITEMS)
row_share_started = (exam_log["source"] == "home").mean()
row_share_finished = (exam_log.loc[exam_log["completed"], "source"] == "home").mean()
cold_now = int((live_day["n_started"][users["user_id"]] == 0).sum())

fig, ax = plt.subplots(figsize=(10.5, 1.9))
for start, end, colour, label in (
    (0, A_END, BLUE, f"fit: days 0 to {A_END - 1}"),
    (A_END, B_END, GREEN, f"tune: days {A_END} to {B_END - 1}"),
    (B_END, HISTORY, AMBER, f"test: days {B_END} to {HISTORY - 1}"),
):
    ax.barh(0, end - start, left=start, color=colour, height=0.55, label=label)
ax.barh(
    0, sim.AA_DAYS + sim.TEST_DAYS, left=HISTORY, color=GREY, height=0.55, alpha=0.45, label="live: A/A test and experiment"
)
ax.set_yticks([])
ax.set_xlim(0, sim.TOTAL_DAYS)
ax.set_ylim(-0.6, 1.3)
ax.set_xlabel("day")
ax.set_title("What each day is used for")
ax.legend(fontsize=8, ncol=4, loc="upper left")
ax.grid(axis="y", visible=False)
plt.show()
guide(
    pd.DataFrame(
        {
            "period": ["fit (22 weeks)", "tune (3 weeks)", "test (3 weeks)"],
            "titles started": [fit_day["started"].nnz, tune_weeks["started"].nnz, exam_weeks["started"].nnz],
            "titles finished": [fit_day["finished"].nnz, tune_weeks["finished"].nnz, exam_weeks["finished"].nnz],
            "accounts with at least one": [
                int((np.diff(m["started"].indptr) > 0).sum()) for m in (fit_day, tune_weeks, exam_weeks)
            ],
            "used for": [
                "fitting every recommender",
                "choosing the weights of the hybrid and training the ranker's second stage",
                "one final comparison of all recommenders, never used to choose anything",
            ],
        }
    ).assign(
        **{
            c: (lambda t, c=c: t[c].map("{:,}".format))
            for c in ("titles started", "titles finished", "accounts with at least one")
        }
    )
)
explain(
    "A split in time, an interaction matrix, and the definition of a hit",
    why="three decisions are taken before any model. How to hold data out: by date, because a random split would let a model see what an account did next week while "
    "guessing what it did this week. What the model learns from: a matrix with one row per account and one column per title, filled from implicit feedback, which "
    "is behaviour (started, finished) and not opinions (ratings). And what counts as a good recommendation when it is checked.",
    good="everything a model uses is dated before the cut, and the check measures something the business cares about.",
    bad="popularity counts, finish rates or account profiles computed on the whole log, which leak the test weeks into the model; or a check that rewards "
    "recommending what the home page was already pushing.",
    here=f"the first {A_END} days fit the models, the next 21 tune them and the last 21 test them. The matrix of the fitting period has {fit_day['started'].nnz:,} filled cells out of "
    f"{N_USERS * N_ITEMS / 1e6:,.0f} million: {density:.2%}. An empty cell does not mean 'disliked'; almost always it means 'never saw it'. Two versions of the matrix are kept, titles "
    f"started and titles finished, and chapter 6 shows that the choice matters more than the algorithm. A hit, in the test, is a title the account FINISHED in the test weeks and "
    f"had not started before: finishing is what precedes a subscription, and it is harder to fake than a click. The row is the reason for that choice: it accounts for "
    f"{row_share_started:.0%} of the titles started in the test weeks and only {row_share_finished:.0%} of those finished. Finally, {cold_now:,} accounts have started nothing at all "
    f"when the log ends, and {len(everyone) - len(users):,} more will sign up during the live weeks; a recommender that needs history has nothing to say to them.",
    plain="the models learn from the first twenty-two weeks and are tested on the last three, as they would be in real life. A recommendation counts as good if the person went on to finish that course.",
)


# %% [markdown]
# ## 6 · Recommenders: five ways of choosing ten titles
#
# Every recommender in this chapter answers the same question, "give a score to every title for this account",
# and the ten best scores that the account has not started yet become its row. They differ in what they look at:
# nothing but counts (the baseline), other accounts' behaviour (collaborative filtering, by neighbours or by
# factors), the catalogue's description of each title (content), a mix of the two (hybrid), or all of the above
# reordered by a second model (learning to rank).

# %%
chapter("6 · Recommenders: five ways of choosing ten titles")
X_content, content_names = rec.content_vectors(items)  # each title as numbers: topic, area, level, format, length
declared = rec.declared_profile(everyone, items, content_names, N_USERS)  # the sign-up form in the same space
item_topic = pd.Categorical(items["topic"], categories=sim.TOPICS).codes
label = (items["title"] + " · " + items["level"]).to_numpy()


class Oracle:
    """A recommender that reads the simulator's hidden table of tastes. No real system can; it marks the ceiling."""

    def scores(self, accounts: np.ndarray) -> np.ndarray:
        return taste.block(accounts)


def todays_row(day: int) -> np.ndarray:
    """The ten titles the home page shows everybody in the week of `day`."""
    return world.home[world.home["week"] == day // 7].sort_values("slot")["item_id"].to_numpy()


def base_models(day: dict, start: dict | None = None) -> dict:
    """The recommenders that are needed at every stage, fitted on what is known that day."""
    return {
        "Most popular": rec.Popular(
            np.log1p(day["counts"])
        ),  # the logarithm keeps the order and mixes better with other scores later
        "ALS": rec.ALS(
            day["finished"],
            factors=16,
            iterations=8 if start is None else 4,
            seed=SEED,
            start=None if start is None else start["ALS"],
        ),
        "SVD": rec.SVD(day["finished"], factors=32, seed=SEED),
        "Content": rec.Content(day["graded"], X_content, declared),
    }


clock = time.time()
fitted = base_models(fit_day)  # as of day 154: used to tune the hybrid and to train the ranker
league = base_models(tune_day, start=fitted)  # as of day 175: these are the models that are tested
league |= {
    "Popular in own topics": rec.TopicPopular(tune_day["started"], item_topic, tune_day["counts"]),
    "Item-item CF, on started": rec.ItemKNN(tune_day["started"]),
    "Item-item CF, on finished": rec.ItemKNN(tune_day["finished"]),
    "User-user CF, on finished": rec.UserKNN(tune_day["finished"]),
    "Oracle": Oracle(),
}
fit_seconds = time.time() - clock

# the accounts every recommender is tested on: enough history to say something, and at least one finished title in the test weeks
rng = np.random.default_rng(SEED)
finished_test = np.diff(exam_weeks["finished"].indptr)
warm = np.flatnonzero((tune_day["n_started"] >= 3) & (finished_test >= 1))
judges = np.sort(rng.choice(warm, 10_000, replace=False))
few = judges[:2_000]  # user-user collaborative filtering is only run on these: its cost is the point


def row_for(model, accounts: np.ndarray, day: dict = tune_day, k: int = K) -> np.ndarray:
    """The row a recommender would show: its k best titles among those the account has not started and that exist."""
    return rec.recommend(model, accounts, k, seen=day["started"], allowed=day["released"])


# one account to follow through the chapter: plenty of history, a clear main topic
history_topics = pd.crosstab(tune_day["log"]["user_id"], item_topic[tune_day["log"]["item_id"]])
candidates = judges[(tune_day["n_started"][judges] >= 25) & (finished_test[judges] >= 4)]
main_share = history_topics.loc[candidates].max(1) / history_topics.loc[candidates].sum(1)
example = int(main_share[(main_share > 0.45) & (main_share < 0.7)].index[0])
example_topics = history_topics.loc[example].sort_values(ascending=False)
example_done = set(exam_weeks["finished"][example].indices)


def show_row(name: str, row: np.ndarray) -> dict:
    return {
        "recommender": name,
        "its first five titles for the example account": "; ".join(
            label[i] + (" ✓" if i in example_done else "") for i in row[:5]
        ),
        "hits in ten": sum(i in example_done for i in row),
    }


example_rows = []

# %% [markdown]
# ### 6.1 · The baseline, a benchmark and the ceiling

# %%
rows = {}  # recommender -> the ten titles it gives each of the 10,000 test accounts
row_today = todays_row(B_END)
rows["Today's row (baseline)"] = np.tile(row_today, (len(judges), 1))
rows["Most popular, not yet started"] = row_for(league["Most popular"], judges)
rows["Popular in own topics"] = row_for(league["Popular in own topics"], judges)
rows["Oracle (ceiling)"] = row_for(league["Oracle"], judges)
at = {int(a): n for n, a in enumerate(judges)}  # position of an account among the test accounts


def measure(name: str, what: str = "finished") -> dict[str, np.ndarray]:
    """Every ranking measure of a recommender's rows, one value per test account, against what the accounts did in the test weeks."""
    return rk.evaluate(rows[name], exam_weeks[what], judges)


hit_share = {name: measure(name)["Hit rate"].mean() for name in rows}
already = (rk.hits(rows["Today's row (baseline)"], tune_day["started"], judges)).mean()
for name in rows:
    example_rows.append(show_row(name, rows[name][at[example]]))

fig, ax = plt.subplots(figsize=(8.6, 2.6))
names = list(rows)
ax.barh(names[::-1], [hit_share[n] for n in names[::-1]], color=[AMBER, BLUE, BLUE, GREY])
for y, name in enumerate(names[::-1]):
    ax.text(hit_share[name] + 0.008, y, f"{hit_share[name]:.0%}", va="center", fontsize=9)
ax.set_xlim(0, max(hit_share.values()) * 1.15)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("test accounts with at least one of the ten titles finished in the test weeks (hit rate)")
ax.set_title("Where the baseline stands")
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "The baseline, a benchmark and a ceiling",
    why="a score means nothing alone. The baseline is what the product does today, and it is the thing to beat. A benchmark is a reference that needs no modelling: "
    "here, the most popular titles within the topics the account already follows, the kind of rule an editor would write. The ceiling is a recommender that reads "
    "the simulator's hidden tastes; it shows how much of the distance a real model covers.",
    good="a baseline measured exactly as the models will be, a benchmark simple enough to be hard to beat by accident, and a ceiling to keep expectations honest.",
    bad="comparing a model with a strawman, or reporting a score without saying what doing nothing would score.",
    here=f"the example account for this chapter has started {int(tune_day['n_started'][example])} titles, {example_topics.iloc[0]} of them on {sim.TOPICS[example_topics.index[0]]}, and finished "
    f"{len(example_done)} new ones in the test weeks. Today's row gives a hit to {hit_share[names[0]]:.0%} of the {len(judges):,} test accounts; one reason is that {already:.0%} of its slots hold a title "
    f"the account has already started. The same popular titles without those reach {hit_share[names[1]]:.0%}, and popular titles within the account's own topics {hit_share[names[2]]:.0%}: "
    f"knowing the topic is worth more than knowing what is famous. The ceiling is {hit_share[names[3]]:.0%}, not 100%: an account finishes a handful of titles in three weeks out of "
    f"thousands it would enjoy, and even a perfect reading of its taste cannot say which ones it will happen to pick.",
    plain=f"today's home page shows a title the person ends up finishing to {hit_share[names[0]]:.0%} of these accounts. A recommender that knew everybody's taste perfectly would manage {hit_share[names[3]]:.0%}. "
    "Every real recommender falls somewhere in between.",
    topics=["benchmark"],
)

# %% [markdown]
# ### 6.2 · Collaborative filtering by neighbours: item-item and user-user

# %%
rows["Item-item CF, on started"] = row_for(league["Item-item CF, on started"], judges)
rows["Item-item CF, on finished"] = row_for(league["Item-item CF, on finished"], judges)
clock = time.time()
few_rows = row_for(league["User-user CF, on finished"], few)
user_seconds = (time.time() - clock) / len(few) * 1_000
clock = time.time()
row_for(league["Item-item CF, on finished"], few)
item_seconds = (time.time() - clock) / len(few) * 1_000
for name in ("Item-item CF, on started", "Item-item CF, on finished"):
    example_rows.append(show_row(name, rows[name][at[example]]))
example_rows.append(
    show_row(
        "User-user CF, on finished",
        (
            few_rows[np.flatnonzero(few == example)[0]]
            if example in few
            else row_for(league["User-user CF, on finished"], np.array([example]))[0]
        ),
    )
)

# what "similar" means under each matrix: the neighbours of one well-known title
python_titles = np.flatnonzero(items["topic"].to_numpy() == "Python")
anchor = int(python_titles[np.argmax(tune_day["counts"][python_titles])])
on_row = np.isin(np.arange(N_ITEMS), world.home.loc[world.home["week"] < B_END // 7, "item_id"].unique())


def neighbours(model, title: int, n: int = 6) -> pd.DataFrame:
    line = model.similarity[title].toarray().ravel()
    best = np.argsort(-line)[:n]
    return pd.DataFrame(
        {
            "neighbour": label[best],
            "topic": items["topic"].to_numpy()[best],
            "level": items["level"].to_numpy()[best],
            "similarity": line[best].round(3),
        }
    )


main_topic = history_topics.reindex(judges).fillna(0).to_numpy().argmax(1)  # the topic each test account has started most


def what_is_shown(name: str) -> tuple[float, float]:
    """Of all the slots a recommender fills: share taken by titles that have been on the home page, and share on the account's main topic."""
    return float(on_row[rows[name]].mean()), float((item_topic[rows[name]] == main_topic[:, None]).mean())


row_started, same_started = what_is_shown("Item-item CF, on started")
row_finished, same_finished = what_is_shown("Item-item CF, on finished")
unfinished = 1 - tune_day["finished"].nnz / tune_day["started"].nnz
few_scores = {
    "User-user CF, on finished": rk.evaluate(few_rows, exam_weeks["finished"], few)["NDCG@K"],
    "Item-item CF, on finished": rk.evaluate(rows["Item-item CF, on finished"][: len(few)], exam_weeks["finished"], few)[
        "NDCG@K"
    ],
}
neighbour_duel = rep.wilcoxon_signed(few_scores["User-user CF, on finished"], few_scores["Item-item CF, on finished"])
started_vs_finished = rep.wilcoxon_signed(
    measure("Item-item CF, on finished")["NDCG@K"], measure("Item-item CF, on started")["NDCG@K"]
)

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.1), gridspec_kw={"wspace": 0.45})
ax = axes[0]
ax.bar(
    ["fed with\nstarted titles", "fed with\nfinished titles"], [row_started, row_finished], color=[AMBER, BLUE], width=0.55
)
for x, v in enumerate([row_started, row_finished]):
    ax.text(x, v + 0.012, f"{v:.0%}", ha="center", fontsize=9)
ax.set_ylim(0, max(row_started, row_finished) * 1.22)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Slots given to titles of the home row")
ax.grid(axis="x", visible=False)
ax = axes[1]
ax.bar(
    ["fed with\nstarted titles", "fed with\nfinished titles"],
    [same_started, same_finished],
    color=[AMBER, BLUE],
    width=0.55,
)
for x, v in enumerate([same_started, same_finished]):
    ax.text(x, v + 0.012, f"{v:.0%}", ha="center", fontsize=9)
ax.set_ylim(0, max(same_started, same_finished) * 1.22)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Slots on the account's main topic")
ax.grid(axis="x", visible=False)
ax = axes[2]
ax.bar(["user-user", "item-item"], [user_seconds, item_seconds], color=[GREY, BLUE], width=0.55)
for x, v in enumerate([user_seconds, item_seconds]):
    ax.text(x, v + max(user_seconds, item_seconds) * 0.02, f"{v:.2f} s", ha="center", fontsize=9)
ax.set_ylim(0, max(user_seconds, item_seconds) * 1.15)
ax.set_ylabel("seconds per 1,000 accounts")
ax.set_title("Time to build the rows")
ax.grid(axis="x", visible=False)
plt.show()
nearest = neighbours(league["Item-item CF, on finished"], anchor)
near_same_topic = int((nearest["topic"] == items["topic"][anchor]).sum())
near_same_level = int((nearest["level"] == items["level"][anchor]).sum())
guide(nearest[["neighbour", "topic", "similarity"]])
explain(
    "Collaborative filtering with neighbours: item-item, user-user, and which matrix to feed them",
    why="collaborative filtering uses nothing but behaviour. Item-item: two titles are similar when the same accounts chose both (the cosine between their columns "
    "of the matrix), and a title is recommended when it is similar to those the account already has. User-user: two accounts are similar when they chose the same "
    "titles, and an account is shown what its nearest neighbours chose. Neither knows what a title is about. Both depend entirely on what the matrix records.",
    good="neighbours that make sense to a person who knows the catalogue, and rows that can be computed for every account in the time available.",
    bad="neighbours that are simply the famous titles: everybody clicked them, so they co-occur with everything.",
    here=f"the table shows the six nearest neighbours of {label[anchor]}, the most started Python title: {near_same_topic} of the six are Python titles and {near_same_level} are of the same level, found "
    f"without reading a word of the catalogue. Which matrix feeds the method matters a great deal. {unfinished:.0%} of the titles an account started were never finished, and many of those are "
    f"clicks on the home row. Fed with started titles, item-item gives {row_started:.0%} of its slots to titles that have been on the home row and {same_started:.0%} to the account's main "
    f"topic; fed with finished titles, {row_finished:.0%} and {same_finished:.0%}. On the test accounts the NDCG goes from {measure('Item-item CF, on started')['NDCG@K'].mean():.3f} to "
    f"{measure('Item-item CF, on finished')['NDCG@K'].mean():.3f} (Wilcoxon signed-rank p {stats.fmt_p(started_vs_finished.p)}, rank-biserial r {started_vs_finished.effect:+.2f}: the second "
    f"version is better on far more accounts than it is worse). Same algorithm, different definition of 'liked it'. User-user and item-item, on {len(few):,} "
    f"accounts and the same matrix, score {few_scores['User-user CF, on finished'].mean():.3f} and {few_scores['Item-item CF, on finished'].mean():.3f} "
    f"(p {stats.fmt_p(neighbour_duel.p)}, r {neighbour_duel.effect:+.2f}): no difference in quality. User-user takes {user_seconds / item_seconds:.0f} times longer per account, because each "
    f"account is compared with all {N_USERS:,} others where item-item compares {N_ITEMS:,} titles once. It is not taken further for that reason.",
    plain="'people who finished this also finished that' works well. 'People who clicked this also clicked that' mostly hands back the titles of the home page. "
    "And comparing titles is far cheaper than comparing people, because there are twenty times fewer of them.",
    topics=["collaborative filtering (user-user and item-item)", "rank-biserial r"],
)


# %% [markdown]
# ### 6.3 · Collaborative filtering by factors: SVD and ALS

# %%
from sklearn.linear_model import LinearRegression

rows["SVD"] = row_for(league["SVD"], judges)
rows["ALS"] = row_for(league["ALS"], judges)
for name in ("SVD", "ALS"):
    example_rows.append(show_row(name, rows[name][at[example]]))

# how many factors: fitted on the fitting period, judged on the tune weeks (the test weeks are not touched)
tune_finished = np.diff(tune_weeks["finished"].indptr)
tuners = np.sort(
    np.random.default_rng(SEED + 1).choice(
        np.flatnonzero((fit_day["n_started"] >= 3) & (tune_finished >= 1)), 4_000, replace=False
    )
)


def on_tune_weeks(model) -> float:
    """NDCG of a recommender fitted on the fitting period, on what 4,000 accounts finished in the tune weeks."""
    return float(
        rk.evaluate(
            rec.recommend(model, tuners, K, seen=fit_day["started"], allowed=fit_day["released"]),
            tune_weeks["finished"],
            tuners,
        )["NDCG@K"].mean()
    )


svd_sizes = {f: on_tune_weeks(rec.SVD(fit_day["finished"], factors=f, seed=SEED)) for f in (2, 4, 8, 16, 32, 64, 128)}
als_sizes, als_seconds = {}, {}
for f in (8, 16, 32):
    clock = time.time()
    als_sizes[f] = on_tune_weeks(rec.ALS(fit_day["finished"], factors=f, iterations=6, seed=SEED))
    als_seconds[f] = time.time() - clock


def same_topic_neighbours(vectors: np.ndarray, n: int = 10) -> float:
    """Of each title's n nearest titles in a space of vectors, the share that are on its topic."""
    unit = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
    closeness = unit @ unit.T
    np.fill_diagonal(closeness, -1.0)
    nearest_ones = np.argpartition(-closeness, n, axis=1)[:, :n]
    return float((item_topic[nearest_ones] == item_topic[:, None]).mean())


by_chance = float(((np.bincount(item_topic) / N_ITEMS) ** 2).sum())
found_topics = {
    "by chance": by_chance,
    "SVD": same_topic_neighbours(league["SVD"].item),
    "ALS": same_topic_neighbours(league["ALS"].item),
}
well_known = tune_day["counts"] >= 30  # titles with enough starts for their vector to mean something
recovered = {
    "titles": LinearRegression()
    .fit(league["ALS"].item[well_known], hidden["item_vector"][well_known])
    .score(league["ALS"].item[well_known], hidden["item_vector"][well_known]),
    "accounts": LinearRegression()
    .fit(league["ALS"].user[judges], hidden["user_vector"][judges])
    .score(league["ALS"].user[judges], hidden["user_vector"][judges]),
}
als_vs_item = rep.wilcoxon_signed(measure("ALS")["NDCG@K"], measure("Item-item CF, on finished")["NDCG@K"])
als_vs_svd = rep.wilcoxon_signed(measure("ALS")["NDCG@K"], measure("SVD")["NDCG@K"])

fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.2), gridspec_kw={"wspace": 0.42})
ax = axes[0]
ax.plot(range(len(svd_sizes)), list(svd_sizes.values()), marker="o", color=BLUE, label="SVD")
ax.plot([list(svd_sizes).index(f) for f in als_sizes], list(als_sizes.values()), marker="s", color=ORANGE, label="ALS")
ax.set_xticks(range(len(svd_sizes)), [str(f) for f in svd_sizes])
ax.set_xlabel("numbers per account and per title (factors)")
ax.set_ylabel("NDCG on the tune weeks")
ax.set_title("How many factors")
ax.legend(fontsize=8)
ax = axes[1]
ax.plot(range(1, len(fitted["ALS"].loss) + 1), fitted["ALS"].loss, marker="o", color=ORANGE)
ax.set_xlabel("iteration (one pass over accounts, one over titles)")
ax.set_ylabel("loss per cell of the matrix")
ax.set_title("ALS settles in a few passes")
ax = axes[2]
ax.bar(list(found_topics), list(found_topics.values()), color=[GREY, BLUE, ORANGE], width=0.55)
for x, v in enumerate(found_topics.values()):
    ax.text(x, v + 0.008, f"{v:.0%}", ha="center", fontsize=9)
ax.set_ylim(0, max(found_topics.values()) * 1.2)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Nearest 10 titles on the same topic")
ax.grid(axis="x", visible=False)
plt.show()
best_svd = max(svd_sizes, key=svd_sizes.get)
loss_path = np.array(fitted["ALS"].loss)
settled = int(np.argmax(-np.diff(loss_path) / loss_path[:-1] < 0.01)) + 2  # first pass whose improvement is under 1%
explain(
    "Matrix factorisation: SVD and ALS",
    why="the matrix of accounts and titles is enormous and almost empty. Factorisation assumes that underneath it is simple: an account can be described by a few "
    "numbers (how much it cares for a handful of hidden themes), a title by the same few numbers, and the score of a title for an account is the product of the two. "
    "SVD finds those numbers with linear algebra, reading every empty cell as a zero. ALS, alternating least squares, was designed for behaviour data: an empty cell is a "
    "weak 'no', a finished title a strong 'yes', and the fit alternates between two easy problems. With the titles fixed, the best numbers for each account solve a small "
    "linear system; with the accounts fixed, the same holds for each title.",
    good="a loss that falls and flattens in a few iterations, quality on held-out weeks that rises with the number of factors and then stops, and titles that end up near "
    "others of their topic although the model was never told what a topic is.",
    bad="more factors than the data supports: the model starts to memorise single accounts and its quality on held-out weeks falls.",
    here=f"left: SVD improves up to {best_svd} factors ({svd_sizes[best_svd]:.3f}) and gets worse beyond ({svd_sizes[128]:.3f} with 128), so {best_svd} are used. ALS with 16 factors scores {als_sizes[16]:.3f} and with 32, "
    f"{als_sizes[32]:.3f}, for a fit that takes {als_seconds[32] / als_seconds[16]:.1f} times longer: 16 are kept. Centre: from pass {settled} on, the loss of ALS moves by less than 1% a pass. Right: "
    f"{found_topics['ALS']:.0%} of a title's ten nearest titles in the space of ALS are on its topic, against {by_chance:.0%} by chance; behaviour alone found much of what the catalogue says. The simulator "
    f"makes a stricter check possible: the vectors of ALS explain {recovered['titles']:.0%} of the hidden vectors that generate tastes for titles and {recovered['accounts']:.0%} for the test accounts. "
    f"On the test weeks the NDCG is {measure('ALS')['NDCG@K'].mean():.3f} for ALS, {measure('SVD')['NDCG@K'].mean():.3f} for SVD and {measure('Item-item CF, on finished')['NDCG@K'].mean():.3f} for item-item "
    f"(ALS against item-item: p {stats.fmt_p(als_vs_item.p)}, r {als_vs_item.effect:+.2f}; ALS against SVD: p {stats.fmt_p(als_vs_svd.p)}, r {als_vs_svd.effect:+.2f}).",
    plain="instead of comparing titles one pair at a time, the model learns a short description of every person and every course, in numbers it invents itself. Those "
    "numbers turn out to mean something: courses on the same subject end up close together.",
    topics=["matrix factorisation (ALS/SVD)"],
)

# %% [markdown]
# ### 6.4 · Content-based: what the catalogue says about a title

# %%
rows["Content"] = row_for(league["Content"], judges)
example_rows.append(show_row("Content", rows["Content"][at[example]]))
profile = pd.Series(league["Content"].profile[example], index=content_names).sort_values(ascending=False).head(6)

# two places where behaviour has nothing to say: accounts with no history, and titles nobody has started yet
existed = everyone["signup_day"].to_numpy() < B_END
cold = np.flatnonzero(
    (tune_day["n_started"] == 0) & existed & (finished_test >= 1)
)  # nothing started before the test weeks, something finished in them
cold_rows = {
    "Today's row": np.tile(row_today, (len(cold), 1)),
    "ALS": row_for(league["ALS"], cold),
    "Content, from the sign-up form": row_for(league["Content"], cold),
}
cold_ndcg = {name: float(rk.evaluate(r, exam_weeks["finished"], cold)["NDCG@K"].mean()) for name, r in cold_rows.items()}
warm_ndcg = {name: float(measure(name)["NDCG@K"].mean()) for name in ("Most popular, not yet started", "Content", "ALS")}
released_on = items["release_day"].to_numpy()
new_titles = (released_on >= B_END - 28) & (released_on < B_END)
new_share = {name: float(new_titles[rows[name]].mean()) for name in ("ALS", "Content", "Oracle (ceiling)")}
new_in_test = float(new_titles[exam_weeks["finished"][judges].indices].mean())
sameness = {name: float(rk.diversity(rows[name], X_content).mean()) for name in ("Content", "ALS")}
per_topic = int(round(N_ITEMS / len(sim.TOPICS), -1))
liked = {
    name: float(taste.affinity(judges, rows[name]).mean())
    for name in ("Most popular, not yet started", "Content", "ALS", "Oracle (ceiling)")
}

fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.2), gridspec_kw={"wspace": 0.5})
ax = axes[0]
ax.barh(list(warm_ndcg)[::-1], list(warm_ndcg.values())[::-1], color=[ORANGE, GREEN, GREY])
for y, v in enumerate(list(warm_ndcg.values())[::-1]):
    ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=9)
ax.set_yticks(range(3), ["ALS", "Content", "Most popular"])
ax.set_xlim(0, max(warm_ndcg.values()) * 1.2)
ax.set_xlabel("NDCG, test weeks")
ax.set_title("Accounts with history")
ax.grid(axis="y", visible=False)
ax = axes[1]
ax.barh(list(cold_ndcg)[::-1], list(cold_ndcg.values())[::-1], color=[GREEN, ORANGE, AMBER])
for y, v in enumerate(list(cold_ndcg.values())[::-1]):
    ax.text(v + 0.002, y, f"{v:.3f}", va="center", fontsize=9)
ax.set_yticks(range(3), ["Content", "ALS", "Today's row"])
ax.set_xlim(0, max(cold_ndcg.values()) * 1.25)
ax.set_xlabel("NDCG, test weeks")
ax.set_title("Accounts with no history")
ax.grid(axis="y", visible=False)
ax = axes[2]
ax.bar(list(new_share), list(new_share.values()), color=[ORANGE, GREEN, GREY], width=0.55)
for x, v in enumerate(new_share.values()):
    ax.text(x, v + 0.0006, f"{v:.1%}", ha="center", fontsize=9)
ax.set_xticks(range(3), ["ALS", "Content", "Oracle"])
ax.set_ylim(0, max(new_share.values()) * 1.25)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
ax.set_title("Slots given to this month's releases")
ax.grid(axis="x", visible=False)
plt.show()
guide(profile.round(2).rename_axis("what the catalogue says").reset_index(name="weight in the example account's profile"))
explain(
    "Content-based recommendation: strong where behaviour is silent, weak everywhere else",
    why="a content-based recommender describes every title with what the catalogue says about it (topic, area, level, format, length) and every account with the "
    "average description of the titles it started, plus the interests it declared when it signed up. It recommends the titles whose description is closest to the "
    "account's. It needs nobody else's behaviour, so it can place a title released yesterday and serve an account that has done nothing yet.",
    good="rows that are clearly about what the account cares for, and something sensible to show on day one.",
    bad="ten near-copies of what the account already did. The catalogue says what a title is about; it does not say whether the title is any good.",
    here=f"the table is the profile of the example account: its history, summarised in catalogue terms. For accounts with history, content alone is the weakest recommender so far: NDCG "
    f"{warm_ndcg['Content']:.3f}, below even the most popular titles ({warm_ndcg['Most popular, not yet started']:.3f}) and far from ALS ({warm_ndcg['ALS']:.3f}). The reason is visible in the rows: "
    f"their diversity is {sameness['Content']:.2f} on a scale where 0 is ten titles with an identical description (ALS: {sameness['ALS']:.2f}), and among the {per_topic} or so titles of a topic it cannot tell the one "
    f"people finish from the one nobody opens. The hidden tastes agree that it is on the right subject, though: the accounts' true affinity for its titles averages {liked['Content']:.2f}, against "
    f"{liked['Most popular, not yet started']:.2f} for the popular ones and {liked['ALS']:.2f} for ALS. For the {len(cold):,} accounts with no history, ALS has nothing to offer (NDCG {cold_ndcg['ALS']:.3f}: all its scores "
    f"are zero), and content built from the sign-up form reaches {cold_ndcg['Content, from the sign-up form']:.3f}, still below today's popular row ({cold_ndcg[chr(84) + 'oday' + chr(39) + 's row']:.3f}). And the "
    f"{int(new_titles.sum())} titles released in the last four weeks make up {new_in_test:.1%} of what test accounts finished: content gives them {new_share['Content']:.1%} of its slots, ALS {new_share['ALS']:.2%}. "
    "Content is therefore not a recommender to ship alone. It is the ingredient that knows about new titles and new accounts, and the next section mixes it with what it lacks.",
    plain=f"knowing that a course is about Python is not enough to recommend it: there are about {per_topic} of them. But it is the only thing known about a course released yesterday, "
    "or about a person who has just signed up and ticked 'Python' on the form.",
    topics=["content-based recommendation"],
)

# %% [markdown]
# ### 6.5 · Hybrid: behaviour where there is some, content and popularity where there is none

# %%
INGREDIENTS = ["ALS", "SVD", "Content", "Most popular"]
existed_then = everyone["signup_day"].to_numpy() < A_END
light = np.flatnonzero(
    (fit_day["n_started"] <= 2) & existed_then & (tune_finished >= 1)
)  # two titles started at most on the day of the fit
pools = {
    "with history (3 titles or more)": tuners[:2_500],
    "with little or none (0 to 2)": np.sort(np.random.default_rng(SEED + 2).choice(light, 2_500, replace=False)),
}


def mixer(accounts: np.ndarray):
    """A function that scores any mix of the four ingredients for these accounts on the tune weeks (models as fitted on the fitting period)."""
    parts = {name: rec.standardise(fitted[name].scores(accounts)) for name in INGREDIENTS}
    taken = fit_day["started"][accounts]
    row_of, col_of = np.repeat(np.arange(len(accounts)), np.diff(taken.indptr)), taken.indices

    def ndcg(weights: dict) -> float:
        total = sum(w * parts[name] for name, w in weights.items() if w)
        total = total.copy()
        total[:, ~fit_day["released"]] = -np.inf
        total[row_of, col_of] = -np.inf
        return float(rk.evaluate(rec.top_k(total, K), tune_weeks["finished"], accounts)["NDCG@K"].mean())

    return ndcg


warm_mix, cold_mix = mixer(pools["with history (3 titles or more)"]), mixer(pools["with little or none (0 to 2)"])
warm_grid = pd.DataFrame(
    [
        {"ALS": a, "Content": c, "NDCG": warm_mix({"SVD": 1.0, "ALS": a, "Content": c})}
        for a in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
        for c in (0.0, 0.3, 1.0)
    ]
)
als_alone = warm_mix({"ALS": 1.0})
cold_grid = pd.DataFrame(
    [
        {"Content": c, "Most popular": q, "NDCG": cold_mix({"SVD": 1.0, "ALS": 2.0, "Content": c, "Most popular": q})}
        for c in (0.0, 2.0, 4.0, 8.0, 16.0)
        for q in (0.0, 4.0, 8.0, 16.0, 32.0)
    ]
)
TOLERANCE = 0.002  # mixes this close in NDCG are treated as equal, and the one with fewer ingredients is taken


def simplest_near_best(grid: pd.DataFrame, columns: list[str]) -> dict:
    near = grid[grid["NDCG"] >= grid["NDCG"].max() - TOLERANCE].copy()
    near["ingredients"] = (near[columns] > 0).sum(1)
    return near.sort_values(["ingredients", "NDCG"], ascending=[True, False]).iloc[0][columns + ["NDCG"]].to_dict()


warm_pick, cold_pick = simplest_near_best(warm_grid, ["ALS", "Content"]), simplest_near_best(
    cold_grid, ["Content", "Most popular"]
)
WARM_WEIGHTS = {"SVD": 1.0, "ALS": warm_pick["ALS"], "Content": warm_pick["Content"]}
COLD_WEIGHTS = {"SVD": 1.0, "ALS": 2.0, "Content": cold_pick["Content"], "Most popular": cold_pick["Most popular"]}
COLD_BELOW = 3


def hybrid_of(models: dict, day: dict) -> rec.Hybrid:
    return rec.Hybrid(
        {name: models[name] for name in INGREDIENTS}, WARM_WEIGHTS, COLD_WEIGHTS, day["n_started"], cold_below=COLD_BELOW
    )


# the three options side by side, by how much history an account has (tune weeks, models of the fitting period)
by_history = []
for band, (low, high) in {
    "none": (0, 0),
    "1 or 2": (1, 2),
    "3 to 5": (3, 5),
    "6 to 10": (6, 10),
    "11 or more": (11, 10**6),
}.items():
    pool = np.flatnonzero(
        (fit_day["n_started"] >= low) & (fit_day["n_started"] <= high) & existed_then & (tune_finished >= 1)
    )
    sample = np.sort(np.random.default_rng(SEED + 3).choice(pool, min(1_500, len(pool)), replace=False))
    score = mixer(sample)
    by_history.append(
        {
            "titles started before": band,
            "accounts like this": len(pool),
            "Factors only (ALS + SVD)": score({"SVD": 1.0, "ALS": WARM_WEIGHTS["ALS"]}),
            "Content + popularity": score(
                {"Content": COLD_WEIGHTS["Content"], "Most popular": COLD_WEIGHTS["Most popular"]}
            ),
            "Hybrid": score(WARM_WEIGHTS if low >= COLD_BELOW else COLD_WEIGHTS),
        }
    )
by_history = pd.DataFrame(by_history).set_index("titles started before")

league["Hybrid"] = hybrid_of(league, tune_day)
rows["Hybrid"] = row_for(league["Hybrid"], judges)
example_rows.append(show_row("Hybrid", rows["Hybrid"][at[example]]))
hybrid_vs_als = rep.wilcoxon_signed(measure("Hybrid")["NDCG@K"], measure("ALS")["NDCG@K"])
cold_hybrid = float(rk.evaluate(row_for(league["Hybrid"], cold), exam_weeks["finished"], cold)["NDCG@K"].mean())

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.3), gridspec_kw={"wspace": 0.4})
ax = axes[0]
for c, colour in zip((0.0, 0.3, 1.0), (BLUE, GREEN, GREY)):
    part = warm_grid[warm_grid["Content"] == c]
    ax.plot(range(len(part)), part["NDCG"], marker="o", color=colour, label=f"content weight {c:g}")
ax.set_xticks(range(7), ["0", "0.5", "1", "2", "4", "8", "16"])
ax.set_xlabel("weight of ALS (SVD = 1)")
ax.set_ylabel("NDCG on the tune weeks")
ax.set_title("Accounts with history")
ax.legend(fontsize=8)
ax = axes[1]
for c, colour in zip((0.0, 2.0, 4.0, 8.0, 16.0), (GREY, GREEN, BLUE, ORANGE, PINK)):
    part = cold_grid[cold_grid["Content"] == c]
    ax.plot(range(len(part)), part["NDCG"], marker="o", color=colour, label=f"content weight {c:g}")
ax.set_xticks(range(5), ["0", "4", "8", "16", "32"])
ax.set_xlabel("weight of popularity (ALS = 2, SVD = 1)")
ax.set_title("Accounts with 0 to 2 titles")
ax.legend(fontsize=8)
ax = axes[2]
for name, colour in (("Factors only (ALS + SVD)", ORANGE), ("Content + popularity", GREEN), ("Hybrid", BLUE)):
    ax.plot(
        range(len(by_history)), by_history[name], marker="o", color=colour, label=name, lw=2.4 if name == "Hybrid" else 1.4
    )
ax.set_xticks(range(len(by_history)), by_history.index, fontsize=8)
ax.set_xlabel("titles the account had started")
ax.set_title("Who needs which ingredient")
ax.legend(fontsize=8)
plt.show()
guide(
    by_history.assign(**{"accounts like this": by_history["accounts like this"].map("{:,}".format)}).round(3).reset_index()
)
explain(
    "A hybrid: mix the recommenders, with weights that depend on how much is known about the account",
    why="each recommender so far fails somewhere. The factor models know nothing about an account without history or a title without starts; content knows the subject "
    "and not the quality; popularity knows the quality and not the person. A hybrid puts their scores on a common scale and adds them with weights. The weights are "
    "chosen on the tune weeks, with models fitted before them, so the test weeks stay untouched.",
    good="a mix that is at least as good as its best ingredient for every kind of account, with weights that were measured and not guessed.",
    bad="weights tuned on the weeks used for the final comparison, or a mix that adds ingredients which change nothing.",
    here=f"left: for accounts with history, two factor models together beat either alone (ALS weight {WARM_WEIGHTS['ALS']:g} against SVD 1: {warm_pick['NDCG']:.3f}; SVD alone "
    f"{warm_grid.query('ALS == 0 and Content == 0')['NDCG'].iloc[0]:.3f}, ALS alone {als_alone:.3f}), and content does not help: with weight 0.3 its line sits on the line without it, and with weight 1 it is lower. "
    f"With the rule 'among mixes within {TOLERANCE} of the best, take the one with fewest ingredients', content gets weight {WARM_WEIGHTS['Content']:g} there. Centre: for accounts with at most two titles, content and popularity are worth a lot: "
    f"{cold_grid.query('Content == 0 and `Most popular` == 0')['NDCG'].iloc[0]:.3f} without them, {cold_pick['NDCG']:.3f} with weights {COLD_WEIGHTS['Content']:g} and {COLD_WEIGHTS['Most popular']:g}. Right: the same "
    f"story by amount of history. With none, the factor models score {by_history.loc['none', 'Factors only (ALS + SVD)']:.3f} and content plus popularity {by_history.loc['none', 'Content + popularity']:.3f}; from three titles on, "
    f"behaviour is enough. The hybrid follows the better line at both ends. On the test weeks it scores {measure('Hybrid')['NDCG@K'].mean():.3f} for the accounts with history (ALS alone: {measure('ALS')['NDCG@K'].mean():.3f}; "
    f"p {stats.fmt_p(hybrid_vs_als.p)}, r {hybrid_vs_als.effect:+.2f}) and {cold_hybrid:.3f} for the {len(cold):,} accounts with none, where today's row scores {cold_ndcg[chr(84) + 'oday' + chr(39) + 's row']:.3f} and ALS {cold_ndcg['ALS']:.3f}.",
    plain="use what people did when there is enough of it. For somebody new, use what they said they like and what is popular. The switch happens at about three courses.",
    topics=["hybrid recommender"],
)

# %% [markdown]
# ### 6.6 · Learning to rank: a second model that reorders the candidates (LambdaMART)

# %%
PER_MODEL = 30  # each ingredient proposes its 30 best titles per account
generators_then = {name: fitted[name] for name in INGREDIENTS}  # stage one as it stood on the day of the fit
generators_now = {name: league[name] for name in INGREDIENTS}  # the same four, refitted for the test
learners = np.sort(
    np.random.default_rng(SEED + 4).choice(np.flatnonzero((tune_finished >= 1) & existed_then), 9_000, replace=False)
)
known_then = rnk.context(log, items, everyone, N_USERS, A_END)  # summaries of the log before the tune weeks: the features
known_now = rnk.context(log, items, everyone, N_USERS, B_END)

clock = time.time()
rank_X, rank_account, rank_title = rnk.table(
    generators_then, known_then, learners, fit_day["started"], PER_MODEL, fit_day["released"]
)
rank_y = rnk.labels(
    rank_account, rank_title, tune_weeks["started"], tune_weeks["finished"]
)  # what happened next: 2 finished, 1 started, 0 neither
FEATURES = rnk.feature_names(generators_then)
booster, rank_info = rnk.fit(rank_X, rank_y, rank_account, FEATURES, seed=SEED)
rank_seconds = time.time() - clock
candidate_recall = float((rank_y == 2).sum() / tune_weeks["finished"][learners].nnz)
importance = pd.Series(booster.feature_importance("gain"), index=FEATURES)
importance = (importance / importance.sum()).sort_values()
top_score = importance[importance.index.str.startswith("score of")].idxmax()
top_fact = importance[~importance.index.str.startswith("score of")].idxmax()

league["LambdaMART"] = rnk.Ranker(booster, generators_now, known_now, tune_day["started"], PER_MODEL, tune_day["released"])
rows["LambdaMART"] = row_for(league["LambdaMART"], judges)
example_rows.append(show_row("LambdaMART", rows["LambdaMART"][at[example]]))
ranker_vs_hybrid = rep.wilcoxon_signed(measure("LambdaMART")["NDCG@K"], measure("Hybrid")["NDCG@K"])
cold_ranker = float(rk.evaluate(row_for(league["LambdaMART"], cold), exam_weeks["finished"], cold)["NDCG@K"].mean())
show_source(rnk.fit)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.6), gridspec_kw={"wspace": 0.75, "width_ratios": [1, 1.15]})
ax = axes[0]
ax.plot(range(1, len(rank_info["ndcg"]) + 1), rank_info["ndcg"], color=BLUE)
ax.axvline(rank_info["best"], color=GREY, ls="--", lw=1)
ax.text(
    rank_info["best"] + 2,
    min(rank_info["ndcg"]) + 0.002,
    f"stops improving at {rank_info['best']} trees",
    fontsize=8,
    color=INK,
)
ax.set_xlabel("trees")
ax.set_ylabel("NDCG@10, held-out accounts")
ax.set_title("Learning curve of the ranker")
ax = axes[1]
ax.barh(
    importance.index,
    importance.values,
    color=[
        BLUE if name.startswith("score of") else GREEN if name.startswith("title") else ORANGE for name in importance.index
    ],
)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("share of the total gain")
ax.set_title("What the ranker looks at")
ax.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GREEN, ORANGE)],
    labels=["scores from stage one", "facts about the title", "the account and the match"],
    fontsize=8,
    loc="lower right",
)
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "Learning to rank with LambdaMART: two stages",
    why="the hybrid adds scores with fixed weights. Learning to rank lets a model decide how to combine them, and gives it more to look at. It works in two stages. "
    "Stage one is cheap and wide: each ingredient proposes its best titles, and their union is the list of candidates. Stage two is a model that sees one row per "
    "(account, candidate) with the ingredients' scores, facts about the title (how often it is finished, how recent it is), about the account and about their "
    "match, and learns to put first the candidates that accounts went on to finish. LambdaMART is gradient boosting with a loss made for ranking: for every pair of "
    "candidates in the wrong order, the push to swap them is proportional to how much NDCG the swap would gain, so mistakes at the top of the list count most.",
    good="features dated before the outcomes they predict, a learning curve that rises and flattens on accounts the model did not train on, and a real gain over the best ingredient.",
    bad="features computed with the weeks the labels come from (leakage), or a ranker that is only asked to reorder a candidate list that does not contain the right titles.",
    here=f"stage one gives {len(rank_account) / len(learners):.0f} candidates per account, and they contain {candidate_recall:.0%} of the titles those accounts finished in the tune weeks: that is the ceiling for stage two. "
    f"The training table has {len(rank_y):,} rows from {len(learners):,} accounts, {int((rank_y == 2).sum()):,} of them finished and {int((rank_y == 1).sum()):,} started only; the features are summaries of the log before day "
    f"{A_END}, the labels what happened from day {A_END} to {B_END - 1}. One account in five is held out to decide when to stop: the curve flattens at {rank_info['best']} trees. Building the table and fitting took {rank_seconds:.0f} seconds. "
    f"The score of {top_score.split('score of ')[1]} carries {importance[top_score]:.0%} of the gain. The most used feature that is not a recommender's opinion is a fact about the title, "
    f"'{top_fact.split(': ')[1]}', with {importance[top_fact]:.0%}. On the test weeks the ranker scores an NDCG of {measure('LambdaMART')['NDCG@K'].mean():.3f}, the hybrid {measure('Hybrid')['NDCG@K'].mean():.3f} "
    f"(p {stats.fmt_p(ranker_vs_hybrid.p)}, r {ranker_vs_hybrid.effect:+.2f}); for the accounts with no history, {cold_ranker:.3f} against {cold_hybrid:.3f}. It is the best recommender so far by this measure. "
    "What it learned deserves a second look, and chapter 7 takes it: it was trained on what accounts finished while the home page pushed popular titles.",
    plain="first gather a hundred reasonable candidates from the simpler recommenders, then let a second model, which knows more about each course and each person, decide the order of the first ten.",
    topics=["learning to rank (LambdaMART)"],
)
seen_by_all = pd.DataFrame(example_rows)
guide(seen_by_all)
most_hits = seen_by_all.sort_values("hits in ten", ascending=False, kind="stable").iloc[0]
say(
    f"**The example account, seen by every recommender.** It had started {int(tune_day['n_started'][example])} titles, {example_topics.iloc[0]} of them on {sim.TOPICS[example_topics.index[0]]}, and went on to finish "
    f"{len(example_done)} new ones in the test weeks; a tick marks them. Today's row holds {int(seen_by_all['hits in ten'].iloc[0])} of those, and the most any row holds is {int(most_hits['hits in ten'])} "
    f"({most_hits['recommender']}). The personalised rows are about the account's subject; where they differ is in which titles of that subject they put first. One account proves nothing, which is why "
    f"chapter 7 measures all {len(judges):,}."
)


# %% [markdown]
# ## 7 · Offline evaluation: reading a ranked list, and how far the reading can be trusted
#
# Chapter 6 compared recommenders with one number, the NDCG. This chapter opens that number up. It first works
# every ranking measure by hand on one account, then puts all the recommenders in one table, looks at two
# qualities that accuracy does not see (how much of the catalogue is used and how varied a row is), and ends with
# the question that decides what goes into the experiment: what can a score computed on old logs not tell?

# %%
chapter("7 · Offline evaluation: reading a ranked list, and how far the reading can be trusted")
# one account whose hybrid row has two hits, the first of them not in slot 1: enough to make every measure differ
hybrid_hits = rk.hits(rows["Hybrid"], exam_weeks["finished"], judges)
n_finished = np.diff(exam_weeks["finished"][judges].indptr)
worked = int(np.flatnonzero((hybrid_hits.sum(1) == 2) & ~hybrid_hits[:, 0] & (n_finished == 4))[0])
worked_hits = hybrid_hits[worked]
slots = np.arange(1, K + 1)
discount = 1 / np.log2(slots + 1)
worked_table = pd.DataFrame(
    {
        "slot": slots,
        "title": label[rows["Hybrid"][worked]],
        "finished in the test weeks": np.where(worked_hits, "yes", ""),
        "hits so far / slot": [f"{worked_hits[:k].sum()}/{k}" if worked_hits[k - 1] else "" for k in slots],
        "weight of the slot, 1 / log2(slot + 1)": discount.round(3),
    }
)
guide(worked_table)
first_hit = int(np.argmax(worked_hits)) + 1
by_hand = {
    "Precision@K": worked_hits.sum() / K,
    "Recall@K": worked_hits.sum() / n_finished[worked],
    "Hit rate": float(worked_hits.any()),
    "MRR": 1 / first_hit,
    "MAP@K": sum(worked_hits[:k].sum() / k for k in slots if worked_hits[k - 1]) / min(n_finished[worked], K),
    "NDCG@K": (worked_hits * discount).sum() / discount[: min(n_finished[worked], K)].sum(),
}
from_kit = {name: float(values[worked]) for name, values in measure("Hybrid").items()}
hit_slots = [int(k) for k in slots[worked_hits]]
explain(
    "Counting hits: Precision@K, Recall@K and hit rate",
    why="a recommender returns K titles, here ten. A hit is a title the account went on to finish in the test weeks. The three simplest measures count hits and "
    "ignore their position. Precision@K: of the ten slots, the share that were hits; it asks 'how much of the row was useful?'. Recall@K: of everything the "
    "account finished, the share that was in the row; it asks 'how much of what they wanted did we show?'. Hit rate: did the row contain at least one hit, yes or "
    "no; averaged over accounts it is the share of people for whom the row was not wasted.",
    good="there is no universal threshold: an account finishes a few titles in three weeks out of thousands available, so even the ceiling of chapter 6 has a "
    f"precision of {measure('Oracle (ceiling)')['Precision@K'].mean():.0%}. A good value is one clearly above the baseline and near the ceiling.",
    bad="reading a precision of 13% as 'wrong 87% of the time'. Most of the other slots hold titles the account would have liked and did not get to in three weeks.",
    here=f"the table is the hybrid's row for one test account that finished {n_finished[worked]} titles in the test weeks. Two of them are in the row, in slots {hit_slots[0]} and {hit_slots[1]}. "
    f"Precision@10 = 2/10 = {by_hand['Precision@K']:.2f}. Recall@10 = 2/{n_finished[worked]} = {by_hand['Recall@K']:.2f}. Hit rate = {by_hand['Hit rate']:.0f}. Over the {len(judges):,} test accounts the hybrid averages "
    f"{measure('Hybrid')['Precision@K'].mean():.3f}, {measure('Hybrid')['Recall@K'].mean():.3f} and {measure('Hybrid')['Hit rate'].mean():.3f}; today's row, "
    f"{measure(names[0])['Precision@K'].mean():.3f}, {measure(names[0])['Recall@K'].mean():.3f} and {measure(names[0])['Hit rate'].mean():.3f}.",
    plain="precision: how much of what we showed was right. Recall: how much of what was right we showed. Hit rate: for how many people there was at least one good suggestion.",
    topics=["Precision@K (ranking)", "Recall@K (ranking)", "hit rate"],
)
reversed_ndcg = (worked_hits[::-1] * discount).sum() / discount[: min(n_finished[worked], K)].sum()

fig, ax = plt.subplots(figsize=(8.8, 2.9))
ax.bar(slots, discount, color=[BLUE if h else GREY for h in worked_hits], width=0.7)
for k in hit_slots:
    ax.text(k, discount[k - 1] + 0.02, "hit", ha="center", fontsize=9, color=INK)
ax.set_xticks(slots)
ax.set_xlabel("slot in the row")
ax.set_ylabel("what a hit is worth in the NDCG")
ax.set_title("A hit counts less the further down the row it sits")
ax.grid(axis="x", visible=False)
plt.show()
explain(
    "Order matters: MRR, MAP and NDCG",
    why="people look at the first slots far more than the last, so a hit in slot 1 is worth more than one in slot 10. Three measures take the order into account. The reciprocal "
    "rank is 1 divided by the slot of the FIRST hit; its mean over accounts is the MRR, which asks 'how far does someone have to look for the first good title?'. The average "
    "precision takes the precision measured at each hit and averages them; its mean over accounts is the MAP, which rewards putting ALL the hits early. The NDCG gives each "
    "slot a weight that shrinks with its position (the bars), adds the weights of the hits, and divides by the best total the account could have had: it lies between 0 and 1.",
    good="a value close to the ceiling's. For the NDCG, 1 would mean every title the account finished sat at the very top of the row.",
    bad="two rows with the same hits and opposite order getting the same score: that is what precision does, and why it is not enough.",
    here=f"same account. The first hit is in slot {first_hit}, so the reciprocal rank is 1/{first_hit} = {by_hand['MRR']:.2f}. The precision at the two hits is 1/{hit_slots[0]} and 2/{hit_slots[1]}; their sum divided by the "
    f"{min(n_finished[worked], K)} titles that could have been hits gives an average precision of {by_hand['MAP@K']:.3f}. The two blue bars add up to {(worked_hits * discount).sum():.3f}; the best possible, "
    f"{min(n_finished[worked], K)} hits in the first slots, is {discount[: min(n_finished[worked], K)].sum():.3f}; the NDCG is {by_hand['NDCG@K']:.3f}. The same row read from the bottom up has the same precision and "
    f"an NDCG of {reversed_ndcg:.3f}. The functions of the kit return the same six numbers as this hand calculation (a test at the end checks it). From here on the NDCG is the headline "
    "measure: it uses the order, it is comparable across accounts that finished different numbers of titles, and it is what the ranker of 6.6 was trained to raise.",
    plain="it is not only whether a good suggestion was in the row, but how soon. MRR looks at the first good one, MAP at all of them, and NDCG gives every position a weight and scores the row out of the best it could have been.",
    topics=["MRR (mean reciprocal rank)", "MAP (mean average precision)", "NDCG"],
)

# %% [markdown]
# ### 7.1 · The league table

# %%
LEAGUE = [
    "Today's row (baseline)",
    "Most popular, not yet started",
    "Popular in own topics",
    "Item-item CF, on started",
    "Item-item CF, on finished",
    "Content",
    "SVD",
    "ALS",
    "Hybrid",
    "LambdaMART",
    "Oracle (ceiling)",
]
scores = {name: measure(name) for name in LEAGUE}
table = pd.DataFrame({name: {metric: float(values.mean()) for metric, values in scores[name].items()} for name in LEAGUE}).T
table["Coverage"] = [rk.coverage(rows[name], N_ITEMS) for name in LEAGUE]
table["Diversity"] = [float(rk.diversity(rows[name], X_content).mean()) for name in LEAGUE]
half_width = {
    name: 1.96 * scores[name]["NDCG@K"].std(ddof=1) / np.sqrt(len(judges)) for name in LEAGUE
}  # 95% interval of a mean of 10,000 accounts
ndcg_ci = {
    name: (table.loc[name, "NDCG@K"] - half_width[name], table.loc[name, "NDCG@K"] + half_width[name]) for name in LEAGUE
}
ranked = table["NDCG@K"].drop("Oracle (ceiling)").sort_values(ascending=False)
duels = []
for better, worse in zip(ranked.index[:-1], ranked.index[1:]):  # each recommender against the one just below it
    duel = rep.wilcoxon_signed(scores[better]["NDCG@K"], scores[worse]["NDCG@K"])
    won = float((scores[better]["NDCG@K"] > scores[worse]["NDCG@K"]).mean())
    lost = float((scores[better]["NDCG@K"] < scores[worse]["NDCG@K"]).mean())
    duels.append(
        {
            "recommender": better,
            "against": worse,
            "difference in NDCG": table.loc[better, "NDCG@K"] - table.loc[worse, "NDCG@K"],
            "accounts where it is better": won,
            "worse": lost,
            "p": duel.p,
            "rank-biserial r": duel.effect,
        }
    )
duels = pd.DataFrame(duels)
duels["p, Holm"] = ex.adjust(duels["p"].to_numpy(), "holm")

fig, ax = plt.subplots(figsize=(9.6, 4.0))
order = table["NDCG@K"].sort_values().index
colour_of = {"Today's row (baseline)": AMBER, "Oracle (ceiling)": GREY}
ax.barh(
    range(len(order)),
    table.loc[order, "NDCG@K"],
    color=[colour_of.get(name, BLUE) for name in order],
    xerr=[[table.loc[n, "NDCG@K"] - ndcg_ci[n][0] for n in order], [ndcg_ci[n][1] - table.loc[n, "NDCG@K"] for n in order]],
    error_kw={"lw": 1, "ecolor": INK},
)
for y, name in enumerate(order):
    ax.text(ndcg_ci[name][1] + 0.004, y, f"{table.loc[name, 'NDCG@K']:.3f}", va="center", fontsize=9)
ax.set_yticks(range(len(order)), order)
ax.set_xlim(0, table["NDCG@K"].max() * 1.14)
ax.set_xlabel(f"NDCG@10 on what {len(judges):,} accounts finished in the three test weeks (line: 95% interval)")
ax.set_title("Every recommender on the same accounts and the same weeks")
ax.grid(axis="y", visible=False)
plt.show()
guide(table.drop(columns=["Coverage", "Diversity"]).round(3).reset_index(names="recommender"))
guide(
    duels.assign(
        **{
            "difference in NDCG": duels["difference in NDCG"].map("{:+.3f}".format),
            "accounts where it is better": duels["accounts where it is better"].map("{:.0%}".format),
            "worse": duels["worse"].map("{:.0%}".format),
            "p": duels["p"].map(stats.fmt_p),
            "p, Holm": duels["p, Holm"].map(stats.fmt_p),
            "rank-biserial r": duels["rank-biserial r"].map("{:+.2f}".format),
        }
    )
)
top_two = duels.iloc[0]
not_clear = duels[duels["p, Holm"] >= 0.05]
same_order = all(
    list(table[m].sort_values().index) == list(table["NDCG@K"].sort_values().index)
    for m in ("Precision@K", "Recall@K", "MAP@K", "MRR", "Hit rate")
)
explain(
    "The league table, and whether its gaps are real",
    why="every recommender made a row for the same 10,000 accounts, judged on the same three weeks, which none of them saw. Because the accounts are the same, two "
    "recommenders can be compared account by account: the Wilcoxon signed-rank test asks whether one is better on more accounts, and by more, than chance would "
    "produce. Its effect size, the rank-biserial r, runs from -1 to +1. Each recommender is tested against the one just below it, and the p-values are corrected "
    "for the number of comparisons (Holm; chapter 10 explains the correction).",
    good="the same order whichever measure is read, gaps larger than their intervals, and a best model not far from the ceiling.",
    bad="a ranking that flips between measures, or a 'winner' whose lead is inside the noise.",
    here=(
        "the six accuracy measures put the recommenders in the same order. "
        if same_order
        else "the accuracy measures do not all give the same order; the NDCG is the one followed. "
    )
    + f"{ranked.index[0]} leads with an NDCG of {ranked.iloc[0]:.3f}, {ranked.iloc[0] / table.loc[LEAGUE[0], 'NDCG@K']:.0f} times today's row "
    f"({table.loc[LEAGUE[0], 'NDCG@K']:.3f}) and {ranked.iloc[0] / table.loc['Oracle (ceiling)', 'NDCG@K']:.0%} of the ceiling ({table.loc['Oracle (ceiling)', 'NDCG@K']:.3f}). Its lead over {top_two['against']} is "
    f"{top_two['difference in NDCG']:+.3f} (Holm p {stats.fmt_p(top_two['p, Holm'])}, r {top_two['rank-biserial r']:+.2f}): it is better on {top_two['accounts where it is better']:.0%} of accounts, worse on "
    f"{top_two['worse']:.0%} and identical on the rest. "
    + (
        "Every step of the ladder is significant after correction. "
        if not_clear.empty
        else "Not every step is significant after correction: "
        + ", ".join(f"{d['recommender']} over {d['against']}" for _, d in not_clear.iterrows())
        + " is not. "
    )
    + f"A significant step is not always a large one: the smallest r on the ladder is {duels['rank-biserial r'].min():+.2f} ({duels.loc[duels['rank-biserial r'].idxmin(), 'recommender']} over "
    f"{duels.loc[duels['rank-biserial r'].idxmin(), 'against']}), an advantage that holds on a narrow majority of the accounts where the two differ.",
    plain="on old data the ranking model wins, the hybrid is second, and every personalised method except content alone beats today's row by a wide margin.",
)

# %% [markdown]
# ### 7.2 · Two qualities accuracy does not see: coverage and diversity

# %%
concentration = {name: rk.concentration(rows[name], N_ITEMS) for name in LEAGUE}
SHOWN = [
    "Today's row (baseline)",
    "Popular in own topics",
    "Item-item CF, on started",
    "Content",
    "ALS",
    "Hybrid",
    "LambdaMART",
    "Oracle (ceiling)",
]


def tag(ax, name: str, x: float, y: float, shifts: dict) -> None:
    """Write a recommender's name next to its point; `shifts` moves the labels that would overlap."""
    (dx, dy), ha = shifts.get(name, ((6, 5), "left"))
    ax.annotate(
        name.split(" (")[0].replace(", not yet started", ""),
        (x, y),
        textcoords="offset points",
        xytext=(dx, dy),
        fontsize=8,
        ha=ha,
    )


fig, axes = plt.subplots(1, 2, figsize=(12.6, 3.8), gridspec_kw={"wspace": 0.62})
ax = axes[0]
for name in SHOWN:
    ax.scatter(table.loc[name, "Coverage"], table.loc[name, "NDCG@K"], s=46, color=colour_of.get(name, BLUE), zorder=3)
    tag(
        ax,
        name,
        table.loc[name, "Coverage"],
        table.loc[name, "NDCG@K"],
        {
            "ALS": ((-7, -11), "right"),
            "Hybrid": ((-7, 3), "right"),
            "LambdaMART": ((7, -10), "left"),
            "Oracle (ceiling)": ((-7, 5), "right"),
            "Content": ((-7, 5), "right"),
        },
    )
ax.set_xscale("log")
ax.set_xticks([0.002, 0.01, 0.1, 0.5, 1.0], ["0.2%", "1%", "10%", "50%", "100%"])
ax.set_xlabel("coverage: share of the 5,000 titles that appear in somebody's row")
ax.set_ylabel("NDCG@10")
ax.set_ylim(-0.02, table["NDCG@K"].max() * 1.15)
ax.set_title("Accuracy and how much of the catalogue is used")
ax = axes[1]
ax.barh(SHOWN[::-1], table.loc[SHOWN[::-1], "Diversity"], color=[colour_of.get(name, BLUE) for name in SHOWN[::-1]])
for y, name in enumerate(SHOWN[::-1]):
    ax.text(table.loc[name, "Diversity"] + 0.01, y, f"{table.loc[name, 'Diversity']:.2f}", va="center", fontsize=9)
ax.set_xlim(0, 1)
ax.set_xlabel("diversity of a row: 0 = ten titles with one description, 1 = nothing in common")
ax.set_title("How varied a row is")
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "Catalogue coverage and diversity of a row",
    why="two rows can be equally accurate and feel very different. Coverage is about the catalogue: of the 5,000 titles, the share that appears in at least one "
    "account's row. A recommender with low coverage sends everybody to the same few titles and leaves the rest of the catalogue, which costs money to produce, "
    "unseen. Diversity is about one row: one minus the average similarity between its ten titles, using the catalogue's description of each title. A row of ten "
    "near-identical titles wastes nine slots if the first one is not what the person wants today.",
    good="neither has a 'higher is better' rule. The ceiling is the reference: it is the row a perfect reading of tastes would produce.",
    bad="maximising either one alone. Random rows have perfect coverage and diversity and no accuracy; the most popular titles are varied and reach nobody's taste.",
    here=f"today's row covers {table.loc[LEAGUE[0], 'Coverage']:.1%} of the catalogue, ten titles, by construction. The personalised models reach {table.loc['ALS', 'Coverage']:.0%} (ALS) to {table.loc['LambdaMART', 'Coverage']:.0%} "
    f"(LambdaMART); content alone reaches {table.loc['Content', 'Coverage']:.0%} with almost no accuracy. The ceiling uses {table.loc['Oracle (ceiling)', 'Coverage']:.0%}: every model trained on the logs recommends from a "
    f"much narrower shelf than tastes justify. The 50 titles each model recommends most take {concentration['ALS']:.0%} of all slots for ALS, {concentration['LambdaMART']:.0%} for LambdaMART and {concentration['Oracle (ceiling)']:.0%} for "
    f"the ceiling. On diversity the order is different: today's row is the most varied ({table.loc[LEAGUE[0], 'Diversity']:.2f}) because popular titles come from every topic; content alone is at {table.loc['Content', 'Diversity']:.2f}; "
    f"the good models sit between {min(table.loc[n, 'Diversity'] for n in ('ALS', 'Hybrid', 'LambdaMART', 'SVD')):.2f} and {max(table.loc[n, 'Diversity'] for n in ('ALS', 'Hybrid', 'LambdaMART', 'SVD')):.2f}, around the ceiling's {table.loc['Oracle (ceiling)', 'Diversity']:.2f}.",
    plain="coverage: does the app ever show the less famous courses to anyone? Diversity: are the ten suggestions ten different ideas, or the same idea ten times?",
    topics=["catalogue coverage", "diversity of recommendations"],
)

# %% [markdown]
# ### 7.3 · What a score on old logs cannot say

# %%
on_started = {name: float(measure(name, "started")["NDCG@K"].mean()) for name in LEAGUE}
true_liking = {
    name: float(taste.affinity(judges, rows[name]).mean()) for name in LEAGUE
}  # the simulator's hidden affinity: no real team has this column
fame_rank = np.empty(N_ITEMS)
fame_rank[np.argsort(-tune_day["counts"])] = np.arange(1, N_ITEMS + 1)
typical_fame = {name: float(np.median(fame_rank[rows[name]])) for name in LEAGUE}
row_in_test = float(np.isin(exam_log["item_id"], row_today).mean())
honest = pd.DataFrame(
    {
        "NDCG, hit = finished": table["NDCG@K"],
        "NDCG, hit = started": pd.Series(on_started),
        "true affinity of the row (simulator only)": pd.Series(true_liking),
        "typical popularity rank of its titles": pd.Series(typical_fame),
    }
).loc[LEAGUE]
contenders = ["Item-item CF, on finished", "SVD", "ALS", "Hybrid", "LambdaMART"]
by_ndcg = honest.loc[contenders, "NDCG, hit = finished"].sort_values(ascending=False).index.tolist()
by_truth = honest.loc[contenders, "true affinity of the row (simulator only)"].sort_values(ascending=False).index.tolist()

fig, axes = plt.subplots(1, 2, figsize=(12.6, 3.8), gridspec_kw={"wspace": 0.62})
ax = axes[0]
for name in LEAGUE:
    ax.scatter(
        honest.loc[name, "NDCG, hit = finished"],
        honest.loc[name, "true affinity of the row (simulator only)"],
        s=46,
        color=colour_of.get(name, BLUE),
        zorder=3,
    )
    tag(
        ax,
        name,
        honest.loc[name, "NDCG, hit = finished"],
        honest.loc[name, "true affinity of the row (simulator only)"],
        {
            "Item-item CF, on finished": ((-7, -3), "right"),
            "SVD": ((-7, 6), "right"),
            "ALS": ((0, -13), "center"),
            "Hybrid": ((7, 4), "left"),
            "LambdaMART": ((7, -4), "left"),
            "Most popular, not yet started": ((7, -4), "left"),
            "Oracle (ceiling)": ((-7, 5), "right"),
        },
    )
ax.set_xlim(-0.01, 0.37)
ax.set_xlabel("what the logs say: NDCG@10")
ax.set_ylabel("what is true: affinity of accounts for their row")
ax.set_title("The offline score and the hidden truth")
ax = axes[1]
shown = [n for n in LEAGUE if n != "Content"]
ax.barh(shown[::-1], [typical_fame[n] for n in shown[::-1]], color=[colour_of.get(name, BLUE) for name in shown[::-1]])
for y, name in enumerate(shown[::-1]):
    ax.text(typical_fame[name] * 1.08, y, f"{typical_fame[name]:,.0f}", va="center", fontsize=9)
ax.set_xscale("log")
ax.set_xlim(1, 2_000)
ax.set_xticks([1, 10, 100, 1_000], ["1", "10", "100", "1,000"])
ax.set_xlabel("median popularity rank of the titles recommended (1 = the most started title)")
ax.set_title("How famous the recommended titles are")
ax.grid(axis="y", visible=False)
plt.show()
guide(
    honest.round(
        {
            "NDCG, hit = finished": 3,
            "NDCG, hit = started": 3,
            "true affinity of the row (simulator only)": 2,
            "typical popularity rank of its titles": 0,
        }
    ).reset_index(names="recommender")
)
explain(
    "Three reasons not to ship the offline winner without an experiment",
    why="an offline score asks: would this row have contained what the account did anyway? That is not the question the business asks, which is: what will the "
    "account do because of this row? The gap between the two has three sources, and each can be seen here.",
    good="an offline evaluation used for what it is good at: discarding the clearly bad options cheaply and choosing which few are worth an experiment.",
    bad="choosing the model to ship by the third decimal of an offline measure.",
    here=f"first, the definition of a hit moves the scores. If a hit is a title STARTED, today's row scores {on_started[LEAGUE[0]]:.3f} instead of {table.loc[LEAGUE[0], 'NDCG@K']:.3f}: {row_in_test:.0%} of everything started in the test weeks is "
    f"one of its ten titles, because it was on everybody's home page. A model judged on starts is rewarded for predicting the old row"
    + (
        f"; on that definition LambdaMART ({on_started['LambdaMART']:.3f}) even scores above the recommender that knows every taste ({on_started['Oracle (ceiling)']:.3f}), which says more about the definition than about the model. "
        if on_started["LambdaMART"] > on_started["Oracle (ceiling)"]
        else ". "
    )
    + f"Second, the logs know only what people found. The typical title recommended "
    f"by the five contenders has a popularity rank between {min(typical_fame[n] for n in contenders):.0f} and {max(typical_fame[n] for n in contenders):.0f} out of 5,000 (1 is the most started title); the ceiling's "
    f"typical title has rank {typical_fame['Oracle (ceiling)']:.0f}. A title nobody found yet cannot be a hit, "
    f"however well it suits the account. Third, and only a simulation can show it: by NDCG the order of the five serious contenders is {', '.join(by_ndcg)}; by the hidden affinity of accounts for the titles in the row it is "
    f"{', '.join(by_truth)}. LambdaMART, first offline, is {['first', 'second', 'third', 'fourth', 'last'][by_truth.index('LambdaMART')]} on the truth ({true_liking['LambdaMART']:.2f} against {true_liking['Hybrid']:.2f} for the hybrid). "
    "It was trained to predict what accounts would finish while the old home page was in place, and it does that best; whether those are the titles that are worth showing is a different question, and "
    "the logs cannot answer it.",
    plain="old data can tell you which suggestions match what people did by themselves. It cannot tell you what they would do if you showed them something else. For that you have to show it, to some of them, and compare.",
)
SHORTLIST = {"A": "Item-item CF, on started", "B": "Hybrid", "C": "LambdaMART"}
guide(
    pd.DataFrame(
        {
            "variant": ["Control", "A", "B", "C"],
            "home row": [
                "today's ten popular titles",
                "item-item collaborative filtering on started titles",
                "hybrid: ALS + SVD, with content and popularity for new accounts",
                "LambdaMART ranker over the hybrid's ingredients",
            ],
            "NDCG offline": [table.loc[LEAGUE[0], "NDCG@K"]] + [table.loc[SHORTLIST[v], "NDCG@K"] for v in "ABC"],
            "why it is in the experiment": [
                "the baseline every variant is compared with",
                "the first version the team built and the cheapest to run: one table of similar titles, no training. If it is enough, nothing more complex is needed",
                "the best model that is still a weighted sum, and the only simple one with an answer for accounts without history",
                "the offline winner, and the most complex: two stages, 14 features, a model to retrain",
            ],
        }
    ).round(3)
)
say(
    "**What goes to the experiment.** Three variants and a control. Every extra arm takes accounts away from the others and makes every comparison less sensitive (chapter 9 puts numbers on it), so the factor models "
    "are not sent separately: they are inside B. Item-item on finished titles is below the factor models on every measure and stops here. The choice was made on offline evidence alone, as a real team would have to; "
    "the column of true affinity is there to check the method, and it already hints that the order may not survive contact with real visitors."
)


# %% [markdown]
# ## 8 · Shadow deployment: run the new rows for real traffic, and show them to nobody
#
# Before any visitor sees a new row, the three variants are run in the shadow. For two weeks the product keeps
# showing today's row to everybody; behind it, each variant builds the row it would have shown to every free
# account that visits, and the rows are logged and inspected. Nothing about conversion can be learned this way,
# because nobody saw them. What can be learned is whether each variant can do the job at all: fast enough, for
# every account, without invalid rows.

# %%
chapter("8 · Shadow deployment: run the new rows for real traffic, and show them to nobody")
clock = time.time()
live = base_models(live_day, start=league)  # the models refitted on the whole log, as they would go live
live["Hybrid"] = hybrid_of(live, live_day)
known_live = rnk.context(log, items, everyone, N_USERS, HISTORY)
live["LambdaMART"] = rnk.Ranker(
    booster, {name: live[name] for name in INGREDIENTS}, known_live, live_day["started"], PER_MODEL, live_day["released"]
)  # the trees of 6.6, fed with today's inputs
live["Item-item CF, on started"] = rec.ItemKNN(live_day["started"])
refit_seconds = time.time() - clock

aa = sim.Experiment(world, start=HISTORY, days=sim.AA_DAYS)  # the two weeks after the log ends: everybody on today's row
later = sim.Experiment(
    world, start=HISTORY + sim.AA_DAYS, days=sim.TEST_DAYS, newsletter_day=sim.BUG_DAY
)  # the four weeks after those
live_ids = np.union1d(aa.users, later.users)  # every free account that visits at some point in the six live weeks
VARIANTS = {"A · item-item": "Item-item CF, on started", "B · hybrid": "Hybrid", "C · LambdaMART": "LambdaMART"}
CONTROL = "Control · today's row"
control_row = todays_row(HISTORY + sim.AA_DAYS)
no_history = live_day["n_started"][live_ids] == 0
BUDGET = 600  # seconds allowed for the nightly job that builds everybody's row
free_accounts = int((~paying_now[users["user_id"]]).sum())  # accounts that exist when the log ends and do not pay

shadow_rows, shadow = {}, []
for variant, model_name in VARIANTS.items():
    clock = time.time()
    built = rec.recommend(live[model_name], live_ids, K, seen=live_day["started"], allowed=live_day["released"])
    seconds = time.time() - clock
    fallback = (
        no_history if variant.startswith("A") else np.zeros(len(live_ids), bool)
    )  # item-item has nothing to compare an empty history with
    built[fallback] = control_row
    shadow_rows[variant] = built
    key = live_ids[:, None].astype(np.int64) * N_ITEMS + built
    started_keys = live_day["started"].tocoo()
    started_keys = np.sort(started_keys.row.astype(np.int64) * N_ITEMS + started_keys.col)
    again = started_keys[np.searchsorted(started_keys, key).clip(0, len(started_keys) - 1)] == key
    shadow.append(
        {
            "variant": variant,
            "seconds per 1,000 accounts": seconds / len(live_ids) * 1_000,
            "seconds for all free accounts": seconds / len(live_ids) * free_accounts,
            "accounts on the fallback": float(fallback.mean()),
            "rows with a repeated title": int((np.sort(built, 1)[:, 1:] == np.sort(built, 1)[:, :-1]).any(1).sum()),
            "rows with a title already started": int(again[~fallback].any(1).sum()),
            "rows with an unreleased title": int((~live_day["released"][built]).any(1).sum()),
            "slots shared with today's row": float(np.isin(built[~fallback], control_row).mean()),
            "titles used": len(np.unique(built)),
        }
    )
shadow = pd.DataFrame(shadow).set_index("variant")
guide(
    shadow.assign(
        **{
            "seconds per 1,000 accounts": shadow["seconds per 1,000 accounts"].map("{:.2f}".format),
            "seconds for all free accounts": shadow["seconds for all free accounts"].map("{:,.0f}".format),
            "accounts on the fallback": shadow["accounts on the fallback"].map("{:.1%}".format),
            "slots shared with today's row": shadow["slots shared with today's row"].map("{:.1%}".format),
            "titles used": shadow["titles used"].map("{:,}".format),
        }
    ).reset_index()
)
shared = shadow["slots shared with today's row"]
new_accounts = int((everyone["signup_day"].to_numpy()[live_ids] >= HISTORY).sum())
slowest = shadow["seconds for all free accounts"].idxmax()
invalid = int(
    shadow[["rows with a repeated title", "rows with a title already started", "rows with an unreleased title"]]
    .to_numpy()
    .sum()
)
explain(
    "Shadow deployment: what was checked before anybody saw a new row",
    why="a model that wins offline can still fail in production for reasons that have nothing to do with accuracy: it is too slow, it breaks for accounts it has never "
    "seen, it recommends a title twice or one the account already has. A shadow deployment finds those problems with real traffic and no risk, because the output "
    "is logged and not shown. The checks and their limits are written before looking.",
    good=f"every row valid, every account served, and the nightly job inside its budget (here {BUDGET // 60} minutes for all free accounts).",
    bad="discovering during the experiment that a variant shows an empty row to new accounts: those accounts are in the variant's results, and the comparison is spoilt.",
    here=f"the models were refitted on the whole log in {refit_seconds:.0f} seconds and each variant built a row for the {len(live_ids):,} free accounts that visit during the six live weeks. "
    f"{'No row is invalid' if invalid == 0 else f'{invalid} rows are invalid'}: no repeated title, none already started, none unreleased. The slowest is {slowest} at {shadow.loc[slowest, 'seconds per 1,000 accounts']:.2f} seconds per 1,000 accounts, "
    f"{shadow.loc[slowest, 'seconds for all free accounts']:,.0f} seconds for all {free_accounts:,} free accounts on this two-core machine, {shadow.loc[slowest, 'seconds per 1,000 accounts'] / shadow['seconds per 1,000 accounts'].min():.0f} times "
    f"the fastest and well inside the budget. The finding that matters is in the fallback column: {int(no_history.sum()):,} of these accounts ({no_history.mean():.0%}) have never started a title, {new_accounts:,} of them because they "
    f"will only sign up during the live weeks. Variant A has nothing to compare an empty history with, so those accounts get today's row from it; B and C build a row from the sign-up form and popularity. "
    f"A is therefore a new row for {1 - no_history.mean():.0%} of its accounts and the old one for the rest, and its effect in the experiment will be diluted accordingly. "
    f"Last column: where a variant shows its own row, A fills {shared['A · item-item']:.0%} of the slots with titles of today's row and C {shared['C · LambdaMART']:.0%}; B, {shared['B · hybrid']:.0%}. "
    "A and C keep a good part of the old page. B replaces most of it.",
    plain="for two weeks the new systems worked behind the scenes and their suggestions were saved, not shown. They were fast enough and made no silly mistakes. "
    "One of them has nothing to say to brand-new users and falls back to the old row for them.",
    topics=["shadow deployment"],
)


# %% [markdown]
# ## 9 · Designing the experiment before running it
#
# An experiment is a measuring instrument, and like any instrument it has a resolution. This chapter decides, before
# a single visitor is assigned, what will be measured, how accounts are split, how small an effect the experiment
# will be able to see, and whether the machinery that splits and logs can be trusted. That last check is an A/A
# test: an experiment in which every group gets the same page.

# %%
chapter("9 · Designing the experiment before running it")
ALPHA, POWER, ARMS = 0.05, 0.80, 4
design = pd.DataFrame(
    [
        (
            "primary",
            "conversion",
            "share of accounts in the experiment that subscribe within its 28 days",
            "two-proportion z-test, each variant against the control, corrected for three comparisons",
        ),
        (
            "secondary",
            "revenue per account",
            "dollars billed in the 28 days, zero for accounts that do not subscribe",
            "Welch t-test and Dunnett's test",
        ),
        ("secondary", "titles finished per account", "the behaviour that precedes a subscription", "Welch t-test"),
        (
            "secondary",
            "CTR of the row",
            "visits with a title started from the row / visits",
            "ratio test over accounts (delta method)",
        ),
        (
            "secondary",
            "activation and 'My list'",
            "new accounts that finish a title within 7 days; accounts that save a title",
            "two-proportion z-test",
        ),
        (
            "guardrail",
            "visits, searches, support tickets, e-mail unsubscribes, app ratings",
            "things a home row should not move; a change here means something broke",
            "the same tests, read as alarms",
        ),
    ],
    columns=["role", "measure", "definition", "test"],
)
guide(design)
explain(
    "The hypotheses and the plan, written down first",
    why="the plan fixes everything that could later be bent towards a wanted result: the one measure that decides, the tests, the error rates, the population and the "
    "duration. The null hypothesis for each variant is that its conversion equals the control's; the alternative is that it differs, in either direction, because a new "
    "row can also do harm. Alpha is the chance of declaring a difference that is not there; power is the chance of seeing one that is.",
    good="one primary measure, a fixed duration, tests chosen before the data exists, and guardrails that would stop the launch.",
    bad="stopping the experiment the first day the p-value dips under 0.05, or promoting a secondary measure to primary because it came out significant.",
    here=f"the unit that is randomised and analysed is the account: an account sees the same row on every visit, and one account is one observation. The population is every free "
    f"account that opens the app during the experiment, since nobody else can be affected by a home row. The experiment runs {sim.TEST_DAYS} days, four whole weeks, so that every arm has the same "
    f"mix of weekdays and so that a decision that takes people weeks, subscribing, has time to happen. Alpha is {ALPHA:.0%} for the family of three comparisons, power {POWER:.0%}, "
    "all tests two-sided. Nothing is read before day 28.",
    plain="before starting: one number decides, the test lasts four weeks no matter what, and the rules for calling a winner are already written.",
)

# %% [markdown]
# ### 9.1 · Randomisation: who sees what

# %%
show_source(ex.bucket)
AA_SALT, TEST_SALT = 2027_01, 2027_02
arm_aa = ex.bucket(aa.users, AA_SALT, ARMS)
other_salt = ex.bucket(aa.users, TEST_SALT, ARMS)
same_arm = float((arm_aa == other_salt).mean())
GROUPS = [f"Group {k + 1}" for k in range(ARMS)]
balance = []
for column, what in (
    ("device", "device"),
    ("channel", "sign-up channel"),
    ("region", "region"),
    ("new_account", "account opened during the period"),
):
    check = stats.chi2_independence(pd.crosstab(aa.frame[column], arm_aa))
    balance.append({"characteristic": what, "chi-square": check.statistic, "p": check.p, "Cramér's V": check.effect})
visit_check = groups.anova(
    {name: aa.frame["visits"].to_numpy()[arm_aa == k].astype(float) for k, name in enumerate(GROUPS)}
)
balance.append(
    {
        "characteristic": "visits in the fortnight (one-way ANOVA)",
        "chi-square": visit_check.statistic,
        "p": visit_check.p,
        "Cramér's V": np.nan,
    }
)
balance = pd.DataFrame(balance)
mix = pd.crosstab(aa.frame["device"], np.array(GROUPS)[arm_aa], normalize="columns")

fig, ax = plt.subplots(figsize=(8.8, 2.8))
left = np.zeros(ARMS)
for device, colour in zip(mix.index, (BLUE, GREEN, AMBER, GREY)):
    ax.barh(GROUPS[::-1], mix.loc[device, GROUPS[::-1]], left=left, color=colour, label=device, height=0.6)
    for y, (v, l) in enumerate(zip(mix.loc[device, GROUPS[::-1]], left)):
        ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
    left += mix.loc[device, GROUPS[::-1]].to_numpy()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Mix of devices in the four groups of the A/A test")
ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.42))
ax.grid(visible=False)
plt.show()
guide(
    balance.assign(
        **{
            "chi-square": balance["chi-square"].map("{:.2f}".format),
            "p": balance["p"].map(stats.fmt_p),
            "Cramér's V": balance["Cramér's V"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}"),
        }
    )
)
explain(
    "Randomisation: a hash of the account decides the group",
    why="randomisation is what lets a difference between groups be read as the effect of the page: if chance alone decides who sees what, the groups are alike in "
    "everything else, including what nobody measured. In a product it is done with a hash: the account's id and a number that identifies the experiment (the salt) "
    "go through a mixing function, and the remainder of dividing the result by the number of groups is the group. The same account always lands in the same group, "
    "nothing has to be stored, and a different salt reshuffles everybody.",
    good="groups of the planned sizes that look alike on everything measured before the experiment, and no relation between the groups of two experiments.",
    bad="assigning by sign-up date, by device or by 'even and odd days': the groups then differ in ways that also drive conversion, and the comparison is confounded.",
    here=f"the function above splits the {len(aa.users):,} free accounts that visit in the fortnight into four groups of {np.bincount(arm_aa).min():,} to {np.bincount(arm_aa).max():,}. The chart and the table check the balance: "
    f"device, sign-up channel, region, the share of new accounts and the number of visits do not differ between groups beyond chance (smallest p {stats.fmt_p(balance['p'].min())}, largest Cramér's V {balance[chr(67) + 'ramér' + chr(39) + 's V'].max():.3f}). "
    f"That matters here because chapter 4 found that paying depends on the device. With the salt of the real experiment, {same_arm:.0%} of these accounts would land in the same group as now, "
    f"which is what four independent groups give by chance (25%): the A/A test and the experiment do not share their split.",
    plain="who sees which page is decided by a kind of lottery based on the account number. The lottery makes the groups alike, so that if one group subscribes more, the page is the only explanation left.",
    topics=["randomisation"],
)

# %% [markdown]
# ### 9.2 · Power, minimum detectable effect and sample size

# %%
base_rate = float(
    conversion
)  # conversion of free visitors in the last month of the log: the best guess before the experiment
expected_accounts = int(stages.iloc[0])  # free accounts that opened the app in that month
per_arm = expected_accounts / ARMS
ALPHA_EACH = ALPHA / (ARMS - 1)  # Bonferroni: three comparisons share the 5%
mde_four = ex.mde(base_rate, per_arm, ALPHA_EACH, POWER)
mde_two = ex.mde(base_rate, expected_accounts / 2, ALPHA, POWER)
lifts = np.linspace(0.0005, 0.02, 80)
power_four = [ex.power(base_rate, base_rate + lift, per_arm, ALPHA_EACH) for lift in lifts]
power_two = [ex.power(base_rate, base_rate + lift, expected_accounts / 2, ALPHA) for lift in lifts]
needed = pd.DataFrame(
    [
        {
            "true lift, points": 100 * lift,
            "relative lift": lift / base_rate,
            "Cohen's h": ex.cohen_h(base_rate + lift, base_rate),
            "accounts per arm": ex.sample_size(base_rate, lift, ALPHA_EACH, POWER),
            "weeks of traffic, four arms": ex.sample_size(base_rate, lift, ALPHA_EACH, POWER)
            * ARMS
            / (expected_accounts / 4),
            "power with four weeks": ex.power(base_rate, base_rate + lift, per_arm, ALPHA_EACH),
        }
        for lift in (0.0025, 0.005, 0.0075, 0.01, 0.015)
    ]
)

fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.4), gridspec_kw={"wspace": 0.3})
ax = axes[0]
ax.plot(100 * lifts, power_four, color=BLUE, label="control + 3 variants (alpha 5% shared by three)")
ax.plot(100 * lifts, power_two, color=GREY, ls="--", label="control + 1 variant (alpha 5%)")
ax.axhline(POWER, color=INK, lw=0.7, ls=":")
ax.scatter([100 * mde_four, 100 * mde_two], [POWER, POWER], color=[BLUE, GREY], zorder=3)
ax.annotate(
    f"MDE {100 * mde_four:.2f} points",
    (100 * mde_four, POWER),
    (100 * mde_four + 0.12, POWER - 0.2),
    fontsize=8.5,
    arrowprops={"arrowstyle": "-", "lw": 0.6},
)
ax.annotate(
    f"{100 * mde_two:.2f}",
    (100 * mde_two, POWER),
    (100 * mde_two - 0.28, POWER + 0.08),
    fontsize=8.5,
    arrowprops={"arrowstyle": "-", "lw": 0.6},
)
ax.set_xlabel("true lift in conversion, percentage points")
ax.set_ylabel("chance the experiment detects it (power)")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("What four weeks of traffic can see")
ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
sizes = np.array([ex.sample_size(base_rate, lift, ALPHA_EACH, POWER) for lift in lifts[4:]])
ax.plot(100 * lifts[4:], sizes, color=BLUE)
ax.axhline(per_arm, color=AMBER, lw=1.2)
ax.text(
    100 * lifts[-1], per_arm * 1.12, f"available in four weeks: {per_arm:,.0f} per arm", ha="right", fontsize=8.5, color=INK
)
ax.set_yscale("log")
ax.set_xlabel("lift to detect, percentage points")
ax.set_ylabel("accounts needed per arm (log scale)")
ax.set_title("Halving the effect needs four times the accounts")
plt.show()
guide(
    needed.assign(
        **{
            "true lift, points": needed["true lift, points"].map("{:+.2f}".format),
            "relative lift": needed["relative lift"].map("{:+.0%}".format),
            "Cohen's h": needed["Cohen's h"].map("{:.3f}".format),
            "accounts per arm": needed["accounts per arm"].map("{:,}".format),
            "weeks of traffic, four arms": needed["weeks of traffic, four arms"].map("{:.0f}".format),
            "power with four weeks": needed["power with four weeks"].map("{:.0%}".format),
        }
    )
)
explain(
    "Power analysis, the minimum detectable effect and the sample size",
    why="three numbers are tied together: how many accounts each group has (sample size), how small a difference the experiment can reliably see (minimum detectable "
    "effect, MDE) and how reliably (power). Fix two and the third follows. Traffic fixes the first, convention the third (80%), so the analysis answers: what is the "
    "smallest lift this experiment will detect four times out of five? The answer has to be known before running, because a 'not significant' result from an "
    "experiment that could not have seen the effect says nothing.",
    good="an MDE smaller than the effect that would justify the launch. If the business needs +0.3 points and the MDE is 0.8, the experiment cannot answer the question.",
    bad="running the experiment first and computing its power afterwards from the observed difference; or adding arms without counting what each one costs.",
    here=f"in the last month {expected_accounts:,} free accounts opened the app and {base_rate:.1%} of them subscribed. Split in four, that is about {per_arm:,.0f} accounts per group. With alpha at {ALPHA_EACH:.2%} for each of the three comparisons "
    f"(5% shared), the MDE is {100 * mde_four:.2f} percentage points: a variant has to take conversion from {base_rate:.1%} to {base_rate + mde_four:.1%}, {mde_four / base_rate:+.0%} in relative terms, to be detected 80% of the time. "
    f"A true lift of half a point would be detected {ex.power(base_rate, base_rate + 0.005, per_arm, ALPHA_EACH):.0%} of the time, and detecting it reliably would need {needed.loc[1, 'accounts per arm']:,} accounts per arm, "
    f"{needed.loc[1, 'weeks of traffic, four arms']:.0f} weeks of traffic. The grey line is the price of testing three variants at once: with one variant and half the traffic each, the MDE would be {100 * mde_two:.2f} points. "
    f"On Cohen's scale for proportions the MDE is an h of {ex.cohen_h(base_rate + mde_four, base_rate):.3f}, far below the 0.2 that is called small: experiments on conversion look for effects that are tiny by "
    "textbook standards and worth a great deal of money.",
    plain=f"with four weeks and four groups, the test can only see a variant that turns {base_rate:.1%} into about {base_rate + mde_four:.1%} or more. Anything smaller will probably look like 'no difference', even if it is real.",
    topics=["power analysis", "minimum detectable effect (MDE)", "sample size"],
)

# %% [markdown]
# ### 9.3 · The A/A test: four groups, one page

# %%
aa_row = todays_row(HISTORY)
aa_log = aa.run({name: np.tile(aa_row, (N_USERS, 1)) for name in GROUPS}, arm_aa)
aa_sizes = aa_log["arm"].value_counts().reindex(GROUPS)
aa_srm = ex.chi2_gof(aa_sizes.to_numpy())
aa_rates = aa_log.groupby("arm")["converted"].agg(["sum", "count", "mean"]).reindex(GROUPS)
aa_same = stats.chi2_independence(pd.crosstab(aa_log["arm"], aa_log["converted"]))
aa_pairs = [
    ex.two_proportions(
        int(aa_rates.loc[GROUPS[0], "sum"]),
        int(aa_rates.loc[GROUPS[0], "count"]),
        int(aa_rates.loc[g, "sum"]),
        int(aa_rates.loc[g, "count"]),
    )
    for g in GROUPS[1:]
]

# the same outcomes, split again and again with other salts: how often does each test cry wolf?
RESPLITS = 2_000
outcome = {c: aa_log[c].to_numpy().astype(float) for c in ("converted", "row_clicks", "visits", "finished", "started")}
aa_ids = aa_log["user_id"].to_numpy()
wolf = {
    "conversion, z-test over accounts": [],
    "CTR, every visit counted as independent": [],
    "CTR, ratio test over accounts": [],
    "finish rate, every title counted as independent": [],
    "finish rate, ratio test over accounts": [],
}
for resplit in range(RESPLITS):
    half = ex.bucket(aa_ids, 10_000 + resplit, 2) == 1
    wolf["conversion, z-test over accounts"].append(
        ex.two_proportions(
            int(outcome["converted"][~half].sum()),
            int((~half).sum()),
            int(outcome["converted"][half].sum()),
            int(half.sum()),
        ).p
    )
    wolf["CTR, every visit counted as independent"].append(
        ex.naive_ratio_z(
            outcome["row_clicks"][~half], outcome["visits"][~half], outcome["row_clicks"][half], outcome["visits"][half]
        )["p"]
    )
    wolf["CTR, ratio test over accounts"].append(
        ex.ratio_z(
            outcome["row_clicks"][~half], outcome["visits"][~half], outcome["row_clicks"][half], outcome["visits"][half]
        )["p"]
    )
    wolf["finish rate, every title counted as independent"].append(
        ex.naive_ratio_z(
            outcome["finished"][~half], outcome["started"][~half], outcome["finished"][half], outcome["started"][half]
        )["p"]
    )
    wolf["finish rate, ratio test over accounts"].append(
        ex.ratio_z(
            outcome["finished"][~half], outcome["started"][~half], outcome["finished"][half], outcome["started"][half]
        )["p"]
    )
false_alarms = pd.Series({name: float((np.array(p) < ALPHA).mean()) for name, p in wolf.items()})
alarm_noise = 1.96 * np.sqrt(
    ALPHA * (1 - ALPHA) / RESPLITS
)  # how far from 5% the share can fall by chance with this many splits

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.4), gridspec_kw={"wspace": 0.55, "width_ratios": [0.9, 1, 1.15]})
ax = axes[0]
half_ci = 1.96 * np.sqrt(aa_rates["mean"] * (1 - aa_rates["mean"]) / aa_rates["count"])
ax.errorbar(range(ARMS), aa_rates["mean"], yerr=half_ci, fmt="o", color=BLUE, capsize=3)
ax.axhline(aa_log["converted"].mean(), color=GREY, lw=0.8, ls="--")
ax.set_xticks(range(ARMS), GROUPS, fontsize=8)
ax.set_xlim(-0.5, ARMS - 0.5)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
ax.set_ylabel("conversion in the fortnight")
ax.set_title("Four groups, one page")
ax = axes[1]
ax.hist(wolf["conversion, z-test over accounts"], bins=20, range=(0, 1), color=BLUE)
ax.axhline(RESPLITS / 20, color=INK, lw=0.8, ls=":")
ax.set_xlabel("p-value of the z-test for conversion")
ax.set_ylabel(f"of {RESPLITS:,} re-splits")
ax.set_title("p-values when nothing differs")
ax = axes[2]
short = [
    "conversion\nz-test over accounts",
    "CTR\nvisits as independent",
    "CTR\nratio test over accounts",
    "finish rate\ntitles as independent",
    "finish rate\nratio test over accounts",
]
ax.barh(short[::-1], false_alarms.values[::-1], color=[BLUE, AMBER, BLUE, AMBER, BLUE])
ax.axvline(ALPHA, color=INK, lw=0.8, ls=":")
ax.axvspan(ALPHA - alarm_noise, ALPHA + alarm_noise, color=GREY, alpha=0.2, lw=0)
for y, v in enumerate(false_alarms.values[::-1]):
    ax.text(v + 0.002, y, f"{v:.1%}", va="center", fontsize=9)
ax.set_xlim(0, max(false_alarms.max() * 1.25, 0.1))
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("share of re-splits with p < 0.05 (band: what chance allows around 5%)")
ax.set_title("False alarms, by test")
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", visible=False)
plt.show()
aa_srm.show(
    "The A/A test: do the groups have the sizes they should? (chi-square goodness of fit)",
    why="in an A/A test every group gets the same page, so any difference is the fault of the machinery: the split, the logging or the test itself. The first "
    "check is the simplest: four groups meant to hold a quarter of the accounts each. The chi-square goodness-of-fit test compares the counts with what the "
    "planned shares predict; its effect size, Cohen's w, is the square root of chi-square over the number of accounts.",
    good="a large p-value: the sizes differ no more than a fair split would produce.",
    bad="a very small p-value (the usual alarm threshold is 0.001, stricter than 0.05 because this check runs on every experiment, every day). It means accounts are being lost or duplicated in some groups.",
    here=f"The groups hold {', '.join(f'{n:,}' for n in aa_sizes)} accounts; the expected count is {len(aa_log) / ARMS:,.0f} each. The split passes. Conversion in the fortnight is "
    f"{', '.join(f'{v:.2%}' for v in aa_rates['mean'])}: a chi-square test of independence over the four groups gives p {stats.fmt_p(aa_same.p)}, and the three z-tests against the first group give p "
    f"{', '.join(stats.fmt_p(r.p) for r in aa_pairs)}. The groups differ by up to {100 * (aa_rates['mean'].max() - aa_rates['mean'].min()):.2f} points with nothing done to them: that is the size of the noise the real experiment will have to beat. "
    f"Centre: when the same outcomes are split {RESPLITS:,} more times, the p-values of the conversion test are spread evenly between 0 and 1 and {false_alarms.iloc[0]:.1%} fall under 0.05, as a sound test should. "
    f"Right: the tests that count every visit or every started title as an independent observation raise false alarms {false_alarms.iloc[1]:.1%} and {false_alarms.iloc[3]:.1%} of the time; the ratio tests that work per account, "
    f"{false_alarms.iloc[2]:.1%} and {false_alarms.iloc[4]:.1%}. Visits and titles of one account resemble each other, so counting them as independent claims more evidence than there is. The effect is "
    f"{'modest here because accounts visit only ' + format(outcome['visits'].mean(), '.1f') + ' times in a fortnight' if false_alarms.iloc[[1, 3]].max() < 0.12 else 'large'}; it grows with the number of rows each account contributes.",
    plain="first the test was run with the same page for everyone. The groups came out the same size and with the same results, give or take chance, which means the splitting and the measuring can be trusted. "
    "It also showed how much two identical groups differ by pure luck.",
    topics=["A/A test"],
)


# %% [markdown]
# ## 10 · Reading the experiment
#
# The experiment ran for 28 days with a control and three variants. This chapter reads it in the order a careful
# analyst would: first whether the data can be trusted at all, then the one measure that decides, then the other
# measures and the corrections that reading many of them requires. Because the data is simulated, the chapter ends
# with something no real team has: the true effect of each variant, and the same month replayed hundreds of times.

# %%
chapter("10 · Reading the experiment")
converted_aa = aa_log.loc[
    aa_log["converted"], "user_id"
].to_numpy()  # accounts that subscribed during the A/A fortnight are no longer free
exp = sim.Experiment(
    world, start=HISTORY + sim.AA_DAYS, days=sim.TEST_DAYS, exclude=converted_aa, newsletter_day=sim.BUG_DAY
)
ARM_NAMES = [CONTROL, *VARIANTS]
pages = {CONTROL: np.tile(control_row, (N_USERS, 1))}
for variant in VARIANTS:  # the rows that were built and checked in the shadow
    page = np.tile(control_row, (N_USERS, 1))
    page[live_ids] = shadow_rows[variant]
    pages[variant] = page
arm = ex.bucket(exp.users, TEST_SALT, ARMS)
logged = exp.run(pages, arm, bug=True)  # what the experiment platform recorded, as it came


def dashboard(frame: pd.DataFrame) -> pd.DataFrame:
    """The first table anybody looks at: one line per arm."""
    out = (
        frame.groupby("arm")
        .agg(
            accounts=("user_id", "size"),
            conversion=("converted", "mean"),
            revenue=("revenue", "mean"),
            finished=("finished", "mean"),
            clicks=("row_clicks", "sum"),
            visits=("visits", "sum"),
        )
        .reindex(ARM_NAMES)
    )
    out["CTR of the row"] = out["clicks"] / out["visits"]
    return out.drop(columns=["clicks", "visits"]).rename(
        columns={"revenue": "revenue per account", "finished": "titles finished per account"}
    )


def pretty(board: pd.DataFrame) -> pd.DataFrame:
    return board.assign(
        accounts=board["accounts"].map("{:,}".format),
        conversion=board["conversion"].map("{:.2%}".format),
        **{
            "revenue per account": board["revenue per account"].map("${:.2f}".format),
            "titles finished per account": board["titles finished per account"].map("{:.2f}".format),
            "CTR of the row": board["CTR of the row"].map("{:.1%}".format),
        },
    ).reset_index()


first_look = dashboard(logged)
guide(pretty(first_look))
say(
    f"**The dashboard on day 28.** {len(logged):,} accounts were logged. Every variant shows more conversion than the control ({first_look.loc[CONTROL, 'conversion']:.2%}), and the row is clicked about twice as often in all three. "
    "It is tempting to read the winner off this table. The next section explains why that would be a mistake."
)

# %% [markdown]
# ### 10.1 · Before any result: is the split what it should be? (sample ratio mismatch)

# %%
sizes = logged["arm"].value_counts().reindex(ARM_NAMES)
srm = ex.chi2_gof(sizes.to_numpy())
by_day = pd.crosstab(logged["first_day"], logged["arm"])[ARM_NAMES]
day_p = by_day.apply(lambda counts: ex.chi2_gof(counts.to_numpy()).p, axis=1)
bad_days = day_p[day_p < 0.001].index.tolist()
bad_day = int(day_p.idxmin())
entrants = logged[logged["first_day"] == bad_day]
touched = entrants.groupby("arm").apply(lambda g: (g["row_clicks"] > 0).mean(), include_groups=False).reindex(ARM_NAMES)
complete = logged[logged["arm"] != sizes.idxmin()]  # the three arms that logged everybody
returnee_rate = float(complete.loc[complete["first_day"] == bad_day, "converted"].mean())
usual_rate = float(complete.loc[complete["first_day"] != bad_day, "converted"].mean())
broken = sizes.idxmin()
missing = int(by_day.loc[bad_day].drop(broken).mean() - by_day.loc[bad_day, broken])
kept = logged[~logged["first_day"].isin(bad_days)]  # the repair: that day's entrants are dropped from EVERY arm
srm_after = ex.chi2_gof(kept["arm"].value_counts().reindex(ARM_NAMES).to_numpy())

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.3), gridspec_kw={"wspace": 0.42, "width_ratios": [0.8, 1.5, 0.9]})
ax = axes[0]
ax.bar(range(ARMS), sizes.to_numpy(), color=[GREY, AMBER if broken == ARM_NAMES[1] else BLUE, BLUE, BLUE], width=0.6)
ax.axhline(len(logged) / ARMS, color=INK, lw=0.8, ls=":")
for x, v in enumerate(sizes):
    ax.text(x, v + 150, f"{v:,}", ha="center", fontsize=8.5)
ax.set_xticks(range(ARMS), ["Control", "A", "B", "C"])
ax.set_ylim(0, sizes.max() * 1.12)
ax.set_title("Accounts logged per arm")
ax.grid(axis="x", visible=False)
ax = axes[1]
for name, colour in zip(ARM_NAMES, (GREY, AMBER, BLUE, GREEN)):
    ax.plot(
        by_day.index + 1, by_day[name], color=colour, lw=1.6, label=name.split(" · ")[0] if name != CONTROL else "Control"
    )
ax.set_yscale("log")
ax.set_xlabel("day of the experiment on which the account was first seen")
ax.set_ylabel("accounts (log scale)")
ax.set_title("New accounts entering each arm, by day")
ax.legend(fontsize=8, ncol=4)
ax = axes[2]
ax.bar(range(ARMS), touched.to_numpy(), color=[GREY, AMBER, BLUE, GREEN], width=0.6)
for x, v in enumerate(touched):
    ax.text(x, v + 0.02, f"{v:.0%}", ha="center", fontsize=8.5)
ax.set_xticks(range(ARMS), ["Control", "A", "B", "C"])
ax.set_ylim(0, 1.15)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title(f"Entrants of day {bad_day + 1} who used the row")
ax.grid(axis="x", visible=False)
plt.show()
srm.show(
    "Sample ratio mismatch (SRM): the chi-square goodness-of-fit test on the size of the arms",
    why="the split promised a quarter of the accounts to each arm. If the arms that reach the analysis have other sizes, accounts were lost or added somewhere "
    "between the assignment and the log, and almost never at random: the accounts that go missing differ from those that stay. The comparison is then between "
    "groups that are no longer alike, and no test on the outcomes can repair it. That is why the check on sizes comes before any check on results.",
    good="a p-value above 0.001: the sizes are what a fair split gives.",
    bad="a p-value below 0.001. The experiment's results must not be read until the cause is found.",
    here=f"The arms hold {', '.join(f'{n:,}' for n in sizes)} accounts where {len(logged) / ARMS:,.0f} each were expected: {broken.split(' · ')[0]} holds {1 - sizes[broken] / sizes.drop(broken).mean():.0%} fewer than the others. A p-value this small "
    f"cannot be chance. The middle chart finds where: the same test run on the entrants of each day flags day {', '.join(str(d + 1) for d in bad_days)}{' and no other' if len(bad_days) == 1 else ''}. That day a newsletter went out and "
    f"{by_day.loc[bad_day].drop(broken).mean() / by_day.drop(index=bad_days).mean().mean():.1f} times the usual number of accounts came back; {broken.split(' · ')[0]} logged {by_day.loc[bad_day, broken]:,} of them where the other arms logged about "
    f"{by_day.loc[bad_day].drop(broken).mean():,.0f}. The right chart finds who: {touched[broken]:.0%} of the entrants {broken.split(' · ')[0]} logged that day used the row at some point, against {touched[CONTROL]:.0%} in the control and {touched.drop([broken, CONTROL]).mean():.0%} in the other two variants. "
    f"The variant's logging only recorded a visitor once the row had been used, and under that day's load the fallback did not run. About {missing:,} accounts are missing, and they are not a random sample: accounts brought back by a "
    f"newsletter subscribe less often than the rest ({returnee_rate:.1%} against {usual_rate:.1%} in the three arms that logged everybody). An arm that loses them is left with a better mix of accounts and looks better than it is. "
    f"The repair that keeps the experiment valid is to drop the entrants of that day from every arm: the day an account first appears does not depend on its arm, so what remains is still a randomised comparison. "
    f"After it, {len(kept):,} accounts are left and the test on sizes gives p {stats.fmt_p(srm_after.p)}.",
    plain=f"one of the groups was missing about {round(missing, -2):,} people, and not at random: on one busy day, version A only kept track of the visitors who clicked. The people it lost were the newsletter crowd, who rarely subscribe, "
    "so without them A's group looked better than it was.",
    topics=["sample ratio mismatch (SRM)", "chi-square goodness-of-fit test"],
)

# %% [markdown]
# ### 10.2 · The measure that decides: conversion

# %%


def conversion_test(frame: pd.DataFrame, variant: str) -> stats.Result:
    control, treated = frame[frame["arm"] == CONTROL], frame[frame["arm"] == variant]
    return ex.two_proportions(int(control["converted"].sum()), len(control), int(treated["converted"].sum()), len(treated))


primary = {variant: conversion_test(kept, variant) for variant in VARIANTS}
as_logged = {variant: conversion_test(logged, variant) for variant in VARIANTS}
without_bug = {
    variant: conversion_test(exp.run(pages, arm, bug=False), variant) for variant in VARIANTS
}  # the same month replayed with the logging fixed: only a simulation can do this
raw_p = np.array([primary[v].p for v in VARIANTS])
verdict = pd.DataFrame(
    {
        "variant": list(VARIANTS),
        "control": [primary[v].extra["control"] for v in VARIANTS],
        "conversion": [primary[v].extra["variant"] for v in VARIANTS],
        "difference, points": [100 * primary[v].extra["difference"] for v in VARIANTS],
        "95% interval": [f"{100 * primary[v].ci[0]:+.2f} to {100 * primary[v].ci[1]:+.2f}" for v in VARIANTS],
        "relative risk": [primary[v].extra["risk ratio"] for v in VARIANTS],
        "odds ratio": [primary[v].extra["odds ratio"] for v in VARIANTS],
        "Cohen's h": [primary[v].effect for v in VARIANTS],
        "z": [primary[v].statistic for v in VARIANTS],
        "p": raw_p,
        "p, Bonferroni": ex.adjust(raw_p, "bonferroni"),
        "p, Holm": ex.adjust(raw_p, "holm"),
    }
).set_index("variant")
passes = verdict.index[verdict["p, Holm"] < ALPHA].tolist()
Z_FAMILY = float(st.norm.ppf(1 - ALPHA_EACH / 2))  # the interval that goes with a 5% error rate shared by three comparisons

fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.2), gridspec_kw={"wspace": 0.3})
ax = axes[0]
rates = kept.groupby("arm")["converted"].agg(["mean", "count"]).reindex(ARM_NAMES)
ax.bar(
    range(ARMS),
    rates["mean"],
    yerr=1.96 * np.sqrt(rates["mean"] * (1 - rates["mean"]) / rates["count"]),
    color=[GREY, AMBER, BLUE, GREEN],
    width=0.6,
    error_kw={"lw": 1, "ecolor": INK, "capsize": 3},
)
for x, v in enumerate(rates["mean"]):
    ax.text(x, 0.004, f"{v:.2%}", ha="center", fontsize=9, color="white")
ax.set_xticks(range(ARMS), ["Control", "A", "B", "C"])
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylabel("conversion in 28 days")
ax.set_title("Conversion by arm (line: 95% interval)")
ax.grid(axis="x", visible=False)
ax = axes[1]
for y, (variant, colour) in enumerate(zip(list(VARIANTS)[::-1], (GREEN, BLUE, AMBER))):
    r = primary[variant]
    ax.plot(
        [
            100 * (r.extra["difference"] - Z_FAMILY * r.extra["se"]),
            100 * (r.extra["difference"] + Z_FAMILY * r.extra["se"]),
        ],
        [y, y],
        color=colour,
        lw=1.2,
    )
    ax.plot([100 * r.ci[0], 100 * r.ci[1]], [y, y], color=colour, lw=4, alpha=0.55)
    ax.scatter(100 * r.extra["difference"], y, color=colour, zorder=3)
    ax.scatter(
        100 * as_logged[variant].extra["difference"],
        y + 0.22,
        marker="x",
        color=INK,
        s=28,
        zorder=3,
        label="as logged, before the repair" if y == 2 else None,
    )
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(3), [v.split(" · ")[0] for v in list(VARIANTS)[::-1]])
ax.set_ylim(-0.6, 2.7)
ax.set_xlabel("difference with the control, percentage points")
ax.set_title("Lift in conversion (thick: 95% interval; thin: corrected for three tests)")
ax.legend(fontsize=8, loc="lower right")
ax.grid(axis="y", visible=False)
plt.show()
guide(
    verdict.assign(
        control=verdict["control"].map("{:.2%}".format),
        conversion=verdict["conversion"].map("{:.2%}".format),
        **{
            "difference, points": verdict["difference, points"].map("{:+.2f}".format),
            "relative risk": verdict["relative risk"].map("{:.2f}".format),
            "odds ratio": verdict["odds ratio"].map("{:.2f}".format),
            "Cohen's h": verdict["Cohen's h"].map("{:.3f}".format),
            "z": verdict["z"].map("{:.2f}".format),
            "p": verdict["p"].map(stats.fmt_p),
            "p, Bonferroni": verdict["p, Bonferroni"].map(stats.fmt_p),
            "p, Holm": verdict["p, Holm"].map(stats.fmt_p),
        },
    ).reset_index()
)
best = verdict["difference, points"].idxmax()
primary[best].show(
    "The two-proportion z-test: is conversion different in a variant?",
    why="each arm gives a proportion: accounts that subscribed over accounts in the arm. The z-test asks whether the difference between two proportions is larger than "
    "the differences that chance alone produces between two samples of this size. The z is the difference divided by its standard error; the p-value is how often chance "
    "alone would give a z at least this far from zero. The interval says how large the lift plausibly is, which matters more than whether it is zero.",
    good="a p-value under the threshold AND an interval whose lower end is still worth having.",
    bad="reading 'p = 0.06' as 'almost works' or 'p = 0.20' as 'does not work'. A p-value above the threshold means this experiment could not tell; it does not mean the effect is zero.",
    here=f"(the result shown is {best} against the control.) Conversion goes from {verdict.loc[best, 'control']:.2%} to {verdict.loc[best, 'conversion']:.2%}: {verdict.loc[best, 'difference, points']:+.2f} points, with a 95% interval of "
    f"{verdict.loc[best, '95% interval']}. As a relative risk that is {verdict.loc[best, 'relative risk']:.2f}: an account is {verdict.loc[best, 'relative risk'] - 1:.0%} more likely to subscribe. The odds ratio, {verdict.loc[best, 'odds ratio']:.2f}, "
    f"is almost the same number, as it always is when the outcome is rare. Cohen's h is {verdict.loc[best, chr(67) + 'ohen' + chr(39) + 's h']:.3f}, 'negligible' on the textbook scale, and in line with the {ex.cohen_h(base_rate + mde_four, base_rate):.3f} that the design gave as the smallest effect it could detect. "
    f"The other two variants are in the table: "
    + "; ".join(
        f"{v.split(' · ')[0]} {verdict.loc[v, 'difference, points']:+.2f} points (p {stats.fmt_p(verdict.loc[v, 'p'])})"
        for v in VARIANTS
        if v != best
    )
    + ".",
    plain=f"with the best variant about {1000 * verdict.loc[best, 'conversion']:.0f} of every 1,000 free visitors subscribe in a month, where {1000 * verdict.loc[best, 'control']:.0f} did before. The test says a gap that size is very unlikely to be luck.",
    topics=["two-proportion z-test", "A/B test of models"],
)
a_name = list(VARIANTS)[0]
bug_added = as_logged[a_name].extra["difference"] - without_bug[a_name].extra["difference"]
explain(
    "Three comparisons, one error rate: Bonferroni and Holm",
    why="each test has a 5% chance of a false alarm when nothing is going on. With three variants there are three chances, and the chance that AT LEAST ONE variant "
    "looks like a winner by luck is close to 14%. A correction brings that family-wise error rate back to 5%. Bonferroni multiplies every p-value by the number of "
    "tests. Holm is the same idea applied in steps: the smallest p-value is multiplied by 3, the next by 2, the last by 1, and an adjusted value is never allowed to be "
    "smaller than the one before it. Holm gives the same guarantee as Bonferroni and is never stricter, so there is no reason to prefer Bonferroni except simplicity.",
    good="conclusions that do not change between the raw and the corrected p-values: the effect is clear enough not to depend on the bookkeeping.",
    bad="reporting the uncorrected p-value of the best of several variants as if it had been the only one tested.",
    here=f"raw p-values: {', '.join(f'{v.split(chr(32))[0]} {stats.fmt_p(verdict.loc[v, chr(112)])}' for v in VARIANTS)}. Bonferroni: {', '.join(stats.fmt_p(p) for p in verdict['p, Bonferroni'])}. Holm: {', '.join(stats.fmt_p(p) for p in verdict['p, Holm'])}. "
    f"{' and '.join(v.split(' · ')[0] for v in passes) if passes else 'No variant'} pass{'es' if len(passes) == 1 else ''} at 5% after correction. In the chart the thin lines are the intervals that go with the corrected threshold "
    f"(±{Z_FAMILY:.2f} standard errors where an uncorrected interval uses 1.96). Variant A is the instructive case. As it was logged, with the SRM, its lift was {100 * as_logged[a_name].extra['difference']:+.2f} points "
    f"with p {stats.fmt_p(as_logged[a_name].p)} (the crosses): the kind of number that gets called 'marginally significant'. With the day removed it is {verdict.loc[a_name, 'difference, points']:+.2f} points, p {stats.fmt_p(verdict.loc[a_name, 'p'])}. "
    f"The simulator can replay the same month with the logging fixed, which no real team can: {100 * without_bug[a_name].extra['difference']:+.2f} points, p {stats.fmt_p(without_bug[a_name].p)}. "
    f"So the logging fault alone added {100 * bug_added:.2f} points to A, {bug_added / as_logged[a_name].extra['difference']:.0%} of its apparent lift, and the repair recovers nearly the bug-free figure.",
    plain=f"test three things and one of them will look good by luck more often than you think. The correction asks for stronger evidence from each. {len(passes)} of the three new rows clear{'s' if len(passes) == 1 else ''} the bar; "
    f"for version A, about {bug_added / as_logged[a_name].extra['difference']:.0%} of what made it look promising was the logging fault.",
    topics=["Bonferroni", "Holm"],
)


# %% [markdown]
# ### 10.3 · Money and behaviour: Welch's t-test, Dunnett's test, Cohen's d and eta squared

# %%
in_arm = {name: kept[kept["arm"] == name] for name in ARM_NAMES}
revenue_by_arm = {name: in_arm[name]["revenue"].to_numpy() for name in ARM_NAMES}
finished_by_arm = {name: in_arm[name]["finished"].to_numpy().astype(float) for name in ARM_NAMES}
welch = {
    variant: stats.two_means(revenue_by_arm[variant], revenue_by_arm[CONTROL], equal_var=False) for variant in VARIANTS
}
dunnett_table = ex.dunnett(revenue_by_arm, CONTROL, seed=SEED)
variance_ratio = dunnett_table.attrs["variance ratio"]
many_to_one = dunnett_table.set_index("variant")
welch_bonferroni = ex.adjust(np.array([welch[v].p for v in VARIANTS]), "bonferroni")
money = pd.DataFrame(
    {
        "revenue per account": [revenue_by_arm[v].mean() for v in VARIANTS],
        "difference with the control": [welch[v].extra["diff"] for v in VARIANTS],
        "Welch 95% interval": [f"{welch[v].ci[0]:+.2f} to {welch[v].ci[1]:+.2f}" for v in VARIANTS],
        "Cohen's d": [welch[v].effect for v in VARIANTS],
        "p, Welch": [welch[v].p for v in VARIANTS],
        "p, Welch x 3 (Bonferroni)": welch_bonferroni,
        "p, Dunnett": many_to_one.loc[list(VARIANTS), "p (Dunnett)"].to_numpy(),
        "Dunnett interval": [f"{many_to_one.loc[v, 'low']:+.2f} to {many_to_one.loc[v, 'high']:+.2f}" for v in VARIANTS],
    },
    index=list(VARIANTS),
)
classic_anova = groups.anova(finished_by_arm)
arm_effect = (
    classic_anova if classic_anova.assumptions_hold else groups.welch_anova(finished_by_arm)
)  # Welch's version when the variances differ
dunnett_text = ", ".join(f"{v.split(' · ')[0]} {stats.fmt_p(money.loc[v, 'p, Dunnett'])}" for v in VARIANTS)
eta_finished, omega_finished = groups.eta_squared(finished_by_arm)
eta_converted, _ = groups.eta_squared({name: in_arm[name]["converted"].to_numpy().astype(float) for name in ARM_NAMES})
finished_d = {variant: stats.cohen_d(finished_by_arm[variant], finished_by_arm[CONTROL]) for variant in VARIANTS}
payers = float((revenue_by_arm[CONTROL] > 0).mean())

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.3), gridspec_kw={"wspace": 0.42})
ax = axes[0]
values, counts = np.unique(np.round(revenue_by_arm[CONTROL], 2), return_counts=True)
ax.bar(range(len(values)), counts / counts.sum(), color=GREY, width=0.6)
for x, c in enumerate(counts / counts.sum()):
    ax.text(x, c + 0.02, f"{c:.1%}", ha="center", fontsize=9)
ax.set_xticks(range(len(values)), [f"${v:,.2f}" for v in values])
ax.set_ylim(0, 1.12)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("billed to an account of the control in 28 days")
ax.set_title("Revenue per account is mostly zeros")
ax.grid(axis="x", visible=False)
ax = axes[1]
for y, (variant, colour) in enumerate(zip(list(VARIANTS)[::-1], (GREEN, BLUE, AMBER))):
    ax.plot([many_to_one.loc[variant, "low"], many_to_one.loc[variant, "high"]], [y, y], color=colour, lw=1.2)
    ax.plot(list(welch[variant].ci), [y, y], color=colour, lw=4, alpha=0.55)
    ax.scatter(welch[variant].extra["diff"], y, color=colour, zorder=3)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(3), [v.split(" · ")[0] for v in list(VARIANTS)[::-1]])
ax.set_ylim(-0.6, 2.6)
ax.xaxis.set_major_formatter(lambda v, _: f"${v:.2f}")
ax.set_xlabel("difference with the control, per account")
ax.set_title("Revenue (thick: Welch; thin: Dunnett)")
ax.grid(axis="y", visible=False)
ax = axes[2]
means = [finished_by_arm[name].mean() for name in ARM_NAMES]
ax.bar(
    range(ARMS),
    means,
    yerr=[1.96 * finished_by_arm[name].std(ddof=1) / np.sqrt(len(finished_by_arm[name])) for name in ARM_NAMES],
    color=[GREY, AMBER, BLUE, GREEN],
    width=0.6,
    error_kw={"lw": 1, "ecolor": INK, "capsize": 3},
)
for x, v in enumerate(means):
    ax.text(x, 0.25, f"{v:.2f}", ha="center", fontsize=9, color="white")
ax.set_xticks(range(ARMS), ["Control", "A", "B", "C"])
ax.set_ylabel("titles finished per account")
ax.set_title("What precedes a subscription")
ax.grid(axis="x", visible=False)
plt.show()
guide(
    money.assign(
        **{
            "revenue per account": money["revenue per account"].map("${:.2f}".format),
            "difference with the control": money["difference with the control"].map("${:+.2f}".format),
            "Cohen's d": money["Cohen's d"].map("{:.3f}".format),
            "p, Welch": money["p, Welch"].map(stats.fmt_p),
            "p, Welch x 3 (Bonferroni)": money["p, Welch x 3 (Bonferroni)"].map(stats.fmt_p),
            "p, Dunnett": money["p, Dunnett"].map(stats.fmt_p),
        }
    ).reset_index(names="variant")
)
welch[best].show(
    "Revenue per account: Welch's t-test and Cohen's d",
    why="conversion counts subscribers; revenue also counts what they pay, and an annual plan bills eight times a monthly one. Revenue per account is a mean, so the "
    "test is a t-test. Welch's version does not assume that the two arms have the same variance, which is the safe choice for money. Its effect size, Cohen's d, is the "
    "difference between the two means in units of their standard deviation.",
    good="a clear p-value with an interval that excludes zero. The t-test needs the MEAN to be roughly normal, not the data, and with thousands of accounts per arm it is.",
    bad="concluding from the shape of the left chart that a t-test cannot be used here, or reading the d as 'no effect'.",
    here=f"(shown: {best} against the control.) {1 - payers:.1%} of the accounts of the control paid nothing, and those who paid were billed $14.99 or $119.88: nothing like a bell curve, and a skewness above 7. "
    f"The mean of {len(revenue_by_arm[CONTROL]):,} such accounts is still close to normal, which is what the check verifies. Revenue per account goes from ${revenue_by_arm[CONTROL].mean():.2f} to ${revenue_by_arm[best].mean():.2f}, "
    f"{welch[best].extra['diff'] / revenue_by_arm[CONTROL].mean():+.0%}. The d is {welch[best].effect:.3f}: the gain is {welch[best].effect:.0%} of one standard deviation of revenue, because that standard deviation is dominated by who "
    f"happens to buy an annual plan. Small d, real money: the same {welch[best].extra['diff']:.2f} dollars is earned on every one of the accounts that pass through the home page each month.",
    plain=f"each free visitor is worth about ${revenue_by_arm[CONTROL].mean():.2f} in their first month today and about ${revenue_by_arm[best].mean():.2f} with the best row. Most pay nothing either way; the difference comes from a few more of them subscribing.",
    topics=["Cohen's d"],
)
explain(
    "Dunnett's test: several variants against one control",
    why="Bonferroni treats the three comparisons as if they had nothing to do with each other. They do: all three use the same control, so when the control happens to "
    "come out low, all three variants look good together. Dunnett's test is built for exactly this design, many treatments against one control. It works out how the "
    "three statistics move together and gives each comparison a p-value and an interval that keep the family-wise error at 5%, with a little less penalty than Bonferroni.",
    good="arms of similar size and similar variance, which is what the test assumes; then its p-values are at most as large as Bonferroni's.",
    bad="using Dunnett when every pair of arms is to be compared (that is Tukey's job), or when the variances differ wildly between arms.",
    here=f"the assumption is checked first, and it is not exactly met: the largest variance among the four arms is {variance_ratio:.2f} times the smallest, because in data that is mostly zeros the variance rises with the mean. "
    f"With arms of equal size a ratio like that barely affects the test, and there is a cross-check that does not need the assumption: three Welch tests with Bonferroni. Dunnett's p-values for revenue are {dunnett_text}; "
    f"Welch with Bonferroni gives {', '.join(stats.fmt_p(p) for p in welch_bonferroni)}. The two agree on every decision, and Dunnett's smaller penalty is visible only in the least clear comparison (A). With three variants the "
    "gain is modest; it grows with the number of arms. "
    f"In the middle chart the thin lines are Dunnett's intervals: wider than the uncorrected ones, as a family of three requires.",
    plain="when several new versions are compared with the same old one, there is a test made for that. Here it says the same as the simpler correction: B and C earn more per visitor, A cannot be told from the control.",
    topics=["Dunnett's test"],
)
arm_effect.show(
    "Eta squared: how much of what accounts do is explained by the arm they were in",
    why="a p-value says whether the arms differ. Eta squared says how much of the total variation between accounts the arms account for: the variance between the "
    "arm means divided by the total variance, between 0 and 1. It answers a question people often confuse with significance: of everything that makes one account "
    "finish more titles than another, how much is the home row?",
    good="for an experiment on a product, a small eta squared is normal and not a failure: accounts differ enormously for reasons no page controls.",
    bad="expecting a large share. A page that explained half of the variance in behaviour would be a page that overrode people's own interests.",
    here=f"({arm_effect.test} on titles finished per account across the four arms"
    + (
        ""
        if classic_anova.assumptions_hold
        else "; the classical ANOVA assumes equal variances, the check fails, and Welch's version is used in its place"
    )
    + f".) The difference is beyond doubt, and the arm explains {eta_finished:.2%} of the variance in titles finished "
    f"(omega squared, the less optimistic version, {omega_finished:.2%}). For conversion the share is {eta_converted:.3%}. As Cohen's d, the best variant moves titles finished by {max(finished_d.values()):.2f} standard deviations: "
    f"{finished_by_arm[CONTROL].mean():.2f} to {max(finished_by_arm[v].mean() for v in VARIANTS):.2f} titles per account. Certain, small for any one account, and large when multiplied by every account.",
    plain="the new row changes what people do a little, for sure. Whether somebody finishes two courses or ten still depends almost entirely on the person.",
    topics=["eta squared"],
)

# %% [markdown]
# ### 10.4 · Many measures at once: Benjamini-Hochberg

# %%
MEASURES = {
    "conversion": ("share", "converted", "moves"),
    "revenue per account": ("mean", "revenue", "moves"),
    "titles finished": ("mean", "finished", "moves"),
    "titles started": ("mean", "started", "moves"),
    "minutes watched": ("mean", "minutes", "moves"),
    "CTR of the row": ("ratio", ("row_clicks", "visits"), "moves"),
    "saved to 'My list'": ("share", "saved", "moves"),
    "new accounts activated in 7 days": ("share", "activated", "moves"),
    "visits": ("mean", "visits", "cannot move"),
    "search sessions": ("mean", "search_sessions", "cannot move"),
    "support tickets": ("mean", "tickets", "cannot move"),
    "e-mail unsubscribes": ("share", "unsubscribed", "cannot move"),
    "rated the app": ("share", "rated_app", "cannot move"),
}


def compare(frame: pd.DataFrame, variant: str, kind: str, column) -> tuple[float, float]:
    """Difference with the control and its p-value, with the test that suits the kind of measure."""
    a, b = frame[frame["arm"] == CONTROL], frame[frame["arm"] == variant]
    if kind == "share":
        a, b = a[column].dropna().astype(float), b[column].dropna().astype(float)
        result = ex.two_proportions(int(a.sum()), len(a), int(b.sum()), len(b))
        return result.extra["difference"], result.p
    if kind == "ratio":
        result = ex.ratio_z(
            a[column[0]].to_numpy(), a[column[1]].to_numpy(), b[column[0]].to_numpy(), b[column[1]].to_numpy()
        )
        return result["difference"], result["p"]
    result = stats.two_means(b[column].to_numpy(), a[column].to_numpy(), equal_var=False)
    return result.extra["diff"], result.p


family = pd.DataFrame(
    [
        {
            "measure": name,
            "variant": variant.split(" · ")[0],
            "the simulator says it": moves,
            **dict(zip(("difference", "p"), compare(kept, variant, kind, column))),
        }
        for name, (kind, column, moves) in MEASURES.items()
        for variant in VARIANTS
    ]
)
for method, column in (("bonferroni", "p, Bonferroni"), ("holm", "p, Holm"), ("bh", "p, Benjamini-Hochberg")):
    family[column] = ex.adjust(family["p"].to_numpy(), method)
m_tests = len(family)
nulls = family["the simulator says it"] == "cannot move"
counts = pd.DataFrame(
    {
        "declared different": [
            int((family[c] < ALPHA).sum()) for c in ("p", "p, Bonferroni", "p, Holm", "p, Benjamini-Hochberg")
        ],
        "of them, on measures that cannot move": [
            int(((family[c] < ALPHA) & nulls).sum()) for c in ("p", "p, Bonferroni", "p, Holm", "p, Benjamini-Hochberg")
        ],
    },
    index=["no correction", "Bonferroni", "Holm", "Benjamini-Hochberg"],
)
ordered = family.sort_values("p").reset_index(drop=True)

# the same month again and again: same accounts, same arms, the faulty day dropped, new luck each time
REPLAYS = 300
again = exp.replay(pages, arm, replays=REPLAYS, drop_day=bad_day)


def replayed(metric: str) -> tuple[np.ndarray, np.ndarray]:
    """For every replay and variant: difference of means with the control, and the p-value of a z-test on it."""
    n = again["n"]
    mean = again[metric] / n
    variance = (again[metric + "_sq"] - again[metric] ** 2 / n) / (n - 1)
    difference = mean[:, 1:] - mean[:, [0]]
    z = difference / np.sqrt(variance[:, 1:] / n[1:] + variance[:, [0]] / n[0])
    return difference, 2 * st.norm.sf(np.abs(z))


CANNOT_MOVE = [
    "tickets",
    "unsubscribed",
    "rated_app",
]  # visits and searches are left out: they follow who visits, which is the same in every replay
CAN_MOVE = ["converted", "revenue", "finished", "started", "minutes", "row_clicks", "saved"]
replay_p = np.hstack([replayed(metric)[1] for metric in CAN_MOVE + CANNOT_MOVE])  # replays x 30 comparisons
is_null = np.repeat([False] * len(CAN_MOVE) + [True] * len(CANNOT_MOVE), 3)
alarms = {}
for method in ("none", "bonferroni", "holm", "bh"):
    adjusted = replay_p if method == "none" else np.vstack([ex.adjust(row, method) for row in replay_p])
    declared = adjusted < ALPHA
    false_ones = (declared & is_null).sum(1)
    alarms[method] = {
        "replays with at least one false alarm": float((false_ones > 0).mean()),
        "false alarms per replay": float(false_ones.mean()),
        "real effects found, of 21": float((declared & ~is_null).sum(1).mean()),
        "share of the declared that are false": float((false_ones / np.maximum(declared.sum(1), 1)).mean()),
    }
alarms = pd.DataFrame(alarms).T.rename(
    index={"none": "no correction", "bonferroni": "Bonferroni", "holm": "Holm", "bh": "Benjamini-Hochberg"}
)

fig, ax = plt.subplots(figsize=(10.4, 3.6))
rank = np.arange(1, m_tests + 1)
FLOOR = 1e-12  # smaller p-values are drawn at the floor
ax.scatter(
    rank,
    ordered["p"].clip(lower=FLOOR),
    c=[AMBER if v == "cannot move" else BLUE for v in ordered["the simulator says it"]],
    s=26,
    zorder=3,
)
ax.plot(rank, ALPHA * rank / m_tests, color=GREEN, lw=1.2, label="Benjamini-Hochberg: 0.05 x rank / number of tests")
ax.axhline(ALPHA, color=GREY, lw=1.0, ls="--", label="no correction: 0.05")
ax.axhline(ALPHA / m_tests, color=INK, lw=1.0, ls=":", label=f"Bonferroni: 0.05 / {m_tests}")
ax.set_yscale("log")
ax.set_ylim(FLOOR / 3, 2)
ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1], ["1e-12 or less", "1e-9", "1e-6", "0.001", "1"])
ax.set_xlabel(f"the {m_tests} comparisons, from smallest to largest p-value (amber: measures a home row cannot move)")
ax.set_ylabel("p-value (log scale)")
ax.set_title("One experiment, many p-values")
ax.legend(fontsize=8, loc="lower right")
plt.show()
guide(counts.reset_index(names="correction"))
guide(
    alarms.assign(
        **{
            "replays with at least one false alarm": alarms["replays with at least one false alarm"].map("{:.0%}".format),
            "false alarms per replay": alarms["false alarms per replay"].map("{:.2f}".format),
            "real effects found, of 21": alarms["real effects found, of 21"].map("{:.1f}".format),
            "share of the declared that are false": alarms["share of the declared that are false"].map("{:.1%}".format),
        }
    ).reset_index(names=f"over {REPLAYS} replays of the same month")
)
false_raw = family[nulls & (family["p"] < ALPHA)]
activation_a = family[(family["measure"] == "new accounts activated in 7 days") & (family["variant"] == "A")].iloc[0]
explain(
    "Benjamini-Hochberg and the false discovery rate",
    why=f"the dashboard of an experiment shows many measures for each variant: here {len(MEASURES)} measures and three variants, {m_tests} comparisons. At 5% each, about two of them will "
    "come out 'significant' by chance alone even if nothing happened. Bonferroni and Holm protect against having even ONE false alarm in the whole family, which is the "
    "right standard for the measure that decides a launch and too strict for a list of secondary measures: real effects get thrown away. Benjamini-Hochberg controls "
    "something else, the false discovery rate: among the comparisons declared different, at most about 5% are expected to be false. It sorts the p-values, and compares the "
    "smallest with 0.05/m, the second with 2 x 0.05/m, and so on (the green line); everything up to the last point under the line is declared different.",
    good="using each correction for what it is for: family-wise control (Holm) for the primary decision, false discovery control (Benjamini-Hochberg) for exploring the rest.",
    bad="reading a wall of uncorrected p-values and telling a story about every one under 0.05.",
    here=f"five of the measures are things a home row cannot move (visits, searches, tickets, unsubscribes, ratings): the simulator draws them the same way in every arm, so any 'effect' on them is a false alarm by construction. "
    f"In this experiment (first table), {counts.loc['no correction', 'declared different']} of the {m_tests} comparisons are under 0.05 without correction, "
    + (
        f"{len(false_raw)} of them on those measures ({', '.join(f'{r.measure}, {r.variant}: p {stats.fmt_p(r.p)}' for r in false_raw.itertuples())}). "
        if len(false_raw)
        else "none of them on those measures: this month chance was kind. "
    )
    + f"Bonferroni keeps {counts.loc['Bonferroni', 'declared different']}, Holm {counts.loc['Holm', 'declared different']} and Benjamini-Hochberg {counts.loc['Benjamini-Hochberg', 'declared different']}. One month is one draw, so the second table replays "
    f"the same month {REPLAYS} times with new luck. For the replays the family is {replay_p.shape[1]} comparisons, {int(is_null.sum())} of them on measures that cannot move. Without correction, {alarms.loc['no correction', 'replays with at least one false alarm']:.0%} of the replays show at least one "
    f"'significant' change in one of those: a team that reads raw p-values would chase a ghost in about one experiment out of {1 / alarms.loc['no correction', 'replays with at least one false alarm']:.0f}. Bonferroni and Holm bring that down to {alarms.loc['Bonferroni', 'replays with at least one false alarm']:.0%} and {alarms.loc['Holm', 'replays with at least one false alarm']:.0%}, "
    f"and find {alarms.loc['Bonferroni', 'real effects found, of 21']:.1f} and {alarms.loc['Holm', 'real effects found, of 21']:.1f} of the 21 real effects. Benjamini-Hochberg finds {alarms.loc['Benjamini-Hochberg', 'real effects found, of 21']:.1f} of them; "
    f"it lets a false alarm through in {alarms.loc['Benjamini-Hochberg', 'replays with at least one false alarm']:.0%} of the replays, and what it promises holds: of everything it declares, {alarms.loc['Benjamini-Hochberg', 'share of the declared that are false']:.1%} is false on average, well under the 5% it guarantees (the guarantee is a ceiling; when most comparisons hide a real effect, the actual share is lower). "
    f"The guardrails of this experiment are clean after any of the corrections. One comparison is a true 'no effect' of a different kind: variant A and the activation of new accounts. A shows today's row to accounts "
    f"without history, so it cannot change what new accounts do; its measured difference is {100 * activation_a['difference']:+.1f} points (p {stats.fmt_p(activation_a['p'])}).",
    plain="look at enough numbers and some will look exciting by accident. For the one number that decides, demand strong proof. For the long list of others, use a rule that lets the real effects through and keeps the share of flukes low.",
    topics=["Benjamini-Hochberg"],
)

# %% [markdown]
# ### 10.5 · What only a simulation can show: the true effects, and the same month replayed

# %%
truth = exp.potential(pages, replays=20).reindex(
    ARM_NAMES
)  # every arm shown to ALL eligible accounts, with the same luck: the effect an experiment estimates
true_lift = (truth["converted"] - truth.loc[CONTROL, "converted"]).drop(CONTROL)
lift_draws, lift_p = replayed("converted")  # replays x 3 variants
holm_p = np.vstack([ex.adjust(row, "holm") for row in lift_p])
detected = holm_p < ALPHA
replay_view = pd.DataFrame(
    {
        "true lift, points": 100 * true_lift.to_numpy(),
        "measured here": [100 * primary[v].extra["difference"] for v in VARIANTS],
        "95% interval": [f"{100 * primary[v].ci[0]:+.2f} to {100 * primary[v].ci[1]:+.2f}" for v in VARIANTS],
        "interval contains the truth": [
            "yes" if primary[v].ci[0] <= true_lift[v] <= primary[v].ci[1] else "no" for v in VARIANTS
        ],
        "average over the replays": 100 * lift_draws.mean(0),
        "spread between replays (sd)": 100 * lift_draws.std(0, ddof=1),
        "replays in which it is detected": detected.mean(0),
        "average measured lift when detected": [
            100 * lift_draws[detected[:, k], k].mean() if detected[:, k].any() else np.nan for k in range(3)
        ],
    },
    index=list(VARIANTS),
)
b_over_c = float((lift_draws[:, 1] > lift_draws[:, 2]).mean())
se_bc = np.sqrt(
    sum(
        again["converted"][:, k] / again["n"][k] * (1 - again["converted"][:, k] / again["n"][k]) / again["n"][k]
        for k in (2, 3)
    )
)
bc_significant = float((np.abs(lift_draws[:, 1] - lift_draws[:, 2]) / se_bc > 1.96).mean())
a_wins = float((lift_draws.argmax(1) == 0).mean())

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
edges = np.linspace(100 * lift_draws.min() - 0.05, 100 * lift_draws.max() + 0.05, 34)
for k, (ax, variant, colour) in enumerate(zip(axes, VARIANTS, (AMBER, BLUE, GREEN))):
    ax.hist(
        [100 * lift_draws[~detected[:, k], k], 100 * lift_draws[detected[:, k], k]],
        bins=edges,
        stacked=True,
        color=[GREY, colour],
        label=["not detected", "detected (Holm, 5%)"],
    )
    ax.axvline(100 * true_lift[variant], color=INK, lw=1.4)
    ax.axvline(100 * primary[variant].extra["difference"], color=INK, lw=1.2, ls="--")
    ax.set_title(f"{variant}: true lift {100 * true_lift[variant]:+.2f} points")
    ax.set_xlabel("lift measured in one replay, points")
    ax.legend(fontsize=7.5, loc="upper left")
axes[0].set_ylabel(f"of {REPLAYS} replays")
plt.show()
guide(
    replay_view.assign(
        **{
            "true lift, points": replay_view["true lift, points"].map("{:+.2f}".format),
            "measured here": replay_view["measured here"].map("{:+.2f}".format),
            "average over the replays": replay_view["average over the replays"].map("{:+.2f}".format),
            "spread between replays (sd)": replay_view["spread between replays (sd)"].map("{:.2f}".format),
            "replays in which it is detected": replay_view["replays in which it is detected"].map("{:.0%}".format),
            "average measured lift when detected": replay_view["average measured lift when detected"].map(
                lambda v: "" if pd.isna(v) else f"{v:+.2f}"
            ),
        }
    ).reset_index(names="variant")
)
a_row, b_row, c_row = (replay_view.loc[v] for v in VARIANTS)
contained = int((replay_view["interval contains the truth"] == "yes").sum())
typical_sd = float(replay_view["spread between replays (sd)"].mean())
inflation = a_row["average measured lift when detected"] / a_row["true lift, points"]
explain(
    "The experiment that was run is one draw from many that could have been",
    why="an experiment gives one number per variant, and it is natural to treat that number as the effect. It is an estimate: the true effect plus the luck of which "
    "accounts happened to subscribe that month. In real life the true effect is never seen. Here it is: the simulator can show every home page to all eligible accounts "
    "with the same luck (the solid lines), and it can run the same month again and again with new luck (the histograms; the dashed line is the month that was analysed above).",
    good="estimates centred on the truth, intervals that contain it, and a design that detects the effects worth having most of the time.",
    bad="a variant that only sometimes clears the bar, and looks much better than it is whenever it does.",
    here=f"the true lifts are {', '.join(f'{v.split(chr(32))[0]} {100 * true_lift[v]:+.2f}' for v in VARIANTS)} points. The experiment's intervals contain the truth for "
    f"{'all three' if contained == 3 else f'{contained} of the three'} variants, and over the replays the estimates average the truth: the method is unbiased. What one month can tell is another matter: "
    f"the estimate moves by about {typical_sd:.2f} points from one replay to the next, {typical_sd / replay_view['true lift, points'].max():.0%} to {typical_sd / replay_view['true lift, points'].min():.0%} of the effects being measured. B is detected in {b_row['replays in which it is detected']:.0%} of the replays and C in "
    f"{c_row['replays in which it is detected']:.0%}, close to what the power analysis of chapter 9 promised for lifts near the MDE. A, whose true lift is real and half the size, is detected in {a_row['replays in which it is detected']:.0%}: "
    f"'not significant' was the likelier outcome for it, and it says the experiment was too small for an effect of that size, not that the effect is zero. When A does get detected, its measured lift averages "
    f"{a_row['average measured lift when detected']:+.2f} points, {inflation:.1f} times the truth: an underpowered comparison only clears the bar when luck inflates it, "
    f"so the effects it 'finds' are exaggerated. Finally the order: B is truly better than C by {100 * (true_lift.iloc[1] - true_lift.iloc[2]):.2f} points, and the experiment measures B above C in {b_over_c:.0%} of the replays, "
    f"little better than a coin. A direct test between the two comes out significant in {bc_significant:.0%} of them.",
    plain=f"run the same test again in a parallel world and the numbers come out different. The two good versions usually pass; which of them looks best is mostly luck. The weaker version usually fails the test even though it does help a little, "
    f"and on the occasions it passes it looks {inflation:.1f} times as good as it is.",
)

# %% [markdown]
# ### 10.6 · The decision: clicks, the offline ranking, and the simplest model that passes

# %%
ctr = kept.groupby("arm")[["row_clicks", "visits"]].sum().reindex(ARM_NAMES)
ctr = ctr["row_clicks"] / ctr["visits"]
finish_of_row = kept.groupby("arm")[["home_finished", "home_started"]].sum().reindex(ARM_NAMES)
finish_of_row = finish_of_row["home_finished"] / finish_of_row["home_started"]
offline = {
    CONTROL: table.loc[LEAGUE[0], "NDCG@K"],
    **{variant: table.loc[model_name, "NDCG@K"] for variant, model_name in VARIANTS.items()},
}
b_name, c_name = list(VARIANTS)[1], list(VARIANTS)[2]
b_vs_c = ex.two_proportions(
    int(in_arm[c_name]["converted"].sum()), len(in_arm[c_name]), int(in_arm[b_name]["converted"].sum()), len(in_arm[b_name])
)
to_separate = ex.sample_size(
    float(truth.loc[c_name, "converted"]), float(true_lift[b_name] - true_lift[c_name]), ALPHA, POWER
)
scorecard = pd.DataFrame(
    {
        "NDCG offline": pd.Series(offline),
        "CTR of the row": ctr,
        "row titles that get finished": finish_of_row,
        "lift in conversion, points": pd.Series(
            {CONTROL: 0.0, **{v: 100 * primary[v].extra["difference"] for v in VARIANTS}}
        ),
        "p, Holm": pd.Series({CONTROL: np.nan, **verdict["p, Holm"].to_dict()}),
        "true lift, points": pd.Series({CONTROL: 0.0, **(100 * true_lift).to_dict()}),
        "seconds per 1,000 accounts": pd.Series({CONTROL: 0.0, **shadow["seconds per 1,000 accounts"].to_dict()}),
    }
).reindex(ARM_NAMES)

fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.3), gridspec_kw={"wspace": 0.42})
palette = [GREY, AMBER, BLUE, GREEN]
ax = axes[0]
ax.bar(range(ARMS), ctr, color=palette, width=0.6)
for x, v in enumerate(ctr):
    ax.text(x, v + 0.005, f"{v:.0%}", ha="center", fontsize=9)
ax.set_xticks(range(ARMS), ["Control", "A", "B", "C"])
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0, ctr.max() * 1.15)
ax.set_title("Clicks: visits in which the row is used")
ax.grid(axis="x", visible=False)
ax = axes[1]
ax.bar(range(ARMS), finish_of_row, color=palette, width=0.6)
for x, v in enumerate(finish_of_row):
    ax.text(x, v + 0.012, f"{v:.0%}", ha="center", fontsize=9)
ax.set_xticks(range(ARMS), ["Control", "A", "B", "C"])
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_ylim(0, 1.0)
ax.set_title("Of the titles started from the row, finished")
ax.grid(axis="x", visible=False)
ax = axes[2]
for k, name in enumerate(ARM_NAMES):
    lift = scorecard.loc[name, "lift in conversion, points"]
    if name != CONTROL:
        ax.plot([offline[name]] * 2, [100 * primary[name].ci[0], 100 * primary[name].ci[1]], color=palette[k], lw=1.4)
    ax.scatter(offline[name], lift, color=palette[k], s=50, zorder=3)
    ax.scatter(offline[name], scorecard.loc[name, "true lift, points"], marker="_", color=INK, s=160, zorder=4)
    ax.annotate(
        name.split(" · ")[0],
        (offline[name], lift),
        textcoords="offset points",
        xytext=(7, 6 if name == CONTROL else -3),
        fontsize=8.5,
    )
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel("NDCG offline (chapter 7)")
ax.set_ylabel("lift in conversion, points")
ax.set_title("Offline score and online lift (dash: truth)")
plt.show()
guide(
    scorecard.assign(
        **{
            "NDCG offline": scorecard["NDCG offline"].map("{:.3f}".format),
            "CTR of the row": scorecard["CTR of the row"].map("{:.1%}".format),
            "row titles that get finished": scorecard["row titles that get finished"].map("{:.0%}".format),
            "lift in conversion, points": scorecard["lift in conversion, points"].map("{:+.2f}".format),
            "p, Holm": scorecard["p, Holm"].map(lambda v: "" if pd.isna(v) else stats.fmt_p(v)),
            "true lift, points": scorecard["true lift, points"].map("{:+.2f}".format),
            "seconds per 1,000 accounts": scorecard["seconds per 1,000 accounts"].map("{:.2f}".format),
        }
    ).reset_index(names="arm")
)
SHIPPED = b_name
explain(
    "The decision, by the rule written in chapter 2, and Occam's razor",
    why="the rule was: ship a variant whose conversion beats the control at 5% after correcting for three variants, with arms of the right size and clean guardrails; "
    "and if several pass and the experiment cannot tell them apart, ship the simplest. That last clause is Occam's razor: between explanations, or models, that the "
    "evidence does not separate, prefer the one with fewer parts, because every extra part is something to maintain, to monitor and to get wrong.",
    good="a decision that would have been the same whoever read the results, because the rule existed before them.",
    bad="shipping the most sophisticated model because it is the most sophisticated, or the one with most clicks because clicks are the easiest thing to see.",
    here=f"clicks do not separate the variants: the row is used in {ctr[CONTROL]:.0%} of visits in the control and in {ctr.drop(CONTROL).min():.0%} to {ctr.drop(CONTROL).max():.0%} with any of the three. A team steering by CTR would call it a three-way tie and a triumph. "
    f"The middle chart shows what the clicks are worth: {finish_of_row[CONTROL]:.0%} of the titles started from today's row are finished, {finish_of_row[a_name]:.0%} with A, {finish_of_row[c_name]:.0%} with C and {finish_of_row[b_name]:.0%} with B. "
    f"Conversion follows the finished titles, not the clicks. The offline ranking does not hold either (right): C had the best NDCG ({offline[c_name]:.3f} against {offline[b_name]:.3f}) and its measured lift is "
    f"{scorecard.loc[c_name, 'lift in conversion, points']:+.2f} points against {scorecard.loc[b_name, 'lift in conversion, points']:+.2f} for B; the true lifts are {scorecard.loc[c_name, 'true lift, points']:+.2f} and {scorecard.loc[b_name, 'true lift, points']:+.2f}. "
    f"By the rule, {' and '.join(v.split(' · ')[0] for v in passes)} pass. The experiment cannot separate them (B against C directly: p {stats.fmt_p(b_vs_c.p)}), and it never could have: telling a true gap of "
    f"{100 * (true_lift[b_name] - true_lift[c_name]):.2f} points would take {to_separate:,} accounts per arm, {to_separate * 2 / expected_accounts:.0f} months of this app's traffic with only those two arms. So the simplest one ships: {SHIPPED}. It is a weighted sum with "
    f"{sum(1 for w in WARM_WEIGHTS.values() if w) + sum(1 for w in COLD_WEIGHTS.values() if w)} weights that can be read, it has no second model to retrain, and it builds its rows {shadow.loc[c_name, 'seconds per 1,000 accounts'] / shadow.loc[b_name, 'seconds per 1,000 accounts']:.1f} times faster than C. "
    f"A does not ship: its lift is not distinguishable from zero in this experiment, and both alternatives are clearly better.",
    plain="all three new rows get twice the clicks. Only two of them turn those clicks into finished courses and subscriptions. Those two cannot be told apart, so the simpler one goes live.",
    topics=["Occam's razor"],
)


# %% [markdown]
# ## 11 · Bandits: learning and earning at the same time
#
# The experiment gave a quarter of the visitors to each arm for four weeks, including the arms that were losing.
# A multi-armed bandit does not wait until the end: after every visitor it looks at the results so far and sends
# the next one preferably to the arm that is doing best, while still trying the others now and then. This chapter
# runs three classic bandits on the same four home pages, with the true conversion rates of chapter 10, and asks
# what they would have gained and what they would have cost.

# %%
chapter("11 · Bandits: learning and earning at the same time")
show_source(bandit._simulate.py_func, "The four policies, one visitor at a time")
rates = truth["converted"].to_numpy()  # the true conversion of each home page: what a bandit is trying to find out
VISITORS = len(exp.users)
RUNS = 120
played = {policy: bandit.simulate(policy, rates, VISITORS, runs=RUNS, seed=SEED) for policy in bandit.POLICIES}
EPSILONS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6]
by_epsilon = {
    eps: bandit.simulate("Epsilon-greedy", rates, VISITORS, runs=RUNS, seed=SEED, epsilon=eps) for eps in EPSILONS
}
DELAYS = {"at once": 0, "after a week": VISITORS // 4, "after two weeks": VISITORS // 2}
by_delay = {
    label: (
        played["Thompson sampling"]
        if delay == 0
        else bandit.simulate("Thompson sampling", rates, VISITORS, runs=RUNS, seed=SEED, delay=delay)
    )
    for label, delay in DELAYS.items()
}
click_rates = (
    kept.groupby("arm").apply(lambda g: (g["row_clicks"] > 0).mean(), include_groups=False).reindex(ARM_NAMES).to_numpy()
)  # share of accounts that use the row: known at once
on_clicks = bandit.simulate("Thompson sampling", click_rates, VISITORS, runs=RUNS, seed=SEED)
best_arm = int(np.argmax(rates))
outcome_of = pd.DataFrame(
    {
        policy: {
            "subscribers lost against always showing the best page (regret)": result["regret"][-1],
            "subscribers gained against the equal split": played["Equal split (A/B test)"]["regret"][-1]
            - result["regret"][-1],
            "share of visitors on the best page": result["share_best"],
            "share of visitors on the control": result["share"][0],
            "runs in which the best page got most traffic": result["picked_best"],
        }
        for policy, result in played.items()
    }
).T
control_n = {policy: result["share"][0] * VISITORS for policy, result in played.items()}
lift_se = {
    policy: 100
    * np.sqrt(
        rates[0] * (1 - rates[0]) / control_n[policy]
        + rates[best_arm] * (1 - rates[best_arm]) / (result["share"][best_arm] * VISITORS)
    )
    for policy, result in played.items()
}

fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.5), gridspec_kw={"wspace": 0.38})
ax = axes[0]
for (policy, result), colour in zip(played.items(), (GREY, ORANGE, GREEN, BLUE)):
    ax.plot(
        result["visitors"] / 1e3,
        result["regret"],
        color=colour,
        label=policy,
        lw=2 if policy != "Equal split (A/B test)" else 1.4,
        ls="--" if policy == "Equal split (A/B test)" else "-",
    )
ax.set_xlabel("visitors so far, thousands")
ax.set_ylabel("subscribers lost so far (regret)")
ax.set_title("What each policy gives up")
ax.legend(fontsize=8)
ax = axes[1]
bottom = np.zeros(len(played))
for k, (name, colour) in enumerate(zip(ARM_NAMES, (GREY, AMBER, BLUE, GREEN))):
    share = np.array([result["share"][k] for result in played.values()])
    ax.bar(
        range(len(played)),
        share,
        bottom=bottom,
        color=colour,
        label="Control" if k == 0 else name.split(" · ")[0],
        width=0.62,
    )
    for x, (v, b) in enumerate(zip(share, bottom)):
        if v > 0.07:
            ax.text(x, b + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
    bottom += share
ax.set_xticks(range(len(played)), ["Equal\nsplit", "Epsilon-\ngreedy", "UCB1", "Thompson"], fontsize=8.5)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Where the visitors were sent")
ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.36))
ax.grid(visible=False)
ax = axes[2]
ax.plot(range(len(EPSILONS)), [by_epsilon[eps]["regret"][-1] for eps in EPSILONS], marker="o", color=ORANGE)
ax.axhline(played["Equal split (A/B test)"]["regret"][-1], color=GREY, ls="--", lw=1)
ax.text(len(EPSILONS) - 1, played["Equal split (A/B test)"]["regret"][-1] * 0.94, "equal split", ha="right", fontsize=8.5)
ax.set_xticks(range(len(EPSILONS)), [f"{eps:.0%}" for eps in EPSILONS])
ax.set_ylim(0, played["Equal split (A/B test)"]["regret"][-1] * 1.12)
ax.set_xlabel("epsilon: share of visitors sent at random")
ax.set_ylabel("regret after all visitors")
ax.set_title("Too little exploring, or too much")
plt.show()
guide(
    outcome_of.assign(
        **{
            "subscribers lost against always showing the best page (regret)": outcome_of.iloc[:, 0].map("{:,.0f}".format),
            "subscribers gained against the equal split": outcome_of.iloc[:, 1].map("{:+,.0f}".format),
            "share of visitors on the best page": outcome_of.iloc[:, 2].map("{:.0%}".format),
            "share of visitors on the control": outcome_of.iloc[:, 3].map("{:.0%}".format),
            "runs in which the best page got most traffic": [
                "not applicable" if policy.startswith("Equal") else f"{v:.0%}"
                for policy, v in outcome_of.iloc[:, 4].items()
            ],
        }
    ).reset_index(names="policy")
)
equal_regret = played["Equal split (A/B test)"]["regret"][-1]
explain(
    "Multi-armed bandits and the trade between exploring and exploiting",
    why="the name comes from a row of slot machines ('one-armed bandits') with unknown pay-outs: which one to play next? Every visitor sent to an arm teaches something "
    "about it (exploration) and earns whatever that arm earns (exploitation). An A/B test explores to the end and exploits afterwards. A bandit mixes the two from the "
    "start. Its cost is measured as regret: the subscribers that always showing the best page would have brought, minus those the policy brought.",
    good="regret that flattens as visitors arrive: the policy has found the best page and mostly shows it.",
    bad="regret that keeps growing in a straight line. That is what an equal split does by design, and what a bandit does when it settled on the wrong page or never stops trying them all.",
    here=f"with {VISITORS:,} visitors and true conversions of {', '.join(f'{r:.2%}' for r in rates)}, the equal split gives up {equal_regret:,.0f} subscribers against always showing the best page (average of {RUNS} runs). "
    f"The table says what each bandit recovers. The price is in the control column: a bandit sends few visitors to the pages that are losing, the control included, so at the end it knows which page is good and cannot say by how much. "
    f"With the equal split the lift of the best page over the control is known to about ±{1.96 * lift_se['Equal split (A/B test)']:.2f} points; after Thompson sampling, ±{1.96 * lift_se['Thompson sampling']:.2f}. "
    "A bandit is the tool for choosing; an A/B test is the tool for measuring.",
    plain="an A/B test keeps sending people to the worse pages until the end, to be sure. A bandit starts favouring the page that is winning, and gets more subscribers during the test in exchange for a less precise answer about how much better it is.",
    topics=["multi-armed bandits", "exploration vs. exploitation"],
)
best_eps = min(EPSILONS, key=lambda eps: by_epsilon[eps]["regret"][-1])
explain(
    "Epsilon-greedy, UCB and Thompson sampling: three ways of deciding whom to explore with",
    why="epsilon-greedy: with a small probability epsilon pick a page at random, otherwise show the one with the best rate so far. Simple, and it never stops wasting "
    "epsilon of the traffic. UCB (upper confidence bound): for each page compute the highest rate it could plausibly have, its observed rate plus a margin that shrinks as "
    "the page is tried, and show the page with the highest bound; 'optimism in the face of uncertainty'. Thompson sampling: keep, for each page, a distribution of what "
    "its rate could be (a Beta, updated with every subscription or not), draw one value from each and show the page with the highest draw. A page is explored exactly as "
    "often as it still has a chance of being the best.",
    good="exploration that fades by itself as the evidence comes in, with no parameter to tune.",
    bad="an exploration rule sized for big differences applied to small ones, or the reverse.",
    here=f"epsilon-greedy with 10% random traffic ends with a regret of {played['Epsilon-greedy']['regret'][-1]:,.0f} and Thompson sampling {played['Thompson sampling']['regret'][-1]:,.0f}, about "
    f"{1 - played['Thompson sampling']['regret'][-1] / equal_regret:.0%} less than the equal split. UCB1, the textbook version of UCB, recovers little ({played['UCB1']['regret'][-1]:,.0f}): its margin is built for rewards anywhere between 0 and 1, "
    f"and with conversion rates around 5% that differ by one point it is still exploring when the visitors run out; {played['UCB1']['share'][0]:.0%} of them went to the control. That is a finding about fit, not a defect: a version of UCB that uses the "
    f"variance of the rate would explore less. The right chart is the exploration trade-off in one line: with epsilon at {EPSILONS[0]:.0%} the policy often locks onto whichever page was lucky early (regret {by_epsilon[EPSILONS[0]]['regret'][-1]:,.0f}); "
    f"at {EPSILONS[-1]:.0%} it knows the best page and keeps sending most people elsewhere ({by_epsilon[EPSILONS[-1]]['regret'][-1]:,.0f}); the best of the {len(EPSILONS)} values tried is {best_eps:.0%}. Even the bandits are not sure of their choice: the truly best page got "
    f"the most traffic in {played['Thompson sampling']['picked_best']:.0%} of the Thompson runs, because B and C are too close for this many visitors to separate, which is what chapter 10 found.",
    plain="three recipes for the same idea. One explores a fixed share of the time. One gives every page the benefit of the doubt until it has been tried enough. One, the most natural, tries each page as often as it still might be the best.",
    topics=["epsilon-greedy", "UCB", "Thompson sampling"],
)
click_regret = VISITORS * (rates.max() - float((on_clicks["share"] * rates).sum()))
delay_table = pd.DataFrame(
    {
        "the bandit learns from": [
            "subscriptions, known at once",
            "subscriptions, known after a week",
            "subscriptions, known after two weeks",
            "clicks on the row, known at once",
        ],
        "regret in subscribers": [
            by_delay["at once"]["regret"][-1],
            by_delay["after a week"]["regret"][-1],
            by_delay["after two weeks"]["regret"][-1],
            click_regret,
        ],
        "share of visitors on B": [
            by_delay["at once"]["share"][2],
            by_delay["after a week"]["share"][2],
            by_delay["after two weeks"]["share"][2],
            on_clicks["share"][2],
        ],
        "share of visitors on C": [
            by_delay["at once"]["share"][3],
            by_delay["after a week"]["share"][3],
            by_delay["after two weeks"]["share"][3],
            on_clicks["share"][3],
        ],
    }
)
guide(
    delay_table.assign(
        **{
            "regret in subscribers": delay_table["regret in subscribers"].map("{:,.0f}".format),
            "share of visitors on B": delay_table["share of visitors on B"].map("{:.0%}".format),
            "share of visitors on C": delay_table["share of visitors on C"].map("{:.0%}".format),
        }
    )
)
say(
    f"**Why the experiment was still the right tool here.** The runs above assume that a bandit knows at once whether a visitor subscribed. It does not: a subscription comes days or weeks after the visit. If the answer arrives after a week's worth of visitors, "
    f"Thompson sampling's regret goes from {by_delay['at once']['regret'][-1]:,.0f} to {by_delay['after a week']['regret'][-1]:,.0f}; after two weeks' worth, {by_delay['after two weeks']['regret'][-1]:,.0f}, {(by_delay['after two weeks']['regret'][-1] - by_delay['at once']['regret'][-1]) / (equal_regret - by_delay['at once']['regret'][-1]):.0%} of the way back to the equal split ({equal_regret:,.0f}). "
    f"The usual way out is to feed the bandit something it can see at once, such as whether the row was used ({', '.join(f'{r:.0%}' for r in click_rates)} of accounts by arm). It then learns fast, and what it learns is which page gets used: it sends "
    f"{on_clicks['share'][3]:.0%} of the visitors to C and {on_clicks['share'][2]:.0%} to B. Its regret in subscribers is {click_regret:,.0f}, "
    + ("no worse than" if click_regret <= by_delay["at once"]["regret"][-1] * 1.05 else "worse than")
    + f" the {by_delay['at once']['regret'][-1]:,.0f} of a bandit that could see subscriptions at once: clicks are a much louder signal, and here the page that is used most converts almost as well as the best. Nothing guarantees that. "
    f"A is used by {click_rates[1]:.0%} of its accounts, {click_rates[1] / click_rates.max():.0%} of the best figure, with {true_lift.iloc[0] / true_lift.iloc[2]:.0%} of C's lift in conversion; had its row been a little more clickable, "
    "the bandit would have settled on it. A decision that is taken once, lasts for years and is judged on a slow outcome is a job for an experiment. Bandits earn their place afterwards, on choices that are many, short-lived and quick to judge: "
    "which titles to feature this week, in which order."
)


# %% [markdown]
# ## 12 · From a lift in conversion to recurring revenue
#
# The experiment speaks in percentage points. The business plans in monthly recurring revenue. This chapter does the
# translation, shows every assumption it rests on, and moves each of them to see how much the answer depends on it.

# %%
chapter("12 · From a lift in conversion to recurring revenue")
recent = revenue.tail(3)
paying_at_start = recent["paying accounts"] - recent["new subscribers"] + recent["cancellations"]
monthly_churn = float((recent["cancellations"] / paying_at_start).mean())  # share of subscribers who cancel in a month
fee = float(
    subs.loc[subs["start_day"] >= HISTORY - 3 * MONTH, "monthly_fee"].mean()
)  # what a new subscriber bills per month (annual plans at a twelfth)
visitors_per_month = expected_accounts  # free accounts that open the app in a four-week month
HORIZON_MONTHS = 12
shipped_test = primary[SHIPPED]
lift_measured, lift_low, lift_high = shipped_test.extra["difference"], shipped_test.ci[0], shipped_test.ci[1]


def extra_mrr(
    lift: float, churn: float = monthly_churn, months: int = HORIZON_MONTHS, monthly_fee: float = fee
) -> np.ndarray:
    """Extra MRR at the end of each month: every month the lift adds subscribers, and each month a share of them cancels."""
    added = visitors_per_month * lift
    alive = np.cumsum([added * (1 - churn) ** k for k in range(months)])  # extra subscribers still paying
    return alive * monthly_fee


path = {
    name: extra_mrr(lift)
    for name, lift in (
        ("low end of the interval", lift_low),
        ("measured", lift_measured),
        ("high end of the interval", lift_high),
        ("true lift (simulator)", float(true_lift[SHIPPED])),
    )
}
mrr_now = float(revenue["MRR"].iloc[-1])
after_year = {name: values[-1] for name, values in path.items()}
first_year_cash = {name: float(values.sum()) for name, values in path.items()}
sensitivity = pd.DataFrame(
    {
        f"churn {label} ({churn:.1%} a month)": {
            f"lift {name} ({100 * lift:+.2f} points)": extra_mrr(lift, churn)[-1]
            for name, lift in (("at the low end", lift_low), ("as measured", lift_measured), ("at the high end", lift_high))
        }
        for label, churn in (("halved", monthly_churn / 2), ("as today", monthly_churn), ("doubled", monthly_churn * 2))
    }
)
if_a_shipped = extra_mrr(float(true_lift[a_name]))[-1]
if_c_shipped = extra_mrr(float(true_lift[c_name]))[-1]

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.5), gridspec_kw={"wspace": 0.32, "width_ratios": [1.2, 1]})
ax = axes[0]
months_axis = np.arange(1, HORIZON_MONTHS + 1)
ax.fill_between(
    months_axis,
    path["low end of the interval"] / 1e3,
    path["high end of the interval"] / 1e3,
    color=BLUE,
    alpha=0.15,
    label="95% interval of the lift",
)
ax.plot(months_axis, path["measured"] / 1e3, color=BLUE, lw=2.2, label="lift as measured")
ax.plot(months_axis, path["true lift (simulator)"] / 1e3, color=INK, lw=1.2, ls=":", label="true lift (simulator only)")
ax.set_xticks(months_axis)
ax.set_xlabel("months since the new row went live for everybody")
ax.set_ylabel("extra MRR, thousand $")
ax.set_title("What the new row adds to monthly recurring revenue")
ax.legend(fontsize=8, loc="upper left")
ax = axes[1]
image = ax.imshow(sensitivity.to_numpy() / 1e3, cmap="Blues", aspect="auto", vmin=0)
for i in range(sensitivity.shape[0]):
    for j in range(sensitivity.shape[1]):
        value = sensitivity.iloc[i, j]
        ax.text(
            j,
            i,
            f"${value / 1e3:,.0f}K",
            ha="center",
            va="center",
            fontsize=10,
            color="white" if value > sensitivity.to_numpy().max() * 0.55 else INK,
        )
ax.set_xticks(range(3), ["churn halved", "churn as today", "churn doubled"], fontsize=8.5)
ax.set_yticks(range(3), ["lift at the\nlow end", "lift as\nmeasured", "lift at the\nhigh end"], fontsize=8.5)
ax.set_title(f"Extra MRR after {HORIZON_MONTHS} months")
ax.grid(visible=False)
plt.show()
guide(sensitivity.map(usd).reset_index(names=f"extra MRR after {HORIZON_MONTHS} months"))
explain(
    "The lift in money: MRR and ARR, with the assumptions in the open",
    why="a lift of one point means nothing to a finance team until it is a number of subscribers and a number of dollars. The chain is short: free visitors per month, "
    "times the lift, gives extra subscribers per month; each bills a monthly fee until they cancel; the extra subscribers still paying, times the fee, is the extra MRR, and "
    "twelve times that is the extra ARR. Each link is an assumption, and the honest way to present the result is to move the assumptions and show the range.",
    good="a range that stays worth having at its pessimistic end.",
    bad="a single number, computed from the point estimate, with the best-case churn, presented as the forecast.",
    here=f"about {visitors_per_month:,} free accounts open the app in a month. The measured lift of the {SHIPPED.split(' · ')[1]} row, {100 * lift_measured:+.2f} points, is {visitors_per_month * lift_measured:,.0f} extra subscribers a month "
    f"({visitors_per_month * lift_low:,.0f} to {visitors_per_month * lift_high:,.0f} over the interval). A new subscriber bills ${fee:.2f} a month on average and {monthly_churn:.1%} of subscribers cancel each month. "
    f"After {HORIZON_MONTHS} months the row has added {usd(after_year['measured'])} of MRR ({usd(after_year['low end of the interval'])} to {usd(after_year['high end of the interval'])}), which is {after_year['measured'] / mrr_now:.0%} of today's "
    f"{usd(mrr_now)}, or {usd(12 * after_year['measured'])} of ARR; the cash collected in that first year is {usd(first_year_cash['measured'])}. The table moves the two assumptions that matter. Even with the lift at the bottom of its "
    f"interval and churn doubled, the row adds {usd(sensitivity.to_numpy().min())} of MRR. With the simulator's true lift the figure is {usd(after_year['true lift (simulator)'])}. "
    f"The same arithmetic prices the decisions of chapter 10: had the choice been made on clicks and the cheapest variant shipped (A), the true gain would be {usd(if_a_shipped)}, {1 - if_a_shipped / after_year['true lift (simulator)']:.0%} less. "
    f"Between B and C the true difference is {usd(after_year['true lift (simulator)'] - if_c_shipped)} of MRR, which the experiment could not see and which is small next to either.",
    plain=f"the new row brings roughly {round(visitors_per_month * lift_measured, -1):,.0f} more subscribers every month. A year on, that is about {usd(round(after_year['measured'], -3))} more in monthly revenue, give or take a lot, and still clearly positive in the worst reasonable case.",
)

# %% [markdown]
# ## 13 · Risks, limits and what to watch after the launch

# %%
chapter("13 · Risks, limits and what to watch after the launch")
b_board = dashboard(kept).loc[SHIPPED]
risks = pd.DataFrame(
    [
        (
            "The effect fades (novelty)",
            "not in the data: the simulator has no novelty effect, so the twelve-month projection assumes the lift lasts",
            "keep 5% of free accounts on the old row for three months and compare conversion month by month",
        ),
        (
            "The model learns from its own choices (feedback loop)",
            f"already visible: {row_in_test:.0%} of test-week starts were titles of the old row, and every model trained on the logs leans towards popular titles",
            "log what was shown, not only what was started; keep a small random share of slots to collect unbiased data",
        ),
        (
            "The offline score points to the wrong model",
            f"seen: C led offline ({offline[c_name]:.3f} against {offline[b_name]:.3f}) and did not lead online",
            "use offline evaluation to discard and to shortlist; decide launches with experiments",
        ),
        (
            "Arms of the wrong size (SRM)",
            f"seen: {missing:,} accounts missing from one arm on one day",
            "run the chi-square test on arm sizes every day of every experiment, with an alarm at p < 0.001",
        ),
        (
            "An effect too small for the experiment",
            f"seen: A's true lift is detected in {a_row['replays in which it is detected']:.0%} of replays",
            "compute the MDE before running; do not read 'not significant' as 'no effect'",
        ),
        (
            "Many measures, many false alarms",
            f"seen: uncorrected, {alarms.loc['no correction', 'replays with at least one false alarm']:.0%} of replays show a change in a measure that cannot move",
            "one primary measure with Holm; Benjamini-Hochberg for the rest",
        ),
        (
            "New accounts and new titles (cold start)",
            f"seen: {no_history.mean():.0%} of the live audience has no history",
            "the hybrid's content and popularity regime; watch the share of accounts served by it",
        ),
        (
            "A narrow shelf",
            f"seen: the shipped row uses {int(shadow.loc[SHIPPED, 'titles used']):,} of 5,000 titles for {len(live_ids):,} accounts",
            "track coverage and the share of slots taken by the 50 most recommended titles",
        ),
        (
            "Simulated data",
            "everything here: tastes, clicks and subscriptions follow the simulator's rules, which are simpler than people",
            "the method transfers; the sizes of the effects have to be measured on the real product",
        ),
    ],
    columns=["risk", "in this project", "what to do about it"],
)
guide(risks)
control_rate = float(kept.loc[kept["arm"] == CONTROL, "converted"].mean())
say(
    f"**What to watch once the {SHIPPED.split(' · ')[1]} row is live.** Weekly, against the values of the experiment: the conversion of free visitors ({b_board['conversion']:.2%} in the experiment, {control_rate:.2%} in the control); "
    f"the share of visits in which the row is used ({b_board['CTR of the row']:.0%}); the share of titles started from the row that get finished ({finish_of_row[SHIPPED]:.0%}), which is the early signal that separates a good row from a "
    f"clickable one; the share of accounts on the content-and-popularity regime ({no_history.mean():.0%}); and the time of the nightly job ({shadow.loc[SHIPPED, 'seconds for all free accounts']:,.0f} seconds for all free accounts today). "
    "A drop in the finish rate with a stable click rate is the pattern to act on first."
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
b_verdict, c_verdict, a_verdict = verdict.loc[b_name], verdict.loc[c_name], verdict.loc[a_name]
decisions = [
    f"**Replace today's row with the hybrid recommender for every free account.** In a four-week experiment with {len(kept):,} accounts, conversion to paid went from {b_verdict['control']:.2%} to {b_verdict['conversion']:.2%}: "
    f"{b_verdict['difference, points']:+.2f} points (95% interval {b_verdict['95% interval']}, p {stats.fmt_p(b_verdict['p, Holm'])} after correcting for three variants). Revenue per free visitor went from ${revenue_by_arm[CONTROL].mean():.2f} to ${revenue_by_arm[b_name].mean():.2f}.",
    f"**Expect about {usd(round(after_year['measured'], -3))} of extra MRR after a year, and plan with the range.** The interval of the lift gives {usd(after_year['low end of the interval'])} to {usd(after_year['high end of the interval'])}; "
    f"with the lift at its low end and churn doubled it is still {usd(sensitivity.to_numpy().min())}.",
    f"**Do not ship the ranking model, although it won offline.** LambdaMART had the best NDCG ({offline[c_name]:.3f} against {offline[b_name]:.3f}) and its measured lift is {c_verdict['difference, points']:+.2f} points against {b_verdict['difference, points']:+.2f}. "
    f"The experiment cannot separate the two (p {stats.fmt_p(b_vs_c.p)}), so the simpler one goes live: no second model to retrain, and rows built {shadow.loc[c_name, 'seconds per 1,000 accounts'] / shadow.loc[b_name, 'seconds per 1,000 accounts']:.1f} times faster.",
    f"**Do not ship item-item on started titles, and do not call it a failure.** Its measured lift is {a_verdict['difference, points']:+.2f} points (p {stats.fmt_p(a_verdict['p'])}). The experiment could only see lifts of about {100 * mde_four:.2f} points or more; "
    f"an effect of A's true size is detected in {a_row['replays in which it is detected']:.0%} of replays. It is not shipped because the hybrid is better, not because it does nothing.",
    f"**Never read an experiment before checking the size of its arms.** One arm was short by {missing:,} accounts (chi-square goodness of fit p {stats.fmt_p(srm.p)}): on the day of a newsletter its logging only kept visitors who used the row. "
    f"Uncorrected, A's lift read {100 * as_logged[a_name].extra['difference']:+.2f} points with p {stats.fmt_p(as_logged[a_name].p)}; {bug_added / as_logged[a_name].extra['difference']:.0%} of that was the fault.",
    f"**Stop steering the home page by clicks.** All three variants doubled the use of the row ({ctr[CONTROL]:.0%} to {ctr.drop(CONTROL).min():.0%}-{ctr.drop(CONTROL).max():.0%}) and their lifts in conversion range from {verdict['difference, points'].min():+.2f} to {verdict['difference, points'].max():+.2f} points. "
    f"What separates them is the share of row titles that get finished: {finish_of_row[a_name]:.0%}, {finish_of_row[c_name]:.0%} and {finish_of_row[b_name]:.0%}, against {finish_of_row[CONTROL]:.0%} today.",
    f"**Feed the recommenders finished titles, not started ones.** The same item-item algorithm scores an NDCG of {table.loc['Item-item CF, on finished', 'NDCG@K']:.3f} on finished titles and {table.loc['Item-item CF, on started', 'NDCG@K']:.3f} on started ones, "
    f"where {row_started:.0%} of its slots go to titles the old row had pushed.",
    f"**Keep a holdback and use bandits for the small, fast choices.** Hold 5% of free accounts on the old row for three months to see whether the lift lasts. For choices that are many and quick to judge, a bandit is the better tool: "
    f"on these four pages Thompson sampling would have given up {played['Thompson sampling']['regret'][-1]:,.0f} subscribers against {equal_regret:,.0f} for the equal split, if subscriptions were known at once, which they are not.",
]
say("\n".join(f"{i}. {d}" for i, d in enumerate(decisions, 1)))
findings = [
    f"Offline, every step of the ladder was significant and the order was the same on six accuracy measures. Online, the offline winner did not come first. On the simulator's hidden tastes, LambdaMART's rows were liked least of the five serious contenders ({true_liking['LambdaMART']:.2f} against {true_liking['Hybrid']:.2f} for the hybrid).",
    f"Content-based recommendation alone was worse than showing popular titles (NDCG {table.loc['Content', 'NDCG@K']:.3f} against {table.loc['Most popular, not yet started', 'NDCG@K']:.3f}), and its rows were ten near-copies (diversity {table.loc['Content', 'Diversity']:.2f}). "
    f"As an ingredient for accounts without history it took the NDCG from {by_history.loc['none', 'Factors only (ALS + SVD)']:.3f} to {by_history.loc['none', 'Hybrid']:.3f}.",
    "For accounts with three or more titles, adding content to the two factor models changed nothing, so its weight there is zero. The hybrid is a switch as much as a mix.",
    f"User-user and item-item collaborative filtering scored the same ({few_scores['User-user CF, on finished'].mean():.3f} and {few_scores['Item-item CF, on finished'].mean():.3f}, p {stats.fmt_p(neighbour_duel.p)}); user-user took {user_seconds / item_seconds:.0f} times longer.",
    f"ALS recovered {recovered['titles']:.0%} of the hidden vectors behind titles and {recovered['accounts']:.0%} of those behind accounts, from behaviour alone.",
    f"Every model trained on the logs recommends from a narrow, popular shelf: the typical recommended title ranks {min(typical_fame[n] for n in contenders):.0f} to {max(typical_fame[n] for n in contenders):.0f} in popularity, where a perfect reading of tastes would pick around rank {typical_fame['Oracle (ceiling)']:.0f}.",
    f"The A/A test passed, and showed how much two identical groups differ: up to {100 * (aa_rates['mean'].max() - aa_rates['mean'].min()):.2f} points of conversion in a fortnight.",
    f"Counting every visit as an independent observation raised false alarms {false_alarms.iloc[1]:.1%} of the time where 5% was promised; the ratio test over accounts, {false_alarms.iloc[2]:.1%}.",
    f"Dunnett's test and Bonferroni agreed on every decision ({dunnett_text} against {', '.join(stats.fmt_p(p) for p in welch_bonferroni)}).",
    f"The arm an account was in explains {eta_finished:.2%} of the variance in titles finished and {eta_converted:.3%} of conversion. Both effects are certain.",
    f"UCB1 recovered {equal_regret - played['UCB1']['regret'][-1]:,.0f} of the {equal_regret:,.0f} subscribers an equal split gives up, against {equal_regret - played['Thompson sampling']['regret'][-1]:,.0f} for Thompson sampling: its exploration margin is too wide for conversion rates near 5%.",
    f"When the bandit's reward arrives after two weeks' worth of visitors, {(by_delay['after two weeks']['regret'][-1] - by_delay['at once']['regret'][-1]) / (equal_regret - by_delay['at once']['regret'][-1]):.0%} of its advantage over the equal split is gone.",
]
has_history = pd.Series(live_day["n_started"][kept["user_id"].to_numpy()] > 0, index=kept.index)
by_past = {
    (variant, known): conversion_test(kept[has_history == known], variant)
    for variant in VARIANTS
    for known in (True, False)
}  # not planned in advance: read as exploration
findings.append(
    f"Read by whether the account had any history (a split that was not planned, so exploratory): for the {int((~has_history).sum()):,} accounts without history the hybrid's measured lift is "
    f"{100 * by_past[(b_name, False)].extra['difference']:+.2f} points (interval {100 * by_past[(b_name, False)].ci[0]:+.2f} to {100 * by_past[(b_name, False)].ci[1]:+.2f}), against {100 * by_past[(b_name, True)].extra['difference']:+.2f} for the rest. "
    "The same size, and too few accounts to be sure of it on its own."
)
say("**What else came out, including what was tried and discarded**\n\n" + "\n".join(f"- {f}" for f in findings))
limits = [
    "The data is simulated. Tastes are a product of two vectors, clicks depend on position in a fixed way and a subscription depends on titles finished: real people are less tidy, and the sizes of the effects have to be measured on a real product.",
    "The simulator has no novelty effect, no seasonality beyond the weekday and no influence between accounts. The twelve-month projection assumes the lift lasts and that the extra subscribers cancel like the others.",
    "The models were frozen when the log ended and the experiment started two weeks later. In production they would be refitted every night.",
    "The ranker was trained on three weeks of outcomes produced under the old home page. Trained on outcomes produced under a personalised row, it might learn something else; that is a second experiment.",
    "B and C could not be separated, and never could have been with this traffic. The choice between them rests on simplicity, not on evidence that B converts better.",
    f"Variant A fell back to the old row for the {no_history.mean():.0%} of accounts without history, so its average is diluted by construction. The experiment is too small to show its lift for the accounts with history separately "
    f"({100 * by_past[(a_name, True)].extra['difference']:+.2f} points, interval {100 * by_past[(a_name, True)].ci[0]:+.2f} to {100 * by_past[(a_name, True)].ci[1]:+.2f}). A fairer test of item-item would give it the same fallback as B.",
]
say("**What this does not show**\n\n" + "\n".join(f"- {text}" for text in limits))
explain(
    "The decision, in one card",
    why="a project ends with what will be done differently, how sure that is, and what would change it.",
    good="a recommendation with its size in money, its uncertainty, and the measurement that will confirm or overturn it.",
    bad="a table of models and scores, and no change to what a visitor sees on Monday.",
    here=f"show each free account a row chosen for it by the hybrid: two factor models for accounts with history, the sign-up form and popularity for those without. In a randomised experiment it raised conversion by "
    f"{b_verdict['difference, points']:+.2f} points ({b_verdict['95% interval']}), which is {visitors_per_month * lift_measured:,.0f} extra subscribers a month and about {usd(round(after_year['measured'], -3))} of extra MRR after a year. "
    f"The result survived a correction for three variants, a repaired logging fault and a check of the guardrails. A 5% holdback for three months will say whether it lasts.",
    plain="stop showing everyone the same ten popular courses. Show each person ten that fit them, chosen by the simpler of the two systems that passed a fair test.",
)


# %% [markdown]
# ## Tests
#
# The checks below run every time the notebook is built. If one fails, the page is not published.


# %%
def test_the_simulator_is_reproducible():
    same = sim.simulate()
    assert same.interactions.equals(log) and same.subscriptions.equals(subs) and same.home.equals(world.home)
    assert np.array_equal(same.truth["user_vector"], hidden["user_vector"]) and np.array_equal(
        same.truth["active"], hidden["active"]
    )


def test_nothing_from_later_weeks_reaches_a_model():
    assert (
        fit_day["log"]["day"].max() < A_END <= tune_weeks["log"]["day"].min()
        and tune_weeks["log"]["day"].max() < B_END <= exam_log["day"].min()
        and exam_log["day"].max() < HISTORY
    )
    starts_then = np.bincount(log.loc[log["day"] < A_END, "item_id"], minlength=N_ITEMS)
    assert np.allclose(
        known_then.item[:, 0], np.log1p(starts_then)
    )  # the ranker's features are summaries of the days before its labels
    assert fit_day["started"].nnz < tune_day["started"].nnz < live_day["started"].nnz


def test_no_row_repeats_a_title_or_shows_one_already_started_or_unreleased():
    for name, row in rows.items():
        assert (np.sort(row, 1)[:, 1:] != np.sort(row, 1)[:, :-1]).all(), name
        if name != LEAGUE[0]:  # today's row is the same for everybody, whatever they have started
            assert not rk.hits(row, tune_day["started"], judges).any(), name
            assert tune_day["released"][row].all(), name
    assert invalid == 0


def test_the_ranking_measures_match_the_hand_calculation():
    for name, value in by_hand.items():
        assert abs(value - from_kit[name]) < 1e-12, name
    toy = sparse.csr_matrix(np.array([[1, 0, 1, 0, 0, 1]], dtype=np.float32))  # one account, titles 0, 2 and 5 are relevant
    answer = rk.evaluate(np.array([[2, 1, 0]]), toy, np.array([0]))
    assert (
        np.isclose(answer["Precision@K"][0], 2 / 3) and np.isclose(answer["Recall@K"][0], 2 / 3) and answer["MRR"][0] == 1.0
    )
    assert np.isclose(answer["MAP@K"][0], (1 / 1 + 2 / 3) / 3) and np.isclose(
        answer["NDCG@K"][0], (1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3) + 1 / np.log2(4))
    )


def test_als_lowers_its_loss_at_every_pass_and_the_hybrid_is_not_worse_than_its_parts():
    assert np.all(np.diff(fitted["ALS"].loss) < 0)
    assert table.loc["Hybrid", "NDCG@K"] >= max(table.loc["ALS", "NDCG@K"], table.loc["SVD", "NDCG@K"])
    assert cold_hybrid > cold_ndcg["ALS"]


def test_the_split_is_stable_even_and_unrelated_between_experiments():
    ids = np.arange(200_000)
    one, other = ex.bucket(ids, AA_SALT, ARMS), ex.bucket(ids, TEST_SALT, ARMS)
    assert np.array_equal(one, ex.bucket(ids, AA_SALT, ARMS))
    assert st.chisquare(np.bincount(one)).pvalue > 0.001 and st.chi2_contingency(pd.crosstab(one, other))[1] > 0.001


def test_power_mde_and_sample_size_tell_the_same_story():
    assert abs(ex.power(base_rate, base_rate + mde_four, per_arm, ALPHA_EACH) - POWER) < 1e-4
    assert abs(ex.sample_size(base_rate, mde_four, ALPHA_EACH, POWER) / per_arm - 1) < 0.01
    assert mde_two < mde_four


def test_the_tests_agree_with_reference_implementations():
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.proportion import proportions_ztest

    control, treated = kept[kept["arm"] == CONTROL], kept[kept["arm"] == b_name]
    z, p = proportions_ztest([treated["converted"].sum(), control["converted"].sum()], [len(treated), len(control)])
    assert np.isclose(z, primary[b_name].statistic) and np.isclose(p, primary[b_name].p)
    for ours, theirs in (("bonferroni", "bonferroni"), ("holm", "holm"), ("bh", "fdr_bh")):
        assert np.allclose(ex.adjust(family["p"].to_numpy(), ours), multipletests(family["p"].to_numpy(), method=theirs)[1])
    reference = st.chisquare(sizes.to_numpy())
    assert np.isclose(srm.statistic, reference.statistic) and np.isclose(srm.p, reference.pvalue)


def test_the_planted_fault_is_the_one_that_was_found_and_the_repair_works():
    assert bad_days == [sim.BUG_DAY] and broken == ARM_NAMES[sim.BUG_ARM]
    assert srm.p < 0.001 < srm_after.p
    assert ex.chi2_gof(exp.run(pages, arm, bug=False)["arm"].value_counts().reindex(ARM_NAMES).to_numpy()).p > 0.001


def test_the_replays_are_centred_on_the_true_lifts():
    centre, noise = lift_draws.mean(0), lift_draws.std(0, ddof=1) / np.sqrt(REPLAYS)
    assert np.all(
        np.abs(centre - true_lift.to_numpy()) < 3 * noise + 0.0006
    )  # the replays leave out one day of entrants, hence the small allowance
    assert true_lift[b_name] > true_lift[c_name] > true_lift[a_name] > 0


def test_the_bandits_keep_their_accounts():
    assert abs(equal_regret - VISITORS * (rates.max() - rates.mean())) < 1.0
    for result in played.values():
        assert np.isclose(result["share"].sum(), 1.0) and result["regret"][-1] >= 0
    assert played["Thompson sampling"]["regret"][-1] < equal_regret


def test_the_money_arithmetic():
    assert np.isclose(extra_mrr(lift_measured, churn=0.0)[-1], visitors_per_month * lift_measured * HORIZON_MONTHS * fee)
    assert sensitivity.to_numpy().min() > 0 and 0 < monthly_churn < 0.2


def test_every_topic_is_demonstrated():
    assert not_covered == [] and len(TOPICS) == 56


def test_the_summary_quotes_what_the_code_produced():
    assert (
        f"{b_verdict['control']:.2%}",
        f"{b_verdict['conversion']:.2%}",
        f"{b_verdict['difference, points']:+.2f}",
        b_verdict["95% interval"],
    ) == PINS["conversion"]
    assert (
        usd(round(after_year["measured"], -3)),
        usd(round(after_year["low end of the interval"], -3)),
        usd(round(after_year["high end of the interval"], -3)),
        f"{visitors_per_month * lift_measured:,.0f}",
    ) == PINS["money"]
    assert (
        f"{table.loc[LEAGUE[0], 'NDCG@K']:.3f}",
        f"{offline[b_name]:.3f}",
        f"{offline[c_name]:.3f}",
        f"{c_verdict['difference, points']:+.2f}",
    ) == PINS["offline"]
    assert (
        f"{missing:,}",
        f"{100 * as_logged[a_name].extra['difference']:+.2f}",
        f"{a_verdict['difference, points']:+.2f}",
        f"{100 * mde_four:.2f}",
    ) == PINS["checks"]
    assert (
        f"{ctr[CONTROL]:.0%}",
        f"{ctr.drop(CONTROL).min():.0%}",
        f"{ctr.drop(CONTROL).max():.0%}",
        f"{finish_of_row[CONTROL]:.0%}",
        f"{finish_of_row[b_name]:.0%}",
    ) == PINS["clicks"]
    assert (f"{len(kept):,}", f"{len(logged):,}", f"{len(TOPICS)}") == PINS["sizes"]


# %%
PINS = {
    "conversion": ("4.75%", "5.89%", "+1.14", "+0.56 to +1.71"),
    "money": ("$74,000", "$36,000", "$111,000", "559"),
    "offline": ("0.032", "0.282", "0.299", "+0.99"),
    "checks": ("1,368", "+0.51", "+0.35", "0.94"),
    "clicks": ("13%", "25%", "27%", "28%", "86%"),
    "sizes": ("46,466", "52,526", "56"),
}  # the figures quoted in the summary at the top; the last test fails if the code no longer produces them
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "a test failed: the page must not be built"
# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
series_of = lambda values, nd=4: [round(float(v), nd) for v in np.asarray(values).ravel()]  # noqa: E731
weeks_axis = list(range(1, 17))
by_weeks = []
for weeks in weeks_axis:  # the same design at other durations, with traffic at the pace of the last month of the log
    n_arm = expected_accounts * weeks / 4 / ARMS
    by_weeks.append(
        {
            "weeks": weeks,
            "per_arm": float(n_arm),
            "mde": 100 * ex.mde(base_rate, n_arm, ALPHA_EACH, POWER),
            "mde_one_variant": 100 * ex.mde(base_rate, expected_accounts * weeks / 4 / 2, ALPHA, POWER),
            "power_half": ex.power(base_rate, base_rate + 0.005, n_arm, ALPHA_EACH),
            "power_one": ex.power(base_rate, base_rate + 0.01, n_arm, ALPHA_EACH),
        }
    )
replay_rates = again["converted"] / again["n"]
replay_se = np.sqrt(
    replay_rates[:, 1:] * (1 - replay_rates[:, 1:]) / again["n"][1:]
    + replay_rates[:, [0]] * (1 - replay_rates[:, [0]]) / again["n"][0]
)
SHOWN_REPLAYS = 14
results = {
    "seed": SEED,
    "data": {
        "accounts": int(len(users)), "accounts_ever": N_USERS, "titles": N_ITEMS, "starts": int(len(log)), "from_row": float((log["source"] == "home").mean()), "visits": int(len(sessions)), "subscriptions": int(len(subs)),
        "days": HISTORY, "dau": float(usage["DAU"].iloc[-MONTH:].mean()), "mau": float(usage["MAU"].iloc[-1]), "stickiness": float(usage["stickiness"].iloc[-MONTH:].mean()), "conversion": float(conversion), "ctr_row": float(ctr_row),
        "row_finish": float(row_finish), "search_finish": float(search_finish), "mrr": mrr_now, "arr": 12 * mrr_now, "top1": float(top_share[0.01]), "density": float(density), "cold": cold_now,
        "fit_until": A_END, "tune_until": B_END, "judges": int(len(judges)), "cold_judges": int(len(cold)),
    },  # fmt: skip
    "league": {
        name: {metric: float(table.loc[name, metric]) for metric in table.columns}
        | {
            "on_started": on_started[name],
            "affinity": true_liking[name],
            "fame": typical_fame[name],
            "lo": float(ndcg_ci[name][0]),
            "hi": float(ndcg_ci[name][1]),
        }
        for name in LEAGUE
    },
    "duels": duels.to_dict("records"),
    "matrix": {
        "row_started": row_started,
        "row_finished": row_finished,
        "same_started": same_started,
        "same_finished": same_finished,
        "unfinished": float(unfinished),
        "user_seconds": user_seconds,
        "item_seconds": item_seconds,
    },
    "factors": {
        "svd": {int(k): v for k, v in svd_sizes.items()},
        "als": {int(k): v for k, v in als_sizes.items()},
        "found_topics": found_topics,
        "recovered": {k: float(v) for k, v in recovered.items()},
        "loss": series_of(fitted["ALS"].loss, 6),
    },
    "content": {
        "warm": warm_ndcg,
        "cold": cold_ndcg,
        "new_share": new_share,
        "new_in_test": new_in_test,
        "new_titles": int(new_titles.sum()),
        "sameness": sameness,
    },
    "hybrid": {
        "warm": {k: float(v) for k, v in WARM_WEIGHTS.items()}, "cold": {k: float(v) for k, v in COLD_WEIGHTS.items()}, "cold_below": COLD_BELOW, "by_history": by_history.reset_index().to_dict("records"),
        "cold_test": cold_hybrid, "cold_ranker": cold_ranker,
    },  # fmt: skip
    "ranker": {
        "candidates": float(len(rank_account) / len(learners)), "recall": candidate_recall, "rows": int(len(rank_y)), "accounts": int(len(learners)), "best": int(rank_info["best"]), "features": len(FEATURES),
        "curve": series_of(rank_info["ndcg"]), "importance": {k: float(v) for k, v in importance.items()},
    },  # fmt: skip
    "shadow": shadow.reset_index().to_dict("records"),
    "audience": {
        "live": int(len(live_ids)),
        "no_history": float(no_history.mean()),
        "new": new_accounts,
        "free": free_accounts,
    },
    "design": {
        "base": base_rate,
        "accounts": expected_accounts,
        "per_arm": float(per_arm),
        "mde": 100 * mde_four,
        "mde_one_variant": 100 * mde_two,
        "alpha_each": ALPHA_EACH,
        "power": POWER,
        "weeks": by_weeks,
        "needed": needed.to_dict("records"),
    },
    "aa": {
        "accounts": int(len(aa_log)), "sizes": [int(v) for v in aa_sizes], "rates": series_of(aa_rates["mean"], 5), "srm_p": aa_srm.p, "same_p": aa_same.p, "resplits": RESPLITS,
        "false_alarms": {k: float(v) for k, v in false_alarms.items()}, "noise": float(alarm_noise), "balance_min_p": float(balance["p"].min()),
    },  # fmt: skip
    "srm": {
        "logged": int(len(logged)), "sizes": {k: int(v) for k, v in sizes.items()}, "p": srm.p, "chi2": srm.statistic, "day": bad_day + 1, "missing": missing, "broken": broken, "kept": int(len(kept)), "p_after": srm_after.p,
        "by_day": {name: [int(v) for v in by_day[name]] for name in ARM_NAMES}, "touched": {k: float(v) for k, v in touched.items()}, "returnee_rate": returnee_rate, "usual_rate": usual_rate,
    },  # fmt: skip
    "primary": {
        v: {
            "control": primary[v].extra["control"], "rate": primary[v].extra["variant"], "diff": 100 * primary[v].extra["difference"], "lo": 100 * primary[v].ci[0], "hi": 100 * primary[v].ci[1], "se": 100 * primary[v].extra["se"],
            "p": primary[v].p, "holm": float(verdict.loc[v, "p, Holm"]), "bonferroni": float(verdict.loc[v, "p, Bonferroni"]), "rr": primary[v].extra["risk ratio"], "h": primary[v].effect,
            "as_logged": 100 * as_logged[v].extra["difference"], "as_logged_p": as_logged[v].p, "without_bug": 100 * without_bug[v].extra["difference"], "without_bug_p": without_bug[v].p, "truth": 100 * float(true_lift[v]),
        }
        for v in VARIANTS
    },  # fmt: skip
    "z_family": Z_FAMILY,
    "revenue": {
        v: {
            "mean": float(revenue_by_arm[v].mean()),
            "diff": welch[v].extra["diff"],
            "lo": welch[v].ci[0],
            "hi": welch[v].ci[1],
            "d": welch[v].effect,
            "p": welch[v].p,
            "dunnett": float(money.loc[v, "p, Dunnett"]),
        }
        for v in VARIANTS
    }
    | {"control": float(revenue_by_arm[CONTROL].mean())},
    "eta": {
        "finished": float(eta_finished),
        "converted": float(eta_converted),
        "finished_by_arm": {name: float(finished_by_arm[name].mean()) for name in ARM_NAMES},
    },
    "family": {
        "tests": m_tests,
        "measures": len(MEASURES),
        "counts": counts.reset_index(names="correction").to_dict("records"),
        "alarms": alarms.reset_index(names="correction").to_dict("records"),
        "replay_tests": int(replay_p.shape[1]),
        "replay_nulls": int(is_null.sum()),
    },
    "truth": {
        "rates": {name: float(truth.loc[name, "converted"]) for name in ARM_NAMES},
        "lift": {v: 100 * float(true_lift[v]) for v in VARIANTS},
    },
    "replays": {
        "n": REPLAYS, "view": replay_view.reset_index(names="variant").to_dict("records"), "b_over_c": b_over_c, "bc_significant": bc_significant,
        "shown": [{"lift": series_of(100 * lift_draws[r], 3), "se": series_of(100 * replay_se[r], 3), "detected": [bool(v) for v in detected[r]]} for r in range(SHOWN_REPLAYS)],
    },  # fmt: skip
    "scorecard": scorecard.reset_index(names="arm")
    .assign(**{"p, Holm": scorecard["p, Holm"].fillna(-1).to_numpy()})
    .to_dict("records"),
    "b_vs_c": {"p": b_vs_c.p, "to_separate": int(to_separate), "months": float(to_separate * 2 / expected_accounts)},
    "bandits": {
        "visitors": VISITORS, "runs": RUNS, "rates": series_of(rates, 5), "click_rates": series_of(click_rates, 4), "x": [int(v) for v in played["Thompson sampling"]["visitors"]],
        "regret": {policy: series_of(result["regret"], 1) for policy, result in played.items()}, "share": {policy: series_of(result["share"], 4) for policy, result in played.items()},
        "picked": {policy: float(result["picked_best"]) for policy, result in played.items()},
        "epsilon": [{"eps": eps, "regret": float(r["regret"][-1]), "best": float(r["share_best"]), "control": float(r["share"][0]), "picked": float(r["picked_best"])} for eps, r in by_epsilon.items()],
        "delay": delay_table.to_dict("records"), "lift_se": {k: float(v) for k, v in lift_se.items()},
    },  # fmt: skip
    "money": {
        "visitors": visitors_per_month, "fee": fee, "churn": monthly_churn, "months": HORIZON_MONTHS, "mrr_now": mrr_now, "extra_subscribers": [float(visitors_per_month * v) for v in (lift_low, lift_measured, lift_high)],
        "path": {name: series_of(values, 0) for name, values in path.items()}, "after_year": {k: float(v) for k, v in after_year.items()}, "cash": {k: float(v) for k, v in first_year_cash.items()},
        "sensitivity": sensitivity.reset_index(names="lift").to_dict("records"), "worst": float(sensitivity.to_numpy().min()), "if_a": float(if_a_shipped), "if_c": float(if_c_shipped),
    },  # fmt: skip
    "example": {
        "started": int(tune_day["n_started"][example]),
        "topic": sim.TOPICS[example_topics.index[0]],
        "on_topic": int(example_topics.iloc[0]),
        "finished": len(example_done),
        "rows": seen_by_all.to_dict("records"),
    },
    "names": {
        "control": CONTROL,
        "variants": list(VARIANTS),
        "models": VARIANTS,
        "shipped": SHIPPED,
        "arms": ARM_NAMES,
        "league": LEAGUE,
    },
    "tests_run": 14,
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {
        p: version(p)
        for p in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "lightgbm", "numba", "matplotlib")
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml06_recsys_experiments.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
