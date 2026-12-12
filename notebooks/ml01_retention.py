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
# # Subscriber retention: who to contact with a fixed budget
#
# **Question.** A video-streaming service loses 15% of its subscribers every quarter. The retention desk can contact
# one customer in ten with an offer of two free months. Which customers should it contact so that the campaign
# saves the most money?
#
# **How this notebook is written.** It is a story in 13 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# The project is also a tour of classification: 21 models, the statistical tests and the metrics of the trade are
# each applied to the same question, compared, and kept or discarded with a stated reason. Chapter 12 is a
# glossary of all 124 terms, defined by what they did here.
#
# All data is simulated. The simulator is part of the project, so the truth is known and every method can be
# checked against it. Nothing comes from an employer or a client.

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
from scipy import stats as st

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p01_retention)
from mlkit import compare, stats, viz  # noqa: E402
from mlkit import story  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p01_retention.data_gen import simulate as sim  # noqa: E402
from p01_retention.src import features as F  # noqa: E402
from p01_retention.src import models as M  # noqa: E402
from p01_retention.src import policy  # noqa: E402
from p01_retention.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.width", 160, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"

# %% [markdown]
# ## 1 · Executive summary
#
# - **Problem.** 15% of subscribers cancel each quarter. The retention desk can contact 10% of customers, and
#   today it chooses them with a rule of thumb: monthly contract and less than a year of tenure.
# - **Decision.** Replace the rule with a churn score from a logistic regression on engineered features, contact the
#   top 10%, and do not enlarge the campaign: beyond about 1,300 contacts per 10,000 customers each extra call costs
#   more than it saves.
# - **Impact.** On customers the model had never seen, 58% of those it selects were really leaving, against 23% with
#   the rule. Per 10,000 customers and per quarter, the campaign goes from losing \$6,996 to earning \$4,151.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **The decision.** Every quarter the retention desk picks the customers who will receive a call and an offer of
# two free months. It has budget for one customer in ten.
#
# **The KPI.** *Revenue saved*: the margin kept from customers who were going to leave and stayed because they
# were contacted, minus what the campaign costs.
#
# **What each kind of error costs.** A model that says "this customer will leave" can be wrong in two ways, and
# the two do not cost the same.

# %%
chapter("2 · Business understanding")
costs = pd.DataFrame(
    {
        "what happens": [
            "The customer was leaving, is contacted, and stays",
            "The customer was leaving, is contacted, and leaves anyway",
            "The customer was staying and is contacted (false positive)",
            "The customer was leaving and is not contacted (false negative)",
        ],
        "money": [
            "+ margin of the months kept, − the free months, − the contact",
            "− the contact",
            "− the contact, and − the free months if the offer is taken",
            "− the margin that customer would have brought",
        ],
    }
)
display(costs)
explain(
    "Cost of errors",
    why="a model is judged by what its mistakes cost, so the costs are written down before any modelling.",
    good="the two costs are stated in dollars and the metric used later weighs them accordingly.",
    bad="the model is tuned for accuracy, which treats a missed leaver and a wasted contact as the same mistake.",
    here=f"a contact costs ${sim.CONTACT_COST:.0f} of agent time and the offer is {sim.OFFER_MONTHS} free months. "
    "The exact dollar values per customer are computed in chapter 10, where the score is turned into money.",
    plain="calling someone who was never leaving wastes a little money; not calling someone who leaves loses a customer. "
    "The second mistake is the expensive one, so the model should lean towards calling.",
)
say(
    "**Success criterion.** The model is worth deploying if, with the same budget of contacts, it saves more money than "
    "the current rule on customers it has never seen, and the difference is larger than chance can explain."
)
explain(
    "CRISP-DM: the order of the work",
    why="projects fail more often from skipping a step than from a weak model. CRISP-DM is the standard checklist of steps, and the "
    "chapters of this notebook follow it.",
    good="each phase is done in order and its output is written down before the next begins.",
    bad="starting with the model. Without the business question there is nothing to optimise, and without understanding the data "
    "there is nothing to trust.",
    here="business understanding (chapters 1 and 2), data understanding (3 to 5), data preparation (6), modelling (7), evaluation "
    "(8 to 10), deployment (11 and 13).",
    plain="first ask what decision is being made, then look at the data, and only then build anything.",
    topics=["CRISP-DM"],
)

# %% [markdown]
# ## 3 · The data: a simulator with a known truth
#
# There is no real customer in this project. The 50,000 subscribers are generated by the function below, which
# first draws each customer's characteristics and then decides who cancels with a formula. Two things follow:
#
# 1. The data can be made as untidy as a real extract on purpose: gaps of three kinds, impossible values, a
#    column that should not be there.
# 2. The formula is known, so later chapters can ask of every model and every test: *did it find what was planted?*
#
# This is the planted truth, the contribution of each column to the log-odds of cancelling:

# %%
chapter("3 · The data: a simulator with a known truth")
show_source(sim._log_odds, "The planted truth (data_gen/simulate.py)")

# %%
raw, truth, planted = sim.simulate()  # observed table, what only the simulator knows, planted contributions
y_all = raw["churned"].to_numpy()
print(f"{len(raw):,} customers, {raw.shape[1] - 2} columns besides the id and the outcome, {y_all.mean():.1%} cancel")
same_seed = sim.simulate(n=2000)[0].equals(sim.simulate(n=2000)[0])
other_seed = sim.simulate(n=2000, seed=SEED + 1)[0]["churned"].mean()
explain(
    "Seed and reproducibility",
    why="the simulator, the data splits and several models use random numbers. A seed fixes the sequence of those numbers, so anyone "
    "who runs this notebook gets the same customers and the same results. Without it, no figure on this page could be checked.",
    good="two runs with the same seed give identical data; the library versions are pinned in `requirements.txt` and printed at the end.",
    bad="a result that changes every time the code runs, or a seed chosen after trying several until the result looked good.",
    here=f"the seed is {SEED}. Generating 2,000 customers twice with it gives identical tables: {same_seed}. With the seed plus one the "
    f"churn rate of those 2,000 is {other_seed:.1%} instead of {sim.simulate(n=2000)[0]['churned'].mean():.1%}: same world, different draw.",
    plain="it is the number on a deck of cards that makes it shuffle the same way every time.",
    topics=["seed", "reproducibility"],
)
display(sim.DICTIONARY)
explain(
    "Features, target, label, ground truth",
    why="these four words are used in every later chapter, so they are pinned to this table once.",
    here=f"the 24 columns recorded 'before' are the features. `churned` is the target; its value for one customer "
    f"(0 or 1) is that customer's label. The labels are the ground truth. The simulator also keeps a deeper truth that real "
    f"data never has: each customer's true probability of cancelling (from {truth['p_true'].min():.1%} to {truth['p_true'].max():.1%}).",
    plain="features are what we know about a customer today, the target is what we want to know about tomorrow.",
    topics=["feature", "target", "label", "ground truth"],
)

# %%
strength = (planted - planted.mean()).abs().mean().sort_values()  # how much each column moves the log-odds, on average
fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
a.barh(strength.index, strength.values, color=BLUE)
viz.label_bars(a)
a.set_title("What the simulator planted: strength of each column")
a.set_xlabel("average movement of the log-odds of cancelling")
a.grid(axis="y", visible=False)
b.hist(truth["p_true"], bins=50, color=BLUE)
b.axvline(truth["p_true"].mean(), color=ORANGE, ls="--")
b.text(truth["p_true"].mean() + 0.01, b.get_ylim()[1] * 0.9, f"average {truth['p_true'].mean():.0%}", color=ORANGE)
b.set_title("True probability of cancelling, per customer")
b.set_xlabel("probability of cancelling in 90 days")
b.set_ylabel("customers")
fig.tight_layout()
plt.show()
ceiling_note = (truth["p_true"] > 0.5).mean()
explain(
    "Reading the planted truth",
    why="it is the answer key. Chapter 9 compares what the model says matters with this chart.",
    good="a later model ranks the columns in roughly this order and gives the two noise columns no weight.",
    bad="a model leans on a column that is not in this chart, or on the leaked column.",
    here=f"usage, contract and tenure matter most. Most customers are unlikely to leave: only {ceiling_note:.1%} have a true "
    f"probability above 50%. Cancelling is partly luck, so no model can be right about everyone.",
    plain="even with perfect knowledge of every customer, we could only say 'this one has a 30% chance of leaving'. "
    "That sets a ceiling on how good any model can be.",
)
# %% [markdown]
# ## 4 · First look at the data (EDA)
#
# Before anything is examined, the customers are divided into three groups, and two of them are put away. The
# reason is simple: every chart looked at is a decision about the model, and a decision made after seeing the
# customers used for the final score would flatter that score.

# %%
chapter("4 · First look at the data (EDA)")
from sklearn.model_selection import train_test_split

rows = np.arange(len(raw))
i_train, i_rest = train_test_split(rows, train_size=0.6, stratify=y_all, random_state=SEED)
i_val, i_test = train_test_split(i_rest, test_size=0.5, stratify=y_all[i_rest], random_state=SEED)
train, val, test = raw.iloc[i_train], raw.iloc[i_val], raw.iloc[i_test]
y_train, y_val, y_test = y_all[i_train], y_all[i_val], y_all[i_test]
parts = pd.DataFrame(
    {"customers": [len(train), len(val), len(test)], "cancel": [y_train.mean(), y_val.mean(), y_test.mean()]},
    index=["train (fit models)", "validation (choose between models)", "test (opened once, in chapter 8)"],
)
display(parts.assign(cancel=parts["cancel"].map("{:.2%}".format)))

rng = np.random.default_rng(SEED)
plain_split = np.array(
    [y_all[rng.choice(len(y_all), 500, replace=False)].mean() for _ in range(2000)]
)  # 500 customers, unstratified
fig, ax = plt.subplots(figsize=(7.6, 2.9))
ax.hist(plain_split, bins=30, color=GREY, label="plain random split")
ax.axvline(y_all.mean(), color=ORANGE, lw=2.5, label="stratified split (always)")
ax.set_title("Share of leavers in a held-out group of 500 customers, 2,000 random draws")
ax.set_xlabel("share of leavers in the group")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend()
plt.show()
explain(
    "Train, validation and test, stratified",
    why="a model must be scored on customers it has not seen, and the choice between models must not use the customers "
    "kept for the final score. Stratifying keeps the share of leavers identical in every part.",
    good="three parts with the same share of leavers; the test part is used once.",
    bad="one part with noticeably more leavers than another (scores are not comparable), or a test set consulted repeatedly "
    "while tuning (the final score becomes optimistic).",
    here=f"{len(train):,} / {len(val):,} / {len(test):,} customers, each with {y_train.mean():.1%} leavers. Without stratifying, a "
    f"group of 500 would hold anywhere from {np.percentile(plain_split, 2.5):.1%} to {np.percentile(plain_split, 97.5):.1%} leavers "
    "by luck alone. From here to chapter 8 only the training customers are looked at.",
    plain="we hide a fifth of the customers in a drawer, and only open it at the end to check the model honestly.",
    topics=["train/validation/test split", "stratified split"],
)

# %%
profile = pd.DataFrame(
    {
        "type": train.dtypes.astype(str),
        "missing": train.isna().mean().map("{:.1%}".format),
        "distinct": train.nunique(),
        "min": train.min(numeric_only=True),
        "median": train.median(numeric_only=True),
        "max": train.max(numeric_only=True),
    }
).drop(index="customer_id")
display(profile.round(2).fillna(""))
explain(
    "Profile of every column",
    why="one table shows what cannot be right before any model hides it: gaps, impossible values, columns with a single value.",
    good="ranges that make sense for the business and gaps that are understood.",
    bad="values outside what is physically possible, or a column that is mostly empty.",
    here=f"three columns have gaps ({train['satisfaction_score'].isna().mean():.0%} of satisfaction scores are missing). "
    f"`hours_watched_30d` reaches {train['hours_watched_30d'].max():,.0f} hours, and a 30-day window only has 720. "
    f"`monthly_charge` reaches ${train['monthly_charge'].max():,.0f} when the dearest plan costs ${max(sim.PLAN_PRICE.values()):.2f}. "
    "The next two charts look at the gaps and at the impossible values.",
    plain="a quick health check of the spreadsheet before trusting it.",
    topics=["EDA"],
)

# %%
t_train = truth.iloc[i_train]
QUARTILES = {0: "lowest\nquarter", 1: "2nd", 2: "3rd", 3: "highest\nquarter"}
gaps = {
    "hours_change_pct\nmissing completely at random": train["hours_change_pct"]
    .isna()
    .groupby(pd.qcut(train["tenure_months"].to_numpy(), 4, labels=False))
    .mean()
    .rename(QUARTILES),
    "satisfaction_score\nmissing at random (depends on what we see)": train["satisfaction_score"]
    .isna()
    .groupby(
        np.select(
            [
                (train["support_tickets_90d"] > 0) & (train["tenure_months"] > 12),
                train["support_tickets_90d"] > 0,
                train["tenure_months"] > 12,
            ],
            ["ticket,\n>1 year", "ticket,\n≤1 year", "no ticket,\n>1 year"],
            "no ticket,\n≤1 year",
        )
    )
    .mean(),
    "household_income_k\nmissing not at random (depends on itself)": train["household_income_k"]
    .isna()
    .groupby(pd.qcut(t_train["income_true"].to_numpy(), 4, labels=False))
    .mean()
    .rename(QUARTILES),
}
xlabels = [
    "by tenure quartile",
    "by what we know about the customer",
    "by TRUE income quartile (only the simulator sees it)",
]
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5), sharey=True)
for ax, (title, rate), xl, colour in zip(axes, gaps.items(), xlabels, [BLUE, AMBER, ORANGE]):
    ax.bar([str(i) for i in rate.index], rate.values, color=colour)
    viz.label_bars(ax, "{:.0%}", horizontal=False)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel(xl)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("share missing")
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
fig.tight_layout()
plt.show()
explain(
    "Three kinds of missing values",
    why="what to do with a gap depends on why it is there. Filling in a number is safe for the first kind, acceptable for the "
    "second, and misleading for the third.",
    good="flat bars: the gap has nothing to do with the customer, so the rows that remain are a fair sample.",
    bad="bars that rise or fall: the customers with a value differ from those without, and an average of the observed values is biased.",
    here="usage change is missing for about 3% of every group (a tracking glitch). Satisfaction is missing mostly for customers "
    "who never opened a ticket: explainable by columns we have. Income is missing more for high earners, which nobody could see "
    "from the data alone; the simulator knows it. The preparation in chapter 6 fills each gap with the training median and adds a "
    "column that says 'this value was missing', so the model can use the gap itself as a signal.",
    plain="an empty cell can be an accident or a message. 'Prefers not to say' is a message.",
)

# %%
fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.4))
a.hist(np.log10(train["hours_watched_30d"].clip(lower=0.1)), bins=60, color=BLUE)
a.axvline(np.log10(720), color=ORANGE, ls="--")
a.text(np.log10(720) - 0.05, a.get_ylim()[1] * 0.85, "720 h:\na whole month", color=ORANGE, ha="right")
a.set_xticks([-1, 0, 1, 2, 3], ["0.1", "1", "10", "100", "1,000"])
a.set_title("Hours watched in 30 days (log scale)")
a.set_xlabel("hours")
b.hist(train["monthly_charge"], bins=80, color=BLUE)
b.set_yscale("log")
b.axvline(40, color=ORANGE, ls="--")
b.text(45, 2000, "ten times a real price:\na misplaced decimal", color=ORANGE)
b.set_title("Monthly charge (customers on a log scale)")
b.set_xlabel("dollars per month")
fig.tight_layout()
plt.show()
n_hours, n_charge = int((train["hours_watched_30d"] > 500).sum()), int((train["monthly_charge"] > 40).sum())
explain(
    "Impossible values",
    why="a few extreme values can drag averages, scales and straight-line models far from where most customers are.",
    good="extremes that are real (a heavy user) are kept; extremes that are errors are neutralised without deleting the customer.",
    bad="deleting rows (those customers still need a score next quarter) or leaving errors in (they distort scaling and distances).",
    here=f"{n_hours} customers show more than 500 hours in a month (shared accounts) and {n_charge} are billed over $40 (a decimal "
    "error). The preparation clips every number to the range seen in 99.8% of training customers. The limits are learned from "
    "training data only.",
    plain="when a form says someone is 300 years old, we do not throw the form away; we just stop believing that one number.",
)

# %%
leavers, stayers = train[y_train == 1], train[y_train == 0]
numbers = [
    "tenure_months",
    "hours_watched_30d",
    "hours_change_pct",
    "days_since_last_login",
    "satisfaction_score",
    "monthly_charge",
]
fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.4))
for ax, col in zip(axes.ravel(), numbers):
    hi = train[col].quantile(0.99)
    bins = np.linspace(train[col].min(), hi, 31)
    ax.hist(stayers[col].clip(upper=hi), bins=bins, density=True, color=BLUE, alpha=0.55, label="stay")
    ax.hist(leavers[col].clip(upper=hi), bins=bins, density=True, color=ORANGE, alpha=0.55, label="leave")
    ax.set_title(col, fontsize=9.5)
    ax.set_yticks([])
axes[0, 0].legend()
fig.suptitle("Where leavers differ from stayers", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
plt.show()

cats = ["contract", "plan", "payment_method", "acquisition_channel"]
fig, axes = plt.subplots(1, 4, figsize=(10.8, 3.2), sharey=True)
for ax, col in zip(axes, cats):
    rate = train.groupby(col)["churned"].mean().sort_values()
    ax.bar(rate.index, rate.values, color=[ORANGE if v > y_train.mean() else BLUE for v in rate.values])
    ax.axhline(y_train.mean(), color=INK, lw=1, ls="--")
    ax.set_title(col, fontsize=9.5)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("share who cancel")
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
fig.tight_layout()
plt.show()
by_contract = train.groupby("contract")["churned"].mean()
explain(
    "Shapes by outcome",
    why="to see which columns separate leavers from stayers at all, and whether the relation is a straight line or a threshold. "
    "That decides which features to build and which models can use them.",
    good="visibly different shapes for the two groups: the column carries signal.",
    bad="identical shapes: on its own, the column tells nothing.",
    here=f"leavers are newer, watch less, watch less than they used to, and logged in longer ago. Monthly contracts cancel at "
    f"{by_contract['Monthly']:.0%} against {by_contract['Annual']:.0%} for annual ones (dashed line: the average). The classes are "
    f"unbalanced: {y_train.mean():.0%} leave, so a model that says 'nobody leaves' is right {1 - y_train.mean():.0%} of the time and useless.",
    plain="people who stop watching are on their way out, and people who pay month to month can leave any month.",
)

# %%
corr_cols = [
    "tenure_months",
    "monthly_charge",
    "price_increase_pct",
    "hours_watched_30d",
    "hours_change_pct",
    "days_since_last_login",
    "support_tickets_90d",
    "payment_failures_6m",
    "satisfaction_score",
    "n_profiles",
    "age",
    "household_income_k",
    "churned",
]
corr = train[corr_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.4, 5.8))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=60, ha="right")
ax.set_yticks(range(len(corr_cols)), corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        if i != j and abs(corr.iloc[i, j]) >= 0.15:
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}".replace("0.", "."), ha="center", va="center", fontsize=7, color=INK)
ax.grid(False)
ax.set_title("Rank correlation between numeric columns (training customers)")
fig.colorbar(im, shrink=0.7)
fig.tight_layout()
plt.show()
explain(
    "Correlation between features",
    why="features that move together share information. A linear model then cannot tell which of them deserves the weight, "
    "and importance scores get split between them.",
    good="mostly pale cells: each column brings something of its own.",
    bad="pairs above about 0.8: one of the two is nearly redundant and coefficients become unstable.",
    here=f"the usage columns move together (hours and days since last login: {corr.loc['hours_watched_30d', 'days_since_last_login']:.2f}), "
    "because both follow a hidden state the simulator calls 'disengaged'. Nothing is redundant enough to drop, but chapter 9 "
    "has to read the importance of these columns as a group.",
    plain="'watches little' and 'has not logged in lately' are two symptoms of the same thing.",
)

# %% [markdown]
# ### A column that predicts too well
#
# The last check of the first look: how well does each column, alone, separate leavers from stayers?

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

candidates = [c for c in train.columns if c not in ("customer_id", "churned")]


def solo_auc(col: str) -> float:
    """AUC of one column used alone: numeric columns as they are, categories by their churn rate."""
    x = train[col]
    score = x.fillna(x.median()) if pd.api.types.is_numeric_dtype(x) else x.map(train.groupby(col)["churned"].mean())
    auc = roc_auc_score(y_train, score)
    return max(auc, 1 - auc)


solo = pd.Series({c: solo_auc(c) for c in candidates}).sort_values()
fig, ax = plt.subplots(figsize=(7.6, 6.0))
ax.barh(solo.index, solo.values, color=[ORANGE if c == sim.LEAK else GREY if c in sim.NOISE else BLUE for c in solo.index])
ax.axvline(0.5, color=INK, lw=1, ls="--")
ax.set_xlim(0.45, 1.0)
viz.label_bars(ax)
ax.set_title("How well each column alone separates leavers from stayers (AUC)")
ax.set_xlabel("0.5 = no better than a coin, 1.0 = perfect")
ax.grid(axis="y", visible=False)
plt.show()

num_cols = [c for c in candidates if pd.api.types.is_numeric_dtype(train[c])]
quick = lambda cols: make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)
).fit(train[cols], y_train)
with_leak, without_leak = quick(num_cols), quick([c for c in num_cols if c != sim.LEAK])
in_production = val[num_cols].assign(
    **{sim.LEAK: 0.0}
)  # on the day of scoring nobody has cancelled yet, so the column is always 0
leak_auc = {
    "with the leaked column, validation": roc_auc_score(y_val, with_leak.predict_proba(val[num_cols])[:, 1]),
    "with the leaked column, in production": roc_auc_score(y_val, with_leak.predict_proba(in_production)[:, 1]),
    "without it": roc_auc_score(y_val, without_leak.predict_proba(val[[c for c in num_cols if c != sim.LEAK]])[:, 1]),
}
display(pd.Series(leak_auc, name="AUC").round(3).to_frame())
explain(
    "Data leakage",
    why="a column recorded after the outcome makes a model look brilliant in the notebook and useless in production, where "
    "that column does not exist yet. It is the most expensive mistake in applied modelling.",
    good="no single column is far better than the rest, and every column existed before the prediction date.",
    bad="one column near 1.0, or a score that is 'too good to be true'.",
    here=f"`{sim.LEAK}` alone reaches an AUC of {solo[sim.LEAK]:.2f}; the best honest column reaches {solo.drop(sim.LEAK).max():.2f}. "
    f"The data dictionary says why: it is written by billing after a cancellation. A model trained with it scores "
    f"{leak_auc['with the leaked column, validation']:.3f} in validation and {leak_auc['with the leaked column, in production']:.3f} "
    f"on the day it is used, below the {leak_auc['without it']:.3f} of the model that never saw it. The column is removed. "
    "The two noise columns (grey) sit at 0.5, as they should.",
    plain="it is like predicting who will miss a flight by checking who asked for a refund afterwards.",
    topics=["data leakage"],
)
features_raw = [c for c in F.RAW_FEATURES]  # the 24 usable columns; the leaked one is not among them
assert sim.LEAK not in features_raw and len(features_raw) == 24
# %% [markdown]
# ## 5 · Is the difference real? Statistical tests
#
# The charts suggest that leavers differ from stayers. A test asks a narrower question: *could a difference this
# large appear by chance if there were none?* Each test below states the question, checks what the test
# assumes, and reports two numbers: the **p-value** (how surprising the data would be if there were no
# difference) and the **effect size** (how big the difference is). With 30,000 customers the p-value is almost
# always tiny, so the effect size is the number that matters.

# %%
chapter("5 · Is the difference real? Statistical tests")
table_plan = (
    pd.crosstab(train["plan"], train["churned"])
    .loc[["Basic", "Standard", "Premium"]]
    .rename(columns={0: "stay", 1: "leave"})
)
chi = stats.chi2_independence(table_plan)
expected = pd.DataFrame(chi.extra["expected"], index=table_plan.index, columns=table_plan.columns)
fig, ax = plt.subplots(figsize=(7.6, 3.2))
pos = np.arange(3)
ax.bar(pos - 0.2, table_plan["leave"], 0.4, color=ORANGE, label="leavers observed")
ax.bar(pos + 0.2, expected["leave"], 0.4, color=GREY, label="leavers expected if plan did not matter")
ax.set_xticks(pos, table_plan.index)
viz.label_bars(ax, "{:,.0f}", horizontal=False)
ax.set_title("Plan and cancelling: observed against 'no relation'")
ax.grid(axis="x", visible=False)
ax.set_ylim(0, table_plan["leave"].max() * 1.4)
ax.legend(loc="upper center", ncol=2, frameon=False)
plt.show()
chi_contract = stats.chi2_independence(pd.crosstab(train["contract"], train["churned"]))
chi.show(
    "Chi-square test of independence: plan and cancelling",
    why="both columns are categories, so the question is whether the mix of leavers changes from plan to plan. The test compares "
    "the counts in each cell with the counts expected if plan and cancelling were unrelated.",
    here=f"Basic has {table_plan.loc['Basic', 'leave'] - expected.loc['Basic', 'leave']:+,.0f} leavers against the 'no relation' "
    f"count and Premium {table_plan.loc['Premium', 'leave'] - expected.loc['Premium', 'leave']:+,.0f}. The relation is real and weak. "
    f"For comparison, contract type has a Cramér's V of {chi_contract.effect:.2f}: {chi_contract.effect / chi.effect:.1f} times stronger.",
    plain="cheaper plans do lose a few more customers than chance would explain, but plan alone says little about who leaves.",
    good="p below 0.05 and a Cramér's V of at least 0.1: the two columns are related enough to matter.",
    bad="p above 0.05 (no evidence of a relation), or p below 0.05 with V near 0 (related, but too weakly to use). "
    "If any expected count were below 5, the p-value would not be reliable.",
    topics=["chi-square test of independence", "Cramér's V"],
)

# %%
clip = lambda s: s.clip(
    upper=train[s.name].quantile(0.999)
)  # noqa: E731  the decimal errors would dominate a comparison of means
charge_leave, charge_stay = clip(leavers["monthly_charge"]).to_numpy(), clip(stayers["monthly_charge"]).to_numpy()
student, welch = stats.two_means(charge_leave, charge_stay, equal_var=True), stats.two_means(
    charge_leave, charge_stay, equal_var=False
)
fig, ax = plt.subplots(figsize=(7.6, 3.0))
bins = np.linspace(4, 30, 40)
ax.hist(charge_stay, bins=bins, density=True, color=BLUE, alpha=0.55, label=f"stay: mean ${charge_stay.mean():.2f}")
ax.hist(charge_leave, bins=bins, density=True, color=ORANGE, alpha=0.55, label=f"leave: mean ${charge_leave.mean():.2f}")
ax.axvline(charge_stay.mean(), color=BLUE, ls="--")
ax.axvline(charge_leave.mean(), color=ORANGE, ls="--")
ax.set_title("Monthly charge of leavers and stayers")
ax.set_xlabel("dollars per month")
ax.set_yticks([])
ax.legend()
plt.show()
student.show(
    "Student's t-test: do leavers pay a different monthly charge?",
    why="it compares two averages. Student's version pools the two groups' variances into one, which is only right if both groups vary equally.",
    here=f"Leavers pay ${abs(student.extra['diff']):.2f} {'less' if student.extra['diff'] < 0 else 'more'} per month on average. "
    f"Levene's test {'does not reject' if student.assumptions_hold else 'rejects'} equal variances here, so Student's test is "
    f"{'valid' if student.assumptions_hold else 'not valid'}; the next card shows the version that does not need that assumption.",
    plain="leavers pay slightly less per month than stayers; the gap is real but tiny.",
    topics=["Student's t-test", "Cohen's d"],
)
welch.show(
    "Welch's t-test: the same comparison without assuming equal variances",
    why="Welch's version lets each group have its own variance. It costs nothing when variances are equal and protects when they are "
    "not, which is why it is the safer default.",
    here=f"The conclusion does not change (Student p {stats.fmt_p(student.p)}, Welch p {stats.fmt_p(welch.p)}) because the groups are "
    f"large. The effect size is what matters: {abs(welch.effect):.2f} standard deviations is {welch.effect_size}. Monthly charge on its own "
    "is a weak signal.",
    plain="same answer with the more careful test: a real difference of a few cents, too small to act on.",
    topics=["Welch's t-test"],
)

# %%
mw = stats.mann_whitney(leavers["tenure_months"].to_numpy(), stayers["tenure_months"].to_numpy())
fig, ax = plt.subplots(figsize=(7.6, 3.0))
for data, colour, name in ((stayers["tenure_months"], BLUE, "stay"), (leavers["tenure_months"], ORANGE, "leave")):
    xs = np.sort(data.to_numpy())
    ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=colour, label=f"{name}: median {np.median(xs):.0f} months")
ax.set_title("Tenure: share of customers with at most this many months")
ax.set_xlabel("months since signing up")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend()
plt.show()
mw.show(
    "Mann-Whitney U test: are leavers newer customers?",
    why=f"tenure is strongly skewed (skewness {st.skew(train['tenure_months']):.1f}): a few very old accounts pull the average. This test "
    "compares ranks, so it asks whether one group tends to have larger values, whatever the shape.",
    here=f"A randomly chosen leaver has a longer tenure than a randomly chosen stayer only {mw.extra['p_a_greater']:.0%} of the time "
    "(50% would mean no difference).",
    plain=f"pick one customer who left and one who stayed: about {10 * (1 - mw.extra['p_a_greater']):.0f} times out of ten the one who "
    "left is the newer customer.",
    good="p below 0.05 and a rank-biserial r of at least 0.1 in absolute value.",
    bad="p above 0.05, or an r so close to 0 that the two groups overlap almost completely.",
    topics=["Mann-Whitney U test", "rank-biserial r"],
)

# %%
change_leave, change_stay = leavers["hours_change_pct"].dropna().to_numpy(), stayers["hours_change_pct"].dropna().to_numpy()
perm = stats.permutation_mean_diff(change_leave, change_stay, n_perm=5000, seed=SEED)
fig, ax = plt.subplots(figsize=(7.6, 2.9))
ax.hist(perm.extra["null"], bins=50, color=GREY, label="difference when the labels are shuffled")
ax.axvline(perm.statistic, color=ORANGE, lw=2.5, label=f"observed difference: {perm.statistic:+.3f}")
ax.set_title("Change in hours watched, leavers minus stayers")
ax.set_xlabel("difference of means")
ax.set_yticks([])
ax.legend(loc="upper center")
plt.show()
perm.show(
    "Permutation test: is the drop in usage real?",
    why="it makes no assumption about the shape of the data. If leaving had nothing to do with usage, the labels 'left' and 'stayed' "
    "could be shuffled without changing anything; the grey histogram is what shuffling produces.",
    here=f"None of the {perm.extra['n_perm']:,} shuffles comes close to the observed gap. Leavers' usage fell "
    f"{100 * abs(perm.statistic):.0f} percentage points more than stayers'.",
    plain="we scrambled who left and who stayed five thousand times. Chance never produced a gap like the real one.",
    good="the observed line far outside the grey histogram.",
    bad="the observed line inside the histogram: chance alone explains the gap.",
    topics=["permutation test"],
)

# %%
two_by_two = pd.crosstab(train["contract"], train["churned"]).loc[["Monthly", "Annual"], [1, 0]]
ratio, lo, hi, risk = stats.odds_ratio(two_by_two)
explain(
    "Odds ratio and relative risk: monthly against annual contracts",
    why="'significant' does not say how much more likely. These two numbers do, in a form a manager can repeat.",
    good="an interval that stays clear of 1: the two groups differ.",
    bad="an interval that includes 1: the data cannot tell whether the risk is higher, equal or lower.",
    here=f"a monthly customer is {risk:.1f} times as likely to cancel as an annual one (relative risk). In odds, the ratio is "
    f"{ratio:.2f}, with a 95% interval from {lo:.2f} to {hi:.2f}.",
    plain=f"customers who can leave any month leave about {risk:.1f} times as often.",
    topics=["odds ratio and relative risk"],
)

# %%
numeric_tests = []
for col in F.NUMERIC:
    a, b = clip(leavers[col]).dropna().to_numpy(), clip(stayers[col]).dropna().to_numpy()
    r = stats.two_means(a, b, equal_var=False)
    numeric_tests.append({"column": col, "p": r.p, "d": r.effect, "size": r.effect_size})
numeric_tests = pd.DataFrame(numeric_tests).set_index("column").sort_values("d", key=np.abs)
colours = [
    GREY if p >= 0.05 else AMBER if s == "negligible" else BLUE for p, s in zip(numeric_tests["p"], numeric_tests["size"])
]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.barh(numeric_tests.index, numeric_tests["d"].abs(), color=colours)
ax.axvline(0.2, color=INK, lw=1, ls="--")
ax.text(0.205, 0.2, "0.2: 'small'", fontsize=8.5)
ax.set_title("Effect size of every numeric column (Welch's test, |Cohen's d|)")
ax.set_xlabel("difference between leavers and stayers, in standard deviations")
ax.grid(axis="y", visible=False)
ax.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, AMBER, GREY)],
    labels=["significant and at least small", "significant but negligible", "not significant"],
    loc="lower right",
)
plt.show()
n_sig, n_neg = int((numeric_tests["p"] < 0.05).sum()), int(
    ((numeric_tests["p"] < 0.05) & (numeric_tests["size"] == "negligible")).sum()
)
explain(
    "Significant is not the same as important",
    why="with tens of thousands of customers a test detects differences far too small to matter. Reading p-values alone would "
    "declare almost everything a finding.",
    good="blue bars: a difference that is both real and large enough to use.",
    bad="amber bars read as findings. They are real differences nobody should act on.",
    here=f"{n_sig} of {len(numeric_tests)} numeric columns are 'significant' and {n_neg} of those have a negligible effect. "
    f"The noise column `app_version_minor` has p = {numeric_tests.loc['app_version_minor', 'p']:.2f}, as a column with no effect should "
    "most of the time.",
    plain="with enough customers, even a difference of a few cents is 'statistically significant'. The question is whether it is big.",
)

# %% [markdown]
# ### Which test to trust? An experiment
#
# Three tests can compare two groups: Student's t, Welch's t and Mann-Whitney. Because data can be simulated, each
# can be put on trial. Draw two groups 4,000 times **with no real difference** and count how often each test
# raises a false alarm at the 5% level (it should be 5%). Then add a real difference and count how often each
# test finds it (its *power*).


# %%
def trial(make_a, make_b, shift: float, runs: int = 4000, seed: int = 1) -> dict[str, float]:
    """Share of runs in which each test rejects at 5%. With shift=0 that is the false-alarm rate, otherwise the power."""
    rng = np.random.default_rng(seed)
    a, b = make_a(rng, runs), make_b(rng, runs) + shift
    return {
        "Student's t": float((st.ttest_ind(a, b, axis=1, equal_var=True).pvalue < 0.05).mean()),
        "Welch's t": float((st.ttest_ind(a, b, axis=1, equal_var=False).pvalue < 0.05).mean()),
        "Mann-Whitney": float((st.mannwhitneyu(a, b, axis=1).pvalue < 0.05).mean()),
    }


worlds = {
    "same spread,\nsame group size": (lambda r, k: r.normal(0, 1, (k, 40)), lambda r, k: r.normal(0, 1, (k, 40)), 0.6),
    "small group varies 3x more\n(20 against 100)": (
        lambda r, k: r.normal(0, 3, (k, 20)),
        lambda r, k: r.normal(0, 1, (k, 100)),
        1.5,
    ),
    "skewed values\n(like tenure)": (
        lambda r, k: r.lognormal(0, 1, (k, 30)) - np.exp(0.5),
        lambda r, k: r.lognormal(0, 1, (k, 30)) - np.exp(0.5),
        1.0,
    ),
}
false_alarms = pd.DataFrame({name: trial(a, b, 0.0) for name, (a, b, _) in worlds.items()}).T
power = pd.DataFrame({name: trial(a, b, shift) for name, (a, b, shift) in worlds.items()}).T
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
for ax, frame, title in (
    (axes[0], false_alarms, "False alarms when there is NO difference (should be 5%)"),
    (axes[1], power, "Power: real difference found"),
):
    frame.plot.bar(ax=ax, color=[BLUE, GREEN, AMBER], width=0.8, legend=ax is axes[0])
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", rotation=0, labelsize=8)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", visible=False)
axes[0].axhline(0.05, color=INK, lw=1, ls="--")
fig.tight_layout()
plt.show()
worst = false_alarms.loc["small group varies 3x more\n(20 against 100)"]
explain(
    "Which test to trust",
    why="every test promises at most 5% false alarms, but only if its assumptions hold. Simulation shows what happens when they do not.",
    good="false alarms at 5% and high power.",
    bad="false alarms well above 5% (the test cries wolf), or low power (the test is blind).",
    here=f"when the smaller group varies more, Student's t raises false alarms {worst[chr(83) + 'tudent' + chr(39) + 's t']:.0%} of the time "
    f"instead of 5%; Welch stays at {worst[chr(87) + 'elch' + chr(39) + 's t']:.0%}. With skewed values Mann-Whitney finds a real shift "
    f"{power.iloc[2]['Mann-Whitney']:.0%} of the time against {power.iloc[2][chr(87) + 'elch' + chr(39) + 's t']:.0%} for Welch. "
    "So this project uses Welch for averages and Mann-Whitney for skewed columns, which is what the cards above did.",
    plain="a smoke alarm that goes off one day in three is worse than none. Welch's test is the one that keeps its promise.",
)
# %% [markdown]
# ## 6 · Preparing the data without cheating
#
# Models need numbers on comparable scales, with no gaps. Every preparation step that *learns something from the
# data* (a median to fill gaps, a scale, the churn rate of a city) is a small model of its own, and it must learn
# from training customers only. The tool that guarantees this is a **pipeline**: preparation and model chained
# into one object that is fitted in one go.

# %%
chapter("6 · Preparing the data without cheating")
show_source(F.add_features, "Features built by hand (src/features.py)")
show_source(F.make_preprocessor, "The preprocessing pipeline (src/features.py)")

# %%
pre = F.make_preprocessor()  # engineered features, clipped, gaps filled and flagged, scaled, categories encoded
X_train = pre.fit_transform(train[features_raw], y_train)  # everything is learned here, from training customers only
X_val, X_test = pre.transform(val[features_raw]), pre.transform(test[features_raw])  # and only applied here
names = F.feature_names(pre)
pre_raw = F.make_preprocessor(engineer=False)  # the same without the hand-built features, for comparisons
Xr_train, Xr_val = pre_raw.fit_transform(train[features_raw], y_train), pre_raw.transform(val[features_raw])
print(
    f"{len(features_raw)} raw columns -> {X_train.shape[1]} model inputs ({Xr_train.shape[1]} without the hand-built features)"
)

# %% [markdown]
# ### Why a pipeline: a way to fool yourself
#
# An experiment with **no signal at all**: 300 made-up customers, 2,000 columns of pure noise, labels assigned by
# coin flip. Nothing can be predicted. Version A picks the 20 columns most related to the label using all the
# customers, and then cross-validates a model on those 20. Version B puts the same selection inside the
# pipeline, so it is redone on each training fold.

# %%
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

rng = np.random.default_rng(SEED)
noise_X, noise_y = rng.normal(size=(300, 2000)), rng.integers(0, 2, 300)
folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
picked = SelectKBest(f_classif, k=20).fit(noise_X, noise_y).transform(noise_X)  # selection has already seen every label
cheat = cross_val_score(LogisticRegression(max_iter=1000), picked, noise_y, cv=folds, scoring="roc_auc").mean()
honest = cross_val_score(
    Pipeline([("select", SelectKBest(f_classif, k=20)), ("model", LogisticRegression(max_iter=1000))]),
    noise_X,
    noise_y,
    cv=folds,
    scoring="roc_auc",
).mean()
fig, ax = plt.subplots(figsize=(7.2, 2.4))
ax.barh(["B: selection inside the pipeline", "A: selection before cross-validation"], [honest, cheat], color=[BLUE, ORANGE])
ax.axvline(0.5, color=INK, lw=1, ls="--")
ax.set_xlim(0.3, 1)
viz.label_bars(ax)
ax.set_title("Cross-validated AUC on data with no signal (the truth is 0.5)")
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "Pipeline",
    why="any step that looks at the outcome or at the distribution of the data must be refitted inside each training fold. "
    "A pipeline does that automatically; doing it by hand is where leaks happen.",
    good="a score near 0.5 on pure noise: the procedure cannot invent signal.",
    bad="a high score on pure noise: the procedure leaks, and it will flatter real models by an unknown amount.",
    here=f"selecting columns before cross-validating 'finds' an AUC of {cheat:.2f} in coin flips. The same steps inside a pipeline "
    f"give {honest:.2f}. Every score from here on comes from a pipeline fitted on training customers.",
    plain="if you choose the exam questions after seeing the answers, everybody passes. The pipeline keeps the answers locked away.",
    topics=["pipeline"],
)

# %%
from sklearn.preprocessing import TargetEncoder

sample = train[["plan", "payment_method", "city"]].head(4)
encoded = pd.DataFrame(pre.transform(train[features_raw].head(4)), columns=names, index=sample.index)
display(
    pd.concat(
        [
            sample,
            encoded[["plan"] + [c for c in names if c.startswith("payment_method")] + ["city"]].round(3).add_prefix("-> "),
        ],
        axis=1,
    )
)

ids = (
    rng.integers(0, 3000, len(train)).astype(str).reshape(-1, 1)
)  # a made-up customer-group id with 3,000 values and no meaning
ids_val = rng.integers(0, 3000, len(val)).astype(str).reshape(-1, 1)
lookup = pd.Series(y_train).groupby(ids.ravel()).mean()  # naive: each id replaced by the churn rate of ITS OWN customers
naive_train = pd.Series(ids.ravel()).map(lookup).to_numpy()
naive_val = pd.Series(ids_val.ravel()).map(lookup).fillna(y_train.mean()).to_numpy()
crossfit = TargetEncoder(target_type="binary", random_state=0)
cross_train, cross_val = crossfit.fit_transform(ids, y_train).ravel(), crossfit.transform(ids_val).ravel()
te = pd.DataFrame(
    {
        "training customers": [roc_auc_score(y_train, naive_train), roc_auc_score(y_train, cross_train)],
        "new customers": [roc_auc_score(y_val, naive_val), roc_auc_score(y_val, cross_val)],
    },
    index=["naive target encoding", "out-of-fold target encoding"],
)
display(te.round(3))
explain(
    "Three ways to turn categories into numbers",
    why="models compute with numbers. The right translation depends on the category: unordered with few values (one-hot), ordered "
    "(ordinal), or with many values (target encoding).",
    good="one-hot for a handful of unordered values; ordinal when the order is real; target encoding computed out-of-fold.",
    bad="numbering unordered categories 1, 2, 3 (invents an order), one-hot on thousands of values (thousands of nearly empty "
    "columns), or target encoding that uses each customer's own outcome.",
    here=f"payment method becomes four 0/1 columns, plan becomes 0/1/2, and each of the 40 cities becomes its churn rate. The "
    f"table shows why the last one is dangerous: on an id with no meaning, naive target encoding scores {te.iloc[0, 0]:.2f} on "
    f"training customers and {te.iloc[0, 1]:.2f} on new ones. It memorised the answers. Computed out-of-fold (each customer encoded "
    f"with the rate of the other folds) it scores {te.iloc[1, 0]:.2f} and {te.iloc[1, 1]:.2f}: no invented signal. The pipeline uses the "
    "out-of-fold version.",
    plain="replacing 'City 7' by 'the share of City 7 customers who left' is useful, as long as a customer's own answer is not part "
    "of the share used for that customer.",
    topics=["one-hot encoding", "ordinal encoding", "target encoding"],
)

# %%
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

pre_unscaled = F.make_preprocessor(scale=False)
U_train, U_val = pre_unscaled.fit_transform(train[features_raw], y_train), pre_unscaled.transform(val[features_raw])
probe = {
    "k-nearest neighbours": KNeighborsClassifier(75),
    "logistic regression": LogisticRegression(max_iter=5000),
    "decision tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, random_state=0),
}
auc_of = lambda model, A, B: roc_auc_score(y_val, model.fit(A, y_train).predict_proba(B)[:, 1])  # noqa: E731
scaling = pd.DataFrame(
    {name: {"not scaled": auc_of(m, U_train, U_val), "scaled": auc_of(m, X_train, X_val)} for name, m in probe.items()}
).T
steps = {
    tag: int(LogisticRegression(max_iter=5000).fit(A, y_train).n_iter_[0])
    for tag, A in (("not scaled", U_train), ("scaled", X_train))
}
fig, ax = plt.subplots(figsize=(7.4, 2.9))
scaling.plot.barh(ax=ax, color=[GREY, BLUE], width=0.75)
ax.set_xlim(0.6, 0.86)
viz.label_bars(ax, "{:.3f}")
ax.set_title("Validation AUC with and without scaling")
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "Scaling",
    why="some models compare features directly. Unscaled, a column in dollars or hours counts for more than a 0/1 column simply "
    "because its numbers are bigger.",
    good="models based on distances improve once scaled, and models fitted by small steps reach the same answer in far fewer steps.",
    bad="scaling skipped for those models, or fitted on all the data (the test set's range leaks in).",
    here=f"k-nearest neighbours goes from {scaling.loc['k-nearest neighbours', 'not scaled']:.3f} to "
    f"{scaling.loc['k-nearest neighbours', 'scaled']:.3f}. Logistic regression ends at the same AUC "
    f"({scaling.loc['logistic regression', 'not scaled']:.3f} and {scaling.loc['logistic regression', 'scaled']:.3f}) but needs "
    f"{steps['not scaled']:,} optimiser steps unscaled against {steps['scaled']} scaled. The tree does not move "
    f"({scaling.loc['decision tree', 'not scaled']:.3f} and {scaling.loc['decision tree', 'scaled']:.3f}) because a tree only asks "
    "'above or below?'.",
    plain="before comparing customers, put hours, dollars and counts on the same ruler.",
    topics=["scaling"],
)

# %%
gap_cols = ["hours_change_pct", "satisfaction_score", "household_income_k"]
complete = train[gap_cols].notna().all(axis=1)
pre_noflag = F.make_preprocessor(indicator=False)
N_train, N_val = pre_noflag.fit_transform(train[features_raw], y_train), pre_noflag.transform(val[features_raw])
logit = lambda: LogisticRegression(max_iter=3000)  # noqa: E731
filled = roc_auc_score(y_val, logit().fit(N_train, y_train).predict_proba(N_val)[:, 1])
flagged = roc_auc_score(y_val, logit().fit(X_train, y_train).predict_proba(X_val)[:, 1])
flag_model = logit().fit(X_train, y_train)
flag_coef = pd.Series(flag_model.coef_[0], index=names)[[n for n in names if n.startswith("missing")]]
display(
    pd.DataFrame(
        {
            "customers that can be scored": [f"{complete.mean():.0%}", "100%", "100%"],
            "validation AUC": ["not comparable", f"{filled:.4f}", f"{flagged:.4f}"],
        },
        index=["drop customers with any gap", "fill with the training median", "fill and add a 'was missing' flag"],
    )
)
explain(
    "Imputation",
    why="most models cannot compute with an empty cell, and next quarter's customers will have empty cells too. The gap has to be "
    "filled the same way in training and in production.",
    good="every customer can be scored, and the score does not get worse than with complete data.",
    bad="dropping incomplete rows (the model then never sees, and cannot score, a large part of the base) or filling with a value "
    "computed on all the data.",
    here=f"only {complete.mean():.0%} of customers have all three columns, so dropping rows is not an option. Filling with the median "
    f"gives {filled:.4f}; adding 'was missing' flags gives {flagged:.4f}. The flags change nothing here (the largest flag coefficient is "
    f"{flag_coef.abs().max():.2f}): once tickets and tenure are in the model, the gaps carry no extra signal. An expectation that failed. "
    "The flags stay in the pipeline because they cost nothing and are the only way a model could react if a gap started to mean "
    "something, for example a survey sent only to unhappy customers.",
    plain="we write the typical value in the empty cell and tick a box saying 'this one was a guess'.",
    topics=["imputation"],
)

# %%
from lightgbm import LGBMClassifier

boost = lambda: LGBMClassifier(
    n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1, random_state=0, n_jobs=2
)  # noqa: E731
engineering = pd.DataFrame(
    {
        "raw columns only": {
            "logistic regression": auc_of(logit(), Xr_train, Xr_val),
            "gradient boosting (LightGBM)": auc_of(boost(), Xr_train, Xr_val),
        },
        "with hand-built features": {
            "logistic regression": auc_of(logit(), X_train, X_val),
            "gradient boosting (LightGBM)": auc_of(boost(), X_train, X_val),
        },
    }
)
fig, ax = plt.subplots(figsize=(7.4, 2.6))
engineering.plot.barh(ax=ax, color=[GREY, BLUE], width=0.75)
ax.set_xlim(0.78, 0.835)
viz.label_bars(ax, "{:.4f}")
ax.set_title("Validation AUC: what the hand-built features add")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
plt.show()
gain_lin = engineering.loc["logistic regression"].diff().iloc[-1]
gain_gbm = engineering.loc["gradient boosting (LightGBM)"].diff().iloc[-1]
explain(
    "Feature engineering",
    why="a straight-line model can only add up columns. If the business effect is a threshold ('barely watching') or a curve "
    "('the first months matter most'), someone has to build that column for it.",
    good="the simple model gains clearly: knowledge of the business has been written into the data.",
    bad="no gain (the feature repeats what is there), or a gain that comes from using the outcome to build the feature.",
    here=f"seven hand-built columns move logistic regression by {gain_lin:+.4f} and boosting by {gain_gbm:+.4f}. Boosting finds "
    "thresholds and curves on its own, so it needs them less. With the engineered columns the linear model catches up with boosting, "
    "which matters in chapter 8.",
    plain="telling the simple model 'under three hours a month is a warning sign' saves it from having to discover that.",
    topics=["feature engineering"],
)

# %%
from sklearn.feature_selection import RFE, mutual_info_classif

sub = np.random.default_rng(SEED).choice(len(X_train), 8000, replace=False)
filter_score = pd.Series(
    mutual_info_classif(X_train[sub], y_train[sub], random_state=0), index=names
)  # one column at a time, no model
wrapper = RFE(LogisticRegression(max_iter=2000), n_features_to_select=1, step=1).fit(
    X_train[sub], y_train[sub]
)  # drop the weakest, refit, repeat
wrapper_rank = pd.Series(wrapper.ranking_, index=names)
lasso = LogisticRegression(penalty="l1", C=0.01, solver="liblinear").fit(
    X_train, y_train
)  # the penalty zeroes useless coefficients
embedded = pd.Series(np.abs(lasso.coef_[0]), index=names)
ranks = pd.DataFrame(
    {
        "filter (mutual information)": filter_score.rank(ascending=False),
        "wrapper (recursive elimination)": wrapper_rank,
        "embedded (L1 penalty)": embedded.rank(ascending=False),
    }
).astype(int)
order = ranks.mean(axis=1).sort_values().index
noise_inputs = [n for n in names if n.startswith("app_version") or n.startswith("signup_weekday")]

curve_k = [2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 40, len(names)]
by_wrapper = wrapper_rank.sort_values().index
curve = [
    auc_of(
        logit(), X_train[:, [names.index(n) for n in by_wrapper[:k]]], X_val[:, [names.index(n) for n in by_wrapper[:k]]]
    )
    for k in curve_k
]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
top = ranks.loc[order[:18]]
im = a.imshow(top.to_numpy(), cmap="Blues_r", vmin=1, vmax=30, aspect="auto")
a.set_yticks(range(len(top)), top.index)
a.set_xticks(range(3), ["filter", "wrapper", "embedded"])
for i in range(top.shape[0]):
    for j in range(3):
        a.text(j, i, top.iloc[i, j], ha="center", va="center", fontsize=8, color="white" if top.iloc[i, j] < 12 else INK)
a.grid(False)
a.set_title("Rank of each input by three selection methods")
b.plot(curve_k, curve, marker="o", color=BLUE)
b.axhline(curve[-1], color=GREY, ls="--")
b.set_title("Validation AUC with the best k inputs")
b.set_xlabel("inputs kept (wrapper order)")
fig.tight_layout()
plt.show()
kept_l1 = int((embedded > 0).sum())
k90 = next(k for k, v in zip(curve_k, curve) if v >= curve[-1] - 0.002)
explain(
    "Feature selection: filter, wrapper, embedded",
    why="fewer inputs mean a model that is cheaper to feed, easier to explain and less likely to latch onto noise. The three "
    "families differ in how they decide: before any model (filter), by refitting a model many times (wrapper), or while fitting (embedded).",
    good="the three methods agree on the top inputs and all of them send the pure-noise inputs to the bottom.",
    bad="a noise input ranked high, or a method that drops an input the others consider essential (a sign it only sees one-at-a-time effects).",
    here=f"all three put usage, contract and tenure at the top. The L1 penalty keeps {kept_l1} of {len(names)} inputs and sets every "
    f"noise input to zero. The wrapper's best rank for a noise input is {int(ranks.loc[noise_inputs, 'wrapper (recursive elimination)'].min())}. "
    f"The filter is the least reliable: it ranks a noise input {int(ranks.loc[noise_inputs, 'filter (mutual information)'].min())}th, because "
    f"mutual information estimated one column at a time on 8,000 customers is itself noisy. The first {k90} inputs already reach the AUC "
    f"of all {len(names)} to within 0.002. The models below keep every input and rely on regularisation, because nothing here is "
    "expensive to collect.",
    plain="three ways of asking 'which columns do we really need?'. They agree, and about a dozen columns carry almost everything.",
    topics=["filter feature selection", "wrapper feature selection", "embedded feature selection"],
)
# %% [markdown]
# ## 7 · The models: from a rule of thumb to boosting
#
# This chapter builds every kind of classifier on the same training customers and scores each on the same
# validation customers. It starts with what the retention desk does today, because a model is only worth
# deploying if it beats that. Each family is introduced by the idea behind it, a picture, and its result.
#
# One yardstick is used throughout, chosen to match the decision: **of the 1,000 validation customers a model
# would send to the retention desk (the top 10% by score), how many were really going to leave?**

# %%
chapter("7 · The models: from a rule of thumb to boosting")
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

BUDGET = 0.10  # the desk can contact one customer in ten


def top_hit_rate(y: np.ndarray, score: np.ndarray, share: float = BUDGET) -> float:
    """Share of leavers among the top `share` of customers by score. Ties are shared out evenly, so a yes/no rule is scored fairly."""
    k, taken, hits = int(round(share * len(y))), 0, 0.0
    for level in np.unique(score)[::-1]:
        group = y[score == level]
        take = min(len(group), k - taken)
        hits += take * group.mean()
        taken += take
        if taken >= k:
            break
    return hits / k


def scorecard(y: np.ndarray, score: np.ndarray, proba: bool = True) -> dict[str, float]:
    """The four numbers every model is judged on in this chapter."""
    return {
        "leavers in top 10%": top_hit_rate(y, score),
        "ROC AUC": roc_auc_score(y, score),
        "PR AUC": average_precision_score(y, score),
        "log-loss": log_loss(y, np.clip(score, 1e-6, 1 - 1e-6)) if proba else np.nan,
    }


rule_val = (
    ((val["contract"] == "Monthly") & (val["tenure_months"] < 12)).to_numpy().astype(float)
)  # what the desk does today
baseline = LogisticRegression(max_iter=3000).fit(X_train, y_train)
p_base = baseline.predict_proba(X_val)[:, 1]
p_true_val = truth["p_true"].to_numpy()[i_val]  # the simulator's true probabilities: no model can do better than this
floor_ceiling = pd.DataFrame(
    {
        "contact at random": scorecard(y_val, np.full(len(y_val), y_val.mean())),
        "today's rule: monthly contract, under a year": scorecard(y_val, rule_val, proba=False),
        "logistic regression": scorecard(y_val, p_base),
        "the true probabilities (ceiling)": scorecard(y_val, p_true_val),
    }
).T
display(floor_ceiling.round(3))
fig, ax = plt.subplots(figsize=(7.6, 2.8))
ax.barh(floor_ceiling.index[::-1], floor_ceiling["leavers in top 10%"][::-1], color=[GREEN, BLUE, AMBER, GREY])
viz.label_bars(ax, "{:.0%}")
ax.set_xlim(0, 0.62)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Of 1,000 customers contacted, how many were really leaving?")
ax.grid(axis="y", visible=False)
plt.show()
rule_share = rule_val.mean()
explain(
    "Baseline, floor and ceiling",
    why="a score means nothing alone. The floor is what happens with no model (random) and with today's rule; the ceiling is what a "
    "perfect model would reach. Because cancelling is partly luck, even the true probabilities are not right about everyone.",
    good="a model clearly above today's rule and close to the ceiling.",
    bad="a complex model that does not beat the rule, or one that seems to beat the ceiling (a sign of a leak).",
    here=f"contacting at random finds {floor_ceiling.iloc[0, 0]:.0%} leavers. Today's rule flags {rule_share:.0%} of customers (more than the "
    f"desk can call) and {floor_ceiling.iloc[1, 0]:.0%} of them leave. A plain logistic regression reaches {floor_ceiling.iloc[2, 0]:.0%}, and "
    f"the ceiling is {floor_ceiling.iloc[3, 0]:.0%}. The room left for any other model is the gap between the last two: "
    f"{100 * (floor_ceiling.iloc[3, 0] - floor_ceiling.iloc[2, 0]):.1f} points.",
    plain="today the desk calls people of whom about one in four was leaving. A simple model finds nearly one in two, and nobody could "
    "do much better than that.",
    topics=["baseline", "benchmark"],
)

# %%
coef = pd.Series(baseline.coef_[0], index=names)
strongest = coef.reindex(coef.abs().sort_values().index[-12:])
fig, ax = plt.subplots(figsize=(7.6, 4.0))
ax.barh(strongest.index, np.exp(strongest.values) - 1, left=1, color=[ORANGE if v > 0 else BLUE for v in strongest.values])
ax.axvline(1, color=INK, lw=1)
ax.set_xscale("log")
ax.set_xticks([0.4, 0.5, 0.7, 1, 1.5, 2, 3], ["×0.4", "×0.5", "×0.7", "×1", "×1.5", "×2", "×3"])
ax.minorticks_off()
for label, v in strongest.items():
    ax.annotate(
        f"×{np.exp(v):.2f}",
        (np.exp(v), label),
        xytext=(4 if v > 0 else -4, 0),
        textcoords="offset points",
        ha="left" if v > 0 else "right",
        va="center",
        fontsize=8.5,
    )
ax.set_title("Logistic regression: what multiplies the odds of leaving")
ax.set_xlabel("multiplier of the odds: per standard deviation for numbers, 'yes' against 'no' for categories")
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "Logistic regression",
    why="it is the reference model: a weighted sum of the inputs, passed through an S-shaped curve to give a probability. Each "
    "weight can be read as 'this multiplies the odds of leaving by so much'.",
    good="weights whose signs agree with the business, and a score close to more complex models.",
    bad="weights with the wrong sign (often a symptom of correlated inputs or a leak), or a large gap to flexible models "
    "(the truth has shapes a weighted sum cannot follow).",
    here=f"a monthly contract multiplies the odds of leaving by {np.exp(coef['contract_Monthly']):.2f}; one standard deviation more of "
    f"log-hours multiplies them by {np.exp(coef['log_hours']):.2f}. The signs match what the simulator planted.",
    plain="a points system: add points for a monthly contract, subtract points for hours watched, and the total says how risky the customer is.",
    topics=["logistic regression"],
)

# %% [markdown]
# ### How different models draw the line
#
# To see what each family does, the next picture uses only two inputs (tenure and hours watched, both on a log
# scale) and equal numbers of leavers and stayers, so the boundary is visible. Orange is where the model says
# "leaves". Each panel also reports the share it gets right on the customers it was trained on and on new ones.

# %%
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import Perceptron
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

two = [names.index("log_tenure"), names.index("log_hours")]


def balanced(X: np.ndarray, y: np.ndarray, per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    pick = np.concatenate([r.choice(np.flatnonzero(y == c), per_class, replace=False) for c in (0, 1)])
    return X[pick][:, two], y[pick]


B_train, b_train = balanced(X_train, y_train, 600, SEED)
B_new, b_new = balanced(X_val, y_val, 1500, SEED)
gallery = {
    "Logistic regression": LogisticRegression(),
    "Perceptron": Perceptron(random_state=0),
    "Linear discriminant (LDA)": LinearDiscriminantAnalysis(),
    "Quadratic discriminant (QDA)": QuadraticDiscriminantAnalysis(),
    "Gaussian Naive Bayes": GaussianNB(),
    "SVM, linear kernel": SVC(kernel="linear"),
    "SVM, RBF kernel": SVC(kernel="rbf", gamma=2.0),
    "Neural network (MLP)": MLPClassifier((16, 16), max_iter=1500, random_state=0),
    "k-NN with k = 1": KNeighborsClassifier(1),
    "k-NN with k = 75": KNeighborsClassifier(75),
    "Tree, 2 questions deep": DecisionTreeClassifier(max_depth=2, random_state=0),
    "Tree, unlimited depth": DecisionTreeClassifier(random_state=0),
}
fig, axes = plt.subplots(3, 4, figsize=(10.8, 8.0))
fit_new = {}
for ax, (name, model) in zip(axes.ravel(), gallery.items()):
    model.fit(B_train, b_train)
    fit_new[name] = (model.score(B_train, b_train), model.score(B_new, b_new))
    viz.boundary(ax, model, B_train, b_train, f"{name}\ntrained {fit_new[name][0]:.0%} · new {fit_new[name][1]:.0%}")
fig.supxlabel("tenure (log) →", fontsize=9)
fig.supylabel("hours watched (log) →", fontsize=9)
fig.tight_layout()
plt.show()
fit_new = pd.DataFrame(fit_new, index=["trained", "new"]).T
explain(
    "Decision boundary: linear and non-linear models",
    why="a classifier is, in the end, a line drawn through the customers: one side 'stays', the other 'leaves'. The shape of the "
    "line a model is able to draw is its main property.",
    good="a boundary that follows the general shape of the data, with similar accuracy on trained and new customers.",
    bad="a boundary with islands around single customers (it memorised them), or one too rigid to follow an obvious bend.",
    here=f"logistic regression, the two discriminants, Naive Bayes and the linear SVM draw a straight or gently curved line and score about "
    f"{fit_new.loc[['Logistic regression', 'Linear discriminant (LDA)', 'Quadratic discriminant (QDA)', 'Gaussian Naive Bayes', 'SVM, linear kernel'], 'new'].mean():.0%} "
    f"on new customers. The perceptron scores {fit_new.loc['Perceptron', 'new']:.0%}: it corrects one mistake at a time and only settles "
    "when a straight line separates the groups perfectly, which is impossible here, so it stops wherever its last correction left it. "
    f"k-NN with k = 1 and the unlimited tree score {fit_new.loc['k-NN with k = 1', 'trained']:.0%} and "
    f"{fit_new.loc['Tree, unlimited depth', 'trained']:.0%} on the customers they were trained on and only "
    f"{fit_new.loc['k-NN with k = 1', 'new']:.0%} and {fit_new.loc['Tree, unlimited depth', 'new']:.0%} on new ones: that gap is overfitting.",
    plain="some models can only draw a ruler-straight line, others can draw any squiggle. A squiggle that circles every dot looks "
    "perfect on the dots it has seen and fails on the next ones.",
    topics=[
        "decision boundary",
        "linear vs. non-linear",
        "perceptron",
        "linear discriminant analysis",
        "quadratic discriminant analysis",
    ],
)
explain(
    "Parametric and non-parametric models",
    why="it says what the model has to store and how it grows. A parametric model is a fixed formula with a few numbers; a "
    "non-parametric one keeps growing with the data.",
    good="parametric when data is scarce or the shape is simple; non-parametric when there is plenty of data and the shape is unknown.",
    bad="a non-parametric model on little data (it memorises), or a parametric one whose formula cannot bend where the truth bends.",
    here=f"the logistic regression in the picture is 3 numbers. k-NN keeps all {len(B_train):,} training customers and compares each new one "
    f"with them. The unlimited tree grew {gallery['Tree, unlimited depth'].get_n_leaves()} leaves to fit {len(B_train):,} customers.",
    plain="a recipe against a filing cabinet: one summarises what it learned in a formula, the other keeps every past case and looks them up.",
    topics=["parametric vs. non-parametric"],
)

# %%
svm = gallery["SVM, linear kernel"]
fig, ax = plt.subplots(figsize=(5.6, 4.2))
viz.boundary(ax, svm, B_train, b_train, "A support vector machine: the boundary with the widest margin")
gx, gy = np.meshgrid(
    np.linspace(*np.percentile(B_train[:, 0], [0.5, 99.5]), 60), np.linspace(*np.percentile(B_train[:, 1], [0.5, 99.5]), 60)
)
ax.contour(
    gx,
    gy,
    svm.decision_function(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape),
    levels=[-1, 0, 1],
    colors=INK,
    linestyles=["--", "-", "--"],
    linewidths=[1, 1.8, 1],
)
plt.show()
margin_width = 2 / np.linalg.norm(svm.coef_)
explain(
    "Support vector machine and its margin",
    why="among all the lines that separate the two groups, an SVM picks the one that stays as far as possible from both: the solid "
    "line with the widest corridor (dashed) around it. Only the customers on or inside the corridor, the support vectors, decide where it goes.",
    good="a wide margin with few customers inside it: the groups are well separated and the boundary is stable.",
    bad="most customers inside the margin: the groups overlap, and the SVM has little to hold on to.",
    here=f"the corridor is {margin_width:.2f} standard deviations wide and {len(svm.support_):,} of the {len(B_train):,} customers are support "
    "vectors. Leavers and stayers overlap heavily in this data, which is why SVMs do not shine in the results below.",
    plain="it draws the road between two villages so that it runs as far as possible from the houses on both sides.",
    topics=["support vector machine", "margin"],
)

# %%
sizes = [60, 120, 250, 500, 1000, 3000, 10000, 30000]
curves = {"Gaussian Naive Bayes (generative)": [], "Logistic regression (discriminative)": []}
r = np.random.default_rng(SEED)
for n in sizes:
    reps = 30 if n <= 1000 else 5 if n < 30000 else 1
    got = {k: [] for k in curves}
    for _ in range(reps):
        pick = r.choice(len(X_train), n, replace=False)
        if y_train[pick].sum() < 3:
            continue
        got["Gaussian Naive Bayes (generative)"].append(
            roc_auc_score(y_val, GaussianNB().fit(X_train[pick], y_train[pick]).predict_proba(X_val)[:, 1])
        )
        got["Logistic regression (discriminative)"].append(
            roc_auc_score(
                y_val, LogisticRegression(max_iter=2000).fit(X_train[pick], y_train[pick]).predict_proba(X_val)[:, 1]
            )
        )
    for k in curves:
        curves[k].append(np.mean(got[k]))
fig, ax = plt.subplots(figsize=(7.6, 3.2))
for (name, values), colour in zip(curves.items(), (AMBER, BLUE)):
    ax.plot(sizes, values, marker="o", color=colour, label=name)
ax.set_xscale("log")
ax.set_xticks(sizes, [f"{n:,}" for n in sizes], fontsize=8)
ax.set_title("Two ways of learning, as the number of training customers grows")
ax.set_xlabel("training customers")
ax.set_ylabel("validation AUC")
ax.legend()
plt.show()
nb_curve, lr_curve = curves["Gaussian Naive Bayes (generative)"], curves["Logistic regression (discriminative)"]
cross = next((n for n, a, b in zip(sizes, nb_curve, lr_curve) if b > a), None)
explain(
    "Generative and discriminative models; Gaussian Naive Bayes",
    why="there are two ways to learn to tell leavers from stayers. A generative model (Naive Bayes, LDA, QDA) learns what each group "
    "looks like and then asks which group a new customer resembles. A discriminative model (logistic regression) learns only the line between them.",
    good="generative when data is scarce (strong assumptions substitute for data); discriminative once there is enough data to learn "
    "the line directly.",
    bad="a generative model kept at scale when its assumptions are wrong: more data does not fix a wrong assumption.",
    here=f"with {sizes[0]} customers Naive Bayes scores {nb_curve[0]:.3f} and logistic regression {lr_curve[0]:.3f}. "
    + (
        "The textbook advantage of the generative model on little data does not appear: logistic regression is ahead at every size. "
        "An expectation that failed. "
        if cross == sizes[0]
        else (
            f"From {cross:,} customers on, logistic regression is ahead. "
            if cross
            else "Logistic regression never overtakes it here. "
        )
    )
    + f"With all {sizes[-1]:,} customers logistic regression reaches {lr_curve[-1]:.3f} against {nb_curve[-1]:.3f}. Naive Bayes assumes "
    "the inputs are bell-shaped and independent within each group; here many inputs are 0/1 flags and the usage inputs move together "
    "(chapter 4), so its assumptions are wrong from the first customer.",
    plain="one student learns what cats and dogs each look like; the other only learns to tell them apart. The first needs fewer "
    "examples to start, the second ends up better.",
    topics=["discriminative vs. generative", "Gaussian Naive Bayes"],
)

# %%
r = np.random.default_rng(SEED)
tr_sub, va_sub = r.choice(len(X_train), 10000, replace=False), r.choice(len(X_val), 4000, replace=False)
ks = [1, 5, 15, 35, 75, 150, 300, 600]
knn = pd.DataFrame(
    {
        metric: [
            roc_auc_score(
                y_val[va_sub],
                KNeighborsClassifier(k, metric=metric)
                .fit(X_train[tr_sub], y_train[tr_sub])
                .predict_proba(X_val[va_sub])[:, 1],
            )
            for k in ks
        ]
        for metric in ("euclidean", "manhattan", "cosine")
    },
    index=ks,
)
fig, ax = plt.subplots(figsize=(7.6, 3.1))
knn.plot(ax=ax, marker="o", color=[BLUE, GREEN, AMBER])
ax.set_xscale("log")
ax.set_xticks(ks, ks)
ax.set_title("k-nearest neighbours: number of neighbours and definition of distance")
ax.set_xlabel("k, the number of neighbours consulted")
ax.set_ylabel("validation AUC")
plt.show()
best_k = knn.max(axis=1).idxmax()
explain(
    "k-nearest neighbours and three distances",
    why="k-NN predicts from the most similar past customers. Two choices define it: how many neighbours vote (k) and what 'similar' "
    "means. Euclidean distance is the straight line, Manhattan adds up the differences input by input, cosine compares the direction "
    "of the two customers' profiles and ignores their size.",
    good="an AUC that rises with k and then flattens: enough neighbours to average out luck, not so many that everyone looks the same.",
    bad="k = 1 (the prediction is one neighbour's outcome: pure memorising) or k so large the prediction is the overall churn rate.",
    here=f"with k = 1 the AUC is {knn.loc[1].mean():.3f}; it peaks at k = {best_k} with {knn.loc[best_k].max():.3f} "
    f"({knn.loc[best_k].idxmax()} distance). The three distances differ by at most {(knn.max(axis=1) - knn.min(axis=1)).loc[best_k]:.3f} at "
    f"that k: here the number of neighbours matters far more than the definition of distance. On 50 inputs every customer is far from every "
    "other, which caps what k-NN can do. (Fitted on 10,000 training and 4,000 validation customers to keep the search quick.)",
    plain=f"to guess whether you will leave, look at the {best_k} customers most like you and count how many left.",
    topics=["k-nearest neighbours", "Euclidean, Manhattan and cosine distance"],
)
# %% [markdown]
# ### Trees: a sequence of questions
#
# A decision tree asks yes/no questions about one input at a time. The picture shows a tree limited to two
# levels, on three inputs left in their natural units so that it can be read.

# %%
from sklearn.tree import export_text, plot_tree

readable = ["tenure_months", "hours_watched_30d", "monthly_contract"]
T_train = train[["tenure_months", "hours_watched_30d"]].assign(
    monthly_contract=(train["contract"] == "Monthly").astype(int)
)
# plot_tree paints class 0 orange and class 1 blue; fitting on "stays = 1" keeps orange for leavers, as in every other chart
small = DecisionTreeClassifier(max_depth=2, min_samples_leaf=500, random_state=0).fit(T_train, 1 - y_train)
fig, ax = plt.subplots(figsize=(10.6, 4.0))
plot_tree(small, feature_names=readable, class_names=["leaves", "stays"], filled=True, rounded=True, fontsize=8, ax=ax)
ax.set_title("A tree two questions deep: one root, two internal nodes, four leaves")
plt.show()

gini = lambda p: 2 * p * (1 - p)  # noqa: E731  chance that two customers drawn from the node differ
entropy = lambda p: -(p * np.log2(p) + (1 - p) * np.log2(1 - p))  # noqa: E731  bits needed to say who leaves
node = small.tree_
root_feature, root_cut = readable[node.feature[0]], node.threshold[0]
goes_left = (T_train[root_feature] <= root_cut).to_numpy()
p_root, p_left, p_right, w_left = y_train.mean(), y_train[goes_left].mean(), y_train[~goes_left].mean(), goes_left.mean()
gain = {
    name: f(p_root) - (w_left * f(p_left) + (1 - w_left) * f(p_right)) for name, f in (("Gini", gini), ("entropy", entropy))
}
grid_p = np.linspace(0.001, 0.999, 200)
fig, ax = plt.subplots(figsize=(7.6, 3.2))
ax.plot(grid_p, gini(grid_p), color=BLUE, label="Gini impurity")
ax.plot(grid_p, entropy(grid_p), color=AMBER, label="entropy (bits)")
for p, name, colour, shift in (
    (p_root, "root", INK, (6, -12)),
    (p_left, "left child", ORANGE, (4, 6)),
    (p_right, "right child", GREEN, (-58, 6)),
):
    ax.scatter([p, p], [gini(p), entropy(p)], color=colour, zorder=3, s=30)
    ax.annotate(name, (p, entropy(p)), xytext=shift, textcoords="offset points", fontsize=8.5, color=colour)
ax.set_title("How mixed a node is, as a function of its share of leavers")
ax.set_xlabel("share of leavers in the node")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend()
plt.show()
explain(
    "Anatomy of a tree: root, internal nodes, leaves; Gini, entropy and information gain",
    why="a tree is grown by asking, at each step, the question that best separates leavers from stayers. 'Best' needs a measure of "
    "how mixed a group is: Gini impurity or entropy. Both are 0 when a group is pure and highest at 50/50. The information gain of "
    "a question is the impurity before it minus the average impurity after it.",
    good="a question whose children are much purer than the parent: a large gain.",
    bad="a question whose children look like the parent: a gain near zero, the question adds nothing.",
    here=f"the root (the first box) holds all {len(y_train):,} training customers, {p_root:.1%} of them leavers. Its question is "
    f"'{root_feature} ≤ {root_cut:.1f}?'. The {w_left:.0%} who answer yes are {p_left:.1%} leavers and the rest {p_right:.1%}. That lowers Gini "
    f"impurity by {gain['Gini']:.4f} and entropy by {gain['entropy']:.4f} bits: the largest gain available among all inputs and cut points. "
    "The boxes in the middle are internal nodes (they ask a further question); the four at the bottom are leaves, and a leaf's share of "
    "leavers is the probability the tree predicts.",
    plain="it is the game of twenty questions: always ask the question that splits the remaining candidates most cleanly.",
    topics=["CART decision tree", "root node", "internal node", "leaf", "Gini impurity", "entropy", "information gain"],
)

# %%
depths, leaf_sizes = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 30], [1, 5, 20, 50, 100, 200, 500, 1000, 2500]
train_val = lambda m: (
    roc_auc_score(y_train, m.fit(X_train, y_train).predict_proba(X_train)[:, 1]),
    roc_auc_score(y_val, m.predict_proba(X_val)[:, 1]),
)  # noqa: E731
by_depth = pd.DataFrame(
    [train_val(DecisionTreeClassifier(max_depth=d, random_state=0)) for d in depths],
    index=depths,
    columns=["training", "validation"],
)
by_leaf = pd.DataFrame(
    [train_val(DecisionTreeClassifier(min_samples_leaf=m, random_state=0)) for m in leaf_sizes],
    index=leaf_sizes,
    columns=["training", "validation"],
)
full = DecisionTreeClassifier(min_samples_leaf=5, random_state=0)
alphas = full.cost_complexity_pruning_path(X_train, y_train).ccp_alphas
pruned = []
for alpha in np.unique(np.quantile(alphas, [0, 0.5, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.998, 0.999, 0.9995, 1.0])):
    t = DecisionTreeClassifier(min_samples_leaf=5, ccp_alpha=alpha, random_state=0).fit(X_train, y_train)
    pruned.append(
        {
            "leaves": t.get_n_leaves(),
            "validation": roc_auc_score(y_val, t.predict_proba(X_val)[:, 1]) if t.get_n_leaves() > 1 else 0.5,
        }
    )
pruned = pd.DataFrame(pruned).drop_duplicates("leaves").sort_values("leaves")
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3), sharey=True)
by_depth.plot(ax=axes[0], marker="o", color=[GREY, BLUE])
axes[0].set_title("max_depth", fontsize=10)
axes[0].set_xlabel("questions in a row allowed")
by_leaf.plot(ax=axes[1], marker="o", color=[GREY, BLUE], legend=False)
axes[1].set_xscale("log")
axes[1].set_title("min_samples_leaf", fontsize=10)
axes[1].set_xlabel("fewest customers in a leaf")
axes[2].plot(pruned["leaves"], pruned["validation"], marker="o", color=BLUE)
axes[2].set_xscale("log")
axes[2].set_title("pruning", fontsize=10)
axes[2].set_xlabel("leaves left after cutting back")
axes[0].set_ylabel("AUC")
fig.tight_layout()
plt.show()
best_depth, best_leaf, best_pruned = (
    by_depth["validation"].idxmax(),
    by_leaf["validation"].idxmax(),
    pruned.loc[pruned["validation"].idxmax()],
)
unpruned = pruned.iloc[-1]
explain(
    "Controlling a tree: max_depth, min_samples_leaf and pruning",
    why="left alone, a tree keeps asking questions until every leaf is pure, which means it has memorised the training customers. "
    "Three controls stop it: a limit on depth, a minimum leaf size, or growing the full tree and cutting back the branches that do "
    "not pay for themselves (pruning).",
    good="the validation line at its peak: enough questions to capture the pattern, not so many that it captures the noise.",
    bad="left of the peak both lines are low (underfitting). Right of it the training line keeps rising while the validation line "
    "falls: the tree is learning the training customers by heart (overfitting).",
    here=f"validation AUC peaks at depth {best_depth} ({by_depth.loc[best_depth, 'validation']:.3f}); at depth 30 the tree scores "
    f"{by_depth.loc[30, 'training']:.3f} on training customers and {by_depth.loc[30, 'validation']:.3f} on new ones. With leaf size the best "
    f"is {best_leaf:,} customers per leaf ({by_leaf.loc[best_leaf, 'validation']:.3f}). Pruning the full tree of {int(unpruned['leaves']):,} leaves "
    f"down to {int(best_pruned['leaves'])} raises validation AUC from {unpruned['validation']:.3f} to {best_pruned['validation']:.3f}. "
    f"The three controls reach about the same place, and it is still below logistic regression ({floor_ceiling.loc['logistic regression', 'ROC AUC']:.3f}): "
    "one tree is a coarse instrument.",
    plain="a tree that is allowed to keep asking ends up with a rule for each customer. Stopping it early, or trimming it afterwards, "
    "keeps only the rules that hold for the next customers too.",
    topics=["max_depth", "min_samples_leaf", "pruning"],
)

# %% [markdown]
# ### Every model, fitted once
#
# The next cell fits all 21 models of `src/models.py` on the training customers and scores them on the validation
# customers. The sections after it look at the families one by one; the full table comes at the end of the chapter.

# %%
show_source(M.zoo, "The models and their settings (src/models.py)")

# %%
zoo = M.zoo(SEED)
fitted, preds, board = {}, {}, []
for name, (model, family) in zoo.items():
    n_rows = M.SVM_ROWS if family == "kernel" else len(X_train)
    t_fit = time.time()
    model.fit(X_train[:n_rows], y_train[:n_rows])
    seconds = time.time() - t_fit
    gives_proba = hasattr(model, "predict_proba")
    preds[name] = model.predict_proba(X_val)[:, 1] if gives_proba else model.decision_function(X_val)
    fitted[name] = model
    board.append(
        {
            "model": name,
            "family": family,
            **scorecard(y_val, preds[name], proba=gives_proba),
            "seconds to fit": seconds,
            "trained on": n_rows,
        }
    )
board = pd.DataFrame(board).set_index("model")
print(f"{len(board)} models fitted in {board['seconds to fit'].sum():.0f} seconds")

# %%
mlp = fitted["Neural network (MLP)"]
fig, ax = plt.subplots(figsize=(7.6, 3.0))
ax.plot(range(1, len(mlp.loss_curve_) + 1), mlp.loss_curve_, color=BLUE, label="training loss")
ax.set_xlabel("passes over the training customers (epochs)")
ax.set_ylabel("training loss", color=BLUE)
twin = ax.twinx()
twin.plot(
    range(1, len(mlp.validation_scores_) + 1), mlp.validation_scores_, color=ORANGE, label="accuracy on customers held back"
)
twin.set_ylabel("held-back accuracy", color=ORANGE)
twin.grid(False)
twin.spines["right"].set_visible(True)
best_epoch = int(np.argmax(mlp.validation_scores_)) + 1
ax.axvline(best_epoch, color=INK, lw=1, ls="--")
ax.set_title("A small neural network learning, pass by pass")
plt.show()
explain(
    "Perceptron and multilayer perceptron (neural network)",
    why="a perceptron is one artificial neuron: a weighted sum and a yes/no. Stack neurons in layers, with a bend between layers, and "
    "the network (a multilayer perceptron) can draw curved boundaries. It learns by small corrections, pass after pass over the data.",
    good="training loss falling steadily and the score on held-back customers rising, then flattening: stop there.",
    bad="training loss still falling while the held-back score drops: the network has started to memorise.",
    here=f"this network has two hidden layers of 32 and 16 neurons. Its held-back accuracy peaks at pass {best_epoch} and training stops "
    f"after {mlp.n_iter_} passes because nothing improved for ten. On the validation customers it finds "
    f"{board.loc['Neural network (MLP)', 'leavers in top 10%']:.1%} leavers in the top 10%, against {board.loc['Perceptron', 'leavers in top 10%']:.1%} "
    f"for the single perceptron and {board.loc['Logistic regression', 'leavers in top 10%']:.1%} for logistic regression. On tabular data of "
    "this size the extra flexibility buys nothing.",
    plain="one neuron can only say 'above or below the line'. Many neurons in layers can describe curves, but here the pattern is "
    "simple enough that the curves are not needed.",
    topics=["multilayer perceptron"],
)

# %%
marks = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300]


def averaged(forest) -> list[float]:
    """Validation AUC of a bagged ensemble as trees are added: the average of the first k trees."""
    total, out = np.zeros(len(X_val)), []
    for k, tree in enumerate(forest.estimators_, 1):
        total += tree.predict_proba(X_val)[:, 1]
        if k in marks:
            out.append(roc_auc_score(y_val, total / k))
    return out


staged = lambda model: [
    roc_auc_score(y_val, p[:, 1]) for k, p in enumerate(model.staged_predict_proba(X_val), 1) if k in marks
]  # noqa: E731
growth = {
    "Random forest (bagging)": averaged(fitted["Random forest"]),
    "Extra trees (bagging)": averaged(fitted["Extra trees"]),
    "AdaBoost on stumps (boosting)": staged(fitted["AdaBoost (stumps)"]),
    "Gradient boosting": staged(fitted["Gradient boosting"]),
}
stump_auc = roc_auc_score(y_val, DecisionTreeClassifier(max_depth=1).fit(X_train, y_train).predict_proba(X_val)[:, 1])
deep_auc = roc_auc_score(
    y_val, DecisionTreeClassifier(min_samples_leaf=20, random_state=0).fit(X_train, y_train).predict_proba(X_val)[:, 1]
)
fig, ax = plt.subplots(figsize=(7.6, 3.6))
for (name, values), colour in zip(growth.items(), (BLUE, GREEN, ORANGE, AMBER)):
    ax.plot(marks[: len(values)], values, marker="o", ms=3.5, color=colour, label=name)
ax.axhline(stump_auc, color=GREY, ls=":")
ax.text(4.5, stump_auc + 0.004, "one stump (a weak learner)", ha="left", fontsize=8.5, color=GREY)
ax.axhline(deep_auc, color=GREY, ls="--")
ax.text(300, deep_auc + 0.004, "one deep tree", ha="right", fontsize=8.5, color=GREY)
ax.set_xscale("log")
ax.set_xticks([1, 3, 10, 30, 100, 300], [1, 3, 10, 30, 100, 300])
ax.set_title("Many trees: validation AUC as trees are added (n_estimators)")
ax.set_xlabel("number of trees")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.33))
plt.show()
rf_curve, ada_curve = growth["Random forest (bagging)"], growth["AdaBoost on stumps (boosting)"]
explain(
    "Bagging and boosting: two ways to combine weak trees",
    why="one tree is either too simple or too unstable. Bagging grows many deep, unstable trees on random resamples and averages them: "
    "the errors of individual trees cancel (less variance). Boosting grows many small trees in sequence, each fixing what the previous "
    "ones got wrong (less bias). A random forest is bagging with a random subset of inputs at each question; extra trees also draws the "
    "cut points at random; AdaBoost re-weights the customers that were misclassified; gradient boosting fits each tree to the remaining error.",
    good="a curve that rises quickly and flattens: beyond that number of trees you are paying computing time for nothing.",
    bad="for boosting, a curve that turns down: too many trees start fitting noise. For bagging the curve never turns down, it only stops improving.",
    here=f"a single stump scores {stump_auc:.3f} and a single deep tree {deep_auc:.3f}. Averaging deep trees, the forest goes from "
    f"{rf_curve[0]:.3f} with one tree to {rf_curve[-1]:.3f} with 300, and is within 0.002 of that by "
    f"{next(m for m, v in zip(marks, rf_curve) if v >= rf_curve[-1] - 0.002)} trees. Adding stumps one after another, AdaBoost goes from "
    f"{ada_curve[0]:.3f} to {ada_curve[-1]:.3f}: 300 questions that are each nearly useless add up to a model as good as the forest.",
    plain="bagging is asking three hundred opinionated experts and averaging. Boosting is one team where each new member only works on "
    "the cases the team still gets wrong.",
    topics=[
        "bagging",
        "boosting",
        "weak learner",
        "n_estimators",
        "random forest",
        "extra trees",
        "AdaBoost",
        "gradient boosting",
    ],
)

# %%
import lightgbm as lgb
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

history: dict = {}
lgbm_long = LGBMClassifier(
    n_estimators=4000,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=SEED,
    n_jobs=2,
    verbose=-1,
)
t_fit = time.time()
lgbm_long.fit(
    X_train,
    y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    eval_names=["training", "validation"],
    eval_metric="binary_logloss",
    callbacks=[lgb.early_stopping(150, verbose=False), lgb.record_evaluation(history)],
)
libs = {
    "LightGBM": (lgbm_long.best_iteration_, roc_auc_score(y_val, lgbm_long.predict_proba(X_val)[:, 1]), time.time() - t_fit)
}
t_fit = time.time()
xgb_long = XGBClassifier(
    n_estimators=4000,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=2,
    random_state=SEED,
    eval_metric="logloss",
    early_stopping_rounds=150,
).fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
libs["XGBoost"] = (
    xgb_long.best_iteration + 1,
    roc_auc_score(y_val, xgb_long.predict_proba(X_val)[:, 1]),
    time.time() - t_fit,
)
t_fit = time.time()
cat_long = CatBoostClassifier(
    iterations=4000,
    learning_rate=0.06,
    depth=5,
    random_seed=SEED,
    verbose=0,
    thread_count=2,
    early_stopping_rounds=150,
    allow_writing_files=False,
).fit(X_train, y_train, eval_set=(X_val, y_val))
libs["CatBoost"] = (
    cat_long.get_best_iteration() + 1,
    roc_auc_score(y_val, cat_long.predict_proba(X_val)[:, 1]),
    time.time() - t_fit,
)
libs = pd.DataFrame(libs, index=["trees kept", "validation AUC", "seconds"]).T
fig, ax = plt.subplots(figsize=(7.6, 3.1))
rounds = np.arange(1, len(history["training"]["binary_logloss"]) + 1)
ax.plot(rounds, history["training"]["binary_logloss"], color=GREY, label="training customers")
ax.plot(rounds, history["validation"]["binary_logloss"], color=BLUE, label="validation customers")
ax.axvline(lgbm_long.best_iteration_, color=ORANGE, ls="--")
ax.text(
    lgbm_long.best_iteration_ + 5,
    max(history["validation"]["binary_logloss"]) * 0.97,
    f"stop here: {lgbm_long.best_iteration_} trees",
    color=ORANGE,
)
ax.set_title("LightGBM: error as trees are added (lower is better)")
ax.set_xlabel("number of trees")
ax.set_ylabel("log-loss")
ax.legend()
plt.show()
display(libs.assign(**{"trees kept": libs["trees kept"].astype(int)}).round({"validation AUC": 4, "seconds": 1}))
explain(
    "XGBoost, LightGBM, CatBoost and early stopping",
    why="these three libraries are fast, regularised versions of gradient boosting and the usual winners on tabular data. They need one "
    "decision above all: how many trees. Early stopping makes it automatically: keep adding trees while the error on customers held "
    "back keeps falling, and stop when it has not improved for a while.",
    good="the validation line falls, flattens, and training stops near its lowest point.",
    bad="no early stopping and a fixed, large number of trees: the grey line keeps falling (the model keeps memorising) while the blue "
    "line has turned upwards.",
    here=f"LightGBM's validation error is lowest at {lgbm_long.best_iteration_} trees; 150 trees later training error is still falling and "
    f"validation error is higher. XGBoost keeps {int(libs.loc['XGBoost', 'trees kept'])} trees and CatBoost {int(libs.loc['CatBoost', 'trees kept'])}. "
    f"The three reach {libs['validation AUC'].min():.4f} to {libs['validation AUC'].max():.4f}: the choice between them is a matter of speed and "
    "convenience, not accuracy. Because the validation customers were used to choose the stopping point, the honest score is the one on the "
    "test customers in chapter 8.",
    plain="keep studying while your mock-exam marks improve; stop when extra hours only help you recite the textbook.",
    topics=["XGBoost", "LightGBM", "CatBoost", "early stopping"],
)
# %% [markdown]
# ### Models a person can read
#
# The retention desk may prefer a model it can check by eye. Three levels of readability: a handful of rules, a
# short tree, and an explainable boosting machine, which is as accurate as boosting but built from one curve
# per input.

# %%
from interpret.glassbox import ExplainableBoostingClassifier

plain_cols = [
    "tenure_months",
    "hours_watched_30d",
    "hours_change_pct",
    "days_since_last_login",
    "price_increase_pct",
    "support_tickets_90d",
    "payment_failures_6m",
]
plain_frame = (
    lambda df: df[plain_cols]
    .fillna(train[plain_cols].median())
    .assign(monthly_contract=(df["contract"] == "Monthly").astype(int))
)  # noqa: E731
P_train, P_val = plain_frame(train), plain_frame(val)
short_tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=300, random_state=0).fit(P_train, y_train)
leaf_of = short_tree.apply(P_train)
leaf_table = (
    pd.DataFrame({"leaf": leaf_of, "left": y_train})
    .groupby("leaf")["left"]
    .agg(["size", "mean"])
    .sort_values("mean", ascending=False)
)


def rule_for(leaf: int) -> str:
    """Write the path from the root to a leaf as an if-statement."""
    t, path, node_id = short_tree.tree_, [], leaf
    parents = {c: (p, "≤") for p, c in enumerate(t.children_left) if c != -1} | {
        c: (p, ">") for p, c in enumerate(t.children_right) if c != -1
    }
    while node_id in parents:
        parent, sign = parents[node_id]
        path.append(f"{P_train.columns[t.feature[parent]]} {sign} {t.threshold[parent]:.1f}")
        node_id = parent
    return " and ".join(reversed(path))


rules = pd.DataFrame(
    [
        {"if": rule_for(leaf), "customers": int(row["size"]), "who leave": f"{row['mean']:.0%}"}
        for leaf, row in leaf_table.head(3).iterrows()
    ]
)
display(rules)
p_short = short_tree.predict_proba(P_val)[:, 1]
flagged = np.isin(short_tree.apply(P_val), leaf_table.head(3).index)

ebm = ExplainableBoostingClassifier(interactions=0, outer_bags=4, max_rounds=1500, n_jobs=2, random_state=SEED).fit(
    train[features_raw], y_train
)
p_ebm = ebm.predict_proba(val[features_raw])[:, 1]
shapes = ebm.explain_global()
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5))
for ax, col, hi in ((axes[0], "tenure_months", 72), (axes[1], "hours_watched_30d", 80)):
    data = shapes.data(ebm.term_names_.index(col))
    edges, learned = np.asarray(data["names"], dtype=float), np.asarray(data["scores"])
    ax.step(edges[:-1], learned, where="post", color=BLUE, label="curve the model learned")
    grouped = planted[col].iloc[i_train].groupby(pd.cut(raw[col].iloc[i_train].clip(upper=hi), 40), observed=True).mean()
    centre = [iv.mid for iv in grouped.index]
    ax.plot(
        centre,
        grouped.values - planted[col].iloc[i_train].mean(),
        color=ORANGE,
        ls="--",
        label="curve the simulator planted",
    )
    ax.set_xlim(0, hi)
    ax.set_ylim(-1.6, 2.2)
    ax.set_title(col, fontsize=10)
    ax.set_ylabel("push on the log-odds of leaving")
axes[0].legend()
fig.suptitle(
    "Explainable boosting machine: the learned shape of two inputs against the truth", x=0.01, ha="left", fontweight="bold"
)
fig.tight_layout()
plt.show()
readable_board = pd.DataFrame(
    {
        "three rules (flag yes/no)": scorecard(y_val, flagged.astype(float), proba=False),
        "tree of depth 3": scorecard(y_val, p_short),
        "explainable boosting machine": scorecard(y_val, p_ebm),
    }
).T
display(readable_board.round(3))
explain(
    "Interpretable models: decision rules, a short tree, an explainable boosting machine",
    why="a model that people must trust and apply is easier to adopt if it can be read. Rules can be applied by hand; a short tree "
    "fits on a slide; an explainable boosting machine (EBM) learns one curve per input and adds them up, so every curve can be inspected.",
    good="a readable model within a point or two of the best black box: take the readable one.",
    bad="a readable model far behind (the simplicity costs customers), or a 'readable' model with so many rules nobody reads them.",
    here=f"the three rules above flag {flagged.mean():.0%} of customers; calling those first and filling the rest of the budget at random "
    f"finds {readable_board.iloc[0, 0]:.0%} leavers in the 10% contacted; the "
    f"depth-3 tree finds {readable_board.iloc[1, 0]:.0%}; the EBM finds {readable_board.iloc[2, 0]:.0%}, level with logistic regression "
    f"({floor_ceiling.loc['logistic regression', 'leavers in top 10%']:.0%}). The chart is the check that matters: the blue curves the EBM learned "
    "follow the orange curves the simulator planted, including the jump for customers who watch under three hours.",
    plain="three rules a person can remember catch fewer leavers than the full model, but far more than today's rule. The EBM is the "
    "full model drawn as a set of curves.",
    topics=["decision rules", "short interpretable tree", "explainable boosting machine"],
)

# %% [markdown]
# ### Tuning: choosing the settings without fooling yourself
#
# Every model has settings that are not learned from the data (how many leaves, how fast to learn). Choosing
# them needs a score, and that score must not come from the validation customers used to compare models, or the
# comparison becomes unfair. The tool is **cross-validation**: split the training customers into five parts,
# train on four, score on the fifth, rotate.

# %%
import optuna
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

optuna.logging.set_verbosity(optuna.logging.WARNING)
tune_rows = np.random.default_rng(SEED).choice(len(train), 9000, replace=False)  # a subsample keeps 200 fits quick
Xt, yt = train[features_raw].iloc[tune_rows], y_train[tune_rows]
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv3 = StratifiedKFold(3, shuffle=True, random_state=SEED)


def tunable(**settings) -> Pipeline:
    """Preparation and model in one pipeline, so each fold prepares its own training part."""
    model = LGBMClassifier(
        n_estimators=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=2,
        verbose=-1,
        **settings,
    )
    return Pipeline([("prepare", F.make_preprocessor()), ("model", model)])


fold_scores = cross_val_score(tunable(), Xt, yt, cv=cv5, scoring="roc_auc")
fig, ax = plt.subplots(figsize=(7.6, 2.3))
for i, (_, held) in enumerate(cv5.split(Xt, yt)):
    ax.barh(4 - i, len(Xt), color="#dbe9fb")
    ax.barh(4 - i, len(held), left=i * len(Xt) / 5, color=ORANGE)
    ax.text(len(Xt) * 1.01, 4 - i, f"AUC {fold_scores[i]:.3f} · {yt[held].mean():.1%} leavers", va="center", fontsize=8.5)
ax.set_yticks(range(5), [f"round {5 - i}" for i in range(5)])
ax.set_xticks([])
ax.set_xlim(0, len(Xt) * 1.42)
ax.grid(False)
ax.set_title("Stratified 5-fold cross-validation: each fifth is held out once (orange)")
plt.show()
explain(
    "Stratified k-fold cross-validation",
    why="one split gives one score, and that score depends on which customers happened to be held out. Five rotations give five scores: "
    "their average is steadier and their spread says how much to trust it. Stratified means every fold keeps the same share of leavers.",
    good="five similar scores: the estimate is stable.",
    bad="scores that swing widely from fold to fold: the model, or the amount of data, is not enough to trust any single number.",
    here=f"the five folds score between {fold_scores.min():.3f} and {fold_scores.max():.3f}, average {fold_scores.mean():.3f}, standard deviation "
    f"{fold_scores.std(ddof=1):.3f}. That spread is the yardstick for the rest of the chapter: differences between models smaller than about "
    f"{2 * fold_scores.std(ddof=1):.3f} are within fold-to-fold luck.",
    plain="instead of one mock exam, five different ones. If the marks are close, we believe them.",
    topics=["stratified k-fold cross-validation"],
)

# %%
grid = GridSearchCV(
    tunable(),
    {"model__num_leaves": [4, 15, 63], "model__learning_rate": [0.02, 0.1], "model__min_child_samples": [20, 200]},
    scoring="roc_auc",
    cv=cv3,
).fit(Xt, yt)
ranges = {
    "model__num_leaves": st.randint(3, 64),
    "model__learning_rate": st.loguniform(0.01, 0.2),
    "model__min_child_samples": st.randint(10, 300),
    "model__reg_lambda": st.loguniform(0.01, 30),
}
rand = RandomizedSearchCV(tunable(), ranges, n_iter=12, scoring="roc_auc", cv=cv3, random_state=SEED).fit(Xt, yt)


def objective(trial: optuna.Trial) -> float:
    settings = {
        "num_leaves": trial.suggest_int("num_leaves", 3, 63),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 30, log=True),
    }
    return cross_val_score(tunable(**settings), Xt, yt, cv=cv3, scoring="roc_auc").mean()


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=24)
searches = {
    "grid search (12 fixed combinations)": grid.cv_results_["mean_test_score"],
    "random search (12 random draws)": rand.cv_results_["mean_test_score"],
    "Optuna (24 trials, each guided by the previous)": np.array([t.value for t in study.trials]),
}
fig, ax = plt.subplots(figsize=(7.6, 3.2))
for (name, values), colour in zip(searches.items(), (GREY, AMBER, BLUE)):
    ax.plot(range(1, len(values) + 1), np.maximum.accumulate(values), marker="o", ms=3.5, color=colour, label=name)
ax.set_title("Best cross-validated AUC found so far, by number of settings tried")
ax.set_xlabel("settings tried")
ax.set_ylabel("cross-validated AUC")
ax.legend()
plt.show()
best_settings = study.best_params
spread = {name: values.max() - values.min() for name, values in searches.items()}
explain(
    "Three ways to search for settings: grid, random, Optuna",
    why="grid search tries every combination of a few hand-picked values: thorough but it wastes tries on settings that do not matter. "
    "Random search draws from ranges, so every try tests a new value of every setting. Optuna looks at the results so far and tries "
    "next where good results have been found.",
    good="the curve climbs in a few tries and flattens: the search has found the good region.",
    bad="a curve still climbing at the last try (search more), or a best score that only exists in cross-validation and vanishes on new "
    "customers (the search overfitted the folds).",
    here=f"grid search ends at {searches['grid search (12 fixed combinations)'].max():.4f}, random search at "
    f"{searches['random search (12 random draws)'].max():.4f} and Optuna at {study.best_value:.4f}. The worst and best settings Optuna tried are "
    f"{spread['Optuna (24 trials, each guided by the previous)']:.3f} apart, but the three winners are within "
    f"{max(v.max() for v in searches.values()) - min(v.max() for v in searches.values()):.4f} of each other, less than fold-to-fold luck. "
    f"Optuna's choice: {best_settings['num_leaves']} leaves, learning rate {best_settings['learning_rate']:.3f}, at least "
    f"{best_settings['min_child_samples']} customers per leaf. Tuning matters here mainly to avoid bad settings, not to find a magic one.",
    plain="grid search tastes every dish on a fixed menu, random search tastes at random, Optuna goes back to the part of the menu it liked.",
    topics=["grid search", "random search", "Optuna"],
)

# %%
small_grid = {"model__num_leaves": [4, 31], "model__learning_rate": [0.02, 0.1]}
inner_best, outer_score = [], []
for tr, te in cv5.split(Xt, yt):
    search = GridSearchCV(tunable(), small_grid, scoring="roc_auc", cv=cv3).fit(
        Xt.iloc[tr], yt[tr]
    )  # tuning sees only this training part
    inner_best.append(search.best_score_)
    outer_score.append(
        roc_auc_score(yt[te], search.predict_proba(Xt.iloc[te])[:, 1])
    )  # scored on customers the tuning never saw
inner_best, outer_score = np.array(inner_best), np.array(outer_score)
fig, ax = plt.subplots(figsize=(7.6, 2.8))
for i in range(5):
    ax.plot([inner_best[i], outer_score[i]], [i, i], color=GREY, lw=1.2)
ax.scatter(inner_best, range(5), color=AMBER, zorder=3, label="score that chose the settings (inner folds)")
ax.scatter(outer_score, range(5), color=BLUE, zorder=3, label="score on customers held out of the tuning (outer fold)")
ax.set_yticks(range(5), [f"outer fold {i + 1}" for i in range(5)])
ax.set_title("Nested cross-validation")
ax.set_xlabel("AUC")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
plt.show()
explain(
    "Nested cross-validation",
    why="the score that picked the best settings is the highest of several noisy scores, so it is biased upwards: it won partly by luck. "
    "Nested cross-validation wraps the whole tuning inside an outer loop and scores the tuned model on customers the tuning never saw.",
    good="outer scores close to the inner ones: the tuning did not overfit and the reported number can be believed.",
    bad="outer scores clearly below the inner ones: the reported number flatters the model, and the more settings are tried the worse it gets.",
    here=f"the scores that chose the settings average {inner_best.mean():.4f}; the same tuned models score {outer_score.mean():.4f} on the "
    f"held-out folds, a difference of {inner_best.mean() - outer_score.mean():+.4f}. "
    + (
        "The outer scores are higher, not lower: an expectation that failed. Each inner model is trained on two thirds of the customers "
        "the outer model gets, and here more training data helps more than choosing among four settings flatters. "
        if outer_score.mean() > inner_best.mean()
        else "With only four candidate settings and a stable model the optimism is small. "
    )
    + "Either way the number to report is the outer one, because it is the only one measured on customers that played no part in the tuning.",
    plain="choosing the best of four mock exams and then quoting that mark is a little generous. The honest mark comes from an exam "
    "that played no part in the choice.",
    topics=["nested cross-validation"],
)

# %% [markdown]
# ### Stacking and blending: letting a model combine models

# %%
from sklearn.model_selection import cross_val_predict

team = ["Logistic regression", "Random forest", "LightGBM", "Neural network (MLP)", "Gaussian Naive Bayes"]
out_of_fold = np.column_stack(
    [cross_val_predict(clone(zoo[name][0]), X_train, y_train, cv=cv5, method="predict_proba")[:, 1] for name in team]
)
meta = LogisticRegression(max_iter=1000).fit(
    out_of_fold, y_train
)  # the meta-model only ever sees predictions made for unseen customers
val_team = np.column_stack([preds[name] for name in team])
p_stack = meta.predict_proba(val_team)[:, 1]

i_fit, i_hold = train_test_split(np.arange(len(X_train)), test_size=0.2, stratify=y_train, random_state=SEED)
blend_models = [clone(zoo[name][0]).fit(X_train[i_fit], y_train[i_fit]) for name in team]
blender = LogisticRegression(max_iter=1000).fit(
    np.column_stack([m.predict_proba(X_train[i_hold])[:, 1] for m in blend_models]), y_train[i_hold]
)
p_blend = blender.predict_proba(np.column_stack([m.predict_proba(X_val)[:, 1] for m in blend_models]))[:, 1]
combos = pd.DataFrame(
    {
        "best single model of the five": scorecard(y_val, preds[max(team, key=lambda n: roc_auc_score(y_val, preds[n]))]),
        "plain average of the five": scorecard(y_val, val_team.mean(axis=1)),
        "stacking": scorecard(y_val, p_stack),
        "blending": scorecard(y_val, p_blend),
    }
).T
weights = pd.Series(meta.coef_[0], index=team).sort_values()
fig, ax = plt.subplots(figsize=(7.4, 2.6))
ax.barh(weights.index, weights.values, color=[BLUE if v > 0 else GREY for v in weights.values])
viz.label_bars(ax)
ax.set_title("Stacking: the weight the meta-model gives each model's prediction")
ax.grid(axis="y", visible=False)
plt.show()
display(combos.round(4))
explain(
    "Stacking, its meta-model, and blending",
    why="different models make different mistakes, so a combination can beat each of them. Stacking trains a second model (the "
    "meta-model) to weigh the predictions of the first ones. The predictions it learns from must be out-of-fold, made for customers the "
    "base models had not seen, or it would simply trust whichever model memorised best. Blending does the same with one held-out slice "
    "instead of folds: simpler, but it learns the weights from fewer customers.",
    good="the combination beats the best single model by more than fold-to-fold luck.",
    bad="no gain: the base models are making the same mistakes, and the combination only adds cost and things to maintain.",
    here=f"the meta-model puts most weight on {weights.index[-1]} ({weights.iloc[-1]:.2f}) and {weights.index[-2]} ({weights.iloc[-2]:.2f}). "
    f"Stacking reaches an AUC of {combos.loc['stacking', 'ROC AUC']:.4f} and blending {combos.loc['blending', 'ROC AUC']:.4f}, against "
    f"{combos.iloc[0]['ROC AUC']:.4f} for the best single model: a difference of {abs(combos.loc['stacking', 'ROC AUC'] - combos.iloc[0]['ROC AUC']):.4f}. "
    "Five models and a meta-model for that is not a trade worth making. All models are already close to the ceiling, so there are few "
    "different mistakes left to average out.",
    plain="a committee only helps when its members disagree in useful ways. Here they all say nearly the same thing.",
    topics=["stacking", "meta-model", "blending"],
)

# %% [markdown]
# ### The full table

# %%
tuned = tunable(**best_settings).set_params(model__n_estimators=400).fit(train[features_raw], y_train)
preds["LightGBM, tuned"] = tuned.predict_proba(val[features_raw])[:, 1]
preds["Stacking of five models"], preds["Blending of five models"] = p_stack, p_blend
extra = pd.DataFrame(
    {
        name: {"family": fam, **scorecard(y_val, preds[name]), "seconds to fit": np.nan, "trained on": len(X_train)}
        for name, fam in (
            ("LightGBM, tuned", "boosting"),
            ("Stacking of five models", "combination"),
            ("Blending of five models", "combination"),
        )
    }
).T
league = pd.concat([board, extra]).sort_values("leavers in top 10%")
family_colour = {
    "linear": BLUE,
    "generative": AMBER,
    "neighbours": PINK,
    "kernel": GREY,
    "tree": GREEN,
    "bagging": GREEN,
    "boosting": ORANGE,
    "neural": PINK,
    "interpretable": BLUE,
    "combination": ORANGE,
}
fig, ax = plt.subplots(figsize=(8.4, 7.2))
ax.barh(league.index, league["leavers in top 10%"].astype(float), color=[family_colour[f] for f in league["family"]])
ax.axvline(floor_ceiling.iloc[1, 0], color=INK, ls=":", lw=1.2)
ax.text(floor_ceiling.iloc[1, 0] + 0.004, len(league) - 0.25, "today's rule", fontsize=8.5)
ax.axvline(floor_ceiling.iloc[3, 0], color=INK, ls="--", lw=1.2)
ax.text(floor_ceiling.iloc[3, 0] + 0.004, len(league) - 0.25, "ceiling", fontsize=8.5)
ax.set_ylim(-0.7, len(league) + 0.5)
ax.set_xlim(0.15, 0.64)
groups = {
    "linear and readable": BLUE,
    "boosting and combinations": ORANGE,
    "trees and bagging": GREEN,
    "generative": AMBER,
    "neighbours and neural": PINK,
    "kernel (SVM)": GREY,
}
ax.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in groups.values()],
    labels=list(groups),
    loc="upper center",
    bbox_to_anchor=(0.5, -0.07),
    ncol=3,
    frameon=False,
    fontsize=8,
)
for bar in ax.patches:  # inside the bar, so neither the ceiling line nor the legend can cover a value
    ax.annotate(f"{bar.get_width():.1%}", (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(-4, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8, color="white", fontweight="bold")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("Of 1,000 validation customers contacted, how many were leaving")
ax.grid(axis="y", visible=False)
plt.show()
display(
    league[::-1]
    .drop(columns="trained on")
    .astype({c: float for c in ["leavers in top 10%", "ROC AUC", "PR AUC", "log-loss", "seconds to fit"]})
    .round(3)
    .fillna("")
)
leader, top_band = league.index[-1], league[league["leavers in top 10%"] >= league["leavers in top 10%"].max() - 0.01]
svm_rows = league.loc[["SVM, linear kernel", "SVM, polynomial kernel", "SVM, RBF kernel"]]
explain(
    "The league table",
    why=f"one table, same customers, same yardstick: the only fair way to compare {len(league)} candidates.",
    good="several models close to the ceiling: the choice can then be made on cost, speed and readability.",
    bad="choosing the top row because it is the top row. The next chapter tests whether its lead is more than luck.",
    here=f"the top is crowded: {len(top_band)} models find within one point of {league['leavers in top 10%'].max():.1%} leavers "
    f"({', '.join(top_band.index[::-1][:6])}{' and others' if len(top_band) > 6 else ''}). The leader on this split is {leader}. The models "
    f"that cannot output a probability (perceptron, SVMs) have no log-loss. Naive Bayes ranks well on AUC but its log-loss "
    f"({league.loc['Gaussian Naive Bayes', 'log-loss']:.2f}) is the worst of all: its probabilities are far too confident.",
    plain="most of the serious models find about the same number of leavers. The interesting question is no longer 'which is best' "
    "but 'which is simplest among the best'.",
)
explain(
    "SVM kernels: linear, polynomial and RBF",
    why="a kernel lets an SVM draw a curved boundary without building curved inputs by hand. Linear draws a straight line; polynomial "
    "adds products of inputs; RBF (radial basis function) can wrap the boundary around any cluster.",
    good="a curved kernel that beats the linear one: the classes are separated by a bend.",
    bad="curved kernels no better than linear (there is no bend to exploit) at many times the computing cost.",
    here=f"linear {svm_rows.iloc[0]['leavers in top 10%']:.1%}, polynomial {svm_rows.iloc[1]['leavers in top 10%']:.1%}, RBF "
    f"{svm_rows.iloc[2]['leavers in top 10%']:.1%} leavers in the top 10%, each trained on {M.SVM_ROWS:,} customers because kernel SVMs slow "
    "down with the square of the number of rows. The hand-built features already gave the linear model its bends, so the curved kernels add nothing.",
    plain="an SVM with a curved kernel is a ruler that can bend. Here the ruler did not need to.",
    topics=["linear, polynomial and RBF kernels"],
)

# %% [markdown]
# ### No free lunch
#
# A plain logistic regression sits among the leaders of this table, level with boosting. Is the simple model always
# enough? Four of the models are now run on three other small worlds, each built so that the truth has a different shape.


# %%
def world(kind: str, n: int = 4000, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """A small made-up classification problem whose truth has a known shape."""
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 6))
    if kind == "straight line":
        signal = X[:, 0] * 1.2 - X[:, 1] * 0.9 + X[:, 2] * 0.6
    elif kind == "interaction (the effect of one input flips with another)":
        signal = 2.2 * np.sign(X[:, 0] * X[:, 1])
    else:  # islands
        signal = 2.5 * (np.cos(2.2 * X[:, 0]) * np.cos(2.2 * X[:, 1]) > 0) - 1.25
    return X, (r.random(n) < 1 / (1 + np.exp(-signal))).astype(int)


contestants = {
    "logistic regression": LogisticRegression(),
    "Gaussian Naive Bayes": GaussianNB(),
    "k-nearest neighbours": KNeighborsClassifier(25),
    "gradient boosting": LGBMClassifier(n_estimators=150, num_leaves=7, verbose=-1, random_state=0),
}
lunch = {}
for kind in (
    "straight line",
    "interaction (the effect of one input flips with another)",
    "islands (leavers come in clusters)",
):
    Xw, yw = world(kind)
    lunch[kind] = {
        name: roc_auc_score(yw[2000:], clone(m).fit(Xw[:2000], yw[:2000]).predict_proba(Xw[2000:])[:, 1])
        for name, m in contestants.items()
    }
lunch["this project's customers"] = {
    "logistic regression": board.loc["Logistic regression", "ROC AUC"],
    "Gaussian Naive Bayes": board.loc["Gaussian Naive Bayes", "ROC AUC"],
    "k-nearest neighbours": board.loc["k-NN, Euclidean (k=75)", "ROC AUC"],
    "gradient boosting": board.loc["LightGBM", "ROC AUC"],
}
lunch = pd.DataFrame(lunch).T
fig, ax = plt.subplots(figsize=(8.4, 3.0))
im = ax.imshow(lunch.to_numpy(dtype=float), cmap="Blues", vmin=0.45, vmax=0.95, aspect="auto")
ax.set_xticks(range(4), lunch.columns)
ax.set_yticks(range(4), [k.split(" (")[0] for k in lunch.index])
for i in range(4):
    for j in range(4):
        best = lunch.iloc[i, j] == lunch.iloc[i].max()
        ax.text(
            j,
            i,
            f"{lunch.iloc[i, j]:.3f}",
            ha="center",
            va="center",
            color="white" if lunch.iloc[i, j] > 0.75 else INK,
            fontweight="bold" if best else "normal",
        )
ax.grid(False)
ax.set_title("AUC of four models in four worlds (best of each row in bold)")
plt.show()
winners = lunch.astype(float).idxmax(axis=1)
explain(
    "No free lunch",
    why="the theorem says that no learning method is best on every problem: a model wins when its built-in assumptions match the shape "
    "of the truth. It is the reason a project compares several families instead of reaching for a favourite.",
    good="the family is chosen after looking at this problem's results, and the reason it wins can be stated.",
    bad="'boosting always wins' or 'keep it linear' applied without checking.",
    here=f"in the straight-line world {winners.iloc[0]} wins ({lunch.iloc[0].max():.3f}). When the effect of one input flips with another, "
    f"logistic regression drops to {lunch.iloc[1]['logistic regression']:.3f}, a coin flip, and {winners.iloc[1]} wins ({lunch.iloc[1].max():.3f}). "
    f"With leavers in clusters, {winners.iloc[2]} wins ({lunch.iloc[2].max():.3f}). On this project's customers logistic regression keeps up "
    "with boosting only because chapter 6 built the bends and the interaction into its inputs. Had the truth held a pattern nobody thought "
    "to build, boosting would have found it and the linear model would not.",
    plain="there is no best tool, only the best tool for this job. A hammer is perfect until the job is a screw.",
    topics=["no free lunch theorem"],
)
# %% [markdown]
# ## 8 · Evaluation: opening the test set
#
# Two finalists go forward: **logistic regression**, the simplest of the leaders, and **tuned LightGBM**, the
# leader on validation. The 10,000 test customers have not been used for anything so far. Every number in this
# chapter is measured on them.

# %%
chapter("8 · Evaluation: opening the test set")
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

p_lr, p_gbm = baseline.predict_proba(X_test)[:, 1], tuned.predict_proba(test[features_raw])[:, 1]
p_true_test = truth["p_true"].to_numpy()[i_test]
rule_test = ((test["contract"] == "Monthly") & (test["tenure_months"] < 12)).to_numpy().astype(float)
k_budget = int(BUDGET * len(y_test))
cut_budget = np.sort(p_lr)[-k_budget]  # the score of the last customer the desk has budget to contact
decisions = {
    "contact nobody": np.zeros(len(y_test), dtype=int),
    "today's rule": rule_test.astype(int),
    "logistic regression, cut at 0.5": (p_lr >= 0.5).astype(int),
    "logistic regression, top 10%": (p_lr >= cut_budget).astype(int),
}
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))
for ax, name in zip(axes, list(decisions)[1:]):
    viz.confusion(ax, confusion_matrix(y_test, decisions[name]))
    ax.set_title(name, fontsize=10)
fig.tight_layout()
plt.show()
cm = confusion_matrix(y_test, decisions["logistic regression, top 10%"])
tn, fp, fn, tp = cm.ravel()
explain(
    "Confusion matrix and decision threshold",
    why="a score becomes a decision when a threshold is chosen: contact everyone above it. The confusion matrix counts the four "
    "possible outcomes of that decision. TP (true positive): contacted and was leaving. FP (false positive): contacted and was staying. "
    "FN (false negative): not contacted and left. TN (true negative): not contacted and stayed.",
    good="a threshold chosen from the business constraint (here, the budget of contacts), and the two kinds of error looked at separately.",
    bad="the default threshold of 0.5 used without thinking. With 15% leavers almost nobody has a predicted probability above 0.5.",
    here=f"at 0.5 the model would contact only {int(decisions['logistic regression, cut at 0.5'].sum()):,} customers. The desk has budget for "
    f"{k_budget:,}, which corresponds to a threshold of {cut_budget:.2f}: {tp:,} of them were leaving (TP) and {fp:,} were not (FP); "
    f"{fn:,} leavers were not contacted (FN). Today's rule flags {int(rule_test.sum()):,} customers, far more than the desk can call.",
    plain="the model gives everyone a risk score; the budget decides where to draw the line.",
    topics=["confusion matrix", "decision threshold"],
)

# %%
metric_defs = [
    (
        "accuracy",
        accuracy_score,
        "share of all customers classified correctly",
        "close to 1, but only meaningful when classes are balanced",
        "'contact nobody' already scores 85%: high accuracy can mean a useless model",
    ),
    (
        "balanced accuracy",
        balanced_accuracy_score,
        "average of recall and specificity",
        "well above 0.5",
        "0.5: no better than guessing",
    ),
    (
        "precision",
        lambda y, d: precision_score(y, d, zero_division=0),
        "of those contacted, the share who were leaving",
        "high: few wasted contacts",
        "near the 15% base rate: the contacts are as good as random",
    ),
    (
        "recall",
        recall_score,
        "of those leaving, the share contacted",
        "high: few leavers missed",
        "low: most leavers are never called",
    ),
    (
        "specificity",
        lambda y, d: recall_score(y, d, pos_label=0),
        "of those staying, the share left alone",
        "high: loyal customers are not disturbed",
        "low: the campaign spends its budget on people who were staying",
    ),
    (
        "F1 score",
        lambda y, d: f1_score(y, d, zero_division=0),
        "balance of precision and recall (harmonic mean)",
        "high only if both are high",
        "low if either is low",
    ),
    (
        "F-beta score (beta = 2)",
        lambda y, d: fbeta_score(y, d, beta=2, zero_division=0),
        "the same balance, counting recall twice as much",
        "high when few leavers are missed",
        "low when the model is too cautious to contact",
    ),
    (
        "Matthews correlation coefficient",
        matthews_corrcoef,
        "correlation between decision and outcome, from -1 to 1",
        "towards 1",
        "0: no relation",
    ),
]
table = pd.DataFrame(
    [
        {
            "metric": name,
            "what it asks": ask,
            "good": good,
            "bad": bad,
            **{d: f"{fn_(y_test, dec):.3f}" for d, dec in decisions.items()},
        }
        for name, fn_, ask, good, bad in metric_defs
    ]
)
guide(
    table,
    topics=[
        "accuracy",
        "balanced accuracy",
        "precision",
        "recall",
        "specificity",
        "F1 score",
        "F-beta score",
        "Matthews correlation coefficient",
    ],
)
cuts = np.linspace(0.02, 0.8, 79)
by_cut = pd.DataFrame(
    {
        "precision": [precision_score(y_test, p_lr >= c, zero_division=0) for c in cuts],
        "recall": [recall_score(y_test, p_lr >= c) for c in cuts],
        "F1": [f1_score(y_test, p_lr >= c, zero_division=0) for c in cuts],
        "F2 (recall counts double)": [fbeta_score(y_test, p_lr >= c, beta=2, zero_division=0) for c in cuts],
    },
    index=cuts,
)
fig, ax = plt.subplots(figsize=(7.6, 3.3))
by_cut.plot(ax=ax, color=[BLUE, ORANGE, GREEN, AMBER])
ax.axvline(cut_budget, color=INK, ls="--", lw=1)
ax.text(cut_budget + 0.008, 0.93, "budget: top 10%", fontsize=8.5)
ax.axvline(0.5, color=GREY, ls=":", lw=1)
ax.text(0.508, 0.84, "default 0.5", fontsize=8.5, color=GREY)
ax.set_title("Logistic regression: every metric depends on where the line is drawn")
ax.set_xlabel("threshold on the predicted probability")
plt.show()
vals = table.set_index("metric")
best_f1, best_f2 = by_cut["F1"].idxmax(), by_cut["F2 (recall counts double)"].idxmax()
explain(
    "Reading the metrics together",
    why="no single number describes a decision. Precision and recall pull in opposite directions as the threshold moves, and which one "
    "matters more is a business choice.",
    good="the metric that matches the cost of errors is the one optimised. Here a missed leaver costs more than a wasted contact, "
    "which is what F2 encodes; the budget then caps how far recall can be pushed.",
    bad="reporting accuracy for a rare event, or comparing two models at different thresholds.",
    here=f"'contact nobody' has an accuracy of {vals.loc['accuracy', 'contact nobody']} and a recall of 0: accuracy is the wrong metric here. "
    f"With the budget of 10%, logistic regression has a precision of {vals.loc['precision', 'logistic regression, top 10%']} and a recall of "
    f"{vals.loc['recall', 'logistic regression, top 10%']}: {float(vals.loc['precision', 'logistic regression, top 10%']):.0%} of its calls are well aimed and "
    f"they reach {float(vals.loc['recall', 'logistic regression, top 10%']):.0%} of the leavers. Today's rule has a precision of "
    f"{vals.loc['precision', chr(116) + 'oday' + chr(39) + 's rule']}. F1 would be highest at a threshold of {best_f1:.2f} and F2 at {best_f2:.2f}, both below the "
    "budget line: metrics that count customers would like more calls. Whether more calls pay is a question of money, and chapter 10 answers it.",
    plain="precision is 'how many of my calls were worth it', recall is 'how many of the leavers did I reach'. Calling more people raises "
    "the second and lowers the first.",
)

# %%
from sklearn.calibration import calibration_curve

contenders = {
    "logistic regression": (p_lr, BLUE),
    "tuned LightGBM": (p_gbm, ORANGE),
    "true probabilities (ceiling)": (p_true_test, GREY),
}
fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6))
reliability_gap = {}


def thin(*lines, points=400):
    """Every k-th point of a curve plus its last one: the drawing is the same and the page stays light."""
    step = max(1, len(lines[0]) // points)
    return [np.r_[np.asarray(a)[::step], np.asarray(a)[-1]] for a in lines]


for name, (p, colour) in contenders.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[0, 0].plot(*thin(fpr, tpr), color=colour, label=f"{name}: {roc_auc_score(y_test, p):.3f}")
    prec, rec, _ = precision_recall_curve(y_test, p)
    axes[0, 1].plot(*thin(rec, prec), color=colour, label=f"{name}: {average_precision_score(y_test, p):.3f}")
    frac, mean_p = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
    reliability_gap[name] = float(np.abs(frac - mean_p).max())
    axes[1, 1].plot(mean_p, frac, marker="o", ms=4, color=colour, label=name)
axes[0, 0].plot([0, 1], [0, 1], color=INK, ls=":", lw=1)
axes[0, 0].scatter(
    [1 - recall_score(y_test, rule_test, pos_label=0)],
    [recall_score(y_test, rule_test)],
    color=AMBER,
    zorder=3,
    label="today's rule (one point)",
)
axes[0, 0].set_title("ROC curve (area = ROC AUC)", fontsize=10)
axes[0, 0].set_xlabel("stayers contacted (false positive rate)")
axes[0, 0].set_ylabel("leavers contacted (recall)")
axes[0, 1].axhline(y_test.mean(), color=INK, ls=":", lw=1)
axes[0, 1].set_title("Precision-recall curve (area = PR AUC)", fontsize=10)
axes[0, 1].set_xlabel("recall")
axes[0, 1].set_ylabel("precision")
for scores, colour, name in (
    (np.sort(p_lr[y_test == 0]), BLUE, "stayers"),
    (np.sort(p_lr[y_test == 1]), ORANGE, "leavers"),
):
    axes[1, 0].plot(*thin(scores, np.arange(1, len(scores) + 1) / len(scores)), color=colour, label=name)
ks = st.ks_2samp(p_lr[y_test == 1], p_lr[y_test == 0])
at = ks.statistic_location
axes[1, 0].vlines(at, (p_lr[y_test == 1] <= at).mean(), (p_lr[y_test == 0] <= at).mean(), color=INK, lw=2)
axes[1, 0].text(at + 0.02, 0.45, f"KS = {ks.statistic:.2f}", fontsize=9)
axes[1, 0].set_title("KS: largest gap between the two score distributions", fontsize=10)
axes[1, 0].set_xlabel("logistic regression score")
axes[1, 0].set_ylabel("share of customers at or below the score")
axes[1, 1].plot([0, 0.7], [0, 0.7], color=INK, ls=":", lw=1)
axes[1, 1].set_title("Reliability: predicted probability against what happened", fontsize=10)
axes[1, 1].set_xlabel("average predicted probability in the group")
axes[1, 1].set_ylabel("share who actually left")
for ax in axes.ravel():
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
rank_defs = [
    (
        "ROC AUC",
        lambda p: roc_auc_score(y_test, p),
        "chance that a random leaver is scored above a random stayer",
        "0.8 and above is strong for churn",
        "0.5: random",
    ),
    (
        "PR AUC",
        lambda p: average_precision_score(y_test, p),
        "average precision across all budgets",
        f"far above the base rate of {y_test.mean():.2f}",
        f"near {y_test.mean():.2f}: random",
    ),
    (
        "KS statistic",
        lambda p: st.ks_2samp(p[y_test == 1], p[y_test == 0]).statistic,
        "largest gap between the score distributions of leavers and stayers",
        "above 0.4 separates well",
        "near 0: the two groups get the same scores",
    ),
    (
        "log-loss",
        lambda p: log_loss(y_test, np.clip(p, 1e-6, 1 - 1e-6)),
        "penalty for confident wrong probabilities (lower is better)",
        f"well below {log_loss(y_test, np.full(len(y_test), y_test.mean())):.3f}, the value of always saying 15%",
        "at or above that value",
    ),
    (
        "Brier score",
        lambda p: brier_score_loss(y_test, p),
        "mean squared error of the probabilities (lower is better)",
        f"well below {y_test.mean() * (1 - y_test.mean()):.3f}, the value of always saying 15%",
        "at or above that value",
    ),
]
rank_table = pd.DataFrame(
    [
        {
            "metric": n,
            "what it asks": ask,
            "good": g,
            "bad": b,
            **{name: f"{f(p):.3f}" for name, (p, _) in contenders.items()},
        }
        for n, f, ask, g, b in rank_defs
    ]
)
guide(rank_table, topics=["ROC AUC", "PR AUC", "KS statistic", "log-loss", "Brier score"])
rt = rank_table.set_index("metric")
explain(
    "Metrics that do not need a threshold",
    why="these describe the score itself, before any line is drawn. ROC AUC and KS say how well leavers and stayers are separated; PR AUC "
    "says the same from the point of view of a rare event; log-loss and Brier ask whether the probabilities can be taken at face value, "
    "which matters because chapter 10 multiplies them by dollars.",
    good="curves close to the grey ceiling, and reliability points on the dotted diagonal: when the model says 30%, about 30% leave.",
    bad="a ROC curve near the diagonal, or reliability points far from it (the ranking may be fine, but the probabilities cannot be used in money calculations).",
    here=f"logistic regression reaches a ROC AUC of {rt.loc['ROC AUC', 'logistic regression']} and LightGBM {rt.loc['ROC AUC', 'tuned LightGBM']}, against a "
    f"ceiling of {rt.loc['ROC AUC', 'true probabilities (ceiling)']}. PR AUC is {rt.loc['PR AUC', 'logistic regression']} against a base rate of "
    f"{y_test.mean():.3f}. In the reliability chart the largest gap between predicted and observed, over ten groups of customers, is "
    f"{reliability_gap['logistic regression']:.3f} for logistic regression and {reliability_gap['tuned LightGBM']:.3f} for LightGBM: when either says 30%, "
    "close to 30% leave, so the probabilities can be multiplied by dollars as they are. Today's rule "
    "is a single point well inside the curves: at the same number of leavers reached, the models disturb far fewer loyal customers.",
    plain="the model cannot know who will leave, but it sorts customers almost as well as someone who knew every customer's true risk.",
)


# %%
def by_decile(score: np.ndarray) -> pd.DataFrame:
    """Customers sorted by score and cut into ten equal groups: what share of each leaves, and how many leavers are reached so far."""
    order = np.argsort(-score, kind="stable")
    groups = np.array_split(y_test[order], 10)
    rate = np.array([g.mean() for g in groups])
    return pd.DataFrame(
        {"lift": rate / y_test.mean(), "gain": np.cumsum([g.sum() for g in groups]) / y_test.sum()}, index=range(1, 11)
    )


dec_lr, dec_gbm, dec_rule = (
    by_decile(p_lr),
    by_decile(p_gbm),
    by_decile(rule_test + np.random.default_rng(SEED).random(len(y_test)) * 1e-6),
)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5))
width = 0.38
axes[0].bar(dec_lr.index - width / 2, dec_lr["lift"], width, color=BLUE, label="logistic regression")
axes[0].bar(dec_rule.index + width / 2, dec_rule["lift"], width, color=AMBER, label="today's rule")
axes[0].axhline(1, color=INK, ls=":", lw=1)
axes[0].set_title("Lift by decile: times the average share of leavers", fontsize=10)
axes[0].set_xlabel("decile of customers, highest scores first")
axes[0].set_xticks(range(1, 11))
axes[0].legend()
for frame, colour, name in (
    (dec_lr, BLUE, "logistic regression"),
    (dec_gbm, ORANGE, "tuned LightGBM"),
    (dec_rule, AMBER, "today's rule"),
):
    axes[1].plot([0, *frame.index * 10], [0, *frame["gain"]], marker="o", ms=3.5, color=colour, label=name)
axes[1].plot([0, 100], [0, 1], color=INK, ls=":", lw=1, label="contacting at random")
axes[1].set_title("Gains: share of all leavers reached", fontsize=10)
axes[1].set_xlabel("% of customers contacted, highest scores first")
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
explain(
    "Lift and gains curves",
    why="they answer the retention manager's question directly: 'if I can call x% of customers, how many of the leavers do I reach, and "
    "how much better is that than calling at random?'",
    good="a first decile several times richer in leavers than average (lift well above 1), falling steadily: the score orders customers correctly.",
    bad="lift near 1 in every decile, or deciles out of order (a lower decile richer than a higher one).",
    here=f"the top decile by logistic regression holds {dec_lr.loc[1, 'lift']:.1f} times the average share of leavers and reaches "
    f"{dec_lr.loc[1, 'gain']:.0%} of all leavers; the top three deciles reach {dec_lr.loc[3, 'gain']:.0%}. With today's rule the first decile has a "
    f"lift of {dec_rule.loc[1, 'lift']:.1f} and reaches {dec_rule.loc[1, 'gain']:.0%}. The last decile of the model holds "
    f"{dec_lr.loc[10, 'lift']:.2f} times the average: customers who almost never leave and should not be offered free months.",
    plain="calling the 10% the model points at reaches more than a third of everyone who is about to leave. Calling 10% at random reaches 10%.",
    topics=["lift curve", "gains curve"],
)
# %% [markdown]
# ### Learning curves, validation curves, and the trade-off between bias and variance
#
# Two diagnostic pictures say *why* a model scores what it scores, and what would improve it: more data, a more
# flexible model, or a simpler one.

# %%
train_sizes = [500, 1000, 2000, 5000, 10000, 20000, 30000]
learners = {
    "logistic regression": lambda: LogisticRegression(max_iter=3000),
    "deep tree (no limits)": lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=0),
    "LightGBM": lambda: LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, verbose=-1, random_state=0, n_jobs=2
    ),
}
learning = {
    name: pd.DataFrame(
        [
            (
                roc_auc_score(y_train[:n], (m := make().fit(X_train[:n], y_train[:n])).predict_proba(X_train[:n])[:, 1]),
                roc_auc_score(y_val, m.predict_proba(X_val)[:, 1]),
            )
            for n in train_sizes
        ],
        index=train_sizes,
        columns=["training", "validation"],
    )
    for name, make in learners.items()
}
leaves = [2, 4, 8, 16, 32, 64, 128, 256]
complexity = pd.DataFrame(
    [
        (
            roc_auc_score(
                y_train,
                (
                    m := LGBMClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        num_leaves=k,
                        min_child_samples=5,
                        verbose=-1,
                        random_state=0,
                        n_jobs=2,
                    ).fit(X_train, y_train)
                ).predict_proba(X_train)[:, 1],
            ),
            roc_auc_score(y_val, m.predict_proba(X_val)[:, 1]),
        )
        for k in leaves
    ],
    index=leaves,
    columns=["training", "validation"],
)
fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.2), sharey=True)
for ax, (name, frame) in zip(axes, learning.items()):
    frame.plot(ax=ax, marker="o", ms=3.5, color=[GREY, BLUE], legend=ax is axes[0])
    ax.set_xscale("log")
    ax.set_title(f"learning curve:\n{name}", fontsize=9.5)
    ax.set_xlabel("training customers")
complexity.plot(ax=axes[3], marker="o", ms=3.5, color=[GREY, BLUE], legend=False)
axes[3].set_xscale("log", base=2)
axes[3].set_title("validation curve:\nLightGBM, leaves per tree", fontsize=9.5)
axes[3].set_xlabel("leaves per tree")
axes[0].set_ylabel("AUC")
fig.tight_layout()
plt.show()
lr_c, tree_c, gbm_c = learning["logistic regression"], learning["deep tree (no limits)"], learning["LightGBM"]
best_leaves = complexity["validation"].idxmax()
explain(
    "Learning curves, validation curves, overfitting and underfitting",
    why="a learning curve plots the score against the amount of training data; a validation curve plots it against a setting that makes "
    "the model more flexible. In both, the gap between the training line and the validation line is the diagnosis.",
    good="the two lines close together and high: the model has learned the pattern and nothing else. More data would add little.",
    bad="a wide gap (overfitting: the model fits the training customers better than new ones; cure with more data or a simpler model), "
    "or both lines low and together (underfitting: the model is too simple; more data will not help, a richer model will).",
    here=f"logistic regression: the lines meet early, {lr_c.loc[30000, 'training']:.3f} and {lr_c.loc[30000, 'validation']:.3f} with all the data, and from "
    f"5,000 customers on the validation score moves by only {lr_c.loc[30000, 'validation'] - lr_c.loc[5000, 'validation']:+.3f}: more customers would "
    f"not help. The unlimited tree scores {tree_c.loc[30000, 'training']:.3f} on training and {tree_c.loc[30000, 'validation']:.3f} on validation at every "
    f"size: overfitting that data does not cure. LightGBM starts with a gap ({gbm_c.loc[500, 'training']:.3f} against {gbm_c.loc[500, 'validation']:.3f} with "
    f"500 customers) that narrows as data grows. In the validation curve, validation AUC peaks at {best_leaves} leaves per tree "
    f"({complexity.loc[best_leaves, 'validation']:.3f}) and falls to {complexity.loc[256, 'validation']:.3f} at 256 while the training score climbs to "
    f"{complexity.loc[256, 'training']:.3f}.",
    plain="if a student scores 100% on the homework and 60% on the exam, they memorised the homework. If they score 60% on both, the "
    "material was too hard for the method. The aim is high marks on both.",
    topics=["learning curves", "validation curves", "overfitting", "underfitting"],
)

# %%
r = np.random.default_rng(SEED)
probe_idx = r.choice(len(X_val), 2000, replace=False)
truth_probe = p_true_val[probe_idx]  # the simulator's true probabilities for these customers
tree_depths = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20]
resamples = [
    r.choice(len(X_train), 2000, replace=False) for _ in range(40)
]  # forty different training samples of 2,000 customers
decomposition = []
for depth in tree_depths:
    runs = np.array(
        [
            DecisionTreeClassifier(max_depth=depth, random_state=0)
            .fit(X_train[idx], y_train[idx])
            .predict_proba(X_val[probe_idx])[:, 1]
            for idx in resamples
        ]
    )
    decomposition.append(
        {"bias²": float(((runs.mean(axis=0) - truth_probe) ** 2).mean()), "variance": float(runs.var(axis=0).mean())}
    )
decomposition = pd.DataFrame(decomposition, index=tree_depths)
decomposition["total error"] = decomposition["bias²"] + decomposition["variance"]
fig, ax = plt.subplots(figsize=(7.6, 3.4))
decomposition.plot(ax=ax, marker="o", ms=4, color=[BLUE, ORANGE, INK], style=["-", "-", "--"])
sweet = decomposition["total error"].idxmin()
ax.axvline(sweet, color=GREY, ls=":")
ax.set_title("A tree's error against the true probabilities, split into bias and variance")
ax.set_xlabel("depth of the tree (flexibility)")
ax.set_ylabel("mean squared error of the predicted probability")
plt.show()
explain(
    "Bias, variance and their trade-off",
    why="a model's error on new customers has two sources. Bias: the model is too rigid to follow the truth, whatever the sample. "
    "Variance: the model changes a lot depending on which customers it happened to be trained on. Making a model more flexible lowers "
    "the first and raises the second. This can only be measured exactly when the truth is known, which is why it is done on the "
    "simulator: the same tree is trained on 40 different samples and compared with the true probabilities.",
    good="the bottom of the dashed line: the flexibility at which the sum of the two is smallest.",
    bad="left of it, error dominated by bias (underfitting). Right of it, error dominated by variance (overfitting).",
    here=f"at depth 1 the error is almost all bias ({decomposition.loc[1, 'bias²']:.4f} against a variance of {decomposition.loc[1, 'variance']:.4f}). "
    f"At depth 20 it is almost all variance ({decomposition.loc[20, 'variance']:.4f} against a bias of {decomposition.loc[20, 'bias²']:.4f}). The total "
    f"is smallest at depth {sweet}. Bagging attacks the orange line (it averages away variance) and boosting the blue one (it reduces bias "
    "step by step), which is why both beat a single tree in chapter 7.",
    plain="a dart player who always hits the same wrong spot has bias; one who scatters darts all over the board has variance. "
    "A good model is neither stubborn nor erratic.",
    topics=["bias", "variance", "bias-variance trade-off"],
)

# %% [markdown]
# ### Is the leader really better?
#
# On the test customers LightGBM and logistic regression are a few thousandths apart. Before choosing, the gap
# has to be tested: would it appear by luck if the two models were equally good? Six tools answer that, each
# from a different angle.

# %%
contact_lr, contact_gbm = (p_lr >= np.sort(p_lr)[-k_budget]).astype(int), (p_gbm >= np.sort(p_gbm)[-k_budget]).astype(int)
mc = compare.mcnemar(y_test, contact_lr, contact_gbm)
dl = compare.delong(y_test, p_lr, p_gbm)
hit = lambda y, a: top_hit_rate(y, a)  # noqa: E731
boot_lo, boot_hi, boot_draws = stats.bootstrap_ci(
    lambda y, a, b: hit(y, a) - hit(y, b), y_test, p_lr, p_gbm, n_boot=1000, seed=SEED
)
ci_lr = stats.bootstrap_ci(lambda y, a: hit(y, a), y_test, p_lr, n_boot=1000, seed=SEED)[:2]

cmp_rows = np.random.default_rng(SEED).choice(len(train), 10000, replace=False)
Xc, yc = train[features_raw].iloc[cmp_rows].reset_index(drop=True), y_train[cmp_rows]
pipe_lr = Pipeline([("prepare", F.make_preprocessor()), ("model", LogisticRegression(max_iter=3000))])
pipe_gbm = tunable(**best_settings)
cv10 = StratifiedKFold(10, shuffle=True, random_state=SEED)
folds_lr = cross_val_score(pipe_lr, Xc, yc, cv=cv10, scoring="roc_auc")
folds_gbm = cross_val_score(pipe_gbm, Xc, yc, cv=cv10, scoring="roc_auc")
naive = compare.paired_t_folds(folds_lr, folds_gbm)
corrected = compare.corrected_resampled_t(folds_lr, folds_gbm, n_train=9, n_test=1)
auc_of_pipe = lambda m, X, y: roc_auc_score(y, m.predict_proba(X)[:, 1])  # noqa: E731

five_two = compare.cv_5x2(pipe_lr, pipe_gbm, Xc, yc, auc_of_pipe, seed=SEED)
fold_gap = folds_lr - folds_gbm  # one AUC difference per fold
gap_normal = float(st.shapiro(fold_gap).pvalue)
shared_list = int((contact_lr & contact_gbm).sum())  # customers both models would contact
auc_gap = dl["auc_a"] - dl["auc_b"]
verdict = lambda p: "difference is real" if p < 0.05 else "no evidence of a difference"  # noqa: E731
duel = pd.DataFrame(
    [
        {
            "test": "McNemar (contact decisions, test set)",
            "what it compares": f"customers only one model gets right: {mc['only_a']} against {mc['only_b']}",
            "p-value": mc["p"],
        },
        {
            "test": "DeLong (AUC, test set)",
            "what it compares": f"AUC {dl['auc_a']:.4f} against {dl['auc_b']:.4f}",
            "p-value": dl["p"],
        },
        {
            "test": "Paired t over 10 folds (naive)",
            "what it compares": f"mean AUC difference {naive['mean_diff']:+.4f} across folds",
            "p-value": naive["p"],
        },
        {
            "test": "Nadeau-Bengio corrected t (10 folds)",
            "what it compares": "the same differences, variance corrected for overlap",
            "p-value": corrected["p"],
        },
        {
            "test": "5x2cv t-test",
            "what it compares": f"mean AUC difference {five_two['mean_diff']:+.4f} over 5 x 2 folds",
            "p-value": five_two["p"],
        },
    ]
).set_index("test")
duel["verdict"] = duel["p-value"].map(verdict)
display(duel.assign(**{"p-value": duel["p-value"].map("{:.3f}".format)}))
print(
    f"Bootstrap: leavers in the top 10%, logistic minus LightGBM = {hit(y_test, p_lr) - hit(y_test, p_gbm):+.3f}, 95% interval {boot_lo:+.3f} to {boot_hi:+.3f}"
)
explain(
    "McNemar's test",
    why="both models are scored on the same test customers, so most of their decisions coincide. McNemar's test ignores those and looks "
    "only at the customers where exactly one model is right. If the models are equally good, each such customer is a coin flip.",
    good="clearly more disagreements won by one model than the other, and a p-value below 0.05.",
    bad="a near-even split of disagreements: the models are indistinguishable on this test set.",
    here=f"Assumptions: ✓ paired decisions (both models are scored on the same {len(y_test):,} test customers). ✓ enough disagreements "
    f"({mc['only_a'] + mc['only_b']}; the exact binomial version used here needs no minimum, the chi-square version asks for 25). "
    f"Result: logistic regression is right and LightGBM wrong on {mc['only_a']} customers; the reverse happens on {mc['only_b']}. Chi-square "
    f"statistic {mc['statistic']:.2f}, exact p = {mc['p']:.3f}: {verdict(mc['p'])}. Effect size: a disagreement goes to logistic regression "
    f"{mc['only_a'] / max(mc['only_b'], 1):.2f} times for each time it goes to LightGBM (1 means no difference), which moves accuracy by "
    f"{100 * (mc['only_a'] - mc['only_b']) / len(y_test):+.2f} percentage points. For the business: the two lists of {k_budget:,} customers "
    f"share {shared_list:,} names: {shared_list / k_budget:.0%} of the calls are the same whichever model is used.",
    plain="two students sit the same exam. We only look at the questions one got right and the other got wrong, and ask whether one "
    "of them wins clearly more of those.",
    topics=["McNemar's test"],
)
explain(
    "DeLong's test for two AUCs",
    why="AUC is the headline number, and two AUCs measured on the same customers are correlated. DeLong's test accounts for that "
    "correlation and gives the standard error of the difference.",
    good="a difference several standard errors wide.",
    bad="a difference smaller than about two standard errors: it cannot be told from luck.",
    here=f"Assumptions: ✓ paired scores (the same test customers). ✓ a sample large enough for the normal approximation "
    f"({int(y_test.sum()):,} leavers and {int((1 - y_test).sum()):,} stayers). Result: AUC {dl['auc_a']:.4f} against {dl['auc_b']:.4f}, "
    f"z = {dl['statistic']:.2f}, p = {dl['p']:.3f}: {verdict(dl['p'])}. Effect size: a difference of {auc_gap:+.4f} with a standard error of "
    f"{dl['se']:.4f}, so a 95% interval from {auc_gap - 1.96 * dl['se']:+.4f} to {auc_gap + 1.96 * dl['se']:+.4f}. For the business: the two "
    "models order customers equally well to the third decimal, so the choice has to be made on other grounds: cost, speed and whether a person can read the model.",
    plain="the gap between the two scores is about as big as the wobble you would get from testing on a different set of customers.",
    topics=["DeLong test"],
)
explain(
    "Bootstrap confidence interval",
    why="for a metric with no textbook formula, such as 'leavers among the 1,000 contacted', the test customers are resampled with "
    "replacement a thousand times and the metric recomputed each time. The spread of the results is the uncertainty.",
    good="an interval for the difference that excludes zero.",
    bad="an interval that straddles zero: either model could be the better one.",
    here=f"Assumptions: ✓ customers are independent of each other, so resampling them imitates drawing a new test set. ✓ 1,000 resamples, "
    f"with the interval read from their 2.5th and 97.5th percentiles. Result: logistic regression finds {hit(y_test, p_lr):.1%} leavers in its top 10% "
    f"(95% interval {ci_lr[0]:.1%} to {ci_lr[1]:.1%}). Effect size: the difference with LightGBM is {hit(y_test, p_lr) - hit(y_test, p_gbm):+.1%} "
    f"with an interval from {boot_lo:+.1%} to {boot_hi:+.1%}, which {'excludes' if boot_lo > 0 or boot_hi < 0 else 'includes'} zero. For the "
    f"business: on {k_budget:,} contacts the gap is somewhere between {boot_lo * k_budget:+.0f} and {boot_hi * k_budget:+.0f} leavers found.",
    plain="we re-ran the comparison on a thousand slightly different customer lists. Sometimes one model wins, sometimes the other.",
    topics=["bootstrap confidence interval"],
)
explain(
    "Paired t-test over folds, its correction, and 5x2cv",
    why="cross-validation gives one score per fold for each model, and it is tempting to run a paired t-test on the ten differences. "
    "That test is wrong: the ten training sets share most of their customers, so the differences are not independent and their spread "
    "understates the real uncertainty. Nadeau and Bengio's correction inflates the variance by the ratio of test to training size. "
    "Dietterich's 5x2cv uses two-fold splits, whose training sets do not overlap at all.",
    good="the corrected test and 5x2cv agree with each other.",
    bad="a 'significant' result from the naive test that the corrected tests do not confirm: a false alarm.",
    here=f"Assumptions: {'✓' if gap_normal > 0.05 else '✗'} the ten fold differences look normal (Shapiro-Wilk p {gap_normal:.2f}"
    + (
        "). "
        if gap_normal > 0.05
        else "; with only ten values the t-tests lean on normality, so their p-values are approximate. A count needs no such assumption: "
        f"logistic regression is ahead in {int((fold_gap > 0).sum())} of the 10 folds). "
    )
    + "✗ the differences are independent: any two training sets of a 10-fold split share 8 of their 9 parts, which is the reason the "
    "naive test cannot be trusted and the other two exist. "
    f"Result: naive paired t = {naive['statistic']:.2f}, p = {naive['p']:.3f}. Corrected t = {corrected['statistic']:.2f}, p = {corrected['p']:.3f}. "
    f"5x2cv t = {five_two['statistic']:.2f}, p = {five_two['p']:.3f}. Effect size: a mean difference of {naive['mean_diff']:+.4f} of AUC, "
    f"{abs(fold_gap.mean()) / fold_gap.std(ddof=1):.1f} times the spread of the fold differences. "
    + (
        "The naive test declares a difference that the two honest tests do not confirm. "
        if naive["p"] < 0.05 <= min(corrected["p"], five_two["p"])
        else f"The three point the same way: with 9,000 training customers {'logistic regression' if naive['mean_diff'] > 0 else 'LightGBM'} is ahead by "
        f"{abs(naive['mean_diff']):.4f} of AUC. "
    )
    + "The naive p-value is the smallest of the three, as expected from a test that understates its uncertainty; the experiment that "
    "follows measures how often it cries wolf.",
    plain="asking ten people who all read the same newspaper is not ten independent opinions.",
    topics=["paired t-test over folds", "Nadeau-Bengio corrected t-test", "5x2cv t-test"],
)

# %% [markdown]
# ### Which comparison test keeps its promise? An experiment
#
# Take two models that are **equally good by construction**: the same tree, given two versions of the same 300
# customers, each blurred by a different draw of equally strong measurement noise. Neither version is better, so
# any test that declares a winner is raising a false alarm. Repeat on 200 fresh samples and count the false
# alarms of each test at the 5% level.


# %%
def equal_models_trial(rep: int) -> dict[str, bool]:
    """One repetition: two equally good models, four tests. True means the test (wrongly) found a difference."""
    r = np.random.default_rng(1000 + rep)
    idx = r.choice(len(X_train), 300, replace=False)
    Xs, ys = X_train[idx], y_train[idx]
    version_a, version_b = Xs + r.normal(0, 0.7, Xs.shape), Xs + r.normal(
        0, 0.7, Xs.shape
    )  # two equally noisy copies of the same customers
    acc = (
        lambda X, tr, te: DecisionTreeClassifier(max_depth=4, random_state=0).fit(X[tr], ys[tr]).score(X[te], ys[te])
    )  # noqa: E731
    pairs = lambda splits: np.array([(acc(version_a, tr, te), acc(version_b, tr, te)) for tr, te in splits]).T  # noqa: E731
    fold_a, fold_b = pairs(StratifiedKFold(10, shuffle=True, random_state=rep).split(Xs, ys))
    split_a, split_b = pairs(
        [train_test_split(np.arange(300), test_size=0.2, stratify=ys, random_state=100 * rep + s) for s in range(15)]
    )
    d = np.array(
        [pairs(StratifiedKFold(2, shuffle=True, random_state=10 * rep + q).split(Xs, ys)) for q in range(5)]
    )  # 5 repetitions x 2 models x 2 folds
    d = d[:, 0, :] - d[:, 1, :]
    spread = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1).mean()
    p_52 = 2 * st.t.sf(abs(d[0, 0] / np.sqrt(spread)), 5) if spread > 0 else 1.0
    safe = lambda p: bool(
        np.nan_to_num(p, nan=1.0) < 0.05
    )  # noqa: E731  identical scores in every fold mean "no difference"
    return {
        "paired t over 15 random splits (naive)": safe(compare.paired_t_folds(split_a, split_b)["p"]),
        "paired t over 10 folds (naive)": safe(compare.paired_t_folds(fold_a, fold_b)["p"]),
        "Nadeau-Bengio corrected t (15 random splits)": safe(
            compare.corrected_resampled_t(split_a, split_b, n_train=240, n_test=60)["p"]
        ),
        "5x2cv t-test": safe(p_52),
    }


alarms = pd.DataFrame([equal_models_trial(rep) for rep in range(200)]).mean()
fig, ax = plt.subplots(figsize=(7.6, 2.8))
ax.barh(alarms.index[::-1], alarms.values[::-1], color=[BLUE, BLUE, ORANGE, ORANGE])
ax.axvline(0.05, color=INK, ls="--", lw=1)
ax.text(0.052, -0.45, "5% promised", fontsize=8.5)
viz.label_bars(ax, "{:.0%}")
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title("False alarms when the two models are equally good (200 repetitions)")
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "Which comparison test to trust",
    why="a test of 'is A better than B' is only useful if it stays quiet when A and B are the same. This experiment checks exactly that.",
    good="about 5% false alarms or fewer: the test keeps its promise.",
    bad="well above 5%: the test will regularly 'prove' that the newer, more complex model is better when it is not.",
    here=f"the naive paired t-test raises a false alarm in {alarms.iloc[0]:.0%} of repetitions over random splits and in {alarms.iloc[1]:.0%} over 10 folds, "
    f"against the 5% it promises. The corrected test does so in {alarms.iloc[2]:.0%} and 5x2cv in {alarms.iloc[3]:.0%}. The corrected test errs on the "
    "side of silence, which costs some ability to detect real differences. This project therefore trusts the corrected test and 5x2cv, "
    "and shows the naive one only as a warning.",
    plain="the popular test is a smoke alarm that goes off when someone makes toast. The corrected ones only go off for smoke.",
)

# %%
final_board = pd.DataFrame(
    {
        "today's rule": scorecard(y_test, rule_test, proba=False),
        "logistic regression": scorecard(y_test, p_lr),
        "tuned LightGBM": scorecard(y_test, p_gbm),
        "the true probabilities (ceiling)": scorecard(y_test, p_true_test),
    }
).T
display(final_board.round(4))
lgbm_ahead = bool(
    (
        (duel["p-value"].drop(index="Paired t over 10 folds (naive)") < 0.05)
        & (
            np.array(
                [mc["only_b"] - mc["only_a"], dl["auc_b"] - dl["auc_a"], -corrected["mean_diff"], -five_two["mean_diff"]]
            )
            > 0
        )
    ).any()
)
n_inputs_lr, n_trees = X_train.shape[1] + 1, tuned.named_steps["model"].n_estimators
explain(
    "Occam's razor: the decision",
    why="when two models cannot be told apart on new customers, the simpler one wins: it is easier to explain to the retention desk, "
    "cheaper to run, and has fewer ways to go wrong in production.",
    good="the simple model within the noise of the complex one: choose the simple model.",
    bad="choosing the complex model for a gain no test can confirm, or the simple model when a real and valuable gain is on the table.",
    here=f"on the test customers logistic regression finds {final_board.loc['logistic regression', 'leavers in top 10%']:.1%} leavers in the top 10% and LightGBM "
    f"{final_board.loc['tuned LightGBM', 'leavers in top 10%']:.1%}; the ceiling is {final_board.iloc[3, 0]:.1%} and today's rule {final_board.iloc[0, 0]:.1%}. "
    + f"On the test set, with both models trained on all 30,000 customers, no test finds a difference (McNemar p {mc['p']:.2f}, DeLong p {dl['p']:.2f}, "
    f"bootstrap interval {'excludes' if boot_lo > 0 or boot_hi < 0 else 'includes'} zero). "
    + (
        f"With 9,000 training customers the corrected test (p {corrected['p']:.3f}) and 5x2cv (p {five_two['p']:.3f}) do find one, and it favours "
        "logistic regression: boosting needs more data to catch up"
        + (". " if gap_normal > 0.05 else " (their normality check failed, so those two p-values are approximate). ")
        if min(corrected["p"], five_two["p"]) < 0.05 and five_two["mean_diff"] > 0
        else ""
    )
    + f"No honest test puts LightGBM ahead. Logistic regression is {n_inputs_lr} numbers; the boosted model is {n_trees} trees. The model that goes "
    f"forward is {'tuned LightGBM' if lgbm_ahead else 'logistic regression'}.",
    plain="when the bicycle gets you there as fast as the car, take the bicycle.",
    topics=["Occam's razor"],
)
# %% [markdown]
# ## 9 · Why the model says what it says
#
# The model that goes forward is readable by construction: its weights were shown in chapter 7. The boosted model
# is not, and if it had won it would have had to be explained before anyone acted on it. This chapter opens both
# with the standard tools, and uses the simulator to ask the question real projects cannot: **do the
# explanations match the truth?**

# %%
chapter("9 · Why the model says what it says")
import shap
from sklearn.inspection import permutation_importance

final_model = Pipeline(
    [("prepare", pre), ("model", baseline)]
)  # the chosen model as one object: raw customer table in, probability out
gbm_inputs = F.feature_names(tuned.named_steps["prepare"])
ENGINEERED_FROM = {
    "tickets_per_year": "support_tickets_90d",
    "charge_per_profile": "monthly_charge",
    "hours_per_dollar": "hours_watched_30d",
    "barely_watching": "hours_watched_30d",
    "log_hours": "hours_watched_30d",
    "log_tenure": "tenure_months",
    "new_and_hit": "contract",
}


def source(name: str) -> str:
    """The raw column a model input was built from."""
    name = name.removeprefix("missing: ")
    if name in ENGINEERED_FROM:
        return ENGINEERED_FROM[name]
    return next((c for c in F.ONEHOT if name.startswith(c + "_")), name)


by_source = lambda values, inputs: pd.Series(values, index=inputs).groupby(source).sum()  # noqa: E731
r = np.random.default_rng(SEED)
look = r.choice(len(val), 3000, replace=False)  # customers used to explain the models
val_look, y_look = val[features_raw].iloc[look], y_val[look]

gain_share = by_source(tuned.named_steps["model"].booster_.feature_importance(importance_type="gain"), gbm_inputs)
perm_lr = permutation_importance(final_model, val_look, y_look, scoring="roc_auc", n_repeats=5, random_state=SEED)
perm_gbm = permutation_importance(tuned, val_look, y_look, scoring="roc_auc", n_repeats=5, random_state=SEED)
G_look = tuned.named_steps["prepare"].transform(val_look)
shap_gbm = shap.TreeExplainer(tuned.named_steps["model"]).shap_values(G_look)
shap_gbm = shap_gbm[1] if isinstance(shap_gbm, list) else shap_gbm  # contribution of each input to each customer's log-odds
L_look = pre.transform(val_look)
contrib_lr = (L_look - X_train.mean(axis=0)) * baseline.coef_[
    0
]  # for a linear model the exact contribution is weight x (value - average)
group = (
    lambda matrix, inputs: pd.DataFrame(matrix, columns=inputs).T.groupby(source).sum().T
)  # noqa: E731  add up the inputs built from one column
shap_by_col, lr_by_col = group(shap_gbm, gbm_inputs), group(contrib_lr, names)
planted_look = planted.iloc[i_val].iloc[look]
importance = pd.DataFrame(
    {
        "planted truth": (planted_look - planted_look.mean()).abs().mean(),
        "logistic: contributions": lr_by_col.abs().mean(),
        "LightGBM: SHAP": shap_by_col.abs().mean(),
        "LightGBM: gain": gain_share,
        "logistic: permutation": pd.Series(perm_lr.importances_mean, index=features_raw),
        "LightGBM: permutation": pd.Series(perm_gbm.importances_mean, index=features_raw),
    }
).fillna(0.0)
importance = importance.loc[importance["planted truth"].sort_values(ascending=False).index]
rank = importance.rank(ascending=False).astype(int)
agreement = importance.drop(columns="planted truth").corrwith(importance["planted truth"], method="spearman")
fig, ax = plt.subplots(figsize=(9.2, 6.6))
ax.imshow(rank.to_numpy(), cmap="Blues_r", vmin=1, vmax=24, aspect="auto")
ax.set_yticks(range(len(rank)), [f"{c}  (noise)" if c in sim.NOISE else c for c in rank.index])
ax.set_xticks(range(rank.shape[1]), [c.replace(": ", ":\n") for c in rank.columns], fontsize=8.5)
for i in range(rank.shape[0]):
    for j in range(rank.shape[1]):
        ax.text(j, i, rank.iloc[i, j], ha="center", va="center", fontsize=8, color="white" if rank.iloc[i, j] < 10 else INK)
ax.grid(False)
ax.set_title("Rank of each column: what was planted, and what five explanation methods say")
plt.show()
display(agreement.rename("rank agreement with the planted truth (1 = identical order)").round(2).to_frame())
noise_rank = rank.loc[sim.NOISE].min()
explain(
    "Feature importance from the trees (gain)",
    why="a boosted model keeps track of how much each input improved its splits. It is the cheapest explanation: it comes free with the model.",
    good="the columns known to matter at the top, noise at the bottom.",
    bad="trusting it blindly: it is computed on training data, it favours inputs with many possible cut points, and it shares credit "
    "arbitrarily between correlated inputs.",
    here=f"its ranking agrees with the planted truth at {agreement['LightGBM: gain']:.2f}. The best rank it gives a pure-noise column is "
    f"{noise_rank['LightGBM: gain']} of {len(rank)}.",
    plain="the model's own tally of which columns it used the most.",
    topics=["feature importance"],
)
explain(
    "Permutation importance",
    why="shuffle one column among the customers, so it no longer carries information, and measure how much the score drops. It works for "
    "any model and is measured on customers the model has not seen.",
    good="a large drop for the columns that matter, a drop of zero for noise.",
    bad="reading a small drop as 'unimportant' when the column has a correlated twin: the model simply uses the twin instead.",
    here=f"agreement with the truth: {agreement['logistic: permutation']:.2f} for logistic regression and {agreement['LightGBM: permutation']:.2f} for LightGBM. "
    f"Shuffling `hours_watched_30d` costs logistic regression {importance.loc['hours_watched_30d', 'logistic: permutation']:.3f} of AUC; shuffling a noise column "
    f"costs {importance.loc[sim.NOISE, 'logistic: permutation'].abs().max():.4f}.",
    plain="blindfold the model on one column and see how much worse it does.",
    topics=["permutation importance"],
)

# %%
top_inputs = pd.Series(np.abs(shap_gbm).mean(axis=0), index=gbm_inputs).sort_values().index[-9:]
fig, ax = plt.subplots(figsize=(8.4, 4.4))
jitter = np.random.default_rng(0)
for row, name in enumerate(top_inputs):
    j = gbm_inputs.index(name)
    value = G_look[:, j]
    spread = (value - np.percentile(value, 5)) / (np.percentile(value, 95) - np.percentile(value, 5) + 1e-9)
    sc = ax.scatter(
        shap_gbm[:, j],
        row + jitter.uniform(-0.3, 0.3, len(value)),
        c=np.clip(spread, 0, 1),
        cmap="coolwarm",
        s=4,
        linewidths=0,
        rasterized=True,
    )
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(len(top_inputs)), top_inputs)
ax.set_xlabel("contribution to the log-odds of leaving (SHAP value): left lowers the risk, right raises it")
ax.set_title("SHAP: one dot per customer, coloured by the value of the input (blue low, red high)")
bar = fig.colorbar(sc, ax=ax, shrink=0.6, ticks=[0, 1])
bar.ax.set_yticklabels(["low", "high"])
ax.grid(axis="y", visible=False)
plt.show()
explain(
    "SHAP",
    why="SHAP splits each customer's prediction into one contribution per input, such that the contributions add up exactly to the "
    "prediction. Averaged over customers it gives a global ranking; for one customer it gives the reasons for that score.",
    good="dots whose colour changes cleanly from one side to the other (the input pushes the risk in one direction), in an order that matches the business.",
    bad="red and blue mixed on both sides with no pattern (the input acts through interactions, or the model fitted noise), or reading a "
    "contribution as a cause. SHAP explains the model, not the world.",
    here=f"the ranking by SHAP agrees with the planted truth at {agreement['LightGBM: SHAP']:.2f}, and the exact contributions of the logistic "
    f"regression at {agreement['logistic: contributions']:.2f}. In the chart, few hours watched (blue) sits on the right: watching little raises the risk, as "
    "planted. A monthly contract (red) raises it; long tenure (red) lowers it.",
    plain="for each customer, SHAP hands out the blame: so much of your risk comes from your contract, so much from how little you watch.",
    topics=["SHAP"],
)

# %%
who = int(np.argsort(-final_model.predict_proba(val_look)[:, 1])[5])  # a customer near the top of the contact list
person = val_look.iloc[who]


def reasons(contributions: pd.Series, top: int = 7) -> pd.Series:
    """The largest contributions, labelled with the customer's own values, plus everything else lumped together."""
    order = contributions.abs().sort_values(ascending=False)
    main = contributions[order.index[:top]]
    main.index = [
        (
            f"{c} = {person[c]:.3g}"
            if isinstance(person[c], (int, float, np.integer, np.floating)) and not pd.isna(person[c])
            else f"{c} = {person[c]}"
        )
        for c in main.index
    ]
    return pd.concat([main, pd.Series({"everything else": contributions[order.index[top:]].sum()})])[::-1]


fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
for ax, (title, values) in zip(
    axes,
    (
        ("logistic regression: weight × value", reasons(lr_by_col.iloc[who])),
        ("LightGBM: SHAP values", reasons(shap_by_col.iloc[who])),
    ),
):
    ax.barh(values.index, values.values, color=[ORANGE if v > 0 else BLUE for v in values.values])
    ax.axvline(0, color=INK, lw=1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("push on the log-odds of leaving")
    ax.grid(axis="y", visible=False)
fig.suptitle("Why this customer is on the contact list", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
plt.show()
p_who_lr, p_who_gbm = final_model.predict_proba(val_look.iloc[[who]])[0, 1], tuned.predict_proba(val_look.iloc[[who]])[0, 1]
top_reason, top_reason_gbm = reasons(lr_by_col.iloc[who]).index[-1], reasons(shap_by_col.iloc[who]).index[-1]
explain(
    "Black box and white box; explainable AI",
    why="a white-box model can be read directly: the logistic regression's explanation is its own arithmetic, weight times value. A "
    "black-box model has to be probed from outside with tools such as SHAP. Explainable AI (XAI) is the name for those tools and for the "
    "practice of giving a reason with every prediction that someone will act on.",
    good="the two explanations of the same customer tell the same story, and the story can be said to the customer's face.",
    bad="explanations that contradict each other, or that point at a column the business cannot justify using.",
    here=f"this customer has a predicted probability of leaving of {p_who_lr:.0%} by logistic regression and {p_who_gbm:.0%} by LightGBM "
    f"(true probability {p_true_val[look][who]:.0%}). "
    + (
        f"Both models give the same main reason: {top_reason}. "
        if top_reason == top_reason_gbm
        else f"The main reason is {top_reason} for logistic regression and {top_reason_gbm} for LightGBM. "
    )
    + "The retention agent "
    "sees those reasons next to the name, which also says what to talk about on the call.",
    plain="a white box shows its working, like a sum on paper. A black box only gives the answer, so we need a second tool to "
    "reconstruct the working. Here both arrive at the same explanation.",
    topics=["black box vs. white box", "explainable AI"],
)
# %% [markdown]
# ## 10 · From score to dollars
#
# A model is worth what the decision it improves is worth. This chapter turns the churn score into the KPI the
# retention desk is judged on, **revenue saved**, and introduces the business vocabulary around it. It uses what
# only the simulator knows (who would have left, who can be persuaded, what each customer is worth), so here a
# campaign can be scored exactly, which a real campaign cannot.

# %%
chapter("10 · From score to dollars")
cohort_edges = [0, 3, 6, 12, 24, 48, 200]
cohort_names = ["0-3 months", "4-6", "7-12", "13-24", "25-48", "over 48"]
cohort = pd.cut(train["tenure_months"], cohort_edges, labels=cohort_names)
retention = 1 - train.groupby(cohort, observed=True)["churned"].mean()
channel_val = val["acquisition_channel"].to_numpy()
margin_month = (sim.MARGIN * val["monthly_charge"].clip(upper=train["monthly_charge"].quantile(0.999))).to_numpy()
per_channel = lambda values: pd.Series(values).groupby(channel_val).mean()  # noqa: E731
by_channel = pd.DataFrame(
    {"quarterly churn": per_channel(y_val), "margin per month": per_channel(margin_month), "CAC": pd.Series(sim.CAC)}
)
by_channel["LTV, simple formula"] = (
    by_channel["margin per month"] * 3 / by_channel["quarterly churn"]
)  # average margin x average months of life
by_channel["LTV, customer by customer"] = per_channel(
    margin_month * np.minimum(3 / p_base, 60)
)  # the same formula with each customer's own predicted risk
by_channel["LTV, simulator's truth"] = per_channel(truth["ltv"].to_numpy()[i_val])
by_channel["LTV / CAC"] = by_channel["LTV, customer by customer"] / by_channel["CAC"]
by_channel = by_channel.sort_values("LTV / CAC")
simple_gap = by_channel["LTV, simple formula"] / by_channel["LTV, simulator's truth"] - 1
model_gap = by_channel["LTV, customer by customer"] / by_channel["LTV, simulator's truth"] - 1
fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 3.4))
a.bar(retention.index.astype(str), retention.values, color=BLUE)
viz.label_bars(a, "{:.0%}", horizontal=False)
a.set_ylim(0.6, 1.0)
a.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
a.set_title("Cohort retention: share still subscribed after the quarter", fontsize=10)
a.set_xlabel("time since signing up")
a.grid(axis="x", visible=False)
b.barh(by_channel.index, by_channel["LTV / CAC"], color=[ORANGE if v < 3 else BLUE for v in by_channel["LTV / CAC"]])
b.axvline(3, color=INK, ls="--", lw=1)
b.text(3.15, -0.42, "3: the usual target", fontsize=8.5)
viz.label_bars(b, "{:.1f}")
b.set_title("LTV / CAC by acquisition channel", fontsize=10)
b.grid(axis="y", visible=False)
fig.tight_layout()
plt.show()
display(by_channel.round(2))
explain(
    "The business vocabulary: churn rate, cohort retention, customer lifetime value, LTV/CAC",
    why="these four numbers say whether losing a customer is cheap or expensive, and therefore how much a retention campaign may spend. "
    "Churn rate: the share who cancel in the quarter. Cohort retention: the same seen by signup date, which shows when customers are "
    "lost. Customer lifetime value (CLV, also written LTV): the margin a customer is expected to bring over the rest of the relationship; "
    "a simple estimate is monthly margin times expected months of life, and expected life is 3 months divided by the quarterly churn rate. "
    "LTV/CAC: that value divided by what it cost to acquire the customer.",
    good="retention that rises with tenure, and LTV/CAC above 3: a customer returns several times what it cost to win.",
    bad="LTV/CAC below 1 (each new customer loses money) or retention that never improves (customers are not becoming loyal).",
    here=f"the churn rate is {y_train.mean():.1%} a quarter. Retention is {retention.iloc[0]:.0%} in the first three months and {retention.iloc[-1]:.0%} "
    f"after four years: the first year is where customers are lost. The simple LTV formula is off by {simple_gap.abs().min():.0%} to "
    f"{simple_gap.abs().max():.0%} against the simulator's truth, {'always too low' if (simple_gap < 0).all() else 'in both directions'}: it divides by "
    "the average churn rate, but loyal customers stay far longer than the average suggests, and they are most of the value. Applying the same formula customer by customer, with each "
    f"customer's predicted risk, lands within {model_gap.abs().max():.0%}. With that estimate LTV/CAC goes from {by_channel['LTV / CAC'].iloc[0]:.1f} "
    f"({by_channel.index[0]}) to {by_channel['LTV / CAC'].iloc[-1]:.1f} ({by_channel.index[-1]}): "
    + (
        "every channel is above the usual target of 3."
        if by_channel["LTV / CAC"].min() > 3
        else "not every channel reaches the usual target of 3."
    ),
    plain="a customer is worth a few hundred dollars of future margin. That is the prize when a leaver is kept, and the reason two free "
    "months can be a good deal.",
    topics=["churn rate", "cohort retention", "customer lifetime value", "LTV to CAC ratio"],
)

# %%
show_source(policy.contact_value, "What one contact is worth (src/policy.py)")

# %%
t_test = truth.iloc[i_test].reset_index(drop=True)
value = policy.contact_value(
    t_test, y_test
)  # expected net dollars of contacting each test customer, from the simulator's truth
offer = sim.OFFER_MONTHS * t_test["charge_true"].to_numpy()
avg_save, avg_accept = (
    truth["persuadable"].iloc[i_train].mean(),
    truth["accepts_anyway"].iloc[i_train].mean(),
)  # what past campaigns would have taught
expected_value = (
    p_lr * avg_save * (t_test["value_if_saved"].to_numpy() - offer) - (1 - p_lr) * avg_accept * offer - sim.CONTACT_COST
)
true_expected = (
    p_true_test * t_test["persuadable"] * (t_test["value_if_saved"] - offer)
    - (1 - p_true_test) * t_test["accepts_anyway"] * offer
    - sim.CONTACT_COST
).to_numpy()
sizes = np.arange(0, 3001, 50)
flagged_test = rule_test == 1
curves_money = {
    "contact at random": sizes * value.mean(),
    "today's rule": np.minimum(sizes, flagged_test.sum()) * value[flagged_test].mean(),
    "churn score (logistic regression)": policy.policy_curve(p_lr, value, sizes),
    "score × customer value": policy.policy_curve(expected_value, value, sizes),
    "ceiling: true risk, true persuadability": policy.policy_curve(true_expected, value, sizes),
}
fig, ax = plt.subplots(figsize=(8.4, 4.0))
for (name, curve), colour, style in zip(curves_money.items(), (GREY, AMBER, BLUE, GREEN, INK), ("-", "-", "-", "-", "--")):
    ax.plot(sizes, curve, color=colour, ls=style, label=name)
ax.axvline(k_budget, color=GREY, ls=":", lw=1)
ax.text(k_budget + 25, ax.get_ylim()[0] * 0.92, "budget: 1,000 contacts", fontsize=8.5)
ax.axhline(0, color=INK, lw=0.8)
ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
ax.set_title("Net dollars per quarter, per 10,000 customers, by number of customers contacted")
ax.set_xlabel("customers contacted, in the order each policy chooses them")
ax.legend(fontsize=8.5)
plt.show()
at_budget = {name: float(curve[sizes == k_budget][0]) for name, curve in curves_money.items()}
peak = {name: (int(sizes[np.argmax(curve)]), float(curve.max())) for name, curve in curves_money.items()}
money_gap = lambda y, v, s, f: policy.policy_curve(s, v, [k_budget])[0] - k_budget * v[f == 1].mean()  # noqa: E731
gap_lo, gap_hi, _ = stats.bootstrap_ci(money_gap, y_test, value, p_lr, rule_test, n_boot=1000, seed=SEED)
explain(
    "Revenue saved, by policy and by budget",
    why="this is the chart the retention manager decides with. Each line is a way of choosing whom to call; the height is the money left "
    "after paying for the campaign. It also answers a question no accuracy metric can: how many customers is it worth calling at all?",
    good="a line above zero that rises and then flattens or falls: there is a best campaign size, and the budget should not exceed it.",
    bad="a line below zero (the campaign destroys value), or a campaign sized beyond the peak (the last calls cost more than they save).",
    here=f"with the budget of {k_budget:,} contacts, calling at random loses ${-at_budget['contact at random']:,.0f} and today's rule loses "
    f"${-at_budget[chr(116) + 'oday' + chr(39) + 's rule']:,.0f}: most of the people it calls were staying and many take the free months. The churn score earns "
    f"${at_budget['churn score (logistic regression)']:,.0f}, a swing of ${at_budget['churn score (logistic regression)'] - at_budget[chr(116) + 'oday' + chr(39) + 's rule']:,.0f} "
    f"against today's rule (95% interval ${gap_lo:,.0f} to ${gap_hi:,.0f}). Its line peaks at {peak['churn score (logistic regression)'][0]:,} contacts; "
    f"by 2,000 contacts it has fallen to ${float(curves_money['churn score (logistic regression)'][sizes == 2000][0]):,.0f}. Ranking by score × customer value "
    f"earns ${at_budget['score × customer value']:,.0f} at the budget. The dashed ceiling, ${at_budget['ceiling: true risk, true persuadability']:,.0f}, is what could "
    "be earned by also knowing who can be persuaded: the gap to it is the subject of the incrementality project.",
    plain="today's campaign gives free months mostly to people who were never leaving, and loses money. Aiming the same number of calls "
    "with the model turns it into a campaign that pays for itself.",
    topics=["revenue saved"],
)


# %%
def breakdown(chosen: np.ndarray) -> pd.Series:
    """Where the money of a campaign goes, for the customers it contacts."""
    t, y = t_test[chosen], y_test[chosen]
    saved = y * t["persuadable"]
    return pd.Series(
        {
            "margin kept from leavers who stay": float((saved * t["value_if_saved"]).sum()),
            "free months to leavers who stay": -float((saved * offer[chosen]).sum()),
            "free months to customers who were staying": -float(((1 - y) * t["accepts_anyway"] * offer[chosen]).sum()),
            "agent time": -sim.CONTACT_COST * int(chosen.sum()),
        }
    )


chosen_model = np.zeros(len(y_test), dtype=bool)
chosen_model[np.argsort(-p_lr, kind="stable")[:k_budget]] = True
rule_scale = k_budget / flagged_test.sum()  # the desk can only call 1,000 of the customers the rule flags
parts = pd.DataFrame({"today's rule": breakdown(flagged_test) * rule_scale, "churn score": breakdown(chosen_model)})
parts.loc["net"] = parts.sum()
fig, ax = plt.subplots(figsize=(8.4, 3.2))
parts.iloc[::-1].plot.barh(ax=ax, color=[AMBER, BLUE], width=0.75)
ax.axvline(0, color=INK, lw=0.8)
ax.xaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
ax.set_title("Where the money goes: 1,000 contacts under each policy")
ax.grid(axis="y", visible=False)
plt.show()
cost_model = -parts["churn score"].iloc[1:4].sum()
saved_customers = float((y_test[chosen_model] * t_test["persuadable"][chosen_model]).sum())
explain(
    "Retention cost",
    why="revenue saved is a net figure. Breaking it into what is kept and what is spent shows where a campaign leaks money, and what "
    "to change first.",
    good="margin kept several times larger than the cost, with little spent on customers who were staying.",
    bad="most of the cost going to customers who were never leaving: the targeting, not the offer, is the problem.",
    here=f"with the churn score, 1,000 contacts keep about {saved_customers:.0f} customers and ${parts.loc['margin kept from leavers who stay', 'churn score']:,.0f} of "
    f"margin, for a retention cost of ${cost_model:,.0f} (${cost_model / saved_customers:,.0f} per customer kept). Today's rule keeps "
    f"${parts.iloc[0, 0]:,.0f} of margin and spends ${-parts.iloc[2, 0]:,.0f} on free months for customers who were staying, against "
    f"${-parts.iloc[2, 1]:,.0f} for the score.",
    plain="the campaign's biggest expense is not the phone calls. It is the free months handed to people who would have paid anyway.",
    topics=["retention cost"],
)

# %%
scenarios = {
    "agent time per contact: $2 … $8": [dict(contact_cost=2.0), dict(contact_cost=8.0)],
    "free months offered: 1 … 3": [dict(offer_months=1), dict(offer_months=3)],
    "share of leavers who can be persuaded: ×0.5 … ×1.5": [dict(save_scale=0.5), dict(save_scale=1.5)],
    "value of a customer kept: ×0.5 … ×1.5": [dict(value_scale=0.5), dict(value_scale=1.5)],
}
net_at = lambda v: (
    policy.policy_curve(p_lr, v, [k_budget])[0],
    k_budget * v[flagged_test].mean(),
)  # noqa: E731  (model, rule)
tornado = pd.DataFrame(
    {
        name: [net_at(policy.contact_value(t_test, y_test, **kw)) for kw in (low, high)]
        for name, (low, high) in scenarios.items()
    }
).T
tornado.columns = ["low", "high"]
base_model, base_rule = net_at(value)
fig, ax = plt.subplots(figsize=(8.4, 3.0))
for i, (name, row) in enumerate(tornado.iterrows()):
    ax.plot([row["low"][0], row["high"][0]], [i + 0.14, i + 0.14], color=BLUE, lw=7, solid_capstyle="butt")
    ax.plot([row["low"][1], row["high"][1]], [i - 0.14, i - 0.14], color=AMBER, lw=7, solid_capstyle="butt")
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(range(len(tornado)), tornado.index)
ax.xaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
ax.set_title("Sensitivity: net dollars of 1,000 contacts when one assumption changes")
ax.legend(
    handles=[plt.Line2D([], [], color=BLUE, lw=6), plt.Line2D([], [], color=AMBER, lw=6)],
    labels=["churn score", "today's rule"],
    fontsize=8.5,
)
ax.grid(axis="y", visible=False)
plt.show()
model_always_ahead = all(row[c][0] > row[c][1] for _, row in tornado.iterrows() for c in ("low", "high"))
model_loses = [
    name.split(":")[0] + (" at the low end" if row["low"][0] < 0 else " at the high end")
    for name, row in tornado.iterrows()
    if min(row["low"][0], row["high"][0]) < 0
]
explain(
    "Sensitivity analysis",
    why="the dollar figures rest on four assumptions nobody knows exactly. A sensitivity analysis moves each one across a plausible range "
    "and checks whether the decision survives.",
    good="the conclusion (use the score, not the rule) holds across the whole range of every assumption.",
    bad="a conclusion that flips when one assumption moves a little: then that assumption must be measured before deciding.",
    here=f"the churn score beats today's rule in {'every' if model_always_ahead else 'not every'} scenario. "
    + (
        f"The score's campaign itself loses money in these cases: {'; '.join(model_loses)}. "
        if model_loses
        else "The score's campaign stays profitable in all of them. "
    )
    + "The assumption that matters most is the widest blue bar: how many leavers an offer can really persuade. That number can only "
    "come from an experiment with a control group that is not contacted.",
    plain="we do not know exactly how persuasive the offer is or what a call costs. Whatever the answer within reason, the model's list "
    "is the better list.",
)

# %% [markdown]
# ## 11 · Risks and what to watch in production
#
# The model was built on one quarter. Before it runs every quarter, three questions: does it hold on customers
# from another quarter, does it treat groups of customers differently, and what would tell us it has stopped working?

# %%
chapter("11 · Risks and what to watch in production")
fresh, fresh_truth, _ = sim.simulate(
    n=10_000, seed=SEED + 1
)  # a new quarter: new customers, and each city's local effect has been redrawn
p_fresh, y_fresh = final_model.predict_proba(fresh[features_raw])[:, 1], fresh["churned"].to_numpy()
holds = pd.DataFrame(
    {
        "test customers (same quarter)": scorecard(y_test, p_lr)
        | {"predicted churn": p_lr.mean(), "actual churn": y_test.mean()},
        "a new quarter": scorecard(y_fresh, p_fresh) | {"predicted churn": p_fresh.mean(), "actual churn": y_fresh.mean()},
    }
).T
display(holds.round(3))
age_band = pd.cut(test["age"], [17, 29, 44, 59, 90], labels=["18-29", "30-44", "45-59", "60 and over"]).to_numpy()
fair = pd.DataFrame(
    {
        "customers": pd.Series(age_band).value_counts(),
        "share who leave": pd.Series(y_test).groupby(age_band).mean(),
        "share contacted": pd.Series(chosen_model).groupby(age_band).mean(),
        "of leavers, share contacted": pd.Series(chosen_model[y_test == 1]).groupby(age_band[y_test == 1]).mean(),
    }
).sort_index()
display(fair.round(3))
watch = pd.DataFrame(
    [
        (
            "Inputs drift",
            "compare this quarter's distribution of each input with the training quarter",
            "a top-5 input shifts noticeably (population stability index above 0.2)",
        ),
        (
            "Score drift",
            "share of customers above the contact threshold",
            "the share moves by more than a fifth without a business reason",
        ),
        (
            "Calibration",
            "predicted against actual churn, by decile, on customers NOT contacted",
            "predicted and actual differ by more than 3 points in any decile",
        ),
        (
            "Value",
            "revenue saved against a small random group that is deliberately not contacted",
            "the contacted group does not beat the hold-out group",
        ),
    ],
    columns=["what to watch", "how", "alarm"],
)
guide(watch)
explain(
    "Risks, monitoring and limits",
    why="a model that scored well once can decay silently: the customers change, the business changes its prices, or the campaign "
    "itself changes who leaves. The checks have to be decided before deployment, not after the first bad quarter.",
    good="scores on a new quarter close to the test scores, predicted churn close to actual, and no group systematically passed over.",
    bad="a drop on new data, predictions that drift away from reality, or a group whose leavers are reached far less often than others'.",
    here=f"on a new quarter the model finds {holds.iloc[1, 0]:.1%} leavers in the top 10% against {holds.iloc[0, 0]:.1%} on the test customers, and predicts "
    f"{holds.loc['a new quarter', 'predicted churn']:.1%} churn where {holds.loc['a new quarter', 'actual churn']:.1%} happened. By age, the share of leavers "
    f"reached goes from {fair['of leavers, share contacted'].min():.0%} ({fair['of leavers, share contacted'].idxmin()}) to "
    f"{fair['of leavers, share contacted'].max():.0%} ({fair['of leavers, share contacted'].idxmax()}); age is an input, and the business should "
    "decide whether it wants it to be. Three limits remain. The model finds who is likely to leave, not who can be persuaded to stay; "
    f"the ceiling in chapter 10 shows that knowing the second is worth ${at_budget['ceiling: true risk, true persuadability'] - at_budget['churn score (logistic regression)']:,.0f} "
    "more per 10,000 customers. Once customers are contacted their outcome no longer says what the model predicted, so a random hold-out "
    "group is needed to keep measuring. And all of this is simulated data: the method transfers, the numbers do not.",
    plain="a model is like a map: it was right when it was drawn. Someone has to keep checking it against the road.",
)
# %% [markdown]
# ## 12 · Glossary: every term, as it was used here
#
# Each term below was applied in this notebook. The last column says where.

# %%
chapter("12 · Glossary: every term, as it was used here")
cover("applied glossary")
where = covered()
glossary = pd.DataFrame(
    [
        {"term": en, "what it meant in this project": MEANING[en], "chapter": where.get(en, "NOT COVERED").split(" · ")[0]}
        for _, en, _ in TOPICS
    ]
)
guide(glossary.sort_values("term", key=lambda s: s.str.lower()))
not_covered = [en for _, en, _ in TOPICS if en not in where]
print(f"{len(TOPICS)} terms, {len(TOPICS) - len(not_covered)} demonstrated in this notebook")

# %% [markdown]
# ## 13 · Decision and insights: what to do on Monday
#
# The retention desk does not need a model, it needs a list and a reason next to each name. The chosen logistic
# regression produces the list. For the desk, the same idea is also written as a short calculator on eight
# columns in their natural units, which an agent can read and which runs in the browser on this page.

# %%
chapter("13 · Decision and insights: what to do on Monday")


def calculator_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Eleven readable terms on raw columns: the model as a scorecard."""
    hours = df["hours_watched_30d"].clip(0.5, 400)
    return pd.DataFrame(
        {
            "monthly contract": (df["contract"] == "Monthly").astype(float),
            "log of tenure in months": np.log(df["tenure_months"]),
            "log of hours watched": np.log(hours),
            "watches over 3 hours": (hours > 3).astype(float),
            "change in hours, %": 100 * df["hours_change_pct"].fillna(0.0),
            "days since last login": df["days_since_last_login"].clip(upper=30).astype(float),
            "support tickets": df["support_tickets_90d"].astype(float),
            "failed payments": df["payment_failures_6m"].clip(upper=3).astype(float),
            "price increase, %": df["price_increase_pct"].astype(float),
            "price increase × Basic plan": df["price_increase_pct"] * (df["plan"] == "Basic"),
            "kids profile": df["has_kids_profile"].astype(float),
        }
    )


calc_model = LogisticRegression(C=10, max_iter=5000).fit(calculator_inputs(train), y_train)
p_calc = calc_model.predict_proba(calculator_inputs(test))[:, 1]
calc_terms = pd.Series(calc_model.coef_[0], index=calculator_inputs(train).columns)
calc_board = pd.DataFrame(
    {"calculator (11 terms)": scorecard(y_test, p_calc), "full logistic regression (50 inputs)": scorecard(y_test, p_lr)}
).T
display(calc_terms.round(3).rename("points (log-odds) per unit").to_frame())
display(calc_board.round(3))
calc_money = float(policy.policy_curve(p_calc, value, [k_budget])[0])
lift_vs_rule = (
    final_board.loc["logistic regression", "leavers in top 10%"] / final_board.loc["today's rule", "leavers in top 10%"]
)
say(f"""
**What the analysis supports, in order of confidence**

1. **Stop choosing customers with today's rule.** With {k_budget:,} contacts per 10,000 customers it loses
   ${-at_budget["today's rule"]:,.0f} a quarter, because {1 - final_board.loc["today's rule", "leavers in top 10%"]:.0%} of the customers it
   calls were staying and many of them take the free months.
2. **Contact the top 10% by the churn score.** {final_board.loc["logistic regression", "leavers in top 10%"]:.0%} of them were leaving
   ({lift_vs_rule:.1f} times the rule's {final_board.loc["today's rule", "leavers in top 10%"]:.0%}; the ceiling is
   {final_board.iloc[3, 0]:.0%}). The campaign earns ${at_budget['churn score (logistic regression)']:,.0f} a quarter per 10,000 customers:
   a swing of ${at_budget['churn score (logistic regression)'] - at_budget["today's rule"]:,.0f}, with a 95% interval from ${gap_lo:,.0f} to ${gap_hi:,.0f}.
3. **Use logistic regression, not boosting.** On the test customers no test separates the two (McNemar p {mc['p']:.2f}, DeLong p
   {dl['p']:.2f}), and the simpler model can be read. Stacking five models added {abs(combos.loc['stacking', 'ROC AUC'] - combos.iloc[0]['ROC AUC']):.4f} of AUC.
4. **Do not enlarge the campaign.** Revenue saved peaks at about {peak['churn score (logistic regression)'][0]:,} contacts; at 2,000 it is down to
   ${float(curves_money['churn score (logistic regression)'][sizes == 2000][0]):,.0f}.
5. **Rank by score × customer value when the systems allow it:** ${at_budget['score × customer value']:,.0f} against
   ${at_budget['churn score (logistic regression)']:,.0f} for the same {k_budget:,} contacts.
6. **Hold out a random 5% of the list, uncontacted.** It is the only way to keep measuring the model once the campaign changes who
   leaves, and the only way to learn who can be persuaded, which is worth up to
   ${at_budget['ceiling: true risk, true persuadability'] - at_budget['churn score (logistic regression)']:,.0f} more.
7. **Give agents the calculator.** Eleven terms find {calc_board.iloc[0, 0]:.0%} leavers in the top 10% against {calc_board.iloc[1, 0]:.0%}
   for the full model, and earn ${calc_money:,.0f}.

**What was tried and discarded, and why:** the leaked invoice column (it does not exist on the day of scoring); 19 other models
(none beat logistic regression by more than chance); stacking and blending (no gain); a larger campaign (it loses money);
accuracy as the metric (85% for a model that contacts nobody).
""")

# %% [markdown]
# ## 14 · Tests
#
# The claims above are pinned by tests. They run inside the notebook when the site is built; if one fails, the
# page is not published.


# %%
def test_the_simulator_is_reproducible_and_15_percent_cancel():
    again = sim.simulate(n=3000)[0]
    assert again.equals(sim.simulate(n=3000)[0])
    assert abs(y_all.mean() - sim.CHURN_RATE) < 0.005


def test_the_three_parts_do_not_overlap_and_keep_the_churn_rate():
    assert not (set(i_train) & set(i_val)) and not (set(i_train) & set(i_test)) and not (set(i_val) & set(i_test))
    assert max(abs(y.mean() - y_all.mean()) for y in (y_train, y_val, y_test)) < 0.001


def test_the_leaked_column_is_not_a_model_input():
    assert sim.LEAK not in features_raw and not any(sim.LEAK in n for n in names)
    assert solo[sim.LEAK] > 0.9 > solo.drop(sim.LEAK).max()


def test_preparation_learns_from_training_customers_only():
    clipper = pre.named_steps["columns"].named_transformers_["num"].named_steps["clip"]
    engineered = F.add_features(train[features_raw])[F.NUMERIC + F.ENGINEERED].to_numpy(dtype=float)
    assert np.allclose(clipper.high_, np.nanquantile(engineered, 0.999, axis=0))


def test_effect_sizes_on_hand_cases():
    assert stats.cramers_v(np.array([[50, 0], [0, 50]])) > 0.97  # perfect association
    assert (
        abs(stats.cohen_d(np.array([2.0, 4.0, 6.0]), np.array([1.0, 3.0, 5.0])) - 0.5) < 1e-9
    )  # one unit apart, pooled sd 2
    ratio, _, _, risk = stats.odds_ratio(np.array([[20, 80], [10, 90]]))
    assert abs(ratio - 2.25) < 1e-9 and abs(risk - 2.0) < 1e-9


def test_welch_and_student_match_scipy():
    r = np.random.default_rng(0)
    a, b = r.normal(0, 1, 50), r.normal(0.3, 2, 80)
    assert abs(stats.two_means(a, b, equal_var=False).p - st.ttest_ind(a, b, equal_var=False).pvalue) < 1e-12
    assert abs(stats.two_means(a, b, equal_var=True).statistic - st.ttest_ind(a, b).statistic) < 1e-12


def test_top_hit_rate_shares_out_ties():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    assert top_hit_rate(y, np.arange(10)[::-1].astype(float), share=0.2) == 0.5  # the two highest scores hold one leaver
    assert abs(top_hit_rate(y, np.zeros(10), share=0.2) - 0.2) < 1e-12  # all tied: the base rate


def test_mcnemar_and_delong_on_known_cases():
    y = np.array([1] * 10 + [0] * 10)
    a, b = y.copy(), y.copy()
    b[:6] = 0  # model b is wrong on six cases where a is right
    out = compare.mcnemar(y, a, b)
    assert (out["only_a"], out["only_b"]) == (6, 0) and abs(out["p"] - 2 * 0.5**6) < 1e-12
    r = np.random.default_rng(1)
    labels = y.repeat(10)
    good, coin = r.normal(size=200) + 1.5 * labels, r.normal(size=200)  # an informative score against pure noise
    forward, backward = compare.delong(labels, good, coin), compare.delong(labels, coin, good)
    assert (
        abs(forward["auc_a"] - roc_auc_score(labels, good)) < 1e-9
        and abs(forward["auc_b"] - roc_auc_score(labels, coin)) < 1e-9
    )
    assert forward["p"] < 0.001 and abs(forward["statistic"] + backward["statistic"]) < 1e-9


def test_the_corrected_t_test_is_more_cautious_than_the_naive_one():
    assert corrected["p"] > naive["p"] and alarms.iloc[0] > 0.10 > alarms.iloc[2]


def test_policy_curve_on_a_hand_case():
    assert list(policy.policy_curve(np.array([0.9, 0.1, 0.5]), np.array([10.0, -4.0, 3.0]), [0, 1, 2, 3])) == [
        0.0,
        10.0,
        13.0,
        9.0,
    ]


def test_the_model_beats_the_rule_and_stays_under_the_ceiling():
    hits = final_board["leavers in top 10%"]
    assert (
        hits["today's rule"] < 0.30 < 0.50 < hits["logistic regression"] <= hits["the true probabilities (ceiling)"] + 0.01
    )
    assert gap_lo > 0  # the dollar gap to today's rule excludes zero
    assert at_budget["today's rule"] < 0 < at_budget["churn score (logistic regression)"]


def test_no_test_set_evidence_that_boosting_beats_logistic_regression():
    assert mc["p"] > 0.05 and dl["p"] > 0.05 and boot_lo < 0 < boot_hi
    assert not lgbm_ahead


def test_explanations_recover_the_planted_truth():
    assert agreement["LightGBM: SHAP"] > 0.8 and agreement["logistic: contributions"] > 0.8
    assert (embedded[noise_inputs] == 0).all()  # the L1 penalty drops every pure-noise input


def test_every_topic_of_the_contract_is_demonstrated():
    assert not_covered == [] and len(TOPICS) == 124 and len(zoo) == 21


def test_the_summary_at_the_top_matches_the_results():
    hits = final_board["leavers in top 10%"]
    assert (
        f"{hits['logistic regression']:.0%}",
        f"{hits[chr(116) + 'oday' + chr(39) + 's rule']:.0%}",
        f"{lift_vs_rule:.1f}",
    ) == ("58%", "23%", "2.5")
    assert (
        f"{-at_budget[chr(116) + 'oday' + chr(39) + 's rule']:,.0f}",
        f"{at_budget['churn score (logistic regression)']:,.0f}",
    ) == ("6,996", "4,151")
    assert peak["churn score (logistic regression)"][0] == 1300


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"


# %% tags=["export"]
def thin(x: np.ndarray, y: np.ndarray, points: int = 60) -> tuple[list, list]:
    keep = np.unique(np.linspace(0, len(x) - 1, points).astype(int))
    return np.round(x[keep], 4).tolist(), np.round(y[keep], 4).tolist()


def curves_for(p: np.ndarray) -> dict:
    fpr, tpr, _ = roc_curve(y_test, p)
    prec, rec, _ = precision_recall_curve(y_test, p)
    return {"roc": thin(fpr, tpr), "pr": thin(rec[::-1], prec[::-1])}


order_lr = np.argsort(-p_lr, kind="stable")
hits_so_far = np.concatenate([[0], np.cumsum(y_test[order_lr])])
results = {
    "customers": int(len(raw)),
    "churn": float(y_all.mean()),
    "split": [int(len(train)), int(len(val)), int(len(test))],
    "inputs": int(X_train.shape[1]),
    "leak": {
        "alone": float(solo[sim.LEAK]),
        "best_honest": float(solo.drop(sim.LEAK).max()),
        **{k: float(v) for k, v in leak_auc.items()},
    },
    "validation": {k: float(v) for k, v in floor_ceiling["leavers in top 10%"].items()},
    "league": [
        {"model": m, "family": r_["family"], "hit": float(r_["leavers in top 10%"]), "auc": float(r_["ROC AUC"])}
        for m, r_ in league[::-1].iterrows()
    ],
    "test": final_board.round(4).to_dict("index"),
    "ks": float(ks.statistic),
    "duel": {k: float(v) for k, v in duel["p-value"].items()},
    "bootstrap": [float(boot_lo), float(boot_hi)],
    "false_alarms": {k: float(v) for k, v in alarms.items()},
    "agreement": {k: float(v) for k, v in agreement.items()},
    "money": {
        "sizes": sizes.tolist(),
        "curves": {k: np.round(v, 0).tolist() for k, v in curves_money.items()},
        "at_budget": at_budget,
        "peak": {k: list(v) for k, v in peak.items()},
        "gap": [float(gap_lo), float(gap_hi)],
        "precision": [float(hits_so_far[k] / k) if k else None for k in sizes],
        "recall": [float(hits_so_far[k] / y_test.sum()) for k in sizes],
    },
    "breakdown": parts.round(0).to_dict(),
    "growth": {
        "marks": marks,
        "curves": {k: np.round(v, 4).tolist() for k, v in growth.items()},
        "stump": float(stump_auc),
        "deep": float(deep_auc),
    },
    "test_curves": {
        "logistic regression": curves_for(p_lr),
        "tuned LightGBM": curves_for(p_gbm),
        "true probabilities (ceiling)": curves_for(p_true_test),
        "rule": [
            float(1 - recall_score(y_test, rule_test, pos_label=0)),
            float(recall_score(y_test, rule_test)),
            float(precision_score(y_test, rule_test)),
        ],
    },
    "deciles": {
        "logistic regression": dec_lr.round(4).to_dict("list"),
        "tuned LightGBM": dec_gbm.round(4).to_dict("list"),
        "today's rule": dec_rule.round(4).to_dict("list"),
    },
    "bias_variance": {"depth": tree_depths, **decomposition.round(5).to_dict("list")},
    "calculator": {
        "intercept": float(calc_model.intercept_[0]),
        "terms": {k: float(v) for k, v in calc_terms.items()},
        "hit": float(calc_board.iloc[0, 0]),
        "auc": float(calc_board.iloc[0, 1]),
        "money": calc_money,
    },
    "tuning": {
        "grid": float(searches["grid search (12 fixed combinations)"].max()),
        "random": float(searches["random search (12 random draws)"].max()),
        "optuna": float(study.best_value),
    },
    "stacking_gain": float(combos.loc["stacking", "ROC AUC"] - combos.iloc[0]["ROC AUC"]),
    "new_quarter": holds.round(4).to_dict("index"),
    "covered": covered(),
    "where": story.where(),
    "models": int(len(zoo)),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml01_retention.results.json").write_text(json.dumps(results))
libs_used = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "catboost", "optuna", "shap", "interpret"]
print(
    f"Python {platform.python_version()} | "
    + " | ".join(f"{name} {version(name)}" for name in libs_used)
    + f" | ran in {time.time() - T0:.0f} s"
)
