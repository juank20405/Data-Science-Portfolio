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
# # Property valuation: which homes are underpriced, and what they return
#
# **Question.** A fund buys homes to rent them out. Two thousand are for sale in the city today and it has money for
# a hundred. Which ones are priced below what they are worth, and what return should it expect from them?
#
# **How this notebook is written.** It is a story in 13 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# The project is also a tour of regression: 16 models, the tests that check a regression's assumptions and the
# metrics of the trade are each applied to the same question, compared, and kept or discarded with a stated reason.
# Chapter 12 is a glossary of all 82 terms, defined by what they did here.
#
# All data is simulated. The simulator is part of the project, so the fair value of every home is known and every
# method can be checked against it. Nothing comes from an employer or a client.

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
import statsmodels.api as sm
from scipy import stats as st

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p03_valuation)
from mlkit import compare, diagnostics, distribution, outliers, stats, story  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p03_valuation.data_gen import simulate as sim  # noqa: E402
from p03_valuation.src import features as F  # noqa: E402
from p03_valuation.src import finance, gd  # noqa: E402
from p03_valuation.src import models as M  # noqa: E402
from p03_valuation.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.width", 160, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
verdict = lambda p: "evidence of a difference" if p < 0.05 else "no evidence of a difference"  # noqa: E731
# names used as keys of the result tables
RULE, RULE_BASE, TODAY, TURN_COLUMNS = (
    "Appraiser's rule",
    "Appraiser's rule (baseline)",
    "today's rule",
    "the two 'after the turn' columns",
)

# %% [markdown]
# ## 1 · Executive summary
#
# - **Problem.** A fund has money for 100 of the 2,000 homes for sale. Today it picks the ones with the lowest price per
#   square foot for their neighbourhood. That rule misses a home's sale price by 13.2% on average, and the homes it
#   believes are 42% underpriced are truly 6% underpriced.
# - **Decision.** Value every listing with a gradient-boosted model (CatBoost) and buy the 100 with the highest expected
#   net present value. Keep a linear regression beside it to explain each valuation, bid on about 76% of the discount
#   the model shows, and retrain every month: a model left as it was at the market's peak approves 72% of the listings
#   when 37% deserve it.
# - **Impact.** On sales the model had never seen it misses the price by 7.7%, where a perfect valuer would miss by 7.0%.
#   Its hundred picks create \$5.5 million of net present value, against \$2.2 million with today's rule, \$5.9 million
#   with perfect knowledge and a loss of \$1.2 million buying at random.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **The decision.** Each quarter the fund's acquisitions desk looks at the homes for sale and bids on the ones it
# believes are priced below their value. It holds each home for five years, rents it out, and sells it.
#
# **The KPI.** *Net present value* of the homes bought: everything they will pay (rent, then the resale), discounted
# at the 7% a year the fund must earn, minus what they cost today. A purchase with a positive NPV beats the fund's
# required return; one with a negative NPV destroys value even if it "makes money".
#
# **What each kind of error costs.** A valuation can be wrong in two directions, and the two do not cost the same.

# %%
chapter("2 · Business understanding")
costs = pd.DataFrame(
    {
        "what happens": [
            "The model values a home above its true value, the fund thinks it is a bargain and buys",
            "The model values a home below its true value, the fund thinks it is expensive and passes",
            "The model is right and the home is a bargain: the fund buys",
        ],
        "what it costs or earns": [
            "The fund overpays. The loss is the whole gap, for five years, plus 9% in costs of buying and selling",
            "A missed opportunity. Nothing is lost in cash; the money goes to the next home on the list",
            "The gap between value and price, kept as profit",
        ],
        "which error it is": ["overvaluation (the dangerous one)", "undervaluation (the cheap one)", "no error"],
    }
)
guide(costs)
explain(
    "The plan of work",
    why="a valuation project fails more often by answering the wrong question than by using the wrong model. Writing the "
    "decision, the money measure and the cost of each error first keeps the next eleven chapters pointed at the same target.",
    good="a question a person could act on tomorrow, one number that says whether the action paid off, and a known price for each mistake.",
    bad="'predict house prices as accurately as possible': no decision, no money, no way to say when the model is good enough.",
    here="the question is which of 2,000 listings to buy, the measure is the net present value of the hundred chosen, and the "
    "expensive mistake is overvaluing. The chapters follow CRISP-DM: business (2), data (3 and 4), tests (5), preparation (6), "
    "models (7), evaluation (8 and 9), money (10), deployment risks (11).",
    plain="before measuring anything we write down what we are deciding, how we will know it worked, and which mistake hurts most.",
    topics=["CRISP-DM"],
)

# %% [markdown]
# ## 3 · The data: a simulator with a known truth
#
# Real sales records show the price that was paid and never the value the home "should" have had. A simulator can
# show both. This one builds a city of 40 neighbourhoods, gives every home a fair value from a formula, and then
# lets buyers and sellers negotiate around it. The formula is printed below: it is the answer key that the models
# will be checked against, and they never see it.

# %%
chapter("3 · The data: a simulator with a known truth")
market = sim.simulate()
sales, truth, listings, listings_truth, hoods = (
    market.sales,
    market.truth,
    market.listings,
    market.listings_truth,
    market.hoods,
)
print(
    f"{len(sales):,} sales in {sales['neighbourhood'].nunique()} neighbourhoods over {sim.MONTHS} months; {len(listings):,} homes for sale today"
)
guide(pd.DataFrame({"column": list(sim.DICTIONARY), "what it holds": list(sim.DICTIONARY.values())}))

# %%
show_source(sim._log_value, "The answer key: how the simulator builds the fair value of a home")

# %%
parts = truth.filter(like="part: ").rename(columns=lambda c: c[6:]).drop(columns="base")
spread = pd.DataFrame(
    {"low": np.exp(parts.quantile(0.05) - parts.median()) - 1, "high": np.exp(parts.quantile(0.95) - parts.median()) - 1}
)
spread = spread.assign(width=spread["high"] - spread["low"]).sort_values("width")
fig, ax = plt.subplots(figsize=(8.8, 4.8))
ax.barh(spread.index, spread["width"], left=spread["low"], color=BLUE)
ax.axvline(0, color=INK, lw=0.8)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
ax.set_xlabel("effect on value, from a low home (5th percentile) to a high one (95th), against the typical home")
ax.set_title("What moves the value of a home, by construction", loc="left")
plt.show()
noise_typical = float(np.exp(truth["noise_sd"].median()) - 1)
explain(
    "A simulator instead of a download",
    why="with real sales nobody can say whether a home was a bargain or the model was wrong. Here the fair value is recorded, "
    "so each method in the notebook can be scored against the truth, including the ones that fail.",
    good="a simulator whose rules are written down, start from a fixed seed, and include the flaws of real data.",
    bad="clean data with straight-line effects: every method looks good on it and nothing is learned.",
    here=f"the seed is {SEED}, so every run builds the same city. The widest lever is {spread.index[-1]} "
    f"({spread['width'].iloc[-1]:.0%} between a low and a high home), followed by {spread.index[-2]} ({spread['width'].iloc[-2]:.0%}). "
    f"On top of the value, negotiation moves a typical sale by about {noise_typical:.0%} either way: no model can predict that "
    "part, and it sets the best error any model can reach.",
    plain="we built the city ourselves, so we know what every home is really worth and can check who guesses it best.",
    topics=["seed", "reproducibility"],
)

# %% [markdown]
# ## 4 · First look at the data (EDA)
#
# Before any model: what do the numbers look like, what is broken, and what will the models have to cope with?
# One rule comes first. A fifth of the sales is set aside now and not looked at again until chapter 8, so that
# nothing learned in this chapter can leak into the final exam.

# %%
chapter("4 · First look at the data (EDA)")
from sklearn.model_selection import train_test_split

rest, test_idx = train_test_split(sales.index, test_size=0.20, random_state=SEED)
train_idx, valid_idx = train_test_split(rest, test_size=0.25, random_state=SEED)
train, valid, test = sales.loc[train_idx], sales.loc[valid_idx], sales.loc[test_idx]
print(
    f"train {len(train):,} sales (to learn) · validation {len(valid):,} (to choose between models) · test {len(test):,} (opened once, in chapter 8)"
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
shown = train["sale_price"].clip(upper=train["sale_price"].quantile(0.995))
axes[0].hist(shown / 1e3, bins=70, color=BLUE)
axes[0].set_xlabel("sale price, thousands of dollars"), axes[0].set_title("Prices: a long tail to the right", loc="left")
axes[1].hist(np.log(train["sale_price"]), bins=70, color=GREEN)
axes[1].set_xlabel("logarithm of the sale price"), axes[1].set_title(
    "Their logarithm: close to a bell, plus a few strays", loc="left"
)
plt.show()
skew_raw, skew_log = float(st.skew(shown)), float(st.skew(np.log(shown)))
explain(
    "Prices are skewed; their logarithm is not",
    why="most models and tests behave best when the target is roughly symmetric. With prices, an error of 50,000 dollars is huge "
    "on a small flat and trivial on a mansion; on the log scale an error is a percentage, which is how people think about prices.",
    good="skewness near 0 (a symmetric shape) after the transformation.",
    bad="a skewness above 1: a few expensive homes would dominate the fit and the error measures.",
    here=f"skewness is {skew_raw:.2f} for prices and {skew_log:.2f} for their logarithm (top 0.5% left out). From here on the "
    "models learn the log of the price and answer in dollars. The strays at both ends of the second chart are looked at next; once they are out, chapter 5 "
    "measures the shape of the logarithm again.",
    plain="house prices are lopsided, with a few very expensive ones. Taking logs evens them out, so we model percentages instead of dollars.",
    topics=["EDA"],
)

# %% [markdown]
# ### Sales that cannot be right
#
# A registry is typed by people. Some prices carry a zero too many, some areas are in the wrong unit. Three classical
# tests look for values that do not belong with the rest. All three assume the clean values are roughly normal, so
# they are applied to the **log of the price per square foot inside one neighbourhood**, where that is reasonable.
# The simulator knows which rows it corrupted, so each test can be scored.

# %%
ppsf = np.log(train["sale_price"] / train["living_area"])
grubbs_flags, rosner_flags, dixon_flags, dixon_examined, example = [], [], [], [], None
for hood, x in ppsf.groupby(train["neighbourhood"]):
    g = outliers.grubbs(x.to_numpy())
    grubbs_flags += [x.index[g["index"]]] if g["outlier"] else []
    rosner_flags += list(x.index[outliers.rosner_esd(x.to_numpy(), max_outliers=10)["index"]])
dixon_limit = {n: outliers.dixon_critical(n, draws=100_000, seed=SEED) for n in range(5, 11)}
for (hood, month), x in ppsf.groupby([train["neighbourhood"], train["sale_month"]]):
    if 5 <= len(x) <= 10:  # Dixon's Q is a test for a handful of values: one neighbourhood in one month
        dixon_examined += list(x.index)
        q = outliers.dixon_q(x.to_numpy())
        if q["Q"] > dixon_limit[len(x)]:
            dixon_flags.append((x - q["value"]).abs().idxmin())
            if example is None or q["Q"] > example[1]["Q"]:
                example = (x, q, hood, month)
medians = F.price_per_sqft(train)
rule_flags = list(train.index[~F.plausible(train, medians)])
planted = truth.loc[train.index, "entry_error"] != "none"
luxury = (truth.loc[train.index, "luxury"] == 1) & ~planted


def score_flags(name: str, flags: list, examined=None) -> dict:
    pool = planted if examined is None else planted.loc[examined]
    hit = int(planted.loc[flags].sum())
    return {
        "method": name,
        "sales examined": len(pool),
        "flagged": len(flags),
        "planted errors among them": int(pool.sum()),
        "errors found": hit,
        "luxury homes flagged": int(luxury.loc[flags].sum()),
        "ordinary sales flagged": len(flags) - hit - int(luxury.loc[flags].sum()),
    }


found = pd.DataFrame(
    [
        score_flags("Grubbs (one value per neighbourhood)", grubbs_flags),
        score_flags("Rosner ESD (up to 10 per neighbourhood)", rosner_flags),
        score_flags("Dixon's Q (neighbourhood-months of 5 to 10 sales)", dixon_flags, dixon_examined),
        score_flags("Domain rule: over 4x or under 1/4 of the neighbourhood's median", rule_flags),
    ]
).set_index("method")
guide(found.reset_index())
big_hood = train["neighbourhood"].value_counts().index[0]
clean_big = ppsf[(train["neighbourhood"] == big_hood) & ~train.index.isin(rule_flags)]
normal_p = float(st.shapiro(clean_big.sample(min(len(clean_big), 500), random_state=SEED)).pvalue)
tails = float(st.kurtosis(clean_big))  # 0 for a normal curve; above it, more extreme values than a normal curve has

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
in_big = ppsf[train["neighbourhood"] == big_hood]
axes[0].hist(np.exp(in_big), bins=np.geomspace(np.exp(in_big.min()) * 0.9, np.exp(in_big.max()) * 1.1, 60), color=GREY)
for idx in [i for i in rosner_flags if i in in_big.index]:
    axes[0].axvline(np.exp(in_big[idx]), color=ORANGE, lw=1.4)
axes[0].set_xscale("log"), axes[0].set_xlabel("price per square foot, dollars (log scale)")
axes[0].set_title(f"{big_hood}: flagged by Rosner's ESD (orange)", loc="left")
ex, exq = example[0], example[1]
axes[1].scatter(
    np.exp(ex), np.zeros(len(ex)), s=70, color=[ORANGE if abs(v - exq["value"]) < 1e-12 else BLUE for v in ex], zorder=3
)
axes[1].set_yticks([]), axes[1].set_xlabel("price per square foot, dollars")
axes[1].set_title(f"Dixon's Q: {len(ex)} sales of {example[2]}, month {example[3]} (Q = {exq['Q']:.2f})", loc="left")
plt.show()

explain(
    "Grubbs' test",
    why="it answers the narrowest question: is the single most extreme value of this group too far from the mean, measured in "
    "standard deviations, to be one of the group?",
    good="a statistic G above its critical value for a value that also looks impossible when a person checks it.",
    bad="using it on skewed data (everything in the tail looks like an outlier), or expecting it to find more than one: it tests "
    "one value, and two errors in the same group can hide each other by inflating the standard deviation.",
    here=f"Assumptions: {'✓' if normal_p > 0.05 else '✗'} log price per square foot inside a neighbourhood is normal once the impossible "
    f"values are out (Shapiro-Wilk on {big_hood}: p {stats.fmt_p(normal_p)}, excess kurtosis {tails:.1f}"
    + (
        ")."
        if normal_p > 0.05
        else "; the tails are heavier than a normal curve's, so all three tests will also flag some real sales)."
    )
    + f" Result: run once in each of the {train['neighbourhood'].nunique()} "
    f"neighbourhoods it flags {len(grubbs_flags)} sales, and {found.iloc[0]['errors found']} of them are planted errors. But "
    f"{int(planted.sum())} errors were planted: one test per group cannot find them all.",
    plain="it checks whether the oddest value in a group is too odd. It can only ever point at one.",
    topics=["Grubbs' test"],
)
explain(
    "Rosner's ESD test",
    why="real files hold several bad values per group. Rosner's test removes the most extreme value, recomputes the mean and the "
    "spread without it, tests the next one, and repeats up to a number chosen in advance.",
    good="flags that match what a person would call impossible, and few ordinary sales among them.",
    bad="many ordinary values flagged: a sign the data are not normal and the tail is being mistaken for errors.",
    here=f"allowed up to 10 per neighbourhood, it flags {len(rosner_flags)} sales: {found.iloc[1]['errors found']} of the {int(planted.sum())} planted "
    f"errors, {found.iloc[1]['luxury homes flagged']} luxury homes and {found.iloc[1]['ordinary sales flagged']} ordinary sales. The luxury homes are "
    "the lesson: they are extreme and they are real. A test finds what is unusual, not what is wrong.",
    plain="the same idea as Grubbs, repeated: take out the oddest value, look again, and stop when nothing odd is left.",
    topics=["Rosner's ESD test"],
)
explain(
    "Dixon's Q",
    why="with five to ten values a standard deviation means little. Dixon's Q only compares the gap between the extreme value and "
    "its nearest neighbour with the whole range of the group.",
    good="a Q above the critical value for its group size. The critical values used here were obtained by simulating normal "
    f"groups, which is how such tables are built (for 8 values: {dixon_limit[8]:.3f}).",
    bad="using it on large groups, where it has no power, or twice on the same group.",
    here=f"applied to the {len(set(zip(train.loc[dixon_examined, 'neighbourhood'], train.loc[dixon_examined, 'sale_month']))):,} neighbourhood-months that hold "
    f"5 to 10 sales, it flags {len(dixon_flags)} values; {found.iloc[2]['errors found']} of the {found.iloc[2]['planted errors among them']} planted errors "
    f"in those groups are among them. The other {found.iloc[2]['flagged'] - found.iloc[2]['errors found']} flags are real sales: at a 5% level, "
    "about one clean group in twenty raises a flag by chance.",
    plain="for a handful of numbers: if one sits far from the rest compared with how spread out they all are, question it.",
    topics=["Dixon's Q"],
)
explain(
    "What is removed, and what stays",
    why="a statistical test says a value is unusual. Only knowledge of the business says whether it is wrong.",
    good="a removal rule a person can defend, fitted on training data only, that takes out errors and leaves rare but real homes.",
    bad="deleting everything a test flags (the luxury homes would go, and with them the model's knowledge of that market), or "
    "deleting nothing (a price ten times too high pulls a squared-error model far more than a thousand ordinary sales).",
    here=f"the rule kept is the plain one: a sale is dropped from training when its price per square foot is more than 4 times, or less "
    f"than a quarter of, its neighbourhood's median. It removes {len(rule_flags)} sales: {found.iloc[3]['errors found']} of the {int(planted.sum())} planted errors, "
    f"{found.iloc[3]['luxury homes flagged']} luxury homes and {found.iloc[3]['ordinary sales flagged']} ordinary sales. The medians come from training sales, "
    "and the same rule screens validation, test and the listings.",
    plain="a typing error lands ten times off, a mansion does not. A simple 'four times the local price' rule separates the two.",
)
ok_train, ok_valid, ok_test = (F.plausible(d, medians) for d in (train, valid, test))
X_train, y_train = train[ok_train].drop(columns="sale_price"), train.loc[ok_train, "sale_price"]
X_valid, y_valid = valid[ok_valid].drop(columns="sale_price"), valid.loc[ok_valid, "sale_price"]
X_test, y_test = test[ok_test].drop(columns="sale_price"), test.loc[ok_test, "sale_price"]
fair_valid, fair_test = truth.loc[X_valid.index, "fair_value"], truth.loc[X_test.index, "fair_value"]

# %% [markdown]
# ### A market that turned
#
# Sales are spread over three years. If prices moved during that time, a model that ignores the date will be
# wrong in a systematic way.

# %%
by_month = (train[ok_train]["sale_price"] / train[ok_train]["living_area"]).groupby(train[ok_train]["sale_month"]).median()
fig, ax = plt.subplots(figsize=(8.8, 3.6))
ax.plot(
    by_month.index,
    by_month / by_month.iloc[0] - 1,
    color=BLUE,
    marker="o",
    ms=3.5,
    label="median price per square foot in the sales",
)
ax.plot(
    market.index.index,
    np.exp(market.index - market.index.iloc[0]) - 1,
    color=GREY,
    ls="--",
    label="the market index the simulator used",
)
ax.axvline(sim.BREAK + 0.5, color=ORANGE, lw=1.2)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
ax.set_xlabel("month of sale"), ax.set_title("Prices rose for two years, then fell", loc="left"), ax.legend(frameon=False)
plt.show()
peak_month = int(by_month.rolling(3, center=True).mean().idxmax())
start, top, end = by_month.iloc[:3].mean(), by_month.loc[sim.BREAK - 2 : sim.BREAK].mean(), by_month.iloc[-3:].mean()
rise, fall = float(top / start - 1), float(end / top - 1)
explain(
    "A structural break, seen before it is tested",
    why="a model assumes the rules that produced the past still hold. When the market changes regime, sales from before the change "
    "describe a world that no longer exists.",
    good="a flat or steadily moving line: one set of rules fits all the sales.",
    bad="a visible turn, as here. A single straight trend through it would overvalue everything sold after the turn.",
    here=f"comparing three-month averages, the median price per square foot rose {rise:.0%} from the first quarter to months "
    f"{sim.BREAK - 2}-{sim.BREAK} and moved {fall:+.0%} from there to the last quarter; the smoothed peak is at month {peak_month}. The models get the month of sale and a 'months since the turn' column. Whether the "
    "turn is more than noise is tested formally in chapter 8 (the Chow test).",
    plain="prices climbed for two years and then started falling. A model has to know which side of that turn a sale is on.",
)

# %% [markdown]
# ### What goes with price, and what goes with each other

# %%
look = F.add_features(train[ok_train]).assign(sale_price=train.loc[ok_train, "sale_price"])
pairs = {
    "living_area": "living area",
    "age": "age",
    "distance_km": "distance to the centre",
    "school_rating": "school rating",
    "condition": "condition",
    "listing_photos": "photos in the listing",
}
corr = pd.concat(
    {
        label: distribution.correlations(look[col], look["sale_price"]).set_index("coefficient")["value"]
        for col, label in pairs.items()
    },
    axis=1,
).T
guide(corr.round(3).rename_axis("price against").reset_index())
c_area = distribution.correlations(look["living_area"], look["sale_price"]).set_index("coefficient")

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.7))
some = look.sample(2500, random_state=SEED)
axes[0].scatter(some["living_area"], some["sale_price"] / 1e3, s=5, alpha=0.35, color=BLUE)
axes[0].set_xlabel("living area, square feet"), axes[0].set_ylabel("price, thousands of dollars")
axes[0].set_title("Price against area: rising, but bending", loc="left")
age_bins = look.groupby(
    pd.cut(look["age"], [0, 5, 10, 20, 30, 40, 50, 60, 75, 90, 120], include_lowest=True), observed=True
)
by_age = age_bins["sale_price"].median() / age_bins["living_area"].median()
axes[1].plot([f"{int(i.left)}-{int(i.right)}" for i in by_age.index], by_age, marker="o", color=GREEN)
axes[1].set_xlabel("age of the home, years"), axes[1].set_ylabel("median price per square foot, dollars")
axes[1].set_title("Price against age: down, then up again", loc="left"), axes[1].tick_params(axis="x", labelsize=7.5)
plt.show()
explain(
    "Pearson, Spearman and Kendall",
    why="a correlation coefficient compresses a scatter plot into one number. The three most used ones answer different questions, "
    "and the gaps between them say something about the shape of the relation.",
    good="for a relation that only rises: all three clearly above zero, with Spearman above Pearson when the rise is curved. "
    "As a guide for the size of an effect: 0.1 is small, 0.3 medium, 0.5 large.",
    bad="reading a coefficient near zero as 'no relation'. All three only see relations that go one way.",
    here=f"price against living area: Pearson {c_area.loc['Pearson r', 'value']:.2f}, Spearman {c_area.loc['Spearman rho', 'value']:.2f}, "
    f"Kendall {c_area.loc['Kendall tau', 'value']:.2f} (all with p < 0.001: with {len(look):,} sales almost anything is significant, so the size is what "
    f"matters). Kendall's value means that of any two homes, the larger one is the dearer one in {(1 + c_area.loc['Kendall tau', 'value']) / 2:.0%} of the pairs. "
    f"Age shows the trap: its Pearson is only {corr.loc['age', 'Pearson r']:.2f}, yet the right-hand chart shows a clear U. The photos column, "
    f"which means nothing by construction, scores {corr.loc['photos in the listing', 'Pearson r']:.2f}.",
    plain="three ways to ask 'do these two things move together?'. Bigger homes cost more, almost always. Age matters too, but in a "
    "U shape that a single number cannot show.",
    topics=["Pearson correlation", "Spearman correlation", "Kendall's tau"],
)

# %%
size_cols = ["living_area", "bedrooms", "bathrooms", "rooms_total", "lot_size", "garage"]
cmat = look[size_cols].corr()
fig, ax = plt.subplots(figsize=(5.4, 4.2))
im = ax.imshow(cmat, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(size_cols)), size_cols, rotation=35, ha="right"), ax.set_yticks(range(len(size_cols)), size_cols)
for i in range(len(size_cols)):
    for j in range(len(size_cols)):
        ax.text(
            j,
            i,
            f"{cmat.iloc[i, j] + 0.0:.2f}".replace("-0.00", "0.00"),
            ha="center",
            va="center",
            fontsize=8,
            color="white" if cmat.iloc[i, j] > 0.6 else INK,
        )
ax.set_title("Columns that describe size repeat each other", loc="left"), ax.grid(False)
plt.show()
gaps = train.isna().mean()[lambda s: s > 0]
explain(
    "Multicollinearity",
    why="when two columns carry the same information, a linear model cannot decide how to split the credit between them. "
    "Its predictions stay fine; its individual weights become unstable and can even take the wrong sign.",
    good="correlations between features below about 0.7.",
    bad="pairs above 0.9: the weights of those columns should not be read one by one.",
    here=f"rooms and living area correlate at {cmat.loc['rooms_total', 'living_area']:.2f}, bedrooms and rooms at {cmat.loc['rooms_total', 'bedrooms']:.2f}, "
    f"bathrooms and living area at {cmat.loc['bathrooms', 'living_area']:.2f}. Chapter 8 measures the damage with the VIF and chapter 7 shows two "
    f"cures, Ridge and Lasso. Gaps were also found: {', '.join(f'{c} is empty in {v:.0%} of sales' for c, v in gaps.items())} "
    "(lot size is empty for condos by nature); chapter 6 deals with them.",
    plain="bedrooms, bathrooms and total rooms are mostly different ways of saying 'big house'. Ask a model how much one bedroom "
    "is worth and it struggles, because bedrooms never change alone.",
    topics=["multicollinearity"],
)

# %% [markdown]
# ## 5 · Is it normal? Is it equally spread? Statistical tests
#
# Three questions that come before modelling, each with its family of tests:
#
# 1. **Do prices follow a normal curve?** Many methods assume it, and the answer decides whether to model prices or their logarithm.
# 2. **Is the spread of prices the same in two groups?** Here: before and after the market turned.
# 3. **Is an average different from a reference figure?** Here: the price per square foot an old investment memo assumed.
#
# Every test is reported the same way: the assumptions it needs and whether they hold, its statistic and p-value, an
# effect size that says how large the departure is, and what it means for the fund.

# %%
chapter("5 · Is it normal? Is it equally spread? Statistical tests")
log_price = np.log(y_train)
norm_raw, norm_log = distribution.normality(y_train, seed=SEED), distribution.normality(log_price, seed=SEED)
normal_table = norm_raw[["test", "what it looks at"]].assign(
    **{
        "statistic, price": norm_raw["statistic"],
        "p, price": norm_raw["p"].map(stats.fmt_p),
        "statistic, log price": norm_log["statistic"],
        "p, log price": norm_log["p"].map(stats.fmt_p),
    }
)
guide(normal_table)

sizes, reject = [30, 100, 300, 1000, 3000, 10000], {"Shapiro-Wilk": [], "D'Agostino-Pearson": [], "Lilliefors": []}
rng = np.random.default_rng(SEED)
for n in sizes:
    draws = [rng.choice(log_price.to_numpy(), n, replace=False) for _ in range(150)]
    reject["Shapiro-Wilk"].append(np.mean([st.shapiro(d).pvalue < 0.05 for d in draws]) if n <= 5000 else np.nan)
    reject["D'Agostino-Pearson"].append(np.mean([st.normaltest(d).pvalue < 0.05 for d in draws]))
    reject["Lilliefors"].append(np.mean([distribution.lilliefors(d)[1] < 0.05 for d in draws[:60]]))

fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5))
for ax, values, colour, title in (
    (axes[0], y_train, BLUE, "Q-Q plot of prices"),
    (axes[1], log_price, GREEN, "Q-Q plot of log prices"),
):
    (osm, osr), (slope, inter, _) = st.probplot(values.sample(3000, random_state=SEED))
    ax.scatter(osm, osr, s=4, color=colour, alpha=0.5), ax.plot(osm, slope * osm + inter, color=INK, lw=1)
    ax.set_title(title, loc="left"), ax.set_xlabel("where a normal curve would put each value"), ax.set_yticks([])
for (name, values), colour in zip(reject.items(), (BLUE, ORANGE, GREEN)):
    axes[2].plot(sizes, values, marker="o", color=colour, label=name)
axes[2].axhline(0.05, color=GREY, ls="--", lw=1), axes[2].set_xscale("log"), axes[2].set_ylim(-0.03, 1.03)
axes[2].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[2].set_xlabel("sales in the sample"), axes[2].set_title(
    "Log prices: how often normality is rejected", loc="left"
), axes[2].legend(frameon=False, fontsize=7.5)
plt.show()

skew_p, kurt_p, skew_l, kurt_l = (
    norm_raw.attrs["skew"],
    norm_raw.attrs["kurtosis"],
    norm_log.attrs["skew"],
    norm_log.attrs["kurtosis"],
)
row = lambda table, name: table.set_index("test").loc[name]  # noqa: E731
says = lambda p: "rejects normality" if p < 0.05 else "finds no evidence against normality"  # noqa: E731
plain_ks = st.kstest((log_price - log_price.mean()) / log_price.std(), "norm").pvalue  # the uncorrected test
shape_note = (
    f"Effect size: skewness {skew_p:.2f} and excess kurtosis {kurt_p:.1f} for prices, {skew_l:.2f} and {kurt_l:.2f} for log prices "
    "(0 and 0 for a normal curve)."
)
sw_r, sw_l = row(norm_raw, "Shapiro-Wilk"), row(norm_log, "Shapiro-Wilk")
ks_r, ks_l = row(norm_raw, "Kolmogorov-Smirnov / Lilliefors"), row(norm_log, "Kolmogorov-Smirnov / Lilliefors")
ad_r, ad_l = row(norm_raw, "Anderson-Darling"), row(norm_log, "Anderson-Darling")
jb_r, jb_l, dp_r, dp_l = (
    row(norm_raw, "Jarque-Bera"),
    row(norm_log, "Jarque-Bera"),
    row(norm_raw, "D'Agostino-Pearson"),
    row(norm_log, "D'Agostino-Pearson"),
)
rejecting_log = [t for t, p in zip(norm_log["test"], norm_log["p"]) if p < 0.05]
explain(
    "Shapiro-Wilk",
    why="it measures how close the Q-Q plot is to a straight line: if values are normal, sorting them and plotting them against "
    "the positions a normal curve predicts gives a line. It is the most sensitive of the five on small samples.",
    good="a statistic W close to 1 and a p-value above 0.05: no evidence against normality.",
    bad="a small p-value together with a visibly bent Q-Q plot. On large samples the p-value alone is not enough: it becomes tiny "
    "for departures nobody would care about.",
    here=f"Assumptions: ✓ independent sales. ✓ at most 5,000 values (a random sample of 5,000 is used, the limit up to which its p-value is "
    f"calibrated). Result: W = {sw_r['statistic']:.3f} for prices (p {stats.fmt_p(sw_r['p'])}): it {says(sw_r['p'])}. W = {sw_l['statistic']:.4f} for log "
    f"prices (p {stats.fmt_p(sw_l['p'])}): it {says(sw_l['p'])}. {shape_note} For the fund: prices are far from a bell curve and their logarithm is "
    "very close to one, so the models will work on the log.",
    plain="line the values up against where a bell curve says they should be. Prices bend away from the line; their logs follow it.",
    topics=["Shapiro-Wilk"],
)
explain(
    "Kolmogorov-Smirnov with the Lilliefors correction",
    why="it looks at the largest vertical gap between the data's cumulative curve and a normal one. The plain test assumes the mean "
    "and the spread of that normal curve were known in advance; when they are estimated from the same data, the gap is "
    "flattered and the plain test rejects too rarely. Lilliefors corrects the p-value for that.",
    good="a largest gap of one or two hundredths and a p-value above 0.05.",
    bad="using the plain Kolmogorov-Smirnov p-value with an estimated mean and spread: it is too generous.",
    here=f"Assumptions: ✓ independent sales. ✓ mean and spread estimated from the sample, so the Lilliefors version is the one to read. "
    f"Result: largest gap {ks_r['statistic']:.3f} for prices (p {stats.fmt_p(ks_r['p'])}) and {ks_l['statistic']:.4f} for log prices "
    f"(Lilliefors p {stats.fmt_p(ks_l['p'])}; the uncorrected test would have said p {stats.fmt_p(plain_ks)}): it {says(ks_l['p'])} of log prices. "
    f"Effect size: the gap itself. At its widest the two curves differ by {ks_r['statistic']:.1%} of the sales for prices and {ks_l['statistic']:.1%} for log prices. "
    "For the fund: the same conclusion as Shapiro-Wilk, reached by a different road.",
    plain="draw the running total of the data and of a bell curve and measure the biggest gap between the two lines.",
    topics=["Kolmogorov-Smirnov / Lilliefors (normality)"],
)
explain(
    "Anderson-Darling",
    why="the Kolmogorov-Smirnov gap is usually found in the middle of the distribution. Anderson-Darling adds up the gaps along the "
    "whole curve and weights the tails more, which is where expensive homes and bad valuations live.",
    good="a small statistic (below about 0.75 at the 5% level) and a p-value above 0.05.",
    bad="a large statistic driven by one tail: the middle may be fine while the extremes are not.",
    here=f"Assumptions: ✓ independent sales. Result: A² = {ad_r['statistic']:,.0f} for prices (p {stats.fmt_p(ad_r['p'])}) and {ad_l['statistic']:.2f} for "
    f"log prices (p {stats.fmt_p(ad_l['p'])}): it {says(ad_l['p'])} of log prices. {shape_note} For the fund: "
    + (
        "on the log scale even the tails behave, so a valuation range built on a normal curve is a reasonable start."
        if ad_l["p"] >= 0.05
        else "even on the log scale the tails misbehave, so a valuation range built on a normal curve would mislead at the extremes."
    ),
    plain="the same comparison with a bell curve, paying extra attention to the very cheap and the very expensive homes.",
    topics=["Anderson-Darling"],
)
explain(
    "Jarque-Bera and D'Agostino-Pearson",
    why="both reduce normality to two numbers: skewness (is one tail longer?) and kurtosis (are the tails heavier or lighter than a "
    "bell's?). Jarque-Bera uses them raw and is only reliable on large samples; D'Agostino-Pearson corrects them so the test also "
    "works on small ones.",
    good="skewness and excess kurtosis near 0, and p-values above 0.05.",
    bad="|skewness| above 1 or excess kurtosis above 3: a normal curve is a poor description.",
    here=f"Assumptions: ✓ independent sales. ✓ a large sample ({len(y_train):,}) for Jarque-Bera. Result: Jarque-Bera = {jb_r['statistic']:,.0f} for "
    f"prices and {jb_l['statistic']:.1f} for log prices (p {stats.fmt_p(jb_l['p'])}); D'Agostino-Pearson = {dp_r['statistic']:,.0f} and {dp_l['statistic']:.1f} "
    f"(p {stats.fmt_p(dp_l['p'])}). {shape_note} For the fund: both tests {'reject' if max(jb_l['p'], dp_l['p']) < 0.05 else 'do not agree on rejecting'} normality "
    f"of log prices, on the strength of a skewness of {skew_l:.2f} and an excess kurtosis of {kurt_l:.2f}. Those are departures no chart would show. "
    "The next card explains why a test can be this sure about something this small.",
    plain="two questions about the shape: is it lopsided, and are extreme values more or less common than in a bell curve? For prices, "
    "clearly yes. For log prices, by a hair.",
    topics=["Jarque-Bera", "D'Agostino-Pearson"],
)
dp_rate = reject["D'Agostino-Pearson"]
explain(
    "Significant is not the same as large",
    why=f"the five tests do not agree about log prices: {len(rejecting_log)} of 5 reject normality ({', '.join(rejecting_log) or 'none'}), while the "
    "Q-Q plot is a straight line. A test measures whether a departure exists; with thousands of sales it detects departures too small to matter.",
    good="judging normality by the Q-Q plot and the effect sizes, and using the p-value only to rule out chance.",
    bad="a rule such as 'p below 0.05, so the data are not normal, so the method cannot be used'.",
    here=f"samples of log prices were drawn at different sizes (right-hand chart). With 100 sales D'Agostino-Pearson rejects normality in "
    f"{dp_rate[1]:.0%} of the samples, which is the 5% of false alarms any test gives; with 1,000 in {dp_rate[3]:.0%}; with 10,000 in {dp_rate[5]:.0%}. "
    "Same data, same shape: only the sample size changed.",
    plain="with enough data a test will find a flaw in anything. The question is whether the flaw is big enough to care about, and a "
    "chart answers that better than a p-value.",
)

# %% [markdown]
# ### Is the spread the same before and after the market turned?
#
# If prices scatter more in a falling market, valuations made today deserve a wider range than the historical
# error suggests. Four tests compare the spread of two groups. Two of them assume normal data, and a simulation
# shows what that assumption is worth.

# %%
ppsf_clean = np.log(y_train / X_train["living_area"])
before, after = ppsf_clean[X_train["sale_month"] <= sim.BREAK], ppsf_clean[X_train["sale_month"] > sim.BREAK]
spread_tests = distribution.equal_variances({"before the turn": before.to_numpy(), "after the turn": after.to_numpy()})
guide(spread_tests.assign(p=spread_tests["p"].map(stats.fmt_p)).round(3))
sd_before, sd_after = spread_tests.attrs["sd"]["before the turn"], spread_tests.attrs["sd"]["after the turn"]
ppsf_shape = distribution.normality(ppsf_clean, seed=SEED)
ppsf_normal = bool(row(ppsf_shape, "Shapiro-Wilk")["p"] >= 0.05)

# the truth check: two samples from the SAME population have equal variance by construction, so every rejection is a false alarm
pool_normal, pool_real = rng.normal(size=200_000), ((ppsf_clean - ppsf_clean.mean()) / ppsf_clean.std()).to_numpy()
pool_skewed = np.exp(0.6 * pool_real)  # the same values back on a price-like, skewed scale
alarms = {}
for label, pool in (
    ("normal data", pool_normal),
    ("log price per sq ft (our data)", pool_real),
    ("price-like data (skewed)", pool_skewed),
):
    hits = np.zeros(4)
    for _ in range(1500):
        a, b = rng.choice(pool, 150), rng.choice(pool, 150)
        hits += [
            st.levene(a, b, center="mean").pvalue < 0.05,
            st.levene(a, b, center="median").pvalue < 0.05,
            st.bartlett(a, b).pvalue < 0.05,
            distribution.f_two_variances(a, b)[1] < 0.05,
        ]
    alarms[label] = hits / 1500
alarms = pd.DataFrame(alarms, index=["Levene", "Brown-Forsythe", "Bartlett", "F of two variances"])

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
bins = np.linspace(ppsf_clean.quantile(0.002), ppsf_clean.quantile(0.998), 60)
axes[0].hist(before, bins=bins, density=True, alpha=0.6, color=BLUE, label=f"before the turn (sd {sd_before:.3f})")
axes[0].hist(after, bins=bins, density=True, alpha=0.6, color=ORANGE, label=f"after the turn (sd {sd_after:.3f})")
axes[0].set_xlabel("log of price per square foot"), axes[0].set_yticks([]), axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("The spread of prices, before and after", loc="left")
alarms.plot.bar(ax=axes[1], color=[GREY, BLUE, ORANGE], width=0.8)
axes[1].axhline(0.05, color=INK, ls="--", lw=1), axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[1].set_title("False alarms when the two spreads are truly equal", loc="left"), axes[1].tick_params(
    axis="x", rotation=0, labelsize=8
)
axes[1].legend(frameon=False, fontsize=7.5)
plt.show()

t_of = lambda name: spread_tests.set_index("test").loc[name]  # noqa: E731
ratio_note = f"Effect size: the standard deviation is {sd_before:.3f} before and {sd_after:.3f} after, a variance ratio of {sd_after**2 / sd_before**2:.2f} (1 means equal)."
ours, skewed = "log price per sq ft (our data)", "price-like data (skewed)"
changed = (
    "the spread of prices did widen after the turn, but by little"
    if t_of("Brown-Forsythe")["p"] < 0.05
    else "no sign that prices became more scattered after the turn"
)
explain(
    "Levene's test",
    why="it turns a question about spread into a question about means: for each sale, take its distance to its group's mean, then "
    "compare the average distance of the two groups with an ordinary analysis of variance.",
    good="a p-value above 0.05, or a small p-value with a variance ratio close to 1 (real but irrelevant).",
    bad="a small p-value with a variance ratio above about 1.5: the groups need different error bars.",
    here=f"Assumptions: ✓ independent sales. ✓ tolerates data that are not exactly normal: in the simulation it raises {alarms.loc['Levene', ours]:.0%} false "
    f"alarms on data shaped like ours, against the 5% it promises, and {alarms.loc['Levene', skewed]:.0%} on skewed data. Result: W = {t_of('Levene')['statistic']:.2f}, "
    f"p {stats.fmt_p(t_of('Levene')['p'])}. {ratio_note} For the fund: {changed}.",
    plain="measure how far each sale sits from its group's average, and ask whether one group sits further out than the other.",
    topics=["Levene's test"],
)
explain(
    "Brown-Forsythe",
    why="the same test with distances to the median instead of the mean. A median does not move when a few extreme prices are "
    "added, so the test stays honest with skewed data.",
    good="the same reading as Levene. When the two disagree, this is the one to trust.",
    bad="none specific: it is the default choice for real data.",
    here=f"Assumptions: ✓ independent sales. ✓ no normality needed ({alarms.loc['Brown-Forsythe', skewed]:.0%} false alarms even on skewed data). "
    f"Result: W = {t_of('Brown-Forsythe')['statistic']:.2f}, p {stats.fmt_p(t_of('Brown-Forsythe')['p'])}. {ratio_note} For the fund: {changed}. "
    f"A variance ratio of {sd_after**2 / sd_before**2:.2f} widens a typical valuation range by {sd_after / sd_before - 1:.0%}.",
    plain="Levene's test with a sturdier yardstick.",
    topics=["Brown-Forsythe"],
)
explain(
    "Bartlett's test and the F test of two variances",
    why="they are the textbook tests: the F test divides one variance by the other, Bartlett extends the idea to several groups. "
    "Both are exact when the data are normal, and that is the catch.",
    good="normal data. Then they are the most powerful tests available.",
    bad="heavy tails or skew: a few extreme values inflate one sample's variance and the test reports a difference that is not there.",
    here=f"Assumptions: {'✓' if ppsf_normal else '✗'} normal data (Shapiro-Wilk on the log price per square foot: p "
    f"{stats.fmt_p(row(ppsf_shape, 'Shapiro-Wilk')['p'])}, skewness {ppsf_shape.attrs['skew']:.2f}, excess kurtosis {ppsf_shape.attrs['kurtosis']:.2f}). "
    f"Result: Bartlett = {t_of('Bartlett')['statistic']:.2f}, p {stats.fmt_p(t_of('Bartlett')['p'])}; F = {t_of('F of two variances')['statistic']:.3f}, "
    f"p {stats.fmt_p(t_of('F of two variances')['p'])}. {ratio_note} The simulation shows how much these two depend on their assumption. With two "
    f"samples drawn from the same population, so that any rejection is a false alarm, Bartlett cries wolf {alarms.loc['Bartlett', 'normal data']:.0%} of the "
    f"time on normal data, {alarms.loc['Bartlett', ours]:.0%} on data shaped like ours and {alarms.loc['Bartlett', skewed]:.0%} on skewed data; the F test "
    f"{alarms.loc['F of two variances', skewed]:.0%}. For the fund: it is the simulation, not the normality test, that says these two can be read "
    "on the log scale used here; on prices in dollars they could not.",
    plain="two classic tests that work on textbook data and raise false alarms on real, lopsided data.",
    topics=["Bartlett's test", "F test of two variances"],
)

# %% [markdown]
# ### Is the memo's price still right?
#
# The fund's last investment memo was written when the market peaked. It quotes an average price per square foot
# for its favourite neighbourhood. Is that figure still a fair description of recent sales there?

# %%
memo_hood = big_hood
in_hood = X_train["neighbourhood"] == memo_hood
ppsf_dollars = y_train / X_train["living_area"]
memo_price = float(
    ppsf_dollars[in_hood & X_train["sale_month"].between(sim.BREAK - 5, sim.BREAK)].mean()
)  # what the memo saw
recent = ppsf_dollars[in_hood & (X_train["sale_month"] > sim.MONTHS - 6)]
known_sd = float(ppsf_dollars[in_hood].std())  # three years of sales: treated as the known spread
t_one, z_one = distribution.one_sample(recent, memo_price), distribution.one_sample(recent, memo_price, sigma=known_sd)
fig, ax = plt.subplots(figsize=(8.4, 3.0))
ax.hist(recent, bins=25, color=BLUE, alpha=0.85)
ax.axvline(memo_price, color=ORANGE, lw=2, label=f"the memo: ${memo_price:,.0f}")
ax.axvline(recent.mean(), color=INK, lw=2, label=f"recent average: ${recent.mean():,.0f}")
ax.axvspan(*t_one.ci, color=GREY, alpha=0.35, label="95% interval of the recent average")
ax.set_xlabel("price per square foot, dollars"), ax.set_yticks([]), ax.legend(frameon=False, fontsize=8)
ax.set_title(f"{memo_hood}: the last six months against the memo's figure", loc="left")
plt.show()
gap_pct = recent.mean() / memo_price - 1
boot_low, boot_high, _ = stats.bootstrap_ci(
    np.mean, recent.to_numpy(), n_boot=4000, seed=SEED
)  # an interval that assumes no shape at all
without_top = recent[recent < recent.max()]  # the same test without the single most expensive sale
t_without = distribution.one_sample(without_top, memo_price)
memo_outside = not boot_low <= memo_price <= boot_high
t_one.show(
    "One-sample t-test",
    why="it compares the average of a sample with a fixed reference number, when the spread of the population is unknown and has "
    "to be estimated from the same sample. The estimate adds uncertainty, which the t distribution accounts for.",
    here=f"The {len(recent)} sales of the last six months in {memo_hood} average ${recent.mean():,.0f} per square foot against the memo's ${memo_price:,.0f}: "
    f"{gap_pct:+.1%}. A bootstrap interval, which assumes nothing about the shape of the data, gives ${boot_low:,.2f} to ${boot_high:,.2f} against the memo's "
    f"${memo_price:,.2f}: {'it leaves the memo out, by very little' if memo_outside else 'it contains the memo, so the evidence is weaker than the t-test suggests'}. "
    f"The skewness comes from one sale at ${recent.max():,.0f} per square foot. Without it the average is ${without_top.mean():,.0f} and the p-value "
    f"{stats.fmt_p(t_without.p)}: that sale {'pulls the average towards the memo and widens the interval, so the test that keeps it is the cautious one' if t_without.p < t_one.p else 'is what makes the difference look significant'}. "
    f"For the fund: "
    + (
        f"the memo's figure is {abs(gap_pct):.1%} too {'high' if gap_pct < 0 else 'low'} for today, about {usd(abs(gap_pct) * y_train.median())} on a typical home. "
        f"The effect size is {t_one.effect_size} because homes differ from each other far more than that; it matters all the same when it is paid on every purchase."
        if t_one.p < 0.05
        else "the memo's figure is still compatible with recent sales."
    ),
    plain="is the average of recent sales far enough from the old figure that chance cannot explain it?",
    topics=["one-sample t-test", "Cohen's d"],
)
z_one.show(
    "One-sample z-test",
    why="the same question when the spread is known from elsewhere, here from three years of sales in the neighbourhood. With a "
    "known spread the normal curve replaces the t distribution.",
    here=f"Taking ${known_sd:,.0f} as the known spread, the conclusion is {'the same' if (z_one.p < 0.05) == (t_one.p < 0.05) else 'different'}: "
    f"with {len(recent)} sales the t and normal curves are almost identical. The z-test matters for small samples, where using it with an "
    "estimated spread would understate the uncertainty.",
    plain="the same check, for when you already know how much prices usually vary.",
    topics=["one-sample z-test"],
)

# %% [markdown]
# ## 6 · Preparing the data without cheating
#
# Models need numbers in every cell. Gaps have to be filled, categories turned into numbers, and a few new columns
# built from the raw ones. The rule that matters: anything that is *learned* from data (a median to fill gaps with, a
# neighbourhood's average price) must be learned from training sales only. The safe way to guarantee it is to put
# every step inside one pipeline that is fitted together with the model.

# %%
chapter("6 · Preparing the data without cheating")
show_source(F.add_features, "New columns, each computed from one row at a time")
pre = F.make_preprocessor()
Z_train = pre.fit_transform(X_train, np.log(y_train))
Z_valid = pre.transform(X_valid)
print(f"{X_train.shape[1]} raw columns -> {Z_train.shape[1]} model inputs, fitted on {len(Z_train):,} training sales")
steps = pd.DataFrame(
    [
        ("log of living area", "one row", "each extra square foot adds a smaller percentage than the one before"),
        ("age and age squared", "one row", "lets a straight-line model draw the U shape seen in chapter 4"),
        ("months after the turn", "one row", "lets the trend change direction at month 24"),
        (
            "fill gaps with the median, and flag them",
            "training sales",
            "a gap in 'condition' is itself information: it is more common in cheaper areas",
        ),
        (
            "scale to mean 0 and spread 1",
            "training sales",
            "penalties, distances and gradient descent treat all columns alike",
        ),
        (
            "neighbourhood -> its average log price",
            "training sales, out of fold",
            "40 names become one number without a row ever seeing its own price",
        ),
    ],
    columns=["step", "learned from", "why"],
)
guide(steps)
explain(
    "One pipeline, fitted on training sales only",
    why="if the median used to fill gaps, or a neighbourhood's average price, were computed on all sales, the validation and test "
    "sales would have helped build the inputs they are later scored on. The error measured would be too optimistic.",
    good="every learned step lives inside the pipeline, so cross-validation refits it on each training fold automatically.",
    bad="preparing the whole table first and splitting afterwards.",
    here=f"the pipeline turns {X_train.shape[1]} raw columns into {Z_train.shape[1]} inputs. The neighbourhood encoding is the delicate step: each "
    "training sale gets the average of its neighbourhood computed without that sale's own fold, and a neighbourhood never seen "
    "before gets the city average.",
    plain="we work out how to clean and reshape the data using only the sales the model is allowed to learn from, exactly as it will happen in real use.",
)

# %% [markdown]
# ### When more columns make things worse
#
# Adding inputs feels free. It is not, and the methods that pay most are the ones that rely on "similar" homes.

# %%
rng = np.random.default_rng(SEED)
dims, contrast = [2, 5, 10, 20, 50, 100, 200], []
for d in dims:
    points, query = rng.uniform(size=(1000, d)), rng.uniform(size=d)
    dist = np.linalg.norm(points - query, axis=1)
    contrast.append(
        dist.min() / dist.max()
    )  # 0: the nearest point is far closer than the farthest; 1: all points are equally far
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error as mape_of
from sklearn.neighbors import KNeighborsRegressor

comps_cols = ["log_area", "x_km", "y_km", "age", "condition"]  # what an appraiser matches comparables on
base_tr, base_va = Z_train[comps_cols].to_numpy(), Z_valid[comps_cols].to_numpy()
extra, knn_err, ols_err = [0, 2, 5, 10, 20, 40], [], []
junk_tr, junk_va = rng.normal(size=(len(base_tr), 40)), rng.normal(size=(len(base_va), 40))
for k in extra:
    A, B = np.hstack([base_tr, junk_tr[:, :k]]), np.hstack([base_va, junk_va[:, :k]])
    knn_err.append(mape_of(y_valid, np.exp(KNeighborsRegressor(12, weights="distance").fit(A, np.log(y_train)).predict(B))))
    ols_err.append(mape_of(y_valid, np.exp(LinearRegression().fit(A, np.log(y_train)).predict(B))))
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5))
axes[0].plot(dims, contrast, marker="o", color=BLUE), axes[0].set_xscale("log"), axes[0].set_ylim(0, 1)
axes[0].set_xlabel("number of columns"), axes[0].set_title(
    "Nearest neighbour's distance as a share of the farthest's", loc="left"
)
axes[1].plot(extra, knn_err, marker="o", color=ORANGE, label="k-NN (12 most similar homes)")
axes[1].plot(extra, ols_err, marker="o", color=BLUE, label="linear regression")
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].legend(frameon=False, fontsize=8)
axes[1].set_xlabel("meaningless columns added to 5 useful ones"), axes[1].set_title(
    "Valuation error (MAPE, validation)", loc="left"
)
plt.show()
explain(
    "The curse of dimensionality",
    why="in two dimensions a home has close neighbours and distant ones. As columns are added, every home drifts away from every "
    "other and all distances become alike, so 'the most similar homes' stops meaning anything. The amount of data needed to keep "
    "neighbourhoods populated grows exponentially with the number of columns.",
    good="few, informative columns for any method based on distance (k-NN, SVR with an RBF kernel, clustering).",
    bad="dozens of columns of mixed quality: the useless ones dilute the distance.",
    here=f"left: with 2 columns the nearest of 1,000 random points is at {contrast[0]:.0%} of the distance of the farthest; with 200 columns at "
    f"{contrast[-1]:.0%}, so nearest and farthest are almost the same. Right: k-NN on 5 useful columns misses by {knn_err[0]:.1%}; add 40 columns of pure "
    f"noise and it misses by {knn_err[-1]:.1%}. The linear model moves from {ols_err[0]:.1%} to {ols_err[-1]:.1%}: it gives noise a weight near zero, while k-NN "
    "has no way of ignoring a column.",
    plain="describe a home with five facts and you can find similar ones. Describe it with fifty and no two homes are alike any more.",
    topics=["curse of dimensionality"],
)

# %% [markdown]
# ## 7 · The models: from the appraiser's rule to boosting
#
# The chapter has four parts: how a model learns (with the learning written by hand once), the linear family, trees
# and their ensembles, and the comparison of all sixteen under honest validation.
#
# ### How a model learns
#
# Four words come up in every modelling conversation and are often mixed up. The table pins them down for the
# models of this chapter.

# %%
chapter("7 · The models: from the appraiser's rule to boosting")
vocabulary = pd.DataFrame(
    [
        ("Linear regression", f"{Z_train.shape[1] + 1} weights (one per input, plus the intercept)", "none"),
        ("Ridge / Lasso", "the same weights", "the strength of the penalty (alpha)"),
        ("Polynomial regression", "one weight per power and product", "the degree"),
        (
            "Regression tree",
            "which question each node asks, and the price in each leaf",
            "maximum depth, minimum sales per leaf",
        ),
        ("Gradient boosting", "all the questions and leaf values of every tree", "number of trees, learning rate, depth"),
        ("k-NN", "none: it just stores the training sales", "how many neighbours (k)"),
        ("Neural network", "thousands of weights between neurons", "layers, neurons, learning rate"),
    ],
    columns=["model", "parameters: learned from the sales", "hyperparameters: chosen before training"],
)
guide(vocabulary)
explain(
    "Parameters and hyperparameters",
    why="they are tuned by different procedures and with different data. Parameters are found by the training algorithm on the "
    "training sales. Hyperparameters cannot be: the training error always prefers the most flexible setting, so they are chosen "
    "by trying values and scoring each on sales the model did not train on.",
    good="hyperparameters chosen on validation data or by cross-validation, and the test set never used for either.",
    bad="choosing a hyperparameter by its training error (it always picks the deepest tree), or by its test error (the test stops being a fair exam).",
    here=f"the linear model of this chapter has {Z_train.shape[1] + 1} parameters and no hyperparameter; Ridge adds one hyperparameter; the boosted "
    "models have a handful of hyperparameters and tens of thousands of parameters.",
    plain="parameters are what the model learns by itself. Hyperparameters are the settings a person fixes before pressing 'train'.",
    topics=["parameters vs. hyperparameters"],
)

# %%
errors = np.linspace(-3, 3, 241)
ols_w, *_ = np.linalg.lstsq(np.c_[np.ones(len(Z_train)), Z_train], np.log(y_train), rcond=None)
resid_tr = np.log(y_train) - np.c_[np.ones(len(Z_train)), Z_train] @ ols_w
resid_va = np.log(y_valid) - np.c_[np.ones(len(Z_valid)), Z_valid] @ ols_w
risk_train, risk_valid = float(np.mean(resid_tr**2)), float(np.mean(resid_va**2))
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5))
axes[0].plot(errors, errors**2, color=BLUE, label="squared error")
axes[0].plot(errors, np.abs(errors), color=GREEN, label="absolute error")
axes[0].plot(
    errors,
    np.where(np.abs(errors) <= 1, errors**2 / 2, np.abs(errors) - 0.5),
    color=ORANGE,
    label="Huber (squared near 0, linear far away)",
)
axes[0].set_xlabel("how wrong the valuation of one home is"), axes[0].set_title(
    "Loss: the penalty for one home", loc="left"
), axes[0].legend(frameon=False, fontsize=8)
axes[1].hist(resid_tr**2, bins=np.geomspace(1e-7, 1, 60), color=GREY)
axes[1].axvline(risk_train, color=ORANGE, lw=2, label=f"their average: the cost, {risk_train:.4f}")
axes[1].set_xscale("log"), axes[1].set_xlabel("squared-error loss of each training sale (log scale)"), axes[1].set_yticks(
    []
)
axes[1].set_title("Cost: the average loss over all training sales", loc="left"), axes[1].legend(frameon=False, fontsize=8)
plt.show()
explain(
    "Loss, cost and empirical risk",
    why="training means 'make the cost as small as possible', so it matters what exactly is being made small. The loss scores "
    "one valuation. The cost is the average loss over the training sales. That average is also called the empirical risk: "
    "it is measured on the sales we have, as a stand-in for the true risk on all the sales we will ever value.",
    good="a validation cost close to the training cost: what was minimised is a fair preview of what will happen.",
    bad="a training cost far below the validation cost: the model has learned the training sales, not the market.",
    here=f"with the squared-error loss on log prices, the linear model's cost on the {len(y_train):,} training sales is {risk_train:.4f} and on "
    f"{len(y_valid):,} validation sales {risk_valid:.4f}: a gap of {risk_valid / risk_train - 1:+.0%}. The left-hand chart shows why the choice of loss "
    "matters: squared error punishes a miss of 3 nine times more than a miss of 1, absolute error three times. A typing error in "
    "a price is a very large miss, and the squared loss lets it steer the model.",
    plain="the loss is the fine for one bad valuation. The cost is the average fine. Training keeps adjusting the model until the average fine stops falling.",
    topics=["loss function vs. cost function", "empirical risk"],
)

# %% [markdown]
# ### Gradient descent, written by hand
#
# Libraries hide how the weights are found. For the linear model it takes a dozen lines: start with all weights
# at zero, compute which way the cost goes up (the gradient), step the other way, repeat.

# %%
show_source(gd.descend, "Gradient descent for a linear model, with no library doing the learning")
G_cols = [
    "log_area",
    "age",
    "age_sq",
    "condition",
    "distance_km",
    "school_rating",
    "sale_month",
    "months_after_break",
    "neighbourhood",
]
G = np.c_[np.ones(len(Z_train)), Z_train[G_cols].to_numpy()]
g_y = (np.log(y_train) - np.log(y_train).mean()).to_numpy()
exact, *_ = np.linalg.lstsq(G, g_y, rcond=None)
floor = gd.cost(exact, G, g_y)
runs = {
    f"batch (all {len(g_y):,} sales per step)": gd.descend(G, g_y, 0.3, epochs=400),
    "mini-batch (64 sales per step)": gd.descend(G, g_y, 0.05, epochs=6, batch_size=64, seed=SEED),
    "SGD (1 sale per step)": gd.descend(G, g_y, 0.01, epochs=6, batch_size=1, seed=SEED),
}
rates = {rate: gd.descend(G, g_y, rate, epochs=40) for rate in (0.01, 0.3, 1.0, 1.4)}
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.7))
for (name, run), colour in zip(runs.items(), (BLUE, GREEN, ORANGE)):
    axes[0].plot(np.maximum(run["rows_seen"], 1) / len(g_y), run["cost"] - floor + 1e-9, color=colour, label=name, lw=1.4)
axes[0].set_xscale("log"), axes[0].set_yscale("log"), axes[0].legend(frameon=False, fontsize=7.5), axes[0].set_xlim(
    0.005, 400
)
axes[0].set_xlabel("passes over the training sales (epochs)"), axes[0].set_title(
    "Distance to the best possible cost", loc="left"
)
for rate, run in rates.items():
    axes[1].plot(
        np.arange(len(run["cost"])), np.clip(run["cost"], None, 10 * run["cost"][0]), label=f"learning rate {rate}", lw=1.4
    )
axes[1].set_yscale("log"), axes[1].set_xlabel("steps (batch gradient descent)"), axes[1].legend(frameon=False, fontsize=7.5)
axes[1].set_title("The learning rate: too small, right, too large", loc="left")
plt.show()


def reach(run: dict, tol: float = 1.01) -> str:
    """Passes over the data until the cost is first within 1% of the best possible."""
    first = next((r / len(g_y) for r, c in zip(run["rows_seen"], run["cost"]) if c <= floor * tol), None)
    return (
        "more passes than it was given"
        if first is None
        else f"{first:.0f} passes" if first >= 10 else f"{first:.1f} passes"
    )


batch_run, mini_run, sgd_run = runs.values()
weight_gap = float(np.max(np.abs(batch_run["w"] - exact)))
explain(
    "Gradient descent written from scratch",
    why="almost every model in this notebook, from Lasso to the neural network, is trained by some version of this loop. Writing "
    "it once shows there is no magic: a cost, its slope, and a step size called the learning rate.",
    good="a cost that falls at every step and flattens at the value the exact solution gives.",
    bad="a cost that barely moves (learning rate too small) or grows at every step until it overflows (too large).",
    here=f"batch gradient descent with a learning rate of 0.3 ends {batch_run['cost'][-1] / floor - 1:.2%} above the cost of the exact "
    f"least-squares solution after 400 passes, and its weights differ from the exact ones by at most {weight_gap:.4f}. The last stretch is slow because "
    f"age and age squared move together (chapter 4's multicollinearity), which turns the valley into a long, narrow gorge. On the right: with 0.01 the cost is still "
    f"{rates[0.01]['cost'][-1] / floor:.1f} times the best after 40 steps; with 1.4 "
    + (
        "it explodes."
        if not np.isfinite(rates[1.4]["cost"][-1]) or rates[1.4]["cost"][-1] > rates[1.4]["cost"][0]
        else "it oscillates before settling."
    ),
    plain="imagine walking downhill in fog: feel which way the ground slopes, take a step, repeat. Tiny steps take forever; giant steps overshoot the valley.",
    topics=["gradient descent written from scratch"],
)
explain(
    "SGD and mini-batch",
    why="batch gradient descent reads every sale before each step. Stochastic gradient descent (SGD) steps after each single sale: "
    "the direction is noisy but there are thousands of steps per pass. Mini-batch steps after a small group, which keeps most of "
    "the speed and removes most of the noise. It is how neural networks and large models are trained.",
    good="reaching a cost close to the best in far fewer passes over the data than the batch version.",
    bad="expecting SGD to settle exactly: with a fixed learning rate it keeps jittering around the minimum.",
    here=f"to come within 1% of the best cost for the first time, batch needs {reach(batch_run)} over the data, mini-batch {reach(mini_run)} and SGD "
    f"{reach(sgd_run)}. Neither of the two stays there: after its 6 passes SGD sits {sgd_run['cost'][-1] / floor - 1:.1%} above the best and mini-batch "
    f"{mini_run['cost'][-1] / floor - 1:.1%}. Noisy steps arrive early and then keep jittering; lowering the learning rate as training goes on is the usual cure.",
    plain="instead of surveying the whole hillside before each step, look at one spot (SGD) or a small patch (mini-batch) and move. Rougher, and much faster.",
    topics=["SGD", "mini-batch"],
)

# %% [markdown]
# ### The floor and the ceiling
#
# Before any model, two reference points. The **floor** is what the fund does today: an appraiser's rule of thumb.
# The **ceiling** is the fair value only the simulator knows: no model can do better, because the rest of a sale
# price is negotiation luck.

# %%
import time as clock

from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score


def measure(y, pred) -> dict:
    """The error measures of chapter 8, for one set of valuations."""
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    return {
        "MAE": mean_absolute_error(y, pred),
        "MedAE": median_absolute_error(y, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAPE": mape_of(y, pred),
        "RMSLE": float(np.sqrt(np.mean((np.log1p(pred) - np.log1p(y)) ** 2))),
        "R²": r2_score(y, pred),
    }


board: dict[str, dict] = {}  # every model's validation valuations, to compare them at the end of the chapter


def enter(name: str, family: str, pred, seconds: float = 0.0, model=None) -> dict:
    board[name] = {
        "family": family,
        "pred": np.asarray(pred, dtype=float),
        "seconds": seconds,
        "model": model,
        **measure(y_valid, pred),
        "MAPE vs fair value": mape_of(fair_valid, pred),
    }
    return board[name]


comps = M.CompsRule().fit(X_train, y_train)
floor_score = enter("Appraiser's rule (baseline)", "rule", comps.predict(X_valid))
ceiling_score = enter("Fair value (ceiling)", "truth", fair_valid)
show_source(M.CompsRule, "The baseline: what an appraiser does on the back of an envelope")
explain(
    "A baseline and a ceiling",
    why="an error of 8% means nothing alone. Against a rule of thumb that misses by 13%, it is a real gain; against a ceiling of "
    "7%, it means there is almost nothing left to win. Every model in this chapter is read between those two marks, on the same "
    "validation sales.",
    good="a baseline that is what the business does today, and a ceiling that tells when to stop.",
    bad="comparing a model only with other models: nobody learns whether any of them is worth deploying.",
    here=f"the appraiser's rule (the neighbourhood's median price per square foot, times the living area) misses the sale price by "
    f"{floor_score['MAPE']:.1%} on average, {usd(floor_score['MAE'])} per home. The fair value itself misses the sale price by {ceiling_score['MAPE']:.1%}, "
    f"{usd(ceiling_score['MAE'])}: that is negotiation luck, and no model can remove it. The whole contest takes place in the "
    f"{(floor_score['MAPE'] - ceiling_score['MAPE']) * 100:.1f} points between the two.",
    plain="first we note how wrong today's quick estimate is, and how wrong even a perfect estimate would look. Models compete in between.",
    topics=["baseline", "benchmark"],
)

# %% [markdown]
# ### The linear family
#
# A linear model values a home as a sum: so much per square foot (in logs: per percent of extra area), so much for a
# pool, so much for the neighbourhood. It is the model a person can read, and the simulator lets us check whether
# what it says is true.

# %%
D_train, fill_values = F.inference_frame(X_train)
D_valid = F.inference_frame(X_valid, fill_values)[0].reindex(columns=D_train.columns, fill_value=0.0)
start = clock.time()
ols = sm.OLS(np.log(y_train), sm.add_constant(D_train)).fit()  # statsmodels, to read the weights and their intervals
linear = F.linear_model().fit(X_train, y_train)  # the same model as a pipeline, to value any table of homes
assert np.allclose(linear.predict(X_valid), np.exp(ols.predict(sm.add_constant(D_valid))), rtol=1e-6)
ols_score = enter("Linear regression", "linear", linear.predict(X_valid), clock.time() - start, linear)
planted_weights = {
    "log_area": sim.ELASTICITY,
    "log_area_after_break": sim.ELASTICITY_AFTER - sim.ELASTICITY,
    "condition": 0.055,
    "renovated": 0.04,
    "pool": 0.06,
    "garage": 0.035,
    "sale_month": sim.TREND,
    "months_after_break": sim.TREND_AFTER - sim.TREND,
    "listing_photos": 0.0,
    "odd_street_number": 0.0,
}
labels = {
    "log_area": "1% more living area (elasticity)",
    "log_area_after_break": "change in that elasticity after the turn",
    "condition": "one point of condition",
    "renovated": "renovated",
    "pool": "pool",
    "garage": "one garage space",
    "sale_month": "one month, before the turn",
    "months_after_break": "change in the monthly trend after the turn",
    "listing_photos": "one more photo (means nothing)",
    "odd_street_number": "odd street number (means nothing)",
}
ci = ols.conf_int().loc[list(planted_weights)]
truth_check = pd.DataFrame(
    {"estimate": ols.params[list(planted_weights)], "low": ci[0], "high": ci[1], "planted": pd.Series(planted_weights)}
)
truth_check["inside the 95% interval"] = truth_check["planted"].between(truth_check["low"], truth_check["high"])
plain27 = F.make_model(LinearRegression()).fit(
    X_train, y_train
)  # the same model on the pipeline's 27 inputs, where a neighbourhood is one encoded number
plain27_mape = mape_of(y_valid, plain27.predict(X_valid))
outside = [labels[c] for c in truth_check.index[~truth_check["inside the 95% interval"]]]
largest_gap = float((truth_check["estimate"] - truth_check["planted"]).abs().max())
fig, ax = plt.subplots(figsize=(8.8, 4.0))
pos = np.arange(len(truth_check))[::-1]
ax.errorbar(
    truth_check["estimate"],
    pos,
    xerr=[truth_check["estimate"] - truth_check["low"], truth_check["high"] - truth_check["estimate"]],
    fmt="o",
    color=BLUE,
    capsize=3,
    label="estimate and 95% interval",
)
ax.scatter(
    truth_check["planted"], pos, marker="|", s=260, color=ORANGE, lw=2.5, label="what the simulator planted", zorder=3
)
ax.set_yticks(pos, [labels[c] for c in truth_check.index]), ax.axvline(0, color=GREY, lw=0.8), ax.set_xscale(
    "symlog", linthresh=0.01
)
ax.set_xlabel("effect on the log of the price (0.01 is about 1%)"), ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("What the linear model says, against the truth", loc="left")
plt.show()
size_block = ols.params[["bedrooms", "bathrooms", "rooms_total"]]
explain(
    "Linear regression",
    why="it is the reference model of the trade: fast, exact (no tuning) and readable. Fitted on the log of the price, each weight "
    "is a percentage effect, and the weight of log area is an elasticity: the percentage the price moves when area grows 1%.",
    good="weights with the expected sign, intervals that are narrow, and an error clearly below the baseline's.",
    bad="weights that flip sign when a column is added or removed, a sign that columns repeat each other (multicollinearity).",
    here=f"it misses by {ols_score['MAPE']:.1%} ({usd(ols_score['MAE'])} per home) against {floor_score['MAPE']:.1%} for the appraiser's rule. The chart compares its "
    f"weights with what was planted: every estimate is within {largest_gap:.3f} of the planted value (under {np.ceil(largest_gap * 100):.0f} percentage point of price), and "
    f"{int(truth_check['inside the 95% interval'].sum())} of {len(truth_check)} planted values fall inside the 95% interval. The elasticity is estimated at "
    f"{ols.params['log_area']:.3f} (planted {sim.ELASTICITY}), and the model sees the market turn: the monthly trend changes by {ols.params['months_after_break']:+.4f} "
    f"after month {sim.BREAK} (planted {sim.TREND_AFTER - sim.TREND:+.3f}). The two columns that mean nothing get {ols.params['listing_photos']:+.4f} and "
    f"{ols.params['odd_street_number']:+.4f}. The planted values that fall just outside their interval ({'; '.join(outside)}) are the ones where the truth is "
    "not a straight line: a third garage space adds nothing, poor condition costs more in an old home, and the market carried month-to-month shocks on top of "
    f"its trend. A linear weight reports the average slope, with more confidence than it should. Bedrooms, bathrooms and rooms get {size_block['bedrooms']:+.3f}, "
    f"{size_block['bathrooms']:+.3f} and {size_block['rooms_total']:+.3f}: not to be read one by one. This fit gives each neighbourhood its own intercept; the "
    f"pipeline used from here on passes the neighbourhood as one encoded number, which costs a linear model a little ({plain27_mape:.2%} instead of {ols_score['MAPE']:.2%}).",
    plain="the model learned a price list: so much for size, so much for a pool, so much per neighbourhood. Because we wrote the real price list, we can see it got it nearly right.",
    topics=["linear regression"],
)

# %%
core = ["log_area", "age", "condition", "distance_km", "x_km", "y_km", "school_rating", "sale_month"]
rest_tr, rest_va = Z_train.drop(columns=core).to_numpy(), Z_valid.drop(columns=core).to_numpy()
from sklearn.preprocessing import PolynomialFeatures

poly_rows = []
for degree in range(1, 6):
    expand = PolynomialFeatures(degree, include_bias=False).fit(Z_train[core])
    A, B = np.hstack([expand.transform(Z_train[core]), rest_tr]), np.hstack([expand.transform(Z_valid[core]), rest_va])
    fit = LinearRegression().fit(A, np.log(y_train))
    poly_rows.append(
        {
            "degree": degree,
            "columns": A.shape[1],
            "train": mape_of(y_train, np.exp(fit.predict(A))),
            "validation": mape_of(y_valid, np.exp(fit.predict(B))),
            "pred": np.exp(fit.predict(B)),
        }
    )
poly = pd.DataFrame(poly_rows).set_index("degree")
best_degree = int(poly["validation"].idxmin())
poly_score = enter("Polynomial regression", "linear", poly.loc[best_degree, "pred"])
fig, ax = plt.subplots(figsize=(7.6, 3.4))
ax.plot(poly.index, poly["train"], marker="o", color=GREY, label="training sales"), ax.plot(
    poly.index, poly["validation"], marker="o", color=BLUE, label="validation sales"
)
for d, n in poly["columns"].items():
    ax.annotate(
        f"{n} columns", (d, poly.loc[d, "validation"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5
    )
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}"), ax.set_xticks(list(poly.index)), ax.set_xlabel(
    "degree of the polynomial"
), ax.legend(frameon=False, fontsize=8)
ax.set_title("Bending the line: error by degree (MAPE)", loc="left")
plt.show()
explain(
    "Polynomial regression",
    why="a straight line cannot draw a curve or an effect that depends on another column. Adding squares, cubes and products of "
    "the inputs lets the same linear machinery bend. The degree is a hyperparameter: too low and the model is too stiff, too "
    "high and it starts fitting the noise of the training sales.",
    good="validation error that falls with the degree and then levels off; the lowest point is the degree to keep.",
    bad="training error that keeps falling while validation error turns up: overfitting.",
    here=f"eight inputs (size, age, condition, location, school, month) are expanded. Degree 1 misses by {poly.loc[1, 'validation']:.2%} on validation; the "
    f"best is degree {best_degree} with {poly.loc[best_degree, 'validation']:.2%} and {poly.loc[best_degree, 'columns']:,} columns. At degree 5 there are "
    f"{poly.loc[5, 'columns']:,} columns, training error is {poly.loc[5, 'train']:.2%} and validation error {poly.loc[5, 'validation']:.2%}. The gain comes mostly from "
    "products of the two coordinates, which let the model raise prices around places the data never names.",
    plain="letting the model use curves instead of straight lines helps up to a point. Past it, the model starts memorising quirks of the sales it studied.",
    topics=["polynomial regression"],
)

# %% [markdown]
# ### Penalties: Ridge, Lasso and Elastic Net
#
# All three are linear regression with one extra instruction: *keep the weights small*. They differ in how
# "small" is measured, and that difference decides what happens to useless columns and to columns that repeat each other.

# %%
from sklearn.linear_model import Ridge, enet_path, lasso_path

zy = (np.log(y_train) - np.log(y_train).mean()).to_numpy()
alphas_l1 = np.logspace(-4, 0, 60)
_, lasso_coefs, _ = lasso_path(Z_train.to_numpy(), zy, alphas=alphas_l1)
_, enet_coefs, _ = enet_path(Z_train.to_numpy(), zy, alphas=alphas_l1, l1_ratio=0.5)
alphas_l2 = np.logspace(0, 6, 60)
ridge_coefs = np.array([Ridge(alpha=a).fit(Z_train, zy).coef_ for a in alphas_l2]).T
penalised = {}
for name in ("Ridge", "Lasso", "Elastic Net"):
    start = clock.time()
    fitted = F.make_model(M.zoo(SEED)[name][0]).fit(X_train, y_train)
    enter(name, "linear", fitted.predict(X_valid), clock.time() - start, fitted)
    penalised[name] = fitted.regressor_.named_steps["model"]
names = list(Z_train.columns)
colour_of = {
    "log_area": BLUE,
    "bedrooms": ORANGE,
    "bathrooms": ORANGE,
    "rooms_total": ORANGE,
    "listing_photos": PINK,
    "odd_street_number": PINK,
    "neighbourhood": GREEN,
}
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), sharey=True)
for ax, alphas, coefs, name in (
    (axes[0], alphas_l2, ridge_coefs, "Ridge"),
    (axes[1], alphas_l1[::-1], lasso_coefs, "Lasso"),
    (axes[2], alphas_l1[::-1], enet_coefs, "Elastic Net"),
):
    for j, col in enumerate(names):
        ax.plot(
            alphas,
            coefs[j],
            color=colour_of.get(col, GREY),
            lw=1.6 if col in colour_of else 0.7,
            alpha=1 if col in colour_of else 0.6,
            ls="--" if colour_of.get(col) == PINK else "-",
        )
    ax.axvline(penalised[name].alpha_, color=INK, lw=1, ls=":"), ax.set_xscale("log"), ax.set_xlabel(
        "strength of the penalty (alpha)"
    )
    ax.set_title(f"{name}: the path of every weight", loc="left")
axes[0].set_ylabel("weight (inputs on a common scale)")
handles = [
    plt.Line2D([], [], color=c, ls=ls, label=lab)
    for c, ls, lab in (
        (BLUE, "-", "log of living area"),
        (ORANGE, "-", "bedrooms, bathrooms, rooms"),
        (GREEN, "-", "neighbourhood"),
        (PINK, "--", "the two meaningless columns"),
        (INK, ":", "alpha chosen by cross-validation"),
    )
]
axes[2].legend(handles=handles, frameon=False, fontsize=7)
plt.show()
lasso_w, ridge_w, enet_w = (pd.Series(penalised[n].coef_, index=names) for n in ("Lasso", "Ridge", "Elastic Net"))
sparse_at = int(
    np.argmin(np.abs((lasso_coefs != 0).sum(axis=0) - 6))
)  # the point of the Lasso path where about six columns survive
survivors = [names[j] for j in np.flatnonzero(lasso_coefs[:, sparse_at])]
block = ["bedrooms", "bathrooms", "rooms_total"]
explain(
    "The regularisation path",
    why="one chart shows what a penalty does: each line is the weight of one input as the penalty grows from left (none: plain "
    "linear regression) to right (so strong that every weight is crushed). It shows which inputs the model gives up first and "
    "which it defends to the end.",
    good="the important inputs keep their weight far to the right; the useless ones collapse early.",
    bad="important inputs collapsing together with the noise: the penalty is on the wrong scale, usually because the inputs were not standardised.",
    here=f"in all three panels the log of living area (blue) and the neighbourhood (green) are the last to fall. The dotted line marks the penalty chosen "
    f"by 5-fold cross-validation: alpha {penalised['Ridge'].alpha_:.3g} for Ridge, {penalised['Lasso'].alpha_:.2g} for Lasso, {penalised['Elastic Net'].alpha_:.2g} for "
    f"Elastic Net. Far along the Lasso path, where only {len(survivors)} inputs survive, they are: {', '.join(survivors)}.",
    plain="turn up a dial that taxes every weight, and watch which inputs the model is willing to pay for.",
    topics=["regularisation path"],
)
explain(
    "Ridge and the L2 penalty",
    why="the L2 penalty adds the sum of the squared weights to the cost. Squares punish large weights much more than small ones, "
    "so Ridge shrinks everything a little and, among columns that repeat each other, prefers to spread the weight evenly.",
    good="collinear inputs with similar, stable weights; the same or better validation error than plain linear regression.",
    bad="expecting Ridge to remove columns: its weights get small but never reach exactly zero.",
    here=f"Ridge misses by {board['Ridge']['MAPE']:.2%} against {plain27_mape:.2%} for the same 27 inputs without a penalty. None of its {len(names)} weights is exactly "
    f"zero ({int((ridge_w == 0).sum())} are). In the left panel the three orange lines (bedrooms, bathrooms, rooms) travel together and fade slowly: "
    f"at the chosen penalty they hold {ridge_w['bedrooms']:+.3f}, {ridge_w['bathrooms']:+.3f} and {ridge_w['rooms_total']:+.3f}.",
    plain="Ridge tells the model: use every clue, but do not lean hard on any single one.",
    topics=["Ridge", "L2 regularisation"],
)
explain(
    "Lasso and the L1 penalty",
    why="the L1 penalty adds the sum of the absolute weights. An absolute value charges the same for every unit of weight, small "
    "or large, so the cheapest move is to drop a weak input altogether. Lasso therefore selects columns while it fits.",
    good="the meaningless columns set to exactly zero, and one representative kept from a group of columns that repeat each other.",
    bad="reading the dropped columns as 'irrelevant in reality': among near-duplicates Lasso keeps one almost arbitrarily.",
    here=f"at the chosen penalty Lasso misses by {board['Lasso']['MAPE']:.2%} and sets {int((lasso_w == 0).sum())} of {len(names)} weights to exactly zero. "
    f"The photos column gets {lasso_w['listing_photos']:+.4f} and the street-number column {lasso_w['odd_street_number']:+.4f}. Of the size block, "
    f"{' and '.join(c for c in block if lasso_w[c] != 0) or 'none'} {'keep' if sum(lasso_w[c] != 0 for c in block) != 1 else 'keeps'} a weight. The penalty cross-validation "
    f"picks is light, because with {len(y_train):,} sales and {len(names)} inputs there is little overfitting to cure; the selection shows further along the path.",
    plain="Lasso tells the model: every clue you use costs a fee, so drop the ones that do not earn it.",
    topics=["Lasso", "L1 regularisation"],
)
explain(
    "Elastic Net",
    why="it applies both penalties at once (here half and half). The L1 part still drops useless columns; the L2 part stops Lasso "
    "from picking one column at random out of a group of near-duplicates, and keeps the group together instead.",
    good="a model as sparse as needed that treats correlated inputs consistently.",
    bad="none specific; it has two hyperparameters to choose instead of one.",
    here=f"Elastic Net misses by {board['Elastic Net']['MAPE']:.2%} and sets {int((enet_w == 0).sum())} weights to zero. On these data the three penalised models "
    f"and the unpenalised one are within {(max([board[n]['MAPE'] for n in ('Ridge', 'Lasso', 'Elastic Net')] + [plain27_mape]) - min([board[n]['MAPE'] for n in ('Ridge', 'Lasso', 'Elastic Net')] + [plain27_mape])) * 100:.2f} "
    "points of each other: penalties protect against overfitting, and a 27-input model with thousands of sales is not overfitting. Their value here is "
    "what the path shows, not the error they save.",
    plain="a mix of the two: drop what is useless, and share the credit among clues that say the same thing.",
    topics=["Elastic Net"],
)

# %% [markdown]
# ### When the data contain errors: Huber
#
# Chapter 4 removed 91 typing errors from the training sales with a rule. What if nobody had? A robust regression is
# supposed to shrug such rows off.

# %%
dirty_X, dirty_y = (
    train.drop(columns="sale_price"),
    train["sale_price"],
)  # the training sales with the typing errors left in
weights_of = lambda m: pd.Series(m.regressor_.named_steps["model"].coef_, index=names)  # noqa: E731
clean_ols = plain27
dirty_ols = F.make_model(LinearRegression()).fit(dirty_X, dirty_y)
dirty_huber = F.make_model(M.zoo(SEED)["Huber regression"][0]).fit(dirty_X, dirty_y)
start = clock.time()
clean_huber = F.make_model(M.zoo(SEED)["Huber regression"][0]).fit(X_train, y_train)
huber_score = enter("Huber regression", "linear", clean_huber.predict(X_valid), clock.time() - start, clean_huber)
drift = {
    label: float(np.abs(weights_of(m) - weights_of(clean_ols)).max())
    for label, m in (("linear regression", dirty_ols), ("Huber", dirty_huber))
}
dirty_err = {
    label: mape_of(y_valid, m.predict(X_valid)) for label, m in (("linear regression", dirty_ols), ("Huber", dirty_huber))
}
explain(
    "Robust regression (Huber)",
    why="the squared loss lets one absurd price outweigh hundreds of normal sales. Huber's loss is squared for ordinary misses "
    "and only linear beyond a threshold (the orange curve of the loss chart), so a row that is wildly off pulls with limited force.",
    good="weights and error that barely change whether the bad rows are in or out.",
    bad="none specific; on clean data it gives the same answer as least squares and takes a little longer.",
    here=f"with the {len(train) - len(X_train)} typing errors left in the training sales, plain linear regression misses validation sales by {dirty_err['linear regression']:.2%} "
    f"and its largest weight drifts {drift['linear regression']:.3f} away from the clean fit; Huber misses by {dirty_err['Huber']:.2%} and drifts {drift['Huber']:.3f}. "
    f"On the cleaned sales Huber and least squares agree ({huber_score['MAPE']:.2%} against {plain27_mape:.2%}). "
    "For the fund: the screening rule stays, and a robust loss is the safety net for the errors a rule will not catch.",
    plain="an ordinary regression believes every row equally, including the typos. Huber listens politely to the outliers and then mostly ignores them.",
    topics=["robust regression (Huber)"],
)

# %% [markdown]
# ### A range instead of a number: quantile regression
#
# A buyer does not only need "this home is worth 400,000". They need "it is very unlikely to be worth less than
# 360,000". Quantile regression predicts a chosen percentile of the price instead of its centre.

# %%
Zc_train, Zc_valid = sm.add_constant(Z_train), sm.add_constant(Z_valid, has_constant="add")
quantile_fits = {q: sm.QuantReg(np.log(y_train), Zc_train).fit(q=q) for q in (0.1, 0.5, 0.9)}
q_low, q_mid, q_high = (np.exp(quantile_fits[q].predict(Zc_valid)) for q in (0.1, 0.5, 0.9))
inside = float(((y_valid >= q_low) & (y_valid <= q_high)).mean())
width = np.log(q_high / q_low)
band = pd.cut(
    X_valid["living_area"],
    [0, 1000, 1500, 2000, 2500, 3500, 10000],
    labels=["under 1,000", "1,000-1,500", "1,500-2,000", "2,000-2,500", "2,500-3,500", "over 3,500"],
)
by_band = pd.DataFrame(
    {
        "width of the 10-90 range": (np.exp(width) - 1).groupby(band, observed=True).mean(),
        "what the simulator planted": (np.exp(2 * 1.2816 * truth.loc[X_valid.index, "noise_sd"]) - 1)
        .groupby(band, observed=True)
        .mean(),
        "share of sales inside": ((y_valid >= q_low) & (y_valid <= q_high)).groupby(band, observed=True).mean(),
    }
)
fig, ax = plt.subplots(figsize=(8.2, 3.4))
by_band[["width of the 10-90 range", "what the simulator planted"]].plot.bar(ax=ax, color=[BLUE, ORANGE], width=0.75)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.tick_params(axis="x", rotation=0, labelsize=8), ax.set_xlabel(
    "living area, square feet"
), ax.legend(frameon=False, fontsize=8)
ax.set_title("How wide the valuation range is, by size of home", loc="left")
plt.show()
explain(
    "Quantile regression",
    why="least squares predicts the centre of the price for a given home. Quantile regression changes the loss so that the best "
    "answer is a chosen percentile: with the 10th and the 90th, each home gets a range that should contain four sales out of five.",
    good="a share of sales inside the range close to the nominal 80%, and ranges that are wider where prices are truly less certain.",
    bad="coverage far from 80%, or the same width for every home when the errors are known to grow with size (heteroscedasticity).",
    here=f"on validation sales {inside:.1%} fall inside their 10-90 range (target 80%). The range is {by_band['width of the 10-90 range'].iloc[0]:.0%} wide for homes under "
    f"1,000 square feet and {by_band['width of the 10-90 range'].iloc[-1]:.0%} for homes over 3,500; the simulator planted {by_band['what the simulator planted'].iloc[0]:.0%} and "
    f"{by_band['what the simulator planted'].iloc[-1]:.0%}. The model found on its own that large homes are harder to price. Its ranges are wider than the planted ones "
    "everywhere because they also carry the model's own error, not only negotiation luck.",
    plain="instead of one price, the model gives a low and a high figure, and it is more cautious with big homes, which really are harder to value.",
    topics=["quantile regression"],
)

# %% [markdown]
# ### Models built for amounts: gamma and Tweedie
#
# Two generalised linear models (GLMs) that skip the log trick. They model the average dollar amount directly and
# only assume how the spread grows with that amount.

# %%
start = clock.time()
gamma = F.make_model(M.zoo(SEED)["Gamma GLM"][0], log_target=False).fit(X_train, y_train)
gamma_score = enter("Gamma GLM", "linear", gamma.predict(X_valid), clock.time() - start, gamma)
total_bias = {
    "Gamma GLM": gamma.predict(X_valid).sum() / y_valid.sum() - 1,
    "Linear regression on logs": plain27.predict(X_valid).sum() / y_valid.sum() - 1,
}
explain(
    "Gamma GLM",
    why="a regression on log prices predicts the typical (median) price; turning it back into dollars slightly understates the "
    "average, because the average of a skewed quantity sits above its median. A gamma GLM models the average price itself, with "
    "a log link so effects stay multiplicative, and assumes the spread grows in proportion to the price.",
    good="the sum of the valuations of many homes close to the sum of their prices: no systematic shortfall.",
    bad="none specific for positive amounts; it cannot handle exact zeros.",
    here=f"home by home the gamma GLM misses by {gamma_score['MAPE']:.2%}, against {plain27_mape:.2%} for the regression on logs with the same inputs. Added over all "
    f"{len(y_valid):,} validation sales, its valuations add up to {total_bias['Gamma GLM']:+.2%} from the total paid; the log regression's, to {total_bias['Linear regression on logs']:+.2%}. "
    "For a fund that values a whole portfolio the total matters as much as each home.",
    plain="the usual model answers 'what would a typical buyer pay?'. This one answers 'what will it cost on average?', which is the question when adding up many homes.",
    topics=["gamma GLM"],
)

# %%
from sklearn.linear_model import TweedieRegressor
from sklearn.metrics import mean_tweedie_deviance

repairs = market.repairs
rep_train, rep_test = train_test_split(repairs, test_size=0.25, random_state=SEED)
rep_x = lambda d: np.c_[d["age"], d["condition"], np.log(d["living_area"] / 1500)]  # noqa: E731
tweedie = TweedieRegressor(power=1.5, link="log", alpha=1e-4, max_iter=1000).fit(rep_x(rep_train), rep_train["repair_cost"])
rep_pred = tweedie.predict(rep_x(rep_test))
flat = np.full(len(rep_test), rep_train["repair_cost"].mean())
deviance = {
    "one average for every home": mean_tweedie_deviance(rep_test["repair_cost"], flat, power=1.5),
    "Tweedie GLM": mean_tweedie_deviance(rep_test["repair_cost"], rep_pred, power=1.5),
}
decile = pd.qcut(rep_pred, 10, labels=False)
by_decile = pd.DataFrame(
    {
        "predicted": pd.Series(rep_pred).groupby(decile).mean(),
        "paid": rep_test["repair_cost"].reset_index(drop=True).groupby(decile).mean(),
        "true expected bill": rep_test["true_mean"].reset_index(drop=True).groupby(decile).mean(),
    }
)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.4))
axes[0].hist(repairs["repair_cost"].clip(upper=8000), bins=50, color=BLUE), axes[0].set_xlabel(
    "repair bill of one home in one year, dollars (capped at 8,000)"
)
axes[0].set_title(f"{(repairs['repair_cost'] == 0).mean():.0%} of the years, the bill is zero", loc="left"), axes[
    0
].set_yticks([])
axes[1].plot(
    by_decile.index + 1, by_decile["true expected bill"], color=GREY, ls="--", label="true expected bill (simulator)"
)
axes[1].plot(by_decile.index + 1, by_decile["paid"], marker="o", color=ORANGE, label="actually paid")
axes[1].plot(by_decile.index + 1, by_decile["predicted"], marker="o", color=BLUE, label="Tweedie GLM")
axes[1].set_xlabel("homes sorted by predicted bill, in tenths"), axes[1].set_xticks(range(1, 11)), axes[1].legend(
    frameon=False, fontsize=8
)
axes[1].set_title("Average yearly repair bill, dollars", loc="left")
plt.show()
rep_corr = float(np.corrcoef(rep_pred, rep_test["true_mean"])[0, 1])
explain(
    "Tweedie GLM",
    why="the fund also needs to forecast repairs, and a repair bill is an awkward quantity: zero in most years, sometimes "
    "thousands. A log fails on zeros and a gamma model does not allow them. The Tweedie family (with a power between 1 and 2) "
    "describes exactly this: a random number of bills, each of a random size.",
    good="predicted averages that follow what was actually paid across groups of homes, from the cheapest to the dearest to maintain.",
    bad="judging it home by home: one year's bill for one home is mostly luck, and no model predicts it.",
    here=f"{(repairs['repair_cost'] == 0).mean():.0%} of the {len(repairs):,} home-years show no bill; the average is {usd(repairs['repair_cost'].mean())}. Using age, "
    f"condition and size, the Tweedie GLM lowers the mean deviance on unseen home-years from {deviance['one average for every home']:.1f} to {deviance['Tweedie GLM']:.1f}. "
    f"Its lowest tenth of homes is predicted at {usd(by_decile['predicted'].iloc[0])} a year (paid: {usd(by_decile['paid'].iloc[0])}) and its highest at "
    f"{usd(by_decile['predicted'].iloc[-1])} (paid: {usd(by_decile['paid'].iloc[-1])}). Its correlation with the true expected bill is {rep_corr:.3f}; "
    "that is the easy case, because the simulator's formula has the same shape as the model. "
    "Chapter 10 uses these predictions in the cash flow of every purchase.",
    plain="most years nothing breaks; some years the roof does. This model predicts the average yearly bill for a home of a given age and state.",
    topics=["Tweedie GLM"],
)

# %% [markdown]
# ### Trees and their ensembles
#
# A tree does not multiply weights. It asks questions ("is the home larger than 1,800 square feet?") and ends in a
# price. One tree is easy to read and crude; hundreds of them, combined, are the most accurate tabular models there are.

# %%
from sklearn.tree import DecisionTreeRegressor

tree_rows = []
for depth in (2, 3, 4, 6, 8, 10, 12, 16, 20):
    fitted = F.make_model(DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5, random_state=SEED)).fit(
        X_train, y_train
    )
    tree_rows.append(
        {
            "depth": depth,
            "leaves": fitted.regressor_.named_steps["model"].get_n_leaves(),
            "train": mape_of(y_train, fitted.predict(X_train)),
            "validation": mape_of(y_valid, fitted.predict(X_valid)),
            "model": fitted,
        }
    )
trees = pd.DataFrame(tree_rows).set_index("depth")
best_depth = int(trees["validation"].idxmin())
tree_score = enter(
    "Regression tree", "tree", trees.loc[best_depth, "model"].predict(X_valid), model=trees.loc[best_depth, "model"]
)
typical = (
    X_train[(X_train["neighbourhood"] == big_hood) & (X_train["property_type"] == "House")]
    .sort_values("living_area")
    .iloc[[len(X_train[(X_train["neighbourhood"] == big_hood) & (X_train["property_type"] == "House")]) // 2]]
)
grid_area = np.linspace(700, 4200, 141)
what_if = pd.concat([typical] * len(grid_area), ignore_index=True).assign(living_area=grid_area, sale_month=sim.MONTHS)
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6))
axes[0].plot(trees.index, trees["train"], marker="o", color=GREY, label="training sales"), axes[0].plot(
    trees.index, trees["validation"], marker="o", color=BLUE, label="validation sales"
)
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[0].set_xlabel("maximum depth of the tree"), axes[0].legend(
    frameon=False, fontsize=8
)
axes[0].set_title("One tree: error by depth (MAPE)", loc="left")
axes[1].plot(
    grid_area, trees.loc[3, "model"].predict(what_if) / 1e3, color=ORANGE, label="tree of depth 3", drawstyle="steps-mid"
)
axes[1].plot(
    grid_area, trees.loc[best_depth, "model"].predict(what_if) / 1e3, color=GREEN, label=f"tree of depth {best_depth}", lw=1
)
axes[1].plot(grid_area, plain27.predict(what_if) / 1e3, color=BLUE, label="linear regression")
axes[1].set_xlabel("living area of one house, everything else fixed"), axes[1].set_ylabel(
    "valuation, thousands of dollars"
), axes[1].legend(frameon=False, fontsize=8)
axes[1].set_title("A tree values in steps, a linear model in a curve", loc="left")
plt.show()
explain(
    "Regression tree",
    why="it splits the sales again and again on the question that best separates dear from cheap, and values a home as the "
    "average of the training sales that end in the same leaf. It needs no scaling, finds interactions by itself and can be "
    "drawn. Its depth is the hyperparameter that sets how fine the leaves are.",
    good="validation error that falls with depth and then flattens.",
    bad="a deep tree with a training error near zero and a validation error that rises: it has given almost every sale its own leaf.",
    here=f"the best depth is {best_depth} ({trees.loc[best_depth, 'leaves']:,} leaves), with a miss of {tree_score['MAPE']:.1%}: worse than linear regression's "
    f"{plain27_mape:.1%}. At depth 20 it has {trees.loc[20, 'leaves']:,} leaves, misses training sales by {trees.loc[20, 'train']:.1%} and validation sales by "
    f"{trees.loc[20, 'validation']:.1%}. The right-hand chart shows the weakness: price rises smoothly with size, and a tree can only answer in steps.",
    plain="a tree is a game of twenty questions that ends in a price. Good at finding rules, clumsy at anything smooth.",
    topics=["regression tree"],
)

# %%
ensemble_notes = {
    "Random forest": "hundreds of deep trees, each grown on a resampled copy of the sales and a random half of the columns; their valuations are averaged",
    "Gradient boosting": "shallow trees added one at a time, each fitted to the errors the previous ones left",
    "XGBoost": "gradient boosting with penalties on the trees and a faster split search",
    "LightGBM": "gradient boosting on binned columns, growing the most useful leaf first",
    "CatBoost": "gradient boosting with symmetric trees, each sale scored by trees that never saw it",
}
for name in ensemble_notes:
    start = clock.time()
    fitted = F.make_model(M.zoo(SEED)[name][0]).fit(X_train, y_train)
    enter(name, "ensemble", fitted.predict(X_valid), clock.time() - start, fitted)
ensembles = pd.DataFrame(
    {
        "how it is built": ensemble_notes,
        "MAPE": {n: board[n]["MAPE"] for n in ensemble_notes},
        "MAPE against fair value": {n: board[n]["MAPE vs fair value"] for n in ensemble_notes},
        "seconds to train": {n: board[n]["seconds"] for n in ensemble_notes},
    }
)
guide(
    ensembles.assign(
        **{
            "MAPE": ensembles["MAPE"].map("{:.2%}".format),
            "MAPE against fair value": ensembles["MAPE against fair value"].map("{:.2%}".format),
            "seconds to train": ensembles["seconds to train"].round(1),
        }
    )
    .rename_axis("model")
    .reset_index()
)
fig, ax = plt.subplots(figsize=(8.6, 3.4))
ax.plot(grid_area, board["Random forest"]["model"].predict(what_if) / 1e3, color=ORANGE, label="random forest")
ax.plot(grid_area, board["CatBoost"]["model"].predict(what_if) / 1e3, color=GREEN, label="CatBoost")
ax.plot(grid_area, plain27.predict(what_if) / 1e3, color=BLUE, ls="--", label="linear regression")
ax.set_xlabel("living area of one house, everything else fixed"), ax.set_ylabel(
    "valuation, thousands of dollars"
), ax.legend(frameon=False, fontsize=8)
ax.set_title("Many trees smooth the steps", loc="left")
plt.show()
boosters = ["Gradient boosting", "XGBoost", "LightGBM", "CatBoost"]
best_boost = min(boosters, key=lambda n: board[n]["MAPE"])
edge = (
    board["Random forest"]["model"].predict(what_if)[-1] / board["Random forest"]["model"].predict(what_if)[-20] - 1,
    plain27.predict(what_if)[-1] / plain27.predict(what_if)[-20] - 1,
)
explain(
    "Random forest",
    why="one deep tree is unstable: change a few sales and it changes shape. Growing many trees on resampled data and averaging "
    "them (bagging) cancels much of that instability. Each tree also sees a random subset of columns, so the trees differ.",
    good="a clear gain over the single tree with almost no tuning.",
    bad="smooth trends: an average of step functions is still flat beyond the range it has seen, and coarse along a slope.",
    here=f"the forest misses by {board['Random forest']['MAPE']:.2%}, against {tree_score['MAPE']:.2%} for one tree and {plain27_mape:.2%} for linear regression. "
    f"Averaging 300 trees removes {1 - board['Random forest']['MAPE'] / tree_score['MAPE']:.0%} of the single tree's error and still loses to a straight line in logs, because most of a home's value here is "
    f"a smooth function of size. In the chart, over the largest sizes the forest's valuation moves {edge[0]:+.1%} where the linear model's moves {edge[1]:+.1%}: "
    "few large homes were sold, and a forest cannot extend a trend it has barely seen.",
    plain="ask 300 slightly different trees and average their answers. Steadier than one tree, but still a committee of staircases.",
    topics=["random forest (regression)"],
)
explain(
    "Gradient boosting",
    why="instead of averaging independent trees, boosting builds them in sequence: the first tree makes a rough valuation, the "
    "second one is fitted to what the first got wrong, the third to what is still wrong, and so on. Each tree is small and "
    "contributes a fraction (the learning rate) of its correction.",
    good="an error below both the linear model's and the forest's, with trees that stay shallow.",
    bad="too many trees with a high learning rate: the late trees start fitting noise.",
    here=f"scikit-learn's gradient boosting misses by {board['Gradient boosting']['MAPE']:.2%} with 400 trees of depth 4, against {board['Random forest']['MAPE']:.2%} for "
    f"the forest. Fitting errors in sequence lets small trees follow a smooth trend closely, which averaging deep trees could not do. It is also the "
    f"slowest of the family here ({board['Gradient boosting']['seconds']:.0f} seconds), which is what the three libraries below were written to fix.",
    plain="the first tree makes a rough guess, and every later tree is hired only to fix the mistakes still left.",
    topics=["gradient boosting (regression)"],
)
explain(
    "XGBoost, LightGBM and CatBoost",
    why="they are three engineering answers to the same idea. XGBoost added penalties and a fast, parallel split search. LightGBM "
    "bins the columns and grows the leaf that helps most, which makes it the fastest on large tables. CatBoost uses symmetric "
    "trees and scores each row with trees built without it, which protects against overfitting on small or categorical data.",
    good="errors within a few hundredths of a point of each other: at similar settings the three usually tie.",
    bad="choosing between them on a difference smaller than the noise of the validation set.",
    here=f"XGBoost misses by {board['XGBoost']['MAPE']:.2%} in {board['XGBoost']['seconds']:.1f} s, LightGBM by {board['LightGBM']['MAPE']:.2%} in "
    f"{board['LightGBM']['seconds']:.1f} s, CatBoost by {board['CatBoost']['MAPE']:.2%} in {board['CatBoost']['seconds']:.1f} s. Against the fair value that only "
    f"the simulator knows, the misses are {board['XGBoost']['MAPE vs fair value']:.2%}, {board['LightGBM']['MAPE vs fair value']:.2%} and "
    f"{board['CatBoost']['MAPE vs fair value']:.2%}. The best of the four boosted models on validation is {best_boost}.",
    plain="three brands of the same engine. They differ in speed and in small design choices more than in what they can learn.",
    topics=["XGBoost (regression)", "LightGBM (regression)", "CatBoost (regression)"],
)

# %% [markdown]
# ### Small steps and many trees
#
# Boosting has two hyperparameters that cannot be chosen separately: how much each tree is allowed to correct (the
# learning rate) and how many trees there are.

# %%
from lightgbm import LGBMRegressor

log_tr, log_va = np.log(y_train), np.log(y_valid)
lr_curves, lr_seconds = {}, {}
for rate in (0.3, 0.1, 0.03, 0.01):
    start = clock.time()
    booster = LGBMRegressor(
        n_estimators=3000,
        learning_rate=rate,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=2,
        random_state=SEED,
        verbose=-1,
    ).fit(Z_train, log_tr, eval_set=[(Z_valid, log_va)], eval_metric="rmse")
    lr_curves[rate], lr_seconds[rate] = np.array(booster.evals_result_["valid_0"]["rmse"]), clock.time() - start
lr_table = pd.DataFrame(
    {
        "best number of trees": {r: int(c.argmin()) + 1 for r, c in lr_curves.items()},
        "validation error at that point": {r: c.min() for r, c in lr_curves.items()},
        "error after 3,000 trees": {r: c[-1] for r, c in lr_curves.items()},
        "seconds for 3,000 trees": lr_seconds,
    }
).rename_axis("learning rate")
fig, ax = plt.subplots(figsize=(8.6, 3.6))
for rate, curve in lr_curves.items():
    ax.plot(np.arange(1, len(curve) + 1), curve, label=f"learning rate {rate}")
    ax.scatter(curve.argmin() + 1, curve.min(), s=28, zorder=3)
ax.set_xscale("log"), ax.set_ylim(
    lr_table["validation error at that point"].min() * 0.985, lr_table["validation error at that point"].min() * 1.25
)
ax.set_xlabel("number of trees"), ax.set_ylabel("validation error (RMSE of log price)"), ax.legend(
    frameon=False, fontsize=8
)
ax.set_title("LightGBM: the same destination by larger or smaller steps", loc="left")
plt.show()
guide(lr_table.round(4).reset_index())
fast, slow = lr_table.loc[0.3], lr_table.loc[0.01]
explain(
    "Learning rate against number of trees",
    why="a large learning rate reaches a decent model with few trees and then overshoots; a small one needs many more trees and "
    "usually ends a little lower, because each tree corrects gently. Halving the rate roughly doubles the trees needed. The "
    "practical recipe: fix the smallest rate the time budget allows and let the validation error say when to stop.",
    good="curves that fall, flatten and stay flat; a best point well inside the number of trees tried.",
    bad="a curve that turns upward (too many trees for that rate), or one still falling at the last tree (not enough).",
    here=f"with a rate of 0.3 the best point comes after {int(fast['best number of trees'])} trees (error {fast['validation error at that point']:.4f}) and by 3,000 trees "
    f"the error has risen to {fast['error after 3,000 trees']:.4f}. With 0.01 the best point is at {int(slow['best number of trees']):,} trees and the error is "
    f"{slow['validation error at that point']:.4f}. The gain from the smallest rate over the largest is {(1 - lr_table['validation error at that point'].min() / fast['validation error at that point']):.1%}, "
    f"and 3,000 trees take {slow['seconds for 3,000 trees']:.0f} seconds to grow.",
    plain="take big steps and you arrive quickly but trample the target; take small steps and you need many more of them, and land closer.",
    topics=["learning rate vs. number of trees"],
)

# %% [markdown]
# ### Three more families: kernels, neighbours, neurons

# %%
from sklearn.neighbors import KNeighborsRegressor as KNN

sample = X_train.sample(M.SVR_ROWS, random_state=SEED).index
start = clock.time()
svr = F.make_model(M.zoo(SEED)["SVR (RBF kernel)"][0]).fit(X_train.loc[sample], y_train.loc[sample])
svr_score = enter("SVR (RBF kernel)", "kernel", svr.predict(X_valid), clock.time() - start, svr)
linear_on_sample = mape_of(
    y_valid, F.make_model(LinearRegression()).fit(X_train.loc[sample], y_train.loc[sample]).predict(X_valid)
)
knn_all = mape_of(y_valid, F.make_model(M.zoo(SEED)["k-NN regression"][0]).fit(X_train, y_train).predict(X_valid))
knn_physical = mape_of(
    y_valid,
    F.make_model(KNN(n_neighbors=12, weights="distance"), columns=comps_cols, encode_hood=False)
    .fit(X_train, y_train)
    .predict(X_valid),
)
start = clock.time()
knn = F.make_model(KNN(n_neighbors=12, weights="distance"), columns=comps_cols).fit(
    X_train, y_train
)  # five physical columns plus the neighbourhood's price level
knn_score = enter("k-NN regression", "neighbours", knn.predict(X_valid), clock.time() - start, knn)
start = clock.time()
mlp = F.make_model(M.zoo(SEED)["MLP regressor"][0]).fit(X_train, y_train)
mlp_score = enter("MLP regressor", "neural", mlp.predict(X_valid), clock.time() - start, mlp)
net = mlp.regressor_.named_steps["model"]
n_weights = int(sum(w.size for w in net.coefs_) + sum(b.size for b in net.intercepts_))
explain(
    "Support vector regression (SVR)",
    why="SVR draws a tube around its predictions and ignores every sale that falls inside it; only the sales on or outside the "
    "tube (the support vectors) shape the model. With an RBF kernel the tube can bend. It is elegant and exact on small data.",
    good="a few thousand rows, a handful of well-scaled columns.",
    bad="large tables: the cost grows with the square of the number of rows, which is why it is trained here on a sample.",
    here=f"trained on {M.SVR_ROWS:,} of the {len(X_train):,} training sales (it took {svr_score['seconds']:.0f} seconds for that sample), it misses by {svr_score['MAPE']:.2%}. "
    f"Linear regression on the same {M.SVR_ROWS:,} sales misses by {linear_on_sample:.2%}. Its kernel measures similarity with a distance over all 27 inputs, "
    "so it suffers from the same dilution as k-NN in chapter 6.",
    plain="it draws a flexible tube through the data and only listens to the sales that fall outside it. Clever, but slow on big tables.",
    topics=["SVR"],
)
explain(
    "k-NN regression",
    why="it is the appraiser's method, automated: find the most similar homes that sold and average their prices. There is "
    "nothing to train. Everything depends on what 'similar' means, that is, on which columns enter the distance.",
    good="a few columns that truly define similarity: where the home is, how big, how old, in what state.",
    bad="feeding it every available column (the curse of dimensionality).",
    here=f"with all 27 inputs in the distance, k-NN misses by {knn_all:.2%}, no better than the appraiser's rule ({floor_score['MAPE']:.2%}). With only the five physical "
    f"columns an appraiser matches on (size, the two coordinates, age, condition) and the type of property, it misses by {knn_physical:.2%}. Adding one more "
    f"column to those, the neighbourhood's price level, gives {knn_score['MAPE']:.2%}. That last version is the one entered in the comparison"
    + (
        ", and it still trails linear regression: averaging twelve neighbours cannot adjust for the differences that remain between them."
        if knn_score["MAPE"] > ols_score["MAPE"]
        else "."
    ),
    plain="to value a home, find the twelve most similar ones that sold and average them. It works when 'similar' is defined with care.",
    topics=["k-NN regression"],
)
explain(
    "MLP regressor",
    why="a multi-layer perceptron passes the inputs through layers of simple units, each a weighted sum followed by a bend. "
    "With enough units it can approximate any shape. On tables of this size it rarely beats boosted trees and needs more care.",
    good="scaled inputs, a validation set to stop training in time, and an error at least as good as the linear model it contains.",
    bad="an error above the linear model's: the network has not even found the straight-line solution.",
    here=f"two hidden layers of 64 and 32 units ({n_weights:,} weights) stop after {net.n_iter_} passes over the data and miss by {mlp_score['MAPE']:.2%}, against "
    f"{plain27_mape:.2%} for linear regression. "
    + (
        "It does not reach the linear model: with about ten thousand sales, a few thousand weights are hard to pin down, and the exact "
        "log-linear structure that linear regression gets for free has to be learned."
        if mlp_score["MAPE"] > plain27_mape
        else "It edges past the linear model."
    ),
    plain="a small neural network. Powerful in principle, but on a table of twelve thousand sales the simpler models are both easier and better.",
    topics=["MLP regressor"],
)

# %% [markdown]
# ### An honest exam: which sales does the model get tested on?
#
# So far a random fifth of the sales was held out. That answers "how well does the model value a home in a
# neighbourhood it already knows?". The fund also buys in neighbourhoods where it has never bought. The way the
# data are split has to match the question.

# %%
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, cross_val_predict

X_fit, y_fit = pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid])  # every sale the models may learn from
groups = X_fit["neighbourhood"]
schemes = {
    "5 random folds": KFold(5, shuffle=True, random_state=SEED),
    "5 folds of whole neighbourhoods": GroupKFold(5),
    "one neighbourhood left out at a time": LeaveOneGroupOut(),
}
light = LGBMRegressor(
    n_estimators=300,
    learning_rate=0.08,
    num_leaves=31,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    n_jobs=2,
    random_state=SEED,
    verbose=-1,
)
lin_cv = "Linear regression (neighbourhood as one number)"
cv_models = {"Appraiser's rule": M.CompsRule(), lin_cv: F.make_model(LinearRegression()), "LightGBM": F.make_model(light)}
cv_pred = {
    (m, s): cross_val_predict(model, X_fit, y_fit, cv=cv, groups=groups)
    for m, model in cv_models.items()
    for s, cv in schemes.items()
}
cv_table = pd.DataFrame({s: {m: mape_of(y_fit, cv_pred[(m, s)]) for m in cv_models} for s in schemes})
guide(cv_table.map("{:.2%}".format).rename_axis("model").reset_index())
ape = lambda pred: (np.abs(pred - y_fit) / y_fit)  # noqa: E731
by_hood = pd.DataFrame(
    {
        "known neighbourhood": ape(cv_pred[("LightGBM", "5 random folds")]).groupby(groups).mean(),
        "neighbourhood never seen": ape(cv_pred[("LightGBM", "one neighbourhood left out at a time")])
        .groupby(groups)
        .mean(),
    }
).sort_values("neighbourhood never seen")
fig, ax = plt.subplots(figsize=(10.4, 3.4))
ax.bar(by_hood.index, by_hood["neighbourhood never seen"], color=ORANGE, label="when the neighbourhood was left out")
ax.bar(by_hood.index, by_hood["known neighbourhood"], color=BLUE, label="when it was in the training data")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.tick_params(axis="x", rotation=90, labelsize=7), ax.legend(
    frameon=False, fontsize=8
)
ax.set_title("LightGBM: valuation error (MAPE) in each of the 40 neighbourhoods", loc="left")
plt.show()

# leave-one-out at the level of one sale: for least squares it needs no refitting, only each sale's leverage
leverage = ols.get_influence().hat_matrix_diag
loo_resid = ols.resid / (1 - leverage)
in_sample, loo = float(np.mean(np.abs(np.exp(-ols.resid) - 1))), float(np.mean(np.abs(np.exp(-loo_resid) - 1)))
ten_fold = mape_of(
    y_train,
    np.exp(cross_val_predict(LinearRegression(), D_train, np.log(y_train), cv=KFold(10, shuffle=True, random_state=SEED))),
)
random_s, grouped_s, logo_s = list(schemes)
worst = by_hood.index[-1]
explain(
    "Grouped cross-validation, by neighbourhood",
    why="with random folds, the model is tested on homes whose neighbours it trained on: it already knows what that "
    "neighbourhood is worth. If the real use includes new neighbourhoods, whole neighbourhoods have to be held out together, "
    "otherwise the measured error is a promise the model cannot keep.",
    good="similar errors under both splits: the model has learned what makes a place valuable, not just the name of each place.",
    bad="a large gap, as here. The model leans on the identity of the neighbourhood.",
    here=f"LightGBM misses by {cv_table.loc['LightGBM', random_s]:.2%} with random folds and by {cv_table.loc['LightGBM', grouped_s]:.2%} when whole neighbourhoods are held "
    f"out; linear regression goes from {cv_table.loc[lin_cv, random_s]:.2%} to {cv_table.loc[lin_cv, grouped_s]:.2%}, and the appraiser's rule, "
    f"which has nothing but the neighbourhood's own history, from {cv_table.loc[RULE, random_s]:.2%} to "
    f"{cv_table.loc[RULE, grouped_s]:.2%}. For the fund: in a neighbourhood with no sales history, expect the model to miss by "
    f"about {cv_table.loc['LightGBM', logo_s]:.0%}, not {cv_table.loc['LightGBM', random_s]:.0%}, and price the bid accordingly. (The readable finalist, with one intercept per "
    "neighbourhood, has no answer at all for a new neighbourhood, which is why this comparison uses the version that receives the neighbourhood as a number.)",
    plain="testing a model on homes next door to the ones it studied flatters it. Hide whole neighbourhoods and you see how it copes somewhere new.",
    topics=["grouped cross-validation (by neighbourhood)"],
)
explain(
    "Leave-one-out",
    why="the most thorough split leaves out a single unit, trains on all the rest, and repeats for every unit. Nothing is wasted "
    "and there is no luck in how folds were drawn. The unit can be one sale or, as in the chart, one neighbourhood.",
    good="for one sale at a time: an estimate close to 10-fold cross-validation, at a fraction of the cost when a shortcut exists. "
    "For one group at a time: a per-group error that shows where the model cannot be trusted.",
    bad="leaving out one sale at a time with a slow model (one fit per sale), or reading it as a test of new neighbourhoods: "
    "the left-out sale's neighbours are all still in the training data.",
    here=f"one sale at a time, for linear regression: the {len(y_train):,} fits are obtained from a single one, because least squares gives each left-out error as the "
    f"ordinary residual divided by one minus the sale's leverage. The in-sample miss is {in_sample:.3%}, leave-one-out gives {loo:.3%} and 10-fold cross-validation "
    f"{ten_fold:.3%}. One neighbourhood at a time (40 fits per model): LightGBM misses by {cv_table.loc['LightGBM', logo_s]:.2%} overall, from {by_hood['neighbourhood never seen'].iloc[0]:.0%} "
    f"in the easiest neighbourhood to {by_hood['neighbourhood never seen'].iloc[-1]:.0%} in {worst}.",
    plain="hide one sale, value it with everything else, repeat for every sale. Or hide one whole neighbourhood at a time, which is the harder and more honest exam.",
    topics=["leave-one-out"],
)

# %% [markdown]
# ### Tuning the leader, and the league table

# %%
from sklearn.model_selection import GridSearchCV

leader = min((n for n in board if board[n]["family"] not in ("rule", "truth")), key=lambda n: board[n]["MAPE"])
grid = {"regressor__model__depth": [4, 6, 8], "regressor__model__learning_rate": [0.03, 0.06, 0.12]}
start = clock.time()
search = GridSearchCV(
    F.make_model(M.zoo(SEED)["CatBoost"][0]),
    grid,
    cv=KFold(3, shuffle=True, random_state=SEED),
    scoring="neg_mean_absolute_percentage_error",
).fit(X_train, y_train)
tuned_mape, tuned_seconds = mape_of(y_valid, search.predict(X_valid)), clock.time() - start
grid_results = pd.DataFrame(search.cv_results_["params"]).assign(error=-search.cv_results_["mean_test_score"])
grid_results.columns = ["depth", "learning rate", "cross-validated MAPE"]

league = pd.DataFrame(
    {n: {k: v for k, v in r.items() if k not in ("pred", "model")} for n, r in board.items()}
).T.sort_values("MAPE")
league[["MAE", "MedAE", "RMSE", "MAPE", "RMSLE", "R²", "MAPE vs fair value", "seconds"]] = league[
    ["MAE", "MedAE", "RMSE", "MAPE", "RMSLE", "R²", "MAPE vs fair value", "seconds"]
].astype(float)
family_colour = {
    "rule": GREY,
    "truth": INK,
    "linear": BLUE,
    "tree": AMBER,
    "ensemble": GREEN,
    "kernel": PINK,
    "neighbours": PINK,
    "neural": PINK,
}
fig, ax = plt.subplots(figsize=(9.4, 5.2))
ordered = league.iloc[::-1]
ax.barh(ordered.index, ordered["MAPE"], color=[family_colour[f] for f in ordered["family"]])
ax.scatter(
    ordered["MAPE vs fair value"],
    ordered.index,
    color=INK,
    marker="D",
    s=22,
    zorder=3,
    label="miss against the fair value (simulator only)",
)
ax.axvline(ceiling_score["MAPE"], color=INK, ls=":", lw=1), ax.axvline(floor_score["MAPE"], color=GREY, ls=":", lw=1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.set_xlabel("average miss on validation sales (MAPE)"), ax.legend(
    frameon=False, fontsize=8, loc="lower right"
)
ax.set_title("The league table: every model on the same validation sales", loc="left")
plt.show()
show = league.drop(index="Fair value (ceiling)")[["family", "MAE", "MAPE", "RMSE", "R²", "MAPE vs fair value"]]
guide(
    show.assign(
        MAE=show["MAE"].map("${:,.0f}".format),
        MAPE=show["MAPE"].map("{:.2%}".format),
        RMSE=show["RMSE"].map("${:,.0f}".format),
        **{"R²": show["R²"].map("{:.3f}".format), "MAPE vs fair value": show["MAPE vs fair value"].map("{:.2%}".format)},
    )
    .rename_axis("model")
    .reset_index()
)
models_only = league[~league["family"].isin(["rule", "truth"])]
winner, runner_up = models_only.index[0], models_only.index[1]
default_cb = board["CatBoost"]["MAPE"]
explain(
    "Grid search on the leader",
    why="the leader so far ran with settings chosen by hand. A grid search tries every combination of a few values, scores "
    "each by cross-validation on the training sales, and refits the best. It tells whether more accuracy is on offer for free.",
    good="a best combination in the middle of the grid, and a gain large enough to be worth the extra training time.",
    bad="a best combination on the edge of the grid (widen it), or a gain smaller than the differences between folds.",
    here=f"the leader after the first round is {leader}. Nine combinations of depth and learning rate, three folds each: the best is depth "
    f"{search.best_params_['regressor__model__depth']} with a rate of {search.best_params_['regressor__model__learning_rate']}, at {-search.best_score_:.2%} in cross-validation; the worst of the "
    f"nine scores {grid_results['cross-validated MAPE'].max():.2%}. On the validation sales the tuned model misses by {tuned_mape:.2%} against {default_cb:.2%} with "
    f"the hand-set values: {'a gain of' if tuned_mape < default_cb else 'a loss of'} {abs(default_cb - tuned_mape) * 100:.2f} points, for {tuned_seconds:.0f} seconds of search. "
    + ("The hand-set values stay." if tuned_mape >= default_cb - 0.0005 else "The tuned values are kept."),
    plain="try nine settings instead of one and keep the best. Worth doing, and usually worth less than people hope.",
)
explain(
    "The league table",
    why="every model has now valued the same validation sales. One table, sorted by the measure that matters, with the floor and "
    "the ceiling on it, is the summary of the chapter.",
    good="models bunched near the ceiling: the data have given what they had, and the choice can be made on other grounds.",
    bad="the best model still far from the ceiling (something learnable is being missed) or no model clearly beating the baseline (the project is not worth deploying).",
    here=f"the appraiser's rule misses by {floor_score['MAPE']:.1%} and the ceiling is {ceiling_score['MAPE']:.1%}. The best model is {winner} at {models_only['MAPE'].iloc[0]:.2%}, then "
    f"{runner_up} at {models_only['MAPE'].iloc[1]:.2%}. Only {int((models_only['MAPE'] < ols_score['MAPE']).sum())} of the {len(models_only)} models beat linear regression's "
    f"{ols_score['MAPE']:.2%}: {', '.join(models_only.index[models_only['MAPE'] < ols_score['MAPE']])}. The diamonds are the measure a real project never has: the miss against the fair value. There the spread between models is wider, "
    f"from {models_only['MAPE vs fair value'].min():.2%} for {models_only['MAPE vs fair value'].idxmin()} to {models_only['MAPE vs fair value'].max():.2%} for "
    f"{models_only['MAPE vs fair value'].idxmax()}: "
    "negotiation luck hides most of the difference between a good and a mediocre model when they are scored against sale prices.",
    plain="all the contestants, ranked. The best are close to the best possible, and the gap between them is smaller than it looks important.",
)

# %%
ape_of = lambda name: np.abs(board[name]["pred"] - y_valid.to_numpy()) / y_valid.to_numpy()  # noqa: E731
duel = {}
for rival in ("Linear regression", runner_up, "Appraiser's rule (baseline)"):
    low, high, _ = stats.bootstrap_ci(
        lambda a, b: a.mean() - b.mean(), ape_of(rival), ape_of(winner), n_boot=2000, seed=SEED
    )
    duel[rival] = {"difference": board[rival]["MAPE"] - board[winner]["MAPE"], "low": low, "high": high}
fold_scores = {"winner": [], "linear": []}
ten = KFold(10, shuffle=True, random_state=SEED)
for tr_i, te_i in ten.split(X_fit):
    for key, make in (("winner", lambda: F.make_model(M.zoo(SEED)[winner][0])), ("linear", F.linear_model)):
        fold_scores[key].append(
            mape_of(y_fit.iloc[te_i], make().fit(X_fit.iloc[tr_i], y_fit.iloc[tr_i]).predict(X_fit.iloc[te_i]))
        )
fold_gap = np.array(fold_scores["linear"]) - np.array(fold_scores["winner"])
corrected = compare.corrected_resampled_t(
    np.array(fold_scores["linear"]), np.array(fold_scores["winner"]), n_train=len(X_fit) * 9 // 10, n_test=len(X_fit) // 10
)
gap_normal = float(st.shapiro(fold_gap).pvalue)
vs_lin = duel["Linear regression"]
explain(
    "Is the winner really better?",
    why="two models scored on the same sales will never tie exactly. Before paying for the more complex one, the difference "
    "has to be told apart from the luck of which sales landed in the validation set.",
    good="an interval for the difference that excludes zero, and a difference large enough to matter in dollars.",
    bad="declaring a winner on a difference whose interval includes zero.",
    here=f"Assumptions: ✓ both models value the same {len(y_valid):,} validation sales, so the comparison is paired. ✓ sales are resampled 2,000 times with replacement "
    f"(bootstrap), which needs no normality. {'✓' if gap_normal > 0.05 else '✗'} for the fold-based test, the ten fold differences look normal (Shapiro-Wilk p {gap_normal:.2f}); "
    f"✗ they are not independent, which is why the corrected version of the t-test is used. Result: {winner} beats linear regression by {vs_lin['difference'] * 100:.2f} points of MAPE "
    f"(95% interval {vs_lin['low'] * 100:.2f} to {vs_lin['high'] * 100:.2f}); over ten folds the corrected t = {corrected['statistic']:.2f}, p {stats.fmt_p(corrected['p'])}. Against the "
    f"runner-up, {runner_up}, the gap is {duel[runner_up]['difference'] * 100:.2f} points (interval {duel[runner_up]['low'] * 100:.2f} to {duel[runner_up]['high'] * 100:.2f}); against the "
    f"appraiser's rule, {duel[RULE_BASE]['difference'] * 100:.1f} points. Effect size: on a home of {usd(y_valid.median())} the gain over linear regression "
    f"is about {usd(vs_lin['difference'] * y_valid.median())} of valuation error.",
    plain="the best model beats the simple one by a margin that is not luck. Whether that margin is worth its complexity is a question about money, and chapter 10 answers it.",
)
explain(
    "Occam's razor: two finalists",
    why="when two models perform alike, the simpler one is cheaper to run, to explain to an investment committee and to "
    "monitor. When the complex one is better, the question becomes what the difference is worth.",
    good="choosing the simple model when the gain of the complex one is within noise, and pricing the gain when it is not.",
    bad="choosing the model at the top of the table by reflex, or the simple one out of habit.",
    here=f"the difference between {winner} and linear regression is real ({vs_lin['difference'] * 100:.2f} points, interval excluding zero) and small against sale prices. "
    f"Against the fair value it is larger: {board[winner]['MAPE vs fair value']:.2%} against {board['Linear regression']['MAPE vs fair value']:.2%}. Both go forward: linear regression "
    "because a person can read it (chapter 8 audits its assumptions), and the boosted model because it is the more accurate. Chapter 10 measures in dollars which one "
    "the fund should buy with.",
    plain="the complex model wins, by a little. We keep both in play until we can say what 'a little' is worth in money.",
    topics=["Occam's razor"],
)

# %% [markdown]
# ## 8 · Evaluation: opening the test set
#
# The 4,000 sales set aside in chapter 4 have not been used for anything. The three finalists are refitted on all
# the other sales and value them once. Then the readable finalist, linear regression, is audited: a linear model
# makes assumptions, and each has a test.

# %%
chapter("8 · Evaluation: opening the test set")
finalists = {
    "Appraiser's rule": M.CompsRule().fit(X_fit, y_fit),
    "Linear regression": F.linear_model().fit(X_fit, y_fit),
    winner: F.make_model(M.zoo(SEED)[winner][0]).fit(X_fit, y_fit),
}
pred_test = {name: model.predict(X_test) for name, model in finalists.items()} | {
    "Fair value (ceiling)": fair_test.to_numpy()
}
n_weights_linear = len(finalists["Linear regression"].regressor_.named_steps["frame"].columns_) + 1


def adjusted_r2(r2: float, n: int, k: int) -> float:
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)


scores = pd.DataFrame(
    {name: measure(y_test, pred) | {"MSE": mean_squared_error(y_test, pred)} for name, pred in pred_test.items()}
).T
scores = scores[["MAE", "MedAE", "MSE", "RMSE", "MAPE", "RMSLE", "R²"]]
scores["MAPE vs fair value"] = [mape_of(fair_test, pred) for pred in pred_test.values()]
adj_linear = adjusted_r2(scores.loc["Linear regression", "R²"], len(y_test), n_weights_linear)
low_w, high_w, _ = stats.bootstrap_ci(
    lambda y, p: np.mean(np.abs(p - y) / y), y_test.to_numpy(), pred_test[winner], n_boot=2000, seed=SEED
)
meaning = pd.DataFrame(
    [
        (
            "MAE",
            "by how many dollars is a valuation off, on average?",
            "dollars",
            "every miss counts in proportion to its size",
        ),
        ("MedAE", "what is the typical miss? (half are smaller)", "dollars", "ignores how bad the worst misses are"),
        ("MSE", "the average squared miss", "dollars squared", "dominated by the largest misses; hard to read"),
        ("RMSE", "the square root of the MSE", "dollars", "above the MAE whenever some misses are much larger than others"),
        (
            "MAPE",
            "by what percentage of the price is a valuation off?",
            "percent",
            "treats a small flat and a mansion alike; punishes overvaluing a cheap home",
        ),
        (
            "RMSLE",
            "the typical miss on the log scale",
            "about a percentage",
            "over- and undervaluing by the same factor count the same",
        ),
        (
            "R²",
            "what share of the variation in prices does the model explain?",
            "0 to 1",
            "depends on how varied the homes are, not only on the model",
        ),
    ],
    columns=["metric", "the question it answers", "unit", "what to keep in mind"],
)
money_cols, pct_cols = ["MAE", "MedAE", "RMSE"], ["MAPE", "MAPE vs fair value"]
shown = scores.assign(
    **{c: scores[c].map("${:,.0f}".format) for c in money_cols},
    **{c: scores[c].map("{:.2%}".format) for c in pct_cols},
    MSE=scores["MSE"].map("{:.3g}".format),
    RMSLE=scores["RMSLE"].map("{:.4f}".format),
    **{"R²": scores["R²"].map("{:.3f}".format)},
)
guide(meaning)
guide(shown.rename_axis("valuations by").reset_index())

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))
pick = np.random.default_rng(SEED).choice(len(y_test), 1500, replace=False)
axes[0].scatter(y_test.to_numpy()[pick] / 1e3, pred_test[winner][pick] / 1e3, s=5, alpha=0.4, color=GREEN)
lim = [80, 1500]
axes[0].plot(lim, lim, color=INK, lw=0.8), axes[0].set_xscale("log"), axes[0].set_yscale("log"), axes[0].set_xlim(
    lim
), axes[0].set_ylim(lim)
axes[0].set_xlabel("price paid, thousands"), axes[0].set_ylabel("valuation, thousands"), axes[0].set_title(
    f"{winner}: valuation against price", loc="left"
)
for name, colour in (("Appraiser's rule", GREY), ("Linear regression", BLUE), (winner, GREEN)):
    axes[1].hist(
        pred_test[name] / y_test - 1, bins=np.linspace(-0.5, 0.5, 61), histtype="step", lw=1.5, color=colour, label=name
    )
axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:+.0%}"), axes[1].set_yticks([]), axes[1].legend(
    frameon=False, fontsize=7.5
)
axes[1].set_xlabel("valuation above (+) or below (-) the price paid"), axes[1].set_title(
    "How far off, and in which direction", loc="left"
)
bands = pd.qcut(y_test, 5, labels=["cheapest fifth", "2nd", "3rd", "4th", "dearest fifth"])
by_band_test = pd.DataFrame(
    {
        name: (np.abs(pred_test[name] - y_test) / y_test).groupby(bands, observed=True).mean()
        for name in ("Appraiser's rule", "Linear regression", winner)
    }
)
by_band_test.plot.bar(ax=axes[2], color=[GREY, BLUE, GREEN], width=0.8, legend=False)
axes[2].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[2].tick_params(axis="x", rotation=0, labelsize=7.5), axes[
    2
].set_xlabel("")
axes[2].set_title("Error (MAPE) by price of the home", loc="left")
plt.show()

rule_s, lin_s, win_s, top_s = (
    scores.loc[n] for n in ("Appraiser's rule", "Linear regression", winner, "Fair value (ceiling)")
)
explain(
    "MAE and MedAE: the miss in dollars",
    why="the mean absolute error is the plainest summary: add up how far off each valuation is and divide by the number of "
    "homes. The median absolute error is the miss of the middle home. Comparing the two shows whether a few bad valuations "
    "are dragging the average.",
    good="an MAE well below the baseline's and close to the ceiling's; a MedAE not far below the MAE.",
    bad="an MAE far above the MedAE: most valuations are fine and a few are disasters, which is what hurts a buyer.",
    here=f"on the {len(y_test):,} test sales the appraiser's rule is off by {usd(rule_s['MAE'])} on average, linear regression by {usd(lin_s['MAE'])}, {winner} by "
    f"{usd(win_s['MAE'])}, and the fair value itself by {usd(top_s['MAE'])}. The typical (median) miss of {winner} is {usd(win_s['MedAE'])}: the average is "
    f"{win_s['MAE'] / win_s['MedAE']:.1f} times the median, because prices are skewed and so are the misses.",
    plain="on average the best model is off by about thirty thousand dollars on a home, and most of that is haggling nobody can predict.",
    topics=["MAE", "MedAE (median absolute error)"],
)
explain(
    "MSE and RMSE: when large misses matter more",
    why="squaring the misses before averaging makes one miss of 200,000 count as much as a hundred misses of 20,000. The MSE "
    "is what least squares minimises; its square root, the RMSE, brings it back to dollars.",
    good="an RMSE only moderately above the MAE.",
    bad="an RMSE several times the MAE: a few valuations are wildly wrong. Also bad: comparing RMSE between markets with different price levels.",
    here=f"the RMSE of {winner} is {usd(win_s['RMSE'])} against an MAE of {usd(win_s['MAE'])}; for the appraiser's rule {usd(rule_s['RMSE'])} against {usd(rule_s['MAE'])}. "
    f"The MSE itself is {win_s['MSE']:.3g} dollars squared, a number nobody can picture, which is why the RMSE is reported. The ceiling's RMSE is {usd(top_s['RMSE'])}: "
    "even perfect valuations have large squared misses on expensive homes.",
    plain="the same idea as the average miss, but big mistakes are punished much harder.",
    topics=["MSE", "RMSE"],
)
explain(
    "MAPE and RMSLE: the miss as a percentage",
    why="a miss of 30,000 dollars is 20% of a small flat and 3% of a large house. Percentage measures put every home on the same "
    "footing. MAPE averages the percentage misses. RMSLE works on logs, so valuing a home at half its price and at double its "
    "price count the same, whereas for MAPE they are 50% and 100%.",
    good="a MAPE close to the ceiling's; an RMSLE close to the planted negotiation noise.",
    bad="using MAPE when prices can be near zero (it explodes), or forgetting that it is gentler on undervaluing than on overvaluing.",
    here=f"MAPE on the test sales: {rule_s['MAPE']:.2%} for the appraiser's rule, {lin_s['MAPE']:.2%} for linear regression, {win_s['MAPE']:.2%} for {winner} (95% interval "
    f"{low_w:.2%} to {high_w:.2%}), {top_s['MAPE']:.2%} for the ceiling. RMSLE: {rule_s['RMSLE']:.4f}, {lin_s['RMSLE']:.4f}, {win_s['RMSLE']:.4f} and {top_s['RMSLE']:.4f}. "
    f"The validation figures of chapter 7 were {board[RULE_BASE]['MAPE']:.2%}, {board['Linear regression']['MAPE']:.2%} and {board[winner]['MAPE']:.2%}: "
    "the test confirms them, so nothing was overfitted to the validation set while choosing.",
    plain="the best model is off by under 8% of the price on average, and a perfect valuer would still be off by almost 7%.",
    topics=["MAPE", "RMSLE"],
)

# %%
rng = np.random.default_rng(SEED)
r2_rows = []
for extra_cols in (0, 50, 200, 500):
    junk_a, junk_b = rng.normal(size=(len(D_train), extra_cols)), rng.normal(size=(len(D_valid), extra_cols))
    fit = sm.OLS(np.log(y_train).to_numpy(), np.c_[np.ones(len(D_train)), D_train.to_numpy(), junk_a]).fit()
    out_r2 = r2_score(np.log(y_valid), fit.predict(np.c_[np.ones(len(D_valid)), D_valid.to_numpy(), junk_b]))
    r2_rows.append(
        {
            "meaningless columns added": extra_cols,
            "R² on training sales": fit.rsquared,
            "adjusted R² on training sales": fit.rsquared_adj,
            "R² on validation sales": out_r2,
        }
    )
r2_table = pd.DataFrame(r2_rows).set_index("meaningless columns added")
guide(r2_table.map("{:.4f}".format).reset_index())
explain(
    "R² and adjusted R²",
    why="R² is the share of the variation in prices that the model accounts for: 0 means no better than quoting the average "
    "price for every home, 1 means perfect. It has a flaw: on the data used for fitting it can only go up when a column is "
    "added, even a meaningless one. Adjusted R² charges for every column, so it falls when a column does not pay its way.",
    good="an R² that holds on unseen sales, and an adjusted R² close to the plain one.",
    bad="choosing columns by training R²: it rewards every addition. Also: reading a high R² as 'accurate enough' without looking at the miss in dollars.",
    here=f"on the test sales R² is {rule_s['R²']:.3f} for the appraiser's rule, {lin_s['R²']:.3f} for linear regression and {win_s['R²']:.3f} for {winner}; the ceiling is {top_s['R²']:.3f}. "
    f"Linear regression uses {n_weights_linear} weights, and its adjusted R² on the test sales is {adj_linear:.3f}. The table shows the flaw (on the log scale the model is "
    f"fitted in): adding 500 columns of random numbers raises training R² from {r2_table.iloc[0, 0]:.4f} to {r2_table.iloc[-1, 0]:.4f}, while adjusted R² goes from {r2_table.iloc[0, 1]:.4f} "
    f"to {r2_table.iloc[-1, 1]:.4f} and R² on validation sales from {r2_table.iloc[0, 2]:.4f} to {r2_table.iloc[-1, 2]:.4f}.",
    plain="R² says how much of the differences in price the model explains. Add junk columns and it creeps up anyway; the adjusted version is not fooled.",
    topics=["R²", "adjusted R²"],
)

# %% [markdown]
# ### Auditing the linear model
#
# Least squares promises the best straight-line fit under four conditions: the relation really is a straight
# line, the errors are equally wide everywhere, one error says nothing about the next, and no column is a
# near-copy of others. Each condition has a test. To show what failing looks like, the audit also runs on a
# **naive** model that most people would write first: price in dollars against the raw columns, with no logs and no dates.

# %%
order_idx = X_train.sort_index().index  # the registry order: by date of sale
A = sm.add_constant(D_train.loc[order_idx])
y_log = np.log(y_train.loc[order_idx])
audited = sm.OLS(y_log, A).fit()
raw_cols = [
    "living_area",
    "bedrooms",
    "bathrooms",
    "rooms_total",
    "garage",
    "pool",
    "renovated",
    "distance_km",
    "school_rating",
]
raw = X_train.loc[order_idx, raw_cols].assign(
    age=D_train.loc[order_idx, "age"], condition=D_train.loc[order_idx, "condition"]
)
naive = sm.OLS(y_train.loc[order_idx], sm.add_constant(raw)).fit()
few = [0] + [
    list(A.columns).index(c) for c in ("log_area", "age", "condition", "sale_month")
]  # White's test on the main inputs: with all 60 it needs 1,800 cross-products
bp_naive, bp_log = diagnostics.breusch_pagan(naive), diagnostics.breusch_pagan(audited)
white_naive, white_log = diagnostics.white(naive, [0, 1, 10, 11]), diagnostics.white(audited, few)
robust = audited.get_robustcov_results("HC3")
se_plain, se_robust = float(audited.bse["log_area"]), float(robust.bse[list(A.columns).index("log_area")])

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
some = np.random.default_rng(SEED).choice(len(order_idx), 2500, replace=False)
axes[0].scatter(naive.fittedvalues.to_numpy()[some] / 1e3, naive.resid.to_numpy()[some] / 1e3, s=4, alpha=0.4, color=ORANGE)
axes[0].axhline(0, color=INK, lw=0.8), axes[0].set_xlabel("valuation, thousands of dollars"), axes[0].set_ylabel(
    "error, thousands"
)
axes[0].set_title("Naive model: a fan", loc="left")
axes[1].scatter(audited.fittedvalues.to_numpy()[some], audited.resid.to_numpy()[some], s=4, alpha=0.4, color=BLUE)
axes[1].axhline(0, color=INK, lw=0.8), axes[1].set_xlabel("valuation (log)"), axes[1].set_ylabel("error (log)"), axes[
    1
].set_title("Log model: nearly even", loc="left")
size_band = pd.qcut(D_train.loc[order_idx, "log_area"], 8)
spread_by_size = audited.resid.groupby(size_band, observed=True).std()
axes[2].plot(range(1, 9), spread_by_size.to_numpy(), marker="o", color=BLUE, label="spread of the log model's errors")
axes[2].plot(
    range(1, 9),
    truth.loc[order_idx, "noise_sd"].groupby(size_band, observed=True).mean().to_numpy(),
    color=GREY,
    ls="--",
    label="planted negotiation noise",
)
axes[2].set_xlabel("homes from smallest to largest, in eighths"), axes[2].legend(frameon=False, fontsize=7.5), axes[
    2
].set_title("Errors widen with size", loc="left")
plt.show()

bp_log.assumptions = [("the errors need not be normal", True, "the studentised version of the test is used")]
bp_log.show(
    "Heteroscedasticity and the Breusch-Pagan test",
    why="least squares assumes the errors are equally wide for every home (homoscedasticity). When they widen with size or price "
    "(heteroscedasticity), the valuations are still right on average, but the model's stated uncertainty is wrong: too "
    "confident for large homes, and the standard errors of its weights can no longer be trusted. Breusch-Pagan checks it by "
    "asking whether the squared errors can be predicted from the model's own inputs.",
    good="a p-value above 0.05, or a small p-value with a negligible share of the spread explained.",
    bad="a fan shape in the chart of errors against valuations, and a large share explained.",
    here=f"The naive model in dollars is the textbook fan: Breusch-Pagan = {bp_naive.statistic:,.0f}, p {stats.fmt_p(bp_naive.p)}, with the inputs explaining {bp_naive.effect:.1%} of the "
    f"spread of its errors. Taking logs removes most of it, not all: the inputs still explain {bp_log.effect:.1%}, because the simulator makes negotiation noise grow with size (right-hand chart: "
    f"the spread of the errors goes from {spread_by_size.iloc[0]:.3f} for the smallest homes to {spread_by_size.iloc[-1]:.3f} for the largest). For the fund: a single 'plus or minus 8%' "
    "for every home understates the risk on large homes, which is why chapter 7 built ranges with quantile regression.",
    plain="the model is surer about small flats than about big houses, and it should say so. This test checks whether the size of the errors depends on the kind of home.",
    topics=["heteroscedasticity", "Breusch-Pagan"],
)
white_log.assumptions = [("squares and products of the inputs are included", True, "on the four main inputs")]
white_log.show(
    "White's test, and what to do about it",
    why="Breusch-Pagan only looks for spread that grows in a straight line with the inputs. White's test adds their squares "
    "and products, so it also catches spread that changes along a curve or only for certain combinations.",
    good="agreement with Breusch-Pagan. When White rejects and Breusch-Pagan does not, the spread changes in a non-linear way.",
    bad="none specific; with many inputs it needs so many products that it is run on the main ones.",
    here=f"For the naive model White = {white_naive.statistic:,.0f} (p {stats.fmt_p(white_naive.p)}, {white_naive.effect:.1%} of the spread explained). The remedy for the weights is "
    f"cheap: heteroscedasticity-robust standard errors. The elasticity of price to area is {audited.params['log_area']:.3f} either way; its standard error is {se_plain:.4f} by the "
    f"classical formula and {se_robust:.4f} with the robust one, {se_robust / se_plain - 1:+.0%}. "
    + (
        "The interval in chapter 7's chart was that much too narrow."
        if se_robust > se_plain * 1.02
        else "Heteroscedasticity of this size does almost no harm to the weights. The harm is in the valuation range of each home, which is where the fund's money is."
    ),
    plain="a more thorough version of the previous check. The fix is not to change the model but to be honest about how sure it is.",
    topics=["White's test"],
)

# %%
time_cols = ["sale_month", "months_after_break", "log_area_after_break"]
no_dates = sm.OLS(y_log, A.drop(columns=time_cols)).fit()
dw_no, dw_yes = diagnostics.durbin_watson(no_dates), diagnostics.durbin_watson(audited)
bg_no, bg_yes = diagnostics.breusch_godfrey(no_dates, lags=3), diagnostics.breusch_godfrey(audited, lags=3)
monthly_resid = pd.DataFrame(
    {
        "model without dates": no_dates.resid.groupby(X_train.loc[order_idx, "sale_month"]).mean(),
        "model with dates": audited.resid.groupby(X_train.loc[order_idx, "sale_month"]).mean(),
    }
)
fig, ax = plt.subplots(figsize=(8.6, 3.2))
monthly_resid.plot(ax=ax, color=[ORANGE, BLUE], marker="o", ms=3)
ax.axhline(0, color=INK, lw=0.8), ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}"), ax.set_xlabel(
    "month of sale"
), ax.legend(frameon=False, fontsize=8)
ax.set_title("Average error of the sales of each month", loc="left")
plt.show()
explain(
    "Durbin-Watson",
    why="when sales are listed in date order, the error of one sale should say nothing about the next. If the model misses "
    "something that moves over time, its errors come in runs: too low for months, then too high. Durbin-Watson measures that "
    "with one number between 0 and 4.",
    good="a value near 2: no link between consecutive errors.",
    bad="a value well below 2 (errors repeat: something time-related is missing) or well above 2 (errors alternate).",
    here=f"Assumptions: ✓ the sales are in the order they happened. Result: a model that ignores the date scores {dw_no['dw']:.2f}, which corresponds to a correlation of "
    f"{dw_no['rho']:.2f} between one error and the next: in the chart its monthly errors run from {monthly_resid.iloc[:, 0].min():+.1%} to {monthly_resid.iloc[:, 0].max():+.1%}, following the "
    f"market. With the month and the turn in the model, Durbin-Watson is {dw_yes['dw']:.2f} (correlation {dw_yes['rho']:.2f}). Effect size: the correlation itself. For the fund: "
    "a model without dates would overvalue everything bought after the peak.",
    plain="if the model's mistakes come in streaks over time, it is missing something that changes with time. Here that something was the market itself.",
    topics=["Durbin-Watson"],
)
bg_yes.assumptions = [("sales in date order", True, f"{len(order_idx):,} sales, three lags")]
bg_yes.show(
    "Breusch-Godfrey",
    why="Durbin-Watson only looks one step back and gives no p-value of its own. Breusch-Godfrey regresses each error on the "
    "few before it and tests whether they help, so it covers several lags and works when the model contains trends.",
    good="a p-value above 0.05, or a tiny share explained.",
    bad="a small p-value with a share explained of several percent: there is a time pattern left to model.",
    here=f"Without dates the test gives {bg_no.statistic:,.0f} (p {stats.fmt_p(bg_no.p)}): earlier errors explain {bg_no.effect:.1%} of the next one. With dates, what is left is "
    f"{'still detectable' if bg_yes.p < 0.05 else 'no longer detectable'} and {bg_yes.effect_size} in size: the simulator's month-to-month market shocks, which a trend line cannot follow "
    "and which only a fresh sale could reveal.",
    plain="a formal version of the streak check, looking three sales back instead of one.",
    topics=["Breusch-Godfrey"],
)

# %%
reset_naive, reset_log = diagnostics.reset(naive), diagnostics.reset(audited)
chow_cols = [c for c in Z_train.columns if c not in ("months_after_break", "log_area_after_break")]
Zs, months_sorted = (
    sm.add_constant(Z_train.loc[order_idx, chow_cols]).to_numpy(),
    X_train.loc[order_idx, "sale_month"].to_numpy(),
)
chow_scan = pd.Series({m: diagnostics.chow(y_log.to_numpy(), Zs, months_sorted > m).statistic for m in range(6, 31)})
chow_at = diagnostics.chow(y_log.to_numpy(), Zs, months_sorted > sim.BREAK)
found_break = int(chow_scan.idxmax())
fig, ax = plt.subplots(figsize=(8.2, 3.2))
ax.plot(chow_scan.index, chow_scan, marker="o", ms=3.5, color=BLUE)
ax.axvline(sim.BREAK, color=ORANGE, lw=1.4, label=f"the turn planted by the simulator (month {sim.BREAK})")
ax.set_xlabel("month tried as the breaking point"), ax.set_ylabel("Chow statistic (F)"), ax.legend(
    frameon=False, fontsize=8
)
ax.set_title("Where does one equation stop fitting both periods?", loc="left")
plt.show()
reset_log.assumptions = [
    ("squares and cubes of the fitted values are added to the model", True, "an F test on those two terms")
]
reset_log.show(
    "Ramsey's RESET test",
    why="it asks whether the straight-line form is enough. If squares and cubes of the model's own valuations still help "
    "explain the price, some relation is curved, or two inputs interact, and the linear form misses it.",
    good="a p-value above 0.05, or a negligible share of the remaining error explained.",
    bad="a large share explained: add logs, powers or interactions.",
    here=f"The naive model fails badly: F = {reset_naive.statistic:,.0f}, and the missing curvature would explain {reset_naive.effect:.1%} of its remaining error. With logs, age "
    f"squared and the market turn, RESET is {'still significant' if reset_log.p < 0.05 else 'no longer significant'} and the share is {reset_log.effect_size}. What it cannot see is "
    "structure unrelated to the level of the valuation, such as the hidden amenities, which is where boosting found its edge.",
    plain="it checks whether a straight line was good enough or the truth bends. Prices in dollars bend a lot; prices in logs hardly at all.",
    topics=["Ramsey's RESET test"],
)
chow_at.assumptions = [
    (
        "the candidate breaking point is set before looking",
        True,
        f"month {sim.BREAK}, the date of the fund's memo; chapter 4's chart put the smoothed peak at month {peak_month}",
    ),
    (
        "about the same spread of errors in both periods",
        bool(0.8 < sd_after**2 / sd_before**2 < 1.25),
        f"variance ratio {sd_after**2 / sd_before**2:.2f}; chapter 5",
    ),
]
chow_at.show(
    "The Chow test",
    why="chapter 4 showed prices turning around month 24. The Chow test asks formally whether one set of weights can describe "
    "the sales before and after a given date, or whether each period needs its own. It fits the model once on all sales and "
    "once on each period, and compares the errors.",
    good="a small statistic: the same rules hold in both periods.",
    bad="a large one: the market changed regime, and a model trained across the break without knowing it averages two different worlds.",
    here=f"The model is the one without any 'after the turn' column. Scanning every month from 6 to 30 as a candidate, the statistic peaks at month {found_break}; the simulator "
    f"planted the turn at {sim.BREAK}. For the fund: the break is real, the models carry two columns for it, and chapter 11 shows what a model trained before it would cost.",
    plain="did the rules of the market change at some point? Yes, and the data say when.",
    topics=["Chow test"],
)


# %%
def nested(drop: list[str]) -> tuple:
    small = sm.OLS(y_log, A.drop(columns=drop)).fit()
    return diagnostics.partial_f(small, audited), diagnostics.likelihood_ratio(small, audited)


groups_tested = {
    "the two meaningless columns": ["listing_photos", "odd_street_number"],
    "bedrooms, bathrooms and rooms": ["bedrooms", "bathrooms", "rooms_total"],
    TURN_COLUMNS: ["months_after_break", "log_area_after_break"],
    "the 39 neighbourhood intercepts": [c for c in A.columns if c.startswith("hood_")],
}
nested_results = {label: nested(cols) for label, cols in groups_tested.items()}
nested_table = pd.DataFrame(
    {
        label: {
            "columns": len(groups_tested[label]),
            "partial F": f.statistic,
            "p (F)": stats.fmt_p(f.p),
            "likelihood ratio": lr.statistic,
            "p (LR)": stats.fmt_p(lr.p),
            "share of remaining error explained": f"{f.effect:.2%}",
        }
        for label, (f, lr) in nested_results.items()
    }
).T
guide(nested_table.rename_axis("group of columns added").reset_index())
f_noise, lr_noise = nested_results["the two meaningless columns"]
f_size, lr_size = nested_results["bedrooms, bathrooms and rooms"]
f_noise.assumptions = [
    ("the smaller model is contained in the larger one", True, "same sales, the larger adds columns"),
    (
        "errors roughly normal with equal spread",
        False,
        f"see Breusch-Pagan; with {len(y_train):,} sales the F test tolerates it",
    ),
]
f_noise.show(
    "The partial F test",
    why="a single weight has its own t-test, but columns often come in groups (three size columns, 39 neighbourhoods). The "
    "partial F test asks whether a whole group, added to a model that already has the rest, reduces the error by more than chance would.",
    good="a small p-value and a share of the remaining error that matters: the group earns its place.",
    bad="a large p-value: the group can go. Also bad: a tiny p-value with a share near zero, which with thousands of sales is common.",
    here=f"For the two columns that mean nothing by construction, the test correctly finds no reason to keep them. For bedrooms, bathrooms and rooms: F = {f_size.statistic:.1f}, "
    f"p {stats.fmt_p(f_size.p)}, but they explain only {f_size.effect:.2%} of what living area left unexplained. The turn of the market explains {nested_results[TURN_COLUMNS][0].effect:.1%} "
    f"and the neighbourhoods {nested_results['the 39 neighbourhood intercepts'][0].effect:.0%}.",
    plain="does this group of columns add anything the model did not already know? Photos and street numbers: no. The neighbourhood: enormously.",
    topics=["partial F test"],
)
lr_noise.assumptions = [
    ("the smaller model is contained in the larger one", True, "same sales, the larger adds columns"),
    ("a large sample", True, f"{len(order_idx):,} sales"),
]
lr_noise.show(
    "The likelihood-ratio test",
    why="it asks the same question through likelihoods: how much more probable are the observed prices under the larger model? "
    "Twice the gain in log-likelihood follows a chi-square distribution. Unlike the F test it also works for models that are "
    "not least squares, such as the gamma and Tweedie GLMs of chapter 7.",
    good="the same verdict as the partial F test on a linear model; a disagreement would signal a mistake.",
    bad="comparing models that are not nested, or that were fitted on different sales.",
    here=f"For the size block it gives {lr_size.statistic:.1f} on {lr_size.extra['df']} degrees of freedom (p {stats.fmt_p(lr_size.p)}), and the table shows the two tests agreeing on all four "
    "groups. With this many sales the two statistics are almost proportional: the likelihood ratio is close to the F statistic times the number of columns added.",
    plain="the same question as before, asked in a way that also works for models that are not straight lines.",
    topics=["likelihood-ratio test"],
)

# %%
vif_cols = ["log_area", "bedrooms", "bathrooms", "rooms_total", "age", "condition", "garage", "log_lot", "sale_month"]
vif = diagnostics.vif(D_train[vif_cols]).sort_values(ascending=False)
no_block = sm.OLS(y_log, A.drop(columns=["bedrooms", "bathrooms", "rooms_total"])).fit()
se_with, se_without = float(audited.bse["log_area"]), float(no_block.bse["log_area"])
boot_rng, boot_coefs = np.random.default_rng(SEED), []
for _ in range(150):
    rows = boot_rng.integers(0, len(A), len(A))
    boot_coefs.append(
        np.linalg.lstsq(A.to_numpy()[rows], y_log.to_numpy()[rows], rcond=None)[0][
            [list(A.columns).index(c) for c in ("log_area", "bedrooms", "rooms_total")]
        ]
    )
boot_coefs = pd.DataFrame(boot_coefs, columns=["log_area", "bedrooms", "rooms_total"])
fig, ax = plt.subplots(figsize=(7.4, 3.1))
ax.barh(vif.index[::-1], vif.to_numpy()[::-1], color=[ORANGE if v > 5 else BLUE for v in vif.to_numpy()[::-1]])
ax.axvline(5, color=INK, ls="--", lw=1), ax.set_xlabel("variance inflation factor (VIF)"), ax.set_title(
    "How much each weight's uncertainty is inflated", loc="left"
)
plt.show()
flips = float((boot_coefs["rooms_total"] > 0).mean())
explain(
    "VIF: measuring multicollinearity",
    why="chapter 4 saw that the size columns repeat each other. The variance inflation factor puts a number on the damage: "
    "regress one column on all the others, and VIF = 1 / (1 - R²). A VIF of 10 means the uncertainty of that weight is ten "
    "times what it would be if the column were unrelated to the rest.",
    good="VIFs below 5.",
    bad="VIFs above 5 or 10: the valuations are unaffected, but the individual weights should not be interpreted or quoted.",
    here=f"rooms_total has a VIF of {vif['rooms_total']:.1f}, living area {vif['log_area']:.1f}, bedrooms {vif['bedrooms']:.1f} and bathrooms {vif['bathrooms']:.1f}; age and condition "
    f"are near {vif['condition']:.1f}. The cost is visible in the elasticity: its standard error is {se_with:.4f} with the three extra size columns in the model and {se_without:.4f} "
    f"without them, {se_with / se_without:.1f} times larger. Refitting on 150 resamples of the sales, the weight of total rooms comes out positive in {flips:.0%} of them and negative "
    "in the rest: its sign is not determined by the data. For the fund: never quote 'a bedroom is worth X' from this model.",
    plain="when several columns say the same thing, the model cannot tell which one deserves the credit. This number says how bad the confusion is.",
    topics=["VIF"],
)
resid_shape = distribution.normality(audited.resid, seed=SEED)
explain(
    "Are the errors normal?",
    why="the intervals and p-values of a linear model assume normal errors. Chapter 5's five tests apply to residuals just as to prices.",
    good="a straight Q-Q plot of residuals; skewness and excess kurtosis near zero.",
    bad="heavy tails: the model's intervals are too narrow exactly where mistakes are largest.",
    here=f"all five tests {'reject' if (resid_shape['p'] < 0.05).all() else 'do not agree on rejecting'} normality of the log model's errors (Shapiro-Wilk p {stats.fmt_p(row(resid_shape, 'Shapiro-Wilk')['p'])}). "
    f"Skewness is {resid_shape.attrs['skew']:.2f} and excess kurtosis {resid_shape.attrs['kurtosis']:.1f}: the tails are heavier than a bell curve's. The simulator made one sale in twenty "
    "a rushed or contested one with 2.5 times the usual noise, and the luxury homes are not flagged anywhere in the data. For the fund: use the quantile ranges, not 'plus or minus two standard errors'.",
    plain="most of the model's mistakes are small and a few are much bigger than a bell curve would allow, which is how real sales behave.",
)

# %% [markdown]
# ## 9 · Why the model says what it says
#
# The linear model was read in chapter 7. The boosted model cannot be read weight by weight, so it is questioned
# instead: which columns does it lean on, and did it find the things the simulator hid?

# %%
chapter("9 · Why the model says what it says")
from sklearn.inspection import permutation_importance

champion = finalists[winner]
perm = permutation_importance(
    champion, X_test, y_test, scoring="neg_mean_absolute_percentage_error", n_repeats=3, random_state=SEED
)
importance = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
side = np.linspace(-13, 13, 53)
gx, gy = np.meshgrid(side, side)
anywhere = pd.concat([typical] * gx.size, ignore_index=True).assign(
    x_km=gx.ravel(), y_km=gy.ravel(), distance_km=np.hypot(gx.ravel(), gy.ravel()), sale_month=sim.MONTHS
)
surface = (champion.predict(anywhere) / np.median(champion.predict(anywhere)) - 1).reshape(gx.shape)
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
top = importance.head(10)[::-1]
axes[0].barh(top.index, top, color=[PINK if c in sim.NOISE else GREEN for c in top.index]), axes[
    0
].xaxis.set_major_formatter(lambda v, _: f"{v * 100:.1f} pts")
axes[0].set_xlabel("how much the error (MAPE) grows when the column is shuffled"), axes[0].set_title(
    f"What {winner} leans on", loc="left"
)
mesh = axes[1].pcolormesh(
    gx, gy, surface, cmap="YlGn", shading="auto", vmin=0, vmax=np.quantile(surface, 0.995), rasterized=True
)
for name, (ax_, ay_, _) in sim.AMENITIES.items():
    axes[1].scatter(ax_, ay_, marker="x", s=70, color=INK, lw=1.6), axes[1].annotate(
        name, (ax_, ay_), textcoords="offset points", xytext=(7, 6), fontsize=8
    )
fig.colorbar(mesh, ax=axes[1], format=lambda v, _: f"{v:+.0%}", shrink=0.85)
axes[1].set_xlabel("km east of the centre"), axes[1].set_ylabel("km north"), axes[1].grid(False), axes[1].set_aspect(
    "equal"
)
axes[1].set_title("The same house, valued at every point of the city", loc="left")
plt.show()
at_amenity = {
    name: float(surface[np.abs(side - ay_).argmin(), np.abs(side - ax_).argmin()])
    for name, (ax_, ay_, _) in sim.AMENITIES.items()
}
planted_bump = {name: float(np.exp(a) - 1) for name, (_, _, a) in sim.AMENITIES.items()}
noise_rank = {c: int(list(importance.index).index(c)) + 1 for c in sim.NOISE}
explain(
    "Which columns the model leans on",
    why="shuffle one column among the test homes, so that it no longer carries information, and see how much worse the "
    "valuations get. A column whose shuffling changes nothing is not being used. This works for any model, and it is measured "
    "on sales the model has not seen.",
    good="the columns a valuer would name first at the top, and the meaningless ones at zero.",
    bad="a meaningless column near the top (the model has memorised noise), or a column that should not be known at valuation time.",
    here=f"shuffling living area raises the error by {importance['living_area'] * 100:.1f} points, the neighbourhood by {importance['neighbourhood'] * 100:.1f}, and "
    f"{importance.index[2]} by {importance.iloc[2] * 100:.1f}. The two columns that mean nothing rank {noise_rank['listing_photos']} and {noise_rank['odd_street_number']} of "
    f"{len(importance)}, with {importance['listing_photos'] * 100:+.2f} and {importance['odd_street_number'] * 100:+.2f} points. The order matches what the simulator planted in "
    "chapter 3: size first, then location.",
    plain="scramble one piece of information at a time and see how much the model suffers. It suffers most without the size and the location, and not at all without the photo count.",
)
explain(
    "The places the data never names",
    why="the simulator raised values around a waterfront, a park and a transit hub, and gave the models no column saying so, "
    "only coordinates. Valuing one identical house at every point of the map shows whether the model worked it out.",
    good="bumps in the map where the amenities are, about as high as what was planted.",
    bad="a flat map (the model ignores location within a neighbourhood) or bumps where nothing was planted.",
    here=f"moving the same house onto the waterfront raises {winner}'s valuation by {at_amenity['waterfront']:+.0%} over the typical location (planted: {planted_bump['waterfront']:+.0%} "
    f"at its centre); onto the park, {at_amenity['park']:+.0%} (planted {planted_bump['park']:+.0%}); onto the transit hub, {at_amenity['transit hub']:+.0%} (planted "
    f"{planted_bump['transit hub']:+.0%}). The bumps are in the right places and lower than what was planted, because part of each premium is already inside the price level of the "
    "neighbourhoods around it, which the house keeps as it is moved. The linear model has one intercept per neighbourhood and nothing finer, so its map would be flat. This is where "
    "the boosted model's edge against the fair value comes from.",
    plain="nobody told the model there was a waterfront. It noticed that homes around one spot sell for more, and learned to charge for it.",
)

# %% [markdown]
# ## 10 · From valuation to dollars
#
# A valuation is not a decision. The fund has to choose a hundred homes out of two thousand, and each choice is an
# investment with a purchase, five years of rent and repairs, and a sale. This chapter turns every listing into that
# investment, defines the six numbers the investment committee looks at, and then measures what each way of choosing
# is worth. Because the simulator knows the fair value and the true rent of every listing, the result of each
# purchase can be computed exactly.

# %%
chapter("10 · From valuation to dollars")
TERMS = dict(
    closing=sim.CLOSING_COST,
    vacancy=sim.VACANCY,
    operating=sim.OPERATING_SHARE,
    appreciation=sim.APPRECIATION,
    years=sim.HOLD_YEARS,
    selling=sim.SELLING_COST,
)
X_all = pd.concat([X_fit, X_test])
y_all = pd.concat([y_fit, y_test])  # the day the fund bids, every past sale is available for training
valuers = {
    "Appraiser's rule": M.CompsRule().fit(X_all, y_all),
    "Linear regression": F.linear_model().fit(X_all, y_all),
    winner: F.make_model(M.zoo(SEED)[winner][0]).fit(X_all, y_all),
}
L = listings.drop(columns=["list_price", "rent_estimate"])
value_est = {name: model.predict(L) for name, model in valuers.items()}
fair_L = listings_truth["fair_value"].to_numpy()
L_feat = F.add_features(listings)
repairs_est = tweedie.predict(
    np.c_[
        L_feat["age"].fillna(fill_values["age"]),
        L_feat["condition"].fillna(fill_values["condition"]),
        np.log(listings["living_area"] / 1500),
    ]
)
true_deal = finance.invest(
    listings["list_price"], listings_truth["monthly_rent"], listings_truth["repairs_per_year"], fair_L, **TERMS
)
true_kpi = finance.kpis(true_deal, sim.DISCOUNT_RATE)
est_kpi = {
    name: finance.kpis(
        finance.invest(listings["list_price"], listings["rent_estimate"], repairs_est, v, **TERMS), sim.DISCOUNT_RATE
    )
    for name, v in value_est.items()
}
BUDGET = 100
best = int(est_kpi[winner]["NPV"].idxmax())  # the listing the model likes most
one = pd.DataFrame({"as estimated before buying": est_kpi[winner].loc[best], "as it truly turns out": true_kpi.loc[best]})
kpi_meaning = {
    "cash flow, year 1": "rent actually collected in the first year, minus operating costs and repairs",
    "cap rate": "that cash flow divided by the purchase price: the yield if nothing ever changed",
    "NPV": f"all future cash, discounted at {sim.DISCOUNT_RATE:.0%} a year, minus what is paid today",
    "IRR": "the yearly return the purchase actually delivers",
    "payback, years of rent": "how many years of that cash flow it takes to recover the outlay",
    "gross margin": "total profit over the five years as a share of the outlay, before discounting",
}
fmt = {
    "cash flow, year 1": usd,
    "cap rate": "{:.1%}".format,
    "NPV": usd,
    "IRR": "{:.1%}".format,
    "payback, years of rent": "{:.1f}".format,
    "gross margin": "{:.0%}".format,
}
guide(
    pd.DataFrame(
        {
            "KPI": one.index,
            "what it is": [kpi_meaning[k] for k in one.index],
            "as estimated before buying": [fmt[k](one.loc[k].iloc[0]) for k in one.index],
            "as it truly turns out": [fmt[k](one.loc[k].iloc[1]) for k in one.index],
        }
    )
)
pick_row = listings.loc[best]
flows_one = true_deal["flows"][best]
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5))
axes[0].bar(range(len(flows_one)), flows_one / 1e3, color=[ORANGE] + [BLUE] * (len(flows_one) - 2) + [GREEN])
axes[0].axhline(0, color=INK, lw=0.8), axes[0].set_xlabel("year"), axes[0].set_ylabel("thousands of dollars")
axes[0].set_title("One purchase: money out, rent in, sale at the end", loc="left")
rates = np.linspace(0.0, 0.16, 81)
axes[1].plot(rates, [finance.npv(true_deal["flows"][[best]], r)[0] / 1e3 for r in rates], color=BLUE)
axes[1].axhline(0, color=INK, lw=0.8), axes[1].axvline(sim.DISCOUNT_RATE, color=GREY, ls="--", lw=1), axes[1].axvline(
    true_kpi.loc[best, "IRR"], color=ORANGE, lw=1.4
)
axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].set_xlabel("discount rate"), axes[1].set_ylabel(
    "NPV, thousands of dollars"
)
axes[1].set_title("NPV at each discount rate; it crosses zero at the IRR", loc="left")
plt.show()
market_kpi = true_kpi.median()
explain(
    "Cash flow and cap rate",
    why="cash flow is what the home leaves in a year once the bills are paid: rent for the months it is occupied, minus taxes, "
    "insurance and management, minus repairs. The cap rate divides it by the purchase price. It is the quickest way to "
    "compare homes of different prices, and it ignores everything that happens after the first year.",
    good="a cap rate above what the money would earn elsewhere at similar risk.",
    bad="buying on cap rate alone: a cheap home in a declining area can show a high cap rate and still lose money at resale.",
    here=f"the listing the model likes most is a {int(pick_row['living_area']):,} square foot {pick_row['property_type'].lower()} in {pick_row['neighbourhood']} listed at {usd(pick_row['list_price'])}. "
    f"Its first-year cash flow is estimated at {usd(one.iloc[0, 0])} and truly is {usd(one.iloc[0, 1])}; its cap rate is {one.iloc[1, 1]:.1%}. Across all 2,000 listings the median "
    f"cap rate is {market_kpi['cap rate']:.1%}, below the {sim.DISCOUNT_RATE:.0%} the fund must earn: rent alone does not pay for these homes, the resale has to.",
    plain="how much the home puts in your pocket each year, and what percentage of the price that is.",
    topics=["cash flow", "cap rate"],
)
explain(
    "Net present value (NPV)",
    why="a dollar received in five years is worth less than a dollar today, because today's dollar could have been earning the "
    f"fund's required return in the meantime. NPV shrinks each future dollar by {sim.DISCOUNT_RATE:.0%} per year of waiting, adds them all up and subtracts "
    "what is paid today. It is the one number that says whether a purchase creates value.",
    good="an NPV above zero: the purchase earns more than the required return.",
    bad="a negative NPV, even if the home 'makes money' in plain dollars: the same money would have done better elsewhere.",
    here=f"for the chosen listing the NPV is estimated at {usd(one.loc['NPV'].iloc[0])} and truly is {usd(one.loc['NPV'].iloc[1])}. The gap between the two is the valuation error "
    f"turned into money. Across the 2,000 listings, bought at their asking price, the median NPV is {usd(market_kpi['NPV'])} and {(true_kpi['NPV'] > 0).mean():.0%} have a positive one: "
    "buying at random loses money against the fund's hurdle, and the whole job is to find the minority that does not.",
    plain="add up everything the home will pay you, counting later money for less, and subtract the price. Above zero, buy.",
    topics=["NPV (net present value)"],
)
explain(
    "Internal rate of return (IRR)",
    why="the IRR turns the same cash flows into a yearly percentage: it is the discount rate at which the NPV would be exactly "
    "zero (the orange line in the right-hand chart). It lets the committee compare a home with a bond or with another fund.",
    good="an IRR above the required return. NPV above zero and IRR above the hurdle are the same statement.",
    bad="ranking purchases by IRR alone: it favours small, quick deals over larger ones that create more dollars.",
    here=f"the chosen listing truly returns {one.loc['IRR'].iloc[1]:.1%} a year against a hurdle of {sim.DISCOUNT_RATE:.0%}; the median listing returns {market_kpi['IRR']:.1%}.",
    plain="the yearly interest rate this purchase is equivalent to.",
    topics=["IRR (internal rate of return)"],
)
explain(
    "Payback and gross margin",
    why="two older, simpler measures that committees still ask for. Payback is the number of years of rent needed to get the "
    "outlay back; gross margin is the total profit over the holding period as a share of the outlay. Neither discounts "
    "future money, so both flatter slow investments.",
    good="a short payback and a high margin, read together with the NPV.",
    bad="using either to decide: a home can have a 30% gross margin over five years and still fall short of a 7% yearly hurdle.",
    here=f"the chosen listing would need {one.loc['payback, years of rent'].iloc[1]:.0f} years of rent to pay for itself, so the fund relies on the resale; its gross margin over five "
    f"years is {one.loc['gross margin'].iloc[1]:.0%}. The median listing shows a gross margin of {market_kpi['gross margin']:.0%} and a negative NPV: exactly the trap described above.",
    plain="how long until the rent has paid for the house, and how much you end up with for every dollar put in.",
    topics=["payback period", "gross margin on the investment"],
)

# %% [markdown]
# ### Which hundred to buy?
#
# Six ways of choosing, each scored with the **true** NPV of what it buys:
#
# - at random;
# - today's rule: the listings cheapest per square foot for their neighbourhood;
# - the highest NPV as estimated with linear regression's valuation;
# - the same with the boosted model's valuation;
# - a cautious version of the last one, which values each home at the low end of its range;
# - the ceiling: choosing with the true NPV, which only the simulator can do.

# %%
ZL = F.make_preprocessor().fit(X_all, np.log(y_all))
q25 = sm.QuantReg(np.log(y_all), sm.add_constant(ZL.transform(X_all))).fit(q=0.25)
q50 = sm.QuantReg(np.log(y_all), sm.add_constant(ZL.transform(X_all))).fit(q=0.50)
caution = np.exp(
    q25.predict(sm.add_constant(ZL.transform(L), has_constant="add"))
    - q50.predict(sm.add_constant(ZL.transform(L), has_constant="add"))
)  # low end / centre of each home's range
cautious_kpi = finance.kpis(
    finance.invest(listings["list_price"], listings["rent_estimate"], repairs_est, value_est[winner] * caution, **TERMS),
    sim.DISCOUNT_RATE,
)
ranking = {
    "today's rule: cheapest per square foot for its neighbourhood": est_kpi["Appraiser's rule"]["NPV"].to_numpy(),
    "linear regression": est_kpi["Linear regression"]["NPV"].to_numpy(),
    f"{winner}": est_kpi[winner]["NPV"].to_numpy(),
    f"{winner}, cautious": cautious_kpi["NPV"].to_numpy(),
    "ceiling: the true NPV": true_kpi["NPV"].to_numpy(),
}
true_npv = true_kpi["NPV"].to_numpy()
sizes = np.arange(0, 1201, 10)
curves = {name: np.array([true_npv[np.argsort(-score)[:k]].sum() for k in sizes]) for name, score in ranking.items()}
curves = {"at random": true_npv.mean() * sizes} | curves
at_budget = {name: float(c[sizes == BUDGET][0]) for name, c in curves.items()}
fig, ax = plt.subplots(figsize=(9.2, 4.0))
for (name, curve), colour, style in zip(
    curves.items(), (GREY, AMBER, BLUE, GREEN, PINK, INK), ("--", "-", "-", "-", "-", ":")
):
    ax.plot(sizes, curve / 1e6, color=colour, ls=style, label=name)
ax.axvline(BUDGET, color=GREY, lw=1), ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel("homes bought, in the order each method ranks them"), ax.set_ylabel(
    "true NPV of the purchases, millions of dollars"
), ax.legend(frameon=False, fontsize=7.5)
ax.set_title("What each way of choosing is worth", loc="left")
plt.show()
chosen = {name: np.argsort(-score)[:BUDGET] for name, score in ranking.items()}
discount_true = fair_L / listings["list_price"].to_numpy() - 1
curse = {
    name: {
        "believed": float((value_est[name] / listings["list_price"].to_numpy() - 1)[chosen[key]].mean()),
        "true": float(discount_true[chosen[key]].mean()),
        "share truly underpriced": float((discount_true[chosen[key]] > 0).mean()),
    }
    for name, key in (
        ("Appraiser's rule", "today's rule: cheapest per square foot for its neighbourhood"),
        ("Linear regression", "linear regression"),
        (winner, winner),
    )
}


def portfolio_gap(k: int, n_boot: int = 1000) -> tuple[float, float, float]:
    """Value of the winner's top-k minus linear regression's top-k, with a 95% interval from resampling the listings."""
    boot, draws = np.random.default_rng(SEED), []
    a, b = ranking[winner], ranking["linear regression"]
    for _ in range(n_boot):
        i = boot.integers(0, len(true_npv), len(true_npv))
        draws.append(true_npv[i][np.argsort(-a[i])[:k]].sum() - true_npv[i][np.argsort(-b[i])[:k]].sum())
    return (
        float(true_npv[np.argsort(-a)[:k]].sum() - true_npv[np.argsort(-b)[:k]].sum()),
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    )


gap_value, gap_low, gap_high = portfolio_gap(BUDGET)
gap_big = portfolio_gap(400)
shared_picks = len(set(chosen[winner]) & set(chosen["linear regression"]))
peak = {name: (int(sizes[c.argmax()]), float(c.max())) for name, c in curves.items()}
rule_key = "today's rule: cheapest per square foot for its neighbourhood"
explain(
    "The value of each way of choosing",
    why="this is the chart the investment committee decides with. Each line adds up the true NPV of the homes a method would "
    "buy, in the order it ranks them. A good method starts steep (its first picks are real bargains) and flattens when it "
    "runs out of them.",
    good="a line far above 'at random' and close to the ceiling at the budget; a peak that tells how many homes are worth buying at all.",
    bad="a line that falls from the first purchase: the method selects homes that look cheap and are not.",
    here=f"with the budget of {BUDGET} homes, buying at random destroys {usd(-at_budget['at random'])} of value against the fund's hurdle and today's rule "
    f"{'creates' if at_budget[rule_key] > 0 else 'destroys'} {usd(abs(at_budget[rule_key]))}. Choosing with linear regression's valuations creates {usd(at_budget['linear regression'])}; with {winner}'s, "
    f"{usd(at_budget[winner])}; the cautious version, {usd(at_budget[winner + ', cautious'])}; and the ceiling is {usd(at_budget['ceiling: the true NPV'])}. With more capital, {winner} "
    f"would keep creating value up to about {peak[winner][0]} purchases ({usd(peak[winner][1])}); beyond that each extra home subtracts. Today's rule peaks at {peak[rule_key][0]} purchases.",
    plain="buying the hundred homes the model likes best makes millions; buying the hundred that merely look cheap per square foot makes far less, and buying at random loses money.",
)
explain(
    "The winner's curse",
    why="a method that buys what looks most underpriced buys, by construction, the homes where its own valuation is most "
    "optimistic. Some are true bargains; others are ordinary homes the model happens to overvalue. The better the model, the "
    "smaller this effect, and it never disappears.",
    good="a believed discount close to the true one among the homes chosen.",
    bad="a believed discount several times the true one: the 'bargains' are mostly valuation errors.",
    here=f"among its hundred picks, the appraiser's rule believes the homes are {curse[RULE]['believed']:.0%} below their value; truly they are "
    f"{curse[RULE]['true']:+.1%}, and {curse[RULE]['share truly underpriced']:.0%} of them are underpriced at all. Linear regression "
    f"believes {curse['Linear regression']['believed']:.0%} and gets {curse['Linear regression']['true']:+.1%} ({curse['Linear regression']['share truly underpriced']:.0%} truly underpriced). {winner} believes "
    f"{curse[winner]['believed']:.0%} and gets {curse[winner]['true']:+.1%} ({curse[winner]['share truly underpriced']:.0%}). For the fund: bid as if every apparent bargain were about "
    f"{1 - curse[winner]['true'] / curse[winner]['believed']:.0%} smaller than the model says.",
    plain="if you only buy what your own estimate says is a steal, you will often be buying your own mistakes. Expect every bargain to be smaller than it looks.",
)
explain(
    "Occam's razor, settled in dollars",
    why="chapter 7 left two finalists: a linear model a person can read, and a boosted model that is more accurate by a "
    "fraction of a point. Whether that fraction is worth the loss of readability is a question about money.",
    good="a difference in portfolio value whose interval excludes zero and pays for the cost of running and explaining the complex model.",
    bad="choosing the complex model for a gain in an error metric that does not show up in the portfolio.",
    here=f"the two models agree on {shared_picks} of their {BUDGET} picks. Over those {BUDGET} purchases {winner} creates {usd(gap_value)} more than linear regression (95% interval, "
    f"resampling the listings: {usd(gap_low)} to {usd(gap_high)}). With 400 purchases the difference is {usd(gap_big[0])} ({usd(gap_big[1])} to {usd(gap_big[2])}). "
    + (
        "The interval excludes zero: the boosted model is the one to buy with, and linear regression stays as the model that explains each valuation to the committee."
        if gap_low > 0
        else "The interval includes zero: at this budget the two portfolios cannot be told apart, so the readable model is the one to buy with. A difference that is "
        "certain in the error metric (chapter 7) can still be too small to show in a hundred purchases. The boosted model stays as a second opinion, and the question is worth "
        "reopening if the fund buys in larger numbers."
    )
    + f" The cautious variant gives {usd(at_budget[winner + ', cautious'] - at_budget[winner])} against the plain one: "
    + (
        "being conservative about large homes pays."
        if at_budget[winner + ", cautious"] > at_budget[winner]
        else "caution about wide ranges costs more bargains than it avoids mistakes."
    ),
    plain=(
        "in dollars, the complicated model and the simple one buy almost the same homes. When two tools do the same job, keep the one you can explain."
        if gap_low <= 0
        else "the complicated model earns its keep, in dollars. The simple one stays on as the interpreter."
    ),
    topics=["Occam's razor"],
)

# %% [markdown]
# ### What is a point of accuracy worth?
#
# The link between the error metric and the money can be measured directly: take the true value of every
# listing, blur it with more and more noise, and see what the resulting portfolio is worth.

# %%
rng = np.random.default_rng(SEED)
noise_levels = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.065, 0.08, 0.10, 0.13, 0.16, 0.20])
blur_rows = []
for sd_ in noise_levels:
    values, errors = [], []
    for _ in range(25):
        guess = fair_L * np.exp(rng.normal(0, sd_, len(fair_L)))
        score = finance.kpis(
            finance.invest(listings["list_price"], listings["rent_estimate"], repairs_est, guess, **TERMS),
            sim.DISCOUNT_RATE,
        )["NPV"].to_numpy()
        values.append(true_npv[np.argsort(-score)[:BUDGET]].sum()), errors.append(mape_of(fair_L, guess))
    blur_rows.append({"valuation error (MAPE against fair value)": np.mean(errors), "portfolio NPV": np.mean(values)})
blur = pd.DataFrame(blur_rows)
on_listings = {name: mape_of(fair_L, v) for name, v in value_est.items()}
slope = np.polyfit(blur.iloc[2:8, 0] * 100, blur.iloc[2:8, 1], 1)[
    0
]  # dollars of portfolio NPV per point of error, between about 2% and 6%
fig, ax = plt.subplots(figsize=(8.6, 3.7))
ax.plot(
    blur.iloc[:, 0],
    blur.iloc[:, 1] / 1e6,
    color=GREY,
    marker="o",
    ms=3,
    label="valuations with random error of a given size",
)
for name, key, colour in (
    ("Appraiser's rule", rule_key, AMBER),
    ("Linear regression", "linear regression", BLUE),
    (winner, winner, GREEN),
):
    ax.scatter(on_listings[name], at_budget[key] / 1e6, s=70, color=colour, zorder=3, label=name)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.set_xlabel(
    "valuation error against the fair value (MAPE)"
), ax.set_ylabel(f"true NPV of the {BUDGET} homes bought, millions")
ax.legend(frameon=False, fontsize=8), ax.set_title("From the error metric to the money", loc="left")
plt.show()

scenarios = {
    "base case": {},
    "required return 6%": {"rate": 0.06},
    "required return 9%": {"rate": 0.09},
    "values rise 1.5% a year": {"appreciation": 0.015},
    "values rise 5.5% a year": {"appreciation": 0.055},
    "vacancy 12%": {"vacancy": 0.12},
    "selling costs 8%": {"selling": 0.08},
}
sens_rows = []
for label, change in scenarios.items():
    terms = TERMS | {k: v for k, v in change.items() if k != "rate"}
    rate = change.get("rate", sim.DISCOUNT_RATE)
    truth_npv = finance.npv(
        finance.invest(
            listings["list_price"], listings_truth["monthly_rent"], listings_truth["repairs_per_year"], fair_L, **terms
        )["flows"],
        rate,
    )
    row_ = {"scenario": label}
    for name, key in (("today's rule", "Appraiser's rule"), ("linear regression", "Linear regression"), (winner, winner)):
        guess_npv = finance.npv(
            finance.invest(listings["list_price"], listings["rent_estimate"], repairs_est, value_est[key], **terms)[
                "flows"
            ],
            rate,
        )
        row_[name] = truth_npv[np.argsort(-guess_npv)[:BUDGET]].sum()
    sens_rows.append(row_)
sensitivity = pd.DataFrame(sens_rows).set_index("scenario")
guide(sensitivity.map(usd).reset_index())
explain(
    "From a point of error to dollars",
    why="'the new model is 0.7 points more accurate' is not an argument a committee can weigh. This curve prices accuracy: it "
    "shows what the hundred purchases are worth when valuations carry a given amount of error.",
    good="models sitting on or above the grey curve: their errors are no more harmful than random ones of the same size.",
    bad="a model far below the curve: its errors are systematic (it overvalues a type of home) and selection finds them.",
    here=f"with perfect valuations the portfolio is worth {usd(blur.iloc[0, 1])}; with a 5% error {usd(np.interp(0.05, blur.iloc[:, 0], blur.iloc[:, 1]))}; with 13%, "
    f"{usd(np.interp(0.13, blur.iloc[:, 0], blur.iloc[:, 1]))}. Between 2% and 6% of error, each point costs about {usd(-slope)} on a hundred purchases. On these listings {winner} is "
    f"{on_listings[winner]:.1%} off the fair value, linear regression {on_listings['Linear regression']:.1%} and the appraiser's rule {on_listings[RULE]:.1%}.",
    plain="every percentage point of valuation error has a price tag, and here it is several hundred thousand dollars per hundred homes.",
)
explain(
    "Sensitivity: does the conclusion survive other assumptions?",
    why="the investment case rests on guesses about the future: the return the fund requires, how fast values rise, how long homes "
    "sit empty. If the ranking of the methods changed with those guesses, the conclusion would be an artefact of the assumptions.",
    good="the same order of methods in every scenario, even though the amounts move.",
    bad="a method that wins in the base case and loses in a plausible alternative.",
    here=f"in all {len(scenarios)} scenarios {'the order is the same: ' + winner + ', then linear regression, then the rule' if ((sensitivity[winner] >= sensitivity['linear regression']) & (sensitivity['linear regression'] >= sensitivity[TODAY])).all() else 'the order of the methods changes in some scenarios, as the table shows'}. "
    f"The amounts move a lot: {winner}'s portfolio is worth {usd(sensitivity.loc['values rise 1.5% a year', winner])} if values rise 1.5% a year and "
    f"{usd(sensitivity.loc['values rise 5.5% a year', winner])} if they rise 5.5%. The choice of model is robust; the size of the prize depends on the market.",
    plain="change the assumptions about the future and the profit changes a lot, but the model is still the best way to choose.",
)

# %% [markdown]
# ## 11 · Risks and what to watch in production
#
# A valuation model is trained on the past and used on the future. The largest risk in this market is the one
# chapter 4 already showed: the rules can change. The simulator makes it possible to measure what that costs.

# %%
chapter("11 · Risks and what to watch in production")
late = X_all["sale_month"] >= 31  # the last six months: neither model below has seen them
frozen = F.make_model(M.zoo(SEED)[winner][0]).fit(
    X_all[X_all["sale_month"] <= sim.BREAK], y_all[X_all["sale_month"] <= sim.BREAK]
)  # trained at the peak and never refreshed
refreshed = F.make_model(M.zoo(SEED)[winner][0]).fit(
    X_all[X_all["sale_month"] <= 30], y_all[X_all["sale_month"] <= 30]
)  # retrained six months ago
drift = {}
for label, model in (("trained at the peak, never refreshed", frozen), ("retrained six months ago", refreshed)):
    pred = model.predict(X_all[late])
    drift[label] = {
        "MAPE": mape_of(y_all[late], pred),
        "bias": float(np.median(pred / y_all[late] - 1)),
        "by month": pd.Series(pred / y_all[late].to_numpy() - 1).groupby(X_all.loc[late, "sale_month"].to_numpy()).median(),
    }
fig, ax = plt.subplots(figsize=(8.4, 3.3))
for (label, d), colour in zip(drift.items(), (ORANGE, BLUE)):
    ax.plot(d["by month"].index, d["by month"], marker="o", color=colour, label=label)
ax.axhline(0, color=INK, lw=0.8), ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}"), ax.set_xlabel(
    "month of sale"
), ax.legend(frameon=False, fontsize=8)
ax.set_title("Typical overvaluation of the latest sales, by how old the model is", loc="left")
plt.show()
old, new = drift["trained at the peak, never refreshed"], drift["retrained six months ago"]
# the same question in money: what each model would do with today's 2,000 listings
stale_kpi = finance.kpis(
    finance.invest(listings["list_price"], listings["rent_estimate"], repairs_est, frozen.predict(L), **TERMS),
    sim.DISCOUNT_RATE,
)
approved = {"stale": stale_kpi["NPV"].to_numpy() > 0, "current": est_kpi[winner]["NPV"].to_numpy() > 0}
bought = {k: (int(v.sum()), float(true_npv[v].sum())) for k, v in approved.items()}
stale_top = float(true_npv[np.argsort(-stale_kpi["NPV"].to_numpy())[:BUDGET]].sum())
explain(
    "A model trained before the market turned",
    why="nothing in a trained model says 'the world I learned no longer exists'. If prices fall after training, the model keeps "
    "valuing at the old level, every listing looks like a bargain, and the fund overpays on all of them at once. Unlike random "
    "error, this does not average out over a hundred purchases.",
    good="a typical over- or undervaluation near zero on the most recent sales.",
    bad="a bias of several percent in one direction: the model is stale.",
    here=f"a model trained on the sales up to month {sim.BREAK} values the sales of months 31 to 36 a typical {old['bias']:+.1%} above what they sold for ({usd(old['bias'] * y_all[late].median())} on the "
    f"median home) and misses by {old['MAPE']:.1%} on average. The same model retrained with the sales up to month 30 is {new['bias']:+.1%} off and misses by {new['MAPE']:.1%}. In money, on today's "
    f"{len(listings):,} listings: the stale model believes {approved['stale'].mean():.0%} of them beat the fund's {sim.DISCOUNT_RATE:.0%} hurdle, the up-to-date model {approved['current'].mean():.0%}, and the truth is "
    f"{(true_npv > 0).mean():.0%}. A fund that bought everything its model approves would buy {bought['stale'][0]:,} homes with the stale model and create {usd(bought['stale'][1])}; with the up-to-date one, "
    f"{bought['current'][0]:,} homes and {usd(bought['current'][1])}. With the budget fixed at {BUDGET} homes the loss is smaller, {usd(stale_top)} against {usd(at_budget[winner])}, because a bias that lifts "
    "every valuation alike changes the order of the listings far less than it changes how many of them look worth buying. The control is simple and has to be automatic: compare valuations with the "
    "prices of each month's new sales, and retrain when the typical gap leaves a band of two percent.",
    plain="a model that learned prices at the top of the market will think everything is cheap on the way down. Check it against fresh sales every month.",
)
watch = pd.DataFrame(
    [
        (
            "The market changes direction",
            "valuations drift above or below new sale prices",
            "median of valuation / price on each month's sales",
            "outside ±2% for two months: retrain, and add the new turn as a column",
        ),
        (
            "A neighbourhood the model has never seen",
            f"error near {cv_table.loc['LightGBM', logo_s]:.0%} instead of {cv_table.loc['LightGBM', random_s]:.0%} (chapter 7)",
            "sales the model has per neighbourhood",
            "fewer than 30: widen the range and require an appraiser's visit",
        ),
        (
            "Typing errors in new records",
            "impossible prices per square foot",
            "share of rows failing the 4x rule of chapter 4",
            "above 1%: stop and check the data feed",
        ),
        (
            "Overconfidence on large or unusual homes",
            "sale prices outside the 10-90 range more than 20% of the time",
            "coverage of the range, by size of home",
            "below 75% in a group: refit the ranges",
        ),
        (
            "The winner's curse grows",
            "apparent bargains turn out smaller than believed",
            "believed against realised discount on closed purchases",
            "realised under half of believed: tighten the bidding margin",
        ),
        (
            "Valuing by where people live",
            "a neighbourhood's past prices carry its history, fair or not",
            "valuation error by neighbourhood, reviewed by a person",
            "persistent undervaluation of an area: investigate before bidding low there",
        ),
    ],
    columns=["what can go wrong", "how it shows", "what to measure", "when to act"],
)
guide(watch)
explain(
    "What to watch once the model is in use",
    why="every weakness found in this notebook becomes a line in a monitoring plan: what would go wrong, the number that "
    "would show it, and the threshold at which someone acts. A model without such a plan is trusted until it fails expensively.",
    good="few measures, each tied to a decision, computed automatically every month.",
    bad="a dashboard of forty metrics nobody acts on.",
    here=f"six lines, each from a result above: the market turn (chapters 4, 8 and this one), new neighbourhoods (chapter 7), typing errors (chapter 4), the valuation ranges (chapters 7 "
    "and 8), the winner's curse (chapter 10) and the last one, which no test in this notebook can settle: a model that prices by neighbourhood repeats whatever shaped that "
    "neighbourhood's prices in the past. That one needs a person.",
    plain="a short list of warning lights, and what to do when each one comes on.",
)

# %% [markdown]
# ## 12 · Glossary: every term, as it was used here
#
# Each term below was applied in this notebook. The last column says where.

# %%
chapter("12 · Glossary: every term, as it was used here")
cover("applied glossary")
seen = covered()
glossary = pd.DataFrame(
    [
        {"term": en, "what it meant in this project": MEANING[en], "chapter": seen.get(en, "NOT COVERED").split(" · ")[0]}
        for _, en, _ in TOPICS
    ]
)
guide(glossary.sort_values("term", key=lambda s: s.str.lower()))
not_covered = [en for _, en, _ in TOPICS if en not in seen]
print(f"{len(TOPICS)} terms, {len(TOPICS) - len(not_covered)} demonstrated in this notebook")

# %% [markdown]
# ## 13 · Decision and insights: what to do on Monday

# %%
chapter("13 · Decision and insights: what to do on Monday")
# a pocket version of the readable model, for the calculator on the project page: eight inputs, weights in natural units
tiers = ["lowest-priced fifth", "second fifth", "middle fifth", "fourth fifth", "highest-priced fifth"]
hood_level = np.log(y_all / X_all["living_area"]).groupby(X_all["neighbourhood"]).median()
tier_of = pd.qcut(hood_level, 5, labels=tiers)
feat_all = F.add_features(X_all)


def pocket_frame(X: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "log_area": np.log(X["living_area"]),
            "age": feat["age"].fillna(fill_values["age"]),
            "condition": feat["condition"].fillna(fill_values["condition"]),
            "garage": np.minimum(X["garage"], 2),
            "pool": X["pool"],
            "renovated": X["renovated"],
        },
        index=X.index,
    )
    out["age_sq"] = out["age"] ** 2
    for t in tiers[1:]:
        out[t] = (X["neighbourhood"].map(tier_of) == t).astype(float)
    out["months_to_today"] = sim.MONTHS - feat["sale_month"]  # 0 for a home valued today
    out["before_turn"] = np.clip(sim.BREAK - feat["sale_month"], 0, None)
    return out.astype(float)


pocket = sm.OLS(np.log(y_all), sm.add_constant(pocket_frame(X_all, feat_all))).fit()
pocket_L = np.exp(pocket.predict(sm.add_constant(pocket_frame(L, L_feat), has_constant="add")))
pocket_error = mape_of(fair_L, pocket_L)
decisions = [
    f"**Stop choosing homes by price per square foot.** The hundred homes that rule picks are believed to be {curse[RULE]['believed']:.0%} underpriced and are truly "
    f"{curse[RULE]['true']:.0%}; they create {usd(at_budget[rule_key])} of value where the best possible choice creates {usd(at_budget['ceiling: the true NPV'])}.",
    f"**Buy with {winner}'s valuations.** On sales it had never seen it misses the price by {win_s['MAPE']:.1%} when a perfect valuer would miss by {top_s['MAPE']:.1%}, and its hundred picks create "
    f"{usd(at_budget[winner])}: {usd(at_budget[winner] - at_budget[rule_key])} more than today's rule and {usd(gap_value)} more than linear regression (interval {usd(gap_low)} to {usd(gap_high)}).",
    f"**Keep linear regression as the interpreter.** It is {(lin_s['MAPE'] - win_s['MAPE']) * 100:.2f} points less accurate, its weights match the planted truth to within {largest_gap:.3f}, and it is the "
    "model that can explain a valuation to the investment committee line by line.",
    f"**Discount every apparent bargain.** Among the model's picks the believed discount is {curse[winner]['believed']:.0%} and the true one {curse[winner]['true']:.0%}. Bid on about "
    f"{curse[winner]['true'] / curse[winner]['believed']:.0%} of the discount the model shows.",
    f"**Do not buy more than about {peak[winner][0]} homes of this batch at asking price.** Only {(true_kpi['NPV'] > 0).mean():.0%} of the listings beat the {sim.DISCOUNT_RATE:.0%} hurdle; beyond that point each purchase subtracts value.",
    f"**Give every valuation a range, and widen it for large homes.** The 10-90 range is {by_band['width of the 10-90 range'].iloc[0]:.0%} wide for small homes and "
    f"{by_band['width of the 10-90 range'].iloc[-1]:.0%} for the largest, and {inside:.0%} of sales fall inside it.",
    f"**Check the model against fresh sales every month.** A model left as it was at the market's peak overvalues by {old['bias']:.1%} and would approve {approved['stale'].mean():.0%} of the listings when {(true_npv > 0).mean():.0%} deserve it. In a neighbourhood with no "
    f"sales history expect an error near {cv_table.loc['LightGBM', logo_s]:.0%}.",
]
say("\n".join(f"{i}. {d}" for i, d in enumerate(decisions, 1)))
beat_linear = int((models_only["MAPE"] < board["Linear regression"]["MAPE"]).sum())
findings = [
    f"Feature engineering did most of the work. A linear model on logs, with age squared and the market's turn, misses by {board['Linear regression']['MAPE']:.2%} on validation; only {beat_linear} of the other "
    f"{len(models_only) - 1} models do better.",
    f"Random forest ({board['Random forest']['MAPE']:.1%}), SVR ({board['SVR (RBF kernel)']['MAPE']:.1%}), the neural network ({board['MLP regressor']['MAPE']:.1%}) and k-NN ({board['k-NN regression']['MAPE']:.1%}) all lose to linear regression.",
    f"Tuning the leader with a grid search changed its error by {abs(default_cb - tuned_mape) * 100:.2f} points; penalties (Ridge, Lasso, Elastic Net) changed nothing that matters.",
    f"Classical outlier tests flag real luxury homes; a plain rule from the business found all {int(planted.sum())} typing errors and nothing else.",
    f"Five normality tests split {len(rejecting_log)} to {5 - len(rejecting_log)} on the same log prices. D'Agostino-Pearson rejects in {dp_rate[1]:.0%} of samples of 100 sales and in {dp_rate[5]:.0%} of samples of 10,000, "
    "for a departure no chart shows.",
    f"A difference that is certain in the error metric ({vs_lin['difference'] * 100:.2f} points) is worth {usd(gap_value)} on a hundred purchases, with an interval from {usd(gap_low)} to {usd(gap_high)}.",
]
say("**What was tried and did not pay, or surprised:**\n\n" + "\n".join(f"- {f}" for f in findings))

# %% [markdown]
# ## 14 · Tests
#
# The checks below run every time the notebook is executed. If one fails, the page is not built.

# %%


def test_the_simulator_is_reproducible():
    again = sim.simulate()
    assert again.sales.equals(sales) and again.listings.equals(listings)


def test_the_test_sales_were_never_used_for_fitting():
    assert not set(X_test.index) & set(X_fit.index) and not set(X_valid.index) & set(X_train.index)


def test_the_screening_rule_removes_exactly_the_planted_errors():
    assert set(rule_flags) == set(planted.index[planted])


def test_anderson_darling_matches_statsmodels():
    from statsmodels.stats.diagnostic import normal_ad

    ours, theirs = distribution.anderson_darling(log_price), normal_ad(log_price.to_numpy())
    assert ours[0] == pytest.approx(theirs[0], rel=1e-6) and ours[1] == pytest.approx(theirs[1], rel=1e-6)


def test_dixon_critical_values_match_the_published_table():
    published = {3: 0.970, 4: 0.829, 5: 0.710, 6: 0.625, 7: 0.568}  # two-sided, 95%
    assert all(abs(outliers.dixon_critical(n, draws=100_000, seed=1) - q) < 0.01 for n, q in published.items())


def test_grubbs_and_rosner_find_a_planted_outlier():
    values = np.r_[np.random.default_rng(1).normal(size=80), 9.0]
    assert outliers.grubbs(values)["index"] == 80 and 80 in outliers.rosner_esd(values, 5)["index"]


def test_gradient_descent_reaches_the_exact_solution():
    assert batch_run["cost"][-1] == pytest.approx(floor, rel=1e-3) and np.all(np.diff(batch_run["cost"]) <= 1e-12)


def test_npv_is_zero_at_the_irr():
    flows = true_deal["flows"][:50]
    assert np.allclose([finance.npv(flows[[i]], r)[0] for i, r in enumerate(finance.irr(flows))], 0, atol=1.0)


def test_the_linear_pipeline_is_the_statsmodels_fit():
    assert np.allclose(linear.predict(X_valid), np.exp(ols.predict(sm.add_constant(D_valid))), rtol=1e-6)


def test_the_weights_of_the_linear_model_match_the_planted_truth():
    assert abs(ols.params["log_area"] - sim.ELASTICITY) < 0.02 and abs(ols.params["listing_photos"]) < 0.001


def test_the_chow_scan_finds_the_planted_break():
    assert abs(found_break - sim.BREAK) <= 2


def test_the_winner_beats_the_baseline_on_the_test_sales():
    assert (
        high_w < scores.loc["Appraiser's rule", "MAPE"]
        and scores.loc[winner, "MAPE"] >= scores.loc["Fair value (ceiling)", "MAPE"]
    )


def test_the_valuation_range_covers_what_it_promises():
    assert 0.75 < inside < 0.85


def test_the_model_buys_better_than_the_rule_and_no_better_than_the_truth():
    assert at_budget[rule_key] < at_budget[winner] <= at_budget["ceiling: the true NPV"]


def test_every_topic_of_the_contract_is_demonstrated():
    assert not not_covered, f"not demonstrated: {not_covered}"


def test_the_summary_at_the_top_matches_the_results():
    rule_c = curse[RULE]
    assert (f"{rule_s['MAPE']:.1%}", f"{win_s['MAPE']:.1%}", f"{top_s['MAPE']:.1%}") == ("13.2%", "7.7%", "7.0%")
    assert (
        f"{rule_c['believed']:.0%}",
        f"{rule_c['true']:.0%}",
        f"{curse[winner]['true'] / curse[winner]['believed']:.0%}",
    ) == ("42%", "6%", "76%")
    assert (f"{approved['stale'].mean():.0%}", f"{(true_npv > 0).mean():.0%}") == ("72%", "37%")
    millions = [at_budget[k] / 1e6 for k in (winner, rule_key, "ceiling: the true NPV", "at random")]
    assert [f"{m:.1f}" for m in millions] == ["5.5", "2.2", "5.9", "-1.2"]
    assert winner == "CatBoost" and len(listings) == 2000 and BUDGET == 100


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"


# %% tags=["export"]
def thin(values, points: int = 420) -> list:
    values = np.asarray(values, dtype=float)
    return [round(float(v), 5) for v in values[np.unique(np.linspace(0, len(values) - 1, points).astype(int))]]


show_i = np.random.default_rng(SEED).choice(len(y_test), 500, replace=False)
results = {
    "sales": len(sales),
    "listings": len(listings),
    "neighbourhoods": int(sales["neighbourhood"].nunique()),
    "models": len(models_only),
    "budget": BUDGET,
    "winner": winner,
    "split": {"train": len(X_train), "validation": len(X_valid), "test": len(X_test)},
    "errors": {
        "planted": int(planted.sum()),
        "found by the rule": int(found.iloc[3]["errors found"]),
        "luxury flagged by Rosner": int(found.iloc[1]["luxury homes flagged"]),
    },
    "test": {name: {k: float(v) for k, v in scores.loc[name].items()} for name in scores.index},
    "winner_interval": [low_w, high_w],
    "league": [
        {"model": n, "family": r["family"], "MAPE": float(r["MAPE"]), "fair": float(r["MAPE vs fair value"])}
        for n, r in league.iterrows()
    ],
    "duel": {
        "points": float(vs_lin["difference"] * 100),
        "low": float(vs_lin["low"] * 100),
        "high": float(vs_lin["high"] * 100),
    },
    "truth_check": {
        "elasticity": float(ols.params["log_area"]),
        "planted": sim.ELASTICITY,
        "largest gap": largest_gap,
        "inside": int(truth_check["inside the 95% interval"].sum()),
    },
    "grouped": {
        "random": float(cv_table.loc["LightGBM", random_s]),
        "new neighbourhood": float(cv_table.loc["LightGBM", logo_s]),
    },
    "range": {
        "coverage": inside,
        "small": float(by_band["width of the 10-90 range"].iloc[0]),
        "large": float(by_band["width of the 10-90 range"].iloc[-1]),
    },
    "chow": {
        "months": [int(m) for m in chow_scan.index],
        "F": [round(float(v), 2) for v in chow_scan],
        "found": found_break,
        "planted": sim.BREAK,
    },
    "gd": {
        name: {"epochs": thin(np.maximum(run["rows_seen"], 1) / len(g_y)), "gap": thin(run["cost"] / floor - 1)}
        for name, run in runs.items()
    },
    "money": {
        "sizes": [int(k) for k in sizes],
        "curves": {name: [round(float(v)) for v in c] for name, c in curves.items()},
        "at_budget": at_budget,
        "peak": {name: list(v) for name, v in peak.items()},
        "gap": [gap_value, gap_low, gap_high],
        "shared": shared_picks,
        "curse": curse,
        "share_positive": float((true_kpi["NPV"] > 0).mean()),
        "per_point": float(-slope),
        "blur": {"error": [round(float(v), 4) for v in blur.iloc[:, 0]], "npv": [round(float(v)) for v in blur.iloc[:, 1]]},
        "on_listings": {k: float(v) for k, v in on_listings.items()},
    },
    "scatter": {
        "price": [round(float(v)) for v in y_test.to_numpy()[show_i]],
        **{
            name: [round(float(v)) for v in pred_test[name][show_i]]
            for name in ("Appraiser's rule", "Linear regression", winner)
        },
    },
    "by_band": {name: [round(float(v), 4) for v in by_band_test[name]] for name in by_band_test.columns},
    "bands": [str(b) for b in by_band_test.index],
    "stale": {
        "old bias": old["bias"],
        "new bias": new["bias"],
        "old MAPE": old["MAPE"],
        "new MAPE": new["MAPE"],
        "approved": {k: float(v.mean()) for k, v in approved.items()},
        "bought": bought,
        "top": stale_top,
        "months": [int(m) for m in old["by month"].index],
        "old by month": [float(v) for v in old["by month"]],
        "new by month": [float(v) for v in new["by month"]],
    },
    "calculator": {
        "intercept": float(pocket.params["const"]),
        "terms": {k: float(v) for k, v in pocket.params.items() if k not in ("const", "months_to_today", "before_turn")},
        "error": float(pocket_error),
        "tiers": tiers,
    },
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {
        p: version(p) for p in ("numpy", "pandas", "scikit-learn", "statsmodels", "lightgbm", "xgboost", "catboost")
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml03_property_valuation.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
print(f"{len(results['covered'])} topics demonstrated · {results['seconds']} s · results written")
