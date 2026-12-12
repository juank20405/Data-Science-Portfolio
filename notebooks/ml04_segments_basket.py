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
# # Customer segments and market basket: who the members are, and what to promote together
#
# **Question.** A membership warehouse club knows what each of its 30,000 members buys and treats them all the same:
# one grid of recency, frequency and spend decides who gets which offer. Which kinds of member does the club really
# have, and which products should it promote together?
#
# **How this notebook is written.** It is a story in 13 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# The project is also a tour of learning without labels: ten ways of grouping members, four ways of drawing 23
# columns on a flat map, the tests that compare three or more groups, and two algorithms that find what is bought
# together are each applied, compared, and kept or discarded with a stated reason. Chapter 12 is a glossary of all
# 61 terms, defined by what they did here.
#
# All data is simulated. The simulator is part of the project, so the kind of member each card belongs to, the pairs
# of products that are bought together for a reason and the offer each member responds to are known, and every method
# can be checked against them. Nothing comes from an employer or a client.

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
import umap
from scipy import stats as st
from scipy.cluster import hierarchy
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, HDBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p04_segments)
from mlkit import basket, cluster, compare, groups, stats, story  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p04_segments.data_gen import simulate as sim  # noqa: E402
from p04_segments.src import features as F  # noqa: E402
from p04_segments.src import value as V  # noqa: E402
from p04_segments.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.width", 170, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
SEGMENTS, OFFERS = sim.SEGMENTS, sim.OFFERS
COLOUR = dict(zip(SEGMENTS, (BLUE, ORANGE, GREEN, AMBER, PINK)))  # one colour per kind of member, everywhere
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731

club = sim.simulate()  # the whole club: till lines, members, products, a survey, and the truth behind them
lines, members, products, survey = club.lines, club.members, club.products, club.survey
names = list(products["product"])
hidden = club.truth.set_index("member_id")  # what only the simulator knows; never used to build anything, only to score

# %% [markdown]
# ## 1 · Executive summary
#
# - **The decision.** Assign offers by five behaviour segments instead of the RFM grid. Sending each segment its own offer adds
#   **$197,636** of gross margin a quarter, net of the cost of running the segments, against **$87,925** for the grid and
#   **$104,520** for one offer to everybody. The grid stays for what it still does a little better: saying who will come back.
# - **The segments.** Family stock-up, small business, deal seeker, premium food and wine, occasional. Plain k-means on 23
#   behaviour columns places **83%** of members in the kind the simulator planted (adjusted Rand index **0.62**). A model that
#   is told the truth reaches 0.69, and the RFM grid 0.08.
# - **Ten ways of grouping were compared, and the simplest won.** k-prototypes tied and was dropped; k-medoids, Gaussian
#   mixtures, spectral clustering and Ward linkage are behind by more than chance; single and average linkage, DBSCAN and
#   HDBSCAN find one crowd. DBSCAN turned out to be the right tool for something else: it isolated all 12 reseller accounts.
# - **How many segments was settled with money.** Three internal indices preferred two groups; the net gain peaks at five.
# - **History limits the result, not the algorithm.** Members with eight or more visits are placed right 97% of the time;
#   with one visit, 66%. Every label is stored with its second choice and a clarity score.
# - **The design of the trial is worth more than the choice of method.** A trial open to every member picks the wrong offer
#   for small business more than half the time (plan worth **$187,463**); the same trial without 18 outlier accounts keeps
#   **$224,787**, 99% of perfect testing.
# - **What is bought together.** All 11 planted pairs are found (lift 4 to 21). The most frequent pair, bananas and milk, has a
#   lift of 1.00; charcoal and ice cream share a season, not a basket; napkins and paper cups share a kind of buyer; two pairs
#   are habits of one segment only. In the checkout
#   slot, rules chosen by confidence times margin add **$115** per 1,000 receipts against **$54** for the best seller:
#   real, and about 34 times smaller than what the segments add over today's grid in a year.
# - **What this does not show.** The responses to offers and suggestions are simulated. The method transfers; the dollar
#   figures need a trial on real members.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **Two decisions.** Marketing sends one offer a quarter to each member and has to decide which one. Merchandising
# has one suggestion slot at the checkout ("members who bought this also take...") and has to decide what to put
# in it. Both are decisions about what goes with what: which offer with which member, which product with which basket.
#
# **The KPIs.** For offers, the *extra gross margin of the quarter*: what members buy on top of what they would have
# bought anyway, minus the cost of the offer. For the checkout, the *gross margin added per 1,000 receipts*.
# Along the way the usual sales KPIs are reported per segment: revenue, average order value, repurchase frequency,
# gross margin and lifetime value.

# %%
chapter("2 · Business understanding")
costs = pd.DataFrame(
    {
        "decision": [
            "which offer to each member",
            "which offer to each member",
            "what to suggest at the checkout",
            "what to suggest at the checkout",
        ],
        "the mistake": [
            "lumping two different kinds of member into one group",
            "splitting one kind of member into two groups",
            "promoting two products that only look related",
            "missing a pair that really goes together",
        ],
        "what it costs": [
            "one offer for both: it fits one and misses, or even annoys, the other (a deals booklet sent to a wine buyer loses margin)",
            f"an extra campaign to design and run for nothing: about {usd(sim.COST_PER_SEGMENT)} a quarter",
            "the suggestion slot is spent on something the member would have bought or ignored anyway",
            "margin left on the table at every receipt that had the first product and not the second",
        ],
    }
)
guide(costs)
explain(
    "What success looks like, decided before looking at the data",
    why="without labels there is no accuracy to report, so it is tempting to call any tidy-looking grouping a success. Fixing the yardstick "
    "first avoids that: a segmentation is only worth having if acting on it earns more than what the club does today.",
    good="the new segments earn more extra margin than today's grid, by an amount whose 95% interval excludes zero; and the product pairs promoted "
    "add more margin per receipt than suggesting the best seller.",
    bad="segments that look neat on a chart and change no decision, or rules with impressive numbers that describe what people buy anyway.",
    here="the baseline for segments is the grid marketing uses today (recency, frequency, monetary value: RFM), and for the checkout it is the best seller. "
    "Because the data is simulated, two more yardsticks exist that no real project has: the true kind of each member, and the true response to each offer. "
    "They are used only to score.",
    plain="the test is not whether the groups look nice. It is whether treating the groups differently makes more money than treating everybody with today's grid.",
    topics=["CRISP-DM", "baseline"],
)

# %% [markdown]
# ## 3 · The data: a simulator with a known truth
#
# The club is generated by `data_gen/simulate.py`. A real till file has no column saying what kind of member someone
# is, and neither does this one: the simulator keeps that in a separate table that the analysis never reads. What the
# simulator plants, and what a good method should therefore find, is listed below.

# %%
chapter("3 · The data: a simulator with a known truth")
planted = pd.DataFrame(
    {
        "kind of member": SEGMENTS,
        "share of members": [f"{s:.0%}" for s in sim.SHARE],
        "visits per month": sim.VISITS,
        "products per receipt": sim.LINES,
        "what sets it apart": [
            "weekend stock-ups of fresh food, dairy, baby and household products",
            "weekday mornings, many units of each product, office and catering supplies, delivery",
            "looks for whatever is on promotion; value ranges; thin margins",
            "wine, deli and premium ranges; hardly ever on promotion; the best margins",
            "comes a couple of times a year and buys a bit of everything",
        ],
    }
)
guide(planted)
guide(club.rules)
response = pd.DataFrame(sim.RESPONSE, index=SEGMENTS, columns=OFFERS)
guide(response.rename_axis("extra margin per member per quarter, $").reset_index())
explain(
    "The truth the simulator plants",
    why="with real data nobody knows the right answer of a segmentation, so methods can only be compared by indirect signs. Here the right answer "
    "exists, and each method can be marked against it. That is the one advantage of simulated data, and the notebook uses it all the time.",
    good="a simulator whose truth is realistic enough to be hard: kinds of member that overlap, habits that vary from person to person, pairs of "
    "products that look related and are not.",
    bad="five clouds so far apart that any method finds them. That teaches nothing about which method to trust.",
    here=f"five kinds of member; each member's habits are scattered around those of their kind, and most have only a handful of receipts to show them. "
    f"{int((club.rules['planted probability'] > 0).sum())} pairs of products are bought together for a reason "
    f"({int(club.rules['for'].ne('everyone').sum())} of them by one kind of member only) and {int((club.rules['planted probability'] == 0).sum())} pairs only look related: "
    "two best sellers, two substitutes, and two products that both sell in summer. The last table is what each kind of member adds to the margin when sent each of "
    "five offers: the right offer earns money, the wrong one earns little or loses some.",
    plain="the answers are in a sealed envelope. The methods work without it, and at the end the envelope is opened to see who was right.",
    topics=["seed", "reproducibility"],
)

# %%
flaws = pd.DataFrame(
    [
        ("double scans", "the same product is scanned twice on a receipt", "0.3% of lines", "chapter 4: removed"),
        (
            "returns",
            "a negative line on a new receipt, days later",
            "0.8% of lines",
            "chapter 4: taken off the member's spend, kept out of the baskets",
        ),
        (
            "missing prices",
            "the price did not reach the file (at random: MCAR)",
            "0.5% of lines",
            "chapter 4: filled from the price list",
        ),
        (
            "guest cards",
            "three cards kept at the till for shoppers without one",
            "about 1,000 receipts each",
            "chapter 4: found and removed",
        ),
        (
            "resellers",
            "a dozen business accounts that buy by the pallet",
            "25 times the usual units",
            "chapters 6 and 7: logs, and a centre that is a real member",
        ),
        (
            "members who decline to answer",
            "age is missing more often for the oldest (MNAR); household size is skipped online (MAR)",
            "8% to 40%",
            "chapter 4: shown; not used to segment",
        ),
        (
            "seasons",
            "a December peak, and summer products",
            "+35% in the last month",
            "chapters 4 and 8: a pair that is only seasonal",
        ),
        ("new members", "12% join during the year", "", "chapter 8: little history, unsure segment"),
        ("a change of habits", "some families start hunting for deals", "20% in the later sample", "chapter 11: drift"),
    ],
    columns=["flaw", "what happens", "how much", "where it is dealt with"],
)
guide(flaws)
guide(pd.DataFrame({"column (till lines)": list(sim.LINE_DICTIONARY), "what it is": list(sim.LINE_DICTIONARY.values())}))
guide(pd.DataFrame({"column (members)": list(sim.MEMBER_DICTIONARY), "what it is": list(sim.MEMBER_DICTIONARY.values())}))
guide(pd.DataFrame({"column (survey)": list(sim.SURVEY_DICTIONARY), "what it is": list(sim.SURVEY_DICTIONARY.values())}))
show_source(sim.simulate, "The generator: members, receipts, lines, what is planted on top, and the flaws")
print(
    f"{len(lines):,} till lines · {lines['basket_id'].nunique():,} receipts · {len(members):,} members · {len(products)} products · {len(survey):,} survey answers"
)
lines.head(5)
# %% [markdown]
# ## 4 · First look at the data (EDA)
#
# Before any method is run, the file is read the way an analyst reads a new extract: what is in it, what is broken,
# how the money is spread, and what the club does with it today.

# %%
chapter("4 · First look at the data (EDA)")
buy, returned, repair = F.clean(lines, products)  # purchases only, with amount and margin per line; returns kept apart
receipts_per_card = lines.groupby("member_id")["basket_id"].nunique().sort_values(ascending=False)
unknown_cards = sorted(set(repair["shared cards"]) - set(members["member_id"]))
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5), gridspec_kw={"width_ratios": [1.25, 1]})
top = receipts_per_card.head(12)
axes[0].bar(range(len(top)), top.to_numpy(), color=[ORANGE if c in repair["shared cards"] else BLUE for c in top.index])
axes[0].set_yscale("log"), axes[0].set_xticks(
    range(len(top)), [str(c) for c in top.index], rotation=45, ha="right", fontsize=8
)
axes[0].axhline(F.MAX_BASKETS, color=INK, lw=1, ls="--"), axes[0].text(
    11.4, F.MAX_BASKETS * 1.12, f"{F.MAX_BASKETS} receipts a year", ha="right", fontsize=8
)
axes[0].set_title("Receipts in the year, the 12 busiest cards (log scale)"), axes[0].set_xlabel("card number")
fixes = pd.Series(
    {
        "return lines": repair["return lines"],
        "lines on shared cards": repair["lines on shared cards"],
        "prices filled in": repair["prices filled in"],
        "double scans": repair["double scans"],
    }
)
axes[1].barh(fixes.index[::-1], fixes.to_numpy()[::-1], color=GREY)
for i, v in enumerate(fixes.to_numpy()[::-1]):
    axes[1].text(v, i, f" {v:,}", va="center", fontsize=9)
axes[1].set_xlim(0, fixes.max() * 1.25), axes[1].set_title("Lines repaired or set aside")
plt.show()
units = buy.groupby("member_id")["quantity"].mean()
bulk = units[units > 20]
explain(
    "What is broken in the file",
    why="a till file is a by-product of selling, not a dataset. Each flaw left in it ends up inside a segment or a rule: a card shared at the till "
    "looks like the club's best customer, a double scan looks like two products bought together, a return looks like a purchase.",
    good="every repair is counted and justified, and what is removed is small next to what is kept.",
    bad="segmenting first and discovering afterwards that the 'top segment' is three cards kept in a drawer at the till.",
    here=f"of {repair['lines']:,} lines, {repair['purchase lines kept']:,} are kept as purchases. {repair['double scans']:,} double scans are dropped (the same product twice on one receipt) and "
    f"{repair['prices filled in']:,} missing prices are filled from the price list. {repair['return lines']:,} return lines are kept apart: they come off the member's spend, and stay out of "
    f"the baskets. {len(repair['shared cards'])} cards have about {int(receipts_per_card.head(3).mean()):,} receipts each when the busiest real member has {int(receipts_per_card.iloc[3])}; "
    f"they are not in the members table ({', '.join(str(c) for c in unknown_cards)}), so they are guest cards and their {repair['lines on shared cards']:,} lines are set aside. "
    f"{len(bulk)} accounts buy more than 20 units of each product on average: they are real members (resellers), so they stay, and chapter 6 makes sure they cannot dominate.",
    plain="before asking who the customers are, check that every 'customer' in the file is a person and every line is a real purchase.",
    topics=["EDA"],
)

# %%
table = F.member_table(buy, returned, products)  # one row per member who bought in months 1-9: the window
after = F.outcomes(buy, returned, table.index)  # what the same members did in months 10-12: never used to build anything
truth = hidden.loc[table.index]
y = truth["segment"].map(SEGMENTS.index).to_numpy()
window = buy[buy["day"] < F.WINDOW]
per_week = window.drop_duplicates("basket_id").groupby(window["day"] // 7)["basket_id"].size()
all_weeks = buy.drop_duplicates("basket_id").groupby(buy["day"] // 7)["basket_id"].size().iloc[:51]
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), gridspec_kw={"width_ratios": [1, 1.25, 1]})
axes[0].hist(np.log10(table["spend"]), bins=50, color=BLUE)
axes[0].set_xticks([1, 2, 3, 4, 5], ["$10", "$100", "$1K", "$10K", "$100K"]), axes[0].set_yticks([])
axes[0].set_title("Spend per member (log scale)")
axes[1].plot(all_weeks.index, all_weeks.to_numpy(), color=BLUE)
axes[1].axvspan(F.WINDOW / 7, 51, color=GREY, alpha=0.18), axes[1].text(
    F.WINDOW / 7 + 0.4, all_weeks.min() * 1.01, "the next quarter", fontsize=8
)
axes[1].set_xlabel("week"), axes[1].set_title("Receipts per week")
visit_counts = table["visits"].clip(upper=15).value_counts().sort_index()
axes[2].bar(visit_counts.index, visit_counts.to_numpy(), color=BLUE)
axes[2].set_xticks([1, 5, 10, 15], ["1", "5", "10", "15+"]), axes[2].set_xlabel("visits in the window"), axes[2].set_title(
    "Members by number of visits"
)
plt.show()
revenue, margin = float(table["spend"].sum()), float(table["gross_margin"].sum())
top_decile = float(table["spend"].nlargest(len(table) // 10).sum() / revenue)
few_visits = float((table["visits"] <= 2).mean())
kpi_now = pd.DataFrame(
    [
        (
            "revenue",
            "what members paid, net of returns",
            usd(revenue),
            "the size of the business; says nothing about profit",
        ),
        (
            "AOV (average order value)",
            "revenue / receipts",
            usd(revenue / table["visits"].sum()),
            "how big a typical visit is",
        ),
        (
            "repurchase frequency",
            "visits per member per month, and members who come back next quarter",
            f"{table['visits'].sum() / len(table) / V.WINDOW_MONTHS:.2f} a month; {after['came_back'].mean():.0%} come back",
            "how often the club is chosen again",
        ),
        (
            "gross margin",
            "revenue minus the cost of the goods sold",
            f"{usd(margin)} ({margin / revenue:.1%} of revenue)",
            "what is left to pay for everything else",
        ),
    ],
    columns=["KPI", "how it is computed", "months 1-9", "what it tells"],
)
guide(kpi_now, topics=["revenue", "AOV (average order value)", "repurchase frequency", "gross margin"])
explain(
    "How the money and the visits are spread",
    why="the shape of the data decides what the methods can do. Clustering measures distances between members, and a column whose values span "
    "four orders of magnitude will dominate every distance unless it is tamed. The number of visits says how much is known about each member.",
    good="knowing, before modelling, which columns are skewed (they will be taken in logs) and how much history each member has.",
    bad="feeding raw dollars to a distance-based method, or trusting the 'profile' of a member seen once.",
    here=f"{len(table):,} of the {len(members):,} members bought in the nine-month window; the others have nothing to be segmented on yet. Spend runs from a few dollars to "
    f"{usd(table['spend'].max())}, and the top tenth of members brings {top_decile:.0%} of the revenue. Receipts climb in summer and jump in the last weeks of the year. "
    f"{few_visits:.0%} of the members came only once or twice: whatever is said about their tastes rests on one or two receipts. The grey band is the next quarter, "
    "which is kept aside to check later whether the segments say anything about the future.",
    plain="a few members spend enormous amounts and most members have been seen only a handful of times. Both facts shape everything that follows.",
)

# %%
age_missing = members["age_band"].isna()
size_missing = members["household_size"].isna()
size_by_channel = size_missing.groupby(members["signup_channel"]).mean()
price_missing = lines["unit_price"].isna()
price_test = stats.chi2_independence(pd.crosstab(lines["department"], price_missing))
seg_all = hidden.loc[members["member_id"], "segment"].to_numpy()
age_by_true = pd.Series(age_missing.to_numpy()).groupby(seg_all).mean()
missing = pd.DataFrame(
    [
        (
            "unit_price (till lines)",
            f"{price_missing.mean():.2%}",
            "MCAR: missing completely at random",
            f"the same in every department (chi-square p {stats.fmt_p(price_test.p)})",
            "filled from the price list: nothing is lost",
        ),
        (
            "household_size (members)",
            f"{size_missing.mean():.1%}",
            "MAR: missing at random given another column",
            f"{size_by_channel['online']:.0%} missing for online signups, {size_by_channel['warehouse']:.0%} in the warehouse",
            "can be handled using the signup channel",
        ),
        (
            "age_band (members)",
            f"{age_missing.mean():.1%}",
            "MNAR: missing because of its own value",
            "nothing in the data shows it; the simulator knows the oldest members decline more often",
            "cannot be repaired from the data: left out of the model",
        ),
    ],
    columns=["column", "missing", "kind", "evidence", "what is done"],
)
guide(missing)
explain(
    "Three kinds of missing value",
    why="how a gap is treated depends on why it is there. If it is pure accident, dropping or filling it does no harm. If it depends on something "
    "that was recorded, it can be modelled. If it depends on the missing value itself, no method can recover it and any filling is a guess.",
    good="each gap is classified with evidence, and the columns that cannot be trusted are kept out of the model.",
    bad="filling every gap with the average and moving on.",
    here=f"prices are missing at random ({price_missing.mean():.2%} in every department) and are simply looked up. Household size is missing for {size_by_channel['online']:.0%} of the members who "
    f"signed up online and {size_by_channel['warehouse']:.0%} of the others: the cause is visible in another column. Age is the dangerous one. Its gaps look harmless in the data; only the "
    f"simulator knows that the oldest members hide their age four times as often as the rest. For that reason, and because offers should not depend on age, the segmentation "
    "uses behaviour only: what people buy, when and how. The member attributes are kept for describing the segments afterwards.",
    plain="a blank can be an accident, a habit of a certain kind of person, or a way of not telling. Only the first is safe to fill in.",
)

# %%
grid = F.rfm(table)  # today's segmentation: recency, frequency and monetary value, each scored 1 to 5
group = grid["group"]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1, 1.15]})
cells = (
    table.assign(R=grid["R"], F=grid["F"])
    .pivot_table(index="R", columns="F", values="spend", aggfunc="mean")
    .sort_index(ascending=False)
)
image = axes[0].imshow(np.log10(cells.to_numpy()), cmap="Blues", aspect="auto")
for i in range(5):
    for j in range(5):
        v = cells.to_numpy()[i, j]
        axes[0].text(j, i, f"${v:,.0f}", ha="center", va="center", fontsize=8, color="white" if np.log10(v) > 2.7 else INK)
axes[0].set_xticks(range(5), cells.columns), axes[0].set_yticks(range(5), cells.index), axes[0].grid(False)
axes[0].set_xlabel("frequency score (5 = most visits)"), axes[0].set_ylabel("recency score (5 = most recent)")
axes[0].set_title("Average spend in each cell of the RFM grid")
sizes = group.value_counts().reindex(F.RFM_GROUPS)
share_rev = table.groupby(group)["spend"].sum().reindex(F.RFM_GROUPS) / revenue
pos = np.arange(5)
axes[1].bar(pos - 0.2, sizes / len(table), width=0.4, color=GREY, label="share of members")
axes[1].bar(pos + 0.2, share_rev, width=0.4, color=BLUE, label="share of revenue")
axes[1].set_xticks(pos, F.RFM_GROUPS, fontsize=8.5), axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[
    1
].legend()
axes[1].set_title("The five groups marketing uses today")
plt.show()
show_source(F.rfm)
rfm_ari = adjusted_rand_score(y, group)
explain(
    "Today's segmentation: the RFM grid",
    why="every method needs something to beat. Here it is what marketing already does: score each member from 1 to 5 on how recently they came, "
    "how often, and how much they spent, and name the corners of the grid. It is simple, fast, and every retailer has one.",
    good="a baseline that is really in use, so beating it means changing what the business does.",
    bad="comparing a new method with nothing, or with a baseline nobody would defend.",
    here=f"the grid puts {sizes['Champions'] / len(table):.0%} of members in Champions, who bring {share_rev['Champions']:.0%} of the revenue, and {sizes['Hibernating'] / len(table):.0%} in Hibernating. "
    f"It measures how much each member is worth, and it does that well. It says nothing about what they buy or why: a caterer and a large family land in the same cell. "
    f"Against the simulator's five kinds of member its agreement is {rfm_ari:.2f} on a scale where 0 is chance and 1 is perfect (the adjusted Rand index, explained in chapter 8).",
    plain="today's grid sorts members by how good a customer they are. The question of this project is a different one: what kind of customer they are.",
    topics=["RFM", "baseline"],
)

# %% [markdown]
# ## 5 · Statistical tests: do groups of members really differ?
#
# The club already has groups: the five of the RFM grid. Before building new ones, this chapter asks the question
# any segmentation must answer, with the tests made for it: do the groups differ on things that were **not** used to
# form them? Testing a grouping on its own ingredients proves nothing (groups built from spend differ in spend by
# construction). So the outcomes below are the survey, the preferred channel and what members did in the next
# quarter. The same tests are run again in chapter 8 on the new segments, and the two are compared.

# %%
chapter("5 · Statistical tests: do groups of members really differ?")
by_group = lambda series, labels, order: {
    g: series[(labels.loc[series.index] == g).to_numpy()].to_numpy(dtype=float) for g in order
}  # noqa: E731
answers = survey.set_index("member_id")
answers = answers[answers.index.isin(table.index)]
channel_table = pd.crosstab(group, table["preferred_channel"]).reindex(F.RFM_GROUPS)
channel_test = stats.chi2_independence(channel_table)
guide(
    (channel_table.div(channel_table.sum(1), axis=0) * 100)
    .round(1)
    .rename_axis("% of the group's members, by preferred channel")
    .reset_index()
)
channel_test.show(
    "Is the RFM group related to the channel a member prefers? Chi-square, and Cramér's V",
    why="two labels per member (group and preferred channel) form a table of counts. The chi-square test asks whether the rows of that table "
    "have the same mix; Cramér's V says how strong the relation is, from 0 to 1. With tens of thousands of members the first question is almost "
    "always answered 'yes', so the second one is the one that matters.",
    here=f"The mix does differ ({channel_test.statistic:,.0f} on {channel_test.extra['dof']} degrees of freedom), and the difference is {channel_test.effect_size}: delivery is preferred by "
    f"{channel_table.loc['Champions', 'delivery'] / channel_table.loc['Champions'].sum():.0%} of Champions and {channel_table.loc['Hibernating', 'delivery'] / channel_table.loc['Hibernating'].sum():.0%} "
    "of Hibernating members, and otherwise the rows look alike. Knowing the group tells almost nothing about the channel.",
    plain="with 27,000 members any tiny difference is 'statistically significant'. The useful number is the size of the difference, and here it is close to nothing.",
    topics=["Cramér's V"],
)

# %%
intent = by_group(answers["renewal_intent"], group, F.RFM_GROUPS)
intent_test = groups.anova(intent)
intent_pairs, intent_scheffe = groups.tukey_hsd(intent), groups.scheffe(intent)
fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.7), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.62})
parts = axes[0].violinplot(list(intent.values()), showmeans=True, showextrema=False)
for body in parts["bodies"]:
    body.set_facecolor(BLUE), body.set_alpha(0.45)
axes[0].set_xticks(range(1, 6), F.RFM_GROUPS, fontsize=8.5), axes[0].set_ylabel("likelihood to renew, 0-100")
axes[0].set_title("Renewal intent by RFM group (line = mean)")
for i, row in intent_pairs.iterrows():
    axes[1].plot([row["lower"], row["upper"]], [i, i], color=BLUE if row["differs"] else GREY, lw=2.4)
    axes[1].plot(row["difference"], i, "o", color=INK, ms=4)
axes[1].axvline(0, color=INK, lw=1, ls="--"), axes[1].set_yticks(
    range(len(intent_pairs)), intent_pairs["pair"], fontsize=8
), axes[1].invert_yaxis()
axes[1].set_xlabel("difference in mean renewal intent, with Tukey's 95% interval"), axes[1].set_title(
    "Which pairs differ (blue = interval excludes 0)"
)
plt.show()
intent_test.show(
    "One-way ANOVA, and eta squared: do the five groups have the same average renewal intent?",
    why="comparing five groups two at a time would take ten t-tests, and with ten tests at 5% a false alarm is likely. The analysis of variance asks "
    "one question for all groups at once: is the spread between the group averages larger than the spread inside the groups would produce by chance? "
    "Its F is that ratio. Eta squared is the share of all the variation in the outcome that the grouping accounts for.",
    good="assumptions hold, a small p-value, and an eta squared of at least 0.06 (medium): the grouping explains a visible part of the outcome.",
    bad="a failed assumption (use Welch's ANOVA or Kruskal-Wallis instead), or a small p-value with an eta squared under 0.01: real and irrelevant.",
    here=f"F is {intent_test.statistic:.1f} on {intent_test.extra['df'][0]} and {intent_test.extra['df'][1]:,} degrees of freedom. The grouping accounts for {intent_test.effect:.1%} of the variation in "
    f"renewal intent ({intent_test.effect_size}; omega squared, the less optimistic version, {intent_test.extra['omega_squared']:.3f}). Champions answer {np.mean(intent['Champions']):.0f} on average and "
    f"Hibernating members {np.mean(intent['Hibernating']):.0f}. The grid was built from visits and spend, the survey was not: it does capture engagement.",
    plain="the five groups do differ in how likely they say they are to renew, and the differences are big enough to matter. The test also says its own conditions were met.",
    topics=["one-way ANOVA", "eta squared"],
)
both = intent_pairs[["pair", "difference", "p", "differs"]].rename(
    columns={"p": "p (Tukey HSD)", "differs": "differs (Tukey)"}
)
both["p (Scheffé)"], both["differs (Scheffé)"] = intent_scheffe["p"], intent_scheffe["differs"]
guide(both.round(4))
widest = float(
    ((intent_scheffe["upper"] - intent_scheffe["lower"]) / (intent_pairs["upper"] - intent_pairs["lower"])).mean()
)
explain(
    "Which pairs differ: Tukey HSD and Scheffé's test",
    why="the ANOVA only says that at least one group differs. A post hoc test compares the pairs while keeping the chance of any false alarm at 5% "
    "over the whole family of comparisons. Tukey's test is built for exactly the pairwise comparisons. Scheffé's protects every comparison one "
    "could invent after seeing the data (for instance 'the two best groups against the three others'), and pays for that with wider intervals.",
    good="the two tests agree on the pairs that matter; pairs that do not differ are named as such instead of being forced.",
    bad="running ten separate t-tests and reporting the ones under 0.05.",
    here=f"Tukey finds {int(intent_pairs['differs'].sum())} of the 10 pairs different and Scheffé {int(intent_scheffe['differs'].sum())}; Scheffé's intervals are {widest - 1:.0%} wider. "
    f"The pairs that do not differ are {' and '.join(intent_pairs.loc[~intent_pairs['differs'], 'pair'])}: groups with similar numbers of visits. "
    "Both tests assume the groups have the same variance, which the ANOVA card above confirmed.",
    plain="after 'the groups are not all the same' comes 'which ones?'. Two tests answer; the cautious one needs a little more evidence, and here they agree.",
    topics=["Tukey HSD", "Scheffé's test"],
)
satisfaction_test = groups.anova(by_group(answers["satisfaction"], group, F.RFM_GROUPS))
say(
    f"**The same test on satisfaction says no.** Asked how satisfied they are with the range, the five RFM groups answer the same: F {satisfaction_test.statistic:.2f}, "
    f"p {stats.fmt_p(satisfaction_test.p)}, eta squared {satisfaction_test.effect:.3f}. That is what 'no evidence of a difference' looks like, and it is a finding: "
    "today's grid knows how engaged a member is and nothing about what they think of what is on the shelves. No post hoc test is run after a 'no'."
)

# %%
spend_next = by_group(after["next_spend"], group, F.RFM_GROUPS)
spend_anova, spend_welch, spend_kw = (
    groups.anova(spend_next),
    groups.welch_anova(spend_next),
    groups.kruskal_wallis(spend_next),
)
spend_gh, spend_dunn = groups.games_howell(spend_next), groups.dunn(spend_next)
fig, ax = plt.subplots(figsize=(8.4, 3.5))
ax.boxplot(
    [np.log10(v + 1) for v in spend_next.values()],
    showfliers=False,
    patch_artist=True,
    boxprops={"facecolor": BLUE, "alpha": 0.4, "edgecolor": BLUE},
    medianprops={"color": INK},
)
for i, v in enumerate(spend_next.values(), 1):
    ax.plot(i, np.log10(v.mean() + 1), "D", color=ORANGE, ms=6)
ax.set_xticks(range(1, 6), F.RFM_GROUPS), ax.set_yticks([0, 1, 2, 3], ["$0", "$10", "$100", "$1,000"])
ax.set_title("Spend in the next quarter by RFM group (box = middle half, line = median, diamond = mean)")
plt.show()
spend_anova.show(
    "When the ANOVA's assumptions fail: next-quarter spend",
    why="the classic ANOVA pools the variance of all groups into one number. If one group is far more spread out than the others, that pooled number "
    "describes none of them and the F cannot be trusted. The check comes before the test, not after.",
    here=f"The spread of Champions' spend is {np.std(spend_next['Champions'], ddof=1) / np.std(spend_next['Hibernating'], ddof=1):.0f} times that of Hibernating members, and a few resellers "
    f"pull the means far above the medians (the diamonds sit above the boxes). This result is not used; the two tests below are.",
    plain="the usual test assumes every group is equally spread out. Here one group contains pallet buyers and the others do not, so the usual test is the wrong tool.",
)
spend_welch.show(
    "Welch's ANOVA: the same question without assuming equal variances",
    why="Welch's version weighs each group by its own variance and adjusts the degrees of freedom, exactly as Welch's t-test does for two groups. "
    "It costs nothing when the variances happen to be equal, so many analysts use it by default.",
    here=f"The means differ beyond doubt: with an F of {spend_welch.statistic:.0f} the conclusion does not hang on the one assumption still marked as failed (a dozen resellers make even the group means far from normal), "
    f"and the rank test below does not need it. The effect size is the surprise: the grouping accounts for only {spend_welch.effect:.1%} of the variation in next-quarter spend. "
    f"Champions spend {np.mean(spend_next['Champions']) / np.mean(spend_next['Hibernating']):.0f} times what Hibernating members do, but the variation inside Champions is so large "
    "(resellers) that the grouping explains little of the total.",
    plain="the groups clearly spend different amounts next quarter. But a handful of enormous accounts make 'explained variance' look small.",
    topics=["Welch's ANOVA"],
)
spend_kw.show(
    "Kruskal-Wallis: the same question on ranks",
    why="replacing each amount by its rank among all members removes the leverage of extreme values: the largest reseller is just 'the highest rank'. "
    "The test then asks whether some groups tend to rank higher than others. Its effect size, epsilon squared, reads like eta squared.",
    here=f"On ranks the grouping accounts for {spend_kw.effect:.0%} of the variation, against {spend_welch.effect:.1%} on dollars. Both numbers are right: they answer different questions. "
    "In dollars a few accounts hold most of the variation; in ranks every member counts once, and the grid orders members well.",
    plain="ask 'who tends to spend more?' instead of 'how many dollars more?' and the grid looks much better, because the pallet buyers stop drowning everybody else.",
    topics=["Kruskal-Wallis"],
)
pairs = spend_gh[["pair", "difference", "p", "differs"]].rename(
    columns={"difference": "difference in mean, $", "p": "p (Games-Howell)", "differs": "differs (Games-Howell)"}
)
pairs["p (Dunn, Holm-corrected)"], pairs["differs (Dunn)"] = spend_dunn["p (Holm)"], spend_dunn["differs"]
guide(pairs.round(4))
explain(
    "Which pairs differ when variances are unequal: Games-Howell and Dunn's test",
    why="each overall test has its own post hoc test. Games-Howell follows Welch's ANOVA: it compares means using each pair's own variances. Dunn's test "
    "follows Kruskal-Wallis: it compares average ranks, and its p-values are corrected for the ten comparisons (Holm's method, the smallest p-value is "
    "multiplied by 10, the next by 9, and so on).",
    good="using the post hoc test that matches the overall test, and reading the two together.",
    bad="Tukey's test after a Welch ANOVA: it would reuse the pooled variance the Welch test was chosen to avoid.",
    here=f"Games-Howell finds {int(spend_gh['differs'].sum())} of 10 pairs different in mean and Dunn {int(spend_dunn['differs'].sum())} of 10 in rank. "
    f"The closest pair is {spend_dunn.loc[spend_dunn['z'].abs().idxmin(), 'pair']} (Dunn p {stats.fmt_p(spend_dunn.loc[spend_dunn['z'].abs().idxmin(), 'p (Holm)'])}): significant, with thousands of members in each group, "
    "and the next cell shows how small that difference is.",
    plain="every one of today's five groups spends differently from the others in the next quarter, though for one pair the difference is too small to matter. On ordering members by how much they will spend, the grid does its job.",
    topics=["Games-Howell", "Dunn's test"],
)

# %%
both_answers = answers[["satisfaction", "renewal_intent"]].to_numpy(dtype=float)
by_group_2d = lambda labels, order: {
    g: both_answers[(labels.loc[answers.index] == g).to_numpy()] for g in order
}  # noqa: E731
survey_manova = groups.manova(by_group_2d(group, F.RFM_GROUPS), seed=SEED)
box, hz = survey_manova.extra["box"], survey_manova.extra["hz"]
survey_manova.show(
    "MANOVA: two outcomes at once, with Box's M and the Henze-Zirkler test",
    why="satisfaction and renewal intent come from the same people and may move together. Testing them one by one ignores that, and doubles the "
    "chance of a false alarm. MANOVA tests the pair jointly: do the groups differ in the two-dimensional cloud of answers? It needs two things the "
    "single-outcome tests did not: the clouds of all groups must have the same shape (one covariance matrix, checked with Box's M), and the "
    "answers must be jointly normal within groups (checked with the Henze-Zirkler test). Pillai's trace is the most robust of its four statistics.",
    good="both assumptions hold, and the multivariate effect size is read next to the single-outcome ones.",
    bad="reporting a MANOVA without Box's M, or reading Box's M at the 5% level: it is so sensitive that the accepted bar is 0.001.",
    here=f"Box's M is {box['M']:.1f} (p {stats.fmt_p(box['p'])}): the five clouds have the same shape. Henze-Zirkler is {hz['hz']:.2f} (p {stats.fmt_p(hz['p'])}): the answers are jointly normal. "
    f"Pillai's trace is {survey_manova.extra['pillai']:.3f} and Wilks' lambda {survey_manova.extra['wilks']:.3f} (p {stats.fmt_p(survey_manova.extra['wilks_p'])}). The groups differ on the pair, and from the "
    "two tests above it is known where: on renewal intent, not on satisfaction.",
    plain="looking at the two survey answers together, the groups differ. The test's own conditions were checked first, and they hold.",
    topics=["MANOVA", "Box's M (equality of covariances)", "multivariate normality (Henze-Zirkler)"],
)

# %%
champions, hibernating = intent["Champions"], intent["Hibernating"]
d_intent = stats.cohen_d(champions, hibernating)
loyal_risk = stats.mann_whitney(spend_next["Loyal"], spend_next["At risk"])
back = pd.crosstab(group, after["came_back"].map({True: "came back", False: "did not"})).loc[
    ["Champions", "Hibernating"], ["came back", "did not"]
]
odds, odds_lo, odds_hi, risk_ratio = stats.odds_ratio(back)
effects = pd.DataFrame(
    [
        (
            "Cohen's d",
            "renewal intent, Champions against Hibernating",
            f"{d_intent:.2f}",
            stats.magnitude(d_intent, "d"),
            "the two averages are that many standard deviations apart; 0.2 small, 0.5 medium, 0.8 large",
        ),
        (
            "rank-biserial r",
            "next-quarter spend, Loyal against At risk",
            f"{loyal_risk.effect:.2f}",
            loyal_risk.effect_size,
            f"a random Loyal member outspends a random At-risk member {loyal_risk.extra['p_a_greater']:.0%} of the time; 0 would be a coin toss",
        ),
        (
            "relative risk",
            "coming back next quarter, Champions against Hibernating",
            f"{risk_ratio:.2f}",
            "",
            f"{back.loc['Champions', 'came back'] / back.loc['Champions'].sum():.0%} against {back.loc['Hibernating', 'came back'] / back.loc['Hibernating'].sum():.0%}: a ratio of probabilities",
        ),
        (
            "odds ratio",
            "the same comparison",
            f"{odds:.1f} ({odds_lo:.1f} to {odds_hi:.1f})",
            "",
            "a ratio of odds; it is always further from 1 than the relative risk when the outcome is common",
        ),
    ],
    columns=["effect size", "comparison", "value", "size", "how to read it"],
)
guide(effects, topics=["Cohen's d", "rank-biserial r", "odds ratio and relative risk"])
which = pd.DataFrame(
    [
        ("two categories per member", "chi-square of independence", "Cramér's V", "every expected count at least 5"),
        (
            "a number, 3+ groups, equal variances",
            "one-way ANOVA, then Tukey HSD or Scheffé",
            "eta squared",
            "group means roughly normal, equal variances",
        ),
        (
            "a number, 3+ groups, unequal variances",
            "Welch's ANOVA, then Games-Howell",
            "eta squared",
            "group means roughly normal",
        ),
        ("a number with extreme values, 3+ groups", "Kruskal-Wallis, then Dunn", "epsilon squared", "values can be ranked"),
        (
            "several numbers at once, 3+ groups",
            "MANOVA (Pillai's trace)",
            "partial eta squared",
            "equal covariances (Box's M), joint normality (Henze-Zirkler)",
        ),
    ],
    columns=["the data", "the test, and the post hoc test", "effect size", "what must hold"],
)
guide(which)
say(
    "**What this chapter leaves for later.** Today's grid passes on engagement and on how much members will spend, and fails on what they think of the range. "
    "It was never asked what members buy. Chapter 8 runs these same tests on the segments found in chapter 7 and puts the two side by side."
)
# %% [markdown]
# ## 6 · Preparing the data: columns, scale and dimensions
#
# A clustering method never sees members. It sees rows of numbers and the distances between them, so what goes into
# the columns, and on what scale, decides the result more than the choice of algorithm does.

# %%
chapter("6 · Preparing the data: columns, scale and dimensions")
prep = Pipeline(
    [("logs", FunctionTransformer(F.transform)), ("scale", StandardScaler())]
)  # the same two steps for every method
Z = prep.fit_transform(table)
study = np.sort(
    np.random.default_rng(SEED).choice(len(table), 5_000, replace=False)
)  # the playing field: the same 5,000 members for every method
Zs, ys = Z[study], y[study]
columns = pd.DataFrame(
    [
        (
            "how much and how often",
            "visits, spend, aov, lines_per_basket, units_per_line (in logs), recency",
            "the R, F and M of the grid, plus the size of a visit and how many units of each product",
        ),
        (
            "how they buy",
            "promo_share, premium_share, value_share, margin_rate",
            "share of spend on promotion, on premium ranges, on value ranges; margin left to the club",
        ),
        ("when they buy", "weekend_share, morning_share", "share of visits at the weekend, and before noon"),
        (
            "what they buy",
            f"{len(F.DEPT_SHARES)} shares of spend by department",
            "the twelve shares add up to 1, so one (Bakery) is left out",
        ),
    ],
    columns=["family", "columns", "what they measure"],
)
guide(columns)
show_source(F.transform)
explain(
    "What goes into the columns, and what is kept out",
    why="the segments can only be about what the columns describe. Behaviour columns give segments one can act on; columns such as age or postcode "
    "would give demographic boxes, and bring the missing-value problems of chapter 4 with them. And nothing from after the window may be used: "
    "the next quarter is the exam.",
    good="columns built only from the window, describing behaviour; long-tailed amounts in logs; one pipeline that is fitted once and reused.",
    bad="a column computed over the whole year (it leaks the future into the segments), or raw dollar amounts next to shares between 0 and 1.",
    here=f"{len(F.MODEL)} columns per member, all from months 1 to 9. Five are taken in logs because they span orders of magnitude. The preferred channel is left out on purpose, "
    f"so it can be used in chapter 8 as an outside check, and so are the member attributes. Every method below works on the same {len(study):,} members drawn at random, "
    "the playing field, so that slow methods and fast ones are compared on equal terms.",
    plain="describe each member by what they do, using only what was known at the time, and put the big numbers on a scale where they do not shout.",
)

# %%
raw = table[F.MODEL].to_numpy()
spend_at = F.MODEL.index("spend")
variants = {"raw columns": raw, "standardised": StandardScaler().fit_transform(raw), "logs, then standardised": Z}
scaling = pd.DataFrame(
    {
        name: {
            "ARI against the truth": adjusted_rand_score(y, KMeans(5, n_init=10, random_state=SEED).fit_predict(X)),
            "share of all variance in the spend column": X.var(0)[spend_at] / X.var(0).sum(),
        }
        for name, X in variants.items()
    }
).T
a, b = (
    np.flatnonzero((y == 0) & (table["visits"] > 6))[0],
    np.flatnonzero((y == 1) & (table["visits"] > 6))[0],
)  # a family and a small business
euclid = lambda X: float(np.sqrt(((X[a] - X[b]) ** 2).sum()))  # noqa: E731
manhattan = lambda X: float(np.abs(X[a] - X[b]).sum())  # noqa: E731
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.2), sharey=True)
axes[0].barh(scaling.index[::-1], scaling["ARI against the truth"][::-1], color=[BLUE, GREY, GREY])
axes[0].set_title("k-means, five groups: agreement with the truth"), axes[0].set_xlim(0, 1)
axes[1].barh(scaling.index[::-1], scaling["share of all variance in the spend column"][::-1], color=[BLUE, GREY, GREY])
axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].set_title(
    "Share of all the variation that is just spend"
)
for ax, col, fmt in (
    (axes[0], "ARI against the truth", "{:.2f}"),
    (axes[1], "share of all variance in the spend column", "{:.1%}"),
):
    for i, v in enumerate(scaling[col][::-1]):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=9)
plt.show()
explain(
    "Distance, and why the scale of each column decides it",
    why="'similar members' means 'members at a small distance'. The usual distance (Euclidean) adds up squared differences over the columns, so a "
    "column measured in thousands of dollars outweighs a share between 0 and 1 a million times. Standardising puts every column on the same "
    "footing (average 0, standard deviation 1); the log first stops a few huge accounts from stretching the scale.",
    good="no single column carries most of the variation; the method is compared with and without each step.",
    bad="one column holds nearly all the variance: the 'segments' are then just bands of that column.",
    here=f"on raw columns, spend alone is {scaling.loc['raw columns', 'share of all variance in the spend column']:.1%} of the variation and k-means returns spend bands: agreement with the truth "
    f"{scaling.loc['raw columns', 'ARI against the truth']:.2f}, no better than the RFM grid ({rfm_ari:.2f}). Standardising brings it to {scaling.loc['standardised', 'ARI against the truth']:.2f} and logs before "
    f"standardising to {scaling.loc['logs, then standardised', 'ARI against the truth']:.2f}. For one family and one small business taken as an example, the Euclidean distance is "
    f"{euclid(raw):,.0f} in raw columns (nearly all of it dollars) and {euclid(Z):.1f} after preparation; the Manhattan distance, which adds absolute differences instead of squares, is {manhattan(Z):.1f}.",
    plain="if one column is in dollars and another is a percentage, the dollars win every comparison. Put all columns on one scale first, or the method only sorts by spend.",
    topics=["distance"],
)

# %%
pca = PCA().fit(Z)
explained = pca.explained_variance_ratio_
n80 = int(np.argmax(explained.cumsum() >= 0.8) + 1)
loadings = pd.DataFrame(pca.components_[:2].T, index=[c.replace("share: ", "") for c in F.MODEL], columns=["PC1", "PC2"])
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), gridspec_kw={"width_ratios": [1.15, 1, 1], "wspace": 0.95})
axes[0].bar(range(1, len(explained) + 1), explained, color=BLUE)
twin = axes[0].twinx()
twin.plot(range(1, len(explained) + 1), explained.cumsum(), color=ORANGE, marker="o", ms=3), twin.set_ylim(
    0, 1.02
), twin.grid(False)
twin.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].axvline(n80, color=INK, lw=1, ls="--"), axes[0].set_xlabel("principal component"), axes[0].set_title(
    "Explained variance (bars) and running total"
)
for ax, pc in ((axes[1], "PC1"), (axes[2], "PC2")):
    top = loadings[pc].reindex(loadings[pc].abs().sort_values(ascending=False).index[:7])[::-1]
    ax.barh(top.index, top.to_numpy(), color=[BLUE if v > 0 else ORANGE for v in top])
    ax.set_title(f"{pc}: {explained[int(pc[2]) - 1]:.0%} of the variance"), ax.tick_params(axis="y", labelsize=8)
plt.show()
explain(
    "PCA and explained variance",
    why="23 columns are not 23 independent facts: members who visit often also spend more, and a high share in one department means lower shares "
    "elsewhere. Principal component analysis finds new axes, each a weighted mix of the original columns, ordered so that the first carries the "
    "most variation, the second the most of what is left, and so on. The share each axis carries is its explained variance.",
    good="a few components carry most of the variance, and their weights can be read as something meaningful.",
    bad="variance spread evenly over all components (nothing to compress), or keeping two components because they fit on a chart when they carry a third of the information.",
    here=f"the first component carries {explained[0]:.0%} of the variance and is about volume: {', '.join(loadings['PC1'].abs().sort_values(ascending=False).index[:3])}. The second, {explained[1]:.0%}, "
    f"opposes {', '.join(loadings['PC2'].sort_values().index[:2])} to {', '.join(loadings['PC2'].sort_values(ascending=False).index[:2])}. After that no component adds more than {explained[2]:.0%}: "
    f"it takes {n80} of the {len(explained)} to reach 80%. The columns are not very redundant, so a two-dimensional picture ({explained[:2].sum():.0%}) will hide a lot.",
    plain="PCA looks for the few directions along which members differ most. Here two directions tell a third of the story, and the rest is spread thin.",
    topics=["PCA", "explained variance (PCA)"],
)

# %%
noise_rng = np.random.default_rng(SEED)
blur = []
for extra in (0, 10, 30, 100):
    X = np.hstack([Zs, noise_rng.normal(size=(len(Zs), extra))])
    d = np.sort(cdist(X[:300], X), axis=1)
    found = KMeans(5, n_init=10, random_state=SEED).fit_predict(X)
    blur.append(
        {
            "noise columns added": extra,
            "columns": X.shape[1],
            "nearest / farthest neighbour": float((d[:, 1] / d[:, -1]).mean()),
            "silhouette": silhouette_score(X, found),
            "k-means ARI": adjusted_rand_score(ys, found),
            "Ward linkage ARI": adjusted_rand_score(ys, AgglomerativeClustering(5, linkage="ward").fit_predict(X)),
        }
    )
blur = pd.DataFrame(blur)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
axes[0].plot(blur["columns"], blur["nearest / farthest neighbour"], marker="o", color=BLUE)
axes[0].set_ylim(0, 1), axes[0].set_xlabel("number of columns"), axes[0].set_title(
    "Distance to the nearest member / to the farthest"
)
axes[1].plot(blur["columns"], blur["k-means ARI"], marker="o", color=BLUE, label="k-means")
axes[1].plot(blur["columns"], blur["Ward linkage ARI"], marker="o", color=ORANGE, label="Ward linkage")
axes[1].set_ylim(0, 1), axes[1].set_xlabel("number of columns"), axes[1].legend(), axes[1].set_title(
    "Agreement with the truth"
)
plt.show()
guide(blur.round(3))
explain(
    "Dimensionality: more columns, less contrast",
    why="it is tempting to add every available column 'so the method can decide'. But each column that carries no information about the segments "
    "adds the same random amount to every distance. As they pile up, the nearest member and the farthest one end up almost equally far: "
    "distances lose their contrast. This is the curse of dimensionality, and a clustering method has nothing but distances to work with.",
    good="few columns, each chosen because it describes behaviour; contrast between near and far stays high.",
    bad="hundreds of columns of unknown relevance: every member is roughly equally far from every other.",
    here=f"with the {Zs.shape[1]} prepared columns the nearest member is at {blur.loc[0, 'nearest / farthest neighbour']:.0%} of the distance to the farthest. Adding 100 columns of pure noise raises that to "
    f"{blur.loc[3, 'nearest / farthest neighbour']:.0%} and the silhouette falls from {blur.loc[0, 'silhouette']:.2f} to {blur.loc[3, 'silhouette']:.2f}. k-means holds "
    f"({blur.loc[0, 'k-means ARI']:.2f} to {blur.loc[3, 'k-means ARI']:.2f}) because a centre is an average over thousands of members and the noise cancels in the average; Ward linkage, which merges members "
    f"pair by pair on raw distances, goes from {blur.loc[0, 'Ward linkage ARI']:.2f} to {blur.loc[3, 'Ward linkage ARI']:.2f}.",
    plain="every useless column adds fog. With enough fog everybody looks equally far from everybody, and methods that rely on 'who is my neighbour' get lost first.",
    topics=["dimensionality"],
)

# %%
mapped = study[:3_000]
Zm, ym = Z[mapped], y[mapped]
t_start = time.time()
maps = {"PCA, 2 components": PCA(2).fit_transform(Zm)}
maps["t-SNE"] = TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(Zm)
maps["UMAP"] = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=SEED).fit_transform(Zm)
map_seconds = time.time() - t_start


def neighbour_purity(points: np.ndarray, k: int = 15) -> float:
    """Share of each member's k nearest neighbours that are of the same true kind."""
    nearest = NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points)[1][:, 1:]
    return float((ym[nearest] == ym[:, None]).mean())


map_scores = pd.DataFrame(
    {
        name: {
            "trustworthiness": trustworthiness(Zm, points, n_neighbors=15),
            "neighbours of the same true kind": neighbour_purity(points),
            "k-means on the map, ARI": adjusted_rand_score(ym, KMeans(5, n_init=10, random_state=SEED).fit_predict(points)),
        }
        for name, points in maps.items()
    }
).T
all_columns = {
    "neighbours of the same true kind": neighbour_purity(Zm),
    "k-means on the map, ARI": adjusted_rand_score(ym, KMeans(5, n_init=10, random_state=SEED).fit_predict(Zm)),
}
shown = np.random.default_rng(SEED).choice(len(mapped), 1_100, replace=False)  # a sample keeps the picture readable
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.9))
for ax, (name, points) in zip(axes, maps.items()):
    for s, kind in enumerate(SEGMENTS):
        rows = shown[ym[shown] == s]
        ax.scatter(points[rows, 0], points[rows, 1], s=7, color=COLOUR[kind], alpha=0.7, lw=0, label=kind)
    ax.set_xticks([]), ax.set_yticks([]), ax.set_title(
        f"{name} (trustworthiness {map_scores.loc[name, 'trustworthiness']:.2f})"
    )
axes[0].legend(fontsize=7.5, markerscale=2, loc="best")
plt.show()
guide(map_scores.round(3).rename_axis("map").reset_index())
explain(
    "Three flat maps of 23 columns: PCA, t-SNE and UMAP",
    why="nobody can look at 23 dimensions, so they are flattened to two for the eye. PCA does it with straight axes and keeps the overall layout. "
    "t-SNE and UMAP bend the space: they try to keep each member next to its nearest neighbours and give up on faraway distances. "
    "Trustworthiness measures how many of a member's neighbours on the map were really its neighbours in the 23 columns (1 is perfect).",
    good="a map used to look, with its faithfulness measured; the clustering itself done on the full columns.",
    bad="reading the size of a blob or the gap between two blobs on a t-SNE map as if it meant something, or clustering on the map because the blobs look clean.",
    here=f"the colours are the simulator's truth, which a real project would not have. PCA keeps {explained[:2].sum():.0%} of the variance and the kinds overlap in the middle (trustworthiness "
    f"{map_scores.loc['PCA, 2 components', 'trustworthiness']:.2f}). t-SNE keeps neighbours best ({map_scores.loc['t-SNE', 'trustworthiness']:.2f}) and UMAP comes second ({map_scores.loc['UMAP', 'trustworthiness']:.2f}); "
    f"both pull the small-business members into an island of their own. None of the maps is a better place to cluster: k-means scores {map_scores.loc['t-SNE', 'k-means on the map, ARI']:.2f} on the t-SNE map and "
    f"{map_scores.loc['UMAP', 'k-means on the map, ARI']:.2f} on UMAP's, against {all_columns['k-means on the map, ARI']:.2f} on the 23 columns for the same members. The three maps took {map_seconds:.0f} seconds for 3,000 members.",
    plain="a flat map of a 23-dimensional crowd is a sketch. It is good for seeing that groups exist and overlap, and bad for measuring anything.",
    topics=["t-SNE", "UMAP"],
)

# %%
held = np.random.default_rng(SEED).random(len(Z)) < 0.2  # a fifth of the members, to compare the reconstructions fairly
autoencoder = MLPRegressor(
    hidden_layer_sizes=(16, 3, 16),
    activation="tanh",
    max_iter=300,
    early_stopping=True,
    n_iter_no_change=15,
    random_state=SEED,
).fit(Z[~held], Z[~held])


def encode(model: MLPRegressor, X: np.ndarray) -> np.ndarray:
    """The middle layer of the network: three numbers per member."""
    for weights, bias in list(zip(model.coefs_, model.intercepts_))[:2]:
        X = np.tanh(X @ weights + bias)
    return X


pca3 = PCA(3).fit(Z[~held])
ae_error = float(((autoencoder.predict(Z[held]) - Z[held]) ** 2).mean())
pca_error = float(((pca3.inverse_transform(pca3.transform(Z[held])) - Z[held]) ** 2).mean())
code_ari = adjusted_rand_score(y, KMeans(5, n_init=10, random_state=SEED).fit_predict(encode(autoencoder, Z)))
pca3_ari = adjusted_rand_score(y, KMeans(5, n_init=10, random_state=SEED).fit_predict(pca3.transform(Z)))
full_ari = float(scaling.loc["logs, then standardised", "ARI against the truth"])
compress = pd.DataFrame(
    [
        ("PCA, 3 components", 1 - pca_error, pca3_ari),
        ("autoencoder, 3-number middle layer", 1 - ae_error, code_ari),
        (f"all {Z.shape[1]} columns", 1.0, full_ari),
    ],
    columns=["representation", "variance reproduced on members set aside", "k-means on it, ARI"],
)
guide(compress.round(3))
explain(
    "An autoencoder as a representation",
    why="an autoencoder is a neural network trained to output its own input after squeezing it through a narrow middle layer. To succeed it must "
    "pack what matters about a member into those few numbers, which then serve as a compact description (an embedding). Unlike PCA it can bend: "
    "its layers are not straight lines. The question is whether the bending buys anything.",
    good="it reproduces members it has not seen better than PCA with the same number of dimensions, and the description it learns helps the task at hand.",
    bad="judging it on the members it was trained on, or assuming that a better compression gives better segments.",
    here=f"squeezed to three numbers, the network reproduces {1 - ae_error:.0%} of the variance of members it never saw, against {1 - pca_error:.0%} for three principal components: bending helps "
    f"compression. It does not help segmentation: k-means on the three numbers agrees with the truth at {code_ari:.2f}, on three principal components at {pca3_ari:.2f}, and on all {Z.shape[1]} "
    f"columns at {full_ari:.2f}. With 23 columns and no strong redundancy there is little to gain from compressing, so the segmentation keeps the full prepared columns.",
    plain="the network is the better summariser and that did not make the groups any clearer. Summaries are for when there are too many columns, and here there are not.",
    topics=["autoencoder for representation"],
)
# %% [markdown]
# ## 7 · The models: ten ways to form groups, two ways to find what is bought together
#
# The benchmark is the plainest method, k-means with five groups. Every other method is then run on the same 5,000
# members and has to say what it adds. The chapter ends with the second question of the project: which products
# travel together in a basket. Scoring against the truth is left for chapter 8; here each method is judged the way a
# team without the truth would judge it.

# %%
chapter("7 · The models: ten ways to form groups, two ways to find what is bought together")
PALETTE = [BLUE, ORANGE, GREEN, AMBER, PINK]
found_by: dict[str, np.ndarray] = {}  # method -> the group of each member of the playing field
plane = PCA(2).fit(Zs)  # a flat view of the 23 columns, only for drawing
flat = plane.transform(Zs)
walk = cluster.kmeans(Zs, 5, seed=SEED, init="random")  # written out in mlkit/cluster.py, so every step can be shown
steps = walk["history"]
shown_steps = [0, 1, 3, len(steps) - 1]
dots = np.random.default_rng(SEED).choice(len(Zs), 500, replace=False)
fig, axes = plt.subplots(1, 5, figsize=(13.2, 3.1), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.15]})
for ax, i in zip(axes, shown_steps):
    centres = plane.transform(steps[i]["centres"])
    for j in range(5):
        rows = dots[steps[i]["labels"][dots] == j]
        ax.scatter(flat[rows, 0], flat[rows, 1], s=5, color=PALETTE[j], alpha=0.55, lw=0)
        ax.scatter(centres[j, 0], centres[j, 1], s=110, color=PALETTE[j], edgecolor=INK, lw=1.2, marker="X", zorder=3)
    ax.set_xticks([]), ax.set_yticks([]), ax.set_xlim(-6, 9), ax.set_ylim(-6, 7), ax.set_title(
        f"round {i + 1}" if i < len(steps) - 1 else f"round {i + 1}: nothing moves"
    )
axes[4].plot(range(1, len(steps) + 1), [s["inertia"] for s in steps], marker="o", ms=3, color=BLUE)
axes[4].set_xlabel("round"), axes[4].set_title("Inertia")
plt.show()
show_source(cluster.kmeans)
benchmark = KMeans(5, n_init=10, random_state=SEED).fit(Zs)  # the same algorithm from the library, started ten times
found_by["k-means (benchmark)"] = benchmark.labels_
explain(
    "k-means, step by step, and what inertia is",
    why="k-means is the method everybody starts with, and the benchmark here. It needs one decision, the number of groups k, and then repeats two "
    "steps: assign each member to the nearest centre; move each centre to the average of its members. Its score is the inertia, the sum of "
    "squared distances from each member to its centre. Each step can only lower it, so the procedure always stops.",
    good="inertia falls fast and flattens; running it again from other starting points gives the same groups.",
    bad="different starts give different groups (the method is stuck in a poor arrangement), or one group swallows almost everybody.",
    here=f"from five members picked at random as first centres, the inertia falls from {steps[0]['inertia']:,.0f} to {steps[-1]['inertia']:,.0f} in {len(steps)} rounds. The crosses are the centres, "
    f"drawn on the two main directions of the data (which show only {plane.explained_variance_ratio_.sum():.0%} of the variation, so the groups look more mixed than they are). "
    f"The library version, started ten times, ends at {benchmark.inertia_:,.0f}: this is the benchmark every other method is compared with.",
    plain="put five flags in the crowd, tell everyone to walk to the nearest flag, move each flag to the middle of its group, and repeat until nobody changes flag.",
    topics=["k-means", "inertia", "benchmark"],
)

# %%
starts = pd.DataFrame(
    [
        {
            "start": how,
            "seed": seed,
            "inertia": model.inertia_,
            "ARI": adjusted_rand_score(ys, model.labels_),
            "rounds": model.n_iter_,
        }
        for how in ("random", "k-means++")
        for seed in range(40)
        for model in [KMeans(5, init=how, n_init=1, random_state=seed).fit(Zs)]
    ]
)
best_inertia = starts["inertia"].min()
starts["reached the best"] = starts["inertia"] < best_inertia * 1.002
by_start = (
    starts.groupby("start")
    .agg(
        runs=("seed", "size"),
        reached=("reached the best", "mean"),
        worst_inertia=("inertia", "max"),
        rounds=("rounds", "mean"),
        worst_ari=("ARI", "min"),
    )
    .loc[["random", "k-means++"]]
)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
jitter = np.random.default_rng(SEED).uniform(-0.18, 0.18, 40)
for i, how in enumerate(("random", "k-means++")):
    rows = starts[starts["start"] == how]
    axes[0].scatter(i + jitter, rows["inertia"], s=22, color=(GREY, BLUE)[i], alpha=0.8, lw=0)
    axes[1].scatter(i + jitter, rows["ARI"], s=22, color=(GREY, BLUE)[i], alpha=0.8, lw=0)
for ax, title in (
    (axes[0], "Final inertia of 40 runs (lower is better)"),
    (axes[1], "Agreement with the truth of the same runs"),
):
    ax.set_xticks([0, 1], ["random start", "k-means++ start"]), ax.set_xlim(-0.5, 1.5), ax.set_title(title)
plt.show()
explain(
    "k-means++: where the first centres go",
    why="k-means only improves on where it starts. If two starting centres fall inside the same true group, they split it between them and "
    "another pair of groups has to share one centre: a poor arrangement the two steps cannot escape. k-means++ picks the first centre at "
    "random and each next one with a probability that grows with its distance to the centres already chosen, so they start spread out.",
    good="most runs end at the same lowest inertia; the few that do not are caught by running several starts and keeping the best.",
    bad="a single run from a random start, reported as 'the' segmentation.",
    here=f"of 40 runs from random starts, {by_start.loc['random', 'reached']:.0%} reach the best arrangement found; from k-means++ starts, {by_start.loc['k-means++', 'reached']:.0%}. "
    f"The poor arrangements are not slightly worse, they are a different answer: their agreement with the truth drops to {starts['ARI'].min():.2f} when the good one scores {starts['ARI'].max():.2f}. "
    "Neither kind of start is safe on its own, which is why the benchmark keeps the best of ten.",
    plain="where you plant the flags at the start decides where they end up. Planting them far apart helps; trying several times and keeping the best helps more.",
    topics=["k-means++"],
)

# %%
ks = list(range(2, 11))
sweep = []
for k in ks:
    model = KMeans(k, n_init=10, random_state=SEED).fit(Zs)
    sweep.append(
        {
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(Zs, model.labels_),
            "Davies-Bouldin": davies_bouldin_score(Zs, model.labels_),
            "Calinski-Harabasz": calinski_harabasz_score(Zs, model.labels_),
            "ARI": adjusted_rand_score(ys, model.labels_),
        }
    )
sweep = pd.DataFrame(sweep).set_index("k")
says = {
    "inertia": cluster.elbow(ks, sweep["inertia"]),
    "silhouette": int(sweep["silhouette"].idxmax()),
    "Davies-Bouldin": int(sweep["Davies-Bouldin"].idxmin()),
    "Calinski-Harabasz": int(sweep["Calinski-Harabasz"].idxmax()),
}
fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.1))
for ax, (col, pick), better in zip(
    axes, says.items(), ("elbow", "higher is better", "lower is better", "higher is better")
):
    ax.plot(ks, sweep[col], marker="o", ms=4, color=BLUE)
    ax.plot(pick, sweep.loc[pick, col], "o", ms=10, mfc="none", mec=ORANGE, mew=2)
    ax.axvline(5, color=INK, lw=1, ls=":"), ax.set_xlabel("number of groups k"), ax.set_title(
        f"{col[0].upper() + col[1:]} ({better})", fontsize=10
    )
plt.show()
guide(sweep.round(3).reset_index())
explain(
    "How many groups? The elbow, the silhouette, Davies-Bouldin and Calinski-Harabasz",
    why="k-means does what it is told: ask for nine groups and it returns nine. Nothing in the method says how many there are, so the number is "
    "chosen from signs. Inertia always falls as k grows, so one looks for the elbow, where it stops falling fast. The silhouette compares, for "
    "each member, the distance to its own group with the distance to the nearest other group (from -1 to 1). Davies-Bouldin measures how "
    "much each group resembles its closest neighbour (lower is better). Calinski-Harabasz divides the spread between groups by the spread within (higher is better).",
    good="the four signs point to the same k, and the silhouette is well above 0.25.",
    bad="the signs disagree, or all values are low: the data has no sharply separated groups and the number is partly a business choice.",
    here=f"the dotted line is the truth, five. The elbow says {says['inertia']}, the silhouette {says['silhouette']}, Davies-Bouldin {says['Davies-Bouldin']} and Calinski-Harabasz {says['Calinski-Harabasz']}. "
    f"The silhouette never passes {sweep['silhouette'].max():.2f}: the kinds of member overlap, as real customers do, and no index sees five clean clouds. "
    f"Only the simulator's truth is clear: agreement peaks at k = {int(sweep['ARI'].idxmax())} ({sweep['ARI'].max():.2f}). "
    "Chapter 10 settles the number the way a business would, by what each extra group earns and costs.",
    plain="the usual rules of thumb for 'how many groups' disagree here, and none of them is confident. That is the normal situation with customers, and it is why the final choice is made on money.",
    topics=["elbow method", "silhouette", "Davies-Bouldin", "Calinski-Harabasz"],
)

# %%
t_start = time.time()
manhattan_all = cdist(Zs, Zs, "cityblock").astype(np.float32)  # every pair of the 5,000 members: 25 million distances
medoid_fit = cluster.kmedoids(manhattan_all, 5, seed=SEED)
medoid_seconds = time.time() - t_start
found_by["k-medoids (Manhattan)"] = medoid_fit["labels"]
study_table = table.iloc[study]
typical = study_table.iloc[medoid_fit["medoids"]]
dept_columns = [f"share: {d}" for d in sim.DEPARTMENTS]
cards = pd.DataFrame(
    {
        "members in the group": np.bincount(medoid_fit["labels"], minlength=5),
        "visits": typical["visits"].to_numpy(),
        "spend": [usd(v) for v in typical["spend"]],
        "units per product": typical["units_per_line"].round(1).to_numpy(),
        "on promotion": [f"{v:.0%}" for v in typical["promo_share"]],
        "premium ranges": [f"{v:.0%}" for v in typical["premium_share"]],
        "at weekends": [f"{v:.0%}" for v in typical["weekend_share"]],
        "main department": [c.replace("share: ", "") for c in typical[dept_columns].idxmax(axis=1)],
    },
    index=[f"card {i}" for i in typical.index],
)
guide(cards.rename_axis("the medoid: a real member").reset_index())
bulky = int(np.argmax(typical["units_per_line"].to_numpy()))
in_bulky = study_table[medoid_fit["labels"] == bulky]
explain(
    "k-medoids: the centre is a real member",
    why="the centre of a k-means group is an average, a member who does not exist, and averages are dragged by extreme values. k-medoids insists "
    "that each centre be one of the members (the medoid): the one with the smallest total distance to the rest of its group. It works with any "
    "distance, here the Manhattan distance, which adds absolute differences and so gives less weight to one wild column.",
    good="groups close to those of k-means, with centres that can be shown to a store manager as 'this is a typical one'.",
    bad="using it on tens of thousands of rows: it needs the distance between every pair, which is why only the playing field is used.",
    here=f"the five medoids are in the table: real cards, readable at a glance. In the group of the bulk buyers the medoid spent {usd(typical['spend'].iloc[bulky])} while the group's average is "
    f"{usd(in_bulky['spend'].mean())}, pulled up by a few resellers (median {usd(in_bulky['spend'].median())}). The medoid describes the typical member; the average describes nobody. "
    f"The search took {medoid_seconds:.0f} seconds on 5,000 members and would not scale to all of them.",
    plain="instead of describing a group by an average nobody matches, pick the most central real member and say: this one.",
    topics=["k-medoids"],
)

# %%
attributes = members.set_index("member_id").loc[table.index]
category_names = {
    "membership card": attributes["membership"],
    "preferred channel": table["preferred_channel"].astype(str),
    "signed up": attributes["signup_channel"],
}
coded = {name: pd.factorize(values) for name, values in category_names.items()}
categories = np.column_stack([codes for codes, _ in coded.values()])[study]
gammas = [0.0, 0.5, 1.0, 2.0, 4.0]
mixed = {g: cluster.kprototypes(Zs, categories, 5, gamma=g, seed=SEED) for g in gammas}
found_by["k-prototypes (mixed data)"] = mixed[0.5]["labels"]
modes = pd.DataFrame(
    [[coded[name][1][code] for name, code in zip(coded, row)] for row in mixed[0.5]["modes"]], columns=list(coded)
)
modes.insert(0, "members", np.bincount(mixed[0.5]["labels"], minlength=5))
guide(modes.rename_axis("group").reset_index())
moved = {g: float(np.mean(cluster.match(mixed[0.0]["labels"], mixed[g]["labels"])[1])) for g in gammas[1:]}
dominant = {name: float(values.value_counts(normalize=True).iloc[0]) for name, values in category_names.items()}
explain(
    "k-prototypes: numbers and categories together",
    why="k-means needs numbers, because it averages. Some of what is known about a member is a category: the kind of card, the preferred channel, "
    "where they signed up. k-prototypes keeps the averages for the numeric columns and, for the categories, uses the most common value of the group "
    "as its 'centre' and counts mismatches. One knob, gamma, says how much one mismatch weighs against the numeric distance.",
    good="categories that differ between groups: they sharpen the picture.",
    bad="categories where one value dominates everywhere: every group gets the same 'most common value' and the categories change nothing.",
    here=f"the table shows the most common category of each group at gamma 0.5 (the usual default: half a standard deviation). Only the business card and delivery tell one group apart; "
    f"for the rest the centres are identical, because {dominant['membership card']:.0%} of members hold the same card and {dominant['preferred channel']:.0%} prefer the same channel. "
    f"Raising gamma from 0 to 4 moves {1 - moved[4.0]:.1%} of the members to another group. The mixed-data method is applied and adds almost nothing here; it earns its place when the "
    "categories are as informative as the numbers.",
    plain="adding 'what kind of card' and 'which channel' to the picture changes little, because nearly everybody has the same card and uses the same channel.",
    topics=["k-prototypes"],
)

# %%
t_start = time.time()
trees = {method: hierarchy.linkage(Zs, method=method) for method in ("single", "complete", "average", "ward")}
linkage_seconds = time.time() - t_start
cuts = {method: hierarchy.fcluster(tree, 5, criterion="maxclust") - 1 for method, tree in trees.items()}
linkages = pd.DataFrame(
    {
        "how the distance between two groups is measured": [
            "their two closest members",
            "their two farthest members",
            "the average over all pairs",
            "the increase in total spread if they merge",
        ],
        "sizes of the five groups": [
            ", ".join(f"{n:,}" for n in sorted(np.bincount(c), reverse=True)) for c in cuts.values()
        ],
        "largest group": [f"{np.bincount(c).max() / len(c):.1%}" for c in cuts.values()],
        "silhouette": [silhouette_score(Zs, c) for c in cuts.values()],
    },
    index=list(cuts),
)
found_by["Hierarchical, Ward linkage"] = cuts["ward"]
found_by["Hierarchical, average linkage"] = cuts["average"]
found_by["Hierarchical, complete linkage"] = cuts["complete"]
found_by["Hierarchical, single linkage"] = cuts["single"]
hierarchy.set_link_color_palette(["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])
cut_height = float(
    (trees["ward"][-5, 2] + trees["ward"][-4, 2]) / 2
)  # between the merge that leaves 5 groups and the one that leaves 4
fig, ax = plt.subplots(figsize=(10.8, 3.6))
hierarchy.dendrogram(
    trees["ward"],
    truncate_mode="lastp",
    p=40,
    color_threshold=cut_height,
    above_threshold_color="#9aa5b1",
    ax=ax,
    show_leaf_counts=True,
    leaf_font_size=7,
)
ax.axhline(cut_height, color=INK, lw=1, ls="--"), ax.text(
    ax.get_xlim()[1], cut_height, " cut here: 5 groups", va="bottom", ha="right", fontsize=8.5
)
ax.set_ylabel("height of the merge (Ward)"), ax.grid(False)
ax.set_title("Dendrogram, Ward linkage: the last 40 merges (numbers = members under each branch)")
plt.show()
guide(linkages.round(3).rename_axis("linkage").reset_index())
explain(
    "Hierarchical clustering, four linkages and the dendrogram",
    why="agglomerative clustering needs no k in advance. Every member starts alone; the two closest groups are merged; and again, until one group "
    "is left. The record of the merges is a tree, the dendrogram, and cutting it at a height gives any number of groups. What 'closest groups' means "
    "is the linkage, and it changes everything: single linkage looks at the two nearest members, complete at the two farthest, average at all pairs, "
    "Ward at how much the total spread would grow.",
    good="balanced groups, and a dendrogram with long vertical gaps: merges that join very different things are easy to see and to cut above.",
    bad="one giant group and a few groups of one or two members: the linkage has been captured by outliers (complete, average) or has chained "
    "neighbours into one long string (single).",
    here=f"cut at five groups, single linkage puts {linkages.loc['single', 'largest group']} of members in one group and average linkage {linkages.loc['average', 'largest group']}: "
    f"their other 'groups' are a handful of resellers and odd accounts, split off one by one. Their silhouettes look excellent ({linkages.loc['average', 'silhouette']:.2f} for average) precisely "
    f"because a group of one outlier is perfectly separated. Ward gives usable groups ({linkages.loc['ward', 'sizes of the five groups']}). The dendrogram reads from the top: the first split "
    "separates one branch from everything else, and the remaining splits are short, close together, the sign of overlapping groups. "
    f"The four trees took {linkage_seconds:.0f} seconds for 5,000 members; the method stores every pairwise distance, so it does not reach 27,000.",
    plain="keep merging the two most similar groups and draw the family tree. With the wrong idea of 'similar', the tree is one enormous family and a few hermits.",
    topics=["agglomerative hierarchical clustering", "linkage criteria (single, complete, average, Ward)", "dendrogram"],
)

# %%
k_distance = np.sort(
    NearestNeighbors(n_neighbors=11).fit(Zs).kneighbors(Zs)[0][:, -1]
)  # how far each member looks to find ten neighbours
dense = []
for quantile in (0.5, 0.7, 0.9):
    eps = float(np.quantile(k_distance, quantile))
    labels = DBSCAN(eps=eps, min_samples=10).fit_predict(Zs)
    dense.append(
        {
            "method": f"DBSCAN, radius {eps:.1f}",
            "groups found": len(set(labels)) - (1 if -1 in labels else 0),
            "left as noise": float(np.mean(labels == -1)),
            "largest group": float(np.bincount(labels[labels >= 0]).max() / len(labels)),
        }
    )
    if quantile == 0.7:
        found_by["DBSCAN"] = labels
for size in (25, 100):
    labels = HDBSCAN(min_cluster_size=size).fit_predict(Zs)
    dense.append(
        {
            "method": f"HDBSCAN, groups of at least {size}",
            "groups found": len(set(labels)) - (1 if -1 in labels else 0),
            "left as noise": float(np.mean(labels == -1)),
            "largest group": float(np.bincount(labels[labels >= 0]).max() / len(labels)),
        }
    )
    if size == 25:
        found_by["HDBSCAN"] = labels
dense = pd.DataFrame(dense)
volume = StandardScaler().fit_transform(
    np.log(table[["spend", "units_per_line", "aov"]].to_numpy())
)  # a second use: three columns about volume, every member
reach = NearestNeighbors(n_neighbors=11).fit(volume).kneighbors(volume)[0][:, -1]
screen_radius = float(np.quantile(reach, 0.999))
screen = DBSCAN(eps=screen_radius, min_samples=10).fit_predict(volume)
odd = (
    screen != np.bincount(screen[screen >= 0]).argmax()
)  # everyone outside the one big crowd: loners (noise) and tiny separate groups
resellers = truth["reseller"].to_numpy()
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4))
axes[0].plot(np.arange(len(k_distance)) / len(k_distance), k_distance, color=BLUE)
for quantile in (0.5, 0.7, 0.9):
    axes[0].axhline(np.quantile(k_distance, quantile), color=GREY, lw=1, ls="--")
axes[0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[0].set_xlabel(
    "members, from the most crowded surroundings to the emptiest"
)
axes[0].set_title("Distance to the 10th nearest member (23 columns)")
crowd = np.random.default_rng(SEED).choice(np.flatnonzero(~odd), 1_000, replace=False)
axes[1].scatter(
    np.log10(table["spend"].to_numpy()[crowd]),
    np.log10(table["units_per_line"].to_numpy()[crowd]),
    s=6,
    color=GREY,
    alpha=0.6,
    lw=0,
    label="in the crowd (sample)",
)
axes[1].scatter(
    np.log10(table["spend"].to_numpy()[odd]),
    np.log10(table["units_per_line"].to_numpy()[odd]),
    s=26,
    color=ORANGE,
    lw=0,
    label="outside the crowd",
)
axes[1].set_xticks([1, 2, 3, 4, 5], ["$10", "$100", "$1K", "$10K", "$100K"]), axes[1].set_yticks(
    [0, 1, 2], ["1", "10", "100"]
)
axes[1].set_xlabel("spend in the window"), axes[1].set_ylabel("units per product"), axes[1].legend(loc="upper left"), axes[
    1
].set_title("DBSCAN on three volume columns")
plt.show()
guide(dense.round(3))
explain(
    "DBSCAN and HDBSCAN: groups as crowded places",
    why="density methods have a different idea of a group: a region where members are packed together, separated from other such regions by "
    "emptier space. DBSCAN takes a radius and a minimum number of neighbours; members in sparse surroundings are not forced into a group, "
    "they are labelled noise. It needs no k and finds groups of any shape. HDBSCAN repeats the idea over all radii at once, so it copes with "
    "groups of different density and only asks for a minimum group size. The left chart is the usual way to pick the radius: where the curve bends.",
    good="several dense groups with clear gaps between them, and a small share of noise.",
    bad="one group and a lot of noise: there are no gaps, the crowd is one continuous mass that thins out at the edges.",
    here=f"that is what happens. The curve has no bend to speak of, and at every radius tried DBSCAN finds {dense['groups found'].iloc[:3].min()} to {dense['groups found'].iloc[:3].max()} groups, the largest holding "
    f"{dense['largest group'].iloc[:3].min():.0%} to {dense['largest group'].iloc[:3].max():.0%} of members. HDBSCAN finds {dense['groups found'].iloc[3]} groups and leaves {dense['left as noise'].iloc[3]:.0%} as noise. "
    "The kinds of member touch each other, so a method that looks for empty space between groups finds none. That is a result about the data, and a reason not to use density methods "
    "for these segments. They are the right tool for another job. Run on three columns about volume (spend, units per product, order value) for all members, DBSCAN finds one crowd of "
    f"{int((~odd).sum()):,} members, {len(set(screen[odd & (screen >= 0)]))} tiny separate group(s) and {int((screen == -1).sum())} loners. Of the {int(odd.sum())} accounts outside the crowd, "
    f"{int(resellers[odd].sum())} are resellers, out of the {int(resellers.sum())} the simulator planted (right chart): an outlier screen that needed no labels.",
    plain="these methods look for separate crowds. Here there is one big crowd with different neighbourhoods, so they find one group. What they do find well is the people standing alone.",
    topics=["DBSCAN", "HDBSCAN"],
)

# %%
bells = {
    kind: GaussianMixture(5, covariance_type=kind, n_init=3, random_state=SEED).fit(Zs)
    for kind in ("full", "tied", "diag", "spherical")
}
reduced = PCA(6).fit_transform(Zs)  # six main directions: smoother, more bell-shaped than the 23 raw columns
em = cluster.em_mixture(reduced, 5, n_iter=60, seed=SEED)  # written out in mlkit/cluster.py
mixture = GaussianMixture(5, n_init=5, random_state=SEED).fit(reduced)
found_by["Gaussian mixture, 23 columns"] = bells["full"].predict(Zs)
found_by["Gaussian mixture, 6 components"] = mixture.predict(reduced)
bic = pd.Series({k: GaussianMixture(k, n_init=2, random_state=SEED).fit(reduced).bic(reduced) for k in range(2, 10)})
sure = mixture.predict_proba(reduced).max(1)
zero_share = float((study_table[dept_columns] == 0).mean().mean())
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.2))
log_likelihood = [h["log_likelihood"] for h in em["history"]]
axes[0].plot(range(1, len(log_likelihood) + 1), log_likelihood, color=BLUE), axes[0].set_xlabel("EM round"), axes[
    0
].set_title("Log-likelihood per member")
axes[1].plot(bic.index, bic.to_numpy(), marker="o", ms=4, color=BLUE), axes[1].plot(
    bic.idxmin(), bic.min(), "o", ms=10, mfc="none", mec=ORANGE, mew=2
)
axes[1].axvline(5, color=INK, lw=1, ls=":"), axes[1].set_xlabel("number of bells"), axes[1].set_title(
    "BIC (lower is better)"
)
axes[2].hist(sure, bins=30, color=BLUE), axes[2].set_xlabel("probability of the most likely group"), axes[2].set_yticks(
    []
), axes[2].set_title("How sure the mixture is of each member")
plt.show()
show_source(cluster.em_mixture)
kinds_of_bell = pd.DataFrame(
    {
        "shape allowed": [
            "any ellipse, one per group",
            "one ellipse shared by all groups",
            "ellipses aligned with the columns",
            "spheres",
        ],
        "parameters": [b._n_parameters() for b in bells.values()],
        "silhouette on the 23 columns": [silhouette_score(Zs, b.predict(Zs)) for b in bells.values()],
    },
    index=list(bells),
)
guide(kinds_of_bell.round(3).rename_axis("covariance").reset_index())
explain(
    "Gaussian mixtures and the EM algorithm",
    why="k-means gives each member to exactly one group, and its groups are round and of similar size. A Gaussian mixture describes each group as a "
    "bell-shaped cloud with its own centre, size and tilt, and gives each member a probability of belonging to each cloud. It is fitted by EM: "
    "the E step computes those probabilities from the current clouds, the M step refits the clouds using the probabilities as weights. The "
    "log-likelihood (how probable the data is under the model) rises at every round. The BIC trades fit against the number of parameters and can suggest how many clouds there are.",
    good="the log-likelihood climbs and flattens; groups that are elongated or unequal in size are captured; unsure members are flagged instead of forced.",
    bad="columns that are not bell-shaped at all: the clouds then model the quirks of the columns and not the members.",
    here=f"here the quirk is zeros: {zero_share:.0%} of the department shares are exactly 0, because most members have few receipts. On the 23 columns the most flexible mixture "
    f"({kinds_of_bell.loc['full', 'parameters']:,} parameters) spends its clouds on who has a zero where, and its groups are poorly separated (silhouette {kinds_of_bell.loc['full', 'silhouette on the 23 columns']:.2f}; "
    f"spheres, the least flexible, {kinds_of_bell.loc['spherical', 'silhouette on the 23 columns']:.2f}). On six principal components, which are smooth, EM behaves: the log-likelihood rises from "
    f"{log_likelihood[0]:.2f} to {log_likelihood[-1]:.2f} and flattens after about {int(np.argmax(np.array(log_likelihood) > log_likelihood[-1] - 0.01)) + 1} rounds, and the library reaches {mixture.score(reduced):.2f}. "
    f"The BIC prefers {int(bic.idxmin())} clouds, not five. What the mixture adds is the right-hand chart: it is less than 60% sure about {np.mean(sure < 0.6):.0%} of members.",
    plain="instead of 'this member is in group 3', a mixture says '70% group 3, 25% group 1'. It needs smooth, bell-like columns, and raw shares full of zeros are not that.",
    topics=["Gaussian mixtures (GMM)", "EM algorithm"],
)

# %%
t_start = time.time()
found_by["Spectral clustering"] = SpectralClustering(
    5, affinity="nearest_neighbors", n_neighbors=30, random_state=SEED
).fit_predict(Zs)
spectral_seconds = time.time() - t_start
explain(
    "Spectral clustering",
    why="spectral clustering does not cluster the columns. It builds a graph in which each member is linked to its nearest neighbours, and looks "
    "for the cuts through that graph that sever the fewest links (through the eigenvectors of the graph, hence the name). Two members can end in "
    "the same group without being close, as long as a chain of neighbours joins them, so it follows groups of any shape: rings, crescents, strings.",
    good="groups that are connected but not round, where k-means would cut straight through them.",
    bad="round, overlapping groups: the graph adds nothing over the distances, and the method costs far more.",
    here=f"with 30 neighbours per member it produces five balanced groups (sizes {', '.join(f'{n:,}' for n in sorted(np.bincount(found_by['Spectral clustering']), reverse=True))}) with a silhouette of "
    f"{silhouette_score(Zs, found_by['Spectral clustering']):.2f}, against {silhouette_score(Zs, benchmark.labels_):.2f} for k-means. It took {spectral_seconds:.0f} seconds for 5,000 members, k-means well under one, and "
    "its cost grows with the square of the number of members. Nothing in this data has a shape that needs it.",
    plain="it groups people by 'friend of a friend' instead of by distance. That matters when groups are oddly shaped. These are blobs, so it works harder to say roughly the same.",
    topics=["spectral clustering"],
)

# %% [markdown]
# ### What is bought together
#
# The second question needs a different kind of method. A receipt is a set of products; the task is to find the sets
# that turn up together more often than chance would explain, and turn them into rules of the form "a basket with
# pasta also has tomato sauce". Two algorithms do the search; three numbers describe each rule.

# %%
has, receipts = F.baskets(buy, len(products))  # receipts x products, True where the product is on the receipt (months 1-9)
MIN_SUPPORT = 0.002
t_start = time.time()
itemsets, work = basket.apriori(has, MIN_SUPPORT, max_len=3)
apriori_seconds = time.time() - t_start
t_start = time.time()
itemsets_fp = basket.fpgrowth(has, MIN_SUPPORT, max_len=3)
fp_seconds = time.time() - t_start
same_sets = dict(zip(itemsets["items"], itemsets["count"])) == dict(zip(itemsets_fp["items"], itemsets_fp["count"]))
by_size = itemsets["items"].map(len).value_counts().sort_index()
searching = pd.DataFrame(
    {
        "sets of this size that exist": [work[s][1] for s in (1, 2, 3)],
        "Apriori had to count": [work[s][0] for s in (1, 2, 3)],
        "frequent": [int(by_size.get(s, 0)) for s in (1, 2, 3)],
    },
    index=["single products", "pairs", "triples"],
)
guide(searching.rename_axis("size").reset_index())
show_source(basket.apriori)
explain(
    "Apriori and FP-Growth: two ways to find frequent sets",
    why=f"with {len(products)} products there are {work[2][1]:,} possible pairs and {work[3][1]:,} triples; with a real assortment of tens of thousands the count is astronomical. "
    "Apriori avoids counting most of them with one observation: a set can only be frequent if every part of it is frequent. So it counts single "
    "products, builds candidate pairs only from the frequent ones, candidate triples only from frequent pairs, and so on. FP-Growth goes "
    "further: it reads the receipts once into a tree in which receipts that share products share a branch, and reads the frequent sets off the "
    "tree without ever listing candidates.",
    good="both return exactly the same sets (they must: it is the same question); the choice between them is about speed and memory.",
    bad="a threshold so low that millions of sets come out, or so high that only the best sellers survive.",
    here=f"{len(has):,} receipts, and a set counts as frequent if it is on at least {MIN_SUPPORT:.1%} of them ({int(np.ceil(MIN_SUPPORT * len(has))):,} receipts). Apriori counted {work[3][0]:,} of the "
    f"{work[3][1]:,} possible triples, {work[3][0] / work[3][1]:.0%}: the rest contain a pair that is already too rare. Both methods return the same {len(itemsets):,} sets "
    f"({'identical, checked' if same_sets else 'NOT identical'}). Apriori took {apriori_seconds:.1f} seconds and FP-Growth {fp_seconds:.1f}: with only {len(products)} products and counts done on packed bits, "
    "level-by-level counting is cheap, and the tree's advantage (which shows with thousands of products and low thresholds) does not appear.",
    plain="one method makes a shortlist and counts; the other folds all the receipts into a tree and reads the answer off it. Same answer; on a catalogue this small, the shortlist is quicker.",
    topics=["Apriori", "FP-Growth"],
)

# %%
rules = basket.rules(itemsets, names)
simple = rules[rules["a"].map(len) == 1]
unit_margin = (products["list_price"] - products["unit_cost"]).to_numpy()
is_planted = {
    (tuple(sorted(names.index(w.strip()) for w in row["if the basket has"].split(" + "))), names.index(row["then"]))
    for _, row in club.rules.iterrows()
    if row["planted probability"] > 0
}
simple_planted = np.array([(a, b) in is_planted or ((b,), a[0]) in is_planted for a, b in zip(simple["a"], simple["b"])])
department_of = dict(zip(products["product"], products["department"]))
office_pairs = simple[
    ~simple_planted
    & (simple["lift"] > 3)
    & simple["if the basket has"].map(department_of).eq("Office and catering")
    & simple["then"].map(department_of).eq("Office and catering")
]
staple_rule = simple[(simple["if the basket has"] == "bananas") & (simple["then"] == "milk")].iloc[0]
fig, ax = plt.subplots(figsize=(9.6, 3.9))
ax.scatter(
    simple.loc[~simple_planted, "support"],
    simple.loc[~simple_planted, "lift"],
    s=9,
    color=GREY,
    alpha=0.6,
    lw=0,
    label="other pairs",
)
ax.scatter(
    simple.loc[simple_planted, "support"],
    simple.loc[simple_planted, "lift"],
    s=30,
    color=ORANGE,
    lw=0,
    label="pairs the simulator planted",
)
ax.scatter([staple_rule["support"]], [staple_rule["lift"]], s=46, color=BLUE, lw=0, label="bananas and milk")
ax.axhline(1, color=INK, lw=1, ls="--"), ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xticks([0.002, 0.005, 0.01, 0.02, 0.05], ["0.2%", "0.5%", "1%", "2%", "5%"]), ax.set_yticks(
    [0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"]
)
ax.set_xlabel("support: share of receipts with both products"), ax.set_ylabel("lift"), ax.legend(loc="upper right")
ax.tick_params(which="minor", labelbottom=False, labelleft=False)
ax.set_title("Every frequent pair: how common it is, and how much more common than chance")
plt.show()
columns_shown = ["if the basket has", "then", "baskets", "support", "confidence", "lift"]
guide(rules.sort_values("support", ascending=False).head(4)[columns_shown].round(3).assign(ranked="by support"))
guide(simple.sort_values("lift", ascending=False).iloc[::2].head(8)[columns_shown].round(3).assign(ranked="by lift"))
explain(
    "The three numbers of a rule: support, confidence and lift",
    why="a rule 'if A then B' is described by three numbers. Support is the share of all receipts that contain both: how often the rule can be used. "
    "Confidence is the share of receipts with A that also contain B: how often it is right. Lift divides the confidence by how common B is anyway: "
    "it says whether A has anything to do with it. A lift of 1 means A and B meet as often as two strangers would; above 1, more; below 1, they avoid each other.",
    good="lift well above 1 with enough support to matter: a real relation that touches many baskets.",
    bad="high support and high confidence with a lift of 1: two best sellers that share baskets only because each is in so many.",
    here=f"ranked by support, the top rule is bananas and milk: together on {staple_rule['support']:.1%} of receipts, and {staple_rule['confidence']:.0%} of baskets with bananas have milk. "
    f"Its lift is {staple_rule['lift']:.2f}. Milk is on {has[:, names.index('milk')].mean():.0%} of all receipts, so buying bananas tells nothing about milk; the simulator drops both into baskets independently. "
    f"Ranked by lift, the planted pairs come first, with lifts of {simple.loc[simple_planted, 'lift'].min():.0f} to {simple.loc[simple_planted, 'lift'].max():.0f}. Mixed in with the weakest of them is a band of "
    f"{len(office_pairs) // 2} pairs of office and catering products with lifts above 3 that the simulator did not plant; chapter 8 finds out why. "
    f"Each pair appears twice, once in each direction, with the same lift and different confidence: lift cannot tell which product leads. "
    f"Of {len(simple) // 2:,} frequent pairs, {int((simple['lift'] > 1.5).sum()) // 2:,} have a lift above 1.5.",
    plain="'often bought together' is not enough: milk is often bought with everything. The question is 'bought together more often than you would expect', and that is what lift measures.",
    topics=["support (of a rule)", "confidence (of a rule)", "lift (of a rule)"],
)
# %% [markdown]
# ## 8 · Evaluation: which grouping, and do the rules hold?
#
# A team with real data has no truth to compare with. It has three things: the internal signs of chapter 7, common
# sense about what a usable segmentation looks like, and outcomes that were not used to form the groups. The choice
# below is made with those only. Then the simulator's envelope is opened to see whether the choice was right.

# %%
chapter("8 · Evaluation: which grouping, and do the rules hold?")
RFM, BENCH = "RFM grid (today)", "k-means (benchmark)"
found_by[RFM] = pd.factorize(group.iloc[study])[0]


def marks(labels: np.ndarray) -> dict:
    """Everything that can be said about one grouping of the playing field, with and without the truth."""
    inside = labels >= 0
    sizes = np.bincount(labels[inside])
    several = len(sizes) > 1
    return {
        "groups": len(sizes),
        "smallest group": sizes.min() / len(labels),
        "left out": float(np.mean(~inside)),
        "silhouette": silhouette_score(Zs[inside], labels[inside]) if several else np.nan,
        "Davies-Bouldin": davies_bouldin_score(Zs[inside], labels[inside]) if several else np.nan,
        "Calinski-Harabasz": calinski_harabasz_score(Zs[inside], labels[inside]) if several else np.nan,
        "ARI": adjusted_rand_score(ys, labels),
        "NMI": normalized_mutual_info_score(ys, labels),
        "homogeneity": homogeneity_score(ys, labels),
    }


league = pd.DataFrame({name: marks(labels) for name, labels in found_by.items()}).T
league["usable"] = (
    (league["groups"] == 5) & (league["smallest group"] >= 0.02) & (league["left out"] <= 0.05) & (league.index != RFM)
)
usable = league[league["usable"]]
league["internal rank"] = pd.concat(
    [
        usable["silhouette"].rank(ascending=False),
        usable["Davies-Bouldin"].rank(),
        usable["Calinski-Harabasz"].rank(ascending=False),
    ],
    axis=1,
).mean(axis=1)
top_ranked = league["internal rank"].idxmin()
overlap = adjusted_rand_score(
    found_by[top_ranked], found_by[BENCH]
)  # how much the best-ranked grouping differs from the benchmark's
CHOSEN = (
    BENCH if overlap > 0.9 else top_ranked
)  # Occam's razor: a grouping that is the benchmark's in all but name does not replace it
ceiling_labels = cross_val_predict(
    LogisticRegression(max_iter=2_000), Zs, ys, cv=5
)  # a model that is TOLD the true kinds: no clustering can beat it
ceiling_ari = adjusted_rand_score(ys, ceiling_labels)
order = league.sort_values("ARI").index
fig, ax = plt.subplots(figsize=(9.6, 4.4))
ax.barh(
    list(order) + ["Ceiling: a model told the truth"],
    list(league.loc[order, "ARI"]) + [ceiling_ari],
    color=[BLUE if n == CHOSEN else ORANGE if n == RFM else GREY for n in order] + [GREEN],
)
for i, v in enumerate(list(league.loc[order, "ARI"]) + [ceiling_ari]):
    ax.text(max(v, 0) + 0.008, i, f"{v:.2f}", va="center", fontsize=8.5)
ax.set_xlim(0, 0.8), ax.tick_params(axis="y", labelsize=8.5), ax.set_title(
    "Agreement with the five true kinds of member (adjusted Rand index), 5,000 members"
)
plt.show()
guide(
    league.drop(columns=["usable"])
    .assign(usable=league["usable"].map({True: "yes", False: "no"}))
    .sort_values("ARI", ascending=False)
    .round(3)
    .rename_axis("method")
    .reset_index()
)
by_truth = league.drop(index=RFM)["ARI"].sort_values(ascending=False)
rivals = by_truth.drop(index=[n for n in {CHOSEN, top_ranked}])  # the methods that give a different segmentation
explain(
    "The league table: choosing without the truth, then checking with it",
    why="twelve groupings of the same members need a rule to choose between them. The rule here uses nothing a real team would lack: a grouping "
    "is usable if it has five groups, none under 2% of members, and leaves at most 5% unassigned; among the usable ones, the best average rank "
    "on the three internal indices wins. Then three measures that need the truth say whether that was right. The adjusted Rand index (ARI) "
    "counts pairs of members that are together or apart in both groupings, corrected so that chance scores 0 and perfect agreement 1. "
    "Normalised mutual information (NMI) asks how much knowing the group tells about the true kind. Homogeneity is 1 when every group "
    "holds a single true kind.",
    good="the grouping chosen without the truth is also the best, or close to the best, with it.",
    bad="choosing by the silhouette alone: the highest silhouettes in the table belong to groupings that put nearly everyone in one group.",
    here=f"the usability rule removes {int((~league['usable']).sum()) - 1} of the {len(league) - 1} candidates: the linkages that isolate outliers, the density methods that find one crowd. "
    + (
        f"Among the rest, {top_ranked} has the best internal rank, a hair ahead of k-means. The two groupings agree with each other at {overlap:.2f}: they are the same segmentation, and the "
        "categories add nothing (chapter 7), so the simpler one is kept. "
        if top_ranked != BENCH
        else "Among the rest, k-means has the best internal rank. "
    )
    + f"Opening the envelope: {CHOSEN} is {'the best' if by_truth.index[0] in (CHOSEN, top_ranked) else 'not the best'} on the truth, with an ARI of "
    f"{league.loc[CHOSEN, 'ARI']:.2f}, NMI {league.loc[CHOSEN, 'NMI']:.2f} and homogeneity {league.loc[CHOSEN, 'homogeneity']:.2f}; the next different methods are {rivals.index[0]} ({rivals.iloc[0]:.2f}) and "
    f"{rivals.index[1]} ({rivals.iloc[1]:.2f}). Today's RFM grid scores {league.loc[RFM, 'ARI']:.2f}. The green bar is the ceiling: a supervised model that is told the true kinds reaches "
    f"{ceiling_ari:.2f} with these columns, so the gap from {league.loc[CHOSEN, 'ARI']:.2f} to 1 is mostly not the algorithm's: it comes from members with too little history to be told apart.",
    plain="chosen the way a real team would choose, the plain method stays, and the answer key agrees. It recovers most of what can be recovered; the rest is members who have barely been seen.",
    topics=["ARI (adjusted Rand index)", "NMI", "homogeneity (clustering)"],
)

# %%
rival = rivals.index[0]
ari_gap = lambda t, a, b: adjusted_rand_score(t, a) - adjusted_rand_score(t, b)  # noqa: E731
as_kind = (
    lambda labels: pd.Series(labels).map(cluster.match(ys, labels)[0]).to_numpy()
)  # noqa: E731  each found group renamed as the true kind it matches best
twin_gap = ari_gap(ys, found_by[top_ranked], found_by[BENCH])
twin_lo, twin_hi, _ = stats.bootstrap_ci(ari_gap, ys, found_by[top_ranked], found_by[BENCH], n_boot=1_000, seed=SEED)
twin_duel = compare.mcnemar(ys, as_kind(found_by[top_ranked]), as_kind(found_by[BENCH]))
gap = ari_gap(ys, found_by[CHOSEN], found_by[rival])
gap_lo, gap_hi, _ = stats.bootstrap_ci(ari_gap, ys, found_by[CHOSEN], found_by[rival], n_boot=1_000, seed=SEED)
duel = compare.mcnemar(ys, as_kind(found_by[CHOSEN]), as_kind(found_by[rival]))
reruns = [KMeans(5, n_init=10, random_state=seed).fit_predict(Zs) for seed in range(1, 9)]
stability = float(np.mean([adjusted_rand_score(found_by[BENCH], r) for r in reruns]))
resample_rng = np.random.default_rng(SEED)
resampled = []
for _ in range(8):  # fit on a resample of the members, then label everyone: do the groups survive a change of sample?
    rows = resample_rng.integers(0, len(Zs), len(Zs))
    resampled.append(
        adjusted_rand_score(found_by[BENCH], KMeans(5, n_init=10, random_state=SEED).fit(Zs[rows]).predict(Zs))
    )
explain(
    "Is the winner really ahead, and is it stable?",
    why="a higher score on one sample is not yet a better method. Two checks: an interval for the difference in ARI, by resampling the members "
    "1,000 times; and McNemar's test on the members that one method places in the right kind and the other does not. A third check needs no "
    "truth: a segmentation that changes when the algorithm is restarted, or when the sample changes a little, is not something to build campaigns on.",
    good="against a different method, an interval that excludes zero; against a near-twin, an interval that includes it, and then the simpler one is kept (Occam's razor); "
    "restarts and resamples give nearly the same groups (agreement above 0.9).",
    bad="preferring the more elaborate method for a difference in the third decimal, or groups that reshuffle at every run.",
    here=(
        f"first the near-twin. {top_ranked} differs from k-means by {twin_gap:+.3f} in ARI, 95% interval {twin_lo:+.3f} to {twin_hi:+.3f}; {twin_duel['only_a']} members are placed right by the first only and "
        f"{twin_duel['only_b']} by the second only (McNemar p {stats.fmt_p(twin_duel['p'])}). No difference, so the simpler method stays: that is Occam's razor, and the truth confirms what the overlap of {overlap:.2f} already said. "
        if top_ranked != BENCH
        else ""
    )
    + f"Then the nearest real rival. {CHOSEN} leads {rival} by {gap:+.3f} in ARI, 95% interval {gap_lo:+.3f} to {gap_hi:+.3f}; {duel['only_a']:,} members are placed in the right kind by k-means only and "
    f"{duel['only_b']:,} by the rival only (McNemar p {stats.fmt_p(duel['p'])}). That lead is real, and it belongs to the simplest method in the table. "
    f"Restarted eight times with other seeds, k-means agrees with itself at {stability:.3f}; refitted on eight resamples of the members, at {np.mean(resampled):.3f}.",
    plain="one method tied with plain k-means, so the plain one is kept. Every other method is behind by more than luck would explain. And k-means gives the same groups when run again or on another draw of members.",
    topics=["Occam's razor"],
)

# %%
assert CHOSEN == BENCH, "the code below refits the chosen method on every member and is written for k-means"
final = KMeans(5, n_init=10, random_state=SEED).fit(Z)  # the chosen method, now on all members who bought in the window
profile = table.groupby(final.labels_)[["units_per_line", "premium_share", "promo_share", "visits"]].mean()
label_name, left = {}, list(profile.index)
for name, column, pick in (
    ("Small business", "units_per_line", "idxmax"),
    ("Premium food and wine", "premium_share", "idxmax"),
    ("Deal seeker", "promo_share", "idxmax"),
    ("Occasional", "visits", "idxmin"),
):
    label_name[getattr(profile.loc[left, column], pick)()] = name  # named from what the group does, read off its averages
    left.remove(next(k for k, v in label_name.items() if v == name))
label_name[left[0]] = "Family stock-up"
segment = pd.Series(final.labels_, index=table.index).map(label_name)
agreement = pd.crosstab(truth["segment"], segment, normalize="index").reindex(index=SEGMENTS, columns=SEGMENTS)
accuracy = float((segment.to_numpy() == truth["segment"].to_numpy()).mean())  # known only because the kinds were simulated
final_ari = adjusted_rand_score(y, final.labels_)
history = pd.cut(table["visits"], [0, 1, 3, 7, 1_000], labels=["1 visit", "2-3 visits", "4-7 visits", "8 or more"])
right = segment.to_numpy() == truth["segment"].to_numpy()
by_history = pd.DataFrame(
    {
        "members": history.value_counts().sort_index(),
        "placed in the right kind": pd.Series(right)
        .groupby(history.to_numpy())
        .mean()
        .reindex(list(history.cat.categories)),
    }
)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
image = axes[0].imshow(agreement.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(5):
    for j in range(5):
        axes[0].text(
            j,
            i,
            f"{agreement.to_numpy()[i, j]:.0%}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if agreement.to_numpy()[i, j] > 0.5 else INK,
        )
short = ["Family", "Business", "Deals", "Premium", "Occasional"]
axes[0].set_xticks(range(5), short), axes[0].set_yticks(range(5), short), axes[0].grid(False)
axes[0].set_xlabel("segment found"), axes[0].set_ylabel("true kind"), axes[0].set_title(
    "Where the members of each true kind end up"
)
axes[1].bar(by_history.index.astype(str), by_history["placed in the right kind"], color=BLUE)
for i, v in enumerate(by_history["placed in the right kind"]):
    axes[1].text(i, v + 0.015, f"{v:.0%}", ha="center", fontsize=9)
axes[1].set_ylim(0, 1.08), axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].set_title(
    "Placed in the right kind, by history"
)
plt.show()
weakest = agreement.to_numpy().diagonal().argmin()
explain(
    "The final segmentation, and who it gets wrong",
    why="the chosen method is refitted on every member who bought in the window, and its five groups are named from their averages, as an analyst "
    "would: the group that buys most units per product is the small businesses, the one with most premium ranges the premium buyers, and so on. "
    "The simulator's kinds are then used to see which members are misplaced, because the pattern of the errors says what to do about them.",
    good="each true kind lands mostly in one segment, and the errors have an explanation that points to an action.",
    bad="an overall score reported without asking who is misplaced.",
    here=f"on all {len(table):,} members the ARI is {final_ari:.2f} and {accuracy:.0%} are placed in their true kind. {agreement.to_numpy().diagonal().max():.0%} of {SEGMENTS[agreement.to_numpy().diagonal().argmax()].lower()} members are found; "
    f"the weakest is {SEGMENTS[weakest].lower()}, {agreement.to_numpy()[weakest, weakest]:.0%}. The right-hand chart is the explanation: with one visit {by_history['placed in the right kind'].iloc[0]:.0%} are placed right, "
    f"with eight or more {by_history['placed in the right kind'].iloc[-1]:.0%}. The method does not confuse the kinds of member; it lacks evidence about members seen once or twice, "
    "whose single basket could belong to anyone. A segment label should therefore carry a confidence, and chapter 9 builds one.",
    plain="members who come often are sorted almost perfectly. The mistakes are nearly all people the club has seen once or twice: nobody could tell what they are from one receipt.",
)

# %%
by_segment = lambda series: by_group(series, segment, SEGMENTS)  # noqa: E731
old_new = pd.DataFrame(
    {
        "what it measures": [
            "share of variance between groups (eta squared)",
            "share of variance between groups (eta squared)",
            "strength of association (Cramér's V)",
            "share of rank variance between groups (epsilon squared)",
            "strength of association (Cramér's V)",
        ],
        RFM: [
            groups.anova(by_group(answers["satisfaction"], group, F.RFM_GROUPS)).effect,
            intent_test.effect,
            stats.chi2_independence(pd.crosstab(group, after["came_back"])).effect,
            spend_kw.effect,
            channel_test.effect,
        ],
        "new segments": [
            groups.anova(by_segment(answers["satisfaction"])).effect,
            groups.anova(by_segment(answers["renewal_intent"])).effect,
            stats.chi2_independence(pd.crosstab(segment, after["came_back"])).effect,
            groups.kruskal_wallis(by_segment(after["next_spend"])).effect,
            stats.chi2_independence(pd.crosstab(segment, table["preferred_channel"])).effect,
        ],
    },
    index=[
        "satisfaction with the range (survey)",
        "renewal intent (survey)",
        "coming back in the next quarter",
        "spend in the next quarter",
        "preferred channel",
    ],
)
both_labels = segment + " / " + group  # a member's segment and RFM group together
spend_both = groups.kruskal_wallis(
    {
        g: after["next_spend"][(both_labels == g).to_numpy()].to_numpy()
        for g, n in both_labels.value_counts().items()
        if n >= 30
    }
).effect
satisfaction_new = groups.anova(by_segment(answers["satisfaction"]))
satisfaction_pairs = groups.tukey_hsd(by_segment(answers["satisfaction"]))
both_new = groups.manova(by_group_2d(segment, SEGMENTS), seed=SEED)
fig, ax = plt.subplots(figsize=(8.6, 3.2))
pos = np.arange(len(old_new))
ax.barh(pos + 0.19, old_new[RFM], height=0.38, color=GREY, label="RFM grid (today)")
ax.barh(pos - 0.19, old_new["new segments"], height=0.38, color=BLUE, label="new segments")
ax.set_yticks(pos, old_new.index), ax.invert_yaxis(), ax.legend(), ax.set_title(
    "How much each grouping says about things it never saw (effect size)"
)
plt.show()
guide(old_new.round(3).rename_axis("outcome not used to form the groups").reset_index())
satisfaction_new.show(
    "The tests of chapter 5, on the new segments",
    why="this is the check a real team can run: compare the two groupings on outcomes that neither of them used. A segmentation that reflects "
    "something true about members should show up in what they answer, where they shop and what they do next, without having been told.",
    here=f"On satisfaction, where the RFM groups did not differ at all (eta squared {old_new.loc['satisfaction with the range (survey)', RFM]:.3f}), the new segments differ: eta squared {satisfaction_new.effect:.3f}, "
    f"and Tukey's test finds {int(satisfaction_pairs['differs'].sum())} of 10 pairs different. On the preferred channel, Cramér's V goes from {old_new.loc['preferred channel', RFM]:.2f} to "
    f"{old_new.loc['preferred channel', 'new segments']:.2f}. On engagement the grid keeps a small lead: renewal intent {old_new.loc['renewal intent (survey)', RFM]:.3f} against {old_new.loc['renewal intent (survey)', 'new segments']:.3f}, "
    f"coming back in the next quarter {old_new.loc['coming back in the next quarter', RFM]:.2f} against {old_new.loc['coming back in the next quarter', 'new segments']:.2f}. On next-quarter spend, in ranks, the segments "
    f"explain {old_new.loc['spend in the next quarter', 'new segments']:.0%} and the grid {old_new.loc['spend in the next quarter', RFM]:.0%}; a member's two labels together, {spend_both:.0%}. "
    f"The two survey answers together (MANOVA): Pillai's trace {both_new.extra['pillai']:.3f} for the new segments against {survey_manova.extra['pillai']:.3f} for the grid. "
    "The two groupings carry different information: the grid says how engaged a member is, the segments say what kind of member it is, and together they say more than either.",
    plain="the new groups differ in what members think and where they shop, things the method never looked at. The old grid is still a little better at saying who will come back. One does not replace the other.",
)

# %%
has_next, receipts_next = F.baskets(buy, len(products), since=F.WINDOW, until=sim.DAYS)  # the receipts of the next quarter


def pair_lift(table_of_receipts: np.ndarray, a: str, b: str) -> float:
    """Lift of two products counted directly on a set of receipts."""
    x, y_ = table_of_receipts[:, names.index(a)], table_of_receipts[:, names.index(b)]
    return float((x & y_).mean() / (x.mean() * y_.mean()))


rule_of = lambda a, b: rules[(rules["a"] == a) & (rules["b"] == b)]  # noqa: E731
recovered = pd.DataFrame(
    [
        {
            "planted rule": f"{' + '.join(names[i] for i in a)} -> {names[b]}",
            "for": row["for"],
            "planted probability": row["planted probability"],
            "found": len(rule_of(a, b)) > 0,
            "support": rule_of(a, b)["support"].iloc[0] if len(rule_of(a, b)) else np.nan,
            "confidence": rule_of(a, b)["confidence"].iloc[0] if len(rule_of(a, b)) else np.nan,
            "lift": rule_of(a, b)["lift"].iloc[0] if len(rule_of(a, b)) else np.nan,
        }
        for (a, b), (_, row) in zip(
            sorted(is_planted, key=lambda r: [names[i] for i in r[0]]),
            club.rules[club.rules["planted probability"] > 0].sort_values("if the basket has").iterrows(),
        )
    ]
)
lift_of = {(a, b): lift for a, b, lift in zip(rules["a"], rules["b"], rules["lift"])}
adds = np.array(
    [
        len(a) == 1 or lift >= 1.3 * max(lift_of.get(((i,), b), 0) for i in a)
        for a, b, lift in zip(rules["a"], rules["b"], rules["lift"])
    ]
)
counts_as_planted = (
    lambda a, b: (a, b) in is_planted
    or (len(a) == 1 and ((b,), a[0]) in is_planted)
    or any((tuple(sorted((set(a) | {b}) - {c})), c) in is_planted for c in a)
)  # noqa: E731
top_all = [counts_as_planted(a, b) for a, b in rules.head(30)[["a", "b"]].itertuples(index=False)]
top_pruned = [counts_as_planted(a, b) for a, b in rules[adds].head(30)[["a", "b"]].itertuples(index=False)]
receipt_day = receipts["day"].to_numpy()
in_summer = (receipt_day >= sim.SUMMER[0]) & (receipt_day < sim.SUMMER[1])
receipt_segment = segment.loc[receipts["member_id"]].to_numpy()
traps = pd.DataFrame(
    [
        (
            "bananas and milk",
            "two best sellers",
            pair_lift(has, "bananas", "milk"),
            np.nan,
            np.nan,
            "lift 1: no relation, however often they meet",
        ),
        (
            "Polar cola and Rio cola",
            "substitutes",
            pair_lift(has, "Polar cola", "Rio cola"),
            np.nan,
            np.nan,
            "lift under 1: one replaces the other; too rare together to appear as a rule",
        ),
        (
            "barbecue charcoal and ice cream",
            "both sell in summer",
            pair_lift(has, "barbecue charcoal", "ice cream"),
            pair_lift(has[in_summer], "barbecue charcoal", "ice cream"),
            pair_lift(has[~in_summer], "barbecue charcoal", "ice cream"),
            "inside: summer, outside: the rest of the year",
        ),
        (
            "red wine and aged cheese",
            "one segment only",
            pair_lift(has, "red wine", "aged cheese selection"),
            pair_lift(has[receipt_segment == "Premium food and wine"], "red wine", "aged cheese selection"),
            pair_lift(has[receipt_segment != "Premium food and wine"], "red wine", "aged cheese selection"),
            "inside: the premium segment as found in this chapter",
        ),
        (
            "coffee beans and paper cups",
            "one segment only",
            pair_lift(has, "coffee beans 1 kg", "paper cups"),
            pair_lift(has[receipt_segment == "Small business"], "coffee beans 1 kg", "paper cups"),
            pair_lift(has[receipt_segment != "Small business"], "coffee beans 1 kg", "paper cups"),
            "inside: the small-business segment as found",
        ),
        (
            "napkins and paper cups",
            "bought by the same kind of member",
            pair_lift(has, "napkins", "paper cups"),
            pair_lift(has[receipt_segment == "Small business"], "napkins", "paper cups"),
            np.nan,
            f"inside: the small-business segment; outside it the pair is on only {int((has[receipt_segment != 'Small business'][:, [names.index('napkins'), names.index('paper cups')]].all(1)).sum())} receipts",
        ),
    ],
    columns=["pair", "what it is", "lift, all receipts", "lift inside", "lift outside", "note"],
)
pairs_window = simple[simple["a"].map(lambda a: a[0]) < simple["b"]]
lift_later = np.array([pair_lift(has_next, names[a[0]], names[b]) for a, b in zip(pairs_window["a"], pairs_window["b"])])
strong = pairs_window["lift"].to_numpy() > 1.5
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
split = traps.iloc[2:5]
pos = np.arange(len(split))
for offset, column, colour in (
    (-0.26, "lift, all receipts", GREY),
    (0, "lift inside", BLUE),
    (0.26, "lift outside", ORANGE),
):
    axes[0].bar(pos + offset, split[column], width=0.26, color=colour, label=column)
axes[0].axhline(1, color=INK, lw=1, ls="--"), axes[0].set_xticks(
    pos,
    [
        "charcoal + ice cream\n(inside = summer)",
        "red wine + aged cheese\n(inside = premium)",
        "coffee + paper cups\n(inside = business)",
    ],
    fontsize=8.5,
)
axes[0].set_yscale("log"), axes[0].set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"]), axes[0].legend(fontsize=8), axes[
    0
].set_title("The same pair, counted on different receipts")
axes[1].scatter(pairs_window["lift"], lift_later, s=8, color=BLUE, alpha=0.5, lw=0)
axes[1].plot([0.3, 30], [0.3, 30], color=INK, lw=1, ls="--"), axes[1].set_xscale("log"), axes[1].set_yscale("log")
axes[1].set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"]), axes[1].set_yticks(
    [0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"]
)
axes[1].set_xlabel("lift in months 1-9"), axes[1].set_ylabel("lift in months 10-12"), axes[1].set_title(
    "Do the pairs hold in the next quarter?"
)
plt.show()
guide(recovered.round(3))
guide(traps.round(2))
seasonal, wine, coffee, same_buyer = traps.iloc[2], traps.iloc[3], traps.iloc[4], traps.iloc[5]
explain(
    "The rules against the truth: what was found, and what only looks like a rule",
    why="a rule miner returns hundreds of rules with good-looking numbers. Some describe a real habit; others are produced by how the data came "
    "about. Because the simulator planted both kinds, each can be looked at: were the real pairs found, and what do the false ones look like?",
    good="every planted rule is found; redundant variations are pruned; pairs produced by a season or by a kind of buyer are recognised by counting them inside and outside it; the lifts repeat on later receipts.",
    bad="shipping the top of the list as it comes out.",
    here=f"all {int(recovered['found'].sum())} of the {len(recovered)} planted rules are found, with lifts from {recovered['lift'].min():.1f} to {recovered['lift'].max():.1f}. Sorted by lift, {sum(top_all)} of the "
    f"top 30 rules are planted ones; the others are a planted pair plus an unrelated product ('nappies and bananas, then baby wipes'). Dropping every three-product rule that does not lift at least 30% more "
    f"than its two-product versions leaves {int(adds.sum()):,} of {len(rules):,} rules, and then {sum(top_pruned)} of the top 30 are planted (the rest are parts of a planted triple, such as pasta with parmesan, and office supplies). "
    f"The false friends: charcoal and ice cream show a lift of {seasonal['lift, all receipts']:.2f} over the year, {seasonal['lift inside']:.2f} in summer and {seasonal['lift outside']:.2f} outside it: they share a season, not a basket. "
    f"Napkins and paper cups have a lift of {same_buyer['lift, all receipts']:.1f} over all receipts and {same_buyer['lift inside']:.2f} inside the small-business segment: caterers buy both, but a caterer who buys one is no more likely "
    f"to buy the other. That explains the band of {len(office_pairs) // 2} office-supply pairs seen in chapter 7: a kind of buyer, not a habit. "
    f"Red wine and aged cheese have a lift of {wine['lift, all receipts']:.1f} over all receipts; counted separately it is {wine['lift inside']:.1f} inside the premium segment and {wine['lift outside']:.1f} outside. "
    f"Coffee and paper cups: {coffee['lift inside']:.1f} inside the small-business segment, {coffee['lift outside']:.1f} outside. Both habits exist in one segment only, and it is the segments found in this chapter that reveal it: "
    "that is where the two halves of the project meet. "
    f"Of the {int(strong.sum())} pairs with a lift above 1.5 in the window, {np.mean(lift_later[strong] > 1.5):.0%} are still above 1.5 in the next quarter (right chart).",
    plain="the real pairs were all found. The false friends were too: two best sellers, two products of the same season, two products of the same kind of buyer. And two pairs turned out to be real for one kind of member only.",
)
# %% [markdown]
# ## 9 · Interpretability: what each segment is, and how sure the label is
#
# A segmentation nobody can describe will not be used. This chapter turns the five groups into things a marketing
# team can read: what each one does differently, which columns matter, three questions that place a member, and a
# measure of how much to trust each label.

# %%
chapter("9 · Interpretability: what each segment is, and how sure the label is")
short_names = [c.replace("share: ", "") for c in F.MODEL]
prepared = pd.DataFrame(Z, index=table.index, columns=short_names)
centres = prepared.groupby(segment.to_numpy()).mean().reindex(SEGMENTS)  # in standard deviations from the average member
fig, ax = plt.subplots(figsize=(11.6, 3.3))
image = ax.imshow(centres.to_numpy(), cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
ax.set_xticks(range(len(short_names)), short_names, rotation=55, ha="right", fontsize=8), ax.set_yticks(
    range(5), SEGMENTS
), ax.grid(False)
fig.colorbar(image, ax=ax, pad=0.01, label="standard deviations from the average")
ax.set_title("What each segment does more (red) or less (blue) than the average member")
plt.show()
by_segment_raw = table.groupby(segment.to_numpy())
over_index = (by_segment_raw[dept_columns].mean() / table[dept_columns].mean()).reindex(SEGMENTS)
readable = pd.DataFrame(
    {
        "members": by_segment_raw.size(),
        "visits in 9 months": by_segment_raw["visits"].mean().round(1),
        "typical spend": by_segment_raw["spend"].median().map(usd),
        "typical order": by_segment_raw["aov"].median().map(usd),
        "units per product": by_segment_raw["units_per_line"].mean().round(1),
        "on promotion": by_segment_raw["promo_share"].mean().map("{:.0%}".format),
        "premium ranges": by_segment_raw["premium_share"].mean().map("{:.0%}".format),
        "at weekends": by_segment_raw["weekend_share"].mean().map("{:.0%}".format),
        "before noon": by_segment_raw["morning_share"].mean().map("{:.0%}".format),
    }
).reindex(SEGMENTS)
readable["buys far more than average"] = [
    ", ".join(f"{c.replace('share: ', '')} (x{over_index.loc[s, c]:.1f})" for c in over_index.loc[s].nlargest(2).index)
    for s in SEGMENTS
]
guide(readable.rename_axis("segment").reset_index())
explain(
    "The profile of each segment",
    why="k-means returns five numbered groups and 23 averages for each. The heat map puts those averages on one scale (how far each segment "
    "sits from the average member, column by column), which is what makes a segment readable at a glance and gives it a name. "
    "The table says the same in the units a manager uses.",
    good="each segment has a few strong colours that tell a coherent story, and the stories differ.",
    bad="five pale rows (no real differences), or segments that differ only in how much they spend.",
    here=f"Small business is the loudest row: {readable.loc['Small business', 'units per product']} units of each product against about {readable.loc['Family stock-up', 'units per product']} for families, "
    f"{readable.loc['Small business', 'before noon']} of visits before noon, and {readable.loc['Small business', 'buys far more than average']}. Premium members spend {readable.loc['Premium food and wine', 'premium ranges']} "
    f"on premium ranges and buy {readable.loc['Premium food and wine', 'buys far more than average']}. Deal seekers put {readable.loc['Deal seeker', 'on promotion']} of their spend on promoted products, "
    f"the others {by_segment_raw['promo_share'].mean().drop('Deal seeker').max():.0%} or less. Families shop at weekends ({readable.loc['Family stock-up', 'at weekends']}) and fill up on {readable.loc['Family stock-up', 'buys far more than average']}. "
    f"Occasional members are defined by absence: {readable.loc['Occasional', 'visits in 9 months']} visits in nine months and no strong taste. None of these differences is about spend alone, which is what the RFM grid could not see.",
    plain="each group has a recognisable way of shopping: the caterer on a weekday morning, the weekend family, the promotion hunter, the wine-and-deli buyer, and the member who hardly comes.",
)

# %%
separates = pd.Series(
    {
        c: groups.eta_squared({s: prepared.loc[(segment == s).to_numpy(), c].to_numpy() for s in SEGMENTS})[0]
        for c in short_names
    }
).sort_values(ascending=False)
raw_columns = table[F.MODEL].rename(columns=lambda c: c.replace("share: ", "share of "))
tree_fidelity = {
    depth: float(
        cross_val_score(
            DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200, random_state=SEED), raw_columns, segment, cv=5
        ).mean()
    )
    for depth in (2, 3, 4, 6)
}
sketch = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=SEED).fit(raw_columns, segment)
fig, ax = plt.subplots(figsize=(8.6, 3.6))
top = separates.head(12)[::-1]
ax.barh(top.index, top.to_numpy(), color=BLUE)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.tick_params(axis="y", labelsize=8.5)
ax.set_title("Share of each column's variation that lies between the segments (eta squared)")
plt.show()
print(export_text(sketch, feature_names=list(raw_columns.columns), decimals=2))
used = sorted({raw_columns.columns[i] for i in sketch.tree_.feature if i >= 0})
explain(
    "Which columns make the segments, and a small tree that describes them",
    why="two questions a business asks of any segmentation. Which few things should I look at? The eta squared of chapter 5 answers it column by "
    "column: the share of a column's variation explained by the segments. And can I place a member without a computer? A small decision tree "
    "trained to imitate the segmentation gives a handful of yes/no questions; its fidelity is the share of members it places as k-means does.",
    good="a few columns carry most of the separation, and a tree of three questions reproduces most of the labels.",
    bad="taking the tree for the model. It is a sketch of it, as faithful as its fidelity says and no more.",
    here=f"the segments explain {separates.iloc[0]:.0%} of the variation in {separates.index[0]}, {separates.iloc[1]:.0%} in {separates.index[1]} and {separates.iloc[2]:.0%} in {separates.index[2]}; "
    f"at the other end, {separates.index[-1]} ({separates.iloc[-1]:.1%}) plays no part. The tree printed above asks at most three questions, about {', '.join(used)}, and agrees with k-means on "
    f"{tree_fidelity[3]:.0%} of members ({tree_fidelity[2]:.0%} with two questions, {tree_fidelity[4]:.0%} with four, {tree_fidelity[6]:.0%} with six). That is enough to explain the segments in a meeting and "
    "not enough to replace the model: a segment is a combination of many small tendencies, and a few cut-offs on single columns cannot reproduce it.",
    plain="a few things tell the groups apart: how many units, how much on promotion, how much on premium ranges. Three yes/no questions place seven members in ten; the rest need the full calculation.",
)

# %%
to_centres = final.transform(Z)  # distance of every member to each of the five centres
two_nearest = np.sort(to_centres, axis=1)[:, :2]
clarity = (
    1 - two_nearest[:, 0] / two_nearest[:, 1]
)  # 0 = exactly between two centres; towards 1 = sitting on its own centre
fifths = pd.Series(pd.qcut(clarity, 5, labels=["least clear fifth", "second", "third", "fourth", "clearest fifth"]))
by_clarity = pd.DataFrame(
    {
        "placed in the right kind": pd.Series(right).groupby(fifths.to_numpy()).mean(),
        "came once or twice": pd.Series((table["visits"] <= 2).to_numpy()).groupby(fifths.to_numpy()).mean(),
        "clarity, from": pd.Series(clarity).groupby(fifths.to_numpy()).min(),
    }
).reindex(list(fifths.cat.categories))
UNSURE = (fifths == "least clear fifth").to_numpy()
second_choice = np.array([label_name[i] for i in np.argsort(to_centres, axis=1)[:, 1]])
examples = [int(np.argmax(clarity)), int(np.argsort(clarity)[len(clarity) // 2]), int(np.argmin(clarity))]
example_cards = pd.DataFrame(
    {
        "visits": table["visits"].to_numpy()[examples],
        "segment": segment.to_numpy()[examples],
        "second nearest": second_choice[examples],
        "clarity": clarity[examples].round(2),
        "true kind (simulator)": truth["segment"].to_numpy()[examples],
    },
    index=["the clearest member", "a member in the middle", "the least clear member"],
)
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3))
for ax, column, title in (
    (axes[0], "placed in the right kind", "Placed in the right kind"),
    (axes[1], "came once or twice", "Members who came once or twice"),
):
    ax.bar(range(5), by_clarity[column], color=[ORANGE] + [BLUE] * 4)
    for i, v in enumerate(by_clarity[column]):
        ax.text(i, v + 0.015, f"{v:.0%}", ha="center", fontsize=9)
    ax.set_xticks(range(5), by_clarity.index, fontsize=8), ax.set_ylim(0, 1.1), ax.yaxis.set_major_formatter(
        lambda v, _: f"{v:.0%}"
    ), ax.set_title(title)
plt.show()
guide(example_cards.rename_axis("example").reset_index())
explain(
    "How sure is a label? One member at a time",
    why="the profiles describe segments; this describes one member. k-means gives a label and nothing else, but the distances it computed say "
    "more: a member sitting on its centre is a clear case, a member halfway between two centres could be either. The clarity used here is "
    "1 minus the ratio of the distance to the nearest centre over the distance to the second nearest. It needs no truth, so it can travel with the label into the CRM.",
    good="clarity tracks correctness: the clear labels are nearly always right, and the errors pile up among the unclear ones.",
    bad="a confidence that does not separate right from wrong, or sending a sharply targeted offer to members whose label is a coin toss.",
    here=f"in the clearest fifth {by_clarity['placed in the right kind'].iloc[-1]:.1%} of members are in their true kind; in the least clear fifth, {by_clarity['placed in the right kind'].iloc[0]:.0%}. "
    f"And {by_clarity['came once or twice'].iloc[0]:.0%} of that least clear fifth came only once or twice, against {by_clarity['came once or twice'].iloc[-1]:.0%} of the clearest: unclear means little history, "
    "as chapter 8 suggested. The three example members show what a label with its second choice and its clarity looks like. Chapter 10 tests whether the unclear fifth should get the tailored offer at all.",
    plain="some members are obviously one kind; others sit on the fence, mostly because the club has seen them once. The label now says which is which.",
)

# %% [markdown]
# ## 10 · From segments and rules to money
#
# Agreement with the truth is not what the club is paid in. This chapter converts both results into gross margin:
# what sending each segment its own offer is worth, how many segments are worth running, what a realistic trial would
# deliver, and what the rules add at the checkout. Every figure states its assumptions and is followed by a sensitivity check.

# %%
chapter("10 · From segments and rules to money")
kpi = V.kpis(table, after, segment.to_numpy()).reindex(SEGMENTS)
lifetime = V.clv(
    kpi["gross margin per member per month"], kpi["came back next quarter"]
)  # three years, 10% a year discount
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
pos = np.arange(5)
for offset, column, colour in (
    (-0.27, "share of members", GREY),
    (0, "share of revenue", BLUE),
    (0.27, "share of gross margin", GREEN),
):
    values = kpi["gross margin"] / kpi["gross margin"].sum() if column == "share of gross margin" else kpi[column]
    axes[0].bar(pos + offset, values, width=0.27, color=colour, label=column)
axes[0].set_xticks(pos, short, fontsize=9), axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[
    0
].legend(), axes[0].set_title("Who brings the revenue and the margin")
axes[1].bar(pos, lifetime.reindex(SEGMENTS), color=[COLOUR[s] for s in SEGMENTS])
for i, v in enumerate(lifetime.reindex(SEGMENTS)):
    axes[1].text(i, v, usd(v), ha="center", va="bottom", fontsize=9)
axes[1].set_xticks(pos, short, fontsize=8), axes[1].set_title("Lifetime value per member, three years")
plt.show()
kpi_table = pd.DataFrame(
    {
        "members": kpi["members"].map("{:,}".format),
        "revenue": kpi["revenue"].map(usd),
        "AOV": kpi["AOV"].map(usd),
        "visits per month": kpi["visits per member per month"].round(2),
        "come back next quarter": kpi["came back next quarter"].map("{:.0%}".format),
        "gross margin": kpi["gross margin"].map(usd),
        "margin rate": kpi["margin rate"].map("{:.1%}".format),
        "CLV, 3 years": lifetime.reindex(SEGMENTS).map(usd),
    }
)
guide(kpi_table.rename_axis("segment").reset_index())
business_share, premium_rate = (
    kpi.loc["Small business", "share of revenue"],
    kpi.loc["Premium food and wine", "margin rate"],
)
explain(
    "The sales KPIs and the lifetime value of each segment",
    why="the KPIs of chapter 4 described the club as one customer. Split by segment they say where the revenue comes from, where the margin "
    "comes from (not the same place), and what a member of each kind is worth over time. Lifetime value (CLV) here is the gross margin a member "
    "brings each month, summed over three years, each month weighted by the chance that the member is still coming and discounted at 10% a year.",
    good="knowing which segments carry the margin before deciding where to spend the marketing budget.",
    bad="ranking segments by revenue: the biggest buyers can be the least profitable per dollar.",
    here=f"small businesses are {kpi.loc['Small business', 'share of members']:.0%} of members and {business_share:.0%} of revenue, at a margin rate of {kpi.loc['Small business', 'margin rate']:.1%}. "
    f"Premium members keep {premium_rate:.1%} of what they spend as margin, the highest, and deal seekers {kpi.loc['Deal seeker', 'margin rate']:.1%}, the lowest: a dollar sold to a premium member "
    f"leaves {premium_rate / kpi.loc['Deal seeker', 'margin rate']:.1f} times the margin. Over three years a small business is worth {usd(lifetime['Small business'])}, a family {usd(lifetime['Family stock-up'])} "
    f"and an occasional member {usd(lifetime['Occasional'])}. One simplification: a member who does not come in the next quarter is counted as gone, which is harsh on occasional members "
    f"(only {kpi.loc['Occasional', 'came back next quarter']:.0%} come back within a quarter, and some of the rest are simply between two visits).",
    plain="one small group brings a large part of the sales at thin margins, another brings the best margins, and a quarter of the members are worth very little. That is where the budget should and should not go.",
    topics=["CLV by segment"],
)

# %%
effect = sim.expected_effect(club.truth)[
    table.index.to_numpy()
]  # member x offer: the simulator's truth, used only to value a plan
NEW, ONE = "New segments (k-means)", "One offer for everyone"
told = cross_val_predict(LogisticRegression(max_iter=2_000), Z, y, cv=5)
plans = {
    ONE: np.zeros(len(table), dtype=int),
    "Membership card (3 groups)": attributes["membership"].to_numpy(),
    RFM: group.to_numpy(),
    NEW: segment.to_numpy(),
    "Ceiling: a model told the truth": told,
    "Perfect knowledge of the kinds": truth["segment"].to_numpy(),
}
earned = {name: V.plan_value(labels, effect) for name, labels in plans.items()}  # every group gets its best offer
money = pd.DataFrame(
    {
        "groups": [len(set(labels)) for labels in plans.values()],
        "offers sent": [
            ", ".join(sorted({OFFERS[o] for o in V.best_offers(labels, effect).values()})) for labels in plans.values()
        ],
        "extra margin": [float(e.sum()) for e in earned.values()],
    },
    index=list(plans),
)
money["cost of running the groups"] = money["groups"] * sim.COST_PER_SEGMENT
money["net"] = money["extra margin"] - money["cost of running the groups"]
total_gap = lambda a, b: float((a - b).sum())  # noqa: E731
lead_rfm = money.loc[NEW, "extra margin"] - money.loc[RFM, "extra margin"]
lead_rfm_lo, lead_rfm_hi, _ = stats.bootstrap_ci(total_gap, earned[NEW], earned[RFM], n_boot=2_000, seed=SEED)
lead_card = money.loc[NEW, "net"] - money.loc["Membership card (3 groups)", "net"]
lead_card_gross = money.loc[NEW, "extra margin"] - money.loc["Membership card (3 groups)", "extra margin"]
card_lo, card_hi, _ = stats.bootstrap_ci(
    total_gap, earned[NEW], earned["Membership card (3 groups)"], n_boot=2_000, seed=SEED
)
fig, ax = plt.subplots(figsize=(9.2, 3.4))
shown_plans = list(plans)[::-1]
ax.barh(shown_plans, money.loc[shown_plans, "net"], color=[GREEN, GREEN, BLUE, ORANGE, GREY, GREY])
for i, v in enumerate(money.loc[shown_plans, "net"]):
    ax.text(v, i, " " + usd(v), va="center", fontsize=9)
ax.set_xlim(0, money["net"].max() * 1.16), ax.xaxis.set_major_formatter(lambda v, _: f"${v / 1000:,.0f}K")
ax.set_title("Extra gross margin per quarter, net of the cost of running the groups")
plt.show()
guide(
    money.assign(**{c: money[c].map(usd) for c in ("extra margin", "cost of running the groups", "net")})
    .rename_axis("plan")
    .reset_index()
)
explain(
    "What sending each segment its own offer is worth",
    why="this is the step from a clustering score to a business number. A plan is a grouping of members plus one offer per group. Its value is "
    "what the members add to the margin when they receive that offer, which the simulator knows for every member and every offer. "
    "A grouping that mixes kinds of member has to give them all the same offer, which fits some and misses the others: that is how a low ARI turns into lost margin. "
    f"Each group costs {usd(sim.COST_PER_SEGMENT)} a quarter to run. For now each group is assumed to get its best offer, as a large trial would find; the next cells remove that assumption.",
    good="the new plan earns more than what is done today by an amount whose interval excludes zero, and sits close to what perfect knowledge would earn.",
    bad="a better ARI that changes no offer, and so earns nothing.",
    here=f"the same offer for everyone ({money.loc[ONE, 'offers sent']}) adds {usd(money.loc[ONE, 'net'])} net. The RFM grid, with five groups, adds {usd(money.loc[RFM, 'net'])}: it sends "
    f"{len(money.loc[RFM, 'offers sent'].split(', '))} different offers, because its groups hold much the same mix of kinds, and after paying for five groups it is "
    f"{'behind' if money.loc[RFM, 'net'] < money.loc[ONE, 'net'] else 'barely ahead of'} sending one offer to all. "
    f"The kind of card, a rule that costs nothing to build, adds {usd(money.loc['Membership card (3 groups)', 'net'])}. The new segments add {usd(money.loc[NEW, 'net'])}. Before the cost of running the groups, that is "
    f"{usd(lead_rfm)} more than the grid (95% interval {usd(lead_rfm_lo)} to {usd(lead_rfm_hi)}) and {usd(lead_card_gross)} more than the card rule ({usd(card_lo)} to {usd(card_hi)}); "
    f"after it, {usd(money.loc[NEW, 'net'] - money.loc[RFM, 'net'])} and {usd(lead_card)}. Perfect knowledge of the kinds would add {usd(money.loc['Perfect knowledge of the kinds', 'net'])}, "
    f"so the segments capture {money.loc[NEW, 'extra margin'] / money.loc['Perfect knowledge of the kinds', 'extra margin']:.0%} of what there is to capture.",
    plain="treating members by what kind of shopper they are roughly doubles what the offers earn. Today's grid earns almost nothing extra, because its groups mix all kinds of shopper.",
)

# %%
by_k = []
for k in range(2, 10):
    labels_k = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)
    offers_k = V.best_offers(labels_k, effect)
    by_k.append(
        {
            "k": k,
            "different offers sent": len(set(offers_k.values())),
            "extra margin": float(V.plan_value(labels_k, effect, offers_k).sum()),
        }
    )
by_k = pd.DataFrame(by_k).set_index("k")
by_k["net of running k groups"] = by_k["extra margin"] - by_k.index * sim.COST_PER_SEGMENT
best_k = int(by_k["net of running k groups"].idxmax())
fig, ax = plt.subplots(figsize=(7.6, 3.3))
ax.plot(by_k.index, by_k["extra margin"], marker="o", ms=4, color=GREY, label="extra margin")
ax.plot(
    by_k.index, by_k["net of running k groups"], marker="o", ms=4, color=BLUE, label="net of the cost of running k groups"
)
ax.plot(best_k, by_k.loc[best_k, "net of running k groups"], "o", ms=11, mfc="none", mec=ORANGE, mew=2)
ax.yaxis.set_major_formatter(lambda v, _: f"${v / 1000:,.0f}K"), ax.set_xlabel(
    "number of segments k"
), ax.legend(), ax.set_title("What k segments earn per quarter")
plt.show()
guide(by_k.assign(**{c: by_k[c].map(usd) for c in ("extra margin", "net of running k groups")}).reset_index())
explain(
    "How many segments, settled with money",
    why="chapter 7 left the number of groups open: the elbow said one thing and three indices another. A business can settle it differently. "
    "Each extra segment is worth having only if it lets some members get a better offer, and it costs a campaign to run. The right number is where the net stops growing.",
    good="a clear peak, at a number the organisation can actually run.",
    bad="choosing k by an index and discovering that two of the segments receive the same offer.",
    here=f"with two segments the plan earns {usd(by_k.loc[2, 'net of running k groups'])} net and with {best_k} it peaks at {usd(by_k.loc[best_k, 'net of running k groups'])}. "
    f"Beyond that the extra groups do not change who gets which offer ({by_k.loc[9, 'different offers sent']} different offers are sent at k = 9) and only add cost: "
    f"{usd(by_k.loc[9, 'net of running k groups'])} at nine. The silhouette, Davies-Bouldin and Calinski-Harabasz all preferred {says['silhouette']} groups, "
    f"which would have earned {usd(by_k.loc[says['silhouette'], 'net of running k groups'])}: {usd(by_k.loc[best_k, 'net of running k groups'] - by_k.loc[says['silhouette'], 'net of running k groups'])} a quarter less. "
    f"The money agrees with the simulator's truth ({len(SEGMENTS)} kinds) and with the elbow.",
    plain="add segments while each new one lets you treat some members better; stop when a new one costs more than it brings. Here that is five.",
)

# %%
next_margin = after["next_margin"].to_numpy()
member_ids = table.index.to_numpy()
labels_now = segment.to_numpy()
usual = (table["gross_margin"] / 3).to_numpy()  # each member's own margin per quarter during the window
calm = ~odd  # everyone except the 18 accounts that chapter 7's density screen left outside the crowd
ideal = V.best_offers(labels_now, effect)
designs = {
    "every member can be drawn": (np.ones(len(table), dtype=bool), None),
    "the same, measuring the change against each member's own past margin": (np.ones(len(table), dtype=bool), usual),
    "the outlier accounts are kept out of the trial": (calm, None),
}
repeats = []
for design, per_arm in [(d, 250) for d in designs] + [
    ("the outlier accounts are kept out of the trial", 100),
    ("the outlier accounts are kept out of the trial", 500),
]:
    rows, past = designs[design]
    for seed in range(40):
        _, picks, _ = V.run_trial(
            labels_now[rows],
            club.truth,
            member_ids[rows],
            next_margin[rows],
            per_arm=per_arm,
            seed=SEED + 1 + seed,
            usual=None if past is None else past[rows],
        )
        repeats.append(
            {
                "design of the trial": design,
                "members per offer and segment": per_arm,
                "value": float(V.plan_value(labels_now, effect, picks).sum()),
                "all five right": picks == ideal,
                "small business right": picks["Small business"] == ideal["Small business"],
            }
        )
trials = (
    pd.DataFrame(repeats)
    .groupby(["design of the trial", "members per offer and segment"], sort=False)
    .agg(
        **{
            "average value of the plan": ("value", "mean"),
            "worst of 40 trials": ("value", "min"),
            "picks all five offers right": ("all five right", "mean"),
            "right offer for small business": ("small business right", "mean"),
        }
    )
)
naive, own_past, careful = (trials.loc[(d, 250)] for d in designs)
trial, picked, in_trial = V.run_trial(
    labels_now[calm], club.truth, member_ids[calm], next_margin[calm], per_arm=250, seed=SEED
)  # one trial, as it would be reported
measured = trial.pivot(index="group", columns="offer", values="measured lift").reindex(index=SEGMENTS, columns=OFFERS)
margin_of_error = (
    trial.pivot(index="group", columns="offer", values="standard error").reindex(index=SEGMENTS, columns=OFFERS) * 1.96
)
with_trial = float(V.plan_value(labels_now, effect, picked).sum())
fig, ax = plt.subplots(figsize=(9.4, 3.3))
image = ax.imshow(measured.to_numpy(), cmap="RdBu_r", vmin=-25, vmax=25, aspect="auto")
for i, s in enumerate(SEGMENTS):
    for j, o in enumerate(OFFERS):
        mark = " ◄" if picked[s] == j else ""
        ax.text(
            j,
            i,
            f"{measured.to_numpy()[i, j]:+.0f} ±{margin_of_error.to_numpy()[i, j]:.0f}{mark}",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold" if ideal[s] == j else "normal",
        )
ax.set_xticks(range(5), OFFERS, fontsize=8.5), ax.set_yticks(range(5), SEGMENTS), ax.grid(False)
ax.set_title("One trial: measured extra margin per member, $ (◄ = offer picked, bold = truly the best)")
plt.show()
guide(
    trials.assign(
        **{c: trials[c].map(usd) for c in ("average value of the plan", "worst of 40 trials")},
        **{c: trials[c].map("{:.0%}".format) for c in ("picks all five offers right", "right offer for small business")},
    ).reset_index()
)
wrong = [s for s in SEGMENTS if picked[s] != ideal[s]]
perfect_testing = float(money.loc[NEW, "extra margin"])
explain(
    "A trial, because nobody hands over the response table",
    why="the previous figures assumed the club knows the best offer for each segment. It does not: it has to find out, by sending each offer to "
    "a random sample of each segment, holding a sample back as control, and comparing next-quarter margin. Margin varies enormously from member to "
    "member, so the measured lifts are noisy, and a noisy trial can pick the wrong offer. This cell runs the trial as the club would, 40 times per design, to see how often it goes wrong and what that costs.",
    good="the best offer stands out from the noise in every segment that matters, and the plan built on the trial keeps most of the value of perfect testing.",
    bad="a few extreme accounts landing in one arm and deciding the result, or no control group, so the offer is credited with what members would have bought anyway.",
    here=f"with 250 members per offer and segment (7,500 members, a sixth of them as control) and everybody eligible, the trial picks the right offer for small business only "
    f"{naive['right offer for small business']:.0%} of the time, and the plan is worth {usd(naive['average value of the plan'])} on average against {usd(perfect_testing)} with perfect testing; the worst of 40 trials, "
    f"{usd(naive['worst of 40 trials'])}. The cause is a dozen resellers whose margin swings by thousands of dollars from one quarter to the next: whichever arm draws two of them wins or loses the comparison. "
    f"Measuring each member's change against their own past margin helps ({usd(own_past['average value of the plan'])}). Keeping the {int(odd.sum())} outlier accounts out of the trial, the ones the density screen "
    f"of chapter 7 flagged, helps far more: the small-business pick is right {careful['right offer for small business']:.0%} of the time and the plan is worth {usd(careful['average value of the plan'])}, "
    f"{careful['average value of the plan'] / perfect_testing:.0%} of perfect testing (worst trial {usd(careful['worst of 40 trials'])}). The remaining misses are in segments where the best and second-best offers are a dollar or two apart. "
    f"The chart is one such trial: {'all five picks are right' if not wrong else 'the pick is wrong for ' + ', '.join(w.lower() for w in wrong) + ', where little is at stake'}, and it is worth {usd(with_trial)}.",
    plain="the club has to test which offer suits which group. A handful of giant accounts can wreck that test, so they are left out and handled one by one. Done that way, the test finds nearly all the value.",
)

# %%
share = has.mean(0)  # how common each product is on the receipts of the window
ranking = np.argsort(-share)
true_kind_next = hidden.loc[receipts_next["member_id"], "segment"].to_numpy()
chance = V.true_uptake(
    has_next, true_kind_next, products, share
)  # the simulator's truth: receipt x product, chance of adding it if suggested
gain = (
    lambda suggestion: chance[np.arange(len(suggestion)), suggestion] * unit_margin[suggestion]
)  # noqa: E731  expected margin per receipt
kept = rules[adds & (rules["lift"] > 1.5)].copy()  # rules that passed chapter 8: not redundant, and more than chance
kept["confidence x margin"] = kept["confidence"] * unit_margin[kept["b"].to_numpy()]
best_seller = V.suggest_popular(has_next, ranking)
suggestions = {
    "Best seller (today)": best_seller,
    "Rule with the most support": V.suggest_by_rules(has_next, kept, "support", ranking),
    "Rule with the highest lift": V.suggest_by_rules(has_next, kept, "lift", ranking),
    "Rule with the highest confidence": V.suggest_by_rules(has_next, kept, "confidence", ranking),
    "Rule with the highest confidence x margin": V.suggest_by_rules(has_next, kept, "confidence x margin", ranking),
    "Perfect knowledge": (chance * unit_margin).argmax(1),
}
per_receipt = {name: gain(s) for name, s in suggestions.items()}
receipts_a_year = lines.loc[lines["member_id"].isin(members["member_id"]) & (lines["quantity"] > 0), "basket_id"].nunique()
checkout = pd.DataFrame(
    {
        "margin added per 1,000 receipts": [float(v.mean() * 1_000) for v in per_receipt.values()],
        "receipts where a rule applies": [
            float(np.mean(s != best_seller)) if "Rule" in name else np.nan for name, s in suggestions.items()
        ],
        "suggestions accepted": [float(chance[np.arange(len(s)), s].mean()) for s in suggestions.values()],
    },
    index=list(suggestions),
)
checkout["per year"] = checkout["margin added per 1,000 receipts"] * receipts_a_year / 1_000
BEST_RULE = checkout.drop(index=["Best seller (today)", "Perfect knowledge"])["margin added per 1,000 receipts"].idxmax()
per_thousand = lambda a, b: float((a - b).mean() * 1_000)  # noqa: E731
slot_gain = per_thousand(per_receipt[BEST_RULE], per_receipt["Best seller (today)"])
slot_lo, slot_hi, _ = stats.bootstrap_ci(
    per_thousand, per_receipt[BEST_RULE], per_receipt["Best seller (today)"], n_boot=1_000, seed=SEED
)
fig, ax = plt.subplots(figsize=(9.2, 3.2))
shown_policies = list(suggestions)[::-1]
ax.barh(
    shown_policies,
    checkout.loc[shown_policies, "margin added per 1,000 receipts"],
    color=[GREEN] + [BLUE if p == BEST_RULE else GREY for p in shown_policies[1:-1]] + [ORANGE],
)
for i, v in enumerate(checkout.loc[shown_policies, "margin added per 1,000 receipts"]):
    ax.text(v, i, f" ${v:,.0f}", va="center", fontsize=9)
ax.set_xlim(0, checkout["margin added per 1,000 receipts"].max() * 1.12), ax.tick_params(axis="y", labelsize=8.5)
ax.set_title("One suggestion at the checkout: gross margin added per 1,000 receipts (months 10-12)")
plt.show()
guide(
    checkout.assign(
        **{
            "margin added per 1,000 receipts": checkout["margin added per 1,000 receipts"].map(usd),
            "per year": checkout["per year"].map(usd),
            "receipts where a rule applies": checkout["receipts where a rule applies"].map(
                lambda v: "" if np.isnan(v) else f"{v:.0%}"
            ),
            "suggestions accepted": checkout["suggestions accepted"].map("{:.1%}".format),
        }
    )
    .rename_axis("what is suggested")
    .reset_index()
)
explain(
    "The checkout slot: which rule to act on",
    why="a rule is worth something only if acting on it changes what people buy. The decision here is one suggestion per receipt. The rules were "
    "mined on months 1 to 9; they are judged on the receipts of months 10 to 12, which they never saw. The value of a suggestion is the chance "
    "that the member adds the product, which the simulator knows, times the margin of the product. Today the slot shows the best seller the basket lacks.",
    good="the rule-based suggestion beats the best seller on receipts it has not seen, with an interval that excludes zero.",
    bad="ranking rules by support (it recommends what everybody buys anyway), or by lift alone (it favours rare, cheap pairs and ignores margin).",
    here=f"the best seller adds {usd(checkout.loc['Best seller (today)', 'margin added per 1,000 receipts'])} per 1,000 receipts: people do accept milk, at a low rate and a low margin. Rules ranked by support add "
    f"{usd(checkout.loc['Rule with the most support', 'margin added per 1,000 receipts'])}, by lift {usd(checkout.loc['Rule with the highest lift', 'margin added per 1,000 receipts'])}, by confidence "
    f"{usd(checkout.loc['Rule with the highest confidence', 'margin added per 1,000 receipts'])}, and by confidence times margin {usd(checkout.loc['Rule with the highest confidence x margin', 'margin added per 1,000 receipts'])}. "
    f"The best of them is {BEST_RULE.lower()}: {usd(slot_gain)} more than today per 1,000 receipts (95% interval {usd(slot_lo)} to {usd(slot_hi)}), about {usd(slot_gain * receipts_a_year / 1_000)} a year. "
    f"A rule applies on {checkout.loc[BEST_RULE, 'receipts where a rule applies']:.0%} of receipts; the others still get the best seller. Perfect knowledge would reach "
    f"{usd(checkout.loc['Perfect knowledge', 'margin added per 1,000 receipts'])}. One reason for the gap is direction: counts of what is bought together cannot tell that the nappies bring the wipes and not the reverse, "
    "and a suggestion in the wrong direction is wasted. Only a trial can tell.",
    plain="suggesting what goes with what is in the basket beats suggesting the most popular product, as long as the rule is chosen for how often it is right and how much the product earns.",
)

# %%
offer_of = pd.Series(segment.to_numpy()).map(ideal).to_numpy()
general = V.best_offers(np.zeros(len(table), dtype=int), effect)[0]
cautious = float(
    effect[np.arange(len(table)), np.where(UNSURE, general, offer_of)].sum()
)  # the unclear fifth gets the general offer
gross_new, gross_rfm = money.loc[NEW, "extra margin"], money.loc[RFM, "extra margin"]
sensitivity = pd.DataFrame(
    [
        ("as assumed", usd(gross_new - 5 * sim.COST_PER_SEGMENT), usd(gross_rfm - 5 * sim.COST_PER_SEGMENT), str(best_k)),
        (
            "running a group costs twice as much ($12,000)",
            usd(gross_new - 5 * 12_000),
            usd(gross_rfm - 5 * 12_000),
            str(int((by_k["extra margin"] - by_k.index * 12_000).idxmax())),
        ),
        (
            "running a group costs half ($3,000)",
            usd(gross_new - 5 * 3_000),
            usd(gross_rfm - 5 * 3_000),
            str(int((by_k["extra margin"] - by_k.index * 3_000).idxmax())),
        ),
        (
            "members respond half as much to every offer",
            usd(gross_new / 2 - 5 * sim.COST_PER_SEGMENT),
            usd(gross_rfm / 2 - 5 * sim.COST_PER_SEGMENT),
            str(int((by_k["extra margin"] / 2 - by_k.index * sim.COST_PER_SEGMENT).idxmax())),
        ),
        (
            "offers chosen by a trial of 250 per arm, outlier accounts kept out (average of 40)",
            usd(careful["average value of the plan"] - 5 * sim.COST_PER_SEGMENT),
            "",
            "",
        ),
        (
            "the same trial with every member eligible (average of 40)",
            usd(naive["average value of the plan"] - 5 * sim.COST_PER_SEGMENT),
            "",
            "",
        ),
        ("the unclear fifth gets the general offer instead", usd(cautious - 5 * sim.COST_PER_SEGMENT), "", ""),
    ],
    columns=["scenario", "new segments, net per quarter", "RFM grid, net per quarter", "best number of segments"],
)
guide(sensitivity)
half_rate_gain = slot_gain / 2
explain(
    "Sensitivity: what the conclusions depend on",
    why="every dollar figure above rests on assumptions: what a group costs to run, how strongly members respond, how the offers are chosen. "
    "A conclusion that flips when an assumption moves is not a conclusion. The table moves them one at a time.",
    good="the ranking of the plans survives every scenario; only the size of the gain changes.",
    bad="a recommendation that holds for one value of an assumption nobody has measured.",
    here=f"the new segments stay far ahead of the grid in every scenario, and five remains the best number unless members respond half as much, where the answer is "
    f"{sensitivity['best number of segments'].iloc[3]}. Choosing offers with a well-designed trial costs {usd(gross_new - careful['average value of the plan'])} of the value on average; with a careless one, "
    f"{usd(gross_new - naive['average value of the plan'])}, which is the largest swing in the table and has nothing to do with the segmentation. "
    f"Sending the general offer to the unclear fifth {'loses' if cautious < gross_new else 'gains'} {usd(abs(gross_new - cautious))}: even an unsure label is right more often than not "
    f"({by_clarity['placed in the right kind'].iloc[0]:.0%}), so acting on it beats ignoring it. For the checkout, if members accepted suggestions half as often as the simulator assumes, every figure would halve "
    f"and the lead over the best seller would be {usd(half_rate_gain)} per 1,000 receipts: smaller, same sign. The one assumption no table can test is whether real members respond like simulated ones; "
    "that needs the trial, on real members.",
    plain="change the costs, halve the response, pick the offers with a noisy test: the new segments still win. What changes is by how much.",
)
# %% [markdown]
# ## 11 · Risks, limits and what it takes to run this
#
# A segmentation is fitted once and used for months, while members change. This chapter checks what happens to the
# frozen model when habits shift, lists what has to be watched, and states what the project does not show.

# %%
chapter("11 · Risks, limits and what it takes to run this")


def later_sample(shift: float) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """A later year of 6,000 members, labelled by the frozen pipeline and centres. `shift` = share of families who turned to deal hunting."""
    later = sim.simulate(seed=SEED + 1, n_members=6_000, shift=shift)
    bought, sent_back, _ = F.clean(later.lines, later.products)
    features = F.member_table(bought, sent_back, later.products)
    labels = pd.Series(final.predict(prep.transform(features)), index=features.index).map(label_name)
    return features, labels, later.truth.set_index("member_id").loc[features.index]


psi = lambda before, now: float(((now - before) * np.log(now / before)).sum())  # noqa: E731  population stability index
shares_now = segment.value_counts(normalize=True).reindex(SEGMENTS)
_, same_labels, _ = later_sample(0.0)
_, moved_labels, moved_truth = later_sample(0.2)
shares_same = same_labels.value_counts(normalize=True).reindex(SEGMENTS)
shares_moved = moved_labels.value_counts(normalize=True).reindex(SEGMENTS)
changed = ((moved_truth["segment"] == "Family stock-up") & (moved_truth["shows"] == "Deal seeker")).to_numpy()
followed = float((moved_labels[changed] == "Deal seeker").mean())
steady = ((moved_truth["segment"] == "Family stock-up") & (moved_truth["shows"] == "Family stock-up")).to_numpy()
mix_test = lambda labels: stats.chi2_independence(
    pd.DataFrame({"this year": segment.value_counts().reindex(SEGMENTS), "later": labels.value_counts().reindex(SEGMENTS)})
)  # noqa: E731
same_test, moved_test = mix_test(same_labels), mix_test(moved_labels)
t_start = time.time()
final.predict(prep.transform(table))
scoring_seconds = time.time() - t_start
fig, ax = plt.subplots(figsize=(8.8, 3.3))
pos = np.arange(5)
for offset, values, colour, label in (
    (-0.27, shares_now, GREY, "this year"),
    (0, shares_same, BLUE, f"a later sample, same habits (PSI {psi(shares_now, shares_same):.3f})"),
    (
        0.27,
        shares_moved,
        ORANGE,
        f"a later sample, 20% of families hunt for deals (PSI {psi(shares_now, shares_moved):.3f})",
    ),
):
    ax.bar(pos + offset, values, width=0.27, color=colour, label=label)
ax.set_xticks(pos, short), ax.set_ylim(0, 0.45), ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.legend(
    fontsize=8.5, loc="upper right"
)
ax.set_title("Share of members in each segment, as labelled by the frozen model")
plt.show()
explain(
    "Drift: when members change and the model does not",
    why="the pipeline and the five centres are fixed on the day they are fitted. Members are not: prices rise, a competitor opens, a family starts "
    "watching every dollar. A frozen model keeps labelling whoever it is shown, so the question is whether anyone notices that the mix of labels has moved. "
    "Two instruments are tried. The population stability index (PSI) is the usual one: under 0.1 'nothing has moved', 0.1 to 0.25 'look', above 0.25 'act'. "
    "The chi-square test of chapter 5 asks the same question with a p-value: is the later mix compatible with this year's?",
    good="a later sample with the same habits raises no alarm; a real change of habits raises one, in the right segments.",
    bad="scoring once and reusing the labels for a year, or trusting a rule-of-thumb threshold that was never checked against a change that matters.",
    here=f"two later samples of 6,000 members are labelled with the frozen model. With unchanged habits the mix barely moves: no share changes by more than {(shares_same - shares_now).abs().max() * 100:.1f} points, "
    f"PSI {psi(shares_now, shares_same):.3f}, chi-square p {stats.fmt_p(same_test.p)} (two samples are never identical, which is why the bar for the alarm is put at 0.01 and not at 0.05). "
    f"When the simulator turns 20% of the families into deal hunters, families go from {shares_same['Family stock-up']:.0%} to {shares_moved['Family stock-up']:.0%} of members and deal seekers from "
    f"{shares_same['Deal seeker']:.0%} to {shares_moved['Deal seeker']:.0%}. The PSI is {psi(shares_now, shares_moved):.3f}: far under 0.1, so the usual thresholds would have said 'nothing has moved' about a change that "
    f"sends the wrong offer to one family in five. The chi-square test catches it (p {stats.fmt_p(moved_test.p)}), and so does the plain rule 'a share moved by 3 points' "
    f"(against this year the largest move is {(shares_moved - shares_now).abs().max() * 100:.1f} points). So the alarm is set on the test and on the shares themselves, not on the PSI rule of thumb. "
    f"The model itself copes: it relabels {followed:.0%} of the families who changed as deal seekers, and {float((moved_labels[steady] == 'Deal seeker').mean()):.0%} of those who did not. It follows behaviour, provided members are re-scored, "
    f"and labelling all {len(table):,} members takes {scoring_seconds:.2f} seconds. What the frozen model cannot do is discover a sixth kind of member; that needs a refit.",
    plain="the model sorts people by what they do, so when people change, their label changes too, as long as someone re-runs it. The standard alarm for 'the mix has changed' stayed silent here; a plain statistical test did not.",
)

# %%
watch = pd.DataFrame(
    [
        (
            "mix of segments against the fitting quarter",
            "every quarter, after re-scoring",
            "chi-square p under 0.01, or any share moving by 3 points (the PSI thresholds are too coarse here)",
            "find who moved; if a new kind of member appears, refit and re-run the trial",
        ),
        (
            "share of members with an unclear label",
            "every quarter",
            f"above {UNSURE.mean() + 0.05:.0%} (it is {UNSURE.mean():.0%} by construction today)",
            "the centres no longer describe the members: refit",
        ),
        (
            "measured lift of each offer in each segment",
            "every campaign, against a control group",
            "interval includes zero twice in a row",
            "stop the offer for that segment; test another",
        ),
        (
            "accounts outside the crowd (density screen)",
            "every quarter",
            "any new one",
            "keep it out of trials; hand it to an account manager",
        ),
        ("lift of the promoted pairs", "every month", "below 1.5 for a quarter", "drop the pair from the checkout slot"),
        (
            "data flaws of chapter 4",
            "every load",
            "guest-card receipts, double scans or missing prices above their usual rate",
            "fix the feed before scoring",
        ),
    ],
    columns=["what to watch", "how often", "alarm", "what to do"],
)
guide(watch)
say(
    "**What this project does not show.** (1) The responses to offers and to suggestions are the simulator's. The method for valuing a plan is sound; the dollar figures are not a forecast for a real club. "
    "(2) Association rules describe what is bought together, not what a suggestion causes; the direction of a rule and its real uplift can only come from a trial with a control group. "
    f"(3) {few_visits:.0%} of members have one or two receipts, and their label is unsure by nature; more history is the only cure. "
    "(4) The segments use behaviour only. Age, household and address were left out on purpose: they have missing values that depend on the answer, and offers should not depend on them. "
    "That is also why the deal-seeker segment must not become a way to charge different members different prices for the same basket: the offers here add something, they do not take a discount away. "
    "(5) Five segments is the answer for this club at this cost per campaign; the number comes from the money, and it would change with either."
)

# %% [markdown]
# ## 12 · Glossary: every term, as it was used here
#
# Each term below was applied in this notebook. The last column says where.

# %%
chapter("12 · Glossary: every term, as it was used here")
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
# ## 13 · Decision and insights: what to do on Monday

# %%
chapter("13 · Decision and insights: what to do on Monday")
decisions = [
    f"**Assign offers by behaviour segment, not by the RFM grid.** Five segments found by k-means add {usd(money.loc[NEW, 'net'])} of gross margin a quarter, net of the cost of running them, against "
    f"{usd(money.loc[RFM, 'net'])} for the grid and {usd(money.loc[ONE, 'net'])} for one offer to everybody. Before costs the lead over the grid is {usd(lead_rfm)} (95% interval {usd(lead_rfm_lo)} to {usd(lead_rfm_hi)}).",
    f"**Keep the grid next to the segments.** It is still a little better at engagement (coming back next quarter: Cramér's V {old_new.loc['coming back in the next quarter', RFM]:.2f} against "
    f"{old_new.loc['coming back in the next quarter', 'new segments']:.2f}) and says nothing about what members want. A member's two labels together explain {spend_both:.0%} of next-quarter spend in ranks, "
    f"against {old_new.loc['spend in the next quarter', 'new segments']:.0%} for the segments and {old_new.loc['spend in the next quarter', RFM]:.0%} for the grid alone.",
    f"**Run five segments.** The net gain peaks at {best_k} ({usd(by_k.loc[best_k, 'net of running k groups'])}); the three internal indices preferred {says['silhouette']}, which would leave "
    f"{usd(by_k.loc[best_k, 'net of running k groups'] - by_k.loc[says['silhouette'], 'net of running k groups'])} a quarter on the table.",
    f"**Choose each segment's offer with a trial, and keep the {int(odd.sum())} outlier accounts out of it.** With everybody eligible the trial picks the right offer for small business {naive['right offer for small business']:.0%} of the time "
    f"and the plan is worth {usd(naive['average value of the plan'])}; without those accounts, {careful['right offer for small business']:.0%} and {usd(careful['average value of the plan'])}.",
    f"**Store the label with its second choice and its clarity.** In the clearest fifth {by_clarity['placed in the right kind'].iloc[-1]:.1%} of labels are right, in the least clear {by_clarity['placed in the right kind'].iloc[0]:.0%}. "
    f"Members with eight or more visits are placed right {by_history['placed in the right kind'].iloc[-1]:.0%} of the time; with one visit, {by_history['placed in the right kind'].iloc[0]:.0%}.",
    f"**In the checkout slot, replace the best seller by the rule with the highest confidence times margin.** {usd(checkout.loc[BEST_RULE, 'margin added per 1,000 receipts'])} per 1,000 receipts against "
    f"{usd(checkout.loc['Best seller (today)', 'margin added per 1,000 receipts'])}: {usd(slot_gain)} more ({usd(slot_lo)} to {usd(slot_hi)}), about {usd(slot_gain * receipts_a_year / 1_000)} a year. Worth doing, and about "
    f"{(money.loc[NEW, 'net'] - money.loc[RFM, 'net']) * 4 / (slot_gain * receipts_a_year / 1_000):.0f} times smaller than what the segments add over the grid in a year.",
    f"**Before promoting a pair, count it inside and outside its season and its segment.** Charcoal and ice cream share a summer, not a basket. Napkins and paper cups share a kind of buyer: lift {same_buyer['lift, all receipts']:.1f} "
    f"over all receipts, {same_buyer['lift inside']:.2f} among small businesses. Red wine with aged cheese and coffee with paper cups are real, for one segment each.",
    f"**Re-score every quarter and test the mix.** Re-scoring all members takes {scoring_seconds:.2f} seconds. When 20% of families turned to deal hunting the PSI stayed at {psi(shares_now, shares_moved):.3f}, under every usual threshold; "
    f"the chi-square test of the mix gave p {stats.fmt_p(moved_test.p)}. The alarm goes on the test.",
]
say("\n".join(f"{i}. {d}" for i, d in enumerate(decisions, 1)))
findings = [
    f"The simplest method won. k-prototypes tied with k-means (overlap {overlap:.2f}) and was dropped by Occam's razor; k-medoids, the Gaussian mixture on six components, spectral clustering and Ward linkage scored "
    f"{league.loc['k-medoids (Manhattan)', 'ARI']:.2f}, {league.loc['Gaussian mixture, 6 components', 'ARI']:.2f}, {league.loc['Spectral clustering', 'ARI']:.2f} and {league.loc['Hierarchical, Ward linkage', 'ARI']:.2f} against {league.loc[BENCH, 'ARI']:.2f}.",
    f"The most flexible model did worst among the usable ones: a full-covariance Gaussian mixture on the 23 columns scored {league.loc['Gaussian mixture, 23 columns', 'ARI']:.2f}, because {zero_share:.0%} of the department shares are exact zeros.",
    f"Single and average linkage, DBSCAN and HDBSCAN found one crowd. Their silhouettes were the best in the table ({league.loc['Hierarchical, single linkage', 'silhouette']:.2f} for single linkage), which is why the silhouette alone cannot choose.",
    f"DBSCAN was useless for the segments and exactly right for another job: on three volume columns it isolated {int(resellers[odd].sum())} of the {int(resellers.sum())} resellers, and that list then rescued the trial.",
    f"Preparation mattered more than the algorithm: k-means on raw columns scored {scaling.loc['raw columns', 'ARI against the truth']:.2f}, the same as the RFM grid; after logs and standardising, {scaling.loc['logs, then standardised', 'ARI against the truth']:.2f}.",
    f"The ceiling is {ceiling_ari:.2f}, not 1: a model that is told the true kinds cannot place members it has seen once. History, not method, limits the result.",
    f"The autoencoder compressed better than PCA ({1 - ae_error:.0%} against {1 - pca_error:.0%} of the variance in three numbers) and clustered worse ({code_ari:.2f} against {pca3_ari:.2f}). t-SNE and UMAP made the clearest pictures and were worse places to cluster than the 23 columns.",
    f"Statistical significance was everywhere and meant little on its own: the RFM group is 'significantly' related to the channel with a Cramér's V of {channel_test.effect:.2f}. On next-quarter spend the same grouping explains "
    f"{spend_welch.effect:.0%} of the variance in dollars and {spend_kw.effect:.0%} in ranks.",
    f"Apriori was faster than FP-Growth here ({apriori_seconds:.1f} against {fp_seconds:.1f} seconds): with {len(products)} products the candidate lists are short. Both returned the same {len(itemsets):,} sets.",
    f"The most frequent rule was the least useful: bananas and milk, on {staple_rule['support']:.1%} of receipts, lift {staple_rule['lift']:.2f}.",
    f"{len(office_pairs) // 2} pairs of office supplies had lifts above 3 without being bought together for any reason: the same kind of member buys them all. The segments were needed to read the rules.",
]
say("**What was tried and did not pay, or surprised:**\n\n" + "\n".join(f"- {f}" for f in findings))


# %% [markdown]
# ## 14 · Tests
#
# The checks below run every time the notebook is executed. If one fails, the page is not built.


# %%
def test_the_simulator_is_reproducible():
    one, two = sim.simulate(n_members=1_500), sim.simulate(n_members=1_500)
    assert one.lines.equals(two.lines) and one.truth.equals(two.truth) and one.survey.equals(two.survey)


def test_the_file_has_the_planted_size_and_flaws():
    assert 990_000 < len(lines) < 1_010_000 and len(members) == 30_000 and len(products) == 120
    assert (
        len(repair["shared cards"]) == 3
        and repair["double scans"] > 0
        and repair["return lines"] > 0
        and repair["prices filled in"] > 0
    )


def test_member_columns_use_only_the_window():
    early = buy[buy["day"] < F.WINDOW]
    rebuilt = F.member_table(
        early, returned[returned["day"] < F.WINDOW], products
    )  # dropping the next quarter changes nothing
    pd.testing.assert_frame_equal(rebuilt, table)
    assert after.index.equals(table.index) and (buy.loc[buy["day"] >= F.WINDOW, "amount"].sum() > 0)


def test_the_pipeline_is_frozen_and_repeatable():
    assert np.allclose(prep.transform(table), Z) and np.array_equal(final.predict(Z), final.labels_)


def test_group_tests_match_scipy():
    rng = np.random.default_rng(3)
    g = {"a": rng.normal(10, 2, 80), "b": rng.normal(11, 3, 120), "c": rng.normal(10.5, 5, 60), "d": rng.gamma(2, 5, 150)}
    v = list(g.values())
    assert groups.anova(g).statistic == pytest.approx(st.f_oneway(*v).statistic) and groups.welch_anova(
        g
    ).p == pytest.approx(st.f_oneway(*v, equal_var=False).pvalue)
    assert groups.kruskal_wallis(g).p == pytest.approx(st.kruskal(*v).pvalue)
    ours, theirs = groups.tukey_hsd(g)["p"].to_numpy(), st.tukey_hsd(*v).pvalue
    assert np.allclose(ours, [theirs[i, j] for i in range(4) for j in range(i + 1, 4)], atol=1e-6)
    ours, theirs = groups.games_howell(g)["p"].to_numpy(), st.tukey_hsd(*v, equal_var=False).pvalue
    assert np.allclose(ours, [theirs[i, j] for i in range(4) for j in range(i + 1, 4)], atol=1e-6)
    assert (groups.scheffe(g)["p"] >= groups.tukey_hsd(g)["p"] - 1e-12).all()  # Scheffé is never less cautious than Tukey
    assert (groups.dunn(g)["p (Holm)"] >= groups.dunn(g)["p"]).all()


def test_manova_matches_statsmodels():
    from statsmodels.multivariate.manova import MANOVA

    rng = np.random.default_rng(4)
    g = {
        name: rng.multivariate_normal([0.15 * i, 0, -0.1 * i], np.eye(3) * (1 + 0.2 * i), 100 + 20 * i)
        for i, name in enumerate("abcd")
    }
    frame = pd.DataFrame(np.concatenate(list(g.values())), columns=["x1", "x2", "x3"]).assign(
        g=np.repeat(list(g), [len(v) for v in g.values()])
    )
    theirs = MANOVA.from_formula("x1 + x2 + x3 ~ g", frame).mv_test().results["g"]["stat"]
    ours = groups.manova(g)
    assert ours.extra["pillai"] == pytest.approx(
        float(theirs.loc["Pillai's trace", "Value"])
    ) and ours.statistic == pytest.approx(float(theirs.loc["Pillai's trace", "F Value"]))
    assert ours.extra["wilks"] == pytest.approx(float(theirs.loc["Wilks' lambda", "Value"])) and ours.extra[
        "wilks_f"
    ] == pytest.approx(float(theirs.loc["Wilks' lambda", "F Value"]))
    normal, skewed = groups.henze_zirkler(rng.normal(size=(400, 3))), groups.henze_zirkler(
        np.exp(rng.normal(size=(400, 3)))
    )
    assert normal["p"] > 0.01 > skewed["p"]


def test_each_step_of_kmeans_and_em_improves_the_fit():
    inertia = [s["inertia"] for s in steps]
    assert all(b <= a + 1e-6 for a, b in zip(inertia, inertia[1:])) and walk["inertia"] >= benchmark.inertia_ - 1e-6
    assert all(b >= a - 1e-9 for a, b in zip(log_likelihood, log_likelihood[1:]))


def test_medoids_are_members_and_a_swap_cannot_improve_them():
    d = cdist(Zs[:400], Zs[:400], "cityblock")
    fit = cluster.kmedoids(d, 4, seed=1, n_init=1)
    assert len(set(fit["medoids"])) == 4 and fit["cost"] == pytest.approx(
        d[np.arange(400), fit["medoids"][fit["labels"]]].sum()
    )
    for j in range(4):  # no single swap lowers the cost
        for c in range(0, 400, 7):
            trial_medoids = fit["medoids"].copy()
            trial_medoids[j] = c
            assert d[:, trial_medoids].min(1).sum() >= fit["cost"] - 1e-6


def test_kprototypes_with_no_weight_on_categories_is_a_kmeans():
    fit = cluster.kprototypes(Zs[:1_000], categories[:1_000], 3, gamma=0.0, seed=2)
    centres = np.array([Zs[:1_000][fit["labels"] == j].mean(0) for j in range(3)])
    assert np.array_equal(cdist(Zs[:1_000], centres, "sqeuclidean").argmin(1), fit["labels"])  # a fixed point of k-means


def test_apriori_and_fpgrowth_agree_and_supports_are_true_counts():
    assert same_sets
    some = itemsets.sample(25, random_state=SEED)
    assert all(int(has[:, list(items)].all(1).sum()) == count for items, count in zip(some["items"], some["count"]))
    pair = rules.iloc[0]
    assert pair["lift"] == pytest.approx(pair["confidence"] / has[:, pair["b"]].mean())


def test_every_planted_rule_is_found_and_the_traps_are_seen():
    assert recovered["found"].all() and recovered["lift"].min() > 3
    assert (
        abs(staple_rule["lift"] - 1) < 0.05
        and traps.loc[1, "lift, all receipts"] < 0.5
        and traps.loc[2, "lift inside"] < traps.loc[2, "lift, all receipts"]
    )
    assert (
        traps.loc[5, "lift, all receipts"] > 3 and abs(traps.loc[5, "lift inside"] - 1) < 0.2
    )  # a kind of buyer, not a habit


def test_the_mix_test_is_quiet_without_change_and_loud_with_it():
    assert same_test.p > 0.01 > moved_test.p and followed > 0.6


def test_segment_names_are_five_and_distinct():
    assert sorted(label_name.values()) == sorted(SEGMENTS) and set(segment.unique()) == set(SEGMENTS)


def test_the_choice_follows_the_stated_rule():
    assert CHOSEN == BENCH and league.loc[CHOSEN, "usable"] and best_k == 5
    assert gap_lo > 0 and twin_lo < 0 < twin_hi  # ahead of the rival; tied with the near-twin


def test_the_new_plan_beats_what_the_club_does_today():
    assert lead_rfm_lo > 0 and card_lo > 0 and slot_lo > 0  # the three intervals exclude zero
    assert money.loc["Perfect knowledge of the kinds", "extra margin"] >= money["extra margin"].max() - 1e-6


def test_every_topic_of_the_contract_is_demonstrated():
    assert not not_covered, f"not demonstrated: {not_covered}"


def test_the_summary_at_the_top_matches_the_results():
    assert (usd(money.loc[NEW, "net"]), usd(money.loc[RFM, "net"]), usd(money.loc[ONE, "net"])) == (
        "$197,636",
        "$87,925",
        "$104,520",
    )
    assert (f"{final_ari:.2f}", f"{accuracy:.0%}", f"{ceiling_ari:.2f}", f"{rfm_ari:.2f}") == (
        "0.62",
        "83%",
        "0.69",
        "0.08",
    )
    assert (
        usd(checkout.loc[BEST_RULE, "margin added per 1,000 receipts"]),
        usd(checkout.loc["Best seller (today)", "margin added per 1,000 receipts"]),
    ) == ("$115", "$54")
    assert (usd(naive["average value of the plan"]), usd(careful["average value of the plan"])) == ("$187,463", "$224,787")
    # like for like: what the segments add over the grid in a year against what the checkout rule adds over the best seller
    assert f"{(money.loc[NEW, 'net'] - money.loc[RFM, 'net']) * 4 / (slot_gain * receipts_a_year / 1_000):.0f}" == "34"


# %%
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "a test failed: the page must not be built"

# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
series = lambda values, nd=3: [round(float(v), nd) for v in values]  # noqa: E731
strict = []
for at_least in (
    1.0,
    1.2,
    1.5,
    2.0,
    3.0,
    5.0,
    8.0,
    12.0,
):  # how strict should a rule be before it may use the checkout slot?
    allowed = rules[adds & (rules["lift"] >= at_least)].assign(
        score=lambda r: r["confidence"] * unit_margin[r["b"].to_numpy()]
    )
    suggestion = V.suggest_by_rules(has_next, allowed, "score", ranking)
    genuine = sum(counts_as_planted(a, b) for a, b in allowed[["a", "b"]].itertuples(index=False))
    strict.append(
        {
            "lift": at_least,
            "rules": len(allowed),
            "planted": genuine,
            "applies": float(np.mean(suggestion != best_seller)),
            "margin": float(gain(suggestion).mean() * 1_000),
        }
    )
strict = pd.DataFrame(strict)
drawn = np.random.default_rng(SEED).choice(len(Zs), 350, replace=False)
walk_frames = sorted(set([0, 1, 2, 3, 5, 8, 13, 21, 34, len(steps) - 1]) & set(range(len(steps))))
pairs_drawn = pairs_window.assign(
    later=lift_later, planted=[counts_as_planted(a, b) for a, b in zip(pairs_window["a"], pairs_window["b"])]
)
results = {
    "seed": SEED,
    "data": {
        "lines": len(lines),
        "receipts": int(lines["basket_id"].nunique()),
        "members": len(members),
        "active": len(table),
        "products": len(products),
        "window_receipts": len(has),
        "next_receipts": len(has_next),
        "revenue": revenue,
        "margin": margin,
        "repair": {k: v for k, v in repair.items() if k != "shared cards"},
        "shared_cards": len(repair["shared cards"]),
        "few_visits": few_visits,
    },
    "segments": SEGMENTS,
    "offers": OFFERS,
    "rfm": {
        "ari": rfm_ari,
        "groups": F.RFM_GROUPS,
        "share_members": series(sizes / len(table)),
        "share_revenue": series(share_rev),
    },
    "tests": {
        "channel_v": channel_test.effect,
        "intent_eta": intent_test.effect,
        "intent_f": intent_test.statistic,
        "satisfaction_p": satisfaction_test.p,
        "spend_eta": spend_welch.effect,
        "spend_eps": spend_kw.effect,
        "tukey_pairs": int(intent_pairs["differs"].sum()),
        "scheffe_pairs": int(intent_scheffe["differs"].sum()),
        "pillai": survey_manova.extra["pillai"],
        "box_p": box["p"],
        "hz_p": hz["p"],
        "old_new": {
            name: [float(old_new.loc[name, RFM]), float(old_new.loc[name, "new segments"])] for name in old_new.index
        },
        "spend_both": spend_both,
        "office_pairs": len(office_pairs) // 2,
    },
    "prep": {
        "scaling": {name: float(scaling.loc[name, "ARI against the truth"]) for name in scaling.index},
        "explained": series(explained, 4),
        "n80": n80,
        "maps": {name: {k: float(v) for k, v in map_scores.loc[name].items()} for name in map_scores.index},
        "ae": [1 - ae_error, 1 - pca_error, code_ari, pca3_ari, full_ari],
        "blur": {
            "columns": [int(c) for c in blur["columns"]],
            "contrast": series(blur["nearest / farthest neighbour"]),
            "kmeans": series(blur["k-means ARI"]),
            "ward": series(blur["Ward linkage ARI"]),
        },
    },
    "walk": {
        "x": series(flat[drawn, 0], 2),
        "y": series(flat[drawn, 1], 2),
        "rounds": [i + 1 for i in walk_frames],
        "labels": [[int(v) for v in steps[i]["labels"][drawn]] for i in walk_frames],
        "centres": [[series(c, 2) for c in plane.transform(steps[i]["centres"])] for i in walk_frames],
        "inertia": series([s["inertia"] for s in steps], 0),
        "shown": float(plane.explained_variance_ratio_.sum()),
    },
    "starts": {
        how: {"reached": float(by_start.loc[how, "reached"]), "ari": series(starts.loc[starts["start"] == how, "ARI"])}
        for how in ("random", "k-means++")
    },
    "sweep": {
        "k": ks,
        **{col: series(sweep[col], 3) for col in ("silhouette", "Davies-Bouldin", "ARI")},
        "inertia": series(sweep["inertia"], 0),
        "calinski": series(sweep["Calinski-Harabasz"], 0),
        "says": says,
    },
    "by_k": {
        "k": [int(k) for k in by_k.index],
        "gross": series(by_k["extra margin"], 0),
        "net": series(by_k["net of running k groups"], 0),
        "offers": [int(v) for v in by_k["different offers sent"]],
        "best": best_k,
    },
    "league": {
        name: {k: (None if pd.isna(v) else float(v)) for k, v in league.loc[name].drop("usable").items()}
        | {"usable": bool(league.loc[name, "usable"])}
        for name in league.index
    },
    "choice": {
        "chosen": CHOSEN,
        "top_ranked": top_ranked,
        "overlap": overlap,
        "rival": rival,
        "gap": [gap, gap_lo, gap_hi],
        "twin": [twin_gap, twin_lo, twin_hi],
        "mcnemar_p": duel["p"],
        "ceiling": ceiling_ari,
        "stability": stability,
        "resampled": float(np.mean(resampled)),
    },
    "final": {
        "ari": final_ari,
        "accuracy": accuracy,
        "agreement": [series(row, 3) for row in agreement.to_numpy()],
        "by_history": {str(k): float(v) for k, v in by_history["placed in the right kind"].items()},
        "by_clarity": series(by_clarity["placed in the right kind"]),
        "few_by_clarity": series(by_clarity["came once or twice"]),
        "tree": {str(k): v for k, v in tree_fidelity.items()},
        "separates": {name: float(v) for name, v in separates.head(10).items()},
        "profile": {s: {c: str(readable.loc[s, c]) for c in readable.columns} for s in SEGMENTS},
        "centres": {s: series(centres.loc[s], 2) for s in SEGMENTS},
        "columns": short_names,
    },
    "dense": {
        "outside": int(odd.sum()),
        "resellers_found": int(resellers[odd].sum()),
        "resellers": int(resellers.sum()),
        "table": dense.round(3).to_dict("records"),
    },
    "kpi": {s: {k: float(v) for k, v in kpi.loc[s].items()} | {"clv": float(lifetime[s])} for s in SEGMENTS},
    "money": {
        name: {
            "groups": int(money.loc[name, "groups"]),
            "offers": money.loc[name, "offers sent"],
            "gross": float(money.loc[name, "extra margin"]),
            "net": float(money.loc[name, "net"]),
        }
        for name in money.index
    },
    "lead": {
        "rfm": [lead_rfm, lead_rfm_lo, lead_rfm_hi],
        "card": [lead_card_gross, card_lo, card_hi],
        "card_net": lead_card,
        "cost_per_segment": sim.COST_PER_SEGMENT,
    },
    "trial": {
        "designs": {f"{d} · {n} per arm": {k: float(v) for k, v in trials.loc[(d, n)].items()} for d, n in trials.index},
        "one": with_trial,
        "perfect": perfect_testing,
        "measured": [series(row, 1) for row in measured.to_numpy()],
        "error": [series(row, 1) for row in margin_of_error.to_numpy()],
        "picked": [int(picked[s]) for s in SEGMENTS],
        "ideal": [int(ideal[s]) for s in SEGMENTS],
    },
    "response": [series(row, 1) for row in sim.RESPONSE],
    "basket": {
        "min_support": MIN_SUPPORT,
        "itemsets": len(itemsets),
        "rules": len(rules),
        "kept": int(adds.sum()),
        "apriori_seconds": apriori_seconds,
        "fp_seconds": fp_seconds,
        "work": {str(k): list(v) for k, v in work.items()},
        "staple": {k: float(staple_rule[k]) for k in ("support", "confidence", "lift")},
        "recovered": recovered.round(4).to_dict("records"),
        "traps": traps.round(3).fillna("").to_dict("records"),
        "top_planted": [sum(top_all), sum(top_pruned)],
        "holds": float(np.mean(lift_later[strong] > 1.5)),
        "strong": int(strong.sum()),
        "pairs": {
            "support": series(pairs_drawn["support"], 4),
            "lift": series(pairs_drawn["lift"], 2),
            "later": series(pairs_drawn["later"], 2),
            "planted": [bool(v) for v in pairs_drawn["planted"]],
            "name": [f"{a} + {b}" for a, b in zip(pairs_drawn["if the basket has"], pairs_drawn["then"])],
        },
    },
    "checkout": {
        name: {k: (None if pd.isna(v) else float(v)) for k, v in checkout.loc[name].items()} for name in checkout.index
    },
    "slot": {"best": BEST_RULE, "gain": [slot_gain, slot_lo, slot_hi], "receipts_a_year": int(receipts_a_year)},
    "strict": {col: series(strict[col], 3) for col in strict.columns},
    "sensitivity": sensitivity.to_dict("records"),
    "drift": {
        "now": series(shares_now),
        "same": series(shares_same),
        "moved": series(shares_moved),
        "psi_same": psi(shares_now, shares_same),
        "psi_moved": psi(shares_now, shares_moved),
        "p_same": same_test.p,
        "p_moved": moved_test.p,
        "v_moved": moved_test.effect,
        "followed": followed,
        "scoring_seconds": scoring_seconds,
    },
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "umap-learn")},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml04_segments_basket.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
print(f"{len(results['covered'])} topics demonstrated · {results['seconds']} s · results written")
