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
# # Fraud and credit: which purchases to block, and which loans to approve
#
# **Question.** A digital bank makes two decisions thousands of times a day: let a card purchase through or block it,
# and approve a loan application or decline it. Which purchases should it block and which loans should it approve to
# lose the least money, without punishing good customers?
#
# **How this notebook is written.** It is a story in 13 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# The project is also a tour of rare-event modelling: detectors that need no labels, seven ways of dealing with a
# rare class, a graph neural network written from scratch, calibration, a credit scorecard and fairness measures are
# each applied, compared, and kept or discarded with a stated reason. Chapter 12 is a glossary of all 50 terms,
# defined by what they did here.
#
# All data is simulated. The simulator is part of the project, so which purchases are fraud, of which kind, and each
# applicant's true probability of default are known, and every method can be checked against them. Nothing comes from
# an employer or a client.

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
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import stats as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p02_fraud_credit)
from mlkit import calibration, compare, fairness, graphsage, imbalance, stats, story  # noqa: E402
from mlkit.scorecard import Scorecard  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p02_fraud_credit.data_gen import simulate as sim  # noqa: E402
from p02_fraud_credit.src import features as F  # noqa: E402
from p02_fraud_credit.src import graph as G  # noqa: E402
from p02_fraud_credit.src import models as M  # noqa: E402
from p02_fraud_credit.src import policy  # noqa: E402
from p02_fraud_credit.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.width", 160, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
KINDS = ["stolen card", "ring", "takeover"]  # the three kinds of fraud the simulator plants
RULE, LOGIT, BOOST, BOOST_GRAPH, SAGE, BLEND = (
    "Today's rule",
    "Logistic regression",
    "XGBoost",
    "XGBoost + graph columns",
    "GraphSAGE",
    "Blend of the two graph models",
)

bank = sim.simulate()  # the whole bank: purchases, loan applications, and the truth behind both
tx, truth, loans, loan_truth = bank.transactions, bank.tx_truth, bank.applications, bank.loan_truth
y, kind, amount = tx["is_fraud"].to_numpy(), truth["fraud_type"].to_numpy(), tx["amount"].to_numpy()
when = F.period(tx["time"])  # months 1-4 train, month 5 validation, month 6 the final exam
is_train, is_valid, is_exam = when == "train", when == "validation", when == "test"

# %% [markdown]
# ## 1 · Executive summary
#
# - **Problem.** A digital bank blocks card purchases with a rule of thumb and approves loans with another. The fraud rule
#   stops almost none of the organised fraud: rings of complicit accounts and merchants whose purchases look ordinary.
#   The loan rule declines 44% of applicants.
# - **Decision.** For purchases: a blend of gradient boosting and a graph neural network, both fed with a weekly graph of
#   who buys where, blocking a purchase when the expected fraud loss exceeds the cost of a false block; retrained and
#   recalibrated every month. For loans: a nine-column scorecard with a cut-off set from margin and loss, without the
#   district column, and recalibrated when the economy turns.
# - **Impact.** In a month never used for training, the model saves \$64,578 net of false blocks against \$47,053 for
#   today's rule, and finds 79% of ring purchases where gradient boosting without the graph finds 31%. On applications
#   set aside, the scorecard approves 89.8% of applicants instead of 55.7% and earns \$2.75 million more, with an
#   approval ratio between the two groups of 0.95.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **Two decisions.** The fraud desk decides, in a fraction of a second, whether a card purchase goes through. The
# credit desk decides whether a loan application is approved. Both are yes/no decisions about a rare bad outcome,
# and in both the bank can be wrong in two ways.
#
# **The KPIs.** For purchases, the *net saving*: dollars of fraud stopped, minus what it costs to block genuine
# purchases by mistake. For loans, the *profit of the book*: interest margin earned on loans that are repaid, minus
# what is lost on the ones that default.

# %%
chapter("2 · Business understanding")
costs = pd.DataFrame(
    {
        "decision": ["card purchase", "card purchase", "loan application", "loan application"],
        "the mistake": [
            "blocking a genuine purchase (false alarm)",
            "letting a fraud through (miss)",
            "declining someone who would repay (false alarm)",
            "approving someone who defaults (miss)",
        ],
        "what it costs": [
            f"about {usd(sim.COST_FALSE_BLOCK)}: the call to the bank, the retry, some goodwill",
            "the whole amount of the purchase: the bank refunds the customer",
            "the interest margin the loan would have earned, and a customer treated unfairly",
            f"about {sim.LGD:.0%} of the balance still owed when the loan defaults",
        ],
        "statistical name": ["type I error", "type II error", "type I error", "type II error"],
    }
)
guide(costs)
rule_blocks = F.todays_rule(tx)
rule_now = policy.fraud_outcome(rule_blocks[is_train], y[is_train], amount[is_train], sim.COST_FALSE_BLOCK)
explain(
    "The plan of work",
    why="both decisions fail more often by optimising the wrong thing than by using the wrong model. A fraud model judged by "
    "accuracy and a credit model judged by how many loans it approves would both look fine and both lose money. Writing the "
    "decision, the money measure and the price of each mistake first keeps the next eleven chapters pointed at the same target.",
    good="a decision a person could act on tomorrow, one number in dollars that says whether it paid, and a known price for each mistake.",
    bad="'detect fraud as accurately as possible': no decision, no money, and no way to say when the model is good enough.",
    here=f"during the first four months today's rule blocked {rule_now['blocked']:,} purchases: {rule_now['frauds blocked']:,} frauds and {rule_now['false blocks']:,} genuine ones. It "
    f"stopped {usd(rule_now['fraud loss avoided'])} of fraud and let {usd(rule_now['fraud loss suffered'])} through. The chapters follow CRISP-DM for both decisions at once: business (2), "
    "data (3 and 4), tests (5), preparation (6), models (7), evaluation (8), calibration and explanations (9), money (10), fairness and risks (11).",
    plain="before measuring anything we write down what we are deciding, how we will know it worked, and which mistake hurts more.",
    topics=["CRISP-DM"],
)

# %% [markdown]
# ## 3 · The data: a simulator with a known truth
#
# Real fraud and credit data cannot be shared, and with real data nobody knows which undetected purchases were fraud.
# A simulator solves both: the bank below is generated by code in this project, and the code records what a real bank
# never sees: every fraud, the kind it was, who belonged to which ring, and each applicant's true chance of default.

# %%
chapter("3 · The data: a simulator with a known truth")
guide(pd.DataFrame({"column (purchases)": list(sim.TX_DICTIONARY), "what it is": list(sim.TX_DICTIONARY.values())}))
guide(
    pd.DataFrame(
        {"column (loan applications)": list(sim.LOAN_DICTIONARY), "what it is": list(sim.LOAN_DICTIONARY.values())}
    )
)
planted = pd.DataFrame(
    {
        "kind of fraud": KINDS,
        "purchases": [int((kind == k).sum()) for k in KINDS],
        "dollars": [usd(amount[kind == k].sum()) for k in KINDS],
        "what it looks like": [
            "a burst of large purchases, often online, from a new device, at night or abroad",
            f"ordinary purchases at a merchant that is part of the ring; {sim.N_RINGS} rings, each replacing its merchant every {sim.MERCHANT_LIFE} days",
            f"several tiny online purchases within minutes; a tactic that only exists from day {sim.TAKEOVER_FROM}",
        ],
        "what could reveal it": [
            "the purchase itself and the account's recent history",
            "who buys where: the graph of accounts and merchants",
            "the speed of the purchases, once the tactic has been seen",
        ],
    }
)
guide(planted)
weights = pd.DataFrame(
    {"what moves the chance of default": list(sim.PD_WEIGHTS), "planted weight (log-odds)": list(sim.PD_WEIGHTS.values())}
)
guide(weights)
again = sim.simulate()
explain(
    "A simulator with a known truth, and a seed",
    why="every method in this notebook is checked against something a real project cannot know: which kind of fraud a model "
    "catches, whether a scorecard's weights match the real drivers of default, what a fairness fix really costs. The seed makes "
    "the random generator start from the same place, so the bank is identical on every run.",
    good="the same numbers on every run, and flaws planted on purpose that a careful analysis should find.",
    bad="clean, balanced, stable data: every method would work, and nothing would be learned about when it does not.",
    here=f"the seed is {SEED}; a second run produced {'identical' if again.transactions.equals(tx) and again.applications.equals(loans) else 'DIFFERENT'} tables. There are {len(tx):,} purchases by "
    f"{tx['account'].nunique():,} accounts at {tx['merchant'].nunique():,} merchants over {sim.DAYS} days, {y.mean():.2%} of them fraud, and {len(loans):,} loan applications over "
    f"{sim.QUARTERS} quarters. Planted on purpose: a rare class, three kinds of fraud that need three kinds of information, labels that arrive {sim.LABEL_DELAY} days late, "
    f"a fraud tactic that appears only at the end, a downturn in the last four quarters of lending, a column whose meaning changes, a hidden driver of default, "
    "and a column that stands in for a sensitive attribute.",
    plain="we built a pretend bank where we know exactly who the fraudsters are, so we can check whether each method finds them.",
    topics=["seed", "reproducibility"],
)

# %% [markdown]
# ## 4 · First look at the data (EDA)
#
# Only the first four months of purchases are looked at here. Month 5 will be used to choose between models and
# month 6 is the final exam: nothing learned in this chapter may come from them.

# %%
chapter("4 · First look at the data (EDA)")
seen, seen_kind = tx[is_train], kind[is_train]
fraud_rate = float(seen["is_fraud"].mean())
week = (tx["time"] // 7).astype(int)
by_week = pd.crosstab(week, truth["fraud_type"])[KINDS]
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5), gridspec_kw={"width_ratios": [1, 2.2]})
counts = seen["is_fraud"].value_counts().sort_index()
axes[0].bar(["genuine", "fraud"], counts.to_numpy(), color=[BLUE, ORANGE])
axes[0].set_yscale("log"), axes[0].set_title("Purchases in months 1 to 4 (log scale)", loc="left")
for i, v in enumerate(counts.to_numpy()):
    axes[0].text(i, v * 1.15, f"{v:,}", ha="center", fontsize=9)
bottom = np.zeros(len(by_week))
for k, colour in zip(KINDS, (ORANGE, PINK, GREEN)):
    axes[1].bar(by_week.index, by_week[k], bottom=bottom, color=colour, label=k, width=0.85)
    bottom += by_week[k].to_numpy()
for day, label in ((F.TRAIN_END, "validation"), (F.VALID_END, "exam")):
    axes[1].axvline(day / 7 - 0.5, color=INK, lw=1, ls="--")
    axes[1].text(day / 7 - 0.3, bottom.max() * 0.97, label, fontsize=8, va="top")
axes[1].set_xlabel("week"), axes[1].legend(frameon=False, fontsize=8, loc="upper left")
axes[1].set_title("Frauds per week, by the kind the simulator planted", loc="left")
plt.show()
explain(
    "Fraud is rare: class imbalance",
    why="when one outcome is a few cases in a thousand, the usual habits fail. Accuracy rewards a model for saying 'genuine' every "
    "time, a random sample of a few thousand rows may contain no fraud at all, and a model can be 'good on average' while missing "
    "every fraud. Everything from here on (metrics, sampling, losses, thresholds) is chosen with the rare class in mind.",
    good="metrics that look only at how the rare cases are ranked and caught: precision, recall, the precision-recall curve, dollars.",
    bad="reporting accuracy: here 'never fraud' scores above 99% and catches nothing.",
    here=f"{fraud_rate:.2%} of the {len(seen):,} purchases of months 1 to 4 are fraud: {int(seen['is_fraud'].sum()):,} cases, one in {1 / fraud_rate:,.0f}. A model that never says fraud is "
    f"{1 - fraud_rate:.2%} accurate. The right-hand chart uses the simulator's truth: stolen cards all along, rings in waves, and a third kind that starts in week "
    f"{int(by_week.index[by_week['takeover'] > 0].min())}, after the training months end.",
    plain="fraud is a needle in a haystack. Counting how often the model is right is useless when the hay is 99.7% of the stack.",
    topics=["class imbalance", "EDA"],
)

# %%
genuine, fraud = seen[seen["is_fraud"] == 0], seen[seen["is_fraud"] == 1]
hour = (seen["time"] % 1) * 24
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
bins = np.linspace(0, 8, 50)
axes[0].hist(np.log(genuine["amount"]), bins=bins, density=True, color=BLUE, alpha=0.75, label="genuine")
axes[0].hist(np.log(fraud["amount"]), bins=bins, density=True, color=ORANGE, alpha=0.75, label="fraud")
axes[0].set_xticks(np.log([1, 10, 100, 1000]), ["$1", "$10", "$100", "$1,000"]), axes[0].set_yticks([]), axes[0].legend(
    frameon=False, fontsize=8
)
axes[0].set_title("Amount", loc="left")
for frame, colour, label in ((genuine, BLUE, "genuine"), (fraud, ORANGE, "fraud")):
    share = np.bincount(((frame["time"] % 1) * 24).astype(int), minlength=24) / len(frame)
    axes[1].plot(range(24), share, color=colour, label=label, marker="o", ms=3)
axes[1].set_xlabel("hour of the day"), axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].set_title(
    "When", loc="left"
)
flags = {
    "new device": seen["new_device"] == 1,
    "abroad": seen["foreign"] == 1,
    "online": seen["channel"] == "online",
    "everything": pd.Series(True, index=seen.index),
}
rates = pd.Series({k: seen.loc[v, "is_fraud"].mean() for k, v in flags.items()})
axes[2].barh(rates.index[::-1], rates.to_numpy()[::-1], color=[GREY, BLUE, BLUE, BLUE])
axes[2].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[2].set_title(
    "Share of purchases that are fraud", loc="left"
)
plt.show()
mw = st.mannwhitneyu(fraud["amount"], genuine["amount"], alternative="two-sided")
r_rb = stats.rank_biserial(mw.statistic, len(fraud), len(genuine))
d_amount = stats.cohen_d(np.log(fraud["amount"].to_numpy()), np.log(genuine["amount"].to_numpy()))
bursts = int(fraud.groupby("account").size().gt(1).sum())
amount_test = stats.Result(
    "Mann-Whitney U test",
    float(mw.statistic),
    float(mw.pvalue),
    "rank-biserial r",
    r_rb,
    stats.magnitude(r_rb, "r"),
    assumptions=[
        ("amounts can be ranked", True, "dollars"),
        (
            "purchases are independent of each other",
            False,
            f"{bursts} cards have more than one fraud in a burst, so the p-value is approximate; the effect size is not affected",
        ),
    ],
)
amount_test.show(
    "Are fraudulent purchases larger? Mann-Whitney, rank-biserial r and Cohen's d",
    why="the chart suggests frauds are larger. The Mann-Whitney test asks whether that is more than chance, using ranks so that a "
    "few enormous purchases cannot decide the answer. Two effect sizes say how large the difference is: the rank-biserial r "
    "(from -1 to 1: how much more often a random fraud is larger than a random genuine purchase than the other way round) and "
    "Cohen's d (the gap between the two averages, in standard deviations, here on log amounts).",
    good="an effect size that is at least medium (r above 0.3, d above 0.5): the column separates the two groups in a way a model can use.",
    bad="a tiny p-value with a negligible effect: with hundreds of thousands of purchases anything is 'significant'.",
    here=f"A random fraud is larger than a random genuine purchase {(1 + r_rb) / 2:.0%} of the time. Cohen's d on log amounts is {d_amount:.2f} ({stats.magnitude(d_amount, 'd')}): the "
    f"median fraud is {usd(fraud['amount'].median())} against {usd(genuine['amount'].median())}. Amount helps, and it cannot decide alone: the two histograms overlap almost everywhere.",
    plain="frauds tend to be bigger purchases, clearly but not always.",
    topics=["rank-biserial r", "Cohen's d"],
)
device = pd.crosstab(seen["new_device"] == 1, seen["is_fraud"] == 1).reindex(index=[True, False], columns=[True, False])
odds, odds_low, odds_high, risk = stats.odds_ratio(device.to_numpy())
explain(
    "How much riskier is a new device? Relative risk and odds ratio",
    why="two ways of saying 'how many times more likely'. The relative risk divides two fraud rates. The odds ratio divides two "
    "odds (fraud to genuine), and it is what a logistic regression's weights turn into. When the event is rare the two are almost "
    "the same number; when it is common they drift apart and the odds ratio overstates.",
    good="a ratio far from 1 with an interval that excludes 1: the flag carries real information.",
    bad="reading a large ratio as 'most of these are fraud'. A ratio says nothing about how common the event is.",
    here=f"{device.loc[True, True]:,} of the {int(device.loc[True].sum()):,} purchases from a new device were fraud ({device.loc[True, True] / device.loc[True].sum():.1%}), against "
    f"{device.loc[False, True] / device.loc[False].sum():.2%} of the rest. The relative risk is {risk:,.0f} and the odds ratio {odds:,.0f} (95% interval {odds_low:,.0f} to {odds_high:,.0f}). "
    f"Even so, {1 - device.loc[True, True] / device.loc[True].sum():.0%} of new-device purchases are genuine: blocking them all would be a false alarm most of the time.",
    plain="a purchase from a device the bank has never seen is far more likely to be fraud, and still usually is not.",
    topics=["odds ratio and relative risk"],
)
by_category = pd.crosstab(seen["category"].fillna("unknown"), seen["is_fraud"])
chi2, chi_p, chi_dof, expected = st.chi2_contingency(by_category.to_numpy(), correction=False)
v_category = stats.cramers_v(by_category)
category_rate = (by_category[1] / by_category.sum(axis=1)).sort_values()
category_test = stats.Result(
    "Chi-square test of independence",
    float(chi2),
    float(chi_p),
    "Cramér's V",
    v_category,
    stats.magnitude(v_category, "v"),
    assumptions=[
        ("every expected count is at least 5", bool(expected.min() >= 5), f"the smallest is {expected.min():,.0f}"),
        ("each purchase counted once", True, "one row per purchase"),
    ],
)
category_test.show(
    "Does fraud depend on the kind of merchant? Chi-square and Cramér's V",
    why="the chi-square test compares the frauds counted in each merchant category with what would be expected if category and "
    "fraud had nothing to do with each other. Cramér's V turns the result into a strength of association between 0 and 1, which, "
    "unlike the p-value, does not grow with the number of rows.",
    good="V above 0.1 for a column to be worth much on its own; here the question is also which categories stand out.",
    bad="concluding from p < 0.001 alone that the column is a strong predictor.",
    here=f"The fraud rate goes from {category_rate.iloc[0]:.2%} in {category_rate.index[0]} to {category_rate.iloc[-1]:.2%} in {category_rate.index[-1]}, "
    f"{category_rate.iloc[-1] / category_rate.iloc[0]:.0f} times more. V is {v_category:.3f}: the association is real and, taken over all purchases, weak, because in every category "
    "almost everything is genuine. A rare outcome caps V; the ratio between categories is the useful reading.",
    plain="some kinds of shop attract far more fraud than others, but knowing the kind of shop alone tells you little about one purchase.",
    topics=["Cramér's V"],
)

# %% [markdown]
# ### The frauds that no column shows
#
# The charts above describe the stolen cards. The simulator also planted rings: accounts that are in on it, buying at
# merchants that are in on it. Their purchases were built to look ordinary.

# %%
columns = ["amount", "foreign", "new_device"]
look = (
    seen.assign(online=(seen["channel"] == "online").astype(int), night=(hour < 6).astype(int))
    .groupby(seen_kind)[columns + ["online", "night"]]
    .mean()
    .loc[["legit", "ring", "stolen card"]]
)
guide(look.rename(index={"legit": "genuine"}).round(2).reset_index(names="purchases (simulator's truth)"))
ring_id = int(pd.Series(truth.loc[is_train & (kind == "ring"), "ring"]).value_counts().index[0])
members = tx[(truth["ring"] == ring_id).to_numpy()]
shops = members["merchant"].unique()
around = tx[tx["merchant"].isin(shops) & is_train]
ordinary_shop = int(seen["merchant"].value_counts().index[400])
around_ordinary = seen[seen["merchant"] == ordinary_shop].head(60)
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
for ax, frame, title in (
    (axes[0], around, f"Ring {ring_id}: {around['account'].nunique()} accounts, {len(shops)} merchants in succession"),
    (axes[1], around_ordinary, "An ordinary merchant and 60 of its purchases"),
):
    net = nx.Graph()
    net.add_edges_from((f"a{a}", f"m{m}") for a, m in zip(frame["account"], frame["merchant"]))
    pos = nx.spring_layout(net, seed=SEED, k=0.5)
    accounts_, merchants_ = [n for n in net if n.startswith("a")], [n for n in net if n.startswith("m")]
    nx.draw_networkx_edges(net, pos, ax=ax, edge_color=GREY, width=0.8, alpha=0.7)
    nx.draw_networkx_nodes(net, pos, nodelist=accounts_, ax=ax, node_color=BLUE, node_size=28)
    nx.draw_networkx_nodes(net, pos, nodelist=merchants_, ax=ax, node_color=ORANGE, node_size=140, node_shape="s")
    ax.set_title(title, loc="left"), ax.axis("off")
plt.show()
shared = members.groupby("account")["merchant"].nunique()  # the ring's own accounts and how many of its merchants each used
explain(
    "The frauds that no column shows",
    why="a model that looks at one purchase at a time can only find fraud that makes the purchase itself unusual. Organised "
    "fraud is built so that each purchase looks normal. What gives it away is the pattern of who buys where: the same few "
    "accounts appearing at one short-lived merchant after another.",
    good="for the analyst: knowing which kinds of fraud each source of information can and cannot reveal, before choosing a model.",
    bad="judging a fraud model by one overall number, when one kind of fraud may be caught entirely and another not at all.",
    here=f"ring purchases average {usd(look.loc['ring', 'amount'])} (genuine: {usd(look.loc['legit', 'amount'])}, an amount that is ordinary for the shops involved), "
    f"{look.loc['ring', 'foreign']:.0%} are abroad and {look.loc['ring', 'new_device']:.0%} come from a new device: nothing to flag. The left-hand chart shows ring {ring_id} and everyone who "
    f"bought at its merchants (blue dots are accounts, orange squares merchants): {len(shared)} accounts belong to the ring and {int((shared > 1).sum())} of them bought at more than one of its "
    f"{len(shops)} merchants, which chains the merchants together. An ordinary merchant, on the right, is a star: many customers who have nothing else in common. "
    "Chapter 7 gives the models this picture.",
    plain="each purchase of a fraud ring looks innocent. The giveaway is that the same small group keeps turning up at the same odd shops.",
)

# %% [markdown]
# ### The loan book

# %%
by_quarter = loans.groupby("quarter")["default"].mean()
by_group = loans[loans["quarter"] < sim.DRIFT_FROM].groupby("group")["default"].mean()
by_district = loans[loans["quarter"] < sim.DRIFT_FROM].groupby("district")["default"].mean().sort_values()
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3), gridspec_kw={"width_ratios": [2, 1, 1.3]})
axes[0].plot(by_quarter.index, by_quarter, marker="o", color=BLUE)
axes[0].axvspan(sim.DRIFT_FROM - 0.5, sim.QUARTERS + 0.5, color=AMBER, alpha=0.15), axes[0].text(
    sim.DRIFT_FROM - 0.3, by_quarter.max(), "downturn", fontsize=8, va="top"
)
axes[0].set_xlabel("quarter of the application"), axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[
    0
].set_title("Share of loans that default", loc="left")
axes[1].bar(by_group.index, by_group, color=[BLUE, ORANGE]), axes[1].yaxis.set_major_formatter(
    lambda v, _: f"{v:.0%}"
), axes[1].set_title("By group (quarters 1-8)", loc="left")
axes[2].bar(by_district.index, by_district, color=GREY), axes[2].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[
    2
].set_title("By district (quarters 1-8)", loc="left")
plt.show()
early_rate, late_rate = float(loans.loc[loans["quarter"] < sim.DRIFT_FROM, "default"].mean()), float(
    loans.loc[loans["quarter"] >= sim.DRIFT_FROM, "default"].mean()
)
explain(
    "Delinquency rate",
    why="the share of loans that went 90 or more days past due is the first number a lender watches: it is the outcome the credit "
    "model predicts, and the yardstick for every policy later on. Looking at it over time and across groups before modelling "
    "shows what the model will have to cope with.",
    good="a stable rate over time, so that a model trained on the past describes the future.",
    bad="a rate that moves with the economy or differs between groups: the first breaks the model's calibration, the second raises a fairness question.",
    here=f"{early_rate:.1%} of the loans of quarters 1 to 8 defaulted, and {late_rate:.1%} of those of quarters 9 to 12: the simulator's downturn. Group B defaults at "
    f"{by_group['B']:.1%} against {by_group['A']:.1%} for group A, and the outer district at {by_district.iloc[-1]:.1%}. The simulator gives the group no effect of its own: the gap comes from lower "
    "incomes, shorter credit histories and a smaller savings cushion, which is not in the data. Chapter 11 measures what that does to the approvals.",
    plain="about one loan in ten goes bad, more when the economy turns, and more in one group for reasons the bank can only partly see.",
    topics=["delinquency rate"],
)

# %% [markdown]
# ## 5 · Statistical tests: is the difference real, and what can go wrong when testing
#
# Two questions come up again and again in this project: do two groups of numbers come from the same distribution, and
# how often does a test give the wrong answer? This chapter answers both with the data, before any model.

# %%
chapter("5 · Statistical tests: is the difference real, and what can go wrong when testing")
ks_amount = st.ks_2samp(fraud["amount"], genuine["amount"])
early, late = loans[loans["quarter"] < sim.DRIFT_FROM], loans[loans["quarter"] >= sim.DRIFT_FROM]
numeric_loan = [
    "income",
    "debt_to_income",
    "utilisation",
    "inquiries_6m",
    "credit_history_months",
    "employment_years",
    "loan_amount",
]
shift = pd.DataFrame(
    [
        {
            "column": c,
            "KS distance": st.ks_2samp(early[c].dropna(), late[c].dropna()).statistic,
            "p-value": st.ks_2samp(early[c].dropna(), late[c].dropna()).pvalue,
            "median before": early[c].median(),
            "median after": late[c].median(),
        }
        for c in numeric_loan
    ]
).sort_values("KS distance", ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.5))
for values, colour, label in ((genuine["amount"], BLUE, "genuine"), (fraud["amount"], ORANGE, "fraud")):
    v = np.sort(np.log(values.to_numpy()))
    axes[0].plot(v, np.linspace(0, 1, len(v)), color=colour, label=label)
grid = np.log(np.sort(np.r_[genuine["amount"], fraud["amount"]]))
gap_at = grid[
    np.argmax(
        np.abs(
            np.searchsorted(np.sort(np.log(fraud["amount"])), grid, "right") / len(fraud)
            - np.searchsorted(np.sort(np.log(genuine["amount"])), grid, "right") / len(genuine)
        )
    )
]
axes[0].axvline(gap_at, color=INK, ls="--", lw=1), axes[0].set_xticks(
    np.log([1, 10, 100, 1000]), ["$1", "$10", "$100", "$1,000"]
)
axes[0].set_ylabel("share of purchases at or below"), axes[0].legend(frameon=False, fontsize=8), axes[0].set_title(
    "Amounts: the largest gap between the two curves", loc="left"
)
top = shift.iloc[0]["column"]
values = np.arange(0, 9)
axes[1].bar(values - 0.2, [np.mean(early[top] == v) for v in values], width=0.4, color=BLUE, label="quarters 1-8")
axes[1].bar(values + 0.2, [np.mean(late[top] == v) for v in values], width=0.4, color=AMBER, label="quarters 9-12")
axes[1].set_xlabel(top), axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].legend(
    frameon=False, fontsize=8
)
axes[1].set_title("The loan column that changed most between periods", loc="left")
plt.show()
guide(shift.assign(**{"KS distance": shift["KS distance"].round(3), "p-value": shift["p-value"].map(stats.fmt_p)}).round(3))
ks_result = stats.Result(
    "Two-sample Kolmogorov-Smirnov",
    float(ks_amount.statistic),
    float(ks_amount.pvalue),
    "KS distance",
    float(ks_amount.statistic),
    (
        "large"
        if ks_amount.statistic > 0.4
        else "medium" if ks_amount.statistic > 0.2 else "small" if ks_amount.statistic > 0.1 else "negligible"
    ),
    assumptions=[
        ("the two samples do not share cases", True, "a purchase is fraud or genuine"),
        (
            "values are continuous, without ties",
            True,
            "dollars and cents; for counts such as inquiries the p-value is conservative",
        ),
    ],
)
ks_result.show(
    "Two-sample Kolmogorov-Smirnov test",
    why="it compares two samples through their cumulative curves and reports the largest vertical gap between them, a number "
    "between 0 (identical) and 1 (no overlap). It needs no assumption about the shape of the data. It is used for two jobs here: "
    "measuring how well a column or a score separates bad from good, and checking whether a column still looks the way it did "
    "when the model was trained.",
    good="for separation, a large distance (credit scores are usually judged good above 0.3). For stability, a small one (under 0.1).",
    bad="for stability, a distance above 0.1 on a column the model uses: the population has moved or the column's meaning has changed.",
    here=f"For amounts, the two curves are furthest apart at {usd(np.exp(gap_at))}: the share of genuine purchases below it exceeds the share of frauds below it by "
    f"{ks_amount.statistic * 100:.0f} percentage points. For stability between the two lending periods, {top} moves most (distance {shift.iloc[0]['KS distance']:.2f}; its median goes from "
    f"{shift.iloc[0]['median before']:.0f} to {shift.iloc[0]['median after']:.0f}); every other column stays under 0.1 (the next is {shift.iloc[1]['column']}, {shift.iloc[1]['KS distance']:.2f}). "
    f"With {len(late):,} applications in the later period, {int((shift['p-value'] < 0.05).sum())} of the {len(shift)} columns differ 'significantly', down to a distance of "
    f"{shift.loc[shift['p-value'] < 0.05, 'KS distance'].min():.3f}: the distance is what is read, not the p-value. Chapter 8 shows what the shift in {top} does to the credit model.",
    plain="lay the two piles of numbers side by side and measure the widest gap. A big gap between frauds and genuine purchases is good news; a big gap between last year and this year is a warning.",
    topics=["two-sample Kolmogorov-Smirnov test"],
)

# %%
rng = np.random.default_rng(SEED)
pool = genuine["amount"].to_numpy()
sizes_n, shift_size, runs = [100, 300, 1000, 3000], 1.15, 300
false_alarms = np.mean([st.ks_2samp(rng.choice(pool, 300), rng.choice(pool, 300)).pvalue < 0.05 for _ in range(runs)])
power = {
    n: np.mean([st.ks_2samp(rng.choice(pool, n), rng.choice(pool, n) * shift_size).pvalue < 0.05 for _ in range(runs)])
    for n in sizes_n
}
rule_train = pd.crosstab(pd.Series(rule_blocks[is_train], name="rule"), pd.Series(y[is_train], name="fraud"))
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.3))
axes[0].bar(
    ["no real difference:\nfalse alarms (type I)"]
    + [f"real difference, n = {n:,}:\nmisses (type II)" for n in (100, 3000)],
    [false_alarms, 1 - power[100], 1 - power[3000]],
    color=[ORANGE, GREY, GREY],
)
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[0].tick_params(axis="x", labelsize=7.5), axes[0].set_title(
    "How often the test is wrong", loc="left"
)
axes[1].plot(sizes_n, [power[n] for n in sizes_n], marker="o", color=BLUE), axes[1].set_xscale("log"), axes[1].set_xlabel(
    "purchases in each sample"
)
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].set_title(
    f"Chance of detecting a real {shift_size - 1:.0%} rise in amounts (power)", loc="left"
)
plt.show()
explain(
    "Type I and type II errors",
    why="any yes/no decision made from data can be wrong in two ways. A type I error is a false alarm: saying there is something "
    "when there is nothing. A type II error is a miss: saying there is nothing when there is something. A test fixes the first at "
    "the significance level (5% here); the second depends on how big the real difference is and on how much data there is. The "
    "same two errors are the fraud desk's false blocks and missed frauds, and the credit desk's wrongly declined and wrongly "
    "approved loans.",
    good="knowing both error rates and what each costs, then choosing the trade-off on purpose.",
    bad="controlling only one of them. A test with too little data 'finds nothing' and proves nothing; a fraud rule tuned only to avoid complaints lets the fraud through.",
    here=f"two samples of 300 genuine amounts drawn from the same pool were declared different in {false_alarms:.0%} of {runs} repetitions (the test promises 5% of false alarms). When the "
    f"second sample really is {shift_size - 1:.0%} larger, the test notices in {power[100]:.0%} of the repetitions with 100 purchases per sample (it misses {1 - power[100]:.0%}), and in "
    f"{power[3000]:.0%} with 3,000. In the business the same table reads: during months 1 to 4 today's rule made {int(rule_train.loc[True, 0]):,} type I errors (genuine purchases blocked) and "
    f"{int(rule_train.loc[False, 1]):,} type II errors (frauds let through). A false block costs {usd(sim.COST_FALSE_BLOCK)}; the frauds let through cost {usd(rule_now['fraud loss suffered'])}.",
    plain="a smoke alarm can ring when there is no fire, or stay silent when there is one. You choose how sensitive to make it knowing that fixing one mistake makes the other more likely.",
    topics=["type I and type II errors"],
)
dev = loans[loans["quarter"] < sim.DRIFT_FROM]
bad_by_group = dev.groupby("group")["default"].agg(["sum", "size"])
default_gap = fairness.two_proportions(
    int(bad_by_group.loc["B", "sum"]),
    int(bad_by_group.loc["B", "size"]),
    int(bad_by_group.loc["A", "sum"]),
    int(bad_by_group.loc["A", "size"]),
)
default_gap.show(
    "Do the two groups default at different rates? Two-proportion z-test",
    why="chapter 4 showed different default rates for the two groups of the sensitive attribute. Before building anything on that, "
    "the test asks whether the gap could be chance, and Cohen's h says how large it is.",
    good="knowing the size of the gap before modelling, because a model trained on these outcomes will reproduce it.",
    bad="ignoring it: a model can penalise a group through other columns even when the group itself is never given to it.",
    here=f"Group B defaults at {default_gap.extra['pa']:.1%} and group A at {default_gap.extra['pb']:.1%}, a gap of {default_gap.ci[0]:.1%} to {default_gap.ci[1]:.1%}. It is not chance, and "
    f"the effect is {default_gap.effect_size}. The gap is real in the outcomes, so a credit model that is accurate will approve group B less often. Whether that is acceptable, and "
    "what it costs to narrow it, is the subject of chapter 11.",
    plain="one group really does repay a little less often. The model will notice, and the bank has to decide what to do about that.",
)

# %% [markdown]
# ## 6 · Preparing the data without cheating
#
# Three rules decide whether the results of the next chapters can be believed: the exam must come after the training in
# time, a column may only use what the bank knew at the moment of the decision, and anything learned from the data
# (a bin, an average, an invented row) must be learned from training rows only.

# %%
chapter("6 · Preparing the data without cheating")
loan_rng = np.random.default_rng(SEED)
in_development = (loans["quarter"] < sim.DRIFT_FROM).to_numpy()
loan_train = in_development & (loan_rng.uniform(size=len(loans)) < 0.7)  # 70% of quarters 1-8, at random
loan_holdout = in_development & ~loan_train  # out-of-sample: the other 30% of the same quarters
loan_later = ~in_development  # out-of-time: quarters 9-12
splits = pd.DataFrame(
    [
        ("purchases", "train", "months 1-4", int(is_train.sum()), int(y[is_train].sum()), "learn"),
        (
            "purchases",
            "validation (out-of-time)",
            "month 5",
            int(is_valid.sum()),
            int(y[is_valid].sum()),
            "choose between models, calibrate",
        ),
        (
            "purchases",
            "exam (out-of-time)",
            "month 6",
            int(is_exam.sum()),
            int(y[is_exam].sum()),
            "opened once, in chapter 8",
        ),
        (
            "loans",
            "train",
            "70% of quarters 1-8",
            int(loan_train.sum()),
            int(loans.loc[loan_train, "default"].sum()),
            "learn",
        ),
        (
            "loans",
            "hold-out (out-of-sample)",
            "30% of quarters 1-8",
            int(loan_holdout.sum()),
            int(loans.loc[loan_holdout, "default"].sum()),
            "choose between models",
        ),
        (
            "loans",
            "later period (out-of-time)",
            "quarters 9-12",
            int(loan_later.sum()),
            int(loans.loc[loan_later, "default"].sum()),
            "opened in chapter 8",
        ),
    ],
    columns=["table", "part", "when", "rows", "bad cases", "used to"],
)
guide(splits)
shuffled = np.random.default_rng(SEED).uniform(size=len(tx)) < 0.8  # what a random 80/20 split would do
fraud_cards_random = set(tx["account"][shuffled & (y == 1)])
fraud_cards_time = set(tx["account"][is_train & (y == 1)])
leak_random = float(np.mean([a in fraud_cards_random for a in tx["account"][~shuffled & (y == 1)]]))
leak_time = float(np.mean([a in fraud_cards_time for a in tx["account"][is_valid & (y == 1)]]))
explain(
    "Out-of-time and out-of-sample",
    why="a model is used on the future. An out-of-sample test sets rows aside at random from the same period as the training "
    "rows: it checks that the model did not memorise them. An out-of-time test uses a later period: it also checks that what was "
    "learned still holds when fraudsters change tactics and the economy turns. Fraud needs the second for one more reason: frauds "
    "come in bursts, and a random split puts purchases of the same burst on both sides.",
    good="results that hold out-of-time. A drop from out-of-sample to out-of-time is the honest measure of how fast the model ages.",
    bad="a random split on data with a time order: the test rewards the model for recognising cases it has, in effect, already seen.",
    here=f"with a random 80/20 split, {leak_random:.0%} of the frauds in the test part are on a card that also has a fraud in the training part: the model would be tested on the "
    f"other half of bursts it trained on. Splitting by date, that share is {leak_time:.0%}. Purchases are therefore split by month, and loans both ways: a random 30% of quarters 1 to 8 "
    "(out-of-sample) and the whole of quarters 9 to 12 (out-of-time). Chapter 8 compares the two.",
    plain="to know if a student learned, give an exam with new questions (out-of-sample). To know if what they learned is still true next year, give the exam next year (out-of-time).",
    topics=["out-of-time", "out-of-sample"],
)

# %%
X = F.build(tx)
guide(
    pd.DataFrame(
        {
            "column the purchase model receives": [F.LABELS[c] for c in F.TABULAR],
            "built from": [
                "the purchase",
                "the purchase and the account's earlier purchases",
                "the purchase",
                "the purchase",
                "the purchase",
                "the purchase",
                "the purchase",
                "the purchase",
                "the purchase",
                "the account",
                "the account's last hour",
                "the account's last 24 hours",
                "the account's last 24 hours",
                "the account's previous purchase",
                "the account's history",
                f"frauds confirmed at that merchant at least {sim.LABEL_DELAY} days earlier",
                "the merchant",
            ],
        }
    )
)
ALERTS = 400  # purchases the fraud desk can review in a month


def measure(score: np.ndarray, mask: np.ndarray) -> dict:
    """How a ranking of purchases performs on one period: overall, at the desk's capacity, and by planted kind of fraud."""
    s, target, kinds = score[mask], y[mask], kind[mask]
    top = np.argsort(-s, kind="stable")[:ALERTS]
    flagged = np.zeros(len(s), bool)
    flagged[top] = True
    out = {
        "PR AUC": average_precision_score(target, s),
        "ROC AUC": roc_auc_score(target, s),
        f"precision@{ALERTS}": target[top].mean(),
        f"recall@{ALERTS}": target[top].sum() / target.sum(),
    }
    return out | {f"recall: {k}": flagged[kinds == k].mean() for k in KINDS}


scores, board = {}, {}
boost = M.boosted(SEED).fit(X[is_train], y[is_train])
scores[BOOST] = boost.predict_proba(X)[:, 1]
board[BOOST] = measure(scores[BOOST], is_valid)
merchant_rate = (
    pd.Series(y).groupby(tx["merchant"].to_numpy()).transform("mean").to_numpy()
)  # the leak: every label of the merchant, past and future, this purchase included
X_leaky = X.assign(merchant_risk=merchant_rate)
leaky = M.boosted(SEED).fit(X_leaky[is_train], y[is_train])
leaky_valid = measure(leaky.predict_proba(X_leaky)[:, 1], is_valid)
explain(
    "No column may know the future",
    why="the most tempting column in fraud is 'how much fraud has this merchant had?'. Computed carelessly over the whole table it "
    "includes frauds that had not happened yet, frauds that had happened but were not yet confirmed, and the purchase being "
    "scored. The model then looks brilliant in testing and fails in production, where none of that is available.",
    good="every column computed only from what was known at the moment of the purchase; a validation score that survives in production.",
    bad="a validation score that looks too good. A sudden jump after adding one column is the usual sign of a leak.",
    here=f"the honest column counts only frauds confirmed at least {sim.LABEL_DELAY} days before the purchase. With it, the boosted model reaches a PR AUC of {board[BOOST]['PR AUC']:.3f} on "
    f"month 5 and catches {board[BOOST]['recall: ring']:.0%} of ring frauds among its top {ALERTS}. Replacing it by the merchant's fraud rate over the whole table gives {leaky_valid['PR AUC']:.3f} and "
    f"{leaky_valid['recall: ring']:.0%}: the model simply reads which merchants turn out to be collusive. That score could never be reproduced on a live purchase.",
    plain="you cannot use tomorrow's newspaper to bet on today's match. Every clue the model gets must have been available at the moment of the purchase.",
)

# %%
graph = G.build(tx, len(bank.accounts), len(bank.merchants))
snapshots = int(len(np.unique(graph.node_week)))
in_graph = float(((graph.account_node >= 0) & (graph.merchant_node >= 0))[tx["time"].to_numpy() >= 7 * G.FIRST_WEEK].mean())
explain(
    "The graph, as the bank saw it each Monday",
    why="to use 'who buys where', accounts and merchants become the nodes of a graph and each account is joined to the merchants "
    "it bought from. The graph must obey the same rule as every other column: a purchase is scored with the graph as it stood "
    "before the purchase. A fresh snapshot is built every week from the four weeks before it, and confirmed frauds enter it "
    f"only after the {sim.LABEL_DELAY}-day delay.",
    good="a graph column that would have been available on the day: last week's graph for this week's purchases.",
    bad="building one graph from all six months and scoring early purchases with it: the ring's later purchases would point at its earlier ones.",
    here=f"{snapshots} weekly snapshots hold {len(graph.x):,} nodes and {graph.adjacency.nnz // 2:,} account-merchant links in total. {in_graph:.0%} of the purchases from week "
    f"{G.FIRST_WEEK} on have both their account and their merchant in the snapshot of their week; the others involve an account or a merchant with no purchase in the previous four weeks, and "
    "the models are told so.",
    plain="every Monday the bank redraws the map of who shops where, using only the last four weeks. This week's purchases are judged with Monday's map.",
)

# %%
LOAN_COLUMNS = [
    "debt_to_income",
    "past_delinquencies",
    "utilisation",
    "credit_history_months",
    "income",
    "term_months",
    "inquiries_6m",
    "employment_years",
    "home",
]
CUTS = {
    "past_delinquencies": [0.5, 1.5],
    "inquiries_6m": [0.5, 1.5, 2.5],
    "term_months": [30, 48],
}  # natural cut points for counts and terms
explorer = Scorecard(LOAN_COLUMNS + ["district"], cuts=CUTS).fit(loans[loan_train], loans.loc[loan_train, "default"])
iv = explorer.iv_.sort_values(ascending=False)
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
for ax, col in zip(axes[:2], ("utilisation", "past_delinquencies")):
    t = explorer.table_[explorer.table_["column"] == col]
    ax.bar(range(len(t)), t["woe"], color=np.where(t["woe"] >= 0, BLUE, ORANGE))
    ax.set_xticks(
        range(len(t)),
        [b.replace("(-inf, ", "≤ ").replace(", inf]", "+").replace("]", "") for b in t["bin"]],
        fontsize=7,
        rotation=20,
    )
    ax.axhline(0, color=INK, lw=0.8), ax.set_title(f"WoE of {col}", loc="left")
axes[2].barh(iv.index[::-1], iv.to_numpy()[::-1], color=[AMBER if c == "district" else GREY for c in iv.index[::-1]])
axes[2].axvline(0.02, color=INK, ls="--", lw=0.8), axes[2].axvline(0.1, color=INK, ls="--", lw=0.8), axes[2].set_title(
    "Information value of each column", loc="left"
)
plt.show()
guide(explorer.table_[explorer.table_["column"] == "utilisation"][["bin", "n", "bad rate", "woe", "iv"]].round(3))
util = explorer.table_[explorer.table_["column"] == "utilisation"]
explain(
    "Weight of evidence and information value",
    why="a scorecard does not use a column's raw value. It cuts the column into bins and replaces each bin by its weight of evidence: "
    "the logarithm of (share of all good payers in the bin) over (share of all bad payers in the bin). Positive means safer than "
    "average, negative riskier. This handles curves, outliers and missing values in one step, and keeps the model readable. The "
    "information value adds up, over the bins, how differently good and bad payers are spread: one number per column that says "
    "how much it tells about default.",
    good="WoE that rises or falls steadily across the bins of a numeric column, and an IV between 0.1 and 0.5 (useful). Above 0.5 is suspicious: often a leak.",
    bad="WoE that zigzags (too many bins, or noise) and an IV under 0.02 (the column says nothing).",
    here=f"the bins and their WoE are learned from the {int(loan_train.sum()):,} training applications only. For utilisation the WoE goes from {util['woe'].iloc[0]:+.2f} in the lowest bin "
    f"({util['bad rate'].iloc[0]:.1%} default) to {util['woe'].iloc[-1]:+.2f} in the highest ({util['bad rate'].iloc[-1]:.1%}), and most of the fall is in the last bin, as the simulator planted (risk rises "
    f"above 60% utilisation). By IV the strongest columns are {iv.index[0]} ({iv.iloc[0]:.2f}), {iv.index[1]} ({iv.iloc[1]:.2f}) and {iv.index[2]} ({iv.iloc[2]:.2f}); "
    f"{', '.join(iv.index[iv < 0.02])} fall under 0.02. District scores {iv['district']:.2f}: it predicts default although the simulator gives it no effect, because it stands in for the "
    "savings cushion the bank cannot see and for the sensitive group. It is left out of the scorecard for now; chapter 11 measures what including it would do.",
    plain="for each answer on the form we note whether people who gave it repaid more or less often than average, and we add up how much each question tells us.",
    topics=["WoE and IV (weight of evidence, information value)"],
)

# %% [markdown]
# ## 7 · The models: from a rule to a graph network
#
# The purchase models come first, in the order of the information they need: nothing but today's rule, then detectors
# that need no labels, then models that learn from confirmed frauds, then models that also see the graph. The loan
# models close the chapter. Every model is scored on month 5, which none of them has seen.

# %%
chapter("7 · The models: from a rule to a graph network")
scaler = StandardScaler().fit(X.loc[is_train, F.NUMERIC])
Z = scaler.transform(X[F.NUMERIC]).astype(np.float32)  # the same columns on one scale, for methods that measure distances
scores[RULE] = (
    rule_blocks.astype(float) + amount / 1e7
)  # the rule says yes or no; among its alerts the desk looks at the largest first
logit = LogisticRegression(C=1.0, max_iter=400).fit(Z[is_train], y[is_train])
scores[LOGIT] = logit.predict_proba(Z)[:, 1]
board[RULE], board[LOGIT] = measure(scores[RULE], is_valid), measure(scores[LOGIT], is_valid)
floor_rate = float(y[is_valid].mean())
guide(pd.DataFrame(board).T.loc[[RULE, LOGIT, BOOST]].astype(float).round(3).reset_index(names="model, on month 5"))
explain(
    "The baseline and the benchmark",
    why="a model is only good compared with something. The baseline is what the bank does today, with no model: any model that "
    "does not beat it is not worth deploying. The benchmark is a standard, well-understood model on the same columns: it tells "
    "how much of a more complex model's result comes from the columns, and how much from the complexity.",
    good="a clear gain over the baseline, and a stated reason for every step up in complexity beyond the benchmark.",
    bad="comparing a new model only with 'no model at all', or only with last year's version of itself.",
    here=f"on month 5 a detector that ranked purchases at random would score a PR AUC of {floor_rate:.4f} (the fraud rate). Today's rule scores {board[RULE]['PR AUC']:.3f} and, if the desk reviews "
    f"its {ALERTS} largest alerts, {board[RULE][f'precision@{ALERTS}']:.0%} of them are fraud. A logistic regression on the 16 purchase columns reaches {board[LOGIT]['PR AUC']:.3f} and "
    f"{board[LOGIT][f'precision@{ALERTS}']:.0%}; gradient boosting on the same columns, {board[BOOST]['PR AUC']:.3f} and {board[BOOST][f'precision@{ALERTS}']:.0%}. By kind of fraud, the logistic "
    f"regression finds {board[LOGIT]['recall: stolen card']:.0%} of stolen-card purchases and {board[LOGIT]['recall: ring']:.0%} of ring purchases among its top {ALERTS}.",
    plain="first measure what the current rule achieves and what a simple, standard model achieves. Everything fancier has to beat those two.",
    topics=["baseline", "benchmark"],
)

# %% [markdown]
# ### Detectors that need no labels
#
# A new bank, or a new product, has no confirmed frauds to learn from. An anomaly detector only needs purchases: it
# learns what ordinary looks like and scores how far each purchase is from it. Four of them are tried on the same
# 16 columns. They are judged the way an analyst would experience them: of the purchases flagged first, how many are fraud?

# %%
detector_rng = np.random.default_rng(SEED)
train_rows = np.flatnonzero(is_train)
found, detector_scores = [], {}
for name, model in M.detectors(SEED).items():
    start = time.time()
    rows = detector_rng.choice(train_rows, M.DETECTOR_ROWS[name], replace=False)
    M.fit_detector(name, model, Z[rows])
    s = np.zeros(len(tx))
    s[is_valid] = M.unusualness(name, model, Z[is_valid])
    detector_scores[name] = s
    found.append(
        {"detector": name, "training purchases": M.DETECTOR_ROWS[name], "seconds": round(time.time() - start, 1)}
        | measure(s, is_valid)
    )
found = pd.DataFrame(found).set_index("detector")
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.4))
compare_models = pd.concat(
    [found[["PR AUC", f"precision@{ALERTS}"]], pd.DataFrame(board).T.loc[[RULE, BOOST], ["PR AUC", f"precision@{ALERTS}"]]]
)
compare_models.plot.barh(ax=axes[0], color=[BLUE, GREY], width=0.75)
axes[0].invert_yaxis(), axes[0].legend(frameon=False, fontsize=8), axes[0].set_title(
    "Month 5: detectors, today's rule and the supervised model", loc="left"
)
found[[f"recall: {k}" for k in KINDS]].rename(columns=lambda c: c.replace("recall: ", "")).plot.bar(
    ax=axes[1], color=[ORANGE, PINK, GREEN], width=0.75, rot=0
)
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].legend(frameon=False, fontsize=8), axes[1].tick_params(
    axis="x", labelsize=8
)
axes[1].set_title(f"Share of each kind of fraud among the top {ALERTS}", loc="left")
plt.show()
guide(found.drop(columns=["ROC AUC", f"recall@{ALERTS}"]).round(3).reset_index())
best_detector = found["PR AUC"].idxmax()
explain(
    "Judging a detector: precision at k and the area under the precision-recall curve",
    why="a detector produces a ranking, from most to least unusual. Precision at k asks: of the k purchases at the top, what share "
    "is fraud? It is what an analyst with time for k cases sees. The area under the precision-recall curve (PR AUC) summarises the "
    "whole ranking in one number. Unlike the ROC curve it is not flattered by the hundreds of thousands of easy genuine purchases: "
    "a detector that ranks at random scores the fraud rate, not 0.5.",
    good="precision at k far above the fraud rate, and a PR AUC many times its floor.",
    bad="reporting ROC AUC alone on rare events: 0.95 can coexist with nine false alarms for every fraud found.",
    here=f"the floor on month 5 is {floor_rate:.4f}. The best detector, {best_detector}, reaches a PR AUC of {found.loc[best_detector, 'PR AUC']:.3f} and {found.loc[best_detector, f'precision@{ALERTS}']:.0%} of its "
    f"top {ALERTS} are fraud, without ever seeing a label; today's rule is at {board[RULE][f'precision@{ALERTS}']:.0%} and the supervised model at {board[BOOST][f'precision@{ALERTS}']:.0%}. Its ROC AUC is "
    f"{found.loc[best_detector, 'ROC AUC']:.3f} and the supervised model's {board[BOOST]['ROC AUC']:.3f}: on that scale the two look "
    f"{'close' if board[BOOST]['ROC AUC'] - found.loc[best_detector, 'ROC AUC'] < 0.1 else 'far apart'}, while the PR AUC shows the real distance.",
    plain="if the analyst can check 400 purchases, how many of those 400 are really fraud? That is the number that matters.",
    topics=["precision@k (anomalies)", "PR AUC (anomalies)"],
)
row = lambda name: found.loc[name]  # noqa: E731
kinds_found = lambda name: ", ".join(f"{row(name)[f'recall: {k}']:.0%} of {k}" for k in KINDS)  # noqa: E731
explain(
    "Isolation Forest",
    why="it builds many random trees that split the purchases on random columns at random values. An unusual purchase ends up alone "
    "after a few splits; an ordinary one needs many. The average number of splits needed is the score. It is fast, needs no "
    "scaling and copes with many columns.",
    good="anomalies that are unusual on a few columns at once: a large amount, at night, from a new device.",
    bad="anomalies that are ordinary on every column, and data where 'unusual' is not the same as 'bad'.",
    here=f"trained on {M.DETECTOR_ROWS['Isolation Forest']:,} unlabelled purchases in {row('Isolation Forest')['seconds']:.1f} s, its top {ALERTS} contain {kinds_found('Isolation Forest')}. "
    f"PR AUC {row('Isolation Forest')['PR AUC']:.3f}.",
    plain="play twenty questions with random questions: the odd purchases are the ones you can single out after very few.",
    topics=["Isolation Forest"],
)
explain(
    "Local outlier factor (LOF)",
    why="it compares how crowded the neighbourhood of a purchase is with how crowded its neighbours' neighbourhoods are. A purchase "
    "in a much emptier spot than its neighbours gets a high score. 'Local' is the point: a 300-dollar purchase is ordinary among "
    "travel purchases and odd among coffee purchases.",
    good="data with groups of different density, and moderate size.",
    bad="hundreds of thousands of rows (it compares each purchase with stored ones) and many columns, where distances lose meaning.",
    here=f"it can only afford {M.DETECTOR_ROWS['LOF']:,} training purchases ({row('LOF')['seconds']:.1f} s). Its top {ALERTS} contain {kinds_found('LOF')}. PR AUC {row('LOF')['PR AUC']:.3f}.",
    plain="someone standing alone at a party is noticeable only if the people nearest to them are standing in groups.",
    topics=["LOF (local outlier factor)"],
)
explain(
    "One-Class SVM",
    why="it draws the tightest boundary it can around the bulk of the purchases, allowing a small share (1% here) to fall outside. "
    "The distance to the boundary is the score. It was the standard detector before isolation forests.",
    good="a few thousand rows of clean, scaled data with one compact 'normal' region.",
    bad="large data (its cost grows with the square of the number of rows) and normal behaviour that comes in several shapes.",
    here=f"trained on {M.DETECTOR_ROWS['One-Class SVM']:,} purchases ({row('One-Class SVM')['seconds']:.1f} s). Its top {ALERTS} contain {kinds_found('One-Class SVM')}. PR AUC {row('One-Class SVM')['PR AUC']:.3f}.",
    plain="draw a fence around where ordinary purchases live; whatever is outside the fence is suspect.",
    topics=["One-Class SVM"],
)
explain(
    "Autoencoder",
    why="a small neural network is trained to squeeze each purchase through a narrow middle layer (4 numbers here) and rebuild its 16 "
    "columns on the other side. It learns to rebuild ordinary purchases well, because they are what it mostly sees. A purchase it "
    "rebuilds badly does not follow the usual relations between columns, and the rebuilding error is the score.",
    good="many rows and relations between columns that are too complex for distance-based methods.",
    bad="small data, and anomalies that follow the usual relations between columns.",
    here=f"trained on {M.DETECTOR_ROWS['Autoencoder']:,} purchases ({row('Autoencoder')['seconds']:.1f} s). Its top {ALERTS} contain {kinds_found('Autoencoder')}. PR AUC {row('Autoencoder')['PR AUC']:.3f}. "
    f"All four detectors share one blind spot: ring purchases ({found['recall: ring'].max():.0%} at best), which are ordinary by construction. And all four do well on the takeover purchases "
    f"({found['recall: takeover'].min():.0%} to {found['recall: takeover'].max():.0%}), a kind of fraud that did not exist in the training months: a detector does not need to have seen a fraud to find it strange.",
    plain="ask someone to summarise each purchase in four words and then rebuild it from the summary. Purchases that come back garbled are the strange ones.",
    topics=["autoencoder for anomalies"],
)

# %% [markdown]
# ### Learning from confirmed frauds when they are 3 in 1,000
#
# With labels, the boosted model of chapter 6 already beats every detector. The question now is what to do about the
# imbalance. Seven recipes are tried on the same model and the same columns: leave the data alone, change which rows
# the model sees (three ways), or change what each row counts for (three ways).

# %%
X_train, y_train = X[is_train].to_numpy(), y[is_train]
ratio = float((y_train == 0).sum() / (y_train == 1).sum())
miss_cost = np.where(
    y_train == 1, amount[is_train] / sim.COST_FALSE_BLOCK, 1.0
)  # a missed fraud costs its amount; a false block costs 12 dollars
recipes = {
    "as it is": lambda: M.boosted(SEED).fit(X_train, y_train),
    "undersampling (1 fraud : 10 genuine)": lambda: M.boosted(SEED).fit(*imbalance.undersample(X_train, y_train, 10, SEED)),
    "oversampling (1 : 10)": lambda: M.boosted(SEED).fit(*imbalance.oversample(X_train, y_train, 10, SEED)),
    "SMOTE (1 : 10)": lambda: M.boosted(SEED).fit(*imbalance.smote(X_train, y_train, 10, 5, SEED)),
    "class weighting": lambda: M.boosted(SEED, scale_pos_weight=ratio).fit(X_train, y_train),
    "focal loss": lambda: M.boosted(SEED, objective=imbalance.focal_objective(2.0, 0.25)).fit(X_train, y_train),
    "cost-sensitive (weight = dollars at stake)": lambda: M.boosted(SEED).fit(X_train, y_train, sample_weight=miss_cost),
}
valid_amount = amount[is_valid]
study, recipe_scores = [], {}
for name, make in recipes.items():
    start = time.time()
    fitted = make()
    raw = fitted.predict(X[is_valid].to_numpy(), output_margin=True)
    p = 1 / (1 + np.exp(-raw))
    recipe_scores[name] = p
    top = np.argsort(-p, kind="stable")[:ALERTS]
    by_value = np.argsort(-p * valid_amount, kind="stable")[:ALERTS]  # the same alerts, ranked by expected dollars
    study.append(
        {
            "recipe": name,
            "seconds": round(time.time() - start, 1),
            "PR AUC": average_precision_score(y[is_valid], p),
            f"frauds in the top {ALERTS}": int(y[is_valid][top].sum()),
            "fraud dollars caught (ranking by expected loss)": float(
                valid_amount[by_value][y[is_valid][by_value] == 1].sum()
            ),
            "predicted fraud rate": float(p.mean()),
            "times the real rate": float(p.mean() / floor_rate),
        }
    )
study = pd.DataFrame(study).set_index("recipe")
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
study["PR AUC"].plot.barh(ax=axes[0], color=BLUE), axes[0].invert_yaxis(), axes[0].set_title(
    "PR AUC on month 5", loc="left"
), axes[0].set_ylabel("")
study["times the real rate"].plot.barh(ax=axes[1], color=ORANGE), axes[1].invert_yaxis(), axes[1].set_xscale("log"), axes[
    1
].axvline(1, color=INK, lw=0.8)
axes[1].set_yticks([]), axes[1].set_ylabel(""), axes[1].set_title("Predicted fraud rate ÷ real rate (log)", loc="left")
(study["fraud dollars caught (ranking by expected loss)"] / 1e3).plot.barh(ax=axes[2], color=GREEN), axes[
    2
].invert_yaxis(), axes[2].set_yticks([]), axes[2].set_ylabel("")
axes[2].set_title(f"Fraud dollars in the top {ALERTS}, thousands", loc="left")
plt.show()
guide(
    study.assign(
        **{
            "fraud dollars caught (ranking by expected loss)": study["fraud dollars caught (ranking by expected loss)"].map(
                usd
            ),
            "predicted fraud rate": study["predicted fraud rate"].map("{:.2%}".format),
        }
    )
    .round(3)
    .reset_index()
)
plain_recipe = study.loc["as it is"]
versus = lambda name: f"{study.loc[name, 'PR AUC']:.3f} against {plain_recipe['PR AUC']:.3f}"  # noqa: E731
inflated = (
    lambda name: f"{study.loc[name, 'predicted fraud rate']:.1%} of purchases ({study.loc[name, 'times the real rate']:.1f} times the real rate of month 5; the plain model says {plain_recipe['times the real rate']:.1f} times)"
)  # noqa: E731
explain(
    "Undersampling",
    why="throw away most of the genuine purchases, so that the model trains on a table where fraud is one row in eleven instead of "
    "one in three hundred. Training becomes much faster. The price: information about genuine purchases is discarded, and the "
    "model's probabilities now describe the reduced table, not reality.",
    good="very large data where training time is the constraint, and decisions that only need a ranking.",
    bad="using its probabilities as they come: they are far too high.",
    here=f"it trains in {study.loc['undersampling (1 fraud : 10 genuine)', 'seconds']:.1f} s instead of {plain_recipe['seconds']:.1f} s. PR AUC {versus('undersampling (1 fraud : 10 genuine)')}. "
    f"It believes fraud is {inflated('undersampling (1 fraud : 10 genuine)')}.",
    plain="to study the needles, remove most of the hay. Quicker, but you forget how much hay there really was.",
    topics=["undersampling"],
)
explain(
    "Oversampling",
    why="the opposite: repeat the fraud rows until they are one in eleven. No genuine purchase is lost, but the model sees the same "
    "frauds again and again and can memorise them, and training gets slower.",
    good="small data where no row can be spared.",
    bad="the same distortion of probabilities as undersampling, plus a risk of memorising the few rare cases.",
    here=f"PR AUC {versus('oversampling (1 : 10)')}; it believes fraud is {inflated('oversampling (1 : 10)')}.",
    plain="photocopy the needles until the stack looks balanced. Nothing new is learned about needles.",
    topics=["oversampling"],
)
explain(
    "SMOTE",
    why="instead of copying frauds it invents new ones: it takes a fraud, picks one of its five nearest fraud neighbours and creates a "
    "row somewhere on the line between the two. The idea is to fill in the region where frauds live. It assumes that a point "
    "between two frauds is also a fraud, and that columns can be averaged.",
    good="numeric columns on a meaningful scale, and a rare class that forms a compact region.",
    bad="categories and yes/no columns (halfway between 'online' and 'chip' is not a purchase), and frauds of several unrelated "
    "kinds, where the line between two of them crosses genuine territory. It must be applied to training rows only: invented rows in a test set would test nothing.",
    here=f"PR AUC {versus('SMOTE (1 : 10)')}; it believes fraud is {inflated('SMOTE (1 : 10)')}. The invented rows include purchases that are 40% online or made in category 3.6, which do not exist.",
    plain="invent new needles by blending pairs of real ones. Works if all needles are alike; here there are three very different kinds.",
    topics=["SMOTE"],
)
explain(
    "Class weighting",
    why="leave the table alone and tell the loss that each fraud counts as much as all the genuine purchases it is outnumbered by "
    f"(here {ratio:.0f}). It has the effect of oversampling without copying rows, and costs no extra time.",
    good="the simplest way to make a model pay attention to the rare class when the default settings ignore it.",
    bad="the same inflated probabilities as resampling. Boosted trees rarely need it for ranking; linear models and neural networks often do.",
    here=f"PR AUC {versus('class weighting')}; it believes fraud is {inflated('class weighting')}.",
    plain="instead of photocopying the needles, tell the model each needle is worth three hundred straws.",
    topics=["class weighting"],
)
explain(
    "Focal loss",
    why="a change to the loss itself. The usual log-loss is multiplied by (1 - p)^2, where p is the probability the model gives to the "
    "right answer. Purchases the model already gets right, which is nearly all the genuine ones, then count for almost nothing, "
    "and training concentrates on the hard cases. It was invented for object detection, where background outnumbers objects.",
    good="models trained by gradient descent on extreme imbalance, mostly neural networks.",
    bad="expecting a gain on boosted trees, which already concentrate on their mistakes; and its probabilities are distorted too, towards the middle.",
    here=f"written as a custom objective (its gradient and curvature are in mlkit/imbalance.py and checked by a test). PR AUC {versus('focal loss')}; it believes fraud is {inflated('focal loss')}.",
    plain="stop rewarding the model for the easy cases it already gets right, so it has to work on the hard ones.",
    topics=["focal loss"],
)
dollars_plain, dollars_cost = (
    plain_recipe["fraud dollars caught (ranking by expected loss)"],
    study.loc["cost-sensitive (weight = dollars at stake)", "fraud dollars caught (ranking by expected loss)"],
)
explain(
    "Cost-sensitive learning",
    why="the recipes above treat all frauds alike. They are not: missing a 900-dollar fraud costs a hundred times more than missing a "
    "9-dollar one, and a false block costs 12 dollars whatever the amount. Cost-sensitive learning weights each training row by "
    "what a mistake on it would cost, so the model spends its effort where the money is.",
    good="a model that catches more dollars than the plain one, even if it catches fewer cases.",
    bad="judging it by a metric that counts cases: it can look worse while losing less money.",
    here=f"each fraud is weighted by its amount divided by the cost of a false block. PR AUC {versus('cost-sensitive (weight = dollars at stake)')}. Ranking alerts by expected loss, the top {ALERTS} hold "
    f"{usd(dollars_cost)} of fraud against {usd(dollars_plain)} for the plain model, {dollars_cost / dollars_plain - 1:+.1%}. "
    f"Across the seven recipes the PR AUC stays between {study['PR AUC'].min():.3f} and {study['PR AUC'].max():.3f}, and the plain model is "
    f"{'the best' if plain_recipe['PR AUC'] >= study['PR AUC'].max() - 1e-9 else 'within ' + format(study['PR AUC'].max() - plain_recipe['PR AUC'], '.3f') + ' of the best'}. "
    "On boosted trees none of the seven recipes pays: the trees already concentrate on the cases they get wrong. What the recipes do change is the meaning of the output, which "
    "stops being a chance of fraud, and chapter 10 needs exactly that. The plain model is kept, and the costs are applied where they belong: in the decision.",
    plain="teach the model that some mistakes are expensive and some are cheap, and it will avoid the expensive ones first.",
    topics=["cost-sensitive learning"],
)

# %% [markdown]
# ### Giving the model the graph
#
# None of the models so far can see a ring: they look at one purchase and one account at a time. Two ways of adding
# "who buys where" are tried. The first is by hand: for each purchase, columns such as how many customers the merchant
# has, or what share of them has a confirmed fraud. The second is a graph neural network, which is given only the raw
# graph and learns which neighbourhood patterns matter.

# %%
X_graph = pd.concat([X, graph.hand_made], axis=1)
boost_graph = M.boosted(SEED).fit(X_graph[is_train], y[is_train])
scores[BOOST_GRAPH] = boost_graph.predict_proba(X_graph)[:, 1]
board[BOOST_GRAPH] = measure(scores[BOOST_GRAPH], is_valid)
show_source(graphsage.embed, "The two layers of GraphSAGE, from mlkit/graphsage.py")
edge_x = np.hstack([Z, (graph.account_node < 0)[:, None], (graph.merchant_node < 0)[:, None]]).astype(
    np.float32
)  # the 16 purchase columns + "not in the graph" flags
fit_rows = is_train & (tx["time"].to_numpy() >= 7 * G.FIRST_WEEK)  # the first four weeks have no snapshot behind them
last_train_week = int((F.TRAIN_END - 1) // 7)
n_fit = int(
    (graph.node_week <= last_train_week).sum()
)  # nodes are stored week by week, so the training snapshots come first
start = time.time()
sage, sage_loss = graphsage.train(
    graph.x[:n_fit],
    graph.adjacency[:n_fit, :n_fit].tocsr(),
    graph.account_node[fit_rows],
    graph.merchant_node[fit_rows],
    edge_x[fit_rows],
    y[fit_rows].astype(np.float32),
    np.where(y[fit_rows] == 1, 30.0, 1.0).astype(np.float32),
    hidden=16,
    epochs=70,
    rate=0.03,
    seed=SEED,
)
sage_seconds = time.time() - start
scores[SAGE] = graphsage.score(sage, graph.x, graph.adjacency, graph.account_node, graph.merchant_node, edge_x)
board[SAGE] = measure(scores[SAGE], is_valid)
weighted_logit = LogisticRegression(C=1.0, max_iter=400, class_weight={0: 1, 1: 30}).fit(
    edge_x[fit_rows], y[fit_rows]
)  # the same output layer and weights, without the graph
no_graph = measure(weighted_logit.predict_proba(edge_x)[:, 1], is_valid)
merchant_view = (
    pd.DataFrame({"merchant": tx["merchant"].to_numpy()[is_valid], "score": scores[SAGE][is_valid]})
    .groupby("merchant")["score"]
    .agg(["mean", "size"])
)
suspects = merchant_view[merchant_view["size"] >= 3].sort_values("mean", ascending=False).head(20)
collusive_found = int(bank.merchants.loc[suspects.index, "collusive"].sum())
collusive_active = int(bank.merchants.loc[merchant_view.index[merchant_view["size"] >= 3], "collusive"].sum())
by_kind = pd.DataFrame(
    {name: {k: board[name][f"recall: {k}"] for k in KINDS} for name in (LOGIT, BOOST, BOOST_GRAPH, SAGE)}
).T
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5), gridspec_kw={"width_ratios": [1, 1.5, 1.2]})
axes[0].plot(range(1, len(sage_loss) + 1), sage_loss, color=BLUE), axes[0].set_yscale("log"), axes[0].set_xlabel(
    "pass over the training purchases"
)
axes[0].set_title("GraphSAGE: training loss", loc="left")
by_kind.plot.bar(ax=axes[1], color=[ORANGE, PINK, GREEN], width=0.78, rot=0)
axes[1].set_xticklabels(["logistic", "XGBoost", "XGBoost +\ngraph columns", "GraphSAGE"], fontsize=8), axes[
    1
].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[1].legend(frameon=False, fontsize=8), axes[1].set_title(
    f"Month 5: share of each kind of fraud in the top {ALERTS}", loc="left"
)
axes[2].barh(
    [str(m) for m in suspects.index[::-1]],
    suspects["mean"].to_numpy()[::-1],
    color=[ORANGE if c else GREY for c in bank.merchants.loc[suspects.index, "collusive"].to_numpy()[::-1]],
)
axes[2].set_yticks([]), axes[2].set_xlabel("average GraphSAGE score of its purchases"), axes[2].set_title(
    "The 20 most suspect merchants (orange: in a ring)", loc="left"
)
plt.show()
explain(
    "A graph neural network: GraphSAGE, written from scratch",
    why="a graph neural network gives every node (here an account or a merchant) a description made of two parts: its own columns, "
    "and a summary of its neighbours' descriptions. GraphSAGE uses the simplest summary, the average. Repeating the step twice "
    "lets information travel two links: a merchant learns what its customers are like, and what the other merchants those "
    "customers use are like. The weights that decide which neighbourhood patterns matter are learned from the confirmed frauds. "
    "The code above is the whole forward pass; the gradients are written by hand in the same file and checked numerically by a test.",
    good="fraud that lives in relations: rings, mules, collusive merchants. And patterns found without anyone listing them in advance.",
    bad="fraud that is visible in the purchase itself (a table model is simpler and at least as good), graphs that cannot be "
    "rebuilt in time for the decision, and the difficulty of explaining a score to an investigator.",
    here=f"trained in {sage_seconds:.0f} s on {int(fit_rows.sum()):,} purchases and {n_fit:,} graph nodes. Its output layer is a logistic regression on the 16 purchase columns plus the two "
    f"descriptions. That same logistic regression without the graph scores a PR AUC of {no_graph['PR AUC']:.3f} on month 5 and finds {no_graph['recall: ring']:.0%} of ring purchases; with the "
    f"graph, {board[SAGE]['PR AUC']:.3f} and {board[SAGE]['recall: ring']:.0%}. Against the simulator's truth: of the 20 merchants it finds most suspect in month 5, {collusive_found} belong to a ring "
    f"(there were {collusive_active} ring merchants with at least three purchases that month). The hand-made graph columns reach {board[BOOST_GRAPH]['recall: ring']:.0%} on rings: "
    "the network did not find something a person could not have built. It found it without being told what to build.",
    plain="judge a shop by the company it keeps: who its customers are, and where else those customers shop. The network learns which kinds of company are a bad sign.",
    topics=["graph neural network (GNN)"],
)

# %%
to_logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
pair = np.c_[to_logit(scores[BOOST_GRAPH]), to_logit(scores[SAGE])]
blender = LogisticRegression(C=1e3, max_iter=400).fit(
    pair[is_valid], y[is_valid]
)  # two weights and a constant, fitted on month 5
scores[BLEND] = blender.predict_proba(pair)[:, 1]
out_of_fold = cross_val_predict(
    LogisticRegression(C=1e3, max_iter=400),
    pair[is_valid],
    y[is_valid],
    cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
    method="predict_proba",
)[:, 1]
scores["blend, scored out of fold"] = scores[BLEND].copy()
scores["blend, scored out of fold"][
    is_valid
] = out_of_fold  # on month 5 each purchase is scored by a blend that was fitted without it
scores["logistic, weighted"] = weighted_logit.predict_proba(edge_x)[:, 1]
board[BLEND] = measure(scores["blend, scored out of fold"], is_valid)
agreement = float(np.corrcoef(pair[is_valid, 0], pair[is_valid, 1])[0, 1])


def paired_gap(a: str, b: str, mask: np.ndarray, n_boot: int = 300) -> tuple[float, float, float]:
    """PR AUC of a minus PR AUC of b on the same purchases, with a bootstrap interval (purchases resampled with replacement)."""
    target, sa, sb = y[mask], scores[a][mask], scores[b][mask]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(target), len(target))
        draws.append(average_precision_score(target[i], sa[i]) - average_precision_score(target[i], sb[i]))
    return (
        float(average_precision_score(target, sa) - average_precision_score(target, sb)),
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    )


duel = {
    "GraphSAGE against the same model without the graph": paired_gap(SAGE, "logistic, weighted", is_valid),
    "XGBoost with graph columns against XGBoost": paired_gap(BOOST_GRAPH, BOOST, is_valid),
    "XGBoost with graph columns against GraphSAGE": paired_gap(BOOST_GRAPH, SAGE, is_valid),
    "The blend against XGBoost with graph columns": paired_gap("blend, scored out of fold", BOOST_GRAPH, is_valid),
}
league = pd.DataFrame(board).T.loc[[RULE, LOGIT, BOOST, BOOST_GRAPH, SAGE, BLEND]].astype(float)
guide(league.round(3).reset_index(names="model, on month 5"))
excludes_zero = lambda g: g[1] > 0 or g[2] < 0  # noqa: E731
guide(
    pd.DataFrame(
        [
            {
                "comparison (PR AUC, month 5)": k,
                "difference": round(v[0], 3),
                "95% interval": f"{v[1]:+.3f} to {v[2]:+.3f}",
                "excludes zero": "yes" if excludes_zero(v) else "no",
            }
            for k, v in duel.items()
        ]
    )
)
gap_sage, gap_cols, gap_two, gap_blend = duel.values()
verdict = lambda g: (
    "the interval excludes zero" if excludes_zero(g) else "the interval includes zero: no evidence of a difference"
)  # noqa: E731
WINNER = BLEND if gap_blend[1] > 0 else BOOST_GRAPH  # the blend is kept only if it is better beyond chance
explain(
    "Which purchase model? A comparison with intervals",
    why="several models now stand close together, built from different information. Before choosing, each difference gets an "
    "interval: the purchases of month 5 are resampled 300 times and both models are scored on each resample, so the two are always "
    "compared on the same cases. A blend of the two graph models is also tried: a logistic regression with two weights, scored on "
    "month 5 out of fold so that it is not judged on purchases it was fitted to.",
    good="an interval that excludes zero and a difference large enough to matter in money (chapter 10).",
    bad="choosing the model with the highest number when the interval includes zero: the order could flip next month.",
    here=f"Assumptions: ✓ both models score the same {int(is_valid.sum()):,} purchases (paired). ✗ purchases are independent: frauds come in bursts, so the intervals are somewhat too narrow. "
    f"Result: the graph adds {gap_sage[0]:+.3f} of PR AUC to the logistic model ({gap_sage[1]:+.3f} to {gap_sage[2]:+.3f}) and {gap_cols[0]:+.3f} to XGBoost ({gap_cols[1]:+.3f} to {gap_cols[2]:+.3f}): "
    f"in both cases {verdict(gap_cols) if excludes_zero(gap_cols) == excludes_zero(gap_sage) else 'with different verdicts, see the table'}. Hand-made graph columns against GraphSAGE: "
    f"{gap_two[0]:+.3f} ({verdict(gap_two)}). The two graph models are right about different purchases (their scores correlate at {agreement:.2f}), and blending them gives "
    f"{board[BLEND]['PR AUC']:.3f}, {gap_blend[0]:+.3f} over the better of the two ({gap_blend[1]:+.3f} to {gap_blend[2]:+.3f}; {verdict(gap_blend)}). "
    + (
        f"The blend is kept: {BLEND}."
        if WINNER == BLEND
        else f"The blend is not kept: a second model in production has to earn its place. The purchase model is {BOOST_GRAPH}."
    )
    + f" By kind of fraud it finds {board[WINNER]['recall: stolen card']:.0%} of stolen cards, {board[WINNER]['recall: ring']:.0%} of rings and {board[WINNER]['recall: takeover']:.0%} of takeovers among its top "
    f"{ALERTS}; XGBoost without the graph finds {board[BOOST]['recall: ring']:.0%} of rings.",
    plain="one family of models spots a strange purchase, the other spots strange company. Measured fairly, adding the graph is a clear gain; stacking a second graph model on top has to prove itself.",
)

# %% [markdown]
# ### The loan models
#
# Credit decisions have to be explained to the applicant and to a regulator, so the standard model is a scorecard: a
# logistic regression on the binned columns of chapter 6, rewritten as points. Gradient boosting on the raw columns is
# the benchmark that says how much accuracy the readable model gives up.

# %%
default = loans["default"].to_numpy()
card = Scorecard(LOAN_COLUMNS, cuts=CUTS).fit(loans[loan_train], default[loan_train])
loan_scores = {"Scorecard": card.predict_proba(loans)}
raw_loans = pd.get_dummies(loans[LOAN_COLUMNS], columns=["home"], dtype=float)
loan_boost = M.loan_benchmark(SEED).fit(raw_loans[loan_train], default[loan_train])
loan_scores["Gradient boosting"] = loan_boost.predict_proba(raw_loans)[:, 1]
loan_scores["Underwriter's rule"] = 1.0 - policy.underwriters_rule(loans).astype(float)  # the rule only says yes or no
loan_scores["True probability (ceiling)"] = loan_truth["pd"].to_numpy()
gini = lambda s, mask: 2 * roc_auc_score(default[mask], s[mask]) - 1  # noqa: E731
ks_of = lambda s, mask: st.ks_2samp(s[mask][default[mask] == 1], s[mask][default[mask] == 0]).statistic  # noqa: E731
loan_board = pd.DataFrame(
    {
        name: {"Gini": gini(s, loan_holdout), "KS": ks_of(s, loan_holdout), "ROC AUC": (gini(s, loan_holdout) + 1) / 2}
        for name, s in loan_scores.items()
    }
).T
test_auc = compare.delong(
    default[loan_holdout], loan_scores["Gradient boosting"][loan_holdout], loan_scores["Scorecard"][loan_holdout]
)
points = card.table_[["column", "bin", "n", "bad rate", "woe", "points"]]
guide(points[points["column"].isin(["past_delinquencies", "debt_to_income", "term_months"])].round(3))
score_holdout = card.score(loans[loan_holdout])
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.4))
axes[0].hist(score_holdout[default[loan_holdout] == 0], bins=40, density=True, color=BLUE, alpha=0.75, label="repaid")
axes[0].hist(score_holdout[default[loan_holdout] == 1], bins=40, density=True, color=ORANGE, alpha=0.75, label="defaulted")
axes[0].set_xlabel("score, in points"), axes[0].set_yticks([]), axes[0].legend(frameon=False, fontsize=8), axes[
    0
].set_title("Scorecard: the two groups on the hold-out", loc="left")
loan_board["Gini"].plot.barh(ax=axes[1], color=[BLUE, GREY, GREY, GREEN]), axes[1].invert_yaxis(), axes[1].set_title(
    "Gini on the hold-out applications", loc="left"
)
plt.show()
guide(loan_board.round(3).reset_index(names="model, on the hold-out"))
factor = card.factor_
explain(
    "A logistic regression scorecard",
    why="each bin of each column gets a number of points; an applicant's score is the sum. Behind it is a logistic regression on the "
    "weights of evidence, rescaled so that the score is easy to read: here 600 points mean odds of 30 good payers to 1 bad, and "
    "every 20 points more double those odds. Anyone can check a decision by hand, and each declined applicant can be told which "
    "answers cost them the most points.",
    good="points that move in the direction common sense expects in every column, and a ranking of applicants close to what a black box achieves.",
    bad="points that go the wrong way in some bin (a sign of noise or of a column standing in for something else), or a large loss of accuracy against the benchmark.",
    here=f"the card has {len(LOAN_COLUMNS)} columns and {len(points)} bins. No late payment in two years is worth {int(points[(points['column'] == 'past_delinquencies')]['points'].iloc[0])} points, "
    f"two or more {int(points[(points['column'] == 'past_delinquencies')]['points'].iloc[-1])}. On the hold-out the average score is {score_holdout[default[loan_holdout] == 0].mean():.0f} for those who "
    f"repaid and {score_holdout[default[loan_holdout] == 1].mean():.0f} for those who defaulted. The simulator planted a weight of {sim.PD_WEIGHTS['two or more past delinquencies']} log-odds for two or "
    f"more late payments against none; the card's points imply {(points[(points['column'] == 'past_delinquencies')]['points'].iloc[0] - points[(points['column'] == 'past_delinquencies')]['points'].iloc[-1]) / factor:.2f}.",
    plain="a checklist where each answer adds or removes points. Above a certain total, the loan is approved, and anyone can redo the sum.",
    topics=["logistic regression scorecard (credit)"],
)
explain(
    "The Gini index",
    why="the credit industry's measure of how well a score ranks bad payers below good ones: twice the area under the ROC curve, "
    "minus one. 0 is a coin, 1 a perfect ranking. It is read together with the KS distance of chapter 5 (the largest gap between "
    "the score curves of the two groups).",
    good="for application scorecards, 0.4 to 0.6 is usual; what matters is the distance to the benchmark and to the ceiling.",
    bad="a Gini above 0.8 on applications (too good: look for a leak), or a readable model far below the black box.",
    here=f"on the hold-out the scorecard's Gini is {loan_board.loc['Scorecard', 'Gini']:.3f} (KS {loan_board.loc['Scorecard', 'KS']:.2f}); gradient boosting reaches {loan_board.loc['Gradient boosting', 'Gini']:.3f}; "
    f"the underwriter's rule {loan_board.loc[chr(85) + 'nderwriter' + chr(39) + 's rule', 'Gini']:.3f}; and the true probability, which includes the savings cushion no model can see, "
    f"{loan_board.loc['True probability (ceiling)', 'Gini']:.3f}. DeLong's test for the two AUCs: z = {test_auc['statistic']:.2f}, p {stats.fmt_p(test_auc['p'])}; a difference of "
    f"{(test_auc['auc_a'] - test_auc['auc_b']) * 2:+.3f} Gini points.",
    plain="line up all applicants from riskiest to safest according to the model. The Gini says how close that line-up is to the one you would make if you knew the future.",
    topics=["Gini index (2·AUC − 1)"],
)
keeps_card = test_auc["p"] >= 0.05 or abs(test_auc["auc_a"] - test_auc["auc_b"]) * 2 < 0.02
explain(
    "Occam's razor, twice",
    why="when two models perform the same, the simpler one is kept: it is easier to explain, to check and to maintain. The rule "
    "cuts both ways. It is a reason to keep a scorecard instead of a black box, and it is not a reason to refuse complexity when "
    "complexity finds something the simple model cannot.",
    good="complexity that is paid for by a measured gain, model by model.",
    bad="one policy for everything: 'always the simplest' or 'always the most powerful'.",
    here=f"for loans, gradient boosting is {(test_auc['auc_a'] - test_auc['auc_b']) * 2:+.3f} Gini points from the scorecard (p {stats.fmt_p(test_auc['p'])}): "
    f"{'the scorecard is kept, because the gain does not pay for losing the ability to explain each decision' if keeps_card else 'a real gain, weighed in chapter 10 against the ability to explain each decision'}. "
    + ("For purchases the opposite holds: " if keeps_card else "For purchases the gain is of another size: ")
    + f"the graph network finds {board[SAGE]['recall: ring']:.0%} of ring purchases where the same model without the graph finds {no_graph['recall: ring']:.0%}. "
    "There the complexity buys something no simpler model has.",
    plain="do not use a crane to hang a picture, and do not refuse the crane when the job is a piano.",
    topics=["Occam's razor"],
)

# %% [markdown]
# ## 8 · Evaluation: the exam month, and the later quarters
#
# Month 6 of purchases and quarters 9 to 12 of loans have not been used for anything so far. They are opened once, here.

# %%
chapter("8 · Evaluation: the exam month, and the later quarters")
finalists = [RULE, LOGIT, BOOST, BOOST_GRAPH, SAGE, BLEND]
exam = pd.DataFrame({name: measure(scores[name], is_exam) for name in finalists}).T.astype(float)
win_low, win_high, _ = stats.bootstrap_ci(
    average_precision_score, y[is_exam], scores[WINNER][is_exam], n_boot=300, seed=SEED
)
exam_gap, exam_gap_single = paired_gap(WINNER, BOOST, is_exam), paired_gap(WINNER, BOOST_GRAPH, is_exam)
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6))
both = pd.DataFrame({"month 5 (validation)": league["PR AUC"], "month 6 (exam)": exam["PR AUC"]}).loc[finalists]
both.plot.bar(ax=axes[0], color=[GREY, BLUE], width=0.78, rot=0)
axes[0].set_xticklabels(
    ["today's\nrule", "logistic", "XGBoost", "XGBoost +\ngraph columns", "GraphSAGE", "blend"], fontsize=7.5
), axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("PR AUC: validation month against exam month", loc="left")
exam.loc[[RULE, BOOST, WINNER], [f"recall: {k}" for k in KINDS]].rename(
    columns=lambda c: c.replace("recall: ", "")
).T.plot.bar(ax=axes[1], color=[GREY, ORANGE, BLUE], width=0.78, rot=0)
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].legend(frameon=False, fontsize=8), axes[1].set_title(
    f"Exam month: share of each kind of fraud in the top {ALERTS}", loc="left"
)
plt.show()
guide(exam.round(3).reset_index(names="model, on month 6"))
explain(
    "The exam month",
    why="every choice so far (columns, models, the blend) was made looking at month 5. Month 6 is the only honest estimate of what the "
    "chosen model will do on purchases it has not influenced. It is also one month later than month 5, so it measures ageing too.",
    good="exam results close to the validation results; a model that keeps its order against the others.",
    bad="a large drop from validation to exam: either the choices were over-fitted to the validation month, or the world moved.",
    here=f"Assumptions: ✓ month 6 was not used to fit or to choose anything. ✗ purchases are independent (bursts), so the intervals are somewhat too narrow. Result: the chosen model, "
    f"{WINNER}, scores a PR AUC of {exam.loc[WINNER, 'PR AUC']:.3f} (95% interval {win_low:.3f} to {win_high:.3f}) against {league.loc[WINNER, 'PR AUC']:.3f} on month 5, and "
    f"{exam.loc[WINNER, f'precision@{ALERTS}']:.0%} of its top {ALERTS} are fraud. XGBoost without the graph falls from {league.loc[BOOST, 'PR AUC']:.3f} to {exam.loc[BOOST, 'PR AUC']:.3f}: it finds "
    f"{exam.loc[BOOST, 'recall: ring']:.0%} of ring purchases, down from {league.loc[BOOST, 'recall: ring']:.0%}, because what it had learned about rings was tied to particular merchants and the rings "
    f"have moved to new ones. The difference between the two on the exam is {exam_gap[0]:+.3f} ({exam_gap[1]:+.3f} to {exam_gap[2]:+.3f}); against XGBoost with graph columns alone the blend is "
    f"{exam_gap_single[0]:+.3f} ({exam_gap_single[1]:+.3f} to {exam_gap_single[2]:+.3f}). Today's rule finds {exam.loc[RULE, 'recall: stolen card']:.0%} of stolen cards and "
    f"{exam.loc[RULE, 'recall: ring']:.0%} of rings.",
    plain="the final exam, with questions nobody saw while studying. The model that understands who shops where keeps its grade; the one that memorised shop names does not.",
)

# %%
month = (tx["time"].to_numpy() // sim.MONTH).astype(int) + 1
back = []
for m in range(2, 6):  # train on months 1..m, score month m + 1: what the bank would have lived through
    past, nxt = month <= m, month == m + 1
    for name, table in ((BOOST, X), (BOOST_GRAPH, X_graph)):
        fitted = M.boosted(SEED, n_estimators=200).fit(table[past], y[past])
        back.append(
            {"trained through month": m, "scored on month": m + 1, "model": name, "frauds that month": int(y[nxt].sum())}
            | measure(fitted.predict_proba(table)[:, 1], nxt)
        )
back = pd.DataFrame(back)
frozen_takeover, fresh_takeover = exam.loc[BOOST_GRAPH, "recall: takeover"], float(
    back[(back["scored on month"] == 6) & (back["model"] == BOOST_GRAPH)]["recall: takeover"].iloc[0]
)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.4))
for name, colour in ((BOOST, ORANGE), (BOOST_GRAPH, BLUE)):
    part = back[back["model"] == name]
    axes[0].plot(part["scored on month"], part["PR AUC"], marker="o", color=colour, label=name)
    axes[1].plot(part["scored on month"], part["recall: ring"], marker="o", color=colour, label=name)
axes[0].set_xticks(range(3, 7)), axes[0].set_xlabel("month scored (model trained on all earlier months)"), axes[0].legend(
    frameon=False, fontsize=8
), axes[0].set_title("Backtest: PR AUC month by month", loc="left")
axes[1].set_xticks(range(3, 7)), axes[1].set_xlabel("month scored"), axes[1].yaxis.set_major_formatter(
    lambda v, _: f"{v:.0%}"
), axes[1].set_title(f"Backtest: ring purchases found in the top {ALERTS}", loc="left")
plt.show()
guide(
    back[
        [
            "trained through month",
            "scored on month",
            "model",
            "frauds that month",
            "PR AUC",
            f"precision@{ALERTS}",
            "recall: ring",
            "recall: takeover",
        ]
    ].round(3)
)
wide = back.pivot(index="scored on month", columns="model", values="PR AUC")
explain(
    "Backtesting",
    why="one exam month is one draw. Backtesting replays history: at the end of each month the model is retrained on everything "
    "known so far and scored on the following month, exactly as it would have been used. It shows how much results move from "
    "month to month, whether a model's advantage is steady, and what retraining buys.",
    good="an advantage that shows up in every period, and results that do not depend on which month happened to be the exam.",
    bad="a model that wins in one period and loses in another, or a backtest that lets the model see data from after the scoring date.",
    here=f"over four monthly rounds XGBoost without the graph scores between {wide[BOOST].min():.3f} and {wide[BOOST].max():.3f}; with graph columns, between {wide[BOOST_GRAPH].min():.3f} and "
    f"{wide[BOOST_GRAPH].max():.3f}, and it is ahead in {int((wide[BOOST_GRAPH] > wide[BOOST]).sum())} of the 4. The takeover fraud shows what retraining is for: the model trained through month 4 "
    f"has never seen it and finds {frozen_takeover:.0%} of it in month 6; retrained with month 5, where the first cases were confirmed, it finds {fresh_takeover:.0%}. "
    f"(The graph network is not retrained monthly here: it takes {sage_seconds:.0f} seconds, against 4 for the boosted model.)",
    plain="instead of one exam, replay every month of the past as if it were today, and see how the model would really have done each time.",
    topics=["backtesting"],
)

# %%
periods = {"hold-out (same quarters, out-of-sample)": loan_holdout, "quarters 9-12 (out-of-time)": loan_later}
loan_exam = pd.DataFrame(
    {
        (name, label): {"Gini": gini(s, mask), "KS": ks_of(s, mask)}
        for name, s in loan_scores.items()
        for label, mask in periods.items()
    }
).T
by_vintage = pd.DataFrame(
    {
        "predicted by the scorecard": pd.Series(loan_scores["Scorecard"]).groupby(loans["quarter"].to_numpy()).mean(),
        "observed": loans.groupby("quarter")["default"].mean(),
    }
)
inquiry_points = card.points(loans)["inquiries_6m"]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.4))
loan_exam["Gini"].unstack().loc[list(loan_scores)].plot.barh(ax=axes[0], color=[GREY, BLUE], width=0.75)
axes[0].invert_yaxis(), axes[0].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.08)), axes[0].set_title(
    "Gini: same period against later period", loc="left"
)
by_vintage.plot(ax=axes[1], marker="o", color=[BLUE, ORANGE])
axes[1].axvspan(sim.DRIFT_FROM - 0.5, sim.QUARTERS + 0.5, color=AMBER, alpha=0.15), axes[1].yaxis.set_major_formatter(
    lambda v, _: f"{v:.0%}"
), axes[1].set_xlabel("quarter of the application")
axes[1].legend(frameon=False, fontsize=8), axes[1].set_title(
    "Default rate: predicted against observed, by quarter", loc="left"
)
plt.show()
guide(loan_exam.round(3).reset_index(names=["model", "period"]))
card_gini = loan_exam.loc["Scorecard", "Gini"]
explain(
    "The later quarters: ranking survives, the level does not",
    why="a credit model does two jobs: it ranks applicants from risky to safe, and it says how risky each one is. A downturn can "
    "leave the first intact and break the second. Comparing predicted with observed default rates quarter by quarter is the "
    "credit version of backtesting, and it is what a regulator asks for.",
    good="a Gini that holds out-of-time, and predicted default rates that track the observed ones.",
    bad="a Gini that collapses (the model has stopped ranking), or predicted rates that drift away from the observed ones (the model has stopped being calibrated).",
    here=f"the scorecard's Gini is {card_gini.iloc[0]:.3f} on the hold-out and {card_gini.iloc[1]:.3f} on quarters 9 to 12: it still ranks. Its level is off: for quarters 9 to 12 it predicts "
    f"{by_vintage.loc[sim.DRIFT_FROM:, 'predicted by the scorecard'].mean():.1%} of defaults and {by_vintage.loc[sim.DRIFT_FROM:, 'observed'].mean():.1%} happened. Two things moved. "
    f"The downturn raised everyone's risk, which no column records: that is the gap. And the bureau changed what it counts as an inquiry (chapter 5): the average points for that column went from "
    f"{inquiry_points[in_development].mean():.1f} to {inquiry_points[loan_later].mean():.1f}, so the scorecard became more pessimistic for a reason that has nothing to do with risk, which hides part of "
    "the gap and penalises the wrong applicants. Chapter 9 repairs the level.",
    plain="in a downturn the model still knows who is riskier than whom, but it underestimates how many will fail. The order is right; the thermometer needs resetting.",
)

# %% [markdown]
# ## 9 · Can the probabilities be trusted? Calibration, and why a score is what it is
#
# Chapter 10 turns probabilities into money: a purchase is blocked when its chance of fraud times its amount exceeds the
# cost of a false block, and a loan is approved when its chance of default leaves a profit. That only works if a
# "10%" from the model means that one case in ten really happens.

# %%
chapter("9 · Can the probabilities be trusted? Calibration, and why a score is what it is")
pd_card = loan_scores["Scorecard"]
rel_hold, rel_later = calibration.reliability(default[loan_holdout], pd_card[loan_holdout]), calibration.reliability(
    default[loan_later], pd_card[loan_later]
)
ece_hold, ece_later = calibration.ece(default[loan_holdout], pd_card[loan_holdout]), calibration.ece(
    default[loan_later], pd_card[loan_later]
)
hl_hold, hl_later = calibration.hosmer_lemeshow(default[loan_holdout], pd_card[loan_holdout]), calibration.hosmer_lemeshow(
    default[loan_later], pd_card[loan_later]
)
first_bad_quarter = (
    loans["quarter"] == sim.DRIFT_FROM
).to_numpy()  # the first quarter of the downturn is used to reset the level
after = (loans["quarter"] > sim.DRIFT_FROM).to_numpy()  # ... and the following three to check the repair
platt_fix, isotonic_fix = calibration.platt(default[first_bad_quarter], pd_card[first_bad_quarter]), calibration.isotonic(
    default[first_bad_quarter], pd_card[first_bad_quarter]
)
repaired = {
    "as it is": pd_card[after],
    "Platt scaling": platt_fix(pd_card[after]),
    "isotonic": isotonic_fix(pd_card[after]),
}
repair = pd.DataFrame(
    {
        name: {
            "ECE": calibration.ece(default[after], p),
            "predicted default rate": p.mean(),
            "observed": default[after].mean(),
            "Gini": 2 * roc_auc_score(default[after], p) - 1,
            "distinct values": len(np.unique(np.round(p, 6))),
        }
        for name, p in repaired.items()
    }
).T
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))
for ax, table, title in (
    (axes[0], rel_hold, f"Hold-out: ECE {ece_hold:.3f}"),
    (axes[1], rel_later, f"Quarters 9-12: ECE {ece_later:.3f}"),
):
    ax.plot([0, 0.45], [0, 0.45], color=INK, lw=0.8, ls="--"), ax.plot(
        table["predicted"], table["observed"], marker="o", color=BLUE
    )
    ax.set_xlabel("predicted chance of default"), ax.set_ylabel("share that defaulted"), ax.set_title(title, loc="left")
for name, colour in (("as it is", GREY), ("Platt scaling", BLUE), ("isotonic", GREEN)):
    table = calibration.reliability(default[after], repaired[name])
    axes[2].plot(table["predicted"], table["observed"], marker="o", ms=4, color=colour, label=name)
axes[2].plot([0, 0.5], [0, 0.5], color=INK, lw=0.8, ls="--"), axes[2].set_xlabel("predicted chance of default"), axes[
    2
].legend(frameon=False, fontsize=8)
axes[2].set_title("Quarters 10-12 after recalibrating on quarter 9", loc="left")
plt.show()
guide(
    rel_later.round(3)
    .reset_index()
    .rename(columns={"group": "tenth of applicants, by predicted risk", "n": "applications"})
)
worst = rel_later["gap"].abs().idxmax()
explain(
    "The reliability curve",
    why="sort the applicants by predicted risk, cut them into ten groups of equal size, and compare, group by group, the average "
    "predicted chance of default with the share that really defaulted. Plotted against each other the points should fall on the "
    "diagonal. It is the picture of whether a probability means what it says.",
    good="points on the diagonal, over the whole range.",
    bad="points above the diagonal (the model is too optimistic: more defaults than predicted) or below it (too pessimistic). A curve "
    "that is right on average but wrong at the ends is as dangerous, because decisions are taken at the ends.",
    here=f"on the hold-out the ten points lie on the diagonal (largest gap {rel_hold['gap'].abs().max():.1%}). On quarters 9 to 12 every point is {'above' if (rel_later['gap'] > 0).all() else 'off'} it: "
    f"in the riskiest tenth the scorecard predicts {rel_later['predicted'].iloc[-1]:.1%} and {rel_later['observed'].iloc[-1]:.1%} defaulted; the largest gap is {rel_later.loc[worst, 'gap']:+.1%}.",
    plain="when the model says '10%', do one in ten really default? Check it group by group and draw the answer.",
    topics=["reliability curve"],
)
explain(
    "Expected calibration error (ECE)",
    why="the reliability curve as one number: the average distance between predicted and observed over the ten groups, each "
    "weighted by its size. It lets calibration be tracked over time and compared between models.",
    good="under 0.01 for a credit model: predicted and observed differ by less than one point on average.",
    bad="above 0.03. Also: a low ECE with a poor ranking. A model that predicts the average for everyone is perfectly calibrated and useless, so ECE is always read next to the Gini.",
    here=f"ECE is {ece_hold:.3f} on the hold-out and {ece_later:.3f} on quarters 9 to 12, {ece_later / ece_hold:.0f} times larger.",
    plain="on average, by how many points is the model's '10%' off?",
    topics=["ECE (expected calibration error)"],
)
hl_later.show(
    "Hosmer-Lemeshow test",
    why="the formal test behind the reliability curve. In each of the ten groups it compares the number of defaults observed with "
    "the number predicted, and adds the squared gaps into a chi-square statistic. A small p-value says the gaps are larger than "
    "chance allows: the model is miscalibrated.",
    good="a p-value above 0.05 together with a small ECE.",
    bad="a small p-value with a large ECE. With tens of thousands of applications the test also rejects for gaps too small to matter, so the ECE says whether to care.",
    here=f"On quarters 9 to 12 the gaps are far beyond chance. On the hold-out the same test gives a statistic of {hl_hold.statistic:.1f} on {hl_hold.extra['df']} degrees of freedom, "
    f"p {stats.fmt_p(hl_hold.p)}, with an ECE of {hl_hold.effect:.3f} ({hl_hold.effect_size}): {'no evidence of miscalibration' if hl_hold.p >= 0.05 else 'a detectable but ' + hl_hold.effect_size + ' miscalibration'}. "
    "For the bank: the scorecard's probabilities can be used as they are on the population it was built on, and must be reset before being used in the downturn.",
    plain="is the gap between what the model promised and what happened too big to be bad luck?",
    topics=["Hosmer-Lemeshow"],
)
explain(
    "Platt scaling",
    why="the cheapest repair. Keep the model and fit a logistic regression with a single input, the model's own log-odds, on recent "
    "outcomes. It has two numbers to learn: a shift (the general level of risk) and a stretch (whether the model is over- or "
    "under-confident). Because the correction always rises with the score, the ranking is untouched.",
    good="few recent outcomes to learn from, and a miscalibration that is a shift or a stretch: exactly what a downturn does.",
    bad="a distortion with a more complicated shape, which two numbers cannot follow.",
    here=f"fitted on the {int(first_bad_quarter.sum()):,} applications of quarter 9 and checked on quarters 10 to 12, it takes the ECE from {repair.loc['as it is', 'ECE']:.3f} to "
    f"{repair.loc['Platt scaling', 'ECE']:.3f} and the predicted default rate from {repair.loc['as it is', 'predicted default rate']:.1%} to {repair.loc['Platt scaling', 'predicted default rate']:.1%} "
    f"(observed: {repair.loc['as it is', 'observed']:.1%}). The Gini stays at {repair.loc['Platt scaling', 'Gini']:.3f}.",
    plain="the thermometer reads consistently low, so add a correction. Two numbers are enough to reset it.",
    topics=["Platt scaling"],
)
explain(
    "Isotonic calibration",
    why="the flexible repair. Instead of an S-shaped curve with two numbers, it fits any rising staircase from score to probability. "
    "It can follow any shape of distortion, and it needs more data to do so without learning noise.",
    good="thousands of recent outcomes and a distortion that is not a simple shift.",
    bad="small samples (the staircase follows noise) and ties: applicants with different scores get the same probability, which blurs the ranking.",
    here=f"on the same data it takes the ECE to {repair.loc['isotonic', 'ECE']:.3f} (Platt: {repair.loc['Platt scaling', 'ECE']:.3f}) and collapses the scores into {int(repair.loc['isotonic', 'distinct values'])} "
    f"distinct values (Gini {repair.loc['isotonic', 'Gini']:.3f}, against {repair.loc['Platt scaling', 'Gini']:.3f}). "
    + (
        "Platt scaling does as well with two numbers and is kept."
        if repair.loc["Platt scaling", "ECE"] <= repair.loc["isotonic", "ECE"] + 0.003
        else "It is the more accurate repair here and is kept."
    )
    + " For purchases the same check follows.",
    plain="instead of one correction for the whole thermometer, a separate correction for each range of temperatures. More precise, if there is enough data to learn each one.",
    topics=["isotonic calibration"],
)

# %%
purchase_check = []
for name in (SAGE, BOOST_GRAPH, BLEND):
    raw = scores[name]
    fixed = calibration.isotonic(y[is_valid], raw[is_valid])(raw)
    purchase_check.append(
        {
            "model": name,
            "frauds in month 6": int(y[is_exam].sum()),
            "frauds it predicts (sum of its probabilities)": raw[is_exam].sum(),
            "after isotonic calibration on month 5": fixed[is_exam].sum(),
        }
    )
purchase_check = pd.DataFrame(purchase_check).set_index("model")
calibrated = {
    name: calibration.isotonic(y[is_valid], scores[name][is_valid])(scores[name])
    for name in (LOGIT, BOOST, BOOST_GRAPH, SAGE, BLEND)
}  # every model gets the same treatment before chapter 10
order = np.argsort(-calibrated[WINNER][is_exam], kind="stable")
groups = np.split(order, [100, 300, 1000, 5000])
ladder = pd.DataFrame(
    [
        {
            "purchases, by predicted risk": label,
            "average predicted chance of fraud": calibrated[WINNER][is_exam][g].mean(),
            "share that was fraud": y[is_exam][g].mean(),
        }
        for label, g in zip(["top 100", "next 200", "next 700", "next 4,000", "all the rest"], groups)
    ]
)
guide(purchase_check.round(0).reset_index())
guide(ladder.assign(**{c: ladder[c].map("{:.2%}".format) for c in ladder.columns[1:]}))
gain = pd.Series(boost_graph.get_booster().get_score(importance_type="total_gain"))
gain = (gain / gain.sum()).sort_values(ascending=False).head(10)
names = {c: F.LABELS.get(c, c) for c in X_graph.columns}
applicant = int(np.flatnonzero(loan_holdout & (card.score(loans) < np.percentile(card.score(loans[loan_holdout]), 10)))[0])
his_points = card.points(loans.iloc[[applicant]]).iloc[0]
best_points = card.table_.groupby("column")["points"].max()
reasons = pd.DataFrame(
    {
        "answer": [str(loans.iloc[applicant][c]) for c in LOAN_COLUMNS],
        "points": his_points.to_numpy(),
        "best possible": best_points[LOAN_COLUMNS].to_numpy(),
    },
    index=LOAN_COLUMNS,
)
reasons["points lost"] = reasons["best possible"] - reasons["points"]
fig, ax = plt.subplots(figsize=(8.6, 3.3))
ax.barh(
    [names[c] for c in gain.index[::-1]],
    gain.to_numpy()[::-1],
    color=[BLUE if (":" in c) else GREY for c in gain.index[::-1]],
)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.set_title(
    "XGBoost with graph columns: share of the total gain, top 10 columns (blue: graph)", loc="left"
)
plt.show()
guide(reasons.sort_values("points lost", ascending=False).reset_index(names="column"))
graph_share = float(gain[[c for c in gain.index if ":" in c]].sum())
explain(
    "Calibrating the purchase models, and why a score is what it is",
    why="for a rare event a ten-group reliability curve is useless (nine groups are near zero), so two other checks are used: does the "
    "sum of the predicted probabilities match the number of frauds, and does the predicted chance match the observed share in "
    "groups taken from the top of the ranking. Then two explanations: which columns the purchase model relies on, and, for a "
    "declined applicant, which answers cost the most points. The second is the 'reason code' a lender has to give.",
    good="predicted and observed counts that agree, at the top of the ranking above all; and explanations that match what is known about the problem.",
    bad="a model trained with class weights used as it comes: it announces many times more fraud than there is.",
    here=f"month 6 had {int(y[is_exam].sum())} frauds. GraphSAGE, trained with frauds weighted 30 times, announces {purchase_check.loc[SAGE].iloc[1]:,.0f}; after isotonic calibration on month 5, "
    f"{purchase_check.loc[SAGE].iloc[2]:,.0f}. The blend announces {purchase_check.loc[BLEND].iloc[1]:,.0f} as it comes and {purchase_check.loc[BLEND].iloc[2]:,.0f} calibrated. In its top 100 purchases it "
    f"predicts {ladder.iloc[0, 1]:.0%} fraud and {ladder.iloc[0, 2]:.0%} were; in the next 200, {ladder.iloc[1, 1]:.0%} against {ladder.iloc[1, 2]:.0%}. The calibrated total is still "
    f"{purchase_check.loc[BLEND].iloc[2] / y[is_exam].sum() - 1:+.0%} off: month 5, on which the calibration was learned, had {y[is_valid].mean():.2%} of fraud and month 6 has {y[is_exam].mean():.2%}. "
    f"A calibration is only as current as the month it was learned on, which is one more reason to refresh it monthly. In the boosted model "
    f"{graph_share:.0%} of the total gain among the top ten columns comes from graph columns; the first is '{names[gain.index[0]]}'. The applicant in the table scored "
    f"{int(his_points.sum())} points; the answers that cost most are {reasons['points lost'].idxmax()} ({int(reasons['points lost'].max())} points) and "
    f"{reasons['points lost'].sort_values().index[-2]} ({int(reasons['points lost'].sort_values().iloc[-2])}).",
    plain="before betting money on the model's percentages, check that its '80% sure' purchases really are fraud four times out of five, and be able to say why each score is what it is.",
)

# %% [markdown]
# ## 10 · From probabilities to dollars
#
# A probability is not a decision. This chapter turns the two models into the two decisions, measures each policy in
# money on data the models have not seen, and checks how much the answer depends on the costs assumed.

# %%
chapter("10 · From probabilities to dollars")
COST = sim.COST_FALSE_BLOCK
exam_y, exam_amount = y[is_exam], amount[is_exam]
blocks = {
    "block nothing": np.zeros(int(is_exam.sum()), bool),
    RULE: rule_blocks[is_exam],
    LOGIT: policy.block_by_expected_cost(calibrated[LOGIT][is_exam], exam_amount, COST),
    BOOST: policy.block_by_expected_cost(calibrated[BOOST][is_exam], exam_amount, COST),
    WINNER: policy.block_by_expected_cost(calibrated[WINNER][is_exam], exam_amount, COST),
    f"{WINNER}, blocking above 50%": calibrated[WINNER][is_exam] > 0.5,
    "ceiling: every fraud and nothing else": exam_y == 1,
}
money = pd.DataFrame({name: policy.fraud_outcome(b, exam_y, exam_amount, COST) for name, b in blocks.items()}).T
contribution = lambda b: np.where(b & (exam_y == 1), exam_amount, 0.0) - np.where(
    b & (exam_y == 0), COST, 0.0
)  # noqa: E731  what each purchase adds to the net saving


def dollar_gap(a: np.ndarray, b: np.ndarray, n_boot: int = 500, seed: int = SEED) -> tuple[float, float, float]:
    """Difference in dollars between two policies on the same cases, with a bootstrap interval."""
    diff = a - b
    rng = np.random.default_rng(seed)
    draws = [diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(n_boot)]
    return float(diff.sum()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


gap_rule, gap_boost = dollar_gap(contribution(blocks[WINNER]), contribution(blocks[RULE])), dollar_gap(
    contribution(blocks[WINNER]), contribution(blocks[BOOST])
)
multipliers = np.round(np.geomspace(0.1, 10, 41), 3)
p_win = calibrated[WINNER][is_exam]
sweep = pd.DataFrame(
    [
        {"multiplier": m} | policy.fraud_outcome(p_win * exam_amount > m * COST * (1 - p_win), exam_y, exam_amount, COST)
        for m in multipliers
    ]
).set_index("multiplier")
p_boost = calibrated[BOOST][is_exam]
sweep_boost = np.array(
    [
        policy.fraud_outcome(p_boost * exam_amount > m * COST * (1 - p_boost), exam_y, exam_amount, COST)["net saving"]
        for m in multipliers
    ]
)
best_multiplier = float(sweep["net saving"].idxmax())
cost_grid = [4, 8, 12, 20, 40]
by_cost = pd.DataFrame(
    {
        c: {
            RULE: policy.fraud_outcome(blocks[RULE], exam_y, exam_amount, c)["net saving"],
            BOOST: policy.fraud_outcome(policy.block_by_expected_cost(p_boost, exam_amount, c), exam_y, exam_amount, c)[
                "net saving"
            ],
            WINNER: policy.fraud_outcome(policy.block_by_expected_cost(p_win, exam_amount, c), exam_y, exam_amount, c)[
                "net saving"
            ],
        }
        for c in cost_grid
    }
).T
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6))
show = money.drop(index="block nothing")
axes[0].barh(range(len(show)), show["net saving"] / 1e3, color=[GREY, GREY, ORANGE, BLUE, GREY, GREEN])
axes[0].set_yticks(
    range(len(show)),
    ["today's rule", "logistic", "XGBoost", "chosen model", "chosen model,\nblock above 50%", "ceiling"],
    fontsize=8,
), axes[0].invert_yaxis()
axes[0].set_title("Net saving in month 6, thousands of dollars", loc="left")
axes[1].plot(sweep.index, sweep["net saving"] / 1e3, color=BLUE, label="chosen model"), axes[1].plot(
    multipliers, sweep_boost / 1e3, color=ORANGE, label="XGBoost"
)
axes[1].axhline(money.loc[RULE, "net saving"] / 1e3, color=GREY, ls="--", label="today's rule"), axes[1].axvline(
    1, color=INK, lw=0.8
)
axes[1].set_xscale("log"), axes[1].set_xlabel("threshold, as a multiple of the expected-cost rule"), axes[1].legend(
    frameon=False, fontsize=8
), axes[1].set_title("Stricter or looser than the rule?", loc="left")
(by_cost / 1e3).plot(ax=axes[2], marker="o", color=[GREY, ORANGE, BLUE]), axes[2].set_xlabel(
    "assumed cost of one false block, dollars"
), axes[2].legend(frameon=False, fontsize=8)
axes[2].set_title("If a false block cost more or less", loc="left")
plt.show()
guide(
    money.assign(
        **{
            c: money[c].map(usd)
            for c in ("fraud loss avoided", "fraud loss suffered", "cost of false blocks", "net saving")
        },
        **{"false block rate": money["false block rate"].map("{:.3%}".format)},
    )
    .astype({"blocked": int, "frauds blocked": int, "false blocks": int})
    .reset_index(names="policy, month 6")
)
total_fraud = float(exam_amount[exam_y == 1].sum())
win_m, rule_m, boost_m, half_m = (
    money.loc[WINNER],
    money.loc[RULE],
    money.loc[BOOST],
    money.loc[f"{WINNER}, blocking above 50%"],
)
smallest_blocked = float(exam_amount[blocks[WINNER]].min())
extra_blocks = (
    blocks[WINNER] & ~blocks[f"{WINNER}, blocking above 50%"]
)  # blocked by the expected-cost rule and not by the 50% rule
explain(
    "Choosing the threshold by expected cost",
    why="the usual 'block when the chance of fraud is above 50%' ignores what is at stake. Letting a purchase through costs, on "
    "average, its chance of being fraud times its amount. Blocking it costs, on average, its chance of being genuine times the "
    "price of a false block. The purchase is blocked when the first is larger. The threshold is therefore different for every "
    "purchase: a 2,000-dollar purchase is blocked at a 1% chance of fraud, a 10-dollar one not even at 50%.",
    good="a threshold derived from the costs, applied to calibrated probabilities, and close to the best threshold found after the fact.",
    bad="one probability cut-off for all purchases, or an expected-cost rule fed with uncalibrated scores.",
    here=f"with a false block at {usd(COST)}, the chosen model blocks {int(win_m['blocked']):,} purchases in month 6, the smallest of {usd(smallest_blocked)}. It saves {usd(win_m['net saving'])} net; "
    f"blocking above 50% instead would block {int(half_m['blocked']):,} purchases and save {usd(half_m['net saving'])}, {usd(abs(win_m['net saving'] - half_m['net saving']))} "
    f"{'less' if win_m['net saving'] > half_m['net saving'] else 'more'}. The {int(extra_blocks.sum()):,} extra purchases the expected-cost rule blocks are larger ones with a smaller chance of fraud: they stop "
    f"{usd(exam_amount[extra_blocks & (exam_y == 1)].sum())} of fraud and cost {usd(COST * (extra_blocks & (exam_y == 0)).sum())} in false blocks. "
    f"Scanning thresholds from ten times looser to ten times stricter, the best is {best_multiplier:.2f} times the rule and would add {usd(sweep['net saving'].max() - win_m['net saving'])}: "
    + (
        "the rule derived from the costs is close to the best possible."
        if abs(np.log(best_multiplier)) < np.log(2.01)
        else "the probabilities still run high for month 6 (chapter 9), so a stricter cut would have paid."
    )
    + f" Ranking of the policies when the cost of a false block is varied from {usd(cost_grid[0])} to {usd(cost_grid[-1])}: the chosen model is ahead of XGBoost and of today's rule in "
    f"{int(((by_cost[WINNER] > by_cost[BOOST]) & (by_cost[WINNER] > by_cost[RULE])).sum())} of the {len(cost_grid)} cases.",
    plain="block a purchase when the money you expect to lose by letting it through is more than the trouble you expect to cause by stopping it.",
    topics=["choosing the threshold by expected cost"],
)
explain(
    "Fraud loss avoided",
    why="the dollars of fraudulent purchases that were stopped. It is the benefit side of the fraud desk, and it is measured in money "
    "because frauds are not alike: stopping one 900-dollar fraud is worth more than stopping fifty 9-dollar ones.",
    good="a large share of the fraud dollars stopped, not of the fraud cases.",
    bad="reporting it alone: blocking every purchase avoids all fraud.",
    here=f"month 6 held {usd(total_fraud)} of fraud. Today's rule stops {usd(rule_m['fraud loss avoided'])} ({rule_m['fraud loss avoided'] / total_fraud:.0%}), XGBoost without the graph "
    f"{usd(boost_m['fraud loss avoided'])} ({boost_m['fraud loss avoided'] / total_fraud:.0%}) and the chosen model {usd(win_m['fraud loss avoided'])} ({win_m['fraud loss avoided'] / total_fraud:.0%}). "
    f"Net of false blocks the chosen model is {usd(gap_rule[0])} ahead of today's rule (95% interval {usd(gap_rule[1])} to {usd(gap_rule[2])}) and {usd(gap_boost[0])} ahead of XGBoost "
    f"({usd(gap_boost[1])} to {usd(gap_boost[2])}), in one month and on {int(is_exam.sum()):,} purchases.",
    plain="how many dollars of fraud did we stop?",
    topics=["fraud loss avoided"],
)
explain(
    "False block rate",
    why="the share of genuine purchases that were blocked. It is the cost side: each one is a customer at a till with a declined "
    "card. It is tracked as a rate because a bank lives with it every day, and because it is the number a fraud model silently "
    "pushes up when it is tuned only to catch fraud.",
    good="a rate measured in hundredths of a percent, and fewer false blocks per fraud stopped than today.",
    bad="looking only at the share of alerts that are fraud: with millions of purchases a 'small' false block rate is still thousands of angry customers.",
    here=f"today's rule blocks {int(rule_m['false blocks']):,} genuine purchases in month 6 ({rule_m['false block rate']:.3%}), {rule_m['false blocks'] / max(rule_m['frauds blocked'], 1):.1f} for every fraud it "
    f"stops. The chosen model blocks {int(win_m['false blocks']):,} ({win_m['false block rate']:.3%}), {win_m['false blocks'] / win_m['frauds blocked']:.2f} per fraud stopped, while stopping "
    f"{int(win_m['frauds blocked'])} frauds against {int(rule_m['frauds blocked'])}.",
    plain="out of every 10,000 honest purchases, how many did we wrongly stop?",
    topics=["false block rate"],
)

# %% [markdown]
# ### Loans: what each approval policy earns
#
# A loan that is repaid earns its interest margin; a loan that defaults loses most of the balance still owed. With a
# probability of default for each applicant, the expected profit of each loan can be written down before approving it.

# %%
EAD_SHARE = (
    0.775  # on average a defaulting loan still owes 77.5% of the amount lent (the simulator draws it between 60% and 95%)
)
term, lent = loans["term_months"].to_numpy(), loans["loan_amount"].to_numpy()
cutoff = policy.cutoff_pd(term, sim.LGD, EAD_SHARE, sim.MARGIN_RATE, sim.AVERAGE_BALANCE)
approvals = {
    "Underwriter's rule": policy.underwriters_rule(loans),
    "Scorecard": loan_scores["Scorecard"] < cutoff,
    "Gradient boosting": loan_scores["Gradient boosting"] < cutoff,
    "ceiling: the true probability": loan_scores["True probability (ceiling)"] < cutoff,
    "approve everyone": np.ones(len(loans), bool),
}
book = pd.DataFrame(
    {
        name: policy.book(
            a[loan_holdout], loans[loan_holdout], loan_truth[loan_holdout], sim.MARGIN_RATE, sim.AVERAGE_BALANCE
        )
        for name, a in approvals.items()
    }
).T
profit_each = policy.realised_profit(
    default, lent, term, loan_truth["lgd"].to_numpy(), loan_truth["ead"].to_numpy(), sim.MARGIN_RATE, sim.AVERAGE_BALANCE
)
loan_gap = lambda a, b: dollar_gap(
    (profit_each * approvals[a])[loan_holdout], (profit_each * approvals[b])[loan_holdout]
)  # noqa: E731
card_vs_rule, boost_vs_card = loan_gap("Scorecard", "Underwriter's rule"), loan_gap("Gradient boosting", "Scorecard")
approved_card = approvals["Scorecard"] & loan_holdout
expected = float(policy.expected_loss(loan_scores["Scorecard"], sim.LGD, EAD_SHARE * lent)[approved_card].sum())
realised = float(book.loc["Scorecard", "credit loss"])
grades = pd.qcut(loan_scores["Scorecard"][approved_card], 5, labels=["A (safest)", "B", "C", "D", "E (riskiest)"])
by_grade = (
    pd.DataFrame(
        {
            "expected loss": policy.expected_loss(loan_scores["Scorecard"], sim.LGD, EAD_SHARE * lent)[approved_card],
            "realised loss": np.where(default[approved_card] == 1, -profit_each[approved_card], 0.0),
            "lent": lent[approved_card],
        }
    )
    .groupby(np.asarray(grades), observed=True)
    .sum()
    .loc[["A (safest)", "B", "C", "D", "E (riskiest)"]]
)
cut_grid = np.round(np.arange(0.04, 0.42, 0.02), 2)
sweep_loans = pd.DataFrame(
    [
        {"cut-off": c}
        | policy.book(
            (loan_scores["Scorecard"] < c)[loan_holdout],
            loans[loan_holdout],
            loan_truth[loan_holdout],
            sim.MARGIN_RATE,
            sim.AVERAGE_BALANCE,
        )
        for c in cut_grid
    ]
).set_index("cut-off")
lgd_grid = [0.45, 0.60, 0.75]
by_lgd = {}
for g in lgd_grid:
    profit_g = policy.realised_profit(
        default,
        lent,
        term,
        loan_truth["lgd"].to_numpy() * g / sim.LGD,
        loan_truth["ead"].to_numpy(),
        sim.MARGIN_RATE,
        sim.AVERAGE_BALANCE,
    )
    cut_g = policy.cutoff_pd(term, g, EAD_SHARE, sim.MARGIN_RATE, sim.AVERAGE_BALANCE)
    by_lgd[g] = {
        "Underwriter's rule": float(profit_g[approvals["Underwriter's rule"] & loan_holdout].sum()),
        "Scorecard": float(profit_g[(loan_scores["Scorecard"] < cut_g) & loan_holdout].sum()),
        "Gradient boosting": float(profit_g[(loan_scores["Gradient boosting"] < cut_g) & loan_holdout].sum()),
    }
by_lgd = pd.DataFrame(by_lgd).T
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5))
(book["profit"].drop("approve everyone") / 1e6).plot.barh(ax=axes[0], color=[GREY, BLUE, ORANGE, GREEN]), axes[
    0
].invert_yaxis(), axes[0].set_title("Profit on the hold-out,\nmillions", loc="left")
(by_grade[["expected loss", "realised loss"]] / 1e3).plot.bar(ax=axes[1], color=[BLUE, ORANGE], rot=0, width=0.78), axes[
    1
].tick_params(axis="x", labelsize=7.5), axes[1].legend(frameon=False, fontsize=8)
axes[1].set_title("Scorecard book: expected against\nrealised loss, thousands", loc="left")
axes[2].plot(sweep_loans.index, sweep_loans["profit"] / 1e6, color=BLUE, marker="o", ms=3), axes[2].axvline(
    float(np.mean(cutoff)), color=INK, lw=0.8, ls="--"
)
axes[2].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[2].set_xlabel(
    "approve when the predicted chance of default is under"
), axes[2].set_title("Profit by cut-off,\nmillions", loc="left")
plt.show()
guide(
    book.assign(
        **{c: book[c].map(usd) for c in ("lent", "profit", "credit loss")},
        **{c: book[c].map("{:.1%}".format) for c in ("approval rate", "delinquency rate")},
        **{"portfolio turnover": book["portfolio turnover"].round(3)},
    )
    .astype({"applications": int, "approved": int})
    .reset_index(names="policy, hold-out applications")
)
rule_b, card_b, boost_b = book.loc["Underwriter's rule"], book.loc["Scorecard"], book.loc["Gradient boosting"]
cut_by_term = {
    t: float(policy.cutoff_pd(np.array([t]), sim.LGD, EAD_SHARE, sim.MARGIN_RATE, sim.AVERAGE_BALANCE)[0])
    for t in (24, 36, 60)
}
explain(
    "Expected loss: PD × LGD × EAD",
    why="the expected loss of a loan is the product of three numbers: the probability of default (PD, from the model), the loss given "
    "default (LGD: the share of the balance that is never recovered) and the exposure at default (EAD: the balance still owed "
    "when it happens). It is how a lender prices a loan, sets aside provisions, and decides whether the margin pays for the risk. "
    "Here it gives the approval rule: lend when the margin expected from a good payer is larger than the expected loss.",
    good="expected losses that add up to the realised ones, grade by grade: then pricing and provisions can rely on them.",
    bad="a book where realised losses run above expected ones, above all in the riskiest grades, where the money is lost.",
    here=f"with an LGD of {sim.LGD:.0%}, an EAD of {EAD_SHARE:.1%} of the amount and a yearly margin of {sim.MARGIN_RATE:.0%}, a loan stops paying for itself at a PD of {cut_by_term[24]:.1%} for 24 months, "
    f"{cut_by_term[36]:.1%} for 36 and {cut_by_term[60]:.1%} for 60: a longer loan earns more margin and can carry more risk. On the hold-out the scorecard approves {int(card_b['approved']):,} "
    f"loans with an expected loss of {usd(expected)}; the realised loss was {usd(realised)} ({realised / expected - 1:+.1%}). By grade, the riskiest fifth was expected to lose "
    f"{usd(by_grade['expected loss'].iloc[-1])} and lost {usd(by_grade['realised loss'].iloc[-1])}.",
    plain="chance it goes wrong, times how much is lost when it does, times how much is still owed. If that is less than what the loan earns, lend.",
    topics=["expected loss (PD × LGD × EAD)"],
)
explain(
    "Approval rate",
    why="the share of applications accepted. It is the lender's growth lever and the number sales teams watch. On its own it says "
    "nothing: approving everyone maximises it. Read with the delinquency rate and the profit, it shows whether a policy lends more, "
    "or better, or both.",
    good="a policy that approves at least as many applicants and loses less, or approves more at the same loss.",
    bad="raising approvals by lowering the bar, and calling it growth.",
    here=f"the underwriter's rule approves {rule_b['approval rate']:.1%} of the hold-out applications; {rule_b['delinquency rate']:.1%} of them default and the book earns {usd(rule_b['profit'])}. "
    f"The scorecard approves {card_b['approval rate']:.1%}, with {card_b['delinquency rate']:.1%} defaulting, and earns {usd(card_b['profit'])}: {usd(card_vs_rule[0])} more (95% interval "
    f"{usd(card_vs_rule[1])} to {usd(card_vs_rule[2])}). It lends to {abs(int(card_b['approved'] - rule_b['approved'])):,} {'more' if card_b['approved'] > rule_b['approved'] else 'fewer'} applicants. Approving everyone would earn {usd(book.loc['approve everyone', 'profit'])}. "
    f"Gradient boosting earns {usd(abs(boost_vs_card[0]))} {'more' if boost_vs_card[0] > 0 else 'less'} than the scorecard (95% interval of the difference: {usd(boost_vs_card[1])} to {usd(boost_vs_card[2])}): "
    + (
        "the interval includes zero, so the readable scorecard is kept."
        if boost_vs_card[1] <= 0 <= boost_vs_card[2]
        else "the interval excludes zero; the bank has to weigh that amount against explaining every decision."
    )
    + f" With an LGD of {lgd_grid[0]:.0%} or {lgd_grid[-1]:.0%} instead of {sim.LGD:.0%} the scorecard stays ahead of the rule in {int((by_lgd['Scorecard'] > by_lgd[chr(85) + 'nderwriter' + chr(39) + 's rule']).sum())} of the {len(lgd_grid)} cases.",
    plain="out of every hundred people who ask, how many get the loan, and was it a good idea to say yes to them?",
    topics=["approval rate"],
)
explain(
    "Portfolio turnover",
    why="how fast the money lent comes back: principal collected in a year divided by the average balance outstanding. A book of "
    "short loans turns over quickly: the same capital is lent several times and mistakes are discovered soon. A book of long loans "
    "earns more margin per loan and ties capital, and risk, for longer. An approval policy changes turnover without anyone deciding it.",
    good="knowing how a new policy shifts the mix of terms before it shows up in funding needs.",
    bad="comparing the profit of two policies without noticing that one of them locks capital for twice as long.",
    here=f"the scorecard's cut-off is higher for long loans, so its book is {(term[approvals['Scorecard'] & loan_holdout] == 60).mean():.0%} 60-month loans against "
    f"{(term[approvals[chr(85) + 'nderwriter' + chr(39) + 's rule'] & loan_holdout] == 60).mean():.0%} under the underwriter's rule. Turnover in the first year is {card_b['portfolio turnover']:.3f} against "
    f"{rule_b['portfolio turnover']:.3f} ({card_b['portfolio turnover'] / rule_b['portfolio turnover'] - 1:+.1%}): a dollar lent stays out about {12 / card_b['portfolio turnover']:.1f} months on average "
    f"instead of {12 / rule_b['portfolio turnover']:.1f}. "
    + (
        "The new policy lends much more and hardly changes how fast the book turns; the treasury's question is the volume, not the speed."
        if abs(card_b["portfolio turnover"] / rule_b["portfolio turnover"] - 1) < 0.05
        else "The treasury needs to know that before the policy changes."
    ),
    plain="how many times a year the same dollar can be lent again.",
    topics=["portfolio turnover"],
)

# %% [markdown]
# ## 11 · Fairness, risks and what to watch in production
#
# The loan model never receives the sensitive attribute. That does not make its decisions the same for both groups:
# other columns carry part of the same information. This chapter measures the decisions by group, with the three
# measures a regulator would ask for, and then lists what has to be watched once both models are in use.

# %%
chapter("11 · Fairness, risks and what to watch in production")
group, good = loans["group"].to_numpy(), default == 0
card_district = Scorecard(LOAN_COLUMNS + ["district"], cuts=CUTS).fit(loans[loan_train], default[loan_train])
pd_district = card_district.predict_proba(loans)
fair_policies = {
    "Underwriter's rule": approvals["Underwriter's rule"],
    "Scorecard": approvals["Scorecard"],
    "Scorecard with district": pd_district < cutoff,
    "ceiling: the true probability": approvals["ceiling: the true probability"],
}
fair = pd.DataFrame(
    {
        name: fairness.summary(a[loan_holdout], group[loan_holdout], good[loan_holdout])
        | {
            "approval rate, group A": a[loan_holdout & (group == "A")].mean(),
            "approval rate, group B": a[loan_holdout & (group == "B")].mean(),
            "profit": float(profit_each[a & loan_holdout].sum()),
        }
        for name, a in fair_policies.items()
    }
).T
by_group = fairness.report(approvals["Scorecard"][loan_holdout], group[loan_holdout], good[loan_holdout])
n_group = by_group["applicants"]
parity_test = fairness.two_proportions(
    int(round(by_group.loc["B", "approval rate"] * n_group["B"])),
    int(n_group["B"]),
    int(round(by_group.loc["A", "approval rate"] * n_group["A"])),
    int(n_group["A"]),
)
ratio_by_cut = pd.Series(
    {
        c: fairness.summary((loan_scores["Scorecard"] < c)[loan_holdout], group[loan_holdout], good[loan_holdout])[
            "disparate impact ratio"
        ]
        for c in cut_grid
    }
)
within = pd.DataFrame(
    {
        "predicted default rate": pd.Series(loan_scores["Scorecard"][loan_holdout]).groupby(group[loan_holdout]).mean(),
        "observed": pd.Series(default[loan_holdout]).groupby(group[loan_holdout]).mean(),
    }
)
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5))
fair[["approval rate, group A", "approval rate, group B"]].plot.bar(ax=axes[0], color=[BLUE, ORANGE], rot=0, width=0.78)
axes[0].set_xticklabels(
    ["underwriter's\nrule", "scorecard", "scorecard\nwith district", "true\nprobability"], fontsize=7.5
), axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].legend(["group A", "group B"], frameon=False, fontsize=8), axes[0].set_title("Approval rate by group", loc="left")
axes[1].plot(ratio_by_cut.index, ratio_by_cut, color=BLUE, marker="o", ms=3), axes[1].axhline(
    0.8, color=AMBER, ls="--"
), axes[1].text(ratio_by_cut.index[-1], 0.805, "four fifths", ha="right", fontsize=8)
axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), axes[1].set_xlabel(
    "approve when the predicted chance of default is under"
), axes[1].set_title("Approval rate of B ÷ approval rate of A", loc="left")
within.plot.bar(ax=axes[2], color=[BLUE, ORANGE], rot=0, width=0.7), axes[2].yaxis.set_major_formatter(
    lambda v, _: f"{v:.0%}"
), axes[2].legend(frameon=False, fontsize=8)
axes[2].set_title("Scorecard: predicted against observed, by group", loc="left")
plt.show()
guide(fair.assign(profit=fair["profit"].map(usd)).round(3).reset_index(names="policy, hold-out applications"))
guide(by_group.round(3).reset_index())
card_f, rule_f, district_f, truth_f = (
    fair.loc["Scorecard"],
    fair.loc["Underwriter's rule"],
    fair.loc["Scorecard with district"],
    fair.loc["ceiling: the true probability"],
)
parity_test.show(
    "Demographic parity",
    why="the simplest fairness question: are the two groups approved at the same rate? It looks only at decisions, not at whether "
    "they were right. The two-proportion test says whether the gap in approval rates could be chance.",
    good="approval rates that are close, or a gap the bank can explain with columns that are legitimate reasons to decline.",
    bad="a large gap produced by a column that only stands in for the group.",
    here=f"The scorecard approves {parity_test.extra['pa']:.1%} of group B and {parity_test.extra['pb']:.1%} of group A: a difference of {card_f['parity difference'] * 100:+.1f} points "
    f"({parity_test.ci[0] * 100:+.1f} to {parity_test.ci[1] * 100:+.1f}). The gap is not chance and its size is {parity_test.effect_size}. The underwriter's rule has a wider one, "
    f"{rule_f['parity difference'] * 100:+.1f} points, because it declines on any late payment and on short credit histories, both more common in group B.",
    plain="out of a hundred applicants from each group, how many get the loan? Here, almost the same number, and not exactly.",
    topics=["demographic parity"],
)
explain(
    "Equal opportunity",
    why="a sharper question: among the applicants who would have repaid, are the two groups approved at the same rate? It compares "
    "like with like (good payers with good payers), so a gap here means deserving applicants of one group are turned away more "
    "often. It needs the outcome of people who were declined, which a real bank does not have; the simulator does.",
    good="equal approval rates among good payers.",
    bad="a gap: the model's mistakes fall more on one group.",
    here=f"among those who repaid, the scorecard approved {by_group.loc['A', 'approval rate among good payers']:.1%} of group A and {by_group.loc['B', 'approval rate among good payers']:.1%} of group B: "
    f"{card_f['equal opportunity difference'] * 100:+.1f} points. Under the underwriter's rule the gap is {rule_f['equal opportunity difference'] * 100:+.1f} points. A real bank can only estimate this, "
    "for example by approving a small random sample of declined applicants and following them.",
    plain="of the people who would have paid back, did both groups get the same chance?",
    topics=["equal opportunity"],
)
below = ratio_by_cut[ratio_by_cut < 0.8]
explain(
    "Disparate impact and the four-fifths rule",
    why="the regulator's yardstick: divide the approval rate of the group approved less often by the other's. If the result is under "
    "four fifths (0.8), the policy is presumed to have a disparate impact and the lender must show that the columns behind it are "
    "necessary and that no less harmful alternative does the job.",
    good="a ratio above 0.8, checked at the cut-off actually in use and at the ones the bank might move to.",
    bad="a ratio under 0.8, or one computed once at launch and never again: tightening the cut-off in a downturn lowers it.",
    here=f"the ratio is {card_f['disparate impact ratio']:.3f} for the scorecard and {rule_f['disparate impact ratio']:.3f} for the underwriter's rule. Adding the district column would raise the Gini from "
    f"{gini(loan_scores['Scorecard'], loan_holdout):.3f} to {gini(pd_district, loan_holdout):.3f}, change the profit by {usd(district_f['profit'] - card_f['profit'])} and lower the ratio to "
    f"{district_f['disparate impact ratio']:.3f}: a column that only stands in for the group and for what the bank cannot see buys nothing, so it stays out. The ratio depends on the cut-off (middle chart): "
    + (
        f"at a single cut-off of {below.index.max():.0%} or lower it falls under 0.8."
        if len(below)
        else f"over the whole range tried, down to a cut-off of {ratio_by_cut.index.min():.0%}, it stays above 0.8 (lowest: {ratio_by_cut.min():.2f})."
    )
    + f" The most accurate model possible, the true probability, has a ratio of {truth_f['disparate impact ratio']:.3f}: it sees the savings cushion, which differs between the groups. More accuracy does not mean more parity.",
    plain="if one group is approved at less than four fifths of the rate of the other, the bank has to justify why.",
    topics=["disparate impact (four-fifths rule)"],
)
explain(
    "Three definitions that cannot all hold",
    why="parity (same approval rates), equal opportunity (same approval rates among good payers) and calibration within groups (a "
    "predicted 10% means 10% in both groups) are all reasonable, and when the groups differ in their default rates no model can "
    "satisfy the three at once. Which one to give up is a decision for the bank and its regulator, not for the model.",
    good="knowing which of the three the policy satisfies, and saying so.",
    bad="claiming a model is 'fair' without saying by which definition.",
    here=f"the scorecard is close to parity (ratio {card_f['disparate impact ratio']:.2f}) and pays for it in calibration: it predicts {within.loc['B', 'predicted default rate']:.1%} of defaults for group B and "
    f"{within.loc['B', 'observed']:.1%} happen; for group A, {within.loc['A', 'predicted default rate']:.1%} and {within.loc['A', 'observed']:.1%}. Among approved loans group B defaults at "
    f"{by_group.loc['B', 'default rate of those approved']:.1%} and group A at {by_group.loc['A', 'default rate of those approved']:.1%}. The reason is the hidden savings cushion: the model cannot see why group B "
    "is riskier, so it treats the groups more alike than their outcomes are.",
    plain="there are several ways to be fair, and they pull against each other. A bank has to pick one on purpose.",
)

# %%
model_card = pd.DataFrame(
    [
        (
            "Model",
            f"Application scorecard: logistic regression on {len(LOAN_COLUMNS)} binned columns, {len(card.table_)} bins, points scaled so that 600 = odds of 30 to 1",
        ),
        (
            "Intended use",
            "Ranking personal-loan applications and estimating a probability of default, to approve or decline with a cut-off set from margin and loss assumptions",
        ),
        (
            "Not intended for",
            "Pricing, limits on other products, collections, or any population not represented in training (business loans, applicants with no bureau record)",
        ),
        (
            "Training data",
            f"{int(loan_train.sum()):,} simulated applications from quarters 1 to 8, {default[loan_train].mean():.1%} of which defaulted; outcomes known for every applicant (a real bank only sees approved loans)",
        ),
        ("Columns used", ", ".join(LOAN_COLUMNS)),
        (
            "Columns excluded on purpose",
            "group (sensitive attribute); district (a proxy for it: no gain in profit, lower approval ratio)",
        ),
        (
            "Ranking",
            f"Gini {card_gini.iloc[0]:.3f} on the hold-out, {card_gini.iloc[1]:.3f} on quarters 9 to 12; gradient boosting {loan_board.loc['Gradient boosting', 'Gini']:.3f} on the hold-out",
        ),
        (
            "Calibration",
            f"ECE {ece_hold:.3f} on the hold-out; {ece_later:.3f} in the downturn before recalibration, {repair.loc['Platt scaling', 'ECE']:.3f} after Platt scaling on one quarter",
        ),
        (
            "By group",
            f"Approval {by_group.loc['A', 'approval rate']:.1%} (A) and {by_group.loc['B', 'approval rate']:.1%} (B); ratio {card_f['disparate impact ratio']:.2f}; "
            f"among good payers {by_group.loc['A', 'approval rate among good payers']:.1%} and {by_group.loc['B', 'approval rate among good payers']:.1%}; under-predicts default for group B",
        ),
        (
            "Known limits",
            "Level drifts with the economy; one column (inquiries) changed meaning in quarter 9; a driver of default (savings) is not observed",
        ),
        (
            "Monitoring",
            "Quarterly: KS distance of each column against training, ECE, Gini, approval ratio between groups. Recalibrate when ECE passes 0.02",
        ),
        ("Owner and review", "Credit risk; reviewed every quarter and after any change in bureau definitions"),
    ],
    columns=["section", "content"],
)
guide(model_card)
explain(
    "A model card",
    why="a one-page record that travels with the model: what it is for and not for, what it was trained on, how well it ranks and how "
    "well it is calibrated, how its decisions differ by group, what is known to go wrong, and who looks after it. It is what lets "
    "someone who did not build the model decide whether to use it, and what a regulator or an auditor asks for first.",
    good="numbers taken from the evaluation, limits stated plainly, and results by group next to the overall ones.",
    bad="a card that only lists strengths, or that is written once and not updated when the model or the population changes.",
    here=f"every figure in the card above is computed in this notebook. It says the uncomfortable parts too: the level drifted in the downturn (ECE {ece_later:.3f}), one column changed meaning, and the "
    f"model under-predicts default for group B by {(within.loc['B', 'observed'] - within.loc['B', 'predicted default rate']) * 100:.1f} points. The purchase model would get its own card, with recall by "
    "kind of fraud in place of results by group.",
    plain="the label on the tin: what is inside, what it is for, what it is not for, and when it was last checked.",
    topics=["model card"],
)
watch = pd.DataFrame(
    [
        (
            "Purchases",
            "A fraud tactic the model has never seen",
            "the label-free detector flags purchases the model scores low",
            "weekly: Isolation Forest top alerts with a model score under 10%",
            "a cluster of them: label by hand, retrain",
        ),
        (
            "Purchases",
            "Rings change merchants faster than the graph is rebuilt",
            "ring purchases found late",
            "share of confirmed ring frauds that were blocked",
            "falls for two weeks: rebuild the graph daily",
        ),
        (
            "Purchases",
            "Probabilities drift with the fraud rate",
            "predicted frauds differ from confirmed ones",
            "monthly: sum of probabilities against confirmed frauds (14-day lag)",
            "more than 20% apart: recalibrate",
        ),
        (
            "Purchases",
            "Too many good customers blocked",
            "complaints, abandoned cards",
            "false block rate, daily",
            f"above {win_m['false block rate'] * 1.5:.2%}: review the cost assumption",
        ),
        (
            "Loans",
            "The economy turns",
            "more defaults than predicted in every grade",
            "quarterly: ECE and predicted against observed by grade",
            "ECE above 0.02: Platt scaling on the latest quarter",
        ),
        (
            "Loans",
            "A column changes meaning",
            "its distribution moves, its points with it",
            "quarterly: KS distance of each column against training",
            "above 0.1: investigate before trusting the score",
        ),
        (
            "Loans",
            "The approval gap between groups widens",
            "ratio of approval rates falls",
            "quarterly, and before any change of cut-off",
            "under 0.85: review; under 0.8: do not deploy",
        ),
        (
            "Loans",
            "Only approved loans have outcomes",
            "the model is never tested on the people it declines",
            "a small random sample of declined applicants approved on purpose",
            "kept permanently",
        ),
    ],
    columns=["model", "what can go wrong", "how it shows", "what to measure", "when to act"],
)
guide(watch)
explain(
    "What to watch once the models are in use",
    why="every weakness found in this notebook becomes a line in a monitoring plan: what would go wrong, the number that would show "
    "it, and the threshold at which someone acts.",
    good="few measures, each tied to a decision, computed automatically.",
    bad="a dashboard of forty metrics nobody acts on, or none at all until the losses show up in the accounts.",
    here=f"eight lines, each from a result above. Two of them come from what the simulator made visible and a real bank must arrange on purpose: frauds are only confirmed after {sim.LABEL_DELAY} days, "
    "so every purchase measure runs two weeks behind; and a lender never sees how declined applicants would have behaved, so a small random sample has to be approved to keep the model honest.",
    plain="a short list of warning lights, and what to do when each one comes on.",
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
detector_takeover = float(found.loc["Isolation Forest", "recall: takeover"])
decisions = [
    f"**Replace today's fraud rule by the model, and block by expected cost.** In the exam month the rule saved {usd(rule_m['net saving'])} net of false blocks and the chosen model {usd(win_m['net saving'])}: "
    f"{usd(gap_rule[0])} more in one month (95% interval {usd(gap_rule[1])} to {usd(gap_rule[2])}). It stops {win_m['fraud loss avoided'] / total_fraud:.0%} of the fraud dollars against {rule_m['fraud loss avoided'] / total_fraud:.0%}.",
    f"**Give the model the graph of who buys where, rebuilt every week.** Without it the boosted model finds {exam.loc[BOOST, 'recall: ring']:.0%} of ring purchases in the exam month; with it, "
    f"{exam.loc[WINNER, 'recall: ring']:.0%}. PR AUC goes from {exam.loc[BOOST, 'PR AUC']:.3f} to {exam.loc[WINNER, 'PR AUC']:.3f} (difference {exam_gap[0]:+.3f}, interval {exam_gap[1]:+.3f} to {exam_gap[2]:+.3f}).",
    f"**Retrain and recalibrate every month.** A model one month old finds {fresh_takeover:.0%} of the new takeover fraud; two months old, {frozen_takeover:.0%}. Calibrated on month 5, the probabilities "
    f"announce {purchase_check.loc[BLEND].iloc[2] / y[is_exam].sum() - 1:+.0%} more fraud than month 6 had.",
    f"**Keep a label-free detector running beside the model.** Isolation Forest found {detector_takeover:.0%} of the takeover purchases without ever having seen a fraud. It is the tripwire for the next tactic.",
    f"**Replace the underwriter's rule by the scorecard, with a cut-off set from margin and loss.** On the hold-out it approves {card_b['approval rate']:.1%} of applicants instead of {rule_b['approval rate']:.1%} "
    f"and earns {usd(card_vs_rule[0])} more ({usd(card_vs_rule[1])} to {usd(card_vs_rule[2])}).",
    f"**Keep the scorecard, not gradient boosting, and keep district out of it.** Boosting changes the profit by {usd(boost_vs_card[0])} (interval {usd(boost_vs_card[1])} to {usd(boost_vs_card[2])}); "
    f"district changes it by {usd(district_f['profit'] - card_f['profit'])} and lowers the approval ratio between groups from {card_f['disparate impact ratio']:.2f} to {district_f['disparate impact ratio']:.2f}.",
    f"**Reset the scorecard's level when the economy turns.** In the downturn it predicted {by_vintage.loc[sim.DRIFT_FROM:, 'predicted by the scorecard'].mean():.1%} of defaults and "
    f"{by_vintage.loc[sim.DRIFT_FROM:, 'observed'].mean():.1%} happened; Platt scaling on one quarter of outcomes brought the ECE from {repair.loc['as it is', 'ECE']:.3f} to {repair.loc['Platt scaling', 'ECE']:.3f}.",
    f"**Publish the model card and watch the approval ratio.** It is {card_f['disparate impact ratio']:.2f} today"
    + (
        f" and falls under 0.8 if the cut-off is tightened to {below.index.max():.0%}."
        if len(below)
        else " and stays above 0.8 over the cut-offs tried."
    )
    + f" The scorecard under-predicts default for group B by {(within.loc['B', 'observed'] - within.loc['B', 'predicted default rate']) * 100:.1f} points.",
]
say("\n".join(f"{i}. {d}" for i, d in enumerate(decisions, 1)))
others = study.drop(index="as it is")
findings = [
    f"None of the six ways of handling the imbalance helped the boosted model: PR AUC {others['PR AUC'].min():.3f} to {others['PR AUC'].max():.3f}, against {plain_recipe['PR AUC']:.3f} for the data as it is.",
    f"Cost-sensitive training caught {usd(abs(dollars_cost - dollars_plain))} {'less' if dollars_cost < dollars_plain else 'more'} fraud in the top {ALERTS} than the plain model. The costs did their work in the threshold, not in the training.",
    f"The four label-free detectors found at most {found['recall: ring'].max():.0%} of ring purchases. What is ordinary by construction cannot be found by looking for the unusual.",
    f"The graph network did not beat hand-made graph columns on its own ({board[SAGE]['PR AUC']:.3f} against {board[BOOST_GRAPH]['PR AUC']:.3f} on month 5). It earned its place in the blend, "
    f"by {gap_blend[0]:+.3f} (interval {gap_blend[1]:+.3f} to {gap_blend[2]:+.3f}).",
    f"Blocking above 50% would have saved {usd(half_m['net saving'])}, within {usd(abs(win_m['net saving'] - half_m['net saving']))} of the expected-cost rule; and the best threshold after the fact was "
    f"{best_multiplier:.1f} times stricter than the rule, because month 6 had less fraud than month 5.",
    f"The most accurate credit model possible would be the least equal: with the true probabilities the approval ratio between groups is {truth_f['disparate impact ratio']:.2f}, against {card_f['disparate impact ratio']:.2f} for the scorecard.",
    f"Approving every applicant would have earned {usd(book.loc['approve everyone', 'profit'])}, more than the underwriter's rule ({usd(rule_b['profit'])}): the rule was declining profitable customers.",
]
say("**What was tried and did not pay, or surprised:**\n\n" + "\n".join(f"- {f}" for f in findings))


# %% [markdown]
# ## 14 · Tests
#
# The checks below run every time the notebook is executed. If one fails, the page is not built.


# %%
def test_the_simulator_is_reproducible():
    assert again.transactions.equals(tx) and again.applications.equals(loans)


def test_purchases_stay_inside_the_180_days_and_fraud_is_rare():
    assert tx["time"].between(0, sim.DAYS).all() and 0.0025 < y.mean() < 0.004


def test_the_three_periods_do_not_overlap():
    assert tx["time"][is_train].max() < tx["time"][is_valid].min() <= tx["time"][is_valid].max() < tx["time"][is_exam].min()
    assert not (loan_train & loan_holdout).any() and not (loan_holdout & loan_later).any()


def test_purchase_columns_use_only_the_past():
    early = tx[tx["time"] < 100]
    assert np.allclose(
        F.build(early).to_numpy(), X[: len(early)].to_numpy(), equal_nan=True
    )  # dropping the future changes nothing


def test_graph_columns_use_only_the_past():
    early = tx[tx["time"] < 98]
    rebuilt = G.build(early, len(bank.accounts), len(bank.merchants)).hand_made
    assert np.allclose(rebuilt.to_numpy(), graph.hand_made[: len(early)].to_numpy(), equal_nan=True)


def test_graphsage_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    n, d, m = 30, 5, 40
    from scipy import sparse

    a = sparse.random(n, n, 0.2, random_state=1, format="csr")
    a = (sparse.diags(1 / np.maximum(a.sum(1).A1, 1e-9)) @ a).tocsr()
    x, src, dst, ex = rng.normal(size=(n, d)), rng.integers(-1, n, m), rng.integers(-1, n, m), rng.normal(size=(m, 3))
    target, w = rng.integers(0, 2, m).astype(float), rng.uniform(0.5, 2, m)
    p = {k: v.astype(np.float64) + 0.05 for k, v in graphsage.init(d, 3, 4, 1).items()}
    _, grad = graphsage.loss_and_gradient(p, x, a, src, dst, ex, target, w)
    for k in p:
        idx = tuple(int(rng.integers(0, s)) for s in p[k].shape)
        keep = p[k][idx]
        p[k][idx] = keep + 1e-6
        up = graphsage.loss_and_gradient(p, x, a, src, dst, ex, target, w)[0]
        p[k][idx] = keep - 1e-6
        down = graphsage.loss_and_gradient(p, x, a, src, dst, ex, target, w)[0]
        p[k][idx] = keep
        assert abs((up - down) / 2e-6 - grad[k][idx]) < 1e-6


def test_focal_loss_gradient_matches_finite_differences():
    labels, raw = np.array([1.0, 0, 1, 0]), np.array([-1.2, 0.3, 2.0, -3.0])
    g, h = imbalance.focal_objective(2.0, 0.25)(labels, raw)
    numeric = (imbalance.focal_loss(labels, raw + 1e-5) - imbalance.focal_loss(labels, raw - 1e-5)) / 2e-5
    assert np.allclose(g, numeric, atol=1e-7) and (h > 0).all()


def test_resampling_keeps_real_rows_and_smote_stays_between_frauds():
    Xs, ys = imbalance.smote(X_train[:60_000], y_train[:60_000], 10, 5, SEED)
    rare = X_train[:60_000][y_train[:60_000] == 1]
    new = Xs[60_000:]
    assert (ys[60_000:] == 1).all() and (new >= rare.min(0) - 1e-9).all() and (new <= rare.max(0) + 1e-9).all()
    Xu, yu = imbalance.undersample(X_train, y_train, 10, SEED)
    assert yu.sum() == y_train.sum() and len(yu) == 11 * y_train.sum()


def test_the_scorecard_adds_up_and_ranks_like_its_probability():
    some = loans[loan_holdout].head(500)
    assert np.array_equal(card.points(some).sum(axis=1).to_numpy(), card.score(some))
    assert st.spearmanr(card.score(some), card.predict_proba(some)).statistic < -0.99  # more points, less risk


def test_calibration_helpers_on_known_cases():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.6, 20_000)
    outcome = (rng.uniform(size=20_000) < p).astype(int)
    assert calibration.ece(outcome, p) < 0.01 and calibration.hosmer_lemeshow(outcome, p).p > 0.01
    squeezed = p**2  # a distorted version of the same ranking
    fixed = calibration.platt(outcome, squeezed)(squeezed)
    assert (
        calibration.ece(outcome, fixed) < calibration.ece(outcome, squeezed)
        and st.spearmanr(fixed, squeezed).statistic > 0.999
    )


def test_the_two_decision_rules_are_what_they_say():
    p, a = np.array([0.01, 0.2, 0.6]), np.array([2000.0, 40.0, 10.0])
    assert np.array_equal(policy.block_by_expected_cost(p, a, 12.0), p > 12.0 / (a + 12.0))
    cut = policy.cutoff_pd(np.array([36]), sim.LGD, 0.775, sim.MARGIN_RATE, sim.AVERAGE_BALANCE)
    assert (
        abs(
            policy.expected_profit(
                cut, np.array([10_000.0]), np.array([36]), sim.LGD, 0.775, sim.MARGIN_RATE, sim.AVERAGE_BALANCE
            )[0]
        )
        < 1e-6
    )


def test_two_proportion_test_matches_statsmodels():
    from statsmodels.stats.proportion import proportions_ztest

    ours = fairness.two_proportions(430, 1000, 380, 900)
    z, p = proportions_ztest([430, 380], [1000, 900])
    assert ours.statistic == pytest.approx(z, rel=1e-9) and ours.p == pytest.approx(p, rel=1e-9)


def test_the_chosen_models_beat_what_the_bank_does_today():
    assert exam.loc[WINNER, "PR AUC"] > exam.loc[BOOST, "PR AUC"] > exam.loc[RULE, "PR AUC"]
    assert gap_rule[1] > 0 and card_vs_rule[1] > 0  # both intervals exclude zero


def test_the_graph_network_finds_the_planted_rings():
    assert board[SAGE]["recall: ring"] > 2 * no_graph["recall: ring"] and collusive_found >= 0.5 * min(collusive_active, 20)


def test_every_topic_of_the_contract_is_demonstrated():
    assert not not_covered, f"not demonstrated: {not_covered}"


def test_the_summary_at_the_top_matches_the_results():
    assert (
        usd(rule_m["net saving"]),
        usd(win_m["net saving"]),
        f"{exam.loc[BOOST, 'recall: ring']:.0%}",
        f"{exam.loc[WINNER, 'recall: ring']:.0%}",
    ) == ("$47,053", "$64,578", "31%", "79%")
    assert (
        f"{rule_b['approval rate']:.1%}",
        f"{card_b['approval rate']:.1%}",
        f"{card_vs_rule[0] / 1e6:.2f}",
        f"{card_f['disparate impact ratio']:.2f}",
    ) == ("55.7%", "89.8%", "2.75", "0.95")
    assert WINNER == BLEND and len(tx) == 500_000 and len(loans) == 40_000


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"


# %% tags=["export"]
def series(values, digits: int = 5) -> list:
    return [round(float(v), digits) for v in values]


scorecard_export = {
    col: {
        "coef": float(card.model_.coef_[0][i]),
        "edges": [float(e) for e in card.edges_[col][1:-1]] if col in card.edges_ else None,
        "bins": card.table_[card.table_["column"] == col][["bin", "woe", "points"]].to_dict("records"),
    }
    for i, col in enumerate(LOAN_COLUMNS)
}
results = {
    "purchases": len(tx),
    "accounts": int(tx["account"].nunique()),
    "merchants": int(tx["merchant"].nunique()),
    "fraud_rate": float(y.mean()),
    "applications": len(loans),
    "topics": len(TOPICS),
    "kinds": {k: int((kind == k).sum()) for k in KINDS},
    "alerts": ALERTS,
    "winner": WINNER,
    "cost_false_block": COST,
    "split": {"train": int(is_train.sum()), "validation": int(is_valid.sum()), "exam": int(is_exam.sum())},
    "league": {name: {k: float(v) for k, v in league.loc[name].items()} for name in league.index},
    "exam": {name: {k: float(v) for k, v in exam.loc[name].items()} for name in exam.index},
    "winner_interval": [win_low, win_high],
    "exam_gap": list(exam_gap),
    "exam_gap_single": list(exam_gap_single),
    "duel": {k: list(v) for k, v in duel.items()},
    "detectors": {name: {k: float(v) for k, v in found.loc[name].items()} for name in found.index},
    "recipes": {
        name: {
            "PR AUC": float(study.loc[name, "PR AUC"]),
            "times": float(study.loc[name, "times the real rate"]),
            "dollars": float(study.loc[name, "fraud dollars caught (ranking by expected loss)"]),
        }
        for name in study.index
    },
    "graph": {
        "nodes": int(len(graph.x)),
        "links": int(graph.adjacency.nnz // 2),
        "snapshots": snapshots,
        "loss": series(sage_loss),
        "seconds": sage_seconds,
        "no_graph": {k: float(v) for k, v in no_graph.items()},
        "collusive_found": collusive_found,
        "collusive_active": collusive_active,
    },
    "backtest": back[["scored on month", "model", "PR AUC", "recall: ring", "recall: takeover"]].to_dict("records"),
    "takeover": {"frozen": float(frozen_takeover), "fresh": float(fresh_takeover)},
    "money": {name: {k: float(v) for k, v in money.loc[name].items()} for name in money.index},
    "total_fraud": total_fraud,
    "gap_rule": list(gap_rule),
    "gap_boost": list(gap_boost),
    "sweep": {
        "multiplier": series(multipliers, 3),
        "net": series(sweep["net saving"], 0),
        "avoided": series(sweep["fraud loss avoided"], 0),
        "false_blocks": series(sweep["false blocks"], 0),
        "false_block_rate": series(sweep["false block rate"], 6),
        "frauds": series(sweep["frauds blocked"], 0),
        "net_boost": series(sweep_boost, 0),
        "best": best_multiplier,
    },
    "by_cost": {str(c): {k: float(v) for k, v in by_cost.loc[c].items()} for c in by_cost.index},
    "loans": {
        "board": {name: {k: float(v) for k, v in loan_board.loc[name].items()} for name in loan_board.index},
        "later_gini": {name: float(loan_exam.loc[(name, "quarters 9-12 (out-of-time)"), "Gini"]) for name in loan_scores},
        "book": {name: {k: float(v) for k, v in book.loc[name].items()} for name in book.index},
        "card_vs_rule": list(card_vs_rule),
        "boost_vs_card": list(boost_vs_card),
        "delong_p": float(test_auc["p"]),
        "expected": expected,
        "realised": realised,
        "cut_by_term": {str(k): v for k, v in cut_by_term.items()},
        "sweep": {
            "cut": series(cut_grid, 2),
            "approval": series(sweep_loans["approval rate"]),
            "delinquency": series(sweep_loans["delinquency rate"]),
            "profit": series(sweep_loans["profit"], 0),
            "ratio": series(ratio_by_cut),
        },
        "vintage": {
            "quarter": [int(q) for q in by_vintage.index],
            "predicted": series(by_vintage.iloc[:, 0]),
            "observed": series(by_vintage["observed"]),
        },
        "reliability": {
            "hold": {"predicted": series(rel_hold["predicted"]), "observed": series(rel_hold["observed"])},
            "later": {"predicted": series(rel_later["predicted"]), "observed": series(rel_later["observed"])},
            "after": {
                name: {
                    "predicted": series(calibration.reliability(default[after], p)["predicted"]),
                    "observed": series(calibration.reliability(default[after], p)["observed"]),
                }
                for name, p in repaired.items()
            },
        },
        "ece": {
            "hold": ece_hold,
            "later": ece_later,
            "repair": {name: float(repair.loc[name, "ECE"]) for name in repair.index},
        },
        "hl": {"hold_p": hl_hold.p, "later_p": hl_later.p},
        "fair": {name: {k: float(v) for k, v in fair.loc[name].items()} for name in fair.index},
        "within": {g: {k: float(v) for k, v in within.loc[g].items()} for g in within.index},
        "by_group": {g: {k: float(v) for k, v in by_group.loc[g].items()} for g in by_group.index},
        "district_gini": float(gini(pd_district, loan_holdout)),
        "scorecard": {"intercept": float(card.model_.intercept_[0]), "columns": scorecard_export},
        "default_rate": {"early": early_rate, "late": late_rate},
    },
    "purchase_check": {name: [float(v) for v in purchase_check.loc[name]] for name in purchase_check.index},
    "stats": {"leak_random": leak_random, "leak_time": leak_time, "leaky_pr_auc": float(leaky_valid["PR AUC"])},
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "networkx")},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml02_fraud_credit.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
print(f"{len(results['covered'])} topics demonstrated · {results['seconds']} s · results written")
