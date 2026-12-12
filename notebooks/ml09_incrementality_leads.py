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
# # Campaign incrementality and lead scoring: who to contact, and who to call first
#
# **Question.** A company sells invoicing software to small businesses. Marketing runs a campaign that offers
# 200,000 accounts an upgrade, and sales works a pipeline of 30,000 leads for its largest plan. Which accounts
# should get the campaign so that it creates upgrades instead of paying for upgrades that would have happened
# anyway? And which leads should the sales team call first?
#
# **How this notebook is written.** It is a story in 15 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# The project has two halves. Chapters 3 to 9 are about the campaign: an experiment with a control group, why its
# obvious reading is wrong, and models that estimate the effect of the campaign on each account (uplift). Chapters
# 10 to 12 are about the pipeline: its funnel and its costs, a score for new leads, and the order in which they are
# called. Chapter 14 is a glossary of all 35 terms, defined by what they did here.
#
# All data is simulated. The simulator is part of the project, so the true effect of the campaign on every account
# and the true chance of winning every lead are known, and every method can be checked against them. Nothing comes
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
from scipy import stats as st
from sklearn.metrics import average_precision_score, roc_auc_score

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p09_incrementality)
from mlkit import calibration as cal  # noqa: E402
from mlkit import compare, groups, stats, story, strata  # noqa: E402
from mlkit import experiment as ex  # noqa: E402
from mlkit import repeated as rep  # noqa: E402
from mlkit import uplift as up  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p09_incrementality.data_gen import simulate as sim  # noqa: E402
from p09_incrementality.src import campaign as cp  # noqa: E402
from p09_incrementality.src import leads as ld  # noqa: E402
from p09_incrementality.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.width", 170, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
usd2 = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.2f}"  # noqa: E731
pts = lambda v: f"{100 * v:+.2f} points"  # noqa: E731  a difference between two rates, in percentage points
pct_axis = lambda v, _: f"{v:.0%}"  # noqa: E731
TREATED, CONTROL = cp.TREATED, cp.CONTROL  # the two groups of the experiment: "Campaign" and "Control"
TODAY_SHARE = 0.30  # share of accounts the campaign goes to today: the top of the propensity ranking
SEGMENTS = sim.SEGMENTS

world = sim.simulate()  # the accounts and the leads as the company's systems export them, and the truth behind them
raw_accounts, raw_leads, spend = world.accounts, world.leads, world.spend
hidden = world.truth  # what only the simulator knows; never used to build anything, only to score

# %% [markdown]
# ## 1 · Executive summary
#
# - **The decision.** Choose the accounts for the upgrade campaign by the effect the campaign has on them (an uplift
#   model), not by how likely they are to upgrade. And give the sales team's fast calls to the leads with the highest
#   score x expected contract, instead of calling in order of arrival.
# - **What the campaign really does.** In an experiment with a random control group inside each lifecycle segment, the
#   campaign adds **+2.40** points to the upgrade rate (95% interval +2.18 to +2.63; the simulator's truth is +2.46).
#   The dashboard reading, all contacted accounts against all the others, says **+4.21**: the contacted group had more
#   of the segments that upgrade alone. Of the **9,291** upgrades made by contacted accounts, about **2,504** exist
#   because of the campaign.
# - **The effect is not the same for everybody.** A Breslow-Day test rejects one common effect. In the segment with the
#   highest response, **20.5%** of contacted accounts upgrade, and so do **19.7%** of those left alone.
# - **Who to contact.** A model of who upgrades (the company's practice) and four uplift learners were compared on
#   **89,999** accounts none of them had seen. The simplest learner that could not be beaten, a one-model S-learner, has
#   an area under the uplift curve of **0.0227** against **0.0187** for the propensity model (significant after
#   correcting for five comparisons). It recovers **93%** of what a perfect ranking would; the propensity model, **59%**.
# - **In money.** Contacting the **77,481** accounts where a contact is expected to pay for itself, instead of the
#   **60,147** most likely to upgrade, takes the profit of a campaign from **$651,000** to **$1,490,000**:
#   **$839,000** more (95% interval $608,000 to $1,093,000).
# - **The usual KPIs point the wrong way.** Today's list has a cost per acquisition of **$27.70** and a ROAS of
#   **19.9**. Counting only what the campaign created, an upgrade costs **$104.15** and the ROAS is **4.0**.
# - **The pipeline.** 30,000 leads over two years: a win rate of **40%**, a median sales cycle of **42** days and a
#   customer acquisition cost of **$2,894**. A lead score ranks future customers with an AUC of **0.812** on later
#   months, against **0.734** for the team's own points rule.
# - **Who to call first.** In a replay of 125 days of leads, the same number of fast calls given to the leads with the
#   highest score x expected contract brings **$520,000** more first-year revenue (**+20%**), about **$1,520,000** a
#   year. This rests on what the simulator knows and has to be confirmed with real calls.
# - **How the project is built.** 200,000 simulated accounts and 30,000 simulated leads, with the flaws of real
#   exports. Two classic tests for stratified experiments, four uplift learners, two response models and a lead score.
#   **35** topics, each applied, compared and explained; 16 tests run on every build.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **The company.** It sells invoicing software to small businesses on subscription. Most customers are on the
# Starter plan (\$29 a month, 100 invoices included). Two teams grow the revenue:
#
# - **Marketing** runs campaigns that ask Starter accounts to move to Pro (\$79 a month). A campaign is three
#   e-mails, one call from the customer success team and an offer: the first month of Pro at the Starter price.
#   It costs \$6 per account contacted.
# - **Sales** sells the Business plan to larger companies. Leads arrive from eight channels, and a team of 14
#   representatives calls them, qualifies them and closes the deals.
#
# **How it is done today.** The campaign goes to the 30% of accounts a model says are most likely to upgrade, and
# every upgrade of a contacted account is counted as the campaign's. Leads are called in the order they arrive.
# Both habits are the baseline of this project.
#
# **What changed.** For the last campaign the team did something new: inside each lifecycle segment, a random set
# of accounts was left out on purpose. That makes it possible to ask what the campaign caused.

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
        "the campaign": ["chapter 2", "chapters 3 to 5", "chapter 6", "chapters 7 and 8", "chapter 9", "chapter 13"],
        "the pipeline": ["chapter 2", "chapter 10", "chapter 11", "chapter 11", "chapters 11 and 12", "chapter 13"],
        "what is decided there": [
            "what counts as success for each team, and what is done today (the baseline)",
            "what the exports contain, what is wrong with them, and what the experiment says before any model",
            "which columns a model may use, how the data is split, and what is done with what is missing",
            "models of who buys, models of who buys because of the campaign, and a score for new leads",
            "curves and areas on accounts the models never saw, significance of every comparison, and money",
            "who is contacted and called from now on, what it is worth, what can go wrong and what is watched",
        ],
    }
)
guide(plan, topics=["CRISP-DM"])
explain(
    "What would count as success, decided before looking",
    why="a campaign can be judged by how many contacted accounts upgraded, or by how many upgraded BECAUSE they were contacted. The first number is always larger and always "
    "looks good. A lead score can be judged by how well it predicts, or by how much more the sales team closes when it follows it. In both cases only the second "
    "question pays, so the rule is fixed first.",
    good="a rule that names the measure, the comparison and the threshold before any result exists.",
    bad="reporting the campaign by its response rate because it is the larger number, or choosing the model by the measure on which it happens to win.",
    here=f"the baseline for the campaign is to contact the {TODAY_SHARE:.0%} of accounts with the highest chance of upgrading. A new way of choosing accounts wins if, on accounts kept apart "
    f"until the end, it creates more incremental upgrades per account contacted (area under the uplift curve, with a significance test) and more profit, counting "
    f"{usd(cp.COST)} per contact and the {usd(sim.DISCOUNT)} the offer gives away. The baseline for the pipeline is to call leads in order of arrival; a score wins if it ranks "
    f"future customers better than the team's own points rule on later months, and if calling by it closes more revenue with the same number of fast calls. "
    f"When two models cannot be told apart, the simpler one is used.",
    plain="the campaign is judged by the upgrades it creates, not by the upgrades it touches. The lead score is judged by the extra deals it brings, not by how clever it is.",
    topics=["baseline"],
)


# %% [markdown]
# ## 3 · Data understanding: the campaign export
#
# ### 3.1 Where the data comes from
#
# There is no real company behind this project. A simulator (`data_gen/simulate.py`) invents the accounts, decides
# for each one how likely it is to upgrade alone and how likely if contacted, runs the experiment and writes the
# file a CRM would export. The function below is the heart of it: the truth of the campaign. The analysis never
# reads it; it is printed so the reader knows what the methods are trying to recover.

# %%
chapter("3 · Data understanding: the campaign export")
show_source(sim.effect, "The truth the simulator plants: for each account, the chance of upgrading alone and if contacted")
truth_a = pd.DataFrame({k: hidden["campaign"][k] for k in ("account_id", "alone", "contacted", "effect")}).set_index(
    "account_id"
)
explain(
    "A simulator with a fixed seed",
    why="an uplift model estimates something nobody can observe: what the same account would have done in the other group. On real data there is no answer key. "
    "A simulator has one, so every estimate in this notebook can be compared with the truth, and anybody can rerun it and get the same figures.",
    good="the generator is part of the project, its seed is fixed, and the truth it knows is kept away from everything that is fitted.",
    bad="a data file of unknown origin, or a model that was allowed to see the planted effect.",
    here=f"seed {SEED}. The simulator creates {sim.N_ACCOUNTS:,} accounts and {sim.N_LEADS:,} leads. For the campaign it knows two probabilities per account. Averaged over all accounts, "
    f"{truth_a['alone'].mean():.2%} would upgrade if left alone and {truth_a['contacted'].mean():.2%} if contacted: a true average effect of {pts(truth_a['effect'].mean())}. "
    f"The effect ranges from {pts(truth_a['effect'].min())} to {pts(truth_a['effect'].max())} depending on the account, and it is negative for {np.mean(truth_a['effect'] < 0):.1%} of them. "
    "None of this is in the export. It is used only to score the methods, and each time the text says so.",
    plain="the data is made up by a program that is included. Because the program knows the right answers, the methods can be marked like an exam.",
    topics=["reproducibility", "seed"],
)

# %% [markdown]
# ### 3.2 What the export contains
#
# One row per account, as the CRM exports it after the campaign window closed. The table says what each column is
# and, more importantly, **when** it was recorded: a model that decides who to contact may only use what was known
# before the campaign started.

# %%
columns = pd.DataFrame(
    [
        ("account_id", "identifier of the account", "before"),
        ("segment", "lifecycle stage the CRM assigns by rule: Onboarding, Expanding, Steady, Cooling, Dormant", "before"),
        (
            "industry, employees, seats",
            "what the customer's company does, its size, and how many people use the product",
            "before",
        ),
        ("tenure_months, billing", "months as a customer; pays monthly or yearly", "before"),
        ("invoices_30d", f"invoices issued in the last 30 days (the Starter plan includes {sim.PLAN_LIMIT})", "before"),
        ("usage_trend", "invoices of the last 30 days divided by those of the 30 days before", "before"),
        (
            "days_since_login, features_used",
            f"days since the last login; how many of the {sim.FEATURES} product features the account uses",
            "before",
        ),
        (
            "tried_pro_feature",
            "1 if somebody on the account clicked on a feature that only Pro has, in the last 60 days",
            "before",
        ),
        ("email_open_rate", "share of marketing e-mails opened in the last 90 days", "before"),
        ("prior_contacts_90d, support_tickets_90d", "campaign contacts and support tickets in the last 90 days", "before"),
        ("nps_last", "last answer to the satisfaction survey, 0 to 10 (empty if never answered)", "before"),
        ("group", "Campaign or Control: the result of the random assignment", "the assignment"),
        (
            "upgraded, upgrade_day",
            f"1 if the account moved to Pro within {sim.WINDOW_DAYS} days, and on which day",
            "after: the outcome",
        ),
        (
            "campaign_emails_opened, call_connected",
            "how many of the three e-mails were opened; whether the call was answered",
            "after",
        ),
        ("offer_redeemed, plan_after", "whether the offer was used; the plan at the end of the window", "after"),
        ("logins_during_campaign", "logins during the campaign window", "after"),
    ],
    columns=["column", "what it is", "recorded"],
)
guide(columns)
print(
    f"{len(raw_accounts):,} rows, {raw_accounts['account_id'].nunique():,} different accounts, {raw_accounts.shape[1]} columns"
)

# %% [markdown]
# ### 3.3 What is wrong with the export
#
# A real export is never clean. Each problem below was planted by the simulator, the way a CRM produces it, and
# each one changes a result later if it is left alone.

# %%
accounts, repairs = cp.clean(raw_accounts)
guide(repairs)
answered = accounts["nps_last"].notna()
survey = accounts.groupby(answered).agg(
    accounts=("upgraded", "size"),
    features_used=("features_used", "mean"),
    days_since_login=("days_since_login", "mean"),
    upgraded=("upgraded", "mean"),
)
survey.index = ["did not answer the survey", "answered the survey"]
display(
    survey.style.format(
        {"accounts": "{:,.0f}", "features_used": "{:.1f}", "days_since_login": "{:.1f}", "upgraded": "{:.2%}"}
    )
)
explain(
    "Flaws found and what was done with each",
    why="a duplicated account is counted twice in its group, so the sizes of the experiment are wrong before any test is run. An impossible value is silently used by a model as if it meant something. "
    "And a missing value is rarely missing by chance.",
    good="every repair is written down with the number of rows it touched, and nothing is filled in with an invented value.",
    bad="dropping every row with a missing value (here that would throw away most accounts), or filling the gaps with the average and forgetting it was done.",
    here=f"{repairs.loc[0, 'rows']:,} accounts were exported twice and one row of each was kept, which leaves {len(accounts):,}. {repairs.loc[1, 'rows']:,} accounts had a negative tenure and it was set to missing. "
    f"The satisfaction score is missing for {1 - answered.mean():.0%} of accounts, and not at random: accounts that answered use {survey.iloc[1]['features_used']:.1f} features against "
    f"{survey.iloc[0]['features_used']:.1f} and upgraded {survey.iloc[1]['upgraded'] / survey.iloc[0]['upgraded']:.1f} times as often. So 'did not answer' is kept as information: the tree models "
    "read the gap directly and the logistic regression gets a flag that says the value was missing.",
    plain="the file had repeated customers, a few impossible numbers and many blanks. The repeats were removed, the impossible numbers were blanked, and the blanks were left as blanks because being blank says something.",
)

# %% [markdown]
# ### 3.4 A first look at the accounts
#
# Three pictures before any test: how the accounts are spread over the lifecycle segments and how many of each were
# contacted, how full their plan is, and how the chance of upgrading changes with it among the accounts nobody
# contacted.

# %%
design = accounts.groupby(["segment", "group"]).size().unstack().reindex(SEGMENTS)
design["share contacted"] = design[TREATED] / design.sum(axis=1)
left_alone = accounts[accounts["treated"] == 0]
fill_bands = pd.cut(
    left_alone["plan_fill"],
    [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.8],
    labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%", "100-120%", "over 120%"],
)
by_fill = left_alone.groupby(fill_bands, observed=True)["upgraded"].agg(["mean", "size"])

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.5), gridspec_kw={"wspace": 0.38, "width_ratios": [1.15, 1.0, 1.1]})
ax = axes[0]
ax.barh(SEGMENTS[::-1], design[TREATED][::-1] / 1e3, color=BLUE, label="Campaign")
ax.barh(SEGMENTS[::-1], design[CONTROL][::-1] / 1e3, left=design[TREATED][::-1] / 1e3, color=GREY, label="Control")
for y, name in enumerate(SEGMENTS[::-1]):
    ax.text(
        design.loc[name, [TREATED, CONTROL]].sum() / 1e3 + 1.5,
        y,
        f"{design.loc[name, 'share contacted']:.0%} contacted",
        va="center",
        fontsize=8.5,
    )
ax.set_xlim(0, design[[TREATED, CONTROL]].sum(axis=1).max() / 1e3 * 1.38)
ax.set_xlabel("thousand accounts")
ax.set_title("Who was contacted, by segment")
ax.legend(fontsize=8, loc="lower right")
ax.grid(axis="y", visible=False)
ax = axes[1]
ax.hist(accounts["plan_fill"], bins=np.arange(0, 1.65, 0.05), color=BLUE)
ax.axvline(1.0, color=INK, lw=0.9, ls="--")
ax.text(1.02, ax.get_ylim()[1] * 0.9, "the plan's\nallowance", fontsize=8.5, va="top")
ax.xaxis.set_major_formatter(pct_axis)
ax.set_xlabel("share of the plan's monthly invoices in use (up to 160%)")
ax.set_ylabel("accounts")
ax.set_title("How full the plans are")
ax = axes[2]
ax.plot(range(len(by_fill)), by_fill["mean"], color=GREY, marker="o", ms=5)
for x, v in enumerate(by_fill["mean"]):
    ax.text(x, v + 0.03, f"{v:.1%}" if v < 0.1 else f"{v:.0%}", ha="center", fontsize=8.5)
ax.set_xticks(range(len(by_fill)), by_fill.index, rotation=30, ha="right", fontsize=8.5)
ax.set_ylim(0, by_fill["mean"].max() * 1.18)
ax.yaxis.set_major_formatter(pct_axis)
ax.set_xlabel("share of the plan in use")
ax.set_title("Upgrades among accounts nobody contacted")
plt.show()

over = accounts["plan_fill"] > 1.0
explain(
    "What the accounts look like before any test",
    why="exploring first shows what the experiment is made of, and often shows the result of an analysis before it is run. Here it shows two things that decide everything that follows.",
    good="pictures that raise a question a test can answer.",
    bad="going straight to a model, and finding out later that the groups were built differently in each segment.",
    here=f"first, the share of accounts contacted is not the same in every segment: {design.loc['Expanding', 'share contacted']:.0%} of Expanding accounts got the campaign and "
    f"{design.loc['Dormant', 'share contacted']:.0%} of Dormant ones. The team held out fewer of the accounts it valued most. Second, upgrading alone depends almost entirely on how full the plan is: "
    f"{by_fill['mean'].iloc[0]:.1%} of the accounts using under a fifth of their allowance upgraded without being asked, and {by_fill['mean'].iloc[-1]:.0%} of those more than 20% over it. "
    f"{over.mean():.1%} of accounts are over the allowance. They are the accounts any model of 'who will upgrade' finds first, and nobody needs to persuade them.",
    plain="some customers have outgrown their plan and will upgrade whatever we do. And the campaign was not sent to the same share of every kind of customer. Both facts matter in the next chapter.",
    topics=["EDA"],
)


# %% [markdown]
# ## 4 · The experiment: did the campaign work?
#
# The question of this chapter looks simple: contacted accounts upgraded more than the others, so by how much? It is
# answered four times. The first answer is the one a dashboard gives, and it is wrong. The rest of the chapter shows
# why, and what the right number is.
#
# ### 4.1 The control group
#
# Before the campaign, inside each segment, a computer picked at random which accounts would be contacted. The
# others are the **control group**: they were left alone on purpose.

# %%
chapter("4 · The experiment: did the campaign work?")
sizes = accounts.groupby(["segment", "group"]).size().unstack().reindex(SEGMENTS)
assignment = pd.DataFrame(
    {
        "accounts": sizes.sum(axis=1),
        "planned share contacted": [sim.TREATED_SHARE[s] for s in SEGMENTS],
        "contacted": sizes[TREATED],
        "control": sizes[CONTROL],
        "actual share contacted": sizes[TREATED] / sizes.sum(axis=1),
    }
)
assignment["p-value, as planned?"] = [
    ex.chi2_gof(sizes.loc[s, [TREATED, CONTROL]].to_numpy(), np.array([sim.TREATED_SHARE[s], 1 - sim.TREATED_SHARE[s]])).p
    for s in SEGMENTS
]
display(
    assignment.style.format(
        {
            "accounts": "{:,.0f}",
            "contacted": "{:,.0f}",
            "control": "{:,.0f}",
            "planned share contacted": "{:.0%}",
            "actual share contacted": "{:.2%}",
            "p-value, as planned?": "{:.3f}",
        }
    )
)
duplicated_rows = raw_accounts[raw_accounts.duplicated("account_id", keep=False)].drop_duplicates("account_id")
explain(
    "A control group, and a check that it is the one that was planned",
    why="an account that was contacted and upgraded proves nothing: it might have upgraded anyway. The only way to know what contacted accounts would have done alone is to look at "
    "accounts that are like them in every way except that they were not contacted. Choosing them at random is what makes them alike. The first check of any experiment is that "
    "the groups have the sizes the design promised; if they do not, something removed accounts from one group and the comparison is no longer fair.",
    good="each segment has the planned share of contacted accounts (a chi-square goodness-of-fit test does not reject the plan).",
    bad="a group that is short of accounts, or a control group chosen by hand ('the ones we did not get to').",
    here=f"{sizes[CONTROL].sum():,} accounts were held out and {sizes[TREATED].sum():,} were contacted. Every segment has the planned share to the account (the p-values are 1 because the lottery drew an exact "
    f"number of accounts in each segment), counting each account once: the {len(duplicated_rows):,} repeated rows had to go first. The share differs by segment because the team chose it that way: {sim.TREATED_SHARE['Expanding']:.0%} in Expanding, "
    f"{sim.TREATED_SHARE['Dormant']:.0%} in Dormant. Inside a segment, who was contacted is pure chance.",
    plain="some customers were deliberately not contacted, picked by lottery. They show what happens without the campaign. The lottery was held separately in each segment, with different odds in each.",
    topics=["control group"],
)

# %% [markdown]
# ### 4.2 Were the two groups alike before the campaign?
#
# A lottery makes groups alike on average. That can be checked on everything known before the campaign: for each
# number, the difference between the two groups' averages, in units of the spread between accounts (**Cohen's d**).
# It is computed twice: over all accounts at once, and inside each segment.

# %%
balance_rows = []
for column in cp.NUMERIC:
    known = accounts[accounts[column].notna()]
    d_all = stats.cohen_d(
        known.loc[known["treated"] == 1, column].to_numpy(), known.loc[known["treated"] == 0, column].to_numpy()
    )
    inside = [
        stats.cohen_d(part.loc[part["treated"] == 1, column].to_numpy(), part.loc[part["treated"] == 0, column].to_numpy())
        for _, part in known.groupby("segment")
    ]
    balance_rows.append({"column": column, "all accounts at once": d_all, "largest inside a segment": max(inside, key=abs)})
balance = pd.DataFrame(balance_rows).set_index("column")
balance = balance.reindex(balance["all accounts at once"].abs().sort_values().index)

fig, ax = plt.subplots(figsize=(8.6, 3.9))
rows_y = np.arange(len(balance))
ax.axvspan(-0.1, 0.1, color=GREY, alpha=0.15, lw=0)
ax.axvline(0, color=INK, lw=0.8)
ax.scatter(balance["all accounts at once"], rows_y, color=ORANGE, s=42, zorder=3, label="all accounts at once")
ax.scatter(
    balance["largest inside a segment"],
    rows_y,
    color=BLUE,
    s=42,
    zorder=3,
    marker="D",
    label="inside a segment (the largest of the five)",
)
ax.set_yticks(rows_y, balance.index.str.replace("_", " "))
ax.set_xlabel("Cohen's d: campaign group minus control group, before the campaign (grey band: below 0.1, negligible)")
ax.set_title("The groups are alike inside each segment, and different when the segments are mixed")
ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
ax.grid(axis="y", visible=False)
plt.show()

worst_all, worst_inside = balance["all accounts at once"].abs().idxmax(), balance["largest inside a segment"].abs().idxmax()
explain(
    "Cohen's d as a check of balance",
    why="if the contacted accounts were already different before the campaign, a difference afterwards cannot be blamed on the campaign. Cohen's d puts every column on the same scale "
    "(0.2 is a small difference, 0.5 medium, 0.8 large), so one glance covers all of them. A t-test is the wrong tool here: with 200,000 accounts it calls a difference of a hundredth of a day significant.",
    good="every d close to zero (below 0.1 in absolute value).",
    bad="a d of 0.2 or more on a column that also drives the outcome: the groups were different before anything was done to them.",
    here=f"inside the segments the groups are the same: the largest d over {len(cp.NUMERIC)} columns and five segments is {balance.loc[worst_inside, 'largest inside a segment']:+.3f} ({worst_inside}). "
    f"Mixed together they are not: the campaign group's plans are fuller (d = {balance.loc['plan_fill', 'all accounts at once']:+.2f}), its usage is growing more (d = {balance.loc['usage_trend', 'all accounts at once']:+.2f}) "
    f"and it logged in more recently (d = {balance.loc['days_since_login', 'all accounts at once']:+.2f}). Nothing went wrong with the lottery. The campaign group simply contains more Expanding "
    "accounts and fewer Dormant ones, because the plan said so, and plan fill is the column that drives upgrades.",
    plain="compare like with like and the two groups are twins. Pour all segments into one pot and the contacted group is the busier, faster-growing one, before the campaign did anything.",
    topics=["Cohen's d"],
)

# %% [markdown]
# ### 4.3 The obvious reading: everybody in one table
#
# The reading a dashboard gives: the upgrade rate of all contacted accounts against the rate of all the others. Two
# classic tests answer whether the difference could be chance: the **z-test of two proportions** and the
# **chi-square test** of the 2x2 table. On a 2x2 table they are the same test (chi-square = z squared).

# %%
outcome = accounts.groupby("group")["upgraded"].agg(["sum", "size"])
crude = ex.two_proportions(
    int(outcome.loc[CONTROL, "sum"]),
    int(outcome.loc[CONTROL, "size"]),
    int(outcome.loc[TREATED, "sum"]),
    int(outcome.loc[TREATED, "size"]),
)
crude_table = pd.crosstab(accounts["group"], accounts["upgraded"]).reindex(index=[TREATED, CONTROL], columns=[1, 0])
crude_table.columns = ["upgraded", "did not"]
crude_chi2 = stats.chi2_independence(crude_table)
display(
    crude_table.assign(rate=lambda d: d["upgraded"] / d.sum(axis=1)).style.format(
        {"upgraded": "{:,.0f}", "did not": "{:,.0f}", "rate": "{:.2%}"}
    )
)
crude.show(
    "Two-proportion z-test, all accounts together",
    why="it asks whether two rates measured on two groups differ by more than chance allows. It is the standard test of an experiment with a yes/no outcome.",
    here=f"the campaign group upgraded at {crude.extra['variant']:.2%} and the control group at {crude.extra['control']:.2%}: {pts(crude.extra['difference'])} "
    f"(95% interval {100 * crude.ci[0]:+.2f} to {100 * crude.ci[1]:+.2f}). The formal assumptions of the test hold. One assumption that no formula checks does not: "
    "that the two groups are comparable. Section 4.2 showed they are not.",
    plain=f"on paper, contacted customers upgraded {crude.extra['variant'] / crude.extra['control']:.1f} times as often. The arithmetic is right. The comparison is unfair.",
)
crude_chi2.show(
    "Chi-square test of the same 2x2 table, with Cramér's V",
    why="the chi-square test compares the four counts of the table with the counts expected if group and upgrade had nothing to do with each other. Cramér's V turns its statistic into "
    "a strength of association between 0 and 1 that does not grow with the number of accounts.",
    here=f"chi-square is {crude_chi2.statistic:,.0f}, which is the z statistic squared ({crude.statistic:.2f} squared is {crude.statistic**2:,.0f}): same test, same p-value. "
    f"Cramér's V is {crude_chi2.effect:.3f}. The p-value says the link is certain; V says it is weak, as it has to be when {1 - accounts['upgraded'].mean():.0%} of accounts do not upgrade whatever their group.",
    plain="the two tests are one test written two ways. Being very sure that there is a difference says nothing about how big it is, and nothing about whether the comparison was fair.",
    topics=["Cramér's V"],
)

# %% [markdown]
# ### 4.4 The fair reading: segment by segment
#
# Inside a segment the assignment was random, so inside a segment the comparison is fair. The table below makes it
# five times. For each segment it gives the two rates, their difference, and two ratios that say how much more
# often contacted accounts upgrade: the **relative risk** (ratio of the rates) and the **odds ratio** (ratio of the
# odds, where the odds are upgraded / did not upgrade).

# %%
tabs = strata.tables(accounts, "segment", "group", "upgraded", TREATED)
tabs = {name: tabs[name] for name in SEGMENTS}
per_segment = strata.by_stratum(tabs)
true_by_segment = (
    truth_a.loc[accounts["account_id"], "effect"].groupby(accounts["segment"].to_numpy()).mean().reindex(SEGMENTS)
)
display(
    per_segment.assign(**{"true effect (simulator)": true_by_segment}).style.format(
        {"treated": "{:,.0f}", "control": "{:,.0f}", "rate treated": "{:.2%}", "rate control": "{:.2%}", "difference": "{:+.2%}", "risk ratio": "{:.2f}", "odds ratio": "{:.2f}", "OR low": "{:.2f}",
         "OR high": "{:.2f}", "true effect (simulator)": "{:+.2%}"}
    )
)  # fmt: skip
most_response, least_effect = per_segment["rate treated"].idxmax(), per_segment.drop(index="Dormant")["odds ratio"].idxmin()
explain(
    "Odds ratio and relative risk, per segment",
    why="a difference in points says how many extra upgrades there are per hundred accounts; a ratio says how much the campaign multiplies what was already happening. The relative risk is the "
    "easier one to say aloud ('1.5 times as often'). The odds ratio is the one statistical models and the tests below work with. When the outcome is rare the two are almost equal; when it is common "
    "the odds ratio is further from 1.",
    good="a ratio whose 95% interval excludes 1: the campaign changes the rate in that segment.",
    bad="an interval that includes 1 (no evidence of an effect there), or reading an odds ratio of 2 as 'twice as likely' when the outcome is common.",
    here=f"in {most_response} the contacted accounts upgrade most often ({per_segment.loc[most_response, 'rate treated']:.1%}), which is why the team likes the segment. It is also where the campaign changes least: "
    f"relative risk {per_segment.loc[least_effect, 'risk ratio']:.2f}, odds ratio {per_segment.loc[least_effect, 'odds ratio']:.2f} (interval {per_segment.loc[least_effect, 'OR low']:.2f} to "
    f"{per_segment.loc[least_effect, 'OR high']:.2f}). In Onboarding the same campaign multiplies the rate by {per_segment.loc['Onboarding', 'risk ratio']:.2f}. In Dormant the interval of the odds ratio "
    f"runs from {per_segment.loc['Dormant', 'OR low']:.2f} to {per_segment.loc['Dormant', 'OR high']:.2f}: nothing can be said. The two ratios agree where upgrades are rare (Cooling: "
    f"{per_segment.loc['Cooling', 'risk ratio']:.2f} and {per_segment.loc['Cooling', 'odds ratio']:.2f}) and drift apart where they are common (Onboarding: {per_segment.loc['Onboarding', 'risk ratio']:.2f} and "
    f"{per_segment.loc['Onboarding', 'odds ratio']:.2f}).",
    plain="the segment where most contacted customers upgrade is the one where the campaign matters least, because most of them were going to upgrade anyway.",
    topics=["odds ratio and relative risk"],
)

# %% [markdown]
# Five fair comparisons need to become one answer. The **Cochran-Mantel-Haenszel test** does it: in each segment it
# counts the upgrades of contacted accounts and subtracts the number expected if the campaign did nothing; then it
# adds those gaps over the segments. A group never gets credit for having more accounts of a good segment.

# %%
cmh = strata.cmh(tabs)
cmh.show(
    "Cochran-Mantel-Haenszel test: campaign against control, comparing inside each segment",
    why="it is the test for a yes/no outcome when the assignment was random inside strata. Its null hypothesis is that the campaign changes nothing in any segment. Together with the test "
    "it gives one odds ratio for all segments (the Mantel-Haenszel estimate).",
    good="a small p-value: the campaign has an effect that the mix of segments cannot explain.",
    bad="a pooled table that is significant while this test is not: the whole 'effect' was the mix of segments.",
    here=f"the common odds ratio is {cmh.effect:.2f} (interval {cmh.ci[0]:.2f} to {cmh.ci[1]:.2f}), against {stats.odds_ratio(strata.pooled(tabs))[0]:.2f} when everybody is put in one table. "
    "The campaign works, and less than the obvious reading said. The third assumption fails, and it is not a formality: it says the odds ratio is not the same in every segment, "
    "so a single odds ratio describes none of them. Chapter 5 is about that.",
    plain="compared fairly, the campaign still clearly works. It is just not as strong as it looked.",
    topics=["Cochran-Mantel-Haenszel"],
)
effect_base, effect_lo, effect_hi, effect_se = strata.standardised_difference(tabs)
control_base = float(
    sum(tab.sum() / len(accounts) * tab[1, 0] / tab[1].sum() for tab in tabs.values())
)  # control rate with every segment at its real weight
true_effect = float(truth_a["effect"].mean())
contacted_rows = accounts["treated"] == 1
segment_gain = per_segment["difference"].reindex(accounts.loc[contacted_rows, "segment"]).to_numpy()
incremental_upgrades = float(segment_gain.sum())  # for each contacted account, the effect measured in its segment
attributed_upgrades = int(accounts.loc[contacted_rows, "upgraded"].sum())

fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.6), gridspec_kw={"wspace": 0.3, "width_ratios": [1.35, 1]})
ax = axes[0]
bar_x = np.arange(len(SEGMENTS))
ax.bar(bar_x - 0.2, per_segment["rate control"], 0.38, color=GREY, label="Control")
ax.bar(bar_x + 0.2, per_segment["rate treated"], 0.38, color=BLUE, label="Campaign")
for x, name in enumerate(SEGMENTS):
    ax.text(
        x,
        max(per_segment.loc[name, "rate treated"], per_segment.loc[name, "rate control"]) + 0.008,
        f"{100 * per_segment.loc[name, 'difference']:+.1f} pts",
        ha="center",
        fontsize=8.5,
    )
ax.set_xticks(bar_x, SEGMENTS)
ax.set_ylim(0, per_segment["rate treated"].max() * 1.14)
ax.yaxis.set_major_formatter(pct_axis)
ax.set_ylabel("accounts that upgraded")
ax.set_title("The same campaign, five different effects")
ax.legend(fontsize=8.5)
ax.grid(axis="x", visible=False)
ax = axes[1]
readings = [
    ("everybody in one table\n(section 4.3)", crude.extra["difference"], crude.ci, ORANGE),
    ("segment by segment,\nweighted by size", effect_base, (effect_lo, effect_hi), BLUE),
]
for y, (label, value, interval, colour) in enumerate(readings):
    ax.errorbar(
        100 * value,
        y,
        xerr=[[100 * (value - interval[0])], [100 * (interval[1] - value)]],
        fmt="o",
        color=colour,
        capsize=3,
        ms=7,
    )
    ax.text(100 * value, y - 0.28, f"{100 * value:+.2f}", ha="center", fontsize=9)
ax.axvline(100 * true_effect, color=INK, lw=1.0, ls="--")
ax.text(100 * true_effect + 0.05, 0.62, f"true effect\n(simulator): {100 * true_effect:+.2f}", fontsize=8.5, va="top")
ax.set_yticks(range(len(readings)), [r[0] for r in readings])
ax.set_ylim(-0.6, 1.6)
ax.set_xlim(100 * true_effect - 0.7, 100 * crude.ci[1] + 0.35)
ax.set_xlabel("effect of the campaign, percentage points")
ax.set_title("Two readings of one experiment")
ax.grid(axis="y", visible=False)
plt.show()

explain(
    "Incrementality: the size of the effect on the whole customer base",
    why="the business question is not 'is there an effect' but 'how many upgrades exist because of the campaign'. That is the incremental part: the rate with the campaign minus the rate without it, "
    "for the same accounts. With an effect that differs by segment, the honest average takes each segment's difference and weights it by the segment's share of all accounts.",
    good="an interval that excludes zero and, when the truth is known, contains it.",
    bad="reporting the campaign group's response rate as the result, or its difference against a control group that is a different mix of accounts.",
    here=f"weighted by segment size, the campaign adds {pts(effect_base)} (95% interval {100 * effect_lo:+.2f} to {100 * effect_hi:+.2f}) to a rate of {control_base:.2%} without it: "
    f"an incremental lift of {effect_base / control_base:.0%}. The simulator's true effect is {pts(true_effect)}, inside the interval. The obvious reading said {pts(crude.extra['difference'])}, "
    f"{crude.extra['difference'] / effect_base:.1f} times too much, and its interval does not contain the truth. In upgrades: of the {attributed_upgrades:,} made by contacted accounts, about "
    f"{incremental_upgrades:,.0f} exist because of the campaign. The other {attributed_upgrades - incremental_upgrades:,.0f} would have happened anyway.",
    plain=f"the campaign adds about {100 * effect_base:.1f} upgrades per hundred customers contacted. Roughly {1 - incremental_upgrades / attributed_upgrades:.0%} of the upgrades it is usually given credit for "
    "would have come without it.",
    topics=["incrementality", "incremental lift"],
)

# %% [markdown]
# ### 4.5 Three ways to be wrong with the same file
#
# The export invites three readings that give a larger number than the experiment does. Each one mistakes "these
# accounts upgraded more" for "the campaign made them upgrade".

# %%
campaign_group = accounts[accounts["treated"] == 1]
answered_call = campaign_group.groupby("call_connected")["upgraded"].mean()
call_d = stats.cohen_d(
    campaign_group.loc[campaign_group["call_connected"] == 1, "features_used"].to_numpy(),
    campaign_group.loc[campaign_group["call_connected"] == 0, "features_used"].to_numpy(),
)
opened_all = campaign_group.groupby(campaign_group["campaign_emails_opened"] == 3)["upgraded"].mean()
wrong = pd.DataFrame(
    [
        (
            "Every upgrade of a contacted account is the campaign's",
            f"{attributed_upgrades:,} upgrades",
            f"{incremental_upgrades:,.0f} upgrades",
            "most of them would have happened anyway (the control group shows how many)",
        ),
        (
            "Contacted accounts upgraded more, so that is the effect",
            pts(crude.extra["difference"]),
            pts(effect_base),
            "the contacted group had more of the segments that upgrade alone",
        ),
        (
            "Accounts that answered the call upgraded more, so the call works",
            f"{answered_call[1.0]:.2%} against {answered_call[0.0]:.2%}",
            "unknown from this comparison",
            "who answers is not random: they were more active before the call",
        ),
    ],
    columns=["the reading", "what it says", "what the experiment says", "why they differ"],
)
guide(wrong)
explain(
    "Correlation is not causation, three times",
    why="two things moving together does not say which one causes the other, or whether a third thing causes both. In campaign reporting the third thing is almost always the same: "
    "the accounts that get contacted, or that respond to contact, were chosen (or chose themselves) because they were already more likely to buy.",
    good="a comparison where chance, and only chance, decided who got the treatment.",
    bad="comparing people who did something with people who did not, and crediting the difference to the thing.",
    here=f"the first reading counts {attributed_upgrades / incremental_upgrades:.1f} times the upgrades the campaign created. The second is the pooled table of section 4.3. The third compares, inside the campaign group, "
    f"the accounts that answered the call ({answered_call[1.0]:.2%} upgraded) with those that did not ({answered_call[0.0]:.2%}). It is tempting, and it proves nothing about the call: the accounts that answered already "
    f"used more of the product before the campaign (Cohen's d of features used: {call_d:+.2f}). Nobody tossed a coin to decide who picks up the phone. The same goes for accounts that opened all three e-mails "
    f"({opened_all[True]:.2%} against {opened_all[False]:.2%}). The experiment answers by assignment, not by what the account did with it: everybody assigned to the campaign counts as contacted, reached or not.",
    plain="customers who pick up the phone buy more. That does not mean the phone call made them buy: the keen customers are the ones who pick up.",
    topics=["correlation vs. causation"],
)


# %% [markdown]
# ## 5 · Is the effect the same for everybody?
#
# Chapter 4 ended with one number for the whole base. A single number is the right summary only if the campaign does
# roughly the same to everyone. This chapter tests that, finds that it does not, and looks at where the effect is.
#
# ### 5.1 A test of "one effect fits all"
#
# The Cochran-Mantel-Haenszel test produced one odds ratio for all segments. The **Breslow-Day test** asks whether
# that is allowed: for each segment it works out how many contacted accounts would have upgraded if the segment's
# odds ratio were exactly the common one, and compares with how many did.

# %%
chapter("5 · Is the effect the same for everybody?")
homogeneity = strata.breslow_day(tabs)
fitted = pd.DataFrame(
    {
        "upgrades of contacted accounts": [tabs[s][0, 0] for s in SEGMENTS],
        "expected if the odds ratio were the common one": homogeneity.extra["fitted"],
        "odds ratio": per_segment["odds ratio"].to_numpy(),
    },
    index=SEGMENTS,
)
fitted["difference"] = fitted.iloc[:, 0] - fitted.iloc[:, 1]
display(
    fitted.style.format(
        {
            "upgrades of contacted accounts": "{:,.0f}",
            "expected if the odds ratio were the common one": "{:,.0f}",
            "odds ratio": "{:.2f}",
            "difference": "{:+,.0f}",
        }
    )
)

fig, ax = plt.subplots(figsize=(8.2, 3.3))
rows_y = np.arange(len(SEGMENTS))[::-1]
ax.axvspan(cmh.ci[0], cmh.ci[1], color=GREY, alpha=0.25, lw=0)
ax.axvline(cmh.effect, color=GREY, lw=1.2)
ax.axvline(1.0, color=INK, lw=0.9, ls="--")
ax.errorbar(
    per_segment["odds ratio"],
    rows_y,
    xerr=[per_segment["odds ratio"] - per_segment["OR low"], per_segment["OR high"] - per_segment["odds ratio"]],
    fmt="o",
    color=BLUE,
    capsize=3,
    ms=6,
)
for y, name in zip(rows_y, SEGMENTS):
    ax.text(
        per_segment.loc[name, "OR high"] + 0.05, y, f"{per_segment.loc[name, 'odds ratio']:.2f}", va="center", fontsize=8.5
    )
ax.text(cmh.effect + 0.02, len(SEGMENTS) - 0.45, f"common odds ratio {cmh.effect:.2f}", fontsize=8.5, color=INK)
ax.text(1.0 - 0.02, -0.75, "no effect", fontsize=8.5, ha="right")
ax.set_yticks(rows_y, SEGMENTS)
ax.set_ylim(-1.0, len(SEGMENTS) - 0.1)
ax.set_xscale("log")
ax.set_xticks([0.75, 1, 1.5, 2, 3], ["0.75", "1", "1.5", "2", "3"])
ax.set_xlabel("odds ratio of upgrading, campaign against control (log scale, with 95% intervals)")
ax.set_title("One odds ratio does not fit five segments")
ax.grid(axis="y", visible=False)
plt.show()

homogeneity.show(
    "Breslow-Day test: is the odds ratio the same in every segment?",
    why="the common odds ratio, and any report of 'the effect of the campaign', assume that the campaign multiplies the odds of upgrading by the same factor everywhere. "
    "If that is false, the average hides segments where the campaign does much more and segments where it does almost nothing, and that difference is exactly what a targeting decision needs.",
    good="a large p-value: no evidence that the segments differ, and one number is a fair summary.",
    bad="a small p-value: the effect differs between segments. The overall test is still valid, but the single odds ratio should not be reported alone.",
    here=f"the test rejects a common odds ratio (statistic {homogeneity.statistic:.0f} on {homogeneity.extra['dof']} degrees of freedom). The segments' odds ratios go from {per_segment['odds ratio'].min():.2f} "
    f"(Expanding) to {per_segment['odds ratio'].max():.2f} (Cooling), a factor of {homogeneity.effect:.1f}. Expanding has {-fitted.loc['Expanding', 'difference']:,.0f} fewer upgrades among contacted accounts than a "
    f"common effect would give; Steady and Onboarding have {fitted.loc['Steady', 'difference']:+,.0f} and {fitted.loc['Onboarding', 'difference']:+,.0f}. "
    "The campaign is not one effect. The next question is who it works on.",
    plain="the campaign does not do the same to everyone. In one segment it barely changes anything and in others it more than doubles the upgrades, so 'the campaign adds 2.4 points' describes no real customer.",
    topics=["Breslow-Day test (homogeneity of odds ratios)"],
)

# %% [markdown]
# ### 5.2 Where the effect is
#
# Segments are a coarse cut. The same comparison can be made along anything known before the campaign, as long as
# it is still made inside each segment and weighted (so the unequal shares of section 4.1 do not leak in).


# %%
def effect_in(rows: pd.Series) -> tuple[float, float, float, float, float]:
    """Effect of the campaign among some accounts: (difference, low, high, rate contacted, rate alone), compared inside each segment."""
    part = accounts[rows]
    part_tabs = {
        name: tab
        for name, tab in strata.tables(part, "segment", "group", "upgraded", TREATED).items()
        if tab.sum(axis=1).min() > 0
    }
    diff, lo, hi, _ = strata.standardised_difference(part_tabs)
    weight = np.array([tab.sum() for tab in part_tabs.values()]) / sum(tab.sum() for tab in part_tabs.values())
    alone = float(sum(w * tab[1, 0] / tab[1].sum() for w, tab in zip(weight, part_tabs.values())))
    return diff, lo, hi, alone + diff, alone


fill_edges = [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 9.9]
fill_names = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%", "100-120%", "over 120%"]
fill_band = pd.cut(accounts["plan_fill"], fill_edges, labels=fill_names)
along_fill = pd.DataFrame(
    [effect_in(fill_band == name) for name in fill_names],
    index=fill_names,
    columns=["effect", "low", "high", "contacted", "alone"],
)
cuts = {
    "tried a Pro feature": accounts["tried_pro_feature"] == 1,
    "did not try one": accounts["tried_pro_feature"] == 0,
    "opens marketing e-mail": accounts["email_open_rate"] > 0,
    "never opens it": accounts["email_open_rate"] == 0,
    "0 to 2 support tickets": accounts["support_tickets_90d"] < sim.FRUSTRATED_TICKETS,
    "3 or more support tickets": accounts["support_tickets_90d"] >= sim.FRUSTRATED_TICKETS,
    "contacted under 5 times in 90 days": accounts["prior_contacts_90d"] < sim.FATIGUE_CONTACTS,
    "contacted 5 times or more": accounts["prior_contacts_90d"] >= sim.FATIGUE_CONTACTS,
}
along_cuts = pd.DataFrame(
    [effect_in(rows) for rows in cuts.values()], index=list(cuts), columns=["effect", "low", "high", "contacted", "alone"]
)
along_cuts["accounts"] = [int(rows.sum()) for rows in cuts.values()]

fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.8), gridspec_kw={"wspace": 0.62, "width_ratios": [1, 1]})
ax = axes[0]
ax.plot(range(len(fill_names)), along_fill["alone"], color=GREY, marker="o", ms=5, label="left alone (control)")
ax.plot(range(len(fill_names)), along_fill["contacted"], color=BLUE, marker="o", ms=5, label="contacted")
for x, name in enumerate(fill_names):
    ax.text(
        x,
        along_fill.loc[name, "contacted"] + 0.035,
        f"{100 * along_fill.loc[name, 'effect']:+.1f}",
        ha="center",
        fontsize=8.5,
        color=INK,
    )
ax.set_xticks(range(len(fill_names)), fill_names, rotation=30, ha="right", fontsize=8.5)
ax.set_ylim(0, along_fill["contacted"].max() * 1.2)
ax.yaxis.set_major_formatter(pct_axis)
ax.set_xlabel("share of the plan in use before the campaign")
ax.set_ylabel("accounts that upgraded")
ax.set_title("The gap opens as the plan fills, and closes once it is full\n(numbers: effect in points)", fontsize=10)
ax.legend(fontsize=8.5, loc="upper left")
ax = axes[1]
cut_y = np.arange(len(along_cuts))[::-1]
ax.axvline(0, color=INK, lw=0.9)
colours = [GREEN if lo > 0 else AMBER if hi < 0 else GREY for lo, hi in zip(along_cuts["low"], along_cuts["high"])]
for y, (name, row), colour in zip(cut_y, along_cuts.iterrows(), colours):
    ax.errorbar(
        100 * row["effect"],
        y,
        xerr=[[100 * (row["effect"] - row["low"])], [100 * (row["high"] - row["effect"])]],
        fmt="o",
        color=colour,
        capsize=3,
        ms=6,
    )
    ax.text(100 * row["high"] + 0.25, y, f"{100 * row['effect']:+.1f}", va="center", fontsize=8.5)
ax.set_yticks(cut_y, along_cuts.index)
ax.set_xlabel("effect of the campaign, points (95% interval)")
ax.set_title("Who the campaign works on\n(green: helps, amber: hurts, grey: cannot tell)", fontsize=10)
ax.grid(axis="y", visible=False)
plt.show()

peak_band = along_fill["effect"].idxmax()
tickets_row, tired_row = along_cuts.loc["3 or more support tickets"], along_cuts.loc["contacted 5 times or more"]
explain(
    "The effect is somewhere, not everywhere",
    why="knowing where a campaign works is the step between 'it works on average' and 'send it to these accounts'. Simple cuts, one column at a time, show the shape of the answer before any model is fitted.",
    good="cuts where the effect is clearly larger, clearly zero or clearly negative: there is something for a targeting rule to use.",
    bad="the same effect in every cut (then targeting cannot help, and the only question is whether to run the campaign at all).",
    here=f"along plan fill, the accounts left alone upgrade more and more as the plan fills, and the campaign adds most in the {peak_band} band ({pts(along_fill.loc[peak_band, 'effect'])}). Over 120% of the allowance, "
    f"{along_fill.loc['over 120%', 'alone']:.0%} upgrade alone and the campaign's effect is {pts(along_fill.loc['over 120%', 'effect'])} (interval {100 * along_fill.loc['over 120%', 'low']:+.1f} to "
    f"{100 * along_fill.loc['over 120%', 'high']:+.1f}): the accounts with the highest response gain nothing from being contacted. Accounts that tried a Pro feature gain "
    f"{pts(along_cuts.loc['tried a Pro feature', 'effect'])} against {pts(along_cuts.loc['did not try one', 'effect'])} for the rest; accounts that never open marketing e-mail gain "
    f"{pts(along_cuts.loc['never opens it', 'effect'])}. And for the {along_cuts.loc['3 or more support tickets', 'accounts']:,} accounts with three or more support tickets the effect is "
    f"{pts(tickets_row['effect'])} (interval {100 * tickets_row['low']:+.1f} to {100 * tickets_row['high']:+.1f}): contacting them loses upgrades.",
    plain="the campaign works on customers who are close to needing the bigger plan or were curious about it, and who read their e-mail. It does nothing for those who had already outgrown their plan, "
    "and it backfires on customers who are in the middle of a support problem.",
)

# %% [markdown]
# ### 5.3 The four kinds of account
#
# Uplift work has names for what the cuts above suggest. They can only be counted here because the simulator knows
# what each account would have done in both worlds.

# %%
alone_a, effect_a = (
    truth_a.loc[accounts["account_id"], "alone"].to_numpy(),
    truth_a.loc[accounts["account_id"], "effect"].to_numpy(),
)
kind = np.select(
    [effect_a < -0.005, effect_a >= 0.02, alone_a >= 0.10],
    [
        "Sleeping dogs: the campaign puts them off",
        "Persuadables: they upgrade if asked",
        "Sure things: they upgrade anyway",
    ],
    default="Lost causes: they do not upgrade either way",
)
kinds = (
    pd.DataFrame({"kind": kind, "alone": alone_a, "effect": effect_a})
    .groupby("kind")
    .agg(
        accounts=("alone", "size"),
        upgrade_alone=("alone", "mean"),
        true_effect=("effect", "mean"),
        incremental=("effect", "sum"),
        anyway=("alone", "sum"),
    )
)
kinds["share of accounts"] = kinds["accounts"] / len(accounts)
kinds["incremental upgrades if all were contacted"] = kinds["incremental"]
kinds["discounts given to upgrades that needed none"] = kinds["anyway"] * sim.DISCOUNT
kinds = kinds.sort_values("true_effect", ascending=False)
display(
    kinds[["share of accounts", "upgrade_alone", "true_effect", "incremental upgrades if all were contacted", "discounts given to upgrades that needed none"]]
    .rename(columns={"upgrade_alone": "upgrade alone", "true_effect": "true effect of the campaign"})
    .style.format({"share of accounts": "{:.1%}", "upgrade alone": "{:.1%}", "true effect of the campaign": "{:+.1%}", "incremental upgrades if all were contacted": "{:+,.0f}", "discounts given to upgrades that needed none": "${:,.0f}"})
)  # fmt: skip
persuadable, sure, dogs = (
    kinds.loc["Persuadables: they upgrade if asked"],
    kinds.loc["Sure things: they upgrade anyway"],
    kinds.loc["Sleeping dogs: the campaign puts them off"],
)
explain(
    "Persuadables, sure things, lost causes and sleeping dogs (simulator only)",
    why="a campaign only earns its cost on accounts whose behaviour it changes. Persuadables buy if asked. Sure things buy anyway: contacting them costs the contact and, here, a discount on a sale that was already made. "
    "Lost causes do not buy either way. Sleeping dogs buy less after being contacted. A model of who will buy cannot tell the first two apart; that is the job of an uplift model.",
    good="a ranking that puts persuadables first and leaves sure things and sleeping dogs out.",
    bad="a ranking by chance of buying: it starts with the sure things.",
    here=f"{persuadable['share of accounts']:.0%} of accounts are persuadable (true effect of {pts(0.02)} or more) and they hold {persuadable['incremental'] / kinds['incremental'].sum():.0%} of all the upgrades the campaign can create. "
    f"Sure things are {sure['share of accounts']:.1%} of accounts: {sure['upgrade_alone']:.0%} of them upgrade alone, the campaign adds {pts(sure['true_effect'])}, and contacting all of them would give away "
    f"{usd(sure['discounts given to upgrades that needed none'])} in discounts on upgrades that needed none. Sleeping dogs are {dogs['share of accounts']:.1%} and contacting them would lose "
    f"{-dogs['incremental']:,.0f} upgrades. The rest, {kinds.loc['Lost causes: they do not upgrade either way', 'share of accounts']:.0%}, hardly move. "
    "No real team has this table. Chapters 7 to 9 try to rebuild the ranking it implies from the experiment alone.",
    plain=f"about {persuadable['share of accounts']:.0%} of the customers are worth contacting. Some will buy without being asked, a few are better left alone, and about half will not buy either way. "
    "The work ahead is telling them apart without knowing the answer.",
)


# %% [markdown]
# ## 6 · Data preparation
#
# ### 6.1 Three sets of accounts
#
# Models are fitted on one part of the accounts, choices between models are made on a second, and the final numbers
# come from a third that nothing has touched. The split is random inside each segment and group, so the three parts
# have the same design as the whole experiment.

# %%
chapter("6 · Data preparation")
accounts["fold"] = cp.split(accounts, SEED)
X_all = cp.features(accounts)
y_all, t_all, e_all = accounts["upgraded"].to_numpy(), accounts["treated"].to_numpy(), accounts["propensity"].to_numpy()
is_train, is_valid, is_test = (
    (accounts["fold"] == "train").to_numpy(),
    (accounts["fold"] == "validation").to_numpy(),
    (accounts["fold"] == "test").to_numpy(),
)
fold_rows = []
for name, rows in (("train", is_train), ("validation", is_valid), ("test", is_test)):
    part_tabs = strata.tables(accounts[rows], "segment", "group", "upgraded", TREATED)
    diff, lo, hi, _ = strata.standardised_difference(part_tabs)
    fold_rows.append(
        {
            "set": name,
            "accounts": int(rows.sum()),
            "contacted": int(t_all[rows].sum()),
            "upgrades": int(y_all[rows].sum()),
            "effect, points": 100 * diff,
            "95% interval": f"{100 * lo:+.2f} to {100 * hi:+.2f}",
            "used for": "",
        }
    )
folds = pd.DataFrame(fold_rows).set_index("set")
folds["used for"] = [
    "fitting every model",
    "choosing between models and settings, and the cut-off",
    "the final numbers, once",
]
display(
    folds.style.format({"accounts": "{:,.0f}", "contacted": "{:,.0f}", "upgrades": "{:,.0f}", "effect, points": "{:+.2f}"})
)
explain(
    "Train, validation and test",
    why="a model always looks better on the accounts it learned from. With uplift the danger is larger than usual: the signal is a difference of a few points between two noisy rates, and a flexible model "
    "finds 'effects' in the noise of its own training set. The test set is large on purpose, because measuring an uplift curve needs many accounts.",
    good="three sets with the same design and nearly the same measured effect; the test set looked at once, at the end.",
    bad="choosing the model on the test set, or a test set so small that its curves are noise.",
    here=f"{folds.loc['train', 'accounts']:,} accounts to fit, {folds.loc['validation', 'accounts']:,} to choose and {folds.loc['test', 'accounts']:,} to report. The measured effect is "
    f"{folds.loc['train', 'effect, points']:+.2f}, {folds.loc['validation', 'effect, points']:+.2f} and {folds.loc['test', 'effect, points']:+.2f} points: the same within their intervals, as it should be. "
    "The chance each account had of being contacted (its segment's planned share) is carried along as a column, because every curve from here on needs it.",
    plain="the customers are dealt into three piles. The models study the first, are compared on the second, and take their final exam on the third.",
)

# %% [markdown]
# ### 6.2 Columns a model must not see
#
# Six columns of the export describe what happened after the campaign started. A model that decides who to contact
# cannot use them: on the day of the decision they do not exist. The cell below shows what happens if they are
# left in.

# %%
treated_train, treated_valid = is_train & (t_all == 1), is_valid & (t_all == 1)
leaky_columns = ["campaign_emails_opened", "call_connected", "logins_during_campaign"]
X_leaky = X_all.assign(**{c: accounts[c].to_numpy() for c in leaky_columns})
honest_model = cp.boosted().fit(X_all[treated_train], y_all[treated_train])
leaky_model = cp.boosted().fit(X_leaky[treated_train], y_all[treated_train])
auc_honest = roc_auc_score(y_all[treated_valid], honest_model.predict_proba(X_all[treated_valid])[:, 1])
auc_leaky = roc_auc_score(y_all[treated_valid], leaky_model.predict_proba(X_leaky[treated_valid])[:, 1])
auc_plan = roc_auc_score(y_all[treated_valid], (accounts.loc[treated_valid, "plan_after"] == "Pro").astype(int))
leak_use = pd.Series(leaky_model.booster_.feature_importance("gain"), index=X_leaky.columns)
leak_share = leak_use[leaky_columns].sum() / leak_use.sum()
top_leak = leak_use[leaky_columns].idxmax()
logins_by_outcome = accounts.groupby("upgraded")["logins_during_campaign"].median()
explain(
    "Leakage: information from the future",
    why="a column recorded after the outcome, or because of it, predicts the outcome very well and is useless for the decision. It is the most common reason a model that shone in a notebook fails in use.",
    good="every input existed the day before the campaign; the score on new data is the score that was promised.",
    bad="a jump in accuracy from a column nobody can explain, or one that is empty for the accounts that were not contacted.",
    here=f"a model of 'who upgrades when contacted' scores an AUC of {auc_honest:.3f} on validation with the honest columns and {auc_leaky:.3f} when {len(leaky_columns)} of the later columns are added; "
    f"{leak_share:.0%} of what that model learned comes from them, most of it from '{top_leak}' (accounts that upgraded logged in a median of {logins_by_outcome[1]:.0f} times during the campaign, the rest "
    f"{logins_by_outcome[0]:.0f}; those logins include the days after the upgrade, and none of them is known on the day the list is drawn). The column plan_after gives an AUC of {auc_plan:.2f} "
    f"by itself, because it is the outcome under another name. All of {', '.join(cp.POST_CAMPAIGN)} are dropped. What is left are {len(cp.FEATURES)} inputs: {len(cp.NUMERIC)} numbers and {len(cp.CATEGORICAL)} categories.",
    plain="some columns were filled in after the campaign. Using them to predict the campaign is like predicting yesterday's match with today's newspaper.",
)

# %% [markdown]
# ## 7 · Propensity models: who upgrades when contacted
#
# This is the model the company already uses, rebuilt carefully: the chance that an account upgrades if it gets the
# campaign. It is fitted on the contacted accounts of the training set, twice: a logistic regression and
# gradient-boosted trees (LightGBM).
#
# ### 7.1 Two models of the same thing

# %%
chapter("7 · Propensity models: who upgrades when contacted")
treated_test = is_test & (t_all == 1)
propensity_models = {
    "Logistic regression": cp.logistic().fit(X_all[treated_train], y_all[treated_train]),
    "LightGBM": honest_model,
}
propensity_scores = {name: model.predict_proba(X_all)[:, 1] for name, model in propensity_models.items()}
prop_rows = []
for name, score in propensity_scores.items():
    for fold_name, rows in (("validation", treated_valid), ("test", treated_test)):
        prop_rows.append(
            {"model": name, "set": fold_name, "AUC": roc_auc_score(y_all[rows], score[rows]), "average precision": average_precision_score(y_all[rows], score[rows]),
             "calibration error (ECE)": cal.ece(y_all[rows], score[rows]), "predicted rate": score[rows].mean(), "actual rate": y_all[rows].mean()}
        )  # fmt: skip
prop_table = pd.DataFrame(prop_rows).set_index(["model", "set"])
display(
    prop_table.style.format(
        {
            "AUC": "{:.3f}",
            "average precision": "{:.3f}",
            "calibration error (ECE)": "{:.4f}",
            "predicted rate": "{:.2%}",
            "actual rate": "{:.2%}",
        }
    )
)
duel = compare.delong(
    y_all[treated_valid],
    propensity_scores["LightGBM"][treated_valid],
    propensity_scores["Logistic regression"][treated_valid],
)
auc_gap = duel["auc_a"] - duel["auc_b"]
duel_result = stats.Result(
    "DeLong test for two AUCs on the same accounts", duel["statistic"], duel["p"], "difference in AUC", auc_gap, "negligible" if abs(auc_gap) < 0.005 else "small" if abs(auc_gap) < 0.02 else "medium",
    ci=(auc_gap - 1.96 * duel["se"], auc_gap + 1.96 * duel["se"]),
    assumptions=[("both models scored on the same accounts", True, f"{int(treated_valid.sum()):,} contacted accounts of the validation set"), ("enough upgrades and non-upgrades for a normal approximation", True, f"{int(y_all[treated_valid].sum()):,} upgrades")],
)  # fmt: skip
duel_result.show(
    "LightGBM against logistic regression: DeLong's test on the validation set",
    why="two AUCs measured on the same accounts are not independent, so their difference cannot be judged by looking at them. DeLong's test gives the difference its own standard error.",
    good="a p-value below 0.05 and a gap large enough to matter: the more complex model has earned its place.",
    bad="a gap in the third decimal with a large p-value: the two models rank accounts equally well and the simpler one should be kept.",
    here=f"AUC {duel['auc_a']:.3f} for LightGBM against {duel['auc_b']:.3f} for the logistic regression. "
    + (
        "The trees are better, and the difference is not luck: the chance of upgrading does not move in a straight line with the plan's fill (it is flat, then steep), which trees follow and a line does not."
        if duel["p"] < 0.05
        else "The two cannot be told apart on these accounts."
    ),
    plain=(
        "both models find the customers who upgrade. The tree model finds them a little better, and the test says the difference is real."
        if duel["p"] < 0.05
        else "both models find the customers who upgrade equally well."
    ),
    topics=["propensity model"],
)
PROPENSITY = (
    "LightGBM" if duel["p"] < 0.05 and auc_gap > 0 else "Logistic regression"
)  # by the rule of chapter 2: the simpler model unless the other is proven better
propensity = propensity_scores[PROPENSITY]

# %% [markdown]
# ### 7.2 How good the ranking is: gain, lift and calibration
#
# Three pictures on the contacted accounts of the test set. The **gain curve** says what share of all the upgrades
# is found in the top x% of the ranking. The **lift** says how many times more often the top of the ranking
# upgrades than the average account. The third picture checks **calibration**: when the model says 20%, do 20%
# upgrade?

# %%
gain = {name: up.gain_curve(y_all[treated_test], score[treated_test]) for name, score in propensity_scores.items()}
chosen_gain = gain[PROPENSITY]
decile = np.minimum((chosen_gain["share"].to_numpy() * 10).astype(int), 9)
lift_by_decile = (
    pd.Series(y_all[treated_test][np.argsort(-propensity[treated_test], kind="stable")]).groupby(decile).mean()
    / y_all[treated_test].mean()
)
reliability = cal.reliability(y_all[treated_test], propensity[treated_test], bins=10)
gain_at = lambda share: float(chosen_gain["gain"].iloc[int(share * len(chosen_gain)) - 1])  # noqa: E731

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.5), gridspec_kw={"wspace": 0.36})
ax = axes[0]
ax.plot([0, 1], [0, 1], color=GREY, lw=0.9, ls=":", label="no model")
ax.plot(
    gain["Logistic regression"]["share"],
    gain["Logistic regression"]["gain"],
    color=ORANGE,
    lw=1.4,
    label="Logistic regression",
)
ax.plot(gain["LightGBM"]["share"], gain["LightGBM"]["gain"], color=BLUE, lw=1.8, label="LightGBM")
ax.scatter([0.3], [gain_at(0.3)], color=INK, s=18, zorder=4)
ax.annotate(
    f"top 30%: {gain_at(0.3):.0%}\nof the upgrades",
    (0.3, gain_at(0.3)),
    (0.42, gain_at(0.3) - 0.3),
    fontsize=8.5,
    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": INK},
)
ax.xaxis.set_major_formatter(pct_axis)
ax.yaxis.set_major_formatter(pct_axis)
ax.set_xlabel("contacted accounts, best score first")
ax.set_ylabel("share of all upgrades found")
ax.set_title("Gain curve")
ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
ax.bar(range(1, 11), lift_by_decile, color=BLUE)
ax.axhline(1, color=INK, lw=0.9, ls="--")
for x, v in enumerate(lift_by_decile, 1):
    ax.text(x, v + 0.12, f"{v:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(range(1, 11))
ax.set_xlabel("tenth of the ranking (1 = highest scores)")
ax.set_ylabel("upgrade rate / average rate")
ax.set_title("Lift by tenth")
ax.grid(axis="x", visible=False)
ax = axes[2]
top_rate = max(reliability["predicted"].max(), reliability["observed"].max()) * 1.08
ax.plot([0, top_rate], [0, top_rate], color=GREY, lw=0.9, ls=":")
ax.plot(reliability["predicted"], reliability["observed"], color=BLUE, marker="o", ms=5)
ax.xaxis.set_major_formatter(pct_axis)
ax.yaxis.set_major_formatter(pct_axis)
ax.set_xlabel("predicted chance of upgrading")
ax.set_ylabel("share that upgraded")
ax.set_title("Calibration (ten groups of equal size)")
plt.show()

chosen_test = prop_table.loc[(PROPENSITY, "test")]
explain(
    "Gain, lift and calibration of the propensity model",
    why="AUC says how well the model orders accounts; these pictures say what that order is worth to a campaign with a budget. Calibration matters because later the probabilities are multiplied by dollars.",
    good="a gain curve far above the diagonal, a lift well above 1 in the first tenths, and calibration points on the diagonal.",
    bad="a curve close to the diagonal (the ranking is no better than chance), or probabilities that are systematically too high or too low.",
    here=f"on the test set {PROPENSITY} has an AUC of {chosen_test['AUC']:.3f}. The top 10% of its ranking holds {gain_at(0.1):.0%} of all the upgrades of contacted accounts and the top 30% holds {gain_at(0.3):.0%}; "
    f"the first tenth upgrades {lift_by_decile.iloc[0]:.1f} times as often as the average. It is calibrated: it predicts {chosen_test['predicted rate']:.2%} on average and {chosen_test['actual rate']:.2%} upgraded "
    f"(calibration error {chosen_test['calibration error (ECE)']:.4f}). By every usual measure this is a good model.",
    plain="the model is good at its job: it puts the customers who will upgrade at the top of the list. The next section asks whether that is the job the campaign needs.",
)

# %% [markdown]
# ### 7.3 What the ranking does not say
#
# The same ranking, cut in ten, now with both groups of the test set. For each tenth: how many contacted accounts
# upgraded, and how many of the accounts that were left alone. The gap between the bars is what the campaign did.

# %%
exam_rank = pd.Series(np.nan, index=accounts.index)
exam_rank[is_test] = pd.qcut(-propensity[is_test], 10, labels=False) + 1
by_tenth = pd.DataFrame(
    [effect_in((exam_rank == k).to_numpy()) for k in range(1, 11)],
    index=range(1, 11),
    columns=["effect", "low", "high", "contacted", "alone"],
)
by_tenth["true effect"] = [effect_a[(exam_rank == k).to_numpy()].mean() for k in range(1, 11)]

fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.5), gridspec_kw={"wspace": 0.28})
ax = axes[0]
ax.bar(by_tenth.index - 0.2, by_tenth["alone"], 0.38, color=GREY, label="left alone (control)")
ax.bar(by_tenth.index + 0.2, by_tenth["contacted"], 0.38, color=BLUE, label="contacted")
ax.set_xticks(range(1, 11))
ax.yaxis.set_major_formatter(pct_axis)
ax.set_xlabel("tenth of the propensity ranking (1 = most likely to upgrade)")
ax.set_ylabel("accounts that upgraded")
ax.set_title("Response: highest at the top")
ax.legend(fontsize=8.5)
ax.grid(axis="x", visible=False)
ax = axes[1]
ax.bar(
    by_tenth.index,
    100 * by_tenth["effect"],
    color=[GREEN if lo > 0 else GREY for lo in by_tenth["low"]],
    yerr=[100 * (by_tenth["effect"] - by_tenth["low"]), 100 * (by_tenth["high"] - by_tenth["effect"])],
    capsize=2.5,
    error_kw={"lw": 0.9, "ecolor": INK},
)
ax.scatter(by_tenth.index, 100 * by_tenth["true effect"], color=INK, s=16, zorder=4, label="true effect (simulator)")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(1, 11))
ax.set_xlabel("tenth of the propensity ranking")
ax.set_ylabel("effect of the campaign, points")
ax.set_title("Effect: not at the top (grey: cannot tell from zero)")
ax.legend(fontsize=8.5)
ax.grid(axis="x", visible=False)
plt.show()

best_tenth = int(by_tenth["effect"].idxmax())
quiet_tenths = int((by_tenth["low"] <= 0).sum())  # tenths where the interval of the effect includes zero
upper_half = float(by_tenth["effect"].iloc[:5].sum() / by_tenth["effect"].sum())
explain(
    "A propensity model answers 'who buys', not 'who buys because of us'",
    why="a campaign pays for itself only on accounts whose behaviour it changes. The propensity ranking is built to find accounts that upgrade when contacted, and an account that would upgrade anyway is, "
    "for that model, a perfect example.",
    good="the effect of the campaign is largest where the ranking starts.",
    bad="the first tenth has the highest response and one of the smallest effects: the campaign spends its first dollars on customers it does not change.",
    here=f"in the first tenth, {by_tenth.loc[1, 'contacted']:.0%} of contacted accounts upgraded, and so did {by_tenth.loc[1, 'alone']:.0%} of those left alone: an effect of {pts(by_tenth.loc[1, 'effect'])} "
    f"(interval {100 * by_tenth.loc[1, 'low']:+.1f} to {100 * by_tenth.loc[1, 'high']:+.1f}; the simulator's truth is {pts(by_tenth.loc[1, 'true effect'])}). The largest effect, {pts(by_tenth.loc[best_tenth, 'effect'])}, "
    f"is in tenth {best_tenth}. In the last {quiet_tenths} tenths the effect cannot be told from zero. So the propensity ranking is not useless: {upper_half:.0%} of the effect is in its upper half. "
    f"But it is ordered wrong inside that half: its first tenth, where {by_tenth.loc[1, 'alone']:.0%} upgrade without being asked, is where the offer's discount is mostly given away for nothing.",
    plain="the list starts with the customers most likely to upgrade, and those are mostly the ones who did not need to be asked. The customers the campaign really convinces come second and third.",
)


# %% [markdown]
# ## 8 · Uplift models: who upgrades because of the campaign
#
# An uplift model estimates, for each account, the difference between two chances: of upgrading if contacted and of
# upgrading if left alone. Nobody is ever seen in both situations, so the difference cannot be a training label.
# The four methods of this chapter get around that in four ways. All of them are fitted on the training set, with
# the same LightGBM settings as the propensity model unless said otherwise, and compared on the validation set.

# %%
chapter("8 · Uplift models: who upgrades because of the campaign")
learners_guide = pd.DataFrame(
    [
        (
            "S-learner",
            "one model of upgrading, with 'was contacted' as one more input",
            "its prediction with the input on, minus with it off",
            "one model; uses all the accounts",
            "can ignore the input, or give everybody the same effect",
        ),
        (
            "T-learner",
            "two models of upgrading: one on the control group, one on the campaign group",
            "the difference between the two predictions",
            "each group gets its own shape",
            "two errors add up; each model sees part of the data",
        ),
        (
            "X-learner",
            "the two models above, then two models of 'what happened minus what the other model expected'",
            "a blend of those two, weighted by the chance of being contacted",
            "made for groups of very different size",
            "four models and a blend to explain and maintain",
        ),
        (
            "Class transformation",
            "one model of a made-up label: 1 if (contacted and upgraded) or (not contacted and did not)",
            "2 x predicted probability - 1",
            "one ordinary classifier",
            "needs groups of equal weight; the label is noisy",
        ),
    ],
    columns=["learner", "what is fitted", "how the effect is read", "strength", "weakness"],
)
guide(learners_guide)
X_train, t_train, y_train, e_train = X_all[is_train], t_all[is_train], y_all[is_train], e_all[is_train]
y_valid, t_valid, e_valid, truth_valid = y_all[is_valid], t_all[is_valid], e_all[is_valid], effect_a[is_valid]
fitted_learners, uplift_scores = {}, {}


def fit_learner(name: str, learner):
    """Fit on the training set, keep the estimated effect for every account, and return the fitted learner."""
    clock = time.time()
    fitted_learners[name] = learner.fit(X_train, t_train, y_train, e_train)
    uplift_scores[name] = learner.predict(X_all, e_all)
    print(f"{name}: fitted in {time.time() - clock:.1f} s")
    return fitted_learners[name]


def validation_auuc(score: np.ndarray) -> float:
    return up.auuc(up.uplift_curve(y_valid, t_valid, score[is_valid], e_valid))


random_auuc = validation_auuc(np.random.default_rng(SEED).random(len(accounts)))
valid_effect = folds.loc["validation", "effect, points"] / 100

# %% [markdown]
# ### 8.1 S-learner: one model, contact as an input

# %%
s_plain = fit_learner("S-learner (logistic, no interactions)", up.SLearner(cp.logistic))
s_boost = fit_learner("S-learner (LightGBM)", up.SLearner(cp.boosted))
plain_alone, plain_contacted = s_plain.outcomes(X_all[is_valid])
same_order = st.spearmanr(uplift_scores["S-learner (logistic, no interactions)"][is_valid], plain_contacted).statistic
contact_position = list(s_plain.model[0].get_feature_names_out()).index("pipeline__contacted")
contact_coefficient = float(s_plain.model[-1].coef_[0][contact_position])
s_importance = pd.Series(s_boost.model.booster_.feature_importance("gain"), index=s_boost.model.feature_name_)
contact_rank = int(s_importance.rank(ascending=False)["contacted"])
splits_on_contact = int(
    pd.Series(s_boost.model.booster_.feature_importance("split"), index=s_boost.model.feature_name_)["contacted"]
)
explain(
    "S-learner",
    why="it is the simplest idea: teach one model what happens to accounts, tell it who was contacted, and then ask it the same question twice for each account, once as contacted and once as not. "
    "The difference between the two answers is the estimated effect.",
    good="the model uses 'contacted' differently for different accounts, so the estimated effects vary and put the right accounts first.",
    bad="a model that cannot combine 'contacted' with the other inputs (every account gets the same push), or one that hardly uses it (every effect is close to zero).",
    here=f"with a plain logistic regression the limitation is built in. The model has one coefficient for 'contacted' ({contact_coefficient:+.2f} on the log-odds), the same for every account, so its estimated effect is "
    f"largest wherever the chance of upgrading is already highest: the rank correlation between its effect and its own propensity is {same_order:.2f}. It is a propensity ranking under another name "
    f"(validation AUUC {validation_auuc(uplift_scores['S-learner (logistic, no interactions)']):.4f}). With trees the model can split on 'contacted' inside any group of accounts: it does so {splits_on_contact:,} times, "
    f"'contacted' is input number {contact_rank} of {len(s_importance)} by importance, and the validation AUUC is {validation_auuc(uplift_scores['S-learner (LightGBM)']):.4f} "
    f"(random targeting scores {random_auuc:.4f}).",
    plain="one model that is asked 'what if we call this customer, and what if we do not?'. It only works if the model is flexible enough to answer differently for different customers.",
    topics=["S-learner"],
)

# %% [markdown]
# ### 8.2 T-learner: one model per group

# %%
t_boost = fit_learner("T-learner (LightGBM)", up.TLearner(cp.boosted))
t_linear = fit_learner("T-learner (logistic)", up.TLearner(cp.logistic))
t_alone, t_contacted = t_boost.outcomes(X_all)
negative_predicted, negative_true = float(np.mean(uplift_scores["T-learner (LightGBM)"][is_valid] < -0.005)), float(
    np.mean(truth_valid < -0.005)
)
explain(
    "T-learner",
    why="two ordinary propensity models: one learns who upgrades alone (from the control group), the other who upgrades when contacted (from the campaign group, the model of chapter 7). "
    "For any account, the second prediction minus the first is the estimated effect. Each group can have its own shape, which is what the picture of section 5.2 asks for.",
    good="estimated effects that are large where the two groups really differ and close to zero elsewhere.",
    bad="two models that disagree by chance: each has its own errors, and the difference of two errors looks like an effect.",
    here=f"validation AUUC {validation_auuc(uplift_scores['T-learner (LightGBM)']):.4f} with trees and {validation_auuc(uplift_scores['T-learner (logistic)']):.4f} with two logistic regressions. "
    f"The average estimated effect on the validation accounts is {pts(uplift_scores['T-learner (LightGBM)'][is_valid].mean())}, and the experiment measured {pts(valid_effect)} there. "
    f"It predicts an effect below {pts(-0.005)} for {negative_predicted:.1%} of accounts; in the simulator's truth {negative_true:.1%} are. The rest are the two models' errors showing up as effects, "
    "which is the known weakness of the method.",
    plain="one model learns how customers behave when left alone, another how they behave when contacted. Subtract one from the other and you have what the contact changes.",
    topics=["T-learner"],
)

# %% [markdown]
# ### 8.3 X-learner: learn the effect itself

# %%
x_boost = fit_learner("X-learner (LightGBM)", up.XLearner(cp.boosted, cp.boosted_effect))
imputed_treated = y_train[t_train == 1] - x_boost.base.control.predict_proba(X_train[t_train == 1])[:, 1]
explain(
    "X-learner",
    why="it starts from the two models of the T-learner and adds a step. For every contacted account it computes 'what happened minus what the control model says would have happened alone': a noisy but direct "
    "estimate of the effect on that account. It does the mirror image for control accounts. Two new models learn those numbers, and the final estimate blends them, trusting more the one built from the larger group.",
    good="a smoother estimate than the T-learner's, especially where one group is much smaller than the other.",
    bad="more moving parts for the same ranking: then the extra step is not worth maintaining.",
    here=f"for the {int((t_train == 1).sum()):,} contacted accounts of the training set, the first step gives an individual effect that averages {pts(imputed_treated.mean())} and ranges from "
    f"{imputed_treated.min():+.2f} to {imputed_treated.max():+.2f} (an account either upgraded or not, so each one is very noisy; the second model averages them). "
    f"Validation AUUC {validation_auuc(uplift_scores['X-learner (LightGBM)']):.4f}. The blend uses the planned share of each segment: in Expanding, where {sim.TREATED_SHARE['Expanding']:.0%} were contacted, "
    f"{sim.TREATED_SHARE['Expanding']:.0%} of the weight goes to the estimate learned from the control accounts.",
    plain="first guess what each contacted customer would have done alone, compare with what they did, and then teach a model those differences. It is a T-learner that takes a second, more careful look.",
    topics=["X-learner"],
)

# %% [markdown]
# ### 8.4 Class transformation: one made-up label

# %%
ct_boost = fit_learner("Class transformation (LightGBM)", up.ClassTransformation(cp.boosted))
ct_unweighted = fit_learner("Class transformation, unweighted", up.ClassTransformation(cp.boosted, weighted=False))
label_z = (t_train == y_train).astype(int)
explain(
    "Class transformation",
    why="a trick that turns uplift into ordinary classification. Give label 1 to accounts that were contacted and upgraded, and to accounts that were not contacted and did not upgrade; label 0 to the rest. "
    "If both groups weigh the same, the chance of label 1 is one half plus half the effect, so the effect is 2p - 1. Any classifier can be used.",
    good="groups of equal weight (a 50/50 experiment, or weights that make it so), and an effect large enough to show through a noisy label.",
    bad="using it as it comes in an experiment where the share contacted differs between accounts: then the label mostly says which group the account was in.",
    here=f"{label_z.mean():.0%} of training accounts get label 1, almost all of them control accounts that did not upgrade, which is why the label is noisy. Here the share contacted goes from "
    f"{min(sim.TREATED_SHARE.values()):.0%} to {max(sim.TREATED_SHARE.values()):.0%} by segment, so each account is weighted by one over its chance of being in its group. With the weights the average estimated effect on validation "
    f"is {pts(uplift_scores['Class transformation (LightGBM)'][is_valid].mean())} (measured: {pts(valid_effect)}) and the AUUC {validation_auuc(uplift_scores['Class transformation (LightGBM)']):.4f}. "
    f"Without them the average comes out at {pts(uplift_scores['Class transformation, unweighted'][is_valid].mean())} and the AUUC at {validation_auuc(uplift_scores['Class transformation, unweighted']):.4f}: "
    "the model has learned the design of the experiment instead of the effect of the campaign.",
    plain="relabel the customers so that one ordinary yes/no model ends up predicting the effect. Clever and compact, but it needs both groups to count the same, and here they do not unless they are reweighted.",
    topics=["class transformation (uplift)"],
)

# %% [markdown]
# ### 8.5 Which learner goes to the final test
#
# All seven versions on the validation set, with two reference points: random targeting, and the propensity model
# of chapter 7 used as if it were an uplift model (the company's practice). The areas are resampled 300 times on
# the same draws, so each has a standard error and differences can be judged.

# %%
candidates = {name: score[is_valid] for name, score in uplift_scores.items()} | {
    f"Propensity model ({PROPENSITY})": propensity[is_valid]
}
valid_draws = up.bootstrap(y_valid, t_valid, e_valid, candidates, n_boot=300, seed=SEED)
valid_league = pd.DataFrame(
    {
        "AUUC": {name: up.auuc(up.uplift_curve(y_valid, t_valid, score, e_valid)) for name, score in candidates.items()},
        "standard error": valid_draws["auuc"].std(ddof=1),
        "Qini coefficient": {name: up.qini_coefficient(up.uplift_curve(y_valid, t_valid, score, e_valid)) for name, score in candidates.items()},
        "average estimated effect": {name: score.mean() if name in uplift_scores else np.nan for name, score in candidates.items()},
        "models to maintain": {"S-learner (logistic, no interactions)": 1, "S-learner (LightGBM)": 1, "T-learner (LightGBM)": 2, "T-learner (logistic)": 2, "X-learner (LightGBM)": 4,
                               "Class transformation (LightGBM)": 1, "Class transformation, unweighted": 1, f"Propensity model ({PROPENSITY})": 1},
        "AUUC with the true effects (simulator)": {name: up.auuc(up.true_curve(truth_valid, score)) for name, score in candidates.items()},
    }
).sort_values("AUUC", ascending=False)  # fmt: skip
display(
    valid_league.style.format(
        {
            "AUUC": "{:.4f}",
            "standard error": "{:.4f}",
            "Qini coefficient": "{:.4f}",
            "average estimated effect": "{:+.2%}",
            "AUUC with the true effects (simulator)": "{:.4f}",
        },
        na_rep="-",
    )
)
best_valid = valid_league.index[0]
serious = [
    name
    for name in valid_league.index
    if name in uplift_scores and "unweighted" not in name and "no interactions" not in name
]
gap_to_best = {
    name: (valid_draws["auuc"][best_valid] - valid_draws["auuc"][name]) for name in serious if name != best_valid
}
tied = [best_valid] + [
    name for name, gap in gap_to_best.items() if np.percentile(gap, 2.5) <= 0
]  # the best, and those whose gap to it could be zero
behind = [name for name in serious if name not in tied]  # worse than the best by more than chance
UPLIFT = min(tied, key=lambda name: (valid_league.loc[name, "models to maintain"], -valid_league.loc[name, "AUUC"]))
uplift = uplift_scores[UPLIFT]
print(f"best on validation: {best_valid}; not distinguishable from it: {tied[1:]}; chosen: {UPLIFT}")

# %% [markdown]
# One more check before the test set: are the estimated effects of the chosen learner real numbers, or only a
# ranking? The validation accounts are sorted by estimated effect and cut in ten; for each tenth the estimated
# effect is compared with the effect measured by the experiment.

# %%
valid_rank = pd.Series(np.nan, index=accounts.index)
valid_rank[is_valid] = pd.qcut(-uplift[is_valid], 10, labels=False) + 1
uplift_tenths = pd.DataFrame(
    [effect_in((valid_rank == k).to_numpy()) for k in range(1, 11)],
    index=range(1, 11),
    columns=["effect", "low", "high", "contacted", "alone"],
)
uplift_tenths["estimated"] = [uplift[(valid_rank == k).to_numpy()].mean() for k in range(1, 11)]
uplift_tenths["true effect"] = [effect_a[(valid_rank == k).to_numpy()].mean() for k in range(1, 11)]

fig, ax = plt.subplots(figsize=(8.4, 3.5))
ax.bar(uplift_tenths.index, 100 * uplift_tenths["effect"], color=[GREEN if lo > 0 else AMBER if hi < 0 else GREY for lo, hi in zip(uplift_tenths["low"], uplift_tenths["high"])],
       yerr=[100 * (uplift_tenths["effect"] - uplift_tenths["low"]), 100 * (uplift_tenths["high"] - uplift_tenths["effect"])], capsize=2.5, error_kw={"lw": 0.9, "ecolor": INK}, label="measured by the experiment")  # fmt: skip
ax.plot(
    uplift_tenths.index,
    100 * uplift_tenths["estimated"],
    color=BLUE,
    marker="D",
    ms=5,
    lw=1.2,
    label="estimated by the model",
)
ax.scatter(
    uplift_tenths.index, 100 * uplift_tenths["true effect"], color=INK, s=16, zorder=4, label="true effect (simulator)"
)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(1, 11))
ax.set_xlabel(f"tenth of the validation accounts, by effect estimated with the {UPLIFT} (1 = largest)")
ax.set_ylabel("effect of the campaign, points")
ax.set_title("The estimated effect against the measured one (green: helps, amber: hurts, grey: cannot tell)")
ax.legend(fontsize=8.5)
ax.grid(axis="x", visible=False)
plt.show()

propensity_name = f"Propensity model ({PROPENSITY})"
explain(
    "Choosing the learner, and Occam's razor",
    why="seven versions were fitted and one goes to the test set. The rule was fixed in chapter 2: the best area on validation, unless a simpler learner cannot be told apart from it. "
    "Simpler means fewer models to fit, explain, monitor and retrain.",
    good="a clear winner, or a tie that simplicity breaks. Estimated effects that match the measured ones tenth by tenth.",
    bad="picking the most elaborate method because it is the most elaborate, or because it won by the fourth decimal.",
    here=f"best on validation: {best_valid} (AUUC {valid_league.loc[best_valid, 'AUUC']:.4f}, standard error {valid_league.loc[best_valid, 'standard error']:.4f}). "
    + (
        f"Not distinguishable from it: {', '.join(tied[1:])}. "
        if len(tied) > 1
        else "Every other learner is behind it by more than chance. "
    )
    + f"The one with the fewest models among them is the **{UPLIFT}**, and it is the one that goes on. "
    f"Discarded with a reason: the S-learner with a plain logistic regression (a propensity ranking by construction), the unweighted class transformation (it learns the design), and, behind the best by more than chance, "
    + ", ".join(f"{name} ({valid_league.loc[name, 'AUUC']:.4f})" for name in behind)
    + f". The class transformation pays for its noisy label. The propensity model scores {valid_league.loc[propensity_name, 'AUUC']:.4f}. "
    f"In the picture, the chosen learner's first tenth has an estimated effect of {pts(uplift_tenths.loc[1, 'estimated'])} and a measured one of {pts(uplift_tenths.loc[1, 'effect'])}; its last tenth, "
    f"{pts(uplift_tenths.loc[10, 'estimated'])} and {pts(uplift_tenths.loc[10, 'effect'])} (interval {100 * uplift_tenths.loc[10, 'low']:+.1f} to {100 * uplift_tenths.loc[10, 'high']:+.1f}).",
    plain="several methods were tried. When the fancy one and the simple one give the same result, the simple one is used.",
    topics=["Occam's razor"],
)


# %% [markdown]
# ## 9 · Evaluation: Qini, AUUC and money
#
# Everything so far was fitted on the training set and chosen on the validation set. This chapter opens the test
# set: 90,000 accounts that no model and no choice has touched.
#
# ### 9.1 The uplift curve and the Qini curve
#
# A ranking of accounts is scored by walking down it. After the top x% of the ranking, how many upgrades has the
# campaign created? Among those accounts, the contacted ones are compared with the ones left alone:
#
# - **Uplift curve:** (upgrade rate of the contacted - upgrade rate of the control) x number of accounts so far.
# - **Qini curve:** upgrades of the contacted - upgrades of the control scaled to the size of the contacted group.
#
# Both count incremental upgrades and both end at the same point, the effect of contacting everybody. A good
# ranking gets there early: its curve bulges above the straight line of random targeting. The **AUUC** is the area
# under the uplift curve; the **Qini coefficient** is the area between the Qini curve and the random line.

# %%
chapter("9 · Evaluation: Qini, AUUC and money")
y_test, t_test, e_test, truth_test = y_all[is_test], t_all[is_test], e_all[is_test], effect_a[is_test]
segment_effect = {
    name: strata.standardised_difference({name: tab})[0]
    for name, tab in strata.tables(accounts[is_train], "segment", "group", "upgraded", TREATED).items()
}
segment_rule = (
    accounts["segment"].map(segment_effect).to_numpy()
)  # every account gets the effect measured in its segment on the training set
RANDOM, SEGMENT_RULE, ORACLE = "Random targeting", "Rule by segment", "Perfect ranking (simulator)"
LEARNERS = [
    "S-learner (LightGBM)",
    "T-learner (LightGBM)",
    "X-learner (LightGBM)",
]  # the three that validation could not separate
rankings = {
    RANDOM: np.random.default_rng(SEED + 9).random(len(accounts)),
    SEGMENT_RULE: segment_rule,
    propensity_name: propensity,
} | {name: uplift_scores[name] for name in LEARNERS}
exam_scores = {name: score[is_test] for name, score in rankings.items()}
curves = {name: up.uplift_curve(y_test, t_test, score, e_test) for name, score in exam_scores.items()}
true_curves = {name: up.true_curve(truth_test, score) for name, score in exam_scores.items()} | {
    ORACLE: up.true_curve(truth_test, truth_test)
}
shown = [RANDOM, SEGMENT_RULE, propensity_name, UPLIFT]
colour_of = {RANDOM: GREY, SEGMENT_RULE: AMBER, propensity_name: ORANGE, UPLIFT: BLUE, ORACLE: INK}

fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.9), gridspec_kw={"wspace": 0.24})
for ax, source, title in (
    (axes[0], curves, "Measured on the test set (what a real team sees)"),
    (axes[1], true_curves, "The same rankings scored with the true effects (simulator only)"),
):
    for name in shown + ([ORACLE] if source is true_curves else []):
        curve = source[name]
        ax.plot(
            curve["share"],
            100 * curve["uplift"],
            color=colour_of[name],
            lw=2.0 if name == UPLIFT else 1.4,
            ls="--" if name == ORACLE else ":" if name == RANDOM else "-",
            label=name,
        )
    ax.xaxis.set_major_formatter(pct_axis)
    ax.set_xlabel("share of accounts contacted, best of the ranking first")
    ax.set_title(title, fontsize=10)
axes[0].fill_between(
    curves[UPLIFT]["share"],
    100 * curves[UPLIFT]["share"] * curves[UPLIFT]["uplift"].iloc[-1],
    100 * curves[UPLIFT]["uplift"],
    color=BLUE,
    alpha=0.10,
    lw=0,
)
axes[0].set_ylabel("upgrades created per 100 accounts of the base")
axes[1].legend(fontsize=8.5, loc="lower right")
plt.show()

curve_gap = float((curves[UPLIFT]["uplift"] - curves[UPLIFT]["qini"]).abs().max())
at_share = lambda name, share: float(np.interp(share, curves[name]["share"], curves[name]["uplift"]))  # noqa: E731
total_effect = float(curves[UPLIFT]["uplift"].iloc[-1])
explain(
    "Reading an uplift curve",
    why="an uplift model cannot be scored like a classifier, because the thing it predicts is never observed for one account. It can be scored on groups: take the top of its ranking, and compare the contacted "
    "and the control accounts in it. The curve does that for every possible cut-off.",
    good="a curve that rises steeply at first and then flattens (or bends down: the last accounts of the ranking are better left alone). The larger the area above the random line, the better the ranking.",
    bad="a curve that hugs the straight line (the ranking knows nothing about the effect), or one that starts flat (the first accounts contacted were not changed by the campaign).",
    here=f"contacting everybody creates {100 * total_effect:.2f} upgrades per 100 accounts. The {UPLIFT} gets {at_share(UPLIFT, 0.3) / total_effect:.0%} of them from the first 30% of its ranking; the propensity model gets "
    f"{at_share(propensity_name, 0.3) / total_effect:.0%}, the rule by segment {at_share(SEGMENT_RULE, 0.3) / total_effect:.0%} and random targeting 30%. In the first 10% the difference is larger: "
    f"{100 * at_share(UPLIFT, 0.1):.2f} upgrades per 100 accounts of the base against {100 * at_share(propensity_name, 0.1):.2f} for the propensity model. "
    f"The shaded area is the Qini coefficient of the chosen learner. Because every count is weighted by the design, the uplift curve and the Qini curve are almost the same line here "
    f"(they differ by at most {100 * curve_gap:.3f} upgrades per 100 accounts). The right-hand panel is the answer key: the same rankings scored with the true effect of every account.",
    plain="walk down each list and count the upgrades the campaign really created so far. A good list creates most of them early. The uplift model's list does; the 'most likely to buy' list wastes its start.",
    topics=["Qini"],
)

# %% [markdown]
# ### 9.2 The areas, with their uncertainty
#
# The curves are measured on a sample, so their areas have error. The test set is resampled 800 times (bootstrap),
# with the same resamples for every ranking, which gives each area an interval and each pair of rankings a test.

# %%
N_BOOT = 800
draws = up.bootstrap(y_test, t_test, e_test, exam_scores, n_boot=N_BOOT, seed=SEED)
oracle_auuc, oracle_qini = up.auuc(true_curves[ORACLE]), up.qini_coefficient(true_curves[ORACLE])
league = pd.DataFrame(
    {
        "AUUC": {name: up.auuc(curve) for name, curve in curves.items()},
        "AUUC low": draws["auuc"].quantile(0.025),
        "AUUC high": draws["auuc"].quantile(0.975),
        "Qini coefficient": {name: up.qini_coefficient(curve) for name, curve in curves.items()},
        "Qini low": draws["qini"].quantile(0.025),
        "Qini high": draws["qini"].quantile(0.975),
        "true AUUC (simulator)": {name: up.auuc(true_curves[name]) for name in curves},
        "true Qini (simulator)": {name: up.qini_coefficient(true_curves[name]) for name in curves},
    }
).sort_values("AUUC", ascending=False)
league["share of the perfect Qini"] = league["true Qini (simulator)"] / oracle_qini
display(
    league.style.format(
        {c: "{:.4f}" for c in league.columns if c != "share of the perfect Qini"} | {"share of the perfect Qini": "{:.0%}"}
    ).set_caption(
        f"Test set, {int(is_test.sum()):,} accounts. A perfect ranking has an AUUC of {oracle_auuc:.4f} and a Qini coefficient of {oracle_qini:.4f}."
    )
)
explain(
    "AUUC and Qini coefficient",
    why="one number per ranking makes rankings comparable and testable. The AUUC includes the triangle that even random targeting earns (half the overall effect), so it is read against that floor; "
    "the Qini coefficient subtracts the triangle, so zero means 'no better than random'.",
    good="an interval well above the random ranking's, and close to the best possible (known here thanks to the simulator).",
    bad="an interval that overlaps random targeting: the ranking has not been shown to know anything about the effect.",
    here=f"the {UPLIFT} has an AUUC of {league.loc[UPLIFT, 'AUUC']:.4f} (95% interval {league.loc[UPLIFT, 'AUUC low']:.4f} to {league.loc[UPLIFT, 'AUUC high']:.4f}) and a Qini coefficient of "
    f"{league.loc[UPLIFT, 'Qini coefficient']:.4f}; random targeting, {league.loc[RANDOM, 'AUUC']:.4f} and {league.loc[RANDOM, 'Qini coefficient']:.4f}. The propensity model reaches a Qini of "
    f"{league.loc[propensity_name, 'Qini coefficient']:.4f} and the rule by segment {league.loc[SEGMENT_RULE, 'Qini coefficient']:.4f}. Scored with the true effects, the chosen learner recovers "
    f"{league.loc[UPLIFT, 'share of the perfect Qini']:.0%} of the Qini of a perfect ranking, the propensity model {league.loc[propensity_name, 'share of the perfect Qini']:.0%} and the rule by segment "
    f"{league.loc[SEGMENT_RULE, 'share of the perfect Qini']:.0%}. The measured areas and the true ones tell the same story, which is the reason to trust the measured ones on real data.",
    plain="each list gets a score for how early it finds the customers the campaign changes. The uplift model's score is the highest, and close to the best any list could get.",
    topics=["AUUC (area under the uplift curve)", "benchmark"],
)

# %% [markdown]
# ### 9.3 Are the differences real?
#
# Five comparisons were planned before opening the test set: the chosen learner against the three reference
# rankings, and against the two learners it was preferred to for being simpler. Each is a paired bootstrap test of
# the difference in AUUC; the p-values are corrected for making five comparisons (Holm).

# %%
planned = [RANDOM, SEGMENT_RULE, propensity_name] + [name for name in LEARNERS if name != UPLIFT]
duels = {
    other: up.compare(draws["auuc"], UPLIFT, other, league.loc[UPLIFT, "AUUC"] - league.loc[other, "AUUC"])
    for other in planned
}
duel_table = pd.DataFrame(
    {
        "difference in AUUC": {other: d.effect for other, d in duels.items()},
        "low": {other: d.ci[0] for other, d in duels.items()},
        "high": {other: d.ci[1] for other, d in duels.items()},
        "difference / its standard error": {other: d.statistic for other, d in duels.items()},
        "p": {other: d.p for other, d in duels.items()},
    }
)
duel_table["p, Holm"] = ex.adjust(duel_table["p"].to_numpy(), "holm")
duel_table["true difference (simulator)"] = [
    league.loc[UPLIFT, "true AUUC (simulator)"] - league.loc[other, "true AUUC (simulator)"] for other in duel_table.index
]
duel_table.index = [f"{UPLIFT} - {other}" for other in duel_table.index]
display(
    duel_table.style.format(
        {
            "difference in AUUC": "{:+.4f}",
            "low": "{:+.4f}",
            "high": "{:+.4f}",
            "difference / its standard error": "{:+.1f}",
            "p": "{:.3f}",
            "p, Holm": "{:.3f}",
            "true difference (simulator)": "{:+.4f}",
        }
    )
)
versus = {other: duel_table.iloc[i] for i, other in enumerate(planned)}
others_simple = [name for name in planned if name not in (RANDOM, SEGMENT_RULE, propensity_name)]
duels[propensity_name].show(
    f"{UPLIFT} against the propensity model: paired bootstrap of the difference in AUUC",
    why="it is the comparison the project exists for: the company's way of choosing accounts against the new one. The two areas are measured on the same accounts, so the test resamples accounts and looks at "
    "the difference inside each resample; what both rankings owe to the luck of the sample cancels out.",
    good="an interval of the difference that excludes zero, also after correcting for the number of comparisons.",
    bad="an interval that includes zero: the new ranking has not been shown to be better, whatever the two curves look like.",
    here=f"the difference is {versus[propensity_name]['difference in AUUC']:+.4f} (interval {versus[propensity_name]['low']:+.4f} to {versus[propensity_name]['high']:+.4f}), p {stats.fmt_p(versus[propensity_name]['p, Holm'])} after Holm's correction "
    f"(the propensity model was ahead in {int(np.sum(duels[propensity_name].extra['draws'] <= 0))} of the {N_BOOT} resamples; with {N_BOOT} resamples and five comparisons no p-value can come out smaller than "
    f"{5 * 2 / (N_BOOT + 1):.3f}); "
    f"the true difference is {versus[propensity_name]['true difference (simulator)']:+.4f}. Against the rule by segment: {versus[SEGMENT_RULE]['difference in AUUC']:+.4f}, p {stats.fmt_p(versus[SEGMENT_RULE]['p, Holm'])}. "
    + " ".join(
        f"Against the {other}: {versus[other]['difference in AUUC']:+.4f} (interval {versus[other]['low']:+.4f} to {versus[other]['high']:+.4f}, p {stats.fmt_p(versus[other]['p, Holm'])})."
        for other in others_simple
    )
    + (
        " The more elaborate learners are not better on accounts none of them had seen, so preferring the simplest one cost nothing."
        if all(versus[o]["p, Holm"] >= 0.05 or versus[o]["difference in AUUC"] > 0 for o in others_simple)
        else ""
    ),
    plain="the new list is better than the old one by more than luck can explain. And the two more complicated methods that were set aside would not have done better.",
)


# %% [markdown]
# ### 9.4 From areas to money
#
# An area under a curve is not a decision. The decision is a list of accounts to contact, and its value is counted
# in dollars with the prices of chapter 2:
#
# - an upgrade made with the offer leaves \$430 of margin in its first year (\$550 of revenue minus \$120 to serve it);
# - the same upgrade made without the campaign would have left \$480 (no discount);
# - every account contacted costs \$6.
#
# So contacting an account is worth: (chance of upgrading if contacted) x 430 - (chance of upgrading alone) x 480 - 6.
# An account that upgrades anyway is worth **less** contacted than left alone: the campaign pays \$6 to give it a
# \$50 discount. Each ranking gets its cut-off on the validation set, and is then valued on the test set.

# %%
N_BASE = len(accounts)  # the results are scaled to the whole base of accounts, as if the campaign were run on all of it
MONEY = dict(value_contacted=cp.MARGIN_OFFER, value_alone=cp.MARGIN_ALONE, cost=cp.COST)
outcome_model = fitted_learners[UPLIFT] if hasattr(fitted_learners[UPLIFT], "outcomes") else fitted_learners[UPLIFT].base
alone_hat, contacted_hat = outcome_model.outcomes(X_all)
expected_profit = (
    contacted_hat * cp.MARGIN_OFFER - alone_hat * cp.MARGIN_ALONE - cp.COST
)  # the model's estimate of what contacting each account is worth
true_profit = (
    truth_a.loc[accounts["account_id"], "contacted"].to_numpy() * cp.MARGIN_OFFER - alone_a * cp.MARGIN_ALONE - cp.COST
)  # simulator only


def best_cut(score: np.ndarray) -> tuple[float, float]:
    """Share of accounts to contact that maximises profit on the validation set, and the score at that cut-off."""
    curve = up.profit_curve(y_valid, t_valid, score[is_valid], e_valid, **MONEY)
    share = float(curve.loc[curve["profit"].idxmax(), "share"])
    return share, float(np.quantile(score[is_valid], 1 - share)) if share < 1 else -np.inf


propensity_share, propensity_cut = best_cut(propensity)
uplift_share, uplift_cut = best_cut(uplift)
today_cut = float(np.quantile(propensity[is_valid], 1 - TODAY_SHARE))
EVERYBODY, TODAY, PROPENSITY_BEST, UPLIFT_BEST, UPLIFT_MONEY, BEST_POSSIBLE = (
    "Contact everybody",
    f"Today: top {TODAY_SHARE:.0%} by propensity",
    "Propensity, its best cut-off",
    "Uplift model, top of its ranking",
    "Uplift model, expected profit above zero",
    "Best possible (simulator)",
)
policies = {
    EVERYBODY: np.ones(len(accounts), dtype=bool),
    TODAY: propensity >= today_cut,
    PROPENSITY_BEST: propensity >= propensity_cut,
    UPLIFT_BEST: uplift >= uplift_cut,
    UPLIFT_MONEY: expected_profit > 0,
    BEST_POSSIBLE: true_profit > 0,
}
on_validation = {
    name: up.policy_value(y_valid, t_valid, e_valid, chosen[is_valid], **MONEY)["profit"]
    for name, chosen in policies.items()
}
RECOMMENDED = max(
    (UPLIFT_BEST, UPLIFT_MONEY), key=on_validation.get
)  # between the two ways of using the uplift model, the one that earns more on validation
exam_policies = {name: chosen[is_test] for name, chosen in policies.items()}
measured = pd.DataFrame(
    {name: up.policy_value(y_test, t_test, e_test, chosen, **MONEY) for name, chosen in exam_policies.items()}
).T
profit_draws = N_BASE * up.policy_bootstrap(y_test, t_test, e_test, exam_policies, n_boot=N_BOOT, seed=SEED, **MONEY)
value = pd.DataFrame(
    {
        "share contacted": measured["share"],
        "accounts contacted": measured["share"] * N_BASE,
        "upgrades created": measured["incremental"] * N_BASE,
        "profit": measured["profit"] * N_BASE,
        "profit low": profit_draws.quantile(0.025),
        "profit high": profit_draws.quantile(0.975),
        "true profit (simulator)": {
            name: N_BASE * float((true_profit[is_test] * chosen).mean()) for name, chosen in exam_policies.items()
        },
        "profit on validation": {name: N_BASE * v for name, v in on_validation.items()},
    }
)
display(
    value.style.format(
        {"share contacted": "{:.0%}", "accounts contacted": "{:,.0f}", "upgrades created": "{:,.0f}", "profit": "${:,.0f}", "profit low": "${:,.0f}", "profit high": "${:,.0f}", "true profit (simulator)": "${:,.0f}",
         "profit on validation": "${:,.0f}"}
    ).set_caption(f"Each rule valued on the test set and scaled to {N_BASE:,} accounts. Profit is against contacting nobody.")
)  # fmt: skip
money_duel = up.compare(
    profit_draws / 1e6,
    RECOMMENDED,
    TODAY,
    (value.loc[RECOMMENDED, "profit"] - value.loc[TODAY, "profit"]) / 1e6,
    measure="profit ($ million)",
)
profit_gain, profit_gain_lo, profit_gain_hi = 1e6 * money_duel.effect, 1e6 * money_duel.ci[0], 1e6 * money_duel.ci[1]

by_effect, by_money = f"{UPLIFT}, by estimated effect", f"{UPLIFT}, by expected profit"
profit_curves = {
    name: up.profit_curve(y_test, t_test, score[is_test], e_test, **MONEY)
    for name, score in ((propensity_name, propensity), (by_effect, uplift), (by_money, expected_profit))
}
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), gridspec_kw={"wspace": 0.5, "width_ratios": [1.05, 1]})
ax = axes[0]
for name, colour in ((propensity_name, ORANGE), (by_effect, BLUE), (by_money, GREEN)):
    ax.plot(profit_curves[name]["share"], N_BASE * profit_curves[name]["profit"] / 1e3, color=colour, lw=1.6, label=name)
ax.scatter(
    [value.loc[TODAY, "share contacted"]], [value.loc[TODAY, "profit"] / 1e3], color=ORANGE, s=42, zorder=4, marker="s"
)
ax.annotate(
    "today",
    (value.loc[TODAY, "share contacted"], value.loc[TODAY, "profit"] / 1e3),
    (value.loc[TODAY, "share contacted"] + 0.05, value.loc[TODAY, "profit"] / 1e3 - 190),
    fontsize=8.5,
    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": INK},
)
ax.scatter(
    [value.loc[RECOMMENDED, "share contacted"]],
    [value.loc[RECOMMENDED, "profit"] / 1e3],
    color=INK,
    s=42,
    zorder=4,
    marker="D",
)
ax.annotate(
    "recommended",
    (value.loc[RECOMMENDED, "share contacted"], value.loc[RECOMMENDED, "profit"] / 1e3),
    (value.loc[RECOMMENDED, "share contacted"] + 0.2, value.loc[RECOMMENDED, "profit"] / 1e3 + 60),
    fontsize=8.5,
    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": INK},
)
ax.axhline(0, color=INK, lw=0.8)
ax.xaxis.set_major_formatter(pct_axis)
ax.set_xlabel("share of accounts contacted, best of the ranking first")
ax.set_ylabel(f"profit, $ thousand ({N_BASE // 1000}k accounts)")
ax.set_ylim(top=value.loc[RECOMMENDED, "profit"] / 1e3 * 1.16)
ax.set_title("Profit against how far down each ranking the campaign goes", fontsize=10)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, title="accounts ranked by", title_fontsize=8)
ax = axes[1]
bar_names = [EVERYBODY, TODAY, PROPENSITY_BEST, UPLIFT_BEST, UPLIFT_MONEY, BEST_POSSIBLE]
bar_y = np.arange(len(bar_names))[::-1]
bar_colours = [GREY, ORANGE, ORANGE, BLUE, GREEN, GREY]
ax.barh(bar_y, value.loc[bar_names, "profit"] / 1e3, color=bar_colours, xerr=[(value.loc[bar_names, "profit"] - value.loc[bar_names, "profit low"]) / 1e3, (value.loc[bar_names, "profit high"] - value.loc[bar_names, "profit"]) / 1e3],
        capsize=2.5, error_kw={"lw": 0.9, "ecolor": INK})  # fmt: skip
ax.scatter(
    value.loc[bar_names, "true profit (simulator)"] / 1e3, bar_y, color=INK, s=18, zorder=4, label="true profit (simulator)"
)
for y, name in zip(bar_y, bar_names):
    ax.text(
        value.loc[name, "profit high"] / 1e3 + 25,
        y,
        f"${value.loc[name, 'profit'] / 1e3:,.0f}k · {value.loc[name, 'share contacted']:.0%} contacted",
        va="center",
        fontsize=8.5,
    )
ax.set_yticks(bar_y, [name.replace(": ", ":\n").replace(", ", ",\n") for name in bar_names], fontsize=8.5)
ax.set_xlim(min(0, value["profit low"].min() / 1e3) - 40, value["profit high"].max() / 1e3 * 1.62)
ax.axvline(0, color=INK, lw=0.8)
ax.set_xlabel("profit against contacting nobody, $ thousand (95% interval)")
ax.set_title("What each rule is worth", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", visible=False)
plt.show()

money_duel.show(
    "Recommended rule against today's rule: paired bootstrap of the difference in profit",
    why="a model comparison ends in money or it has not ended. The same resamples of the test set value both rules, and the test looks at the difference.",
    good="an interval of the difference that excludes zero, a measured profit that agrees with the profit on validation, and (here) with the simulator's truth.",
    bad="a gain that exists only at a cut-off chosen on the same accounts that measure it.",
    here=f"today's rule contacts {value.loc[TODAY, 'accounts contacted']:,.0f} accounts and makes {usd(value.loc[TODAY, 'profit'])} ({usd(value.loc[TODAY, 'profit low'])} to {usd(value.loc[TODAY, 'profit high'])}). "
    f"The recommended rule ('{RECOMMENDED[0].lower() + RECOMMENDED[1:]}') contacts {value.loc[RECOMMENDED, 'accounts contacted']:,.0f} and makes {usd(value.loc[RECOMMENDED, 'profit'])} "
    f"({usd(value.loc[RECOMMENDED, 'profit low'])} to {usd(value.loc[RECOMMENDED, 'profit high'])}): {usd(profit_gain)} more (interval {usd(profit_gain_lo)} to {usd(profit_gain_hi)}). "
    f"Its true profit is {usd(value.loc[RECOMMENDED, 'true profit (simulator)'])}, and nobody could do better than {usd(value.loc[BEST_POSSIBLE, 'true profit (simulator)'])}. "
    f"Contacting everybody makes {usd(value.loc[EVERYBODY, 'profit'])}: the campaign as a whole pays for itself, but the rule leaves out the {1 - value.loc[RECOMMENDED, 'share contacted']:.0%} of accounts where a contact "
    f"is expected to cost more than it brings. "
    f"Giving the propensity ranking its best cut-off ({value.loc[PROPENSITY_BEST, 'share contacted']:.0%} of accounts) brings {usd(value.loc[PROPENSITY_BEST, 'profit'])}: going further down the old list helps, "
    f"but it cannot fix its order. The other way of using the uplift model makes {usd(value.loc[UPLIFT_BEST if RECOMMENDED == UPLIFT_MONEY else UPLIFT_MONEY, 'profit'])}.",
    plain=f"the new list earns about {usd(round(profit_gain, -4))} more per campaign than the list used today, on the same {N_BASE // 1000},000 customers, by not paying to convince customers who were already convinced.",
)

# %% [markdown]
# The same two rules in the vocabulary of a marketing report. Every figure is given twice: **attributed** (every
# upgrade of a contacted account is credited to the campaign) and **incremental** (only the upgrades the campaign
# created, measured against the control group).

# %%
scorecards = {}
for name in (EVERYBODY, TODAY, RECOMMENDED):
    row = measured.loc[name]
    scorecards[name] = cp.kpis(row["share"] * N_BASE, row["responders"] * N_BASE, row["alone"] * N_BASE)
kpi_table = pd.DataFrame(scorecards)
kpi_table.columns = [EVERYBODY, TODAY, f"Recommended: {RECOMMENDED[0].lower() + RECOMMENDED[1:]}"]
money_rows = ["spend", "attributed revenue", "incremental revenue", "incremental margin", "profit"]
count_rows = ["accounts contacted", "responders", "would have upgraded anyway", "incremental responders"]
formatted = kpi_table.copy().astype(object)
for row_name in kpi_table.index:
    for column in kpi_table.columns:
        v = kpi_table.loc[row_name, column]
        formatted.loc[row_name, column] = (
            usd(v)
            if row_name in money_rows
            else (
                f"{v:,.0f}"
                if row_name in count_rows
                else (
                    usd2(v)
                    if row_name in ("CPA", "cost per incremental response")
                    else f"{v:.0%}" if row_name in ("incremental lift", "ROI") else f"{v:.2f}"
                )
            )
        )
formatted.index = [
    "accounts contacted", "spend ($6 per account)", "upgrades of contacted accounts", "of which: would have happened anyway", "of which: created by the campaign", "incremental lift (created / would have happened)",
    "CPA: spend / all upgrades", "cost per incremental response: spend / upgrades created", "attributed revenue", "ROAS: attributed revenue / spend", "incremental revenue", "incremental ROAS: incremental revenue / spend",
    "incremental margin", "profit: incremental margin - spend", "ROI: profit / spend",
]  # fmt: skip
guide(formatted.reset_index(names="measure"))
today_k, new_k = scorecards[TODAY], scorecards[RECOMMENDED]
explain(
    "CPA and cost per incremental response",
    why="the cost per acquisition divides the spend by every upgrade of a contacted account. It is the number most dashboards show, and it rewards a campaign for contacting customers who were going to buy. "
    "The cost per incremental response divides the same spend only by the upgrades that would not exist without the campaign. It is what an upgrade really costs.",
    good="a cost per incremental response below the margin of an upgrade ($430 here).",
    bad="a low CPA next to a cost per incremental response several times larger: the campaign is mostly buying sales it already had.",
    here=f"today's rule has a CPA of {usd2(today_k['CPA'])}: it looks like the cheapest sale in the company. Of its {today_k['responders']:,.0f} upgrades, {today_k['would have upgraded anyway']:,.0f} would have happened anyway, "
    f"so each upgrade it creates costs {usd2(today_k['cost per incremental response'])}, {today_k['cost per incremental response'] / today_k['CPA']:.1f} times the CPA. The recommended rule has a higher CPA "
    f"({usd2(new_k['CPA'])}) and a lower cost per incremental response ({usd2(new_k['cost per incremental response'])}), while going deeper into the base and creating {new_k['incremental responders'] - today_k['incremental responders']:,.0f} "
    f"more upgrades. And it hands the offer's discount to {new_k['would have upgraded anyway']:,.0f} upgrades that needed none instead of {today_k['would have upgraded anyway']:,.0f}: "
    f"{usd((today_k['would have upgraded anyway'] - new_k['would have upgraded anyway']) * sim.DISCOUNT)} that stays in the company. Judged by CPA, the worse rule wins.",
    plain="'cost per sale' flatters a campaign that talks to people who were buying anyway. 'Cost per sale we caused' is the honest version, and by that measure the new list is the cheaper one.",
    topics=["CPA (cost per acquisition)", "cost per incremental response"],
)
explain(
    "ROAS and ROI",
    why="ROAS (return on ad spend) is revenue per dollar of campaign spend. Counted on attributed revenue it answers 'how much revenue passed through the campaign'; counted on incremental revenue it answers "
    "'how much revenue exists because of it'. ROI goes one step further and uses profit: incremental margin minus spend, per dollar spent.",
    good="an incremental ROAS above 1 and an ROI above zero: the campaign brings in more than it costs.",
    bad="an attributed ROAS that looks spectacular next to an incremental ROAS near or below 1.",
    here=f"today's rule reports an attributed ROAS of {today_k['ROAS']:.1f}: {usd(today_k['attributed revenue'])} of revenue on {usd(today_k['spend'])} of spend. Its incremental revenue is {usd(today_k['incremental revenue'])} "
    f"(the upgrades it created, minus the discount it gave to those that needed none), an incremental ROAS of {today_k['incremental ROAS']:.2f} and an ROI of {today_k['ROI']:.0%}. "
    f"The recommended rule: attributed ROAS {new_k['ROAS']:.1f}, incremental ROAS {new_k['incremental ROAS']:.2f}, ROI {new_k['ROI']:.0%}. Contacting everybody: incremental ROAS "
    f"{scorecards[EVERYBODY]['incremental ROAS']:.2f} and ROI {scorecards[EVERYBODY]['ROI']:.0%}.",
    plain="for every dollar spent, the report says the campaign brings back many dollars. Most of them would have come in anyway. Counting only the dollars the campaign caused, the new list returns much more per dollar than today's.",
    topics=["ROAS", "ROI"],
)

# %% [markdown]
# ### 9.5 What if the prices were different?
#
# The rule "contact if the expected profit is above zero" contains the cost of a contact and the size of the
# discount. If they change, the rule changes with them, without refitting anything. The table revalues it on the
# test set for other costs and other offers, next to today's rule under the same prices.

# %%
scenario_rows = []
for discount_months in (1, 2, 3):
    for contact_cost in (3.0, 6.0, 9.0, 12.0):
        margin_offer = cp.MARGIN_ALONE - discount_months * (sim.PRO_FEE - sim.STARTER_FEE)
        prices = dict(value_contacted=margin_offer, value_alone=cp.MARGIN_ALONE, cost=contact_cost)
        rule = (contacted_hat * margin_offer - alone_hat * cp.MARGIN_ALONE - contact_cost > 0)[is_test]
        new_value, old_value = up.policy_value(y_test, t_test, e_test, rule, **prices), up.policy_value(
            y_test, t_test, e_test, exam_policies[TODAY], **prices
        )
        scenario_rows.append(
            {"offer": f"{discount_months} month{'s' if discount_months > 1 else ''} at the Starter price (${discount_months * (sim.PRO_FEE - sim.STARTER_FEE):.0f})", "cost per contact": contact_cost,
             "share contacted by the rule": new_value["share"], "profit of the rule": N_BASE * new_value["profit"], "profit of today's list": N_BASE * old_value["profit"]}
        )  # fmt: skip
scenarios = pd.DataFrame(scenario_rows)
scenarios["difference"] = scenarios["profit of the rule"] - scenarios["profit of today's list"]
display(
    scenarios.style.format(
        {
            "cost per contact": "${:.0f}",
            "share contacted by the rule": "{:.0%}",
            "profit of the rule": "${:,.0f}",
            "profit of today's list": "${:,.0f}",
            "difference": "${:,.0f}",
        }
    ).hide(axis="index")
)
worst_case, today_negative = scenarios.loc[scenarios["profit of the rule"].idxmin()], int(
    (scenarios["profit of today's list"] < 0).sum()
)
explain(
    "Sensitivity of the result to the prices",
    why="the cost of a contact and the value of an upgrade are estimates made by finance, and the offer can change next quarter. A recommendation that only holds at one set of prices is fragile.",
    good="the recommended rule stays profitable, and stays ahead of today's, across the range of prices that could plausibly apply.",
    bad="a result that changes sign when a cost moves by a few dollars.",
    here=f"across the {len(scenarios)} combinations the rule's profit goes from {usd(scenarios['profit of the rule'].min())} ({worst_case['offer']}, ${worst_case['cost per contact']:.0f} per contact) to "
    f"{usd(scenarios['profit of the rule'].max())}, and it contacts between {scenarios['share contacted by the rule'].min():.0%} and {scenarios['share contacted by the rule'].max():.0%} of accounts: "
    f"the dearer the contact or the offer, the shorter the list. Today's list loses money in {today_negative} of the {len(scenarios)} combinations; the rule in "
    f"{int((scenarios['profit of the rule'] < 0).sum())}. The rule is ahead in every one, by {usd(scenarios['difference'].min())} to {usd(scenarios['difference'].max())}. "
    "One thing the table cannot know: a more generous offer would probably persuade more accounts, and the experiment only tested one offer. The table changes what the offer costs, not what it achieves.",
    plain="if calling gets more expensive or the discount gets bigger, the new list simply gets shorter and keeps making money. The old list starts losing money.",
)


# %% [markdown]
# ## 10 · The sales pipeline: funnel, costs and time
#
# The second half of the project is about the Business plan, which is sold by people. A lead is a person who left
# contact details. Marketing decides whether the lead is worth a call (marketing qualified), a sales
# representative calls and accepts it or not (sales accepted), a demo makes it an opportunity, a proposal is sent,
# and the deal is won or lost. The CRM keeps the date of every step.
#
# ### 10.1 The export and its flaws

# %%
chapter("10 · The sales pipeline: funnel, costs and time")
lead_columns = pd.DataFrame(
    [
        (
            "lead_id, email_hash",
            "identifier of the lead; a hash of the e-mail address (the same person has the same hash)",
            "at creation",
        ),
        (
            "created_at, channel, region",
            "when and through which of eight channels the lead arrived, and from where",
            "at creation",
        ),
        (
            "employees, job_level, email_type",
            "size of the company, seniority of the person, company or free e-mail address",
            "at creation",
        ),
        (
            "requested_demo, pricing_page_views, pages_viewed",
            "what the person did on the website before leaving their details",
            "at creation",
        ),
        (
            "uses_starter, current_tool",
            "already a customer of the Starter plan; what they use for invoicing today",
            "at creation",
        ),
        (
            "first_touch_hours, owner, meetings",
            "hours until the first call, the representative, and meetings held",
            "later",
        ),
        (
            "mql_at, sql_at, opportunity_at, proposal_at, closed_at",
            "date of each stage reached (empty if not reached)",
            "later",
        ),
        (
            "outcome, amount, lost_reason",
            "Won, Lost or Open; first-year value of the contract; why it was lost",
            "later: the outcome",
        ),
    ],
    columns=["column", "what it is", "known"],
)
guide(lead_columns)
leads, lead_repairs = ld.clean(raw_leads)
guide(lead_repairs)
truth_l = (
    pd.DataFrame(
        {k: hidden["pipeline"][k] for k in ("lead_id", "win_fast", "win_if_qualified", "qualified", "amount", "fast")}
    )
    .set_index("lead_id")
    .loc[leads["lead_id"]]
    .reset_index(drop=True)
)
mature = leads[leads["mature"]]
explain(
    "The pipeline export, cleaned",
    why="the same care as with the campaign file, with the problems of a CRM that people type into: a channel written six ways splits one channel into six in every report, a person who fills in the form twice "
    "is counted as two leads (and one of them is always 'lost'), and two dates typed in each other's box give a deal that closed before it was proposed.",
    good="every repair logged; open leads kept as open instead of being counted as lost.",
    bad="computing a win rate on a file where the most recent leads, still in progress, are silently counted as failures.",
    here=f"{len(raw_leads):,} rows became {len(leads):,} leads from {leads['month'].min()} to {leads['month'].max()}. {lead_repairs.loc[0, 'rows']:,} channel labels were mapped to the eight official names, "
    f"{lead_repairs.loc[1, 'rows']:,} repeated forms were removed, {lead_repairs.loc[2, 'rows']:,} pairs of dates were swapped back, and {lead_repairs.loc[4, 'rows']:,} leads are still open. "
    f"Company size is missing for {leads['employees'].isna().mean():.0%} of leads. Leads created in the last {sim.MATURITY_DAYS} days before the export ({(~leads['mature']).sum():,}) are set apart: "
    "section 10.3 shows why.",
    plain="the sales file had the usual mess: the same channel spelled several ways, people entered twice, dates in the wrong box. Fixed and written down.",
)

# %% [markdown]
# ### 10.2 The funnel
#
# How many leads reach each stage, among the leads old enough for their story to be over.

# %%
stages = ld.funnel(mature)
opportunities = mature[mature["opportunity_at"].notna()]
win_rate = float(opportunities["won"].mean())
lead_to_customer = float(mature["won"].mean())

fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.5), gridspec_kw={"wspace": 0.3, "width_ratios": [1.3, 1]})
ax = axes[0]
ax.barh(stages.index[::-1], stages["leads"][::-1] / 1e3, color=[GREEN] + [BLUE] * 5)
for y, (name, row) in enumerate(stages.iloc[::-1].iterrows()):
    note = "" if name == "Lead" else f" · {row['of the previous stage']:.0%} of the stage before"
    ax.text(row["leads"] / 1e3 + 0.3, y, f"{row['leads']:,.0f}{note}", va="center", fontsize=8.5)
ax.set_xlim(0, stages["leads"].max() / 1e3 * 1.5)
ax.set_xlabel("thousand leads")
ax.set_title("From lead to customer")
ax.grid(axis="y", visible=False)
ax = axes[1]
lost_at = (
    mature.loc[mature["won"] == 0, ["mql_at", "sql_at", "opportunity_at", "proposal_at"]].notna().sum(axis=1)
)  # stages reached by the leads that were lost
lost_share = lost_at.value_counts(normalize=True).sort_index()
ax.bar(
    ["not\nqualified", "at the\nfirst call", "before\nthe demo", "before the\nproposal", "after the\nproposal"],
    lost_share.to_numpy(),
    color=GREY,
)
for x, v in enumerate(lost_share):
    ax.text(x, v + 0.012, f"{v:.0%}", ha="center", fontsize=8.5)
ax.yaxis.set_major_formatter(pct_axis)
ax.tick_params(axis="x", labelsize=8)
ax.set_title("Where the leads that are lost are lost")
ax.grid(axis="x", visible=False)
plt.show()

explain(
    "Win rate and the funnel",
    why="the funnel says where leads are lost, which says where help is worth most. The win rate is the sales team's headline figure: of the opportunities that reached a decision, how many were won.",
    good="a win rate that is stable from month to month, and losses concentrated early (cheap) rather than late (after demos and proposals have been paid for).",
    bad="a win rate computed over all leads, or over a period that includes deals still open.",
    here=f"of {len(mature):,} leads, {stages.loc['Marketing qualified', 'of the previous stage']:.0%} are qualified by marketing, {stages.loc['Sales accepted', 'of the previous stage']:.0%} of those are accepted by sales after the first call, "
    f"and {stages.loc['Won', 'leads']:,.0f} end as customers: {lead_to_customer:.1%} of all leads. The win rate, won deals over opportunities, is {win_rate:.0%}. "
    f"The largest single loss is at the first call: {1 - stages.loc['Sales accepted', 'of the previous stage']:.0%} of qualified leads are not accepted. That is the step the order of calls can change, "
    "and the reason for chapters 11 and 12.",
    plain=f"out of every hundred leads, about {100 * lead_to_customer:.0f} become customers. Half are dropped before anyone calls them, and half of the rest are lost at the first call.",
    topics=["win rate"],
)

# %% [markdown]
# ### 10.3 How long a sale takes, and why recent months look bad
#
# The **sales cycle** is the number of days from the creation of a lead to the signature. It decides how long one
# has to wait before judging a month of leads.

# %%
won_deals = mature[mature["won"] == 1]
cycle = won_deals["cycle_days"]
cycle_median, cycle_p90 = float(cycle.median()), float(cycle.quantile(0.90))
closed_by_maturity = float((cycle <= sim.MATURITY_DAYS).mean())
by_month = leads.groupby("month").agg(
    leads=("won", "size"), won=("won", "mean"), still_open=("outcome", lambda s: (s == "Open").mean())
)
recent = by_month.index >= str(ld.LABEL_END.to_period("M"))

fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.4), gridspec_kw={"wspace": 0.25, "width_ratios": [1, 1.35]})
ax = axes[0]
ax.hist(cycle, bins=np.arange(0, cycle.max() + 5, 5), color=BLUE)
ax.axvline(cycle_median, color=INK, lw=0.9, ls="--")
ax.text(cycle_median + 2, ax.get_ylim()[1] * 0.92, f"median {cycle_median:.0f} days", fontsize=8.5)
ax.axvline(cycle_p90, color=INK, lw=0.9, ls=":")
ax.text(cycle_p90 + 2, ax.get_ylim()[1] * 0.72, f"9 in 10 within\n{cycle_p90:.0f} days", fontsize=8.5)
ax.set_xlabel("days from lead to signature (won deals)")
ax.set_ylabel("deals")
ax.set_title("The sales cycle")
ax = axes[1]
ax.bar(np.arange(len(by_month)), by_month["won"], color=[GREY if r else BLUE for r in recent])
ax.set_xticks(np.arange(0, len(by_month), 3), by_month.index[::3], fontsize=8)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("month the lead was created")
ax.set_ylabel("share of leads recorded as won")
ax.set_title("Leads won, by month of creation (grey: too recent to judge)")
ax.grid(axis="x", visible=False)
plt.show()

last_month, settled_rate = by_month.iloc[-1], float(by_month.loc[~recent, "won"].mean())
explain(
    "Sales cycle, and cohorts that are not finished",
    why="a lead created last month has not had time to become a customer. Counting it as 'not won' makes the latest months look like a collapse, every time the report is run. "
    "The sales cycle says how long to wait.",
    good="outcomes are only judged on leads older than almost any sales cycle; younger leads are reported as 'in progress'.",
    bad="a chart of conversion by month that always falls at the right-hand end, and a team that explains the fall anew each month.",
    here=f"the median won deal takes {cycle_median:.0f} days from lead to signature and nine in ten are signed within {cycle_p90:.0f}. {closed_by_maturity:.1%} of won deals closed within {sim.MATURITY_DAYS} days, so a lead "
    f"is judged only when it is at least that old. The chart shows what happens otherwise: leads created in {by_month.index[-1]} show {last_month['won']:.1%} won against {settled_rate:.1%} for settled months, "
    f"and {last_month['still_open']:.0%} of them are simply still open. The last four months are left out of every rate from here on and used at the end, as the leads to be scored today.",
    plain=f"a sale takes about {cycle_median / 7:.0f} weeks. Judge a month of leads before that and it will always look like a bad month.",
    topics=["sales cycle"],
)

# %% [markdown]
# ### 10.4 What a lead costs and what a customer costs
#
# Marketing pays for leads; the company needs customers. Two KPIs separate the two: the **cost per lead** (CPL,
# spend / leads) and the **customer acquisition cost** (CAC, spend / customers won). The table computes both per
# channel on settled months, and adds the cost of the sales team, shared out by the qualified leads each channel
# gave the team to call.

# %%
settled_months = sorted(mature["month"].unique())[
    :-1
]  # the last settled month is cut by the maturity date; whole months only
settled = mature[mature["month"].isin(settled_months)]
channel_spend = spend[spend["month"].isin(settled_months)].groupby("channel")["spend"].sum()
sales_cost = sim.REPS * sim.REP_COST_MONTH * len(settled_months)
by_channel = settled.groupby("channel").agg(
    leads=("won", "size"),
    qualified=("mql_at", lambda s: s.notna().sum()),
    customers=("won", "sum"),
    revenue=("amount", lambda s: s[settled.loc[s.index, "won"] == 1].sum()),
)
by_channel["spend"] = channel_spend
by_channel["CPL"] = by_channel["spend"] / by_channel["leads"]
by_channel["lead to customer"] = by_channel["customers"] / by_channel["leads"]
by_channel["CAC, marketing only"] = by_channel["spend"] / by_channel["customers"]
by_channel["sales cost"] = sales_cost * by_channel["qualified"] / by_channel["qualified"].sum()
by_channel["CAC"] = (by_channel["spend"] + by_channel["sales cost"]) / by_channel["customers"]
by_channel["revenue per customer"] = by_channel["revenue"] / by_channel["customers"]
by_channel["revenue / CAC"] = by_channel["revenue per customer"] / by_channel["CAC"]
by_channel = by_channel.sort_values("CPL")
total_cac = float((by_channel["spend"].sum() + sales_cost) / by_channel["customers"].sum())
display(
    by_channel[["leads", "spend", "CPL", "lead to customer", "customers", "CAC, marketing only", "CAC", "revenue per customer", "revenue / CAC"]].style.format(
        {"leads": "{:,.0f}", "spend": "${:,.0f}", "CPL": "${:,.0f}", "lead to customer": "{:.1%}", "customers": "{:,.0f}", "CAC, marketing only": "${:,.0f}", "CAC": "${:,.0f}", "revenue per customer": "${:,.0f}",
         "revenue / CAC": "{:.1f}"}
    )
)  # fmt: skip

fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.5), gridspec_kw={"wspace": 0.5})
for ax, column, title in (
    (axes[0], "CPL", "Cost per lead"),
    (axes[1], "CAC", "Cost per customer won (marketing and sales)"),
):
    ax.barh(
        by_channel.index[::-1],
        by_channel[column][::-1],
        color=[AMBER if by_channel.loc[name, "revenue / CAC"] < 1 else BLUE for name in by_channel.index[::-1]],
    )
    for y, v in enumerate(by_channel[column][::-1]):
        ax.text(v * 1.02, y, f"${v:,.0f}", va="center", fontsize=8.5)
    ax.set_xlim(0, by_channel[column].max() * 1.2)
    ax.set_title(
        title + ("" if column == "CPL" else "\n(amber: a customer costs more than the first-year contract)"), fontsize=10
    )
    ax.grid(axis="y", visible=False)
plt.show()

dearest_customer, best_channel = by_channel["CAC"].idxmax(), by_channel["lead to customer"].idxmax()
cpl_position = int(by_channel["CPL"].rank()[dearest_customer])
losing = by_channel.index[by_channel["revenue / CAC"] < 1].tolist()
won_by_channel = pd.crosstab(settled["channel"], settled["won"]).rename(columns={0: "not won", 1: "won"})
channel_test = stats.chi2_independence(won_by_channel)
explain(
    "CPL and CAC",
    why="the cost per lead is what marketing is usually measured on, and it only says how cheap leads are. The customer acquisition cost divides the same spend (plus the sales team's time) by the customers that came out. "
    "A channel can be the cheapest by the first and the dearest by the second.",
    good="a CAC well below what a customer pays in the first year, in every channel that receives budget.",
    bad="budget moved towards the channels with the lowest CPL without looking at what their leads become.",
    here=f"{dearest_customer} is number {cpl_position} of {len(by_channel)} by cost per lead, counting from the cheapest (${by_channel.loc[dearest_customer, 'CPL']:,.0f}), and has the highest CAC (${by_channel.loc[dearest_customer, 'CAC']:,.0f}): "
    f"{by_channel.loc[dearest_customer, 'lead to customer']:.1%} of its leads become customers, against {by_channel.loc[best_channel, 'lead to customer']:.1%} for {best_channel}, whose leads cost "
    f"${by_channel.loc[best_channel, 'CPL']:,.0f} each. "
    f"Over all channels a customer costs ${total_cac:,.0f} to acquire, of which ${sales_cost / by_channel['customers'].sum():,.0f} is the sales team. "
    + (f"In {' and '.join(losing)} a customer costs more than the first-year contract brings in. " if losing else "")
    + f"The chi-square test below confirms that channel and winning are related, and Cramér's V ({channel_test.effect:.2f}) says how strongly.",
    plain="cheap leads are not cheap customers. A channel with some of the cheapest leads has the most expensive customers, because almost none of its leads buy.",
    topics=["CPL (cost per lead)", "CAC (customer acquisition cost)"],
)
channel_test.show(
    "Chi-square test: is winning related to the channel the lead came from?",
    why="before using the channel as an input of a score, and before moving budget between channels, it is worth checking that the differences in the table are more than noise, and how strong the link is.",
    here=f"the share of leads won goes from {by_channel['lead to customer'].min():.1%} to {by_channel['lead to customer'].max():.1%} by channel. With {len(settled):,} leads that is far beyond chance. "
    f"Cramér's V is {channel_test.effect:.2f}: the channel matters, and it is far from explaining who buys on its own.",
    plain="where a lead comes from says something about whether it will buy, but not much on its own.",
)


# %% [markdown]
# ### 10.5 Three questions about time
#
# Three things the team believes about its pipeline, each checked with the test that fits it: larger companies take
# longer to buy, a proposal that drags on is a proposal that is being lost, and a fast first call wins more deals.

# %%
size_order = [band for band in ld.SIZE_BANDS if band != "Unknown"]
cycle_by_size = {
    band: won_deals.loc[won_deals["size_band"] == band, "cycle_days"].to_numpy(dtype=float) for band in size_order
}
cycle_by_size = {band: values for band, values in cycle_by_size.items() if len(values) >= 20}
classic, robust, ranks = (
    groups.anova(cycle_by_size),
    groups.welch_anova(cycle_by_size),
    groups.kruskal_wallis(cycle_by_size),
)
size_test = classic if classic.assumptions_hold else robust
eta, omega = groups.eta_squared(cycle_by_size)
size_medians = pd.Series({band: np.median(values) for band, values in cycle_by_size.items()})
size_test.show(
    "Does the size of the company change the length of the sale? "
    + ("One-way ANOVA" if size_test is classic else "Welch's ANOVA"),
    why="ANOVA compares the mean of a number across more than two groups. Its classic form assumes that every group has the same variance; when that fails, Welch's version weights each group by its own. "
    "Eta squared is the effect size: the share of all the variation in the length of a sale that the size band accounts for.",
    good="a small p-value with an eta squared of some size (6% is medium, 14% is large): the grouping matters for planning.",
    bad="a small p-value with an eta squared near zero (true, and useless), or a classic ANOVA reported when the variances differ.",
    here=(
        "the classic ANOVA's assumptions hold. "
        if size_test is classic
        else f"the groups do not have the same variance ({classic.assumptions[1][2]}), so Welch's ANOVA is used instead of the classic one. "
    )
    + f"The median sale goes from {size_medians.iloc[0]:.0f} days for companies of {size_medians.index[0]} employees to {size_medians.iloc[-1]:.0f} days for {size_medians.index[-1]}. "
    f"Eta squared is {eta:.3f} (omega squared, its less optimistic version, {omega:.3f}): size explains {eta:.0%} of the variation in the length of a sale. "
    f"The Kruskal-Wallis test on ranks, which assumes nothing about the shape of the data, agrees (p {stats.fmt_p(ranks.p)}).",
    plain="bigger companies do take longer to sign, and the difference is worth planning for, though most of the variation between one sale and another has other causes.",
    topics=["eta squared"],
)

# %%
proposals = mature[mature["proposal_at"].notna() & (mature["outcome"] != "Open")].copy()
proposals["days_open"] = (proposals["closed_at"] - proposals["proposal_at"]).dt.days
open_won, open_lost = proposals.loc[proposals["won"] == 1, "days_open"].to_numpy(dtype=float), proposals.loc[
    proposals["won"] == 0, "days_open"
].to_numpy(dtype=float)
linger = stats.mann_whitney(open_lost, open_won)
still_alive = pd.DataFrame({"days since the proposal": [15, 30, 45, 60]})
still_alive["proposals still open"] = [
    int((proposals["days_open"] > d).sum()) for d in still_alive["days since the proposal"]
]
still_alive["share of them that end up won"] = [
    float(proposals.loc[proposals["days_open"] > d, "won"].mean()) for d in still_alive["days since the proposal"]
]
display(
    still_alive.style.format({"proposals still open": "{:,.0f}", "share of them that end up won": "{:.0%}"}).hide(
        axis="index"
    )
)
linger.show(
    "Do lost proposals stay open longer than won ones? Mann-Whitney U test",
    why="days open are skewed (a few proposals drag on for months), so comparing means with a t-test would be driven by the tail. The Mann-Whitney test compares ranks instead. "
    "Its effect size, the rank-biserial r, has a direct reading: take one lost and one won proposal at random; r is the chance that the lost one was open longer, minus the chance that the won one was.",
    good="an r far from zero: how long a proposal has been open says something about how it will end.",
    bad="an r near zero: the age of a proposal is no signal.",
    here=f"won proposals close in a median of {np.median(open_won):.0f} days and lost ones in {np.median(open_lost):.0f}. The rank-biserial r is {linger.effect:+.2f}: in {linger.extra['p_a_greater']:.0%} of pairs the lost proposal "
    f"was the one open longer. For the forecast: of the proposals still open after 30 days, {still_alive.loc[1, 'share of them that end up won']:.0%} end up won; after 60 days, "
    f"{still_alive.loc[3, 'share of them that end up won']:.0%}, against {proposals['won'].mean():.0%} of all proposals.",
    plain="a deal that is going to be won is usually won quickly. The longer a proposal sits, the less it should count in the forecast.",
    topics=["rank-biserial r"],
)

# %%
qualified = mature[mature["first_touch_hours"].notna()].copy()
qualified["fast"] = qualified["first_touch_hours"] <= sim.FAST_HOURS
speed = qualified.groupby("fast").agg(
    leads=("won", "size"), accepted=("sql_at", lambda s: s.notna().mean()), won=("won", "mean"), customers=("won", "sum")
)
speed_test = ex.two_proportions(
    int(speed.loc[False, "customers"]),
    int(speed.loc[False, "leads"]),
    int(speed.loc[True, "customers"]),
    int(speed.loc[True, "leads"]),
)
hour_of = qualified["created_at"].dt.hour
alike = pd.Series(
    {
        "requested a demo": stats.cohen_d(
            qualified.loc[qualified["fast"], "requested_demo"].to_numpy(dtype=float),
            qualified.loc[~qualified["fast"], "requested_demo"].to_numpy(dtype=float),
        ),
        "pricing page views": stats.cohen_d(
            qualified.loc[qualified["fast"], "pricing_page_views"].to_numpy(dtype=float),
            qualified.loc[~qualified["fast"], "pricing_page_views"].to_numpy(dtype=float),
        ),
        "already uses Starter": stats.cohen_d(
            qualified.loc[qualified["fast"], "uses_starter"].to_numpy(dtype=float),
            qualified.loc[~qualified["fast"], "uses_starter"].to_numpy(dtype=float),
        ),
        "company e-mail": stats.cohen_d(
            (qualified.loc[qualified["fast"], "email_type"] == "Company").to_numpy(dtype=float),
            (qualified.loc[~qualified["fast"], "email_type"] == "Company").to_numpy(dtype=float),
        ),
    }
)
office_fast = float(
    qualified.loc[(hour_of >= 8) & (hour_of < 15) & (qualified["created_at"].dt.dayofweek < 5), "fast"].mean()
)
other_fast = float(
    qualified.loc[~((hour_of >= 8) & (hour_of < 15) & (qualified["created_at"].dt.dayofweek < 5)), "fast"].mean()
)
speed_test.assumptions = [
    (
        "at least 10 leads with and without the outcome in each group",
        True,
        f"smallest count is {int(min(speed['customers'].min(), (speed['leads'] - speed['customers']).min())):,}",
    ),
    ("leads are independent", True, "one row per person"),
    (
        "the two groups are comparable (nobody assigned them at random)",
        bool(alike.abs().max() < 0.1),
        f"largest Cohen's d over four signs of a good lead: {alike.abs().max():.2f}",
    ),
]
speed_test.show(
    f"Do leads called within {sim.FAST_HOURS:.0f} working hours win more? Two-proportion z-test",
    why="'speed to lead' is the oldest belief in inside sales. Section 4.5 warned against exactly this kind of comparison, so it comes with a check: which leads got the fast call? "
    "If the team called the best-looking leads first, the comparison would be between good and bad leads, not between fast and slow calls.",
    good="a clear difference, and two groups that looked the same before the call.",
    bad="a difference between groups that were already different: correlation again.",
    here=f"{speed.loc[True, 'leads']:,} qualified leads were called within {sim.FAST_HOURS:.0f} working hours and {speed.loc[False, 'leads']:,} later. Sales accepted {speed.loc[True, 'accepted']:.0%} of the first and "
    f"{speed.loc[False, 'accepted']:.0%} of the second, and {speed.loc[True, 'won']:.1%} against {speed.loc[False, 'won']:.1%} became customers: a relative risk of {speed_test.extra['risk ratio']:.2f}. "
    f"What decided who was called fast was the clock: {office_fast:.0%} of leads that arrived on a working day between 8 and 15 h got a fast call, and {other_fast:.0%} of the rest. On four signs of a good lead "
    f"the two groups are the same (largest Cohen's d {alike.abs().max():.2f}). It is not a randomised experiment, but the hour of arrival behaves like a lottery, so the difference can be read as the effect of speed. "
    f"The team manages a fast call for {qualified['fast'].mean():.0%} of qualified leads. Which ones get it is, today, an accident of the clock.",
    plain="leads that are called quickly buy more often, and here that is not because the good ones were called first. The team can only call some leads quickly, so the question is which.",
)


# %% [markdown]
# ## 11 · Lead scoring: which leads become customers
#
# A lead score is a number given to every lead the minute it is created, from what is known at that minute. Its job
# is to order the day's leads so the team's limited fast calls go where they count.
#
# ### 11.1 The label, the split and the columns
#
# The label is "became a customer". The split follows the calendar, because the score will always be used on
# leads newer than the ones it learned from.

# %%
chapter("11 · Lead scoring: which leads become customers")
lead_folds = (
    leads.groupby("fold")
    .agg(
        leads=("won", "size"),
        first=("created_at", "min"),
        last=("created_at", "max"),
        customers=("won", "sum"),
        rate=("won", "mean"),
    )
    .reindex(["train", "validation", "test", "too young"])
)
lead_folds["first"], lead_folds["last"] = lead_folds["first"].dt.strftime("%Y-%m-%d"), lead_folds["last"].dt.strftime(
    "%Y-%m-%d"
)
lead_folds["used for"] = [
    "fitting the scores",
    "choosing between them",
    "the final numbers and the replay of chapter 12",
    "not labelled yet: the leads to score today",
]
display(lead_folds.style.format({"leads": "{:,.0f}", "customers": "{:,.0f}", "rate": "{:.1%}"}))
XL, XL_linear, won_all = ld.features(leads), ld.features_linear(leads), leads["won"].to_numpy()
l_train, l_valid, l_test = (
    (leads["fold"] == "train").to_numpy(),
    (leads["fold"] == "validation").to_numpy(),
    (leads["fold"] == "test").to_numpy(),
)
meetings_auc = roc_auc_score(won_all[l_valid], leads.loc[l_valid, "meetings"])
explain(
    "A split in time, and columns from the future",
    why="shuffling the leads before splitting would let the model learn from leads created after the ones it is tested on, which never happens in use. And the CRM is full of columns that only exist "
    "because the lead moved forward: the number of meetings, the amount of the proposal, the reason it was lost.",
    good="train on the past, test on what came after, and use only what the web form and the tracking know at the moment the lead is created.",
    bad="a score with a wonderful AUC that uses the number of meetings held: a lead with three meetings is a good lead, and the score is no longer needed by then.",
    here=f"{lead_folds.loc['train', 'leads']:,} leads of 2025 to fit, {lead_folds.loc['validation', 'leads']:,} of January to April 2026 to choose, and {lead_folds.loc['test', 'leads']:,} from May to {lead_folds.loc['test', 'last']} to report. "
    f"The share that becomes a customer is steady ({lead_folds.loc['train', 'rate']:.1%}, {lead_folds.loc['validation', 'rate']:.1%}, {lead_folds.loc['test', 'rate']:.1%}); the {lead_folds.loc['too young', 'leads']:,} newest leads "
    f"show {lead_folds.loc['too young', 'rate']:.1%} only because they are not finished. The column 'meetings' alone has an AUC of {meetings_auc:.2f} on validation and is not used, along with the other "
    f"{len(ld.AFTER_CONTACT) - 1} columns filled in after the first contact. That leaves {len(ld.FEATURES)} inputs.",
    plain="the score learns from last year's leads and is examined on this year's. It may only look at what is known when a lead walks in.",
)

# %% [markdown]
# ### 11.2 Three scores
#
# - **The whiteboard.** The points rule the team uses when it scores at all: points for a demo request, a senior
#   title, a large company, having met at an event. It is the benchmark: a score built from opinion.
# - **Logistic regression**, with company size in bands, because section 11.4 shows its relation with winning is
#   a hump and a line cannot follow a hump.
# - **Gradient-boosted trees** (LightGBM) on the raw columns.

# %%
guide(pd.DataFrame({"the whiteboard gives": list(ld.POINTS), "points": list(ld.POINTS.values())}))
lead_models = {
    "Logistic regression": ld.logistic().fit(XL_linear[l_train], won_all[l_train]),
    "LightGBM": ld.boosted().fit(XL[l_train], won_all[l_train]),
}
lead_scores = {
    "Whiteboard points": ld.points(leads),
    "Logistic regression": lead_models["Logistic regression"].predict_proba(XL_linear)[:, 1],
    "LightGBM": lead_models["LightGBM"].predict_proba(XL)[:, 1],
}


def captured(y: np.ndarray, score: np.ndarray, share: float) -> float:
    """Share of all customers found in the top `share` of a ranking."""
    curve = up.gain_curve(y, score)
    return float(curve["gain"].iloc[int(share * len(curve)) - 1])


score_rows = []
for name, score in lead_scores.items():
    for fold_name, rows in (("validation", l_valid), ("test", l_test)):
        score_rows.append({"score": name, "set": fold_name, "AUC": roc_auc_score(won_all[rows], score[rows]), "average precision": average_precision_score(won_all[rows], score[rows]),
                           "customers in the top 20%": captured(won_all[rows], score[rows], 0.2), "customers in the top 40%": captured(won_all[rows], score[rows], 0.4)})  # fmt: skip
score_table = pd.DataFrame(score_rows).set_index(["score", "set"])
display(
    score_table.style.format(
        {
            "AUC": "{:.3f}",
            "average precision": "{:.3f}",
            "customers in the top 20%": "{:.0%}",
            "customers in the top 40%": "{:.0%}",
        }
    )
)


def auc_duel(rows: np.ndarray, a: str, b: str) -> stats.Result:
    """DeLong's test of score `a` against score `b` on the same leads."""
    d = compare.delong(won_all[rows], lead_scores[a][rows], lead_scores[b][rows])
    gap = d["auc_a"] - d["auc_b"]
    return stats.Result(
        "DeLong test for two AUCs on the same leads", d["statistic"], d["p"], "difference in AUC", gap, "negligible" if abs(gap) < 0.005 else "small" if abs(gap) < 0.02 else "medium" if abs(gap) < 0.05 else "large",
        ci=(gap - 1.96 * d["se"], gap + 1.96 * d["se"]),
        assumptions=[("both scores computed for the same leads", True, f"{int(rows.sum()):,} leads"), ("enough customers and non-customers for a normal approximation", True, f"{int(won_all[rows].sum()):,} customers")],
        extra={"auc_a": d["auc_a"], "auc_b": d["auc_b"]},
    )  # fmt: skip


trees_vs_line, line_vs_board = auc_duel(l_valid, "LightGBM", "Logistic regression"), auc_duel(
    l_valid, "Logistic regression", "Whiteboard points"
)
LEAD_SCORE = (
    "LightGBM" if trees_vs_line.p < 0.05 and trees_vs_line.effect > 0 else "Logistic regression"
)  # the simpler model unless the other is proven better
trees_vs_line.show(
    "LightGBM against logistic regression on the validation months",
    why="the same question as in chapter 7, with the same rule: the more complex model has to prove it is better on leads it has not seen.",
    good="a difference with an interval that excludes zero.",
    bad="a difference smaller than its own uncertainty: then the model that can be read line by line is kept.",
    here=f"AUC {trees_vs_line.extra['auc_a']:.3f} for the trees and {trees_vs_line.extra['auc_b']:.3f} for the logistic regression. "
    + (
        "The trees are better by more than chance and are kept."
        if LEAD_SCORE == "LightGBM"
        else "The interval of the difference includes zero: with company size given as bands, the line has nothing left to learn from the trees. The logistic regression is kept. "
        "It can be printed as a table of multipliers, and sales can check it against what they know."
    )
    + f" Against the whiteboard, on the same months, the logistic regression is ahead by {line_vs_board.effect:+.3f} of AUC (interval {line_vs_board.ci[0]:+.3f} to {line_vs_board.ci[1]:+.3f}).",
    plain=(
        "the complicated model is no better than the simple one here, so the simple one wins."
        if LEAD_SCORE == "Logistic regression"
        else "the complicated model is better here, so it is kept."
    ),
)
lead_score = lead_scores[LEAD_SCORE]

# %% [markdown]
# ### 11.3 The chosen score on the test months

# %%
final_duel = auc_duel(l_test, LEAD_SCORE, "Whiteboard points")
lead_reliability = cal.reliability(won_all[l_test], lead_score[l_test], bins=10)
lead_ece = cal.ece(won_all[l_test], lead_score[l_test])
lead_gain = {name: up.gain_curve(won_all[l_test], score[l_test]) for name, score in lead_scores.items()}
size_view = leads[l_train | l_valid].groupby("size_band", observed=True)["won"].agg(["mean", "size"]).reindex(ld.SIZE_BANDS)
board_size_points = {
    "1-9": 0,
    "10-19": 0,
    "20-49": 0,
    "50-199": ld.POINTS["50 to 199 employees"],
    "200-999": ld.POINTS["200 employees or more"],
    "1,000+": ld.POINTS["200 employees or more"],
    "Unknown": 0,
}

fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.7), gridspec_kw={"wspace": 0.36, "width_ratios": [1, 1, 1.3]})
ax = axes[0]
ax.plot([0, 1], [0, 1], color=GREY, lw=0.9, ls=":", label="order of arrival")
for name, colour in (("Whiteboard points", AMBER), ("Logistic regression", BLUE), ("LightGBM", ORANGE)):
    ax.plot(
        lead_gain[name]["share"], lead_gain[name]["gain"], color=colour, lw=1.9 if name == LEAD_SCORE else 1.2, label=name
    )
ax.xaxis.set_major_formatter(pct_axis)
ax.yaxis.set_major_formatter(pct_axis)
ax.set_xlabel("leads, best score first")
ax.set_ylabel("share of all customers found")
ax.set_title("Gain curve, test months")
ax.legend(fontsize=8, loc="lower right")
ax = axes[1]
top_rate = max(lead_reliability["predicted"].max(), lead_reliability["observed"].max()) * 1.1
ax.plot([0, top_rate], [0, top_rate], color=GREY, lw=0.9, ls=":")
ax.plot(lead_reliability["predicted"], lead_reliability["observed"], color=BLUE, marker="o", ms=5)
ax.xaxis.set_major_formatter(pct_axis)
ax.yaxis.set_major_formatter(pct_axis)
ax.set_xlabel("predicted chance of becoming a customer")
ax.set_ylabel("share that became customers")
ax.set_title(f"Calibration of the {LEAD_SCORE.lower()}")
ax = axes[2]
ax.bar(range(len(size_view)), size_view["mean"], color=[GREY if band == "Unknown" else BLUE for band in size_view.index])
for x, band in enumerate(size_view.index):
    ax.text(
        x,
        size_view.loc[band, "mean"] + 0.004,
        f"{board_size_points[band]:+d} pts" if board_size_points[band] else "0 pts",
        ha="center",
        fontsize=8.5,
        color=INK,
    )
ax.set_xticks(range(len(size_view)), size_view.index, fontsize=8.5, rotation=30, ha="right")
ax.set_ylim(0, size_view["mean"].max() * 1.18)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("employees of the lead's company")
ax.set_ylabel("share of leads that became customers")
ax.set_title("Company size: what happens,\nand the whiteboard's points above each bar", fontsize=10)
ax.grid(axis="x", visible=False)
plt.show()

chosen_on_test, board_on_test = score_table.loc[(LEAD_SCORE, "test")], score_table.loc[("Whiteboard points", "test")]
best_band, big_band = size_view.drop(index="Unknown")["mean"].idxmax(), "1,000+"
final_duel.show(
    f"Lead scoring: the {LEAD_SCORE.lower()} against the whiteboard on the test months",
    why="a lead score earns its place if it orders future leads better than what the team already does. The whiteboard is not a straw man: it has an AUC well above 0.5, because the people who wrote it know their customers. "
    "The comparison is made once, on months neither score has seen.",
    good="a higher AUC with an interval of the difference that excludes zero, more customers in the top of the ranking, and probabilities that can be trusted as probabilities.",
    bad="a score that only matches the rule of thumb, or one whose 30% means 15%.",
    here=f"AUC {chosen_on_test['AUC']:.3f} against {board_on_test['AUC']:.3f}. The top 20% of the score's ranking holds {chosen_on_test['customers in the top 20%']:.0%} of the customers; the whiteboard's, "
    f"{board_on_test['customers in the top 20%']:.0%}. The score is calibrated (average gap between predicted and observed: {lead_ece:.3f}), which chapter 12 needs because it multiplies the score by dollars. "
    f"The third panel shows the whiteboard's main mistake: it gives the most points to the largest companies, and the leads that become customers most often are those of {best_band} employees "
    f"({size_view.loc[best_band, 'mean']:.1%}); with {big_band} it is {size_view.loc[big_band, 'mean']:.1%}. The plan suits mid-sized firms. Opinion said bigger is better.",
    plain="the score finds more future customers at the top of the list than the team's own points do, mostly because the team's points over-reward big companies, which rarely buy this plan.",
    topics=["lead scoring"],
)

# %% [markdown]
# ### 11.4 What the score says, in multipliers
#
# A logistic regression can be read. Each input multiplies the odds of becoming a customer by a fixed factor, and
# the table of factors is something the sales team can argue with.

# %%
line_model = lead_models["Logistic regression"]
factor = pd.Series(
    np.exp(line_model[-1].coef_[0]), index=[name.split("__", 1)[1] for name in line_model[0].get_feature_names_out()]
)
readable = {
    "requested_demo": "asked for a demo (per standard deviation)", "pricing_page_views": "pricing page views (per standard deviation)", "pages_viewed": "pages viewed (per standard deviation)",
    "uses_starter": "already uses Starter (per standard deviation)",
}  # fmt: skip
factor.index = [
    readable.get(
        name,
        name.replace("channel_", "channel: ")
        .replace("job_level_", "title: ")
        .replace("email_type_", "e-mail: ")
        .replace("current_tool_", "uses today: ")
        .replace("size_band_", "employees: ")
        .replace("region_", "region: "),
    )
    for name in factor.index
]
strongest = pd.concat([factor.sort_values(ascending=False).head(7), factor.sort_values().head(7).iloc[::-1]])

fig, ax = plt.subplots(figsize=(8.6, 4.4))
bar_y = np.arange(len(strongest))[::-1]
ax.barh(bar_y, strongest - 1, left=1, color=[GREEN if v > 1 else AMBER for v in strongest])
for y, v in zip(bar_y, strongest):
    ax.text(v + (0.03 if v > 1 else -0.03), y, f"x{v:.2f}", va="center", ha="left" if v > 1 else "right", fontsize=8.5)
ax.axvline(1, color=INK, lw=0.9)
ax.set_yticks(bar_y, strongest.index, fontsize=8.5)
ax.set_xlim(strongest.min() - 0.35, strongest.max() + 0.35)
ax.set_xlabel("multiplier of the odds of becoming a customer (1 = no change)")
ax.set_title("The fourteen strongest inputs of the lead score")
ax.grid(axis="y", visible=False)
plt.show()

explain(
    "Reading the score",
    why="a score the sales team does not believe is a score the sales team does not follow. Showing what moves it, in terms they use, is part of making it work. It is also a check: an input with a multiplier "
    "nobody can explain is usually a data problem.",
    good="multipliers that match what experienced salespeople say, plus one or two that surprise them and hold up.",
    bad="a strong input that turns out to be recorded after the sale, or a model nobody can open.",
    here=f"the strongest push up is '{strongest.index[0]}' (odds x{strongest.iloc[0]:.2f}), followed by '{strongest.index[1]}' (x{strongest.iloc[1]:.2f}) and '{strongest.index[2]}' (x{strongest.iloc[2]:.2f}). "
    f"The strongest push down is '{strongest.index[-1]}' (x{strongest.iloc[-1]:.2f}), then '{strongest.index[-2]}' (x{strongest.iloc[-2]:.2f}). "
    "Numeric inputs were standardised, so their multiplier is per standard deviation and they can be compared with each other; categories are compared with the average lead.",
    plain="the score likes a demo request, a decision-maker and a partner's introduction, and distrusts students, free e-mail addresses and leads from social ads. Nothing in it is a mystery.",
)


# %% [markdown]
# ## 12 · Who to call first
#
# Section 10.5 found that a qualified lead called within four working hours is accepted by sales far more often,
# and that the team manages a fast call for about four leads in ten. Today, which leads get it depends on the hour
# they arrive. This chapter asks what the same calls would produce if they went to the best-scored leads of each
# day.
#
# No real team can answer that from its own history: each lead was called once, fast or late, and what would have
# happened the other way is not in the CRM. The simulator knows the chance of winning every lead both ways, so the
# test months can be replayed under any calling order, with the same leads and the same number of fast calls.

# %%
chapter("12 · Who to call first")
band_amount = (
    leads[(l_train | l_valid) & leads["amount"].notna().to_numpy()].groupby("size_band", observed=True)["amount"].median()
)  # what a contract is worth, by company size, from past proposals
expected_amount = (
    leads["size_band"].map(band_amount).astype(float).fillna(leads.loc[l_train | l_valid, "amount"].median()).to_numpy()
)
to_call = l_test & truth_l["qualified"].to_numpy()  # the test months' leads that marketing passed to sales
call_day = leads["created_at"].dt.floor("D").to_numpy()[to_call]
win_if_fast, contract = truth_l["win_if_qualified"].to_numpy()[to_call], truth_l["amount"].to_numpy()[to_call]
arrival_order = (
    -(leads["created_at"] - leads["created_at"].dt.floor("D")).dt.total_seconds().to_numpy()[to_call]
)  # earlier in the day = called first
ARRIVAL, BOARD, BY_SCORE, BY_VALUE, PERFECT = (
    "Order of arrival (today)",
    "Whiteboard points",
    f"Lead score ({LEAD_SCORE.lower()})",
    "Lead score x expected contract",
    "Perfect knowledge (simulator)",
)
call_orders = {
    ARRIVAL: arrival_order,
    BOARD: lead_scores["Whiteboard points"][to_call],
    BY_SCORE: lead_score[to_call],
    BY_VALUE: (lead_score * expected_amount)[to_call],
    PERFECT: win_if_fast * contract,
}
replays = {name: ld.replay(call_day, order, win_if_fast, contract, seed=SEED) for name, order in call_orders.items()}
window_days = int((leads.loc[l_test, "created_at"].max() - leads.loc[l_test, "created_at"].min()).days) + 1
per_year = 365 / window_days
queue = pd.DataFrame(
    {
        "fast calls": {name: r["fast_calls"] for name, r in replays.items()},
        "expected customers": {name: r["wins"] for name, r in replays.items()},
        "expected first-year revenue": {name: r["revenue"] for name, r in replays.items()},
    }
)
queue["revenue against today"] = queue["expected first-year revenue"] - queue.loc[ARRIVAL, "expected first-year revenue"]
queue["against today, per year"] = queue["revenue against today"] * per_year
queue["share of the possible gain"] = queue["revenue against today"] / queue.loc[PERFECT, "revenue against today"]
display(
    queue.style.format({"fast calls": "{:,.0f}", "expected customers": "{:,.1f}", "expected first-year revenue": "${:,.0f}", "revenue against today": "${:+,.0f}", "against today, per year": "${:+,.0f}",
                        "share of the possible gain": "{:.0%}"}).set_caption(f"{int(to_call.sum()):,} qualified leads created in {window_days} days; every order makes the same number of fast calls.")
)  # fmt: skip


def daily_revenue(name: str) -> np.ndarray:
    """Expected revenue of each day's leads under one calling order."""
    chance = np.where(replays[name]["fast"], 1.0, sim.SLOW_FACTOR) * win_if_fast
    return pd.Series(chance * contract).groupby(call_day).sum().to_numpy()


by_day = {name: daily_revenue(name) for name in call_orders}
signed_rank = rep.wilcoxon_signed(by_day[BY_VALUE], by_day[ARRIVAL])
order_test = (
    signed_rank if signed_rank.assumptions_hold else rep.sign_test(by_day[BY_VALUE], by_day[ARRIVAL])
)  # the sign test needs no symmetry
days_better = float(np.mean(by_day[BY_VALUE] > by_day[ARRIVAL]))
capacities = np.round(np.arange(0.1, 1.01, 0.1), 1)
by_capacity = pd.DataFrame(
    {
        name: [ld.replay(call_day, order, win_if_fast, contract, capacity=c, seed=SEED)["revenue"] for c in capacities]
        for name, order in call_orders.items()
    },
    index=capacities,
)

fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.7), gridspec_kw={"wspace": 0.42, "width_ratios": [1, 1.1]})
ax = axes[0]
names_q = list(call_orders)
bar_y = np.arange(len(names_q))[::-1]
ax.barh(bar_y, queue.loc[names_q, "against today, per year"] / 1e3, color=[GREY, AMBER, BLUE, GREEN, GREY])
for y, name in zip(bar_y, names_q):
    ax.text(
        max(queue.loc[name, "against today, per year"], 0) / 1e3 + 25,
        y,
        "today" if name == ARRIVAL else f"+${queue.loc[name, 'against today, per year'] / 1e3:,.0f}k",
        va="center",
        fontsize=8.5,
    )
ax.set_yticks(bar_y, [name.replace(" (", "\n(") for name in names_q], fontsize=8.5)
ax.set_xlim(0, queue["against today, per year"].max() / 1e3 * 1.25)
ax.set_xlabel("expected first-year revenue against today's order, $ thousand per year")
ax.set_title("The same calls, in a different order", fontsize=10)
ax.grid(axis="y", visible=False)
ax = axes[1]
for name, colour, style in ((ARRIVAL, GREY, "-"), (BOARD, AMBER, "-"), (BY_VALUE, GREEN, "-"), (PERFECT, INK, "--")):
    ax.plot(by_capacity.index, by_capacity[name] / 1e6, color=colour, lw=1.6, ls=style, label=name)
ax.axvline(sim.FAST_SHARE, color=INK, lw=0.8, ls=":")
ax.text(sim.FAST_SHARE - 0.015, by_capacity.to_numpy().max() / 1e6, "today's\ncapacity", fontsize=8.5, va="top", ha="right")
ax.xaxis.set_major_formatter(pct_axis)
ax.set_xlabel("share of qualified leads the team can call fast")
ax.set_ylabel(f"expected revenue of the {window_days} days, $ million")
ax.set_title("The scarcer the fast calls, the more their order matters", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
plt.show()

gain_now = by_capacity.loc[round(sim.FAST_SHARE, 1), BY_VALUE] - by_capacity.loc[round(sim.FAST_SHARE, 1), ARRIVAL]
equal_to = float(
    np.interp(
        by_capacity.loc[round(sim.FAST_SHARE, 1), BY_VALUE], by_capacity[ARRIVAL].to_numpy(), by_capacity.index.to_numpy()
    )
)
order_test.show(
    "Calling by score x contract against calling in order of arrival: "
    + ("Wilcoxon signed-rank test" if order_test is signed_rank else "sign test")
    + " over days",
    why="the two orders are compared on the same days with the same leads, so the comparison is paired: for each day, expected revenue one way minus the other. "
    "The Wilcoxon signed-rank test asks whether those daily differences are centred on zero; it assumes they are roughly symmetric. When they are not, the sign test is used: it only counts on how many days each order was ahead.",
    good="almost every day better under the new order, and a gain that is large next to what the change costs (it costs a sort).",
    bad="a gain made by a few lucky days, or one that needs more fast calls than the team has.",
    here=(
        ""
        if order_test is signed_rank
        else f"the daily differences are skewed ({signed_rank.assumptions[0][2]}: a few days with a very large contract), so the sign test replaces the Wilcoxon test. "
    )
    + f"The new order is ahead on {days_better:.0%} of the days. Over {window_days} days and {int(to_call.sum()):,} qualified leads, with the same {queue.loc[ARRIVAL, 'fast calls']:,.0f} fast calls: order of arrival gives {queue.loc[ARRIVAL, 'expected customers']:.0f} expected customers and "
    f"{usd(queue.loc[ARRIVAL, 'expected first-year revenue'])} of first-year revenue. Calling by lead score gives {queue.loc[BY_SCORE, 'expected customers']:.0f} customers; calling by score x expected contract gives "
    f"{queue.loc[BY_VALUE, 'expected customers']:.0f} customers and {usd(queue.loc[BY_VALUE, 'expected first-year revenue'])}, {usd(queue.loc[BY_VALUE, 'revenue against today'])} more "
    f"({queue.loc[BY_VALUE, 'revenue against today'] / queue.loc[ARRIVAL, 'expected first-year revenue']:+.0%}), or about {usd(round(queue.loc[BY_VALUE, 'against today, per year'], -4))} a year. That is "
    f"{queue.loc[BY_VALUE, 'share of the possible gain']:.0%} of what perfect knowledge would add. The whiteboard gets {queue.loc[BOARD, 'share of the possible gain']:.0%}: it ranks leads worse, "
    f"but it favours large companies, and large companies sign large contracts. To get the same revenue while still calling in order of arrival, the team would need to make {equal_to:.0%} of its calls fast instead of "
    f"{sim.FAST_SHARE:.0%}.",
    plain=f"nobody is asked to work more. The same fast calls, given each morning to the leads most likely to buy and worth the most, bring in about {usd(round(queue.loc[BY_VALUE, 'against today, per year'], -4))} more a year.",
)
explain(
    "What the replay assumes",
    why="a result that only a simulator can produce has to say what it rests on, and how a real team would check it.",
    good="the assumption is stated and there is a way to test it with real leads.",
    bad="presenting a replay as if it were a measurement.",
    here=f"in the simulator a late call makes every lead {1 - sim.SLOW_FACTOR:.0%} less likely to be accepted, whatever the lead. Under that rule, the fast calls are worth most on the leads most likely to buy, "
    "so a score of who buys is the right order. If speed mattered more for some leads than for others (a lead comparing three vendors today, against one planning for next year), the right order would be by the "
    "effect of the fast call on each lead: an uplift model, as in chapter 8, with 'called fast' in the place of 'contacted'. A real team would test the new order the way the campaign was tested: "
    "for a month, sort the call list by score on random days and by arrival on the others, and compare the customers won.",
    plain="the simulator says every lead cools down equally fast. If some cool down faster than others, the list should put those first, and only an experiment with real calls can tell.",
)


# %% [markdown]
# ## 13 · Deployment: money, risks and what to watch
#
# ### 13.1 What the two changes are worth

# %%
chapter("13 · Deployment: money, risks and what to watch")
daily_gain = by_day[BY_VALUE] - by_day[ARRIVAL]
gain_lo, gain_hi, _ = stats.bootstrap_ci(
    lambda d: d.sum(), daily_gain, n_boot=2000, seed=SEED
)  # resampling days: which days the leads arrive on is the luck here
worth = pd.DataFrame(
    [
        {"change": "Campaign: contact the accounts the uplift model says pay for the contact", "instead of": TODAY[0].lower() + TODAY[1:], "measured on": f"{int(is_test.sum()):,} test accounts of a randomised experiment",
         "gain": profit_gain, "low": profit_gain_lo, "high": profit_gain_hi, "unit": f"profit per campaign on {N_BASE:,} accounts"},
        {"change": "Pipeline: give the fast calls to the best score x expected contract", "instead of": "order of arrival", "measured on": f"a replay of {window_days} days of leads (simulator)",
         "gain": daily_gain.sum() * per_year, "low": gain_lo * per_year, "high": gain_hi * per_year, "unit": "first-year contract value per year"},
    ]
)  # fmt: skip
display(worth.style.format({"gain": "${:,.0f}", "low": "${:,.0f}", "high": "${:,.0f}"}).hide(axis="index"))
explain(
    "Two gains, two kinds of evidence",
    why="a recommendation should come with its size, its uncertainty and the kind of evidence behind it. The two halves of this project do not stand on the same ground, and the summary should not pretend they do.",
    good="each number says what it was measured on and what could make it wrong.",
    bad="adding the two into one headline figure.",
    here=f"the campaign gain, {usd(profit_gain)} per campaign (95% interval {usd(profit_gain_lo)} to {usd(profit_gain_hi)}), is profit, and it comes from a randomised experiment read on accounts no model had seen: "
    f"a real team would have exactly this evidence. The pipeline gain, {usd(daily_gain.sum() * per_year)} a year ({usd(gain_lo * per_year)} to {usd(gain_hi * per_year)}), is contract value, not profit, and it comes from a replay "
    "that needs the simulator's knowledge of what a late call costs. It says the change is worth testing with real calls. The first is a result. The second is a well-founded bet.",
    plain="the campaign number has been proven in a fair test. The sales number is a careful estimate that still has to be proven the same way.",
)

# %% [markdown]
# ### 13.2 Who gets the next campaign
#
# The rule applied to all 200,000 accounts, next to today's. The models were fitted on the training accounts only.

# %%
rule_now, rule_new = policies[TODAY], policies[RECOMMENDED]
who = pd.DataFrame(
    {
        "accounts": accounts.groupby("segment").size(),
        "contacted today": pd.Series(rule_now).groupby(accounts["segment"].to_numpy()).mean(),
        "contacted by the new rule": pd.Series(rule_new).groupby(accounts["segment"].to_numpy()).mean(),
        "true effect of the campaign (simulator)": true_by_segment,
    }
).reindex(SEGMENTS)
both, only_old, only_new = (
    float((rule_now & rule_new).mean()),
    float((rule_now & ~rule_new).mean()),
    float((~rule_now & rule_new).mean()),
)
dropped = accounts[rule_now & ~rule_new]
added = accounts[~rule_now & rule_new]
kept, untouched = accounts[rule_now & rule_new], accounts[~rule_now & ~rule_new]
suppressed = float(rule_new[accounts["support_tickets_90d"].to_numpy() >= sim.FRUSTRATED_TICKETS].mean())

fig, ax = plt.subplots(figsize=(8.2, 3.4))
bar_x = np.arange(len(SEGMENTS))
ax.bar(bar_x - 0.2, who["contacted today"], 0.38, color=ORANGE, label=TODAY)
ax.bar(bar_x + 0.2, who["contacted by the new rule"], 0.38, color=GREEN, label="New rule: expected profit above zero")
for x, name in enumerate(SEGMENTS):
    ax.text(
        x - 0.2,
        who.loc[name, "contacted today"] + 0.012,
        f"{who.loc[name, 'contacted today']:.0%}",
        ha="center",
        fontsize=8.5,
    )
    ax.text(
        x + 0.2,
        who.loc[name, "contacted by the new rule"] + 0.012,
        f"{who.loc[name, 'contacted by the new rule']:.0%}",
        ha="center",
        fontsize=8.5,
    )
ax.set_xticks(bar_x, SEGMENTS)
ax.set_ylim(0, max(who["contacted today"].max(), who["contacted by the new rule"].max()) * 1.2)
ax.yaxis.set_major_formatter(pct_axis)
ax.set_ylabel("share of the segment contacted")
ax.set_title("The same campaign, sent to different accounts")
ax.legend(fontsize=8.5)
ax.grid(axis="x", visible=False)
plt.show()

explain(
    "What changes for the accounts",
    why="a rule is easier to accept, and easier to challenge, when people can see who it adds and who it drops.",
    good="the accounts that leave the list are ones the team can recognise as 'were going to upgrade anyway', and the ones that enter are recognisable too.",
    bad="a list nobody can describe.",
    here=f"today's list and the new one share {both:.0%} of all accounts ({kept['tried_pro_feature'].mean():.0%} of them tried a Pro feature: any ranking finds those). {only_old:.0%} are dropped: their plans are "
    f"{dropped['plan_fill'].median():.0%} full at the median and {dropped['upgraded'][dropped['treated'] == 0].mean():.0%} of those in the control group upgraded without being asked. {only_new:.0%} are added. "
    f"Today's list never reaches them because they rarely upgrade alone ({added['upgraded'][added['treated'] == 0].mean():.1%} in the control group): their plans are {added['plan_fill'].median():.0%} full, "
    f"{added['tried_pro_feature'].mean():.0%} tried a Pro feature (against {untouched['tried_pro_feature'].mean():.0%} of the accounts neither list takes) and {(added['segment'] == 'Onboarding').mean():.0%} are in Onboarding "
    f"(against {(untouched['segment'] == 'Onboarding').mean():.0%}). By segment, Expanding goes from {who.loc['Expanding', 'contacted today']:.0%} contacted to {who.loc['Expanding', 'contacted by the new rule']:.0%}, "
    f"and Onboarding from {who.loc['Onboarding', 'contacted today']:.0%} to {who.loc['Onboarding', 'contacted by the new rule']:.0%}. Of the accounts with three or more support tickets, the new rule contacts {suppressed:.1%}.",
    plain="the new list drops the customers who have outgrown their plan and adds customers who are halfway there: plans half full, some curiosity about Pro, often new. "
    "And it leaves alone the customers who are waiting on a support problem.",
)

# %% [markdown]
# ### 13.3 What can go wrong, and what is watched

# %%
risks = pd.DataFrame(
    [
        (
            "The effect of the campaign changes (new offer, new season, new customers)",
            "the measured effect per tenth of the ranking drifts away from the estimated one (the chart of section 8.5)",
            "every campaign keeps a random control group inside the list; the model is refitted on the latest campaign",
        ),
        (
            "The model only ever sees the accounts it chose",
            "nothing: this failure is silent",
            "every campaign contacts a small random sample of the accounts the rule left out",
        ),
        (
            "Accounts that are put off by contact",
            "upgrades below the control group's among accounts with open tickets or many recent contacts",
            "a fixed rule on top of the model: no campaign to accounts with three or more open tickets",
        ),
        (
            "Prices change (cost of a contact, size of the offer)",
            "the finance team's figures differ from those of chapter 9",
            "the cut-off is recomputed from the same model (the table of section 9.5); no refit needed",
        ),
        (
            "The reports go back to attributed numbers",
            "CPA and ROAS quoted without a control group",
            "the campaign report shows cost per incremental response and incremental ROAS first",
        ),
        (
            "The lead score feeds on its own choices",
            "leads called first win more, so the score looks more accurate every time it is retrained",
            "one day in ten the list is called in order of arrival; that day's leads are the clean test set",
        ),
        (
            "The lead score ages",
            "AUC and calibration on cohorts that have matured; the mix of channels and company sizes",
            f"checked monthly, on leads at least {sim.MATURITY_DAYS} days old; refit when the AUC falls below the whiteboard's",
        ),
        (
            "Recent months read as a collapse",
            "any chart of win rate that includes leads younger than the sales cycle",
            "dashboards show immature cohorts as 'in progress'",
        ),
        (
            "The export breaks again",
            "duplicated accounts or leads, new spellings of a channel, impossible dates",
            "the checks of chapters 3 and 10 run before every scoring; the tests at the end of this notebook are the template",
        ),
    ],
    columns=["risk", "what would show it", "what is done about it"],
)
guide(risks)
explain(
    "A targeted campaign stops being an experiment unless it is kept one",
    why="this project was possible because one campaign left accounts out at random. Once the campaign goes only to the accounts a model chooses, that is gone: there is nobody left to compare with, "
    "and nothing to learn from about the accounts that were not chosen. The same happens to a lead score that decides which leads get the best treatment.",
    good="a small, permanent, random slice in both directions: some chosen accounts are not contacted, some unchosen ones are.",
    bad="the model is put in production, the control group is dropped 'to stop losing sales', and a year later nobody can say whether the campaign still works.",
    here=f"the control slice has a price that can be computed. Holding out 10% of the {value.loc[RECOMMENDED, 'accounts contacted']:,.0f} accounts the rule selects gives up about "
    f"{usd(0.10 * value.loc[RECOMMENDED, 'profit'])} of profit per campaign, {0.10 * value.loc[RECOMMENDED, 'profit'] / profit_gain:.0%} of what the new rule adds. It buys the only measurement that says whether the "
    "other 90% is still earning it.",
    plain="always leave a few customers out on purpose, and always contact a few the model did not pick. It costs a little and it is the only way to keep knowing whether any of this works.",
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
new_row, old_row = value.loc[RECOMMENDED], value.loc[TODAY]
decisions = [
    f"**Send the next campaign to the accounts where it pays, not to the accounts most likely to upgrade.** The rule: contact an account if (chance of upgrading if contacted x {usd(cp.MARGIN_OFFER)}) minus "
    f"(chance of upgrading alone x {usd(cp.MARGIN_ALONE)}) is above the {usd(cp.COST)} a contact costs, with both chances from the {UPLIFT}. On {int(is_test.sum()):,} accounts no model had seen, scaled to the base of "
    f"{N_BASE:,}, it contacts {new_row['accounts contacted']:,.0f} accounts and makes {usd(new_row['profit'])}; today's list contacts {old_row['accounts contacted']:,.0f} and makes {usd(old_row['profit'])}. "
    f"The difference is {usd(profit_gain)} per campaign (95% interval {usd(profit_gain_lo)} to {usd(profit_gain_hi)}).",
    f"**Stop treating the Expanding segment as the campaign's best audience.** It has the highest response ({per_segment.loc['Expanding', 'rate treated']:.1%} of contacted accounts upgrade) and the campaign barely moves it: "
    f"{per_segment.loc['Expanding', 'rate control']:.1%} upgrade without being asked (odds ratio {per_segment.loc['Expanding', 'odds ratio']:.2f}, interval {per_segment.loc['Expanding', 'OR low']:.2f} to "
    f"{per_segment.loc['Expanding', 'OR high']:.2f}). Under the new rule {who.loc['Expanding', 'contacted by the new rule']:.0%} of it is contacted instead of {who.loc['Expanding', 'contacted today']:.0%}.",
    f"**Do not send a sales campaign to accounts with three or more recent support tickets.** For those {along_cuts.loc['3 or more support tickets', 'accounts']:,} accounts the campaign's effect is "
    f"{pts(tickets_row['effect'])} (interval {100 * tickets_row['low']:+.1f} to {100 * tickets_row['high']:+.1f}): they upgrade less after being contacted. Make it a fixed rule, not something left to a model.",
    f"**Report the campaign by what it creates.** Today's list has a CPA of {usd2(today_k['CPA'])} and an attributed ROAS of {today_k['ROAS']:.1f}. Its cost per incremental response is "
    f"{usd2(today_k['cost per incremental response'])} and its incremental ROAS {today_k['incremental ROAS']:.2f}: {today_k['would have upgraded anyway'] / today_k['responders']:.0%} of the upgrades it is credited with "
    "would have happened without it. Put the incremental figures first in the report.",
    f"**Keep a random control group in every campaign, and contact a small random sample outside the list.** Holding out 10% of the selected accounts costs about {usd(0.10 * new_row['profit'])} per campaign. "
    "Without it the next model has nothing to learn from and nobody can say whether the campaign still works.",
    f"**Use the one-model learner.** On the test set the {UPLIFT} has an AUUC of {league.loc[UPLIFT, 'AUUC']:.4f}; the T-learner {league.loc['T-learner (LightGBM)', 'AUUC']:.4f} and the X-learner "
    f"{league.loc['X-learner (LightGBM)', 'AUUC']:.4f}, neither distinguishable from it. One model to fit, explain and monitor instead of two or four.",
    f"**Give the fast calls to the leads with the highest score x expected contract, and test it with real calls.** A replay of {window_days} days says the same {queue.loc[ARRIVAL, 'fast calls']:,.0f} fast calls would bring "
    f"{usd(queue.loc[BY_VALUE, 'revenue against today'])} more first-year revenue ({queue.loc[BY_VALUE, 'revenue against today'] / queue.loc[ARRIVAL, 'expected first-year revenue']:+.0%}), about "
    f"{usd(round(queue.loc[BY_VALUE, 'against today, per year'], -4))} a year. That number depends on what the simulator knows; before relying on it, sort the list by score on random days for a month and compare.",
    f"**Rewrite the whiteboard's points for company size.** It gives the most points to companies of 200 or more employees. The leads that become customers most often are those of {best_band} employees "
    f"({size_view.loc[best_band, 'mean']:.1%}, against {size_view.loc['200-999', 'mean']:.1%} for 200-999).",
    f"**Review the budget of {' and '.join(losing)}.** Their leads are among the cheapest (${by_channel.loc[losing, 'CPL'].min():,.0f} to ${by_channel.loc[losing, 'CPL'].max():,.0f} each) and a customer from them costs "
    f"${by_channel.loc[losing, 'CAC'].min():,.0f} to ${by_channel.loc[losing, 'CAC'].max():,.0f}, more than the first-year contract. Partner referrals cost ${by_channel.loc['Partner referral', 'CPL']:,.0f} a lead and "
    f"${by_channel.loc['Partner referral', 'CAC']:,.0f} a customer.",
    f"**Judge a month of leads only when it is {sim.MATURITY_DAYS} days old.** {closed_by_maturity:.1%} of won deals close within that time. Younger cohorts are 'in progress', not 'down'.",
]
say("\n".join(f"{i}. {d}" for i, d in enumerate(decisions, 1)))
findings = [
    f"The dashboard reading of the experiment (all contacted accounts against all the others) gave {pts(crude.extra['difference'])}. Compared inside each segment the effect is {pts(effect_base)} "
    f"(interval {100 * effect_lo:+.2f} to {100 * effect_hi:+.2f}); the simulator's truth is {pts(true_effect)}. The contacted group simply had more accounts of the segments that upgrade alone.",
    f"The Breslow-Day test rejected a common odds ratio (statistic {homogeneity.statistic:.0f}, {homogeneity.extra['dof']} degrees of freedom): the segments' odds ratios go from {per_segment['odds ratio'].min():.2f} to "
    f"{per_segment['odds ratio'].max():.2f}. The Cochran-Mantel-Haenszel test's single odds ratio ({cmh.effect:.2f}) describes none of them.",
    f"The propensity model is a good model of the wrong question: AUC {chosen_test['AUC']:.3f}, calibrated, and in the first tenth of its ranking {by_tenth.loc[1, 'alone']:.0%} of the accounts left alone upgraded "
    f"anyway. Its Qini coefficient on the test set is {league.loc[propensity_name, 'Qini coefficient']:.4f} against {league.loc[UPLIFT, 'Qini coefficient']:.4f} for the uplift model "
    f"(difference in AUUC {versus[propensity_name]['difference in AUUC']:+.4f}, p {stats.fmt_p(versus[propensity_name]['p, Holm'])}).",
    f"Going further down the propensity ranking (to {value.loc[PROPENSITY_BEST, 'share contacted']:.0%} of accounts) raises its profit to {usd(value.loc[PROPENSITY_BEST, 'profit'])}. More reach helps; it does not fix the order.",
    f"Discarded: an S-learner with a plain logistic regression, whose estimated effect has a rank correlation of {same_order:.2f} with its own propensity; the class transformation without weights, whose average "
    f"estimated effect was {pts(uplift_scores['Class transformation, unweighted'][is_valid].mean())} where the experiment measured {pts(valid_effect)}; and the weighted class transformation, significantly behind on validation.",
    f"The T-learner predicted a negative effect for {negative_predicted:.1%} of accounts where the truth has {negative_true:.1%}: the difference of two models' errors looks like an effect.",
    f"Scored with the true effects, the chosen learner recovers {league.loc[UPLIFT, 'share of the perfect Qini']:.0%} of a perfect ranking's Qini and its rule earns {new_row['true profit (simulator)'] / value.loc[BEST_POSSIBLE, 'true profit (simulator)']:.0%} "
    "of the best possible profit. The measured areas and the true ones rank the methods in the same order.",
    f"For the lead score, LightGBM and logistic regression could not be told apart (p {stats.fmt_p(trees_vs_line.p)}) once company size was given to the regression in bands. Against the whiteboard the gain is "
    f"{final_duel.effect:+.3f} of AUC on the test months.",
    f"The whiteboard recovers {queue.loc[BOARD, 'share of the possible gain']:.0%} of the possible gain in revenue and the lead score alone {queue.loc[BY_SCORE, 'share of the possible gain']:.0%}: "
    f"the whiteboard ranks worse and happens to favour large contracts. The score multiplied by the expected contract recovers {queue.loc[BY_VALUE, 'share of the possible gain']:.0%}.",
    f"Company size explains {eta:.0%} of the variation in the length of a sale (eta squared). Lost proposals stay open longer than won ones in {linger.extra['p_a_greater']:.0%} of pairs (rank-biserial r {linger.effect:+.2f}). "
    f"Qualified leads called within {sim.FAST_HOURS:.0f} working hours became customers {speed_test.extra['risk ratio']:.2f} times as often.",
]
say("**What else came out, including what was tried and discarded**\n\n" + "\n".join(f"- {f}" for f in findings))
limits = [
    "The data is simulated. The sizes of the effects were chosen by the author of the simulator; on a real customer base they have to be measured, and they are usually smaller and noisier.",
    f"One campaign, one offer, one window of {sim.WINDOW_DAYS} days. An upgrade 'created' inside the window may be an upgrade moved forward by a few weeks, and nothing here says whether upgraded accounts stay.",
    "The value of an upgrade is its first-year margin at list price. Accounts that upgrade because of an offer may cancel sooner than those that upgrade alone; that would lower the campaign's value further.",
    "An uplift model's estimate for one account is very noisy. It is used here to rank accounts and place a cut-off, and it should not be read as a promise about any single account.",
    "The gain in the pipeline rests on a replay in which a late call costs every lead the same share of its chance. Real leads may differ in how fast they cool.",
    "The CAC shares the sales team's cost by qualified leads. Another convention (by opportunities, by hours) moves cost between channels, not the total.",
    f"The planned comparisons on the test set were five. With {N_BOOT} resamples the smallest corrected p-value is {5 * 2 / (N_BOOT + 1):.3f}, so 'p {5 * 2 / (N_BOOT + 1):.3f}' means 'never beaten in any resample'.",
]
say("**What this does not show**\n\n" + "\n".join(f"- {text}" for text in limits))
explain(
    "The decision, in one card",
    why="a project ends with what will be done differently, how sure that is, and what would change it.",
    good="a recommendation with its size in money, its uncertainty, and the measurement that will confirm or overturn it.",
    bad="a table of models and areas under curves, and the same list of accounts as last quarter.",
    here=f"the campaign adds {pts(effect_base)} to the upgrade rate, not the {pts(crude.extra['difference'])} the dashboard shows, and {today_k['would have upgraded anyway'] / today_k['responders']:.0%} of the upgrades credited to "
    f"today's list would have happened anyway. Choosing accounts by the effect of the campaign on them, instead of by their chance of upgrading, takes the profit of a campaign from {usd(old_row['profit'])} to "
    f"{usd(new_row['profit'])}. In the pipeline, giving the team's fast calls to the leads with the highest score x expected contract is worth an estimated {usd(round(queue.loc[BY_VALUE, 'against today, per year'], -4))} "
    "a year of new contracts, to be confirmed with a test. Both changes need the same habit to stay true: leave a random few out.",
    plain="stop paying to persuade customers who were already persuaded, and stop calling leads in the order they happen to arrive. Contact the ones the contact changes, and call first the ones most likely to buy.",
)


# %% [markdown]
# ## Tests
#
# The checks a reviewer would make by hand, run on every build. If any fails, the page is not built.


# %%
def test_the_simulator_gives_the_same_company_every_time():
    again = sim.simulate()
    pd.testing.assert_frame_equal(again.accounts, raw_accounts)
    pd.testing.assert_frame_equal(again.leads, raw_leads)
    assert np.array_equal(again.truth["campaign"]["effect"], hidden["campaign"]["effect"])


def test_the_planted_flaws_were_found_and_repaired():
    assert len(raw_accounts) - raw_accounts["account_id"].nunique() == repairs.loc[0, "rows"] == 1_400
    assert accounts["account_id"].is_unique and len(accounts) == sim.N_ACCOUNTS
    assert not (accounts["tenure_months"] < 0).any() and repairs.loc[1, "rows"] == 320
    assert leads["email_hash"].is_unique and len(leads) == sim.N_LEADS
    assert set(leads["channel"]) == set(sim.CHANNELS)
    assert not (leads["closed_at"] < leads["proposal_at"]).any()
    assert not set(hidden["pipeline"]["duplicate_ids"]) & set(leads["lead_id"])


def test_the_assignment_follows_the_design():
    for name in SEGMENTS:
        members = accounts[accounts["segment"] == name]
        assert abs(members["treated"].mean() - sim.TREATED_SHARE[name]) <= 0.5 / len(members) + 1e-12
        assert (members["propensity"] == sim.TREATED_SHARE[name]).all()
    assert np.array_equal(
        hidden["campaign"]["treated"][np.argsort(hidden["campaign"]["account_id"])],
        accounts.sort_values("account_id")["treated"].to_numpy(),
    )


def test_the_stratified_tests_match_statsmodels():
    from statsmodels.stats.contingency_tables import StratifiedTable

    reference = StratifiedTable(list(tabs.values()))
    null = reference.test_null_odds(correction=False)
    assert np.isclose(cmh.statistic, null.statistic) and np.isclose(cmh.p, null.pvalue, atol=1e-12)
    assert np.isclose(cmh.effect, reference.oddsratio_pooled) and np.allclose(cmh.ci, reference.oddsratio_pooled_confint())
    assert np.isclose(cmh.extra["risk ratio"], reference.riskratio_pooled)
    equal = reference.test_equal_odds(adjust=True)
    assert np.isclose(homogeneity.statistic, equal.statistic) and np.isclose(homogeneity.p, equal.pvalue, atol=1e-12)
    assert np.isclose(strata.breslow_day(tabs, tarone=False).statistic, reference.test_equal_odds(adjust=False).statistic)


def test_the_z_test_and_the_chi_square_are_the_same_test():
    from statsmodels.stats.proportion import proportions_ztest

    z, p = proportions_ztest(
        [outcome.loc[TREATED, "sum"], outcome.loc[CONTROL, "sum"]],
        [outcome.loc[TREATED, "size"], outcome.loc[CONTROL, "size"]],
    )
    assert np.isclose(z, crude.statistic) and np.isclose(p, crude.p)
    assert np.isclose(crude.statistic**2, crude_chi2.statistic)


def test_the_fair_reading_contains_the_truth_and_the_pooled_one_does_not():
    assert effect_lo <= true_effect <= effect_hi
    assert crude.ci[0] > true_effect
    assert homogeneity.p < 0.001 and per_segment["odds ratio"].idxmin() == "Expanding"


def test_no_model_saw_the_future_or_the_truth():
    forbidden = set(cp.POST_CAMPAIGN) | {"upgraded", "group", "treated", "propensity", "fold", "account_id"}
    assert not forbidden & set(X_all.columns) and list(X_all.columns) == cp.FEATURES
    assert not (set(ld.AFTER_CONTACT) | {"won", "outcome", "fold", "mature"}) & set(XL.columns)
    assert not (set(ld.AFTER_CONTACT) | {"won", "outcome"}) & set(XL_linear.columns)
    assert (
        is_train.sum() + is_valid.sum() + is_test.sum() == len(accounts)
        and not (is_train & is_test).any()
        and not (is_valid & is_test).any()
    )
    assert (
        leads.loc[l_train, "created_at"].max()
        < leads.loc[l_valid, "created_at"].min()
        <= leads.loc[l_valid, "created_at"].max()
        < leads.loc[l_test, "created_at"].min()
    )
    assert (
        leads.loc[l_test, "created_at"].max() < ld.LABEL_END
        and not leads.loc[l_test | l_valid | l_train, "outcome"].eq("Open").any()
    )


def test_the_measured_curves_agree_with_the_true_ones():
    spread = draws["auuc"].std(ddof=1)
    for name in curves:
        assert abs(league.loc[name, "AUUC"] - league.loc[name, "true AUUC (simulator)"]) < 4 * spread[name], name
    test_effect = strata.standardised_difference(strata.tables(accounts[is_test], "segment", "group", "upgraded", TREATED))[
        0
    ]
    assert (
        abs(curves[UPLIFT]["uplift"].iloc[-1] - test_effect) < 5e-4
    )  # every curve ends at the effect of contacting everybody
    assert league.loc[RANDOM, "Qini low"] < 0 < league.loc[RANDOM, "Qini high"]
    assert up.auuc(true_curves[ORACLE]) >= max(up.auuc(c) for c in true_curves.values()) - 1e-12


def test_the_class_transformation_identity():
    weight = np.where(t_train == 1, 0.5 / e_train, 0.5 / (1 - e_train))
    share_of_ones = np.average(label_z, weights=weight)
    assert (
        abs((2 * share_of_ones - 1) - folds.loc["train", "effect, points"] / 100) < 0.004
    )  # with equal weights, 2 P(Z = 1) - 1 is the average effect
    assert abs(uplift_scores["Class transformation, unweighted"][is_valid].mean() - valid_effect) > 0.01


def test_the_rankings_are_ordered_as_reported():
    assert (
        league.loc[UPLIFT, "AUUC"]
        > league.loc[propensity_name, "AUUC"]
        > league.loc[SEGMENT_RULE, "AUUC"]
        > league.loc[RANDOM, "AUUC"]
    )
    assert versus[propensity_name]["p, Holm"] < 0.05 and versus[propensity_name]["low"] > 0
    assert all(
        versus[other]["low"] <= 0 <= versus[other]["high"] or versus[other]["difference in AUUC"] > 0
        for other in others_simple
    )
    assert UPLIFT in tied and valid_league.loc[UPLIFT, "models to maintain"] == min(
        valid_league.loc[tied, "models to maintain"]
    )


def test_the_money_arithmetic():
    for card in scorecards.values():
        assert np.isclose(card["profit"], card["incremental margin"] - card["spend"])
        assert np.isclose(card["incremental responders"], card["responders"] - card["would have upgraded anyway"])
    everybody = measured.loc[EVERYBODY]
    assert np.isclose(
        everybody["profit"], everybody["responders"] * cp.MARGIN_OFFER - everybody["alone"] * cp.MARGIN_ALONE - cp.COST
    )
    assert np.isclose(scorecards[RECOMMENDED]["profit"], value.loc[RECOMMENDED, "profit"])
    assert (
        abs(profit_draws[RECOMMENDED].mean() - value.loc[RECOMMENDED, "profit"])
        < 3 * profit_draws[RECOMMENDED].std() / np.sqrt(N_BOOT) + 2_000
    )
    assert value.loc[BEST_POSSIBLE, "true profit (simulator)"] >= value["true profit (simulator)"].max() - 1e-6
    assert profit_gain_lo > 0 and (scenarios["difference"] > 0).all()


def test_the_pipeline_counts_add_up():
    assert stages["leads"].is_monotonic_decreasing and stages.loc["Lead", "leads"] == int(leads["mature"].sum())
    counted = leads.groupby(["month", "channel"]).size()
    paid_for = spend.set_index(["month", "channel"])["leads"]
    assert (
        counted.reindex(paid_for.index, fill_value=0) == paid_for
    ).all()  # the spend table and the cleaned leads describe the same leads
    assert np.isclose((by_channel["spend"].sum() + sales_cost) / by_channel["customers"].sum(), total_cac)
    assert (leads.loc[~leads["mature"], "fold"] == "too young").all()


def test_the_lead_score_beats_the_whiteboard_on_later_months():
    assert final_duel.effect > 0 and final_duel.ci[0] > 0
    assert (
        score_table.loc[(LEAD_SCORE, "test"), "customers in the top 20%"]
        > score_table.loc[("Whiteboard points", "test"), "customers in the top 20%"]
    )
    assert lead_ece < 0.02


def test_the_replay_keeps_the_number_of_fast_calls():
    calls = {r["fast_calls"] for r in replays.values()}
    assert calls == {int(np.floor(to_call.sum() * sim.FAST_SHARE + 1e-9))}
    assert np.allclose(
        by_capacity.loc[1.0], by_capacity.loc[1.0, ARRIVAL]
    )  # when every lead can be called fast, the order is irrelevant
    assert queue.loc[PERFECT, "expected first-year revenue"] >= queue["expected first-year revenue"].max() - 1e-6
    assert (
        queue.loc[BY_VALUE, "expected first-year revenue"] > queue.loc[ARRIVAL, "expected first-year revenue"]
        and gain_lo > 0
    )


def test_every_topic_is_demonstrated():
    assert not_covered == [] and len(TOPICS) == 35


def test_the_summary_quotes_what_the_code_produced():
    assert (
        f"{100 * crude.extra['difference']:+.2f}",
        f"{100 * effect_base:+.2f}",
        f"{100 * effect_lo:+.2f} to {100 * effect_hi:+.2f}",
        f"{100 * true_effect:+.2f}",
    ) == PINS["effect"]
    assert (
        f"{attributed_upgrades:,}",
        f"{incremental_upgrades:,.0f}",
        f"{per_segment.loc['Expanding', 'rate treated']:.1%}",
        f"{per_segment.loc['Expanding', 'rate control']:.1%}",
    ) == PINS["upgrades"]
    assert (
        f"{league.loc[UPLIFT, 'AUUC']:.4f}",
        f"{league.loc[propensity_name, 'AUUC']:.4f}",
        f"{league.loc[UPLIFT, 'share of the perfect Qini']:.0%}",
        f"{league.loc[propensity_name, 'share of the perfect Qini']:.0%}",
    ) == PINS["areas"]
    assert (
        usd(round(old_row["profit"], -3)),
        usd(round(new_row["profit"], -3)),
        usd(round(profit_gain, -3)),
        usd(round(profit_gain_lo, -3)),
        usd(round(profit_gain_hi, -3)),
    ) == PINS["money"]
    assert (
        usd2(today_k["CPA"]),
        usd2(today_k["cost per incremental response"]),
        f"{today_k['ROAS']:.1f}",
        f"{today_k['incremental ROAS']:.1f}",
    ) == PINS["kpis"]
    assert (
        f"{win_rate:.0%}",
        f"{cycle_median:.0f}",
        f"${total_cac:,.0f}",
        f"{final_duel.extra['auc_a']:.3f}",
        f"{final_duel.extra['auc_b']:.3f}",
    ) == PINS["pipeline"]
    assert (
        usd(round(queue.loc[BY_VALUE, "revenue against today"], -3)),
        f"{queue.loc[BY_VALUE, 'revenue against today'] / queue.loc[ARRIVAL, 'expected first-year revenue']:+.0%}",
        usd(round(queue.loc[BY_VALUE, "against today, per year"], -4)),
    ) == PINS["queue"]
    assert (
        f"{int(is_test.sum()):,}",
        f"{new_row['accounts contacted']:,.0f}",
        f"{old_row['accounts contacted']:,.0f}",
        UPLIFT,
        LEAD_SCORE,
        f"{len(TOPICS)}",
    ) == PINS["sizes"]


# %%
PINS = {
    "effect": ("+4.21", "+2.40", "+2.18 to +2.63", "+2.46"),
    "upgrades": ("9,291", "2,504", "20.5%", "19.7%"),
    "areas": ("0.0227", "0.0187", "93%", "59%"),
    "money": ("$651,000", "$1,490,000", "$839,000", "$608,000", "$1,093,000"),
    "kpis": ("$27.70", "$104.15", "19.9", "4.0"),
    "pipeline": ("40%", "42", "$2,894", "0.812", "0.734"),
    "queue": ("$520,000", "+20%", "$1,520,000"),
    "sizes": ("89,999", "77,481", "60,147", "S-learner (LightGBM)", "Logistic regression", "35"),
}  # the figures quoted in the summary at the top; the last test fails if the code no longer produces them
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "a test failed: the page must not be built"


# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
series_of = lambda values, nd=4: [round(float(v), nd) for v in np.asarray(values, dtype=float).ravel()]  # noqa: E731
grid = np.round(np.linspace(0, 1, 41), 3)  # share of accounts contacted: every 2.5%
on_grid = lambda curve, column, scale=1.0, nd=5: series_of(
    scale * np.interp(grid, curve["share"], curve[column]), nd
)  # noqa: E731
fine = {
    name: up.profit_curve(y_test, t_test, score[is_test], e_test, points=2000, **MONEY)
    for name, score in ((propensity_name, propensity), (by_effect, uplift), (by_money, expected_profit))
}
lead_grid = np.round(np.linspace(0, 1, 51), 2)
results = {
    "seed": SEED,
    "data": {
        "accounts": int(len(accounts)), "raw_rows": int(len(raw_accounts)), "duplicates": int(repairs.loc[0, "rows"]), "contacted": int(sizes[TREATED].sum()), "control": int(sizes[CONTROL].sum()), "features": len(cp.FEATURES),
        "train": int(is_train.sum()), "validation": int(is_valid.sum()), "test": int(is_test.sum()), "window": sim.WINDOW_DAYS, "leads": int(len(leads)), "raw_leads": int(len(raw_leads)), "months": sim.MONTHS,
        "mature": int(leads["mature"].sum()), "too_young": int((~leads["mature"]).sum()), "open": int((leads["outcome"] == "Open").sum()), "channels": len(sim.CHANNELS), "reps": sim.REPS, "maturity": sim.MATURITY_DAYS,
        "lead_train": int(l_train.sum()), "lead_validation": int(l_valid.sum()), "lead_test": int(l_test.sum()),
    },  # fmt: skip
    "prices": {
        "cost": cp.COST,
        "discount": sim.DISCOUNT,
        "margin_offer": cp.MARGIN_OFFER,
        "margin_alone": cp.MARGIN_ALONE,
        "revenue_offer": cp.REVENUE_OFFER,
        "revenue_alone": cp.REVENUE_ALONE,
        "starter": sim.STARTER_FEE,
        "pro": sim.PRO_FEE,
    },
    "truth": {
        "alone": float(truth_a["alone"].mean()),
        "contacted": float(truth_a["contacted"].mean()),
        "effect": true_effect,
        "negative": float(np.mean(truth_a["effect"] < 0)),
    },
    "experiment": {
        "pooled": {"treated": crude.extra["variant"], "control": crude.extra["control"], "diff": crude.extra["difference"], "lo": crude.ci[0], "hi": crude.ci[1], "z": crude.statistic, "chi2": crude_chi2.statistic, "v": crude_chi2.effect,
                   "odds_ratio": stats.odds_ratio(strata.pooled(tabs))[0]},
        "cmh": {"statistic": cmh.statistic, "p": cmh.p, "odds_ratio": cmh.effect, "lo": cmh.ci[0], "hi": cmh.ci[1], "risk_ratio": cmh.extra["risk ratio"]},
        "breslow_day": {"statistic": homogeneity.statistic, "dof": homogeneity.extra["dof"], "p": homogeneity.p, "spread": homogeneity.effect},
        "effect": {"diff": effect_base, "lo": effect_lo, "hi": effect_hi, "control": control_base, "lift": effect_base / control_base},
        "attributed": attributed_upgrades, "incremental": incremental_upgrades,
    },  # fmt: skip
    "segments": [
        {"segment": s, "accounts": int(sizes.loc[s].sum()), "planned": sim.TREATED_SHARE[s], "rate_treated": float(per_segment.loc[s, "rate treated"]), "rate_control": float(per_segment.loc[s, "rate control"]),
         "diff": float(per_segment.loc[s, "difference"]), "risk_ratio": float(per_segment.loc[s, "risk ratio"]), "odds_ratio": float(per_segment.loc[s, "odds ratio"]), "or_lo": float(per_segment.loc[s, "OR low"]),
         "or_hi": float(per_segment.loc[s, "OR high"]), "truth": float(true_by_segment[s]), "today": float(who.loc[s, "contacted today"]), "new": float(who.loc[s, "contacted by the new rule"])}
        for s in SEGMENTS
    ],  # fmt: skip
    "balance": balance.reset_index().to_dict("records"),
    "along_fill": along_fill.reset_index(names="band").to_dict("records"),
    "along_cuts": along_cuts.reset_index(names="cut").to_dict("records"),
    "kinds": kinds.reset_index()[
        [
            "kind",
            "share of accounts",
            "upgrade_alone",
            "true_effect",
            "incremental",
            "discounts given to upgrades that needed none",
        ]
    ].to_dict("records"),
    "propensity": {
        "name": PROPENSITY, "auc": float(chosen_test["AUC"]), "auc_logistic": float(prop_table.loc[("Logistic regression", "test"), "AUC"]), "ece": float(chosen_test["calibration error (ECE)"]), "top10": gain_at(0.1), "top30": gain_at(0.3),
        "delong_p": duel["p"], "tenths": by_tenth.reset_index(names="tenth").to_dict("records"), "leak_auc": float(auc_leaky), "honest_auc": float(auc_honest),
    },  # fmt: skip
    "learners": {
        "validation": valid_league.reset_index(names="learner").to_dict("records"), "best": best_valid, "tied": tied, "chosen": UPLIFT, "same_order": float(same_order), "negative_predicted": negative_predicted, "negative_true": negative_true,
        "tenths": uplift_tenths.reset_index(names="tenth").to_dict("records"), "random_auuc": float(random_auuc),
    },  # fmt: skip
    "league": league.reset_index(names="ranking").to_dict("records"),
    "oracle": {"auuc": oracle_auuc, "qini": oracle_qini},
    "curves": {
        "share": series_of(grid, 3),
        "measured": {name: on_grid(curves[name], "uplift", 100) for name in shown},
        "true": {name: on_grid(true_curves[name], "uplift", 100) for name in shown + [ORACLE]},
    },
    "duels": duel_table.reset_index(names="comparison").to_dict("records"),
    "n_boot": N_BOOT,
    "policies": value.reset_index(names="rule").to_dict("records"),
    "profit_curves": {
        name: {
            "profit": on_grid(curve, "profit", N_BASE, 0),
            "incremental": on_grid(curve, "incremental", N_BASE, 1),
            "responders": on_grid(curve, "responders", N_BASE, 1),
            "alone": on_grid(curve, "alone", N_BASE, 1),
        }
        for name, curve in fine.items()
    },
    "scorecards": {name: {k: float(v) for k, v in card.items()} for name, card in scorecards.items()},
    "scenarios": scenarios.to_dict("records"),
    "money": {
        "gain": profit_gain,
        "lo": profit_gain_lo,
        "hi": profit_gain_hi,
        "base": N_BASE,
        "today_share": TODAY_SHARE,
        "control_slice": float(0.10 * value.loc[RECOMMENDED, "profit"]),
    },
    "who": {"both": both, "dropped": only_old, "added": only_new, "dropped_fill": float(dropped["plan_fill"].median()), "dropped_alone": float(dropped["upgraded"][dropped["treated"] == 0].mean()),
            "added_fill": float(added["plan_fill"].median()), "added_alone": float(added["upgraded"][added["treated"] == 0].mean()), "tickets": suppressed},  # fmt: skip
    "pipeline": {
        "funnel": stages.reset_index().fillna(1.0).to_dict("records"), "win_rate": win_rate, "lead_to_customer": lead_to_customer, "cycle_median": cycle_median, "cycle_p90": cycle_p90, "closed_by_maturity": closed_by_maturity,
        "by_month": by_month.reset_index().to_dict("records"), "recent_from": str(ld.LABEL_END.to_period("M")), "channels": by_channel.reset_index().to_dict("records"), "total_cac": total_cac, "sales_cost": float(sales_cost),
        "channel_v": channel_test.effect, "eta": float(eta), "size_medians": {k: float(v) for k, v in size_medians.items()}, "linger_r": linger.effect, "linger_pairs": linger.extra["p_a_greater"],
        "won_days": float(np.median(open_won)), "lost_days": float(np.median(open_lost)),
        "speed": {"fast": int(speed.loc[True, "leads"]), "slow": int(speed.loc[False, "leads"]), "accepted_fast": float(speed.loc[True, "accepted"]), "accepted_slow": float(speed.loc[False, "accepted"]),
                  "won_fast": float(speed.loc[True, "won"]), "won_slow": float(speed.loc[False, "won"]), "risk_ratio": speed_test.extra["risk ratio"], "share_fast": float(qualified["fast"].mean())},
    },  # fmt: skip
    "lead_score": {
        "chosen": LEAD_SCORE, "table": score_table.reset_index().to_dict("records"), "trees_vs_line_p": trees_vs_line.p, "auc": final_duel.extra["auc_a"], "auc_board": final_duel.extra["auc_b"], "gap": final_duel.effect,
        "gap_lo": final_duel.ci[0], "gap_hi": final_duel.ci[1], "ece": float(lead_ece), "sizes": [{"band": band, "rate": float(size_view.loc[band, "mean"]), "leads": int(size_view.loc[band, "size"]), "points": board_size_points[band]} for band in size_view.index],
        "factors": [{"input": name, "multiplier": float(v)} for name, v in strongest.items()], "points": ld.POINTS,
        "gain": {"share": series_of(lead_grid, 2), **{name: series_of(np.interp(lead_grid, np.r_[0, curve["share"]], np.r_[0, curve["gain"]])) for name, curve in lead_gain.items()}},
    },  # fmt: skip
    "queue": {
        "table": queue.reset_index(names="order").to_dict("records"), "window": window_days, "per_year": per_year, "leads": int(to_call.sum()), "capacity": sim.FAST_SHARE, "slow": sim.SLOW_FACTOR,
        "by_capacity": {"share": series_of(by_capacity.index, 1), **{name: series_of(by_capacity[name], 0) for name in by_capacity.columns}}, "gain_lo": float(gain_lo * per_year), "gain_hi": float(gain_hi * per_year),
        "days_better": days_better, "equal_to": equal_to,
    },  # fmt: skip
    "names": {"uplift": UPLIFT, "propensity": propensity_name, "random": RANDOM, "segment_rule": SEGMENT_RULE, "oracle": ORACLE, "today": TODAY, "recommended": RECOMMENDED, "everybody": EVERYBODY, "propensity_best": PROPENSITY_BEST,
              "uplift_best": UPLIFT_BEST, "uplift_money": UPLIFT_MONEY, "best_possible": BEST_POSSIBLE, "by_effect": by_effect, "by_money": by_money, "arrival": ARRIVAL, "board": BOARD, "by_score": BY_SCORE, "by_value": BY_VALUE,
              "perfect": PERFECT, "segments": SEGMENTS},  # fmt: skip
    "tests_run": 16,
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {
        p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "lightgbm", "matplotlib")
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml09_incrementality_leads.results.json").write_text(
    json.dumps(results, indent=1, default=float), encoding="utf-8"
)
