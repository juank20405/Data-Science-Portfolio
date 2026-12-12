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
# # Staff attrition: who is likely to resign, why, and how to act without discriminating
#
# **Question.** A services company of about 15,000 people loses one in six of them to a resignation every year. Its
# HR partners can sit down with about 750 people each half-year for a structured "stay conversation". Whom should
# they talk to, what does the model that picks them look at, and does the list treat women and men, and younger and
# older staff, fairly?
#
# **How this notebook is written.** It is a story in 14 chapters, in the order a project is actually done
# (CRISP-DM). Every step is followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# Chapters 3 to 5 look at what the HR systems export before any model: the indicators an HR department reports and
# three questions HR asked, each answered with the test that fits it. Chapters 6 to 8 build the list and score it on
# a year no model saw. Chapter 9 opens the models up, chapter 10 audits the list by gender and age, and chapter 11
# turns it into money. Chapter 12 is the model card. Chapter 13 is a glossary of all 34 terms, defined by what they
# did here.
#
# All data is simulated. The simulator is part of the project, so the true chance that each person resigns, the true
# effect of every cause and the true effect of a stay conversation are known, and every method can be checked
# against them. Nothing comes from an employer or a client.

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
import shap
from scipy import stats as st
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import export_text, plot_tree

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p11_attrition)
from mlkit import calibration as cal  # noqa: E402
from mlkit import compare, equity, experiment, groups, stats, story  # noqa: E402
from mlkit import explain as xai  # noqa: E402
from mlkit import multivariate as mv  # noqa: E402
from mlkit import repeated as rep  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p11_attrition.data_gen import simulate as sim  # noqa: E402
from p11_attrition.src import people as pp  # noqa: E402
from p11_attrition.src import retention as rt  # noqa: E402
from p11_attrition.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.width", 170, "display.max_columns", 30, "display.float_format", "{:,.3f}".format)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
susd = lambda v: ("-$" if v < 0 else "+$") + f"{abs(v):,.0f}"  # noqa: E731  a change in money, with its sign
pct = lambda v, nd=1: f"{100 * v:.{nd}f}%"  # noqa: E731
pts = lambda v: f"{100 * v:+.1f} points"  # noqa: E731  a difference between two rates, in percentage points
pct_axis = lambda v, _: f"{v:.0%}"  # noqa: E731
usd_axis = lambda v, _: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
YEAR = 2026  # the year kept apart: every list is scored on its two prediction dates
CAPACITY = rt.CAPACITY

world = sim.simulate()  # the HR exports as the systems give them, and the truth behind them
hidden = world.truth  # what only the simulator knows; never used to build anything, only to score

# %% [markdown]
# ## 1 · Executive summary
#
# - **The decision.** Choose the 750 people HR invites to a stay conversation each half-year with a logistic
#   regression, instead of today's rule (6 to 24 months of tenure in three departments). Use the list only to offer
#   something, and let a written rule, never the score or a manager, decide what is offered.
# - **The problem.** An invented services company of about 15,000 people: **33,545** passed through it in five years
#   of HR exports, and **16.2%** of the staff resigned in 2026. Replacing one person costs about a third of a year's
#   salary, and HR has time for one conversation in twenty.
# - **Three questions before any model.** Internal Audit lost **4 of 23** people, twice the office rate, and no test
#   can tell that from luck (Fisher p **0.272**), although the simulator had tripled the risk there: with 23 people,
#   "not significant" is not an all-clear. The people who resign differ from those who stay as a whole profile
#   (Hotelling's T², a distance of **0.67** standard deviations), and pay only shows once seniority is in the same
#   equation. Satisfaction rose **1.20** points after the wellbeing programme; **0.57** is the programme, the rest
#   is people enrolling on a bad day.
# - **The list.** On 2026, a year no model had seen, **25.6%** of the people on the model's lists resigned within six
#   months, against **14.3%** for today's rule: **384** leavers found instead of **215** (AUC **0.703**). A model that
#   knew every person's true risk would reach **59.1%**, not 100%: much of who resigns in a given half-year is luck.
# - **What it looks at.** Mostly the signs that somebody is already looking (absences, single days off) and how new
#   they are. SHAP, LIME, PDP, ICE and counterfactuals say so in five ways, and the simulator shows that none of
#   them can be trusted on what a raise would do.
# - **Fairness.** The model never saw gender or age. By gender its impact ratio is **0.73** (men are selected less,
#   because fewer of them work where turnover is high). By age it is **0.13**, and the list finds **21.5%** of the
#   under-30s who resign and **8.3%** of those 50 and over. No cut-off fixes that without treating people differently
#   by age; it is stated in the model card.
# - **Two things that were not chosen, with their price.** A random forest could not be told apart from the logistic
#   regression on 2025, so the model that can be read was kept; on 2026 the forest found **420** leavers, worth
#   **+$304,015**. The managers' own flight-risk mark as an input finds **475** (**+$542,410**), nearly all of the extra
#   ones men: managers do not expect women to leave. Both are written down as open decisions.
# - **In money.** A randomised pilot says a conversation prevents three in ten resignations (risk ratio **0.70**).
#   With that, the model's lists save **$1,421,159** a year after the cost of the conversations, **$881,694** more
#   than today's rule (95% interval **$713,823** to **$1,062,303**). The resignation rate would go from **16.2%** to
#   **15.5%**: a real saving and a small dent.
# - **What to keep in mind.** In 2026 the company changed its office rule and hybrid staff living far away resigned
#   **1.27** times as often as the model expected. Every extra conversation still pays, so the limit is the number of
#   HR partners, not the model. And the whole case rests on one pilot: a random tenth of every list has to be left
#   alone, or nobody will ever know again whether the conversations work.
# - **How the project is built.** A simulator that plays 19 years of a company month by month and exports what HR
#   systems export, flaws included; the five HR indicators; Fisher's exact test, Hotelling's T² with Box's M and a
#   paired t-test; a ladder of six ways to make the list; five ways to explain it; a fairness audit; a model card.
#   **34** topics, each applied, compared and explained; 19 tests run on every build.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · Business understanding
#
# **The company.** An invented services company with about 15,000 employees in 18 departments. Four of them hold
# four people in five: Customer Support and Operations, where people are paid by the hour and many are in their
# first job, Field Services and Sales. The rest are office functions, and seven of those are so small (12 to 46
# people) that one resignation moves their turnover rate by several points. Every team of about ten has a manager.
#
# **What a resignation costs.** The position is empty for about two months, the recruiting has to be paid, and the
# new person needs months to work at full speed. Chapter 11 adds it up from the company's own figures.
#
# **How it is done today.** Twice a year the HR partners hold *stay conversations*: a structured talk between an
# employee, their manager and HR about what would make them stay, followed by what the company can actually offer: a
# development plan when the career has stopped moving, and a pay correction when the salary has fallen far below the
# market. There is time for about 750 conversations each half-year, one person in twenty. Today the 750 are people
# with 6 to 24 months of tenure in the three departments with most turnover. That rule is the **baseline**.
#
# **What makes this project different from a sales model.** The list is about people. A stay conversation is
# something an employee gains from, so a list that leaves a group out withholds a benefit from that group. And a
# "flight risk" score in the wrong hands can cost somebody a promotion. So two rules were fixed before any data was
# opened: the model never sees gender or age, and the list may only be used to offer something, never to decide
# against anybody. Chapter 10 checks whether the first rule is enough. It is not.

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
        "chapters": ["2", "3 to 5", "6", "7", "8 to 11", "12"],
        "what is decided there": [
            "what HR does today (the baseline), what a resignation costs, what the list may and may not be used for, and what would count as success",
            "what the HR systems export and what is wrong with it, the indicators HR reports, and three questions HR asked, each with its test",
            "what exactly a model is asked, which columns it may see, which it must never see, and which dates are kept apart to score it",
            "a ladder of ways to make the list: today's rule, a spreadsheet table, the managers' own marks, a logistic regression, a short tree and a random forest",
            "the lists scored on a year no model saw; why the model ranks people as it does; whether the list is fair by gender and age; what it is worth in money",
            "the model card, what is watched every half-year, and what would make the company switch the model off",
        ],
    }
)
guide(plan, topics=["CRISP-DM"])
explain(
    "What would count as success, decided before looking",
    why="a model of resignations can predict well and still be useless or harmful: HR does not gain anything by knowing who leaves, it gains by keeping somebody who would have left, with the "
    "few conversations it has time for, and without leaving a group of employees out. So the measure, the comparison and the limits are written down first.",
    good="a rule that names the measure, what it is compared with and the conditions, before any result exists.",
    bad="choosing the measure after seeing which one makes the model look best, comparing the model with doing nothing when a sensible alternative exists, or checking fairness only if somebody asks.",
    here=f"the baseline is today's rule: people with 6 to 24 months of tenure in {', '.join(rt.RULE_DEPARTMENTS[:-1])} and {rt.RULE_DEPARTMENTS[-1]}. The benchmarks are what a careful analyst would "
    f"try without any model: a spreadsheet table of past resignation rates by department and tenure, and the flight-risk mark that managers already give in every talent review. A new list wins if, on "
    f"the two prediction dates of {YEAR} (kept apart until the end), its {CAPACITY} people include more of those who then resigned, if the money it saves after paying for the conversations is higher "
    f"with a difference that survives a significance test, and if it does not reach one group of employees much less than another. When two lists cannot be told apart, the one that can be explained "
    f"to the people on it is used.",
    plain="the list is judged by how many of the people who were about to leave it finds, in dollars saved, against what HR does today and what a sensible person would do with a spreadsheet; and it "
    "has to be fair to pass.",
    topics=["baseline", "benchmark"],
)


# %% [markdown]
# ## 3 · Data understanding: what the HR systems export
#
# A real attrition project does not start from one tidy table with a column called "left". It starts from several
# exports of several systems, each with its own habits: the HR master file, a month-end headcount file, the
# performance reviews, the survey supplier's report, the recruiting system. This chapter opens them, says what the
# simulator planted in them, repairs what is broken, and checks that the invented company behaves like a real one.

# %%
chapter("3 · Data understanding: what the HR systems export")
exports = pd.DataFrame(
    [
        (
            "employees",
            world.employees,
            "the HR master file, one row per person who worked here since 2022: hire date, department, team, how they were hired, and, for those who left, when and why",
        ),
        (
            "monthly",
            world.monthly,
            "the month-end headcount file, one row per person and month: level, salary, manager, overtime hours, unplanned absence days, booked days off",
        ),
        (
            "reviews",
            world.reviews,
            "the yearly performance rating (1 to 5), given in March to whoever has been here six months",
        ),
        ("promotions", world.promotions, "every promotion of the people in the master file"),
        ("talent", world.talent, "the talent review, twice a year: whether the manager marked the person as a flight risk"),
        (
            "survey",
            world.survey,
            "the engagement survey of every October, by team; the supplier hides any team with fewer than five answers and never gives answers by person",
        ),
        ("survey_totals", world.survey_totals, "the same survey added up by department"),
        (
            "requisitions",
            world.requisitions,
            "every vacancy: when it opened, when an offer was accepted, the first day, and what the recruiting cost",
        ),
        (
            "pulse",
            world.pulse,
            "satisfaction (0 to 10) of the people in the wellbeing programme and of a comparison panel, before and four months later",
        ),
        (
            "pilot",
            world.pilot,
            "the randomised pilot of January 2025: who was drawn for a stay conversation and who was not",
        ),
        (
            "bands",
            world.bands,
            "market pay by department, level, site and year, from the pay survey the company buys every April",
        ),
    ],
    columns=["table", "frame", "what it is"],
)
exports.insert(1, "rows", [f"{len(f):,}" for f in exports["frame"]])
exports.insert(2, "columns", [f.shape[1] for f in exports["frame"]])
guide(exports.drop(columns="frame"))
display(world.employees.head(4).T)
display(world.monthly.head(4))

# %% [markdown]
# **What the simulator planted, and why it is built this way.** The simulator plays 19 years of working life over a
# fixed set of positions, one month at a time; the first 14 years only give the company a past (tenures, pay
# positions, teams). Three choices make its data behave like HR data instead of like a classroom table:
#
# - **Resigning takes two steps.** A person first starts looking for another job, and only some months later hands
#   in a notice. Pay, career, manager and the rest move the first step. While somebody is looking they are absent
#   more and book more single days off, which is the only trace the systems keep.
# - **Pay drifts.** The market moves every year and the merit budget follows it late, so whoever stays long and is
#   not promoted slides below the market while new colleagues are hired at it.
# - **Nobody records the main causes.** The quality of the manager and a person's own inclination to move are never
#   in any system. A model can only see their shadows.
#
# The table below is the truth every result in this notebook is scored against.

# %%
effects = pd.DataFrame(
    {
        "what moves the monthly chance of starting to look": list(sim.EFFECTS),
        "effect (log scale)": list(sim.EFFECTS.values()),
    }
)
effects["as a multiplier"] = [f"x{np.exp(v):.2f}" if k != "frailty sd" else "" for k, v in sim.EFFECTS.items()]
display(effects)
show_source(
    sim.pay_pressure,
    "How pay enters the truth: the distance to the market, steeper after 6%, heavier for strong performers",
)
show_source(sim.six_month_risk, "From a monthly chance of starting to look to a chance of resigning within six months")
explain(
    "A world with a known truth, the same on every run",
    why="with real HR data nobody knows the true chance that a person resigns, or what a conversation really changes, so a method can never be checked. Here both are written in the simulator, "
    "and the seed makes every run identical, so every number in this notebook can be reproduced and every method can be scored.",
    good="a simulator documented in the project, with its effects stated as numbers and a fixed seed; data with the flaws of the real thing.",
    bad="a clean table with one row per employee and a column that says who left: nobody has that table, and a model built on it has never met a notice period, a rehire or a survey nobody answered.",
    here=f"seed {SEED}. {len(sim.DEPARTMENTS)} departments, {len(world.teams):,} teams, {world.employees['employee_id'].nunique():,} people in five years of exports. Somebody who is looking resigns with a chance of "
    f"{sim.RESIGN:.0%} each month and gives up with {sim.GIVE_UP:.0%}; a person paid 10% under the market is {np.exp(sim.pay_pressure(np.array([0.90]), np.array([0.0])))[0]:.2f} times as likely to start looking "
    f"as one paid at it, and at 15% under, {np.exp(sim.pay_pressure(np.array([0.85]), np.array([0.0])))[0]:.2f} times.",
    plain="the company is invented, but it is invented once and written down, so anybody can check every figure.",
    topics=["seed", "reproducibility"],
)

# %% [markdown]
# **What is wrong with the exports.** The master file was written by people in a hurry and by a system that replaced
# another. Each flaw below is found and repaired by the code in `src/people.py`, and one of them is a trap: the
# free-text reason for leaving has thirteen spellings, and the word *involuntary* contains *vol*.

# %%
emp, mon, repairs = pp.clean(world.employees, world.monthly, sim.EXPORT_DATE)
guide(repairs.assign(rows=repairs["rows"].map("{:,}".format)))
reasons = (
    world.employees.drop_duplicates("employee_id")["termination_reason"]
    .value_counts()
    .rename_axis("reason as typed")
    .reset_index(name="people")
)
reasons["read as"] = pp.leave_type(
    reasons["reason as typed"], pd.Series(pd.NaT, index=reasons.index), pd.Series(40, index=reasons.index)
)
display(reasons)
truth_type = emp.merge(hidden["people"][["employee_id", "leave_type"]], on="employee_id", suffixes=("", "_true"))
typed_right = float((truth_type["leave_type"] == truth_type["leave_type_true"]).mean())
leak_view = world.employees[pp.LEAK_COLUMNS].describe(include="all").T[["count", "unique", "top"]]
display(leak_view)
explain(
    "Dirty exports, repaired in the open",
    why="every repair changes who counts as a leaver and when, and the label of the whole project is built from those two things. A repair that is not written down cannot be checked.",
    good="each flaw counted, with the rule used to fix it, and a check of the result against something independent.",
    bad="dropping rows that look odd without counting them, or reading the reason for leaving with a pattern nobody tested.",
    here=f"{repairs['rows'].iloc[0]:,} rows were exported twice, {int(hidden['flaws']['birth year 1900'])} people were born in 1900, {int(hidden['flaws']['hired after leaving'])} were hired after they left, "
    f"{int(hidden['flaws']['leavers without a reason'])} left without a reason on file and {int(hidden['flaws']['salaries typed per month']) + int(hidden['flaws']['salaries with a zero too many'])} monthly salaries "
    f"were typed wrong. After the repairs the way of leaving agrees with the simulator's own record for {typed_right:.1%} of the people. Four columns of the master file ({', '.join(pp.LEAK_COLUMNS)}) are filled in after "
    f"somebody leaves; chapter 6 shows what happens to a model that is allowed to read them.",
    plain="the files were messy in the ways real HR files are, each mess was counted and fixed, and the fix was checked.",
)

# %% [markdown]
# **Three kinds of missing value.** A gap is harmless or dangerous depending on why it is there. The exports have one
# of each kind, and the simulator knows which is which.

# %%
come_in = emp["work_mode"] != "Remote"
gap_commute = emp[come_in].assign(missing=lambda f: f["commute_km"].isna())
commute_test = stats.chi2_independence(
    pd.crosstab(
        gap_commute["department"].where(gap_commute["department"].isin(sim.DEPARTMENTS[:6]), "Other"),
        gap_commute["missing"],
    )
)
due_2025 = mon[mon["month"] == "2025-03-31"].merge(emp[["employee_id", "department", "hire_date"]], on="employee_id")
due_2025 = due_2025[due_2025["hire_date"] < "2024-09-01"]
due_2025["no_review"] = ~due_2025["employee_id"].isin(world.reviews.loc[world.reviews["year"] == 2025, "employee_id"])
review_gap = due_2025.groupby(due_2025["department"].eq("Field Services"))["no_review"].mean()
enps_seen = pp.enps(world.survey_totals)
enps_true = pd.DataFrame(hidden["enps"]).T
missing_kinds = pd.DataFrame(
    {
        "kind": ["Missing completely at random (MCAR)", "Missing at random (MAR)", "Missing not at random (MNAR)"],
        "where": [
            "commute distance of people who come to a site",
            "performance rating of 2025",
            "answers to the engagement survey",
        ],
        "evidence": [
            f"missing for {gap_commute['missing'].mean():.1%}, the same in every department (chi-square p {stats.fmt_p(commute_test.p)}, Cramér's V {commute_test.effect:.3f})",
            f"missing for {review_gap[True]:.1%} of Field Services against {review_gap[False]:.1%} elsewhere: it depends on something we can see, the department",
            f"{enps_seen['response rate'].mean():.0%} answer; the eNPS of those who answer is {enps_true['answered'].mean():+.1f} and that of everybody is {enps_true['everyone'].mean():+.1f} (only the simulator knows the second)",
        ],
        "what is done": [
            "filled with the median inside the model pipeline, with a flag; nothing is lost but precision",
            "filled with the median, with a flag; the department is in the model, so the gap does not bias it",
            "cannot be repaired from the data; the survey is used by team, with its response rate as an input of its own",
        ],
    }
)
guide(missing_kinds)
explain(
    "Why a value is missing decides what can be done about it",
    why="filling a gap with an average is safe only when the gap does not depend on the value that is missing. The same repair on the wrong kind of gap builds a bias into everything that follows.",
    good="each gap classified by how it arises, with evidence, and a repair that fits the kind.",
    bad="one fill-in rule for every column; or reading a survey as if those who did not answer felt the same as those who did.",
    here=f"the commute is missing by accident (no address on file) and the rating is missing in one department, both safe to fill. The survey is different: people who are looking for another job answer "
    f"less, so the published eNPS is {enps_true['answered'].mean() - enps_true['everyone'].mean():.1f} points too high on average over the five years and no arithmetic on the answers can recover that. This is why a low response rate in a team "
    f"is given to the model as a signal instead of being treated as a nuisance.",
    plain="some blanks are accidents and can be filled in; the survey's blanks are people who chose not to answer, and their silence means something.",
)

# %% [markdown]
# **Does the invented company behave like a real one?** A simulator can be internally consistent and still describe
# a company that could not exist. The check below puts its totals next to public statistics for the United States.
# They are national averages: a single services company is not expected to match them, only to stay near them and to
# differ for reasons that can be named.

# %%
turn = pp.turnover(emp, mon)
by_month = pp.monthly_turnover(emp, mon)
recruit = pp.recruiting(world.requisitions)
tenure_now = (
    pd.Timestamp(sim.EXPORT_DATE)
    - emp.loc[emp["termination_date"].isna() | (emp["termination_date"] > sim.EXPORT_DATE), "hire_date"]
).dt.days / 365.25
lost_time = float(mon["absence_days"].sum() / (mon["fte"] * pp.SCHEDULED_DAYS).sum())
recent = turn.loc[[2025, 2026]]
company = [
    f"{(recent['Resignation'] * recent['average headcount']).sum() / (recent['Total'] * recent['average headcount']).sum():.1%} in 2025 and 2026",
    f"{by_month.loc['2025':, 'resignation rate'].mean():.2%} in 2025 and 2026",
    f"{tenure_now.median():.1f}",
    f"{(tenure_now <= 1).mean():.1%}",
    f"{lost_time:.1%}",
    f"{recruit.loc['Company', 'time_to_hire']:.0f}",
    usd(recruit.loc["Company", "cost_per_hire"]),
]
reading = [
    "higher: one restructuring in five years, so few layoffs",
    "lower than the country, which includes restaurants and shops",
    "lower: two in five people work in support and operations, where few stay long",
    "in line",
    "a little higher: most staff are paid by the hour and work on site",
    "in line",
    "in line",
]
check = pp.BENCHMARKS.assign(**{"this company": company, "reading": reading})
check["source"] = [f"[{s}]({u})" for s, u in zip(check["source"], check.pop("link"))]
guide(check[["measure", "public figure", "this company", "reading", "source"]])
explain(
    "A sanity check against the outside world",
    why="a data scientist reading this project should be able to believe the data before believing any model. If one person in two resigned every year, or vacancies were filled in a week, nothing learned here "
    "would carry over to a real company.",
    good="totals of the same order as public figures, with differences that follow from what the company is.",
    bad="rates set by taste and never compared with anything; or a simulator tuned to hit every public figure exactly, which would be a copy of the average and not a company.",
    here=f"about {by_month.loc['2025':, 'resignation rate'].mean():.1%} of staff resign in a month, half of all current employees have been here less than {tenure_now.median():.1f} years, a vacancy takes "
    f"{recruit.loc['Company', 'time_to_hire']:.0f} days to an accepted offer and {usd(recruit.loc['Company', 'cost_per_hire'])} to recruit. Resignations fell from {turn.loc[2022, 'Resignation']:.1%} of staff in 2022 "
    f"to {turn.loc[2026, 'Resignation']:.1%} in 2026, as they did in the country after the hiring rush of 2022.",
    plain="the company is made up, but its numbers are the numbers of a company that could exist.",
)


# %% [markdown]
# ## 4 · First look: the HR scorecard (EDA)
#
# Before any model, the five indicators an HR department reports every quarter: turnover, time to hire, cost per
# hire, absenteeism and eNPS. Each is computed from the exports with its definition stated, because each has at
# least two definitions in use and a figure without one cannot be compared with anything.

# %%
chapter("4 · First look: the HR scorecard (EDA)")
fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
axes[0].plot(by_month.index, by_month["resignation rate"], color=GREY, lw=1, label="resignations in the month")
axes[0].plot(
    by_month.index, by_month["resignations, 12 months"] / 12, color=BLUE, lw=2.4, label="average of the last 12 months"
)
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
axes[0].set(title="Resignations per month, as a share of staff", ylim=(0, None))
axes[0].legend(frameon=False, loc="upper right")
kinds = ["Resignation", "Dismissal", "Layoff", "Retirement"]
bottom = np.zeros(len(turn))
for kind, colour in zip(kinds, (BLUE, ORANGE, AMBER, GREEN)):
    axes[1].bar(turn.index.astype(str), turn[kind], bottom=bottom, color=colour, label=kind.lower() + "s", width=0.62)
    bottom += turn[kind].to_numpy()
for x, total in enumerate(turn["Total"]):
    axes[1].text(x, total + 0.004, f"{total:.1%}", ha="center", fontsize=8.5, color=INK)
axes[1].yaxis.set_major_formatter(pct_axis)
axes[1].set(title="Turnover rate by year and way of leaving", ylim=(0, turn["Total"].max() * 1.32))
axes[1].legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
plt.tight_layout()
plt.show()
display(turn.assign(**{k: turn[k].map("{:.1%}".format) for k in kinds + ["Total"]}).round(0))
explain(
    "Turnover rate: how many people leave, and how",
    why="it is the indicator this project tries to move, and it hides four different things. A resignation is a decision of the employee that the company might have changed; a dismissal, a layoff or a retirement "
    "is not. Adding them into one number and trying to predict it would mix what can be prevented with what was decided on purpose.",
    good="a rate with its definition (here: people who left in the year over the average month-end headcount), split by way of leaving, and read as a trend over months and not from one month.",
    bad="one number for all exits; a rate over the headcount of a single day; or reading a month-to-month wiggle as news.",
    here=f"in {YEAR} the company lost {turn.loc[YEAR, 'Total']:.1%} of its people: {turn.loc[YEAR, 'Resignation']:.1%} resigned, {turn.loc[YEAR, 'Dismissal']:.1%} were dismissed and "
    f"{turn.loc[YEAR, 'Retirement']:.1%} retired. Resignations fell every year from {turn.loc[2022, 'Resignation']:.1%} in 2022, when everybody was hiring. The bump of late 2024 in the right panel is a "
    f"restructuring in Sales and Marketing ({turn.loc[2024, 'Layoff']:.1%} of staff). Months differ a lot (the grey line): March, after the bonus, is the month people move.",
    plain="about one person in six resigns every year, fewer than three years ago; the model is asked about resignations only, because those are the exits a conversation can change.",
    topics=["staff turnover rate", "EDA"],
)

# %%
history = pp.History(mon)
table = rt.design(
    pp.learning_table(emp, history, world, pp.snapshot_dates(sim.SNAPSHOT_YEARS))
)  # one row per person and prediction date; chapter 6 explains how it is built
past = table[table["date"] < f"{YEAR}-01-01"]  # nothing of the exam year is looked at in this chapter
by_dept = pp.turnover(emp, mon, by="department").loc[2025].sort_values("Resignation")
large = by_dept[by_dept["average headcount"] >= 100]
hired = emp[emp["hire_date"] >= "2022-01-01"].copy()
last_day = hired["termination_date"].fillna(pd.Timestamp(sim.EXPORT_DATE)).clip(upper=pd.Timestamp(sim.EXPORT_DATE))
hired["months"] = (last_day - hired["hire_date"]).dt.days / 30.44
hired["resigned"] = (hired["leave_type"] == "Resignation") & (hired["termination_date"] <= sim.EXPORT_DATE)


def still_here(months: np.ndarray, resigned: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Kaplan-Meier: share of hires who have not resigned by each month, counting people only while they could be seen."""
    alive = np.ones(len(grid))
    share = 1.0
    for k, month in enumerate(grid[1:], start=1):
        at_risk = (months >= grid[k - 1]).sum()
        events = (resigned & (months >= grid[k - 1]) & (months < month)).sum()
        share *= 1 - events / max(at_risk, 1)
        alive[k] = share
    return alive


month_grid = np.arange(0, 49)
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.0))
axes[0].barh(large.index, large["Resignation"], color=BLUE)
axes[0].xaxis.set_major_formatter(pct_axis)
axes[0].set(title="Resignations in 2025, departments of 100 people or more")
for name, colour in (("Customer Support", BLUE), ("Sales", ORANGE), ("Technology", GREEN), ("Finance", AMBER)):
    rows = hired["department"] == name
    axes[1].step(
        month_grid,
        still_here(hired.loc[rows, "months"].to_numpy(), hired.loc[rows, "resigned"].to_numpy(), month_grid),
        where="post",
        color=colour,
        lw=2,
        label=name,
    )
axes[1].yaxis.set_major_formatter(pct_axis)
axes[1].set(
    title="Share of people hired since 2022 who have not resigned", xlabel="months since the first day", ylim=(0.3, 1.02)
)
axes[1].legend(frameon=False)
plt.tight_layout()
plt.show()
support = hired["department"] == "Customer Support"
keep_curve = still_here(hired.loc[support, "months"].to_numpy(), hired.loc[support, "resigned"].to_numpy(), month_grid)
tenure_rate = past.groupby(pd.cut(past["tenure_months"], [0, 3, 12, 24, 48, 96, 600]), observed=True)["leaves"].mean()
explain(
    "Where and when people resign",
    why="a company-wide rate hides that turnover lives in a few places and at a certain moment of a career. Both shape everything after: the baseline rule is built on them, and a model has to beat them to be worth anything.",
    good="rates by group with enough people behind each, and a curve over tenure that counts people only while they can be observed: somebody hired last month has not 'survived' four years.",
    bad="comparing the share of leavers among old hires and new hires as if both had had the same time to leave.",
    here=f"Customer Support loses {by_dept.loc['Customer Support', 'Resignation']:.0%} of its people a year to resignations and Finance {by_dept.loc['Finance', 'Resignation']:.0%}. Of the people hired into Customer Support, "
    f"{1 - keep_curve[12]:.0%} have resigned within a year and {1 - keep_curve[24]:.0%} within two. On any given date, {tenure_rate.iloc[1]:.1%} of the people with 3 to 12 months of tenure resign in the next six "
    f"months, against {tenure_rate.iloc[-1]:.1%} of those with more than eight years. The curve (a Kaplan-Meier estimate) drops fastest in the first two years and then flattens: the people who are left are the ones who stay.",
    plain="most resignations come from a few departments and from people in their first two years; that is the common knowledge any list has to improve on.",
)

# %%
recruit_dept = recruit.drop("Company").sort_values("time_to_hire")
recruit_dept = recruit_dept[recruit_dept["hires"] >= 150]
hired_reqs = world.requisitions[world.requisitions["hired_employee_id"].notna()]
parts_cost = hired_reqs.groupby("source")[pp.COST_COLUMNS].mean()
fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.9))
axes[0].barh(recruit_dept.index, recruit_dept["time_to_fill"], color=GREY, label="to the first day (time to fill)")
axes[0].barh(recruit_dept.index, recruit_dept["time_to_hire"], color=BLUE, label="to an accepted offer (time to hire)")
axes[0].set(title="Days from opening a vacancy (median)")
axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
left = np.zeros(len(parts_cost))
for column, colour in zip(pp.COST_COLUMNS, (BLUE, ORANGE, GREEN, AMBER, PINK)):
    axes[1].barh(parts_cost.index, parts_cost[column], left=left, color=colour, label=column.replace("_", " "))
    left += parts_cost[column].to_numpy()
axes[1].xaxis.set_major_formatter(usd_axis)
axes[1].set(title="Recruiting cost per hire, by how the person was found")
axes[1].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()
cost_by_source = parts_cost.sum(axis=1)
open_now = int(world.requisitions["hired_employee_id"].isna().sum())
explain(
    "Time to hire and cost per hire: what an empty chair costs",
    why="these two indicators are what turns a resignation into money. They also have rival definitions: 'time to hire' here runs from the day the vacancy is opened to the day an offer is accepted, "
    "'time to fill' to the person's first day; cost per hire is the recruiting cost only (advertising, agency fees, referral bonuses, recruiters' time, screening) divided by hires.",
    good="medians for times (a few vacancies stay open for months and would drag an average), the definition next to the number, and the cost broken into its parts.",
    bad="an average time inflated by a handful of vacancies; or a cost per hire that silently includes salaries or training, so it cannot be compared with anybody's benchmark.",
    here=f"across {int(recruit.loc['Company', 'hires']):,} hires in five years, an offer is accepted {recruit.loc['Company', 'time_to_hire']:.0f} days after the vacancy opens and the person starts after "
    f"{recruit.loc['Company', 'time_to_fill']:.0f}; in Technology it takes {recruit.loc['Technology', 'time_to_hire']:.0f} and {recruit.loc['Technology', 'time_to_fill']:.0f}. Recruiting costs "
    f"{usd(recruit.loc['Company', 'cost_per_hire'])} per hire on average but {usd(recruit.loc['Company', 'median_cost'])} at the median: one hire in seven comes through an agency and costs "
    f"{usd(cost_by_source['Agency'])}, against {usd(cost_by_source['Referral'])} for a referral. {open_now:,} vacancies were still open on the day of the export.",
    plain="replacing somebody takes about two months and five thousand dollars before the new person has done any work.",
    topics=["time to hire", "cost per hire"],
)

# %%
absent_dept = pp.absenteeism(mon, emp).sort_values()
absent_dept = absent_dept[absent_dept.index.isin(large.index)]
by_calendar = (
    mon.assign(m=mon["month"].dt.month)
    .groupby("m")
    .apply(lambda f: f["absence_days"].sum() / (f["fte"] * pp.SCHEDULED_DAYS).sum())
)
enps_dept = pp.enps(world.survey_totals[world.survey_totals["year"] == 2025], "department")
enps_dept = enps_dept[enps_dept["responses"] >= 60].sort_values("eNPS")
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
axes[0].barh(absent_dept.index, absent_dept, color=BLUE)
axes[0].xaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
axes[0].set(title="Absenteeism by department")
axes[1].plot(enps_seen.index, enps_true["answered"], color=BLUE, lw=2.2, marker="o", label="those who answered (published)")
axes[1].plot(
    enps_seen.index,
    enps_true["everyone"],
    color=ORANGE,
    lw=2.2,
    marker="o",
    ls="--",
    label="everybody (only the simulator knows)",
)
axes[1].axhline(0, color=INK, lw=0.8)
axes[1].set(
    title="eNPS by year",
    xticks=enps_seen.index,
    ylim=(min(enps_true["everyone"].min(), 0) - 4, enps_true["answered"].max() + 6),
)
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
axes[2].barh(enps_dept.index, enps_dept["eNPS"], color=np.where(enps_dept["eNPS"] >= 0, "C0", "C1"))
axes[2].axvline(0, color=INK, lw=0.8)
axes[2].set(title="eNPS in 2025, by department")
plt.tight_layout()
plt.show()
seen_2025 = enps_seen.loc[2025]
explain(
    "Absenteeism and eNPS: two indicators that are also warnings",
    why="absenteeism (unplanned absence days over scheduled days) and the employee net promoter score (share who would recommend the company as a place to work, answering 9 or 10, minus share answering 0 to 6) "
    "are reported as results. Both are also early signs of resignations, and both can mislead.",
    good="absenteeism read next to the kind of work (shifts on site are not office work); eNPS read with its response rate, by groups large enough to hide nobody, and as a trend.",
    bad="comparing the absenteeism of a warehouse with that of an office; celebrating an eNPS without asking who did not answer; or reporting it for a team of six.",
    here=f"{lost_time:.1%} of scheduled days are lost to unplanned absences, from {absent_dept.iloc[0]:.1%} in {absent_dept.index[0]} to {absent_dept.iloc[-1]:.1%} in {absent_dept.index[-1]}, and "
    f"{by_calendar.max() / by_calendar.min() - 1:.0%} more in winter than in the best month. The eNPS of 2025 was {seen_2025['eNPS']:+.1f} with {seen_2025['response rate']:.0%} answering: "
    f"{seen_2025['promoters'] / seen_2025['responses']:.0%} promoters minus {seen_2025['detractors'] / seen_2025['responses']:.0%} detractors. Counting the people who did not answer it would have been "
    f"{enps_true.loc[2025, 'everyone']:+.1f}: the survey flatters the company by {enps_true.loc[2025, 'answered'] - enps_true.loc[2025, 'everyone']:.0f} points every year, because unhappy people answer less.",
    plain="people miss about one day in fifty, more where the work is in shifts; and the survey score looks better than the truth because the unhappiest do not fill it in.",
    topics=["absenteeism", "eNPS"],
)

# %%
pay_bins = pd.cut(
    past["pay_position"],
    [0, 0.85, 0.90, 0.95, 1.0, 1.05, 2],
    labels=["under 85%", "85 to 90%", "90 to 95%", "95 to 100%", "100 to 105%", "over 105%"],
)
tenure_bins = pd.cut(
    past["tenure_months"],
    [0, 6, 12, 24, 48, 96, 600],
    labels=["under 6 m", "6 to 12 m", "1 to 2 y", "2 to 4 y", "4 to 8 y", "over 8 y"],
)
by_pay, by_tenure = past.groupby(pay_bins, observed=True)["leaves"].agg(["mean", "size"]), past.groupby(
    tenure_bins, observed=True
)["leaves"].agg(["mean", "size"])
newer = past["tenure_months"] < 24
pay_new, pay_old = (
    past[newer].groupby(pay_bins[newer], observed=True)["leaves"].mean(),
    past[~newer].groupby(pay_bins[~newer], observed=True)["leaves"].mean(),
)
pay_by_tenure = past.groupby(tenure_bins, observed=True)["pay_position"].mean()
by_group = past.groupby(["age_band", "gender"], observed=True)["leaves"].mean().unstack()
base_rate = float(past["leaves"].mean())
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), sharey=True)
width = 0.38
axes[0].bar(np.arange(len(by_pay)) - width / 2, pay_new, width=width, color=BLUE, label="first two years")
axes[0].bar(np.arange(len(by_pay)) + width / 2, pay_old, width=width, color=GREEN, label="two years or more")
axes[0].plot(np.arange(len(by_pay)), by_pay["mean"], color=INK, lw=1.4, marker="o", ms=4, label="everybody")
axes[0].set(
    title="Resign within six months, by pay against the market", xticks=np.arange(len(by_pay)), xticklabels=by_pay.index
)
axes[0].legend(frameon=False, fontsize=8)
axes[1].bar(by_tenure.index.astype(str), by_tenure["mean"], color=BLUE, width=0.7)
axes[1].set(title="by tenure")
for ax in axes[:2]:
    ax.axhline(base_rate, color=INK, lw=1, ls=":")
    ax.tick_params(axis="x", labelsize=8)
axes[0].yaxis.set_major_formatter(pct_axis)
for k, (sex, colour, label) in enumerate((("F", ORANGE, "women"), ("M", BLUE, "men"))):
    axes[2].bar(np.arange(len(by_group)) + (k - 0.5) * width, by_group[sex], width=width, color=colour, label=label)
axes[2].axhline(base_rate, color=INK, lw=1, ls=":")
axes[2].set(title="by age and gender", xticks=np.arange(len(by_group)), xticklabels=by_group.index)
axes[2].tick_params(axis="x", labelsize=8)
axes[2].legend(frameon=False)
plt.tight_layout()
plt.show()
by_sex = past.groupby("gender")["leaves"].mean()
sex_within = (
    past.groupby(["department", "gender"])["leaves"].mean().unstack().loc[["Customer Support", "Operations", "Technology"]]
)
women_share = past.groupby("department")["gender"].apply(lambda g: (g == "F").mean())
explain(
    "Who resigns: pay, tenure, age",
    why="these three pictures say what a list will look like before any model exists: whatever ranks people by risk will rank the recent and the young first. The first panel is a warning about reading one variable "
    "at a time, and the third is the reason chapter 10 exists.",
    good="rates by band with the overall rate drawn for reference (the dotted line), from dates before the exam year only, and split by a second variable when two of them move together.",
    bad="concluding from the black line that pay hardly matters; looking at the exam year 'just to explore'; or dropping age and gender from the exploration because the model will not use them: what the model "
    "must not use is exactly what has to be watched.",
    here=f"on an average date {base_rate:.1%} of the staff resign within six months. Taken over everybody (the black line), pay seems to matter little: {by_pay['mean'].iloc[0]:.1%} resign below 85% of market pay and "
    f"{by_pay['mean'].iloc[-1]:.1%} above 105%. But pay and tenure move together: new people are hired at the market ({pay_by_tenure.iloc[0]:.0%} of it on average) and leave a lot, and people who stayed eight years "
    f"have slid to {pay_by_tenure.iloc[-1]:.0%} and leave little. Inside each group the picture is clear: in the first two years, {pay_new.iloc[0]:.0%} of those under 85% resign against {pay_new.iloc[-1]:.0%} of those "
    f"over 105%; after two years, {pay_old.iloc[0]:.1%} against {pay_old.iloc[-1]:.1%}. Under 30, {past.loc[past['age_band'] == 'Under 30', 'leaves'].mean():.1%} resign; at 50 and over, "
    f"{past.loc[past['age_band'] == '50 and over', 'leaves'].mean():.1%}. Women resign more than men ({by_sex['F']:.1%} against "
    f"{by_sex['M']:.1%}), but not inside a department: in Customer Support it is {sex_within.loc['Customer Support', 'F']:.1%} and {sex_within.loc['Customer Support', 'M']:.1%}. The gap comes from where women work "
    f"({women_share['Customer Support']:.0%} of Customer Support, {women_share['Technology']:.0%} of Technology). The simulator confirms it: gender has no effect of its own on leaving, age does.",
    plain="new and young people leave more, and so do underpaid people once you compare them with colleagues of the same seniority. Women leave more only because more of them work where everybody leaves more.",
)

# %%
dept_test = stats.chi2_independence(
    pd.crosstab(past["department"].where(past["department"].isin(large.index), "Small departments"), past["leaves"])
)
mode_test = stats.chi2_independence(pd.crosstab(past["work_mode"], past["leaves"]))
one_date = past[past["date"] == past["date"].max()]  # one row per person, so that rows are independent
absent_test = stats.mann_whitney(
    one_date.loc[one_date["leaves"], "absence_per_month"].to_numpy(),
    one_date.loc[~one_date["leaves"], "absence_per_month"].to_numpy(),
)
pay_d = stats.cohen_d(
    one_date.loc[one_date["leaves"], "pay_position"].to_numpy(),
    one_date.loc[~one_date["leaves"], "pay_position"].to_numpy(),
)
first_years = one_date[one_date["tenure_months"] < 24]
pay_d_new = stats.cohen_d(
    first_years.loc[first_years["leaves"], "pay_position"].to_numpy(),
    first_years.loc[~first_years["leaves"], "pay_position"].to_numpy(),
)
days_to_hire = hired_reqs.assign(days=(hired_reqs["offer_accepted"] - hired_reqs["opened"]).dt.days)
hire_groups = {name: np.log(g["days"].to_numpy()) for name, g in days_to_hire.groupby("department") if len(g) >= 150}
eta, omega = groups.eta_squared(hire_groups)
hire_anova = groups.welch_anova(hire_groups)
sizes = pd.DataFrame(
    {
        "question": [
            "Does the department tell who resigns?",
            "Does where people work (site, hybrid, remote)?",
            "Are those who resign absent more before?",
            "Are they paid lower against the market?",
            "Does the department explain how long a vacancy takes?",
        ],
        "effect size": ["Cramér's V", "Cramér's V", "rank-biserial r", "Cohen's d", "eta squared"],
        "value": [
            f"{dept_test.effect:.3f}",
            f"{mode_test.effect:.3f}",
            f"{absent_test.effect:.3f}",
            f"{pay_d:+.3f} for everybody, {pay_d_new:+.3f} in the first two years",
            f"{eta:.3f}",
        ],
        "size": [
            dept_test.effect_size,
            mode_test.effect_size,
            absent_test.effect_size,
            f"{stats.magnitude(pay_d, 'd')}, {stats.magnitude(pay_d_new, 'd')}",
            groups.eta_magnitude(eta),
        ],
        "p-value of the test": [
            stats.fmt_p(dept_test.p),
            stats.fmt_p(mode_test.p),
            stats.fmt_p(absent_test.p),
            "",
            stats.fmt_p(hire_anova.p),
        ],
        "what it means here": [
            "the department alone separates leavers from stayers only weakly: most of the difference is inside departments",
            "almost nothing: where people work matters through the commute, not by itself",
            f"in {absent_test.extra['p_a_greater']:.0%} of pairs of one leaver and one stayer, the leaver had more absence days",
            "no difference over everybody, because the underpaid are the long-serving; among people of similar tenure those who resign are paid lower",
            f"{eta:.0%} of the differences in days to an accepted offer (on a log scale) go with the department: the one strong link in this table",
        ],
    }
)
guide(sizes, topics=["Cramér's V", "rank-biserial r", "Cohen's d", "eta squared"])
explain(
    "Significant is not the same as large",
    why=f"with {len(past):,} rows every difference is 'significant'. A p-value says that a difference is not luck; an effect size says whether it is big enough to build anything on. Each kind of comparison has its own.",
    good="every p-value next to an effect size with its conventional reading (negligible, small, medium, large).",
    bad="a list of stars and p-values, from which the reader concludes that every variable matters a lot.",
    here=f"the department has a p-value under 0.001 and a Cramér's V of {dept_test.effect:.2f}: real and weak. Absences give a rank-biserial of {absent_test.effect:.2f}, pay a Cohen's d of {pay_d_new:.2f} once tenure "
    f"is comparable, and where people work gives nothing (p {stats.fmt_p(mode_test.p)}). The only large effect is not about resignations: the department explains {eta:.0%} of how long a vacancy takes. No single "
    f"variable separates the people who resign from the rest. That is what real attrition data looks like, and it sets expectations for chapter 7: a model can combine many weak signals, it will not find a strong one.",
    plain="lots of things are related to leaving, each of them a little. Anyone who expects a model to point at leavers with certainty has not looked at the data.",
)


# %% [markdown]
# ## 5 · Three questions from HR, three tests
#
# HR came with three questions that no model is needed for, only the right test. Each has a trap: a department too
# small for the usual test, a profile made of measurements that move together, and a programme judged by comparing
# people with themselves.
#
# ### 5.1 · "Internal Audit lost 4 of its 23 people. Is something wrong there?"
#
# The seven smallest departments have 12 to 46 people. In a group that size one resignation moves the rate by several
# points, so a high rate may be bad luck. The question is asked about what happened in 2026 and is answered from the
# HR master file; it has nothing to do with the model, whose exam data stays closed until chapter 8.

# %%
chapter("5 · Three questions from HR, three tests")
on_books = mon[mon["month"] == f"{YEAR - 1}-12-31"].merge(
    emp[["employee_id", "department", "leave_type", "resignation_notice_date"]], on="employee_id"
)
on_books = on_books[~(on_books["resignation_notice_date"] < f"{YEAR}-01-01")]  # not already on notice
on_books["resigned"] = (on_books["leave_type"] == "Resignation") & (on_books["resignation_notice_date"].dt.year == YEAR)
office_rest = [
    d for d in sim.OFFICE if d not in sim.SMALL
]  # the larger office functions: the fair comparison for a small office department
rest = on_books[on_books["department"].isin(office_rest)]
rest_yes, rest_n = int(rest["resigned"].sum()), len(rest)
true_risk_2026 = (
    pd.concat([hidden["snapshots"][f"{YEAR}-01-01"], hidden["snapshots"][f"{YEAR}-07-01"]])
    .merge(emp[["employee_id", "department"]], on="employee_id")
    .groupby("department")["true_risk"]
    .mean()
)
rows = []
for name in sim.SMALL:
    group = on_books[on_books["department"] == name]
    yes, n = int(group["resigned"].sum()), len(group)
    square = np.array([[yes, n - yes], [rest_yes, rest_n - rest_yes]])
    expected = st.contingency.expected_freq(square).min()
    exact = st.fisher_exact(square)
    ratio = st.contingency.odds_ratio(square, kind="conditional")
    low, high = ratio.confidence_interval(0.95)
    interval = st.binomtest(yes, n).proportion_ci(0.95, method="exact")
    rows.append({"department": name, "people": n, "resigned": yes, "rate": yes / n, "low": interval.low, "high": interval.high, "smallest expected count": expected, "odds ratio": ratio.statistic,
                 "or low": low, "or high": high, "relative risk": (yes / n) / (rest_yes / rest_n), "p (Fisher)": exact.pvalue, "p (chi-square)": st.chi2_contingency(square, correction=False)[1],
                 "true risk against the office": true_risk_2026[name] / true_risk_2026[office_rest].mean()})  # fmt: skip
small = pd.DataFrame(rows).set_index("department")
small["p (Holm)"] = groups.holm(small["p (Fisher)"].to_numpy())
small["verdict"] = np.where(
    small["p (Holm)"] < 0.05,
    "different",
    np.where(small["p (Fisher)"] < 0.05, "only before correcting", "cannot be told from luck"),
)


def fisher_power(
    n: int, rate: float, n_ref: int, rate_ref: float, alpha: float = 0.05, draws: int = 1500, seed: int = 0
) -> float:
    """How often Fisher's test would notice a department of n people whose true rate is `rate`, against a reference group."""
    rng = np.random.default_rng(seed)
    a, b = rng.binomial(n, rate, draws), rng.binomial(n_ref, rate_ref, draws)
    return float(np.mean([st.fisher_exact([[x, n - x], [y, n_ref - y]]).pvalue < alpha for x, y in zip(a, b)]))


office_rate = rest_yes / rest_n
power = pd.DataFrame(
    {
        f"{k} times the office rate": {n: fisher_power(n, k * office_rate, rest_n, office_rate) for n in (12, 27, 46, 100)}
        for k in (2, 3, 4)
    }
).rename_axis("people in the department")
fig, ax = plt.subplots(figsize=(8.6, 3.6))
order = small.sort_values("rate")
colours = [ORANGE if v == "different" else BLUE for v in order["verdict"]]
ax.hlines(order.index, order["low"], order["high"], color=INK, lw=1.2)
ax.scatter(order["rate"], order.index, c=colours, s=60, zorder=3)
ax.axvline(office_rate, color=GREY, ls="--", lw=1.4)
ax.text(office_rate + 0.005, -0.75, f"other office functions: {office_rate:.1%}", fontsize=8.5, color=INK, va="top")
for name, row in order.iterrows():
    ax.text(row["high"] + 0.01, name, f"{row['resigned']:.0f} of {row['people']:.0f}", va="center", fontsize=8.5, color=INK)
ax.xaxis.set_major_formatter(pct_axis)
ax.set(
    title=f"Resignations in {YEAR} in the seven small departments, with exact 95% intervals",
    xlim=(0, min(1, order["high"].max() + 0.14)),
    ylim=(-1.1, len(order) - 0.5),
)
plt.tight_layout()
plt.show()
view = small.assign(
    rate=small["rate"].map("{:.0%}".format),
    **{
        "odds ratio (95% interval)": [
            f"{r['odds ratio']:.1f} ({r['or low']:.1f} to {r['or high']:.1f})" for _, r in small.iterrows()
        ]
    },
)
view = view[
    [
        "people",
        "resigned",
        "rate",
        "smallest expected count",
        "relative risk",
        "odds ratio (95% interval)",
        "p (chi-square)",
        "p (Fisher)",
        "p (Holm)",
        "verdict",
        "true risk against the office",
    ]
]
display(view.round(3))
display(power.round(2))
flagged, raw_only = list(small.index[small["verdict"] == "different"]), list(
    small.index[small["verdict"] == "only before correcting"]
)
changed = hidden["changed department"]
planted = small.loc[changed]
top = small.sort_values("p (Fisher)").iloc[0]
low_expected = int((small["smallest expected count"] < 5).sum())
after_holm = (
    f"only {flagged[0]} stands"
    if len(flagged) == 1
    else (", ".join(flagged) + " stand") if flagged else "no department stands"
)
without_holm = f"; {', '.join(raw_only)} would have been flagged without it" if raw_only else ""
others = [d for d in small.index if d != changed and small.loc[d, "true risk against the office"] >= 1.5]
other_note = (
    (
        " It also knows of milder differences that no test could see: "
        + "; ".join(
            f"{d}, {small.loc[d, 'true risk against the office']:.1f} times ({small.loc[d, 'resigned']:.0f} of {small.loc[d, 'people']:.0f} resigned)"
            for d in others
        )
        + "."
    )
    if others
    else ""
)
expected_planted = float(true_risk_2026[changed] * 2 * planted["people"])  # two half-years of the simulator's own risk
top_ratio = float(top["true risk against the office"])
top_note = (
    f" And {top.name}, the department the smallest p-value pointed at, has a true risk {top_ratio:.1f} times the office's: its {top['resigned']:.0f} resignations were {'chance, not a sign of anything' if top_ratio < 1.2 else 'partly chance'}."
    if top.name != changed
    else ""
)
explain(
    "Fisher's exact test: is a small department's turnover more than luck?",
    why="the usual test for two rates (chi-square) relies on an approximation that needs at least five expected cases in every cell of the two-by-two table. A department of 20 people in which two resignations "
    "are expected does not have them. Fisher's test needs no approximation: it counts, among all the ways the resignations could have fallen, how many are as lopsided as what happened. And when seven "
    "departments are looked at and the worst one is picked, the p-values have to be corrected (Holm), or one of the seven would look guilty by chance about one time in three.",
    good="an exact test when expected counts are small, an odds ratio or a relative risk with its interval (in small groups it is always wide), a correction for the number of groups looked at, and an honest "
    "statement of how big a difference the test could have noticed at all.",
    bad="ranking small departments by their turnover rate and sending HR to the top one; or reading 'not significant' as 'nothing is wrong there'.",
    here=f"the larger office functions lost {office_rate:.1%} of their people to resignations in {YEAR}. In {low_expected} of the 7 small departments fewer than five resignations were expected, so chi-square is not "
    f"valid. {changed} lost {planted['resigned']:.0f} of {planted['people']:.0f}: {planted['relative risk']:.1f} times the office rate, odds ratio {planted['odds ratio']:.1f} with a 95% interval from "
    f"{planted['or low']:.1f} to {planted['or high']:.1f}, Fisher p {stats.fmt_p(planted['p (Fisher)'])} (chi-square would have said {stats.fmt_p(planted['p (chi-square)'])}). That cannot be told from luck. Nor can "
    f"any of the others: the smallest p of the seven is {top.name}'s ({top['resigned']:.0f} of {top['people']:.0f}, p {stats.fmt_p(top['p (Fisher)'])}), and after Holm's correction {after_holm}{without_holm}. "
    f"Now the truth. The simulator did plant a change in {changed}: a new head of department arrived in July 2025 and the risk there is {planted['true risk against the office']:.1f} times the office's. About "
    f"{expected_planted:.0f} resignations were to be expected and {planted['resigned']:.0f} happened.{top_note}{other_note} That is the limit of 25 people: the power table says a department of 27 whose risk has doubled "
    f"is noticed {power.loc[27, '2 times the office rate']:.0%} of the time, and one whose risk has tripled {power.loc[27, '3 times the office rate']:.0%}. This was one of the times it is not.",
    plain="in a team of twenty-something, two or three extra resignations are within what luck does, so the test stays silent, and here it stayed silent about a real problem. 'Not significant' in a small "
    "team means 'cannot tell', not 'all is well'. When a small department changes its head, go and ask.",
    topics=["Fisher's exact test", "odds ratio and relative risk"],
)

# %% [markdown]
# ### 5.2 · "Do the people who resign look different from those who stay?"
#
# HR wants a profile: pay, seniority, time since the last promotion, absences, days off, what happened in the team.
# Six t-tests, one per measurement, would answer six separate questions and would ignore that the measurements move
# together (chapter 4 showed what that does to pay). Hotelling's T² asks one question of the whole profile.

# %%
measures = [
    "pay_position",
    "tenure_log",
    "months_since_promotion",
    "absence_per_month",
    "leave_per_month",
    "team_resignations",
]
measure_names = [rt.LABELS[m] for m in measures]
profile_rows = one_date.dropna(subset=measures)  # one date, so each person appears once
gone_profile, stay_profile = (
    profile_rows.loc[profile_rows["leaves"], measures].to_numpy(),
    profile_rows.loc[~profile_rows["leaves"], measures].to_numpy(),
)
t2 = mv.hotelling(gone_profile, stay_profile)
t2_unequal = mv.hotelling_unequal(gone_profile, stay_profile)
t2_shuffle = mv.permutation_t2(gone_profile, stay_profile, n_perm=499, seed=SEED)
shape = mv.profile(gone_profile, stay_profile, measure_names)
single = [stats.two_means(gone_profile[:, k], stay_profile[:, k], equal_var=False) for k in range(len(measures))]
shape["p alone (Welch t)"] = [r.p for r in single]
shape["p alone (Holm)"] = groups.holm(shape["p alone (Welch t)"].to_numpy())
fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.7))
spread = np.sqrt(
    ((len(gone_profile) - 1) * gone_profile.var(0, ddof=1) + (len(stay_profile) - 1) * stay_profile.var(0, ddof=1))
    / (len(profile_rows) - 2)
)
axes[0].hlines(shape["measurement"], shape["low"] / spread, shape["high"] / spread, color=INK, lw=1.3)
axes[0].scatter(shape["Cohen's d"], shape["measurement"], color=BLUE, s=55, zorder=3)
axes[0].axvline(0, color=INK, lw=0.8)
axes[0].set(
    title="Each measurement alone: leavers minus stayers", xlabel="Cohen's d, with intervals that hold for all six at once"
)
axes[1].barh(
    shape["measurement"],
    shape["weight in the separating direction"],
    color=np.where(shape["weight in the separating direction"] > 0, "C0", "C1"),
)
axes[1].axvline(0, color=INK, lw=0.8)
axes[1].set(title="All six together: weight in the separating direction")
axes[1].set_yticklabels([])
plt.tight_layout()
plt.show()
display(shape.round(3))
box = t2.extra["box"]
pay_row = shape.set_index("measurement").loc[rt.LABELS["pay_position"]]
pay_alone = float(pay_row["Cohen's d"])
t2.show(
    "Hotelling's T²: one test for the whole profile",
    why="the people who resign may differ a little on each of six measurements, and the measurements are correlated: tenure, pay and time since promotion all grow together. Testing them one at a time misreads "
    "each of them and runs six chances of a false alarm. T² measures the distance between the two average profiles in units that take the correlations into account (the Mahalanobis distance) and gives it one p-value.",
    good="the assumptions checked first (each group roughly multivariate normal, and the same covariance matrix in both, which is what Box's M tests); when they fail, a version of the test that does not need them; "
    "then a look at which measurements carry the difference.",
    bad="quoting T² without the checks; or stopping at 'the profiles differ' without saying where.",
    here=f"{len(gone_profile):,} people who resigned against {len(stay_profile):,} who stayed, on {len(measures)} measurements. Both assumptions fail, as they nearly always do with thousands of rows of skewed HR data. "
    f"Box's M is {box['M']:,.0f} (p {stats.fmt_p(box['p'])}): people who resign are more varied than those who stay. So the conclusion is taken from two tests that do not need the assumptions: T² with a covariance matrix "
    f"per group ({t2_unequal.statistic:,.0f}, p {stats.fmt_p(t2_unequal.p)}) and a permutation test ({t2_shuffle['as extreme']} of {t2_shuffle['permutations']} shuffles of the labels gave a T² as large, p "
    f"{stats.fmt_p(t2_shuffle['p'])}). All three agree. The distance between the profiles is {t2.effect:.2f} standard deviations: {t2.effect_size}. The right panel is the part separate tests cannot show: alone, pay "
    f"against the market differs by {pay_alone:+.2f} standard deviations (Holm p {stats.fmt_p(pay_row['p alone (Holm)'])}); "
    f"with tenure held in the same equation its weight is {pay_row['weight in the separating direction']:+.2f} of the largest. Lower pay goes with leaving once seniority is accounted for.",
    plain="yes, leavers look different: shorter tenure, more absences, more days off, more colleagues who left. The difference is real but modest, and pay only shows up when it is looked at together with seniority.",
    topics=["Hotelling's T²", "Box's M (equality of covariances)"],
)

# %% [markdown]
# ### 5.3 · "Satisfaction went up 1.2 points after the wellbeing programme. Did the programme work?"
#
# In 2025 the company ran a twelve-week wellbeing programme (workload coaching, flexible schedules, access to
# counselling) with two intakes. Anybody could enrol. Participants answered a satisfaction question from 0 to 10
# before starting and four months later. Each person is compared with themselves, which is what a paired test is for.
# Whether the change is *because of* the programme is a different question, and the data holds a way to answer it.

# %%
answered = world.pulse.dropna(subset=["satisfaction_after"])
joined, panel = answered[answered["group"] == "Programme"], answered[answered["group"] == "Comparison"]
change = (joined["satisfaction_after"] - joined["satisfaction_before"]).to_numpy()
paired = st.ttest_rel(joined["satisfaction_after"], joined["satisfaction_before"])
paired_ci = paired.confidence_interval(0.95)
d_z = change.mean() / change.std(ddof=1)
skew, tails = float(st.skew(change)), float(st.kurtosis(change))
paired_result = stats.Result(
    "Paired t-test", float(paired.statistic), float(paired.pvalue), "Cohen's d of the changes", float(d_z), stats.magnitude(d_z, "d"),
    assumptions=[("the changes are close enough to normal for their mean", bool(abs(skew) < 1 and len(change) > 100), f"skewness {skew:+.2f}, excess kurtosis {tails:+.2f}, {len(change):,} pairs"),
                 ("each person measured twice, pairs independent of each other", True, "one row per participant")],
    ci=(float(paired_ci.low), float(paired_ci.high)), extra={"mean": float(change.mean())},
)  # fmt: skip
signed = rep.wilcoxon_signed(joined["satisfaction_after"].to_numpy(), joined["satisfaction_before"].to_numpy())
never_back = world.pulse[(world.pulse["group"] == "Programme") & world.pulse["satisfaction_after"].isna()]
by_start = (
    answered.assign(change=answered["satisfaction_after"] - answered["satisfaction_before"])
    .groupby(["satisfaction_before", "group"])["change"]
    .agg(["mean", "size"])
    .unstack()
)
both_groups = by_start.dropna()
both_groups = both_groups[(both_groups[("size", "Programme")] >= 20) & (both_groups[("size", "Comparison")] >= 20)]
weights = both_groups[("size", "Programme")] / both_groups[("size", "Programme")].sum()
matched = float(((both_groups[("mean", "Programme")] - both_groups[("mean", "Comparison")]) * weights).sum())


def matched_effect(prog: pd.DataFrame, comp: pd.DataFrame) -> float:
    """Change of participants minus change of non-participants who started from the same score, averaged over the participants."""
    p_mean = prog.groupby("satisfaction_before")["change"].agg(["mean", "size"])
    c_mean = comp.groupby("satisfaction_before")["change"].mean()
    both = p_mean.join(c_mean.rename("other"), how="inner")
    return float(((both["mean"] - both["other"]) * both["size"]).sum() / both["size"].sum())


with_change = answered.assign(change=answered["satisfaction_after"] - answered["satisfaction_before"])
prog_rows, comp_rows = with_change[with_change["group"] == "Programme"], with_change[with_change["group"] == "Comparison"]
rng = np.random.default_rng(SEED)
boots = [
    matched_effect(
        prog_rows.sample(len(prog_rows), replace=True, random_state=int(rng.integers(1 << 30))),
        comp_rows.sample(len(comp_rows), replace=True, random_state=int(rng.integers(1 << 30))),
    )
    for _ in range(300)
]
matched_low, matched_high = np.percentile(boots, [2.5, 97.5])
true_effect = sim.PROGRAMME["engagement"] * sim.PROGRAMME["pulse per engagement point"]
naive_gap = float(change.mean() - (panel["satisfaction_after"] - panel["satisfaction_before"]).mean())
fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.8))
values, counts = np.unique(change, return_counts=True)
axes[0].bar(values, counts / counts.sum(), color=BLUE, width=0.8)
axes[0].axvline(change.mean(), color=ORANGE, lw=2)
axes[0].text(change.mean() + 0.2, (counts / counts.sum()).max() * 0.95, f"mean {change.mean():+.2f}", color=INK, fontsize=9)
axes[0].yaxis.set_major_formatter(pct_axis)
axes[0].set(title="Participants: change in satisfaction, person by person", xlabel="after minus before (points out of 10)")
for name, colour in (("Programme", ORANGE), ("Comparison", BLUE)):
    line = both_groups[("mean", name)] + both_groups.index
    axes[1].plot(
        both_groups.index,
        line,
        color=colour,
        lw=2.2,
        marker="o",
        label="in the programme" if name == "Programme" else "not in the programme",
    )
axes[1].plot(both_groups.index, both_groups.index, color=GREY, ls="--", lw=1.2, label="no change")
axes[1].set(
    title="Satisfaction four months later, by where the person started",
    xlabel="satisfaction before",
    ylabel="average satisfaction after",
)
axes[1].legend(frameon=False, fontsize=8.5)
plt.tight_layout()
plt.show()
low_start = both_groups.index.min()
paired_result.show(
    "Paired t-test: did satisfaction change? And was it the programme?",
    why="each participant has their own usual level of satisfaction, and those levels differ far more between people than any programme could move them. Comparing each person with themselves removes that "
    "difference: the test looks only at the changes and asks whether they average zero. It assumes the changes are roughly normal, or numerous enough for their mean to be.",
    good="a paired test on complete pairs, its effect size and interval, a second test that does not assume normality, and then the harder question: what would have happened to these same people without the programme.",
    bad="comparing the average before with the average after as if they were two different groups (it throws away the pairing); or reading a before-after change as the effect of the programme.",
    here=f"{len(change):,} participants answered twice. Their satisfaction rose by {change.mean():.2f} points (95% interval {paired_ci.low:.2f} to {paired_ci.high:.2f}), the Wilcoxon signed-rank test agrees "
    f"(p {stats.fmt_p(signed.p)}), and the effect is {stats.magnitude(d_z, 'd')} (d = {d_z:.2f}). So satisfaction did change. But people enrolled when they were at a low point: they started at "
    f"{joined['satisfaction_before'].mean():.1f} against {panel['satisfaction_before'].mean():.1f} for the comparison panel, and anybody measured at a low point is higher the next time, programme or not. The right "
    f"panel shows it: people who started at {low_start:.0f} and did not take the programme were at {both_groups.loc[low_start, ('mean', 'Comparison')] + low_start:.1f} four months later. Comparing each participant with "
    f"non-participants who started from the same score leaves {matched:.2f} points (95% interval {matched_low:.2f} to {matched_high:.2f}). The simulator's true effect is {true_effect:.2f}. The other "
    f"{change.mean() - matched:.2f} points are regression to the mean. One more caution: {len(never_back):,} participants never answered the second time, and they had started lower "
    f"({never_back['satisfaction_before'].mean():.1f}).",
    plain=f"satisfaction really went up {change.mean():.1f} points among participants, but less than half of that is the programme. The rest would have happened anyway, because people sign up on a bad day.",
    topics=["paired t-test", "Cohen's d"],
)


# %% [markdown]
# ## 6 · Data preparation: one question, asked of everybody twice a year
#
# The question a model is asked has to be the one HR can act on: **on 1 January and on 1 July, who will hand in
# their resignation in the next six months?** Twice a year, because that is when the HR partners plan their
# conversations; six months, because that is how long a plan lasts. Four rules turn the exports into the table a
# model learns from:
#
# - one row per person employed on the date, with only what the systems knew the day before;
# - people who have already resigned and are working out their notice are left out: HR knows about them;
# - the answer is yes if the notice is handed in during the following six months. A dismissal, a layoff or a
#   retirement in that window counts as "did not resign";
# - the four columns that are filled in after somebody leaves never enter the table, and neither do gender and age,
#   which are kept next to it for the audit of chapter 10.

# %%
chapter("6 · Data preparation: one question, asked of everybody twice a year")
talked = set(
    world.pilot.loc[world.pilot["arm"] == "Conversation", "employee_id"]
)  # their half-year was changed on purpose by the pilot
in_pilot = (table["date"] == "2025-01-01") & table["employee_id"].isin(talked)
train, valid, exam = rt.split(table[~in_pilot])
parts = {"Learning (2023 and 2024)": train, "Choosing (2025)": valid, f"Exam ({YEAR})": exam}
sets = pd.DataFrame({name: {"prediction dates": part["date"].nunique(), "rows": len(part), "people": part["employee_id"].nunique(), "resigned within six months": int(part["leaves"].sum()),
                            "share": part["leaves"].mean(), "left another way": part["other_exit"].mean()} for name, part in parts.items()}).T  # fmt: skip
display(
    sets.assign(
        share=sets["share"].map("{:.1%}".format), **{"left another way": sets["left another way"].map("{:.1%}".format)}
    )
)
leak = table[["date", "employee_id", "leaves"]].merge(
    world.employees.drop_duplicates("employee_id")[["employee_id"] + pp.LEAK_COLUMNS], on="employee_id"
)
leak = leak[leak["date"] < "2025-01-01"]
days_to_last_login = (leak["last_login_date"] - leak["date"]).dt.days
auc_leak_login = float(roc_auc_score(leak["leaves"], -days_to_last_login))
auc_leak_status = float(roc_auc_score(leak["leaves"], leak["status"] == "Terminated"))
auc_leak_interview = float(roc_auc_score(leak["leaves"], leak["exit_interview_date"].notna()))
feature_view = pd.DataFrame(
    {
        "input": [rt.LABELS[c] for c in pp.NUMERIC + pp.CATEGORICAL],
        "column": pp.NUMERIC + pp.CATEGORICAL,
        "missing": [f"{train[c].isna().mean():.1%}" for c in pp.NUMERIC + pp.CATEGORICAL],
    }
)
feature_view["where it comes from"] = feature_view["column"].map(
    {
        "tenure_months": "master file: hire date", "level": "monthly file", "pay_position": "monthly file and the pay survey: salary over market pay for the same department, level and site",
        "last_raise": "monthly file: salary after the last April merit round over salary before", "months_since_promotion": "promotions (or the hire date when there is none)", "promotions": "promotions",
        "rating": "the last performance review; missing for people who arrived after it", "absence_per_month": "monthly file, last six months", "absence_change": "monthly file: last three months minus the three before",
        "leave_per_month": "monthly file, last three months", "overtime": "monthly file, last three months; missing for salaried staff", "commute_km": "master file; missing for remote staff and for 6% of the rest",
        "months_with_manager": "monthly file: months since the manager last changed (capped at 12)", "no_manager": "monthly file: the manager's position is empty", "team_size": "monthly file",
        "team_resignations": "master file: resignations in the team in the last 12 months, per person", "team_engagement": "survey of the previous October; hidden when fewer than five answered",
        "team_response_rate": "survey of the previous October", "part_time": "monthly file", "department": "master file", "site": "master file", "work_mode": "master file", "hire_source": "master file",
    }
)  # fmt: skip
guide(feature_view.drop(columns="column"))
explain(
    "The table a model learns from, and the columns it must never see",
    why="two mistakes at this step produce models that look brilliant and are worthless. One is to let the model read something written after the outcome. The other is to check the model on the same people "
    "and the same period it learned from. Both are avoided by building the table around a date and splitting it by date.",
    good="every input computed from files closed before the prediction date; the exam period later than anything used to learn or to choose; a split by time, because the model will be used on the future.",
    bad="one row per employee with their latest values and a column saying whether they left: the 'latest values' of a leaver were written at the exit.",
    here=f"{len(table):,} rows: {table['employee_id'].nunique():,} people on {table['date'].nunique()} dates. {sets.loc['Learning (2023 and 2024)', 'share']:.1%} of the learning rows end in a resignation and "
    f"{sets.loc['Learning (2023 and 2024)', 'left another way']:.1%} in another kind of exit. The {int(in_pilot.sum()):,} people who had a stay conversation in the pilot of January 2025 are left out of that date: their "
    f"half-year was changed on purpose. As for the four forbidden columns: ranking people by how soon after the date their last login falls gives an AUC of {auc_leak_login:.3f}, the status column alone "
    f"{auc_leak_status:.3f} and having an exit interview {auc_leak_interview:.3f}. None of them is knowledge; all of them are the outcome written in another column. The honest inputs are the {len(pp.NUMERIC + pp.CATEGORICAL)} above.",
    plain="the model is asked the question on a date, using only what was known the day before, and is graded on a later year. Columns that are filled in when somebody leaves would let it copy the answer.",
)

# %% [markdown]
# **A pipeline, and folds that respect time.** Everything that is learned from data (the median that fills a gap,
# the scale of a number, the list of categories) is learned inside a pipeline, from the learning rows only, and then
# applied unchanged to later rows. To choose settings, the learning period is cut into folds that go forward in
# time. The usual random folds would be wrong here for a reason that is easy to miss: the same person appears on
# several dates.

# %%
show_source(rt.preprocess, "The preparation steps, fitted only on the rows the pipeline is trained on")
show_source(rt.forward_folds, "Folds that go forward in time")
fold_view = pd.DataFrame([{"fold": k + 1, "learns from": ", ".join(str(d)[:7] for d in np.sort(train.iloc[a]["date"].unique())), "is checked on": str(train.iloc[b]["date"].iloc[0])[:7], "rows to learn": len(a), "rows to check": len(b)}
                          for k, (a, b) in enumerate(rt.forward_folds(train))])  # fmt: skip
display(fold_view)
repeat_share = float((train.groupby("employee_id").size() > 1).mean())
explain(
    "How the settings are chosen without fooling ourselves",
    why="a model with settings to choose needs data to choose them on. If that data shares people or time with the data the model learned from, the model can be rewarded for recognising individuals and for "
    "knowing the future, neither of which it can do when it is used.",
    good="folds in which every check is later than what was learned from, so the score says how the model does on a half-year it has not seen.",
    bad="shuffling the rows into folds: the same person lands on both sides, and a row from 2023 is predicted by a model that has seen 2024, in which that person was still employed.",
    here=f"{repeat_share:.0%} of the people in the learning period appear on more than one date, and anybody who appears on a later date did not resign after an earlier one: the rows of one person give each "
    f"other away. So the learning period is cut into {len(fold_view)} folds that go forward: learn from the first date and check on the second, learn from the first two and check on the third, and so on. "
    f"Every choice in the next chapter is made on these folds, and 2025 and {YEAR} are not touched by any of them.",
    plain="to pick the best settings, the model is always tested on a later half-year than the ones it studied, never on a shuffled copy of the same people.",
)


# %% [markdown]
# ## 7 · Modelling: six ways to make the list
#
# A ladder, from what HR does today to a forest of 150 trees. Each rung has to earn its place against the one below
# on the two dates of 2025, which none of them learned from.
#
# 1. **Today's rule** (the baseline): 6 to 24 months of tenure in the three departments with most turnover.
# 2. **A spreadsheet table** (benchmark): past resignation rates by department and tenure band.
# 3. **The manager's mark** (benchmark): the flight-risk flag managers give at every talent review. It costs nothing
#    and it is a human judgement, so it is the bar a model must clear to deserve any attention.
# 4. **A regularised logistic regression.**
# 5. **A short decision tree**, small enough to print on one page.
# 6. **A random forest.**

# %%
chapter("7 · Modelling: six ways to make the list")
RULE, SHEET, MARK, LOGIT, TREE, FOREST = (
    "Today's rule",
    "Spreadsheet table",
    "Manager's mark",
    "Logistic regression",
    "Short tree",
    "Random forest",
)
sheet_rates = rt.spreadsheet(train)
rng_tie = np.random.default_rng(SEED)


def simple_scores(part: pd.DataFrame, rates: pd.Series) -> dict:
    """The three ways of ranking people that need no model."""
    return {RULE: rt.hr_rule(part), SHEET: rt.spreadsheet_score(rates, part), MARK: part["manager_flag"].to_numpy(float)}


valid_scores = simple_scores(valid, sheet_rates)
c_grid = [0.001, 0.003, 0.01, 0.03, 0.1]
t_fit = time.time()
path_rows = []
for kind in ("l2", "l1"):
    for c in c_grid:
        aucs = rt.forward_auc(lambda: rt.logistic(c, kind), train)
        path_rows.append({"penalty": kind.upper(), "C": c, "AUC": float(np.mean(aucs)), "sd": float(np.std(aucs))})
path = pd.DataFrame(path_rows)
lasso = {c: rt.logistic(c, "l1").fit(train, train["leaves"]) for c in c_grid}
names_out = lasso[c_grid[0]][0].get_feature_names_out()
kept = {c: int((np.abs(m[-1].coef_[0]) > 1e-8).sum()) for c, m in lasso.items()}
path["inputs kept"] = [len(names_out) if r.penalty == "L2" else kept[r.C] for r in path.itertuples()]
best_auc = path["AUC"].max()
close = path[path["AUC"] >= best_auc - 0.002].sort_values(
    ["inputs kept", "C"]
)  # among the settings that cannot be told apart, the one that keeps fewest inputs
PENALTY, C_BEST = close.iloc[0]["penalty"].lower(), float(close.iloc[0]["C"])
seconds_logit = time.time() - t_fit
coef_path = pd.DataFrame({c: m[-1].coef_[0] for c, m in lasso.items()}, index=names_out)
strongest = coef_path[c_grid[-1]].abs().sort_values(ascending=False).index[:8]
fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.9))
for kind, colour in (("L2", BLUE), ("L1", ORANGE)):
    line = path[path["penalty"] == kind]
    axes[0].errorbar(
        line["C"],
        line["AUC"],
        yerr=line["sd"],
        color=colour,
        ecolor=INK,
        elinewidth=0.8,
        capsize=2,
        lw=2,
        marker="o",
        label=f"{kind} penalty",
    )
axes[0].scatter([C_BEST], [close.iloc[0]["AUC"]], s=160, facecolors="none", edgecolors=INK, lw=1.6, zorder=4)
axes[0].set(
    xscale="log", title="AUC on forward folds, by strength of the penalty", xlabel="C (smaller means a stronger penalty)"
)
axes[0].legend(frameon=False)
for name, colour in zip(strongest, [BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK, "#6a4ce2"]):  # one colour per line
    axes[1].plot(
        c_grid,
        coef_path.loc[name],
        lw=1.8,
        marker="o",
        ms=3,
        color=colour,
        label=rt.LABELS.get(name, name.replace("department_", "department: ").replace("hire_source_", "hired by: ")),
    )
axes[1].axhline(0, color=INK, lw=0.8)
axes[1].set(xscale="log", title="L1 penalty: coefficients enter one by one as it is relaxed", xlabel="C")
axes[1].legend(frameon=False, fontsize=7.5, ncol=2)
plt.tight_layout()
plt.show()
display(path.pivot(index="C", columns="penalty", values=["AUC", "inputs kept"]).round(4))
chosen_row = close.iloc[0]
l2_line, l1_line = path.loc[path["penalty"] == "L2", "AUC"], path.loc[path["penalty"] == "L1", "AUC"]
explain(
    "Regularised logistic regression: how hard to hold the coefficients back",
    why="a logistic regression gives every input a weight. With 60 columns, some of them near-copies of each other (tenure, time since promotion, number of promotions), free weights chase noise. A penalty pulls "
    "them towards zero. An L2 penalty shrinks all of them a little; an L1 penalty sets the useless ones to exactly zero, which also selects inputs. C says how weak the penalty is, and it is chosen on forward folds.",
    good="a curve that rises and then flattens: past some point more freedom buys nothing. The setting taken is the simplest one on the flat part.",
    bad="taking the C with the highest score when ten others are within noise of it; or tuning C on the data the model will be judged on.",
    here=f"with L2 the strength of the penalty hardly matters: the forward AUC stays between {l2_line.min():.3f} and {l2_line.max():.3f} over the whole grid. With L1 it matters a lot. At C = {c_grid[0]} only "
    f"{kept[c_grid[0]]} of {len(names_out)} columns have a weight and the AUC is {l1_line.iloc[0]:.3f}; at C = {c_grid[-1]}, {kept[c_grid[-1]]} columns. The best score is {best_auc:.3f}, and {len(close)} settings are within 0.002 of it, less than the spread between folds. Of those, the one that keeps fewest inputs is taken: "
    f"{PENALTY.upper()} with C = {C_BEST:g}, {int(chosen_row['inputs kept'])} columns, AUC {chosen_row['AUC']:.3f}.",
    plain="the model is allowed to use an input only if it earns its keep on a later half-year; the mildest setting that does as well as any other is the one kept.",
    topics=["regularised logistic regression, short tree and random forest (attrition)"],
)

# %%
depths = [2, 3, 4, 5, 6]
tree_auc = {d: float(np.mean(rt.forward_auc(lambda: rt.tree(d, 300), train))) for d in depths}
DEPTH = 3  # the deepest tree that still fits on a page and can be read aloud in a meeting
short_tree = rt.tree(DEPTH, 300).fit(train, train["leaves"])
tree_names = [
    rt.LABELS.get(
        n,
        n.replace("department_", "department: ")
        .replace("work_mode_", "works: ")
        .replace("hire_source_", "hired by: ")
        .replace("missingindicator_", "missing: "),
    )
    for n in short_tree[0].get_feature_names_out()
]
fig, ax = plt.subplots(figsize=(12.6, 4.6))
plot_tree(
    short_tree[-1],
    feature_names=tree_names,
    class_names=["stays", "resigns"],
    filled=False,
    impurity=False,
    proportion=True,
    rounded=True,
    fontsize=8,
    ax=ax,
    precision=2,
)
ax.set_title(f"The short tree: {short_tree[-1].get_n_leaves()} groups of people, each with its own share of resignations")
plt.tight_layout()
plt.show()
leaf_view = (
    pd.DataFrame({"leaf": short_tree[-1].apply(short_tree[0].transform(train)), "leaves": train["leaves"].to_numpy()})
    .groupby("leaf")["leaves"]
    .agg(["size", "mean"])
    .sort_values("mean")
)
forest_auc = {leaf: float(np.mean(rt.forward_auc(lambda: rt.forest(min_leaf=leaf, trees=60), train))) for leaf in (20, 60)}
MIN_LEAF = max(forest_auc, key=forest_auc.get)
t_fit = time.time()
models = {
    LOGIT: rt.logistic(C_BEST, PENALTY).fit(train, train["leaves"]),
    TREE: short_tree,
    FOREST: rt.forest(min_leaf=MIN_LEAF).fit(train, train["leaves"]),
}
seconds_forest = time.time() - t_fit
oob = float(roc_auc_score(train["leaves"], models[FOREST][-1].oob_decision_function_[:, 1]))
display(
    pd.DataFrame({"depth of the tree": depths, "AUC on forward folds": [tree_auc[d] for d in depths]})
    .set_index("depth of the tree")
    .T.round(3)
)
display(
    pd.DataFrame({"smallest leaf of the forest": list(forest_auc), "AUC on forward folds": list(forest_auc.values())})
    .set_index("smallest leaf of the forest")
    .T.round(3)
)
explain(
    "A short tree and a random forest: the readable and the powerful",
    why="a decision tree splits people by one question after another and gives each final group its share of resignations. A tree of depth three can be printed and argued with, which matters when the list is about "
    "people. A random forest grows hundreds of deep trees, each on a random half of the rows and with a random third of the inputs at each split, and averages them: it finds thresholds and combinations no one "
    "wrote down, and nobody can read it.",
    good="a tree whose first questions make sense to HR; a forest that is clearly better than the tree, or else there is no reason to give up being able to read the model.",
    bad="a deep tree presented as 'interpretable' (nobody reads 60 leaves); or a forest tuned on the exam data.",
    here=f"the tree of depth {DEPTH} asks about {', '.join(dict.fromkeys(tree_names[i] for i in short_tree[-1].tree_.feature if i >= 0))} and ends in {short_tree[-1].get_n_leaves()} groups whose share of resignations "
    f"goes from {leaf_view['mean'].iloc[0]:.1%} to {leaf_view['mean'].iloc[-1]:.1%}. Its forward AUC is {tree_auc[DEPTH]:.3f}; going to depth {depths[-1]} gives {tree_auc[depths[-1]]:.3f}. The forest does best with leaves "
    f"of at least {MIN_LEAF} people ({forest_auc[MIN_LEAF]:.3f}); with {models[FOREST][-1].n_estimators} trees its out-of-bag AUC, measured on the rows each tree did not see, is {oob:.3f}. It takes {seconds_forest:.0f} seconds to fit; the "
    f"logistic regression takes a fraction of one.",
    plain="the tree is a flowchart anybody can follow; the forest is a hundred and fifty flowcharts voting. The next step measures whether the vote is worth not being able to follow it.",
    topics=["regularised logistic regression, short tree and random forest (attrition)"],
)

# %%
for name, model in models.items():
    valid_scores[name] = rt.score(model, valid)
ladder = pd.DataFrame(
    {name: rt.list_quality(valid["leaves"], rt.pick(valid, s, CAPACITY, SEED), s) for name, s in valid_scores.items()}
).T
ladder = ladder[["AUC", "on the list", "resigned", "precision", "recall", "balanced accuracy"]]
duels_valid = {}
for rival in (FOREST, TREE, SHEET, MARK):
    d = compare.delong(valid["leaves"].to_numpy(), valid_scores[LOGIT], valid_scores[rival])
    duels_valid[rival] = {**d, "difference": d["auc_a"] - d["auc_b"]}
list_logit, list_forest, list_mark = (rt.pick(valid, valid_scores[n], CAPACITY, SEED) for n in (LOGIT, FOREST, MARK))
mcnemar_forest = compare.mcnemar(valid["leaves"].to_numpy(), list_logit, list_forest)
overlap_lists = float((list_logit & list_forest).sum() / list_logit.sum())
fig, ax = plt.subplots(figsize=(6.6, 4.6))
for name, colour, style in (
    (RULE, GREY, ":"),
    (SHEET, AMBER, "--"),
    (MARK, PINK, "--"),
    (TREE, GREEN, "-"),
    (LOGIT, BLUE, "-"),
    (FOREST, ORANGE, "-"),
):
    fpr, tpr, _ = roc_curve(valid["leaves"], valid_scores[name])
    ax.plot(
        fpr,
        tpr,
        color=colour,
        ls=style,
        lw=2 if name in (LOGIT, FOREST) else 1.5,
        label=f"{name}: {ladder.loc[name, 'AUC']:.3f}",
    )
ax.plot([0, 1], [0, 1], color=INK, lw=0.7)
ax.xaxis.set_major_formatter(pct_axis)
ax.yaxis.set_major_formatter(pct_axis)
ax.set(
    title="ROC curves on the two dates of 2025",
    xlabel="share of stayers ranked above the cut",
    ylabel="share of leavers ranked above the cut",
)
ax.legend(frameon=False, fontsize=8.5, title="AUC", loc="lower right")
plt.tight_layout()
plt.show()
display(
    ladder.assign(
        **{c: ladder[c].map("{:.1%}".format) for c in ("precision", "recall", "balanced accuracy")},
        AUC=ladder["AUC"].map("{:.3f}".format),
    )
)
duel_view = pd.DataFrame(
    {
        name: {
            "AUC of the logistic regression": d["auc_a"],
            "AUC of the other": d["auc_b"],
            "difference": d["difference"],
            "p (DeLong)": d["p"],
        }
        for name, d in duels_valid.items()
    }
).T
display(duel_view.round(4))
# the rule fixed in chapter 2: a model that cannot be read is taken only if its list is better by more than chance
forest_wins = bool(mcnemar_forest["p"] < 0.05 and ladder.loc[FOREST, "resigned"] > ladder.loc[LOGIT, "resigned"])
CHOSEN = FOREST if forest_wins else LOGIT
more_names = int(ladder.loc[FOREST, "resigned"] - ladder.loc[LOGIT, "resigned"])
# worded from the results: the AUC test and the test on the lists do not have to agree
auc_reading = (
    "a small difference, but more than resampling the same people would produce"
    if duels_valid[FOREST]["p"] < 0.05
    else "a difference that resampling the same people would produce by itself"
)
mark_auc_rank = (
    "the lowest AUC of all" if ladder.loc[MARK, "AUC"] <= ladder["AUC"].min() else "one of the lowest AUCs on the ladder"
)
forest_plain = (
    "the forest's list is better than the logistic regression's by more than chance, so it is taken"
    if forest_wins
    else (
        "the forest orders people slightly better on paper, but the list of names it hands HR is not better by more than chance"
        if duels_valid[FOREST]["p"] < 0.05
        else "the forest does not beat the logistic regression"
    )
)

explain(
    "The ladder on 2025, and which model is kept",
    why="a higher AUC on one sample is not a better model: the difference has to be larger than what resampling the same people would produce. DeLong's test asks that of two AUCs measured on the same rows. "
    "And the AUC is not what HR uses: it uses the top of the list, so precision (how many of the people on the list resigned) and recall (how many of those who resigned were on it) are read at the size HR can handle.",
    good="each rung clearly above the one below, with a test; and a final choice that names what is given up.",
    bad="choosing the model with the highest number in the table; or reporting accuracy, which here is above 90% for a list with nobody on it.",
    here=f"today's rule puts {ladder.loc[RULE, 'resigned']:.0f} future leavers on its two lists of {CAPACITY} (precision {ladder.loc[RULE, 'precision']:.1%}), the spreadsheet table {ladder.loc[SHEET, 'resigned']:.0f}, the "
    f"managers' marks {ladder.loc[MARK, 'resigned']:.0f}, the short tree {ladder.loc[TREE, 'resigned']:.0f}, the logistic regression {ladder.loc[LOGIT, 'resigned']:.0f} and the forest {ladder.loc[FOREST, 'resigned']:.0f}. "
    f"The logistic regression beats the spreadsheet (AUC {duels_valid[SHEET]['auc_a']:.3f} against {duels_valid[SHEET]['auc_b']:.3f}, p {stats.fmt_p(duels_valid[SHEET]['p'])}) and the tree "
    f"(p {stats.fmt_p(duels_valid[TREE]['p'])}). The forest's AUC is {-duels_valid[FOREST]['difference']:.3f} higher than the logistic regression's: {auc_reading} (DeLong p "
    f"{stats.fmt_p(duels_valid[FOREST]['p'])}). On what HR actually uses, the two lists, it finds {more_names:+d} leavers out of {int(ladder.loc[FOREST, 'on the list']):,} names; the lists share {overlap_lists:.0%} of "
    f"their names, and McNemar's test on the people only one of them got right gives p {stats.fmt_p(mcnemar_forest['p'])}. "
    + (
        f"The forest's list is better by more than chance, so it is kept: {CHOSEN.lower()}. "
        if forest_wins
        else f"The forest's list cannot be told apart from the logistic regression's, so the one that can be read is kept: {CHOSEN.lower()}. "
    )
    + f"The managers' mark deserves a second look: it has {mark_auc_rank} ({ladder.loc[MARK, 'AUC']:.3f}, because it says nothing about the {1 - valid['manager_flag'].mean():.0%} of people who are not marked) and "
    f"one of the best lists (precision {ladder.loc[MARK, 'precision']:.1%}). Managers know something the systems do not. Chapter 10 looks at what else comes with that knowledge.",
    plain=f"a spreadsheet beats today's rule, the logistic regression beats the spreadsheet, and {forest_plain}. Between two lists that cannot be told apart, the one that can be read wins.",
    topics=["Occam's razor", "baseline", "benchmark"],
)


# %% [markdown]
# ## 8 · Evaluation: the year nobody had seen
#
# The settings are fixed. Every model is now fitted once more on everything up to 2025 and asked about the two dates
# of 2026, which have not been used for anything so far. The simulator adds one more row to the table: its own true
# risk for each person, which is what a perfect model would know.

# %%
chapter("8 · Evaluation: the year nobody had seen")
learn_all = pd.concat([train, valid])
final = {
    LOGIT: rt.logistic(C_BEST, PENALTY).fit(learn_all, learn_all["leaves"]),
    TREE: rt.tree(DEPTH, 300).fit(learn_all, learn_all["leaves"]),
    FOREST: rt.forest(min_leaf=MIN_LEAF).fit(learn_all, learn_all["leaves"]),
}
truth_rows = pd.concat([frame.assign(date=pd.Timestamp(day)) for day, frame in hidden["snapshots"].items()])
exam = (
    parts[f"Exam ({YEAR})"]
    .merge(truth_rows, on=["date", "employee_id"], how="left", validate="one_to_one", suffixes=("", "_true"))
    .reset_index(drop=True)
)  # the truth rides along, only to score
TRUTH = "The simulator's own risk"
exam_scores = simple_scores(exam, rt.spreadsheet(learn_all))
for name, model in final.items():
    exam_scores[name] = rt.score(model, exam)
exam_scores[TRUTH] = exam["true_risk"].to_numpy()
lists = {name: rt.pick(exam, s, CAPACITY, SEED) for name, s in exam_scores.items()}
y_exam = exam["leaves"].to_numpy()
report = pd.DataFrame({name: rt.list_quality(y_exam, lists[name], exam_scores[name]) for name in exam_scores}).T
nobody = rt.list_quality(y_exam, np.zeros(len(exam), bool))


def people_bootstrap(columns: dict, statistic, n_boot: int = 400, seed: int = SEED) -> np.ndarray:
    """Resample people, not rows (a person appears on two dates), and recompute a statistic of per-person sums."""
    codes, _ = pd.factorize(exam["employee_id"])
    sums = {k: np.bincount(codes, weights=np.asarray(v, float)) for k, v in columns.items()}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, codes.max() + 1, codes.max() + 1)
        out.append(statistic({k: v[pick].sum() for k, v in sums.items()}))
    return np.array(out)


def list_interval(chosen: np.ndarray) -> dict:
    draws = people_bootstrap(
        {"hit": chosen & y_exam, "listed": chosen, "left": y_exam}, lambda s: (s["hit"] / s["listed"], s["hit"] / s["left"])
    )
    return {
        "precision low": np.percentile(draws[:, 0], 2.5),
        "precision high": np.percentile(draws[:, 0], 97.5),
        "recall low": np.percentile(draws[:, 1], 2.5),
        "recall high": np.percentile(draws[:, 1], 97.5),
    }


band = pd.DataFrame({name: list_interval(lists[name]) for name in (RULE, MARK, CHOSEN, FOREST)}).T
more_found = people_bootstrap({"a": lists[CHOSEN] & y_exam, "b": lists[RULE] & y_exam}, lambda s: s["a"] - s["b"])
more_than_forest = people_bootstrap({"a": lists[CHOSEN] & y_exam, "b": lists[FOREST] & y_exam}, lambda s: s["a"] - s["b"])
more_than_mark = people_bootstrap({"a": lists[CHOSEN] & y_exam, "b": lists[MARK] & y_exam}, lambda s: s["a"] - s["b"])
exam_duel = compare.delong(y_exam, exam_scores[CHOSEN], exam_scores[FOREST])
fpr, tpr, cuts = roc_curve(y_exam, exam_scores[CHOSEN])
best_cut = int(np.argmax(tpr - fpr))
share_at_best = float((exam_scores[CHOSEN] >= cuts[best_cut]).mean())
sizes_grid = [150, 300, 450, 600, 750, 1000, 1500, 2250, 3000, 4500]
curve = {
    name: pd.DataFrame(
        [rt.list_quality(y_exam, rt.pick(exam, exam_scores[name], k, SEED)) for k in sizes_grid], index=sizes_grid
    )
    for name in (RULE, SHEET, MARK, CHOSEN, FOREST, TRUTH)
}
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.0))
for name, colour, style in (
    (RULE, GREY, ":"),
    (SHEET, AMBER, "--"),
    (MARK, PINK, "--"),
    (CHOSEN, BLUE, "-"),
    (TRUTH, INK, ":"),
):
    axes[0].plot(
        sizes_grid,
        curve[name]["recall"],
        color=colour,
        ls=style,
        lw=2.2 if name == CHOSEN else 1.6,
        marker="o",
        ms=3,
        label=name,
    )
    axes[1].plot(
        sizes_grid,
        curve[name]["precision"],
        color=colour,
        ls=style,
        lw=2.2 if name == CHOSEN else 1.6,
        marker="o",
        ms=3,
        label=name,
    )
for ax, title in (
    (axes[0], "Recall: share of those who resigned that were on the list"),
    (axes[1], "Precision: share of the list that resigned"),
):
    ax.axvline(CAPACITY, color=INK, lw=0.8)
    ax.yaxis.set_major_formatter(pct_axis)
    ax.set(title=title, xlabel="people on the list on each date", xscale="log")
    ax.set_xticks([150, 300, 750, 1500, 3000], ["150", "300", "750", "1,500", "3,000"])
    ax.minorticks_off()
axes[1].legend(frameon=False, fontsize=8.5)
plt.tight_layout()
plt.show()
shown = report.loc[
    [RULE, SHEET, MARK, TREE, LOGIT, FOREST, TRUTH],
    ["AUC", "resigned", "precision", "recall", "balanced accuracy", "accuracy"],
]
display(
    shown.assign(
        AUC=shown["AUC"].map("{:.3f}".format),
        **{c: shown[c].map("{:.1%}".format) for c in ("precision", "recall", "balanced accuracy", "accuracy")},
    )
)
display(band.map("{:.1%}".format))
c_row, r_row, t_row = report.loc[CHOSEN], report.loc[RULE], report.loc[TRUTH]
forest_ahead = bool(np.percentile(more_than_forest, 97.5) < 0)  # the interval of (chosen minus forest) lies below zero
forest_note = (
    f"So the tie of 2025 did not hold at the top of the list: in {YEAR} the forest's {CAPACITY} names were better, although the two rankings as a whole are equally good. The choice is not changed after seeing "
    f"the exam year, because that would turn the exam into a second round of choosing; it is written into the model card as the first thing to review, and chapter 11 puts a price on it."
    if forest_ahead
    else "The choice of chapter 7 holds."
)
explain(
    "Four ways of scoring a list",
    why="each measure answers a different question and hides a different thing. AUC: if one leaver and one stayer are picked at random, how often does the model rank the leaver higher? It judges the whole ranking. "
    "Precision: of the people on the list, how many resigned? That is what the HR partners feel. Recall: of those who resigned, how many were on the list? That is what the company feels. Balanced accuracy: the "
    "average of the share of leavers caught and the share of stayers left alone. Plain accuracy is shown only to be dismissed.",
    good="precision several times the base rate at the list size the business can handle; intervals computed by resampling people, because the same person is on two dates; and the ceiling, to know how much is luck.",
    bad=f"accuracy: a list with nobody on it is right {nobody['accuracy']:.1%} of the time here, more than any real list, and finds no one.",
    here=f"in {YEAR}, {y_exam.mean():.1%} of the rows end in a resignation ({int(y_exam.sum()):,} resignations). The {CHOSEN.lower()} puts {int(c_row['resigned'])} of them on its two lists of {CAPACITY}: precision "
    f"{c_row['precision']:.1%} (95% interval {band.loc[CHOSEN, 'precision low']:.1%} to {band.loc[CHOSEN, 'precision high']:.1%}), {c_row['precision'] / y_exam.mean():.1f} times the base rate, recall "
    f"{c_row['recall']:.1%}, balanced accuracy {c_row['balanced accuracy']:.1%}, AUC {c_row['AUC']:.3f}. Today's rule finds {int(r_row['resigned'])} (precision {r_row['precision']:.1%}): the model finds "
    f"{int(c_row['resigned'] - r_row['resigned'])} more, with a 95% interval from {np.percentile(more_found, 2.5):.0f} to {np.percentile(more_found, 97.5):.0f}. Against the managers' marks the difference is "
    f"{int(c_row['resigned'] - report.loc[MARK, 'resigned']):+d} ({np.percentile(more_than_mark, 2.5):.0f} to {np.percentile(more_than_mark, 97.5):.0f}), and against the forest "
    f"{int(c_row['resigned'] - report.loc[FOREST, 'resigned']):+d} ({np.percentile(more_than_forest, 2.5):.0f} to {np.percentile(more_than_forest, 97.5):.0f}), with the same AUC ({exam_duel['auc_a']:.3f} against "
    f"{exam_duel['auc_b']:.3f}, DeLong p {stats.fmt_p(exam_duel['p'])}). {forest_note} A model that knew every person's true risk would find {int(t_row['resigned'])} (precision {t_row['precision']:.1%}, AUC {t_row['AUC']:.3f}). "
    f"Even that is far from 100%: who resigns in a given half-year is partly luck. Balanced accuracy peaks at {(tpr[best_cut] + 1 - fpr[best_cut]) / 2:.1%} with {share_at_best:.0%} of the staff on the list, "
    f"which no HR team could talk to: the right cut depends on capacity, not on a formula.",
    plain=f"one in four people on the model's list resigns within six months, against one in {1 / r_row['precision']:.0f} on today's list and one in {1 / y_exam.mean():.0f} in the company. A perfect crystal ball "
    f"would get to {t_row['precision']:.0%}, not to 100%.",
)

# %%
curve_view = cal.reliability(y_exam, exam_scores[CHOSEN], bins=10)
ece_exam = float(cal.ece(y_exam, exam_scores[CHOSEN]))
ratio_exam = float(exam_scores[CHOSEN].mean() / y_exam.mean())
far = lambda frame: (frame["work_mode"] == "Hybrid") & (
    frame["commute_km"] > 30
)  # noqa: E731  the people the new office rule bears on
drift_rows = []
for label, frame, scores in (
    ("2025 (model fitted to 2024)", valid, valid_scores[LOGIT] if CHOSEN == LOGIT else valid_scores[FOREST]),
    (f"{YEAR} (model fitted to 2025)", exam, exam_scores[CHOSEN]),
):
    for group, mask in (
        ("hybrid, more than 30 km away", far(frame).to_numpy()),
        ("everybody else", ~far(frame).to_numpy()),
    ):
        drift_rows.append(
            {
                "year": label,
                "group": group,
                "people": int(mask.sum()),
                "predicted": float(scores[mask].mean()),
                "resigned": float(frame["leaves"].to_numpy()[mask].mean()),
            }
        )
drift = pd.DataFrame(drift_rows)
drift["resigned over predicted"] = drift["resigned"] / drift["predicted"]
fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.8))
axes[0].plot(curve_view["predicted"], curve_view["observed"], color=BLUE, lw=2, marker="o")
axes[0].plot([0, curve_view["predicted"].max()], [0, curve_view["predicted"].max()], color=GREY, ls="--", lw=1.2)
axes[0].xaxis.set_major_formatter(pct_axis)
axes[0].yaxis.set_major_formatter(pct_axis)
axes[0].set(
    title=f"{YEAR}: predicted risk against what happened, in ten groups",
    xlabel="average predicted risk in the group",
    ylabel="share that resigned",
)
x = np.arange(2)
for k, (group, colour) in enumerate((("hybrid, more than 30 km away", ORANGE), ("everybody else", BLUE))):
    part = drift[drift["group"] == group]
    axes[1].bar(x + (k - 0.5) * 0.36, part["resigned over predicted"], width=0.36, color=colour, label=group)
axes[1].axhline(1, color=INK, lw=0.9)
axes[1].set(
    title="Resignations over what the model expected",
    xticks=x,
    xticklabels=["2025", str(YEAR)],
    ylim=(0, drift["resigned over predicted"].max() * 1.25),
)
axes[1].legend(frameon=False, fontsize=8.5)
plt.tight_layout()
plt.show()
display(drift.round(3))
far_now, far_before = (
    drift[(drift["group"] != "everybody else")].iloc[1],
    drift[(drift["group"] != "everybody else")].iloc[0],
)
rest_now = drift[drift["group"] == "everybody else"].iloc[1]
explain(
    "Can the probabilities be believed, and did anything change in 2026?",
    why="a list only needs the order to be right. But chapter 11 multiplies the risks by money, and then the numbers themselves have to be right: when the model says 20%, about one in five should resign. And a "
    "model learns the world of its training years; when the company changes a rule, the model does not know.",
    good="points on the diagonal of the left panel, and a ratio of resignations to predictions close to 1 in every group that matters.",
    bad="a group whose ratio jumps from one year to the next: the model's picture of those people is out of date.",
    here=f"over the whole year the model expected {exam_scores[CHOSEN].mean():.1%} and {y_exam.mean():.1%} resigned (ratio {1 / ratio_exam:.2f}); the average gap between predicted and observed over ten groups is "
    f"{ece_exam:.1%}. In January {YEAR} the company asked hybrid staff to come to the office four days a week instead of two. For hybrid people who live more than 30 km away ({far_now['people']:,} rows) the model "
    f"expected {far_now['predicted']:.1%} and {far_now['resigned']:.1%} resigned: {far_now['resigned over predicted']:.2f} times the prediction, against {far_before['resigned over predicted']:.2f} the year before. "
    f"The simulator confirms the cause: from January {YEAR} a long commute weighs {sim.EFFECTS['commute hybrid after the return to the office'] / sim.EFFECTS['commute hybrid']:.0f} times as much for hybrid staff. "
    f"The model had seen the commute matter a little and could not know that it would matter a lot. For everybody else the ratio is {rest_now['resigned over predicted']:.2f}: slightly fewer resignations than "
    f"predicted, because resignations have been falling every year and the model learned from the years before. Chapter 12 turns both ratios into an alarm.",
    plain="on average the model's percentages are a little high and can be trusted. For one group they became too low the month the company changed its office rule, and the model had no way of knowing.",
)


# %% [markdown]
# ## 9 · Why the model says what it says: transparency and explainability
#
# A manager who is told "this person is on the list" will ask why, and so may the person. There are two ways to be
# able to answer. **Transparency** is a property of the model: it can be read before it predicts anything, the way
# a table of weights or a printed tree can. **Explainability** is something done to a model afterwards: a method
# that says, for any model, which inputs pushed a given prediction up or down. This chapter does both, with the
# logistic regression (transparent) and the random forest (which needs explaining), and then checks the
# explanations against the simulator, because an explanation describes the model and not the world.

# %%
chapter("9 · Why the model says what it says: transparency and explainability")


def raw_input(column: str) -> str:
    """The input a prepared column comes from (a category spread over several columns, or the flag of a gap)."""
    column = column.replace("missingindicator_", "")
    for name in rt.CATEGORICAL:
        if column.startswith(name + "_"):
            return name
    return column


logit_prep, logit_fit = final[LOGIT][0], final[LOGIT][-1]
columns_out = logit_prep.get_feature_names_out()
prepared_learn = logit_prep.transform(learn_all[rt.FEATURES])
centre = np.asarray(prepared_learn.mean(axis=0)).ravel()
weights = pd.DataFrame({"column": columns_out, "input": [raw_input(c) for c in columns_out], "weight": logit_fit.coef_[0]})
weights = weights[weights["weight"].abs() > 1e-8].assign(odds=lambda f: np.exp(f["weight"]))
weights["reads as"] = [
    rt.LABELS.get(
        c,
        c.replace("department_", "department: ")
        .replace("work_mode_", "works: ")
        .replace("hire_source_", "hired by: ")
        .replace("site_", "site: ")
        .replace("missingindicator_", "no value for: "),
    )
    for c in weights["column"]
]
weights = weights.sort_values("weight", key=np.abs, ascending=False)
forest_prep, forest_fit = final[FOREST][0], final[FOREST][-1]
forest_columns = forest_prep.get_feature_names_out()
sample_explain = exam.sample(300, random_state=SEED)
shap_values = shap.TreeExplainer(forest_fit).shap_values(
    forest_prep.transform(sample_explain[rt.FEATURES]), check_additivity=False
)[:, :, 1]
shap_by_input = (
    pd.DataFrame(np.abs(shap_values), columns=forest_columns)
    .T.groupby([raw_input(c) for c in forest_columns])
    .sum()
    .T.mean()
)
check_rows = valid.sample(4000, random_state=SEED)
shuffled = permutation_importance(
    final[FOREST], check_rows[rt.FEATURES], check_rows["leaves"], n_repeats=2, scoring="roc_auc", random_state=SEED
)
shuffle_by_input = pd.Series(shuffled.importances_mean, index=rt.FEATURES)
logit_by_input = (
    pd.DataFrame(
        np.abs((np.asarray(logit_prep.transform(sample_explain[rt.FEATURES])) - centre) * logit_fit.coef_[0]),
        columns=columns_out,
    )
    .T.groupby([raw_input(c) for c in columns_out])
    .sum()
    .T.mean()
)
importance = pd.DataFrame(
    {
        "logistic regression": logit_by_input / logit_by_input.sum(),
        "forest, SHAP": shap_by_input / shap_by_input.sum(),
        "forest, shuffling": shuffle_by_input.clip(lower=0) / shuffle_by_input.clip(lower=0).sum(),
    }
).fillna(0)
importance = importance.sort_values("forest, SHAP", ascending=False)
top_inputs = importance.index[:12][::-1]
agreement = float(st.spearmanr(importance["logistic regression"], importance["forest, SHAP"])[0])
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
head = weights.head(12).iloc[::-1]
axes[0].barh(head["reads as"], head["odds"] - 1, left=1, color=np.where(head["weight"] > 0, "C1", "C0"))
axes[0].axvline(1, color=INK, lw=0.8)
axes[0].set(
    title="Logistic regression: the 12 largest weights, as odds ratios",
    xlabel="odds of resigning multiplied by (per standard deviation, or for the category)",
)
ypos = np.arange(len(top_inputs))
for k, (column, colour) in enumerate(
    (("logistic regression", BLUE), ("forest, SHAP", ORANGE), ("forest, shuffling", GREEN))
):
    axes[1].barh(ypos + (1 - k) * 0.27, importance.loc[top_inputs, column], height=0.27, color=colour, label=column)
axes[1].set(title="Share of each model's attention, by input", yticks=ypos, yticklabels=[rt.LABELS[i] for i in top_inputs])
axes[1].xaxis.set_major_formatter(pct_axis)
axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
plt.tight_layout()
plt.show()
symptoms = ["absence_per_month", "absence_change", "leave_per_month"]
tenure_pair = float(importance.loc[["tenure_months", "tenure_log"], "forest, shuffling"].sum())
explain(
    "What the models look at",
    why="before trusting a list, HR has to know what it is made of. For the logistic regression that is a table: each weight says by how much the odds of resigning are multiplied when the input rises by one "
    "standard deviation. A forest has no such table, so two methods estimate it from outside. Shuffling an input and measuring how much the AUC falls says how much the model relies on it. SHAP splits every single "
    "prediction among the inputs, in a way that adds up exactly to the prediction, and averaging the sizes of those shares gives a ranking.",
    good="rankings that agree across methods and that an HR partner finds sensible; and knowing the traps: two inputs that say the same thing share their importance, and each looks smaller than it is.",
    bad="reading importance as cause. An input is important when the model uses it, not when changing it would change anything.",
    here=f"the logistic regression kept {len(weights)} of {len(columns_out)} columns. Its largest weights: {head['reads as'].iloc[-1]} (odds x{head['odds'].iloc[-1]:.2f}), {head['reads as'].iloc[-2]} "
    f"(x{head['odds'].iloc[-2]:.2f}) and {head['reads as'].iloc[-3]} (x{head['odds'].iloc[-3]:.2f}). The two models look at the same things: the rank correlation between their importances is {agreement:.2f}. "
    f"{importance.loc[symptoms, 'forest, SHAP'].sum():.0%} of the forest's attention and {importance.loc[symptoms, 'logistic regression'].sum():.0%} of the logistic regression's go to absences and booked days off. "
    f"The simulator knows those are not causes of anything: they are what looking for another job looks like from the payroll system. Pay against the market, which the simulator knows to be a cause, gets "
    f"{importance.loc['pay_position', 'forest, SHAP']:.0%} and {importance.loc['pay_position', 'logistic regression']:.0%}. And tenure enters twice (in months and as a logarithm): shuffling either one alone leaves the "
    f"other in place, so each looks small and together they are {tenure_pair:.0%} of the shuffling importance.",
    plain="both models mostly notice the signs that somebody is already looking (missed days, single days off) and how new they are. That makes a good alarm. It does not say why people leave.",
    topics=["transparency"],
)

# %% [markdown]
# **How the prediction moves with one input: PDP and ICE.** A partial dependence plot (PDP) takes a group of people,
# sets one input to the same value for all of them, asks the model, and repeats for every value: the average answer
# is the curve. The individual lines it averages are called ICE curves (individual conditional expectation). Here
# the input is pay against the market, and the simulator can draw the curve no model can: what would truly happen
# to the same people.


# %%
def ice(model, rows: pd.DataFrame, column: str, grid: np.ndarray) -> np.ndarray:
    """One line per person: the model's answer when `column` is set to each grid value and nothing else changes."""
    return np.column_stack([rt.score(model, rt.design(rows.assign(**{column: value}))) for value in grid])


pay_grid = np.round(np.linspace(0.80, 1.12, 17), 2)
ice_rows = exam[exam["date"] == f"{YEAR}-01-01"].sample(400, random_state=SEED)
lines = {name: ice(final[name], ice_rows, "pay_position", pay_grid) for name in (LOGIT, FOREST)}
true_lines = np.column_stack([sim.risk_at_pay(ice_rows, value) for value in pay_grid])
tenure_grid = np.array([1, 3, 6, 9, 12, 18, 24, 36, 48, 72, 96, 144, 200])
tenure_lines = {name: ice(final[name], ice_rows, "tenure_months", tenure_grid) for name in (LOGIT, FOREST)}
at = lambda value: int(np.argmin(np.abs(pay_grid - value)))  # noqa: E731
fall = {
    name: float(grid_lines[:, at(0.85)].mean() - grid_lines[:, at(1.0)].mean())
    for name, grid_lines in {**lines, "truth": true_lines}.items()
}
person_fall = {
    name: np.percentile(grid_lines[:, at(0.85)] - grid_lines[:, at(1.0)], [10, 90])
    for name, grid_lines in {**lines, "truth": true_lines}.items()
}  # how different people are
fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0))
for ax, name in zip(axes[:2], (FOREST, LOGIT)):
    for row in lines[name][:70]:
        ax.plot(pay_grid, row, color=GREY, lw=0.5, alpha=0.5)
    ax.plot(pay_grid, lines[name].mean(0), color=BLUE, lw=2.6, label="the model's average (PDP)")
    ax.plot(pay_grid, true_lines.mean(0), color=ORANGE, lw=2.2, ls="--", label="what would truly happen")
    ax.set(title=f"{name}: risk against pay", xlabel="pay as a share of market pay", ylim=(0, 0.3))
    ax.xaxis.set_major_formatter(pct_axis)
    ax.yaxis.set_major_formatter(pct_axis)
axes[0].legend(frameon=False, fontsize=8)
axes[0].text(0.81, 0.275, "thin lines: one person each (ICE)", fontsize=8, color=INK)
for name, colour in ((FOREST, ORANGE), (LOGIT, BLUE)):
    axes[2].plot(tenure_grid, tenure_lines[name].mean(0), color=colour, lw=2.2, marker="o", ms=3, label=name)
axes[2].set(
    title="Risk against tenure (PDP)",
    xlabel="months of tenure",
    xscale="log",
    xticks=[1, 6, 24, 96],
    xticklabels=["1", "6", "24", "96"],
)
axes[2].yaxis.set_major_formatter(pct_axis)
axes[2].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()
first_year = {
    name: float(
        tenure_lines[name].mean(0)[list(tenure_grid).index(9)] / tenure_lines[name].mean(0)[list(tenure_grid).index(1)]
    )
    for name in (LOGIT, FOREST)
}
explain(
    "PDP and ICE: what the model believes pay does, and what pay really does",
    why="importance says that an input matters, not how. The PDP shows the shape: flat, a slope, a threshold. The ICE lines show whether that shape is the same for everybody; when they fan out, the model treats "
    "people differently, which means it has found an interaction. Next to the true curve the plot answers a question that matters before promising anything to anybody: does the model know what a raise does?",
    good="a PDP close to the true curve, and ICE lines that fan out where the truth says people differ.",
    bad="reading a PDP as the effect of changing the input in real life without checking. The model only knows how risk and pay went together in the past, among people who differed in many other ways.",
    here=f"moving everybody from 100% to 85% of market pay raises the average risk by {pts(fall[FOREST])} according to the forest and {pts(fall[LOGIT])} according to the logistic regression. The truth is "
    f"{pts(fall['truth'])}: the models recover {min(fall[FOREST], fall[LOGIT]) / fall['truth']:.0%} to {max(fall[FOREST], fall[LOGIT]) / fall['truth']:.0%} of it. That is much better than chapter 4 suggested, where pay "
    f"alone seemed to explain nothing: with tenure in the same model, pay is compared between people of similar seniority. What the average hides is how much people differ. In truth the same pay cut adds "
    f"{100 * person_fall['truth'][0]:.1f} points for one person in ten and more than {100 * person_fall['truth'][1]:.1f} for another one in ten; the forest's lines span {100 * person_fall[FOREST][0]:.1f} to "
    f"{100 * person_fall[FOREST][1]:.1f} and the logistic regression's {100 * person_fall[LOGIT][0]:.1f} to {100 * person_fall[LOGIT][1]:.1f}. The third panel is where the two models differ: for the forest the "
    f"risk at nine months of tenure is {first_year[FOREST]:.1f} times that of the first month, for the logistic regression {first_year[LOGIT]:.1f} times. The simulator's first three months are quiet (people are too "
    f"new to be looking), and only a model that can bend sees it.",
    plain="on average both models have a fair idea of what pay does, once they compare people of the same seniority. They are less good at telling for whom it matters most, and that is exactly what "
    "one needs to know before offering somebody a raise.",
    topics=["PDP (partial dependence)", "ICE curves"],
)

# %% [markdown]
# **One person.** The explanation HR will be asked for is never about the model in general. It is about a name on
# the list. Below, one person from the lists of July 2026: of those who are on both models' lists and have gone
# more than three years without a promotion, the one paid lowest against the market. Explained three ways: by the
# logistic regression's own arithmetic, by SHAP on the forest, and by LIME on the forest.

# %%
july = exam[exam["date"] == f"{YEAR}-07-01"].assign(
    on_both=lambda f: lists[LOGIT][f.index] & lists[FOREST][f.index],
    s_logit=lambda f: exam_scores[LOGIT][f.index],
    s_forest=lambda f: exam_scores[FOREST][f.index],
)
candidates = july[
    july["on_both"] & (july["months_since_promotion"] > 36) & july["overtime"].notna() & july["commute_km"].notna()
]
case = candidates.sort_values("pay_position").iloc[
    0
]  # on both lists, more than three years without a promotion, and the lowest pay against the market
case_frame = pd.DataFrame([case])
forest_predict = lambda frame: rt.score(final[FOREST], rt.design(frame))  # noqa: E731
logit_share = (
    pd.Series(
        (np.asarray(logit_prep.transform(case_frame[rt.FEATURES])).ravel() - centre) * logit_fit.coef_[0], index=columns_out
    )
    .groupby([raw_input(c) for c in columns_out])
    .sum()
)
explainer = shap.TreeExplainer(forest_fit)
case_shap = (
    pd.Series(
        explainer.shap_values(forest_prep.transform(case_frame[rt.FEATURES]), check_additivity=False)[0, :, 1],
        index=forest_columns,
    )
    .groupby([raw_input(c) for c in forest_columns])
    .sum()
)
background = learn_all[rt.FEATURES].sample(3000, random_state=SEED)
local = xai.lime(forest_predict, case[rt.FEATURES], background, rt.NUMERIC, rt.CATEGORICAL, n_samples=3000, seed=SEED)
steady = xai.lime_stability(
    forest_predict, case[rt.FEATURES], background, rt.NUMERIC, rt.CATEGORICAL, seeds=range(8), n_samples=3000
)
narrow = xai.lime(
    forest_predict,
    case[rt.FEATURES],
    background,
    rt.NUMERIC,
    rt.CATEGORICAL,
    n_samples=3000,
    seed=SEED,
    width=local["width"] / 3,
)
# LIME's weights are slopes around the person; times how far the person stands from the average they become shares that can be set next to SHAP's
distance = pd.Series(
    {
        c: (
            (case[c] - background[c].mean()) / background[c].std()
            if c in rt.NUMERIC
            else 1 - (background[c] == case[c]).mean()
        )
        for c in rt.FEATURES
    }
).fillna(0)
three = pd.DataFrame(
    {
        "logistic regression (log-odds)": logit_share,
        "forest, SHAP (probability)": case_shap,
        "forest, LIME (probability)": steady["mean weight"] * distance,
    }
).fillna(0)
order_case = three["forest, SHAP (probability)"].abs().sort_values(ascending=False).index[:8][::-1]
fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9), sharey=True)
for ax, column in zip(axes, three.columns):
    values = three.loc[order_case, column]
    ax.barh(
        [rt.LABELS[i] for i in order_case],
        values,
        color=np.where(values > 0, "C1", "C0"),
        xerr=(steady["sd across runs"] * distance.abs()).loc[order_case] * 2 if "LIME" in column else None,
        ecolor=INK,
    )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_title(column, fontsize=10)
plt.tight_layout()
plt.show()
facts = pd.DataFrame({"input": [rt.LABELS[i] for i in order_case[::-1]], "this person": [f"{case[i]:.2f}" if isinstance(case[i], (float, np.floating)) else str(case[i]) for i in order_case[::-1]],
                      "typical (median or most common)": [f"{learn_all[i].median():.2f}" if i in rt.NUMERIC else str(learn_all[i].mode()[0]) for i in order_case[::-1]]})  # fmt: skip
display(facts)
top3 = {column: set(three[column].abs().sort_values(ascending=False).index[:3]) for column in three.columns}
shared_interpreters = top3["forest, SHAP (probability)"] & top3["forest, LIME (probability)"]
shared_models = top3["forest, SHAP (probability)"] & top3["logistic regression (log-odds)"]
name_list = lambda keys: ", ".join(rt.LABELS[i] for i in sorted(keys)) if keys else "none"  # noqa: E731
sign_flips = int((~steady["same sign in all runs"]).sum())
sign_flips_shown = int((~steady.loc[order_case, "same sign in all runs"]).sum())
base_forest = float(explainer.expected_value[1])
explain(
    "Explaining one prediction: the model's own arithmetic, SHAP and LIME",
    why="a logistic regression explains itself: each input adds its weight times how far the person is from the average, and the sum is the score. That is transparency. A forest cannot do that, so two methods "
    "explain it from outside. SHAP shares out the gap between this person's prediction and the average prediction among the inputs, fairly and exactly. LIME draws thousands of imaginary people around this one, "
    "asks the forest about each, and fits a small linear model to its answers near the person; the weights of that small model, times how far the person stands from the average, are the explanation.",
    good="the methods naming the same few inputs, with the same signs; a LIME that fits the forest well near the person and gives the same answer when it is run again.",
    bad="one explanation shown as if it were the reason. LIME depends on random draws and on how near 'near' is; run twice it can rank the inputs differently, and nobody notices unless it is run twice.",
    here=f"this person works in {case['department']}, has {case['tenure_months'] / 12:.1f} years of tenure, is paid {case['pay_position']:.0%} of the market and was last promoted {case['months_since_promotion'] / 12:.1f} "
    f"years ago. The forest gives {case['s_forest']:.0%} (its average is {base_forest:.0%}) and the logistic regression {case['s_logit']:.0%}. The forest's two interpreters share "
    f"{len(shared_interpreters)} of their top three inputs ({name_list(shared_interpreters)}); SHAP on the forest and the logistic regression's own sums share {len(shared_models)} ({name_list(shared_models)}). The SHAP shares add up to the prediction exactly "
    f"({base_forest:.3f} + {case_shap.sum():+.3f} = {base_forest + case_shap.sum():.3f}). LIME's local model reproduces {local['r2']:.0%} of the forest's variation around the person; over eight runs with "
    f"different draws, {sign_flips} of {len(steady)} inputs change sign ({sign_flips_shown} of the eight in the figure; the rest have weights near zero), and with a neighbourhood three times narrower the weight of {rt.LABELS[order_case[-1]]} goes from "
    f"{local['weights'].set_index('feature').loc[order_case[-1], 'weight']:+.3f} to {narrow['weights'].set_index('feature').loc[order_case[-1], 'weight']:+.3f}. The black lines on the third panel are that wobble.",
    plain="asked why this person is on the list, the simple model can show its sums. The forest needs an interpreter, and two interpreters give similar but not identical accounts. For a list about people, "
    "'the model can show its sums' is worth a lot.",
    topics=["LIME", "explainability"],
)

# %% [markdown]
# **What would have to change?** A counterfactual explanation answers the question an employee or a manager would
# actually ask: what is the smallest change that would take this person off the list? Only things the company
# controls are allowed to move: pay, a promotion, overtime, where the person works. Absences are not on the menu.
# They would lower the score more cheaply than anything else, and change nothing about the person.

# %%
market_salary = lambda row: row["salary"] / row["pay_position"]  # noqa: E731
actions = {"pay_position": [0.92, 0.97, 1.00], "months_since_promotion": [0.0], "overtime": [3.0], "work_mode": ["Hybrid"]}
costs = {
    "pay_position": lambda row, value: (value - row["pay_position"]) * market_salary(row),  # a year of the higher salary
    "months_since_promotion": lambda row, value: 0.08 * row["salary"],  # a promotion comes with 8%
    "overtime": lambda row, value: max(row["overtime"] - value, 0)
    * 12
    * row["salary"]
    / 2080,  # somebody else works those hours
    "work_mode": lambda row, value: 0.0,
}
cut_july = {name: float(np.sort(exam_scores[name][july.index])[-CAPACITY]) for name in (LOGIT, FOREST)}
options = {}
for name in (LOGIT, FOREST):
    found = xai.counterfactuals(
        lambda frame, m=final[name]: rt.score(m, rt.design(frame)),
        case,
        actions,
        costs,
        target=cut_july[name],
        max_changes=2,
        columns=list(exam.columns),
    )
    options[name] = found.assign(
        changes=found["changes"].replace(
            {
                "pay_position": "pay",
                "months_since_promotion to 0": "a promotion",
                "overtime to 3": "overtime down to 3 hours",
                "work_mode to Hybrid": "hybrid work",
            },
            regex=True,
        )
    )
both_options = options[LOGIT][["changes", "n", "cost", "probability", "reaches target"]].merge(
    options[FOREST][["changes", "probability", "reaches target"]], on="changes", suffixes=(" (logistic)", " (forest)")
)
true_now = float(case["true_risk"])
true_after = {value: float(sim.risk_at_pay(case_frame, value)[0]) for value in actions["pay_position"]}
both_options["true risk"] = [
    true_after.get(float(c.replace("pay to ", ""))) if c.startswith("pay to ") and " and " not in c else np.nan
    for c in both_options["changes"]
]
display(both_options.sort_values(["n", "cost"]).head(9).round(3))
cheapest = {name: options[name][options[name]["reaches target"]].sort_values("cost").head(1) for name in (LOGIT, FOREST)}
menu = [
    {"pay_position": 0.92},
    {"pay_position": 0.97},
    {"pay_position": 1.0},
    {"months_since_promotion": 0.0},
    {"overtime": 3.0},
    {"work_mode": "Hybrid"},
]
menu += [{**a, **b} for i, a in enumerate(menu) for b in menu[i + 1 :] if not set(a) & set(b)]
july_list = july[lists[CHOSEN][july.index]]
best_reachable = np.min([rt.score(final[CHOSEN], rt.design(july_list.assign(**change))) for change in menu], axis=0)
movable = float((best_reachable < cut_july[CHOSEN]).mean())
underpaid = exam[lists[CHOSEN] & (exam["pay_position"] < sim.CONVERSATION["pay threshold"])]
raised = underpaid.assign(pay_position=sim.CONVERSATION["pay corrected to"])
claim = {
    name: float((rt.score(final[name], underpaid) - rt.score(final[name], rt.design(raised))).mean())
    for name in (LOGIT, FOREST)
}
claim["truth"] = float((underpaid["true_risk"] - sim.risk_at_pay(underpaid, sim.CONVERSATION["pay corrected to"])).mean())
cheap_text = {
    name: (
        f"{cheapest[name]['changes'].iloc[0]} ({usd(cheapest[name]['cost'].iloc[0])} a year)"
        if len(cheapest[name])
        else "nothing on the menu, alone or in pairs"
    )
    for name in (LOGIT, FOREST)
}
mid_pay = actions["pay_position"][1]
explain(
    "Counterfactuals: what would take this person off the list",
    why="an explanation that lists reasons leaves people with nothing to do. A counterfactual is an explanation one can act on: change this, and the answer changes. It is also the most dangerous kind, because "
    "it reads like a promise, and the model that makes it has only ever watched people; it has never seen anybody's pay being changed.",
    good="only changes the company can make, the cheapest first, and each promise checked against an experiment (or here, the simulator) before anybody acts on it.",
    bad="letting the search move anything: 'take fewer days off' lowers the score and leaves the person exactly as likely to resign; or 'be older'.",
    here=f"to be on the list of July a person needs a score above {cut_july[LOGIT]:.1%} for the logistic regression and {cut_july[FOREST]:.1%} for the forest; this person has {case['s_logit']:.1%} and "
    f"{case['s_forest']:.1%}. The cheapest way off the list is, for the logistic regression, {cheap_text[LOGIT]}, and for the forest, {cheap_text[FOREST]}. The simulator says this person's true risk is "
    f"{true_now:.1%} and that paying them {mid_pay:.0%} of the market would make it {true_after[mid_pay]:.1%}. Two wider facts put the example in its place. For {1 - movable:.0%} of the people on the July list "
    f"nothing on the menu, alone or in pairs, brings the score under the cut: they are there for how new they are and for their absences, which no offer changes. And across the {len(underpaid):,} people on the "
    f"{YEAR} lists who are below {sim.CONVERSATION['pay threshold']:.0%} of market pay, raising them to {sim.CONVERSATION['pay corrected to']:.0%} lowers the risk by {100 * claim[LOGIT]:.1f} points according to the "
    f"logistic regression and {100 * claim[FOREST]:.1f} according to the forest; in truth, by {100 * claim['truth']:.1f}. The models name a lever that exists and disagree with each other, and with the truth, about "
    f"its size. Their counterfactuals are a list of things worth trying, to be sized by an experiment. Chapter 11 uses one.",
    plain="the model can say 'a raise would take this person off the list', and it is right that pay is a lever, but not about how much it moves. What a raise really does has to be measured by trying it on "
    "some people and not on others.",
    topics=["counterfactual explanations"],
)


# %% [markdown]
# ## 10 · Fairness: who gets a conversation
#
# A stay conversation is something an employee gains from: time with HR, a development plan, sometimes a pay
# correction. So the list hands out a benefit, and the question is whether it hands it out fairly. The model never
# saw gender or age. This chapter checks what the list looks like by gender and age anyway, with three measures
# that ask three different questions:
#
# - **Demographic parity:** is each group put on the list at the same rate?
# - **Disparate impact:** the same as a ratio. The selection rate of each group over that of the most selected
#   group; below 0.8 is the "four-fifths" screening rule used for personnel decisions.
# - **Equal opportunity:** among the people who really went on to resign, was each group equally likely to be on
#   the list? This is the measure that says who missed a conversation they needed.

# %%
chapter("10 · Fairness: who gets a conversation")
WITH_MARK = "Logistic regression + manager's mark"
with_mark = rt.logistic(C_BEST, PENALTY, numeric=rt.NUMERIC + ["manager_flag"]).fit(learn_all, learn_all["leaves"])
exam_scores[WITH_MARK] = rt.score(with_mark, exam)
lists[WITH_MARK] = rt.pick(exam, exam_scores[WITH_MARK], CAPACITY, SEED)
report.loc[WITH_MARK] = rt.list_quality(y_exam, lists[WITH_MARK], exam_scores[WITH_MARK])
audited = [RULE, MARK, CHOSEN, WITH_MARK]
by_gender = {name: equity.audit(lists[name], y_exam, exam["gender"].map({"F": "Women", "M": "Men"})) for name in audited}
by_age = {name: equity.audit(lists[name], y_exam, exam["age_band"].astype(object)) for name in audited}
summary = pd.DataFrame({name: {"women on the list": by_gender[name].loc["Women", "selection rate"], "men on the list": by_gender[name].loc["Men", "selection rate"],
                               "impact ratio by gender": by_gender[name]["selection rate"].min() / by_gender[name]["selection rate"].max(),
                               "less selected": by_gender[name]["selection rate"].idxmin(), "recall, women": by_gender[name].loc["Women", "recall"], "recall, men": by_gender[name].loc["Men", "recall"],
                               "under 30 on the list": by_age[name].loc["Under 30", "selection rate"], "50 and over on the list": by_age[name].loc["50 and over", "selection rate"],
                               "impact ratio by age": by_age[name]["selection rate"].min() / by_age[name]["selection rate"].max(), "recall, under 30": by_age[name].loc["Under 30", "recall"],
                               "recall, 50 and over": by_age[name].loc["50 and over", "recall"]} for name in audited}).T  # fmt: skip
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1))
groups_shown = ["Women", "Men"] + pp.AGE_BANDS
for ax, column, title in (
    (axes[0], "selection rate", "Share of each group put on the list"),
    (axes[1], "recall", "Of those who resigned, share that was on the list"),
):
    for k, (name, colour) in enumerate(zip(audited, (GREY, PINK, BLUE, AMBER))):
        values = [by_gender[name].loc[g, column] for g in ("Women", "Men")] + [
            by_age[name].loc[g, column] for g in pp.AGE_BANDS
        ]
        ax.bar(np.arange(len(groups_shown)) + (k - 1.5) * 0.2, values, width=0.2, color=colour, label=name)
    ax.set(title=title, xticks=np.arange(len(groups_shown)), xticklabels=groups_shown)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.yaxis.set_major_formatter(pct_axis)
    ax.axvline(1.5, color=INK, lw=0.8)
base_by_group = [by_gender[CHOSEN].loc[g, "base rate"] for g in ("Women", "Men")] + [
    by_age[CHOSEN].loc[g, "base rate"] for g in pp.AGE_BANDS
]
marks = axes[0].scatter(
    np.arange(len(groups_shown)),
    np.array(base_by_group) * lists[CHOSEN].mean() / y_exam.mean(),
    marker="_",
    s=900,
    color=INK,
    zorder=4,
)
axes[0].legend(
    [marks], ["if the list followed each group's own rate of resigning"], frameon=False, fontsize=8, loc="upper right"
)
axes[1].legend(frameon=False, fontsize=8, loc="upper right")
plt.tight_layout()
plt.show()
display(by_gender[CHOSEN][["people", "selection rate", "impact ratio", "base rate", "recall", "precision"]].round(3))
display(by_age[CHOSEN][["people", "selection rate", "impact ratio", "base rate", "recall", "precision"]].round(3))
gaps_gender = equity.bootstrap_gaps(lists[CHOSEN], y_exam, exam["gender"], exam["employee_id"], n_boot=200, seed=SEED)
gaps_age = equity.bootstrap_gaps(
    lists[CHOSEN], y_exam, exam["age_band"].astype(object), exam["employee_id"], n_boot=200, seed=SEED
)
g_c, a_c = by_gender[CHOSEN], by_age[CHOSEN]
women_dept = exam.groupby("department")["gender"].apply(lambda g: (g == "F").mean())
inside = pd.DataFrame({"selected": lists[CHOSEN], "gender": exam["gender"], "department": exam["department"]})
inside = (
    inside[inside["department"].isin(["Customer Support", "Operations", "Sales", "Technology"])]
    .groupby(["department", "gender"])["selected"]
    .mean()
    .unstack()
)
explain(
    "Demographic parity, the four-fifths rule and equal opportunity",
    why="a list can be unfair without anybody intending it. If one group is offered conversations much less often than another, the company is giving a benefit unequally, whatever the reason. The three "
    "measures separate two situations that look alike: a group is on the list less because it resigns less (the list is following the risk), or a group is on the list less than its own leavers would justify "
    "(the list is missing them).",
    good="selection rates in proportion to each group's own rate of resigning, impact ratios above 0.8, and similar recall in every group. Where the first two fail and the third holds, the list is following "
    "the risk and the question becomes whether the benefit should follow the risk.",
    bad="declaring the model fair because gender and age are not among its inputs; or looking only at one measure.",
    here=f"by gender the model's list holds {g_c.loc['Women', 'selection rate']:.1%} of the women and {g_c.loc['Men', 'selection rate']:.1%} of the men: an impact ratio of {summary.loc[CHOSEN, 'impact ratio by gender']:.2f} "
    f"(95% interval {gaps_gender.loc['impact ratio', 'low']:.2f} to {gaps_gender.loc['impact ratio', 'high']:.2f}), {'below' if summary.loc[CHOSEN, 'impact ratio by gender'] < 0.8 else 'above'} the four-fifths line, "
    f"and it is the men who are selected less. Women resign more ({g_c.loc['Women', 'base rate']:.1%} against {g_c.loc['Men', 'base rate']:.1%}) because {women_dept['Customer Support']:.0%} of Customer Support is "
    f"women; inside a department the list treats both alike (Customer Support: {inside.loc['Customer Support', 'F']:.1%} of women and {inside.loc['Customer Support', 'M']:.1%} of men). Recall is "
    f"{g_c.loc['Women', 'recall']:.1%} for women and {g_c.loc['Men', 'recall']:.1%} for men. By age the gap is wide: {a_c.loc['Under 30', 'selection rate']:.1%} of the under-30s are on the list and "
    f"{a_c.loc['50 and over', 'selection rate']:.1%} of those 50 and over, an impact ratio of {summary.loc[CHOSEN, 'impact ratio by age']:.2f}. The young do resign more ({a_c.loc['Under 30', 'base rate']:.1%} against "
    f"{a_c.loc['50 and over', 'base rate']:.1%}), which the black marks in the left panel take into account; but recall falls too, from {a_c.loc['Under 30', 'recall']:.1%} to {a_c.loc['50 and over', 'recall']:.1%}: an "
    f"older employee who is about to resign is {a_c.loc['Under 30', 'recall'] / max(a_c.loc['50 and over', 'recall'], 1e-9):.1f} times less likely to be offered a conversation than a young one. Today's rule is worse "
    f"on both counts (impact ratio by age {summary.loc[RULE, 'impact ratio by age']:.2f}).",
    plain="the list is mostly young people, and not only because the young leave more: it also misses most of the older people who do leave. Nobody told the model anybody's age. It did not need to be told.",
    topics=["demographic parity", "equal opportunity", "disparate impact (four-fifths rule)"],
)

# %% [markdown]
# **Why leaving gender and age out is not enough, and what a human judgement brings with it.** Two more checks. First,
# whether the inputs the model does see give gender and age away. Second, the managers' flight-risk mark: chapter 7
# found it nearly as good as the model, so the obvious next step is to give it to the model as an input.

# %%
proxy_rows = valid.drop_duplicates("employee_id")
proxy_train = train.drop_duplicates("employee_id")
proxy = {}
for label, target_of in (
    ("is a woman", lambda f: f["gender"] == "F"),
    ("is under 30", lambda f: f["age"] < 30),
    ("is 50 or over", lambda f: f["age"] >= 50),
):
    fit_rows = proxy_train[proxy_train["age"].notna()]
    guess = rt.logistic(0.1).fit(fit_rows, target_of(fit_rows))
    known = proxy_rows[proxy_rows["age"].notna()]
    proxy[label] = float(roc_auc_score(target_of(known), rt.score(guess, known)))
leavers = learn_all[learn_all["leaves"]]
marked_leavers = leavers.groupby("gender")["manager_flag"].mean()
marked_all = learn_all.groupby("gender")["manager_flag"].mean()
looking_rows = truth_rows.merge(table[["date", "employee_id", "gender", "manager_flag"]], on=["date", "employee_id"])
marked_looking = looking_rows[looking_rows["looking"]].groupby("gender")["manager_flag"].mean()
g_m, g_w = by_gender[WITH_MARK], by_gender[CHOSEN]
gain_mark = int(report.loc[WITH_MARK, "resigned"] - report.loc[CHOSEN, "resigned"])
recall_gap = {
    name: float(by_gender[name].loc["Men", "recall"] - by_gender[name].loc["Women", "recall"])
    for name in (CHOSEN, WITH_MARK, MARK)
}
gap_draws = people_bootstrap(
    {
        "wm": lists[WITH_MARK] & y_exam & (exam["gender"] == "M").to_numpy(),
        "ww": lists[WITH_MARK] & y_exam & (exam["gender"] == "F").to_numpy(),
        "m": y_exam & (exam["gender"] == "M").to_numpy(),
        "w": y_exam & (exam["gender"] == "F").to_numpy(),
    },
    lambda s: s["wm"] / s["m"] - s["ww"] / s["w"],
)
bias_view = pd.DataFrame(
    {
        "list": [MARK, CHOSEN, WITH_MARK],
        "leavers found": [int(report.loc[n, "resigned"]) for n in (MARK, CHOSEN, WITH_MARK)],
        "AUC": [f"{report.loc[n, 'AUC']:.3f}" for n in (MARK, CHOSEN, WITH_MARK)],
        "share of women on the list": [
            f"{by_gender[n].loc['Women', 'selected'] / lists[n].sum():.0%}" for n in (MARK, CHOSEN, WITH_MARK)
        ],
        "recall, women": [f"{by_gender[n].loc['Women', 'recall']:.1%}" for n in (MARK, CHOSEN, WITH_MARK)],
        "recall, men": [f"{by_gender[n].loc['Men', 'recall']:.1%}" for n in (MARK, CHOSEN, WITH_MARK)],
        "impact ratio by gender": [
            f"{summary.loc[n, 'impact ratio by gender']:.2f} ({summary.loc[n, 'less selected'].lower()} less)"
            for n in (MARK, CHOSEN, WITH_MARK)
        ],
    }
)
display(pd.Series(proxy, name="AUC of guessing it from the model's inputs").round(3).to_frame())
display(bias_view)
explain(
    "Algorithmic bias: a model learns the judgement it is given, prejudice included",
    why="a model that is not shown a sensitive attribute can still reconstruct it from the rest (department, part-time, tenure). And when one of its inputs is a human judgement, it inherits whatever that judgement "
    "gets wrong about a group. Algorithmic bias is that: a systematic error against a group, learned from data that carried it.",
    good="knowing how well the inputs give the attribute away; checking every candidate input that comes from a person's opinion; and comparing recall by group with and without it.",
    bad="adding an input because it raises the AUC, without asking whose opinion it is.",
    here=f"from the model's own inputs, a second model can tell who is a woman with an AUC of {proxy['is a woman']:.2f}, who is under 30 with {proxy['is under 30']:.2f} and who is 50 or over with "
    f"{proxy['is 50 or over']:.2f}: the attributes were left out of the table, not out of the data. Now the mark. Managers mark {marked_all['M']:.1%} of the men and {marked_all['F']:.1%} of the women. Of the men who "
    f"went on to resign, {marked_leavers['M']:.0%} had been marked; of the women, {marked_leavers['F']:.0%}. The simulator shows what is behind it: among people who really were looking for another job, managers had "
    f"marked {marked_looking['M']:.0%} of the men and {marked_looking['F']:.0%} of the women. Managers do not expect a woman to leave. Giving the mark to the model raises its AUC from {report.loc[CHOSEN, 'AUC']:.3f} to "
    f"{report.loc[WITH_MARK, 'AUC']:.3f} and finds {gain_mark:+d} leavers. Nearly all of them are men: recall goes from {g_w.loc['Men', 'recall']:.1%} to {g_m.loc['Men', 'recall']:.1%} for men and from "
    f"{g_w.loc['Women', 'recall']:.1%} to {g_m.loc['Women', 'recall']:.1%} for women, so the difference between the two goes from {pts(recall_gap[CHOSEN])} to {pts(recall_gap[WITH_MARK])} (95% interval "
    f"{100 * np.percentile(gap_draws, 2.5):+.1f} to {100 * np.percentile(gap_draws, 97.5):+.1f}). No woman is worse off than before. The model has simply learned to find the leavers that managers can see.",
    plain="managers are good at sensing who is about to leave, and they sense it less in women. A model fed with their opinion finds many more of the men who leave and no more of the women. More accurate "
    "is not the same as fairer.",
    topics=["algorithmic bias"],
)

# %%
age_known = exam["age_band"].notna().to_numpy()
ages = exam["age_band"].astype(object).to_numpy()
share = CAPACITY / (len(exam) / exam["date"].nunique())


def with_cuts(cuts: dict) -> np.ndarray:
    """A list made with one cut-off per age group (people of unknown age keep the common one)."""
    common = np.sort(exam_scores[CHOSEN])[-int(lists[CHOSEN].sum())]
    return exam_scores[CHOSEN] >= np.array([cuts.get(a, common) for a in ages])


alternatives = {
    f"{CHOSEN}, one cut-off for everybody (kept)": lists[CHOSEN],
    WITH_MARK: lists[WITH_MARK],
    "One cut-off per age group: same share of each group": with_cuts(
        equity.equalising_thresholds(exam_scores[CHOSEN][age_known], y_exam[age_known], ages[age_known], share)
    ),
    "One cut-off per age group: same recall in each group": with_cuts(
        equity.equalising_thresholds(exam_scores[CHOSEN][age_known], y_exam[age_known], ages[age_known], share, "recall")
    ),
}
options_view = pd.DataFrame({name: {"on the list": int(chosen.sum()), "leavers found": int((chosen & y_exam).sum()), **{k: v for k, v in equity.gaps(chosen, y_exam, exam["age_band"].astype(object)).items() if k != "parity gap"},
                                    "impact ratio by gender": equity.gaps(chosen, y_exam, exam["gender"])["impact ratio"], "uses age or gender to decide": "one cut-off per" in name.lower()} for name, chosen in alternatives.items()}).T  # fmt: skip
options_view = options_view.rename(columns={"impact ratio": "impact ratio by age", "opportunity gap": "recall gap by age"})
display(options_view)
kept, marked_row, parity_row, recall_row = (options_view.iloc[k] for k in range(4))
explain(
    "What can be done about it, and what was decided",
    why="measuring unfairness is the easy half. Every remedy costs something: leavers not found, or a rule that looks at a person's age in order to treat ages alike, which in an employment decision is the very "
    "thing the law is there to prevent. And the measures do not agree with each other, so 'the fair option' does not exist until somebody says which measure counts.",
    good="each option with what it fixes, what it costs and what it does not fix; a decision taken by people who answer for it, with a lawyer in the room.",
    bad="an 'optimised for fairness' label on a model, with no account of what was traded.",
    here=f"four options on {YEAR}. Keeping the model without the manager's mark finds {kept['leavers found']} leavers; by gender its impact ratio is {kept['impact ratio by gender']:.2f} (it fails the four-fifths "
    f"screen, against men) and its recall favours women by {abs(100 * recall_gap[CHOSEN]):.1f} points. Adding the mark finds {marked_row['leavers found']}; its impact ratio is {marked_row['impact ratio by gender']:.2f} "
    f"(it passes the screen) and its recall favours men by {abs(100 * recall_gap[WITH_MARK]):.1f} points. So one measure prefers the first list and the other prefers the second. By age, a separate cut-off for each "
    f"group that puts the same share of every group on the list finds {parity_row['leavers found']} leavers, {kept['leavers found'] - parity_row['leavers found']} fewer, and still leaves a recall gap of "
    f"{parity_row['recall gap by age']:.0%}; one that equalises recall finds {recall_row['leavers found']}. Both use a person's age to decide. What was decided: one cut-off for everybody; the list is used only to "
    f"offer a conversation; what the conversation can offer is fixed by a written rule (a pay correction only below {sim.CONVERSATION['pay threshold']:.0%} of market pay, the same for everybody), so that neither the "
    f"score nor a manager decides about money; the gap by age is stated in the model card; and the three measures are recomputed every half-year. The mark stays out of the model for now, at a price of {marked_row['leavers found'] - kept['leavers found']} leavers not found, which chapter 11 "
    f"turns into money. Two reasons. Inside a score, a known blind spot of managers becomes invisible. And the model learned from marks given when nothing depended on them; once a mark decides who gets a "
    f"conversation, managers will mark differently. The alternative, taking the mark in and training managers on what this audit found, leaves no woman worse off and is a fair choice too: it belongs to the people "
    f"who answer for the list, not to the model.",
    plain="there is no setting that is fair by every measure. The fixes by age find fewer leavers and need the company to treat ages differently on purpose. The manager's opinion would find many more leavers, "
    "almost all of them men. It was left out for now, its cost is written down, and the people in charge can overrule that with the numbers in front of them.",
)


# %% [markdown]
# ## 11 · From the model to the money
#
# A list is worth something only if the conversation changes what the people on it do, and only if what that saves
# is more than what the conversations cost. Three numbers are needed: what a stay conversation changes, what a
# resignation costs, and what a conversation costs. The first one cannot come from the model. It comes from the
# pilot of January 2025, in which the people for a conversation were drawn at random.

# %%
chapter("11 · From the model to the money")
pilot = rt.pilot_effect(world.pilot, emp, "2025-01-01")
x0, n0, x1, n1 = pilot["counts"]
z_test = experiment.two_proportions(x0, n0, x1, n1)
pilot_test = stats.Result(
    "Two-proportion z-test", z_test.statistic, z_test.p, "Cohen's h", z_test.effect, z_test.effect_size, ci=z_test.ci,
    assumptions=[("at least 10 people who resigned and 10 who did not in each arm", bool(min(x0, x1, n0 - x0, n1 - x1) >= 10), f"the smallest count is {min(x0, x1):,}"),
                 ("people are independent and the arm was drawn at random", True, "one row per person; the draw was made by HR's system")],
)  # fmt: skip
KEPT = pilot[
    "risk ratio"
]  # of every resignation that would have happened, the share that still happens after a conversation
pilot_group = table[(table["date"] == "2025-01-01") & table["employee_id"].isin(world.pilot["employee_id"])]
display(
    pilot["table"]
    .rename(columns={"sum": "resigned within six months", "size": "people", "mean": "share"})
    .assign(share=lambda f: f["share"].map("{:.1%}".format))
)
pilot_test.show(
    "The pilot: what a stay conversation changes",
    why="the model predicts who will resign. It knows nothing about what happens if HR talks to them, and chapter 9 showed that its guesses about levers cannot be trusted. Only an experiment answers that: "
    "the same kind of people, some drawn at random for a conversation and some not, and the resignations counted afterwards.",
    good="two arms that differ only by the draw, enough people in each, the difference with its interval, and a clear statement of who was in the pilot, because the effect is known only for people like them.",
    bad="comparing people who had a conversation with people who did not when HR chose whom to talk to; or carrying the pilot's effect over to any group without saying so.",
    here=f"In January 2025, {n0 + n1:,} people in today's target group (6 to 24 months of tenure in three departments) were split by a draw. Without a conversation {x0 / n0:.1%} resigned within six months; with one, "
    f"{x1 / n1:.1%}. The risk ratio is {KEPT:.2f} (95% interval {pilot['risk ratio low']:.2f} to {pilot['risk ratio high']:.2f}): a conversation prevents {1 - KEPT:.0%} of the resignations that were coming, "
    f"somewhere between {1 - pilot['risk ratio high']:.0%} and {1 - pilot['risk ratio low']:.0%}. Each conversation cost {usd(pilot['cost per conversation'])} on average; {pilot['share pay corrected']:.1%} of them "
    f"ended in a pay correction, because people this new are still paid close to the market ({pilot_group['pay_position'].mean():.0%} of it on average).",
    plain="talking to people works: about three in ten of those who were going to resign stayed. That is known for recent hires in three departments, which is who was in the pilot.",
    topics=["odds ratio and relative risk"],
)

# %%
replace = rt.replacement_cost(exam, world.requisitions, before=f"{YEAR}-01-01")
talk = rt.conversation_cost(exam, sim.CONVERSATION)
cost_view = replace.groupby(exam["level"].map(dict(enumerate(sim.LEVELS, start=1)))).mean().reindex(sim.LEVELS)
cost_view["share of a year's salary"] = (
    (replace["total"] / exam["salary"]).groupby(exam["level"].map(dict(enumerate(sim.LEVELS, start=1)))).mean()
)
display(
    cost_view.assign(
        **{c: cost_view[c].map(usd) for c in replace.columns},
        **{"share of a year's salary": cost_view["share of a year's salary"].map("{:.0%}".format)},
    )
)
true_drop = (exam["true_risk"] - exam["risk_if_talked"]).to_numpy()
BENEFIT = "Knowing who can be persuaded"
exam_scores[BENEFIT] = true_drop * replace["total"].to_numpy() - talk["total"].to_numpy()
lists[BENEFIT] = rt.pick(exam, exam_scores[BENEFIT], CAPACITY, SEED)


def worth(chosen: np.ndarray, kept: float = KEPT, cost_scale: float = 1.0, effect_scale: float = 1.0) -> dict:
    """What a list is worth in a year, two ways: as the company can estimate it (the resignations that happened among the
    people on the list, times the pilot's effect) and as the simulator knows it (each person's true risk with and without
    the conversation)."""
    value = replace["total"].to_numpy()[chosen] * cost_scale
    spent = float(talk["total"].to_numpy()[chosen].sum())
    saved_est = float((y_exam[chosen] * (1 - kept) * value).sum())
    saved_true = float((true_drop[chosen] * effect_scale * value).sum())
    return {"conversations": int(chosen.sum()), "cost of the conversations": spent, "pay corrections": int(talk["pay corrected"].to_numpy()[chosen].sum()), "resignations avoided (pilot's effect)": float(y_exam[chosen].sum() * (1 - kept)),
            "net value (pilot's effect)": saved_est - spent, "resignations avoided (simulator)": float(true_drop[chosen].sum() * effect_scale), "net value (simulator)": saved_true - spent}  # fmt: skip


valued = [RULE, SHEET, MARK, CHOSEN, FOREST, WITH_MARK, TRUTH, BENEFIT]
money = pd.DataFrame({name: worth(lists[name]) for name in valued}).T
person_value = lambda chosen: chosen * (true_drop * replace["total"].to_numpy() - talk["total"].to_numpy())  # noqa: E731
duel = lambda a, b: people_bootstrap(
    {"a": person_value(lists[a]), "b": person_value(lists[b])}, lambda s: s["a"] - s["b"]
)  # noqa: E731
gain_rule, gain_forest, gain_mark_money = duel(CHOSEN, RULE), duel(FOREST, CHOSEN), duel(WITH_MARK, CHOSEN)
# the figure quoted for each difference is the difference of the two rows of the table; the bootstrap only supplies its interval
gain_forest_value = float(money.loc[FOREST, "net value (simulator)"] - money.loc[CHOSEN, "net value (simulator)"])
gain_mark_value = float(money.loc[WITH_MARK, "net value (simulator)"] - money.loc[CHOSEN, "net value (simulator)"])
relative_true = {
    name: float(true_drop[lists[name]].sum() / exam["true_risk"].to_numpy()[lists[name]].sum()) for name in (RULE, CHOSEN)
}
sizes_money = [150, 300, 450, 600, 750, 1000, 1500, 2250, 3000, 4500, 7500]
value_curve = {
    name: [worth(rt.pick(exam, exam_scores[name], k, SEED))["net value (simulator)"] for k in sizes_money]
    for name in (RULE, MARK, CHOSEN, TRUTH, BENEFIT)
}
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1))
shown_money = [RULE, SHEET, MARK, CHOSEN, FOREST, WITH_MARK]
ypos = np.arange(len(shown_money))
axes[0].barh(
    ypos + 0.19,
    money.loc[shown_money, "net value (pilot's effect)"],
    height=0.38,
    color=GREY,
    label="as the company can estimate it (pilot's effect)",
)
axes[0].barh(
    ypos - 0.19, money.loc[shown_money, "net value (simulator)"], height=0.38, color=BLUE, label="as the simulator knows it"
)
axes[0].set(title=f"Net value of the two lists of {YEAR}", yticks=ypos, yticklabels=shown_money)
axes[0].xaxis.set_major_formatter(usd_axis)
axes[0].tick_params(axis="x", labelsize=8)
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
for name, colour, style in (
    (RULE, GREY, ":"),
    (MARK, PINK, "--"),
    (CHOSEN, BLUE, "-"),
    (TRUTH, INK, ":"),
    (BENEFIT, GREEN, "--"),
):
    axes[1].plot(
        sizes_money,
        value_curve[name],
        color=colour,
        ls=style,
        lw=2.2 if name == CHOSEN else 1.6,
        marker="o",
        ms=3,
        label=name,
    )
axes[1].axhline(0, color=INK, lw=0.8)
axes[1].axvline(CAPACITY, color=INK, lw=0.8)
axes[1].set(
    title="Net value in a year, by how many people HR talks to each half-year",
    xscale="log",
    xlabel="conversations on each date",
)
axes[1].set_xticks([150, 300, 750, 1500, 3000, 7500], ["150", "300", "750", "1,500", "3,000", "7,500"])
axes[1].minorticks_off()
axes[1].yaxis.set_major_formatter(usd_axis)
axes[1].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()
display(
    money.assign(
        **{
            c: money[c].map(usd)
            for c in ("cost of the conversations", "net value (pilot's effect)", "net value (simulator)")
        }
    ).round(0)
)
m_c, m_r, m_t, m_b = (money.loc[n] for n in (CHOSEN, RULE, TRUTH, BENEFIT))
company_estimate = float(m_c["net value (pilot's effect)"])
at_size = dict(zip(sizes_money, value_curve[CHOSEN]))
next_block = (at_size[1500] - at_size[CAPACITY]) / (
    2 * (1500 - CAPACITY)
)  # what each conversation between the 751st and the 1,500th is worth, after its cost
last_block = (at_size[7500] - at_size[4500]) / (2 * (7500 - 4500))
double_capacity = float(at_size[1500] - at_size[CAPACITY])  # what a second team of HR partners would add in a year
perfect_peak = sizes_money[int(np.argmax(value_curve[TRUTH]))]
headcount = float(turn.loc[YEAR, "average headcount"])
rate_now, rate_new = float(turn.loc[YEAR, "Resignation"]), float(
    turn.loc[YEAR, "Resignation"] - m_c["resignations avoided (simulator)"] / headcount
)
explain(
    "What the list is worth",
    why="the same list can be valued two ways. The company's way: count the resignations that happened among the people on the list, assume the pilot's effect would have applied to them, and subtract the "
    "cost of the conversations. The simulator's way: it knows each person's chance of resigning with and without the conversation. The first is what a real company would report; the second says how far to trust it.",
    good="the model's list worth clearly more than today's, by an interval that excludes zero; the company's estimate close to the truth; and the size of the list chosen where one more conversation stops paying.",
    bad="valuing the list by the resignations 'predicted' instead of by an effect measured in an experiment; or forgetting that the conversations cost money.",
    here=f"replacing somebody costs from {usd(cost_view.loc['Associate', 'total'])} for an associate to {usd(cost_view.loc['Manager', 'total'])} for a manager, about {(replace['total'] / exam['salary']).mean():.0%} of a "
    f"year's salary. On the two lists of {YEAR}, today's rule avoids {m_r['resignations avoided (simulator)']:.0f} resignations and nets {usd(m_r['net value (simulator)'])}; the {CHOSEN.lower()} avoids "
    f"{m_c['resignations avoided (simulator)']:.0f} and nets {usd(m_c['net value (simulator)'])}. The difference is {usd(m_c['net value (simulator)'] - m_r['net value (simulator)'])} a year (95% interval "
    f"{usd(np.percentile(gain_rule, 2.5))} to {usd(np.percentile(gain_rule, 97.5))}). The company's own estimate for the model's list is {usd(company_estimate)}. "
    f"In truth a conversation removes {relative_true[CHOSEN]:.0%} of the risk of the people on the model's list and {relative_true[RULE]:.0%} on today's list; the pilot said {1 - KEPT:.0%}. The two prices left "
    f"open earlier: the forest's list would have been worth {susd(gain_forest_value)} more (interval {usd(np.percentile(gain_forest, 2.5))} to {usd(np.percentile(gain_forest, 97.5))}), and the manager's mark "
    f"{susd(gain_mark_value)} ({usd(np.percentile(gain_mark_money, 2.5))} to {usd(np.percentile(gain_mark_money, 97.5))}). A model that knew every true risk would net {usd(m_t['net value (simulator)'])}, "
    f"and one that knew who can be persuaded {usd(m_b['net value (simulator)'])}. With {m_c['resignations avoided (simulator)']:.0f} resignations avoided among {headcount:,.0f} people, the resignation rate of "
    f"{YEAR} would have been {rate_new:.1%} instead of {rate_now:.1%}.",
    plain=f"the model's list saves about {usd(round(m_c['net value (simulator)'], -4))} a year after paying for the conversations, about {usd(round(m_c['net value (simulator)'] - m_r['net value (simulator)'], -4))} "
    f"more than today's list. It moves the resignation rate by {100 * (rate_now - rate_new):.1f} points: a real saving, and a small dent in the problem.",
)

# %%
scales = [0.5, 0.75, 1.0, 1.5, 2.0]
effects_grid = [0.5, 0.75, 1.0, 1.25]
sensitivity = pd.DataFrame({f"replacement cost x{c:g}": {f"effect x{e:g}": worth(lists[CHOSEN], cost_scale=c, effect_scale=e)["net value (simulator)"] - worth(lists[RULE], cost_scale=c, effect_scale=e)["net value (simulator)"]
                                                          for e in effects_grid} for c in scales})  # fmt: skip
own_value = pd.DataFrame(
    {
        f"replacement cost x{c:g}": {
            f"effect x{e:g}": worth(lists[CHOSEN], cost_scale=c, effect_scale=e)["net value (simulator)"]
            for e in effects_grid
        }
        for c in scales
    }
)
pilot_range = {
    label: worth(lists[CHOSEN], kept=k)["net value (pilot's effect)"]
    for label, k in (
        ("weakest effect the pilot allows", pilot["risk ratio high"]),
        ("the pilot's estimate", KEPT),
        ("strongest effect the pilot allows", pilot["risk ratio low"]),
    )
}
display(own_value.map(usd))
display(sensitivity.map(usd))
display(pd.Series(pilot_range, name=f"net value of the {CHOSEN.lower()}'s lists, company's estimate").map(usd).to_frame())
worst_own, worst_gain = float(own_value.to_numpy().min()), float(sensitivity.to_numpy().min())
explain(
    "How much the answer depends on what was assumed",
    why="two inputs of the money are soft. What a resignation costs rests on assumptions about empty positions and new people getting up to speed that an accountant could argue with. And the effect of a "
    "conversation was measured once, on one kind of employee. A result that turns negative when either moves is not a result.",
    good="the model's list still worth more than today's, and still worth more than it costs, across the whole range of plausible values; and a reason for the size of the list.",
    bad="one headline figure, computed with the most favourable assumptions.",
    here=f"with the replacement cost between half and twice the estimate and the effect of a conversation between half and five quarters of the true one, the model's lists are worth from {usd(worst_own)} to "
    f"{usd(float(own_value.to_numpy().max()))} a year, and their advantage over today's rule goes from {usd(worst_gain)} to {usd(float(sensitivity.to_numpy().max()))}. "
    + (
        "The advantage over today's rule stays positive in every cell. "
        if worst_gain > 0
        else "The advantage over today's rule turns negative in the worst corner. "
    )
    + (
        "The lists pay for themselves in every cell. "
        if worst_own > 0
        else f"The lists themselves lose money in {int((own_value.to_numpy() < 0).sum())} of {own_value.size} cells, when a resignation is cheap and the conversation weak. "
    )
    + f"Seen with the pilot's own uncertainty, the company's estimate runs from {usd(pilot_range['weakest effect the pilot allows'])} to {usd(pilot_range['strongest effect the pilot allows'])}. The right panel "
    f"above answers a question nobody asked: is {CAPACITY} the right number? Each conversation between the {CAPACITY + 1}st and the 1,500th is still worth {usd(next_block)} after its own cost, so twice as many HR "
    f"partners would add {usd(double_capacity)} a year: more than the forest ({usd(gain_forest_value)}) or the managers' mark ({usd(gain_mark_value)}) would. It does not go on for ever. With a perfect "
    f"ranking the value peaks at about {perfect_peak:,} people per date and then falls, because the people further down hardly ever resign and some of them are owed a pay correction. The model's own curve is "
    f"still rising at 7,500 ({usd(last_block)} per conversation) only because its ranking is rough, and useful conversations are scattered far down its list.",
    plain="the list is worth more than today's under every assumption tried, and worth having in all but the most pessimistic one. And the cheapest way to save more is not a better model: it is more "
    "people to hold the conversations, up to a point.",
)


# %% [markdown]
# ## 12 · Deployment, risks and the model card
#
# A model about people needs more than a schedule. It needs a written account of what it is for, what it must not be
# used for, how it behaves for each group and who answers for it: a **model card**. And it needs alarms, because the
# two things that went wrong in 2026 (an office rule that changed, a list that found fewer leavers than another
# would have) were both visible in numbers that can be computed every half-year.

# %%
chapter("12 · Deployment, risks and the model card")
c_gender, c_age = by_gender[CHOSEN], by_age[CHOSEN]
card = pd.DataFrame(
    [
        (
            "What it is",
            f"A logistic regression with an {PENALTY.upper()} penalty (C = {C_BEST:g}) on {len(weights)} columns built from {len(rt.FEATURES)} inputs. Fitted on {len(learn_all):,} rows from 2023 to 2025. It can be printed: chapter 9 shows its weights.",
        ),
        (
            "What it answers",
            "On 1 January and 1 July: for each person employed who has not resigned, the chance of handing in a resignation in the next six months.",
        ),
        (
            "What it is for",
            f"Choosing the {CAPACITY} people per half-year whom HR partners invite to a stay conversation. Nothing else.",
        ),
        (
            "What it must not be used for",
            "Any decision against a person: promotions, pay, training, assignments, layoffs. It does not set what a person is offered: a written rule does. It is not shown to managers as a score. "
            "It is not a measure of loyalty or of performance.",
        ),
        (
            "Data",
            "Month-end headcount file, HR master file, reviews, promotions, team survey (by team, never by person). No gender, no age, no manager's opinion, no column filled in after an exit, no monitoring of e-mail, badges or browsing.",
        ),
        (
            f"Results on {YEAR}, not used to build it",
            f"AUC {report.loc[CHOSEN, 'AUC']:.3f}; of {CAPACITY} people per list, {report.loc[CHOSEN, 'precision']:.0%} resigned within six months (today's rule: {report.loc[RULE, 'precision']:.0%}); "
            f"recall {report.loc[CHOSEN, 'recall']:.0%}. A perfect model would reach a precision of {report.loc[TRUTH, 'precision']:.0%}: three in four people on the list would not have resigned anyway.",
        ),
        (
            "By gender",
            f"On the list: {c_gender.loc['Women', 'selection rate']:.1%} of women, {c_gender.loc['Men', 'selection rate']:.1%} of men (impact ratio {summary.loc[CHOSEN, 'impact ratio by gender']:.2f}). "
            f"Recall: {c_gender.loc['Women', 'recall']:.0%} and {c_gender.loc['Men', 'recall']:.0%}. The difference follows the departments women and men work in.",
        ),
        (
            "By age",
            f"On the list: {c_age.loc['Under 30', 'selection rate']:.1%} of people under 30, {c_age.loc['50 and over', 'selection rate']:.1%} of people 50 and over (impact ratio {summary.loc[CHOSEN, 'impact ratio by age']:.2f}). "
            f"Recall: {c_age.loc['Under 30', 'recall']:.0%} and {c_age.loc['50 and over', 'recall']:.0%}. Known gap, not solved: the model finds few of the older employees who resign.",
        ),
        (
            "What it is worth",
            f"{usd(money.loc[CHOSEN, 'net value (simulator)'])} a year after the cost of the conversations, {usd(money.loc[CHOSEN, 'net value (simulator)'] - money.loc[RULE, 'net value (simulator)'])} more than today's rule. "
            f"Rests on one pilot (risk ratio {KEPT:.2f}, interval {pilot['risk ratio low']:.2f} to {pilot['risk ratio high']:.2f}) run on recent hires.",
        ),
        (
            "Known limits",
            "It notices people who are already looking (absences, single days off) more than the reasons they started. Its idea of what a raise does is not reliable. It is blind to anything that changes "
            "after its training years, such as the office rule of January 2026. It was not the best list of 2026: the random forest's was.",
        ),
        (
            "Open decisions",
            f"1. The random forest (worth {susd(gain_forest_value)} more in {YEAR}): replace the logistic regression if it wins again on the next half-year. 2. The manager's mark as an input "
            f"({susd(gain_mark_value)}, almost all from men who resign): owners to decide, with the audit of chapter 10.",
        ),
        (
            "Who answers for it",
            "Head of People Analytics (the model); HR director (its use); employment counsel reviews the fairness figures every half-year. Employees are told the list exists and what it is used for.",
        ),
        (
            "Review",
            "Every half-year, before each list: the checks in the table below. Refit once a year on the latest three years.",
        ),
    ],
    columns=["", "Model card: stay conversations list"],
)
guide(card, topics=["model card"])
checks = pd.DataFrame(
    [
        (
            "Resignations over predictions, company",
            f"{1 / ratio_exam:.2f}",
            "between 0.85 and 1.15",
            "refit on the latest years",
        ),
        (
            "The same ratio for any group of 1,000 people or more affected by a new policy",
            f"{far_now['resigned over predicted']:.2f} (hybrid staff more than 30 km away)",
            "between 0.80 and 1.20",
            "find out what changed; refit, and add the policy as an input if it stays",
        ),
        (
            "Precision of the list against today's rule",
            f"{report.loc[CHOSEN, 'precision']:.0%} against {report.loc[RULE, 'precision']:.0%}",
            "at least 1.5 times",
            "stop using the list",
        ),
        (
            "Leavers found against the challenger model",
            f"{int(report.loc[CHOSEN, 'resigned'])} against {int(report.loc[FOREST, 'resigned'])}",
            "challenger not ahead two half-years in a row",
            "switch models",
        ),
        (
            "Impact ratio by gender",
            f"{summary.loc[CHOSEN, 'impact ratio by gender']:.2f}",
            "reported, with recall by gender",
            "owners and counsel decide",
        ),
        (
            "Recall by age group, lowest over highest",
            f"{c_age['recall'].min() / c_age['recall'].max():.2f}",
            "reported; must not fall",
            "owners and counsel decide",
        ),
        ("Share of the list with no conversation held", "not yet measured", "under 10%", "ask HR partners why"),
        (
            "A random tenth of the list is not contacted",
            "planned",
            "kept every half-year",
            "this is the only way to keep measuring what a conversation changes",
        ),
    ],
    columns=["what is checked every half-year", f"value in {YEAR}", "acceptable", "if not"],
)
guide(checks)
alarm_now = bool(not 0.80 <= far_now["resigned over predicted"] <= 1.20)
explain(
    "A model card, and alarms that would have rung",
    why="the people who use a list about employees, the employees on it and whoever audits it later need the same one page: what the model does, what it was tested on, where it fails and who is responsible. "
    "And a model in use is only as good as the checks that tell when it has stopped being right.",
    good="a card that states the failures as plainly as the results, checks with a number, a limit and an action each, and one of them that keeps the experiment alive.",
    bad="a card that reads like an advertisement; monitoring only the AUC; or contacting everybody on the list, which destroys the only evidence of whether contacting works.",
    here=f"the card above is filled in from the results of this notebook. Two of the checks would have rung in {YEAR}. The ratio of resignations to predictions for hybrid staff living far away was "
    f"{far_now['resigned over predicted']:.2f}, {'outside' if alarm_now else 'inside'} the band of 0.80 to 1.20, after {far_before['resigned over predicted']:.2f} the year before. And the challenger found "
    f"{int(report.loc[FOREST, 'resigned'] - report.loc[CHOSEN, 'resigned'])} more leavers than the model in use. The last row of the table matters most for the future: once HR talks to everybody the model "
    f"points at, nobody can tell any more whether the people who stayed did so because of the conversation. Leaving a random tenth of the list alone keeps a comparison group for ever.",
    plain="one page says what the model is for, what it gets wrong and who is in charge of it; a short list of numbers is checked twice a year; and a few people on the list are deliberately not called, "
    "so that the company keeps knowing whether calling works.",
    topics=["model card", "transparency"],
)

# %% [markdown]
# **Rules that apply, briefly.** This is a description of the context, not legal advice.
#
# - The **four-fifths rule** comes from the US Uniform Guidelines on Employee Selection Procedures of 1978
#   ([29 CFR 1607.4](https://www.law.cornell.edu/cfr/text/29/1607.4)): a selection rate for a race, sex or ethnic
#   group below 80% of the highest group's rate is generally taken as evidence of adverse impact. It was written for
#   those groups; applying it to age bands, as chapter 10 does, is a screening habit and not what the text says. In
#   2026 the EEOC moved to withdraw parts of those guidelines
#   ([SHRM, October 2026](https://www.shrm.org/in/topics-tools/employment-law-compliance/eeoc-moves-to-roll-back-longstanding-hiring-guidelines)).
#   The ratio remains a common statistic in bias audits, and here it is used as that: a number to look at.
# - In the **European Union**, the AI Act places systems used for decisions about work relationships in its
#   high-risk class; the obligations for that class, first due in August 2026, were postponed to December 2027
#   ([Ogletree Deakins, 2026](https://ogletree.com/insights-resources/blog-posts/eu-nears-approval-of-agreement-to-delay-rules-for-ai-use-in-employment-decisions/)).
#   A list like this one would need the documentation, the human oversight and the notice to employees that the
#   model card already sketches.
# - Whatever the rule in force, three choices of this project lower the exposure: the list only offers something,
#   what is offered follows a written rule that looks at pay and career and never at the score, and the figures by
#   group are produced and kept.


# %% [markdown]
# ## 13 · Glossary
#
# Every term of this project, defined by what it did here. The last column is the chapter that demonstrates it.

# %%
chapter("13 · Glossary")
cover("applied glossary")
done = covered()
glossary = pd.DataFrame(
    [
        {"term": en, "what it means in this project": meaning, "chapter": done.get(en, "NOT COVERED").split(" · ")[0]}
        for _, en, meaning in TOPICS
    ]
)
guide(glossary.sort_values("term", key=lambda s: s.str.lower()), topics=["applied glossary"])
missing_topics = [en for _, en, _ in TOPICS if en not in covered()]
say(
    f"**{len(TOPICS) - len(missing_topics)} of {len(TOPICS)} topics demonstrated.**"
    + (f" Missing: {', '.join(missing_topics)}." if missing_topics else "")
)

# %% [markdown]
# ## 14 · Decision and insights: what HR does on Monday

# %%
chapter("14 · Decision and insights: what HR does on Monday")
gain_vs_rule = float(money.loc[CHOSEN, "net value (simulator)"] - money.loc[RULE, "net value (simulator)"])
audit_row = small.loc[changed]
decisions = [
    f"**Make the two lists of 750 with the {CHOSEN.lower()} instead of today's rule.** On {YEAR}, which it had never seen, {report.loc[CHOSEN, 'precision']:.0%} of the people on its lists resigned within six months, "
    f"against {report.loc[RULE, 'precision']:.0%} for today's rule: {int(report.loc[CHOSEN, 'resigned'] - report.loc[RULE, 'resigned'])} more of the people who were about to leave. After paying for the conversations "
    f"that is {usd(money.loc[CHOSEN, 'net value (simulator)'])} a year, {usd(gain_vs_rule)} more than today (95% interval {usd(np.percentile(gain_rule, 2.5))} to {usd(np.percentile(gain_rule, 97.5))}).",
    f"**Use the list to offer, never to decide against anybody, and keep the score away from money.** The list says whom to invite. What they are offered follows a written rule: a pay correction only below "
    f"{sim.CONVERSATION['pay threshold']:.0%} of market pay, a development plan after 45 months without a promotion. The model is good at noticing who is already looking and has no reliable idea of what a raise does "
    f"(for the underpaid people on its lists it is off by {abs(claim[LOGIT] - claim['truth']) / claim['truth']:.0%}).",
    f"**Tell the owners what the list does by age and by gender, in those words.** {c_age.loc['Under 30', 'selection rate']:.1%} of the under-30s are on it and {c_age.loc['50 and over', 'selection rate']:.1%} of "
    f"those 50 and over; of the older employees who resign it finds {c_age.loc['50 and over', 'recall']:.0%}, against {c_age.loc['Under 30', 'recall']:.0%} of the young. No cut-off fixes that without treating "
    f"people differently by age. Recompute the three fairness figures before every list.",
    f"**Decide about the managers' mark with the numbers on the table.** As an input it finds {gain_mark} more leavers and is worth {susd(gain_mark_value)} a year, nearly all from men: managers mark "
    f"{marked_looking['M']:.0%} of the men who are looking for another job and {marked_looking['F']:.0%} of the women. It was left out for now. Whatever is decided, managers should be told what the audit found.",
    f"**Keep the random forest running next to the model.** On 2025 the two could not be told apart, and the one that can be read was kept. On {YEAR} the forest's lists found "
    f"{int(report.loc[FOREST, 'resigned'] - report.loc[CHOSEN, 'resigned'])} more leavers, worth {susd(gain_forest_value)}. If it is ahead again on the first half of 2027, it replaces the logistic regression, "
    f"with SHAP as its interpreter.",
    f"**Ask for more HR partners before asking for a better model.** Each conversation between the {CAPACITY + 1}st and the 1,500th would still save {usd(next_block)} after its own cost: a second team would add "
    f"{usd(double_capacity)} a year, more than either of the two better-scoring lists. A model that knew every true risk would find {int(report.loc[TRUTH, 'resigned'])} leavers instead of "
    f"{int(report.loc[CHOSEN, 'resigned'])} with the same {CAPACITY} conversations; no model will, because much of who resigns in a given half-year is luck.",
    f"**Leave a random tenth of every list uncontacted.** The whole case rests on one pilot, on recent hires, that found a conversation prevents {1 - KEPT:.0%} of resignations (interval "
    f"{1 - pilot['risk ratio high']:.0%} to {1 - pilot['risk ratio low']:.0%}). Without a comparison group nobody will know whether that holds for the people the model picks.",
    f"**Read the three tests for what they can and cannot say.** In {changed}, {audit_row['resigned']:.0f} of {audit_row['people']:.0f} people resigned: {audit_row['relative risk']:.1f} times the office rate, and not "
    f"distinguishable from luck (Fisher p {stats.fmt_p(audit_row['p (Fisher)'])}). A test on a department that size notices a doubled risk only {power.loc[27, '2 times the office rate']:.0%} of the time, so that is "
    f"not an all-clear: the simulator knows the risk there is {audit_row['true risk against the office']:.1f} times the office's. In a small department, go and ask; do not wait for a p-value. Report the wellbeing "
    f"programme as worth {matched:.1f} points of satisfaction, not {change.mean():.1f}. And read every eNPS with its response rate: it runs about {enps_true['answered'].mean() - enps_true['everyone'].mean():.0f} "
    f"points above the truth.",
    f"**Watch the two alarms of chapter 12.** In {YEAR} hybrid staff living far from the office resigned {far_now['resigned over predicted']:.2f} times as often as the model expected, after an office rule the "
    f"model knew nothing about. A model about people goes stale the day a policy changes.",
]
say("\n".join(f"{k}. {text}" for k, text in enumerate(decisions, start=1)))
say(f"""
**What this project cannot show.** The value of the lists was computed with a simulator that knows what each conversation would have done. A real company has only its pilot, and has to keep one running.
The people in this notebook do not know they are on a list; real people do, or should, and that changes how a conversation goes. And the model card is one page written by the people who built the model:
it becomes worth something when somebody outside the team is able to say no.
""")


# %% [markdown]
# ## Tests
#
# The checks below run every time the notebook is built. If one fails, the page is not published.


# %%
def test_the_simulator_gives_the_same_company_every_time():
    again = sim.simulate()
    assert (
        again.employees.equals(world.employees) and again.monthly["base_salary"].sum() == world.monthly["base_salary"].sum()
    )
    assert again.truth["snapshots"][f"{YEAR}-07-01"]["true_risk"].equals(hidden["snapshots"][f"{YEAR}-07-01"]["true_risk"])


def test_the_planted_flaws_were_found_and_repaired():
    flaws = hidden["flaws"]
    counts = repairs.set_index("flaw")["rows"]
    assert (
        counts["rows exported twice"] == flaws["rows exported twice"]
        and counts["birth year 1900 (the old system's default)"] == flaws["birth year 1900"]
    )
    assert (
        counts["salaries typed per month instead of per year"] == flaws["salaries typed per month"]
        and counts["salaries with a zero too many"] == flaws["salaries with a zero too many"]
    )
    assert emp["employee_id"].is_unique and typed_right > 0.999
    assert (mon["base_salary"] / mon.groupby("employee_id")["base_salary"].transform("median")).between(0.5, 2.5).all()


def test_involuntary_is_not_read_as_voluntary():
    resigned = emp[emp["leave_type"] == "Resignation"]
    assert resigned["resignation_notice_date"].notna().all()  # every resignation has a notice on file
    assert (
        not emp.loc[emp["termination_reason"].fillna("").str.contains("Involuntary|Dismissal|probation"), "leave_type"]
        .eq("Resignation")
        .any()
    )


def test_the_hr_indicators_add_up():
    assert np.isclose(turn.loc[YEAR, ["Resignation", "Dismissal", "Layoff", "Retirement"]].sum(), turn.loc[YEAR, "Total"])
    assert (
        0.10 < turn.loc[YEAR, "Resignation"] < 0.25
        and 30 <= recruit.loc["Company", "time_to_hire"] <= 50
        and 0.01 < lost_time < 0.03
    )
    assert (
        np.allclose(enps_seen["eNPS"], enps_true["answered"]) and (enps_true["answered"] > enps_true["everyone"]).all()
    )  # the survey flatters, every year


def test_the_learning_table_matches_the_simulator_row_for_row():
    keys = truth_rows[["date", "employee_id", "pay_position"]].merge(
        table[["date", "employee_id", "pay_position", "leaves"]],
        on=["date", "employee_id"],
        how="outer",
        indicator=True,
        suffixes=("_true", ""),
    )
    assert (keys["_merge"] == "both").all() and len(keys) == len(table)
    assert np.corrcoef(keys["pay_position"], keys["pay_position_true"])[0, 1] > 0.999


def test_no_input_comes_from_the_future_or_from_a_forbidden_column():
    assert not set(rt.FEATURES) & set(pp.LEAK_COLUMNS + pp.SENSITIVE + ["manager_flag", "leaves", "other_exit"])
    notice = table.merge(emp[["employee_id", "resignation_notice_date"]], on="employee_id")
    assert not (notice["resignation_notice_date"] < notice["date"]).any()  # nobody already on notice is scored
    window = notice[notice["leaves"]]
    assert (
        (window["resignation_notice_date"] >= window["date"])
        & (window["resignation_notice_date"] < window["date"] + pd.DateOffset(months=6))
    ).all()


def test_the_split_is_by_time_and_the_pilot_is_out():
    assert train["date"].max() < valid["date"].min() <= valid["date"].max() < exam["date"].min()
    assert not valid.loc[valid["date"] == "2025-01-01", "employee_id"].isin(talked).any()
    assert all(train.iloc[a]["date"].max() < train.iloc[b]["date"].min() for a, b in rt.forward_folds(train))


def test_fishers_test_is_the_hypergeometric_count():
    row = small.loc[changed]
    yes, n = int(row["resigned"]), int(row["people"])
    total_yes, total = yes + rest_yes, n + rest_n
    chance = st.hypergeom(total, total_yes, n)
    observed = chance.pmf(yes)
    by_hand = sum(chance.pmf(k) for k in range(0, n + 1) if chance.pmf(k) <= observed * (1 + 1e-7))
    assert np.isclose(by_hand, row["p (Fisher)"], rtol=1e-6)
    assert (small["p (Holm)"] >= small["p (Fisher)"] - 1e-12).all()


def test_hotelling_is_the_regression_of_the_group_on_the_profile():
    # a classical identity: T-squared = (N - 2) R2 / (1 - R2), with R2 from regressing "resigned" on the six measurements
    flag = np.r_[np.ones(len(gone_profile)), np.zeros(len(stay_profile))]
    design = np.column_stack([np.ones(len(flag)), np.vstack([gone_profile, stay_profile])])
    fitted = design @ np.linalg.lstsq(design, flag, rcond=None)[0]
    r2 = 1 - ((flag - fitted) ** 2).sum() / ((flag - flag.mean()) ** 2).sum()
    assert np.isclose(t2.statistic, (len(flag) - 2) * r2 / (1 - r2), rtol=1e-8)
    assert (
        np.isclose(t2.effect, mv.mahalanobis(gone_profile, stay_profile))
        and t2_unequal.p < 0.001
        and t2_shuffle["p"] < 0.01
    )
    assert np.isclose(box["M"], groups.box_m({"a": gone_profile, "b": stay_profile})["M"]) and box["p"] < 0.001


def test_the_paired_test_is_a_one_sample_test_on_the_changes():
    one = st.ttest_1samp(change, 0.0)
    assert np.isclose(one.statistic, paired.statistic) and np.isclose(one.pvalue, paired.pvalue)
    assert (
        matched_low < true_effect < matched_high and change.mean() > matched_high
    )  # the matched estimate covers the truth; the raw change does not


def test_the_choice_of_model_was_made_before_the_exam():
    assert CHOSEN == LOGIT and not forest_wins and mcnemar_forest["p"] > 0.05
    assert ladder.loc[LOGIT, "AUC"] > ladder.loc[SHEET, "AUC"] > ladder.loc[RULE, "AUC"]
    assert report.loc[CHOSEN, "resigned"] > 1.5 * report.loc[RULE, "resigned"] and np.percentile(more_found, 2.5) > 0
    assert report.loc[TRUTH, "AUC"] > report.loc[CHOSEN, "AUC"] + 0.1  # even a perfect model is far from certainty


def test_lime_recovers_a_model_that_is_a_straight_line():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"x1": rng.normal(0, 2, 2000), "x2": rng.normal(5, 1, 2000), "c": rng.choice(["u", "v"], 2000)})
    line = lambda t: 0.3 + 0.05 * t["x1"] - 0.02 * t["x2"] + 0.1 * (t["c"] == "u")  # noqa: E731
    out = xai.lime(line, frame.iloc[0], frame, ["x1", "x2"], ["c"], ridge=0.0)["weights"].set_index("feature")["weight"]
    assert (
        np.isclose(out["x1"], 0.05 * frame["x1"].std(), rtol=1e-3)
        and np.isclose(out["x2"], -0.02 * frame["x2"].std(), rtol=1e-3)
        and np.isclose(abs(out["c"]), 0.1, rtol=1e-3)
    )


def test_the_explanations_add_up_to_the_predictions():
    assert np.isclose(
        base_forest + case_shap.sum(), rt.score(final[FOREST], case_frame)[0], atol=1e-6
    )  # SHAP: average plus shares is the forest's answer
    log_odds = logit_fit.intercept_[0] + float(centre @ logit_fit.coef_[0]) + logit_share.sum()
    assert np.isclose(
        1 / (1 + np.exp(-log_odds)), rt.score(final[LOGIT], case_frame)[0], atol=1e-9
    )  # the logistic regression: its own sums
    linear = shap.LinearExplainer(logit_fit, centre.reshape(1, -1)).shap_values(
        np.asarray(logit_prep.transform(case_frame[rt.FEATURES]))
    )[
        0
    ]  # SHAP for a linear model is weight times distance from the average
    assert np.allclose(
        pd.Series(linear, index=columns_out).groupby([raw_input(c) for c in columns_out]).sum().reindex(logit_share.index),
        logit_share,
        atol=1e-8,
    )


def test_ice_lines_average_to_the_partial_dependence():
    library = partial_dependence(
        final[LOGIT], ice_rows, ["pay_position"], custom_values={"pay_position": pay_grid}, kind="average"
    )
    assert np.allclose(library["average"][0], lines[LOGIT].mean(0), atol=1e-9)
    assert np.allclose(
        sim.risk_at_pay(ice_rows, ice_rows["pay_position"].to_numpy()), ice_rows["true_risk"]
    )  # the true curve passes through the true risk


def test_counterfactuals_only_move_what_the_company_controls():
    assert set(actions) == {"pay_position", "months_since_promotion", "overtime", "work_mode"}
    assert (options[LOGIT]["cost"] >= 0).all() and options[LOGIT]["reaches target"].any()
    assert np.isclose(options[LOGIT]["from"].iloc[0], case["s_logit"])


def test_the_fairness_audit_counts_people():
    for audit in (by_gender[CHOSEN], by_age[CHOSEN]):
        assert np.allclose(audit["selection rate"] * audit["people"], audit["selected"]) and np.isclose(
            audit["impact ratio"].max(), 1.0
        )
        assert np.allclose(audit["recall"] * audit["true positives"], audit["selected"] * audit["precision"])
    assert not set(rt.NUMERIC + rt.CATEGORICAL) & {"gender", "age"} and proxy["is under 30"] > 0.7  # unseen is not unknown
    assert marked_looking["M"] > marked_looking["F"] + 0.05 and recall_gap[WITH_MARK] > recall_gap[CHOSEN]


def test_the_money_adds_up_and_a_conversation_never_hurts():
    assert (exam["risk_if_talked"] <= exam["true_risk"] + 1e-12).all()
    assert np.isclose(person_value(lists[CHOSEN]).sum(), money.loc[CHOSEN, "net value (simulator)"])
    assert np.isclose(
        replace[["recruiting", "empty position", "reaching full speed", "induction"]].sum(axis=1), replace["total"]
    ).all()
    assert (
        np.percentile(gain_rule, 2.5) > 0
        and money.loc[BENEFIT, "net value (simulator)"] >= money.loc[TRUTH, "net value (simulator)"]
    )
    assert abs(exam["true_risk"].mean() - y_exam.mean()) < 0.01  # the simulator's own risk is calibrated


def test_every_topic_was_demonstrated():
    assert missing_topics == [] and len(TOPICS) == 34
    assert set(covered()) >= {en for _, en, _ in TOPICS}


def test_the_summary_quotes_what_the_code_produced():
    assert (
        f"{emp['employee_id'].nunique():,}",
        f"{turn.loc[YEAR, 'Resignation']:.1%}",
        f"{len(table):,}",
        f"{y_exam.mean():.1%}",
    ) == PINS["data"]
    assert (
        CHOSEN,
        f"{report.loc[CHOSEN, 'AUC']:.3f}",
        f"{report.loc[CHOSEN, 'precision']:.1%}",
        f"{report.loc[RULE, 'precision']:.1%}",
        f"{report.loc[TRUTH, 'precision']:.1%}",
    ) == PINS["model"]
    assert (
        f"{int(report.loc[CHOSEN, 'resigned'])}",
        f"{int(report.loc[RULE, 'resigned'])}",
        f"{int(report.loc[FOREST, 'resigned'])}",
        f"{int(report.loc[WITH_MARK, 'resigned'])}",
    ) == PINS["found"]
    assert (
        usd(money.loc[CHOSEN, "net value (simulator)"]),
        usd(gain_vs_rule),
        usd(np.percentile(gain_rule, 2.5)),
        usd(np.percentile(gain_rule, 97.5)),
        susd(gain_forest_value),
        susd(gain_mark_value),
    ) == PINS["money"]
    assert (
        f"{summary.loc[CHOSEN, 'impact ratio by gender']:.2f}",
        f"{summary.loc[CHOSEN, 'impact ratio by age']:.2f}",
        f"{c_age.loc['Under 30', 'recall']:.1%}",
        f"{c_age.loc['50 and over', 'recall']:.1%}",
    ) == PINS["fairness"]
    assert (
        f"{KEPT:.2f}",
        f"{change.mean():.2f}",
        f"{matched:.2f}",
        f"{audit_row['resigned']:.0f} of {audit_row['people']:.0f}",
        stats.fmt_p(audit_row["p (Fisher)"]),
        f"{t2.effect:.2f}",
    ) == PINS["tests"]
    assert (f"{far_now['resigned over predicted']:.2f}", f"{rate_now:.1%}", f"{rate_new:.1%}", f"{len(TOPICS)}") == PINS[
        "other"
    ]


# %%
PINS = {
    "data": ("33,545", "16.2%", "118,166", "8.0%"),
    "model": ("Logistic regression", "0.703", "25.6%", "14.3%", "59.1%"),
    "found": ("384", "215", "420", "475"),
    "money": ("$1,421,159", "$881,694", "$713,823", "$1,062,303", "+$304,015", "+$542,410"),
    "fairness": ("0.73", "0.13", "21.5%", "8.3%"),
    "tests": ("0.70", "1.20", "0.57", "4 of 23", "0.272", "0.67"),
    "other": ("1.27", "16.2%", "15.5%", "34"),
}  # the figures quoted in the summary at the top; the last test fails if the code no longer produces them
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no", "-W", "ignore::DeprecationWarning")
assert exit_code == 0, "a test failed: the page must not be built"


# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
series_of = lambda values, nd=4: [round(float(v), nd) for v in np.asarray(values, dtype=float).ravel()]  # noqa: E731
records = lambda frame: json.loads(frame.to_json(orient="records", date_format="iso"))  # noqa: E731
page_sizes = [150, 300, 450, 600, 750, 900, 1200, 1500, 2000, 2500, 3000, 4000, 5000, 7500]
size_rows = []
for k in page_sizes:
    chosen_k = rt.pick(exam, exam_scores[CHOSEN], k, SEED)
    quality, value = rt.list_quality(y_exam, chosen_k), worth(chosen_k)
    sex, age = equity.audit(chosen_k, y_exam, exam["gender"]), equity.audit(
        chosen_k, y_exam, exam["age_band"].astype(object)
    )
    size_rows.append({"size": k, "found": quality["resigned"], "precision": quality["precision"], "recall": quality["recall"], "avoided": value["resignations avoided (simulator)"], "value": value["net value (simulator)"],
                      "cost": value["cost of the conversations"], **{f"value {name}": worth(rt.pick(exam, exam_scores[name], k, SEED))["net value (simulator)"] for name in (RULE, MARK, FOREST, TRUTH)},
                      "ratio gender": sex["selection rate"].min() / sex["selection rate"].max(), "ratio age": age["selection rate"].min() / age["selection rate"].max(), "recall women": sex.loc["F", "recall"],
                      "recall men": sex.loc["M", "recall"], "recall young": age.loc["Under 30", "recall"], "recall old": age.loc["50 and over", "recall"], "share young": age.loc["Under 30", "selected"] / chosen_k.sum(),
                      "share old": age.loc["50 and over", "selected"] / chosen_k.sum(), "share women": sex.loc["F", "selected"] / chosen_k.sum()})  # fmt: skip
cost_frames = {
    c: {name: worth(lists[name], cost_scale=c)["net value (simulator)"] for name in (RULE, MARK, CHOSEN, FOREST, WITH_MARK)}
    for c in scales
}
retention = {
    name: series_of(
        still_here(
            hired.loc[hired["department"] == name, "months"].to_numpy(),
            hired.loc[hired["department"] == name, "resigned"].to_numpy(),
            month_grid,
        )
    )
    for name in ("Customer Support", "Sales", "Technology", "Finance")
}
ice_pick = np.random.default_rng(SEED).choice(len(ice_rows), 24, replace=False)
audit_out = lambda frame: records(frame.reset_index().rename(columns={"group": "group"}))  # noqa: E731
results = {
    "seed": SEED,
    "year": YEAR,
    "capacity": CAPACITY,
    "data": {
        "people": int(emp["employee_id"].nunique()), "headcount": float(turn.loc[YEAR, "average headcount"]), "departments": len(sim.DEPARTMENTS), "teams": int(len(world.teams)), "small": sim.SMALL,
        "monthly_rows": int(len(mon)), "requisitions": int(len(world.requisitions)), "table_rows": int(len(table)), "dates": int(table["date"].nunique()), "features": len(pp.NUMERIC + pp.CATEGORICAL),
        "repairs": records(repairs), "typed_right": typed_right, "sets": records(sets.reset_index(names="set")), "pilot_left_out": int(in_pilot.sum()),
        "leak": {"last login": auc_leak_login, "status": auc_leak_status, "exit interview": auc_leak_interview}, "repeat_share": repeat_share,
    },  # fmt: skip
    "benchmarks": records(pp.BENCHMARKS.assign(**{"this company": company, "reading": reading})),
    "kpis": {
        "turnover": records(turn.reset_index()), "months": [f"{m:%Y-%m}" for m in by_month.index], "monthly_rate": series_of(by_month["resignation rate"]), "rolling": series_of((by_month["resignations, 12 months"] / 12).fillna(-1)),
        "by_department": records(by_dept.reset_index()), "retention": {"months": [int(m) for m in month_grid], "share": retention}, "recruiting": records(recruit.reset_index(names="department")),
        "cost_by_source": records(parts_cost.reset_index()), "open_vacancies": open_now, "absenteeism": {k: float(v) for k, v in absent_dept.items()}, "lost_time": lost_time,
        "enps": {"years": [int(y) for y in enps_seen.index], "answered": series_of(enps_true["answered"], 2), "everyone": series_of(enps_true["everyone"], 2), "response": series_of(enps_seen["response rate"])},
        "enps_by_department": records(enps_dept.reset_index()), "tenure_median": float(tenure_now.median()), "first_year_share": float((tenure_now <= 1).mean()),
    },  # fmt: skip
    "who": {
        "base": base_rate, "pay_bands": [str(b) for b in by_pay.index], "pay_all": series_of(by_pay["mean"]), "pay_new": series_of(pay_new), "pay_old": series_of(pay_old), "tenure_bands": [str(b) for b in by_tenure.index],
        "tenure": series_of(by_tenure["mean"]), "pay_by_tenure": series_of(pay_by_tenure), "age_bands": [str(b) for b in by_group.index], "women": series_of(by_group["F"]), "men": series_of(by_group["M"]),
        "by_sex": {k: float(v) for k, v in by_sex.items()}, "support": {k: float(v) for k, v in sex_within.loc["Customer Support"].items()},
    },  # fmt: skip
    "sizes": records(sizes),
    "fisher": {
        "office_rate": office_rate,
        "office_people": rest_n,
        "rows": records(small.reset_index()),
        "power": records(power.reset_index()),
        "changed": changed,
        "low_expected": low_expected,
        "flagged": flagged,
        "raw_only": raw_only,
    },
    "hotelling": {
        "T2": float(t2.statistic), "p": float(t2.p), "distance": float(t2.effect), "size": t2.effect_size, "box_M": float(box["M"]), "box_p": float(box["p"]), "unequal_T2": float(t2_unequal.statistic), "unequal_p": float(t2_unequal.p),
        "permutation_p": float(t2_shuffle["p"]), "as_extreme": int(t2_shuffle["as extreme"]), "permutations": int(t2_shuffle["permutations"]), "n": [int(len(gone_profile)), int(len(stay_profile))], "profile": records(shape),
        "assumptions": [{"name": name, "ok": bool(ok), "detail": detail} for name, ok, detail in t2.assumptions],
    },  # fmt: skip
    "paired": {
        "pairs": int(len(change)), "mean": float(change.mean()), "low": float(paired_ci.low), "high": float(paired_ci.high), "d": float(d_z), "t": float(paired.statistic), "p": float(paired.pvalue), "wilcoxon_p": float(signed.p),
        "matched": matched, "matched_low": float(matched_low), "matched_high": float(matched_high), "truth": float(true_effect), "naive_gap": naive_gap, "start_programme": float(joined["satisfaction_before"].mean()),
        "start_comparison": float(panel["satisfaction_before"].mean()), "no_answer": int(len(never_back)), "starts": [float(v) for v in both_groups.index], "after_programme": series_of(both_groups[("mean", "Programme")] + both_groups.index, 3),
        "after_comparison": series_of(both_groups[("mean", "Comparison")] + both_groups.index, 3), "changes": [float(v) for v in values], "change_share": series_of(counts / counts.sum()),
    },  # fmt: skip
    "models": {
        "chosen": CHOSEN, "penalty": PENALTY.upper(), "C": C_BEST, "columns_kept": int(len(weights)), "columns": int(len(columns_out)), "path": records(path), "tree_depth": DEPTH, "tree_auc": {str(k): v for k, v in tree_auc.items()},
        "tree_leaves": int(short_tree[-1].get_n_leaves()), "forest_auc": {str(k): v for k, v in forest_auc.items()}, "min_leaf": int(MIN_LEAF), "trees": int(models[FOREST][-1].n_estimators), "oob": oob,
        "ladder": records(ladder.reset_index(names="list")), "duels": {name: d for name, d in duels_valid.items()}, "mcnemar_p": float(mcnemar_forest["p"]), "overlap": overlap_lists, "forest_wins": forest_wins,
        "seconds": {"logistic": seconds_logit, "forest": seconds_forest},
    },  # fmt: skip
    "exam": {
        "rate": float(y_exam.mean()), "resignations": int(y_exam.sum()), "rows": int(len(exam)), "report": records(report.reset_index(names="list")), "band": records(band.reset_index(names="list")),
        "more_than_rule": [float(np.percentile(more_found, q)) for q in (2.5, 50, 97.5)], "more_than_forest": [float(np.percentile(more_than_forest, q)) for q in (2.5, 50, 97.5)],
        "more_than_mark": [float(np.percentile(more_than_mark, q)) for q in (2.5, 50, 97.5)], "forest_ahead": forest_ahead, "delong_p": float(exam_duel["p"]), "nobody_accuracy": float(nobody["accuracy"]),
        "best_balanced": float((tpr[best_cut] + 1 - fpr[best_cut]) / 2), "share_at_best": share_at_best,
        "curve": {"sizes": sizes_grid, **{name: {"recall": series_of(curve[name]["recall"]), "precision": series_of(curve[name]["precision"]), "found": series_of(curve[name]["resigned"], 0)} for name in curve}},
    },  # fmt: skip
    "calibration": {
        "ece": ece_exam,
        "predicted": float(exam_scores[CHOSEN].mean()),
        "curve": {"predicted": series_of(curve_view["predicted"]), "observed": series_of(curve_view["observed"])},
    },
    "drift": records(drift),
    "importance": records(importance.reset_index(names="input").assign(label=lambda f: f["input"].map(rt.LABELS))),
    "weights": records(weights.head(14)[["reads as", "weight", "odds"]]),
    "agreement": agreement,
    "symptoms": {"forest": float(importance.loc[symptoms, "forest, SHAP"].sum()), "logistic": float(importance.loc[symptoms, "logistic regression"].sum()), "pay_forest": float(importance.loc["pay_position", "forest, SHAP"]),
                 "pay_logistic": float(importance.loc["pay_position", "logistic regression"])},  # fmt: skip
    "pdp": {
        "pay": series_of(pay_grid, 2), "logistic": series_of(lines[LOGIT].mean(0)), "forest": series_of(lines[FOREST].mean(0)), "truth": series_of(true_lines.mean(0)), "ice_forest": [series_of(lines[FOREST][i]) for i in ice_pick],
        "ice_logistic": [series_of(lines[LOGIT][i]) for i in ice_pick], "fall": {k: float(v) for k, v in fall.items()}, "person_fall": {k: series_of(v) for k, v in person_fall.items()},
        "tenure": [int(v) for v in tenure_grid], "tenure_logistic": series_of(tenure_lines[LOGIT].mean(0)), "tenure_forest": series_of(tenure_lines[FOREST].mean(0)),
    },  # fmt: skip
    "case": {
        "department": case["department"], "tenure_years": float(case["tenure_months"] / 12), "pay_position": float(case["pay_position"]), "since_promotion_years": float(case["months_since_promotion"] / 12),
        "score_logistic": float(case["s_logit"]), "score_forest": float(case["s_forest"]), "true_risk": true_now, "true_after": {str(k): v for k, v in true_after.items()}, "base_forest": base_forest,
        "inputs": [rt.LABELS[i] for i in order_case[::-1]], "logistic": series_of(three.loc[order_case[::-1], "logistic regression (log-odds)"]), "shap": series_of(three.loc[order_case[::-1], "forest, SHAP (probability)"]),
        "lime": series_of(three.loc[order_case[::-1], "forest, LIME (probability)"]), "lime_sd": series_of((steady["sd across runs"] * distance.abs()).loc[order_case[::-1]]), "lime_r2": float(local["r2"]),
        "sign_flips": sign_flips, "sign_flips_shown": sign_flips_shown, "facts": records(facts), "cut": cut_july, "options": records(both_options.sort_values(["n", "cost"]).head(9)),
        "cheapest": {name: (cheapest[name]["changes"].iloc[0] if len(cheapest[name]) else None) for name in (LOGIT, FOREST)}, "movable": movable, "claim": claim, "underpaid_on_lists": int(len(underpaid)),
    },  # fmt: skip
    "fairness": {
        "lists": audited, "gender": {name: audit_out(by_gender[name]) for name in audited}, "age": {name: audit_out(by_age[name]) for name in audited}, "summary": records(summary.reset_index(names="list")),
        "gaps_gender": records(gaps_gender.reset_index(names="measure")), "gaps_age": records(gaps_age.reset_index(names="measure")), "proxy": proxy, "bias": records(bias_view),
        "marked_all": {k: float(v) for k, v in marked_all.items()}, "marked_leavers": {k: float(v) for k, v in marked_leavers.items()}, "marked_looking": {k: float(v) for k, v in marked_looking.items()},
        "recall_gap": recall_gap, "recall_gap_ci": [float(np.percentile(gap_draws, 2.5)), float(np.percentile(gap_draws, 97.5))], "options": records(options_view.reset_index(names="option")), "gain_mark": gain_mark,
        "groups": groups_shown, "women_support": float(women_dept["Customer Support"]),
    },  # fmt: skip
    "pilot": {
        "counts": list(pilot["counts"]),
        "risk_ratio": KEPT,
        "low": pilot["risk ratio low"],
        "high": pilot["risk ratio high"],
        "cost": pilot["cost per conversation"],
        "pay_corrected": pilot["share pay corrected"],
        "p": float(pilot_test.p),
    },
    "replacement": records(cost_view.reset_index()),
    "money": {
        "table": records(money.reset_index(names="list")), "gain_rule": [float(np.percentile(gain_rule, q)) for q in (2.5, 50, 97.5)], "gain_rule_value": gain_vs_rule, "gain_forest": [float(np.percentile(gain_forest, 2.5)), float(gain_forest_value), float(np.percentile(gain_forest, 97.5))],
        "gain_mark": [float(np.percentile(gain_mark_money, 2.5)), float(gain_mark_value), float(np.percentile(gain_mark_money, 97.5))], "relative_true": relative_true, "company_estimate": company_estimate,
        "curve": {"sizes": sizes_money, **{name: series_of(v, 0) for name, v in value_curve.items()}}, "own": records(own_value.reset_index(names="effect")), "advantage": records(sensitivity.reset_index(names="effect")),
        "pilot_range": pilot_range, "next_block": float(next_block), "last_block": float(last_block), "double_capacity": double_capacity, "perfect_peak": int(perfect_peak), "rate_now": rate_now, "rate_new": rate_new, "cost_frames": {str(c): v for c, v in cost_frames.items()}, "scales": scales,
        "replacement_share": float((replace["total"] / exam["salary"]).mean()),
    },  # fmt: skip
    "size_grid": size_rows,
    "card": records(card.rename(columns={"": "item", "Model card: stay conversations list": "text"})),
    "checks": records(checks),
    "decisions": decisions,
    "effects": {k: float(v) for k, v in sim.EFFECTS.items()},
    "conversation": {k: float(v) for k, v in sim.CONVERSATION.items()},
    "names": {
        "rule": RULE,
        "sheet": SHEET,
        "mark": MARK,
        "logit": LOGIT,
        "tree": TREE,
        "forest": FOREST,
        "with_mark": WITH_MARK,
        "truth": TRUTH,
        "benefit": BENEFIT,
        "chosen": CHOSEN,
        "age_bands": pp.AGE_BANDS,
    },
    "tests_run": 19,
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "shap", "matplotlib")},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml11_attrition.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
print(f"{len(TOPICS)} topics · {results['tests_run']} tests · {results['seconds']} seconds")
