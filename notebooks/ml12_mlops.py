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
# # A year in production: keeping the churn model of ML-01 reliable and worth its cost
#
# **Question.** ML-01 ended with a model that says which subscribers are about to cancel and a desk that calls one
# in ten of them. A model on a page earns nothing. This project puts that model to work for twelve months and asks
# what it takes to keep it reliable and profitable: how it is packaged, tested, released and served; what is
# watched while it runs; what happens when the customers change, when a data feed breaks and when a competitor
# changes what makes a customer leave; when it should be trained again, on which months, and who signs for it.
#
# **How this notebook is written.** It is a story in the order the work is done. Every step is followed by a short
# card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# Chapters 2 and 3 set the scene: what a model in production costs and earns, the stages of its life, and the
# simulated year. Chapters 4 to 8 are the release: the model as one object, how it is saved, the record of every
# training run, where its columns come from, the service that answers requests, and the tests and the automatic
# pipeline a new version must pass. Chapters 9 to 11 are the year itself: watching the inputs, watching the
# outcomes when they finally arrive, and deciding when to train again. Chapter 12 counts the money and the
# service levels, chapter 13 is about who is accountable. The last chapters are a glossary of all 45 terms, defined
# by what they did here, and the decisions.
#
# **What runs here and what is only shown.** Everything with a number next to it was computed by this notebook:
# the model, the registry, the feature store, the scoring service answering real HTTP requests on this machine,
# the tests, the monitors, the retraining. Five industry tools are **shown as code and not run**, because they are
# not installed where this page is built and the project installs and downloads nothing: MLflow, Feast, FastAPI,
# Docker and GitHub Actions. For each one the notebook shows the file a team would write, says so, and runs the same
# idea with something small that is installed (a registry on plain files, a store on DuckDB, a service on Starlette
# and pydantic, a local runner for the workflow file). The container image was not built. The production year, its
# incidents and the price list of the machines are simulated, and nothing comes from an employer or a client.

# %% tags=["setup"]
import json
import pickle
import platform
import shutil
import sys
import tempfile
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import joblib
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest
import requests
import yaml
from IPython.display import Markdown, display
from scipy import stats as st
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

ML = Path("..") / "ml"
sys.path.insert(0, str(ML))  # the shared kit (mlkit), ML-01's own modules (p01_retention) and this project's (p12_mlops)
from mlkit import bandit, calibration, drift, fairness, stats, story  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p01_retention.data_gen import simulate as p1  # noqa: E402
from p01_retention.src import features as F  # noqa: E402
from p01_retention.src import policy  # noqa: E402
from p12_mlops.data_gen import simulate as sim  # noqa: E402
from p12_mlops.src import ci, fastpath, onnx_writer, pipeline, serving  # noqa: E402
from p12_mlops.src.registry import Registry, fingerprint_files, fingerprint_frame  # noqa: E402
from p12_mlops.src.store import FeatureStore  # noqa: E402
from p12_mlops.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option(
    "display.width", 170, "display.max_columns", 30, "display.max_colwidth", 120, "display.float_format", "{:,.3f}".format
)
T0 = time.time()
SEED = sim.SEED
PROJECT = ML / "p12_mlops"
WORK = Path(
    tempfile.mkdtemp(prefix="ml12_")
)  # the registry and the saved models live here while the notebook runs; removed at the end
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
pct = lambda v, nd=1: f"{100 * v:.{nd}f}%"  # noqa: E731
pct_axis = lambda v, _: f"{v:.0%}"  # noqa: E731
MONTHS, FEATURES, COST, EVENTS = sim.MONTHS, pipeline.FEATURES, sim.COST, sim.EVENTS
NAME = dict(zip(MONTHS, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]))
K = int(sim.CONTACT_SHARE * sim.BATCH)  # contacts the desk can make each month
DRIFT_MONTH = EVENTS["competitor"]["month"]


def records(frame: pd.DataFrame) -> list[dict]:
    """A table of customers as the list of requests the app would send: one dictionary each, gaps as null."""
    asked = frame[["customer_id"] + FEATURES]
    return asked.astype(object).where(asked.notna(), None).to_dict("records")


def show_file(path: Path, language: str, title: str) -> None:
    """Show a file of the project as it is on disk."""
    display(Markdown(f"**{title}**\n\n```{language}\n{path.read_text().rstrip()}\n```"))


def top(score: np.ndarray, k: int = K) -> np.ndarray:
    """The customers the desk calls: the k with the highest score."""
    return np.argsort(-score, kind="stable")[:k]


def net(score: np.ndarray, value: np.ndarray, k: int = K) -> float:
    """Net dollars of calling the k customers with the highest score."""
    return float(value[top(score, k)].sum())


# %% [markdown]
# ## 1 · Summary
#
# **The answer.** Yes, the churn model of ML-01 can be kept reliable and profitable through a year of production, and
# the year shows what that depends on. Chosen by the model as it was operated, the retention calls of the year net
# **$184,429**; chosen by the company's old rule, the same number of calls net **-$144,464**. The difference,
# **$328,893**, is what the model saved. Running it cost **$3,709** (machines, one retraining, two outages, one data
# fault), which leaves a net benefit of **$180,720**. The service was available **99.955%** of the year.
#
# **What was released is what was tested.** Rebuilt from ML-01's own code and data, the model reproduces the figures
# ML-01 published to the last decimal: AUC **0.8107**, **58.2%** of leavers in its top tenth. It is saved three ways
# with identical answers, logged with fingerprints of its data and code, and released by a pipeline that trains it,
# runs eleven tests of its behaviour and compares it with the version in production.
#
# **The feature store earns its place.** A model trained on the latest value of every column instead of the value
# on the scoring day shows an AUC of **0.993** on its own validation and **0.774** the month after; trained on
# values as of the day, **0.825**.
#
# **The loudest alarm of the year was about nothing.** The largest stability index, **0.27**, belongs to the device
# column, which carries no weight in the model; the model's score itself moved by **0.057**. In May the phone app
# sent hours in minutes: the contract in front of the model refused **68%** of those requests, and with a detector
# trained without outcomes **81%** were stopped.
#
# **The change that mattered was invisible in the inputs.** In August a competitor changed what makes a customer
# leave. The AUC did not move (**0.822** before, **0.826** after). Cancellations ran **5.5** points above the
# predictions, and the calls went from earning **93%** of what perfect knowledge would earn to **67%**. Nobody could
# know before the outcomes of August were complete, at the end of September.
#
# **Retraining: once, on the right months.** Never retraining nets **$165,310**. Retraining when outcomes disagree
# with predictions, on the months since the alarm only, fires once and nets **$184,219**, which is **$18,909** more.
# Retraining every month, ten reviews, adds only **$10,829**. For October to December, a model trained on all the
# history earns **$58,635**; trained on August alone, **$75,949**. The two months spent waiting for outcomes cost
# about **$12,746**, more than everything spent on running the service.
#
# **A challenger has to win before it replaces anything.** On customers kept aside, the retrained model beat the
# one in production by **$2,152** (95% interval **$1,499** to **$3,018**) and was promoted. Gradient boosting was
# tried at the same gate, its advantage could not be told from zero, and the simpler model was kept.
#
# **What ran and what did not.** The model, the registry, the feature store, the service answering HTTP requests,
# the tests, the monitors and the retraining all ran in this notebook. MLflow, Feast, FastAPI, Docker and GitHub
# Actions are shown as the files a team would write and were not run; the container image was not built. The year,
# its incidents and the price of the machines are simulated.


# %% [markdown]
# ## 2 · Business: what a model in production costs and earns

# %%
chapter("2 · Business")
year = sim.simulate()
raw, i_train, i_val, i_test = pipeline.ml01_split()
train, val, unseen = raw.iloc[i_train], raw.iloc[i_val], raw.iloc[i_test]
prices = pd.DataFrame(
    [
        ("One retention call", usd(p1.CONTACT_COST), "ML-01"),
        ("The offer to a customer who is called", f"{p1.OFFER_MONTHS} months free", "ML-01"),
        ("Share of the monthly charge that is margin", pct(p1.MARGIN, 0), "ML-01"),
        (
            "Customers the desk can call",
            f"{pct(sim.CONTACT_SHARE, 0)} of the {sim.BATCH:,} who come up for renewal each month",
            "ML-01, larger base",
        ),
        (
            "Scoring service: machines always on",
            f"{COST['online_instances']} at ${COST['online_instance_hour']:.3f} an hour",
            "assumed",
        ),
        (
            "Monthly batch job",
            f"{COST['batch_minutes_per_month']} minutes at ${COST['batch_machine_hour']:.2f} an hour",
            "assumed",
        ),
        (
            "Feature store, registry and monitoring",
            f"${COST['store_and_registry_month'] + COST['monitoring_month']:.0f} a month",
            "assumed",
        ),
        (
            "One retraining",
            f"${COST['retrain_compute']:.2f} of compute and {COST['retrain_review_hours']} hours of review at ${COST['analyst_hour']:.0f}",
            "assumed",
        ),
        ("One hour of the service being down", usd(COST["downtime_hour"]), "assumed"),
        ("Availability the service promises", pct(COST["slo_availability"]), "assumed"),
    ],
    columns=["Item", "Value", "Source"],
)
display(prices.style.hide(axis="index"))
explain(
    "The price list, written before anything is measured",
    why="A model in production is judged in money and in service levels, not in AUC. The prices of a call, an offer, a machine and an hour of "
    "outage are fixed first, so that no result can be made to look better by choosing a convenient price afterwards.",
    good="Every later figure in dollars can be traced to a line of this table, and the lines that are assumptions are marked as such.",
    bad="The value of the model is quoted without what it costs to run, or the costs are chosen after seeing the results.",
    here=f"The retention economics are those of ML-01. The base is larger: {sim.BATCH:,} customers come up for renewal each month and the desk calls "
    f"{K:,} of them. The prices of machines, retraining and downtime are assumptions of this project. They turn out to be small next to "
    "what the calls earn or lose, which chapter 12 shows with the sensitivity to them.",
    plain="Before watching the model work for a year, we write down what everything costs.",
)

# %%
stages = ["train", "test", "register", "stage", "production", "monitor", "retrain"]
fig, ax = plt.subplots(figsize=(10.2, 2.0))
for j, name in enumerate(stages):
    ax.text(
        j,
        0,
        name,
        ha="center",
        va="center",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.5", fc="#e8f0fb" if j < 4 else "#fdeee3", ec=INK, lw=0.8),
    )
    if j:
        ax.annotate("", (j - 0.33, 0), (j - 0.67, 0), arrowprops=dict(arrowstyle="->", color=INK, lw=1))
ax.plot([6, 6, 0, 0], [-0.3, -0.62, -0.62, -0.42], color=ORANGE, lw=1.2), ax.annotate(
    "", (0, -0.3), (0, -0.44), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.2)
)
ax.text(
    3,
    -0.86,
    "a new version goes through every stage again; the old one is archived, never deleted",
    ha="center",
    fontsize=8,
    color=ORANGE,
)
ax.text(1.5, 0.55, "chapters 4 to 8: the release", ha="center", fontsize=8, color=BLUE), ax.text(
    5, 0.55, "chapters 9 to 13: the year", ha="center", fontsize=8, color=ORANGE
)
ax.set_xlim(-0.6, 6.6), ax.set_ylim(-1.05, 0.8), ax.axis("off")
plt.show()
phases = pd.DataFrame(
    [
        (
            "Business understanding",
            "ML-01, and chapter 2 here: the price list",
            "what a call earns, what the service costs",
        ),
        ("Data understanding", "chapter 3", "the production year: volumes, mix, incidents"),
        ("Data preparation", "chapter 6", "the feature store: the same columns for training and for the service"),
        ("Modelling", "chapter 4, chapter 11", "the model of ML-01 rebuilt exactly; retrained when the year demands it"),
        ("Evaluation", "chapters 8, 9, 10", "tests before release; monitors after it"),
        ("Deployment", "chapters 5, 7, 8, 12, 13", "registry, service, pipeline, service levels, accountability"),
    ],
    columns=["CRISP-DM phase", "Where", "What it is here"],
)
display(phases.style.hide(axis="index"))
explain(
    "The life of a model, and where this project sits in CRISP-DM",
    why="CRISP-DM is the usual order of a data project. Most projects in this portfolio end at evaluation. Deployment is where the loop closes: "
    "what is observed in production sends the project back to the data and to modelling. The stages of a model's life are the vocabulary of that loop.",
    good="Every version of the model can be placed in exactly one stage, with a date and a name next to each move, and a retrained model goes "
    "through the same tests as the first one.",
    bad="A model is 'deployed' by copying a file to a server; nobody can say which version answers, since when, or how to go back.",
    here="Deployment (also called deploy) means moving a registered version to the place where it answers real requests. Inference is the answering "
    "itself: using the trained model on a new customer, as opposed to training it. Chapters 4 to 8 take one version through the stages in blue; "
    "chapters 9 to 13 are the stages in orange, twelve times over.",
    plain="A model is not finished when it is trained. It is released, watched, replaced and retired, like any product.",
    topics=["CRISP-DM", "model life cycle", "deployment", "inference"],
)

# %%
paradigms = pd.DataFrame(
    [
        ("ML-01 Subscriber retention", "●", "", "", ""),
        ("ML-02 Fraud and credit risk", "●", "● anomaly detectors", "", ""),
        ("ML-03 Property valuation", "●", "", "", ""),
        ("ML-04 Customer segments and market basket", "", "● clustering, association rules", "", ""),
        ("ML-05 Demand forecast and replenishment", "●", "", "● Q-learning for ordering", ""),
        ("ML-06 Recommender and experiments", "●", "● matrix factorisation", "● bandits", ""),
        ("ML-07 Voice of the customer", "●", "● topic models", "", "● self-training, masked pre-training"),
        ("ML-08 Visual inspection", "●", "● anomaly detectors, generative models", "", ""),
        ("ML-09 Incrementality and lead scoring", "●", "", "", ""),
        ("ML-10 Cancellations and revenue management", "●", "", "", ""),
        ("ML-11 Staff attrition", "●", "", "", ""),
        (
            "ML-12 A year in production (this project)",
            "● the churn model",
            "● a detector of customers unlike training",
            "● a bandit that splits contacts",
            "",
        ),
    ],
    columns=["Project", "Supervised", "Unsupervised", "Reinforcement", "Semi- and self-supervised"],
)
display(paradigms.style.hide(axis="index"))
explain(
    "The map of the portfolio by the way a machine learns",
    why="There are three main ways. Supervised learning learns from examples that carry the answer (this customer left, this one stayed). "
    "Unsupervised learning has no answers and looks for structure: groups, or what does not fit. Reinforcement learning has no examples at all: "
    "it acts, sees a reward, and adjusts. Knowing which one a problem needs comes before choosing an algorithm.",
    good="The paradigm follows from what is available: answers, no answers, or only the consequences of one's own actions.",
    bad="A supervised model is forced onto a problem that has no trustworthy answers yet, which in production is the situation every month.",
    here="Ten of the twelve projects are mainly supervised. In production all three are needed, and each for a reason of timing: the churn model "
    "is supervised (chapter 4); the outcome of a customer arrives a month late, so the first watch on the data is unsupervised (chapter 9); and choosing "
    "between the old and the new model while calls are being made is a reinforcement problem (chapter 11).",
    plain="Learning from an answer key, learning without one, and learning by trying. A model at work needs all three.",
    topics=["supervised learning", "unsupervised learning", "reinforcement learning"],
)

# %% [markdown]
# ## 3 · Data: the year the model will live through

# %%
chapter("3 · Data")
again = sim.month_batch(7)
same_seed = fingerprint_frame(again[0]) == fingerprint_frame(year.batches[7]) and np.array_equal(again[2], year.outcome[7])
other_seed = fingerprint_frame(sim.month_batch(7, SEED + 1)[0]) != fingerprint_frame(year.batches[7])
monthly = pd.DataFrame(
    {
        "customers scored": [len(year.batches[m]) for m in MONTHS],
        "cancelled within 30 days": [year.outcome[m].mean() for m in MONTHS],
        "had a price increase": [(year.clean[m]["price_increase_pct"] > 0).mean() for m in MONTHS],
        "watch on a phone": [(year.clean[m]["device_main"] == "Mobile").mean() for m in MONTHS],
        "came through paid social": [(year.clean[m]["acquisition_channel"] == "Paid social").mean() for m in MONTHS],
        "median hours watched": [year.clean[m]["hours_watched_30d"].median() for m in MONTHS],
    },
    index=[NAME[m] for m in MONTHS],
)
display(
    monthly.style.format(
        {c: "{:.1%}" for c in monthly.columns[1:5]} | {"customers scored": "{:,}", "median hours watched": "{:.1f}"}
    )
)
ops = year.ops
fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.9))
axes[0].plot(monthly.index, monthly["cancelled within 30 days"], color=ORANGE, marker="o", ms=3.5), axes[0].axvline(
    DRIFT_MONTH - 1.5, color=INK, ls=":", lw=1
)
axes[0].annotate(
    "a competitor\nlaunches",
    (DRIFT_MONTH - 1.5, monthly["cancelled within 30 days"].max()),
    xytext=(-6, -2),
    textcoords="offset points",
    ha="right",
    va="top",
    fontsize=7.5,
)
axes[0].yaxis.set_major_formatter(pct_axis), axes[0].set_ylim(0.1, 0.28), axes[0].set_title(
    "Customers who cancel", fontsize=9.5
), axes[0].tick_params(axis="x", labelsize=7)
for column, colour in zip(monthly.columns[2:5], (BLUE, GREEN, AMBER)):
    axes[1].plot(monthly.index, monthly[column], color=colour, marker="o", ms=3, label=column)
axes[1].yaxis.set_major_formatter(pct_axis), axes[1].set_ylim(0, 0.95), axes[1].legend(
    frameon=False, fontsize=7.5, loc="upper left"
), axes[1].set_title("Who the customers are", fontsize=9.5), axes[1].tick_params(axis="x", labelsize=7)
axes[2].plot(ops["day"], ops["failed"] / ops["requests"], color=GREY, lw=0.9)
for name_, label_ in (("bad_deploy", "bad release"), ("store_outage", "feature store down")):
    when_ = EVENTS[name_]["day"]
    axes[2].annotate(
        label_,
        (when_, float((ops["failed"] / ops["requests"])[ops["day"] == when_].iloc[0])),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=7.5,
        va="center",
    )
axes[2].yaxis.set_major_formatter(pct_axis), axes[2].set_title("Requests that got no answer, per day", fontsize=9.5), axes[
    2
].tick_params(axis="x", labelsize=7), axes[2].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
fig.tight_layout()
plt.show()
jump = monthly["cancelled within 30 days"].iloc[DRIFT_MONTH - 1] - monthly["cancelled within 30 days"].iloc[DRIFT_MONTH - 2]
explain(
    "A first look at the production year",
    why="Before monitoring anything one has to know what a normal month looks like: how many customers, how many leave, which columns move on their "
    "own. This is exploratory analysis (EDA) of the traffic. The year is produced by a simulator with a fixed seed, so every figure can be "
    "reproduced and every planted event has a known date.",
    good="The same seed gives the same year, a different seed a different one, and the planted events are visible where they were planted.",
    bad="The year changes from run to run, or the analyst only learns about a change when the money is already lost.",
    here=f"Each month {sim.BATCH:,} customers are scored. Running the simulator again with seed {SEED} gives "
    f"{'exactly the same customers and outcomes' if same_seed else 'DIFFERENT data, which should not happen'}; another seed gives "
    f"{'a different month' if other_seed else 'the same month'}. Three things move slowly: price increases go from {pct(monthly.iloc[0, 2], 0)} to "
    f"{pct(monthly.iloc[-1, 2], 0)} of customers, phones from {pct(monthly.iloc[0, 3], 0)} to {pct(monthly.iloc[-1, 3], 0)}, paid social from "
    f"{pct(monthly.iloc[0, 4], 0)} to {pct(monthly.iloc[-1, 4], 0)}. One thing moves at once: cancellations jump {100 * jump:.1f} points in "
    f"{NAME[DRIFT_MONTH]}. The service log shows two days with outages. What the table cannot show is that a customer's outcome is only "
    f"known a month after he is scored: the {NAME[DRIFT_MONTH]} column of cancellations was not visible until the end of {NAME[DRIFT_MONTH + 1]}.",
    plain="We look at the whole year at once, which nobody living through it could do. The rest of the notebook is about seeing it month by month.",
    topics=["EDA", "seed", "reproducibility"],
)


# %% [markdown]
# ## 4 · The model that goes to work, and how it is saved

# %%
chapter("4 · The model")
ML01_PUBLISHED = {"ROC AUC": 0.8107, "leavers in top 10%": 0.582, "log-loss": 0.3302}  # the test figures on ML-01's page
y_train, y_val, y_test = train["churned"].to_numpy(), val["churned"].to_numpy(), unseen["churned"].to_numpy()
started = time.perf_counter()
v1 = pipeline.make_model().fit(train[FEATURES], y_train)
train_seconds = time.perf_counter() - started
started = time.perf_counter()
p_test = v1.predict_proba(unseen[FEATURES])[:, 1]
score_seconds = time.perf_counter() - started
card_v1 = pipeline.scorecard(y_test, p_test)
rule_of = lambda frame: (
    (frame["contract"] == "Monthly") & (frame["tenure_months"] < 12)
).to_numpy()  # noqa: E731  ML-01's old rule
rule_test = rule_of(unseen)
reproduced = all(abs(card_v1[k] - v) < 5e-4 for k, v in ML01_PUBLISHED.items())
compare_v1 = pd.DataFrame(
    {
        "published by ML-01": ML01_PUBLISHED,
        "rebuilt here": {k: card_v1[k] for k in ML01_PUBLISHED},
        "the old rule (baseline)": {
            "ROC AUC": roc_auc_score(y_test, rule_test),
            "leavers in top 10%": y_test[rule_test].mean(),
            "log-loss": np.nan,
        },
    }
).T
display(compare_v1.style.format("{:.4f}", na_rep="-"))
explain(
    "The model of ML-01, rebuilt and checked against what ML-01 published",
    why="The first risk of a release is that the thing released is not the thing that was evaluated. The model is rebuilt from ML-01's own code and "
    "data as one object, a pipeline that takes the raw customer table and returns a probability, and its test figures are compared with the published "
    "ones. Those published figures are the benchmark: the outside reference the release must match. The baseline is what the company did before any "
    "model, the rule 'monthly contract and less than a year'.",
    good="The rebuilt model reproduces the published figures to the last decimal shown, and beats the baseline clearly.",
    bad="The figures differ and nobody can say why: a different split, a different library version, a preparation step done by hand.",
    here=f"The rebuilt model {'reproduces' if reproduced else 'DOES NOT reproduce'} ML-01: AUC {card_v1['ROC AUC']:.4f}, {pct(card_v1['leavers in top 10%'])} "
    f"of the customers in its top tenth leave, against {pct(y_test[rule_test].mean())} among those the rule flags. It is a logistic regression on "
    f"{len(FEATURES)} raw columns; ML-01 preferred it to gradient boosting because the two tied and it is simpler. Training took "
    f"{train_seconds:.1f} s on {len(train):,} customers and scoring {len(unseen):,} took {1000 * score_seconds:.0f} ms: training is done rarely, "
    "inference all the time, which is why the next chapters care so much about the second.",
    plain="Before putting the model to work we check that it is the same model the first project tested.",
    topics=["benchmark", "baseline", "supervised learning"],
)

# %%
LOADED: list[str] = []


def note(text: str) -> None:
    LOADED.append(text)


class Surprise:  # what a pickle file can carry: an instruction to call any function when it is loaded
    def __reduce__(self):
        return (note, ("this line ran while the file was being loaded",))


pickle.loads(pickle.dumps(Surprise()))
some = unseen.head(2000)
matrix = v1.named_steps["prepare"].transform(some[FEATURES])
logistic = v1.named_steps["model"]
formats = {}


def timed(action, repeats: int = 5) -> tuple[float, object]:
    best, result = np.inf, None
    for _ in range(repeats):
        start = time.perf_counter()
        result = action()
        best = min(best, time.perf_counter() - start)
    return 1000 * best, result


def measure(name: str, save, load, predict, holds: str) -> None:
    save_ms, _ = timed(save)
    load_ms, loaded = timed(load)
    path = WORK / name
    formats[name] = {
        "holds": holds,
        "size, kB": path.stat().st_size / 1000,
        "save, ms": save_ms,
        "load, ms": load_ms,
        "largest difference from the original": float(np.abs(predict(loaded) - p_test[:2000]).max()),
    }


measure(
    "model.pkl",
    lambda: (WORK / "model.pkl").write_bytes(pickle.dumps(v1)),
    lambda: pickle.loads((WORK / "model.pkl").read_bytes()),
    lambda m: m.predict_proba(some[FEATURES])[:, 1],
    "the whole pipeline, as Python objects",
)
measure(
    "model.joblib",
    lambda: joblib.dump(v1, WORK / "model.joblib"),
    lambda: joblib.load(WORK / "model.joblib"),
    lambda m: m.predict_proba(some[FEATURES])[:, 1],
    "the same, written for large arrays",
)
measure(
    "model.onnx",
    lambda: (WORK / "model.onnx").write_bytes(onnx_writer.logistic_to_onnx(logistic.coef_[0], logistic.intercept_[0])),
    lambda: ort.InferenceSession((WORK / "model.onnx").read_bytes(), providers=["CPUExecutionProvider"]),
    lambda session: session.run(None, {"x": matrix.astype("float32")})[0][:, 0],
    "the model step only, as a graph of three operations",
)
format_table = pd.DataFrame(formats).T
display(
    format_table.style.format(
        {"size, kB": "{:.1f}", "save, ms": "{:.2f}", "load, ms": "{:.2f}", "largest difference from the original": "{:.1e}"}
    )
)
show_source(onnx_writer.logistic_to_onnx, "The whole ONNX export: a logistic regression is three operations")
explain(
    "Three ways of writing the model to a file",
    why="Serialisation turns the trained model into bytes that can be stored, versioned and loaded by the service. The format decides who can read "
    "the file and what the file is allowed to do. pickle and joblib store Python objects: easy and complete, but they only load in Python with "
    "matching library versions, and loading one can execute code. ONNX stores the arithmetic itself as a graph of standard operations that runtimes "
    "in many languages can execute, and cannot run arbitrary code.",
    good="Every format returns the same predictions as the model in memory, and the team knows which one it trusts from whom.",
    bad="A model file from an unknown source is loaded with pickle, or the service silently runs a model whose predictions differ from the tested one.",
    here=f"pickle and joblib give back exactly the same predictions (difference {format_table.iloc[0, -1]:.0e}); the ONNX file differs by at most "
    f"{format_table.iloc[2, -1]:.0e} because it stores 32-bit numbers. The demonstration above loaded a pickle and "
    f"{'a line of code ran by itself' if LOADED else 'nothing ran'}: a pickle from outside the team is a program, not data. The ONNX file here is "
    f"written by hand, byte by byte, because the usual converter is not installed; it holds only the model step ({format_table.iloc[2, 1]:.1f} kB), "
    "the preparation of the columns stays in Python. The registry of the next chapter stores joblib files and their fingerprints.",
    plain="Saving a model is like saving a document: the format decides who can open it, and some formats can carry a virus.",
    topics=["serialisation (pickle, joblib, ONNX)"],
)

# %% [markdown]
# ## 5 · A record of every run, and a registry of versions

# %%
chapter("5 · Tracking and registry")
registry = Registry(WORK / "registry")
code_print, data_print = fingerprint_files(pipeline.CODE), fingerprint_frame(train)
run_v1 = registry.log_run(
    "logistic regression, ML-01 training customers",
    v1,
    {"model": "logistic", "rows": len(train), "features": len(FEATURES)},
    {k: round(v, 4) for k, v in pipeline.scorecard(y_val, v1.predict_proba(val[FEATURES])[:, 1]).items()},
    data_print,
    code_print,
    p1.SEED,
    "2026-12-15",
)
boosted = pipeline.make_model("boosting").fit(train[FEATURES], y_train)
run_gbm = registry.log_run(
    "gradient boosting, ML-01 training customers",
    boosted,
    {"model": "LightGBM", "rows": len(train), "features": len(FEATURES)},
    {k: round(v, 4) for k, v in pipeline.scorecard(y_val, boosted.predict_proba(val[FEATURES])[:, 1]).items()},
    data_print,
    code_print,
    p1.SEED,
    "2026-12-15",
)
display(registry.runs())
version_1 = registry.register(run_v1, "2026-12-16", "release pipeline")
registry.transition(version_1, "Staging", "2026-12-16", "release pipeline", "passed the release gate")
registry.transition(version_1, "Production", "2026-12-28", "head of retention", "approved after two weeks in staging")
rebuilt = pipeline.make_model().fit(train[FEATURES], y_train)
same_model = float(
    np.abs(rebuilt.predict_proba(val[FEATURES])[:, 1] - registry.load(version_1).predict_proba(val[FEATURES])[:, 1]).max()
)
display(registry.history())
show_file(
    PROJECT / "deploy" / "tracking_mlflow.py",
    "python",
    "The same steps written for MLflow (shown, not run: MLflow is not installed here)",
)
runs_table = registry.runs()
simpler_wins = runs_table.loc[run_v1, "ROC AUC"] >= runs_table.loc[run_gbm, "ROC AUC"] - pipeline.TOLERANCE_AUC
explain(
    "Experiment tracking and the model registry",
    why="Two questions will be asked about a model in production, usually on a bad day: what exactly is running, and how was it made? Tracking "
    "answers the second: every training run is logged with its settings, its results, and a fingerprint of the data and of the code. The registry "
    "answers the first: it numbers the versions and records the stage of each one, who moved it and why. MLflow is the usual tool for both.",
    good="Any version in production can be traced to a run, the run to its data and code, and retraining from them gives the same model.",
    bad="The model is a file called final_v2_really_final; the person who trained it has left.",
    here=f"Two runs are logged. The logistic model has AUC {runs_table.loc[run_v1, 'ROC AUC']:.4f} on the validation customers and gradient boosting "
    f"{runs_table.loc[run_gbm, 'ROC AUC']:.4f}: "
    f"{'the simpler model is at least as good, so it is the one registered (Occam, as in ML-01)' if simpler_wins else 'boosting is better by more than the tolerance'}. "
    f"Version {version_1} went to staging on 16 December and to production on 28 December, with a name next to each move. Reproducibility is "
    f"checked, not assumed: training again from the same data (fingerprint {data_print}), code ({code_print}) and seed gives predictions that differ "
    f"from the registered model by {same_model:.0e}. MLflow is shown as code and was not run; the registry that runs here is a folder of files, "
    "which is enough to show what a registry is for.",
    plain="A logbook of how each model was made, and a list saying which one is on duty.",
    topics=["MLflow", "model registry"],
)


# %% [markdown]
# ## 6 · Where the columns come from: a feature store

# %%
chapter("6 · Feature store")
columns_stored = ["customer_id", "scored_on"] + FEATURES
march, march_y = year.clean[3], year.outcome[3]
feature_store = FeatureStore()
feature_store.ingest("customer", march[columns_stored])  # the values on the day each customer was scored
feature_store.ingest("customer", year.later[columns_stored])  # the same customers, observed again 30 days later
asked = march[["customer_id", "scored_on"]].rename(columns={"scored_on": "event_time"})
started = time.perf_counter()
as_of = feature_store.historical("customer", asked)  # point in time: what was known on the scoring day
offline_ms = 1000 * (time.perf_counter() - started)
careless = feature_store.latest("customer", asked)  # the newest row of each customer, whatever its date
fit_rows = np.arange(len(march)) < int(0.7 * len(march))
honest_model = pipeline.make_model().fit(as_of[FEATURES][fit_rows], march_y[fit_rows])
leaky_model = pipeline.make_model().fit(careless[FEATURES][fit_rows], march_y[fit_rows])
april, april_y = year.clean[4], year.outcome[4]
store_table = pd.DataFrame(
    {
        "its own held-out March customers": {
            "point-in-time join": roc_auc_score(
                march_y[~fit_rows], honest_model.predict_proba(as_of[FEATURES][~fit_rows])[:, 1]
            ),
            "careless join (latest values)": roc_auc_score(
                march_y[~fit_rows], leaky_model.predict_proba(careless[FEATURES][~fit_rows])[:, 1]
            ),
        },
        "April, scored as the service would": {
            "point-in-time join": roc_auc_score(april_y, honest_model.predict_proba(april[FEATURES])[:, 1]),
            "careless join (latest values)": roc_auc_score(april_y, leaky_model.predict_proba(april[FEATURES])[:, 1]),
        },
    }
)
display(store_table.style.format("{:.3f}"))
copied = feature_store.materialize("customer", "2027-03-31")
lookups = march["customer_id"].sample(2000, random_state=0).to_numpy()
started = time.perf_counter()
online_rows = [feature_store.get_online(c) for c in lookups]
online_us = 1e6 * (time.perf_counter() - started) / len(lookups)
offline_rows = (
    feature_store.historical("customer", pd.DataFrame({"customer_id": lookups, "event_time": pd.Timestamp("2027-03-31")}))
    .set_index("customer_id")
    .loc[lookups]
)
skew = sum(
    online_rows[j][c] != offline_rows.iloc[j][c] and not (pd.isna(online_rows[j][c]) and pd.isna(offline_rows.iloc[j][c]))
    for j in range(len(lookups))
    for c in FEATURES
)
show_file(
    PROJECT / "deploy" / "feature_repo.py",
    "python",
    "The same feature view written for Feast (shown, not run: Feast is not installed here)",
)
explain(
    "A feature store: the same columns for training and for the service, as they were on the day",
    why="Training needs the columns of thousands of past customers as they were when each was scored. The service needs the columns of one "
    "customer now, in a fraction of a millisecond. If two teams compute them in two places, the two versions drift apart, and if training picks up "
    "values recorded after the outcome, the model learns from the future. A feature store keeps one definition and serves it both ways. Feast is the "
    "usual open-source tool.",
    good="The training table is built with a join 'as of' each customer's own date, the service reads from a copy of the same table, and a check "
    "confirms that both return the same values.",
    bad="Training joins the latest snapshot. Validation looks splendid, because a customer who has cancelled has also stopped watching, and "
    "production performance is far below it.",
    here=f"The store holds each March customer twice: on the scoring day and 30 days later. A model trained through the point-in-time join has AUC "
    f"{store_table.iloc[0, 0]:.3f} on its own held-out customers and {store_table.iloc[0, 1]:.3f} in April. Trained through the careless join it shows "
    f"{store_table.iloc[1, 0]:.3f} on its held-out customers, a result too good to be true, and {store_table.iloc[1, 1]:.3f} in April, where it only "
    f"sees what is known on the day. The offline join took {offline_ms:.0f} ms for {len(march):,} customers; the online lookup takes "
    f"{online_us:.1f} microseconds per customer after {copied:,} rows were copied. Asked for the values as of 31 March, the two paths disagree on "
    f"{skew} of the {len(lookups) * len(FEATURES):,} values checked. Feast is shown as code and was not run; the store that runs here is DuckDB.",
    plain="One pantry for the kitchen and the dining room, with a label on every jar saying on which day it was filled.",
    topics=["feature store (Feast)"],
)


# %% [markdown]
# ## 7 · The service: one customer in, one probability out

# %%
chapter("7 · Serving")
show_source(serving.Customer, "The contract of one request: fields, types, ranges and categories (pydantic)")
show_file(
    PROJECT / "deploy" / "app_fastapi.py",
    "python",
    "The service written with FastAPI (shown, not run: FastAPI is not installed here)",
)
fast_v1 = fastpath.compile_pipeline(v1)
one_row = lambda customer: float(
    v1.predict_proba(pd.DataFrame([customer])[FEATURES])[0, 1]
)  # noqa: E731  the pipeline, asked for one customer
january = records(year.batches[1].head(400))
broken = [
    {**january[0], "hours_watched_30d": 4_000},
    {**january[1], "plan": "Gold"},
    {k: v for k, v in january[2].items() if k != "age"},
    {**january[3], "note": "hello"},
]
latency: dict[str, np.ndarray] = {}
with serving.Running(serving.create_app(one_row, "1 (pipeline)")) as live:
    session = requests.Session()
    session.post(live.url + "/score", json=january[0], timeout=10)  # the first request pays for opening the connection
    latency["service, pipeline scorer"] = np.array(
        [session.post(live.url + "/score", json=c, timeout=10).elapsed.total_seconds() for c in january]
    )
with serving.Running(serving.create_app(fast_v1.score, "1")) as live:
    session = requests.Session()
    answers = [session.post(live.url + "/score", json=c, timeout=10) for c in january[:1] + broken]
    latency["service, compiled scorer"] = np.array(
        [session.post(live.url + "/score", json=c, timeout=10).elapsed.total_seconds() for c in january]
    )
    served = np.array([session.post(live.url + "/score", json=c, timeout=10).json()["churn_probability"] for c in january])
    started = time.perf_counter()
    for c in january:
        session.post(live.url + "/score", json=c, timeout=10)
    service_per_second = len(january) / (time.perf_counter() - started)
    health = session.get(live.url + "/health", timeout=10).json()
exchange = pd.DataFrame(
    {
        "request": ["a valid customer", "hours watched = 4,000", "plan = 'Gold'", "age missing", "an unknown field"],
        "status": [a.status_code for a in answers],
        "answer": [json.dumps(a.json())[:95] for a in answers],
    }
)
display(exchange.style.hide(axis="index"))
same_answer = float(np.abs(served - v1.predict_proba(year.batches[1].head(400)[FEATURES])[:, 1]).max())
explain(
    "A scoring service with a contract",
    why="The app asks for a customer's score at the moment it needs it. A service answers over HTTP. The most important part is not the model "
    "but the contract in front of it: which fields, which types, which ranges. A request that breaks it gets a clear refusal (status 422) and never "
    "reaches the model, because a model given nonsense answers with a confident number. FastAPI is the usual library; it is built on Starlette "
    "(the web part) and pydantic (the contract).",
    good="A valid request gets the same probability the tested pipeline would give. An invalid one gets a refusal that says what is wrong. "
    "The service reports which model version answered.",
    bad="The service accepts anything, fills what is missing with zeros and returns a number.",
    here=f"The service ran on this machine and answered real HTTP requests: {health['served']:,} served and {health['refused']} refused. The valid "
    f"customer got status {answers[0].status_code}; the four broken requests got {sorted({a.status_code for a in answers[1:]})} with the reason. "
    f"The probabilities it returned differ from the pipeline's by at most {same_answer:.0e}. The FastAPI file above is the one a team would deploy "
    "and was not run; what ran is the same routes and the same contract on Starlette and pydantic.",
    plain="A counter with a clerk who checks the form before passing it on, and sends back the ones filled in wrong.",
    topics=["FastAPI", "inference"],
)

# %%
row_frames = [year.batches[1][FEATURES].iloc[[j]] for j in range(400)]
started_at = lambda action: (time.perf_counter(), action(), time.perf_counter())  # noqa: E731
latency["pipeline, one row"] = np.array(
    [(lambda t: t[2] - t[0])(started_at(lambda: v1.predict_proba(row_frames[j]))) for j in range(400)]
)
latency["compiled scorer, one row"] = np.array(
    [(lambda t: t[2] - t[0])(started_at(lambda: fast_v1.score(january[j]))) for j in range(400)]
)
batch_ms, _ = timed(lambda: v1.predict_proba(year.batches[1][FEATURES]), 3)
batch_per_second = sim.BATCH / (batch_ms / 1000)
speed = pd.DataFrame(
    {
        name: {
            "p50, ms": 1000 * np.median(t),
            "p95, ms": 1000 * np.quantile(t, 0.95),
            "one at a time, per second": 1 / t.mean(),
        }
        for name, t in latency.items()
    }
).T.loc[["pipeline, one row", "compiled scorer, one row", "service, pipeline scorer", "service, compiled scorer"]]
display(speed.style.format({"p50, ms": "{:.3f}", "p95, ms": "{:.3f}", "one at a time, per second": "{:,.0f}"}))
before, after = 1000 * latency["service, pipeline scorer"], 1000 * latency["service, compiled scorer"]
gain = before - after
normal_p = float(st.shapiro(gain).pvalue)
paired = st.ttest_rel(before, after)
signed = st.wilcoxon(before, after)
gain_low, gain_high = st.t.interval(0.95, len(gain) - 1, loc=gain.mean(), scale=st.sem(gain))
fig, axes = plt.subplots(1, 2, figsize=(10.2, 2.8))
bins = np.logspace(np.log10(min(before.min(), after.min())), np.log10(max(before.max(), after.max())), 40)
axes[0].hist(before, bins=bins, color=GREY, alpha=0.85, label="pipeline scorer"), axes[0].hist(
    after, bins=bins, color=BLUE, alpha=0.85, label="compiled scorer"
)
axes[0].set_xscale("log"), axes[0].set_xlabel("time of one request through the service, ms (log scale)"), axes[
    0
].set_ylabel("requests"), axes[0].legend(frameon=False, fontsize=8)
axes[0].set_title("The same 400 requests, two scorers", fontsize=9.5)
axes[1].hist(gain, bins=40, color=GREEN), axes[1].axvline(0, color=INK, lw=1), axes[1].set_xlabel(
    "milliseconds saved on each request"
), axes[1].set_title("Difference, request by request", fontsize=9.5)
fig.tight_layout()
plt.show()
yearly_requests = int(year.ops["requests"].sum())
online_year = COST["online_instances"] * COST["online_instance_hour"] * 24 * 365
batch_year = 12 * COST["batch_machine_hour"] * COST["batch_minutes_per_month"] / 60
per_prediction = {"real time": online_year / yearly_requests, "batch": batch_year / (12 * sim.BATCH)}
faster = paired.pvalue < 0.05 and gain.mean() > 0
explain(
    "Latency, throughput, and whether the optimisation is real",
    why="Latency is how long one request takes; it is reported as the median (p50) and the 95th percentile (p95), because the slow requests are the "
    "ones users notice. Throughput is how many predictions per second. A model can be scored in real time, one customer when the app asks, or in "
    "batch, everybody at once on a schedule. An optimisation is tested like any other claim: the same requests timed both ways, and a paired t-test "
    "on the differences.",
    good="The p95 is well inside the budget of the app, the optimised path gives the same answers, and the gain is far outside what chance explains.",
    bad="Only the average is reported; or a faster path is released that no longer gives the answers that were tested.",
    here=f"Asked for one customer, the scikit-learn pipeline takes {speed.iloc[0, 0]:.1f} ms (p50), almost all of it overhead of building a table for "
    f"one row. The compiled scorer does the same arithmetic in {1000 * speed.iloc[1, 0]:.0f} microseconds and a test confirms it returns the same "
    f"probabilities. Through the service the p50 goes from {speed.iloc[2, 0]:.1f} to {speed.iloc[3, 0]:.1f} ms and the p95 from {speed.iloc[2, 1]:.1f} to "
    f"{speed.iloc[3, 1]:.1f} ms. Paired t-test on the 400 differences: mean gain {gain.mean():.1f} ms (95% interval {gain_low:.1f} to {gain_high:.1f}), "
    f"t = {paired.statistic:.0f}, p {stats.fmt_p(paired.pvalue)}. Its assumption is that the differences are roughly normal: Shapiro-Wilk p "
    f"{stats.fmt_p(normal_p)}, so they are {'acceptably normal' if normal_p > 0.05 else 'not normal (a few slow requests)'}; with 400 pairs the "
    f"test is robust to that, and the Wilcoxon signed-rank test, which assumes nothing about the shape, "
    f"{'agrees' if (signed.pvalue < 0.05) == (paired.pvalue < 0.05) else 'DISAGREES'} (p {stats.fmt_p(signed.pvalue)}). "
    f"The optimisation is {'real' if faster else 'not shown to be real'}. These timings are from the machine that built this page and change a "
    "little from run to run; the conclusions do not. ONNX was not the answer here: the model step was never the slow part.",
    plain="We timed the same 400 requests the old way and the new way. The new way is faster on practically every one.",
    topics=["latency", "paired t-test"],
)
routes = pd.DataFrame(
    {
        "real time (the service)": {
            "predictions per second": service_per_second,
            "a year of machines": online_year,
            "predictions in the year": yearly_requests,
            "cost per prediction": per_prediction["real time"],
        },
        "batch (once a month)": {
            "predictions per second": batch_per_second,
            "a year of machines": batch_year,
            "predictions in the year": 12 * sim.BATCH,
            "cost per prediction": per_prediction["batch"],
        },
    }
).T
display(
    routes.style.format(
        {
            "predictions per second": "{:,.0f}",
            "a year of machines": "${:,.2f}",
            "predictions in the year": "{:,.0f}",
            "cost per prediction": "${:.6f}",
        }
    )
)
peak_per_second = year.ops["requests"].max() / 86_400 * 10  # a busy hour carries about ten times the daily average
explain(
    "Batch or real time",
    why="Scoring everybody once a month is cheap and simple: one job, no service to keep alive. Scoring on request is needed only when the answer "
    "must reflect what the customer did a minute ago, and it costs machines that are on all year whether or not anybody asks.",
    good="The route follows the decision. A monthly call list needs batch. A screen shown while the customer is cancelling needs real time.",
    bad="A real-time service is built because it sounds modern, to feed a list that is read once a month.",
    here=f"In one job the pipeline scores {batch_per_second:,.0f} customers per second. The service answers {service_per_second:,.0f} requests per "
    f"second from one client, against a busy-hour demand of about {peak_per_second:.1f}: it is idle almost all the time. With the price list of "
    f"chapter 2 a prediction costs ${per_prediction['real time']:.5f} in real time and ${per_prediction['batch']:.7f} in batch, "
    f"{per_prediction['real time'] / per_prediction['batch']:,.0f} times less. Both amounts are negligible next to a {usd(p1.CONTACT_COST)} call. "
    "The desk's monthly list is a batch job; the service is justified only by the screen the app shows a customer who opens the cancellation page.",
    plain="Baking for the whole month on the first day is cheaper than keeping the oven on for whoever walks in.",
    topics=["batch vs. real time", "throughput", "cost per prediction"],
)


# %% [markdown]
# ## 8 · Tests before release, and a pipeline that runs them every time

# %%
chapter("8 · Tests and release pipeline")
workflow_path = PROJECT / "deploy" / "ci.yml"
workflow = yaml.safe_load(workflow_path.read_text())
show_file(workflow_path, "yaml", "The release workflow for GitHub Actions (shown; GitHub did not run it)")
started = time.perf_counter()
steps = ci.run_workflow(str(workflow_path), str(ML), {"REGISTRY": str(WORK / "ci_registry")})
pipeline_seconds = time.perf_counter() - started
display(steps.style.format({"seconds": "{:.1f}"}, na_rep="-").hide(axis="index"))
ran, not_run = steps[steps["status"].isin(["passed", "failed"])], steps[steps["status"] == "not run here"]
pytest_line = ran.loc[ran["step"] == "Pre-deployment tests", "last line"].iloc[0]
ci_registry = Registry(WORK / "ci_registry")
staged = ci_registry.version_in("Staging")
rng_bad = np.random.default_rng(SEED)
careless_candidate = pipeline.make_model().fit(
    train[FEATURES], rng_bad.permutation(y_train)
)  # a candidate trained on outcomes in the wrong order
bad_registry = Registry(WORK / "bad_registry")
bad_registry.log_run(
    "candidate with misaligned outcomes",
    careless_candidate,
    {"model": "logistic"},
    {k: round(v, 4) for k, v in pipeline.scorecard(y_val, careless_candidate.predict_proba(val[FEATURES])[:, 1]).items()},
    data_print,
    code_print,
    p1.SEED,
    "2027-02-02",
)
bad_gate = pipeline.gate(bad_registry, "2027-02-02")
check_names = [
    line.split("def test_")[1].split("(")[0].replace("_", " ")
    for line in (PROJECT / "tests" / "test_candidate.py").read_text().splitlines()
    if line.startswith("def test_")
]
say("**The pre-deployment tests the workflow runs** (`tests/test_candidate.py`): " + "; ".join(check_names) + ".")
explain(
    "Pre-deployment tests and continuous integration",
    why="A person who retrains a model on a Friday will skip a check. A pipeline does not. Continuous integration and delivery (CI/CD) means that "
    "every change, and every scheduled retraining, goes through the same steps without anybody's goodwill: train the candidate, run the tests of its "
    "behaviour, compare it with the model in production, and only then register it. The tests are about what the model answers, not about its code: "
    "is it good enough, calibrated, reproducible, sensible when a price goes up, indifferent to columns that mean nothing, robust to gaps.",
    good="A good candidate goes from a change to staging without a human touching it, and a bad one is stopped with the name of the check it failed.",
    bad="The release is a checklist in somebody's head, and a model trained on a misaligned table reaches customers.",
    here=f"The workflow file above is the one a repository would carry. GitHub did not run it. A runner in this project read the same file and "
    f"executed its {len(ran)} Python steps on this machine: {', '.join(f'{r.step.lower()} ({r.status}, {r.seconds:.1f} s)' for r in ran.itertuples())}. "
    f"Pytest reported: {pytest_line}. The candidate {'reached staging as version ' + str(staged) if staged else 'did NOT reach staging'}. The other "
    f"{len(not_run)} steps (checking out the repository, installing packages, building and pushing the image, the two rollouts) are marked 'not run "
    f"here'. To see the gate refuse something, a candidate was trained on outcomes in the wrong order: its AUC is "
    f"{bad_registry.runs()['ROC AUC'].iloc[-1]:.3f} and the gate {'refused it' if not bad_gate['passed'] else 'LET IT THROUGH'} "
    f"({', '.join(k for k, ok in bad_gate['checks'].items() if not ok)}).",
    plain="A release goes through the same door every time, and the door has a guard who cannot be talked out of checking.",
    topics=["pre-deployment tests", "CI/CD (GitHub Actions)"],
)

# %%
show_file(
    PROJECT / "deploy" / "Dockerfile", "dockerfile", "The container image of the service (shown; the image was not built)"
)
loaded_at = time.perf_counter()
scorer_live = fastpath.compile_pipeline(registry.load(registry.version_in("Production")))
swap_ms = 1000 * (time.perf_counter() - loaded_at)
explain(
    "Docker, and how long a deployment takes",
    why="A container image packs the service with the exact versions of everything it needs, so that what was tested is what runs, on any "
    "machine. Deployment time, from a change to a version ready to serve, is a number worth watching: when it is short, fixes are cheap and releases "
    "are small; when it is long, people batch changes and each release is a risk.",
    good="The image is built by the pipeline, not by hand; it runs as a normal user, not as administrator; the model is loaded from the registry at "
    "start; going back to the previous version is one registry move.",
    bad="The model file is copied into the image by hand, so nobody knows which version a running container holds.",
    here=f"The Dockerfile above was not built: building needs a base image downloaded from a registry, and this project downloads nothing. What was "
    f"measured is the part of a deployment that ran here: training, the tests and the gate took {pipeline_seconds:.0f} seconds in total, and loading "
    f"a registered version into a scorer takes {swap_ms:.0f} ms. Building and pushing an image and rolling it out were not run and are not in that "
    "figure; on a hosted runner they usually take a few minutes more, which is an expectation, not a measurement of this project.",
    plain="The model and everything it needs go into one sealed box. Here the recipe for the box is shown; the box itself was not made.",
    topics=["Docker", "deployment time"],
)


# %% [markdown]
# ## 9 · Watching the inputs: what can be known the same day

# %%
chapter("9 · Watching the inputs")
NUMBERS = [c for c in F.NUMERIC if c not in ("price_increase_pct", "discount_pct", "app_version_minor")]
CATEGORIES = (
    ["price_increase_pct", "discount_pct", "app_version_minor"] + F.BINARY + list(F.ORDINAL) + F.ONEHOT + F.TARGET_ENCODED
)
value = {
    m: policy.contact_value(year.truth[m], year.outcome[m]) for m in MONTHS
}  # net dollars of calling each customer (known to the simulator)
score_ref = v1.predict_proba(train[FEATURES])[:, 1]
score_v1 = {m: v1.predict_proba(year.batches[m][FEATURES])[:, 1] for m in MONTHS}  # on the data as the service received it
score_clean = {m: v1.predict_proba(year.clean[m][FEATURES])[:, 1] for m in MONTHS}
csi_table = pd.DataFrame({NAME[m]: drift.csi(train, year.batches[m], NUMBERS, CATEGORIES) for m in MONTHS})
psi_score = pd.Series({NAME[m]: drift.psi(score_ref, score_v1[m]) for m in MONTHS})
moved = csi_table["Dec"].sort_values(ascending=False)
importance = pd.Series(
    permutation_importance(v1, val[FEATURES], y_val, scoring="roc_auc", n_repeats=3, random_state=SEED).importances_mean,
    index=FEATURES,
)
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
shown_columns = list(moved.index[:8])
heat = axes[0].imshow(csi_table.loc[shown_columns], cmap="Oranges", vmin=0, vmax=0.5, aspect="auto")
axes[0].set_xticks(range(12), csi_table.columns, fontsize=7.5), axes[0].set_yticks(
    range(8), shown_columns, fontsize=8
), axes[0].grid(False)
for (i, j), v in np.ndenumerate(csi_table.loc[shown_columns].to_numpy()):
    if v >= drift.WATCH:
        axes[0].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.3 else INK)
axes[0].set_title("CSI of the eight columns that moved most (numbers shown from 0.10)", fontsize=9.5)
axes[1].plot(psi_score.index, psi_score, color=BLUE, marker="o", ms=3.5, label="PSI of the model's score")
axes[1].plot(csi_table.columns, csi_table.max(), color=ORANGE, marker="o", ms=3.5, label="largest CSI of any column")
for level_, text_, at_ in ((drift.WATCH, "0.10 look closer", 1.5), (drift.ALARM, "0.25 changed", 6.5)):
    axes[1].axhline(level_, color=GREY, ls="--", lw=0.9), axes[1].text(
        at_, level_ + 0.004, text_, fontsize=7, va="bottom", ha="center", color=GREY
    )
axes[1].legend(frameon=False, fontsize=8, loc="upper left"), axes[1].tick_params(axis="x", labelsize=7.5), axes[
    1
].set_title("Stability indices against the training customers", fontsize=9.5)
fig.tight_layout()
plt.show()
first_alarm = next((month for month in csi_table.columns if csi_table[month].max() >= drift.ALARM), None)
loudest = moved.index[0]
weight_rank = int(importance.rank(ascending=False)[loudest])
matters = importance.sort_values(ascending=False).index[0]
explain(
    "Monitoring the inputs: PSI and CSI",
    why="The outcome of a customer arrives a month late, but his inputs and his score are known at once. Monitoring starts there. The population "
    "stability index (PSI) compares the distribution of the score today with the one at training; the same index computed for each input column is "
    "called CSI and says which column moved. A change in who the customers are, with the same reasons for leaving, is data drift.",
    good="The indices are computed every month against a fixed reference, the thresholds are fixed in advance, and an alarm names a column.",
    bad="Nothing is watched until the outcomes arrive; or an alarm rings and a retraining is launched without asking whether the column that moved "
    "matters to the model.",
    here=f"The largest index of any column passes 0.25 in {first_alarm or 'no month'}, and the column is `{loudest}` "
    f"(CSI {moved.iloc[0]:.2f} in December). It ranks {weight_rank} of {len(FEATURES)} in weight for the model: shuffling it changes the AUC by "
    f"{importance[loudest]:+.4f}. The column the model leans on most, `{matters}`, has a CSI of {csi_table.loc[matters, 'Dec']:.2f}. The score "
    f"itself, which sums up what the model makes of all the columns, reaches a PSI of only {psi_score.iloc[-1]:.3f} in December "
    f"({drift.level(psi_score.iloc[-1])}). The loudest alarm of the year is about a column that barely matters. Chapter 10 shows what the model's "
    "answers were worth in those same months.",
    plain="We can see at once that more customers use a phone. Whether that changes anything for the model is a separate question.",
    topics=["monitoring", "PSI (population stability index)", "CSI (characteristic stability index)", "data drift"],
)

# %%
december = year.batches[12]
drift_tests = drift.tests(train, december, NUMBERS, CATEGORIES)
drift_tests["size (absolute)"] = drift_tests["size"].abs()
display(
    drift_tests.sort_values("size (absolute)", ascending=False)
    .head(8)[["test", "statistic", "p", "effect", "size"]]
    .style.format({"statistic": "{:,.3f}", "p": "{:.1e}", "size": "{:+.3f}"})
)
significant = int((drift_tests["p"] < 0.05).sum())
sizeable = int(
    ((drift_tests["effect"] == "Cohen's d") & (drift_tests["size (absolute)"] >= 0.2)).sum()
    + ((drift_tests["effect"] == "Cramér's V") & (drift_tests["size (absolute)"] >= 0.1)).sum()
)
hours_ref, hours_dec = train["hours_watched_30d"].to_numpy(), december["hours_watched_30d"].to_numpy()
u_hours = st.mannwhitneyu(hours_dec, hours_ref)
r_hours = (
    2 * u_hours.statistic / (len(hours_dec) * len(hours_ref)) - 1
)  # share of pairs where December is higher, minus where it is lower
all_scores = np.concatenate([score_v1[m] for m in MONTHS])
eta_squared = (
    sum(len(score_v1[m]) * (score_v1[m].mean() - all_scores.mean()) ** 2 for m in MONTHS)
    / ((all_scores - all_scores.mean()) ** 2).sum()
)
smallest_expected = drift_tests["smallest expected count"].min()
explain(
    "Is the change real, and is it large? Tests and effect sizes",
    why="A two-sample Kolmogorov-Smirnov test asks whether a numeric column in a month of production follows the distribution it had in training; "
    "its statistic is the widest gap between the two cumulative curves. For a category the chi-square test does the same job. With tens of thousands "
    "of customers a test finds a difference in almost any column, so each test is read with an effect size: Cohen's d (shift of the mean in standard "
    "deviations), rank-biserial r (for skewed columns), Cramér's V (for categories), eta squared (share of variance explained by the month).",
    good="An alarm requires both: a small p-value and an effect size above a threshold agreed beforehand.",
    bad="Every column with p below 0.05 raises an alarm; within a week nobody reads them.",
    here=f"December against training: {significant} of {len(drift_tests)} columns differ with p below 0.05, and {sizeable} of them by a size worth "
    f"a second look (|d| of 0.2 or more, V of 0.1 or more). The assumption of the chi-square test holds: the smallest expected count is "
    f"{smallest_expected:,.0f}, well above 5; the Kolmogorov-Smirnov test assumes nothing about the shape. Hours watched, a skewed column: "
    f"Kolmogorov-Smirnov D {drift_tests.loc['hours_watched_30d', 'statistic']:.3f}, Cohen's d {drift_tests.loc['hours_watched_30d', 'size']:+.2f}, "
    f"rank-biserial r {r_hours:+.2f}: a December customer watches {'less' if r_hours < 0 else 'more'} than a training customer a little more often than not, a "
    f"{stats.magnitude(abs(r_hours), 'r')} effect. The month explains {pct(eta_squared, 2)} of the variance of the model's score (eta squared "
    f"{eta_squared:.4f}): what the score says is almost entirely about who the customer is, not about when he was scored.",
    plain="With this many customers everything is 'statistically different'. The useful question is how different.",
    topics=["two-sample Kolmogorov-Smirnov test", "Cohen's d", "Cramér's V", "rank-biserial r", "eta squared"],
)

# %%
may = year.batches[5]
bug = year.truth[5]["unit_bug"].to_numpy()
refused = np.array([serving.validate(request)[0] is None for request in records(may)])
watch_columns = ["hours_watched_30d", "days_since_last_login", "monthly_charge", "tenure_months", "support_tickets_90d"]
forest = IsolationForest(n_estimators=200, contamination=0.01, random_state=SEED).fit(train[watch_columns])
unlike = forest.predict(may[watch_columns]) == -1
stopped = refused | unlike
day_of_may = may["scored_on"].dt.day.to_numpy()
mobile = (may["device_main"] == "Mobile").to_numpy()
daily = pd.DataFrame(
    {
        "refused by the contract": pd.Series(refused[mobile]).groupby(day_of_may[mobile]).mean(),
        "flagged by the isolation forest": pd.Series(unlike[mobile]).groupby(day_of_may[mobile]).mean(),
    }
)
fig, ax = plt.subplots(figsize=(8.2, 2.6))
ax.plot(daily.index, daily.iloc[:, 0], color=ORANGE, marker="o", ms=3, label=daily.columns[0]), ax.plot(
    daily.index, daily.iloc[:, 1], color=BLUE, marker="o", ms=3, label=daily.columns[1]
)
ax.axvspan(
    EVENTS["unit_bug"]["start"].day - 0.5,
    EVENTS["unit_bug"]["end"].day + 0.5,
    color=GREY,
    alpha=0.18,
    label="the fault (known to the simulator)",
)
ax.yaxis.set_major_formatter(pct_axis), ax.set_xlabel("day of May"), ax.set_ylabel("requests from phones"), ax.set_ylim(
    0, 1.25
), ax.set_yticks(np.arange(0, 1.01, 0.25)), ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
plt.show()
may_net = {
    "no fault": net(score_clean[5], value[5]),
    "fault, nothing in front of the model": net(score_v1[5], value[5]),
    "fault, contract and detector": net(np.where(stopped, score_clean[5], score_v1[5]), value[5]),
}
false_flags = unlike[~bug].mean()
explain(
    "An upstream fault, a contract, and a detector that needs no outcomes",
    why="Not every change in the data is the world changing. Sometimes a feed breaks: a unit, a default value, a column that stops arriving. "
    "The contract of chapter 7 stops impossible values. Values that are possible but strange need something else. An isolation forest is an "
    "unsupervised method: trained only on the customers of training, with no outcomes, it learns what an ordinary customer looks like and flags "
    "those who are easy to tell apart from the rest.",
    good="The fault is noticed the day it starts, by a check that names the column, and the customers affected are scored again once it is fixed.",
    bad="The model scores the faulty rows as usual. Heavy watchers look loyal, so customers who watch a few hours are moved to the bottom of the list.",
    here=f"From {EVENTS['unit_bug']['start'].day} to {EVENTS['unit_bug']['end'].day} May the phone app sent hours watched in minutes: {bug.sum():,} "
    f"requests. The contract (no more than {serving.MAX_HOURS:.0f} hours in a month) refused {pct(refused[bug].mean(), 0)} of them and no clean "
    f"request. The rest carried a number that is possible but odd, and the isolation forest flagged {pct(unlike[bug & ~refused].mean(), 0)} of those, "
    f"at the price of flagging {pct(false_flags)} of clean requests. Together they stopped {pct(stopped[bug].mean(), 0)} of the faulty requests. "
    f"In money: May's calls earn {usd(may_net['no fault'])} without the fault, {usd(may_net['fault, nothing in front of the model'])} if the "
    f"faulty rows are scored as they arrive, and {usd(may_net['fault, contract and detector'])} if the stopped ones are scored again after the fix.",
    plain="A guard at the door stops what is impossible. A second one, who has only ever seen normal customers, points at what is merely odd.",
    topics=["unsupervised learning"],
)


# %% [markdown]
# ## 10 · Watching the outcomes: what is only known a month later

# %%
chapter("10 · Watching the outcomes")
ceiling_net = {m: net(year.truth[m]["p_now"].to_numpy(), value[m]) for m in MONTHS}
known_on = {
    m: (pd.Timestamp(sim.YEAR, m, 1) + pd.offsets.MonthEnd(1 + sim.LABEL_DELAY_MONTHS)).strftime("%d %b") for m in MONTHS
}
outcomes = pd.DataFrame(
    {
        NAME[m]: {
            "predicted to cancel": score_v1[m].mean(),
            "cancelled": year.outcome[m].mean(),
            "gap": year.outcome[m].mean() - score_v1[m].mean(),
            "ECE": calibration.ece(year.outcome[m], score_v1[m]),
            "ROC AUC": roc_auc_score(year.outcome[m], score_v1[m]),
            "leavers among those called": year.outcome[m][top(score_v1[m])].mean(),
            "net of the calls": net(score_v1[m], value[m]),
            "net with perfect knowledge": ceiling_net[m],
            "outcomes complete on": known_on[m],
        }
        for m in MONTHS
    }
).T
display(
    outcomes.style.format(
        {
            "predicted to cancel": "{:.1%}",
            "cancelled": "{:.1%}",
            "gap": "{:+.1%}",
            "ECE": "{:.3f}",
            "ROC AUC": "{:.3f}",
            "leavers among those called": "{:.1%}",
            "net of the calls": "${:,.0f}",
            "net with perfect knowledge": "${:,.0f}",
        }
    )
)
fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.9))
axes[0].plot(
    outcomes.index, outcomes["cancelled"].astype(float), color=ORANGE, marker="o", ms=3.5, label="cancelled"
), axes[0].plot(
    outcomes.index,
    outcomes["predicted to cancel"].astype(float),
    color=BLUE,
    marker="o",
    ms=3.5,
    label="predicted by version 1",
)
axes[0].yaxis.set_major_formatter(pct_axis), axes[0].set_ylim(0.1, 0.3), axes[0].legend(
    frameon=False, fontsize=8, loc="upper left"
), axes[0].set_title("Calibration: the model says, the world does", fontsize=9.5)
axes[1].plot(outcomes.index, outcomes["ROC AUC"].astype(float), color=BLUE, marker="o", ms=3.5, label="version 1")
axes[1].plot(
    outcomes.index,
    [roc_auc_score(year.outcome[m], year.truth[m]["p_now"]) for m in MONTHS],
    color=GREY,
    ls="--",
    marker="o",
    ms=3,
    label="the true probabilities",
)
axes[1].set_ylim(0.7, 0.9), axes[1].legend(frameon=False, fontsize=8, loc="lower left"), axes[1].set_title(
    "Ranking: ROC AUC", fontsize=9.5
)
axes[2].plot(
    outcomes.index,
    outcomes["net with perfect knowledge"].astype(float) / 1000,
    color=GREY,
    ls="--",
    marker="o",
    ms=3,
    label="with perfect knowledge",
)
axes[2].plot(
    outcomes.index, outcomes["net of the calls"].astype(float) / 1000, color=BLUE, marker="o", ms=3.5, label="version 1"
)
axes[2].legend(frameon=False, fontsize=8, loc="upper left"), axes[2].set_title(
    f"Net of the {K:,} calls, $ thousand", fontsize=9.5
)
for ax in axes:
    ax.axvline(DRIFT_MONTH - 1.5, color=INK, ls=":", lw=1), ax.tick_params(axis="x", labelsize=7)
fig.tight_layout()
plt.show()
before_m, after_m = [m for m in MONTHS if m < DRIFT_MONTH], [m for m in MONTHS if m >= DRIFT_MONTH]
auc_before, auc_after = (
    outcomes["ROC AUC"].astype(float).iloc[: DRIFT_MONTH - 1].mean(),
    outcomes["ROC AUC"].astype(float).iloc[DRIFT_MONTH - 1 :].mean(),
)
gap_before, gap_after = (
    outcomes["gap"].astype(float).iloc[: DRIFT_MONTH - 1].abs().max(),
    outcomes["gap"].astype(float).iloc[DRIFT_MONTH - 1],
)
share_of_ceiling = lambda months: sum(net(score_v1[m], value[m]) for m in months) / sum(
    ceiling_net[m] for m in months
)  # noqa: E731
input_change = drift.psi(score_v1[DRIFT_MONTH - 1], score_v1[DRIFT_MONTH])
hl_before, hl_after = calibration.hosmer_lemeshow(
    year.outcome[DRIFT_MONTH - 1], score_v1[DRIFT_MONTH - 1]
), calibration.hosmer_lemeshow(year.outcome[DRIFT_MONTH], score_v1[DRIFT_MONTH])
GAP_ALARM = 0.03  # outcomes and predictions may differ by three points before anybody is called
explain(
    "Concept drift: the inputs look the same, the answers are wrong",
    why="Concept drift is a change in what makes a customer leave. The customers look as they did; what the same columns mean for the outcome "
    "has changed. No monitor of the inputs can see it, because nothing in the inputs moved. It shows only when outcomes arrive, and then it "
    "matters which measure is watched.",
    good="The outcome monitors are read the day the outcomes are complete, the alarm rule was fixed in advance, and it rings in the first month "
    "it can.",
    bad="Only the AUC is watched. Or the outcomes are compared with the predictions once a year.",
    here=f"From {NAME[DRIFT_MONTH]} a competitor sells a cheap plan. The score distribution hardly moved between {NAME[DRIFT_MONTH - 1]} and "
    f"{NAME[DRIFT_MONTH]} (PSI {input_change:.3f}). The AUC did not fall: {auc_before:.3f} on average before, {auc_after:.3f} after, because "
    f"leaving became easier to predict in general and the old ranking is still decent. Two other things broke. Calibration: until "
    f"{NAME[DRIFT_MONTH - 1]} the cancellations were never more than {100 * gap_before:.1f} points away from the predictions; in {NAME[DRIFT_MONTH]} the "
    f"gap is {100 * gap_after:+.1f} points (ECE {outcomes['ECE'].iloc[DRIFT_MONTH - 1]:.3f}, against the alarm level of {GAP_ALARM:.2f}). And money: the "
    f"calls earned {pct(share_of_ceiling(before_m), 0)} of what perfect knowledge would have earned before, {pct(share_of_ceiling(after_m), 0)} after. "
    f"The Hosmer-Lemeshow test rejects calibration in {NAME[DRIFT_MONTH]} (p {stats.fmt_p(hl_after.p)}); with {sim.BATCH:,} customers it "
    f"{'also rejects' if hl_before.p < 0.05 else 'does not reject'} it in {NAME[DRIFT_MONTH - 1]} (p {stats.fmt_p(hl_before.p)}), which is why the alarm is "
    f"set on the size of the gap and not on a p-value. {NAME[DRIFT_MONTH]}'s outcomes were complete on {known_on[DRIFT_MONTH]}: the first day anybody "
    f"could have known is the first of {NAME[DRIFT_MONTH + 2]}.",
    plain="The model kept ranking customers about as well as before, and still missed where the new leavers were. Only the count of who actually "
    "left gave it away, two months late.",
    topics=["concept drift"],
)


# %%
def risk_table(months: list[int], flag) -> tuple[float, float, float, float]:
    """Odds ratio (with its interval) and relative risk of cancelling for flagged customers against the rest, over some months."""
    flagged = np.concatenate([flag(year.clean[m]) for m in months])
    left = np.concatenate([year.outcome[m] for m in months]) == 1
    return stats.odds_ratio(
        [[(flagged & left).sum(), (flagged & ~left).sum()], [(~flagged & left).sum(), (~flagged & ~left).sum()]]
    )


groups_watched = {
    "had a price increase": lambda d: (d["price_increase_pct"] > 0).to_numpy(),
    "Basic plan": lambda d: (d["plan"] == "Basic").to_numpy(),
    "monthly contract, two years or more": lambda d: ((d["contract"] == "Monthly") & (d["tenure_months"] >= 24)).to_numpy(),
    "watches on a phone": lambda d: (d["device_main"] == "Mobile").to_numpy(),
}
risk_rows = []
for name_, flag_ in groups_watched.items():
    (or_b, lo_b, hi_b, rr_b), (or_a, lo_a, hi_a, rr_a) = risk_table(before_m, flag_), risk_table(after_m, flag_)
    risk_rows.append(
        {
            "customers who": name_,
            "relative risk, Jan-Jul": rr_b,
            "relative risk, Aug-Dec": rr_a,
            "odds ratio, Jan-Jul": or_b,
            "odds ratio, Aug-Dec": or_a,
            "95% interval, Aug-Dec": f"{lo_a:.2f} to {hi_a:.2f}",
            "intervals overlap": not (lo_a > hi_b or hi_a < lo_b),
        }
    )
risk_frame = pd.DataFrame(risk_rows).set_index("customers who")
display(risk_frame.style.format({c: "{:.2f}" for c in risk_frame.columns[:4]}))
flipped = risk_frame.index[(risk_frame["relative risk, Jan-Jul"] < 1) & (risk_frame["relative risk, Aug-Dec"] > 1)]
explain(
    "What changed, in two numbers per group: relative risk and odds ratio",
    why="Once the alarm has rung, the question is what changed. The relative risk compares the share of leavers in a group with the share among "
    "everybody else: 2 means twice as likely to leave. The odds ratio compares odds instead of shares; it is what a logistic model's weights are "
    "made of, and it is larger than the relative risk when leaving is common. Computed before and after, group by group, they show which "
    "relationships the model learned are no longer true.",
    good="A group whose interval after the change does not overlap its interval before points at a relationship to relearn.",
    bad="The model is retrained blindly, on all the history, without anyone asking what is different.",
    here=f"A price increase used to make leaving {risk_frame.iloc[0, 0]:.2f} times as likely; since August it is {risk_frame.iloc[0, 1]:.2f} times "
    f"(odds ratio {risk_frame.iloc[0, 2]:.2f} to {risk_frame.iloc[0, 3]:.2f}). "
    f"{'Customers on a monthly contract for two years or more were safer than the rest (relative risk ' + format(risk_frame.iloc[2, 0], '.2f') + ') and are now more at risk (' + format(risk_frame.iloc[2, 1], '.2f') + '): the sign flipped, and that is the group the old model ranks at the bottom. ' if len(flipped) else ''}"
    f"Watching on a phone, the column that set off the input alarm, has a relative risk of {risk_frame.iloc[3, 0]:.2f} before and "
    f"{risk_frame.iloc[3, 1]:.2f} after: it was never a reason to leave.",
    plain="Before the competitor, a price increase raised the chance of leaving by a certain amount. After, by much more. That is the change the model has to learn.",
    topics=["odds ratio and relative risk"],
)


# %% [markdown]
# ## 11 · Retraining: when, triggered by what, and on which months

# %%
chapter("11 · Retraining")
RETRAIN_COST = COST["retrain_compute"] + COST["retrain_review_hours"] * COST["analyst_hour"]
fitted: dict[tuple, object] = {}
holdout = np.arange(sim.BATCH) % 10 >= 7  # three customers in ten of a month are kept aside to judge a challenger


def trained_on(months: tuple[int, ...], kind: str = "logistic", with_ml01: bool = False, keep_aside: int | None = None):
    """A model fitted on the customers of some months (training tables come from the feature store, with the May fault repaired)."""
    key = (months, kind, with_ml01, keep_aside)
    if key not in fitted:
        rows = {m: (~holdout if m == keep_aside else np.ones(sim.BATCH, bool)) for m in months}
        X = pd.concat([year.clean[m][FEATURES][rows[m]] for m in months] + ([train[FEATURES]] if with_ml01 else []))
        y = np.concatenate([year.outcome[m][rows[m]] for m in months] + ([y_train] if with_ml01 else []))
        fitted[key] = pipeline.make_model(kind).fit(X, y)
    return fitted[key]


def scores_of(model, month: int) -> np.ndarray:
    return model.predict_proba(year.clean[month][FEATURES])[:, 1]


def never(month, labelled, model, state):
    return None


def every_quarter(month, labelled, model, state):
    return tuple(labelled[-3:]) if month in (4, 7, 10) else None


def every_month(month, labelled, model, state):
    return tuple(labelled[-3:])


def when_inputs_drift(month, labelled, model, state):
    """Retrain when any column's CSI last month passed 0.25, at most once a quarter."""
    if csi_table[NAME[month - 1]].max() >= drift.ALARM and month - state["last"] >= 3:
        return tuple(labelled[-3:])


def outcome_rule(alarm_level: float = GAP_ALARM):
    """Retrain when the newest complete month cancelled more or less than the model predicted, by more than the alarm level.
    Train only on the months since the alarm started: the older ones describe a world that is gone."""

    def decide(month, labelled, model, state):
        newest = labelled[-1]
        if abs(year.outcome[newest].mean() - scores_of(model, newest).mean()) > alarm_level:
            state["alarm"] = state["alarm"] or newest
            return tuple(m for m in labelled if m >= state["alarm"])
        state["alarm"] = None

    return decide


def live_through(decide, wait: int = sim.LABEL_DELAY_MONTHS) -> pd.DataFrame:
    """Replay the year under a retraining rule. On the first day of month m the outcomes of months up to m - 1 - wait are complete
    (wait = 1 in this business: a customer has 30 days to cancel)."""
    model, state, rows = v1, {"last": 0, "alarm": None}, []
    for month in MONTHS:
        labelled = [m for m in MONTHS if m <= month - 1 - wait]
        chosen = decide(month, labelled, model, state) if labelled else None
        if chosen:
            model, state["last"] = trained_on(chosen), month
        rows.append(
            {
                "month": NAME[month],
                "retrained on": ", ".join(NAME[m] for m in chosen) if chosen else "",
                "net": net(scores_of(model, month), value[month]),
            }
        )
    return pd.DataFrame(rows).set_index("month")


RULES = {
    "never retrain (baseline)": never,
    "every quarter": every_quarter,
    "every month": every_month,
    "when the inputs drift": when_inputs_drift,
    "when the outcomes disagree": outcome_rule(),
}
lived = {name: live_through(rule) for name, rule in RULES.items()}
rule_net = sum(K * value[m][rule_of(year.clean[m])].mean() for m in MONTHS)  # ML-01's old rule, same number of calls
year_table = pd.DataFrame(
    {
        name: {
            "retrainings": int((log["retrained on"] != "").sum()),
            "first retraining": next((i for i in log.index if log.loc[i, "retrained on"]), "-"),
            "net of the calls": log["net"].sum(),
            "cost of retraining": RETRAIN_COST * (log["retrained on"] != "").sum(),
        }
        for name, log in lived.items()
    }
).T
year_table["net of the year"] = year_table["net of the calls"] - year_table["cost of retraining"]
year_table["against never retraining"] = (
    year_table["net of the year"] - year_table.loc["never retrain (baseline)", "net of the year"]
)
display(
    year_table.style.format(
        {
            "net of the calls": "${:,.0f}",
            "cost of retraining": "${:,.0f}",
            "net of the year": "${:,.0f}",
            "against never retraining": "${:+,.0f}",
        }
    )
)
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.0), gridspec_kw={"width_ratios": [1.5, 1]})
for (name, log), colour in zip(lived.items(), (GREY, AMBER, GREEN, PINK, BLUE)):
    axes[0].plot(
        log.index,
        log["net"] / 1000,
        color=colour,
        marker="o",
        ms=3,
        lw=2.2 if name == "when the outcomes disagree" else 1.3,
        label=name,
    )
axes[0].plot(
    [NAME[m] for m in MONTHS], [ceiling_net[m] / 1000 for m in MONTHS], color=INK, ls="--", lw=1, label="perfect knowledge"
)
axes[0].axvline(DRIFT_MONTH - 1.5, color=INK, ls=":", lw=1), axes[0].legend(
    frameon=False, fontsize=7.5, loc="upper left"
), axes[0].tick_params(axis="x", labelsize=7.5)
axes[0].set_title(f"Net of the month's {K:,} calls, $ thousand, under each retraining rule", fontsize=9.5)
order_ = year_table["net of the year"].astype(float).sort_values()
axes[1].barh(order_.index, order_ / 1000, color=[BLUE if n == "when the outcomes disagree" else GREY for n in order_.index])
for j, v in enumerate(order_):
    axes[1].text(v / 1000 + 1, j, f"${v / 1000:,.0f}K", va="center", fontsize=8)
axes[1].set_xlim(0, order_.max() / 1000 * 1.18), axes[1].tick_params(axis="y", labelsize=8), axes[1].set_title(
    "Net of the year, after the cost of retraining", fontsize=9.5
)
fig.tight_layout()
plt.show()
adopted, baseline_rule = "when the outcomes disagree", "never retrain (baseline)"
alarm_sweep = []
for level_ in (
    0.005,
    0.01,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.06,
    0.08,
):  # the same rule with a more or a less sensitive alarm
    log_ = live_through(outcome_rule(level_))
    count_ = int((log_["retrained on"] != "").sum())
    alarm_sweep.append(
        {
            "level": level_,
            "retrainings": count_,
            "first": next((i for i in log_.index if log_.loc[i, "retrained on"]), "never"),
            "net": float(log_["net"].sum() - RETRAIN_COST * count_),
        }
    )
wait_sweep = []
for wait_ in range(5):  # the adopted rule, if outcomes were complete sooner or later than they are
    log_ = live_through(outcome_rule(), wait_)
    count_ = int((log_["retrained on"] != "").sum())
    first_ = next((j for j, i in enumerate(log_.index) if log_.loc[i, "retrained on"]), None)
    wait_sweep.append(
        {
            "wait": wait_,
            "retrainings": count_,
            "first": log_.index[first_] if first_ is not None else "never",
            "months_with_old_model": (first_ + 1 - DRIFT_MONTH) if first_ is not None else 12 - DRIFT_MONTH + 1,
            "net": float(log_["net"].sum() - RETRAIN_COST * count_),
        }
    )
best_rule = year_table["net of the year"].astype(float).idxmax()
retrained_gain = (
    lived[adopted]["net"].iloc[DRIFT_MONTH + 1 :].sum() - lived[baseline_rule]["net"].iloc[DRIFT_MONTH + 1 :].sum()
) / (
    12 - DRIFT_MONTH - 1
)  # per month, once retrained
delay_cost = 2 * retrained_gain  # the two months lived with the old model while the outcomes were on their way
explain(
    "Five retraining rules lived through the same year",
    why="Retraining is not free and not automatically good: a new model is a new risk, and data from a world that is gone can make it worse. "
    "A rule says when to retrain and on what. Each rule below is replayed over the year using only what was known on the first day of each month: "
    "the inputs up to last month, the outcomes up to the month before. Never retraining is the baseline every rule must beat.",
    good="The rule fires when the model has stopped being right, not when the calendar or a noisy column says so, and it trains on the months that "
    "describe the present.",
    bad="Retraining on a schedule for the sake of freshness, or on every alarm of an input monitor; both spend review time and can install a model "
    "that is no better.",
    here=f"Never retraining nets {usd(year_table.loc[baseline_rule, 'net of the year'])} over the year. The rule adopted, retraining when the outcomes of "
    f"the newest complete month disagree with the predictions by more than {100 * GAP_ALARM:.0f} points and training only on the months since, fires "
    f"{int(year_table.loc[adopted, 'retrainings'])} time(s), first in {year_table.loc[adopted, 'first retraining']}, and nets "
    f"{usd(year_table.loc[adopted, 'net of the year'])}: {usd(year_table.loc[adopted, 'against never retraining'])} more. "
    f"{'It is the best of the five.' if best_rule == adopted else 'The best of the five is: ' + best_rule + ' (' + usd(year_table.loc[best_rule, 'net of the year']) + ').'} "
    f"Retraining every month costs {int(year_table.loc['every month', 'retrainings'])} reviews and ends {usd(year_table.loc[adopted, 'net of the year'] - year_table.loc['every month', 'net of the year'])} "
    f"behind it, because for two months its window still mixes customers from before the competitor. The rule on input drift fires in "
    f"{year_table.loc['when the inputs drift', 'first retraining']}, set off by the phone column, which is unrelated to the real problem. "
    f"No rule could act before {NAME[DRIFT_MONTH + 2]}: the two months of waiting for outcomes cost about {usd(delay_cost)} against the retrained model, "
    "and that is the price of a 30-day outcome, not of a bad rule.",
    plain="Train again when the model is shown to be wrong, on customers from after things changed. Not on a timer, and not because a column moved.",
    topics=["retraining"],
)

# %%
decision_month, alarm_month = DRIFT_MONTH + 2, DRIFT_MONTH  # the October decision, made with August's outcomes
after_decision = [m for m in MONTHS if m >= decision_month]
windows = {
    "version 1, not retrained": v1,
    "all the history (ML-01's customers and January to August)": trained_on(
        tuple(range(1, alarm_month + 1)), with_ml01=True
    ),
    "the last three complete months (June to August)": trained_on((6, 7, 8)),
    "only since the alarm (August)": trained_on((alarm_month,)),
}
window_table = pd.DataFrame(
    {
        name: {
            "customers trained on": (len(train) if "ML-01" in name or "version 1" in name else 0)
            + sim.BATCH
            * {"version 1, not retrained": 0}.get(name, 8 if "history" in name else 3 if "three" in name else 1),
            "net of October to December": sum(net(scores_of(model, m), value[m]) for m in after_decision),
        }
        for name, model in windows.items()
    }
).T
window_table.loc["perfect knowledge"] = [np.nan, sum(ceiling_net[m] for m in after_decision)]
display(
    window_table.style.format({"customers trained on": "{:,.0f}", "net of October to December": "${:,.0f}"}, na_rep="-")
)
judge_y, judge_value = year.outcome[alarm_month][holdout], value[alarm_month][holdout]
judge_X = year.clean[alarm_month][FEATURES][holdout]
challenger = trained_on((alarm_month,), keep_aside=alarm_month)
complex_challenger = trained_on((alarm_month,), kind="boosting", keep_aside=alarm_month)
judged = {
    "version 1": v1.predict_proba(judge_X)[:, 1],
    "challenger (logistic)": challenger.predict_proba(judge_X)[:, 1],
    "challenger (gradient boosting)": complex_challenger.predict_proba(judge_X)[:, 1],
}
k_judge = int(sim.CONTACT_SHARE * holdout.sum())
advantage = lambda a, b, v: net(a, v, k_judge) - net(b, v, k_judge)  # noqa: E731
gate_low, gate_high, _ = stats.bootstrap_ci(
    advantage, judged["challenger (logistic)"], judged["version 1"], judge_value, n_boot=1000, seed=SEED
)
occam_low, occam_high, _ = stats.bootstrap_ci(
    advantage,
    judged["challenger (gradient boosting)"],
    judged["challenger (logistic)"],
    judge_value,
    n_boot=1000,
    seed=SEED,
)
gate_table = pd.DataFrame(
    {
        name: {**pipeline.scorecard(judge_y, s), f"net of {k_judge} calls": net(s, judge_value, k_judge)}
        for name, s in judged.items()
    }
).T
display(
    gate_table.style.format(
        {
            "ROC AUC": "{:.3f}",
            "leavers in top 10%": "{:.1%}",
            "ECE": "{:.3f}",
            "log-loss": "{:.3f}",
            f"net of {k_judge} calls": "${:,.0f}",
        }
    )
)
promote, go_complex = gate_low > 0, occam_low > 0
later_gain = sum(
    net(scores_of(trained_on((alarm_month,), kind="boosting"), m), value[m])
    - net(scores_of(trained_on((alarm_month,)), m), value[m])
    for m in after_decision
)
v2 = trained_on(
    (alarm_month,)
)  # once the gate has passed, the same recipe is fitted on all of August's customers; this is what is released
run_v2 = registry.log_run(
    "logistic regression, August customers",
    v2,
    {"model": "logistic", "rows": sim.BATCH, "features": len(FEATURES)},
    {k: round(v, 4) for k, v in pipeline.scorecard(judge_y, judged["challenger (logistic)"]).items()},
    fingerprint_frame(year.clean[alarm_month]),
    code_print,
    SEED,
    "2027-10-01",
)
version_2 = registry.register(run_v2, "2027-10-01", "release pipeline")
registry.transition(
    version_2, "Staging", "2027-10-01", "release pipeline", "passed the tests; beat version 1 on customers kept aside"
)
if promote:
    registry.transition(
        version_2,
        "Production",
        "2027-10-02",
        "head of retention",
        f"outcome alarm of {known_on[alarm_month]}; challenger ahead by {usd(gate_low)} to {usd(gate_high)} on {holdout.sum():,} customers",
    )
best_window = window_table["net of October to December"].drop("perfect knowledge").astype(float).idxmax()
explain(
    "Which months to train on, a gate for the challenger, and Occam",
    why="Three decisions hide inside 'retrain'. Which data: after a change, more history is not more information. Whether the new model really "
    "is better: a challenger is judged against the champion on customers neither was trained on, with an interval, before it replaces anything. "
    "And how complex: a retraining is a tempting moment to switch to a fancier model, which should have to prove itself the same way.",
    good="The challenger is trained on the months that describe the present, wins on held-out customers by a margin whose interval excludes zero, "
    "and the simpler of two equally good challengers is kept.",
    bad="The retrained model is released because it is newer; or everything available is thrown into training and the model learns the average of "
    "two worlds.",
    here=f"For October to December, the best window is '{best_window}' ({usd(window_table.loc[best_window].iloc[1])}); training on all the history "
    f"gives {usd(window_table.iloc[1, 1])}, barely better than not retraining ({usd(window_table.iloc[0, 1])}), although it uses "
    f"{window_table.iloc[1, 0] / window_table.iloc[3, 0]:.1f} times as many customers. The gate: on {holdout.sum():,} August customers kept aside, "
    f"the logistic challenger beats version 1 by {usd(advantage(judged['challenger (logistic)'], judged['version 1'], judge_value))} on {k_judge} calls "
    f"(95% interval {usd(gate_low)} to {usd(gate_high)}), so it {'is promoted' if promote else 'is NOT promoted'}. Occam: gradient boosting against "
    f"the logistic challenger, same customers: {usd(advantage(judged['challenger (gradient boosting)'], judged['challenger (logistic)'], judge_value))} "
    f"(interval {usd(occam_low)} to {usd(occam_high)}); the interval {'excludes' if go_complex else 'includes'} zero, so the "
    f"{'more complex model earns its place' if go_complex else 'simpler model is kept'}. With hindsight, boosting would have added "
    f"{usd(later_gain)} over the three months: {'the gate was right to wait for evidence, and the evidence is now arriving' if not go_complex and later_gain > 0 else 'consistent with the gate'}. "
    f"Version {version_2}, the same recipe fitted on all of August's customers once the gate had passed, is in the registry with the reason for its promotion.",
    plain="After a change, learn from what happened since, check that the new model really wins before switching, and do not swap in a more "
    "complicated one without proof.",
    topics=["Occam's razor"],
)

# %%
calls_won = {
    name: float((value[decision_month][top(scores_of(model, decision_month))] > 0).mean())
    for name, model in (("version 1", v1), ("the challenger", challenger))
}
rates = np.array(list(calls_won.values()))
horizon = 3 * K
trials = {
    (how, wait): bandit.simulate(how, rates, horizon, runs=200, seed=SEED, delay=wait)
    for how in ("Equal split (A/B test)", "Thompson sampling")
    for wait in (0, K)
}
bandit_table = pd.DataFrame(
    {
        f"{how}, outcome known {'at once' if wait == 0 else 'after a month of calls'}": {
            "calls given to the better model": result["share_best"],
            "calls that pay, lost to exploring": result["regret"][-1],
        }
        for (how, wait), result in trials.items()
    }
).T
display(
    bandit_table.style.format({"calls given to the better model": "{:.1%}", "calls that pay, lost to exploring": "{:,.0f}"})
)
quick, slow = trials[("Thompson sampling", 0)], trials[("Thompson sampling", K)]
explain(
    "Reinforcement learning: letting the calls themselves choose between two models",
    why="The gate decided with outcomes that were already in hand. Without them, the old and the new model would have to be compared live, by "
    "giving each a share of the calls. A fixed half-and-half split is an A/B test. A bandit, the simplest form of reinforcement learning, changes "
    "the split as results come in: each call is an action, a call that pays is the reward, and the split moves towards the model that is earning more.",
    good="The reward arrives quickly, so the bandit gives most of the calls to the better model while still learning.",
    bad="The reward arrives after the decisions have been made; the bandit has nothing to learn from and behaves like the fixed split it was meant "
    "to improve on.",
    here=f"In {NAME[decision_month]}, {pct(rates[0])} of version 1's calls pay and {pct(rates[1])} of the challenger's. Over three months of calls "
    f"({horizon:,}), if the result of a call were known at once, Thompson sampling would give {pct(quick['share_best'], 0)} of the calls to the "
    f"better model and lose {quick['regret'][-1]:,.0f} paying calls to exploring, against {trials[('Equal split (A/B test)', 0)]['regret'][-1]:,.0f} "
    f"for the half-and-half split. With the real delay, a month of calls before any outcome is known, it gives {pct(slow['share_best'], 0)} and "
    f"loses {slow['regret'][-1]:,.0f}: the first month is an A/B test whatever the algorithm. For this business the held-out gate is the better tool; "
    "a bandit pays where feedback is fast, as in the recommender of ML-06.",
    plain="Try both, shift towards the one that works. It only helps if you find out quickly which one worked.",
    topics=["reinforcement learning"],
)


# %% [markdown]
# ## 12 · Service levels and money: what the year cost and what it earned

# %%
chapter("12 · Service levels and money")
minutes_in_year = len(ops) * 1440
minutes_down = float(ops["minutes_down"].sum())
availability = 1 - minutes_down / minutes_in_year
budget_minutes = (1 - COST["slo_availability"]) * minutes_in_year
refused_requests = (
    int(refused.sum()) * sim.REQUESTS_PER_CUSTOMER
)  # each customer the contract refused asked about three times
failure_rate = (ops["failed"].sum() + refused_requests) / yearly_requests
levels = pd.DataFrame(
    [
        (
            "Availability",
            pct(availability, 3),
            f"target {pct(COST['slo_availability'])}; {minutes_down:.0f} minutes down in two incidents",
        ),
        (
            "Error budget used",
            pct(minutes_down / budget_minutes, 0),
            f"{budget_minutes:,.0f} minutes a year may be lost before the target is missed",
        ),
        (
            "Requests without an answer",
            pct(failure_rate, 2),
            f"{int(ops['failed'].sum()):,} lost to outages and timeouts, {refused_requests:,} refused by the contract in May, of {yearly_requests:,}",
        ),
        (
            "Latency of the service, p50 / p95",
            f"{speed.iloc[3, 0]:.1f} / {speed.iloc[3, 1]:.1f} ms",
            "measured in chapter 7 on this machine",
        ),
        (
            "Versions released",
            f"{len(registry.versions())}",
            "version 1 in December 2026, version 2 in October 2027; one release rolled back in March",
        ),
        (
            "Deployment time, the part that ran here",
            f"{pipeline_seconds:.0f} s",
            "training, tests and gate; image build and rollout were not run",
        ),
    ],
    columns=["Service level", "Value", "Note"],
)
display(levels.style.hide(axis="index"))
explain(
    "Service levels: availability and failure rate",
    why="A model that is right but unreachable earns nothing. Availability is the share of the year the service answered. The team promises a "
    "target and gets an error budget: the minutes it may lose in a year before the promise is broken. The failure rate counts requests, not minutes: "
    "those lost to outages and those refused because the input was invalid.",
    good="Availability is above the target with budget to spare, every incident has a date and a cause, and a refusal by the contract is counted as "
    "a failure of the feed, not hidden.",
    bad="Nobody knows how long the service was down; or the failure rate is low because bad requests were answered instead of refused.",
    here=f"The service was down {minutes_down:.0f} minutes in the year: {EVENTS['bad_deploy']['minutes_down']} on {EVENTS['bad_deploy']['day']:%d %B} "
    f"({EVENTS['bad_deploy']['what']}) and {EVENTS['store_outage']['minutes_down']} on {EVENTS['store_outage']['day']:%d %B} "
    f"({EVENTS['store_outage']['what']}). Availability is {pct(availability, 3)} against a target of {pct(COST['slo_availability'])}; "
    f"{pct(minutes_down / budget_minutes, 0)} of the error budget was used. {pct(failure_rate, 2)} of requests got no answer, most of them the "
    "requests the contract refused during the May fault, which is the contract doing its job. The incident log is simulated; the arithmetic is what "
    "a real one would be put through.",
    plain="The service was reachable practically all year. The two times it was not are written down with their cause.",
    topics=["service availability", "failure rate"],
)

# %%
adopted_model = lambda month: (
    v1 if month < decision_month else v2
)  # noqa: E731  what the adopted rule had in production each month
fault_cost = may_net["no fault"] - may_net["fault, contract and detector"]
infrastructure = {
    "scoring service, two machines all year": online_year,
    "monthly batch job": batch_year,
    "feature store and registry": 12 * COST["store_and_registry_month"],
    "monitoring": 12 * COST["monitoring_month"],
}
infrastructure_year = sum(infrastructure.values())
downtime_cost = minutes_down / 60 * COST["downtime_hour"]
retraining_cost = float(year_table.loc[adopted, "cost of retraining"])
calls_model, calls_never = float(year_table.loc[adopted, "net of the calls"]), float(
    year_table.loc[baseline_rule, "net of the calls"]
)
ledger = pd.Series(
    {
        "calls chosen by the old rule (same number of calls)": rule_net,
        "calls chosen by version 1 all year": calls_never,
        "calls chosen by the model as operated (retrained in October)": calls_model,
        "lost to the May fault after the contract and the detector": -fault_cost,
        "infrastructure": -infrastructure_year,
        "retraining": -retraining_cost,
        "downtime": -downtime_cost,
    }
)
net_benefit = calls_model - fault_cost - infrastructure_year - retraining_cost - downtime_cost
saved_vs_rule, saved_vs_nothing = calls_model - rule_net, calls_model
display(pd.DataFrame({"dollars in the year": ledger}).style.format("${:,.0f}"))


def year_under(save_scale: float = 1.0, contact_cost: float = p1.CONTACT_COST) -> tuple[float, float]:
    """Net of the year's calls as operated, and with version 1 all year, if customers were harder to keep or a call cost more."""
    worth = {
        m: policy.contact_value(year.truth[m], year.outcome[m], contact_cost=contact_cost, save_scale=save_scale)
        for m in MONTHS
    }
    return sum(net(scores_of(adopted_model(m), m), worth[m]) for m in MONTHS), sum(
        net(score_clean[m], worth[m]) for m in MONTHS
    )


scenarios = {
    "as assumed": year_under(),
    "customers 30% harder to keep": year_under(save_scale=0.7),
    "a call costs twice as much": year_under(contact_cost=2 * p1.CONTACT_COST),
}
fixed_costs = infrastructure_year + retraining_cost + downtime_cost + fault_cost
sensitivity = pd.DataFrame(
    {
        name: {
            "net of the calls, as operated": a,
            "net of the calls, version 1 all year": b,
            "worth of retraining": a - b,
            "after all costs": a - fixed_costs,
            "after all costs, machines three times dearer": a - fixed_costs - 2 * infrastructure_year,
        }
        for name, (a, b) in scenarios.items()
    }
).T
display(sensitivity.style.format("${:,.0f}"))
fig, ax = plt.subplots(figsize=(8.6, 2.9))
bars = pd.Series(
    {
        "old rule": rule_net,
        "version 1\nall year": calls_never,
        "as operated": calls_model,
        "infrastructure": -infrastructure_year,
        "retraining": -retraining_cost,
        "downtime": -downtime_cost,
        "May fault": -fault_cost,
        "net benefit": net_benefit,
    }
)
ax.bar(bars.index, bars / 1000, color=[GREY, GREY, BLUE, ORANGE, ORANGE, ORANGE, ORANGE, GREEN])
for j, v in enumerate(bars):
    ax.text(j, v / 1000 + (4 if v >= 0 else -4), usd(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
ax.axhline(0, color=INK, lw=0.8), ax.set_ylabel("$ thousand in the year"), ax.tick_params(
    axis="x", labelsize=7.5
), ax.set_ylim(min(bars.min() / 1000 * 1.25, -30), bars.max() / 1000 * 1.15)
plt.show()
explain(
    "The year in money: infrastructure cost and what the model saved",
    why="The business question of this project is whether the model stays profitable. The answer needs both sides: what the calls it chose "
    "earned, against what the same calls would have earned if chosen the old way, and what it cost to keep it running: machines, retraining, "
    "outages, faults.",
    good="The model's net is several times its running costs, the conclusion survives less favourable prices, and the largest items are known.",
    bad="The model is declared a success on its AUC while its running costs, or the money lost in the months it was wrong, are not counted.",
    here=f"Chosen by the old rule, the year's {12 * K:,} calls net {usd(rule_net)}: the rule loses money, as ML-01 found. Chosen by the model as it "
    f"was operated they net {usd(calls_model)}: {usd(saved_vs_rule)} more than the rule, which is the revenue the model saved in production, and "
    f"{usd(calls_model - calls_never)} more than leaving version 1 alone. Running it cost {usd(infrastructure_year)} of infrastructure, "
    f"{usd(retraining_cost)} of retraining, {usd(downtime_cost)} of downtime and {usd(fault_cost)} lost to the May fault. Net benefit: "
    f"{usd(net_benefit)}. All the running costs together are {pct(fixed_costs / calls_model)} of what the calls earn, so the prices assumed for "
    f"machines hardly matter: with machines three times dearer the net is {usd(sensitivity.iloc[0, 4])}. What matters is how persuadable customers "
    f"are: if they were 30% harder to keep the calls would net {usd(sensitivity.iloc[1, 0])}, and retraining would still be worth "
    f"{usd(sensitivity.iloc[1, 2])}.",
    plain="The model earned far more than it cost to run. The expensive part of the year was the two months it was wrong and nobody could know yet.",
    topics=["infrastructure cost", "revenue saved by the model in production"],
)

# %% [markdown]
# ## 13 · Governance: who answers for the model

# %%
chapter("13 · Governance")
display(registry.history())
band_names = ["18 to 29", "30 to 59", "60 and over"]


def reach_by_age(score_of_month) -> pd.DataFrame:
    """Of the customers who cancelled, the share the desk had called, by age band and month."""
    rows = {}
    for m in MONTHS:
        called = np.zeros(sim.BATCH, bool)
        called[top(score_of_month(m))] = True
        band, left = np.digitize(year.clean[m]["age"], [30, 60]), year.outcome[m] == 1
        rows[NAME[m]] = {band_names[b]: called[(band == b) & left].mean() for b in range(3)}
    return pd.DataFrame(rows).T


reach = reach_by_age(lambda m: scores_of(adopted_model(m), m))
reach_truth = reach_by_age(lambda m: year.truth[m]["p_now"].to_numpy())
fig, ax = plt.subplots(figsize=(8.2, 2.7))
for name_, colour in zip(band_names, (BLUE, GREEN, ORANGE)):
    ax.plot(reach.index, reach[name_], color=colour, marker="o", ms=3.5, label=f"{name_}, the model"), ax.plot(
        reach_truth.index, reach_truth[name_], color=colour, ls=":", lw=1.1
    )
ax.plot([], [], color=INK, ls=":", lw=1.1, label="dotted: calling by the true probabilities")
ax.axvline(decision_month - 1.5, color=INK, ls=":", lw=1), ax.yaxis.set_major_formatter(pct_axis), ax.set_ylabel(
    "leavers who had been called"
), ax.set_ylim(0, 0.6)
ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0)), ax.tick_params(axis="x", labelsize=7.5)
plt.show()
last_month = MONTHS[-1]
called_last = np.zeros(sim.BATCH, bool)
called_last[top(scores_of(v2, last_month))] = True
band_last, left_last = np.digitize(year.clean[last_month]["age"], [30, 60]), year.outcome[last_month] == 1
low_band, high_band = int(reach.iloc[-1].to_numpy().argmin()), int(reach.iloc[-1].to_numpy().argmax())
age_test = fairness.two_proportions(
    int(called_last[(band_last == high_band) & left_last].sum()),
    int(((band_last == high_band) & left_last).sum()),
    int(called_last[(band_last == low_band) & left_last].sum()),
    int(((band_last == low_band) & left_last).sum()),
)
gap_model, gap_truth = reach.max(axis=1) - reach.min(axis=1), reach_truth.max(axis=1) - reach_truth.min(axis=1)
shutil.copytree(WORK / "registry", WORK / "drill")
drill = Registry(WORK / "drill")
started = time.perf_counter()
drill.transition(version_1, "Production", "2027-11-15", "on-call engineer", "rollback drill")
back = fastpath.compile_pipeline(drill.load(drill.version_in("Production")))
rollback_ms = 1000 * (time.perf_counter() - started)
rollback_same = (
    abs(back.score(january[0]) - fast_v1.score(january[0])) < 1e-12
    and drill.versions().loc[version_2, "stage"] == "Archived"
)
card = pd.DataFrame(
    [
        (
            "Model",
            f"churn score, version {registry.version_in('Production')} in production (logistic regression on {len(FEATURES)} columns)",
        ),
        (
            "Owner / approver",
            "retention analytics / head of retention; every promotion is in the registry history with a name and a reason",
        ),
        (
            "Use",
            f"rank the {sim.BATCH:,} customers who come up for renewal each month; the desk calls the top {pct(sim.CONTACT_SHARE, 0)}",
        ),
        ("Not for", "pricing, refusing service, or any decision about one customer without a person in between"),
        (
            "Trained on",
            f"version 1: ML-01's customers (data {registry.lineage(version_1)['data']}); version 2: August 2027 (data {registry.lineage(version_2)['data']}); code {code_print}",
        ),
        (
            "Released if",
            f"11 behaviour tests pass; AUC at least {pipeline.FLOOR_AUC}; ECE at most {pipeline.CEILING_ECE}; beats the model in production on customers kept aside",
        ),
        (
            "Watched",
            f"inputs monthly (CSI above {drift.ALARM} names a column); outcomes when complete (gap above {100 * GAP_ALARM:.0f} points retrains); contract and detector on every request",
        ),
        ("Fairness", f"leavers called, by age band, every month; widest gap this year {100 * gap_model.max():.1f} points"),
        ("Going back", f"one registry move; drilled: {rollback_ms:.0f} ms to serve the previous version again"),
        (
            "Known limits",
            "outcomes arrive 30 days late, so a change in what makes customers leave is seen two months after it starts; all figures are from a simulated year",
        ),
    ],
    columns=["Model card", ""],
)
display(card.style.hide(axis="index"))
explain(
    "Model governance: the audit trail, fairness in production, and the way back",
    why="Governance is the answer to 'who decided that, on what evidence, and how do we undo it'. It is made of ordinary things: a registry that "
    "records every promotion with a name and a reason, a model card that says what the model is for and what it is not for, a check that it does "
    "not serve some customers worse than others, repeated in production because fairness can drift like anything else, and a rehearsed way back to "
    "the previous version.",
    good="Any model that ever answered a customer can be named, with its data, its approver and its reason. Fairness is measured every month. "
    "Going back takes seconds and has been tried.",
    bad="The only record is a chat message saying 'new model is live'.",
    here=f"The table at the top is the registry's history: {len(registry.history())} moves in thirteen months, each with a date, a name and a reason. "
    f"Fairness: of the customers who cancelled, the share the desk had called differs by age. The widest gap between bands was "
    f"{100 * gap_model.max():.1f} points (in {gap_model.idxmax()}); calling by the true probabilities, which only the simulator has, would have left a "
    f"gap of {100 * gap_truth[gap_model.idxmax()]:.1f} points that month, so "
    f"{'the gap is mostly in who is likely to leave, not in the model' if gap_truth[gap_model.idxmax()] > 0.6 * gap_model.max() else 'the model adds to a gap that is smaller in the truth'}. "
    f"In {NAME[last_month]}, with version 2, it is {100 * gap_model.iloc[-1]:.1f} points between '{band_names[high_band]}' and '{band_names[low_band]}' "
    f"(two-proportion test p {stats.fmt_p(age_test.p)}, Cohen's h {age_test.effect:.2f}, {age_test.effect_size}): "
    f"{'not a difference one could tell from chance' if age_test.p > 0.05 else 'a real difference, to be explained before the next release'}. "
    f"The rollback drill, on a copy of the registry, put version {version_1} back in production and served it again in {rollback_ms:.0f} ms"
    f"{', with the same answers as before' if rollback_same else ', BUT the answers differ'}.",
    plain="For every model that ever ran: who approved it, why, whom it served well or badly, and how to go back.",
    topics=["model governance"],
)

# %% [markdown]
# ## 14 · Glossary: every term, by what it did here

# %%
chapter("14 · Glossary")
cover("applied glossary")
glossary = pd.DataFrame(
    [
        {"Term": english, "What it did in this project": meaning, "Chapter": covered().get(english, "NOT DEMONSTRATED")}
        for _, english, meaning in TOPICS
    ]
)
guide(glossary, topics=["applied glossary"])
not_shown = [english for _, english, _ in TOPICS if english not in covered()]
assert not not_shown, not_shown

# %% [markdown]
# ## 15 · Decisions

# %%
chapter("15 · Decisions")
decisions = [
    f"**Keep the logistic model, release it through the pipeline, and treat the registry as the only source of what is in production.** It reproduces "
    f"ML-01's published figures exactly, 11 behaviour tests pass, and the release steps that ran here take {pipeline_seconds:.0f} seconds.",
    f"**Retrain when outcomes disagree with predictions by more than {100 * GAP_ALARM:.0f} points, on the months since the alarm only.** Over the simulated "
    f"year this rule fired once and netted {usd(year_table.loc[adopted, 'against never retraining'])} more than never retraining; retraining every month "
    f"netted {usd(year_table.loc['every month', 'against never retraining'])} more, with {int(year_table.loc['every month', 'retrainings'])} reviews.",
    f"**Do not retrain on an input alarm alone.** The largest stability index of the year was for the device column (CSI {moved.iloc[0]:.2f}), which "
    f"carries no weight in the model. An input alarm starts an investigation, not a retraining.",
    f"**Watch calibration and money, not only AUC.** Through the competitor's launch the AUC stayed at {auc_after:.3f} while the calls fell from "
    f"{pct(share_of_ceiling(before_m), 0)} to {pct(share_of_ceiling(after_m), 0)} of what perfect knowledge would earn.",
    f"**Shorten the wait for outcomes.** Nothing could be known before {known_on[DRIFT_MONTH]}; those two months cost about {usd(delay_cost)}. "
    "An early signal (cancellation-page visits, partial outcomes at 15 days) is worth more than any improvement to the model.",
    f"**Keep the contract and the detector in front of the model.** In May they stopped {pct(stopped[bug].mean(), 0)} of the faulty requests; the range "
    f"check alone stopped {pct(refused[bug].mean(), 0)}.",
    f"**Serve the monthly list in batch; keep the real-time service only for the cancellation screen.** A prediction costs "
    f"{per_prediction['real time'] / per_prediction['batch']:,.0f} times less in batch, and the service is idle almost all the time.",
    f"**Promote a challenger only through the gate, and a more complex one only with proof.** Gradient boosting's advantage on held-out customers was "
    f"{usd(advantage(judged['challenger (gradient boosting)'], judged['challenger (logistic)'], judge_value))} with an interval that "
    f"{'excludes' if go_complex else 'includes'} zero; re-examine it at the next retraining, with more customers.",
    "**Before this goes anywhere real: run the five tools that are only shown here.** MLflow, Feast, FastAPI, Docker and GitHub Actions appear as files "
    "that were not executed. A team adopting this design should expect to debug those files; the ideas behind them ran.",
]
for line_ in decisions:
    say("- " + line_)


# %% [markdown]
# ## Tests run
#
# The notebook checks itself. If any of these fails, the page is not built.

# %%
chapter("Tests run")


def figures() -> dict[str, tuple[str, ...]]:
    """The figures the summary quotes, recomputed from the objects above. Timings are left out: they depend on the machine."""
    return {
        "model": (f"{card_v1['ROC AUC']:.4f}", pct(card_v1["leavers in top 10%"])),
        "store": (f"{store_table.iloc[1, 0]:.3f}", f"{store_table.iloc[1, 1]:.3f}", f"{store_table.iloc[0, 1]:.3f}"),
        "inputs": (
            f"{moved.iloc[0]:.2f}",
            f"{psi_score.iloc[-1]:.3f}",
            pct(refused[bug].mean(), 0),
            pct(stopped[bug].mean(), 0),
        ),
        "outcomes": (
            f"{auc_before:.3f}",
            f"{auc_after:.3f}",
            f"{100 * gap_after:.1f}",
            pct(share_of_ceiling(before_m), 0),
            pct(share_of_ceiling(after_m), 0),
        ),
        "retraining": (
            usd(year_table.loc[baseline_rule, "net of the year"]),
            usd(year_table.loc[adopted, "net of the year"]),
            usd(year_table.loc[adopted, "against never retraining"]),
            usd(year_table.loc["every month", "against never retraining"]),
            usd(delay_cost),
            usd(window_table.iloc[1, 1]),
            usd(window_table.iloc[3, 1]),
        ),
        "gate": (
            usd(advantage(judged["challenger (logistic)"], judged["version 1"], judge_value)),
            usd(gate_low),
            usd(gate_high),
        ),
        "money": (
            usd(rule_net),
            usd(calls_model),
            usd(saved_vs_rule),
            usd(net_benefit),
            usd(fixed_costs),
            pct(availability, 3),
        ),
    }


def test_the_year_is_reproducible():
    assert (
        same_seed
        and other_seed
        and SEED == 20270104
        and len(year.batches) == 12
        and all(len(b) == sim.BATCH for b in year.batches.values())
    )


def test_no_month_carries_the_leaked_column_or_the_outcome():
    assert (
        all(p1.LEAK not in b.columns and "churned" not in b.columns for b in year.batches.values())
        and p1.LEAK not in FEATURES
    )


def test_the_released_model_is_the_one_ml01_published():
    assert all(abs(card_v1[k] - v) < 5e-4 for k, v in ML01_PUBLISHED.items()) and same_model < 1e-12


def test_every_file_format_gives_the_same_answers_and_pickle_runs_code():
    assert format_table.iloc[0, -1] == 0 and format_table.iloc[1, -1] == 0 and format_table.iloc[2, -1] < 1e-5 and LOADED


def test_the_registry_knows_what_is_in_production_and_why():
    history = registry.history()
    assert registry.version_in("Production") == (version_2 if promote else version_1)
    assert registry.versions().loc[version_1, "stage"] == ("Archived" if promote else "Production")
    assert (
        (history["by"].str.len() > 0).all()
        and (history["why"].str.len() > 0).all()
        and registry.lineage(version_1)["data"] == data_print
    )


def test_the_point_in_time_join_does_not_see_the_future():
    assert np.allclose(as_of["hours_watched_30d"], march["hours_watched_30d"]) and skew == 0
    assert store_table.iloc[1, 0] > store_table.iloc[0, 0] + 0.05 and store_table.iloc[1, 1] < store_table.iloc[0, 1] - 0.02


def test_the_compiled_scorer_is_the_same_model():
    sample = year.batches[5].head(2000)
    assert sample[FEATURES].isna().any(axis=1).sum() > 500
    assert (
        np.abs(np.array([fast_v1.score(r) for r in records(sample)]) - v1.predict_proba(sample[FEATURES])[:, 1]).max()
        < 1e-9
    )


def test_the_service_answered_and_the_contract_only_refuses_the_fault():
    assert [a.status_code for a in answers] == [200, 422, 422, 422, 422] and same_answer < 1e-5
    assert refused[~bug].sum() == 0 and 0.5 < refused[bug].mean() < 0.9 and stopped[bug].mean() > refused[bug].mean()


def test_the_release_steps_ran_and_the_gate_refuses_a_bad_candidate():
    assert (
        (ran["status"] == "passed").all()
        and len(ran) == 3
        and staged == 1
        and not bad_gate["passed"]
        and "11 passed" in pytest_line
    )


def test_what_is_shown_not_run_is_at_least_valid_and_was_not_imported():
    import ast

    for name in ("app_fastapi.py", "tracking_mlflow.py", "feature_repo.py"):
        ast.parse((PROJECT / "deploy" / name).read_text())
    assert set(workflow["jobs"]) == {"test-train-gate", "build-and-stage", "promote"} and (
        PROJECT / "deploy" / "Dockerfile"
    ).read_text().startswith("#")
    assert not {"fastapi", "mlflow", "feast", "docker"} & set(sys.modules)


def test_the_concept_drift_is_invisible_in_the_inputs_and_plain_in_the_outcomes():
    assert input_change < 0.01 and gap_before < GAP_ALARM < gap_after and abs(auc_after - auc_before) < 0.02
    assert loudest == "device_main" and abs(importance[loudest]) < 0.002 and len(flipped) == 1


def test_no_rule_uses_outcomes_it_could_not_have_had():
    first = lived[adopted]["retrained on"][lived[adopted]["retrained on"] != ""]
    assert list(first.index) == [NAME[DRIFT_MONTH + 2]] and first.iloc[0] == NAME[DRIFT_MONTH]
    assert all(lived["every month"]["retrained on"].iloc[m - 1].split(", ")[-1] == NAME[m - 2] for m in MONTHS if m >= 3)


def test_the_adopted_rule_beats_the_baseline_and_stays_under_perfect_knowledge():
    assert (
        best_rule == adopted
        and year_table.loc[adopted, "against never retraining"] > 10_000
        and calls_model < sum(ceiling_net.values())
    )
    assert gate_low > 0 and promote and occam_low < 0 < occam_high and not go_complex


def test_the_money_adds_up():
    assert abs(net_benefit - (calls_model - fault_cost - infrastructure_year - retraining_cost - downtime_cost)) < 1e-6
    assert abs(saved_vs_rule - (calls_model - rule_net)) < 1e-6 and 0.99 < availability < 1 and rollback_same


def test_every_topic_is_demonstrated():
    assert (
        len(TOPICS) == 45 and not [english for _, english, _ in TOPICS if english not in covered()] and len(glossary) == 45
    )


def test_the_summary_quotes_what_the_code_produces():
    assert figures() == PINS


# %%
PINS = {
    "model": ("0.8107", "58.2%"),
    "store": ("0.993", "0.774", "0.825"),
    "inputs": ("0.27", "0.057", "68%", "81%"),
    "outcomes": ("0.822", "0.826", "5.5", "93%", "67%"),
    "retraining": ("$165,310", "$184,219", "$18,909", "$10,829", "$12,746", "$58,635", "$75,949"),
    "gate": ("$2,152", "$1,499", "$3,018"),
    "money": ("-$144,464", "$184,429", "$328,893", "$180,720", "$3,709", "99.955%"),
}  # the figures quoted in the summary at the top; the last test fails if the code no longer produces them
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no", "-W", "ignore::pytest.PytestAssertRewriteWarning")
assert exit_code == 0, "a test failed: the page must not be built"


# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
records_of = lambda frame: json.loads(frame.reset_index().to_json(orient="records"))  # noqa: E731
round_list = lambda values, nd=4: [None if pd.isna(v) else round(float(v), nd) for v in values]  # noqa: E731
results = {
    "seed": SEED,
    "data": {
        "batch": sim.BATCH,
        "calls": K,
        "months": [NAME[m] for m in MONTHS],
        "drift_month": NAME[DRIFT_MONTH],
        "decision_month": NAME[decision_month],
        "known_on": known_on[DRIFT_MONTH],
        "monthly": records_of(monthly),
        "requests": yearly_requests,
        "bug_requests": int(bug.sum()),
    },
    "model": {
        "published": ML01_PUBLISHED,
        "rebuilt": {k: card_v1[k] for k in ML01_PUBLISHED},
        "rule_hit": float(y_test[rule_test].mean()),
        "features": len(FEATURES),
        "formats": records_of(format_table),
        "validation": {
            "logistic": float(runs_table.loc[run_v1, "ROC AUC"]),
            "boosting": float(runs_table.loc[run_gbm, "ROC AUC"]),
        },
    },
    "store": {"table": records_of(store_table), "online_us": online_us, "offline_ms": offline_ms, "skew": int(skew)},
    "serving": {
        "speed": records_of(speed),
        "gain_ms": float(gain.mean()),
        "t": float(paired.statistic),
        "p": float(paired.pvalue),
        "service_per_second": service_per_second,
        "batch_per_second": batch_per_second,
        "per_prediction": per_prediction,
        "statuses": [a.status_code for a in answers],
    },
    "release": {
        "steps": records_of(steps[["job", "step", "status", "seconds"]]),
        "seconds": pipeline_seconds,
        "tests": len(check_names),
        "bad_auc": float(bad_registry.runs()["ROC AUC"].iloc[-1]),
        "shown_not_run": ["MLflow", "Feast", "FastAPI", "Docker", "GitHub Actions"],
    },
    "inputs": {
        "csi": {c: round_list(csi_table.loc[c]) for c in shown_columns},
        "psi_score": round_list(psi_score),
        "max_csi": round_list(csi_table.max()),
        "loudest": loudest,
        "loudest_csi": float(moved.iloc[0]),
        "loudest_rank": weight_rank,
        "first_alarm": first_alarm,
        "significant": significant,
        "sizeable": sizeable,
        "columns": len(drift_tests),
        "eta_squared": float(eta_squared),
        "importance": {c: float(importance[c]) for c in shown_columns},
        "bug": {
            "contract": float(refused[bug].mean()),
            "forest": float(unlike[bug & ~refused].mean()),
            "both": float(stopped[bug].mean()),
            "false_flags": float(false_flags),
            "may": may_net,
            "daily": records_of(daily),
        },
    },
    "outcomes": {
        "table": records_of(outcomes.drop(columns="outcomes complete on").astype(float)),
        "auc_truth": [float(roc_auc_score(year.outcome[m], year.truth[m]["p_now"])) for m in MONTHS],
        "auc_before": auc_before,
        "auc_after": auc_after,
        "gap_after": gap_after,
        "alarm": GAP_ALARM,
        "share_before": share_of_ceiling(before_m),
        "share_after": share_of_ceiling(after_m),
        "risk": records_of(risk_frame.drop(columns="intervals overlap")),
    },
    "retraining": {
        "year": records_of(year_table.drop(columns="first retraining").astype(float)),
        "first": year_table["first retraining"].to_dict(),
        "monthly": {name: round_list(log["net"], 0) for name, log in lived.items()},
        "ceiling": [ceiling_net[m] for m in MONTHS],
        "windows": records_of(window_table),
        "delay_cost": delay_cost,
        "sweep": alarm_sweep,
        "wait_sweep": wait_sweep,
        "retrain_cost": RETRAIN_COST,
        "adopted": adopted,
        "gate": {
            "table": records_of(gate_table),
            "advantage": advantage(judged["challenger (logistic)"], judged["version 1"], judge_value),
            "low": gate_low,
            "high": gate_high,
            "customers": int(holdout.sum()),
            "calls": k_judge,
            "boosting": advantage(judged["challenger (gradient boosting)"], judged["challenger (logistic)"], judge_value),
            "boosting_low": occam_low,
            "boosting_high": occam_high,
            "boosting_later": later_gain,
        },
        "bandit": records_of(bandit_table),
        "rates": rates.tolist(),
    },
    "money": {
        "ledger": ledger.to_dict(),
        "net_benefit": net_benefit,
        "saved_vs_rule": saved_vs_rule,
        "fixed_costs": fixed_costs,
        "infrastructure": infrastructure,
        "sensitivity": records_of(sensitivity),
        "availability": availability,
        "minutes_down": minutes_down,
        "budget_used": minutes_down / budget_minutes,
        "failure_rate": float(failure_rate),
        "slo": COST["slo_availability"],
        "failed_daily": {
            "day": [f"{d:%Y-%m-%d}" for d in ops["day"]],
            "share": round_list(ops["failed"] / ops["requests"], 5),
        },
    },
    "governance": {
        "history": records_of(registry.history()),
        "reach": records_of(reach),
        "reach_truth": records_of(reach_truth),
        "widest_gap": float(gap_model.max()),
        "widest_month": gap_model.idxmax(),
        "last_gap": float(gap_model.iloc[-1]),
        "rollback_ms": rollback_ms,
        "paradigms": records_of(paradigms.set_index("Project")),
    },
    "decisions": decisions,
    "pins": figures(),
    "tests_run": 16,
    "covered": covered(),
    "where_topics": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {
        name: version(name)
        for name in (
            "numpy",
            "pandas",
            "scikit-learn",
            "lightgbm",
            "duckdb",
            "starlette",
            "uvicorn",
            "pydantic",
            "onnxruntime",
            "pyyaml",
        )
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml12_mlops.results.json").write_text(json.dumps(results, indent=1, default=float))
shutil.rmtree(WORK)  # the registry, the saved models and the drill copy were only needed while the notebook ran
print(f"{len(results['covered'])} topics demonstrated · ran in {results['seconds']} s")
