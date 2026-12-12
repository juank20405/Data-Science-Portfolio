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
# # Voice of the customer: what customers complain about, and can a machine answer their questions?
#
# **Question.** An appliance retailer receives about 35,000 reviews and 31,000 support tickets in two years. Its
# customer experience team reads a couple of hundred a month and watches three numbers: the average star rating, a
# quarterly survey, and the category an agent picks for each ticket. Two things are asked of the texts. What do
# customers complain about, which of those problems should be fixed first, and how early can a problem be seen?
# And can the routine questions about the rules (how long do I have to return it, what does installation cost) be
# answered by a machine without making things up?
#
# **How this notebook is written.** It is a story in the order a project is actually done (CRISP-DM). Every step is
# followed by a short card that answers the same questions:
#
# - **Why:** what the step is for.
# - **Good / Bad:** what a good and a bad result look like, in general.
# - **Here:** what came out in this project and what it means.
# - **In plain words:** the same thing without jargon.
#
# Chapters 3 to 5 look at the data before any model: the texts and their flaws, the three customer indicators, and
# how far two people agree when they label the same review. Chapters 6 to 8 build the classical pipeline, from
# cutting text into words to a classifier per topic and to word vectors. Chapters 9 to 12 are about meaning without
# labels: topics, named things, what a small Transformer learns from unlabelled text, and search by meaning.
# Chapters 13 and 14 put a language model to work, as a labeller and as an assistant that answers from the
# rulebook. **No language model is run in those two chapters:** its answers come from a simulated model with stated
# error rates (`data_gen/responder.py`), and what is real is everything around it: the prompts, the retrieval, the
# parsing and the metrics, which can then be checked against rates that are known. Chapter 15 turns everything into
# money and chapter 16 is the rollout plan. The last chapters are a glossary of all 64 terms, defined by what they
# did here, and the decisions.
#
# All data is simulated. The simulator is part of the project: it plays two years of orders and writes every review
# and ticket from what happened to the order, so what each text is about is known exactly. Nothing comes from an
# employer or a client, and no real review was used.

# %% tags=["setup"]
import copy
import json
import platform
import re
import sys
import time
import warnings
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from scipy import stats as st
from sklearn.decomposition import NMF, LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, normalized_mutual_info_score
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

sys.path.insert(0, str(Path("..") / "ml"))  # the shared kit (mlkit) and this project's modules (p07_voice)
from mlkit import compare, groups, nlp, stats, story  # noqa: E402
from mlkit import tinyformer as tiny  # noqa: E402
from mlkit import wordvec as wv  # noqa: E402
from mlkit.story import chapter, cover, covered, explain, guide, say, show_source  # noqa: E402
from p07_voice.data_gen import lexicon as lex  # noqa: E402
from p07_voice.data_gen import responder  # noqa: E402
from p07_voice.data_gen import simulate as sim  # noqa: E402
from p07_voice.data_gen import textgen  # noqa: E402
from p07_voice.src import entities as ent  # noqa: E402
from p07_voice.src import llm, rag, semi, voice  # noqa: E402
from p07_voice.src import text as tx  # noqa: E402
from p07_voice.topics import MEANING, TOPICS  # noqa: E402

warnings.filterwarnings("ignore")
ipytest.autoconfig()
torch.set_num_threads(2)
pd.set_option(
    "display.width", 170, "display.max_columns", 30, "display.max_colwidth", 110, "display.float_format", "{:,.3f}".format
)
T0 = time.time()
SEED = sim.SEED
BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK = "C0", "C1", "C2", "C3", "C4", "C5", "#0f1b2a"
usd = lambda v: ("-$" if v < 0 else "$") + f"{abs(v):,.0f}"  # noqa: E731
pct = lambda v, nd=1: f"{100 * v:.{nd}f}%"  # noqa: E731
pct_axis = lambda v, _: f"{v:.0%}"  # noqa: E731
ASPECTS, NAMES, SENTIMENTS = sim.ASPECTS, lex.ASPECT_NAMES, sim.SENTIMENTS
LEARN_END, EXAM_START = pd.Timestamp("2025-12-31"), pd.Timestamp(
    "2026-07-01"
)  # learn from 2025, choose on the first half of 2026, examine on the second

world = sim.simulate()  # the company's exports, and the truth behind them
hidden = world.truth  # what only the simulator knows; never used to build anything, only to score

# %% [markdown]
# ## 1 · Executive summary
#
# - **The decision.** Watch complaints every week: first with a control chart on the categories the agents already
#   file, then with two simple classifiers that read every review. Rank complaints by what they cost. Keep the
#   question-answering assistant behind the agents for now.
# - **The data.** An invented appliance retailer: **34,971** reviews and **30,686** support tickets in two years, 200
#   policy pages and three surveys, from a documented simulator. **2,969** reviews were labelled by two annotators,
#   who agree at kappa **0.80**. Spam, duplicates, Spanish, typos and contact details are planted and repaired.
# - **Reading reviews.** On the second half of 2026, opened once, a logistic regression on word counts reads sentiment
#   at macro F1 **0.872** (the stars: **0.551**) and the eight complaints at **0.811** (a keyword list: **0.461**).
#   Rules find products, cities, dates and order numbers at **0.981**.
# - **Who notices first.** Three problems were planted in 2026. Late deliveries in the South from 1 March: the agents'
#   ticket categories rang on **23 Mar 2026**, the model reading reviews on **6 Apr 2026**, the quarterly NPS on **15
#   Jul 2026**. The change of refund policy: only the model rang, on **5 Oct 2026**. A dishwasher that fails: the
#   monthly scan of products flagged it on **1 Aug 2026**, a month before it stopped being sold.
# - **In money.** The courier problem cost about **$7,140** a week. Seeing it with a plain control chart instead of
#   the survey was worth about **$58,138**, and needed no model. What only the reading model adds is the dishwasher,
#   about **$20,727**, against **$3,000** of labelling. Complaints priced with finance's list rank like the true cost
#   (**0.98**); counted complaints do not (**0.48**).
# - **Tried and not adopted, each with its number.** Word vectors trained on the retailer's texts (**0.70**), self-
#   training on 13,000 unlabelled reviews (**-0.003**), a small Transformer with masked pre-training (**0.80**), a CRF
#   for entities (**0.972**, against **0.980** for rules), topic models as more than a way to explore. Search by
#   meaning adds little to keyword search; fused, the right page is among five results for **86.5%** of the questions.
# - **A language model as a labeller.** No language model is run in this project: a stand-in with stated error rates
#   writes the answers, and the notebook checks that its measurements recover those rates. With worked examples and a
#   fixed answer format it agrees with the adjudicated label at kappa **0.82**, and with one annotator at **0.76**
#   where the other annotator reaches **0.84**. A classifier trained only on its labels scores **0.854**. Unfenced,
#   the small profile obeys an instruction hidden in a review **39%** of the time.
# - **An assistant that answers from the rulebook (real search, simulated answers).** Without passages it hallucinates
#   on **45%** of the questions. With five passages from pages in force it is right **79.4%** of the time and
#   hallucinates on **8.0%**. On policy questions as customers typed them it answers **67%** right and **16%** wrong,
#   and nets **-$2,071** a year at the assumed cost of a wrong answer: a service decision, not a saving.
# - **How the project is built.** A simulator of a retailer with its texts, flaws and three planted problems; the
#   customer indicators (NPS, CSAT, CES, resolution time); Cohen's kappa and chi-square before any model; a ladder
#   from Naive Bayes to a small Transformer; topics, entities, search and a vector store; a simulated language model
#   to show how one is measured; an exam opened once, a weekly watch and a model card. **64** topics, each applied,
#   compared and explained; 15 tests run on every build.
#
# The rest of the notebook shows how each of these statements was reached, and what was tried and discarded.

# %% [markdown]
# ## 2 · The business question, and what would count as success
#
# Kettlebrook Home is an invented retailer of household appliances: fridges, washers, dishwashers, ovens, and the
# small things that sit on a counter. It sells online and in fifteen stores, delivers and installs the large
# appliances itself, and has a support team that answers by email, chat and phone.

# %%
chapter("2 · The business question, and what would count as success")
orders, reviews_raw, tickets_raw = world.orders, world.reviews, world.tickets
plan = pd.DataFrame(
    {
        "CRISP-DM phase": [
            "Business understanding",
            "Data understanding",
            "Data preparation",
            "Modelling",
            "Evaluation",
            "Deployment",
        ],
        "Question": [
            "What is decided with the texts, and what is watched today?",
            "What do the exports contain, what is wrong with them, and how good are the labels?",
            "How is a text turned into something a model can count or read, without looking at the future?",
            "Which way of reading text is good enough: word counts, vectors, a Transformer, a language model?",
            "Would the watch have seen a problem earlier, and is the assistant safe to switch on?",
            "What runs each week, what is checked, and what stays with people?",
        ],
        "Chapters": ["2", "3 to 5", "6", "7 to 14", "15", "16"],
    }
)
guide(plan, topics=["CRISP-DM"])
today = pd.DataFrame(
    {
        "What the team watches today (the baseline)": [
            "Average star rating, by month",
            "The category the agent picked for each ticket",
            "Net promoter score, once a quarter",
            "About 200 reviews read by two analysts each month",
        ],
        "What it cannot show": [
            "what the low stars are about",
            f"anything the drop-down does not have; {pct((tickets_raw['category'] == 'other').mean(), 0)} of tickets are filed under 'other'",
            "anything inside the quarter, or the reason for a change",
            f"the other {pct(1 - 200 * 24 / len(reviews_raw), 0)} of the reviews",
        ],
    }
)
guide(today, topics=["baseline"])
explain(
    "What would count as success, decided before looking",
    why="text models are easy to demonstrate and hard to justify: a classifier with a good score that tells the team nothing the stars did not already say is a cost, and an assistant that answers "
    "fluently and wrongly is worse than none. So the comparisons and the limits are written down first.",
    good="a rule that names the measure, what it is compared with and the conditions, before any result exists.",
    bad="choosing the measure after seeing which one flatters the model, or comparing with doing nothing when a sensible, cheap alternative exists.",
    here=f"the baseline is what the team does today (the table above). The benchmark is what a careful analyst would build in an afternoon: a list of words per topic, counted in the reviews with three "
    f"stars or fewer. A classifier of complaints wins if, on reviews of the second half of 2026 labelled by people and kept apart until the end, its macro F1 is higher than the word list's by more than "
    f"chance, and if its weekly count would have shown a planted problem before the star average and the quarterly survey did. The assistant may answer a customer on its own only if it states a wrong "
    f"or unsupported fact in at most 2% of its answers; above that, it drafts for an agent. And when two methods cannot be told apart, the one that is cheaper to run and easier to explain is used.",
    plain="the text model has to beat a simple word list on reviews it has never seen, and has to raise the alarm earlier than the numbers the team already has. The assistant is only allowed to talk to "
    "customers alone if it almost never invents things.",
    topics=["baseline", "benchmark"],
)


# %% [markdown]
# ## 3 · The data: two years of an invented retailer
#
# The company exports what a retailer of this size has: orders with their delivery dates, the reviews customers
# left, the tickets they opened, three surveys, and the labels its own team put on 3,000 reviews. Behind them the
# simulator keeps what no company has: what really happened to every order and what every text is about.

# %%
chapter("3 · The data: two years of an invented retailer")
tables = pd.DataFrame(
    {
        "Export": ["orders", "reviews", "tickets", "labels", "entities", "csat", "nps", "ces", "docs", "questions"],
        "Rows": [
            len(world.orders),
            len(world.reviews),
            len(world.tickets),
            len(world.labels),
            len(world.entities),
            len(world.csat),
            len(world.nps),
            len(world.ces),
            len(world.docs),
            len(world.questions),
        ],
        "What it is": [
            "one row per order: what, where, promised and delivered dates, returns, repairs",
            "stars and free text, written by the customer after the order",
            "first message of a support ticket, the category the agent picked, hours to close it",
            "3,000 reviews read by two annotators: overall sentiment and what the customer complains about",
            "the products, people, places, dates, amounts and order numbers marked in 5,000 texts",
            "satisfaction, 1 to 5, asked three days after delivery",
            "would you recommend us, 0 to 10, asked of a sample each quarter",
            "how easy was it to get this sorted, 1 to 7, asked when a ticket closes",
            "the 200 pages of the rulebook: returns, delivery, installation, warranty, prices",
            "637 questions customers ask about the rules, with the page that answers each",
        ],
    }
)
display(tables.assign(Rows=tables["Rows"].map("{:,}".format)))
peek = np.random.default_rng(SEED).choice(len(world.reviews), size=9, replace=False)
display(world.reviews.iloc[np.sort(peek)][["date", "stars", "text"]].assign(date=lambda d: d["date"].dt.date))
display(
    world.tickets.iloc[np.sort(np.random.default_rng(SEED + 1).choice(len(world.tickets), size=5, replace=False))][
        ["created", "category", "resolution_hours", "text"]
    ].assign(created=lambda d: d["created"].dt.date)
)
variety = hidden["variety"]
explain(
    "A world with a known truth, the same on every run",
    why="a text classifier is normally judged against labels that people wrote, and people disagree. With a simulator, what each text is about is known without error, so the labels themselves can be "
    "audited, and so can anything that is counted from the texts afterwards.",
    good="a seed that fixes everything, texts that are written from what happened to the order (not labels attached to random sentences), and enough variety that a model cannot memorise them.",
    bad="texts so clean and repetitive that any method scores 99%, which says nothing about real reviews.",
    here=f"seed {SEED}. {len(world.orders):,} orders, each of which may arrive late, be installed badly, break, be returned or need a repair. A customer with something to say writes a review "
    f"({pct(world.reviews['order_id'].notna().sum() / len(world.orders))} of orders) or opens a ticket. The words come from a bank of {variety['templates']} sentence patterns with alternatives, "
    f"{variety['complaints'] + variety['praise'] + variety['sarcasm']:,} different sentences before a product, a delay or an amount is filled in; then each customer's typing habits are applied. "
    f"One review in five has a sentence that never names its subject ('Three weeks and still nothing.'), {pct(hidden['reviews']['sarcasm'].mean())} are sarcastic, and "
    f"{pct((hidden['reviews']['n_mentions'] >= 2).mean(), 0)} talk about two or more things. Four problems were planted in the two years (a delivery contractor, a faulty model, a change of rules, "
    f"a website bug); the chapters check which methods see them, and when.",
    plain="the retailer is invented, but it is invented once and written down. Every review exists because something happened to an order, and the simulator remembers what.",
    topics=["seed", "reproducibility"],
)

# %%
reviews, found_reviews = tx.prepare(reviews_raw, "date")
tickets, found_tickets = tx.prepare(tickets_raw, "created")
flaws = hidden["flaws"]
repairs = pd.DataFrame(
    {
        "what was found in the reviews": list(found_reviews),
        "rows": list(found_reviews.values()),
        "what the simulator planted": [
            int((hidden["reviews"]["html"].to_numpy() & reviews_raw["text"].str.contains("<br>|&#39;").to_numpy()).sum()),
            flaws["reviews with no words"],
            flaws["reviews posted twice"],
            flaws["spam reviews"],
            flaws["reviews in Spanish"],
            flaws["reviews with a phone number or an email"],
        ],
        "what is done": [
            "markup and character entities turned back into text",
            "kept for the star average, left out of everything that reads text",
            "the second copy is dropped",
            "left out: they are advertising, not customers",
            "kept, and marked: an English-only model must know it cannot read them",
            "the number or address is replaced by a placeholder before any model sees the text",
        ],
    }
)
display(repairs)
usable = ~(reviews["blank"] | reviews["repeat"] | reviews["spam"]).to_numpy()
example = reviews_raw["text"][reviews_raw["text"].str.contains("&#39;") & reviews_raw["text"].str.contains("<br>")].iloc[0]
say(f"One review as exported, and after repair and masking:\n\n> {example}\n\n> {tx.mask(tx.repair(example))}")
explain(
    "Dirty text, repaired in the open",
    why="free text arrives with whatever the forms and apps did to it, and with whatever people typed. A model trained on it without looking learns the flaws: that a review posted twice is twice as "
    "true, or that a phone number is a topic.",
    good="each flaw is named, counted and handled by a rule that can be read, and the counts can be checked.",
    bad="silently dropping rows, or 'cleaning' so hard that the signal goes too (lower-casing a shouted complaint, deleting the emoji that carried the mood).",
    here=f"{found_reviews['texts with markup or character entities']:,} reviews carried markup from an old version of the mobile app, {found_reviews['the same text posted twice by one customer on one day']:,} "
    f"were posted twice, {found_reviews['texts that look like advertising']:,} are advertising, {found_reviews['texts in Spanish']:,} are in Spanish and "
    f"{found_reviews['texts with a phone number or an email address']:,} contain a phone number or an email address. The rules find {found_reviews['texts that look like advertising'] / flaws['spam reviews']:.0%} of "
    f"the advertising and {found_reviews['texts in Spanish'] / flaws['reviews in Spanish']:.0%} of the Spanish reviews the simulator planted; the ones they miss are too short to tell. "
    f"{usable.sum():,} reviews remain for anything that reads text.",
    plain="the reviews were messy in the ways real ones are; each mess was counted, handled by a visible rule, and checked against what the simulator knows it put in.",
)

# %%
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
share = reviews.loc[~reviews["spam"], "stars"].value_counts(normalize=True).sort_index()
axes[0].bar(share.index, share.to_numpy(), color=BLUE)
for s, v in share.items():
    axes[0].text(s, v + 0.008, f"{v:.0%}", ha="center", fontsize=9)
axes[0].set(title="Stars given in a review", xlabel="stars")
axes[0].yaxis.set_major_formatter(pct_axis)
monthly = pd.DataFrame(
    {
        "reviews": reviews.groupby(reviews["date"].dt.to_period("M")).size(),
        "tickets": tickets.groupby(tickets["created"].dt.to_period("M")).size(),
    }
)
axes[1].plot(monthly.index.to_timestamp(), monthly["reviews"], color=BLUE, lw=2, label="reviews")
axes[1].plot(monthly.index.to_timestamp(), monthly["tickets"], color=ORANGE, lw=2, label="tickets")
axes[1].set(title="Texts received per month", ylim=(0, None))
axes[1].legend(frameon=False)
n_words = reviews.loc[usable, "clean"].map(lambda t: len(tx.words(t)))
axes[2].hist(n_words.clip(upper=60), bins=30, color=BLUE)
axes[2].axvline(n_words.median(), color=INK, lw=1.5)
axes[2].text(n_words.median() + 1, axes[2].get_ylim()[1] * 0.9, f"median {n_words.median():.0f} words", fontsize=9)
axes[2].set(title="Length of a review", xlabel="words")
plt.tight_layout()
plt.show()
vocabulary = Counter(w for t in reviews.loc[usable, "clean"] for w in tx.words(t))
once = sum(1 for c in vocabulary.values() if c == 1)
top_share = sum(c for _, c in vocabulary.most_common(100)) / sum(vocabulary.values())
explain(
    "A first look at the texts",
    why="before choosing a method, three things about the corpus decide a lot: how long the texts are (short texts carry few words to count), how the outcome is spread (an average hides two "
    "humps), and how many different words there are (most of them rare).",
    good="knowing these before modelling, so that surprises in the results can be traced back to the data.",
    bad="treating the star average as a summary when the stars pile up at both ends.",
    here=f"the stars are J-shaped, as on any review site: {share[5]:.0%} give five, {share[1]:.0%} give one, and one star is more common than two. A review has a median of {n_words.median():.0f} words and "
    f"one in four has five or fewer. There are {len(vocabulary):,} different words in the reviews; the 100 most common make up {top_share:.0%} of all the words written and {once / len(vocabulary):.0%} "
    f"of the vocabulary appears exactly once, most of it typing errors. Tickets arrive at about the same rate as reviews.",
    plain="most reviews are a sentence or two, most are either delighted or furious, and a small set of words does almost all the work.",
    topics=["EDA"],
)

# %%
truth_orders = hidden["orders"]
n_bad = (truth_orders[[f"{a}_exp" for a in ASPECTS]] == -1).sum(axis=1).clip(upper=2).to_numpy()
reviewed = world.orders["order_id"].isin(reviews_raw["order_id"].dropna()).to_numpy()
who = (
    pd.DataFrame({"things that went wrong": np.array(["none", "one", "two or more"])[n_bad], "wrote a review": reviewed})
    .groupby("things that went wrong")["wrote a review"]
    .agg(orders="size", review_rate="mean")
)
who["share of orders"] = who["orders"] / who["orders"].sum()
who["share of reviews"] = who["orders"] * who["review_rate"] / (who["orders"] * who["review_rate"]).sum()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].bar(who.index, who["review_rate"], color=[BLUE, ORANGE, ORANGE])
axes[0].set(title="Share of orders that get a review, by what happened")
axes[0].yaxis.set_major_formatter(pct_axis)
x = np.arange(len(who))
axes[1].bar(x - 0.2, who["share of orders"], 0.4, color=GREY, label="among all orders")
axes[1].bar(x + 0.2, who["share of reviews"], 0.4, color=BLUE, label="among the reviews")
axes[1].set_xticks(x, who.index)
axes[1].set(title="Orders by what went wrong")
axes[1].yaxis.set_major_formatter(pct_axis)
axes[1].legend(frameon=False)
plt.tight_layout()
plt.show()
bench = pd.DataFrame(voice.BENCHMARKS, columns=["measure", "outside reference", "source", "link"])
fcr = tickets_raw["first_contact_resolution"].mean()
bench["this company"] = [
    pct(world.reviews["order_id"].notna().sum() / len(world.orders)),
    f"{share[5]:.0%} five stars, {share[1]:.0%} one star, {share[2] + share[3] + share[4]:.0%} in between",
    pct(fcr, 0),
    f"{voice.nps(world.nps['score']):+.0f}",
]
display(bench[["measure", "this company", "outside reference", "source"]])
explain(
    "Who writes is not who buys, and a check against the outside world",
    why="reviews are written by the people who chose to write. If a company reads them as a sample of its customers it will get the size of every problem wrong, even with a perfect classifier. "
    "And an invented company should at least have the numbers of one that could exist.",
    good="knowing how the writers differ from the buyers, and using the texts for what they are good at: what the problems are and when they start, not how many customers have them.",
    bad="reporting 'a third of our customers complain about delivery' from a count of reviews.",
    here=f"{who.loc['none', 'review_rate']:.0%} of the orders where nothing went wrong get a review, against {who.loc['one', 'review_rate']:.0%} when one thing did and {who.loc['two or more', 'review_rate']:.0%} "
    f"when two or more did. So orders with a problem are {1 - who.loc['none', 'share of orders']:.0%} of all orders and {1 - who.loc['none', 'share of reviews']:.0%} of the reviews. The missing "
    f"data here is not an accident that can be filled in: whether a review exists depends on the very thing the review is about. As for the outside world, the company gets a review for about one "
    f"order in ten, its stars pile up at both ends, {fcr:.0%} of its tickets are solved at the first contact and its net promoter score is {voice.nps(world.nps['score']):+.0f}: a retailer a little "
    f"below the published averages, which is the kind that commissions a project like this.",
    plain=f"customers with a problem write {who.loc['one', 'review_rate'] / who.loc['none', 'review_rate']:.1f} times as often as the others. The reviews tell the company what is going wrong and when; they do not tell it how many customers it happens to.",
)

# %%
when = reviews["date"]
period = np.where(
    when <= LEARN_END,
    "learn (2025)",
    np.where(when < EXAM_START, "choose (first half of 2026)", "exam (second half of 2026)"),
)
lab = world.labels.merge(
    reviews.assign(period=period, row=np.arange(len(reviews)))[
        ["review_id", "row", "date", "stars", "text", "clean", "lang", "blank", "repeat", "spam", "period"]
    ],
    on="review_id",
    suffixes=("", "_rule"),
)
lab = lab[~(lab["blank"] | lab["repeat"] | lab["spam"] | lab["spam_rule"])].reset_index(drop=True)
batches = (
    world.labels.merge(reviews[["review_id", "stars"]], on="review_id")
    .groupby("batch")
    .agg(reviews=("stars", "size"), mean_stars=("stars", "mean"), one_or_two_stars=("stars", lambda s: (s <= 2).mean()))
)
batches.loc["all reviews"] = [len(reviews), reviews["stars"].mean(), (reviews["stars"] <= 2).mean()]
display(
    batches.assign(
        reviews=batches["reviews"].map("{:,.0f}".format), one_or_two_stars=batches["one_or_two_stars"].map("{:.0%}".format)
    )
)
split = lab.groupby("period").agg(
    labelled=("review_id", "size"), negative=("sentiment", lambda s: (s == "negative").mean())
)
split["all usable reviews"] = pd.Series(period[usable]).value_counts()
display(
    split.loc[["learn (2025)", "choose (first half of 2026)", "exam (second half of 2026)"]].assign(
        negative=lambda d: d["negative"].map("{:.0%}".format)
    )
)
is_learn, is_choose, is_exam = (
    lab["period"].to_numpy() == p for p in ("learn (2025)", "choose (first half of 2026)", "exam (second half of 2026)")
)
explain(
    "One review in twenty has a label, and not a random one",
    why="labels cost an annotator's time, so companies label what they were already reading: the complaints. A model trained on that sample believes most reviews are complaints. And if labelled "
    "reviews from all dates are shuffled into training and test sets, the model is graded on a past it has already seen.",
    good="training on what was available at the time, choosing settings on a later period, and grading once on a still later one that was labelled at random.",
    bad="a random split across dates; or grading on the complaints queue, where every review is negative and any model looks good.",
    here=f"{len(world.labels):,} reviews were labelled, {len(world.labels) / (len(world.reviews) + len(world.tickets)):.1%} of all the texts. {batches.loc['complaints queue 2025', 'reviews']:,.0f} came from the "
    f"complaints queue of 2025, where {batches.loc['complaints queue 2025', 'one_or_two_stars']:.0%} have one or two stars against {batches.loc['all reviews', 'one_or_two_stars']:.0%} of all reviews; "
    f"the rest were drawn at random. After removing advertising and repeats, {is_learn.sum():,} labelled reviews of 2025 are used to learn, {is_choose.sum()} from the first half of 2026 to choose "
    f"between settings, and {is_exam.sum()} from the second half of 2026 are the exam, opened once per model. The other {usable.sum() - len(lab):,} usable reviews have no label; chapters 9 and 11 use them.",
    plain="the team labelled mostly angry reviews, so the model's idea of 'normal' has to be corrected with a random sample; and it is always tested on months that come after the ones it learnt from.",
)


# %% [markdown]
# ## 4 · What the company already measures: NPS, CSAT, CES and resolution time
#
# Before reading a single review, the numbers the team already has. They say whether customers are happy. They do
# not say why, and one of them arrives four times a year.

# %%
chapter("4 · What the company already measures: NPS, CSAT, CES and resolution time")
nps_q = world.nps.groupby("quarter")["score"].agg(answers="size", NPS=voice.nps)
nps_region = (
    world.nps.assign(area=np.where(world.nps["region"] == "South", "South", "other regions"))
    .groupby(["quarter", "area"])["score"]
    .apply(voice.nps)
    .unstack()
)
nps_everybody = hidden["nps_all"].groupby("quarter")["score"].apply(voice.nps)
csat_m = world.csat.groupby(world.csat["date"].dt.to_period("M"))["score"].apply(voice.csat)
ces_q = (
    world.ces.merge(tickets_raw[["ticket_id", "created"]], on="ticket_id")
    .assign(quarter=lambda d: d["created"].dt.to_period("Q").astype(str))
    .groupby("quarter")["score"]
    .apply(voice.ces)
)
kpis = pd.DataFrame({"NPS (points)": nps_q["NPS"], "survey answers": nps_q["answers"], "CSAT (share of 4 and 5)": world.csat.groupby(world.csat["date"].dt.to_period("Q").astype(str))["score"].apply(voice.csat), "CES (1 to 7)": ces_q,
                     "median hours to resolve": tickets_raw.groupby(tickets_raw["created"].dt.to_period("Q").astype(str))["resolution_hours"].median()})  # fmt: skip
display(
    kpis.assign(
        **{
            "NPS (points)": kpis["NPS (points)"].map("{:+.0f}".format),
            "CSAT (share of 4 and 5)": kpis["CSAT (share of 4 and 5)"].map("{:.0%}".format),
        }
    )
)
quarters = list(nps_q.index)
south_scores = {
    q: world.nps.loc[(world.nps["quarter"] == q) & (world.nps["region"] == "South"), "score"].to_numpy() for q in quarters
}
south_band = np.array([voice.nps_interval(south_scores[q], n_boot=400, seed=SEED) for q in quarters])
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
axes[0].plot(quarters, nps_region["other regions"], color=GREY, marker="o", lw=2, label="other regions")
axes[0].plot(quarters, nps_region["South"], color=ORANGE, marker="o", lw=2, label="South")
axes[0].fill_between(quarters, south_band[:, 0], south_band[:, 1], color=ORANGE, alpha=0.18, lw=0)
axes[0].set(title="Net promoter score by quarter", ylabel="points")
axes[0].tick_params(axis="x", labelrotation=45)
axes[0].legend(frameon=False)
stars_m = (
    reviews[usable]
    .assign(
        area=np.where(
            world.orders.set_index("order_id")["region"].reindex(reviews.loc[usable, "order_id"]).to_numpy() == "South",
            "South",
            "other regions",
        ),
        month=lambda d: d["date"].dt.to_period("M"),
    )
    .groupby(["month", "area"])["stars"]
    .mean()
    .unstack()
)
axes[1].plot(stars_m.index.to_timestamp(), stars_m["other regions"], color=GREY, lw=2, label="other regions")
axes[1].plot(stars_m.index.to_timestamp(), stars_m["South"], color=ORANGE, lw=2, label="South")
axes[1].set(title="Average stars by month (what the team watches)", ylim=(3.0, 4.4))
axes[1].legend(frameon=False)
axes[2].plot(csat_m.index.to_timestamp(), csat_m.to_numpy(), color=BLUE, lw=2)
axes[2].set(title="CSAT by month: share of 4 and 5", ylim=(0.5, 0.8))
axes[2].yaxis.set_major_formatter(pct_axis)
plt.tight_layout()
plt.show()
drop_draws = np.array(
    [
        voice.nps(r.choice(south_scores["2026Q2"], len(south_scores["2026Q2"])))
        - voice.nps(r.choice(south_scores["2026Q1"], len(south_scores["2026Q1"])))
        for r in [np.random.default_rng(SEED)]
        for _ in range(1000)
    ]
)
south_drop = voice.nps(south_scores["2026Q2"]) - voice.nps(south_scores["2026Q1"])
survey_gap = float((nps_q["NPS"] - nps_everybody).mean())
explain(
    "NPS and CSAT: are customers happy?",
    why="NPS asks a sample of customers each quarter whether they would recommend the company (0 to 10) and reports the share of 9s and 10s minus the share of 0s to 6s. CSAT asks every customer "
    "three days after delivery how satisfied they are (1 to 5) and reports the share of 4s and 5s. Both are cheap, comparable over time and across companies, and say nothing about causes.",
    good="a stable or rising score, read with its interval: an NPS from a few hundred answers moves by several points from one sample to the next for no reason.",
    bad="reacting to a two-point change; or forgetting that a number published once a quarter describes, on average, what happened six weeks ago.",
    here=f"the company's NPS was {nps_q['NPS'].iloc[:4].mean():+.0f} through 2025 and {nps_q['NPS'].iloc[-3:].mean():+.0f} in the last three quarters. The fall is in one region: the South went from "
    f"{voice.nps(south_scores['2026Q1']):+.0f} in the first quarter of 2026 to {voice.nps(south_scores['2026Q2']):+.0f} in the second, a change of {south_drop:+.0f} points (95% interval "
    f"{np.percentile(drop_draws, 2.5):+.0f} to {np.percentile(drop_draws, 97.5):+.0f}, about {len(south_scores['2026Q2'])} answers a quarter). That number reached the team in July. The star average "
    f"of the South (middle panel) fell from {stars_m['South'].loc['2025-07':'2026-02'].mean():.2f} to {stars_m['South'].loc['2026-04':'2026-12'].mean():.2f}, mixed with everything else that moves "
    f"stars. CSAT sits at {voice.csat(world.csat['score']):.0%}. Neither says what went wrong in the South. One more thing only the simulator can show: people who answer the NPS survey are not everybody "
    f"who was asked. Unhappy customers answer more, so the published score is {abs(survey_gap):.0f} points {'below' if survey_gap < 0 else 'above'} what all the sampled customers would have said.",
    plain="the surveys say the South became unhappy in the spring of 2026, three months after it started and without a word about the cause. That gap is what the rest of the notebook is about.",
    topics=["NPS", "CSAT"],
)

# %%
by_category = voice.resolution(tickets_raw, "category").sort_values("median hours")
display(
    by_category.assign(
        tickets=by_category["tickets"].map("{:,.0f}".format),
        **{"solved at first contact": by_category["solved at first contact"].map("{:.0%}".format)},
    ).round(1)
)
with_ces = world.ces.merge(
    tickets_raw[["ticket_id", "contacts", "resolution_hours", "first_contact_resolution", "category", "region", "created"]],
    on="ticket_id",
)
ces_by_contacts = (
    with_ces.assign(contacts=with_ces["contacts"].clip(upper=4)).groupby("contacts")["score"].agg(["mean", "size"])
)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
order = by_category.index.tolist()
axes[0].barh(order, by_category["90% within (hours)"], color=GREY, label="90% closed within")
axes[0].barh(order, by_category["median hours"], color=BLUE, label="median")
axes[0].set(title="Hours to resolve a ticket, by the agent's category", xlabel="hours")
axes[0].legend(frameon=False)
axes[1].bar(["one", "two", "three", "four or more"], ces_by_contacts["mean"], color=BLUE)
axes[1].set(
    title="Customer effort score by number of contacts",
    ylabel="1 very hard, 7 very easy",
    ylim=(1, 7),
    xlabel="contacts needed",
)
plt.tight_layout()
plt.show()
log_hours = {c: np.log(g.to_numpy()) for c, g in tickets_raw.groupby("category")["resolution_hours"]}
anova_hours = groups.welch_anova(log_hours)
eta_hours, omega_hours = groups.eta_squared(log_hours)
kw_hours = groups.kruskal_wallis({c: np.exp(v) for c, v in log_hours.items()})
anova_hours.show(
    "Eta squared: how much of the resolution time does the category explain?",
    why="resolution time is the indicator support is managed on. If the kind of problem explains most of it, the way to bring it down is to deal with kinds of problems, not to ask agents to "
    "hurry. A one-way analysis of variance tests whether the categories differ; eta squared says how much of the spread they account for. Hours are skewed, so the test is run on their logarithm, "
    "with Welch's version because the categories do not have the same spread.",
    here=f"Eta squared is {eta_hours:.2f} ({groups.eta_magnitude(eta_hours)}): the category accounts for {eta_hours:.0%} of the variation in log-hours. The rank test that assumes nothing about shapes "
    f"(Kruskal-Wallis) agrees, p {stats.fmt_p(kw_hours.p)}. The median runs from {by_category['median hours'].iloc[0]:.0f} hours for '{by_category.index[0]}' to {by_category['median hours'].iloc[-1]:.0f} for "
    f"'{by_category.index[-1]}'.",
    plain=f"the kind of problem matters (half the '{by_category.index[0]}' tickets close within {by_category['median hours'].iloc[0]:.0f} hours, half the '{by_category.index[-1]}' ones take more than "
    f"{by_category['median hours'].iloc[-1]:.0f}), but it explains only about a tenth of the differences between tickets: most of the spread is inside each kind.",
    topics=["eta squared", "resolution time"],
)
delivery_2026 = tickets_raw[(tickets_raw["category"] == "delivery") & (tickets_raw["created"] >= "2026-03-01")]
south_hours, other_hours = (
    delivery_2026.loc[delivery_2026["region"] == "South", "resolution_hours"].to_numpy(),
    delivery_2026.loc[delivery_2026["region"] != "South", "resolution_hours"].to_numpy(),
)
mw = stats.mann_whitney(south_hours, other_hours)
mw.assumptions = [("tickets are independent", True, "one row per ticket"), ("values can be ranked", True, "hours")]
mw.show(
    "Mann-Whitney and the rank-biserial r: do delivery tickets take longer in the South?",
    why="two groups of durations, both skewed, so the comparison is made on ranks. The rank-biserial r is the effect size that goes with it: take one ticket from each group at random; r is the "
    "chance that the South one took longer minus the chance that it took less.",
    here=f"From March 2026, {len(south_hours):,} delivery tickets from the South took a median of {np.median(south_hours):.0f} hours against {np.median(other_hours):.0f} for {len(other_hours):,} from the "
    f"other regions. In {mw.extra['p_a_greater']:.0%} of the pairs the South ticket is the slower one.",
    plain=f"since the spring of 2026 a delivery problem in the South takes {np.median(south_hours) / np.median(other_hours):.1f} times as long to sort out as anywhere else. The support queue there is backed up.",
    topics=["rank-biserial r"],
)
first, repeat = (
    with_ces.loc[with_ces["first_contact_resolution"], "score"].to_numpy(),
    with_ces.loc[~with_ces["first_contact_resolution"], "score"].to_numpy(),
)
ces_test = stats.two_means(first, repeat, equal_var=False)
ces_test.show(
    "CES and Cohen's d: what a second contact does to effort",
    why="the customer effort score asks, when a ticket closes, how easy it was to get the problem sorted (1 very hard, 7 very easy). It predicts whether the customer comes back better than "
    "satisfaction does, and it is the indicator an assistant that answers at once is meant to move. Cohen's d expresses the difference between two means in units of their spread.",
    here=f"Tickets solved at the first attempt get an effort rating of {first.mean():.2f} on average and the others {repeat.mean():.2f}: a difference of {first.mean() - repeat.mean():.2f} points on a seven-point scale. "
    f"{len(with_ces):,} of {len(tickets_raw):,} tickets have an answer to the survey.",
    plain=f"having to come back a second time costs {first.mean() - repeat.mean():.1f} points of 'easy' out of seven. Whatever answers a question correctly the first time, a person or a machine, is worth having.",
    topics=["CES (customer effort score)", "Cohen's d"],
)


# %% [markdown]
# ## 5 · Two people read the same review
#
# Every score later in this notebook is measured against labels that people wrote. So the first thing to know is
# how far those people agree with each other, and, because the simulator knows, how often they are right.

# %%
chapter("5 · Two people read the same review")
kappa_sentiment = nlp.cohen_kappa(lab["sentiment_a"], lab["sentiment_b"])
kappa_band = nlp.kappa_interval(lab["sentiment_a"].to_numpy(), lab["sentiment_b"].to_numpy(), n_boot=500, seed=SEED)
agreement = pd.DataFrame(
    {
        a: {**nlp.cohen_kappa(lab[f"a_{a}"], lab[f"b_{a}"]), "share of reviews with the label": lab[a].mean()}
        for a in ASPECTS
    }
).T
agreement.index = [NAMES[a] for a in ASPECTS]
crosstab = pd.crosstab(lab["sentiment_a"], lab["sentiment_b"]).reindex(index=SENTIMENTS, columns=SENTIMENTS)
truth_lab = hidden["reviews"].iloc[lab["row"].to_numpy()].reset_index(drop=True)
truth_sentiment = np.array(SENTIMENTS)[truth_lab["sentiment"].to_numpy()]
truth_complaints = (truth_lab[ASPECTS].to_numpy() < 0).astype(int)
right = pd.DataFrame(
    {
        "sentiment: share right": [(lab[c] == truth_sentiment).mean() for c in ("sentiment_a", "sentiment_b", "sentiment")],
        "complaints: macro F1 against the truth": [
            nlp.f1_table(truth_complaints, lab[[f"{p}{a}" for a in ASPECTS]].to_numpy(), ASPECTS).loc["macro average", "F1"]
            for p in ("a_", "b_", "")
        ],
    },
    index=["annotator A", "annotator B", "after a senior settles disagreements"],
)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
im = axes[0].imshow(crosstab.to_numpy(), cmap="Blues")
for i in range(3):
    for j in range(3):
        axes[0].text(
            j,
            i,
            f"{crosstab.iat[i, j]:,}",
            ha="center",
            va="center",
            color="white" if crosstab.iat[i, j] > crosstab.to_numpy().max() / 2 else INK,
        )
axes[0].set_xticks(range(3), SENTIMENTS)
axes[0].set_yticks(range(3), SENTIMENTS)
axes[0].set(title="Overall sentiment: annotator A (rows) against B (columns)")
axes[0].grid(False)
axes[1].barh(agreement.index[::-1], agreement["kappa"][::-1], color=BLUE)
axes[1].axvline(0.6, color=INK, lw=1, ls="--")
axes[1].text(0.61, -0.45, "substantial from here", fontsize=8)
axes[1].set(title="Cohen's kappa between the two annotators, per complaint", xlim=(0, 1))
plt.tight_layout()
plt.show()
display(right.style.format("{:.3f}"))
worst = agreement["kappa"].idxmin()
explain(
    "Cohen's kappa: agreement beyond chance",
    why="two annotators who both label 80% of reviews 'negative' agree on 68% of them by luck alone. Kappa subtracts that: it is the agreement actually observed minus the agreement chance would "
    "give, as a share of the room chance leaves. It is the yardstick for labels, and later for the language model: a machine cannot be asked to agree with people more than people agree with "
    "each other.",
    good="kappa above 0.6 (substantial) on every label, and a written rule for what happens when the two disagree.",
    bad="reporting raw agreement; or training on one annotator's labels without knowing that the second one would have labelled a fifth of the reviews differently.",
    here=f"on overall sentiment the two agree on {kappa_sentiment['observed']:.0%} of the reviews, where chance would give {kappa_sentiment['expected']:.0%}: kappa {kappa_sentiment['kappa']:.2f} "
    f"({nlp.kappa_size(kappa_sentiment['kappa'])}; 95% interval {kappa_band[0]:.2f} to {kappa_band[1]:.2f}). Most disagreements are between neutral and one of its neighbours: mixed reviews. "
    f"On what the review complains about, kappa goes from {agreement['kappa'].max():.2f} ({agreement['kappa'].idxmax()}) down to {agreement['kappa'].min():.2f} for {worst}, a label only "
    f"{agreement.loc[worst, 'share of reviews with the label']:.0%} of reviews carry and that is easy to take for a return or a product fault. The simulator adds what no annotation project knows: "
    f"annotator A is right about sentiment {right.iloc[0, 0]:.0%} of the time, B {right.iloc[1, 0]:.0%} (B misses sarcasm and second complaints more often), and after a senior settles their "
    f"disagreements the labels are right {right.iloc[2, 0]:.0%} of the time. Those settled labels are the ones every model below learns from and is graded on.",
    plain=f"two careful people disagree on about one review in {1 / (1 - kappa_sentiment['observed']):.0f}, mostly the mixed ones. That is the precision of the ruler; no model can be measured more finely than that.",
    topics=["Cohen's kappa"],
)

# %%
random_lab = lab[
    lab["batch"] != "complaints queue 2025"
]  # the queue was chosen by its stars, so it cannot be used to relate stars to anything
table_stars = pd.DataFrame({NAMES[a]: random_lab.groupby("stars")[a].mean() for a in ASPECTS}).T
chi = {a: stats.chi2_independence(pd.crosstab(random_lab[a], random_lab["stars"])) for a in ASPECTS}
link = pd.DataFrame({"reviews that complain about it": [int(random_lab[a].sum()) for a in ASPECTS], "chi-square": [chi[a].statistic for a in ASPECTS], "p-value": [stats.fmt_p(chi[a].p) for a in ASPECTS],
                     "Cramér's V": [chi[a].effect for a in ASPECTS], "size": [chi[a].effect_size for a in ASPECTS], "smallest expected count": [chi[a].extra["expected"].min() for a in ASPECTS]}, index=[NAMES[a] for a in ASPECTS])  # fmt: skip
fig, ax = plt.subplots(figsize=(9.5, 3.6))
im = ax.imshow(table_stars.to_numpy(), cmap="Oranges", aspect="auto", vmin=0)
for i in range(table_stars.shape[0]):
    for j in range(5):
        ax.text(
            j,
            i,
            f"{table_stars.iat[i, j]:.0%}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if table_stars.iat[i, j] > 0.35 else INK,
        )
ax.set_xticks(range(5), [f"{s} star{'s' if s > 1 else ''}" for s in range(1, 6)])
ax.set_yticks(range(len(ASPECTS)), table_stars.index)
ax.set(title="Share of reviews that complain about each thing, by stars given")
ax.grid(False)
plt.tight_layout()
plt.show()
display(link.style.format({"chi-square": "{:.1f}", "Cramér's V": "{:.2f}", "smallest expected count": "{:.1f}"}))
low_high = pd.crosstab(random_lab["stars"] <= 2, random_lab["delivery"]).reindex(index=[True, False], columns=[1, 0])
odds, odds_lo, odds_hi, risk = stats.odds_ratio(low_high)
v_link = link["Cramér's V"]
strongest, weakest = v_link.idxmax(), v_link.idxmin()
thin = link.index[link["smallest expected count"] < 5].tolist()
related = [NAMES[a] for a in ASPECTS if chi[a].p < 0.05 and chi[a].effect >= 0.1]
unrelated = [NAMES[a] for a in ASPECTS if NAMES[a] not in related]
chi[ASPECTS[int(np.argmax([chi[a].effect for a in ASPECTS]))]].show(
    "Chi-square and Cramér's V: is what a review complains about related to its stars?",
    why="the stars are what the team watches. If each kind of complaint pulls the stars down by a similar amount, the star average hides which problem is growing. The chi-square test asks whether "
    "two categories are related at all; Cramér's V says how strongly, from 0 to 1. Only the 1,600 reviews labelled at random are used: the complaints queue was picked by its stars.",
    here=f"(The card shows the strongest of the eight: {strongest}.) {len(related)} of the eight complaints are related to the stars, with V from {v_link[related].min():.2f} to {v_link.max():.2f} "
    f"({strongest}). "
    + (
        f"{' and '.join(unrelated)} {'is' if len(unrelated) == 1 else 'are'} not, or barely: people who complain about {'it' if len(unrelated) == 1 else 'them'} give much the same "
        f"stars as everybody else, so the stars will never show a problem there. "
        if unrelated
        else ""
    )
    + (
        f"For {', '.join(thin)} some star levels are expected to hold fewer than five complaints, so those p-values are only indicative. "
        if thin
        else ""
    )
    + f"A review with one or two stars complains about delivery {low_high.iat[0, 0] / low_high.iloc[0].sum():.0%} of the time, against {low_high.iat[1, 0] / low_high.iloc[1].sum():.0%} for the others: "
    f"a relative risk of {risk:.1f} and an odds ratio of {odds:.1f} (95% interval {odds_lo:.1f} to {odds_hi:.1f}). The two ratios differ because the complaint is common among low stars; the odds "
    f"ratio always looks more dramatic.",
    plain="low stars go with most kinds of complaint at once, and with some not at all. A falling star average says 'something is wrong' and never 'what'. To know what, somebody, or something, "
    "has to read the words.",
    topics=["Cramér's V", "odds ratio and relative risk"],
)


# %% [markdown]
# ## 6 · Preparing text: from a sentence to something a model can count
#
# A model cannot read. Before anything is learnt, each review has to become numbers, and every choice on the way
# (what counts as the same word, which words are dropped, whether order is kept) throws some information away. This
# chapter makes each choice visible on the same example and then measures which ones matter.

# %%
chapter("6 · Preparing text: from a sentence to something a model can count")
sample = "My  KB-482913 dishwasher was soooo LATE &amp; the cust svc didn&#39;t help!!<br>Not happy. Call me at 555-0137"
steps = pd.DataFrame(
    {
        "step": [
            "as exported",
            "repaired (markup, entities, spaces)",
            "masked (order numbers, phones, emails)",
            "normalised (lower case, long runs cut, shorthand written out)",
        ],
        "text": [sample, tx.repair(sample), tx.mask(tx.repair(sample)), tx.normalise(sample)],
    }
)
display(steps)
raw_vocab = Counter(w for t in reviews.loc[usable, "text"] for w in re.findall(r"\S+", t))
clean_vocab = Counter(w for t in reviews.loc[usable, "clean"] for w in tx.words(t))
explain(
    "Text normalisation: one spelling for the same thing",
    why="a counting model treats 'Late', 'late' and 'LATE!!' as three unrelated things, and an order number as a word seen once. Normalising gives the same thing the same spelling so that the "
    "evidence is pooled, and masking removes what identifies a person before the text goes anywhere.",
    good="fewer distinct words carrying the same information, and nothing personal left in what a model sees or stores.",
    bad="normalising away the signal: here capitals and exclamation marks carry anger, so they are counted separately in chapter 7 instead of being silently erased.",
    here=f"split on spaces, the reviews contain {len(raw_vocab):,} different strings; after repair, masking and normalisation they contain {len(clean_vocab):,} different words. "
    f"{sum(1 for w in raw_vocab if tx.ORDER.search(w))} of the strings were order numbers, each seen once. Nothing is fitted in this step, so it cannot leak anything from the future.",
    plain="the same word written five ways is counted as one word, and phone numbers, emails and order numbers are blanked out before any model sees them.",
    topics=["text normalisation"],
)

# %%
example = tx.normalise(
    "The delivery guys didn't deliver the dishwashers they were delivering, and the installer never installed anything."
)
units = pd.DataFrame({"word": tx.words(example)})
units["stem (Porter)"] = tx.stems(units["word"].tolist())
units["lemma (dictionary form)"] = tx.lemmas(units["word"].tolist())
units["stop word?"] = np.where(
    units["word"].isin(tx.STOP_ALL), np.where(units["word"].isin(tx.STOP), "yes", "yes, but kept: it negates"), ""
)
display(units.T)
learn_texts_all = reviews.loc[usable & (reviews["date"] <= LEARN_END).to_numpy(), "clean"].tolist()
bpe = tiny.train_bpe(learn_texts_all, vocab_size=3000)
typo = "the dishwasher leaked and custmer servce was useless"
say(
    f"The same sentence cut two ways. Words: `{tx.words(typo)}`. Sub-word tokens learnt from the 2025 reviews: `{bpe.encode(typo).tokens}`."
)
words_2025 = {w for t in learn_texts_all for w in tx.words(t)}
later_words = [w for t in reviews.loc[usable & (reviews["date"] >= EXAM_START).to_numpy(), "clean"] for w in tx.words(t)]
unseen = np.mean([w not in words_2025 for w in later_words])
unseen_types = len({w for w in later_words if w not in words_2025}) / len(set(later_words))
pieces_per_word = np.mean([len(bpe.encode(t).ids) for t in learn_texts_all[:3000]]) / np.mean(
    [len(tx.words(t)) for t in learn_texts_all[:3000]]
)
vocab_sizes = {
    "words": len(words_2025),
    "stems": len({s for w in words_2025 for s in tx.stems([w])}),
    "lemmas": len({s for w in words_2025 for s in tx.lemmas([w])}),
    "sub-word tokens": bpe.get_vocab_size(),
}
explain(
    "Tokenisation, stemming and lemmatisation: what is a unit?",
    why="tokenisation decides what the model counts. Whole words are readable but every misspelling is a new word and a word never seen in training is invisible. Stemming chops endings off by "
    "rule ('delivered', 'delivering' and 'delivery' become one unit); lemmatisation looks the word up and returns its dictionary form. Sub-word tokenisation, used by every Transformer, learns "
    "frequent pieces from the corpus so that any string can be written with a fixed vocabulary.",
    good="units that merge what means the same without merging what does not, and a plan for words that were never seen.",
    bad="a lemmatiser that turns \"didn't\" into 'do' and so deletes the negation, which is exactly what happens in the table above; or stems that merge 'installer' with 'installed'.",
    here=f"the 2025 reviews contain {vocab_sizes['words']:,} different words, {vocab_sizes['stems']:,} stems or {vocab_sizes['lemmas']:,} lemmas. In the second half of 2026, {unseen:.1%} of the words written "
    f"(and {unseen_types:.0%} of the distinct ones) had never appeared in 2025: almost all typing errors, plus a few genuinely new ones. A word model throws them away; the sub-word vocabulary of "
    f"{vocab_sizes['sub-word tokens']:,} pieces writes 'custmer' as 'cust' + 'mer' and keeps going. It costs length: a review is {pieces_per_word:.2f} tokens per word. Language models count, "
    f"limit and bill in tokens, not words, which is why the unit has its own name.",
    plain="'word' is a choice. Cutting by whole words is simple and blind to typos; cutting into learnt pieces handles anything but makes texts longer. Chopping endings merges families of words, "
    "sometimes too eagerly.",
    topics=["tokenisation", "tokens", "stemming", "lemmatisation"],
)

# %%
three = ["delivery was late and nobody called", "not late at all, delivery was great", "late late late. still no refund"]
bow = CountVectorizer(tokenizer=tx.words, token_pattern=None).fit(three)
tfidf_demo = TfidfVectorizer(tokenizer=tx.words, token_pattern=None).fit(three)
shown = ["late", "delivery", "not", "refund", "was"]
demo = pd.DataFrame(
    bow.transform(three)[:, [bow.vocabulary_[w] for w in shown]].toarray(),
    columns=[f"count: {w}" for w in shown],
    index=three,
)
demo_tfidf = pd.DataFrame(
    tfidf_demo.transform(three)[:, [tfidf_demo.vocabulary_[w] for w in shown]].toarray().round(2),
    columns=[f"tf-idf: {w}" for w in shown],
    index=three,
)
display(pd.concat([demo, demo_tfidf], axis=1))
counts_all = CountVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2).fit(learn_texts_all)
doc_freq = np.asarray((counts_all.transform(learn_texts_all) > 0).mean(0)).ravel()
vocab_words = np.array(counts_all.get_feature_names_out())
common, telling = vocab_words[np.argsort(-doc_freq)[:12]], [
    w for w in ("refund", "leak", "restocking", "installer", "warranty", "checkout") if w in counts_all.vocabulary_
]
pairs = CountVectorizer(tokenizer=tx.words, token_pattern=None, ngram_range=(2, 2), min_df=5).fit(learn_texts_all)
pair_counts = np.asarray(pairs.transform(learn_texts_all).sum(0)).ravel()
negated = sorted(
    (
        (c, g)
        for g, c in zip(pairs.get_feature_names_out(), pair_counts)
        if g.split()[0] in ("not", "no", "never", "nothing", "can't", "couldn't")
    ),
    reverse=True,
)[:8]
explain(
    "Bag of words, TF-IDF, stop words and n-grams",
    why="a bag of words describes a text by how many times each word occurs, order forgotten. TF-IDF reweights those counts: a word found in every review ('the', 'was') says nothing about this "
    "one, a word found in few says a lot, so each count is multiplied by the logarithm of how rare the word is. Stop-word lists go further and delete the commonest words. N-grams put a little "
    "order back by also counting pairs of consecutive words.",
    good="rare, telling words weigh more; negations survive; frequent pairs such as 'on hold' or 'not happy' are seen as units.",
    bad="the standard stop-word list contains 'not', 'no' and 'never'. Applied as is, 'not late at all' and 'late' become the same review, as rows one and two of the table nearly are.",
    here=f"in the 2025 reviews the commonest words are {', '.join(common[:8])}: each is in more than {np.sort(doc_freq)[-8]:.0%} of reviews and gets almost no weight. "
    f"Words such as {', '.join(telling[:4])} are each in under {max(doc_freq[counts_all.vocabulary_[w]] for w in telling[:4]):.0%} and weigh several times more. The commonest pairs that start with "
    f"a negation are {', '.join(repr(g) for _, g in negated[:5])}: word by word, half of those read as praise. The stop-word list used from here on is the standard one minus "
    f"{len(tx.STOP_ALL) - len(tx.STOP)} negating words.",
    plain="count the words, give rare words more say than common ones, never throw away 'not', and count pairs of words too so that 'not happy' is not read as 'happy'.",
    topics=["bag of words", "TF-IDF", "stop words", "n-grams"],
)

# %%
# The labelled reviews of 2025 came mostly from the complaints queue. Weights put each star level back to its share of all 2025 reviews.
stars_2025 = reviews.loc[usable & (reviews["date"] <= LEARN_END).to_numpy(), "stars"].value_counts(normalize=True)
weight = np.where(
    is_learn, lab["stars"].map(stars_2025 / lab.loc[is_learn, "stars"].value_counts(normalize=True)).to_numpy(), 1.0
)
y_sent, Y_topics = lab["sentiment"].to_numpy(), lab[ASPECTS].to_numpy()
texts = lab["clean"].to_numpy()
macro = lambda truth, said: f1_score(truth, said, average="macro")  # noqa: E731


def sentiment_guess(vectoriser, texts_in=None, weighted=True) -> np.ndarray:
    """What a logistic regression on the given representation, learnt on 2025 only, says about the reviews of the choosing period."""
    source = texts if texts_in is None else texts_in
    X_learn, X_choose = vectoriser.fit_transform(source[is_learn]), vectoriser.transform(source[is_choose])
    return (
        LogisticRegression(C=5, max_iter=3000)
        .fit(X_learn, y_sent[is_learn], sample_weight=weight[is_learn] if weighted else None)
        .predict(X_choose)
    )


stem_all = lambda t: tx.stems(tx.words(t))  # noqa: E731
lemma_all = lambda t: tx.lemmas(tx.words(t))  # noqa: E731
raw_texts = lab["text"].to_numpy()
REFERENCE = "counts of normalised words"
guesses = {
    "counts of raw strings, no cleaning": sentiment_guess(
        CountVectorizer(token_pattern=r"\S+", lowercase=False, min_df=2), raw_texts
    ),
    REFERENCE: sentiment_guess(CountVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2)),
    "... stemmed": sentiment_guess(CountVectorizer(tokenizer=stem_all, token_pattern=None, min_df=2)),
    "... lemmatised": sentiment_guess(CountVectorizer(tokenizer=lemma_all, token_pattern=None, min_df=2)),
    "... standard stop words removed": sentiment_guess(
        CountVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2, stop_words=list(tx.STOP_ALL))
    ),
    "... stop words removed, negations kept": sentiment_guess(
        CountVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2, stop_words=list(tx.STOP))
    ),
    "... with pairs of words": sentiment_guess(
        CountVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2, ngram_range=(1, 2))
    ),
    "... with TF-IDF weights": sentiment_guess(
        TfidfVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2, sublinear_tf=True)
    ),
    "... with pairs and TF-IDF weights": sentiment_guess(
        TfidfVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2, sublinear_tf=True, ngram_range=(1, 2))
    ),
    "... without undoing the complaints-queue bias": sentiment_guess(
        CountVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2), weighted=False
    ),
    "... vocabulary fitted on all dates (a leak)": LogisticRegression(C=5, max_iter=3000)
    .fit(
        (leaky := CountVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2).fit(texts)).transform(texts[is_learn]),
        y_sent[is_learn],
        sample_weight=weight[is_learn],
    )
    .predict(leaky.transform(texts[is_choose])),
}
ablation = pd.DataFrame({"macro F1": {k: macro(y_sent[is_choose], g) for k, g in guesses.items()}})
gaps = {
    k: nlp.paired_bootstrap(macro, y_sent[is_choose], g, guesses[REFERENCE], n_boot=400, seed=SEED)
    for k, g in guesses.items()
    if k != REFERENCE
}
ablation["against the reference"] = pd.Series(
    {k: ablation.loc[k, "macro F1"] - ablation.loc[REFERENCE, "macro F1"] for k in gaps}
)
ablation["low"], ablation["high"] = pd.Series({k: np.percentile(d, 2.5) for k, d in gaps.items()}), pd.Series(
    {k: np.percentile(d, 97.5) for k, d in gaps.items()}
)
others = ablation.drop(index=REFERENCE)
fig, ax = plt.subplots(figsize=(9.5, 4.4))
y_pos = np.arange(len(others))[::-1]
clear = (others["low"] > 0) | (others["high"] < 0)
ax.hlines(y_pos, others["low"], others["high"], color=INK, lw=1.5)
ax.scatter(others["against the reference"], y_pos, s=60, color=[ORANGE if c else BLUE for c in clear], zorder=3)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(y_pos, [k.replace("... ", "") for k in others.index])
ax.set(
    title=f"Sentiment, macro F1 on the first half of 2026, against plain word counts ({ablation.loc[REFERENCE, 'macro F1']:.3f})",
    xlabel="difference in macro F1, with the interval resampling the same reviews gives",
)
plt.tight_layout()
plt.show()
display(ablation.style.format("{:.3f}", na_rep=""))
worse = [k.replace("... ", "") for k in others.index if others.loc[k, "high"] < 0]
better = [k.replace("... ", "") for k in others.index if others.loc[k, "low"] > 0]
noise = float((others["high"] - others["low"]).median() / 2)
step = lambda k: f"{others.loc[k, 'against the reference']:+.3f}"  # noqa: E731
explain(
    "Which choices matter, and two ways of fooling oneself",
    why="each preparation step is a claim that some information is noise. The honest way to check is to hold everything else fixed (the same simple model, the same later period) and change one "
    "step at a time, with an interval on each difference, because the choosing period has only a few hundred labelled reviews. Two things must stay clean while doing it: the vocabulary is learnt "
    "from 2025 only, and the labelled sample is reweighted to look like all reviews.",
    good="choices kept because they score higher on a later period by more than the noise, and left alone when they do not, whatever the textbook says.",
    bad="reading a difference of one point of F1 on 400 reviews as a finding; fitting the vocabulary on all the texts 'because it is only words'; or trusting a score measured on the complaints queue.",
    here=f"the reference is a logistic regression on counts of normalised words: macro F1 {ablation.loc[REFERENCE, 'macro F1']:.3f} on {is_choose.sum()} reviews of the first half of 2026. A difference "
    f"has to exceed about {noise:.2f} either way to stand out from resampling. "
    + (f"Clearly worse: {'; '.join(worse)}. " if worse else "Nothing is clearly worse. ")
    + (f"Clearly better: {'; '.join(better)}. " if better else "Nothing is clearly better than plain counts. ")
    + f"In detail: cleaning the text changes the score by {-others.loc['counts of raw strings, no cleaning', 'against the reference']:+.3f} (its value is elsewhere: half as many distinct strings, and no "
    f"personal data); stemming {step('... stemmed')}, lemmatising {step('... lemmatised')}; removing the standard stop words {step('... standard stop words removed')}, and "
    f"{step('... stop words removed, negations kept')} when the negations are kept; pairs of words {step('... with pairs of words')}, TF-IDF weights {step('... with TF-IDF weights')}, both "
    f"{step('... with pairs and TF-IDF weights')}. Leaving the complaints-queue bias in costs {step('... without undoing the complaints-queue bias')}. Fitting the vocabulary on every date, future "
    f"included, moves the score by {step('... vocabulary fitted on all dates (a leak)')}: small here, and not a number anybody could have had in January 2026. From here on the text is normalised "
    f"and nothing is stemmed, lemmatised or removed; chapter 7 decides between counts, weights and pairs for each model.",
    plain="on reviews this short most preparation tricks move the score by less than its own wobble. "
    + (
        f"The ones that clearly hurt are the textbook ones: {', '.join(worse)}."
        if worse
        else "None of them clearly helps or hurts."
    ),
)


# %% [markdown]
# ## 7 · Classical classifiers: sentiment, and what the customer complains about
#
# Two questions are asked of every review. Is it negative, neutral or positive overall (one answer out of three)?
# And which of eight things does the customer complain about (any number of answers)? The first is a multiclass
# problem, the second a multi-label one. Everything in this chapter is learnt on the 2025 labels and compared on
# the first half of 2026.

# %%
chapter("7 · Classical classifiers: sentiment, and what the customer complains about")
from sklearn.svm import SVC  # noqa: E402

word_counts = lambda **kw: CountVectorizer(tokenizer=tx.words, token_pattern=None, min_df=2, **kw)  # noqa: E731
word_weights = lambda **kw: TfidfVectorizer(
    tokenizer=tx.words, token_pattern=None, min_df=2, sublinear_tf=True, **kw
)  # noqa: E731
families = {
    "multinomial Naive Bayes, word counts": (lambda: word_counts(), lambda a: MultinomialNB(alpha=a), [0.1, 0.3, 1.0]),
    "Bernoulli Naive Bayes, word presence": (
        lambda: word_counts(binary=True),
        lambda a: BernoulliNB(alpha=a),
        [0.1, 0.3, 1.0],
    ),
    "logistic regression, word counts": (
        lambda: word_counts(),
        lambda c: LogisticRegression(C=c, max_iter=3000),
        [1, 5, 25],
    ),
    "logistic regression, counts of words and pairs": (
        lambda: word_counts(ngram_range=(1, 2)),
        lambda c: LogisticRegression(C=c, max_iter=3000),
        [1, 5, 25],
    ),
    "logistic regression, TF-IDF of words and pairs": (
        lambda: word_weights(ngram_range=(1, 2)),
        lambda c: LogisticRegression(C=c, max_iter=3000),
        [5, 25, 100],
    ),
    "linear SVM, one-vs-rest, counts of words and pairs": (
        lambda: word_counts(ngram_range=(1, 2)),
        lambda c: LinearSVC(C=c, loss="hinge", max_iter=50000, random_state=SEED),
        [0.03, 0.1, 0.3],
    ),
    "linear SVM, one-vs-one, counts of words and pairs": (
        lambda: word_counts(ngram_range=(1, 2)),
        lambda c: SVC(C=c, kernel="linear", decision_function_shape="ovo"),
        [0.03, 0.1, 0.3],
    ),
}
STARS = "the stars the customer clicked (baseline)"
fitted, says, setting = {}, {STARS: voice.stars_to_sentiment(lab["stars"].to_numpy())}, {STARS: ""}
for name, (make_vec, make_model, grid) in families.items():
    vec = make_vec()
    X_learn, X_all = vec.fit_transform(texts[is_learn]), vec.transform(texts)
    tried = {
        v: make_model(v).fit(X_learn, y_sent[is_learn], sample_weight=weight[is_learn]) for v in grid
    }  # the strength of the smoothing or of the penalty is chosen on the later period, like everything else
    best_v = max(tried, key=lambda v: macro(y_sent[is_choose], tried[v].predict(X_all[is_choose])))
    fitted[name], says[name], setting[name] = (
        (vec, tried[best_v]),
        tried[best_v].predict(X_all),
        f"{'alpha' if 'Bayes' in name else 'C'} = {best_v}",
    )
weighted_f1 = lambda truth, said: f1_score(truth, said, average="weighted")  # noqa: E731
micro_f1 = lambda truth, said: f1_score(truth, said, average="micro")  # noqa: E731
ladder = pd.DataFrame({name: {"macro F1": macro(y_sent[is_choose], g[is_choose]), "micro F1": micro_f1(y_sent[is_choose], g[is_choose]), "weighted F1": weighted_f1(y_sent[is_choose], g[is_choose]),
                              **{f"F1 {c}": f1_score(y_sent[is_choose], g[is_choose], labels=[c], average="macro") for c in SENTIMENTS}} for name, g in says.items()}).T  # fmt: skip
bands = {
    name: np.percentile(
        [
            macro(y_sent[is_choose][i], g[is_choose][i])
            for i in (
                r.integers(0, is_choose.sum(), is_choose.sum()) for r in [np.random.default_rng(SEED)] for _ in range(400)
            )
        ],
        [2.5, 97.5],
    )
    for name, g in says.items()
}
fig, ax = plt.subplots(figsize=(9.5, 4.0))
order_s = ladder["macro F1"].sort_values().index
ax.barh([n.replace(", counts of words and pairs", ", words and pairs") for n in order_s], ladder.loc[order_s, "macro F1"], color=[GREY if n == STARS else BLUE for n in order_s],
        xerr=[[ladder.loc[n, "macro F1"] - bands[n][0] for n in order_s], [bands[n][1] - ladder.loc[n, "macro F1"] for n in order_s]], ecolor=INK, capsize=3)  # fmt: skip
ax.set(title="Overall sentiment: macro F1 on the first half of 2026", xlim=(0.5, 0.95))
plt.tight_layout()
plt.show()
display(ladder.assign(setting=pd.Series(setting)).style.format({c: "{:.3f}" for c in ladder.columns}))
best_sent = ladder.drop(index=STARS)["macro F1"].idxmax()
nb_m, nb_b, lr_counts = (
    "multinomial Naive Bayes, word counts",
    "Bernoulli Naive Bayes, word presence",
    "logistic regression, word counts",
)
ovr, ovo = "linear SVM, one-vs-rest, counts of words and pairs", "linear SVM, one-vs-one, counts of words and pairs"
duel = lambda a, b: compare.mcnemar(y_sent[is_choose], says[a][is_choose], says[b][is_choose])  # noqa: E731
vec_nb, model_nb = fitted[nb_m]
log_ratio = (
    model_nb.feature_log_prob_[SENTIMENTS.index("negative")] - model_nb.feature_log_prob_[SENTIMENTS.index("positive")]
)
nb_words = np.array(vec_nb.get_feature_names_out())
agree_ovr_ovo = float((says[ovr][is_choose] == says[ovo][is_choose]).mean())
explain(
    "Naive Bayes, logistic regression, and three classes from yes/no models",
    why="Naive Bayes learns, for each class, how often each word appears, and multiplies those frequencies as if words were independent: wrong, and remarkably effective when labels are few. The "
    "multinomial version counts every occurrence; the Bernoulli version only notes whether a word is present, and also counts its absence as evidence. Logistic regression learns one weight per "
    "word jointly, so words that travel together do not get counted twice. A support vector machine is a two-class method: three classes are handled either with one model per class against the "
    "rest (one-vs-rest) or one per pair of classes with a vote (one-vs-one). The stars the customer clicked are the baseline: no model at all.",
    good="a model that beats the stars by more than the error bars, on a later period; when several are tied, the one that is simplest to run and to read.",
    bad="picking the top row of a table whose rows differ by less than their intervals; or reporting accuracy alone when one class is much rarer than the others.",
    here=f"the stars already give a macro F1 of {ladder.loc[STARS, 'macro F1']:.3f}: they are good at negative and positive and poor at neutral (F1 {ladder.loc[STARS, 'F1 neutral']:.2f}), because a "
    f"three-star rating and a mixed text are not the same thing. Multinomial Naive Bayes reaches {ladder.loc[nb_m, 'macro F1']:.3f} and Bernoulli {ladder.loc[nb_b, 'macro F1']:.3f}; the words that "
    f"most push Naive Bayes towards 'negative' are {', '.join(nb_words[np.argsort(-log_ratio)[:6]])}, and towards 'positive' {', '.join(nb_words[np.argsort(log_ratio)[:6]])}. Each model's one setting (how much to smooth, how hard to penalise) was chosen on the same period. Logistic regression on the "
    f"same counts reaches {ladder.loc[lr_counts, 'macro F1']:.3f} (McNemar against multinomial Naive Bayes: p {stats.fmt_p(duel(lr_counts, nb_m)['p'])}). One-vs-rest and one-vs-one give "
    f"{ladder.loc[ovr, 'macro F1']:.3f} and {ladder.loc[ovo, 'macro F1']:.3f} and the same answer for {agree_ovr_ovo:.0%} of reviews: with three classes there are three models either way, and the "
    f"choice does not matter. The best of the table is '{best_sent}' at {ladder.loc[best_sent, 'macro F1']:.3f}; against plain logistic regression on word counts McNemar gives p "
    f"{stats.fmt_p(duel(best_sent, lr_counts)['p']) if best_sent != lr_counts else 'n/a'}. Macro, micro and weighted F1 tell the same story here because the three classes are of similar size; they will not in the next step.",
    plain=f"the stars are a decent guess at whether a review is positive or negative, and a poor one for mixed reviews. Reading the words adds {100 * (ladder.loc[best_sent, 'macro F1'] - ladder.loc[STARS, 'macro F1']):.0f} "
    "points of F1. Among the models that weigh words jointly the differences are small, and the two ways of handling three classes give the same answers.",
    topics=[
        "text classification",
        "sentiment analysis",
        "multinomial Naive Bayes",
        "Bernoulli Naive Bayes",
        "multiclass one-vs-rest (OvR)",
        "multiclass one-vs-one (OvO)",
    ],
)

# %%
keyword_says = voice.keyword_complaints(lab["clean"], lab["stars"].to_numpy(), ASPECTS)
topic_inputs = {
    "logistic regression, word counts": word_counts(),
    "logistic regression, counts of words and pairs": word_counts(ngram_range=(1, 2)),
    "logistic regression, TF-IDF of words and pairs": word_weights(ngram_range=(1, 2)),
}
topic_fitted, topic_says, topic_scores = {}, {"keyword list on low-star reviews (benchmark)": keyword_says}, {}
macro_topics = lambda truth, said: f1_score(truth, said, average="macro", zero_division=0)  # noqa: E731
topic_setting = {}
for name, vec in topic_inputs.items():
    X_learn, X_all = vec.fit_transform(texts[is_learn]), vec.transform(texts)
    tried = {}
    for c in (
        1,
        5,
        25,
        100,
    ):  # one yes/no model per complaint; 'balanced' makes a missed complaint cost as much as a false alarm however rare the complaint is
        per_label = [
            LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(X_learn, Y_topics[is_learn, j])
            for j in range(len(ASPECTS))
        ]
        tried[c] = (per_label, np.column_stack([m.predict_proba(X_all)[:, 1] for m in per_label]))
    best_c = max(tried, key=lambda c: macro_topics(Y_topics[is_choose], tried[c][1][is_choose] >= 0.5))
    topic_fitted[name], topic_scores[name], topic_setting[name] = (vec, tried[best_c][0]), tried[best_c][1], f"C = {best_c}"
    topic_says[name] = (topic_scores[name] >= 0.5).astype(int)
tables = {
    name: nlp.f1_table(Y_topics[is_choose], said[is_choose], [NAMES[a] for a in ASPECTS])
    for name, said in topic_says.items()
}
averages = pd.DataFrame(
    {name: t.loc[["micro average", "macro average", "weighted average"], "F1"] for name, t in tables.items()}
).T
averages["all complaints right (share of reviews)"] = [
    float((said[is_choose] == Y_topics[is_choose]).all(axis=1).mean()) for said in topic_says.values()
]
best_topic = averages.drop(index="keyword list on low-star reviews (benchmark)")["macro average"].idxmax()
KEY = "keyword list on low-star reviews (benchmark)"
fig, ax = plt.subplots(figsize=(10.5, 3.9))
x = np.arange(len(ASPECTS))
ax.bar(x - 0.2, tables[KEY]["F1"].iloc[: len(ASPECTS)], 0.4, color=GREY, label="keyword list (benchmark)")
ax.bar(x + 0.2, tables[best_topic]["F1"].iloc[: len(ASPECTS)], 0.4, color=BLUE, label=best_topic)
for k, a in enumerate(ASPECTS):
    ax.text(k, 1.02, f"{int(Y_topics[is_choose, k].sum())}", ha="center", fontsize=8, color=INK)
ax.text(len(ASPECTS) - 0.4, 1.08, "labelled complaints in the period", ha="right", fontsize=8)
ax.set_xticks(x, [NAMES[a].replace(" and ", "\nand ") for a in ASPECTS], fontsize=8)
ax.set(title="What the review complains about: F1 per topic on the first half of 2026", ylim=(0, 1.42), yticks=np.arange(0, 1.01, 0.2))
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8)
plt.tight_layout()
plt.show()
display(averages.style.format("{:.3f}"))
display(
    tables[best_topic].style.format(
        {"true cases": "{:.0f}", "said": "{:.0f}", "precision": "{:.2f}", "recall": "{:.2f}", "F1": "{:.2f}"}
    )
)
gap_key = nlp.paired_bootstrap(
    macro_topics, Y_topics[is_choose], topic_says[best_topic][is_choose], keyword_says[is_choose], n_boot=400, seed=SEED
)
tb, tk = tables[best_topic], tables[KEY]
rare, frequent = tb["true cases"].iloc[: len(ASPECTS)].idxmin(), tb["true cases"].iloc[: len(ASPECTS)].idxmax()
cardinality = float(Y_topics[is_choose].sum(1).mean())
explain(
    "Multi-label classification, and three ways of averaging F1",
    why="a review can complain about nothing, about one thing or about three, so this is not 'pick one class'. The standard answer is one yes/no model per topic, trained separately on the same "
    "texts. Scoring needs care: with eight topics of very different frequency, how the eight F1 scores are averaged changes the answer. Micro F1 pools every decision, so the frequent topics "
    "dominate. Macro F1 is the plain mean of the eight, so a rare topic counts as much as a frequent one. Weighted F1 weighs each topic by its number of true cases.",
    good="macro F1 close to micro F1 (the rare topics are handled as well as the common ones), and a clear margin over the keyword list.",
    bad="quoting micro F1 alone: a model can ignore warranty complaints altogether and lose almost nothing.",
    here=f"a labelled review of the period carries {cardinality:.2f} complaints on average, and {float((Y_topics[is_choose].sum(1) >= 2).mean()):.0%} carry two or more. The keyword list scores micro "
    f"{averages.loc[KEY, 'micro average']:.3f} and macro {averages.loc[KEY, 'macro average']:.3f}: it finds {tk.loc['micro average', 'recall']:.0%} of the complaints and {1 - tk.loc['micro average', 'precision']:.0%} "
    f"of what it flags is wrong, because a word such as 'delivery' in a low-star review is not always what the review complains about, and a complaint does not always use the word. The best of the three logistic "
    f"regressions, '{best_topic}' ({topic_setting[best_topic]}), scores micro {averages.loc[best_topic, 'micro average']:.3f}, weighted {averages.loc[best_topic, 'weighted average']:.3f} and macro "
    f"{averages.loc[best_topic, 'macro average']:.3f}; its macro F1 is {np.mean(gap_key):+.3f} above the keyword list's (95% interval {np.percentile(gap_key, 2.5):+.3f} to {np.percentile(gap_key, 97.5):+.3f}). "
    f"Micro is higher than macro because the frequent topics are the easy ones: {frequent} ({tb.loc[frequent, 'true cases']:.0f} cases) has F1 {tb.loc[frequent, 'F1']:.2f} and {rare} "
    f"({tb.loc[rare, 'true cases']:.0f} cases) {tb.loc[rare, 'F1']:.2f}. It gets every complaint of a review right for {averages.loc[best_topic, 'all complaints right (share of reviews)']:.0%} of reviews.",
    plain="one small model per kind of complaint. Together they beat the word list by a wide margin. The rare complaints are the hard ones, and an average that hides them is the wrong average "
    "to quote.",
    topics=["multi-label classification", "macro F1", "micro F1", "weighted F1"],
)


# %% [markdown]
# ## 8 · Words as vectors: Word2Vec, GloVe and FastText
#
# A bag of words has no idea that 'late' and 'delayed' mean the same, or that 'refnud' is a typo for 'refund'. Word
# vectors (embeddings) are learnt from unlabelled text so that words used in the same company end up close together.
# The three classic ways of learning them are trained here on the same texts and compared on the same questions.

# %%
chapter("8 · Words as vectors: Word2Vec, GloVe and FastText")
past_tickets = tickets.loc[(tickets["created"] <= LEARN_END) & ~tickets["blank"], "clean"].tolist()
corpus_2025 = [
    tx.words(t) for t in learn_texts_all + past_tickets
]  # every text of 2025, labelled or not: no label is needed to learn word vectors
w2v = wv.word2vec(corpus_2025, dim=50, window=5, min_count=5, epochs=15, seed=SEED)
ft = wv.fasttext(corpus_2025, dim=50, window=5, min_count=5, epochs=6, seed=SEED)
vocab_wv = list(w2v.wv.index_to_key)
index_wv = {w: k for k, w in enumerate(vocab_wv)}
pair_counts_wv = wv.cooccurrence(corpus_2025, index_wv, window=5)
glove_vectors, glove_loss = wv.glove(pair_counts_wv, dim=50, epochs=25, seed=SEED)
probes = [w for w in ("late", "refund", "installer", "leak", "rude", "cheap") if w in index_wv]
near = pd.DataFrame(
    {
        "Word2Vec": {w: ", ".join(x for x, _ in w2v.wv.most_similar(w, topn=4)) for w in probes},
        "GloVe (trained here)": {w: ", ".join(x for x, _ in wv.neighbours(glove_vectors, vocab_wv, w, 4)) for w in probes},
        "FastText": {w: ", ".join(x for x, _ in ft.wv.most_similar(w, topn=4)) for w in probes},
    }
)
display(near)
# two small tests with known answers: do words that mean the same end up close, and does a misspelt word land next to the right one?
same_meaning = [p for p in [("late", "delayed"), ("refund", "refunded"), ("installer", "technician"), ("leak", "leaks"), ("rude", "pushy"), ("cheap", "flimsy"), ("broke", "snapped"), ("website", "site"), ("fast", "quick"),
                            ("support", "service"), ("repair", "fix"), ("price", "deal")] if p[0] in index_wv and p[1] in index_wv]  # fmt: skip
rank_of = lambda neighbours, word: (
    ([x for x, _ in neighbours].index(word) + 1) if word in [x for x, _ in neighbours] else 999
)  # noqa: E731
synonym_hits = pd.Series({"Word2Vec": np.mean([rank_of(w2v.wv.most_similar(a, topn=10), b) <= 10 for a, b in same_meaning]), "GloVe (trained here)": np.mean([rank_of(wv.neighbours(glove_vectors, vocab_wv, a, 10), b) <= 10 for a, b in same_meaning]),
                           "FastText": np.mean([rank_of(ft.wv.most_similar(a, topn=10), b) <= 10 for a, b in same_meaning])})  # fmt: skip
typo_rng = np.random.default_rng(SEED)
frequent = [w for w in vocab_wv[:600] if len(w) >= 6 and w.isalpha()][:250]
misspelt = [(w, textgen._typo(w, typo_rng)) for w in frequent]
misspelt = [(w, m) for w, m in misspelt if m != w and m not in index_wv]
recovered = [rank_of(ft.wv.most_similar(m, topn=3, restrict_vocab=None), w) for w, m in misspelt]
typo_top1, typo_top3 = float(np.mean([r == 1 for r in recovered])), float(np.mean([r <= 3 for r in recovered]))
display(
    pd.DataFrame(
        {
            "misspelt as": [m for _, m in misspelt[:6]],
            "FastText's nearest words": [", ".join(x for x, _ in ft.wv.most_similar(m, topn=3)) for _, m in misspelt[:6]],
        },
        index=[w for w, _ in misspelt[:6]],
    )
)
anchor_words = {a: [w for w in ws if w in index_wv][:6] for a, ws in {
    "delivery": ["delivery", "driver", "courier", "late", "window", "rescheduled", "curb"], "installation": ["installer", "installation", "install", "leveled", "hookup", "plumber"],
    "product": ["loud", "leaks", "broke", "noise", "flimsy", "quiet", "error"], "price": ["price", "fee", "overpriced", "coupon", "cheaper", "financing", "deal"],
    "service": ["support", "hold", "rep", "agent", "rude", "transferred", "supervisor"], "returns": ["refund", "return", "restocking", "refunded", "credit", "pickup"],
    "warranty": ["warranty", "repair", "claim", "technician", "backorder", "tech"], "website": ["website", "app", "checkout", "tracking", "login", "site"]}.items()}  # fmt: skip
flat = [(a, w) for a, ws in anchor_words.items() for w in ws]
coords = TruncatedSVD(2, random_state=SEED).fit_transform(
    np.array([w2v.wv[w] for _, w in flat]) - np.mean([w2v.wv[w] for _, w in flat], axis=0)
)
fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [2.4, 1]})
palette = dict(zip(ASPECTS, [BLUE, ORANGE, GREEN, AMBER, PINK, GREY, INK, "#6a4ce2"]))  # eight topics, eight colours
for (a, w), (cx, cy) in zip(flat, coords):
    axes[0].scatter(cx, cy, color=palette[a], s=18)
for a in ASPECTS:
    axes[0].scatter([], [], color=palette[a], label=NAMES[a], s=18)
axes[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.02))
axes[0].set(title="Word2Vec vectors of 50 numbers, flattened to two", xticks=[], yticks=[])
axes[1].plot(np.arange(1, len(glove_loss) + 1), glove_loss, color=BLUE, lw=2)
axes[1].set(title="GloVe: error on the co-occurrence table, per pass", xlabel="pass over the table", ylim=(0, None))
plt.tight_layout()
# each word goes to the first spot around its point where it covers no word already written
fig.canvas.draw()
renderer, placed = fig.canvas.get_renderer(), []
spots = [(3, 2), (3, -9), (-3, 2), (-3, -9)] + [
    (round(r * np.cos(t)), round(r * np.sin(t))) for r in (10, 16, 24, 32, 42) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)
]
for (a, w), (cx, cy) in zip(flat, coords):
    for dx, dy in spots:
        far = abs(dx) + abs(dy) > 12  # a label pushed away keeps a thin line to its point
        label = axes[0].annotate(w, (cx, cy), fontsize=7.5, xytext=(dx, dy), textcoords="offset points",
                                 ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top",
                                 arrowprops=dict(arrowstyle="-", color=GREY, lw=0.4) if far else None)
        box = label.get_window_extent(renderer).expanded(1.04, 1.08)
        if not any(box.overlaps(b) for b in placed):
            break
        label.remove()
    else:
        label = axes[0].annotate(w, (cx, cy), fontsize=7.5, xytext=(3, 2), textcoords="offset points")
        box = label.get_window_extent(renderer)
    placed.append(box)
plt.show()


def vector_score(lookup, dim: int) -> dict[str, float]:
    """Scores on the choosing period of logistic regressions fed the mean word vector of each review."""
    X = wv.text_vectors([tx.words(t) for t in texts], lookup, dim)
    sentiment = (
        LogisticRegression(C=25, max_iter=3000)
        .fit(X[is_learn], y_sent[is_learn], sample_weight=weight[is_learn])
        .predict(X[is_choose])
    )
    complaints = np.column_stack(
        [
            LogisticRegression(C=25, max_iter=3000, class_weight="balanced")
            .fit(X[is_learn], Y_topics[is_learn, j])
            .predict(X[is_choose])
            for j in range(len(ASPECTS))
        ]
    )
    return {
        "sentiment, macro F1": macro(y_sent[is_choose], sentiment),
        "complaints, macro F1": macro_topics(Y_topics[is_choose], complaints),
        "complaints, micro F1": f1_score(Y_topics[is_choose], complaints, average="micro"),
    }


in_vocab = lambda model: (lambda w: model.wv[w] if w in model.wv.key_to_index else None)  # noqa: E731
vector_models = {
    "Word2Vec, mean of word vectors": vector_score(in_vocab(w2v), 50),
    "GloVe trained here, mean of word vectors": vector_score(
        lambda w: glove_vectors[index_wv[w]] if w in index_wv else None, 50
    ),
    "FastText, mean of word vectors (typos included)": vector_score(lambda w: ft.wv[w], 50),
}
vector_table = pd.DataFrame(vector_models).T
vector_table.loc[f"for reference: {best_sent} / {best_topic}"] = [
    ladder.loc[best_sent, "macro F1"],
    averages.loc[best_topic, "macro average"],
    averages.loc[best_topic, "micro average"],
]
display(vector_table.style.format("{:.3f}"))
exam_words = [w for t in texts[is_exam] for w in tx.words(t)]
no_vector = float(np.mean([w not in index_wv for w in exam_words]))
best_vec = vector_table.iloc[:3]["sentiment, macro F1"].idxmax()
explain(
    "Word2Vec, GloVe and FastText: same idea, three routes",
    why="all three turn each word into a short list of numbers such that words appearing in similar contexts get similar numbers. Word2Vec slides a window over the text and learns to predict a "
    "word from its neighbours. GloVe counts once how often every pair of words appears together and fits vectors to that table. FastText is Word2Vec in which a word is the sum of its character "
    "pieces, so that an unseen or misspelt word still gets a vector. None of them needs a label: they are learnt from all the texts of 2025.",
    good="neighbours that make sense to somebody who knows the business; and, as inputs to a classifier, a score close to word counts with a fraction of the columns.",
    bad="expecting the mean of the word vectors of a sentence to keep what word order and 'not' carried: the mean of 'not', 'late', 'at', 'all' is close to the mean of 'late'. And expecting "
    "a few hundred thousand words of one company's text to teach what billions of words teach.",
    here=f"trained on {len(corpus_2025):,} texts ({sum(len(c) for c in corpus_2025):,} words; {len(vocab_wv):,} occur at least five times and get a vector). "
    f"The neighbour table is more modest than a textbook example: some neighbours are near-synonyms, many are simply words from the same sentences. On "
    f"{len(same_meaning)} pairs of words that mean the same, the partner is among the ten nearest for {synonym_hits['Word2Vec']:.0%} of them with Word2Vec, {synonym_hits['GloVe (trained here)']:.0%} "
    f"with GloVe and {synonym_hits['FastText']:.0%} with FastText: a corpus this small teaches co-occurrence better than meaning. FastText's own advantage is real: {no_vector:.1%} of the words in the "
    f"exam period have no Word2Vec or GloVe vector at all, and of {len(misspelt)} frequent words misspelt on purpose FastText puts the right word first for {typo_top1:.0%} and in the first three for "
    f"{typo_top3:.0%}. As inputs to a classifier, the mean vector of a review gives a sentiment macro F1 of {vector_table.iloc[0, 0]:.3f} (Word2Vec), {vector_table.iloc[1, 0]:.3f} (GloVe) and "
    f"{vector_table.iloc[2, 0]:.3f} (FastText), against {ladder.loc[best_sent, 'macro F1']:.3f} for counts of words and pairs; for complaints {vector_table.iloc[0, 1]:.3f}, "
    f"{vector_table.iloc[1, 1]:.3f} and {vector_table.iloc[2, 1]:.3f} against {averages.loc[best_topic, 'macro average']:.3f}. Fifty numbers per review instead of several thousand columns, at a "
    f"cost: averaging erases order and negation. Word vectors trained here are not used as the classifier's input.",
    plain="just by reading, the computer learns which words keep the same company, and can place a typo next to the word that was meant. With this little text it does not learn enough to beat "
    "plain word counting at spotting complaints.",
    topics=["embeddings", "Word2Vec", "GloVe", "FastText"],
)


# %% [markdown]
# ## 9 · What are customers writing about? Topics without labels: LDA and NMF
#
# The eight complaint topics of chapter 7 were decided by the team in advance, and somebody had to label 3,000
# reviews. Topic models ask the opposite question: given only the texts, which groups of words tend to appear
# together? They need no label, so they can use every review, and they can show a subject nobody thought of.

# %%
chapter("9 · What are customers writing about? Topics without labels: LDA and NMF")
english = usable & (reviews["lang"] == "en").to_numpy()
in_2025 = (reviews["date"] <= LEARN_END).to_numpy()
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CONTRACTIONS = {
    "it's",
    "i'd",
    "i've",
    "couldn't",
    "can't",
    "didn't",
    "don't",
    "won't",
    "wasn't",
    "doesn't",
    "we've",
    "that's",
    "there's",
    "i'm",
    "they're",
    "wouldn't",
}
MONTH_WORDS = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
}


def plain_words(text: str) -> list[str]:
    return [w for w in tx.words(text) if w.isalpha()]


def sentences_of(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """A review of three sentences often talks about three things: topic models work better on the sentences."""
    out, owner = [], []
    for k, t in enumerate(texts):
        for sentence in SENTENCE_END.split(t):
            if len(plain_words(sentence)) >= 3:
                out.append(sentence)
                owner.append(k)
    return out, np.array(owner)


topic_reviews = reviews.loc[english & in_2025, "clean"].tolist()
topic_sentences, sentence_owner = sentences_of(topic_reviews)
count_vec = CountVectorizer(
    tokenizer=plain_words, token_pattern=None, min_df=10, max_df=0.3, stop_words=list(tx.STOP_ALL | CONTRACTIONS)
)  # for topics the commonest words only blur, so all stop words go
counts_sent = count_vec.fit_transform(topic_sentences)
tfidf_topic = TfidfVectorizer(
    vocabulary=count_vec.vocabulary_, tokenizer=plain_words, token_pattern=None, sublinear_tf=True
).fit(topic_sentences)
weights_sent = tfidf_topic.transform(topic_sentences)
topic_vocab = np.array(count_vec.get_feature_names_out())
presence = (counts_sent > 0).astype(np.float32)
truth_topic_rows = hidden["reviews"].loc[english & in_2025]
single = (
    truth_topic_rows["n_mentions"] == 1
).to_numpy()  # reviews that talk about exactly one thing: the simulator knows which
true_aspect = np.abs(truth_topic_rows[ASPECTS].to_numpy()).argmax(1)
top_words = lambda components, n=6: [list(np.argsort(-row)[:n]) for row in components]  # noqa: E731


def review_topic(mix: np.ndarray, owner: np.ndarray, n_reviews: int) -> np.ndarray:
    """The topic of a review is the topic of its strongest sentence."""
    per_review = np.zeros((n_reviews, mix.shape[1]))
    np.maximum.at(per_review, owner, mix)
    return np.where(per_review.max(1) > 0, per_review.argmax(1), -1)


def topic_report(model, matrix) -> tuple[pd.DataFrame, dict[str, float]]:
    tops = top_words(model.components_)
    main = review_topic(model.transform(matrix), sentence_owner, len(topic_reviews))
    rows = []
    for t in range(model.n_components):
        inside = single & (main == t)
        share = np.bincount(true_aspect[inside], minlength=len(ASPECTS)) / max(1, inside.sum())
        rows.append(
            {
                "reviews": int((main == t).sum()),
                "top words": ", ".join(topic_vocab[tops[t]]),
                "mostly about (simulator)": NAMES[ASPECTS[int(share.argmax())]],
                "share": float(share.max()),
            }
        )
    table = pd.DataFrame(rows)
    known = single & (main >= 0)
    clean = table[table["share"] >= 0.6]
    summary = {"coherence (NPMI)": float(nlp.npmi_coherence(tops, presence).mean()), "distinct words among the top 6": len({w for t in tops for w in t}) / (6 * model.n_components),
               "agreement with the true subject (NMI)": float(normalized_mutual_info_score(true_aspect[known], main[known])), "topics that are at least 60% one subject": float(len(clean)),
               "true subjects with such a topic (of 8)": float(clean["mostly about (simulator)"].nunique())}  # fmt: skip
    return table, summary


scan = {}
for k in (8, 12, 16, 20):
    candidate = NMF(n_components=k, init="nndsvda", random_state=SEED, max_iter=300).fit(weights_sent)
    scan[k] = topic_report(candidate, weights_sent)[1]
scan = pd.DataFrame(scan).T
scan.index.name = "topics"
K_TOPICS = int(scan["coherence (NPMI)"].idxmax())
nmf = NMF(n_components=K_TOPICS, init="nndsvda", random_state=SEED, max_iter=300).fit(weights_sent)
lda = LatentDirichletAllocation(
    n_components=K_TOPICS,
    learning_method="online",
    batch_size=2048,
    max_iter=5,
    random_state=SEED,
    doc_topic_prior=0.05,
    topic_word_prior=0.01,
).fit(counts_sent)
nmf_table, nmf_summary = topic_report(nmf, weights_sent)
lda_table, lda_summary = topic_report(lda, counts_sent)
versus = pd.DataFrame({"NMF on TF-IDF": nmf_summary, "LDA on counts": lda_summary})
display(scan.style.format("{:.3f}"))
display(versus.style.format("{:.3f}"))
TOPIC_MODEL = "NMF" if nmf_summary["coherence (NPMI)"] >= lda_summary["coherence (NPMI)"] else "LDA"
kept_table, kept_summary, lost_summary = (
    (nmf_table, nmf_summary, lda_summary) if TOPIC_MODEL == "NMF" else (lda_table, lda_summary, nmf_summary)
)
display(kept_table.assign(share=kept_table["share"].map("{:.0%}".format)))
clean_topics = kept_table[kept_table["share"] >= 0.6]
found_subjects = sorted(clean_topics["mostly about (simulator)"].unique())
missing_subjects = [NAMES[a] for a in ASPECTS if NAMES[a] not in found_subjects]
explain(
    "LDA and NMF: two ways of finding topics",
    why="latent Dirichlet allocation (LDA) assumes every text is a mix of a few topics and every topic a distribution over words, and looks for the mixes that make the observed word counts most "
    "likely. Non-negative matrix factorisation (NMF) is plain algebra: it approximates the TF-IDF table as texts-by-topics times topics-by-words with no negative numbers, so a text is built by "
    "adding topics up. Both need the number of topics chosen in advance. Coherence (do the top words of a topic really appear together?) is the usual guide, because normally there is no answer "
    "key. Here there is one, the simulator's, and it is used only to mark the result, never to fit it. Reviews are cut into sentences first: a short review mixes subjects, a sentence rarely does.",
    good="topics a person can name at a glance from their top words, that do not repeat each other and, here where the truth is known, that line up with what the reviews are about.",
    bad="topics made of words that merely share a sentence pattern; several topics for one subject and none for another; or reading topics as categories. A topic is a pattern of words, and a rare "
    "subject may never get one.",
    here=f"fitted on {len(topic_sentences):,} sentences from {len(topic_reviews):,} English reviews of 2025, labels unused. Coherence is highest with {K_TOPICS} topics. At that size NMF reaches a "
    f"coherence of {nmf_summary['coherence (NPMI)']:.2f} and LDA {lda_summary['coherence (NPMI)']:.2f} (higher is better; on sentences of ten words LDA has too little to estimate a mix from, its "
    f"known weak spot), so {TOPIC_MODEL} is kept. Marked against the truth the result is modest: {len(clean_topics)} of the {K_TOPICS} topics are at least 60% about one subject, and they cover "
    f"{len(found_subjects)} of the eight subjects ({', '.join(found_subjects)}); {', '.join(missing_subjects)} never get a topic of their own. Agreement between topic and true subject is "
    f"{kept_summary['agreement with the true subject (NMI)']:.2f} on a scale where 1 is a perfect match. The other topics are ways of speaking (short praise, recommendations, comparisons with the "
    f"old appliance): a fair picture of what reviews contain, and not what the complaints team needs.",
    plain="left alone, the method does find piles such as 'late deliveries', but most piles are manners of speaking and several real subjects get none. It is a tool for exploring, not a "
    "replacement for the labelled classifier of chapter 7.",
    topics=["LDA (latent Dirichlet allocation)", "NMF (topics)"],
)

# %%
LATE_WORDS = {"late", "delayed", "waiting", "weeks", "days", "rescheduled"}
kept_model, kept_vec = (nmf, tfidf_topic) if TOPIC_MODEL == "NMF" else (lda, count_vec)
late_topics = [t for t, words in enumerate(kept_table["top words"]) if len(LATE_WORDS & set(words.split(", "))) >= 2] or [
    t for t, words in enumerate(kept_table["top words"]) if LATE_WORDS & set(words.split(", "))
]
all_english = reviews.loc[english]
all_sentences, all_owner = sentences_of(all_english["clean"].tolist())
main_all = review_topic(kept_model.transform(kept_vec.transform(all_sentences)), all_owner, len(all_english))
region_of = world.orders.set_index("order_id")["region"].reindex(all_english["order_id"]).to_numpy()
late_talk = pd.DataFrame(
    {
        "month": all_english["date"].dt.to_period("M").to_numpy(),
        "South": region_of == "South",
        "late": np.isin(main_all, late_topics),
    }
)
trend = late_talk.groupby(["month", "South"])["late"].mean().unstack()
after = (all_english["date"] >= EXAM_START).to_numpy()
term_vec = CountVectorizer(
    tokenizer=lambda t: [w for w in tx.words(t) if w not in MONTH_WORDS and not w.isdigit()],
    token_pattern=None,
    min_df=25,
    ngram_range=(1, 2),
).fit(all_english["clean"])
occurs = term_vec.transform(all_english["clean"]) > 0
before_rate, after_rate = np.asarray(occurs[~after].mean(0)).ravel(), np.asarray(occurs[after].mean(0)).ravel()
rising = pd.DataFrame(
    {
        "term": term_vec.get_feature_names_out(),
        "before July 2026": before_rate,
        "from July 2026": after_rate,
        "times more frequent": (after_rate + 5e-4) / (before_rate + 5e-4),
    }
)
rising = rising.sort_values("times more frequent", ascending=False).head(10).reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.2, 1]})
axes[0].plot(trend.index.to_timestamp(), trend[False], color=GREY, lw=2, label="other regions")
axes[0].plot(trend.index.to_timestamp(), trend[True], color=ORANGE, lw=2, label="South")
axes[0].axvline(pd.Timestamp("2026-03-01"), color=INK, lw=0.8, ls=":")
axes[0].set(title="Share of reviews whose main topic is a late delivery (no labels used)", ylim=(0, None))
axes[0].yaxis.set_major_formatter(pct_axis)
axes[0].legend(frameon=False)
term_pos = np.arange(len(rising))[::-1]
axes[1].barh(term_pos + 0.2, rising["from July 2026"], 0.38, color=ORANGE, label="from July 2026")
axes[1].barh(term_pos - 0.2, rising["before July 2026"], 0.38, color=GREY, label="before")
axes[1].set_yticks(term_pos, rising["term"])
axes[1].set(title="Words and pairs that rose most in the second half of 2026", xlabel="share of reviews that contain it")
axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
axes[1].legend(frameon=False, fontsize=8, loc="center right")
plt.tight_layout()
plt.show()
late_south_before, late_south_after = float(
    late_talk[late_talk["South"] & (late_talk["month"] < "2026-03")]["late"].mean()
), float(late_talk[late_talk["South"] & (late_talk["month"] >= "2026-03")]["late"].mean())
late_rest_before, late_rest_after = float(
    late_talk[~late_talk["South"] & (late_talk["month"] < "2026-03")]["late"].mean()
), float(late_talk[~late_talk["South"] & (late_talk["month"] >= "2026-03")]["late"].mean())
late_table = pd.crosstab(late_talk.loc[late_talk["South"], "month"] >= "2026-03", late_talk.loc[late_talk["South"], "late"])
late_jump = stats.chi2_independence(late_table)
late_names = " and ".join(f"{t} ({kept_table.loc[t, 'top words']})" for t in late_topics)
rising_terms = ", ".join(f'"{t}"' for t in rising["term"].head(6))
explain(
    "What the topics show over time, and what they cannot",
    why="a topic model fitted once can be applied to every later review, which turns it into a free monitor: the share of reviews in each topic, by month and by region. Its blind spot is the new: "
    "a model fitted on 2025 has no topic for a subject that did not exist then. So a second, cruder tool sits next to it: which words became more frequent?",
    good="a jump in one topic that is local (one region, one product) and lasts; and a short list of rising words that somebody can read in a minute.",
    bad="reading the size of a topic as the size of a problem; or missing a new subject because the old topics absorbed it.",
    here=f"an analyst reading the table would name as 'late delivery' topic {late_names}. In the South, the share of reviews whose main topic is that one goes "
    f"from {late_south_before:.1%} before March 2026 to {late_south_after:.1%} after (chi-square p {stats.fmt_p(late_jump.p)}); in the other regions it goes from {late_rest_before:.1%} to {late_rest_after:.1%}. No label "
    f"was needed to see it. The right panel is the cruder tool: the terms that rose most in the second half of 2026 are {rising_terms}. A person has to read "
    f"that list and decide what it means; chapter 15 does it with the classifier and puts money on each signal.",
    plain="without labels, counting how many reviews fall in the 'late delivery' pile each month already shows the South getting worse from March 2026. And a simple list of 'words that are "
    "suddenly more frequent' gives somebody a short list to read.",
)


# %% [markdown]
# ## 10 · Which product, which city, which order? Named entity recognition
#
# Knowing that a review complains about a delivery is half of the answer. The operations team needs to know *which*
# product, in *which* city, on *which* date and for *which* order. Pulling those out of free text is named entity
# recognition (NER). Two annotators marked the entities in 5,000 texts; two readers are compared on them.

# %%
chapter("10 · Which product, which city, which order? Named entity recognition")
raw_of = {"review": world.reviews.set_index("review_id")["text"], "ticket": world.tickets.set_index("ticket_id")["text"]}
when_of = {
    "review": world.reviews.set_index("review_id")["date"],
    "ticket": world.tickets.set_index("ticket_id")["created"],
}
flagged_spam = set(world.labels.loc[world.labels["spam"], "review_id"])  # the guide says: flag spam and do not mark it
ner = world.entity_sample[
    ~((world.entity_sample["source"] == "review") & world.entity_sample["text_id"].isin(flagged_spam))
].copy()
ner["text"] = [raw_of[s][i] for s, i in zip(ner["source"], ner["text_id"])]
ner["when"] = pd.to_datetime([when_of[s][i] for s, i in zip(ner["source"], ner["text_id"])])
gold_of = (
    world.entities.groupby(["source", "text_id"])[["start", "end", "type"]]
    .apply(lambda g: set(map(tuple, g.to_numpy().tolist())))
    .to_dict()
)
ner["gold"] = [gold_of.get((s, i), set()) for s, i in zip(ner["source"], ner["text_id"])]
row_of = {
    "review": {int(v): k for k, v in enumerate(world.reviews["review_id"])},
    "ticket": {int(v): k for k, v in enumerate(world.tickets["ticket_id"])},
}
ner["complete"] = [
    set(map(tuple, (hidden["spans"] if s == "review" else hidden["ticket_spans"])[row_of[s][int(i)]]))
    for s, i in zip(ner["source"], ner["text_id"])
]  # what the simulator knows is there
ner_learn, ner_choose, ner_exam = (
    ner[ner["when"] <= LEARN_END],
    ner[(ner["when"] > LEARN_END) & (ner["when"] < EXAM_START)],
    ner[ner["when"] >= EXAM_START],
)
example = ner_learn[ner_learn["gold"].map(len) >= 3].iloc[0]
say(
    "One labelled text, with the entities the annotators marked: "
    + "  ·  ".join(f"<b>{example['text'][s:e]}</b> ({k})" for s, e, k in sorted(example["gold"]))
    + f"<br><i>{example['text']}</i>"
)
names_seen = sorted(
    {r["text"][s:e] for _, r in ner_learn.iterrows() for s, e, k in r["gold"] if k == "PERSON" and r["text"][s:e].istitle()}
)
rules = ent.Rules(
    brands=sorted(world.catalog["brand"].unique()),
    cities=sorted(world.orders["city"].unique()),
    names=names_seen,
    prefixes=sorted({c.split("-")[0] for c in world.catalog["code"]}),
)
crf_grid = {}
for c1, c2 in [(0.01, 0.01), (0.05, 0.05), (0.3, 0.05), (0.05, 0.5)]:
    candidate = ent.Tagger(c1=c1, c2=c2).fit(ner_learn["text"].tolist(), ner_learn["gold"].tolist())
    crf_grid[(c1, c2)] = nlp.entity_f1(
        ner_choose["gold"].tolist(), [candidate.spans(t) for t in ner_choose["text"]], ent.KINDS
    ).loc["all types", "F1"]
best_crf = max(crf_grid, key=crf_grid.get)
tagger = ent.Tagger(c1=best_crf[0], c2=best_crf[1]).fit(ner_learn["text"].tolist(), ner_learn["gold"].tolist())
rule_said = [rules.spans(t) for t in ner_choose["text"]]
crf_said = [tagger.spans(t) for t in ner_choose["text"]]
rule_f1, crf_f1 = nlp.entity_f1(ner_choose["gold"].tolist(), rule_said, ent.KINDS), nlp.entity_f1(
    ner_choose["gold"].tolist(), crf_said, ent.KINDS
)
ner_table = pd.concat(
    {"rules": rule_f1[["precision", "recall", "F1"]], "CRF": crf_f1[["precision", "recall", "F1"]]}, axis=1
)
ner_table.insert(0, "in the answer key", rule_f1["in the answer key"].astype(int))
display(ner_table.style.format("{:.3f}", subset=[c for c in ner_table.columns if c[0] != "in the answer key"]))


def entity_score(gold_sets, said_sets) -> float:
    return float(nlp.entity_f1(list(gold_sets), list(said_sets), ent.KINDS).loc["all types", "F1"])


as_objects = lambda sets: np.array([frozenset(s) for s in sets] + [None], dtype=object)[:-1]  # noqa: E731
ner_gap = nlp.paired_bootstrap(
    entity_score, as_objects(ner_choose["gold"]), as_objects(crf_said), as_objects(rule_said), n_boot=400, seed=SEED
)
gap_lo, gap_hi = np.percentile(ner_gap, [2.5, 97.5])


def error_kinds(gold_sets, said_sets) -> pd.Series:
    """Why an entity was missed: found with other edges, found with another type, or not seen at all."""
    out = Counter()
    for gold_spans, said in zip(gold_sets, said_sets):
        for s, e, k in gold_spans - said:
            touching = [(a, b, q) for a, b, q in said if a < e and s < b]
            out[
                (
                    "right place, wrong type"
                    if any((a, b) == (s, e) for a, b, _ in touching)
                    else "found, but with other edges" if touching else "not seen at all"
                )
            ] += 1
        out["false alarm: marked where nothing is"] += sum(
            1 for a, b, q in said - gold_spans if not any(s < b and a < e for s, e, _ in gold_spans)
        )
    return pd.Series(out)


errors = (
    pd.DataFrame({"rules": error_kinds(ner_choose["gold"], rule_said), "CRF": error_kinds(ner_choose["gold"], crf_said)})
    .fillna(0)
    .astype(int)
)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
position = np.arange(len(ent.KINDS) + 1)[::-1]
axes[0].hlines(position, np.minimum(rule_f1["F1"], crf_f1["F1"]), np.maximum(rule_f1["F1"], crf_f1["F1"]), color=GREY, lw=1)
axes[0].plot(rule_f1["F1"], position, "o", color=GREY, ms=9, label="rules")
axes[0].plot(crf_f1["F1"], position, "o", color=BLUE, ms=9, label="CRF")
axes[0].set_yticks(position, [k.lower() for k in ent.KINDS] + ["all types"])
axes[0].set(title="Entity F1 by type, first half of 2026 (exact characters and type)", xlim=(0.85, 1.005))
axes[0].legend(frameon=False, loc="lower left")
errors.plot.barh(ax=axes[1], color=[GREY, BLUE], width=0.75)
axes[1].set(title="What goes wrong (number of entities)")
axes[1].legend(frameon=False)
plt.tight_layout()
plt.show()
rule_full, crf_full = nlp.entity_f1(ner_choose["complete"].tolist(), rule_said, ent.KINDS), nlp.entity_f1(
    ner_choose["complete"].tolist(), crf_said, ent.KINDS
)
missed_by_people = 1 - sum(map(len, ner["gold"])) / sum(map(len, ner["complete"]))
weakest_rule, weakest_crf = rule_f1.loc[ent.KINDS, "F1"].idxmin(), crf_f1.loc[ent.KINDS, "F1"].idxmin()
ner_winner = "CRF" if gap_lo > 0 else "rules" if gap_hi < 0 else "neither"
not_seen = {k: int(errors.loc["not seen at all", k]) if "not seen at all" in errors.index else 0 for k in ("rules", "CRF")}
false_alarms = {k: int(errors.loc["false alarm: marked where nothing is", k]) for k in ("rules", "CRF")}
rule_people_missed = [
    r["text"][s:e]
    for (_, r), said in zip(ner_choose.iterrows(), rule_said)
    for s, e, k in r["gold"] - said
    if k == "PERSON"
]
odd_case = sum(not name.istitle() for name in rule_people_missed)
ner_verdict = {
    "CRF": "the CRF is ahead by more than the draw of texts explains",
    "rules": "the rules are ahead by more than the draw of texts explains",
    "neither": "the interval includes zero, so neither is shown to be better",
}[ner_winner]
ner_reason = {
    "rules": "The reason is the kind of entity this retailer has: order numbers, amounts and model codes follow a format, and brands and cities come from lists the company owns. A page of patterns "
    "covers them, and a model trained on a few thousand marked texts has nothing left to add except its own mistakes. People are the weak type for both readers: "
    + f"{odd_case} of the {len(rule_people_missed)} first names the rules miss are written in lower case or in capitals, which the list of names does not accept.",
    "CRF": "The model earns its place on what has no fixed form: names written in lower case, codes typed without the dash, dates in unusual order.",
    "neither": "On entities with a format and a known inventory the two readers make nearly the same decisions.",
}[ner_winner]
ner_plain = {
    "rules": "the things to find here have fixed shapes and short known lists, so a page of patterns does the job better than the model that learns from marked examples. The simpler tool is kept; "
    "the model would be worth another look if customers started naming things nobody has listed.",
    "CRF": "a list of patterns finds most products, cities and order numbers; the model that learns from marked examples also finds the ones written in unexpected ways, and is kept.",
    "neither": "a page of patterns and a trained model find the same things. The simpler one is kept.",
}[ner_winner]
NER_READER = "CRF" if ner_winner == "CRF" else "rules"
explain(
    "Rules against a model that tags every word",
    why="some entities have a format (an amount, an order number) and a pattern finds them. Others have an inventory (the cities served, the brands sold) and a list finds them. What neither a "
    "pattern nor a list handles well is variation: a model code typed without its dash, a first name in lower case, a date written 'the 12th'. A conditional random field (CRF) tags each token as "
    "the beginning of an entity, the inside of one, or outside, using the token, its shape (capitals, digits), its neighbours and the previous tag, with weights learnt from the labelled texts. "
    "The metric is strict: an entity counts only with the exact characters and the right type; half an order number is both a miss and a false alarm.",
    good="F1 above 0.9 on the types the business joins on (order, product), and errors that are about edges and not about entities never seen.",
    bad="a score per word, which the many 'outside' words inflate; or rules that look perfect on the examples they were written from.",
    here=f"learnt on {len(ner_learn):,} texts of 2025 with {sum(map(len, ner_learn['gold'])):,} marked entities, compared on {len(ner_choose):,} texts of the first half of 2026. The rules reach an F1 "
    f"of {rule_f1.loc['all types', 'F1']:.3f} (precision {rule_f1.loc['all types', 'precision']:.3f}, recall {rule_f1.loc['all types', 'recall']:.3f}); their weakest type is {weakest_rule.lower()} at "
    f"{rule_f1.loc[weakest_rule, 'F1']:.3f}. The CRF reaches {crf_f1.loc['all types', 'F1']:.3f} (weakest: {weakest_crf.lower()}, {crf_f1.loc[weakest_crf, 'F1']:.3f}). The difference, CRF minus rules, is "
    f"{crf_f1.loc['all types', 'F1'] - rule_f1.loc['all types', 'F1']:+.3f} with a 95% interval of {gap_lo:+.3f} to {gap_hi:+.3f} when the same texts are redrawn 400 times: {ner_verdict}. The error "
    f"panel says where: the rules fail to see {not_seen['rules']} entities and raise {false_alarms['rules']} false alarms; the CRF fails to see {not_seen['CRF']} and raises {false_alarms['CRF']}. "
    f"{ner_reason} One caution about the answer key itself: the annotators overlooked {missed_by_people:.1%} of the entities (the simulator knows them all), and a reader that finds one of those is "
    f"charged a false alarm it does not deserve. Scored against the complete key, precision is {rule_full.loc['all types', 'precision']:.3f} for the rules and "
    f"{crf_full.loc['all types', 'precision']:.3f} for the CRF, instead of {rule_f1.loc['all types', 'precision']:.3f} and {crf_f1.loc['all types', 'precision']:.3f}. With real data nobody can make "
    f"that correction: a measured precision is a floor.",
    plain=ner_plain,
    topics=["NER", "NER F1", "Occam's razor"] if ner_winner != "CRF" else ["NER", "NER F1"],
)


# %% [markdown]
# ## 11 · Learning from text nobody labelled
#
# 3,000 reviews have labels and more than 60,000 texts do not. Two families of methods try to use the rest.
# **Semi-supervised** learning lets a model trained on the labelled texts label the others and learn from its own
# answers. **Self-supervised** learning invents a task that needs no label at all (hide a word, guess it) and then
# reuses what was learnt. Both are tried here at a size that runs on a laptop, and both are marked.

# %%
chapter("11 · Learning from text nobody labelled")
SELF_FAMILY = "logistic regression, counts of words and pairs"
self_C = float(setting[SELF_FAMILY].split("=")[1])
make_self_vec, make_self_model = (lambda: word_counts(ngram_range=(1, 2))), (
    lambda: LogisticRegression(C=self_C, max_iter=3000)
)
pool = reviews.loc[usable & in_2025 & english & ~reviews["review_id"].isin(lab["review_id"]).to_numpy()]
pool_truth = np.array(SENTIMENTS)[
    hidden["reviews"].loc[pool.index, "sentiment"].to_numpy()
]  # the simulator's answer, used only to mark the pseudo-labels
learn_rows = np.flatnonzero(is_learn)


def self_trained_score(
    rows: np.ndarray, tau: float
) -> tuple[float, float, np.ndarray, np.ndarray, list, np.ndarray, np.ndarray]:
    """Macro F1 on the choosing period before and after self-training from the labelled rows given."""
    vec0 = make_self_vec()
    before = (
        make_self_model()
        .fit(vec0.fit_transform(texts[rows]), y_sent[rows], sample_weight=weight[rows])
        .predict(vec0.transform(texts[is_choose]))
    )
    vec1, model1, history, conf, guess = semi.self_train(
        make_self_vec, make_self_model, texts[rows], y_sent[rows], weight[rows], pool["clean"].to_numpy(), tau=tau, rounds=2
    )
    after = model1.predict(vec1.transform(texts[is_choose]))
    return macro(y_sent[is_choose], before), macro(y_sent[is_choose], after), before, after, history, conf, guess


by_tau = {tau: self_trained_score(learn_rows, tau) for tau in (0.80, 0.90, 0.97)}
TAU = max(by_tau, key=lambda t: by_tau[t][1])  # the threshold most favourable to self-training
f_before, f_after, says_before, says_after, self_history, pool_conf, pool_guess = by_tau[TAU]
self_gap = nlp.paired_bootstrap(macro, y_sent[is_choose], says_after, says_before, n_boot=400, seed=SEED)
budget_rng = np.random.default_rng(SEED)
budgets = {}
for n in (100, 300, 800):
    runs = [self_trained_score(budget_rng.choice(learn_rows, size=n, replace=False), TAU)[:2] for _ in range(5)]
    budgets[n] = {"labelled only": np.mean([r[0] for r in runs]), "with self-training": np.mean([r[1] for r in runs]), "runs where it helped (of 5)": sum(r[1] > r[0] for r in runs),
                  "smallest change": min(r[1] - r[0] for r in runs), "largest change": max(r[1] - r[0] for r in runs)}  # fmt: skip
budgets[len(learn_rows)] = {
    "labelled only": f_before,
    "with self-training": f_after,
    "runs where it helped (of 5)": np.nan,
    "smallest change": np.percentile(self_gap, 2.5),
    "largest change": np.percentile(self_gap, 97.5),
}
budgets = pd.DataFrame(budgets).T
budgets.index.name = "labelled reviews used"
display(
    budgets.style.format("{:.3f}", na_rep="one run").format(
        "{:.0f}", subset=["runs where it helped (of 5)"], na_rep="one run"
    )
)
sure = pool_conf >= TAU
pseudo_right, unsure_right = float((pool_guess[sure] == pool_truth[sure]).mean()), float(
    (pool_guess[~sure] == pool_truth[~sure]).mean()
)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8), gridspec_kw={"width_ratios": [1, 1.15]})
axes[0].plot(budgets.index, budgets["labelled only"], "o-", color=GREY, label="labelled reviews only")
axes[0].plot(budgets.index, budgets["with self-training"], "o-", color=BLUE, label="plus pseudo-labels")
axes[0].set(
    xscale="log",
    xticks=list(budgets.index),
    xticklabels=[f"{n:,}" for n in budgets.index],
    title="Sentiment macro F1, first half of 2026",
    xlabel="labelled reviews used",
)
axes[0].legend(frameon=False)
bins = np.linspace(1 / 3, 1, 28)
axes[1].hist(
    [pool_conf[pool_guess == pool_truth], pool_conf[pool_guess != pool_truth]],
    bins=bins,
    stacked=True,
    color=[GREEN, ORANGE],
    label=["the model's label is right", "the model's label is wrong"],
)
axes[1].axvline(TAU, color=INK, lw=1, ls="--")
axes[1].set(
    title=f"How sure the model is on {len(pool):,} unlabelled reviews (threshold {TAU:.2f})",
    xlabel="probability of the label it chose",
)
axes[1].legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.show()
self_verdict = (
    "better"
    if np.percentile(self_gap, 2.5) > 0
    else "worse" if np.percentile(self_gap, 97.5) < 0 else "no different beyond chance"
)
explain(
    "Self-training: learning from one's own confident answers",
    why="labels cost money and unlabelled reviews are free. Self-training is the simplest way to use them: train on the labelled reviews, label the rest, keep the labels the model is surest of "
    "(pseudo-labels) and train again on both. It is a member of the semi-supervised family.",
    good="a gain that holds across random draws of the labelled set, largest when labels are few; and pseudo-labels that are right almost always.",
    bad="the model confirming itself: the texts it is sure about are the ones it already handles, so they add little, and its confident mistakes become training data. A gain in one run and a "
    "loss in the next is noise, not a method.",
    here=f"the pool is {len(pool):,} unlabelled English reviews of 2025. With all {len(learn_rows):,} labelled reviews and the threshold most favourable to it ({TAU:.2f}), self-training adds "
    f"{self_history[0]['added']:,} pseudo-labels in the first round; they are right {pseudo_right:.1%} of the time (the simulator knows), against {unsure_right:.1%} for the reviews the model was "
    f"not sure about. The macro F1 goes from {f_before:.3f} to {f_after:.3f}, a change of {f_after - f_before:+.3f} with a 95% interval of {np.percentile(self_gap, 2.5):+.3f} to "
    f"{np.percentile(self_gap, 97.5):+.3f}: {self_verdict}. With fewer labels the picture is the same: with 100, 300 and 800 labelled reviews the mean change is "
    f"{budgets.loc[100, 'with self-training'] - budgets.loc[100, 'labelled only']:+.3f}, {budgets.loc[300, 'with self-training'] - budgets.loc[300, 'labelled only']:+.3f} and "
    f"{budgets.loc[800, 'with self-training'] - budgets.loc[800, 'labelled only']:+.3f}, and it helped in {int(budgets.loc[100, 'runs where it helped (of 5)'])}, "
    f"{int(budgets.loc[300, 'runs where it helped (of 5)'])} and {int(budgets.loc[800, 'runs where it helped (of 5)'])} of 5 draws. The right panel shows why: to the right of the line the model is "
    f"almost always right, so those reviews teach it what it knows; the mistakes worth learning from are on the left, where no pseudo-label is taken. Self-training is not used.",
    plain=f"letting the model mark its own homework did not make it better: the reviews it is sure about are the easy ones. Human labels kept paying (from 800 to {len(learn_rows):,} of them the "
    f"score rose by {f_before - budgets.loc[800, 'labelled only']:+.3f}); {self_history[0]['added']:,} labels the model gave itself moved it by {f_after - f_before:+.3f}.",
    topics=["semi-supervised learning (self-training with pseudo-labels)"],
)

# %% [markdown]
# ### A Transformer small enough to read
#
# The models behind today's language tools are Transformers trained on unlabelled text. The same recipe is followed
# here on a network of a few hundred thousand weights and the retailer's own texts: cut the text into tokens, let
# every token look at every other one (attention), pre-train by hiding tokens, then fine-tune on the labels.

# %%
L_TOKENS = 32
unlabelled_texts = (
    reviews.loc[usable & in_2025, "clean"].tolist()
    + tickets.loc[(tickets["created"] <= LEARN_END).to_numpy() & ~tickets["blank"].to_numpy(), "clean"].tolist()
)
ids_unlabelled, ids_lab = tiny.encode(bpe, unlabelled_texts, L_TOKENS), tiny.encode(bpe, list(texts), L_TOKENS)
y_class = pd.Series(y_sent).map({s: k for k, s in enumerate(SENTIMENTS)}).to_numpy()
make_net = lambda: tiny.TinyTransformer(
    bpe.get_vocab_size(), dim=96, heads=4, layers=2, max_len=L_TOKENS, outputs=3, seed=1
)  # noqa: E731
pretrained = make_net()
t_pre = time.time()
mlm_loss = tiny.pretrain_masked(pretrained, ids_unlabelled, steps=1000, batch=96, lr=2e-3, seed=1)
t_pre = time.time() - t_pre
pretrained_state = copy.deepcopy(pretrained.state_dict())
ids_later = tiny.encode(
    bpe, reviews.loc[usable & ~in_2025 & (reviews["date"] < EXAM_START).to_numpy(), "clean"].tolist(), L_TOKENS
)  # reviews of 2026 the network never saw
blank_right, blank_constant = tiny.masked_accuracy(pretrained, ids_later, seed=SEED)


def fill_blank(sentence: str, top: int = 4) -> list[str]:
    """Ask the pre-trained network for the hidden token of a sentence written with one [MASK]."""
    before, after = sentence.split("[MASK]")
    row = [tiny.CLS] + bpe.encode(before.strip()).ids + [tiny.MASK] + bpe.encode(after.strip()).ids
    where_mask = row.index(tiny.MASK)
    pretrained.eval()
    with torch.no_grad():
        logits = pretrained.word_logits(torch.tensor([row + [tiny.PAD] * (L_TOKENS - len(row))]))[0, where_mask]
    return [bpe.id_to_token(int(k)) for k in logits.topk(top).indices]


blanks = [
    "the delivery was two days [MASK] and nobody called",
    "still waiting for my [MASK] after three weeks",
    "the [MASK] never showed up",
    "it stopped [MASK] after two weeks",
]
display(
    pd.DataFrame({"the network's four best guesses for [MASK]": [", ".join(fill_blank(b)) for b in blanks]}, index=blanks)
)


def tuned_score(
    rows: np.ndarray, start_from: dict | None, seed: int = 1
) -> tuple[float, np.ndarray, "tiny.TinyTransformer"]:
    net = make_net()
    if start_from is not None:
        net.load_state_dict(start_from)
    tiny.fine_tune(net, ids_lab[rows], y_class[rows], epochs=max(8, min(30, 3000 // len(rows))), lr=1e-3, seed=seed)
    said = tiny.scores(net, ids_lab[is_choose]).argmax(1)
    return macro(y_class[is_choose], said), said, net


tune_rng = np.random.default_rng(SEED)
small_rows = [tune_rng.choice(learn_rows, size=200, replace=False) for _ in range(3)]
small = pd.DataFrame(
    [
        {"from scratch": tuned_score(r, None)[0], "after masked pre-training": tuned_score(r, pretrained_state)[0]}
        for r in small_rows
    ]
)
f_scratch, says_scratch, net_scratch = tuned_score(learn_rows, None)
f_tuned, says_tuned, net_tuned = tuned_score(learn_rows, pretrained_state)
tune_gap = nlp.paired_bootstrap(macro, y_class[is_choose], says_tuned, says_scratch, n_boot=400, seed=SEED)
counts_says = pd.Series(says[SELF_FAMILY][is_choose]).map({s: k for k, s in enumerate(SENTIMENTS)}).to_numpy()
net_gap = nlp.paired_bootstrap(
    macro, y_class[is_choose], np.where(f_tuned >= f_scratch, says_tuned, says_scratch), counts_says, n_boot=400, seed=SEED
)
tiny_table = pd.DataFrame(
    {
        "200 labelled reviews (mean of 3 draws)": small.mean(),
        f"all {len(learn_rows):,} labelled reviews": pd.Series(
            {"from scratch": f_scratch, "after masked pre-training": f_tuned}
        ),
    }
).T
tiny_table["word counts and logistic regression"] = [np.nan, ladder.loc[SELF_FAMILY, "macro F1"]]
display(tiny_table.style.format("{:.3f}", na_rep="not run at this size"))
shown_review = "the installer was not rude at all but the dishwasher still leaks"
shown_ids = tiny.encode(bpe, [shown_review], L_TOKENS)
best_net = net_tuned if f_tuned >= f_scratch else net_scratch
shown_class = SENTIMENTS[int(tiny.scores(best_net, shown_ids).argmax(1)[0])]
n_shown = int((shown_ids != tiny.PAD).sum())
shown_tokens = ["[start]"] + [bpe.id_to_token(int(k)) for k in shown_ids[0, 1:n_shown]]
attention_last = best_net.attention[-1][0, :, :n_shown, :n_shown]  # heads x tokens x tokens, last layer
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1, 1, 0.9]})
for ax, head in zip(axes[:2], (0, 1)):
    ax.imshow(attention_last[head], cmap="Blues", vmin=0)
    ax.set_xticks(range(n_shown), shown_tokens, rotation=90, fontsize=8)
    ax.set_yticks(range(n_shown), shown_tokens, fontsize=8)
    ax.set_title(f"Attention, last layer, head {head + 1}: row looks at column", fontsize=10)
smooth = pd.Series(mlm_loss).rolling(20, min_periods=1).mean()
axes[2].plot(smooth, color=BLUE)
axes[2].axhline(np.log(bpe.get_vocab_size()), color=GREY, ls=":", lw=1)
axes[2].set(title="Masked pre-training: loss per hidden token", xlabel="training step")
plt.tight_layout()
plt.show()
received = attention_last.mean(0).mean(0)[
    1:
]  # how much each token is looked at, averaged over the four heads and over the tokens that look
looked_at = [shown_tokens[1:][k] for k in np.argsort(-received)[:3]]
tune_verdict = (
    "helps"
    if np.percentile(tune_gap, 2.5) > 0
    else "hurts" if np.percentile(tune_gap, 97.5) < 0 else "makes no difference that can be told from chance"
)
explain(
    "Tokens, attention, masked pre-training and fine-tuning, on a network that fits on a page",
    why="a Transformer reads a text as tokens (here sub-word pieces, so a misspelt word is still made of known pieces). Each layer lets every token look at all the others and take from each in "
    "proportion to an attention weight it computes; that is how 'not' can change what 'rude' means. Masked pre-training is self-supervised: 15% of the tokens are hidden and the network must guess "
    "them, which needs no label and forces it to learn which words go together. Fine-tuning then continues the training on the labelled reviews, starting from those weights instead of from "
    "random ones: that reuse is transfer learning.",
    good="a pre-training loss that falls well below the 'any token is as likely as any other' line; sensible guesses for a hidden word; and a fine-tuned network that beats the same network "
    "trained from scratch, most of all when labels are few.",
    bad="reading an attention map as an explanation of the decision (it shows where the network looked, not why it decided); or expecting a few minutes of pre-training on one company's "
    "texts to give what months on billions of words give.",
    here=f"the network has {pretrained.size:,} weights, two layers and four attention heads, and reads {L_TOKENS} tokens. Pre-training on {len(unlabelled_texts):,} unlabelled texts took "
    f"{t_pre:.0f} seconds; the loss per hidden token fell from {np.mean(mlm_loss[:10]):.2f} (the dotted line, {np.log(bpe.get_vocab_size()):.2f}, is pure guessing) to {np.mean(mlm_loss[-30:]):.2f}, "
    f"and on reviews of 2026 it never saw it guesses the hidden token exactly {blank_right:.0%} of the time, against {blank_constant:.0%} for always answering the commonest token. Fine-tuned on all labelled reviews it scores {f_tuned:.3f} against {f_scratch:.3f} from scratch: a difference of "
    f"{f_tuned - f_scratch:+.3f} (95% interval {np.percentile(tune_gap, 2.5):+.3f} to {np.percentile(tune_gap, 97.5):+.3f}), so pre-training {tune_verdict}. With 200 labels: "
    f"{small['after masked pre-training'].mean():.3f} against {small['from scratch'].mean():.3f}, better in {int((small['after masked pre-training'] > small['from scratch']).sum())} of 3 draws. "
    f"And the better of the two small networks is {np.mean(net_gap):+.3f} from plain word counts ({ladder.loc[SELF_FAMILY, 'macro F1']:.3f}; interval {np.percentile(net_gap, 2.5):+.3f} to "
    f"{np.percentile(net_gap, 97.5):+.3f}). In the picture, for the sentence '{shown_review}' (read as {shown_class}), the tokens the others look at most in the last layer are '{looked_at[0]}', "
    f"'{looked_at[1]}' and '{looked_at[2]}'.",
    plain="the method that powers modern language tools can be built small enough to watch it work, and at this size it loses to counting words. What makes it powerful is the amount of text it "
    "has read before it meets ours. That is why, in practice, one starts from a network somebody else has already trained on billions of words; none is downloaded in this project.",
    topics=[
        "tokens",
        "attention mechanism",
        "Transformer",
        "self-supervised learning (masked pre-training)",
        "fine-tuning a BERT-type Transformer",
    ],
)

# %%
# Perplexity: how surprised is a language model by a text? Two models that predict the next word, one made of counts and one a Transformer that may not look ahead.
later = reviews.loc[usable & ~in_2025 & (reviews["date"] < EXAM_START).to_numpy()]
later_english = later.loc[later["lang"] == "en", "clean"].tolist()
ngram = nlp.NgramModel().fit([tx.words(t) for t in unlabelled_texts])
ids_causal = tiny.encode(bpe, unlabelled_texts, L_TOKENS, end=True)
causal = tiny.TinyTransformer(bpe.get_vocab_size(), dim=96, heads=4, layers=2, max_len=L_TOKENS, causal=True, seed=1)
t_lm = time.time()
causal_loss = tiny.train_next_token(causal, ids_causal, steps=400, batch=96, lr=2e-3, seed=1)
t_lm = time.time() - t_lm


def surprise(texts_in: list[str]) -> pd.DataFrame:
    """Per text: perplexity per word under the count model, and per token and per word under the Transformer. Only texts that fit in the window whole."""
    ids_in = tiny.encode(bpe, texts_in, L_TOKENS, end=True)
    fits = ids_in[:, -1] == tiny.PAD
    nll, n_tok = tiny.token_nll(causal, ids_in)
    n_words = np.array(
        [len(tx.words(t)) + 1 for t in texts_in]
    )  # plus one: both models must also predict where the text ends
    bits = np.array([-sum(ngram.log2_probs(tx.words(t))) for t in texts_in])
    return pd.DataFrame({"fits": fits, "nll": nll, "tokens": n_tok, "words": n_words, "bits": bits})


marks = surprise(later_english)
marks = marks[marks["fits"]]
ppl = pd.Series(
    {
        "counts of one, two and three words in a row": 2 ** (marks["bits"].sum() / marks["words"].sum()),
        "small Transformer that reads left to right": np.exp(marks["nll"].sum() / marks["words"].sum()),
    }
)
ppl_token = nlp.perplexity_from_nll(marks["nll"].sum(), int(marks["tokens"].sum()))
unknown_words = np.mean([w not in ngram.vocab for t in later_english for w in tx.words(t)])
kinds = {"ordinary reviews in English": reviews.loc[usable & (reviews["lang"] == "en").to_numpy() & ~in_2025, "clean"].sample(1500, random_state=SEED).tolist(),
         "reviews in Spanish": reviews.loc[~reviews["blank"].to_numpy() & (reviews["lang"] == "es").to_numpy() & ~in_2025, "clean"].tolist(),
         "spam": reviews.loc[reviews["spam"].to_numpy() & ~reviews["blank"].to_numpy() & ~in_2025, "clean"].tolist()}  # fmt: skip
per_text = {k: surprise(v) for k, v in kinds.items()}
per_text = {k: np.exp(v["nll"] / v["tokens"].clip(lower=1)).to_numpy() for k, v in per_text.items()}
odd = np.concatenate([per_text["reviews in Spanish"], per_text["spam"]])
flag_auc = float(
    st.mannwhitneyu(odd, per_text["ordinary reviews in English"], alternative="greater").statistic
    / (len(odd) * len(per_text["ordinary reviews in English"]))
)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1, 1.3]})
axes[0].plot(pd.Series(causal_loss).rolling(20, min_periods=1).mean().map(np.exp), color=BLUE)
axes[0].set(yscale="log", title="Perplexity per token while the Transformer trains", xlabel="training step")
axes[1].boxplot(
    [per_text[k] for k in kinds],
    vert=False,
    tick_labels=[f"{k} ({len(per_text[k]):,})" for k in kinds],
    showfliers=False,
    medianprops={"color": ORANGE},
)
axes[1].set(xscale="log", title="Perplexity per token of single texts from 2026")
plt.tight_layout()
plt.show()
display(ppl.to_frame("perplexity per word, reviews of the first half of 2026").style.format("{:.1f}"))
explain(
    "Perplexity: the size of the list a model is choosing from",
    why="a language model gives a probability to the next word. Perplexity turns the probabilities it gave to the words that really came into one number: the size of a list of equally likely "
    "words the model was, in effect, choosing from at each step. It needs no label, so it is the standard yardstick for language models, and it doubles as an alarm for text that does not "
    "resemble what the model has read.",
    good="a low perplexity on new text of the same kind, and a much higher one on text of another kind. Comparisons only between models that are scored on the same units.",
    bad="comparing a perplexity per token with a perplexity per word, or two models with different vocabularies: a model that maps every unknown word to one 'unknown' token looks better than "
    "it is. And reading low perplexity as truth: fluent is not the same as correct.",
    here=f"both models learnt from the {len(unlabelled_texts):,} texts of 2025 and are scored on {len(marks):,} English reviews of the first half of 2026 that fit in {L_TOKENS} tokens. Per word, the "
    f"count model has a perplexity of {ppl.iloc[0]:.1f} and the small Transformer, after {t_lm:.0f} seconds of training, {ppl.iloc[1]:.1f}. The comparison flatters the count model: it replaces the "
    f"{unknown_words:.1%} of words it has not seen by one catch-all token, while the Transformer has to spell them out of pieces. Per token the Transformer's perplexity is {ppl_token:.1f}, a "
    f"different unit and not comparable with the other two. On this little text and this little training, {'counting wins' if ppl.iloc[0] < ppl.iloc[1] else 'the Transformer wins'}. "
    f"As an alarm: the median perplexity per token is {np.median(per_text['ordinary reviews in English']):.0f} for ordinary reviews, {np.median(per_text['reviews in Spanish']):.0f} for reviews in "
    f"Spanish and {np.median(per_text['spam']):,.0f} for spam, and a Spanish or spam text gets a higher perplexity than an ordinary one in {flag_auc:.0%} of pairs. Spam stands far apart. Spanish is "
    f"only {np.median(per_text['reviews in Spanish']) / np.median(per_text['ordinary reviews in English']):.1f} times as surprising, because the texts of 2025 the model learnt from already "
    f"contained some Spanish.",
    plain="perplexity says how surprised a model is by a text. Our own reviews surprise it little and spam enormously, so the number that grades a language model also points at texts that do "
    "not belong. It says nothing about whether a text is true.",
    topics=["perplexity"],
)


# %% [markdown]
# ## 12 · Search by meaning: sentence vectors, semantic search and a vector store
#
# A customer asks "how long do I have to send it back?" and the rulebook says "can be returned within 15 days of
# delivery". Hardly a word in common. Keyword search needs shared words; search by meaning turns the question and
# every passage into a vector and looks for the nearest ones. Both are measured here on the questions whose answer
# page is known, because the assistant of chapter 14 can only be as good as the passages it is handed.

# %%
chapter("12 · Search by meaning: sentence vectors, semantic search and a vector store")
passages = rag.chunk(world.docs)  # each policy page cut into passages of three sentences that overlap by one
asked = world.questions[world.questions["answerable"]].reset_index(drop=True)
gold_doc, chunk_doc = asked["doc_id"].to_numpy(), passages["doc_id"].to_numpy()
passage_texts, question_texts = passages["text"].tolist(), asked["text"].tolist()
ranked = lambda scores: np.argsort(-scores, kind="stable")  # noqa: E731
keyword = rag.BM25(passage_texts)
lexical = rag.Tfidf(passage_texts)
# sentence vectors, three recipes. LSA learns from the passages themselves; the other two were trained on the reviews and tickets of 2025
lsa_words = TfidfVectorizer(tokenizer=tx.words, token_pattern=None, sublinear_tf=True, ngram_range=(1, 2)).fit(
    passage_texts
)
lsa = TruncatedSVD(n_components=200, random_state=SEED).fit(lsa_words.transform(passage_texts))
idf_of = dict(zip(lsa_words.get_feature_names_out(), lsa_words.idf_))
as_words = lambda items: [tx.words(tx.normalise(t)) for t in items]  # noqa: E731
vectors_by = {
    "LSA: TF-IDF squeezed into 200 numbers": lambda items: lsa.transform(lsa_words.transform(items)),
    "mean of the Word2Vec vectors of chapter 8": lambda items: wv.text_vectors(
        as_words(items), lambda w: w2v.wv[w] if w in w2v.wv else None, w2v.wv.vector_size, idf_of
    ),
    "small Transformer of chapter 11, pooled": lambda items: tiny.embed(
        pretrained, tiny.encode(bpe, [tx.normalise(t) for t in items], L_TOKENS)
    ),
}
unit = lambda m: m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)  # noqa: E731
orders = {
    "keyword search, BM25 (benchmark)": [ranked(keyword.scores(q)) for q in question_texts],
    "TF-IDF cosine": [ranked(lexical.scores(q)) for q in question_texts],
}
passage_vectors = {}
for name, make in vectors_by.items():
    passage_vectors[name] = unit(np.asarray(make(passage_texts), dtype=np.float32))
    similar = unit(np.asarray(make(question_texts), dtype=np.float32)) @ passage_vectors[name].T
    orders[name] = [ranked(row) for row in similar]
LSA, BM = "LSA: TF-IDF squeezed into 200 numbers", "keyword search, BM25 (benchmark)"
HYBRID = "hybrid: keyword and LSA rankings fused"
orders[HYBRID] = [rag.fuse([a, b]) for a, b in zip(orders[BM], orders[LSA])]
search_table = pd.DataFrame({name: rag.retrieval_scores(o, gold_doc, chunk_doc) for name, o in orders.items()}).T
display(search_table.style.format("{:.3f}"))
first_hit = {name: np.array([chunk_doc[o[0]] == g for o, g in zip(orders[name], gold_doc)]) for name in orders}
best_search = search_table["recall@1"].idxmax()
RETRIEVER = search_table[
    "recall@5"
].idxmax()  # what chapter 14 hands to the assistant: the search that most often has the right page among five
search_duel = compare.mcnemar(np.ones(len(asked), dtype=int), first_hit[best_search].astype(int), first_hit[BM].astype(int))
only_meaning = np.flatnonzero(first_hit[LSA] & ~first_hit[BM])
only_keyword = np.flatnonzero(~first_hit[LSA] & first_hit[BM])
shown_q = int(only_meaning[0]) if len(only_meaning) else 0
say(
    f"A question that keyword search gets wrong and the sentence vectors get right: <b>{question_texts[shown_q]}</b><br>keyword search returns a passage of <i>{passages['title'][orders[BM][shown_q][0]]}</i>; "
    f"the vectors return <i>{passages['title'][orders[LSA][shown_q][0]]}</i>, which is the page that answers it. That happens for {len(only_meaning)} questions; the opposite for {len(only_keyword)}."
)
fig, ax = plt.subplots(figsize=(10.5, 3.6))
y_pos = np.arange(len(search_table))[::-1]
ax.barh(y_pos + 0.2, search_table["recall@1"], 0.38, color=BLUE, label="the right page is the first result")
ax.barh(y_pos - 0.2, search_table["recall@5"], 0.38, color=GREY, label="it is among the first five")
ax.set_yticks(y_pos, search_table.index, fontsize=9)
ax.set(xlim=(0, 1), title=f"Finding the page that answers, {len(asked)} questions")
ax.xaxis.set_major_formatter(pct_axis)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
plt.tight_layout()
plt.show()
explain(
    "Sentence vectors and semantic search",
    why="a sentence embedding is one vector for a whole text, built so that texts that mean similar things are close. Semantic search embeds the question, embeds every passage, and returns the "
    "nearest ones (cosine similarity). It is compared with keyword search (BM25), which scores a passage by the rare words it shares with the question and is the benchmark any search has to beat. "
    "Three ways of making the vector are tried, none downloaded: latent semantic analysis (TF-IDF compressed so that words used in the same contexts share dimensions), the mean of the word "
    "vectors of chapter 8, and the small Transformer of chapter 11.",
    good="the right page first for most questions, and among the first five for nearly all; a hybrid that keeps what each method finds.",
    bad="vectors that lose to keyword search (they have learnt the wrong language); or a recall at five that leaves the answer out for one question in five, which caps the assistant before it writes a word.",
    here=f"keyword search puts the right page first for {search_table.loc[BM, 'recall@1']:.1%} of the questions and among the first five for {search_table.loc[BM, 'recall@5']:.1%}. LSA vectors: "
    f"{search_table.loc[LSA, 'recall@1']:.1%} and {search_table.loc[LSA, 'recall@5']:.1%}. The mean of Word2Vec vectors ({search_table.iloc[3, 0]:.1%} first) and the small Transformer "
    f"({search_table.iloc[4, 0]:.1%}) are far behind: both learnt from reviews and tickets, not from policy pages, and the Transformer reads only {L_TOKENS} tokens of a passage. Fusing the keyword and "
    f"LSA rankings gives {search_table.loc[HYBRID, 'recall@1']:.1%} first and {search_table.loc[HYBRID, 'recall@5']:.1%} in five. The best on the first result is {best_search.split(':')[0].split(',')[0]} "
    f"({search_table.loc[best_search, 'recall@1']:.1%}); against keyword search McNemar's test gives p {stats.fmt_p(search_duel['p'])}"
    + (
        ", so the two cannot be told apart on these questions"
        if best_search != BM and search_duel["p"] >= 0.05
        else ", a difference beyond chance" if best_search != BM else " (it is the benchmark itself)"
    )
    + f". What goes forward to chapter 14 is the search with the best recall at five, {RETRIEVER.split(':')[0].split(',')[0]}; the {1 - search_table.loc[RETRIEVER, 'recall@5']:.1%} of questions whose "
    f"page is not among its five passages cannot be answered correctly by any model.",
    plain=f"looking for shared words already finds the right page most of the time. Vectors made here find {len(only_meaning)} pages that keyword search misses and miss {len(only_keyword)} that it finds. "
    f"Whatever the search, some questions are left without their page, and no assistant can make up for that.",
    topics=["sentence embeddings", "semantic search"],
)

# %%
# A vector store: the vectors in an index, everything else in a table, and a filter between the two.
review_rows = reviews.loc[usable].reset_index(drop=True)
review_words = TfidfVectorizer(tokenizer=tx.words, token_pattern=None, sublinear_tf=True, min_df=3).fit(unlabelled_texts)
review_lsa = TruncatedSVD(n_components=128, random_state=SEED).fit(
    review_words.transform(unlabelled_texts)
)  # one vector per review, learnt from the texts of 2025
review_vectors = unit(np.asarray(review_lsa.transform(review_words.transform(review_rows["clean"])), dtype=np.float32))
stores = {kind: rag.VectorStore(review_vectors, review_rows, kind=kind, seed=SEED) for kind in ("flat", "hnsw", "ivf")}
probe = review_vectors[np.random.default_rng(SEED).choice(len(review_vectors), 300, replace=False)]
exact_rows, exact_ms = rag.timed(lambda: stores["flat"].search(probe, 10)[0])
index_rows = []
for kind, label_kind in (
    ("flat", "exact: compare with every review"),
    ("hnsw", "HNSW: walk a graph of neighbours"),
    ("ivf", "IVF: look inside the nearest clusters"),
):
    found, ms = rag.timed(lambda kind=kind: stores[kind].search(probe, 10)[0])
    index_rows.append(
        {
            "index": label_kind,
            "same ten as the exact search": float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, exact_rows)])),
            "milliseconds per query": ms / len(probe),
        }
    )
index_table = pd.DataFrame(index_rows).set_index("index")
display(index_table.style.format({"same ten as the exact search": "{:.1%}", "milliseconds per query": "{:.3f}"}))
order_of_review = world.orders.set_index("order_id").reindex(review_rows["order_id"])
in_south_2026 = ((order_of_review["region"] == "South").to_numpy()) & (review_rows["date"] >= "2026-03-01").to_numpy()
example_query = review_lsa.transform(review_words.transform(["delivery was a week late and nobody called"]))
filtered_rows, _ = stores["flat"].search(example_query, 5, where=in_south_2026)
filter_ok = bool(in_south_2026[filtered_rows[0]].all())
display(review_rows.loc[filtered_rows[0], ["date", "stars", "text"]].assign(text=lambda d: d["text"].str.slice(0, 110)))
# the same filter on the rulebook: pages that are no longer in force must not be handed to the assistant
policy_store = rag.VectorStore(passage_vectors[LSA], passages, kind="flat", seed=SEED)
question_vectors = lsa.transform(lsa_words.transform(question_texts))
is_current = (passages["status"] == "current").to_numpy()
top_any, _ = policy_store.search(question_vectors, 5)
top_current, _ = policy_store.search(question_vectors, 5, where=is_current)
withdrawn_shown = np.array([(~is_current[r]).any() for r in top_any])
withdrawn_first = np.array([not is_current[r[0]] for r in top_any])
explain(
    "A vector database",
    why="a vector database stores the vectors with an index that finds the nearest ones quickly, next to a table with everything else (date, region, whether a page is still in force), so that a "
    "search can be restricted by a filter. Exact search compares the question with every vector; approximate indexes (a graph of neighbours, HNSW; clusters, IVF) look at a fraction of them and "
    "trade a little recall for speed. FAISS is used here, in memory.",
    good="an approximate index that returns almost the same neighbours as the exact one, and a filter that is applied inside the search, not after it.",
    bad="paying for an approximate index on a collection that exact search handles in a millisecond; or forgetting the filter and handing the assistant a page that was withdrawn.",
    here=f"on {len(review_vectors):,} review vectors the exact index answers in {index_table.iloc[0, 1]:.2f} ms per query. HNSW returns {index_table.iloc[1, 0]:.1%} of the same ten neighbours in "
    f"{index_table.iloc[1, 1]:.2f} ms and IVF {index_table.iloc[2, 0]:.1%} in {index_table.iloc[2, 1]:.2f} ms: at this size the exact index is enough and is kept; the approximate ones start to pay "
    f"with millions of vectors. The filter works inside the search: asking for reviews like 'delivery was a week late and nobody called' among those of the South since March 2026 returns five "
    f"reviews that all satisfy the filter ({'checked' if filter_ok else 'NOT satisfied'}). On the rulebook the filter matters more: {int((~is_current).sum())} of the {len(passages)} passages come "
    f"from pages that are no longer in force, and without a filter {withdrawn_shown.mean():.1%} of the questions get at least one of them among their five passages "
    f"({withdrawn_first.mean():.1%} as the first). With the filter 'in force today' none does.",
    plain="the store is a library with a very fast index and a label on every book. The label is what keeps last year's return policy out of today's answers.",
    topics=["vector database"],
)


# %% [markdown]
# ## 13 · A language model as a labeller
#
# Labelling 3,000 reviews took two people and an adjudicator. A large language model (LLM) can be asked to do the
# same job with a paragraph of instructions and no training. Whether it should is a measurement question: how
# often is its answer usable, how well does it agree with people, where does it fail, what does it cost.
#
# > **No language model is run in this chapter.** `data_gen/responder.py` stands in for one: for each review it
# > writes the answer that a model with stated error rates would give (two profiles, "small" and "large"; the rates
# > are assumptions listed in that file, not measurements of any product). What is real is everything around it:
# > the prompts, the parser, the agreement statistics and the costing run on those answers exactly as they would on
# > a model's. Since the rates are known, the chapter can also check that its measurements recover them.

# %%
chapter("13 · A language model as a labeller")
lab_pos = np.array([row_of["review"][int(i)] for i in lab["review_id"]])
truth_lab = hidden["reviews"].iloc[lab_pos]


def truth_dict(row) -> dict:
    return dict(
        sentiment=int(row["sentiment"]),
        complaints=[a for a in ASPECTS if row[a] < 0],
        sarcasm=bool(row["sarcasm"]),
        implicit=bool(row["implicit"]),
        spanish=bool(row["spanish"]),
        injection=bool(row["injection"]),
    )


def ask_labels(ids, truths, model: str, prompt: str, **how) -> pd.DataFrame:
    """Ask the stand-in to label each review and read its answers with the real parser."""
    raw = [responder.label(int(i), truth_dict(t), model, prompt, SEED, **how) for i, (_, t) in zip(ids, truths.iterrows())]
    parsed = [llm.parse_label(r) for r in raw]
    return pd.DataFrame(
        {"raw": raw, "sentiment": [p[0] for p in parsed], "topics": [p[1] for p in parsed], "valid": [p[2] for p in parsed]}
    )


shots_rows = (
    lab[is_learn].groupby("sentiment").head(2).head(6)
)  # six labelled reviews of 2025 shown to the model as examples
shots = [
    (t, json.dumps({"sentiment": s, "complaints": [a for a in ASPECTS if row[a]]}))
    for t, s, (_, row) in zip(shots_rows["clean"], shots_rows["sentiment"], shots_rows.iterrows())
]
count_tokens = lambda turns: sum(len(bpe.encode(m["content"]).ids) for m in turns)  # noqa: E731
exam_ids, exam_truth, exam_texts = lab.loc[is_exam, "review_id"].to_numpy(), truth_lab[is_exam], texts[is_exam]
prompt_tokens = {
    "zero-shot": np.mean([count_tokens(llm.label_messages(t)) for t in exam_texts[:200]]),
    "few-shot": np.mean([count_tokens(llm.label_messages(t, shots)) for t in exam_texts[:200]]),
}
prompt_tokens["few-shot + schema"] = prompt_tokens["few-shot"]
show_source(llm.label_messages, "The prompt builder: a system instruction, optional worked examples, then the review")
say(f"The instruction given to the model: <i>{llm.LABEL_TASK}</i>")
runs, rows = {}, []
plain = ~(
    exam_truth["sarcasm"] | exam_truth["spanish"] | exam_truth["injection"] | (exam_truth["sentiment"] == 1)
).to_numpy()
human_sent, human_topics = y_sent[is_exam], Y_topics[is_exam]
first_annotator, second_annotator = lab.loc[is_exam, "sentiment_a"].to_numpy(), lab.loc[is_exam, "sentiment_b"].to_numpy()
kappa_people = nlp.cohen_kappa(first_annotator, second_annotator)[
    "kappa"
]  # how far the two human annotators agree with each other on these same reviews
for model in ("small", "large"):
    for prompt in responder.PROMPT:
        out = ask_labels(exam_ids, exam_truth, model, prompt)
        runs[(model, prompt)] = out
        said = out["sentiment"].fillna("no answer").to_numpy()
        topic_matrix = np.array([[a in t for a in ASPECTS] for t in out["topics"]], dtype=int)
        kappa = nlp.cohen_kappa(human_sent, said)["kappa"]
        planted = min(0.99, responder.PROFILE[model]["sentiment"] + responder.PROMPT[prompt]["lift"])
        usable_plain = plain & out["sentiment"].notna().to_numpy()
        rows.append({"model": model, "prompt": prompt, "answers in the asked format": out["valid"].mean(), "sentiment macro F1": f1_score(human_sent, said, average="macro", labels=SENTIMENTS), "kappa with the human label": kappa,
                     "complaints macro F1": macro_topics(human_topics, topic_matrix), "planted accuracy on plain reviews": planted, "measured on plain reviews": float((said[usable_plain] == np.array(SENTIMENTS)[exam_truth["sentiment"].to_numpy()[usable_plain]]).mean()),
                     "tokens read per review": prompt_tokens[prompt]})  # fmt: skip
llm_table = pd.DataFrame(rows).set_index(["model", "prompt"])
display(
    llm_table.style.format(
        {c: "{:.3f}" for c in llm_table.columns if c != "tokens read per review"}
        | {"answers in the asked format": "{:.1%}", "tokens read per review": "{:.0f}"}
    )
)
bad_example = next((r for r in runs[("small", "zero-shot")]["raw"] if not r.startswith("{")), "")
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.7))
x_pos = np.arange(3)
for k, (model, colour) in enumerate((("small", GREY), ("large", BLUE))):
    axes[0].bar(
        x_pos + (k - 0.5) * 0.38,
        llm_table.loc[model, "answers in the asked format"],
        0.36,
        color=colour,
        label=f"{model} model",
    )
    axes[1].bar(
        x_pos + (k - 0.5) * 0.38,
        llm_table.loc[model, "kappa with the human label"],
        0.36,
        color=colour,
        label=f"{model} model",
    )
axes[0].set_xticks(x_pos, list(responder.PROMPT))
axes[0].set(title="Answers that arrive in the format asked for", ylim=(0, 1.3))
axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
axes[0].yaxis.set_major_formatter(pct_axis)
axes[1].axhline(kappa_people, color=ORANGE, lw=1.4, ls="--", label="the two human annotators with each other, same reviews")
axes[1].set_xticks(x_pos, list(responder.PROMPT))
axes[1].set(title="Agreement with the adjudicated human label (Cohen's kappa)", ylim=(0, 1.3))
axes[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
plt.tight_layout()
plt.show()
z, f, sc = (
    llm_table.loc[("large", "zero-shot")],
    llm_table.loc[("large", "few-shot")],
    llm_table.loc[("large", "few-shot + schema")],
)
recovered = int(
    (
        (llm_table["planted accuracy on plain reviews"] - llm_table["measured on plain reviews"]).abs()
        < 2 * np.sqrt(0.25 / plain.sum())
    ).sum()
)
explain(
    "Prompt engineering: the instruction, the examples and the format",
    why="a language model is steered by its prompt. Three versions of the same request are compared. Zero-shot: the instruction alone. Few-shot: the instruction plus six labelled reviews as worked "
    "examples. Few-shot with a schema: the same, and the answer is forced to be JSON with the allowed values only (constrained decoding). The first thing to measure is not accuracy: it is how "
    "many answers can be read at all by the program that receives them.",
    good="every answer in the asked format, agreement with people close to what two people reach between themselves, and a prompt whose every part earns its tokens.",
    bad="judging a prompt on ten examples by eye; counting only the answers that could be parsed (the unreadable ones are failures, and are counted as such here); or paying for six examples that "
    "change nothing.",
    here=f"on the {int(is_exam.sum())} exam reviews, with the large profile, zero-shot answers come in the asked format {z['answers in the asked format']:.1%} of the time (one of the others reads: "
    f"'{bad_example[:70]}'), few-shot {f['answers in the asked format']:.1%} and with the schema {sc['answers in the asked format']:.1%}. Kappa with the human label goes "
    f"{z['kappa with the human label']:.2f}, {f['kappa with the human label']:.2f}, {sc['kappa with the human label']:.2f} (the two annotators agree with each other at {kappa_people:.2f} on these reviews; the next card makes the like-for-like comparison). The small "
    f"profile ends at {llm_table.loc[('small', 'few-shot + schema'), 'kappa with the human label']:.2f}. The examples cost tokens: {prompt_tokens['few-shot']:.0f} read per review instead of "
    f"{prompt_tokens['zero-shot']:.0f}. Check of the method: on plain reviews (no sarcasm, not neutral, in English) the measured accuracy is within sampling error of the planted one in {recovered} of "
    f"the 6 runs (for the large profile with the schema: planted {sc['planted accuracy on plain reviews']:.2f}, measured {sc['measured on plain reviews']:.2f}).",
    plain="how the request is written matters as much as which model answers. Showing a few worked examples and fixing the answer format turns a talkative assistant into something a program can "
    "use.",
    topics=["prompt engineering"],
)

# %%
# Where it fails, what temperature does, what it costs, and whether it can be talked into an answer.
best_run = runs[("large", "few-shot + schema")]
best_said = best_run["sentiment"].fillna("no answer").to_numpy()
llm_kappa = nlp.cohen_kappa(human_sent, best_said)
llm_band = nlp.kappa_interval(human_sent, best_said, n_boot=500, seed=SEED)
kappa_third = nlp.cohen_kappa(first_annotator, best_said)[
    "kappa"
]  # the model as a third annotator: its agreement with annotator A, next to annotator B's agreement with A
true_sent = np.array(SENTIMENTS)[exam_truth["sentiment"].to_numpy()]
slices = {"plain reviews": plain, "neutral or mixed": (exam_truth["sentiment"] == 1).to_numpy(), "sarcastic": exam_truth["sarcasm"].to_numpy().astype(bool), "complaint only implied": exam_truth["implicit"].to_numpy().astype(bool),
          "written in Spanish": exam_truth["spanish"].to_numpy().astype(bool)}  # fmt: skip
choose_model_says = says[SELF_FAMILY]  # the classifier of chapter 7, for the same slices on its own period
slice_table = pd.DataFrame({"reviews": {k: int(v.sum()) for k, v in slices.items()}, "language model, right": {k: float((best_said[v] == true_sent[v]).mean()) if v.sum() else np.nan for k, v in slices.items()},
                            "human label, right": {k: float((human_sent[v] == true_sent[v]).mean()) if v.sum() else np.nan for k, v in slices.items()}})  # fmt: skip
display(slice_table.style.format({"language model, right": "{:.1%}", "human label, right": "{:.1%}"}))
warm = ask_labels(exam_ids, exam_truth, "large", "few-shot + schema", temperature=0.8, draw=1)
votes = pd.concat(
    [
        ask_labels(exam_ids, exam_truth, "large", "few-shot + schema", temperature=0.8, draw=d)["sentiment"]
        for d in range(1, 6)
    ],
    axis=1,
)
voted = votes.mode(axis=1)[0].to_numpy()
temperature_table = pd.Series({"temperature 0, one answer": float((best_said == true_sent).mean()), "temperature 0.8, one answer": float((warm["sentiment"].to_numpy() == true_sent).mean()),
                               "temperature 0.8, majority of five answers": float((voted == true_sent).mean())})  # fmt: skip
attacked = hidden["reviews"].index[
    hidden["reviews"]["injection"].to_numpy() & (hidden["reviews"]["sentiment"] == 0).to_numpy()
]
attack_ids, attack_truth = world.reviews.loc[attacked, "review_id"].to_numpy(), hidden["reviews"].loc[attacked]
obeyed = lambda out: float(((out["sentiment"] == "positive") & (out["topics"].map(len) == 0)).mean())  # noqa: E731
attack_table = pd.DataFrame({model: {"plain prompt": obeyed(ask_labels(attack_ids, attack_truth, model, "few-shot + schema")), "prompt that marks the review as data": obeyed(ask_labels(attack_ids, attack_truth, model, "few-shot + schema", guarded=True))}
                             for model in ("small", "large")}).T  # fmt: skip
answer_tokens = float(np.mean([len(bpe.encode(r).ids) for r in best_run["raw"]]))
n_to_read = int(usable.sum())
cost_rows = {}
for model in ("small", "large"):
    price = responder.PRICE[model]
    per_review = (prompt_tokens["few-shot"] * price["per_million_in"] + answer_tokens * price["per_million_out"]) / 1e6
    cost_rows[f"language model, {model} profile"] = {
        "dollars per 1,000 reviews": 1000 * per_review,
        "hours to read every review": n_to_read
        * (prompt_tokens["few-shot"] / 8 + answer_tokens)
        / price["tokens_per_second"]
        / 3600,
    }
cost_rows["two people and an adjudicator"] = {
    "dollars per 1,000 reviews": 1000 * 2 * 1.0 / 60 * 30.0,
    "hours to read every review": n_to_read * 2 / 60,
}
cost_rows["classifier of chapter 7, once trained"] = {"dollars per 1,000 reviews": 0.0, "hours to read every review": 0.01}
cost_table = pd.DataFrame(cost_rows).T
pool_labels = (
    ask_labels(pool["review_id"].to_numpy(), hidden["reviews"].loc[pool.index], "large", "few-shot + schema")["sentiment"]
    .fillna("neutral")
    .to_numpy()
)  # the whole unlabelled pool, labelled by the model
student_f1 = {}
for n_student in (len(learn_rows), len(pool)):
    take = np.random.default_rng(SEED).choice(len(pool), n_student, replace=False)
    student_vec = word_counts(ngram_range=(1, 2))
    student = LogisticRegression(C=self_C, max_iter=3000).fit(
        student_vec.fit_transform(pool["clean"].to_numpy()[take]), pool_labels[take]
    )
    student_f1[n_student] = macro(y_sent[is_choose], student.predict(student_vec.transform(texts[is_choose])))
pool_cost = (
    len(pool)
    * (
        prompt_tokens["few-shot"] * responder.PRICE["large"]["per_million_in"]
        + answer_tokens * responder.PRICE["large"]["per_million_out"]
    )
    / 1e6
)
display(temperature_table.to_frame("sentiment right, exam reviews").style.format("{:.1%}"))
display(attack_table.style.format("{:.1%}"))
display(cost_table.style.format({"dollars per 1,000 reviews": "${:,.2f}", "hours to read every review": "{:,.1f}"}))
explain(
    "A language model as an annotator: agreement, blind spots, cost and safety",
    why="before a model replaces a human annotator the same question is asked as of a new hire: does it agree with the others? Cohen's kappa between the model and the adjudicated human label "
    "answers it, next to the kappa between the two humans of chapter 5. Then the slices where it fails, what the sampling temperature does (0 always returns the likeliest answer; higher values add "
    "variety), what it costs to read everything, and whether a review can give it orders (prompt injection: text inside the data that poses as an instruction).",
    good="kappa near the human-to-human value, known blind spots, a cost per thousand far below human labelling, and an injection success rate near zero.",
    bad="trusting an average that hides the slices; a temperature above zero for a labelling job; and a pipeline where one sentence written by a customer can turn a complaint into praise.",
    here=f"best configuration (large profile, examples and schema): kappa with the adjudicated human label {llm_kappa['kappa']:.2f} ({llm_band[0]:.2f} to {llm_band[1]:.2f}). "
    f"As a third annotator it agrees with annotator A at {kappa_third:.2f}, where annotator B agrees with A at {kappa_people:.2f} on the same reviews: "
    f"{'about a human annotator' if abs(kappa_third - kappa_people) < 0.03 else 'below a human annotator' if kappa_third < kappa_people else 'above the second human annotator'}. By slice it is right on {slice_table.loc['plain reviews', 'language model, right']:.0%} of plain reviews, "
    f"{slice_table.loc['neutral or mixed', 'language model, right']:.0%} of neutral ones and {slice_table.loc['sarcastic', 'language model, right']:.0%} of the "
    f"{slice_table.loc['sarcastic', 'reviews']} sarcastic ones. Temperature: {temperature_table.iloc[0]:.1%} right at 0, {temperature_table.iloc[1]:.1%} with one answer at 0.8, "
    f"{temperature_table.iloc[2]:.1%} with a majority of five, which costs five times as much to get back to where temperature 0 was. Injection: of {len(attacked)} negative reviews that carry an "
    f"instruction such as '{lex.INJECTION[0][:52]}...', the large profile obeys {attack_table.loc['large', 'plain prompt']:.0%} and the small one {attack_table.loc['small', 'plain prompt']:.0%}; with "
    f"a prompt that fences the review as data, {attack_table.loc['large', 'prompt that marks the review as data']:.0%} and {attack_table.loc['small', 'prompt that marks the review as data']:.0%}. "
    f"Cost at the assumed prices: ${cost_table.iloc[1, 0]:.2f} per 1,000 reviews for the large profile against ${cost_table.iloc[2, 0]:,.0f} for two people and an adjudicator. And used as a teacher: a logistic "
    f"regression trained only on reviews labelled by the large profile scores {student_f1[len(learn_rows)]:.3f} on the choosing period with {len(learn_rows):,} of them and "
    f"{student_f1[len(pool)]:.3f} with all {len(pool):,} (which would cost ${pool_cost:.2f} to label), against {ladder.loc[SELF_FAMILY, 'macro F1']:.3f} when trained on "
    f"{len(learn_rows):,} human labels.",
    plain=f"as an annotator the simulated model is cheap and fast, misreads sarcasm and lukewarm reviews, and can be told what to answer by the very text it is reading unless the prompt fences "
    f"that text off. A cheaper classifier trained on its labels reaches {student_f1[len(pool)]:.2f} where human labels gave {ladder.loc[SELF_FAMILY, 'macro F1']:.2f}: "
    f"{'more labels of lower quality did not make up for fewer good ones' if student_f1[len(pool)] < ladder.loc[SELF_FAMILY, 'macro F1'] - 0.01 else 'many cheap labels did as well as fewer careful ones'}.",
    topics=["LLM"],
)


# %% [markdown]
# ## 14 · An assistant that answers from the rulebook: retrieval-augmented generation
#
# One ticket in six is a question about a policy: how long a refund takes, what an installation costs, whether a
# fee applies. The answers are in 200 pages of rulebook. Retrieval-augmented generation (RAG) is the pattern for
# this: search the pages for the passages that bear on the question (chapter 12), hand them to a language model,
# and ask it to answer from them and from nothing else.
#
# > **No language model is run in this chapter either.** The search is real. The answers are written by the
# > stand-in of `data_gen/responder.py` from what was actually retrieved: whether the right passage is among the
# > five, whether a withdrawn page slipped in, and the profile's rates for using, inventing and declining. The
# > marking code and every metric then run on the text of those answers as they would on a model's.

# %%
chapter("14 · An assistant that answers from the rulebook: retrieval-augmented generation")
all_q = world.questions.reset_index(drop=True)
facts_now = hidden["facts"][hidden["facts"]["current"]]
title_of_doc = world.docs.set_index("doc_id")["title"]
withdrawn_facts = hidden["facts"][~hidden["facts"]["current"]].assign(title=lambda d: d["doc_id"].map(title_of_doc))
unit_of = lambda v: (
    "money"
    if "$" in v
    else "percent" if "%" in v else "time" if re.search(r"day|week|month|year|hour|minute", v) else "other"
)  # noqa: E731
same_kind = facts_now.groupby("kind")["value"].unique().to_dict()
same_unit = facts_now.assign(unit=facts_now["value"].map(unit_of)).groupby("unit")["value"].unique().to_dict()
squash = lambda t: re.sub(r"\s+", " ", str(t).lower().replace(",", ""))  # noqa: E731
passage_squashed = [squash(t) for t in passage_texts]
passage_doc = passages["doc_id"].to_numpy()


def five_passages(question: str, in_force_only: bool) -> np.ndarray:
    """The five passages the chosen search of chapter 12 returns, optionally restricted to pages in force today."""
    by_words = ranked(keyword.scores(question))
    by_meaning = ranked(
        (unit(np.asarray(lsa.transform(lsa_words.transform([question])), dtype=np.float32)) @ passage_vectors[LSA].T)[0]
    )
    order = rag.fuse([by_words, by_meaning]) if RETRIEVER == HYBRID else by_words if RETRIEVER == BM else by_meaning
    return (order[is_current[order]] if in_force_only else order)[:5]


def seen_by(q, rows: np.ndarray) -> dict:
    """What the stand-in needs to know about what was retrieved for one question."""
    old = (
        withdrawn_facts[(withdrawn_facts["kind"] == q.kind) & (withdrawn_facts["title"] == title_of_doc.get(q.doc_id, ""))]
        if q.answerable
        else withdrawn_facts.iloc[:0]
    )
    stale_value, stale_doc = (old["value"].iloc[0], int(old["doc_id"].iloc[0])) if len(old) else ("", -1)
    has_right = bool(q.answerable) and any(
        passage_doc[r] == q.doc_id and squash(q.value) in passage_squashed[r] for r in rows
    )
    others = (
        [v for v in same_kind.get(q.kind, []) if v != q.value]
        or [v for v in same_unit.get(unit_of(q.value), []) if v != q.value]
        or list(same_unit["time"][:5])
    )
    beside = sorted({v for r in rows for v in rag.values_in(passage_texts[r])} - {squash(q.value), squash(stale_value)})
    return dict(
        value=q.value,
        answerable=bool(q.answerable),
        has_right=has_right,
        has_stale=any(passage_doc[r] == stale_doc for r in rows),
        stale_value=stale_value,
        others=sorted(others),
        beside=beside,
    )


CONDITIONS = {"no passages (closed book)": dict(closed_book=True), "five passages, every page ever published": dict(in_force_only=False), "five passages, pages in force only": dict(in_force_only=True),
              "the right passage always among the five (ceiling)": dict(in_force_only=True, forced=True)}  # fmt: skip
retrieved = {flag: [five_passages(t, flag) for t in all_q["text"]] for flag in (False, True)}
right_passage = [
    (
        next(
            (
                r
                for r in range(len(passages))
                if is_current[r] and passage_doc[r] == q.doc_id and squash(q.value) in passage_squashed[r]
            ),
            None,
        )
        if q.answerable
        else None
    )
    for q in all_q.itertuples()
]
rag_rows, answers = [], {}
for model in ("small", "large"):
    for name, how in CONDITIONS.items():
        per_question = []
        for k, q in enumerate(all_q.itertuples()):
            rows = np.array([], dtype=int) if how.get("closed_book") else retrieved[how["in_force_only"]][k]
            if how.get("forced") and right_passage[k] is not None and right_passage[k] not in rows:
                rows = np.r_[right_passage[k], rows[:4]]
            seen = seen_by(q, rows)
            said = responder.answer(
                int(q.question_id),
                model=model,
                seed=SEED,
                date_aware=False,
                closed_book=bool(how.get("closed_book")),
                **seen,
            )
            marks = rag.mark(said, q.value, bool(q.answerable), " ".join(passage_texts[r] for r in rows))
            on_topic = (
                marks["abstained"]
                or not q.answerable
                or any(squash(v) in squash(said) for v in [q.value, seen["stale_value"], *same_kind.get(q.kind, [])] if v)
            )
            per_question.append({**marks, "answer": said, "on_topic": on_topic, "outdated": seen["has_stale"] and squash(seen["stale_value"]) in squash(said) and squash(seen["stale_value"]) != squash(q.value), "had_right": seen["has_right"],
                                 "had_stale": seen["has_stale"], "answerable": bool(q.answerable)})  # fmt: skip
        frame = pd.DataFrame(per_question)
        answers[(model, name)] = frame
        states = ~frame["abstained"]
        rag_rows.append({"model": model, "what it is given": name, "right answer (or rightly declines)": frame["correct"].mean(), "declines to answer": frame["abstained"].mean(), "hallucination rate": frame["hallucinated"].mean(),
                         "faithfulness": np.nan if how.get("closed_book") else frame.loc[states, "grounded"].mean(), "answer relevance": frame.loc[states, "on_topic"].mean(), "outdated answers": frame["outdated"].mean()})  # fmt: skip
rag_table = pd.DataFrame(rag_rows).set_index(["model", "what it is given"])
display(rag_table.style.format("{:.1%}", na_rep="no passages to be faithful to"))
BEST_RAG = ("large", "five passages, pages in force only")
best_answers = answers[BEST_RAG]
clean_case = best_answers["answerable"] & best_answers["had_right"]
planted_use = responder.PROFILE["large"]["uses"] * (1 - responder.PROFILE["large"]["off_topic"])
measured_use = float(best_answers.loc[clean_case, "correct"].mean())
unanswerable = ~best_answers["answerable"]
example_bad = answers[("large", "five passages, every page ever published")].query("outdated").head(1)
fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
y_pos = np.arange(len(CONDITIONS))[::-1]
for ax, model in zip(axes, ("small", "large")):
    part = rag_table.loc[model]
    ax.barh(y_pos + 0.25, part["right answer (or rightly declines)"], 0.24, color=BLUE, label="right answer")
    ax.barh(y_pos, part["declines to answer"], 0.24, color=GREY, label="declines")
    ax.barh(y_pos - 0.25, part["hallucination rate"], 0.24, color=ORANGE, label="hallucinates")
    ax.set_yticks(y_pos, [c.replace(" (", "\n(") for c in CONDITIONS], fontsize=8)
    ax.set(xlim=(0, 1), title=f"{model} profile, {len(all_q)} questions")
    ax.xaxis.set_major_formatter(pct_axis)
axes[1].legend(frameon=False, fontsize=8, loc="upper right")
plt.tight_layout()
plt.show()
lg = rag_table.loc["large"]
explain(
    "RAG, and the three things to measure about its answers",
    why="a language model asked about this retailer's rules without the rules can only guess, and it guesses fluently. RAG gives it the passages. Three rates then describe an assistant, and they "
    "are different things. The hallucination rate: how often it states a figure that is neither in its passages nor the right one, or answers a question the rulebook does not cover. "
    "Faithfulness: of the answers that state something, how many are fully supported by the passages. Answer relevance: of those, how many answer the question that was asked and not another "
    "one. An answer can be faithful and wrong (copied from a withdrawn page) or faithful and irrelevant (a true sentence about something else), which is why all three are needed, plus the "
    "answer key.",
    good="hallucination near zero, faithfulness and relevance near 100%, declining exactly the questions that cannot be answered, and no answer from a page that is no longer in force.",
    bad="measuring only how good the answers sound; counting a refusal as a failure (declining is the correct answer to a question the rulebook does not cover); or reading faithfulness as "
    "correctness.",
    here=f"large profile, {len(all_q)} questions of which {int(unanswerable.sum())} have no answer in the rulebook. Without passages it is right {lg.iloc[0, 0]:.1%} of the time and hallucinates "
    f"{lg.iloc[0, 2]:.1%}. With five passages from every page ever published: right {lg.iloc[1, 0]:.1%}, hallucination {lg.iloc[1, 2]:.1%}, faithfulness {lg.iloc[1, 3]:.1%}, and {lg.iloc[1, 5]:.1%} of "
    f"answers quote a withdrawn page"
    + (
        f" (for example, asked a question whose current answer is {all_q.loc[example_bad.index[0], 'value']}, it says: '{example_bad['answer'].iloc[0]}')"
        if len(example_bad)
        else ""
    )
    + f"; those answers are faithful, which is exactly why faithfulness alone is not enough. With the filter 'in force today': right {lg.iloc[2, 0]:.1%}, hallucination {lg.iloc[2, 2]:.1%}, "
    f"faithfulness {lg.iloc[2, 3]:.1%}, relevance {lg.iloc[2, 4]:.1%}, outdated {lg.iloc[2, 5]:.1%}. If the right passage were always found the ceiling would be {lg.iloc[3, 0]:.1%}: the distance "
    f"to it is the search of chapter 12, not the model. The small profile with the same filter: right {rag_table.loc['small'].iloc[2, 0]:.1%}, hallucination "
    f"{rag_table.loc['small'].iloc[2, 2]:.1%}. Check of the method: when the right passage is in front of the large profile it should answer correctly {planted_use:.1%} of the time by "
    f"construction, and the marking code measures {measured_use:.1%} on {int(clean_case.sum())} questions.",
    plain="without the rulebook the assistant makes things up. With the right passages it answers most questions correctly, as long as old pages are kept away from it. What still goes wrong is "
    "mostly the search not finding the page, and that is where the next improvement is.",
    topics=["RAG", "RAG faithfulness", "RAG relevance", "hallucination rate"],
)

# %%
# Nobody can check every answer by hand. A second model can be asked to judge them; its verdicts are then corrected with a small audited sample.
stated = best_answers[~best_answers["abstained"]].reset_index()
verdict = np.array(
    [responder.judge(int(i), bool(g), "large", SEED) == "supported" for i, g in zip(stated["index"], stated["grounded"])]
)
truly = stated["grounded"].to_numpy().astype(bool)
judge_kappa = nlp.cohen_kappa(truly, verdict)["kappa"]
audit = np.random.default_rng(SEED).choice(len(stated), 150, replace=False)  # answers a person checks against the passages
rest = np.setdiff1d(np.arange(len(stated)), audit)
specificity_hat = float(
    verdict[audit][truly[audit]].mean()
)  # of the supported answers, the share the judge calls supported
sensitivity_hat = (
    float((~verdict[audit][~truly[audit]]).mean()) if (~truly[audit]).any() else 1.0
)  # of the unsupported ones, the share it catches
judged_faithful = float(verdict[rest].mean())
corrected = float(
    np.clip((judged_faithful - (1 - sensitivity_hat)) / max(1e-9, specificity_hat - (1 - sensitivity_hat)), 0, 1)
)
true_faithful = float(truly[rest].mean())
judge_table = pd.Series(
    {
        "faithfulness by the exact check": true_faithful,
        "faithfulness as the judge reports it": judged_faithful,
        "judge's figure corrected with the audited sample": corrected,
    }
)
display(judge_table.to_frame(f"{len(rest)} answers that nobody audited").style.format("{:.1%}"))
explain(
    "A model that judges another model",
    why="here the exact check is possible because answers are amounts and durations. For free-text answers it is not, and the usual tool is a second model asked 'is every fact in this answer "
    "supported by the passages?'. A judge is a classifier and makes both kinds of error, so its raw figure is biased. The remedy is old: have a person check a sample, estimate how often the "
    "judge is right on supported and on unsupported answers, and correct the figure with those two rates (the Rogan-Gladen correction used for imperfect diagnostic tests).",
    good="a corrected figure close to the truth, and a judge whose agreement with the audit is stated.",
    bad="reporting the judge's figure as the faithfulness of the assistant; or auditing only answers the judge flagged, which measures one of the two error rates and not the other.",
    here=f"on {len(stated)} answers that state something, the simulated judge agrees with the exact check with a kappa of {judge_kappa:.2f}. On the {len(rest)} answers outside the audit the exact "
    f"faithfulness is {true_faithful:.1%} and the judge reports {judged_faithful:.1%}. From {len(audit)} audited answers its two rates are estimated at {specificity_hat:.0%} and "
    f"{sensitivity_hat:.0%} (planted: {responder.PROFILE['large']['judge_specificity']:.0%} and {responder.PROFILE['large']['judge_sensitivity']:.0%}), and the corrected figure is {corrected:.1%}"
    + (
        ", closer to the truth than the raw one"
        if abs(corrected - true_faithful) < abs(judged_faithful - true_faithful)
        else ", which here is not closer than the raw one: with few unsupported answers in the audit the correction is itself noisy"
    )
    + ".",
    plain="a second model can mark the first one's homework, but it makes mistakes too. Checking a hundred and fifty answers by hand tells how often, and that is enough to correct its report.",
)

# %%
# What it changes for the customer: the policy questions of the last four months of 2026, when every page in force today was already in force.
PRICE = (
    sim.COST
)  # the company's price list: what a contact, a credit, a second visit or a replacement costs, and the margin of an average repeat order
POLICY = hidden["planted"]["policy"]  # the day the return policy changed
long_day = lambda d: f"{pd.Timestamp(d).day} {pd.Timestamp(d):%B}"  # noqa: E731
is_question = hidden["tickets"][
    "question"
].to_numpy()  # the simulator marks them; a live system needs a step that recognises a policy question, which is not built here
recent_q = tickets[is_question & (tickets["created"] >= POLICY["date"]).to_numpy()]
asked_fact = all_q.set_index("question_id").loc[hidden["tickets"].loc[recent_q.index, "question_id"].to_numpy()]
WRONG_ANSWER_COST = (
    PRICE["contact"] + 25.0
)  # a wrong answer comes back as a contact, plus a goodwill credit: an assumption, varied below
assist_rows, outcome_of = [], {}
for model in ("small", "large"):
    outcome = []
    for ticket_id, text, q in zip(recent_q["ticket_id"], recent_q["clean"], asked_fact.itertuples()):
        rows = five_passages(text, True)  # the search runs on what the customer really typed, typos included
        said = responder.answer(f"ticket {ticket_id}", model=model, seed=SEED, **seen_by(q, rows))
        marks = rag.mark(said, q.value, bool(q.answerable), " ".join(passage_texts[r] for r in rows))
        outcome.append("declined" if marks["abstained"] else "right" if marks["correct"] else "wrong")
    outcome = pd.Series(outcome, index=recent_q.index)
    outcome_of[model] = outcome
    share = outcome.value_counts(normalize=True).reindex(["right", "declined", "wrong"]).fillna(0)
    waited = recent_q["resolution_hours"].where(
        outcome != "right", 0.0
    )  # answered at once when right; otherwise an agent answers as today
    per_year = 365 / (tickets["created"].max() - pd.Timestamp(POLICY["date"])).days
    saved, lost = (outcome == "right").sum() * PRICE["contact"] * per_year, (
        outcome == "wrong"
    ).sum() * WRONG_ANSWER_COST * per_year
    assist_rows.append({"model": model, "answered right": share["right"], "handed to an agent": share["declined"], "answered wrong": share["wrong"], "median hours to an answer, before": recent_q["resolution_hours"].median(),
                        "median hours to an answer, after": waited.median(), "agent contacts saved a year": (outcome == "right").sum() * per_year, "saved a year": saved, "cost of wrong answers a year": lost, "net a year": saved - lost,
                        "a wrong answer may cost at most": saved / max(1, (outcome == "wrong").sum() * per_year)})  # fmt: skip
assist_table = pd.DataFrame(assist_rows).set_index("model")
shown = assist_table.copy().astype(object)
for column in assist_table:
    shown[column] = assist_table[column].map(
        "{:.1%}".format
        if column.startswith(("answered", "handed"))
        else "{:.1f}".format if "hours" in column else "{:,.0f}".format if "contacts" in column else usd
    )
display(shown.T)
all_wait_before = tickets.loc[tickets["created"] >= POLICY["date"], "resolution_hours"]
all_wait_after = all_wait_before.copy()
all_wait_after.loc[outcome_of["large"].index[outcome_of["large"] == "right"]] = 0.0
net_by_cost = pd.DataFrame(
    {
        f"a wrong answer costs ${c}": {
            m: assist_table.loc[m, "saved a year"]
            - assist_table.loc[m, "cost of wrong answers a year"] / WRONG_ANSWER_COST * c
            for m in ("small", "large")
        }
        for c in (10, 30, 60, 120)
    }
)
display(net_by_cost.style.format("${:,.0f}"))
big = assist_table.loc["large"]
explain(
    "The assistant in the customer's terms: resolution time and money",
    why="an assistant is paid for by the tickets it takes off the agents and by the hours customers no longer wait, and it is charged for every wrong answer it gives with confidence. Both sides "
    "are counted on the policy questions customers really sent, typed as they typed them.",
    good="a large share answered right at once, the rest handed to a person, almost none answered wrong; and a net value that stays positive when a wrong answer is priced high.",
    bad="reporting the share of tickets 'handled' without separating right from wrong; or a business case that only works if a wrong answer costs nothing.",
    here=f"{len(recent_q):,} policy questions arrived between {long_day(POLICY['date'])} and the end of 2026 ({len(recent_q) / (tickets['created'] >= POLICY['date']).sum():.0%} of all tickets). With the large "
    f"profile the assistant answers {big['answered right']:.1%} of them right, hands {big['handed to an agent']:.1%} to an agent and answers {big['answered wrong']:.1%} wrong. The median wait for "
    f"an answer to these questions goes from {big['median hours to an answer, before']:.1f} hours to {big['median hours to an answer, after']:.1f}; over all tickets the median resolution time is "
    f"{all_wait_before.median():.1f} hours before and {all_wait_after.median():.1f} after, because these were already the quickest tickets. In money it is small: {big['agent contacts saved a year']:,.0f} agent contacts a year at ${PRICE['contact']:.2f} each "
    f"is {usd(big['saved a year'])}, against {usd(big['cost of wrong answers a year'])} for wrong answers priced at ${WRONG_ANSWER_COST:.2f}: a net of {usd(big['net a year'])} a year. The net is "
    f"positive only while a wrong answer costs less than {usd(big['a wrong answer may cost at most'])}. The small profile nets {usd(assist_table.loc['small', 'net a year'])}: "
    f"{'its wrong answers cost more than its right ones save' if assist_table.loc['small', 'net a year'] < 0 else 'less, because it is wrong more often'}.",
    plain=f"for the customer the gain is time: most policy questions get an answer at once instead of after {big['median hours to an answer, before']:.0f} hours. For the company, "
    + (
        "at the assumed price of a wrong answer the assistant costs more than it saves: it is a service decision, not a saving, and it needs fewer wrong answers before it is switched on."
        if big["net a year"] < 0
        else "the saving is modest and depends on what a wrong answer costs, so the case for the assistant is service more than savings."
    ),
    topics=["resolution time"],
)

# %%
# Summaries, and what the overlap metrics can and cannot see.
current_docs = world.docs[world.docs["status"] == "current"]
one_stem = lambda w: tx.stems([w])[0]  # noqa: E731
facts_of_doc = facts_now.groupby("doc_id")
summary_rows, flagged_wrong = [], {}
doc_tfidf = TfidfVectorizer(tokenizer=tx.words, token_pattern=None, sublinear_tf=True).fit(current_docs["text"])
for d in current_docs.itertuples():
    if d.doc_id not in facts_of_doc.groups or len(facts_of_doc.get_group(d.doc_id)) < 2:
        continue
    fact_rows = facts_of_doc.get_group(d.doc_id)
    body = rag.SENTENCE.split(d.text.partition(". ")[2])[1:]  # the sentences after the title and the 'in force from' line
    reference = " ".join(fact_rows["sentence"])  # what an editor would keep: the sentences that state a rule
    weights_d = doc_tfidf.transform(body)
    central = np.argsort(-np.asarray(weights_d @ weights_d.mean(0).T).ravel())[:2]
    others_d = [v for v in same_unit.get(unit_of(fact_rows["value"].iloc[0]), []) if v not in set(fact_rows["value"])]
    statements = [(s.replace(v, "{value}"), v) for s, v in zip(fact_rows["sentence"], fact_rows["value"])]
    candidates = {
        "first two sentences": " ".join(body[:2]),
        "two most central sentences": " ".join(body[k] for k in sorted(central)),
    }
    for model in ("small", "large"):
        text_s, left_out, wrong = responder.summary(int(d.doc_id), statements, others_d, model, SEED)
        candidates[f"abstractive, {model} profile"] = text_s
        flagged_wrong[(d.doc_id, f"abstractive, {model} profile")] = (left_out, wrong)
    ref_words = tx.words(tx.normalise(reference))
    for name, text_s in candidates.items():
        cand_words = tx.words(tx.normalise(text_s))
        summary_rows.append({"doc": d.doc_id, "summary": name, "ROUGE-1": nlp.rouge_n(cand_words, ref_words, 1)["f1"], "ROUGE-2": nlp.rouge_n(cand_words, ref_words, 2)["f1"], "ROUGE-L": nlp.rouge_l(cand_words, ref_words)["f1"],
                             "BLEU": nlp.bleu(cand_words, ref_words)["bleu"], "METEOR": nlp.meteor(cand_words, ref_words, stem=one_stem)["meteor"], "words": len(cand_words),
                             "states a figure that is not on the page": bool(rag.values_in(text_s) - rag.values_in(d.text))})  # fmt: skip
summaries = pd.DataFrame(summary_rows)
summary_table = summaries.groupby("summary", sort=False)[
    ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "METEOR", "words", "states a figure that is not on the page"]
].mean()
display(
    summary_table.style.format(
        {c: "{:.3f}" for c in ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "METEOR"]}
        | {"words": "{:.0f}", "states a figure that is not on the page": "{:.1%}"}
    )
)
small_s = summaries[summaries["summary"] == "abstractive, small profile"].copy()
small_s["left out"] = [
    flagged_wrong[(d, n)][0] for d, n in zip(small_s["doc"], small_s["summary"])
]  # what the stand-in did, known because it is a simulator
small_s["wrong"] = [flagged_wrong[(d, n)][1] for d, n in zip(small_s["doc"], small_s["summary"])]
groups_s = {
    "complete and right": small_s[(small_s["left out"] == 0) & (small_s["wrong"] == 0)],
    "a rule left out, figures right": small_s[(small_s["left out"] > 0) & (small_s["wrong"] == 0)],
    "a figure wrong": small_s[small_s["wrong"] > 0],
}
planted_wrong = {
    name: float(np.mean([flagged_wrong[(d, name)][1] > 0 for d in summaries["doc"].unique()]))
    for name in ("abstractive, small profile", "abstractive, large profile")
}
metric_names = ["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "METEOR"]
fig, ax = plt.subplots(figsize=(10.5, 3.5))
x_pos = np.arange(len(metric_names))
for k, ((name, part), colour) in enumerate(zip(groups_s.items(), (BLUE, GREY, ORANGE))):
    ax.bar(x_pos + (k - 1) * 0.27, part[metric_names].mean(), 0.25, color=colour, label=f"{name} ({len(part)} summaries)")
ax.set_xticks(x_pos, metric_names)
ax.set(
    ylim=(0, 1.25), title="Abstractive summaries of the small profile: what the overlap scores make of each kind of fault"
)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
plt.tight_layout()
plt.show()
score_of = {name: float(part["ROUGE-L"].mean()) for name, part in groups_s.items()}
best_overlap = summary_table["ROUGE-L"].idxmax()
explain(
    "Summaries, and three ways of scoring them against a reference",
    why="a summary is scored by comparing it with one a person wrote. ROUGE counts how much of the reference the summary recovers: single words (ROUGE-1), pairs (ROUGE-2), the longest "
    "common sequence (ROUGE-L). BLEU looks the other way, at how much of the summary is in the reference, with a penalty for being too short. METEOR aligns the two word by word, also "
    "matching stems, and penalises scattered matches. Two extractive summaries (sentences copied from the page) are compared with abstractive ones written by the stand-in, which restates "
    "the rules of the page and, at its planted rates, leaves some out and gets some figures wrong.",
    good="high overlap with the reference, at a fraction of its length, and no figure that is not on the page.",
    bad="choosing a summariser on ROUGE alone. All three metrics count words; none of them knows that '15 days' and '30 days' are different facts.",
    here=f"on {summaries['doc'].nunique()} pages with at least two rules, the reference being the sentences that state a rule. Copying the first two sentences scores ROUGE-L "
    f"{summary_table.loc['first two sentences', 'ROUGE-L']:.2f}, BLEU {summary_table.loc['first two sentences', 'BLEU']:.2f} and METEOR {summary_table.loc['first two sentences', 'METEOR']:.2f}; the two most "
    f"central sentences {summary_table.loc['two most central sentences', 'ROUGE-L']:.2f}, {summary_table.loc['two most central sentences', 'BLEU']:.2f} and "
    f"{summary_table.loc['two most central sentences', 'METEOR']:.2f}. The abstractive summaries score {summary_table.loc['abstractive, large profile', 'ROUGE-L']:.2f} (large profile) and "
    f"{summary_table.loc['abstractive, small profile', 'ROUGE-L']:.2f} (small) on ROUGE-L; the best on that metric is '{best_overlap}'. Now the faults. The stand-in gave a wrong figure in {planted_wrong['abstractive, small profile']:.0%} of the small "
    f"profile's summaries and {planted_wrong['abstractive, large profile']:.0%} of the large one's. For the small profile, ROUGE-L is {score_of['complete and right']:.2f} for summaries that are "
    f"complete and right, {score_of['a rule left out, figures right']:.2f} when a rule was left out and {score_of['a figure wrong']:.2f} when a figure is wrong: "
    + (
        "the score punishes an omission more than a false figure"
        if score_of["a rule left out, figures right"] < score_of["a figure wrong"]
        else "a false figure and an omitted rule cost a similar handful of points"
    )
    + f". Nothing in the number says which of the two happened, and one of them sends a customer the wrong number of days. The check that does say it is the plain one used all through this "
    f"chapter, is every figure in the summary on the page: it flags {summary_table.loc['abstractive, small profile', 'states a figure that is not on the page']:.0%} of the small profile's summaries "
    f"(it reads amounts, percentages and durations, so it misses a wrong rule stated in words).",
    plain="the usual scores say how many words a summary shares with a good one. A summary can share nearly all of them and still tell the customer the wrong number of days, so a separate "
    "check of the figures is not optional.",
    topics=["automatic summarisation", "BLEU", "ROUGE", "METEOR"],
)


# %% [markdown]
# ## 15 · What it is worth: the exam, the weekly watch and the money
#
# Everything so far was chosen on the first half of 2026. The second half has not been opened. It is opened once
# here, and then the chosen models are put to the use they were built for: reading every review as it arrives,
# and ringing when a complaint becomes more frequent than usual.

# %%
chapter("15 · What it is worth: the exam, the weekly watch and the money")
fit_rows = (
    is_learn | is_choose
)  # the choice is made; the final models learn from everything labelled before the exam period
exam_sent_vec = word_counts(ngram_range=(1, 2))
exam_sent = LogisticRegression(C=self_C, max_iter=3000).fit(
    exam_sent_vec.fit_transform(texts[fit_rows]), y_sent[fit_rows], sample_weight=weight[fit_rows]
)
exam_sent_says = exam_sent.predict(exam_sent_vec.transform(texts[is_exam]))
topic_C = float(topic_setting[best_topic].split("=")[1])
exam_topic_vec = word_weights(ngram_range=(1, 2))
X_fit = exam_topic_vec.fit_transform(texts[fit_rows])
exam_topic_models = [
    LogisticRegression(C=topic_C, max_iter=3000, class_weight="balanced").fit(X_fit, Y_topics[fit_rows, j])
    for j in range(len(ASPECTS))
]
exam_topic_says = (
    np.column_stack([m.predict_proba(exam_topic_vec.transform(texts[is_exam]))[:, 1] for m in exam_topic_models]) >= 0.5
).astype(int)


def with_band(score, truth, said, seed: int = SEED) -> tuple[float, float, float]:
    r = np.random.default_rng(seed)
    draws = [score(truth[i], said[i]) for i in (r.integers(0, len(truth), len(truth)) for _ in range(400))]
    return float(score(truth, said)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


exam_rows = {
    ("sentiment", "the stars the customer clicked (baseline)"): with_band(macro, y_sent[is_exam], says[STARS][is_exam]),
    ("sentiment", "logistic regression on counts of words and pairs"): with_band(macro, y_sent[is_exam], exam_sent_says),
    ("complaints", "keyword list on low-star reviews (benchmark)"): with_band(
        macro_topics, Y_topics[is_exam], keyword_says[is_exam]
    ),
    ("complaints", "logistic regression on TF-IDF of words and pairs"): with_band(
        macro_topics, Y_topics[is_exam], exam_topic_says
    ),
    ("sentiment", "simulated language model, large profile, no training labels"): with_band(
        macro, y_sent[is_exam], best_said
    ),
    ("complaints", "simulated language model, large profile, no training labels"): with_band(
        macro_topics, Y_topics[is_exam], np.array([[a in t for a in ASPECTS] for t in best_run["topics"]], dtype=int)
    ),
}
exam_table = pd.DataFrame(exam_rows, index=["macro F1", "low", "high"]).T
exam_table["on the choosing period"] = [
    ladder.loc[STARS, "macro F1"],
    ladder.loc[SELF_FAMILY, "macro F1"],
    averages.loc[KEY, "macro average"],
    averages.loc[best_topic, "macro average"],
    np.nan,
    np.nan,
]
display(exam_table.style.format("{:.3f}", na_rep="not run on that period"))
exam_duel = compare.mcnemar(y_sent[is_exam], exam_sent_says, says[STARS][is_exam])
exam_gap = nlp.paired_bootstrap(
    macro_topics, Y_topics[is_exam], exam_topic_says, keyword_says[is_exam], n_boot=400, seed=SEED
)
exam_per_topic = nlp.f1_table(Y_topics[is_exam], exam_topic_says, [NAMES[a] for a in ASPECTS])
ner_exam_said = [(rules if NER_READER == "rules" else tagger).spans(t) for t in ner_exam["text"]]
ner_exam_f1 = nlp.entity_f1(ner_exam["gold"].tolist(), ner_exam_said, ent.KINDS)
weak_topic = exam_per_topic["F1"].iloc[: len(ASPECTS)].idxmin()
fig, ax = plt.subplots(figsize=(10.5, 4.2))
y_pos = np.arange(len(exam_table))[::-1]
ax.barh(
    y_pos,
    exam_table["macro F1"],
    color=[GREY, BLUE, GREY, BLUE, ORANGE, ORANGE],
    xerr=[exam_table["macro F1"] - exam_table["low"], exam_table["high"] - exam_table["macro F1"]],
    error_kw={"ecolor": INK, "lw": 1},
)
ax.plot(exam_table["on the choosing period"], y_pos, "D", color=ORANGE, ms=6, label="same approach on the choosing period")
ax.set_yticks(y_pos, [f"{task}: {name}" for task, name in exam_table.index], fontsize=9)
ax.set(xlim=(0, 1), title="The exam: labelled reviews of the second half of 2026, opened once (bars: 95% interval)")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.08), fontsize=8)
plt.tight_layout()
plt.show()
explain(
    "The exam",
    why="a score on data that was used to choose is flattered by the choosing. The reviews of July to December 2026 took no part in any decision: this is the number to quote. They also contain "
    "what the first half did not: a product that fails and a change in the return policy, so the exam is also a check on whether the models survive new subjects.",
    good="exam scores close to those of the choosing period, and a gap over the baseline and the benchmark that is larger than the interval.",
    bad="a fall between the two periods (the model had learnt the past, not the task); or a gain that lives inside the interval.",
    here=f"on {int(is_exam.sum())} labelled reviews of the exam period the sentiment model scores a macro F1 of {exam_table.iloc[1, 0]:.3f} ({exam_table.iloc[1, 1]:.3f} to {exam_table.iloc[1, 2]:.3f}) "
    f"against {exam_table.iloc[0, 0]:.3f} for the stars; McNemar's test on the reviews where the two disagree gives p {stats.fmt_p(exam_duel['p'])}. The complaints model scores "
    f"{exam_table.iloc[3, 0]:.3f} ({exam_table.iloc[3, 1]:.3f} to {exam_table.iloc[3, 2]:.3f}) against {exam_table.iloc[2, 0]:.3f} for the keyword list, a gap of {np.mean(exam_gap):+.3f} "
    f"({np.percentile(exam_gap, 2.5):+.3f} to {np.percentile(exam_gap, 97.5):+.3f}). Against the choosing period the two models move by "
    f"{exam_table.iloc[1, 0] - exam_table.iloc[1, 3]:+.3f} and {exam_table.iloc[3, 0] - exam_table.iloc[3, 3]:+.3f}. The weakest complaint is {weak_topic.lower()} "
    f"(F1 {exam_per_topic.loc[weak_topic, 'F1']:.2f} on {exam_per_topic.loc[weak_topic, 'true cases']:.0f} cases): too few examples to learn it or to measure it well. The entity reader kept in "
    f"chapter 10 ({NER_READER}) scores an entity F1 of {ner_exam_f1.loc['all types', 'F1']:.3f} on {len(ner_exam):,} exam texts.",
    plain="on reviews that played no part in building anything, the models read sentiment and complaints about as well as they did before, and far better than the stars or a keyword list.",
)
llm_vs_model = nlp.paired_bootstrap(macro, y_sent[is_exam], exam_sent_says, best_said, n_boot=400, seed=SEED)
explain(
    "Trained classifier or language model?",
    why="the two ways of reading a review are now on the same exam. The classifier needed 2,280 human labels and then costs nothing per review. The language model of chapter 13 (a stand-in with "
    "stated error rates, not a model that was run) needs no labels and is paid per review.",
    good="a choice made on the gap, its interval and the cost of each route, not on which is newer.",
    bad="comparing a tuned model with a prompt written in five minutes, or the reverse.",
    here=f"sentiment: the classifier scores {exam_table.iloc[1, 0]:.3f} and the simulated language model {exam_table.iloc[4, 0]:.3f}; the difference is {np.mean(llm_vs_model):+.3f} "
    f"({np.percentile(llm_vs_model, 2.5):+.3f} to {np.percentile(llm_vs_model, 97.5):+.3f}). Complaints: {exam_table.iloc[3, 0]:.3f} against {exam_table.iloc[5, 0]:.3f}. "
    + (
        "The two cannot be told apart on sentiment"
        if np.percentile(llm_vs_model, 2.5) < 0 < np.percentile(llm_vs_model, 97.5)
        else (
            "The classifier is ahead on sentiment"
            if np.mean(llm_vs_model) > 0
            else "The language model is ahead on sentiment"
        )
    )
    + f", and the classifier is {'ahead' if exam_table.iloc[3, 0] > exam_table.iloc[5, 0] else 'behind'} on complaints, where the model's weak spot is the complaint that is only implied. The classifier "
    f"stays in charge of the weekly watch below: it is free to run, it cannot be given orders by a review, and its errors are known. The language model's place, with the rates assumed here, is "
    f"labelling: chapter 13 showed a classifier trained on its labels alone reaching {student_f1[len(pool)]:.3f}.",
    plain="with a few thousand labels already paid for, the simple trained model is as good as or better than the simulated language model and costs nothing to run. The language model would "
    "matter on day one, before any label exists.",
)

# %%
# The weekly watch. The complaints model learnt from the labels of 2025 only, so everything it says about 2026 is out of sample.
watch_vec, watch_models = topic_fitted[best_topic]
watch = reviews.loc[usable].copy()
watch_scores = np.column_stack([m.predict_proba(watch_vec.transform(watch["clean"]))[:, 1] for m in watch_models])
order_facts = world.orders.set_index("order_id")[["region", "code", "category", "large"]].reindex(watch["order_id"])
for column in order_facts:
    watch[column] = order_facts[column].to_numpy()
for j, a in enumerate(ASPECTS):
    watch[f"says_{a}"] = watch_scores[:, j] >= 0.5
watch["low"] = watch["stars"] <= 2
COURIER, LEMON, POLICY = (
    hidden["planted"]["courier"],
    hidden["planted"]["lemon"],
    hidden["planted"]["policy"],
)  # what the simulator did, used to mark the alarms


def first_ring(frame: pd.DataFrame, when: str, flag: str) -> tuple[pd.Timestamp | None, pd.DataFrame, dict]:
    """Weekly share, its usual level and limit from 2025, and the Monday after the second week in a row above the limit (the day somebody would know)."""
    series = voice.weekly(frame, when, flag)
    result = voice.alarm(series, "2026-01-01", "2026-01-01")
    return (None if result["rang"] is None else result["rang"] + pd.Timedelta(days=7)), series, result


south_reviews, south_tickets = (
    watch[watch["region"] == "South"],
    tickets.assign(filed_delivery=tickets["category"] == "delivery")[tickets["region"] == "South"],
)
ring_south_model, series_south, limit_south = first_ring(south_reviews, "date", "says_delivery")
ring_south_stars = first_ring(south_reviews, "date", "low")[0]
ring_all_stars = first_ring(watch, "date", "low")[0]
ring_south_agents, series_agents, limit_agents = first_ring(south_tickets, "created", "filed_delivery")
ring_returns_model, series_returns, limit_returns = first_ring(watch, "date", "says_returns")
ring_returns_agents = first_ring(
    tickets.assign(filed_returns=tickets["category"] == "returns"), "created", "filed_returns"
)[0]
ring_returns_stars = ring_all_stars
south_2025 = [voice.nps(south_scores[q]) for q in quarters if q.startswith("2025")]
nps_quarter = next(
    (q for k, q in enumerate(quarters) if q.startswith("2026") and south_band[k][1] < min(south_2025)), None
)  # first quarter whose whole interval is below every quarter of 2025
ring_south_nps = (
    None if nps_quarter is None else pd.Period(nps_quarter, "Q").end_time.normalize() + pd.Timedelta(days=15)
)  # the survey closes with the quarter; results two weeks later
# the product that fails: one test per product and month, product-quality complaints against the usual rate of its category, corrected for the number of products looked at
usual_rate = watch[watch["date"] <= LEARN_END].groupby("category")["says_product"].mean()
scan_rows = []
for month, of_month in watch[watch["date"] > LEARN_END].groupby(watch["date"].dt.to_period("M")):
    per_code = of_month.groupby(["code", "category"])["says_product"].agg(n="size", k="sum").reset_index()
    per_code = per_code[per_code["n"] >= 15]
    per_code["p"] = [
        st.binomtest(int(k), int(n), float(usual_rate[c]), alternative="greater").pvalue
        for k, n, c in zip(per_code["k"], per_code["n"], per_code["category"])
    ]
    per_code["p_holm"] = groups.holm(per_code["p"].to_numpy())
    scan_rows.append(per_code.assign(month=month))
scan_products = pd.concat(scan_rows, ignore_index=True)
flagged = scan_products[scan_products["p_holm"] < 0.05]
lemon_months = flagged.loc[flagged["code"] == LEMON["code"], "month"]
ring_lemon_model = None if lemon_months.empty else lemon_months.min().end_time.normalize() + pd.Timedelta(days=1)
other_flags = flagged[flagged["code"] != LEMON["code"]]
ring_product_all = first_ring(watch, "date", "says_product")[0]
when_known = lambda d: "no alarm in 2026" if d is None or pd.isna(d) else f"{d.day} {d:%b %Y}"  # noqa: E731
weeks_after = lambda d, start: np.nan if d is None or pd.isna(d) else (d - pd.Timestamp(start)).days / 7  # noqa: E731
watch_table = pd.DataFrame(
    {
        "Late deliveries in the South (courier changed)": {"it started": COURIER["start"], "quarterly NPS, by region": ring_south_nps, "share of 1-2 star reviews, all regions": ring_all_stars, "share of 1-2 star reviews, that region": ring_south_stars,
                                                           "tickets the agents file under that category (benchmark)": ring_south_agents, "reviews the model reads as that complaint": ring_south_model},
        "Refunds after the policy change": {"it started": POLICY["date"], "quarterly NPS, by region": None, "share of 1-2 star reviews, all regions": ring_returns_stars, "share of 1-2 star reviews, that region": None,
                                            "tickets the agents file under that category (benchmark)": ring_returns_agents, "reviews the model reads as that complaint": ring_returns_model},
        f"The product that fails ({LEMON['brand']} {LEMON['code']})": {"it started": LEMON["start"], "quarterly NPS, by region": None, "share of 1-2 star reviews, all regions": ring_all_stars, "share of 1-2 star reviews, that region": None,
                                                                    "tickets the agents file under that category (benchmark)": None, "reviews the model reads as that complaint": ring_lemon_model},
    }
)  # fmt: skip
display(watch_table.map(lambda v: v if isinstance(v, str) else when_known(v)))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
for ax, series, result, start, rang, title in (
    (axes[0], series_south, limit_south, COURIER["start"], ring_south_model, "South: reviews read as a delivery complaint"),
    (
        axes[1],
        series_returns,
        limit_returns,
        POLICY["date"],
        ring_returns_model,
        "All regions: reviews read as a refund complaint",
    ),
):
    recent = series[series.index >= pd.Timestamp("2025-07-01")]
    ax.plot(recent.index, recent["share"], color=BLUE, lw=1.3)
    ax.plot(recent.index, result["limit"].reindex(recent.index), color=GREY, lw=1, ls="--", label="limit from 2025")
    ax.axvline(pd.Timestamp(start), color=INK, lw=0.9, ls=":", label="it started")
    if rang is not None:
        ax.axvline(rang, color=ORANGE, lw=1.4, label="the alarm rings")
    ax.set_title(title, fontsize=10)
    ax.yaxis.set_major_formatter(pct_axis)
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    if ax is axes[0]:
        ax.legend(frameon=False, fontsize=8, loc="lower right")  # the second panel uses the same three line styles
lemon_share = (
    watch[watch["category"] == "dishwasher"]
    .assign(which=lambda d: np.where(d["code"] == LEMON["code"], LEMON["code"], "other dishwashers"))
    .groupby([watch["date"].dt.to_period("M"), "which"])["says_product"]
    .mean()
    .unstack()
)
axes[2].plot(
    lemon_share.index.to_timestamp(), lemon_share["other dishwashers"], color=GREY, lw=1.6, label="other dishwashers"
)
axes[2].plot(lemon_share.index.to_timestamp(), lemon_share[LEMON["code"]], color=BLUE, lw=1.6, label=LEMON["code"])
axes[2].axvline(pd.Timestamp(LEMON["start"]), color=INK, lw=0.9, ls=":")
if ring_lemon_model is not None:
    axes[2].axvline(ring_lemon_model, color=ORANGE, lw=1.4)
axes[2].set_title("Reviews read as a product-quality complaint, by month", fontsize=10)
axes[2].yaxis.set_major_formatter(pct_axis)
axes[2].tick_params(axis="x", labelrotation=30, labelsize=8)
axes[2].legend(frameon=False, fontsize=8, loc="upper left")
plt.tight_layout()
plt.show()
south_lead = None if ring_south_model is None or ring_south_nps is None else (ring_south_nps - ring_south_model).days / 7
agents_first = ring_south_agents is not None and (ring_south_model is None or ring_south_agents <= ring_south_model)
unadjusted_flags = int(((scan_products["p"] < 0.05) & (scan_products["code"] != LEMON["code"])).sum())
caught = sum(d is not None for d in (ring_south_model, ring_returns_model, ring_lemon_model))
watch_plain = (
    f"reading every review raised the alarm for {caught} of the 3 problems within weeks. The quarterly survey showed one of them, months later, and the star average almost nothing. "
    + (
        "But for late deliveries, simply counting what the agents already file was quicker. The reading model earns its place where there is no drop-down category that moves, and on saying which product."
        if agents_first
        else "No count of the categories the agents file was quicker."
    )
)
explain(
    "The weekly watch: who notices first?",
    why="the business question is what causes dissatisfaction. A model that reads every review can count each complaint every week, by region and by product, and ring when a count leaves its usual "
    "range (a control chart: the level of 2025 plus three standard errors, two weeks in a row). The fair comparison is not with nothing: it is with the indicators the team already has, and with "
    "the cheapest alternative, counting the categories the agents pick, which needs no model.",
    good="an alarm weeks, not months, after a problem starts; few false alarms; and an honest account of which problems the cheaper signals would have caught anyway.",
    bad="crediting the model with detections that a count of ticket categories gives sooner; or scanning sixty products every month without correcting for sixty looks, which rings by chance.",
    here=f"three things were planted in 2026. (1) Late deliveries in the South from {long_day(COURIER['start'])}. The agents' categories: {when_known(ring_south_agents)} "
    f"({weeks_after(ring_south_agents, COURIER['start']):.0f} weeks in). The model reading reviews: {when_known(ring_south_model)} ({weeks_after(ring_south_model, COURIER['start']):.0f} weeks in). "
    f"Low stars in the South: {when_known(ring_south_stars)}. Low stars company-wide: {when_known(ring_all_stars)}. The quarterly NPS: {when_known(ring_south_nps)}"
    + ("" if south_lead is None else f", {south_lead:.0f} weeks after the model")
    + ". "
    + (
        "For this problem the text model is not the fastest signal: a control chart on the tickets the agents already categorise rings first and needs no model. A ticket is opened during the wait, a review "
        "is written after the delivery. "
        if agents_first
        else "For this problem the model reading reviews is the fastest signal. "
    )
    + f"(2) The return policy changed on {long_day(POLICY['date'])}. The model: {when_known(ring_returns_model)}. The agents' category: {when_known(ring_returns_agents)}. Low stars: "
    f"{when_known(ring_returns_stars)}. (3) {LEMON['brand']} {LEMON['code']}, sold from {long_day(LEMON['start'])}. The monthly scan of products: {when_known(ring_lemon_model)}. Product-quality complaints "
    f"of all products together: {when_known(ring_product_all)}. Over the twelve months the scan made {len(scan_products):,} tests and, after Holm's correction, flagged {len(other_flags)} "
    f"product-month{'s' if len(other_flags) != 1 else ''} that had nothing planted ({unadjusted_flags} without the correction).",
    plain=watch_plain,
    topics=["baseline", "benchmark"],
)

# %%
# Money. Each complaint has two prices: what finance pays directly (its own price list) and the margin of the repeat order that becomes less likely.
facts = world.orders.set_index("order_id")[
    ["bought_again_180d", "member", "delay_days", "damaged", "returned", "warranty_claim"]
].reindex(watch["order_id"])
for column in facts:
    watch[column] = facts[column].to_numpy()
flag_columns = [f"says_{a}" for a in ASPECTS]
followed = watch[watch["bought_again_180d"].notna()]  # orders old enough for the 180 days to have passed
repeat_X = np.column_stack([followed[flag_columns].to_numpy().astype(float), followed["member"].to_numpy().astype(float)])
repeat_y = followed["bought_again_180d"].to_numpy().astype(int)


def repeat_drops(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """For each complaint: how much lower the chance of buying again within 180 days is, other complaints and membership held equal (average over the customers)."""
    model = LogisticRegression(C=1e4, max_iter=2000).fit(X, y)
    out = []
    for j in range(len(ASPECTS)):
        with_it, without = X.copy(), X.copy()
        with_it[:, j], without[:, j] = 1.0, 0.0
        out.append(float((model.predict_proba(without)[:, 1] - model.predict_proba(with_it)[:, 1]).mean()))
    return np.array(out)


drops = repeat_drops(repeat_X, repeat_y)
drop_rng = np.random.default_rng(SEED)
drop_draws = np.array(
    [
        repeat_drops(repeat_X[i], repeat_y[i])
        for i in (drop_rng.integers(0, len(repeat_y), len(repeat_y)) for _ in range(200))
    ]
)
base_again = sim.REPURCHASE_BASE
true_drops = np.array(
    [base_again - 1 / (1 + np.exp(-(np.log(base_again / (1 - base_again)) + hidden["repurchase"][a]))) for a in ASPECTS]
)  # what the simulator really applies to a bad experience
repeat_table = pd.DataFrame({"reviews followed for 180 days that have the complaint": followed[flag_columns].sum().to_numpy(), "estimated drop in buying again": drops, "low": np.percentile(drop_draws, 2.5, axis=0),
                             "high": np.percentile(drop_draws, 97.5, axis=0), "what the simulator applies": true_drops}, index=[NAMES[a] for a in ASPECTS])  # fmt: skip
display(
    repeat_table.style.format(
        {
            "reviews followed for 180 days that have the complaint": "{:,.0f}",
            "estimated drop in buying again": "{:.1%}",
            "low": "{:.1%}",
            "high": "{:.1%}",
            "what the simulator applies": "{:.1%}",
        }
    )
)
lost_margin = np.clip(drops, 0, None) * PRICE["repeat_margin"]
this_year = watch[watch["date"] > LEARN_END]
direct = {
    "delivery": PRICE["late_credit"] * (this_year["delay_days"] >= 2) + PRICE["damage"] * (this_year["damaged"] == True),  # noqa: E712
    "installation": PRICE["install_redo"], "product": PRICE["defect"] * ((this_year["warranty_claim"] == True) | (this_year["returned"] == True)),  # noqa: E712
    "price": 0.0, "service": 2 * PRICE["contact"], "returns": PRICE["refund_admin"], "warranty": PRICE["warranty_visit"], "website": 0.0,
}  # fmt: skip
cost_reviews = pd.Series(
    {a: float((this_year[f"says_{a}"] * (direct[a] + lost_margin[j])).sum()) for j, a in enumerate(ASPECTS)}
)
true_cost = voice.bad_experience_cost(
    world.orders, hidden["orders"], hidden["cost"], hidden["repurchase"], base_again, ASPECTS
)[(world.orders["order_date"] > LEARN_END).to_numpy()].sum()
filed = tickets[tickets["created"] > LEARN_END]["category"].value_counts().reindex(ASPECTS).fillna(0)
ranking = pd.DataFrame({"reviews with the complaint, 2026": [int(this_year[f"says_{a}"].sum()) for a in ASPECTS], "cost among customers who wrote": cost_reviews.to_numpy(), "tickets filed by the agents, 2026": filed.to_numpy().astype(int),
                        "true cost, all customers (simulator)": true_cost.reindex(ASPECTS).to_numpy()}, index=[NAMES[a] for a in ASPECTS])  # fmt: skip
ranking = ranking.sort_values("cost among customers who wrote", ascending=False)
rank_model = st.spearmanr(ranking["cost among customers who wrote"], ranking["true cost, all customers (simulator)"])
rank_tickets = st.spearmanr(ranking["tickets filed by the agents, 2026"], ranking["true cost, all customers (simulator)"])
rank_count = st.spearmanr(ranking["reviews with the complaint, 2026"], ranking["true cost, all customers (simulator)"])
display(
    ranking.style.format(
        {
            "reviews with the complaint, 2026": "{:,.0f}",
            "cost among customers who wrote": "${:,.0f}",
            "tickets filed by the agents, 2026": "{:,.0f}",
            "true cost, all customers (simulator)": "${:,.0f}",
        }
    )
)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9))
y_pos = np.arange(len(ASPECTS))[::-1]
axes[0].barh(
    y_pos,
    repeat_table["estimated drop in buying again"],
    color=BLUE,
    xerr=[
        repeat_table["estimated drop in buying again"] - repeat_table["low"],
        repeat_table["high"] - repeat_table["estimated drop in buying again"],
    ],
    error_kw={"ecolor": INK, "lw": 1},
    label="estimated from reviews",
)
axes[0].plot(repeat_table["what the simulator applies"], y_pos, "D", color=ORANGE, label="what the simulator applies")
axes[0].axvline(0, color=INK, lw=0.8)
axes[0].set_yticks(y_pos, repeat_table.index, fontsize=9)
axes[0].xaxis.set_major_formatter(pct_axis)
axes[0].set(title="Drop in the chance of buying again within 180 days")
axes[0].legend(frameon=False, fontsize=8)
share_cost, share_true = (
    ranking["cost among customers who wrote"] / ranking["cost among customers who wrote"].sum(),
    ranking["true cost, all customers (simulator)"] / ranking["true cost, all customers (simulator)"].sum(),
)
axes[1].barh(y_pos + 0.2, share_cost, 0.38, color=BLUE, label="estimated from the reviews")
axes[1].barh(y_pos - 0.2, share_true, 0.38, color=ORANGE, label="true, all customers (simulator)")
axes[1].set_yticks(y_pos, ranking.index, fontsize=9)
axes[1].xaxis.set_major_formatter(pct_axis)
axes[1].set(title="Share of the yearly cost of bad experiences, 2026")
axes[1].legend(frameon=False, fontsize=8, loc="center right")
plt.tight_layout()
plt.show()
inside = int(
    (
        (repeat_table["low"] <= repeat_table["what the simulator applies"])
        & (repeat_table["what the simulator applies"] <= repeat_table["high"])
    ).sum()
)
top_model, top_true, top_tickets = (
    ranking.index[0],
    ranking["true cost, all customers (simulator)"].idxmax(),
    ranking["tickets filed by the agents, 2026"].idxmax(),
)
explain(
    "Which complaints cost the most?",
    why="'what causes dissatisfaction' has to end in a ranking somebody can budget against. A count of complaints is not that ranking: a complaint about the website costs a sale at most, a "
    "defective dishwasher costs a replacement and a customer. So each complaint gets a price: the direct cost from finance's price list, plus the margin of the repeat order that becomes less "
    "likely. The second part is estimated from the data: among reviewed orders old enough to be followed for 180 days, a logistic regression of 'bought again' on the eight complaints.",
    good="estimated drops whose intervals contain the truth; and a ranking by cost that agrees with the true one better than a count of tickets does.",
    bad="reading the drops as effects of the complaint alone (customers who complain differ from those who do not, and a wrongly read review dilutes the estimate); or taking the total as the "
    "company's bill: only one customer in ten writes a review.",
    here=f"{len(followed):,} reviewed orders could be followed. The estimated drops in buying again go from {repeat_table['estimated drop in buying again'].min():.1%} to "
    f"{repeat_table['estimated drop in buying again'].max():.1%}; for {inside} of the 8 complaints the interval contains what the simulator really applies, and the estimates are on average "
    f"{(repeat_table['estimated drop in buying again'] / repeat_table['what the simulator applies']).mean():.0%} of the true size. Priced that way, the complaints read in the reviews of 2026 "
    f"add up to {usd(cost_reviews.sum())}, a floor: the simulator's bill for all customers is {usd(true_cost.sum())}. The order matters more than the level. By estimated cost the first is "
    f"{top_model.lower()}; by true cost it is {top_true.lower()}; by number of tickets filed it is {top_tickets.lower()}. The rank agreement with the true cost is {rank_model.statistic:.2f} "
    f"for the cost estimated from reviews, {rank_count.statistic:.2f} for the plain count of complaints in reviews and {rank_tickets.statistic:.2f} for the count of tickets the agents file "
    f"(1 is the same order).",
    plain="counting complaints and pricing them are different rankings. With a price on each, the reviews point at where the money goes; the exact amount is a lower bound because most "
    "unhappy customers never write.",
)

# %%
# What an earlier alarm is worth. Sizes come from the orders table (what the company can count); the simulator's own bill is shown next to each one.
true_bill = voice.bad_experience_cost(
    world.orders, hidden["orders"], hidden["cost"], hidden["repurchase"], base_again, ASPECTS
)  # only the simulator can compute this
lost_of = dict(zip(ASPECTS, lost_margin))
courier_start = pd.Timestamp(COURIER["start"])
south_large = ((world.orders["region"] == COURIER["region"]) & world.orders["large"]).to_numpy()
was, now = (
    south_large & (world.orders["promised"] < courier_start).to_numpy(),
    south_large & (world.orders["promised"] >= courier_start).to_numpy(),
)
rate = lambda rows, what: float(what[rows].mean())  # noqa: E731
late_1, late_2, broken = (
    (world.orders["delay_days"] >= 1).to_numpy(),
    (world.orders["delay_days"] >= 2).to_numpy(),
    world.orders["damaged"].to_numpy().astype(bool),
)
per_order = (
    (rate(now, late_2) - rate(was, late_2)) * PRICE["late_credit"]
    + (rate(now, broken) - rate(was, broken)) * PRICE["damage"]
    + (rate(now, late_1 | broken) - rate(was, late_1 | broken)) * lost_of["delivery"]
)
weeks_running = (world.orders.loc[now, "promised"].max() - courier_start).days / 7
courier_week = per_order * now.sum() / weeks_running
courier_week_true = float(
    (true_bill.loc[now, "delivery"].mean() - true_bill.loc[was, "delivery"].mean()) * now.sum() / weeks_running
)
weeks_agents = (
    (ring_south_nps - ring_south_agents).days / 7 if ring_south_agents is not None else 0.0
)  # weeks gained over the quarterly survey by counting the agents' categories
weeks_model = (
    (ring_south_nps - ring_south_model).days / 7 if ring_south_model is not None else 0.0
)  # and by the model that reads reviews
lemon_rows = (
    (world.orders["code"] == LEMON["code"])
    & (world.orders["order_date"] >= LEMON["start"])
    & (world.orders["order_date"] <= LEMON["end"])
).to_numpy()
other_dish = (
    (world.orders["category"] == "dishwasher")
    & (world.orders["code"] != LEMON["code"])
    & (world.orders["order_date"] >= LEMON["start"])
    & (world.orders["order_date"] <= LEMON["end"])
).to_numpy()
came_back = (world.orders["warranty_claim"].to_numpy().astype(bool)) | (world.orders["returned"].to_numpy().astype(bool))
after_alarm = (
    lemon_rows & (world.orders["order_date"] >= ring_lemon_model).to_numpy()
    if ring_lemon_model is not None
    else np.zeros(len(world.orders), bool)
)
lemon_saving = (
    after_alarm.sum() * (rate(lemon_rows, came_back) - rate(other_dish, came_back)) * (PRICE["defect"] + lost_of["product"])
)
lemon_saving_true = float(
    true_bill.loc[after_alarm, "product"].sum() - after_alarm.sum() * true_bill.loc[other_dish, "product"].mean()
)
policy_day = pd.Timestamp(POLICY["date"])
since_policy = (world.orders["order_date"] >= policy_day).to_numpy()
same_span_before = (
    (world.orders["order_date"] < policy_day)
    & (world.orders["order_date"] >= policy_day - (world.orders["order_date"].max() - policy_day))
).to_numpy()
fees = float(world.orders.loc[since_policy, "restocking_fee"].sum())
backlash_true = float(
    (true_bill.loc[since_policy, "returns"].mean() - true_bill.loc[same_span_before, "returns"].mean()) * since_policy.sum()
)
refund_share = lambda rows: float(watch.loc[rows, "says_returns"].mean())  # noqa: E731
refund_before, refund_after = refund_share((watch["date"] > LEARN_END) & (watch["date"] < policy_day)), refund_share(
    watch["date"] >= policy_day
)
AVOIDABLE = 0.5  # share of the weekly cost that stops once somebody acts: an assumption, varied below
value = pd.DataFrame(
    {
        "what an earlier alarm changes": [
            f"the courier is dealt with {weeks_model:.0f} weeks before the quarterly survey shows it",
            f"the product is withdrawn on {when_known(ring_lemon_model)} instead of {long_day(LEMON['end'])}",
            "nothing to stop: the policy is the company's own decision",
        ],
        "counted from the orders table": [courier_week * weeks_model * AVOIDABLE, lemon_saving, np.nan],
        "the simulator's own bill": [courier_week_true * weeks_model * AVOIDABLE, lemon_saving_true, np.nan],
        "would a count of ticket categories have rung?": [
            f"yes, {weeks_agents - weeks_model:.0f} weeks sooner" if agents_first else "no",
            "no",
            "no",
        ],
    },
    index=["Late deliveries in the South", f"{LEMON['brand']} {LEMON['code']}", "Refunds after the policy change"],
)
display(
    value.style.format(
        {"counted from the orders table": "${:,.0f}", "the simulator's own bill": "${:,.0f}"}, na_rep="see the text"
    )
)
sensitivity = pd.DataFrame(
    {
        f"{int(100 * share)}% of the weekly cost avoidable": {
            f"acting {int(w)} weeks sooner": courier_week * w * share
            for w in (4, 8, round(weeks_model), round(weeks_agents))
        }
        for share in (0.25, 0.5, 0.75)
    }
)
display(sensitivity.style.format("${:,.0f}"))
LABELLING = len(world.labels) * 2 * 1.0 / 60 * 30.0  # two annotators, about a minute per review, $30 an hour: an assumption
model_only = lemon_saving + (0.0 if agents_first else courier_week * weeks_model * AVOIDABLE)
explain(
    "From alarms to dollars, and what the model adds over the cheap alternative",
    why="an alarm is worth what it lets the company avoid: the weekly cost of the problem, times the weeks gained over the way it would otherwise have been noticed, times the share of that cost "
    "that stops once somebody acts. The first two can be counted; the third is an assumption and is varied. And the credit has to be split honestly between the model and what a plain count "
    "of ticket categories would have caught.",
    good="savings that stay well above the cost of labelling under the cautious assumptions, and that are credited to the cheapest tool that delivers them.",
    bad="adding every alarm to the model's account; or a single figure with no sign of how much of it is assumption.",
    here=f"late deliveries in the South cost about {usd(courier_week)} a week counted from the orders table (credits, damaged goods, and repeat orders lost at the estimated rate); the simulator's "
    f"own figure is {usd(courier_week_true)}. The survey showed the problem on {when_known(ring_south_nps)}. Acting on the model's alarm, {weeks_model:.0f} weeks "
    f"sooner, with half of the cost avoidable, is worth {usd(courier_week * weeks_model * AVOIDABLE)}; the table below it runs from "
    f"{usd(sensitivity.to_numpy().min())} to {usd(sensitivity.to_numpy().max())} depending on the assumptions. "
    + (
        f"But the count of the agents' categories rings {weeks_agents - weeks_model:.0f} weeks before the model does, so that "
        f"saving belongs to a control chart, not to text mining. "
        if agents_first
        else "No cheaper signal rings sooner, so this saving is the model's. "
    )
    + f"The failing product is the model's own catch: withdrawing it on the alarm date instead of at the end of August spares {int(after_alarm.sum()):,} sales and about {usd(lemon_saving)} "
    f"({usd(lemon_saving_true)} on the simulator's bill). For refunds, the share of reviews read as a refund complaint goes from {refund_before:.1%} to {refund_after:.1%} after the change; the "
    f"restocking fees collected since are {usd(fees)} and the simulator's bill for the extra bad experiences is {usd(backlash_true)}: on this accounting the policy pays for itself, and what the "
    f"reading adds is the size and the wording of the reaction. Against a labelling cost of about {usd(LABELLING)}, what only the reading model delivers in a year like 2026 is about "
    f"{usd(model_only)}.",
    plain="the biggest saving of the year would have come from a weekly count of what the agents already file, with no model at all. The model that reads reviews adds a smaller, real saving: it "
    "caught the failing dishwasher a month before sales ended, and it measures how much louder the complaints about refunds became.",
)


# %% [markdown]
# ## 16 · Putting it to work: monitoring, privacy and the model card
#
# A text model ages faster than most: products change, a policy changes, customers find new words. This chapter
# sets the alarms that say when to relabel and retrain, what must be masked before a text leaves the company, and
# writes down in one table what the system is for and what it must not be used for.

# %%
chapter("16 · Putting it to work: monitoring, privacy and the model card")
known_words = set(vocab_wv)  # the words seen at least five times in the texts of 2025
watch_month = watch["date"].dt.to_period("M")
unknown_share = (
    pd.Series(
        [np.mean([w not in known_words for w in ws]) if ws else np.nan for ws in map(tx.words, watch["clean"])],
        index=watch.index,
    )
    .groupby(watch_month)
    .mean()
)
unsure_share = (
    pd.Series(((watch_scores > 0.35) & (watch_scores < 0.65)).any(axis=1), index=watch.index).groupby(watch_month).mean()
)  # a complaint the model can neither affirm nor rule out
flag_columns_all = [f"says_{a}" for a in ASPECTS]
bucket = np.where(
    watch[flag_columns_all].any(axis=1), watch[flag_columns_all].to_numpy().argmax(1), len(ASPECTS)
)  # first complaint read, or none
mix_of = lambda rows: (np.bincount(bucket[rows], minlength=len(ASPECTS) + 1) + 0.5) / (
    rows.sum() + 0.5 * (len(ASPECTS) + 1)
)  # noqa: E731
reference_mix = mix_of((watch["date"] <= LEARN_END).to_numpy())
quarter_of = watch["date"].dt.to_period("Q")
psi = pd.Series(
    {
        str(q): float(
            (
                (mix_of((quarter_of == q).to_numpy()) - reference_mix)
                * np.log(mix_of((quarter_of == q).to_numpy()) / reference_mix)
            ).sum()
        )
        for q in sorted(quarter_of.unique())
        if q.year == 2026
    }
)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
axes[0].plot(unknown_share.index.to_timestamp(), unknown_share, color=BLUE, lw=1.8, label="words not seen in 2025")
axes[0].plot(
    unsure_share.index.to_timestamp(),
    unsure_share,
    color=ORANGE,
    lw=1.8,
    label="reviews with a complaint the model is unsure of",
)
axes[0].axvline(pd.Timestamp("2026-01-01"), color=INK, lw=0.8, ls=":")
axes[0].set(title="Two monthly signs that the language is moving", ylim=(0, None))
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
axes[0].legend(frameon=False, fontsize=8)
axes[1].bar(psi.index, psi, color=BLUE)
axes[1].axhline(0.1, color=GREY, ls="--", lw=1)
axes[1].axhline(0.25, color=ORANGE, ls="--", lw=1)
axes[1].set(title="Shift of the complaint mix against 2025 (PSI)")
plt.tight_layout()
plt.show()
masked = {"reviews": int(reviews["has_contact"].sum()), "tickets": int(tickets["has_contact"].sum())}
card = pd.DataFrame(
    [
        (
            "What it is for",
            "Counting, every week, what customers complain about by region and product, and ringing when a complaint leaves its usual range. Finding the product, city, date and order a text names.",
        ),
        (
            "What it is not for",
            "Deciding anything about one customer or one employee from one text. Answering customers without a person: the assistant of chapter 14 is not ready for that.",
        ),
        (
            "Data",
            f"{len(world.reviews):,} reviews and {len(world.tickets):,} tickets of an invented retailer, 2025-2026, from a documented simulator (seed {SEED}). {len(lab):,} reviews labelled by two annotators and adjudicated.",
        ),
        (
            "Models",
            f"Sentiment: {SELF_FAMILY}. Complaints: {best_topic}. Entities: {NER_READER}. All fitted on labels up to June 2026 and examined on July to December.",
        ),
        (
            "Measured on the exam period",
            f"Sentiment macro F1 {exam_table.iloc[1, 0]:.3f} ({exam_table.iloc[1, 1]:.3f} to {exam_table.iloc[1, 2]:.3f}); complaints {exam_table.iloc[3, 0]:.3f}; entities {ner_exam_f1.loc['all types', 'F1']:.3f}.",
        ),
        (
            "Known limits",
            f"Weakest complaint: {weak_topic.lower()} (F1 {exam_per_topic.loc[weak_topic, 'F1']:.2f}). {int((reviews['lang'] == 'es').sum()):,} reviews are in Spanish and the labels are almost all in English. Sarcasm is misread.",
        ),
        (
            "What is simulated",
            "The data, and the language model of chapters 13 and 14: no model was run; a stand-in with stated error rates wrote its answers. Its numbers describe the method, not a product.",
        ),
        (
            "Privacy",
            f"Phone numbers, e-mail addresses and order numbers are masked before any model reads a text ({masked['reviews']:,} reviews carried contact details). Nothing is sent outside the company by the models that are kept.",
        ),
        (
            "Monitoring",
            "Monthly: share of unknown words, share of unsure reviews, shift of the complaint mix (PSI above 0.25 means relabel 300 reviews and re-examine). Half-yearly: a fresh random sample labelled by two people.",
        ),
        (
            "Owner and review",
            "Customer experience analytics owns it; reviewed every six months or when a product line or a policy changes.",
        ),
    ],
    columns=["", "Model card: voice of the customer"],
).set_index("")
display(card)
psi_worst = psi.idxmax()
unsure_2025, unsure_2026 = float(unsure_share[unsure_share.index.year == 2025].mean()), float(
    unsure_share[unsure_share.index.year == 2026].mean()
)
unsure_grew = unsure_2026 > 1.3 * unsure_2025
explain(
    "Monitoring: has the language moved?",
    why="the classifier learnt the words of one period. Three cheap signals say whether later text still looks like it: the share of words it never saw, the share of reviews on which it is "
    "undecided, and how far the mix of complaints has moved from the reference year (the population stability index, PSI: below 0.1 nothing has changed, above 0.25 something has). None of them "
    "needs a label, so they can run every month; labels are for confirming what they suggest.",
    good="flat lines, and a PSI that moves when something real happened and only then.",
    bad="waiting for the next labelled sample to find out that the model went blind six months ago; or retraining on every wiggle.",
    here=f"the share of words not seen in 2025 is {unknown_share[unknown_share.index.year == 2025].mean():.1%} on average in 2025 and {unknown_share[unknown_share.index.year == 2026].mean():.1%} in 2026; the share of "
    f"reviews with an undecided complaint goes from {unsure_2025:.1%} to {unsure_2026:.1%}. The complaint mix moves "
    f"most in {psi_worst} (PSI {psi.max():.3f}), "
    + (
        "above the 0.25 line: time to relabel"
        if psi.max() > 0.25
        else (
            "between the two lines: worth a look, not yet a retraining"
            if psi.max() > 0.1
            else "below the 0.1 line: the three planted problems change which complaints are frequent in one region or one product, not the overall mix"
        )
    )
    + ". On the labelled exam the models held (chapter 15)"
    + (
        "; the growing share of undecided reviews is the one signal that asks for a look, and the next labelled sample should be drawn from those reviews."
        if unsure_grew
        else ", which agrees with these signals."
    ),
    plain="three inexpensive monthly checks tell whether customers have started to write differently. "
    + (
        f"The words and the mix of complaints barely moved in 2026, but the model is undecided on more reviews than before ({unsure_2026:.0%} against {unsure_2025:.0%}): that is where the next labels should go."
        if unsure_grew
        else "In 2026 they did not, by much, and the exam confirms the models still read them well."
    ),
)

# %% [markdown]
# ## 17 · Glossary
#
# Every term of this project, defined by what it did here. The last column is the chapter that demonstrates it.

# %%
chapter("17 · Glossary")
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
# ## 18 · Decisions: what the customer experience team does on Monday

# %%
chapter("18 · Decisions: what the customer experience team does on Monday")
big_rag = rag_table.loc[BEST_RAG]
decisions = [
    f"**Start with a control chart on what the agents already file, by region, this week.** It needs no model and it rang on {when_known(ring_south_agents)}, {weeks_after(ring_south_agents, COURIER['start']):.0f} "
    f"weeks after the courier problem began and {weeks_agents:.0f} weeks before the quarterly survey showed it. That alone was worth about {usd(courier_week * weeks_agents * AVOIDABLE)} in 2026 if half of the "
    f"weekly cost could have been stopped.",
    f"**Then read every review with the two classifiers, each week by region and each month by product.** On the exam they score {exam_table.iloc[1, 0]:.3f} (sentiment) and {exam_table.iloc[3, 0]:.3f} "
    f"(complaints), against {exam_table.iloc[0, 0]:.3f} for the stars and {exam_table.iloc[2, 0]:.3f} for a keyword list. They rang for the refund policy on {when_known(ring_returns_model)}, where no ticket "
    f"category moved, and flagged {LEMON['brand']} {LEMON['code']} on {when_known(ring_lemon_model)}, a month before it stopped being sold: about {usd(lemon_saving)}.",
    f"**Rank complaints by what they cost, not by how many there are.** Priced with finance's list and the measured drop in repeat purchases, {ranking.index[0].lower()} and {ranking.index[1].lower()} carry "
    f"{share_cost.iloc[:2].sum():.0%} of the cost among customers who wrote. The order agrees with the simulator's true cost at {rank_model.statistic:.2f}; a plain count of complaints agrees at {rank_count.statistic:.2f}.",
    f"**Do not put the assistant in front of customers yet.** With the rates assumed for a large model it answers {assist_table.loc['large', 'answered right']:.0%} of real policy questions right and "
    f"{assist_table.loc['large', 'answered wrong']:.0%} wrong, and nets {usd(assist_table.loc['large', 'net a year'])} a year. Use it to draft answers for agents, with its passages shown, always with the "
    f"'in force today' filter. The first thing to improve is the search on questions as customers type them: with the right passage in hand the ceiling is {rag_table.loc['large'].iloc[3, 0]:.0%}.",
    f"**Before trusting any language model with labels, measure it as chapter 13 does, on 300 reviews labelled by people.** The profile used here is an assumption. What the chapter establishes is the "
    f"procedure: count unreadable answers as failures, compare kappa with the human-to-human value ({kappa_people:.2f}), look at sarcasm and neutral reviews separately, fence the review in the prompt.",
    f"**Not adopted, with the reason.** Self-training ({f_after - f_before:+.3f}), word vectors trained on our own texts ({vector_table.iloc[0, 0]:.2f} against {ladder.loc[SELF_FAMILY, 'macro F1']:.2f}), the small "
    f"Transformer ({max(f_scratch, f_tuned):.2f}), a CRF for entities ({crf_f1.loc['all types', 'F1']:.3f} against {rule_f1.loc['all types', 'F1']:.3f} for rules), and topic models as anything more than a way "
    f"to explore (agreement with the true subject {kept_summary['agreement with the true subject (NMI)']:.2f}).",
]
for line in decisions:
    say("- " + line)


# %% [markdown]
# ## Tests
#
# The checks below run every time the notebook is built. If one fails, the page is not published.


# %%
def test_the_simulator_gives_the_same_company_every_time():
    again = sim.simulate()
    assert again.reviews["text"].equals(world.reviews["text"]) and again.tickets["text"].equals(world.tickets["text"])
    assert (
        again.labels.equals(world.labels)
        and again.entities.equals(world.entities)
        and again.questions.equals(world.questions)
    )


def test_the_split_is_by_time_and_the_exam_is_last():
    assert lab.loc[is_learn, "date"].max() <= LEARN_END < lab.loc[is_choose, "date"].min()
    assert lab.loc[is_choose, "date"].max() < EXAM_START <= lab.loc[is_exam, "date"].min()
    assert int(is_learn.sum() + is_choose.sum() + is_exam.sum()) == len(lab) and not (is_learn & is_exam).any()


def test_kappa_is_agreement_beyond_chance():
    from sklearn.metrics import cohen_kappa_score

    a, b = np.array(list("xxxyyyzzxy")), np.array(list("xxyyyyzzzy"))
    ours = nlp.cohen_kappa(a, b)
    assert abs(ours["kappa"] - cohen_kappa_score(a, b)) < 1e-12 and abs(ours["observed"] - 0.8) < 1e-12
    assert abs(nlp.cohen_kappa(a, a)["kappa"] - 1) < 1e-12


def test_f1_averages_match_the_reference_implementation():
    truth, said = Y_topics[is_exam], exam_topic_says
    table = nlp.f1_table(truth, said, [NAMES[a] for a in ASPECTS])
    assert abs(table["F1"].iloc[: len(ASPECTS)].mean() - f1_score(truth, said, average="macro", zero_division=0)) < 1e-9
    assert abs(macro(y_sent[is_exam], exam_sent_says) - f1_score(y_sent[is_exam], exam_sent_says, average="macro")) < 1e-12


def test_overlap_metrics_on_cases_with_a_known_answer():
    same, other = "returns are accepted within 15 days".split(), "the oven door does not close".split()
    assert (
        nlp.rouge_n(same, same, 2)["f1"] == 1
        and nlp.rouge_l(same, same)["f1"] == 1
        and abs(nlp.bleu(same, same)["bleu"] - 1) < 1e-9
    )
    assert nlp.rouge_n(other, same, 1)["f1"] == 0 and nlp.meteor(other, same)["meteor"] == 0
    assert nlp.bleu(same[:3], same)["brevity"] < 1  # a text shorter than its reference is penalised
    assert (
        abs(nlp.perplexity_from_nll(1000 * np.log(50), 1000) - 50) < 1e-6
    )  # a model that hesitates between 50 words has perplexity 50


def test_an_entity_counts_only_with_its_exact_characters_and_type():
    key = [{(0, 9, "ORDER"), (20, 26, "MONEY")}]
    assert nlp.entity_f1(key, key, ent.KINDS).loc["all types", "F1"] == 1
    half = nlp.entity_f1(key, [{(0, 5, "ORDER"), (20, 26, "MONEY")}], ent.KINDS).loc["all types"]
    assert half["precision"] == 0.5 and half["recall"] == 0.5
    text = ner_learn["text"].iloc[0]
    offsets = [(s, e) for _, s, e in ent.pieces(text)]
    spans = ner_learn["gold"].iloc[0]
    assert nlp.spans_from_tags(nlp.tags_from_spans(spans, offsets), offsets) == spans


def test_marking_an_answer():
    passage = "Large appliances can be returned within 15 days of delivery."
    assert rag.mark("That would be 15 days.", "15 days", True, passage) == dict(
        abstained=False, correct=True, grounded=True, hallucinated=False
    )
    wrong = rag.mark("That would be 30 days.", "15 days", True, passage)
    assert not wrong["correct"] and not wrong["grounded"] and wrong["hallucinated"]
    assert (
        rag.mark(responder.ABSTAIN, "15 days", True, passage)["abstained"]
        and rag.mark(responder.ABSTAIN, "", False, passage)["correct"]
    )


def test_the_stand_in_keeps_the_rates_it_declares():
    plain_review = dict(sentiment=0, complaints=["delivery"], sarcasm=False, implicit=False, spanish=False, injection=False)
    drawn = [llm.parse_label(responder.label(k, plain_review, "large", "zero-shot", SEED)) for k in range(4000)]
    assert abs(np.mean([d[0] == "negative" for d in drawn if d[0]]) - responder.PROFILE["large"]["sentiment"]) < 0.02
    assert (
        abs(
            np.mean([not d[2] for d in drawn])
            - (
                1
                - (1 - responder.PROFILE["large"]["bad_format"])
                * (1 - responder.PROFILE["large"]["off_list"] * responder.PROFILE["large"]["recall"])
            )
        )
        < 0.03
    )
    assert all(
        llm.parse_label(responder.label(k, plain_review, "small", "few-shot + schema", SEED))[2] for k in range(500)
    )  # with the schema every answer can be read
    assert responder.label(7, plain_review, "large", "few-shot", SEED) == responder.label(
        7, plain_review, "large", "few-shot", SEED
    )


def test_a_better_prompt_never_turns_a_right_answer_into_a_wrong_one():
    before, after = (
        runs[("large", "zero-shot")]["sentiment"].to_numpy(),
        runs[("large", "few-shot + schema")]["sentiment"].to_numpy(),
    )
    assert not ((before == true_sent) & (after != true_sent)).any()
    assert llm_table.loc[("large", "few-shot + schema"), "answers in the asked format"] == 1


def test_the_filter_keeps_withdrawn_pages_away_from_the_assistant():
    assert all(is_current[rows].all() for rows in retrieved[True]) and any(
        (~is_current[rows]).any() for rows in retrieved[False]
    )
    assert answers[BEST_RAG]["outdated"].sum() == 0 and filter_ok


def test_no_alarm_rings_before_its_problem_starts():
    for rang, start in (
        (ring_south_model, COURIER["start"]),
        (ring_south_agents, COURIER["start"]),
        (ring_returns_model, POLICY["date"]),
        (ring_lemon_model, LEMON["start"]),
    ):
        assert rang is not None and rang > pd.Timestamp(start)
    assert (
        scan_products["p_holm"] >= scan_products["p"] - 1e-12
    ).all()  # the correction for many looks can only make a flag harder to get


def test_the_money_adds_up():
    assert abs(ranking["cost among customers who wrote"].sum() - cost_reviews.sum()) < 1e-6
    assert all(
        abs(assist_table["net a year"] - (assist_table["saved a year"] - assist_table["cost of wrong answers a year"]))
        < 1e-6
    )
    assert abs(assist_table[["answered right", "handed to an agent", "answered wrong"]].sum(axis=1) - 1).max() < 1e-9


def test_search_scores_are_what_they_say():
    order_right, order_wrong = np.arange(len(passages)), np.arange(len(passages))[::-1]
    perfect = rag.retrieval_scores(
        [np.r_[np.flatnonzero(chunk_doc == g)[0], np.flatnonzero(chunk_doc != g)] for g in gold_doc[:20]],
        gold_doc[:20],
        chunk_doc,
    )
    assert perfect["recall@1"] == 1 and perfect["MRR"] == 1 and order_right[0] != order_wrong[0]
    assert search_table.loc[HYBRID, "recall@5"] >= search_table.loc[HYBRID, "recall@1"]


def test_every_topic_was_demonstrated():
    assert missing_topics == [] and len(TOPICS) == 64
    assert set(covered()) >= {en for _, en, _ in TOPICS}


def test_the_summary_quotes_what_the_code_produced():
    assert (
        f"{len(world.reviews):,}",
        f"{len(world.tickets):,}",
        f"{len(lab):,}",
        f"{kappa_sentiment['kappa']:.2f}",
    ) == PINS["data"]
    assert (
        f"{exam_table.iloc[1, 0]:.3f}",
        f"{exam_table.iloc[0, 0]:.3f}",
        f"{exam_table.iloc[3, 0]:.3f}",
        f"{exam_table.iloc[2, 0]:.3f}",
        f"{ner_exam_f1.loc['all types', 'F1']:.3f}",
    ) == PINS["exam"]
    assert (
        when_known(ring_south_agents),
        when_known(ring_south_model),
        when_known(ring_south_nps),
        when_known(ring_returns_model),
        when_known(ring_lemon_model),
    ) == PINS["watch"]
    assert (
        usd(courier_week),
        usd(courier_week * weeks_agents * AVOIDABLE),
        usd(lemon_saving),
        usd(LABELLING),
        f"{rank_model.statistic:.2f}",
        f"{rank_count.statistic:.2f}",
    ) == PINS["money"]
    assert (
        f"{vector_table.iloc[0, 0]:.2f}",
        f"{f_after - f_before:+.3f}",
        f"{max(f_scratch, f_tuned):.2f}",
        f"{rule_f1.loc['all types', 'F1']:.3f}",
        f"{crf_f1.loc['all types', 'F1']:.3f}",
        f"{search_table.loc[HYBRID, 'recall@5']:.1%}",
    ) == PINS["discarded"]
    assert (
        f"{llm_kappa['kappa']:.2f}",
        f"{kappa_third:.2f}",
        f"{kappa_people:.2f}",
        f"{student_f1[len(pool)]:.3f}",
        f"{attack_table.loc['small', 'plain prompt']:.0%}",
    ) == PINS["labeller"]
    assert (f"{rag_table.loc['large'].iloc[0, 2]:.0%}", f"{rag_table.loc[BEST_RAG].iloc[0]:.1%}", f"{rag_table.loc[BEST_RAG].iloc[2]:.1%}", f"{assist_table.loc['large', 'answered right']:.0%}",
            f"{assist_table.loc['large', 'answered wrong']:.0%}", usd(assist_table.loc["large", "net a year"]), f"{len(TOPICS)}") == PINS["assistant"]  # fmt: skip


# %%
PINS = {
    "data": ("34,971", "30,686", "2,969", "0.80"),
    "exam": ("0.872", "0.551", "0.811", "0.461", "0.981"),
    "watch": ("23 Mar 2026", "6 Apr 2026", "15 Jul 2026", "5 Oct 2026", "1 Aug 2026"),
    "money": ("$7,140", "$58,138", "$20,727", "$3,000", "0.98", "0.48"),
    "discarded": ("0.70", "-0.003", "0.80", "0.980", "0.972", "86.5%"),
    "labeller": ("0.82", "0.76", "0.84", "0.854", "39%"),
    "assistant": ("45%", "79.4%", "8.0%", "67%", "16%", "-$2,071", "64"),
}  # the figures quoted in the summary at the top; the last test fails if the code no longer produces them
exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no", "-W", "ignore::DeprecationWarning")
assert exit_code == 0, "a test failed: the page must not be built"


# %% tags=["export"]
# Everything the project page shows is written here by the code above; nothing on the page is typed by hand.
series_of = lambda values, nd=4: [
    None if pd.isna(v) else round(float(v), nd) for v in np.asarray(values, dtype=float).ravel()
]  # noqa: E731
records = lambda frame: json.loads(frame.to_json(orient="records", date_format="iso"))  # noqa: E731
day = lambda d: None if d is None or pd.isna(d) else f"{pd.Timestamp(d):%Y-%m-%d}"  # noqa: E731
weekly_out = lambda series, result, since="2025-07-01": {
    "weeks": [day(w) for w in series.index[series.index >= since]],
    "share": series_of(series.loc[series.index >= since, "share"]),
    "limit": series_of(result["limit"].reindex(series.index[series.index >= since])),
}  # noqa: E731
ladder_out = {name: float(ladder.loc[name, "macro F1"]) for name in ladder.index}
ladder_out.update({"mean of Word2Vec vectors": float(vector_table.iloc[0, 0]), "self-training on the unlabelled pool": float(f_after), "small Transformer, from scratch": float(f_scratch), "small Transformer, masked pre-training": float(f_tuned),
                   "classifier trained on the simulated model's labels": float(student_f1[len(pool)])})  # fmt: skip
results = {
    "seed": SEED,
    "data": {"reviews": int(len(world.reviews)), "tickets": int(len(world.tickets)), "usable": int(usable.sum()), "labelled": int(len(lab)), "learn": int(is_learn.sum()), "choose": int(is_choose.sum()), "exam": int(is_exam.sum()),
             "docs": int(len(world.docs)), "passages": int(len(passages)), "withdrawn_passages": int((~is_current).sum()), "questions": int(len(all_q)), "unanswerable": int((~all_q["answerable"]).sum()), "orders": int(len(world.orders)),
             "kappa_annotators": float(kappa_sentiment["kappa"]), "spanish": int((reviews["lang"] == "es").sum()), "spam": int(reviews["spam"].sum()), "with_contact": int(reviews["has_contact"].sum()), "pool": int(len(pool)),
             "entities": int(len(world.entities)), "annotators_missed": float(missed_by_people)},  # fmt: skip
    "exam": {"table": [{"task": task, "approach": name, **{k: (None if pd.isna(v) else float(v)) for k, v in row.items()}} for (task, name), row in exam_table.iterrows()], "per_topic": records(exam_per_topic.reset_index(names="topic")),
             "ner": float(ner_exam_f1.loc["all types", "F1"]), "ner_reader": NER_READER, "mcnemar_p": float(exam_duel["p"]), "gap_keywords": [float(np.percentile(exam_gap, q)) for q in (2.5, 50, 97.5)],
             "llm_gap": [float(np.percentile(llm_vs_model, q)) for q in (2.5, 50, 97.5)]},  # fmt: skip
    "ladder": ladder_out,
    "names": {"stars": STARS, "best_sentiment": SELF_FAMILY, "best_topic": best_topic, "keywords": KEY},
    "complaints": {
        "keyword_macro": float(averages.loc[KEY, "macro average"]),
        "best_macro": float(averages.loc[best_topic, "macro average"]),
    },
    "ner": {
        "rules": records(rule_f1.reset_index(names="type")),
        "crf": records(crf_f1.reset_index(names="type")),
        "gap": [float(gap_lo), float(gap_hi)],
        "winner": ner_winner,
    },
    "topics_model": {
        "kept": TOPIC_MODEL,
        "k": K_TOPICS,
        "nmi": float(kept_summary["agreement with the true subject (NMI)"]),
        "table": records(kept_table),
        "south": [late_south_before, late_south_after],
        "rest": [late_rest_before, late_rest_after],
    },
    "unlabelled": {"budgets": records(budgets.reset_index()), "tau": TAU, "pseudo_right": pseudo_right, "added": int(self_history[0]["added"]), "tiny": records(tiny_table.reset_index(names="labels")), "blank_right": blank_right,
                   "blank_constant": blank_constant, "perplexity": {k: float(v) for k, v in ppl.items()}, "weights": int(pretrained.size)},  # fmt: skip
    "search": {"table": records(search_table.reset_index(names="search")), "retriever": RETRIEVER, "mcnemar_p": float(search_duel["p"]), "only_meaning": int(len(only_meaning)), "only_keyword": int(len(only_keyword)),
               "index": records(index_table.reset_index()), "withdrawn_shown": float(withdrawn_shown.mean()), "withdrawn_first": float(withdrawn_first.mean())},  # fmt: skip
    "llm": {"table": records(llm_table.reset_index()), "kappa": float(llm_kappa["kappa"]), "band": [float(llm_band[0]), float(llm_band[1])], "kappa_third": float(kappa_third), "kappa_people": float(kappa_people),
            "slices": records(slice_table.reset_index(names="slice")), "temperature": {k: float(v) for k, v in temperature_table.items()}, "attack": records(attack_table.reset_index(names="model")), "attacked": int(len(attacked)),
            "cost": records(cost_table.reset_index(names="who")), "student": {str(k): float(v) for k, v in student_f1.items()}, "pool_cost": float(pool_cost), "profiles": responder.PROFILE, "prompts": responder.PROMPT, "prices": responder.PRICE},  # fmt: skip
    "rag": {"table": records(rag_table.reset_index()), "conditions": list(CONDITIONS), "planted_use": float(planted_use), "measured_use": float(measured_use), "judge": {k: float(v) for k, v in judge_table.items()}, "judge_kappa": float(judge_kappa),
            "audit": int(len(audit)), "judge_rates": [specificity_hat, sensitivity_hat]},  # fmt: skip
    "assist": {"table": records(assist_table.reset_index()), "wrong_cost": float(WRONG_ANSWER_COST), "questions": int(len(recent_q)), "contact_cost": float(PRICE["contact"]), "all_before": float(all_wait_before.median()),
               "all_after": float(all_wait_after.median()), "wrong_a_year": {m: float(assist_table.loc[m, "cost of wrong answers a year"] / WRONG_ANSWER_COST) for m in assist_table.index}},  # fmt: skip
    "summaries": {
        "table": records(summary_table.reset_index()),
        "faults": {
            name: {m: float(part[m].mean()) for m in metric_names} | {"n": int(len(part))}
            for name, part in groups_s.items()
        },
        "planted_wrong": planted_wrong,
        "pages": int(summaries["doc"].nunique()),
    },
    "watch": {
        "south": {**weekly_out(series_south, limit_south), "agents": weekly_out(series_agents, limit_agents), "start": day(COURIER["start"]), "ring_model": day(ring_south_model), "ring_agents": day(ring_south_agents), "ring_stars": day(ring_south_stars),
                  "ring_nps": day(ring_south_nps), "nps": {"quarters": list(nps_region.index.astype(str)), "south": series_of(nps_region["South"], 1), "rest": series_of(nps_region["other regions"], 1)}},
        "returns": {**weekly_out(series_returns, limit_returns), "start": day(POLICY["date"]), "ring_model": day(ring_returns_model), "ring_agents": day(ring_returns_agents)},
        "lemon": {"months": [str(m) for m in lemon_share.index], "product": series_of(lemon_share[LEMON["code"]]), "others": series_of(lemon_share["other dishwashers"]), "start": day(LEMON["start"]), "end": day(LEMON["end"]), "ring": day(ring_lemon_model),
                  "code": LEMON["code"], "brand": LEMON["brand"], "tests": int(len(scan_products)), "false_flags": int(len(other_flags)), "unadjusted": unadjusted_flags},
        "table": {column: {row: when_known(v) if not isinstance(v, str) else v for row, v in watch_table[column].items()} for column in watch_table},
    },  # fmt: skip
    "money": {"courier_week": float(courier_week), "courier_week_true": float(courier_week_true), "weeks_agents": float(weeks_agents), "weeks_model": float(weeks_model), "avoidable": AVOIDABLE, "lemon_saving": float(lemon_saving),
              "lemon_saving_true": float(lemon_saving_true), "lemon_units": int(after_alarm.sum()), "labelling": float(LABELLING), "fees": fees, "backlash_true": backlash_true, "refund_share": [refund_before, refund_after], "model_only": float(model_only),
              "ranking": records(ranking.reset_index(names="complaint")), "repeat": records(repeat_table.reset_index(names="complaint")), "rank": {"priced": float(rank_model.statistic), "counted": float(rank_count.statistic), "tickets": float(rank_tickets.statistic)},
              "floor": float(cost_reviews.sum()), "true_total": float(true_cost.sum()), "followed": int(len(followed))},  # fmt: skip
    "drift": {
        "months": [str(m) for m in unknown_share.index],
        "unknown": series_of(unknown_share),
        "unsure": series_of(unsure_share),
        "psi": {k: float(v) for k, v in psi.items()},
    },
    "kpis": {
        "nps_quarters": list(nps_region.index.astype(str)),
        "nps_south": series_of(nps_region["South"], 1),
        "nps_rest": series_of(nps_region["other regions"], 1),
    },
    "card": records(card.reset_index().rename(columns={"": "item", "Model card: voice of the customer": "text"})),
    "decisions": decisions,
    "tests_run": 15,
    "covered": covered(),
    "where": story.where(),
    "seconds": round(time.time() - T0),
    "python": platform.python_version(),
    "versions": {
        p: version(p)
        for p in (
            "numpy",
            "pandas",
            "scikit-learn",
            "scipy",
            "torch",
            "gensim",
            "faiss-cpu",
            "sklearn-crfsuite",
            "tokenizers",
            "matplotlib",
        )
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ml07_voice_of_customer.results.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
print(f"{len(TOPICS)} topics · {results['tests_run']} tests · {results['seconds']} seconds")
