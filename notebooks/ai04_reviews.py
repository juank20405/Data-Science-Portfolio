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
# # What 8,000 broadband reviews are really about
#
# **Question.** Nobody can read 8,000 reviews. What are customers talking about, which complaints cost the most
# stars, and has anything changed recently?
#
# **Why the obvious analysis fails.**
#
# - **"Count the keywords."** A customer who writes "buffering" or "lag" never types "slow", and one who writes
#   "not a single outage" is counted as a complaint about outages.
# - **"Run a topic model."** A topic model always returns as many themes as it is asked for. Whether they are
#   themes or accidents of the starting point has to be checked by running it again.
# - **"Fix what people mention most."** How often something is mentioned and how many stars it costs are two
#   different numbers, and here they rank the themes in nearly opposite orders.
# - **"Watch for complaints going up."** With twelve regions and seven themes there are 84 lines on the chart, and
#   every month some of them go up by chance.
#
# **Approach.**
#
# 1. Generate 8,000 reviews with a star rating, a region and a month. What each sentence is about, and whether it
#    is a complaint, is kept aside as the truth.
# 2. Find the themes without labels (NMF on sentences), choose how many by stability across restarts, and check
#    them against the truth.
# 3. Classify each sentence as praise or complaint with a model trained only on star ratings, against a word-list
#    baseline.
# 4. Measure what each theme costs in stars, from the extracted mentions and from the true ones.
# 5. Monitor 84 region-theme series with a control limit that accounts for looking at all of them.
# 6. Build a search that matches meaning, and score it against keyword search.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import re
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 190, "display.max_colwidth", 120)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · Reviews with a known anatomy
#
# A review has one to three sentences. Each sentence is about one of seven themes and is either praise or a
# complaint. The star rating starts from 3.7, loses stars for each complaint and gains a little for each piece of
# praise, by an amount that depends on the theme, and is rounded to 1 to 5. Price is mentioned most and costs
# least; outages are mentioned least and cost most. In one region, Northfield, outage complaints become four
# times as frequent from month 15.

# %%
ASPECTS = {  # theme: (share of mentions, share that are complaints, stars lost per complaint)
    "Price": (0.24, 0.55, 0.5),
    "Speed": (0.20, 0.45, 1.3),
    "Support": (0.15, 0.50, 1.1),
    "Router and wifi": (0.13, 0.45, 0.6),
    "Billing": (0.11, 0.50, 1.0),
    "Outages": (0.09, 0.40, 1.6),
    "Installation": (0.08, 0.35, 0.7),
}
PRAISE_GAIN = 0.35  # stars gained per piece of praise, as a share of what a complaint on the theme costs
REGIONS = [
    "Ashby",
    "Brook",
    "Calder",
    "Dunmore",
    "Eastlake",
    "Fenwick",
    "Glenrock",
    "Harrow",
    "Irving",
    "Kingsley",
    "Lowmoor",
    "Northfield",
]
ISSUE = {"region": "Northfield", "aspect": "Outages", "month": 15}
PARTS = {  # theme: (subjects, praise, complaints); a sentence is a subject and one or two phrases of the same kind
    "Price": (
        ["The price", "The monthly cost", "The tariff"],
        [
            "is fair for what you get",
            "is good value",
            "is cheaper than our last provider",
            "has stayed the same for a year",
        ],
        [
            "is too expensive",
            "went up again with no warning",
            "is not worth the money",
            "keeps creeping up",
            "is overpriced",
        ],
    ),
    "Speed": (
        ["The speed", "The download speed", "The broadband speed", "Our connection speed"],
        ["is excellent", "is fast even in the evening", "is quick and smooth", "is exactly what we pay for"],
        [
            "is painfully slow",
            "is nowhere near what we pay for",
            "crawls at peak time",
            "is not fast at all",
            "lags and buffers every night",
        ],
    ),
    "Support": (
        ["Customer service", "The support team", "The help desk", "The agent on the phone"],
        [
            "was friendly and solved it in one call",
            "answered quickly",
            "was patient and helpful",
            "called back as promised",
        ],
        [
            "kept me on hold for an hour",
            "was rude and hung up",
            "passed me between departments",
            "never called back",
            "was unhelpful and read from a script",
        ],
    ),
    "Router and wifi": (
        ["The router", "The wifi", "The wifi signal", "The hub"],
        ["covers the whole house", "is strong in every room", "reaches the garden", "works well upstairs"],
        [
            "keeps restarting",
            "is weak upstairs",
            "does not reach the bedroom",
            "cuts out in the kitchen",
            "needs rebooting every day",
        ],
    ),
    "Billing": (
        ["The bill", "My invoice", "The monthly statement"],
        [
            "is clear and always correct",
            "has been accurate every month",
            "is easy to understand",
            "has never had a wrong charge",
        ],
        [
            "had a wrong charge again",
            "showed a fee nobody could explain",
            "was double what it should be",
            "still charged me after I cancelled",
            "included a payment taken twice",
        ],
    ),
    "Outages": (
        ["The connection", "The line", "The service", "The internet"],
        ["has been rock solid", "never drops", "has not had a single outage", "is reliable with no dropouts"],
        [
            "drops every day",
            "was down for two days",
            "keeps cutting out",
            "had three outages this month",
            "is unreliable with constant dropouts",
        ],
    ),
    "Installation": (
        ["The engineer", "The technician", "The installer"],
        ["arrived on time", "was quick and tidy", "set everything up in an hour", "explained everything clearly"],
        [
            "never showed up",
            "came two weeks late",
            "left cables everywhere",
            "missed the appointment twice",
            "could not get us connected",
        ],
    ),
}


def sentence(aspect: str, bad: int, rng) -> str:
    """A subject and one or two phrases of praise or complaint about one theme."""
    subjects, praise, complaints = PARTS[aspect]
    pool = complaints if bad else praise
    picked = rng.choice(len(pool), size=2 if rng.random() < 0.35 else 1, replace=False)
    return f"{rng.choice(subjects)} {' and '.join(pool[k] for k in picked)}."


def make_reviews(n: int = 8000, seed: int = 404) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reviews, and one row per sentence with what it is really about."""
    rng, names = np.random.default_rng(seed), list(ASPECTS)
    share, complaint, cost = (np.array([ASPECTS[a][i] for a in names]) for i in range(3))
    reviews, sentences = [], []
    for r in range(n):
        region, month = rng.choice(REGIONS), int(rng.integers(1, 25))
        weights, p_complaint = share.copy(), complaint.copy()
        if region == ISSUE["region"] and month >= ISSUE["month"]:
            weights[names.index(ISSUE["aspect"])] *= 3
            p_complaint[names.index(ISSUE["aspect"])] = 0.85
        chosen = rng.choice(
            len(names), size=rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]), replace=False, p=weights / weights.sum()
        )
        stars, parts = 3.7, []
        for a in chosen:
            bad = int(rng.random() < p_complaint[a])
            stars += -cost[a] if bad else PRAISE_GAIN * cost[a]
            text = sentence(names[a], bad, rng)
            parts.append(text)
            sentences.append((r, names[a], bad, text))
        reviews.append((r, region, month, int(np.clip(round(stars + rng.normal(0, 0.6)), 1, 5)), " ".join(parts)))
    return pd.DataFrame(reviews, columns=["review", "region", "month", "stars", "text"]), pd.DataFrame(
        sentences, columns=["review", "aspect", "complaint", "text"]
    )


reviews, truth = make_reviews()
print(f"{len(reviews):,} reviews, {len(truth):,} sentences, average rating {reviews.stars.mean():.2f}")
display(reviews.sample(5, random_state=2))
display(reviews.stars.value_counts(normalize=True).sort_index().to_frame("share of reviews").T)

# %% [markdown]
# ## 2 · Themes without labels, and how many of them
#
# Sentences are turned into TF-IDF vectors $X$ (words and word pairs) and factorised as $X \approx W H$ with every
# entry of $W$ and $H$ non-negative (NMF). A row of $H$ is a theme, a list of weighted terms, and a row of $W$
# says how much of each theme a sentence has.
#
# NMF returns $k$ themes for any $k$. To choose, the model is fitted five times from random starts for each $k$,
# themes are paired across runs with the Hungarian algorithm on cosine similarity, and the **stability** is the
# average similarity of the pairs. A $k$ the data supports gives the same themes every time.

# %%
STOP = sorted(
    set(
        "a an the and or of to in on at for with is are was were be been it its this that they them we our my me i you your he she his her as by from has have had do does did so but if then than there here very just about into out up down over after before again once more most some such only own same too s t can will would could should now what which who when where why how all any both each few other".split()
    )
)
vectorizer = TfidfVectorizer(
    lowercase=True, token_pattern=r"(?u)\b[a-z][a-z]+\b", ngram_range=(1, 2), min_df=5, stop_words=STOP, sublinear_tf=True
)
X = vectorizer.fit_transform(truth.text)
TERMS = np.array(vectorizer.get_feature_names_out())


def stability(k: int, runs: int = 5, sample: int = 5000) -> float:
    """Average cosine similarity of matched themes across pairs of runs from random starts."""
    rows = np.random.default_rng(k).choice(X.shape[0], sample, replace=False)
    H = []
    for seed in range(runs):
        h = NMF(k, init="random", random_state=seed, max_iter=300).fit(X[rows]).components_
        H.append(h / np.linalg.norm(h, axis=1, keepdims=True))
    sims = []
    for a in range(runs):
        for b in range(a + 1, runs):
            S = H[a] @ H[b].T
            r, c = linear_sum_assignment(-S)
            sims.append(S[r, c].mean())
    return float(np.mean(sims))


def purity(k: int) -> tuple[float, int]:
    """Share of sentences whose theme's majority true aspect is their own, and how many true aspects get a theme."""
    assigned = NMF(k, init="nndsvda", random_state=0, max_iter=400).fit_transform(X).argmax(axis=1)
    table = pd.crosstab(assigned, truth.aspect)
    return float(table.max(axis=1).sum() / len(truth)), int(table.idxmax(axis=1).nunique())


choose_k = pd.DataFrame(
    {
        k: {"stability": stability(k), "purity (truth)": purity(k)[0], "true themes found": purity(k)[1]}
        for k in range(4, 11)
    }
).T.rename_axis("themes asked for")
display(choose_k)
K = int(choose_k.stability[choose_k.index >= 5].idxmax())
nmf = NMF(K, init="nndsvda", random_state=0, max_iter=400)
W = nmf.fit_transform(X)
truth["theme"] = W.argmax(axis=1)
naming = pd.crosstab(truth.theme, truth.aspect)
THEME_NAME = naming.idxmax(axis=1).to_dict()  # for scoring only: an analyst would name them from the top terms
top_terms = pd.DataFrame(
    {f"theme {t}": ", ".join(TERMS[np.argsort(-nmf.components_[t])[:7]]) for t in range(K)}, index=["top terms"]
).T
top_terms["majority true aspect"] = [THEME_NAME[t] for t in range(K)]
top_terms["share of its sentences on that aspect"] = [naming.loc[t].max() / naming.loc[t].sum() for t in range(K)]
display(top_terms)
nmf_right = float((truth.theme.map(THEME_NAME) == truth.aspect).mean())
missed = sorted(set(ASPECTS) - set(THEME_NAME.values()))
print(
    f"themes chosen by stability: {K}; sentences in a theme whose majority aspect is their own: {nmf_right:.1%}; aspects with no theme: {missed}"
)

# %% [markdown]
# > **Insight.** Stability does pick seven themes, the number that was planted: 0.92, against 0.81 to 0.86 for
# > every other choice.
#
# > **Insight (seven stable themes are not the seven subjects).** Speed is split into three themes and Price into
# > two, by wording and by whether the sentence praises or complains. Billing, Installation and Outages get no
# > theme at all. Only 70% of sentences sit in a theme whose main subject is their own, and the subject that costs
# > the most stars is one of the three that are missing.

# %% [markdown]
# **A few seed words.** The unsupervised themes are a way to read the corpus, and after reading them an analyst
# can name what the business cares about and give two or three words for each. Sentences that contain the seed
# words of exactly one theme become training examples for a classifier, which then labels every sentence,
# including the ones with no seed word at all.

# %%
SEEDS = {
    "Price": ["price", "cost", "tariff"],
    "Speed": ["speed"],
    "Support": ["customer service", "support", "help desk", "agent"],
    "Router and wifi": ["router", "wifi", "hub"],
    "Billing": ["bill", "invoice", "statement"],
    "Outages": ["outage", "outages", "dropouts", "line"],
    "Installation": ["engineer", "technician", "installer"],
}
hits = pd.DataFrame(
    {a: truth.text.str.contains(r"\b(?:" + "|".join(words) + r")\b", case=False) for a, words in SEEDS.items()}
)
seeded = hits.sum(axis=1) == 1
seed_label = hits.idxmax(axis=1)
aspect_model = LogisticRegression(C=10, max_iter=2000).fit(X[seeded.to_numpy()], seed_label[seeded])
truth["found"] = aspect_model.predict(X)
seeding = pd.Series(
    {
        "sentences with the seed words of exactly one theme": float(seeded.mean()),
        "of those, seed label is right": float((seed_label[seeded] == truth.aspect[seeded]).mean()),
        "all sentences, classifier is right": float((truth.found == truth.aspect).mean()),
        "sentences with no seed word, classifier is right": float(
            (truth.found == truth.aspect)[hits.sum(axis=1) == 0].mean()
        ),
        "unsupervised themes, for comparison": nmf_right,
    }
)
display(seeding.to_frame("value"))
display(pd.crosstab(truth.aspect, truth.found, normalize="index").round(2))

# %% [markdown]
# > **Insight.** Twenty-one seed words label 97% of sentences directly, and the classifier trained on those is right
# > on every sentence, including the 3% with no seed word. That perfection belongs to generated text. The step
# > from 70% does not: naming the themes took one line each, after reading what the topic model found.

# %% [markdown]
# ## 3 · Praise or complaint, learned from the stars
#
# Nobody has labelled sentences. Reviews have stars. A classifier is trained on sentences labelled with their
# review's rating (1 or 2 stars: complaint; 4 or 5: praise; 3 left out), which is wrong for every sentence of
# praise inside a bad review. It is compared with a word list, and both are scored against the truth.

# %%
POSITIVE = "fair good value cheaper excellent fast quick smooth friendly patient helpful strong clear correct accurate easy solid reliable tidy well promised".split()
NEGATIVE = "expensive overpriced slow lags buffers crawls hold rude unhelpful weak restarting rebooting wrong double late missed drops down outages outage dropouts unreliable never no not nobody".split()


def by_word_list(text: str) -> int:
    """1 (complaint) if the sentence has more negative than positive words."""
    words = re.findall(r"[a-z]+", text.lower())
    return int(sum(w in NEGATIVE for w in words) > sum(w in POSITIVE for w in words))


stars_of = truth.review.map(reviews.stars)
half = (truth.review % 2 == 0).to_numpy()  # fit on even reviews, score on odd ones
usable = half & (stars_of != 3).to_numpy()
sentiment = LogisticRegression(C=10, max_iter=2000).fit(X[usable], (stars_of[usable] <= 2).astype(int))
truth["said_complaint"] = sentiment.predict(X)
score = ~half
negated = truth.text.str.contains(r"\b(?:not|no|never|nobody)\b", case=False).to_numpy()
sentiment_table = pd.DataFrame(
    {
        "all sentences": [
            (truth.text[score].map(by_word_list) == truth.complaint[score]).mean(),
            (truth.said_complaint[score] == truth.complaint[score]).mean(),
        ],
        "sentences with not, no, never or nobody": [
            (truth.text[score & negated].map(by_word_list) == truth.complaint[score & negated]).mean(),
            (truth.said_complaint[score & negated] == truth.complaint[score & negated]).mean(),
        ],
        "praise inside 1 and 2 star reviews": [
            (truth.text[score & (stars_of <= 2) & (truth.complaint == 0)].map(by_word_list) == 0).mean(),
            (truth.said_complaint[score & (stars_of <= 2) & (truth.complaint == 0)] == 0).mean(),
        ],
    },
    index=["word list", "model trained on stars"],
)
display(sentiment_table)
caught = pd.DataFrame(
    {
        "complaints recognised": (truth.said_complaint == 1)[score & (truth.complaint == 1)].groupby(truth.aspect).mean(),
        "praise recognised": (truth.said_complaint == 0)[score & (truth.complaint == 0)].groupby(truth.aspect).mean(),
        "average rating of reviews with a complaint on the theme": stars_of[truth.complaint == 1]
        .groupby(truth.aspect)
        .mean(),
    }
).reindex(list(ASPECTS))
display(caught)
label_noise = float(((stars_of[usable] <= 2).astype(int) != truth.complaint[usable]).mean())
print(
    f"sentences whose star-based label is wrong: {label_noise:.1%}; sentences scored: {int(score.sum()):,}, of which with a negation {int((score & negated).sum()):,}"
)

# %% [markdown]
# > **Insight.** The model trained on stars reads 93.7% of sentences right and the word list 85.4%. On sentences
# > with a negation the word list falls to 64.8%, because "has not had a single outage" counts as a complaint, and
# > the model holds at 91.0%.
#
# > **Insight (where the stars mislead).** The star-based label is wrong for 19% of sentences and the model learns
# > anyway, because the errors are spread thin. Where they are not, it fails: it recognises 60% of complaints
# > about price. A price complaint costs half a star, so the reviews that contain one average 2.9 stars and many
# > carry three or four. The ratings taught the model that "too expensive" is hardly a complaint. That is true of
# > the rating and false of the sentence.

# %% [markdown]
# ## 4 · What each theme costs
#
# For every review the extracted mentions are counted: complaints and praise per theme. A regression of the rating
# on those counts gives the stars lost per complaint. The same regression is run on the true mentions, which shows
# how much of any gap is the extraction and how much is the rating scale itself, which cannot go below one star.
# The priority of a theme is how often it is complained about times what a complaint costs.

# %%
names = list(ASPECTS)
slug = {a: re.sub(r"\W+", "_", a.lower()) for a in names}


def mention_counts(aspect_col: str, complaint_col: str) -> pd.DataFrame:
    """Per review: complaints and praise per theme."""
    out = pd.DataFrame(0, index=reviews.review, columns=[f"{kind}_{slug[a]}" for a in names for kind in ("bad", "good")])
    for (r, a, bad), n in truth.groupby(["review", aspect_col, complaint_col]).size().items():
        out.at[r, f"{'bad' if bad else 'good'}_{slug[a]}"] = n
    return out


formula = "stars ~ " + " + ".join(f"bad_{slug[a]} + good_{slug[a]}" for a in names)
fit_found = smf.ols(formula, mention_counts("found", "said_complaint").assign(stars=reviews.stars.to_numpy())).fit(
    cov_type="HC1"
)
fit_true = smf.ols(formula, mention_counts("aspect", "complaint").assign(stars=reviews.stars.to_numpy())).fit(
    cov_type="HC1"
)
drivers = pd.DataFrame(
    {
        "mentions per 100 reviews": truth.groupby("found").size().reindex(names) / len(reviews) * 100,
        "complaints per 100 reviews": truth[truth.said_complaint == 1].groupby("found").size().reindex(names)
        / len(reviews)
        * 100,
        "stars lost per complaint, from the text": [-fit_found.params[f"bad_{slug[a]}"] for a in names],
        "se": [fit_found.bse[f"bad_{slug[a]}"] for a in names],
        "from the true mentions": [-fit_true.params[f"bad_{slug[a]}"] for a in names],
        "planted": [ASPECTS[a][2] for a in names],
    },
    index=names,
)
drivers["stars lost per 100 reviews"] = (
    drivers["complaints per 100 reviews"] * drivers["stars lost per complaint, from the text"]
)
drivers = drivers.fillna(0.0)
drivers["rank by mentions"] = drivers["mentions per 100 reviews"].rank(ascending=False).astype(int)
drivers["rank by stars lost"] = drivers["stars lost per 100 reviews"].rank(ascending=False).astype(int)
display(drivers)
rank_agreement = float(
    stats.spearmanr(drivers["rank by mentions"], drivers["stars lost per complaint, from the text"].rank(ascending=False))[
        0
    ]
)
print(f"rank correlation between how often a theme is mentioned and what a complaint about it costs: {rank_agreement:+.2f}")
print(
    f"stars lost per complaint: text against planted, correlation {np.corrcoef(drivers['stars lost per complaint, from the text'], drivers.planted)[0, 1]:.3f}; average ratio {np.mean(drivers['stars lost per complaint, from the text'] / drivers.planted):.2f}"
)

# %% [markdown]
# > **Insight.** The cost of a complaint is recovered from the text within 0.1 stars for every theme: 0.51, 1.25,
# > 1.07, 0.59, 0.98, 1.50 and 0.67, against planted costs of 0.5, 1.3, 1.1, 0.6, 1.0, 1.6 and 0.7.
#
# > **Insight.** How often a theme is mentioned says nothing about what it costs (rank correlation −0.25). Price
# > is mentioned most and is fifth by stars lost. Outages are sixth by mentions and third by stars lost: one
# > complaint about an outage costs as much as three about price.
#
# > **Decision.** Rank themes by stars lost per 100 reviews: speed 20, support 15, outages 12, billing 10. Price,
# > the most discussed, is at 7, and that figure is too low by the complaints the sentiment model misses.

# %% [markdown]
# ## 5 · Has anything changed?
#
# For each of the 84 region-theme pairs, the monthly series is the share of that region's reviews that contain a
# complaint on the theme. The first twelve months give each pair its own base rate $p_0$. In months 13 to 24 a
# month is flagged when the count of complaints is improbably high under a binomial with that rate. "Improbably"
# has to account for 84 pairs looked at for 12 months: the limit is $\alpha = 0.05 / (84 \times 12)$. The naive
# rule flags any month whose share is at least 50% above the base rate.

# %%
with_review = truth.merge(reviews[["review", "region", "month"]], on="review")
complaints = (
    with_review[with_review.said_complaint == 1]
    .drop_duplicates(["review", "found"])
    .groupby(["region", "found", "month"])
    .size()
)
volume = reviews.groupby(["region", "month"]).size()
rows = []
for region in REGIONS:
    for aspect in names:
        n0 = volume[region].loc[1:12].sum()
        p0 = sum(complaints.get((region, aspect, m), 0) for m in range(1, 13)) / n0
        for m in range(13, 25):
            n, c = int(volume[region].get(m, 0)), int(complaints.get((region, aspect, m), 0))
            rows.append(
                {
                    "region": region,
                    "aspect": aspect,
                    "month": m,
                    "reviews": n,
                    "complaints": c,
                    "base rate": p0,
                    "share": c / n if n else 0.0,
                    "p": float(stats.binom.sf(c - 1, n, p0)),
                }
            )
watch = pd.DataFrame(rows)
ALPHA = 0.05 / len(watch)
watch["flag"] = watch.p < ALPHA
watch["naive flag"] = watch.share >= 1.5 * watch["base rate"]
planted = (watch.region == ISSUE["region"]) & (watch.aspect == ISSUE["aspect"]) & (watch.month >= ISSUE["month"])
monitoring = pd.Series(
    {
        "pair-months watched": len(watch),
        "flagged by the corrected limit": int(watch.flag.sum()),
        "of which the planted problem": int((watch.flag & planted).sum()),
        "first month the planted problem is flagged": int(watch[watch.flag & planted].month.min()),
        "planted in month": ISSUE["month"],
        "flagged by the naive rule": int(watch["naive flag"].sum()),
        "of which the planted problem ": int((watch["naive flag"] & planted).sum()),
        "naive flags that are false": float((watch["naive flag"] & ~planted).sum() / watch["naive flag"].sum()),
    }
)
display(monitoring.to_frame("value"))
north = watch[(watch.region == ISSUE["region"]) & (watch.aspect == ISSUE["aspect"])].set_index("month")
display(north[["reviews", "complaints", "share", "base rate", "p", "flag"]].T)

# %% [markdown]
# > **Insight.** The naive rule raises 197 alarms in a year and 95% of them are false. The corrected limit raises
# > two, both on the planted problem, and the first comes in month 20, five months after the outages began.
# > Northfield has about 25 reviews a month, and one month alone is rarely enough evidence.

# %% [markdown]
# **Adding the months up.** A test of one month at a time throws away the evidence of the month before. A CUSUM
# keeps a running sum of the log-likelihood ratio between a tripled complaint rate and the base rate, reset to
# zero whenever it goes negative:
#
# $$S_t = \max\Big(0,\; S_{t-1} + c_t \log\frac{p_1}{p_0} + (n_t - c_t)\log\frac{1 - p_1}{1 - p_0}\Big),
# \qquad p_1 = 3 p_0$$
#
# The alarm level $h$ is set by simulation: 2,000 years of all 84 series with nothing wrong, and $h$ is the level
# that the largest $S_t$ anywhere exceeds in 5% of those years.


# %%
def cusum(c: np.ndarray, n: np.ndarray, p0: np.ndarray) -> np.ndarray:
    """Running sum for each series (rows) over months (columns)."""
    p0 = np.clip(p0, 0.005, 0.3)[:, None]
    step = c * np.log(3) + (n - c) * np.log((1 - 3 * p0) / (1 - p0))
    out, level = np.zeros_like(step, dtype=float), np.zeros(len(step))
    for t in range(step.shape[1]):
        level = np.maximum(0, level + step[:, t])
        out[:, t] = level
    return out


wide = lambda col: watch.pivot(index=["region", "aspect"], columns="month", values=col)
N, C, P0 = wide("reviews").to_numpy(), wide("complaints").to_numpy(), wide("base rate").iloc[:, 0].to_numpy()
null_rng = np.random.default_rng(8)
null_max = [cusum(null_rng.binomial(N, np.clip(P0, 0.005, 0.3)[:, None]), N, P0).max() for _ in range(2000)]
H_ALARM = float(np.percentile(null_max, 95))
S = pd.DataFrame(cusum(C, N, P0), index=wide("reviews").index, columns=wide("reviews").columns)
alarms = (S > H_ALARM).stack()
alarms = alarms[alarms]
first_alarm = alarms.reset_index().groupby(["region", "aspect"]).month.min()
sequential = pd.Series(
    {
        "alarm level": H_ALARM,
        "series that alarm": len(first_alarm),
        "the planted series alarms in month": int(first_alarm.get((ISSUE["region"], ISSUE["aspect"]), 0)),
        "months after the problem began": int(first_alarm.get((ISSUE["region"], ISSUE["aspect"]), 0)) - ISSUE["month"],
        "one month at a time: months after the problem began": int(monitoring["first month the planted problem is flagged"])
        - ISSUE["month"],
    }
)
display(sequential.to_frame("value"))

# %% [markdown]
# > **Insight.** The CUSUM alarms in month 17, two months after the problem began, and on no other series.
#
# > **Decision.** Monitor every region and theme with a CUSUM whose alarm level is set by simulation, and send
# > each alarm with the reviews behind it. A rule that fires 197 times a year stops being read by March.

# %% [markdown]
# ## 6 · Search by meaning
#
# Latent semantic analysis: the TF-IDF matrix of reviews is reduced to 60 dimensions with a truncated SVD. Words
# that appear in the same kinds of reviews end up close together, so a query can match a review that shares none
# of its words. Each test query has a theme and a polarity it is meant to find; a result counts as right when the
# review has a sentence of that kind. Keyword search ranks reviews that contain the query's words.

# %%
review_vec = TfidfVectorizer(
    lowercase=True, token_pattern=r"(?u)\b[a-z][a-z]+\b", min_df=3, stop_words=STOP, sublinear_tf=True
)
R_tfidf = review_vec.fit_transform(reviews.text)
svd = TruncatedSVD(60, random_state=0).fit(R_tfidf)
doc_vecs = svd.transform(R_tfidf)
doc_vecs /= np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12
QUERIES = {
    "slow": ("Speed", 1),
    "cutting out": ("Outages", 1),
    "rude": ("Support", 1),
    "wrong charge": ("Billing", 1),
    "expensive": ("Price", 1),
    "weak": ("Router and wifi", 1),
    "reliable": ("Outages", 0),
    "late": ("Installation", 1),
}
relevant = {q: set(truth[(truth.aspect == a) & (truth.complaint == c)].review) for q, (a, c) in QUERIES.items()}


def search_meaning(query: str, top: int = 10) -> np.ndarray:
    z = svd.transform(review_vec.transform([query]))[0]
    return np.argsort(-(doc_vecs @ z))[:top]


def search_keyword(query: str, top: int = 10) -> np.ndarray:
    q = review_vec.transform([query])
    s = (R_tfidf @ q.T).toarray().ravel()
    return np.argsort(-s, kind="stable")[: min(top, int((s > 0).sum()))]


TOP = 500
search = pd.DataFrame(
    {
        q: {
            "reviews of that kind": len(relevant[q]),
            "keyword: results": len(search_keyword(q, TOP)),
            "keyword: right among them": int(sum(r in relevant[q] for r in search_keyword(q, TOP))),
            "meaning: right in the first 500": int(sum(r in relevant[q] for r in search_meaning(q, TOP))),
            "meaning: of those, without any query word": int(
                sum(
                    r in relevant[q] and not any(w in reviews.text[r].lower() for w in q.split())
                    for r in search_meaning(q, TOP)
                )
            ),
        }
        for q in QUERIES
    }
).T
display(search)
print(
    f"right among the first 500 results, average: by meaning {search['meaning: right in the first 500'].mean():.0f}, by keyword {search['keyword: right among them'].mean():.0f}"
)

# %% [markdown]
# > **Insight.** Among the first 500 results, search by meaning returns 377 reviews of the right kind on average
# > and keyword search 261. Keyword search stops when the reviews containing the word run out: 328 say "slow", and
# > search by meaning finds 147 more complaints about speed that never use the word. For "late" it is 118 against
# > 351.
#
# > **Insight.** Where the word is common the two tie: "expensive" 486 against 489, "reliable" 245 against 257.
# > Search by meaning is a tool for recall. For the first page of results a keyword is as good.

# %% [markdown]
# ## 7 · Tests


# %%
def test_every_phrase_belongs_to_one_theme_and_one_polarity():
    phrases = [ph for _, praise, complaints in PARTS.values() for ph in praise + complaints]
    assert len(phrases) == len(set(phrases)) and set(PARTS) == set(ASPECTS)
    assert sentence("Speed", 1, np.random.default_rng(0)).endswith(".")


def test_ratings_follow_the_planted_costs():
    one = truth.groupby("review").filter(lambda g: len(g) == 1).merge(reviews, on="review")
    gap = one.groupby(["aspect", "complaint"]).stars.mean().unstack()
    assert (gap[0] > gap[1]).all() and (gap[0] - gap[1]).idxmax() == "Outages" and (gap[0] - gap[1]).idxmin() == "Price"


def test_nmf_factors_are_non_negative_and_themes_partition_sentences():
    assert (nmf.components_ >= 0).all() and (W >= 0).all() and truth.theme.between(0, K - 1).all()


def test_stability_is_one_for_identical_runs_and_matching_is_a_permutation():
    S = np.eye(4)[[2, 0, 3, 1]]
    r, c = linear_sum_assignment(-S)
    assert S[r, c].mean() == 1 and sorted(c) == [0, 1, 2, 3]


def test_word_list_reads_negation_wrong():
    assert (
        by_word_list("The line has not had a single outage.") == 1
        and by_word_list("The help desk was rude and hung up.") == 1
    )
    assert by_word_list("The price is good value.") == 0


def test_binomial_tail_and_the_corrected_limit():
    assert stats.binom.sf(2, 10, 0.1) == pytest.approx(1 - sum(stats.binom.pmf(i, 10, 0.1) for i in range(3)))
    assert ALPHA == pytest.approx(0.05 / (12 * 7 * 12)) and len(watch) == 1008


def test_search_returns_reviews_in_rank_order():
    hits = search_meaning("slow", 5)
    z = svd.transform(review_vec.transform(["slow"]))[0]
    assert np.all(np.diff(doc_vecs[hits] @ z) <= 1e-12) and len(set(hits)) == 5


def test_claim_stable_themes_are_not_the_subjects():
    assert K == 7 and choose_k.stability[7] > 0.9 > choose_k.stability.drop(7).max()
    assert nmf_right == pytest.approx(0.70, abs=0.01) and missed == ["Billing", "Installation", "Outages"]
    assert (
        seeding["all sentences, classifier is right"] > 0.995
        and seeding["sentences with the seed words of exactly one theme"] > 0.96
    )
    assert sum(len(w) for w in SEEDS.values()) == 21


def test_claim_stars_teach_sentiment_except_where_complaints_are_cheap():
    t = sentiment_table
    assert t.loc["model trained on stars", "all sentences"] == pytest.approx(0.937, abs=0.002) and t.loc[
        "word list", "all sentences"
    ] == pytest.approx(0.854, abs=0.002)
    assert t.iloc[0, 1] < 0.66 and t.iloc[1, 1] > 0.90 and 0.18 < label_noise < 0.20
    assert caught.loc["Price", "complaints recognised"] == pytest.approx(0.60, abs=0.01)
    assert caught["complaints recognised"].drop(["Price", "Router and wifi"]).min() > 0.9


def test_claim_cost_and_frequency_disagree():
    estimate = drivers["stars lost per complaint, from the text"]
    assert (estimate - drivers.planted).abs().max() < 0.11 and rank_agreement == pytest.approx(-0.25, abs=0.01)
    assert drivers.loc["Price", ["rank by mentions", "rank by stars lost"]].tolist() == [1, 5]
    assert drivers.loc["Outages", ["rank by mentions", "rank by stars lost"]].tolist() == [6, 3]


def test_claim_monitoring():
    assert monitoring["flagged by the naive rule"] == 197 and monitoring["naive flags that are false"] > 0.94
    assert (
        monitoring["flagged by the corrected limit"] == 2 and monitoring["first month the planted problem is flagged"] == 20
    )
    assert sequential["series that alarm"] == 1 and sequential["the planted series alarms in month"] == 17


def test_claim_search():
    by_meaning, by_keyword = search["meaning: right in the first 500"], search["keyword: right among them"]
    assert (
        by_meaning.mean() == pytest.approx(377, abs=1)
        and by_keyword.mean() == pytest.approx(261, abs=1)
        and (by_meaning >= by_keyword).all()
    )
    assert search.loc["slow", "meaning: of those, without any query word"] == 147


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 8 · Limitations
#
# - **Generated sentences.** Each is a subject and one or two stock phrases, so a seeded classifier can be perfect.
#   Real reviews wander, joke and misspell; the same pipeline would land well below 100% and would need a sample
#   read by hand to say where.
# - **One subject per sentence.** "The engineer was late and then overcharged me" has two, and a sentence-level
#   label can keep only one.
# - **Stars as labels.** The weakness found here, cheap complaints read as praise, applies to any model trained on
#   ratings, including much larger ones.
# - **The cost of a complaint is an association.** Customers who complain about outages may also have had more of
#   everything else. The regression holds the other mentions fixed, not the customer.
# - **Search by meaning uses 60 dimensions of co-occurrence**, not a language model. It knows nothing about words
#   it has not seen.
# - **Simulated data.** What each sentence is about is known only because the reviews were generated.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
sample = reviews.sample(220, random_state=7)
series = watch.pivot_table(index="month", columns=["region"], values="share", aggfunc="first")
base = {r: float(watch[(watch.region == r) & (watch.aspect == ISSUE["aspect"])]["base rate"].iloc[0]) for r in REGIONS}
outage = watch[watch.aspect == ISSUE["aspect"]].pivot(index="month", columns="region", values="share")
early = (
    with_review[(with_review.said_complaint == 1) & (with_review.found == ISSUE["aspect"])]
    .drop_duplicates("review")
    .groupby(["region", "month"])
    .size()
    .unstack(fill_value=0)
    .reindex(index=REGIONS, columns=range(1, 25), fill_value=0)
)
results = {
    "reviews": int(len(reviews)),
    "sentences": int(len(truth)),
    "stars": float(reviews.stars.mean()),
    "choose_k": records(choose_k, "k"),
    "k": K,
    "assigned_right": float((truth.found == truth.aspect).mean()),
    "nmf_right": nmf_right,
    "missed": missed,
    "seeding": seeding.to_dict(),
    "top_terms": records(top_terms, "theme"),
    "sentiment": records(sentiment_table, "method"),
    "label_noise": label_noise,
    "drivers": records(drivers, "aspect"),
    "rank_agreement": rank_agreement,
    "monitoring": {k.strip(): float(v) for k, v in monitoring.items()},
    "monitoring_raw": {k: float(v) for k, v in monitoring.items()},
    "alpha": ALPHA,
    "north": records(north[["reviews", "complaints", "share", "base rate", "p", "flag"]], "month"),
    "outage_share": {
        r: (early.loc[r] / volume[r].reindex(range(1, 25), fill_value=0)).fillna(0).round(4).tolist() for r in REGIONS
    },
    "search": records(search, "query"),
    "caught": records(caught, "aspect"),
    "sequential": sequential.to_dict(),
    "cusum": {
        "months": list(range(13, 25)),
        "planted": S.loc[(ISSUE["region"], ISSUE["aspect"])].round(2).tolist(),
        "others_max": S.drop((ISSUE["region"], ISSUE["aspect"])).max().round(2).tolist(),
        "h": H_ALARM,
    },
    "widget": {
        "docs": [
            {"src": f"{r.region} · month {r.month} · {r.stars} star{'s' if r.stars > 1 else ''}", "text": r.text}
            for r in sample.itertuples()
        ],
        "vocab": review_vec.get_feature_names_out().tolist(),
        "idf": review_vec.idf_.round(3).tolist(),
        "proj": svd.components_.T.round(3).tolist(),
        "docvecs": doc_vecs[sample.index].round(3).tolist(),
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ai04_reviews.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | scikit-learn {version('scikit-learn')} | statsmodels {version('statsmodels')} | ran in {time.time() - T0:.0f} s"
)
