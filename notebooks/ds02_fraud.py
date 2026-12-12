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
# # Card fraud: a model that is honest about time, and a policy priced in dollars
#
# **Question.** A card issuer reviews a fixed number of transactions a day. Which ones should it review, how much
# fraud does that stop, and how long does the answer stay true?
#
# **Why the obvious analysis fails.** Fraud detection is the easiest problem in machine learning to get a 0.99
# on, and the number is almost always produced by the validation. Three mechanisms inflate it: features that
# were computed with knowledge of the future, random train-test splits that put the same fraud episode on both
# sides, and labels that are treated as known the moment a transaction happens when chargebacks arrive weeks
# later. A fourth problem survives all three: fraudsters change tactics, so yesterday's test score describes a
# world that has moved.
#
# **Approach.**
#
# 1. Simulate five months of card transactions with fraud episodes, a tactic that appears mid-way, and
#    delayed labels.
# 2. Build behavioural features that read only each card's past, and test that property.
# 3. Reproduce the three leaks, measure each, and set up a validation that respects time and label delay.
# 4. Compare a logistic baseline with gradient boosting, with block-bootstrap intervals.
# 5. Calibrate, so that a score is a probability.
# 6. Choose what to review under a daily capacity, and value it in dollars per fraud episode stopped.
# 7. Measure decay under drift and the value of retraining.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The world: cards, episodes, a new tactic, late labels
#
# Legitimate spending follows each card's habits: a typical amount, a home set of merchant categories, daytime
# hours, the occasional trip abroad, and now and then a large purchase in a category the card has never used. Fraud arrives in **episodes**. A card is compromised and used several
# times within hours until it is blocked or drained. Two tactics exist:
#
# - **Cash-out** (present throughout): a few large purchases in resale-friendly categories.
# - **Card testing** (appears on day 100 and grows): a rapid run of purchases of a few dollars at digital
#   merchants to check that the card works, sometimes followed by one large purchase.
#
# A fraud is only *known* when the cardholder disputes it. The delay is exponential with a mean of ten days.
# Three properties of this world drive everything that follows: fraud is clustered within card and time, the
# mix of tactics changes, and the truth arrives late.

# %%
CATEGORIES = [
    "grocery",
    "fuel",
    "restaurants",
    "pharmacy",
    "transport",
    "utilities",
    "clothing",
    "electronics",
    "jewelry",
    "travel",
    "gift cards",
    "digital goods",
]
RESALE, DIGITAL = np.array([7, 8, 9, 10]), 11
HOUR_P = np.array([1, 1, 1, 1, 1, 2, 4, 6, 7, 7, 7, 8, 9, 8, 7, 7, 7, 8, 8, 7, 5, 4, 3, 2], dtype=float)
HOUR_P /= HOUR_P.sum()


@dataclass(frozen=True)
class World:
    n_cards: int = 10_000
    days: int = 150
    tx_per_day: float = 0.25  # mean legitimate transactions per card per day
    episodes_per_day: float = 2.5  # cards compromised per day
    new_tactic_day: int = 100  # card testing appears
    report_delay: float = 10.0  # mean days until a fraud is disputed


def simulate(w: World = World(), seed: int = 0) -> pd.DataFrame:
    """All transactions, sorted by time. `fraud`, `episode` and `tactic` are the truth; `reported_t` is when it is learned."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(rng.gamma(2.0, w.tx_per_day / 2.0, w.n_cards) * w.days)
    card = np.repeat(np.arange(w.n_cards), n)
    N = len(card)
    day = rng.integers(0, w.days, N)
    t = day * 24 + rng.choice(24, N, p=HOUR_P) + rng.random(N)
    usual = rng.normal(3.5, 0.5, w.n_cards)  # log of the card's typical amount
    home = rng.random((w.n_cards, 7)).argsort(axis=1)[:, :4]  # four everyday categories per card
    cat = np.where(rng.random(N) < 0.06, rng.integers(0, 12, N), home[card, rng.integers(0, 4, N)])
    trip_start = np.where(rng.random(w.n_cards) < 0.15, rng.integers(0, w.days, w.n_cards), 10**6)
    on_trip = (day >= trip_start[card]) & (day < trip_start[card] + rng.integers(3, 11, w.n_cards)[card])
    cat = np.where(on_trip & (rng.random(N) < 0.5), rng.choice([2, 9, 6], N), cat)
    big = rng.random(N) < 0.03  # the occasional large legitimate purchase
    cat = np.where(big, rng.choice(RESALE, N), cat)
    amount = np.exp(usual[card] + rng.normal(0, 0.8, N) + 0.4 * on_trip + big * rng.normal(1.6, 0.5, N))
    legit = pd.DataFrame(
        {
            "card": card,
            "t": t,
            "amount": amount,
            "cat": cat,
            "online": rng.random(N) < np.where(cat == DIGITAL, 1.0, np.where(cat == 9, 0.7, 0.18)),
            "foreign": (on_trip & (rng.random(N) < 0.9)) | (rng.random(N) < 0.01),
            "fraud": False,
            "episode": -1,
            "tactic": "",
        }
    )
    rows = []
    for ep in range(rng.poisson(w.episodes_per_day * w.days)):
        c, t0 = rng.integers(w.n_cards), rng.uniform(0, w.days * 24)
        testing = rng.random() < np.clip(0.02 * (t0 / 24 - w.new_tactic_day), 0, 0.7)
        if testing:
            k = 4 + rng.poisson(4)
            times = t0 + np.cumsum(rng.exponential(0.05, k))
            amounts, cats, online = rng.uniform(1, 6, k), np.full(k, DIGITAL), np.ones(k, bool)
            if rng.random() < 0.5:  # the cash-out that the testing was for
                times, amounts = np.append(times, times[-1] + rng.exponential(0.5)), np.append(
                    amounts, np.exp(rng.normal(5.6, 0.5))
                )
                cats, online = np.append(cats, rng.choice(RESALE)), np.append(online, True)
        else:
            k = 2 + rng.poisson(2.5)
            times = t0 + np.cumsum(rng.exponential(0.4, k))
            amounts, cats, online = np.exp(rng.normal(4.7, 0.8, k)), rng.choice(RESALE, k), rng.random(k) < 0.7
        rows.append(
            pd.DataFrame(
                {
                    "card": c,
                    "t": times,
                    "amount": amounts,
                    "cat": cats,
                    "online": online,
                    "foreign": rng.random() < (0.2 if testing else 0.35),
                    "fraud": True,
                    "episode": ep,
                    "tactic": "card testing" if testing else "cash-out",
                }
            )
        )
    tx = pd.concat([legit] + rows, ignore_index=True)
    tx = tx[tx.t < w.days * 24].sort_values("t", kind="stable").reset_index(drop=True)
    tx["day"] = (tx.t // 24).astype(int)
    tx["reported_t"] = np.where(tx.fraud, tx.t + 24 * rng.exponential(w.report_delay, len(tx)), np.inf)
    return tx


WORLD = World()
raw = simulate(WORLD, seed=202)
print(
    f"{len(raw):,} transactions on {raw.card.nunique():,} cards | {raw.fraud.sum():,} fraudulent ({raw.fraud.mean():.2%}) "
    f"in {raw.episode[raw.fraud].nunique()} episodes | fraud is {raw.amount[raw.fraud].sum() / raw.amount.sum():.1%} of dollars"
)
raw[raw.fraud].groupby("tactic").agg(
    transactions=("amount", "size"),
    episodes=("episode", "nunique"),
    median_amount=("amount", "median"),
    dollars=("amount", "sum"),
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
ax = axes[0]
weekly = (
    raw[raw.fraud].assign(week=lambda d: d.day // 7).groupby(["week", "tactic"]).episode.nunique().unstack(fill_value=0)
)
ax.bar(weekly.index, weekly["cash-out"], color="C0", label="Cash-out")
ax.bar(weekly.index, weekly["card testing"], bottom=weekly["cash-out"], color="C1", label="Card testing")
ax.axvline(WORLD.new_tactic_day / 7, color=INK, ls=":", lw=1)
ax.set(title="Fraud episodes per week: a new tactic from day 100", xlabel="Week", ylabel="Episodes")
ax.legend(loc="upper left")
ax = axes[1]
bins = np.logspace(0, 3.7, 50)
ax.hist(raw.amount[~raw.fraud], bins=bins, density=True, color="C5", alpha=0.7, label="Legitimate")
ax.hist(
    raw.amount[raw.fraud & (raw.tactic == "cash-out")], bins=bins, density=True, color="C0", alpha=0.7, label="Cash-out"
)
ax.hist(
    raw.amount[raw.fraud & (raw.tactic == "card testing")],
    bins=bins,
    density=True,
    color="C1",
    alpha=0.7,
    label="Card testing",
)
ax.set(
    xscale="log",
    title="Amounts: one tactic is large, the other tiny",
    xlabel="Transaction amount, $ (log scale)",
    yticks=[],
)
ax.legend(loc="upper right")
fig.tight_layout()

# %% [markdown]
# > **Insight.** "Large amount" is a fraud signal for one tactic and the opposite of one for the other. Any
# > rule or model that learned fraud before day 100 has learned that small digital purchases are safe.
#
# ## 2 · Features that read only the past
#
# **Why.** A transaction is scored the moment it happens. Every input must be computable from what the issuer
# knew at that instant: this card's earlier transactions. The features describe departure from habit (amount
# against the card's own average, a category the card has never used) and velocity (how many transactions in
# the last hour and day, how long since the previous one).
#
# Velocity counts are computed without a loop. Transactions are sorted by card and time, each gets the key
# `card * 10^7 + t`, and a binary search for `key - window` returns the first transaction inside the window.
# The count is the distance between the two positions. Section 9 tests the result against a brute-force loop,
# and tests that truncating the data after any day leaves earlier features unchanged.

# %%
FEATURES = [
    "amount",
    "amount_vs_usual",
    "n_1h",
    "n_24h",
    "amount_24h",
    "hours_since_prev",
    "new_category",
    "online",
    "foreign",
    "hour",
    "n_prior",
    "cat",
]


def add_features(tx: pd.DataFrame) -> pd.DataFrame:
    """Behavioural features from each card's own earlier transactions. Returns rows sorted by time."""
    d = tx.sort_values(["card", "t"], kind="stable").reset_index(drop=True)
    idx, t, amount = np.arange(len(d)), d.t.to_numpy(), d.amount.to_numpy()
    prior = d.groupby("card").cumcount().to_numpy()  # earlier transactions on this card
    first = idx - prior  # position of the card's first transaction
    key = d.card.to_numpy() * 1e7 + t
    since = lambda hours: np.maximum(np.searchsorted(key, key - hours, side="left"), first)
    spent = np.concatenate([[0.0], np.cumsum(amount)])
    log_amount = np.log(amount)
    past_log = np.concatenate([[0.0], np.cumsum(log_amount)])
    d["n_prior"] = prior
    d["n_1h"], d["n_24h"] = idx - since(1), idx - since(24)
    d["amount_24h"] = spent[idx] - spent[since(24)]
    d["amount_vs_usual"] = np.where(prior > 0, log_amount - (past_log[idx] - past_log[first]) / np.maximum(prior, 1), 0.0)
    d["hours_since_prev"] = np.where(prior > 0, t - np.roll(t, 1), 24.0 * 60)
    d["new_category"] = (d.groupby(["card", "cat"]).cumcount().to_numpy() == 0) & (prior > 0)
    d["hour"] = (t % 24).astype(int)
    return d.sort_values("t", kind="stable").reset_index(drop=True)


tx = add_features(raw)
tx.groupby("fraud")[["amount_vs_usual", "n_1h", "n_24h", "hours_since_prev", "new_category", "online", "foreign"]].mean().T

# %% [markdown]
# ## 3 · Three ways to get 0.99, and the validation that avoids them
#
# The timeline of an honest evaluation, for a model that goes live on day 105:
#
# - **Fit** on transactions from before day 76.
# - **Calibrate** on days 76 to 90.
# - **Label** both with what was known on day 105. A fraud not yet disputed counts as legitimate, because on
#   day 105 it is. Everything used is at least 14 days old, so most of its labels have matured.
# - **Test** on days 105 to 150, scored with the full truth, which is available in hindsight.
#
# Against that, the three leaks:
#
# 1. **Random split.** Transactions of one episode land on both sides. The model recognises the episode.
# 2. **A feature from the future.** `card_fraud_share`, the share of a card's transactions that are fraudulent,
#    computed over the whole table. It is a common kind of mistake: an aggregate built before the split.
# 3. **Instant labels.** Training on recent days as if their frauds were already known.

# %%
FIT_END, CAL_END, LIVE = 76, 91, 105


def known(d: pd.DataFrame, asof: int) -> pd.Series:
    """The label as the issuer knew it on day `asof`."""
    return d.fraud & (d.reported_t <= asof * 24)


MONOTONE = {"n_1h": 1, "n_24h": 1, "amount_24h": 1, "hours_since_prev": -1}  # more activity, sooner: never safer


def fit_gbm(
    X: pd.DataFrame, y: pd.Series, features: list[str] = FEATURES, monotone: bool = False
) -> HistGradientBoostingClassifier:
    cat = [features.index("cat")] if "cat" in features else None
    return HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.1,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        categorical_features=cat,
        monotonic_cst=[MONOTONE.get(f, 0) if monotone else 0 for f in features],
        random_state=0,
    ).fit(X[features], y)


def scores(model, d: pd.DataFrame, features: list[str] = FEATURES) -> np.ndarray:
    return model.predict_proba(d[features])[:, 1]


fit_rows, cal_rows, test = tx[tx.day < FIT_END], tx[(tx.day >= FIT_END) & (tx.day < CAL_END)], tx[tx.day >= LIVE]
gbm = fit_gbm(fit_rows, known(fit_rows, LIVE))
test = test.assign(p_raw=scores(gbm, test))

# leak 1: random split of the same period
a, b = train_test_split(tx, test_size=0.3, random_state=0, stratify=tx.fraud)
leak_random = average_precision_score(b.fraud, scores(fit_gbm(a, a.fraud), b))
# leak 2: an aggregate over the whole table used as a feature, even with the time split
leaky = tx.assign(card_fraud_share=tx.groupby("card").fraud.transform("mean"))
leak_feature = average_precision_score(
    leaky.fraud[leaky.day >= LIVE],
    scores(
        fit_gbm(leaky[leaky.day < FIT_END], known(leaky[leaky.day < FIT_END], LIVE), FEATURES + ["card_fraud_share"]),
        leaky[leaky.day >= LIVE],
        FEATURES + ["card_fraud_share"],
    ),
)
honest = average_precision_score(test.fraud, test.p_raw)
validation = pd.DataFrame(
    {
        "average_precision": [leak_random, leak_feature, honest],
        "roc_auc": [np.nan, np.nan, roc_auc_score(test.fraud, test.p_raw)],
    },
    index=["Leak 1: random split", "Leak 2: feature computed over the whole table", "Time split with label delay"],
)
validation

# %% [markdown]
# > **Insight.** The same algorithm on the same data scores far higher under either leak. Neither number is a
# > property of the model. The first measures how well it memorises episodes it has already seen; the second
# > measures a feature that will not exist at scoring time. The honest figure is the only one that predicts
# > what the review team will experience.
#
# ROC AUC is shown once, to make a point: at a fraud rate under half a percent it is near its ceiling for any
# reasonable model and moves little between them. Average precision and recall at the alert budget are the
# metrics used from here on.
#
# ## 4 · Models: a baseline and gradient boosting
#
# **Why.** A logistic regression on the same features is the yardstick. If boosting does not clearly beat it,
# the simpler model wins on every operational criterion. Intervals come from a block bootstrap over days:
# transactions within a day are not independent (episodes), so days are resampled whole.

# %%
BUDGET = 20  # reviews the team can do per day
NUMERIC = [f for f in FEATURES if f != "cat"]
SKEWED = ["amount", "n_1h", "n_24h", "amount_24h", "hours_since_prev", "n_prior"]
MODELS = {
    "p_logit": "Logistic regression",
    "p_raw": "Gradient boosting",
    "p_mono": "Gradient boosting, monotone in velocity",
}


def linear_design(d: pd.DataFrame) -> pd.DataFrame:
    """Inputs for the linear model: counts and amounts on a log scale, everything else as is."""
    X = d[NUMERIC].astype(float)
    return X.assign(**{c: np.log1p(X[c]) for c in SKEWED})


logit = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)).fit(
    linear_design(fit_rows), known(fit_rows, LIVE)
)
gbm_mono = fit_gbm(fit_rows, known(fit_rows, LIVE), monotone=True)
score_all = lambda d: d.assign(
    p_logit=logit.predict_proba(linear_design(d))[:, 1], p_raw=scores(gbm, d), p_mono=scores(gbm_mono, d)
)
test = score_all(test)


def recall_at_budget(d: pd.DataFrame, score: str, per_day: int = BUDGET) -> float:
    """Share of fraudulent transactions among the `per_day` highest-scored transactions of each day."""
    top = d.sort_values(score, ascending=False).groupby("day").head(per_day)
    return top.fraud.sum() / d.fraud.sum()


def block_bootstrap(d: pd.DataFrame, stat, reps: int = 80, seed: int = 0) -> pd.DataFrame:
    """Resample whole days with replacement and recompute `stat` on each resample."""
    rng = np.random.default_rng(seed)
    by_day = {k: g for k, g in d[["day", "fraud", "tactic", *MODELS]].groupby("day")}
    days = np.array(list(by_day))
    return pd.DataFrame(
        [
            stat(pd.concat([by_day[k].assign(day=j) for j, k in enumerate(rng.choice(days, len(days)))], ignore_index=True))
            for _ in range(reps)
        ]
    )


def summary(d: pd.DataFrame) -> dict:
    out = {}
    for col in MODELS:
        out["ap", col] = average_precision_score(d.fraud, d[col])
        out["recall", col] = recall_at_budget(d, col)
    return out


def by_tactic_ap(d: pd.DataFrame) -> pd.DataFrame:
    """Average precision against each tactic separately: legitimate transactions plus that tactic's fraud."""
    return pd.DataFrame(
        {
            tac: {MODELS[c]: average_precision_score(g.fraud, g[c]) for c in MODELS}
            for tac in ("cash-out", "card testing")
            for g in [d[~d.fraud | (d.tactic == tac)]]
        }
    )


point, boot = summary(test), block_bootstrap(test, summary)
ci = lambda v: f"{np.quantile(v, 0.025):.3f} to {np.quantile(v, 0.975):.3f}"
models = pd.DataFrame(
    {
        "average_precision": {MODELS[c]: point["ap", c] for c in MODELS},
        "ap_95_interval": {MODELS[c]: ci(boot["ap", c]) for c in MODELS},
        f"recall_at_{BUDGET}_reviews": {MODELS[c]: point["recall", c] for c in MODELS},
        "recall_95_interval": {MODELS[c]: ci(boot["recall", c]) for c in MODELS},
    }
).join(by_tactic_ap(test).add_prefix("ap vs "))
gap = boot["recall", "p_logit"] - boot["recall", "p_raw"]
print(
    f"Recall at {BUDGET} reviews a day, logistic minus boosting, paired over resampled days: {gap.mean():+.3f} (95% interval {ci(gap)})"
)
models

# %% [markdown]
# Two results, and the second is the important one.
#
# On the tactic both models were trained on, boosting is the better model: its average precision against
# cash-out fraud is about ten points higher than the logistic model's. On all fraud in the live window the
# ranking reverses, by a wide margin. The boosted model scores card testing as safe, while the logistic model,
# which has never seen card testing either, detects it almost as well as the tactic it was trained on.
#
# The reason is how each model extrapolates. The logistic model learned one monotone fact per feature: more
# transactions in the last hour, more risk. That transfers to a run of nine purchases in ten minutes whatever
# their size. The trees learned the conjunction that defined fraud in training (fast, and large, and in a
# resale category), and a run of three-dollar digital purchases fails two of the three conditions.
# Constraining the boosted model to be monotone in the velocity features helps a little and does not close the
# gap, because the splits on amount and category remain.
#
# > **Insight.** The flexible model is the better model of the past and the worse model of a future that
# > differs from it. A score on one test window cannot show this. A breakdown by tactic does, and the interval
# > printed above the table (paired over resampled days) shows the reversal is not noise.
#
# ## 5 · Calibration: making the score a probability
#
# **Why.** Ranking is enough to pick the top twenty. It is not enough to decide whether a transaction is *worth*
# reviewing, which needs the probability times the money at stake. Two things distort the raw scores: the
# training labels miss frauds not yet reported, which biases probabilities down, and boosted trees are not
# calibrated by construction. Platt scaling, a one-variable logistic regression on the log-odds of the score,
# is fitted on the calibration window (days 76 to 90, labels as known on day 105). It is strictly monotone, so
# it leaves the ranking untouched, and it has two parameters, so two weeks of data are enough to fit it.


# %%
def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


platt = LogisticRegression(C=1e6, max_iter=1000).fit(to_logit(scores(gbm, cal_rows)), known(cal_rows, LIVE))
calibrate = lambda p_raw: platt.predict_proba(to_logit(np.asarray(p_raw)))[:, 1]
test = test.assign(p=calibrate(test.p_raw))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 12) -> float:
    """Expected calibration error with equal-count bins on the scores above the base rate, plus one bin below."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return float(sum(abs(y[which == b].mean() - p[which == b].mean()) * (which == b).mean() for b in np.unique(which)))


seen = test[test.tactic != "card testing"]  # legitimate transactions and the tactic the model was trained on
calib = pd.DataFrame(
    {
        "brier": [brier_score_loss(d.fraud, d[c]) for d in (seen, test) for c in ("p_raw", "p")],
        "ece": [ece(d.fraud.to_numpy(), d[c].to_numpy()) for d in (seen, test) for c in ("p_raw", "p")],
        "mean_predicted": [d[c].mean() for d in (seen, test) for c in ("p_raw", "p")],
        "observed_rate": [d.fraud.mean() for d in (seen, test) for _ in range(2)],
    },
    index=pd.MultiIndex.from_product(
        [["Known tactic only", "All fraud, including the new tactic"], ["Raw score", "Calibrated"]]
    ),
)
calib.map("{:.5f}".format)

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for col, name, color in (("p_raw", "Raw score", "C5"), ("p", "Calibrated", "C0")):
    hi = test[test[col] > 0.002]
    grp = hi.groupby(pd.qcut(hi[col], 8, duplicates="drop"), observed=True)
    ax.plot(grp[col].mean(), grp.fraud.mean(), "o-", color=color, label=name)
ax.plot([0.002, 1], [0.002, 1], color=INK, ls=":", lw=1)
ax.set(
    xscale="log",
    yscale="log",
    xlabel="Predicted probability of fraud",
    ylabel="Observed share of fraud",
    title="Reliability on the test window (log scales)",
)
ax.legend(loc="upper left")
fig.tight_layout()

# %% [markdown]
# > **Insight.** On the tactic it knows, the raw boosted score is already a probability: predicted and observed
# > rates agree within a few percent, and Platt scaling has nothing to add. On all live fraud the same score
# > predicts well under half of the observed rate. No recalibration of the score would repair that. The
# > miscalibration is the unseen tactic, and it is a modelling problem, not a mapping problem.
#
# ## 6 · The decision: what to review, valued per episode
#
# **Why.** The unit of loss is the episode, not the transaction. When a flagged transaction is reviewed and
# confirmed, the card is blocked and every later transaction of that episode is prevented. A transaction is
# worth reviewing for what it stops next, which changes how policies should be compared.
#
# Each policy sets its threshold on the calibration window so that it would have raised about twenty alerts a
# day, then applies that threshold live, one transaction at a time:
#
# - **Rules**: large amount and (foreign or new category). The pre-model baseline.
# - **Each of the three models**, alerting on its score.
# - **Monotone boosting × amount**: the textbook expected-loss rule.
# - **A blend**: boosting with fifteen reviews a day, plus five reserved for the logistic score.
#
# A review costs \$4 and is assumed to conclude within fifteen minutes.

# %%
REVIEW_COST, LATENCY = 4.0, 0.25


def policy_scores(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Rules": d.amount * (d.foreign | d.new_category),
            "Logistic regression": d.p_logit,
            "Gradient boosting": d.p_raw,
            "Monotone boosting": d.p_mono,
            "Monotone boosting x amount": d.p_mono * d.amount,
        },
        index=d.index,
    )


def evaluate(d: pd.DataFrame, flagged: np.ndarray) -> dict:
    """Dollars and episodes stopped when `flagged` transactions are reviewed: an alert prevents the rest of its episode."""
    f = d[d.fraud].assign(flag=flagged[d.fraud.to_numpy()])
    first_alert = f[f.flag].groupby("episode").t.min()
    stopped = f.t > f.episode.map(first_alert).fillna(np.inf) + LATENCY
    prevented = f.amount[stopped | f.flag].sum()
    days = d.day.nunique()
    return {
        "alerts_per_day": flagged.sum() / days,
        "precision": f.flag.sum() / max(flagged.sum(), 1),
        "episodes_caught": first_alert.size / f.episode.nunique(),
        "fraud_dollars_prevented": prevented / f.amount.sum(),
        "net_savings_per_day": (prevented - REVIEW_COST * flagged.sum()) / days,
    }


cal_scored = score_all(cal_rows)
cal_scores, live_scores = policy_scores(cal_scored), policy_scores(test)
per_day = len(cal_scored) / cal_scored.day.nunique()
threshold = lambda name, reviews: cal_scores[name].quantile(1 - reviews / per_day)
BLEND = "Boosting, with 5 reviews reserved for the logistic score"
flags = {name: (live_scores[name] >= threshold(name, BUDGET)).to_numpy() for name in live_scores}
flags[BLEND] = (
    (live_scores["Gradient boosting"] >= threshold("Gradient boosting", BUDGET - 5))
    | (live_scores["Logistic regression"] >= threshold("Logistic regression", 5))
).to_numpy()
policies = pd.DataFrame({name: evaluate(test, f) for name, f in flags.items()}).T
tactic_rows = lambda tac: ((test.tactic == tac) | ~test.fraud).to_numpy()
by_tactic = pd.DataFrame(
    {
        name: {
            tac: evaluate(test[tactic_rows(tac)], f[tactic_rows(tac)])["episodes_caught"]
            for tac in ("cash-out", "card testing")
        }
        for name, f in flags.items()
    }
).T
policies.join(by_tactic.add_prefix("episodes caught: "))

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
ax = axes[0]
order = list(flags)
short = ["Rules", "Logistic", "Boosting", "Monotone\nboosting", "Monotone\nx amount", "Blend"]
colors = ["C5", "C1", "C0", "C2", "C3", "C4"]
ax.bar(short, policies.net_savings_per_day[order], color=colors)
for i, v in enumerate(policies.net_savings_per_day[order]):
    ax.text(i, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=8.5)
ax.set(title="Net savings per day", ylabel="$ per day")
ax.tick_params(axis="x", labelsize=8)
ax.grid(axis="x", visible=False)
ax = axes[1]
w = 0.13
for j, name in enumerate(order):
    ax.bar(np.arange(2) + (j - 2.5) * w, 100 * by_tactic.loc[name], w, color=colors[j], label=short[j].replace("\n", " "))
ax.set(
    xticks=np.arange(2),
    xticklabels=["Cash-out", "Card testing"],
    ylabel="Episodes caught, %",
    title="Compromised cards caught, by tactic",
    ylim=(0, 135),
)
ax.legend(loc="upper center", ncols=3, fontsize=8)
ax.grid(axis="x", visible=False)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Counted in dollars this month, every model policy is nearly a tie, and each prevents far more
# > than the rules with the same twenty reviews. Counted in compromised cards caught, they are not close: the
# > logistic score catches nearly every episode and the boosted scores miss most card-testing episodes. Dollars
# > cannot see the difference because card testing costs a few dollars today. It is the leading indicator of
# > losses that arrive later, and of cards that must be reissued.
#
# > **Decision.** Replace the rules. Deploy the blend: the boosted model for most of the queue and a reserved
# > share for a simple monotone score. It keeps the boosted model's dollars and recovers most of the episodes it
# > misses, with no retraining. The reserved share is insurance against tactics the main model has not seen.
#
# ## 7 · Drift: how fast the model ages, and what retraining buys
#
# **Why.** The models went live on day 105, five days after card testing began, having seen none of it. The
# test window is split into three fifteen-day periods. Models fitted once are compared with a boosted model
# **retrained** at the start of each period on everything that had matured by then. The lower rows of the table
# are monitors an operator could compute on the day: the population stability index (PSI) of the score, the
# alert volume, the share of newly disputed fraud that the model had let through, and how often the logistic
# score raises an alert that the boosted model ignores.


# %%
def psi(reference: np.ndarray, current: np.ndarray, quantiles=np.linspace(0.1, 0.9, 9)) -> float:
    """Population stability index of `current` against `reference`, on bins cut at quantiles of the reference."""
    edges = np.unique(np.quantile(reference, quantiles))
    r = np.bincount(np.searchsorted(edges, reference), minlength=len(edges) + 1) / len(reference)
    c = np.bincount(np.searchsorted(edges, current), minlength=len(edges) + 1) / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


reference = scores(gbm, cal_rows)
alert_threshold = np.quantile(reference, 1 - BUDGET / (len(reference) / cal_rows.day.nunique()))
logit_threshold = threshold("Logistic regression", BUDGET)
TAIL = [0.5, 0.9, 0.99, 0.995, 0.999]  # bins that look where fraud lives: the top of the score range
drift = []
for start in (105, 120, 135):
    window = score_all(tx[(tx.day >= start) & (tx.day < start + 15)])
    fresh_rows = tx[tx.day < start - 14]
    window["p_fresh"] = scores(fit_gbm(fresh_rows, known(fresh_rows, start)), window)
    reported = tx[tx.fraud & (tx.reported_t >= start * 24) & (tx.reported_t < (start + 15) * 24) & (tx.day >= LIVE)]
    drift.append(
        {
            "days": f"{start} to {start + 14}",
            "share_card_testing": (window.tactic == "card testing").sum() / window.fraud.sum(),
            "recall_boosting_static": recall_at_budget(window, "p_raw"),
            "recall_monotone_static": recall_at_budget(window, "p_mono"),
            "recall_logistic_static": recall_at_budget(window, "p_logit"),
            "recall_boosting_retrained": recall_at_budget(window, "p_fresh"),
            "psi_score_deciles": psi(reference, window.p_raw.to_numpy()),
            "psi_score_tail": psi(reference, window.p_raw.to_numpy(), TAIL),
            "alerts_per_day": (window.p_raw >= alert_threshold).sum() / 15,
            "missed_share_of_newly_reported_fraud": (
                (scores(gbm, reported) < alert_threshold).mean() if len(reported) else np.nan
            ),
            "logistic_alerts_boosting_ignores": (window.p_raw[window.p_logit >= logit_threshold] < alert_threshold).mean(),
        }
    )
drift = pd.DataFrame(drift).set_index("days")
drift.T

# %%
fig, ax = plt.subplots(figsize=(7.8, 3.9))
x = np.arange(len(drift))
ax.bar(x, 100 * drift.share_card_testing, 0.5, color="C5", alpha=0.3, label="Share of fraud that is card testing")
for col, name, color, ls in (
    ("recall_boosting_static", "Boosting, fitted once", "C0", "-"),
    ("recall_monotone_static", "Monotone boosting, fitted once", "C2", "-"),
    ("recall_logistic_static", "Logistic, fitted once", "C1", "-"),
    ("recall_boosting_retrained", "Boosting, retrained every 15 days", "C0", "--"),
):
    ax.plot(x, 100 * drift[col], "o", ls=ls, color=color, label=name)
ax.set(
    xticks=x,
    xticklabels=drift.index,
    xlabel="Days",
    ylabel="%",
    title=f"Recall at {BUDGET} reviews a day, as the new tactic grows",
    ylim=(0, 100),
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
fig.tight_layout()

# %% [markdown]
# > **Insight.** The boosted model fitted once loses half its recall in six weeks, and the usual monitors say
# > nothing. The score distribution does not move: both PSI measures stay near zero, where 0.1 is the customary
# > alarm level. Alert volume does not rise. The model is not confused by the new tactic, it is confident that
# > it is safe. The monitors that do move are the two that do not depend on the model's own opinion: the share
# > of newly disputed fraud it had let through, which lags by the reporting delay, and its disagreement with a
# > simpler model, which needs no labels at all.
#
# > **Decision.** Retrain every fortnight: recall recovers as soon as the tactic enters the training window.
# > Between retrains, alarm on the missed share of newly reported fraud and on disagreement with the logistic
# > score. Do not rely on score drift to detect a change in fraud tactics.
#
# ## 8 · Label delay, measured
#
# **Why.** Section 3 asserted that a maturity cut-off matters. This measures it by fitting the same model on
# the same date three ways: with labels as known and no cut-off (recent frauds are in the data, labelled
# legitimate), with the 14-day cut-off, and with the full truth, which no real system has.


# %%
def ap_for(rows: pd.DataFrame, labels: pd.Series) -> float:
    return average_precision_score(test.fraud, scores(fit_gbm(rows, labels), test))


recent = tx[tx.day < LIVE]
delay = pd.Series(
    {
        "No cut-off: all days before go-live, labels as known": ap_for(recent, known(recent, LIVE)),
        "14-day cut-off, labels as known": ap_for(tx[tx.day < CAL_END], known(tx[tx.day < CAL_END], LIVE)),
        "Oracle: all days before go-live, true labels": ap_for(recent, recent.fraud),
    },
    name="average precision on the test window",
)
unknown = 1 - known(recent[recent.fraud], LIVE).mean()
unknown_recent = 1 - known(recent[recent.fraud & (recent.day >= LIVE - 14)], LIVE).mean()
print(
    f"Frauds before go-live not yet reported on day {LIVE}: {unknown:.1%} overall, {unknown_recent:.1%} of those in the last 14 days"
)
delay.to_frame()

# %% [markdown]
# Recent data with imperfect labels beats older data with clean labels here, because the days closest to
# go-live are the only ones that contain the new tactic at all. The cut-off protects against label noise and
# costs recency, and under tactic drift recency is worth more. The oracle row shows the prize: the same days
# with true labels roughly double average precision.
#
# This notebook's own timeline in section 3 used the cut-off for the fit. On this evidence that was the wrong
# default, and it is left in place so the comparison is visible.
#
# > **Decision.** Drop the maturity cut-off when fitting, keep it for calibration and evaluation where label
# > noise biases the numbers, and invest in faster labels. Confirmed outcomes from the review queue are known
# > within minutes and are the cheapest source of them.
#
# ## 9 · Tests


# %%
def test_features_use_only_the_past():
    cut = raw[raw.day < 60]
    again = add_features(cut)
    cols = [f for f in FEATURES if f != "cat"]
    pd.testing.assert_frame_equal(again[cols].reset_index(drop=True), tx.loc[tx.day < 60, cols].reset_index(drop=True))


def test_velocity_matches_brute_force():
    sample = tx.sample(300, random_state=3)
    by_card = {c: g for c, g in tx[tx.card.isin(sample.card)].groupby("card")}
    for row in sample.itertuples():
        g = by_card[row.card]
        earlier = g[(g.t < row.t) & (g.t >= row.t - 24)]
        assert row.n_24h == len(earlier) and abs(row.amount_24h - earlier.amount.sum()) < 1e-6
        assert row.n_1h == ((g.t < row.t) & (g.t >= row.t - 1)).sum()


def test_no_feature_reads_the_label():
    assert not {"fraud", "episode", "tactic", "reported_t", "day"} & set(FEATURES)


def test_both_leaks_inflate_the_score():
    assert leak_random > honest + 0.10 and leak_feature > honest + 0.10


def test_boosting_wins_on_the_known_tactic_and_loses_on_the_new_one():
    ap = models.filter(like="ap vs")
    assert ap.loc["Gradient boosting", "ap vs cash-out"] > ap.loc["Logistic regression", "ap vs cash-out"] + 0.05
    assert ap.loc["Logistic regression", "ap vs card testing"] > 3 * ap.loc["Gradient boosting", "ap vs card testing"]
    assert (
        ap.loc["Gradient boosting", "ap vs card testing"]
        < ap.loc["Gradient boosting, monotone in velocity", "ap vs card testing"]
        < 0.5
    )
    assert np.quantile(gap, 0.025) > 0.1


def test_raw_score_is_calibrated_on_the_known_tactic_only():
    c = calib.astype(float)
    known_tactic, everything = (
        c.loc[("Known tactic only", "Raw score")],
        c.loc[("All fraud, including the new tactic", "Raw score")],
    )
    assert abs(known_tactic.mean_predicted / known_tactic.observed_rate - 1) < 0.15
    assert everything.mean_predicted / everything.observed_rate < 0.5


def test_policies_respect_capacity_and_every_model_beats_the_rules():
    assert (policies.alerts_per_day < 1.6 * BUDGET).all()
    assert policies.net_savings_per_day.drop("Rules").min() > 1.4 * policies.net_savings_per_day["Rules"]


def test_dollars_are_a_tie_and_episodes_are_not():
    net = policies.net_savings_per_day.drop("Rules")
    assert net.max() / net.min() < 1.15
    caught = by_tactic["card testing"]
    assert caught["Logistic regression"] > 0.9 and caught["Gradient boosting"] < 0.6
    assert caught[BLEND] > caught["Gradient boosting"] + 0.25 and policies.net_savings_per_day[BLEND] > 0.95 * net.max()


def test_static_boosting_decays_silently_and_retraining_recovers():
    assert drift.share_card_testing.is_monotonic_increasing
    assert drift.recall_boosting_static.iloc[-1] < 0.6 * drift.recall_boosting_static.iloc[0]
    assert drift.recall_boosting_retrained.iloc[-1] > drift.recall_boosting_static.iloc[-1] + 0.3
    assert drift.recall_logistic_static.min() > 0.6
    assert drift.psi_score_deciles.max() < 0.02 and drift.psi_score_tail.max() < 0.02  # far below the 0.1 alarm level
    assert drift.missed_share_of_newly_reported_fraud.is_monotonic_increasing
    assert drift.logistic_alerts_boosting_ignores.iloc[-1] > drift.logistic_alerts_boosting_ignores.iloc[0]


def test_recency_beats_label_purity_here():
    assert delay.iloc[0] > delay.iloc[1] and delay.iloc[2] > 1.6 * delay.iloc[:2].max()


def test_most_recent_fraud_is_still_unreported_at_go_live():
    assert 0.5 < unknown_recent < 0.9 and unknown < 0.2


def test_episode_valuation_counts_what_an_alert_prevents():
    toy = pd.DataFrame(
        {
            "fraud": [True, True, True, False],
            "episode": [0, 0, 0, -1],
            "t": [0.0, 0.1, 1.0, 5.0],
            "amount": [10.0, 20.0, 70.0, 40.0],
            "day": [0, 0, 0, 0],
        }
    )
    out = evaluate(toy, np.array([True, False, False, False]))
    assert (
        abs(out["fraud_dollars_prevented"] - 0.8) < 1e-9
    )  # the flagged one and the one after the review; 0.1 h is too soon


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 10 · Limitations and what I would do next
#
# - **The review outcome is assumed perfect and fast.** Real analysts miss some fraud and take longer at
#   peak hours. Both reduce the downstream value of an alert and can be added to `evaluate`.
# - **Blocking changes the data.** Once the model stops episodes early, later transactions never happen and
#   never become training examples. The next model learns from a world shaped by the previous one. A small
#   randomised hold-out of unreviewed alerts is the standard remedy.
# - **Alerts are valued by the current transaction.** Section 6 shows why that is wrong for card testing. The
#   next step is a continuation value: the expected remaining loss of the episode given what has been seen.
# - **Features are per card.** Card testing is visible at the merchant: many cards, small amounts, one terminal.
#   Merchant-level velocity and a graph of shared devices would catch it sooner than card history can.
# - **Fraud is rarer in reality.** The simulated rate is a few times higher than a typical issuer's, to keep
#   the intervals readable at this sample size. The methods do not depend on it; the intervals would widen.

# %% tags=["export"]
sample = pd.concat([test[test.fraud], test[~test.fraud].sample(5000, random_state=0)])
daily = []
for name in ("Rules", "Logistic regression", "Gradient boosting", BLEND):
    f = test[test.fraud].assign(flag=flags[name][test.fraud.to_numpy()])
    first_alert = f[f.flag].groupby("episode").t.min()
    stopped = (f.t > f.episode.map(first_alert).fillna(np.inf) + LATENCY) | f.flag
    saved = f.amount[stopped].groupby(f.day).sum().reindex(range(LIVE, WORLD.days), fill_value=0)
    cost = (
        pd.Series(flags[name], index=test.index).groupby(test.day).sum().reindex(range(LIVE, WORLD.days), fill_value=0)
        * REVIEW_COST
    )
    caught = f.groupby("episode").agg(day=("day", "min"), hit=("flag", "any"))
    daily.append(
        {
            "name": name,
            "cumulative_net": (saved - cost).cumsum().round(0).tolist(),
            "cumulative_missed_episodes": (~caught.hit)
            .groupby(caught.day)
            .sum()
            .reindex(range(LIVE, WORLD.days), fill_value=0)
            .cumsum()
            .tolist(),
        }
    )
results = {
    "n": int(len(tx)),
    "cards": int(tx.card.nunique()),
    "fraud_rate": float(tx.fraud.mean()),
    "episodes": int(tx.episode[tx.fraud].nunique()),
    "validation": validation.reset_index(names="setup").to_dict("records"),
    "models": models.reset_index(names="model").to_dict("records"),
    "calibration": calib.astype(float).reset_index(names=["period", "score"]).to_dict("records"),
    "policies": policies.join(by_tactic.add_prefix("caught_")).reset_index(names="policy").to_dict("records"),
    "blend": BLEND,
    "drift": drift.reset_index().to_dict("records"),
    "delay": delay.to_dict(),
    "unknown_recent": float(unknown_recent),
    "budget": BUDGET,
    "review_cost": REVIEW_COST,
    "live": LIVE,
    "days": WORLD.days,
    "daily": daily,
    "fraud_dollars_per_day": float(test.amount[test.fraud].sum() / test.day.nunique()),
    "threshold_tool": {
        "score": sample.p_mono.round(4).tolist(),
        "y": sample.fraud.astype(int).tolist(),
        "w": np.where(sample.fraud, 1.0, (~test.fraud).sum() / 5000).round(3).tolist(),
        "mean_fraud_amount": float(test.amount[test.fraud].mean()),
        "per_100k": float(100_000 / len(test)),
    },
    "runtime_s": round(time.time() - T0, 1),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds02_fraud.results.json").write_text(json.dumps(results, indent=1, default=float))
packages = ("numpy", "pandas", "scikit-learn", "matplotlib", "pytest")
print("Python", platform.python_version(), "|", ", ".join(f"{p} {version(p)}" for p in packages))
print(f"Executed in {results['runtime_s']} s")
