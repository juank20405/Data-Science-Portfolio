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
# # Who should get the mailer?
#
# **Question.** A retailer can afford to mail three customers in ten. Should it mail the customers most likely
# to buy, or the ones the mailer actually persuades? And how would anyone know which model is better, when no
# customer can be both mailed and not mailed?
#
# **Why the obvious analysis fails.**
#
# - **"Mail the customers most likely to buy."** A response model ranks customers by the chance of an order.
#   Its top scores are the customers who order whatever arrives in the post. The mailer is paid for, the order
#   would have come anyway, and the campaign report shows a splendid response rate.
# - **"Compare response rates of mailed and unmailed customers."** Only valid if a coin decided who was mailed.
#   If the marketing team chose, the mailed group was better to begin with.
# - **"Fit an uplift model and check its accuracy."** There is nothing to check it against. The quantity being
#   predicted, what this customer does with the mailer minus what the same customer does without it, is never
#   observed for anyone. Evaluation has to work on groups.
# - **"More sophisticated learners are better."** Four ways of estimating uplift are compared here on the same
#   experiment. Whether the elaborate ones earn their complexity is an empirical question, and the answer
#   depends on the size of the test.
#
# **Approach.**
#
# 1. Simulate a randomised mailing test of 60,000 customers in which every customer's true response to the
#    mailer is known to the simulator and to nobody else.
# 2. Measure what the mailer did on average, with an interval.
# 3. Write four uplift estimators from their definitions (S, T, X and doubly robust learners) and a response
#    model, on half of the customers.
# 4. Write the evaluation that needs no individual truth: the uplift curve, its area, uplift by tenth, and the
#    value of a mailing rule, all on the other half and all with intervals.
# 5. Compare who each rule mails at the budget, against the simulator's truth.
# 6. Decide how many to mail, and whom never to mail.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore", category=RuntimeWarning)
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 180)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · A mailing test in which the truth is known
#
# Each customer has two potential outcomes: whether they order in the next six weeks if mailed, $Y(1)$, and if
# not, $Y(0)$. The mailer's effect on that customer is the difference in the two probabilities,
#
# $$\tau(x) = \Pr(Y(1) = 1 \mid x) - \Pr(Y(0) = 1 \mid x)$$
#
# and it is built so that the customers most likely to order are not the ones the mailer moves:
#
# | Kind of customer | Without the mailer | What the mailer does |
# |---|---|---|
# | Recent and frequent buyers | order often | almost nothing: they were going to order |
# | Lapsing, with a decent history | order sometimes | a lot: it is the reminder they needed |
# | Long gone, few orders | rarely order | nothing |
# | On auto-replenishment | order on schedule | slightly negative: the mailer prompts them to review the subscription |
#
# A coin decides who is mailed. That is the whole reason the test can be analysed at all.

# %%
FEATURES = ["recency", "frequency", "avg_order", "email_engaged", "tenure", "autoship"]
NICE = {
    "recency": "Months since last order",
    "frequency": "Orders in two years",
    "avg_order": "Average order ($)",
    "email_engaged": "Opens emails",
    "tenure": "Years as a customer",
    "autoship": "On auto-replenishment",
}
MARGIN, COST, BUDGET = 45.0, 0.90, 0.30  # margin per order ($), cost per mailer ($), share of customers the budget covers


def make_test(n: int = 60_000, seed: int = 101) -> pd.DataFrame:
    """A randomised mailing test with each customer's true order probabilities with and without the mailer."""
    rng = np.random.default_rng(seed)
    recency = np.clip(rng.gamma(1.6, 6.0, n), 0.2, 48)
    frequency = np.clip(rng.poisson(np.clip(7 - 0.22 * recency, 0.6, None)), 0, 25)
    d = pd.DataFrame(
        {
            "recency": recency.round(1),
            "frequency": frequency.astype(float),
            "avg_order": rng.lognormal(4.0, 0.45, n).round(2),
            "email_engaged": (rng.random(n) < expit(0.8 - 0.07 * recency)).astype(float),
            "tenure": np.clip(rng.gamma(2.0, 2.2, n), 0.2, 20).round(1),
            "autoship": (rng.random(n) < 0.12).astype(float),
        }
    )
    d["p0"] = expit(-2.1 - 0.085 * d.recency + 0.17 * d.frequency + 0.35 * d.email_engaged + 1.2 * d.autoship)
    lapsing = np.exp(-(((d.recency - 11) / 6.0) ** 2))  # the reminder works on customers about a year out
    history = np.clip(d.frequency / 5, 0, 1.2)
    tau = 0.115 * lapsing * history * (1 + 0.5 * d.email_engaged) + 0.004
    tau = np.where(d.autoship == 1, -0.035, tau)
    d["tau"] = np.clip(tau, -d.p0, 1 - d.p0)
    d["mailed"] = (rng.random(n) < 0.5).astype(int)
    d["ordered"] = (rng.random(n) < d.p0 + d.mailed * d.tau).astype(int)
    d["learn"] = rng.random(n) < 0.5  # half to build models on, half to judge them
    return d


df = make_test()
fit, hold = df[df.learn].reset_index(drop=True), df[~df.learn].reset_index(drop=True)
print(f"{len(df):,} customers, {df.mailed.mean():.1%} mailed by coin | {len(fit):,} to build on, {len(hold):,} to judge on")
print(
    f"order rate: mailed {df.ordered[df.mailed == 1].mean():.2%}, not mailed {df.ordered[df.mailed == 0].mean():.2%} | true mean effect {df.tau.mean():+.2%} | break-even effect {COST / MARGIN:.1%} (a ${COST:.2f} mailer against a ${MARGIN:.0f} margin)"
)
kinds = np.select(
    [df.autoship == 1, df.tau > COST / MARGIN, df.p0 > 0.25],
    ["On auto-replenishment (mailer hurts)", "Persuadable (effect above break-even)", "Sure things (order anyway)"],
    "Lost causes and the rest",
)
print(
    df.groupby(kinds)
    .agg(share=("tau", lambda s: len(s) / len(df)), order_rate_unmailed=("p0", "mean"), true_effect=("tau", "mean"))
    .sort_values("true_effect", ascending=False)
    .to_string(float_format=lambda v: f"{v:.3f}")
)
print(
    f"correlation between a customer's chance of ordering unmailed and the mailer's effect on them: {np.corrcoef(df.p0, df.tau)[0, 1]:+.2f}"
)

# %% [markdown]
# > **Insight.** Two thirds of the customers are worth a mailer at these economics, and 12% are harmed by one.
# > The customers most likely to order without it, the sure things and those on auto-replenishment (36% and
# > 37% order unmailed), have effects of +1.5 and -3.5 points. Across all customers, the chance of ordering
# > unmailed and the mailer's effect are negatively correlated (-0.22).

# %% [markdown]
# ## 2 · What the mailer did on average
#
# With random assignment, the average effect is the difference of the two order rates, and its standard error
# is the usual one for two independent proportions:
#
# $$\hat\tau = \bar y_1 - \bar y_0, \qquad \widehat{\operatorname{SE}} = \sqrt{\frac{\bar y_1 (1 - \bar y_1)}{n_1} + \frac{\bar y_0 (1 - \bar y_0)}{n_0}}$$


# %%
def average_effect(y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Difference in means between mailed and unmailed, and its standard error."""
    y1, y0 = y[w == 1], y[w == 0]
    return float(y1.mean() - y0.mean()), float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))


ate, ate_se = average_effect(df.ordered.to_numpy(), df.mailed.to_numpy())
balance = pd.DataFrame({"mailed": df[df.mailed == 1][FEATURES].mean(), "not mailed": df[df.mailed == 0][FEATURES].mean()})
balance["standardised difference"] = (balance.mailed - balance["not mailed"]) / df[FEATURES].std()
print(
    f"average effect of the mailer: {ate:+.2%} (95% interval {ate - 1.96 * ate_se:+.2%} to {ate + 1.96 * ate_se:+.2%}); the simulator's truth is {df.tau.mean():+.2%}"
)
print(
    f"mailing everyone: {ate * MARGIN - COST:+.2f} dollars per customer ({ate * MARGIN:.2f} of margin for a {COST:.2f} mailer)"
)
print(
    "\nthe coin did its job (largest standardised difference between the groups: "
    + f"{balance['standardised difference'].abs().max():.3f})"
)

# %% [markdown]
# > **Insight.** The mailer adds 5.0 points to the order rate (interval 4.3 to 5.7), and mailing every customer
# > would make \$1.35 each. The campaign works. The question is not whether to mail but whom, when only three
# > in ten can be.

# %% [markdown]
# ## 3 · Four ways to estimate who is persuaded
#
# All four use the same building block, gradient-boosted trees, and differ in what they ask it to predict.
# $\mu_w(x)$ is the order probability given the customer and the arm, $e = 0.5$ the chance of being mailed.
#
# - **S-learner.** One model of the outcome with the arm as an input: $\hat\tau = \hat\mu(x, 1) - \hat\mu(x, 0)$.
#   Simple. The model may decide the arm is a minor input and shrink every effect towards zero.
# - **T-learner.** Two models, one per arm: $\hat\tau = \hat\mu_1(x) - \hat\mu_0(x)$. Each model spends its capacity
#   on predicting who orders, and the difference of two noisy surfaces is noisier than either.
# - **X-learner** (Künzel et al., 2019). Impute each customer's individual effect with the other arm's model,
#   $D_i = Y_i - \hat\mu_0(x_i)$ for the mailed and $D_i = \hat\mu_1(x_i) - Y_i$ for the unmailed, then model those
#   imputed effects directly and average the two models.
# - **Doubly robust learner** (Kennedy, 2020). Build a pseudo-outcome whose conditional mean is exactly $\tau(x)$,
#   and regress it on $x$:
#
#   $$\varphi_i = \hat\mu_1(x_i) - \hat\mu_0(x_i) + \frac{W_i\,(Y_i - \hat\mu_1(x_i))}{e} - \frac{(1 - W_i)\,(Y_i - \hat\mu_0(x_i))}{1 - e}$$
#
#   The outcome models are fitted on one fold and $\varphi$ computed on the other (cross-fitting), so that a
#   customer's own outcome never helped to predict it.
#
# And the model the marketing team already has: a **response model**, the probability of an order among mailed
# customers. It is not an uplift model. It is what "mail the likely buyers" means.


# %%
def classifier():
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=80, l2_regularization=1.0, random_state=0
    )


def regressor():
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=80, l2_regularization=1.0, random_state=0
    )


def outcome_models(X: np.ndarray, y: np.ndarray, w: np.ndarray):
    """One order-probability model per arm; returns functions mu0(x), mu1(x)."""
    m0, m1 = classifier().fit(X[w == 0], y[w == 0]), classifier().fit(X[w == 1], y[w == 1])
    return (lambda Z: m0.predict_proba(Z)[:, 1]), (lambda Z: m1.predict_proba(Z)[:, 1])


def s_learner(X, y, w):
    m = classifier().fit(np.column_stack([X, w]), y)
    return (
        lambda Z: m.predict_proba(np.column_stack([Z, np.ones(len(Z))]))[:, 1]
        - m.predict_proba(np.column_stack([Z, np.zeros(len(Z))]))[:, 1]
    )


def t_learner(X, y, w):
    mu0, mu1 = outcome_models(X, y, w)
    return lambda Z: mu1(Z) - mu0(Z)


def x_learner(X, y, w, e: float = 0.5):
    mu0, mu1 = outcome_models(X, y, w)
    tau1 = regressor().fit(X[w == 1], y[w == 1] - mu0(X[w == 1]))  # imputed effects of the mailed
    tau0 = regressor().fit(X[w == 0], mu1(X[w == 0]) - y[w == 0])  # imputed effects of the unmailed
    return lambda Z: e * tau0.predict(Z) + (1 - e) * tau1.predict(Z)


def dr_pseudo_outcome(y, w, mu0, mu1, e: float = 0.5) -> np.ndarray:
    return mu1 - mu0 + w * (y - mu1) / e - (1 - w) * (y - mu0) / (1 - e)


def dr_learner(X, y, w, e: float = 0.5, seed: int = 0):
    fold = np.random.default_rng(seed).integers(0, 2, len(y))
    phi = np.empty(len(y))
    for k in (0, 1):  # cross-fitting: outcome models from the other fold
        mu0, mu1 = outcome_models(X[fold != k], y[fold != k], w[fold != k])
        phi[fold == k] = dr_pseudo_outcome(y[fold == k], w[fold == k], mu0(X[fold == k]), mu1(X[fold == k]), e)
    m = regressor().fit(X, phi)
    return m.predict


def response_model(X, y, w):
    m = classifier().fit(X[w == 1], y[w == 1])
    return lambda Z: m.predict_proba(Z)[:, 1]


Xf, yf, wf = fit[FEATURES].to_numpy(), fit.ordered.to_numpy(), fit.mailed.to_numpy()
Xh, yh, wh, tau_h = hold[FEATURES].to_numpy(), hold.ordered.to_numpy(), hold.mailed.to_numpy(), hold.tau.to_numpy()
LEARNERS = {
    "Response model (likely buyers)": response_model,
    "S-learner": s_learner,
    "T-learner": t_learner,
    "X-learner": x_learner,
    "Doubly robust learner": dr_learner,
}
SCORES = {name: learner(Xf, yf, wf)(Xh) for name, learner in LEARNERS.items()}
SCORES["Random"] = np.random.default_rng(5).random(len(hold))
SCORES["Perfect knowledge of the effect"] = tau_h
against_truth = pd.DataFrame(
    {
        name: {
            "correlation with the true effect": np.corrcoef(s, tau_h)[0, 1],
            "RMSE against the true effect": (
                np.sqrt(np.mean((s - tau_h) ** 2)) if name not in ("Response model (likely buyers)", "Random") else np.nan
            ),
            "mean predicted effect": s.mean() if name not in ("Response model (likely buyers)", "Random") else np.nan,
        }
        for name, s in SCORES.items()
    }
).T
print("on the judging half, against the simulator's truth (no analyst could compute this table):")
print(against_truth.to_string(float_format=lambda v: f"{v:.4f}"))

# %% [markdown]
# > **Insight.** The response model's score has a correlation of 0.18 with the true effect. It is close to
# > unrelated to what the mailer does.
# >
# > The four uplift learners reach 0.79 to 0.91, and the simplest is the best: the S-learner, one model with the
# > arm as an input (RMSE 0.026). The T-learner, which subtracts two separately fitted surfaces, is the noisiest
# > (0.044), as its description warned. The X and doubly robust learners sit between.

# %% [markdown]
# ## 4 · Scoring a model nobody can check customer by customer
#
# No customer's effect is observed. A group's is: among any set of customers chosen without looking at their
# arm or outcome, the mailed and the unmailed are still two random samples of the same people. So a score is
# judged by the groups it forms.
#
# - **The uplift curve.** Sort customers by the score, best first. For the top $k$, estimate the orders the
#   mailer added if exactly those were mailed:
#
#   $$U(k) = k \cdot \bigl(\bar y_1^{(k)} - \bar y_0^{(k)}\bigr)$$
#
#   A good score rises steeply and can turn down at the end, where it has put the customers the mailer harms.
#   A random order gives a straight line to the total effect.
# - **Its area** (AUUC), here as the average of $U$ over all cut-offs minus the same for the straight line, per
#   1,000 customers. It summarises the whole ranking in one number.
# - **Uplift by tenth.** Predicted against observed effect in each tenth of the score: calibration, for effects.
# - **The value of a rule.** Mail the top 30%: $U(0.3\,n)$, with an interval from resampling customers.


# %%
def uplift_curve(score: np.ndarray, y: np.ndarray, w: np.ndarray, points: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Share of customers mailed (best scores first) and estimated orders added per 1,000 customers in the population."""
    order = np.argsort(-score, kind="stable")
    y, w = y[order], w[order]
    n1, n0 = np.cumsum(w), np.cumsum(1 - w)
    s1, s0 = np.cumsum(y * w), np.cumsum(y * (1 - w))
    ks = np.unique(np.linspace(len(y) / points, len(y), points).astype(int))
    rate1, rate0 = s1[ks - 1] / np.maximum(n1[ks - 1], 1), s0[ks - 1] / np.maximum(n0[ks - 1], 1)
    return ks / len(y), 1000 * ks / len(y) * (rate1 - rate0)


def auuc(score: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Mean height of the uplift curve above the straight line of a random order, in orders per 1,000 customers."""
    share, added = uplift_curve(score, y, w)
    return float(np.mean(added - share * added[-1]))


def value_at(score: np.ndarray, y: np.ndarray, w: np.ndarray, budget: float = BUDGET) -> float:
    """Estimated orders added per 1,000 customers when the top `budget` share by score is mailed."""
    top = np.argsort(-score, kind="stable")[: int(budget * len(y))]
    return float(1000 * budget * (y[top][w[top] == 1].mean() - y[top][w[top] == 0].mean()))


def bootstrap(stat, draws: int = 300, seed: int = 0) -> np.ndarray:
    """`stat(index)` over resamples of the judging customers."""
    rng = np.random.default_rng(seed)
    return np.array([stat(rng.integers(0, len(yh), len(yh))) for _ in range(draws)])


MODELS = ["Response model (likely buyers)", "S-learner", "T-learner", "X-learner", "Doubly robust learner"]
rows = {}
for name in ["Random"] + MODELS + ["Perfect knowledge of the effect"]:
    s = SCORES[name]
    top = np.argsort(-s, kind="stable")[: int(BUDGET * len(yh))]
    draws = bootstrap(lambda i, s=s: value_at(s[i], yh[i], wh[i]))
    rows[name] = {
        "area under the uplift curve": auuc(s, yh, wh),
        "orders added at the budget (estimated)": value_at(s, yh, wh),
        "low": np.percentile(draws, 2.5),
        "high": np.percentile(draws, 97.5),
        "orders added at the budget (truth)": 1000 * tau_h[top].sum() / len(tau_h),
        "order rate of those mailed": yh[top][wh[top] == 1].mean(),
    }
board = pd.DataFrame(rows).T
print(f"judged on {len(hold):,} customers; mailing the top {BUDGET:.0%}; orders per 1,000 customers")
print(board.to_string(float_format=lambda v: f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}"))
best = max(MODELS[1:], key=lambda m: board.loc[m, "area under the uplift curve"])
gap = bootstrap(
    lambda i: value_at(SCORES[best][i], yh[i], wh[i]) - value_at(SCORES["Response model (likely buyers)"][i], yh[i], wh[i])
)
between = bootstrap(
    lambda i: value_at(SCORES["Doubly robust learner"][i], yh[i], wh[i]) - value_at(SCORES["T-learner"][i], yh[i], wh[i])
)
print(
    f"\nbest uplift learner by area: {best} | orders added, {best} minus response model: {gap.mean():+.1f} per 1,000 (95% interval {np.percentile(gap, 2.5):+.1f} to {np.percentile(gap, 97.5):+.1f})"
)
print(
    f"doubly robust minus T-learner: {between.mean():+.1f} per 1,000 (95% interval {np.percentile(between, 2.5):+.1f} to {np.percentile(between, 97.5):+.1f})"
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
for name, colour, style in (
    ("Perfect knowledge of the effect", INK, ":"),
    (best, "C0", "-"),
    ("Response model (likely buyers)", "C1", "-"),
    ("Random", "C5", "-"),
):
    share, added = uplift_curve(SCORES[name], yh, wh)
    axes[0].plot(100 * share, added, style, color=colour, label=name, lw=1.4 if style == ":" else 2)
axes[0].axvline(100 * BUDGET, color=INK, lw=0.7, ls=":")
axes[0].set(
    xlabel="Customers mailed, best scores first (%)",
    ylabel="Orders added per 1,000 customers",
    title="Uplift curves on the judging half",
)
axes[0].legend(fontsize=8)


def by_tenth(score: np.ndarray) -> pd.DataFrame:
    tenth = pd.qcut(pd.Series(score).rank(method="first"), 10, labels=False).to_numpy()
    out = []
    for t in range(10):
        m = tenth == t
        effect, se = average_effect(yh[m], wh[m])
        out.append({"tenth": t + 1, "predicted": score[m].mean(), "observed": effect, "se": se, "truth": tau_h[m].mean()})
    return pd.DataFrame(out).set_index("tenth")


tenths = by_tenth(SCORES[best])
axes[1].errorbar(
    tenths.index, 100 * tenths.observed, yerr=196 * tenths.se, fmt="o", color="C0", capsize=2, label="observed in the test"
)
axes[1].plot(tenths.index, 100 * tenths.predicted, "-", color="C1", label="predicted by the model")
axes[1].plot(tenths.index, 100 * tenths.truth, ":", color=INK, label="simulator's truth")
axes[1].axhline(100 * COST / MARGIN, color="C3", lw=0.8, ls="--")
axes[1].text(1, 100 * COST / MARGIN + 0.25, "break-even", fontsize=8, color="C3")
axes[1].set(
    xlabel=f"Tenth of customers by {best} score (10 = highest)",
    ylabel="Effect of the mailer (points)",
    title="Uplift by tenth",
    xticks=range(1, 11),
)
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print(tenths.to_string(float_format=lambda v: f"{v:+.4f}"))

# %% [markdown]
# > **Insight.** Everything in this table except one column was computed without knowing any customer's effect.
# >
# > - **Mailing the likely buyers adds 14.8 orders per 1,000 customers (interval 9.3 to 20.6).** Mailing the same
# >   number at random adds 15.2. The response model is no better than a coin at this job.
# > - **The S-learner adds 34.6 (29.8 to 39.7),** against 35.7 for perfect knowledge. The difference from the
# >   response model is 19.6 (13.8 to 26.2).
# > - **The test cannot rank the uplift learners.** Doubly robust minus T-learner: 2.4, interval -1.8 to 6.6.
# > - **The estimates can be trusted.** The simulator's own figures are 18.2 and 36.0.
# >
# > By tenth of the score, the observed effect climbs from -2.8 points in the lowest tenth to 15.9 in the
# > highest, and the prediction follows it. Three tenths lie at or below break-even.

# %% [markdown]
# ## 5 · Who each rule mails
#
# Both rules mail 30% of customers. The table shows who those customers are, in the simulator's terms.

# %%
kind_h = np.select(
    [hold.autoship == 1, hold.tau > COST / MARGIN, hold.p0 > 0.25],
    ["On auto-replenishment (mailer hurts)", "Persuadable (effect above break-even)", "Sure things (order anyway)"],
    "Lost causes and the rest",
)
KINDS = [
    "Persuadable (effect above break-even)",
    "Sure things (order anyway)",
    "Lost causes and the rest",
    "On auto-replenishment (mailer hurts)",
]
who = {}
for name in ("Response model (likely buyers)", best, "Perfect knowledge of the effect"):
    top = np.argsort(-SCORES[name], kind="stable")[: int(BUDGET * len(yh))]
    who[name] = pd.Series(kind_h[top]).value_counts(normalize=True).reindex(KINDS, fill_value=0.0)
who = pd.DataFrame(who)
who.insert(0, "All customers", pd.Series(kind_h).value_counts(normalize=True).reindex(KINDS))
print(who.to_string(float_format=lambda v: f"{v:.1%}"))
resp_top = np.argsort(-SCORES["Response model (likely buyers)"], kind="stable")[: int(BUDGET * len(yh))]
best_top = np.argsort(-SCORES[best], kind="stable")[: int(BUDGET * len(yh))]
print(
    f"\ncustomers on both lists: {len(np.intersect1d(resp_top, best_top)) / len(resp_top):.0%} | mean true effect on the response model's list {tau_h[resp_top].mean():+.2%}, on the uplift list {tau_h[best_top].mean():+.2%}, over all customers {tau_h.mean():+.2%}"
)
print(
    f"what the campaign report would show (order rate among those mailed): response model {board.loc['Response model (likely buyers)', 'order rate of those mailed']:.1%}, uplift model {board.loc[best, 'order rate of those mailed']:.1%}"
)

# %% [markdown]
# > **Insight.** The response model's list is 12% sure things and 17% customers the mailer harms. The uplift list
# > has neither. Only 39% of the customers are on both lists. The mean true effect is 6.1 points on the response
# > model's list, barely above the 5.2 of all customers, and 12.0 on the uplift list.
# >
# > The usual campaign report would pick the wrong rule. It shows the order rate of the customers who were
# > mailed: 39.8% for the response model and 29.4% for the uplift model.

# %% [markdown]
# ## 6 · How many to mail, and whom never
#
# A mailer is worth sending when the effect times the margin exceeds its cost, $\tau(x) \cdot \$45 > \$0.90$, an
# effect above 2 points. The profit of mailing the top share $s$ by a score is the margin on the orders added
# minus the cost of the mailers, estimated from the test the same way as the uplift curve.


# %%
def profit_curve(score: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share mailed and estimated profit per 1,000 customers: margin on orders added minus the cost of the mailers."""
    share, added = uplift_curve(score, y, w)
    return share, MARGIN * added - COST * 1000 * share


def true_profit(score: np.ndarray, share: np.ndarray) -> np.ndarray:
    order = np.argsort(-score, kind="stable")
    cumulative = np.cumsum(tau_h[order])
    ks = np.maximum((share * len(score)).astype(int), 1)
    return 1000 * (MARGIN * cumulative[ks - 1] - COST * ks) / len(score)


profits = {}
for name in ("Response model (likely buyers)", best, "Perfect knowledge of the effect", "Random"):
    share, est = profit_curve(SCORES[name], yh, wh)
    profits[name] = {"share": share, "estimated": est, "truth": true_profit(SCORES[name], share)}
at = lambda name, s: float(profits[name]["truth"][np.argmin(np.abs(profits[name]["share"] - s))])
decide = pd.DataFrame(
    {
        name: {
            "profit at the 30% budget (truth)": at(name, BUDGET),
            "best share to mail (by the test)": p["share"][np.argmax(p["estimated"])],
            "profit there (truth)": float(p["truth"][np.argmax(p["estimated"])]),
            "best share to mail (truth)": p["share"][np.argmax(p["truth"])],
            "profit there (truth) ": float(p["truth"].max()),
            "profit of mailing everyone (truth)": float(p["truth"][-1]),
        }
        for name, p in profits.items()
    }
).T
print("dollars per 1,000 customers")
print(decide.to_string(float_format=lambda v: f"{v:,.2f}" if abs(v) < 1.5 else f"{v:,.0f}"))
last = by_tenth(SCORES[best]).loc[1]
auto = hold.autoship.to_numpy() == 1
auto_effect, auto_se = average_effect(yh[auto], wh[auto])
print(
    f"\nlowest tenth of the {best} score: observed effect {last.observed:+.2%} (SE {last.se:.2%}); {np.mean(auto[np.argsort(SCORES[best])[: len(yh) // 10]]):.0%} of it is on auto-replenishment"
)
print(
    f"customers on auto-replenishment: observed effect {auto_effect:+.2%} (95% interval {auto_effect - 1.96 * auto_se:+.2%} to {auto_effect + 1.96 * auto_se:+.2%}); mailing them costs {-(auto_effect * MARGIN - COST) * 1000 * auto.mean():,.0f} dollars per 1,000 customers"
)

# %%
fig, ax = plt.subplots(figsize=(7.8, 3.9))
for name, colour in ((best, "C0"), ("Response model (likely buyers)", "C1"), ("Random", "C5")):
    ax.plot(100 * profits[name]["share"], profits[name]["estimated"], color=colour, lw=1, alpha=0.5)
    ax.plot(100 * profits[name]["share"], profits[name]["truth"], color=colour, lw=2.2, label=name)
ax.plot(
    100 * profits["Perfect knowledge of the effect"]["share"],
    profits["Perfect knowledge of the effect"]["truth"],
    ":",
    color=INK,
    lw=1.4,
    label="Perfect knowledge of the effect",
)
ax.axhline(0, color=INK, lw=0.6)
ax.axvline(100 * BUDGET, color=INK, lw=0.7, ls=":")
ax.set(
    xlabel="Customers mailed, best scores first (%)",
    ylabel="Profit per 1,000 customers ($)",
    title="Profit of the campaign (thick: simulator's truth; thin: estimated from the test)",
)
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# > **Insight.** At the 30% budget the uplift list earns \$1,351 per 1,000 customers and the response model's
# > \$547: two and a half times as much from the same mailers. Perfect knowledge would earn \$1,402, and a random
# > list \$436.
# >
# > Without a budget, the uplift score says to mail 78% and earns \$1,735, against \$1,426 for mailing everyone.
# > The last fifth of the list costs more than it returns.
# >
# > The harm to auto-replenishment customers is planted at -3.5 points, and this test cannot prove it: the
# > observed effect is -2.3 points with an interval from -5.4 to +0.8. A test of 60,000 has about 3,600 such
# > customers in its judging half, which is too few for an effect of that size.

# %% [markdown]
# ## 7 · Does the choice of learner survive a different test?
#
# One test gives one ranking of the four learners. The same pipeline is repeated on fresh simulated tests of
# three sizes to see how often each learner comes first, and how much is at stake.

# %%
repeat = []
for size in (10_000, 30_000, 60_000):
    for rep in range(4):
        d = make_test(size, seed=1000 + 17 * rep + size)
        a, b = d[d.learn], d[~d.learn]
        k = int(BUDGET * len(b))
        row = {"customers in the test": size}
        for name in MODELS:
            s = LEARNERS[name](a[FEATURES].to_numpy(), a.ordered.to_numpy(), a.mailed.to_numpy())(b[FEATURES].to_numpy())
            row[name] = 1000 * b.tau.to_numpy()[np.argsort(-s, kind="stable")[:k]].sum() / len(b)
        row["Perfect knowledge of the effect"] = 1000 * np.sort(b.tau.to_numpy())[::-1][:k].sum() / len(b)
        repeat.append(row)
repeat = pd.DataFrame(repeat)
by_size = repeat.groupby("customers in the test").mean()
wins = (
    repeat.assign(winner=repeat[MODELS[1:]].idxmax(axis=1))
    .groupby("customers in the test")
    .winner.value_counts()
    .unstack(fill_value=0)
)
print("true orders added per 1,000 customers at the 30% budget, mean of four simulated tests of each size:")
print(by_size.to_string(float_format=lambda v: f"{v:.1f}"))
print("\nwhich uplift learner came first, by test size:")
print(wins.to_string())
spread = repeat.groupby("customers in the test")[MODELS[1:]].apply(lambda g: (g.max(axis=1) - g.min(axis=1)).mean())
print(
    "\nmean gap between the best and the worst uplift learner: " + ", ".join(f"{k:,}: {v:.1f}" for k, v in spread.items())
)

# %% [markdown]
# > **Insight.** The S-learner comes first in 11 of the 12 simulated tests. The gap between the best and the
# > worst uplift learner narrows from 7.4 orders per 1,000 customers in tests of 10,000 to 3.3 in tests of
# > 60,000. The response model stays near 18 at every size, 6 to 18 below every uplift learner.
# >
# > Choosing uplift over response matters at every sample size. Choosing among uplift learners matters mostly
# > when the test is small, and there the simplest one is the safest.
# >
# > **Decision.**
# >
# > 1. **Rank by the mailer's estimated effect, not by the chance of an order.** Same budget, same mailers, 2.5
# >    times the profit.
# > 2. **Use the S-learner,** and re-run this comparison on each new test. No elaborate learner earned its
# >    complexity here.
# > 3. **Stop judging campaigns by the order rate of those mailed.** Judge them by orders added against a
# >    randomised holdout.
# > 4. **Keep a randomised holdout in every campaign.** It is the only thing that makes any of this measurable,
# >    and it is the training data for the next model.
# > 5. **Take auto-replenishment customers off the list now, and confirm with a test aimed at them.** The point
# >    estimate and the mechanism both say the mailer hurts; this test alone cannot prove it.
# > 6. **If the budget can grow, mail about three quarters of the file, not all of it.**

# %% [markdown]
# ## 8 · Tests


# %%
def test_average_effect_matches_a_two_proportion_calculation():
    y, w = np.array([1, 0, 1, 1, 0, 0, 1, 0]), np.array([1, 1, 1, 1, 0, 0, 0, 0])
    effect, se = average_effect(y, w)
    assert effect == pytest.approx(0.5) and se == pytest.approx(np.sqrt(0.75 * 0.25 / 3 + 0.25 * 0.75 / 3))
    assert abs(ate - df.tau.mean()) < 3 * ate_se


def test_dr_pseudo_outcome_is_unbiased_for_the_effect_even_with_wrong_outcome_models():
    rng = np.random.default_rng(0)
    n = 400_000
    p0, tau = rng.uniform(0.1, 0.5, n), rng.uniform(-0.05, 0.2, n)
    w = (rng.random(n) < 0.5).astype(float)
    y = (rng.random(n) < p0 + w * tau).astype(float)
    wrong0, wrong1 = np.full(n, 0.9), np.full(n, 0.1)  # nonsense outcome models; the known propensity rescues the mean
    assert dr_pseudo_outcome(y, w, wrong0, wrong1).mean() == pytest.approx(tau.mean(), abs=0.006)
    assert dr_pseudo_outcome(y, w, p0, p0 + tau).mean() == pytest.approx(tau.mean(), abs=0.003)
    assert (
        dr_pseudo_outcome(y, w, p0, p0 + tau).var() < dr_pseudo_outcome(y, w, wrong0, wrong1).var()
    )  # good models buy precision


def test_learners_recover_a_planted_effect():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30_000, 3))
    tau = 0.15 * expit(2 * X[:, 0])
    w = (rng.random(len(X)) < 0.5).astype(int)
    y = (rng.random(len(X)) < 0.2 + 0.05 * X[:, 1].clip(-2, 2) + w * tau).astype(int)
    for learner in (s_learner, t_learner, x_learner, dr_learner):
        assert (
            np.corrcoef(learner(X[:20_000], y[:20_000], w[:20_000])(X[20_000:]), tau[20_000:])[0, 1] > 0.6
        ), learner.__name__


def test_uplift_curve_ends_at_the_average_effect_and_ranks_a_perfect_score_first():
    share, added = uplift_curve(SCORES["T-learner"], yh, wh)
    effect, _ = average_effect(yh, wh)
    assert share[-1] == 1.0 and added[-1] == pytest.approx(1000 * effect)
    assert auuc(tau_h, yh, wh) > auuc(SCORES["T-learner"], yh, wh) > auuc(SCORES["Random"], yh, wh) - 1.0


def test_uplift_curve_on_a_constructed_case():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0])
    w = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    share, added = uplift_curve(np.arange(8, 0, -1.0), y, w, points=2)
    assert share.tolist() == [0.5, 1.0] and added.tolist() == pytest.approx([1000 * 0.5 * (1.0 - 0.0), 1000 * (0.5 - 0.0)])


def test_estimated_value_agrees_with_the_truth_within_its_interval():
    inside = (board["low"] - 3 <= board["orders added at the budget (truth)"]) & (
        board["orders added at the budget (truth)"] <= board["high"] + 3
    )
    assert inside.mean() >= 0.85


def test_true_profit_of_mailing_everyone_is_the_average_effect_times_margin_minus_cost():
    everyone = true_profit(SCORES["Random"], np.array([1.0]))[0]
    assert everyone == pytest.approx(1000 * (MARGIN * tau_h.mean() - COST))


def test_simulated_test_is_randomised_and_effects_are_as_planted():
    assert balance["standardised difference"].abs().max() < 0.03 and abs(df.mailed.mean() - 0.5) < 0.01
    assert (df.tau[df.autoship == 1] < 0).all() and df.tau[df.autoship == 0].min() >= 0
    assert ((df.p0 + df.tau >= 0) & (df.p0 + df.tau <= 1)).all()


def test_claims_response_model_is_no_better_than_random_at_the_budget():
    truth, area = board["orders added at the budget (truth)"], board["area under the uplift curve"]
    assert (
        abs(truth["Response model (likely buyers)"] - truth["Random"]) < 5
        and area["Response model (likely buyers)"] < 0.2 * area[best]
    )
    assert (
        truth[best] > 1.7 * truth["Response model (likely buyers)"]
        and truth[best] > 0.9 * truth["Perfect knowledge of the effect"]
    )
    assert np.percentile(gap, 2.5) > 5 and np.percentile(between, 2.5) < 0 < np.percentile(between, 97.5)
    assert (
        against_truth.loc["Response model (likely buyers)", "correlation with the true effect"]
        < 0.3
        < 0.75
        < against_truth.loc[best, "correlation with the true effect"]
    )


def test_claims_who_is_mailed_and_what_the_report_shows():
    resp, up = who["Response model (likely buyers)"], who[best]
    assert (
        resp["On auto-replenishment (mailer hurts)"] > 0.1
        and resp["Sure things (order anyway)"] > 0.08
        and up["Persuadable (effect above break-even)"] > 0.95
    )
    assert tau_h[best_top].mean() > 1.7 * tau_h[resp_top].mean()
    assert (
        board.loc["Response model (likely buyers)", "order rate of those mailed"]
        > board.loc[best, "order rate of those mailed"] + 0.05
    )  # the report favours the wrong rule


def test_claims_profit_and_the_customers_the_mailer_hurts():
    assert at(best, BUDGET) > 2 * at("Response model (likely buyers)", BUDGET) and at(best, BUDGET) > 0.9 * at(
        "Perfect knowledge of the effect", BUDGET
    )
    assert (
        decide.loc[best, "profit there (truth)"] > 1.1 * decide.loc[best, "profit of mailing everyone (truth)"]
        and 0.6 < decide.loc[best, "best share to mail (by the test)"] < 0.9
    )
    assert auto_effect < 0 < auto_effect + 1.96 * auto_se  # negative, and not provably so from this test
    assert (
        tenths.observed.iloc[-1] > 0.1
        and tenths.observed.iloc[0] < 0
        and np.corrcoef(tenths.predicted, tenths.observed)[0, 1] > 0.9
    )


def test_claims_the_choice_of_learner():
    assert best == "S-learner" and wins.get("S-learner", pd.Series(dtype=int)).sum() >= 9
    assert spread.iloc[0] > spread.iloc[-1] and (by_size[MODELS[1:]].min(axis=1) > by_size[MODELS[0]] + 4).all()


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **The planted effect is large and smooth.** Five points on a base of nineteen, varying cleanly with two
#   inputs. Real mail effects are a fraction of that and far noisier, tests are smaller, and the advantage of
#   any uplift model over a random list shrinks accordingly. That the S-learner wins here says nothing about
#   another business.
# - **One outcome, one window.** An order within six weeks. No order value, no returns, no effect on what the
#   customer does next quarter, no fatigue from being mailed again.
# - **The test mailed half of everyone at random,** which is what makes every estimate here valid and is also
#   expensive. A real programme keeps a small holdout, and intervals widen with it.
# - **No interference.** Each customer's outcome depends only on their own mailer. Households and shared
#   addresses break that.
# - **Model selection on uplift is itself noisy.** The area under the uplift curve could not rank the four
#   learners in one test. Choosing the best of many by it would overstate the winner.
# - **The economics are two numbers.** A fixed margin per order and a fixed cost per mailer.

# %% tags=["export"]
shares = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def at_shares(name: str) -> dict:
    order = np.argsort(-SCORES[name], kind="stable")
    cumulative = np.cumsum(tau_h[order])
    ks = [max(int(sh * len(tau_h)), 1) for sh in shares]
    return {
        "orders": [float(1000 * cumulative[k - 1] / len(tau_h)) for k in ks],
        "profit": [float(1000 * (MARGIN * cumulative[k - 1] - COST * k) / len(tau_h)) for k in ks],
    }


results = {
    "n": int(len(df)),
    "n_hold": int(len(hold)),
    "budget": BUDGET,
    "margin": MARGIN,
    "cost": COST,
    "ate": ate,
    "ate_se": ate_se,
    "true_ate": float(df.tau.mean()),
    "corr_p0_tau": float(np.corrcoef(df.p0, df.tau)[0, 1]),
    "kinds": df.groupby(kinds)
    .agg(share=("tau", lambda v: len(v) / len(df)), unmailed=("p0", "mean"), effect=("tau", "mean"))
    .reset_index(names="kind")
    .to_dict("records"),
    "against_truth": against_truth.reset_index(names="model").to_dict("records"),
    "board": board.reset_index(names="model").to_dict("records"),
    "best": best,
    "gap": [float(gap.mean()), float(np.percentile(gap, 2.5)), float(np.percentile(gap, 97.5))],
    "between": [float(between.mean()), float(np.percentile(between, 2.5)), float(np.percentile(between, 97.5))],
    "tenths": tenths.reset_index().to_dict("records"),
    "who": who.reset_index(names="kind").to_dict("records"),
    "overlap": float(len(np.intersect1d(resp_top, best_top)) / len(resp_top)),
    "effect_on_lists": {
        "response": float(tau_h[resp_top].mean()),
        "uplift": float(tau_h[best_top].mean()),
        "all": float(tau_h.mean()),
    },
    "decide": decide.reset_index(names="rule").to_dict("records"),
    "auto": {
        "effect": auto_effect,
        "se": auto_se,
        "share": float(auto.mean()),
        "cost": float(-(auto_effect * MARGIN - COST) * 1000 * auto.mean()),
    },
    "shares": shares,
    "curves": {
        name: at_shares(name)
        for name in ("Random", "Response model (likely buyers)", best, "Perfect knowledge of the effect")
    },
    "by_size": by_size.reset_index().to_dict("records"),
    "wins": {str(k): {c: int(v) for c, v in row.items()} for k, row in wins.iterrows()},
    "spread": {str(k): float(v) for k, v in spread.items()},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds01_uplift.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | ran in {time.time() - T0:.0f} s"
)
