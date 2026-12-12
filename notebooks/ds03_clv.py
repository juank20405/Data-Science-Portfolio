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
# # Customer lifetime value: who is still a customer, and who is worth winning back
#
# **Question.** Nobody cancels a relationship with a shop; they just stop coming. For 8,000 customers with a
# year of purchase history: which are still active, what will each spend in the next six months, and which
# 10% should receive a win-back offer?
#
# **Why the obvious analysis fails.**
#
# - **"They bought 12 times last year, so 6 times in the next half."** A purchase rate carried forward assumes
#   every customer is still there. The customers with the highest past rates are exactly the ones for whom a
#   long silence is the most alarming, and the rule cannot tell silence from patience.
# - **"No purchase in 90 days = lapsed."** One threshold for a customer who buys weekly and a customer who
#   buys twice a year is wrong for both.
# - **"Send the offer to our best customers."** The best customers by past spend are mostly still active.
#   An offer to them is a discount on purchases they were going to make anyway.
#
# **Approach.**
#
# 1. Simulate a world that is deliberately *not* the model: customers can lapse at any moment (not only
#    after a purchase), there is a holiday peak, and big baskets go with low frequency.
# 2. Write the BG/NBD model: likelihood, probability of being active, expected future purchases. Verify every
#    closed form against brute-force simulation from the model itself.
# 3. Score "is this customer still active?" against the truth, which a simulation knows.
# 4. Forecast six held-out months three ways: rate carried forward, BG/NBD, and gradient boosting.
# 5. Find out why the model is still too high, and repair the two assumptions responsible.
# 6. Add a Gamma-Gamma model for spend and test the independence assumption it rests on.
# 7. Repeat the comparison in 30 simulated worlds.
# 8. Choose the win-back list, and price each way of choosing it.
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
from scipy import optimize, stats
from scipy.special import gammaln, hyp2f1
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore", category=RuntimeWarning)
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · A world that is not the model
#
# Each customer $i$ has a purchase rate $\lambda_i$ per week and, independently, a lifetime $\tau_i$ after
# which they are gone for good. While active they buy as a Poisson process:
#
# $$\lambda_i \sim \text{Gamma}(0.9,\ 7), \qquad \tau_i \mid \mu_i \sim \text{Exponential}(\mu_i), \qquad \mu_i \sim \text{Gamma}(0.8,\ 14)$$
#
# This is the Pareto/NBD process. Three things are added that no standard model includes: purchase rates are
# 50% higher in the six weeks before the end of the year; a customer's typical basket is smaller the more
# often they buy; and order values vary around that typical basket.
#
# Customers make their first purchase during weeks 0 to 26. The model sees everything up to week 52. Weeks 52
# to 78 are held out. Because it is a simulation, we also know who was really still active at week 52.

# %%
CAL, HOLD, SEASON = 52, 26, 0.5


def clock(t: np.ndarray, kappa: float) -> np.ndarray:
    """Cumulative purchase intensity up to week t when weeks 46-52 count (1 + kappa) times."""
    return t + kappa * np.clip(t - 46, 0, 6)


def operational(t: np.ndarray) -> np.ndarray:
    return clock(t, SEASON)


def calendar(w: np.ndarray) -> np.ndarray:
    """Inverse of `operational`."""
    return np.where(w <= 46, w, np.where(w <= 46 + 6 * (1 + SEASON), 46 + (w - 46) / (1 + SEASON), w - 6 * SEASON))


def simulate_world(n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Customers (with the truth about each) and their repeat orders up to week 78."""
    rng = np.random.default_rng(seed)
    lam, mu, start = rng.gamma(0.9, 1 / 7.0, n), rng.gamma(0.8, 1 / 14.0, n), rng.uniform(0, 26, n)
    death = start + rng.exponential(1 / mu)
    end = np.minimum(death, CAL + HOLD)
    counts = rng.poisson(lam * (operational(end) - operational(start)))
    who = np.repeat(np.arange(n), counts)
    when = calendar(rng.uniform(operational(start)[who], operational(end)[who]))
    z = (np.log(lam) - np.log(lam).mean()) / np.log(lam).std()
    basket = np.exp(4.0 + 0.45 * rng.normal(size=n) - 0.15 * z)
    customers = pd.DataFrame(
        {"start": start, "lam": lam, "death": death, "basket": basket, "first_amount": basket * rng.lognormal(0, 0.35, n)}
    )
    orders = pd.DataFrame({"customer": who, "week": when, "amount": basket[who] * rng.lognormal(0, 0.35, len(who))})
    return customers, orders


def rfm(customers: pd.DataFrame, orders: pd.DataFrame, at: float) -> pd.DataFrame:
    """What is known about each customer at week `at`: repeat purchases x, time of the last one t_x, age T, spend."""
    n, o = len(customers), orders[orders.week <= at]
    x = np.bincount(o.customer, minlength=n)
    last = np.zeros(n)
    np.maximum.at(last, o.customer.to_numpy(), o.week.to_numpy() - customers.start.to_numpy()[o.customer])
    spend = customers.first_amount.to_numpy() + np.bincount(o.customer, weights=o.amount, minlength=n)
    return pd.DataFrame(
        {"x": x, "tx": last, "T": at - customers.start.to_numpy(), "spend": spend, "mean_order": spend / (x + 1)}
    )


def future(customers: pd.DataFrame, orders: pd.DataFrame, at: float, weeks: float) -> pd.DataFrame:
    o = orders[(orders.week > at) & (orders.week <= at + weeks)]
    return pd.DataFrame(
        {
            "purchases": np.bincount(o.customer, minlength=len(customers)),
            "revenue": np.bincount(o.customer, weights=o.amount, minlength=len(customers)),
        }
    )


customers, orders = simulate_world(8000, seed=303)
cal, hold = rfm(customers, orders, CAL), future(customers, orders, CAL, HOLD)
alive = (customers.death > CAL).to_numpy()
print(
    f"{len(customers):,} customers | {len(orders):,} repeat orders | no repeat purchase in the first year: {np.mean(cal.x == 0):.1%}"
)
print(
    f"truly still active at week 52: {alive.mean():.1%} | purchases in the held-out 26 weeks: {hold.purchases.sum():,} | revenue ${hold.revenue.sum() / 1e3:,.0f}K"
)
cal.describe().loc[["mean", "50%", "max"]]

# %% [markdown]
# ## 2 · The BG/NBD model
#
# **Why.** The model replaces "is this customer active?" with a probability that depends on the whole history.
# It needs only three numbers per customer: repeat purchases $x$, the time of the last one $t_x$, and the time
# observed $T$. While active a customer buys at rate $\lambda$; after each purchase they lapse with probability
# $p$; across customers $\lambda \sim \text{Gamma}(r, \alpha)$ and $p \sim \text{Beta}(a, b)$. The likelihood of one history is
#
# $$L(r, \alpha, a, b \mid x, t_x, T) = \frac{B(a,\, b + x)}{B(a,\, b)} \frac{\Gamma(r + x)\, \alpha^r}{\Gamma(r)\, (\alpha + T)^{r + x}}
#   + \mathbb 1_{x > 0}\, \frac{B(a + 1,\, b + x - 1)}{B(a,\, b)} \frac{\Gamma(r + x)\, \alpha^r}{\Gamma(r)\, (\alpha + t_x)^{r + x}}$$
#
# The first term is "still active at $T$", the second "lapsed right after the last purchase". Their ratio gives
#
# $$\Pr(\text{active} \mid x, t_x, T) = \Big[1 + \mathbb 1_{x>0}\, \frac{a}{b + x - 1} \Big(\frac{\alpha + T}{\alpha + t_x}\Big)^{r + x}\Big]^{-1}$$
#
# and the expected number of purchases in the next $t$ weeks is
#
# $$\mathbb E[Y(t) \mid x, t_x, T] = \frac{a + b + x - 1}{a - 1}
#   \Big[1 - \Big(\frac{\alpha + T}{\alpha + T + t}\Big)^{r + x} {}_2F_1\Big(r + x,\ b + x;\ a + b + x - 1;\ \frac{t}{\alpha + T + t}\Big)\Big] \Pr(\text{active} \mid x, t_x, T)$$
#
# These are easy to get wrong, so before touching the data every one of them is checked against a brute-force
# simulation of the model with known parameters.


# %%
def bgnbd_nll(theta: np.ndarray, x: np.ndarray, tx: np.ndarray, T: np.ndarray, m: int = 0) -> float:
    """Negative log-likelihood; `theta` holds the logs of (r, alpha, a, b).

    m = 0 is the BG/NBD model. m = 1 is the modified model of section 5, in which a customer can also lapse
    straight after the first purchase."""
    r, alpha, a, b = np.exp(theta)
    common = (
        gammaln(r + x) - gammaln(r) + r * np.log(alpha) + gammaln(a + b) - gammaln(a) - gammaln(b) - gammaln(a + b + x + m)
    )
    active = gammaln(a) + gammaln(b + x + m) - (r + x) * np.log(alpha + T)
    can_lapse = (x + m) > 0
    lapsed = np.where(
        can_lapse, gammaln(a + 1) + gammaln(b + np.maximum(x + m, 1) - 1) - (r + x) * np.log(alpha + tx), -np.inf
    )
    return float(-np.sum(common + np.logaddexp(active, lapsed)))


def fit_bgnbd(x: np.ndarray, tx: np.ndarray, T: np.ndarray, m: int = 0) -> np.ndarray:
    best = optimize.minimize(
        bgnbd_nll, np.log([1.0, 5.0, 1.0, 2.0]), args=(x, tx, T, m), method="L-BFGS-B", bounds=[(-5, 5)] * 4
    )
    return np.exp(best.x)


def p_active(par: np.ndarray, x: np.ndarray, tx: np.ndarray, T: np.ndarray, m: int = 0) -> np.ndarray:
    r, alpha, a, b = par
    return np.where(
        (x + m) > 0, 1 / (1 + a / (b + np.maximum(x + m, 1) - 1) * ((alpha + T) / (alpha + tx)) ** (r + x)), 1.0
    )


def expected_purchases(par: np.ndarray, x: np.ndarray, tx: np.ndarray, T: np.ndarray, t: float, m: int = 0) -> np.ndarray:
    r, alpha, a, b = par
    growth = 1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp2f1(
        r + x, b + x + m, a + b + x + m - 1, t / (alpha + T + t)
    )
    return (a + b + x + m - 1) / (a - 1) * growth * p_active(par, x, tx, T, m)


def simulate_bgnbd(par: np.ndarray, n: int, seed: int, T: float = 52.0, horizon: float = 26.0, m: int = 0) -> pd.DataFrame:
    """Brute-force draw from the model itself. Returns x, t_x, T, purchases in (T, T + horizon] and whether active at T."""
    r, alpha, a, b = par
    rng = np.random.default_rng(seed)
    lam, p = rng.gamma(r, 1 / alpha, n), rng.beta(a, b, n)
    now, x, tx, later, going, active_at_T = (
        np.zeros(n),
        np.zeros(n, int),
        np.zeros(n),
        np.zeros(n, int),
        np.ones(n, bool),
        np.ones(n, bool),
    )
    if m:  # the modified model: a chance to lapse straight after the first purchase
        going = rng.random(n) >= p
        active_at_T = going.copy()
    while going.any():
        now = now + rng.exponential(1 / lam)
        going &= now <= T + horizon
        early = going & (now <= T)
        x[early] += 1
        tx[early] = now[early]
        later[going & (now > T)] += 1
        lapse = going & (rng.random(n) < p)
        active_at_T[lapse & (now <= T)] = False
        going &= ~lapse
    return pd.DataFrame({"x": x, "tx": tx, "T": T, "later": later, "active": active_at_T})


CHECK = np.array([0.8, 6.0, 1.6, 4.0])
toy = simulate_bgnbd(CHECK, 40_000, seed=1)
toy_fit = fit_bgnbd(toy.x.to_numpy(), toy.tx.to_numpy(), toy["T"].to_numpy())
toy["p_active"], toy["expected"] = p_active(CHECK, toy.x, toy.tx, toy["T"]), expected_purchases(
    CHECK, toy.x, toy.tx, toy["T"], 26.0
)
toy_bins = toy.groupby(pd.cut(toy.p_active, [0, 0.2, 0.4, 0.6, 0.8, 0.999, 1.0]), observed=True).agg(customers=("x", "size"), formula_p_active=("p_active", "mean"), simulated_share_active=("active", "mean"),
                                                                                               formula_purchases=("expected", "mean"), simulated_purchases=("later", "mean"))  # fmt: skip
toy1 = simulate_bgnbd(CHECK, 40_000, seed=2, m=1)
toy1_fit = fit_bgnbd(toy1.x.to_numpy(), toy1.tx.to_numpy(), toy1["T"].to_numpy(), m=1)
toy1["p_active"], toy1["expected"] = p_active(CHECK, toy1.x, toy1.tx, toy1["T"], 1), expected_purchases(
    CHECK, toy1.x, toy1.tx, toy1["T"], 26.0, 1
)
toy1_bins = toy1.groupby(pd.cut(toy1.p_active, [0, 0.2, 0.4, 0.6, 0.8, 1.0]), observed=True).agg(customers=("x", "size"), formula_p_active=("p_active", "mean"), simulated_share_active=("active", "mean"),
                                                                                              formula_purchases=("expected", "mean"), simulated_purchases=("later", "mean"))  # fmt: skip
display(
    pd.DataFrame(
        {"used to simulate": CHECK, "recovered, BG/NBD": toy_fit, "recovered, modified model (section 5)": toy1_fit},
        index=["r", "alpha", "a", "b"],
    ).T,
    toy_bins,
)

# %% [markdown]
# > **Insight.** Fitted to 40,000 customers drawn from the model itself, maximum likelihood returns the four
# > parameters to within 4%, and both closed forms agree with brute-force counts in every band of the table.
# > The algebra is right. Whatever goes wrong from here on is the model meeting a world it does not describe.

# %%
x, tx, T = cal.x.to_numpy(), cal.tx.to_numpy(), cal["T"].to_numpy()
par = fit_bgnbd(x, tx, T)
cal["p_active"], cal["bgnbd"] = p_active(par, x, tx, T), expected_purchases(par, x, tx, T, HOLD)
cal["carried_forward"] = x / T * HOLD
print("BG/NBD fitted to the first year: " + ", ".join(f"{k} = {v:.2f}" for k, v in zip(["r", "alpha", "a", "b"], par)))
print(
    f"implied: mean purchase rate {par[0] / par[1]:.3f} per week (world: {customers.lam.mean():.3f}) | mean chance of lapsing after a purchase {par[2] / (par[2] + par[3]):.1%}"
)

# %% [markdown]
# ## 3 · Is this customer still active?
#
# **Why.** This is the question the business actually asks, and a simulation is the only place it can be
# marked. The model's probability is compared with two rules in common use: "no purchase in 13 weeks means
# lapsed", and the raw number of weeks since the last purchase.

# %%
silence = (T - tx)[x > 0]
truth_repeat, p_repeat = alive[x > 0], cal.p_active.to_numpy()[x > 0]
active_score = pd.DataFrame({
    "BG/NBD probability": {"auc": roc_auc_score(truth_repeat, p_repeat), "brier": brier_score_loss(truth_repeat, p_repeat), "accuracy_at_0.5": np.mean((p_repeat > 0.5) == truth_repeat)},
    "weeks since last purchase": {"auc": roc_auc_score(truth_repeat, -silence), "brier": np.nan, "accuracy_at_0.5": np.nan},
    "rule: silent 13+ weeks = lapsed": {"auc": roc_auc_score(truth_repeat, (silence < 13).astype(float)), "brier": brier_score_loss(truth_repeat, (silence < 13).astype(float)), "accuracy_at_0.5": np.mean((silence < 13) == truth_repeat)},
}).T  # fmt: skip
reliability = (
    pd.DataFrame({"p": p_repeat, "active": truth_repeat})
    .groupby(pd.cut(p_repeat, np.linspace(0, 1, 11)), observed=True)
    .agg(customers=("p", "size"), predicted=("p", "mean"), truly_active=("active", "mean"))
)
freq = pd.cut(x[x > 0], [0, 2, 5, 10, 1000], labels=["1-2 purchases", "3-5", "6-10", "over 10"])
rule_by_freq = pd.DataFrame({"silent13": silence >= 13, "active": truth_repeat, "p": p_repeat}).groupby(freq, observed=True).apply(
    lambda g: pd.Series({"customers": len(g), "silent 13+ weeks": g.silent13.mean(), "of those, truly active": g.active[g.silent13].mean(), "model's probability for them": g.p[g.silent13].mean()}))  # fmt: skip
print(
    f"customers with no repeat purchase: model says {cal.p_active[x == 0].mean():.0%} active by construction; truth {alive[x == 0].mean():.1%}"
)
display(active_score, rule_by_freq)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))
ax1.plot([0, 1], [0, 1], color=INK, lw=0.8, ls=":")
ax1.plot(reliability.predicted, reliability.truly_active, marker="o")
ax1.set(
    xlabel="model's probability of being active",
    ylabel="share truly active",
    title="Calibration against the truth (repeat buyers)",
)
weeks = np.arange(0, 40)
for j, k in enumerate((2, 6, 15)):
    ax2.plot(
        weeks,
        p_active(par, np.full(40, k), 45.0 - weeks, np.full(40, 45.0)),
        color=f"C{j}",
        label=f"{k} purchases in 45 weeks",
    )
ax2.axvline(13, color=INK, lw=0.8, ls=":")
ax2.set(
    xlabel="weeks since the last purchase",
    ylabel="probability still active",
    title="The same silence means different things",
)
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Among customers who have bought more than once, the model's probability separates active
# > from lapsed with an AUC of 0.93, against 0.84 for the 13-week rule. At a single cut-off the rule is just as
# > accurate (84% against 84%); what it cannot do is rank customers or say how sure it is.
# >
# > The ranking is better than the probability itself. The left-hand chart bends below the diagonal:
# > customers the model puts at 40% to 50% are active 24% of the time. It is too optimistic in the middle of
# > the range, for reasons section 5 identifies.
# >
# > Its errors are also not spread evenly. Of occasional buyers (one or two repeat purchases) who have been
# > silent for 13 weeks, 19% are in fact still active. Of frequent buyers with the same silence, about 5% are.
# > The right-hand chart is the model saying the same thing: the more often someone used to buy, the faster a
# > silence becomes bad news.
# >
# > One line of output matters more than the table. 39% of customers never bought a second time. BG/NBD
# > calls every one of them "certainly active". 16% are. Section 5 comes back to this.

# %% [markdown]
# ## 4 · Six held-out months
#
# **Why.** A model that describes the past is not yet useful. Three forecasts of each customer's purchases in
# weeks 52 to 78 are compared with what happened.
#
# - **Rate carried forward:** $x / T \times 26$.
# - **BG/NBD:** the conditional expectation of section 2.
# - **Gradient boosting:** a Poisson regression tree ensemble. It needs outcomes to learn from, so it is
#   trained on what was known at week 26 to predict weeks 26 to 52, then applied at week 52. That is the price
#   of a supervised model: half the history becomes the label.

# %%
FEATURES = ["x", "tx", "T", "rate", "silence"]
features = lambda d: d.assign(rate=d.x / d["T"], silence=d["T"] - d.tx)[FEATURES]
early = rfm(customers, orders, 26.0)
gbm = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.05, max_depth=3, random_state=0).fit(
    features(early), future(customers, orders, 26.0, 26.0).purchases
)
cal["gbm"] = gbm.predict(features(cal))
FORECASTS = {
    "carried_forward": "Rate carried forward",
    "bgnbd": "BG/NBD",
    "gbm": "Gradient boosting (trained on weeks 0-52)",
}
actual = hold.purchases.to_numpy()


def top_decile_share(score: np.ndarray, outcome: np.ndarray) -> float:
    top = np.argsort(-score, kind="stable")[: len(score) // 10]
    return float(outcome[top].sum() / outcome.sum())


holdout = pd.DataFrame({name: {"total_forecast": cal[c].sum(), "total_error_pct": 100 * (cal[c].sum() / actual.sum() - 1), "mean_abs_error": np.mean(np.abs(cal[c] - actual)),
                               "rmse": np.sqrt(np.mean((cal[c] - actual) ** 2)), "rank_correlation": stats.spearmanr(cal[c], actual)[0],
                               "purchases_in_top_decile": top_decile_share(cal[c].to_numpy(), actual)} for c, name in FORECASTS.items()}).T  # fmt: skip
bucket = pd.cut(x, [-1, 0, 1, 2, 4, 7, 12, 1000], labels=["0", "1", "2", "3-4", "5-7", "8-12", "over 12"])
by_x = cal.assign(actual=actual).groupby(bucket, observed=True).agg(customers=("x", "size"), truly_active=("x", lambda s: alive[s.index].mean()), actual=("actual", "mean"),
                                                                    carried_forward=("carried_forward", "mean"), bgnbd=("bgnbd", "mean"), gbm=("gbm", "mean"))  # fmt: skip
by_x.index.name = "repeat purchases in year 1"
print(f"actual purchases in the 26 held-out weeks: {actual.sum():,}")
display(holdout, by_x)

# %%
weeks26 = np.arange(1, HOLD + 1)
track = pd.DataFrame({"week": CAL + weeks26, "actual": [np.sum((orders.week > CAL) & (orders.week <= CAL + w)) for w in weeks26],
                      "bgnbd": [expected_purchases(par, x, tx, T, float(w)).sum() for w in weeks26], "carried_forward": (x / T).sum() * weeks26})  # fmt: skip
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))
ax1.plot(track.week, track.actual, color=INK, lw=2, label="actual")
ax1.plot(track.week, track.bgnbd, label="BG/NBD")
ax1.plot(track.week, track.carried_forward, color="C1", label="rate carried forward")
ax1.set(xlabel="week", ylabel="cumulative purchases since week 52", title="Held-out purchases, all customers")
ax1.legend(frameon=False, fontsize=8)
pos = np.arange(len(by_x))
ax2.bar(pos - 0.27, by_x.actual, 0.27, color="C5", label="actual")
ax2.bar(pos, by_x.bgnbd, 0.27, color="C0", label="BG/NBD")
ax2.bar(pos + 0.27, by_x.carried_forward, 0.27, color="C1", label="rate carried forward")
ax2.set(
    xticks=pos,
    xticklabels=by_x.index,
    xlabel="repeat purchases in year 1",
    ylabel="purchases per customer, weeks 52-78",
    title="By past frequency",
)
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Carrying each customer's rate forward predicts 93% more purchases than arrive. Gradient
# > boosting is 62% too high: it had to learn from weeks 26 to 52, when customers were younger and the year-end
# > peak was in the label. BG/NBD is 26% too high and has the lowest error per customer (0.89 purchases against
# > 1.37).
# >
# > For *ranking* customers the three are close: the top tenth by any of them contains 54% to 59% of the
# > purchases. For *planning* a number, none is usable yet. A forecast that is 26% high is not a finished model.

# %% [markdown]
# ## 5 · Repairing the model
#
# **Why.** BG/NBD is far better than carrying rates forward and still too high. Before using it, find out why.
# Two of its assumptions are visibly broken in this data, and both can be repaired without leaving the family.
#
# - **One-time buyers.** BG/NBD lets a customer lapse only after a repeat purchase, so someone who bought
#   once and vanished is "certainly active" forever. The modified model (MBG/NBD) gives every customer a
#   chance to lapse straight after the first purchase as well. In the formulas of section 2 this replaces
#   $b + x$ by $b + x + 1$ and removes the indicator.
# - **The holiday peak.** The year ends with six busy weeks, which makes every customer look more active and
#   more recently seen than they are. If purchases run on a clock in which those weeks count $(1 + \kappa)$
#   times, the model applies unchanged on that clock. The likelihood gains a Jacobian term, $\log(1 + \kappa)$
#   for each order placed in the peak, and $\kappa$ is estimated with the other four parameters.

# %%
excess = (
    cal.assign(actual=actual)
    .groupby(bucket, observed=True)
    .apply(
        lambda g: pd.Series(
            {
                "customers": len(g),
                "actual": g.actual.sum(),
                "bgnbd": g.bgnbd.sum(),
                "excess": g.bgnbd.sum() - g.actual.sum(),
            }
        )
    )
)
excess["share_of_excess"] = excess.excess / excess.excess.sum()
start_week = customers.start.to_numpy()
N_PEAK = int(((orders.week > 46) & (orders.week <= CAL)).sum())  # repeat orders placed in the peak weeks


def on_clock(kappa: float, at: float = CAL) -> tuple[np.ndarray, np.ndarray]:
    """Each customer's t_x and T measured on the seasonal clock."""
    return clock(start_week + tx, kappa) - clock(start_week, kappa), clock(np.full(len(tx), at), kappa) - clock(
        start_week, kappa
    )


def fit_seasonal(m: int = 1) -> tuple[np.ndarray, float]:
    """MBG/NBD on a clock whose peak weeks count (1 + kappa) times; kappa is estimated jointly."""

    def objective(theta: np.ndarray) -> float:
        kappa = np.expm1(theta[4])
        return bgnbd_nll(theta[:4], x, *on_clock(kappa), m) - N_PEAK * theta[4]

    best = optimize.minimize(
        objective, np.r_[np.log([1.0, 5.0, 1.0, 2.0]), 0.2], method="L-BFGS-B", bounds=[(-5, 5)] * 4 + [(0.0, 1.5)]
    )
    return np.exp(best.x[:4]), float(np.expm1(best.x[4]))


par_m = fit_bgnbd(x, tx, T, m=1)
par_s, kappa_hat = fit_seasonal()
tx_s, T_s = on_clock(kappa_hat)
cal["mbg"], cal["p_active_mbg"] = expected_purchases(par_m, x, tx, T, HOLD, 1), p_active(par_m, x, tx, T, 1)
cal["seasonal"], cal["p_active_seasonal"] = expected_purchases(par_s, x, tx_s, T_s, HOLD, 1), p_active(
    par_s, x, tx_s, T_s, 1
)
MODELS = {
    "carried_forward": "Rate carried forward",
    "gbm": "Gradient boosting",
    "bgnbd": "BG/NBD",
    "mbg": "Modified: lapse possible from day one",
    "seasonal": "Modified, on the seasonal clock",
}
repairs = pd.DataFrame({name: {"total_error_pct": 100 * (cal[c].sum() / actual.sum() - 1), "error_one_time_buyers_pct": 100 * (cal[c][x == 0].sum() / actual[x == 0].sum() - 1),
                               "error_8plus_purchases_pct": 100 * (cal[c][x >= 8].sum() / actual[x >= 8].sum() - 1), "mean_abs_error": np.mean(np.abs(cal[c] - actual)),
                               "purchases_in_top_decile": top_decile_share(cal[c].to_numpy(), actual)} for c, name in MODELS.items()}).T  # fmt: skip
active_all = pd.DataFrame({name: {"auc_all_customers": roc_auc_score(alive, cal[c]), "brier_all_customers": brier_score_loss(alive, cal[c]), "mean_probability": cal[c].mean()}
                           for c, name in (("p_active", "BG/NBD"), ("p_active_mbg", "Modified: lapse possible from day one"), ("p_active_seasonal", "Modified, on the seasonal clock"))}).T  # fmt: skip
active_all.loc["truth"] = [np.nan, np.nan, alive.mean()]
print(
    f"estimated peak multiplier: {1 + kappa_hat:.2f} (the world uses {1 + SEASON:.2f}) | modified model: "
    + ", ".join(f"{k} = {v:.2f}" for k, v in zip(["r", "alpha", "a", "b"], par_s))
)
p_repaired = cal.p_active_seasonal.to_numpy()[x > 0]
reliability_repaired = pd.DataFrame({"p": p_repaired, "active": truth_repeat}).groupby(pd.cut(p_repaired, np.linspace(0, 1, 11)), observed=True).agg(
    customers=("p", "size"), predicted=("p", "mean"), truly_active=("active", "mean"))  # fmt: skip
gap = lambda r: float(np.average(np.abs(r.predicted - r.truly_active), weights=r.customers))
calibration = pd.DataFrame({"BG/NBD": {"mean_gap_repeat_buyers": gap(reliability), "auc_repeat_buyers": roc_auc_score(truth_repeat, p_repeat), "brier_repeat_buyers": brier_score_loss(truth_repeat, p_repeat)},
                            "Modified, on the seasonal clock": {"mean_gap_repeat_buyers": gap(reliability_repaired), "auc_repeat_buyers": roc_auc_score(truth_repeat, p_repaired),
                                                                "brier_repeat_buyers": brier_score_loss(truth_repeat, p_repaired)}}).T  # fmt: skip
display(
    excess.round(2),
    repairs,
    active_all,
    calibration,
    pd.DataFrame(
        {
            "predicted, BG/NBD": reliability.predicted,
            "truly active": reliability.truly_active,
            "predicted, repaired": reliability_repaired.predicted,
            "truly active ": reliability_repaired.truly_active,
        }
    ).round(2),
)

# %% [markdown]
# > **Insight.** The excess is in two places. One-time buyers account for 22% of it and customers with eight or
# > more purchases for 51%, the group whose year-end burst the model read as a permanent rate.
# >
# > Letting customers lapse from day one takes the total error from +26% to +20%, and fixes "who is active":
# > over all customers the AUC goes from 0.51 to 0.88 and the mean probability from 72% to 34%, against a truth
# > of 36%. Putting the model on the seasonal clock takes the error to +2%. The peak multiplier is estimated
# > from purchase histories alone at 1.52; the world uses 1.50.
# >
# > On repeat buyers the calibration gap of section 3 falls from 0.086 to 0.055, and the repaired model now
# > errs slightly the other way: customers it puts at 40% to 50% are active 51% of the time.
# >
# > Neither repair needed a different kind of model. Both came from asking where the error was before asking
# > what to replace.

# %% [markdown]
# ## 6 · What an order is worth: the Gamma-Gamma model
#
# **Why.** A customer with one \$300 order has not shown that their orders average \$300. The Gamma-Gamma model
# treats each order as a draw around the customer's own mean, and customers' means as draws from a population.
# With $k$ orders averaging $\bar m$, the expected value of the customer's true mean is a weighted average of
# their own experience and everyone's:
#
# $$\mathbb E[M \mid \bar m, k] = \frac{(\gamma + k \bar m)\, p}{p k + q - 1}
#   = w_k\, \bar m + (1 - w_k)\, \frac{\gamma p}{q - 1}, \qquad w_k = \frac{p k}{p k + q - 1}$$
#
# The model assumes that how much a customer spends per order is unrelated to how often they buy. In this
# world that is false by construction, so the assumption is tested rather than taken.


# %%
def gg_nll(theta: np.ndarray, k: np.ndarray, m: np.ndarray) -> float:
    p, q, g = np.exp(theta)
    return float(
        -np.sum(
            gammaln(p * k + q)
            - gammaln(p * k)
            - gammaln(q)
            + q * np.log(g)
            + (p * k - 1) * np.log(m)
            + p * k * np.log(k)
            - (p * k + q) * np.log(g + m * k)
        )
    )


def fit_gg(k: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.exp(
        optimize.minimize(gg_nll, np.log([5.0, 3.0, 20.0]), args=(k, m), method="L-BFGS-B", bounds=[(-3, 8)] * 3).x
    )


def expected_order_value(gg: np.ndarray, k: np.ndarray, m: np.ndarray) -> np.ndarray:
    p, q, g = gg
    return (g + k * m) * p / (p * k + q - 1)


k_orders, mean_order = (cal.x + 1).to_numpy(), cal.mean_order.to_numpy()
gg = fit_gg(k_orders, mean_order)
cal["order_value"] = expected_order_value(gg, k_orders, mean_order)
cal["clv"], cal["clv_naive"] = cal.seasonal * cal.order_value, cal.carried_forward * cal.mean_order
basket_check = pd.DataFrame({"observed mean order": cal.mean_order, "Gamma-Gamma estimate": cal.order_value, "true typical basket": customers.basket * np.exp(0.35**2 / 2)}).groupby(
    pd.cut(k_orders, [0, 1, 2, 4, 8, 1000], labels=["1 order", "2", "3-4", "5-8", "9 or more"]), observed=True).agg(["mean", "std"])  # fmt: skip
err = lambda col: np.sqrt(np.mean((cal[col] - customers.basket * np.exp(0.35**2 / 2)) ** 2))
independence = stats.spearmanr(cal.x[cal.x > 0], cal.mean_order[cal.x > 0])
revenue = hold.revenue.to_numpy()
capture = pd.Series({"past spend": top_decile_share(cal.spend.to_numpy(), revenue), "rate carried forward x mean order": top_decile_share(cal.clv_naive.to_numpy(), revenue),
                     "repaired model x Gamma-Gamma": top_decile_share(cal.clv.to_numpy(), revenue), "gradient boosting x Gamma-Gamma": top_decile_share((cal.gbm * cal.order_value).to_numpy(), revenue),
                     "perfect foresight": top_decile_share(revenue, revenue)})  # fmt: skip
print(
    "Gamma-Gamma: "
    + ", ".join(f"{n} = {v:.2f}" for n, v in zip("pqg", gg))
    + f" | population mean order ${gg[2] * gg[0] / (gg[1] - 1):.0f} | weight on own history after 1 / 5 orders: {gg[0] / (gg[0] + gg[1] - 1):.0%} / {5 * gg[0] / (5 * gg[0] + gg[1] - 1):.0%}"
)
print(
    f"RMSE against the true typical basket: observed mean ${err('mean_order'):.1f}, Gamma-Gamma ${err('order_value'):.1f} | rank correlation of frequency and mean order: {independence[0]:+.3f} (p = {independence[1]:.1e})"
)
print(
    f"revenue forecast for weeks 52-78: repaired model x Gamma-Gamma ${cal.clv.sum() / 1e3:,.0f}K, carried forward ${cal.clv_naive.sum() / 1e3:,.0f}K, actual ${revenue.sum() / 1e3:,.0f}K"
)
display(basket_check.round(1), capture.to_frame("share of held-out revenue from the top 10% of customers").T)

# %% [markdown]
# > **Insight.** After one order the estimate puts 72% of its weight on the customer's own order and 28% on the
# > population; after five orders, 93%. That shrinkage cuts the error against each customer's true typical
# > basket from \$20.9 to \$17.5.
# >
# > The independence assumption fails, as built: frequent buyers have smaller baskets (rank correlation -0.09,
# > p below 1e-9). The table shows it is too weak to matter here: within each band of order count the model's
# > average matches the truth to within \$2.
# >
# > Purchases times order value gives a revenue forecast of \$496K for the held-out half-year against \$481K
# > actual. Carrying rates forward gives \$928K. The top tenth of customers by model value go on to produce
# > 60% of revenue, against 55% for the top tenth by past spend and 76% with perfect foresight.

# %% [markdown]
# ## 7 · Thirty worlds
#
# **Why.** One simulated company is one draw. The comparison of section 4 is repeated on 30 companies of 3,000
# customers each, with the same process and new customers every time.


# %%
def world_study(seed: int, n: int = 3000) -> dict:
    c, o = simulate_world(n, seed)
    d, h = rfm(c, o, CAL), future(c, o, CAL, HOLD)
    wx, wtx, wT, ws, y = d.x.to_numpy(), d.tx.to_numpy(), d["T"].to_numpy(), c.start.to_numpy(), h.purchases.to_numpy()
    plain = fit_bgnbd(wx, wtx, wT)
    peak = int(((o.week > 46) & (o.week <= CAL)).sum())

    def objective(theta: np.ndarray) -> float:
        k = np.expm1(theta[4])
        return (
            bgnbd_nll(theta[:4], wx, clock(ws + wtx, k) - clock(ws, k), clock(np.full(n, CAL), k) - clock(ws, k), 1)
            - peak * theta[4]
        )

    best = optimize.minimize(
        objective, np.r_[np.log([1.0, 5.0, 1.0, 2.0]), 0.2], method="L-BFGS-B", bounds=[(-5, 5)] * 4 + [(0.0, 1.5)]
    ).x
    k = np.expm1(best[4])
    repaired = expected_purchases(
        np.exp(best[:4]), wx, clock(ws + wtx, k) - clock(ws, k), clock(np.full(n, CAL), k) - clock(ws, k), HOLD, 1
    )
    model, naive = expected_purchases(plain, wx, wtx, wT, HOLD), wx / wT * HOLD
    return {"seed": seed, "carried_error_pct": 100 * (naive.sum() / y.sum() - 1), "bgnbd_error_pct": 100 * (model.sum() / y.sum() - 1), "repaired_error_pct": 100 * (repaired.sum() / y.sum() - 1),
            "carried_mae": np.mean(np.abs(naive - y)), "bgnbd_mae": np.mean(np.abs(model - y)), "repaired_mae": np.mean(np.abs(repaired - y)), "peak_multiplier": 1 + k}  # fmt: skip


worlds = pd.DataFrame([world_study(s) for s in range(1000, 1030)])
worlds.drop(columns="seed").describe().loc[["mean", "std", "min", "max"]]

# %% [markdown]
# > **Insight.** The single-company result holds across thirty: rates carried forward are 97% too high on
# > average, BG/NBD 25%, the repaired model 2%, with a range of -4% to +11%. The peak multiplier is recovered at
# > 1.50 with a standard deviation of 0.06. The 25% is a bias, not bad luck: its standard deviation is under 4.

# %% [markdown]
# ## 8 · The decision: who gets the win-back offer
#
# **Why.** There is budget for 800 offers, one customer in ten. An offer is a \$10 voucher and costs \$2 to
# send. It can do two things. Sent to a customer who has lapsed, it brings them back with some probability
# $\rho$, and they then spend at their old rate at a 40% margin. Sent to a customer who is still active, it is
# redeemed on a purchase they were about to make anyway, and is pure cost.
#
# $$\text{value of an offer to } i = \underbrace{(1 - P_i)\, \rho\, (0.4\, V_i - 10)}_{\text{lapsed: may come back}} \;-\; \underbrace{P_i \cdot 10 \cdot \big(1 - e^{-8 \lambda_i}\big)}_{\text{active: redeems within 8 weeks}} \;-\; 2$$
#
# $P_i$ is the probability of being active and $V_i$ the 26-week revenue of the customer if active. The model
# supplies estimates of all three terms. The response rate $\rho$ is not something this data can reveal: it is
# set to 15% and varied. Each list is then scored with the truth the simulation holds.

# %%
RHO, MARGIN, VOUCHER, SEND, BUDGET = 0.15, 0.40, 10.0, 2.0, 800
r_, alpha_, a_, b_ = par_s
P_ACTIVE = cal.p_active_seasonal.to_numpy()
rate_if_active = (r_ + x) / (alpha_ + T_s)  # posterior mean purchase rate of a customer who is still active
value_if_active = rate_if_active * HOLD * cal.order_value.to_numpy()


def offer_value(p_act: np.ndarray, value: np.ndarray, rate: np.ndarray, rho: float = RHO) -> np.ndarray:
    return (1 - p_act) * rho * (MARGIN * value - VOUCHER) - p_act * VOUCHER * (1 - np.exp(-8 * rate)) - SEND


true_value = offer_value(
    alive.astype(float),
    (customers.lam * HOLD * customers.basket * np.exp(0.35**2 / 2)).to_numpy(),
    customers.lam.to_numpy(),
)
score_model = offer_value(P_ACTIVE, value_if_active, rate_if_active)
quiet = (T - tx) >= 13
RULES = {
    "Best customers by past spend": cal.spend.to_numpy(),
    "Silent 13+ weeks, by past spend": np.where(quiet & (x > 0), cal.spend.to_numpy(), -1.0),
    "Lowest probability of being active": 1 - P_ACTIVE,
    "Model: expected value of the offer": score_model,
    "Perfect knowledge": true_value,
}  # fmt: skip


def evaluate_list(score: np.ndarray, size: int = BUDGET, rho: float = RHO) -> dict:
    chosen = np.argsort(-score, kind="stable")[:size]
    gain = offer_value(
        alive.astype(float),
        (customers.lam * HOLD * customers.basket * np.exp(0.35**2 / 2)).to_numpy(),
        customers.lam.to_numpy(),
        rho,
    )[chosen]
    return {
        "truly_lapsed": 1 - alive[chosen].mean(),
        "mean_value_if_active": value_if_active[chosen].mean(),
        "net_value": gain.sum(),
        "net_per_offer": gain.mean(),
    }


winback = pd.DataFrame({name: evaluate_list(score) for name, score in RULES.items()}).T
winback.loc["Random 800"] = {
    "truly_lapsed": 1 - alive.mean(),
    "mean_value_if_active": value_if_active.mean(),
    "net_value": true_value.mean() * BUDGET,
    "net_per_offer": true_value.mean(),
}
SIZES = [200, 400, 800, 1200, 1600, 2400, 3200]
by_size = pd.DataFrame(
    {name: [evaluate_list(score, size)["net_value"] for size in SIZES] for name, score in RULES.items()}, index=SIZES
)
by_rho = pd.DataFrame({name: [evaluate_list(offer_value(P_ACTIVE, value_if_active, rate_if_active, rho) if name.startswith("Model") else score, BUDGET, rho)["net_value"] for rho in (0.05, 0.10, 0.15, 0.25)]
                       for name, score in RULES.items() if name != "Perfect knowledge"}, index=["5%", "10%", "15%", "25%"])  # fmt: skip
by_rho.index.name = "response rate of lapsed customers"
display(winback, by_rho.round(0))

# %% [markdown]
# > **Decision.**
# >
# > 1. **Do not send the win-back offer to the best customers.** Three quarters of them are still active. The
# >    list earns \$1.6K, less than 800 customers picked at random (\$2.2K), and it loses money if fewer than
# >    about one lapsed customer in eight responds.
# > 2. **Send it by expected value.** Ranking by the formula above earns \$15.9K, ten times as much, and 85% of
# >    the list has truly lapsed. That is 61% of what perfect knowledge would earn.
# > 3. **If the model cannot be deployed, use "silent 13 weeks, by past spend".** It earns \$14.2K, 89% of the
# >    model's value, with one line of SQL. The expensive mistake is the choice of population, not the lack of a
# >    model.
# > 4. **Measure the response rate.** The ranking of the lists is the same at 5%, 10%, 15% and 25%, but the size
# >    of the prize is not, and only a randomised holdout inside the campaign can estimate it.
# > 5. **Plan revenue on the repaired model:** \$496K for the next half-year, not \$928K.

# %% [markdown]
# ## 9 · Tests


# %%
def test_maximum_likelihood_recovers_the_parameters_used_to_simulate():
    assert np.allclose(toy_fit, CHECK, rtol=0.12)


def test_probability_active_formula_matches_brute_force():
    assert np.allclose(toy_bins.formula_p_active, toy_bins.simulated_share_active, atol=0.02)


def test_expected_purchases_formula_matches_brute_force():
    assert np.allclose(toy_bins.formula_purchases, toy_bins.simulated_purchases, rtol=0.06, atol=0.02)
    assert toy.expected.sum() == pytest.approx(toy.later.sum(), rel=0.02)


def test_modified_model_formulas_match_brute_force():
    assert np.allclose(toy1_fit, CHECK, rtol=0.15)
    assert np.allclose(toy1_bins.formula_p_active, toy1_bins.simulated_share_active, atol=0.02)
    assert np.allclose(toy1_bins.formula_purchases, toy1_bins.simulated_purchases, rtol=0.07, atol=0.02)
    assert toy1.expected.sum() == pytest.approx(toy1.later.sum(), rel=0.03) and toy1.active[toy1.x == 0].mean() < 0.9


def test_seasonal_clock_reduces_to_calendar_time_without_a_peak():
    a, b = on_clock(0.0)
    assert np.allclose(a, tx) and np.allclose(b, T)
    a, b = on_clock(0.5)
    assert (b >= T).all() and (a >= tx - 1e-12).all() and (a <= b + 1e-9).all()


def test_expected_purchases_grows_with_the_horizon_and_starts_at_zero():
    e = [expected_purchases(par, x, tx, T, t).sum() for t in (1e-9, 13.0, 26.0, 52.0)]
    assert e[0] == pytest.approx(0, abs=1e-3) and e[1] < e[2] < e[3] and e[2] < 2 * e[1]


def test_likelihood_is_maximised_at_the_fit():
    best = bgnbd_nll(np.log(par), x, tx, T)
    rng = np.random.default_rng(0)
    assert all(bgnbd_nll(np.log(par) + rng.normal(0, 0.05, 4), x, tx, T) >= best - 1e-6 for _ in range(30))


def test_probability_active_behaves():
    p = p_active(par, np.array([5, 5, 5, 0]), np.array([40.0, 20.0, 5.0, 0.0]), np.full(4, 45.0))
    assert p[0] > p[1] > p[2] and p[3] == 1.0 and (cal.p_active.between(0, 1)).all()
    many, few = p_active(par, np.array([15, 2]), np.array([30.0, 30.0]), np.full(2, 45.0))
    assert many < few  # the same silence is worse news for a frequent buyer


def test_rfm_summary_is_consistent_with_the_orders():
    assert (
        cal.x.sum() + hold.purchases.sum() == len(orders)
        and (cal.tx <= cal["T"] + 1e-9).all()
        and (cal.tx[cal.x == 0] == 0).all()
    )
    assert early.x.sum() == (orders.week <= 26).sum() and (cal.x >= early.x).all()


def test_seasonal_clock_is_invertible():
    t = np.linspace(0, 78, 500)
    assert np.allclose(calendar(operational(t)), t) and operational(52.0) - operational(46.0) == pytest.approx(
        6 * (1 + SEASON)
    )


def test_gamma_gamma_recovers_its_parameters_and_shrinks():
    rng = np.random.default_rng(4)
    nu = rng.gamma(4.0, 1 / 30.0, 20_000)
    k = rng.integers(1, 12, 20_000)
    m = rng.gamma(6.0 * k, 1 / (nu * k))
    assert np.allclose(fit_gg(k, m), [6.0, 4.0, 30.0], rtol=0.12)
    one, many = expected_order_value(gg, np.array([1, 20]), np.array([300.0, 300.0]))
    assert one < many < 300


def test_top_decile_share_bounds():
    y = np.arange(100.0)
    assert top_decile_share(y, y) == pytest.approx(y[-10:].sum() / y.sum()) and top_decile_share(-y, y) == pytest.approx(
        y[:10].sum() / y.sum()
    )


def test_offer_value_signs():
    lapsed_big, active_frequent = offer_value(np.array([0.0, 1.0]), np.array([500.0, 500.0]), np.array([0.5, 0.5]))
    assert lapsed_big > 0 > active_frequent and offer_value(np.array([0.0]), np.array([20.0]), np.array([0.1]))[0] < 0


def test_forecast_errors_and_repairs():
    e = repairs.total_error_pct
    assert e["Rate carried forward"] > 60 and e["Gradient boosting"] > 30 and 15 < e["BG/NBD"] < 40
    assert e["Modified: lapse possible from day one"] < e["BG/NBD"] and abs(e["Modified, on the seasonal clock"]) < 8
    assert (
        repairs.mean_abs_error["Modified, on the seasonal clock"]
        < repairs.mean_abs_error["BG/NBD"]
        < repairs.mean_abs_error["Rate carried forward"]
    )
    assert (
        excess.share_of_excess.iloc[0] > 0.15
        and excess.share_of_excess.iloc[-2:].sum() > 0.4
        and abs(kappa_hat - SEASON) < 0.15
    )


def test_who_is_active():
    assert active_score.auc["BG/NBD probability"] > active_score.auc["rule: silent 13+ weeks = lapsed"] + 0.05
    assert (
        active_all.auc_all_customers["BG/NBD"] < 0.6
        and active_all.auc_all_customers["Modified: lapse possible from day one"] > 0.85
    )
    assert alive[x == 0].mean() < 0.25 and np.mean(x == 0) > 0.3
    assert rule_by_freq["of those, truly active"].iloc[0] > 2 * rule_by_freq["of those, truly active"].iloc[2:].max()


def test_calibration_of_the_probability_of_being_active():
    assert (reliability.predicted - reliability.truly_active).iloc[3:6].min() > 0.1  # BG/NBD is optimistic in the middle
    assert (
        calibration.mean_gap_repeat_buyers["Modified, on the seasonal clock"] < calibration.mean_gap_repeat_buyers["BG/NBD"]
    )
    assert calibration.brier_repeat_buyers["Modified, on the seasonal clock"] < calibration.brier_repeat_buyers["BG/NBD"]


def test_spend_model_claims():
    assert err("order_value") < err("mean_order") and -0.2 < independence[0] < -0.03
    assert capture["past spend"] < capture["repaired model x Gamma-Gamma"] < capture["perfect foresight"]
    assert abs(cal.clv.sum() / revenue.sum() - 1) < 0.1 < cal.clv_naive.sum() / revenue.sum() - 1


def test_thirty_worlds():
    m = worlds.mean(numeric_only=True)
    assert (
        m.carried_error_pct > 80
        and m.bgnbd_error_pct > 15
        and abs(m.repaired_error_pct) < 6
        and abs(m.peak_multiplier - 1 - SEASON) < 0.05
    )
    assert worlds.bgnbd_error_pct.std() < 6 and (worlds.repaired_mae < worlds.bgnbd_mae).all()


def test_winback_lists():
    net = winback.net_value
    assert (
        net["Model: expected value of the offer"]
        > net["Silent 13+ weeks, by past spend"]
        > 5 * net["Best customers by past spend"]
    )
    assert (
        net["Best customers by past spend"] < 1.5 * net["Random 800"]
        and 0.5 < net["Model: expected value of the offer"] / net["Perfect knowledge"] < 1
    )
    assert (
        by_rho["Best customers by past spend"]["10%"] < 0
        and (by_rho["Model: expected value of the offer"] >= by_rho["Silent 13+ weeks, by past spend"]).all()
    )
    assert (
        winback.truly_lapsed["Best customers by past spend"]
        < 0.35
        < 0.8
        < winback.truly_lapsed["Model: expected value of the offer"]
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 10 · Limitations
#
# - **The repairs were found with the truth in hand.** Section 5 could compare forecasts with outcomes because
#   26 weeks were held out. In production that comparison has to be rerun every period, and the seasonal clock
#   needs more than one year of data to tell a peak from a trend.
# - **The response rate is assumed, and so is its uniformity.** Lapsed customers will not all respond alike, and
#   an offer may also bring forward purchases from active customers. Ranking by expected value is a starting
#   list for an experiment, not a substitute for one. The causal version of this problem is the uplift project.
# - **Still the wrong model.** Customers here lapse at any time; the model lets them lapse only after a purchase.
#   The repaired model is calibrated in total and slightly low on who is active (30% against 36%). A Pareto/NBD
#   fit would match the mechanism.
# - **No covariates.** Channel, first product and region usually explain part of the heterogeneity that the
#   gamma and beta distributions absorb here.
# - **Six months, undiscounted.** A lifetime figure needs a longer horizon, a discount rate and margins by
#   product, and inherits the extrapolation problem shown in the survival project.


# %% tags=["export"]
def records(frame: pd.DataFrame, key: str) -> list[dict]:
    return [{key: str(k)} | {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for k, row in frame.iterrows()]


track["repaired"] = [expected_purchases(par_s, x, tx_s, T_s, float(w), 1).sum() for w in weeks26]
results = {
    "n": len(customers),
    "orders": len(orders),
    "one_time_share": float(np.mean(x == 0)),
    "one_time_active": float(alive[x == 0].mean()),
    "active_share": float(alive.mean()),
    "actual_purchases": int(actual.sum()),
    "actual_revenue": float(revenue.sum()),
    "par": dict(zip("r alpha a b".split(), map(float, par))),
    "par_m": dict(zip("r alpha a b".split(), map(float, par_m))),
    "par_s": dict(zip("r alpha a b".split(), map(float, par_s))),
    "peak_multiplier": 1 + kappa_hat,
    "true_multiplier": 1 + SEASON,
    "toy": records(toy_bins, "band"),
    "active_score": records(active_score, "method"),
    "rule_by_freq": records(rule_by_freq, "frequency"),
    "reliability": records(reliability, "bin"),
    "holdout": records(holdout, "method"),
    "by_x": records(by_x, "bucket"),
    "excess": records(excess, "bucket"),
    "repairs": records(repairs, "method"),
    "active_all": records(active_all, "model"),
    "track": track.round(1).to_dict("list"),
    "gg": dict(zip("pqg", map(float, gg))),
    "gg_mean": float(gg[2] * gg[0] / (gg[1] - 1)),
    "gg_rmse": [float(err("mean_order")), float(err("order_value"))],
    "independence": float(independence[0]),
    "capture": {k: float(v) for k, v in capture.items()},
    "revenue_forecast": float(cal.clv.sum()),
    "revenue_naive": float(cal.clv_naive.sum()),
    "worlds": {c: worlds[c].round(3).tolist() for c in worlds.columns if c != "seed"},
    "winback": records(winback, "list"),
    "by_size": {"sizes": SIZES} | {k: by_size[k].round(0).tolist() for k in by_size.columns},
    "by_rho": records(by_rho, "rho"),
    "budget": BUDGET,
    "rho": RHO,
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds03_clv.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scipy {version('scipy')} | scikit-learn {version('scikit-learn')} | ran in {time.time() - T0:.0f} s"
)
