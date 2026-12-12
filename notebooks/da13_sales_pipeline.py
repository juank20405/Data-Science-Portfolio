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
# # Sales pipeline: what the open deals are really worth
#
# **Question.** Every quarter the pipeline review says there is plenty of revenue coming, and every quarter less
# arrives. What is the open pipeline worth, how wide is the honest range around that number, and which deals
# should be taken out of it?
#
# **Why the obvious analysis fails.** Three shortcuts are standard, and each is biased in a known direction.
#
# - **Stage probabilities.** The CRM multiplies every deal by a fixed probability for its stage. A deal that
#   entered Proposal last week and one that has sat there for five months get the same number.
# - **Rates from finished deals.** How often and how fast deals move on is usually measured on the deals that
#   have already moved. On any given day many have not, and leaving them out is ignoring censoring: the same
#   error as estimating survival from the patients who have already died.
# - **Independent deals.** Adding up probabilities gives a point forecast. Treating deals as independent coin
#   flips gives a range around it that is far too narrow, because the deals of one quarter share one market.
#
# **Approach.**
#
# 1. Simulate three years of opportunities for a B2B sales team: four stages, deals that stall, lead sources
#    shared out unevenly, and a market that is better in some quarters than others.
# 2. Measure the CRM's forecast against what arrived.
# 3. Model time in each stage with competing risks (advance, lost) and right-censoring, and chain the stages
#    into a semi-Markov forecast. The Aalen-Johansen estimator is written here and tested against statsmodels,
#    a closed form and a brute-force count.
# 4. Forecast six quarters six ways, each using only what was known on the first day of the quarter.
# 5. Put a range on the forecast and check its coverage across 40 simulated companies.
# 6. Rank sales reps after adjusting for the leads they were given.
# 7. Decide what to commit, and when a stale deal should be closed.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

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
# ## 1 · The sales team
#
# An opportunity moves through four stages. A deal that will be won passes all of them. A deal that will be
# lost stops in one, and half of those are never closed promptly: they sit in the CRM for months. The chance
# of winning depends on the lead source, the segment, the deal size, the rep, and the market in the quarter
# the customer decides:
#
# $$\Pr(\text{won}_i) = \operatorname{logit}^{-1}\!\big(\alpha + \beta_{\text{source}(i)} + \gamma_{\text{segment}(i)}
#   + \theta_{\text{rep}(i)} - 0.3 \log(a_i / 30) + m_{q(i)}\big), \qquad m_q \sim \mathcal N(0,\ 0.35^2)$$
#
# The market term $m_q$ is what makes the deals of one quarter rise and fall together. Two of the fourteen reps
# receive most of the referrals and have exactly average skill, which is the trap for section 6.
#
# Amounts are in thousands of dollars. A quarter is 91 days.

# %%
STAGES = ["Qualify", "Discovery", "Proposal", "Negotiation"]
CRM_DEFAULT = np.array([0.10, 0.25, 0.50, 0.75])  # the stage probabilities the CRM ships with
SOURCES, SOURCE_EFFECT = ["Referral", "Partner", "Inbound", "Outbound"], np.array([0.9, 0.4, 0.0, -0.7])
SEGMENTS = ["SMB", "Mid-market", "Enterprise"]
SEG_AMOUNT, SEG_SLOW, SEG_EFFECT = np.array([12.0, 45.0, 160.0]), np.array([0.7, 1.0, 1.8]), np.array([0.0, -0.1, -0.2])
Q, N_Q, BURN_Q, SHOCK, N_REPS = 91, 12, 3, 0.35, 14
LUCKY = np.array([2, 9])  # reps who are handed the referrals


def make_company(seed: int, n: int = 11_000) -> pd.DataFrame:
    """Three years of opportunities, plus three earlier quarters so that the pipeline is already mature on day 0.

    `attrs["skill"]` holds each rep's true effect."""
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, 0.35, N_REPS)
    skill[LUCKY] = 0.0
    rep = rng.integers(0, N_REPS, n)
    u = rng.random(n)
    source = np.where(
        np.isin(rep, LUCKY),
        np.searchsorted(np.cumsum([0.40, 0.20, 0.25, 0.15]), u),
        np.searchsorted(np.cumsum([0.10, 0.14, 0.36, 0.40]), u),
    )
    segment = rng.choice(3, n, p=[0.55, 0.30, 0.15])
    amount = np.round(SEG_AMOUNT[segment] * rng.lognormal(0, 0.5, n), 1)
    created = rng.uniform(-BURN_Q * Q, N_Q * Q, n)
    dur = rng.gamma(2.0, np.array([10, 18, 20, 14]) / 2.0, (n, 4)) * SEG_SLOW[segment][:, None]
    market = rng.normal(0, SHOCK, N_Q + BURN_Q + 12)
    decided = ((created + dur.sum(axis=1)) // Q).astype(int) + BURN_Q  # the quarter in which the customer decides
    logit = -0.9 + SOURCE_EFFECT[source] + SEG_EFFECT[segment] + skill[rep] - 0.3 * np.log(amount / 30) + market[decided]
    won = rng.random(n) < expit(logit)
    last = np.where(won, 3, rng.choice(4, n, p=[0.35, 0.30, 0.25, 0.10]))  # the stage a lost deal dies in
    linger = np.where(~won & (rng.random(n) < 0.5), rng.gamma(2.0, 50.0, n), 0.0)  # days a dead deal stays open
    reached = np.arange(4)[None, :] <= last[:, None]
    dur = np.where(reached, dur, 0.0)
    entry = np.where(reached, created[:, None] + np.c_[np.zeros(n), dur.cumsum(axis=1)[:, :3]], np.inf)
    df = pd.DataFrame({"deal": np.arange(n), "rep": rep, "source": source, "segment": segment, "amount": amount, "created": created,
                       "close": created + dur.sum(axis=1) + linger, "won": won, "last_stage": last})  # fmt: skip
    for j in range(4):
        df[f"entry_{j}"] = entry[:, j]
    df.attrs["skill"] = tuple(skill.tolist())
    return df


def snapshot(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """The open pipeline on the first day of quarter k+1, with what later happened to each deal within that quarter."""
    t = k * Q
    o = df[(df.created <= t) & (df.close > t)]
    entry = o[[f"entry_{j}" for j in range(4)]].to_numpy()
    stage = (entry <= t).sum(axis=1) - 1
    s = o[["deal", "rep", "source", "segment", "amount"]].copy()
    s["q"], s["stage"], s["days"], s["age"] = k, stage, t - entry[np.arange(len(o)), stage], t - o.created
    s["y"], s["eventual"] = (o.won & (o.close <= t + Q)).astype(int), o.won.astype(int)
    return s


deals = make_company(seed=1313)
snaps = pd.concat([snapshot(deals, k) for k in range(2, N_Q)], ignore_index=True)
print(
    f"{(deals.created > 0).sum():,} opportunities created over {N_Q} quarters | {deals.won.mean():.1%} are eventually won | median cycle {np.median(deals.close - deals.created):.0f} days"
)
print(
    f"open pipeline at the start of a quarter: {snaps.groupby('q').size().mean():,.0f} deals worth ${snaps.groupby('q').amount.sum().mean() / 1e3:,.1f}M on average"
)

# %% [markdown]
# ## 2 · What the CRM promised and what arrived
#
# **Why.** Before modelling anything, measure the forecast the business already uses. On the first day of each
# quarter the CRM's number is $\sum_i a_i \, \pi_{\text{stage}(i)}$ over open deals. The outcome is the revenue
# those same deals closed as won within the quarter.

# %%
TEST_Q = list(range(6, N_Q))  # snapshots at the start of quarters 7 to 12
crm = snaps[snaps.q.isin(TEST_Q)].assign(p=lambda d: CRM_DEFAULT[d.stage])
crm_q = crm.groupby("q").apply(
    lambda g: pd.Series(
        {"open_pipeline": g.amount.sum(), "crm_forecast": (g.amount * g.p).sum(), "arrived": (g.amount * g.y).sum()}
    )
)
crm_q["overstatement_pct"] = 100 * (crm_q.crm_forecast / crm_q.arrived - 1)
crm_q.index = [f"Q{k + 1}" for k in crm_q.index]
by_stage = crm.groupby("stage").agg(
    deals=("y", "size"), crm_probability=("p", "mean"), won_in_quarter=("y", "mean"), won_eventually=("eventual", "mean")
)
by_stage["won_eventually_on_entering_stage"] = [
    deals.won[deals.last_stage >= j].mean() for j in range(4)
]  # every deal that reached the stage
by_stage.index = STAGES
display(crm_q.round(1), by_stage)

# %%
idle = crm.assign(
    idle=pd.cut(crm.days, [-1, 30, 60, 90, 150, 1e9], labels=["0-30 days", "31-60", "61-90", "91-150", "over 150"])
)
by_idle = idle.groupby("idle", observed=True).agg(deals=("y", "size"), pipeline_share=("amount", lambda a: a.sum() / crm.amount.sum()), crm_probability=("p", "mean"),
                                                    won_in_quarter=("y", "mean"), won_eventually=("eventual", "mean"))  # fmt: skip
by_idle

# %% [markdown]
# > **Insight.** The CRM forecast was too high in every one of the six quarters, by 80% to 240%. In total it
# > promised \$70.7M from the open pipeline and \$31.4M arrived.
# >
# > The first table shows why, and it is not that the CRM's probabilities are careless. For Proposal and
# > Negotiation they are close to the share of deals eventually won *among deals entering the stage* (52% and
# > 80%). The forecast applies them to the deals *sitting in* the stage on a given day, of which 24% and 40%
# > are eventually won. The pipeline on any day is not a random sample of deals: a deal that moves passes
# > through a stage in weeks, a deal that has died stays in it for months, so the dead are over-represented.
# > This is length-biased sampling, the inspection paradox.
# >
# > The second table shows where the value sits. Half the pipeline entered its stage in the last 30 days and
# > 32% of those deals are won within the quarter. Deals idle for more than 60 days are 31% of the pipeline's
# > value and almost none are won. The CRM gives every row the same 32%.

# %% [markdown]
# ## 3 · Time in stage, with censoring: Aalen-Johansen and a semi-Markov chain
#
# **Why.** "How likely is this deal to be won in the next 91 days, given it has sat in its stage for $d$ days?"
# is a question about durations with two possible endings, observed incompletely: on any given day many deals
# have not left their stage yet. Dropping them biases every rate toward the endings that come quickly.
#
# For deals entering a stage, let $T$ be the days until the deal leaves it and $J$ how it leaves: it advances
# to the next stage (for Negotiation, it is won) or it is closed as lost. With $n_k$ deals still in the stage
# just before the $k$-th distinct exit time $t_k$, and $d_{jk}$ of them leaving by route $j$ at $t_k$:
#
# $$\hat S(t) = \prod_{t_k \le t}\Big(1 - \frac{d_{1k} + d_{2k}}{n_k}\Big), \qquad
#   \hat F_j(t) = \sum_{t_k \le t} \hat S(t_{k-1}) \, \frac{d_{jk}}{n_k}$$
#
# $\hat S$ is Kaplan-Meier for "still in the stage" and $\hat F_j$ is the cumulative incidence of exit $j$.
# Deals still in the stage today leave the risk set without counting as an exit.
#
# **Chaining the stages.** Let $W_s(h)$ be the probability that a deal entering stage $s$ today is won within
# $h$ days. A deal is won when it advances out of the last stage, so $W_5 \equiv 1$ and, working backwards,
#
# $$W_s(h) = \sum_{u=1}^{h} \big[\hat F^{(s)}_{\text{adv}}(u) - \hat F^{(s)}_{\text{adv}}(u-1)\big]\, W_{s+1}(h-u)$$
#
# For a deal that has already spent $d$ days in stage $s$, the first step is conditioned on that:
#
# $$\Pr(\text{won within } h \mid s,\ d) = \sum_{u=1}^{h} \frac{\hat F^{(s)}_{\text{adv}}(d+u) - \hat F^{(s)}_{\text{adv}}(d+u-1)}{\hat S^{(s)}(d)}\; W_{s+1}(h-u)$$
#
# This is a semi-Markov model: the future depends on the current stage and the time already spent in it, and
# time in one stage is taken as independent of time in the stages before.


# %%
def aalen_johansen(time: np.ndarray, cause: np.ndarray) -> pd.DataFrame:
    """Cumulative incidence of causes 1 (advance) and 2 (lost) under right-censoring (cause 0), as step functions of time."""
    t = np.unique(time)
    counts = np.zeros((len(t), 3))
    np.add.at(counts, (np.searchsorted(t, time), cause), 1)
    at_risk = len(time) - np.r_[0, counts.sum(axis=1).cumsum()[:-1]]
    events = counts[:, 1:]
    surv_before = np.r_[1.0, np.cumprod(1 - events.sum(axis=1) / at_risk)[:-1]]
    cif = np.cumsum(surv_before[:, None] * events / at_risk[:, None], axis=0)
    return pd.DataFrame({"t": t, "advance": cif[:, 0], "lost": cif[:, 1], "open": 1 - cif.sum(axis=1)})


def at(curve: pd.DataFrame, column: str, days: np.ndarray) -> np.ndarray:
    """Evaluate a right-continuous step function at arbitrary times."""
    i = np.searchsorted(curve.t.to_numpy(), days, side="right") - 1
    start = 1.0 if column == "open" else 0.0
    return np.where(i >= 0, curve[column].to_numpy()[np.maximum(i, 0)], start)


def stage_spells(df: pd.DataFrame, t: float, stage: int) -> tuple[np.ndarray, np.ndarray]:
    """Time spent in `stage`, as known on day t. Cause 1 = advanced (won, for the last stage), 2 = closed as lost, 0 = still there."""
    d = df[df[f"entry_{stage}"] <= t]
    advanced_at = d[f"entry_{stage + 1}"].to_numpy() if stage < 3 else np.where(d.won, d.close, np.inf)
    lost_at = np.where(~d.won.to_numpy() & (d.last_stage.to_numpy() == stage), d.close.to_numpy(), np.inf)
    left_at = np.minimum(advanced_at, lost_at)
    return np.minimum(left_at, t) - d[f"entry_{stage}"].to_numpy(), np.where(
        left_at > t, 0, np.where(advanced_at <= lost_at, 1, 2)
    )


def win_from_entry(curves: list[pd.DataFrame], horizon: int = Q) -> np.ndarray:
    """W[s, h] = P(won within h days | just entered stage s), by backward convolution. Row 4 is 'won'."""
    days = np.arange(horizon + 1)
    W = np.ones((5, horizon + 1))
    for s in (3, 2, 1, 0):
        f = np.diff(at(curves[s], "advance", days), prepend=0.0)  # P(advance on day u)
        W[s] = [f[1 : h + 1] @ W[s + 1][h - np.arange(1, h + 1)] for h in days]
    return W


def win_within(
    curves: list[pd.DataFrame], stage: int, days: np.ndarray, horizon: int = Q, W: np.ndarray | None = None
) -> np.ndarray:
    """P(won within `horizon` days | in `stage` for `days` days), from the semi-Markov chain."""
    W = win_from_entry(curves, horizon) if W is None else W
    u = np.arange(horizon + 1)
    steps = np.diff(
        at(curves[stage], "advance", np.asarray(days, float)[:, None] + u[None, :]), axis=1
    )  # advance on day d+u, u = 1..horizon
    return np.clip(steps @ W[stage + 1][horizon - u[1:]] / np.maximum(at(curves[stage], "open", days), 1e-9), 0, 1)


NOW = N_Q * Q
curves = [aalen_johansen(*stage_spells(deals, NOW, j)) for j in range(4)]
rows = {}
for j, name in enumerate(STAGES):
    fresh = (deals[f"entry_{j}"] > NOW - Q).to_numpy()  # spells that began in the last quarter: heavily censored
    spent, cause = stage_spells(deals[fresh], NOW, j)
    full_spent, full_cause = stage_spells(
        deals[fresh & (deals[f"entry_{j}"] <= NOW).to_numpy()], 1e12, j
    )  # the full future, known only in a simulation
    rows[name] = {"spells": len(spent), "still in stage": np.mean(cause == 0), "truth": np.mean((full_cause == 1) & (full_spent <= 30)),
                  "Aalen-Johansen": at(aalen_johansen(spent, cause), "advance", np.array([30.0]))[0], "finished spells only": np.mean((cause[cause > 0] == 1) & (spent[cause > 0] <= 30))}  # fmt: skip
advance30 = pd.DataFrame(rows).T
advance30["bias of finished-only, points"] = 100 * (advance30["finished spells only"] - advance30.truth)
print("Share of deals that advance within 30 days of entering a stage, estimated from the last quarter's entries only")
advance30

# %%
fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4))
grid, W_now = np.arange(0, 181), win_from_entry(curves)
for j, name in enumerate(STAGES):
    axes[0].plot(grid, at(curves[j], "advance", grid), color=f"C{j}", label=name)
    axes[1].plot(grid, at(curves[j], "open", grid), color=f"C{j}")
    axes[2].plot(grid[:151], win_within(curves, j, grid[:151], W=W_now), color=f"C{j}")
    axes[2].axhline(CRM_DEFAULT[j], color=f"C{j}", lw=0.8, ls=":")
axes[0].set(title="Advanced by day d in the stage", xlabel="days since entering the stage")
axes[1].set(title="Still in the stage on day d", xlabel="days since entering the stage")
axes[2].set(title="Won in the next 91 days (dotted: CRM)", xlabel="days already spent in the stage")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
idle_curve = pd.DataFrame(
    {name: win_within(curves, j, np.array([0, 15, 30, 45, 60, 90, 120]), W=W_now) for j, name in enumerate(STAGES)},
    index=[0, 15, 30, 45, 60, 90, 120],
)
idle_curve.index.name = "days in stage"
idle_curve.T

# %% [markdown]
# > **Insight.** Estimated from finished spells only, the share of deals advancing within 30 days is overstated
# > by 7 to 14 points in every stage, because the deals that have not finished are the slow ones. The
# > Aalen-Johansen estimate, from the same data, is within 2 points of the truth in every stage.
# >
# > The chain turns those curves into the number a forecast needs. A deal entering Negotiation today is won
# > within the quarter with probability 0.80. After 30 days without moving that is 0.31, and after 60 days 0.06.
# > For Proposal the sequence is 0.51, 0.25, 0.08. The CRM's probability is right on the day a deal enters the
# > stage and wrong on every day after.

# %% [markdown]
# ## 4 · Six forecasts, scored
#
# **Why.** Each method is given the pipeline on the first day of a quarter and nothing from the future. All of
# them forecast the same thing: revenue from deals open that day and won within the quarter.
#
# | Method | Probability for a deal |
# |---|---|
# | CRM stage probabilities | fixed by stage |
# | Past conversion by stage | share of deals in that stage won within the quarter, in earlier quarters |
# | Stage and time in stage | the semi-Markov chain of section 3 |
# | Semi-Markov, fitted by segment | the same chain, fitted separately for SMB, mid-market and enterprise |
# | Logistic regression | stage, log days in stage (by stage), deal size, source, segment; Newton's method, written here |
# | Gradient boosting | the same inputs, scikit-learn |
#
# The logistic model is fitted by Newton's method with a small ridge penalty $\lambda$ on the slopes:
# $\beta \leftarrow \beta + (X^\top W X + \lambda I)^{-1}\big(X^\top (y - p) - \lambda \beta\big)$, with $W = \operatorname{diag}(p(1-p))$.
# Writing it out makes the simulation study in section 5 fast enough to run 360 fits.


# %%
def design(s: pd.DataFrame) -> np.ndarray:
    """Columns: 3 stage dummies, log days in stage for each of 4 stages, log amount, 3 source dummies, 2 segment dummies."""
    stage = np.eye(4)[s.stage.to_numpy()]
    logdays = np.log1p(s.days.to_numpy())[:, None] * stage
    return np.column_stack(
        [
            stage[:, 1:],
            logdays,
            np.log(s.amount.to_numpy() / 30),
            np.eye(4)[s.source.to_numpy()][:, [0, 1, 3]],
            np.eye(3)[s.segment.to_numpy()][:, 1:],
        ]
    )


def fit_logit(X: np.ndarray, y: np.ndarray, ridge: float = 1.0, iters: int = 50) -> np.ndarray:
    """Ridge-penalised logistic regression by Newton's method. The intercept (first coefficient) is not penalised."""
    X1 = np.column_stack([np.ones(len(X)), X])
    beta, penalty = np.zeros(X1.shape[1]), ridge * np.eye(X1.shape[1])
    penalty[0, 0] = 0.0
    for _ in range(iters):
        p = expit(X1 @ beta)
        step = np.linalg.solve(X1.T @ (X1 * (p * (1 - p))[:, None]) + penalty, X1.T @ (y - p) - penalty @ beta)
        beta += step
        if np.abs(step).max() < 1e-9:
            break
    return beta


def predict_logit(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return expit(beta[0] + X @ beta[1:])


METHODS = {"p_crm": "CRM stage probabilities", "p_stage": "Past conversion by stage", "p_aj": "Stage and time in stage (semi-Markov)",
           "p_aj_seg": "Semi-Markov, fitted by segment", "p_logit": "Logistic regression", "p_gbm": "Gradient boosting"}  # fmt: skip
RAW = ["stage", "days", "age", "amount", "source", "segment"]


def semi_markov(history: pd.DataFrame, t: float, open_deals: pd.DataFrame) -> np.ndarray:
    """Fit the four stage curves on what is known on day t and score the open deals with the chain."""
    fitted = [aalen_johansen(*stage_spells(history, t, j)) for j in range(4)]
    W, p = win_from_entry(fitted), np.zeros(len(open_deals))
    for j in range(4):
        m = (open_deals.stage == j).to_numpy()
        p[m] = win_within(fitted, j, open_deals.days.to_numpy()[m], W=W)
    return p


def forecast_quarter(df: pd.DataFrame, k: int, methods: tuple[str, ...] = tuple(METHODS)) -> pd.DataFrame:
    """Score every deal open at the start of quarter k+1 using only information available on that day."""
    t = k * Q
    train = pd.concat([snapshot(df, j) for j in range(2, k)], ignore_index=True)
    test = snapshot(df, k)
    out = test.assign(p_crm=CRM_DEFAULT[test.stage])
    if "p_stage" in methods:
        out["p_stage"] = test.stage.map(train.groupby("stage").y.mean()).to_numpy()
    if "p_aj" in methods:
        out["p_aj"] = semi_markov(df, t, test)
    if "p_aj_seg" in methods:
        p = np.zeros(len(test))
        for g in range(3):
            m = (test.segment == g).to_numpy()
            p[m] = semi_markov(df[df.segment == g], t, test[m])
        out["p_aj_seg"] = p
    if "p_logit" in methods:
        out["p_logit"] = predict_logit(fit_logit(design(train), train.y.to_numpy()), design(test))
    if "p_gbm" in methods:
        gbm = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.06,
            max_depth=3,
            l2_regularization=1.0,
            categorical_features=[0, 4, 5],
            random_state=0,
        )
        out["p_gbm"] = gbm.fit(train[RAW], train.y).predict_proba(test[RAW])[:, 1]
    return out


scored = pd.concat([forecast_quarter(deals, k) for k in TEST_Q], ignore_index=True)
by_q = scored.groupby("q").apply(
    lambda g: pd.Series({"arrived": (g.amount * g.y).sum()} | {c: (g.amount * g[c]).sum() for c in METHODS})
)
by_q.index = [f"Q{k + 1}" for k in by_q.index]
score = pd.DataFrame({name: {"total_bias_pct": 100 * (by_q[c].sum() / by_q.arrived.sum() - 1), "mean_abs_error_pct": 100 * np.mean(np.abs(by_q[c] / by_q.arrived - 1)),
                             "worst_quarter_pct": 100 * np.max(np.abs(by_q[c] / by_q.arrived - 1)), "auc": roc_auc_score(scored.y, scored[c]),
                             "brier": brier_score_loss(scored.y, scored[c]), "log_loss": log_loss(scored.y, np.clip(scored[c], 1e-4, 1 - 1e-4))} for c, name in METHODS.items()}).T  # fmt: skip
display(by_q.rename(columns=METHODS).round(0), score)

# %%
size = scored.assign(
    size=pd.cut(scored.amount, [0, 15, 40, 100, 1e9], labels=["under $15K", "$15-40K", "$40-100K", "over $100K"])
)
by_size = size.groupby("size", observed=True).agg(deals=("y", "size"), pipeline_share=("amount", lambda a: a.sum() / scored.amount.sum()), won_in_quarter=("y", "mean"),
                                                  stage_table=("p_stage", "mean"), semi_markov=("p_aj", "mean"), logistic=("p_logit", "mean"))  # fmt: skip
weighted = pd.Series(
    {
        "win rate counted in deals": scored.y.mean(),
        "win rate counted in dollars": (scored.amount * scored.y).sum() / scored.amount.sum(),
    }
)
display(by_size, weighted.to_frame("open pipeline, six quarters").T)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
x = np.arange(len(by_q))
ax1.bar(x - 0.27, by_q.p_crm / 1e3, 0.27, label="CRM stage probabilities", color="C1")
ax1.bar(x, by_q.p_logit / 1e3, 0.27, label="Logistic regression", color="C0")
ax1.bar(x + 0.27, by_q.arrived / 1e3, 0.27, label="Arrived", color="C5")
ax1.set(xticks=x, xticklabels=by_q.index, ylabel="$M", title="Forecast on day one against what arrived")
ax1.legend(frameon=False, fontsize=8)
bins = pd.qcut(scored.p_logit, 10, duplicates="drop")
cal = scored.groupby(bins, observed=True).agg(predicted=("p_logit", "mean"), observed=("y", "mean"), crm=("p_crm", "mean"))
ax2.plot([0, 0.8], [0, 0.8], color=INK, lw=0.8, ls=":")
ax2.plot(cal.predicted, cal.observed, marker="o", label="Logistic regression")
ax2.plot(cal.crm, cal.observed, marker="s", color="C1", label="CRM probability, same deals")
ax2.set(
    xlabel="predicted probability of winning in the quarter",
    ylabel="observed share",
    title="Calibration, six test quarters",
)
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** The overstatement has three separate causes, and the table removes them one at a time.
# >
# > 1. **Default probabilities.** Replacing them with conversion rates observed in earlier quarters takes the
# >    total error from +125% to +35%.
# > 2. **Time in stage.** The semi-Markov chain does not change the total (+37%). It changes which deals carry
# >    the forecast: the ranking of deals improves from an AUC of 0.64 to 0.84.
# > 3. **Deals against dollars.** The remaining third is a units problem. Win rates are counted in deals and
# >    the forecast is in dollars. Deals above \$100K are 63% of the pipeline's value and 12% are won in the
# >    quarter, against 22% of deals under \$15K: 18.6% of open deals are won and 14.0% of open dollars.
# >    Fitting the chain separately by segment brings the bias to +6%; a regression that sees the deal size
# >    removes it (-2%).
# >
# > Gradient boosting ranks deals slightly better than the regression (AUC 0.87 against 0.85) and forecasts the
# > total no better. And the best forecast still misses a typical quarter by about 21%, and the worst by 41%.
# > That error is not a modelling failure. It is the market, which is the subject of the next section.

# %% [markdown]
# ## 5 · A range, not a number
#
# **Why.** A forecast is used to commit to a number, so it needs a range that is right about as often as it
# claims. Two ranges are compared.
#
# - **Independent deals.** Draw every deal as its own coin flip with the model's probability and take the 10th
#   and 90th percentiles of the total. This is what most "AI forecast" features report.
# - **Own past errors.** Take the log ratio of arrived to forecast in the quarters already forecast,
#   $r_1, \dots, r_n$, and form a prediction interval for the next one:
#   $\hat y \cdot \exp\!\big(\bar r \pm t_{n-1,\,0.90}\; s_r \sqrt{1 + 1/n}\big)$. It assumes nothing about why forecasts miss.
#
# One company gives six test quarters, far too few to judge an 80% range. So the whole exercise is repeated on
# 40 simulated companies, each with its own reps and its own market history: 240 forecasts.


# %%
def independent_range(amount: np.ndarray, p: np.ndarray, draws: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    totals = (rng.random((draws, len(p))) < p) @ amount
    return float(np.quantile(totals, 0.10)), float(np.quantile(totals, 0.90))


def error_range(forecast: float, past_log_ratios: np.ndarray, level: float = 0.80) -> tuple[float, float]:
    """Prediction interval for the next quarter from the forecaster's own past log errors."""
    r = np.asarray(past_log_ratios)
    half = stats.t.ppf(0.5 + level / 2, len(r) - 1) * r.std(ddof=1) * np.sqrt(1 + 1 / len(r))
    return float(forecast * np.exp(r.mean() - half)), float(forecast * np.exp(r.mean() + half))


def company_study(seed: int, n: int = 11_000) -> pd.DataFrame:
    """Forecast quarters 4 to 12 of one simulated company with the logistic model, then range quarters 7 to 12."""
    df = make_company(seed, n)
    rows = []
    for k in range(3, N_Q):
        s = forecast_quarter(df, k, methods=("p_logit",))
        rows.append({"seed": seed, "q": k, "arrived": float((s.amount * s.y).sum()), "forecast": float((s.amount * s.p_logit).sum()), "crm": float((s.amount * s.p_crm).sum()),
                     "ind": independent_range(s.amount.to_numpy(), s.p_logit.to_numpy(), seed=seed * 100 + k)})  # fmt: skip
    out = pd.DataFrame(rows)
    out["log_ratio"] = np.log(out.arrived / out.forecast)
    out[["ind_lo", "ind_hi"]] = pd.DataFrame(out.pop("ind").tolist())
    out[["err_lo", "err_hi"]] = [
        error_range(f, out.log_ratio[:i]) if i >= 3 else (np.nan, np.nan) for i, f in enumerate(out.forecast)
    ]
    return out[out.q.isin(TEST_Q)]


study = pd.concat([company_study(seed) for seed in range(40)], ignore_index=True)
inside = lambda lo, hi: ((study.arrived >= study[lo]) & (study.arrived <= study[hi])).mean()
ranges = pd.DataFrame({"Independent deals": {"coverage_of_80pct_range": inside("ind_lo", "ind_hi"), "median_width_pct_of_forecast": 100 * ((study.ind_hi - study.ind_lo) / study.forecast).median()},
                       "Own past errors": {"coverage_of_80pct_range": inside("err_lo", "err_hi"), "median_width_pct_of_forecast": 100 * ((study.err_hi - study.err_lo) / study.forecast).median()}}).T  # fmt: skip
accuracy = pd.Series({"CRM: mean abs error, %": 100 * np.mean(np.abs(study.crm / study.arrived - 1)), "Logistic: mean abs error, %": 100 * np.mean(np.abs(study.forecast / study.arrived - 1)),
                      "CRM: mean bias, %": 100 * (study.crm.sum() / study.arrived.sum() - 1), "Logistic: mean bias, %": 100 * (study.forecast.sum() / study.arrived.sum() - 1),
                      "sd of log(arrived / forecast)": study.log_ratio.std()})  # fmt: skip
display(ranges, accuracy.to_frame("240 forecasts, 40 companies").T)

# %%
main = company_study(1313)
main.index = [f"Q{k + 1}" for k in main.q]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))
x = np.arange(len(main))
ax1.errorbar(
    x - 0.08,
    main.forecast / 1e3,
    yerr=[(main.forecast - main.ind_lo) / 1e3, (main.ind_hi - main.forecast) / 1e3],
    fmt="o",
    color="C1",
    capsize=3,
    label="independent deals",
)
ax1.errorbar(
    x + 0.08,
    main.forecast / 1e3,
    yerr=[(main.forecast - main.err_lo) / 1e3, (main.err_hi - main.forecast) / 1e3],
    fmt="o",
    color="C0",
    capsize=3,
    label="own past errors",
)
ax1.scatter(x, main.arrived / 1e3, marker="D", color=INK, zorder=5, label="arrived")
ax1.set(xticks=x, xticklabels=main.index, ylabel="$M", title="This company: 80% ranges and outcomes")
ax1.legend(frameon=False, fontsize=8)
ax2.hist(study.log_ratio, bins=30, color="C0")
ax2.set(xlabel="log(arrived / forecast)", title="Forecast errors across 40 companies")
fig.tight_layout()
main[["forecast", "ind_lo", "ind_hi", "err_lo", "err_hi", "arrived"]].round(0)

# %% [markdown]
# > **Insight.** Across 240 forecasts the regression is unbiased (+1%) where the CRM is 99% too high. The range
# > is the surprise. Treating deals as independent gives an "80%" range that contains the outcome 49% of the
# > time. The range built from the forecaster's own past errors contains it 83% of the time, and it is 2.6
# > times as wide: about 84% of the forecast, against 33%.
# >
# > That width is the honest one. A day-one forecast of \$5.7M for this business means "between \$3.7M and
# > \$7.6M, four times in five". A tool that reports \$4.8M to \$6.6M is describing the arithmetic of coin
# > flips, not the business.

# %% [markdown]
# ## 6 · Who is the best rep?
#
# **Why.** The leaderboard ranks reps by win rate. Win rate depends on the leads a rep is given at least as
# much as on what the rep does with them. The adjustment compares each rep's wins $O_r$ with the wins $E_r$
# that a model knowing only source, segment and deal size would expect from the same deals. With
# $V_r = \sum p_i(1 - p_i)$, a one-step estimate of the rep's effect on the log-odds is
# $\hat\theta_r = (O_r - E_r) / V_r$ with variance $1 / V_r$, and it is shrunk toward zero by
# $\hat\tau^2 / (\hat\tau^2 + 1 / V_r)$, where $\hat\tau^2$ is the between-rep variance left after sampling noise.
#
# Only deals at least three quarters old are used, so that nearly all have closed and censoring is not an issue.

# %%
mature = deals[deals.created <= NOW - 3 * Q]
lead_mix = np.column_stack(
    [np.eye(4)[mature.source][:, [0, 1, 3]], np.eye(3)[mature.segment][:, 1:], np.log(mature.amount / 30)]
)
won_now = (mature.won & (mature.close <= NOW)).to_numpy().astype(float)
expected = predict_logit(fit_logit(lead_mix, won_now), lead_mix)
reps = pd.DataFrame({"deals": mature.groupby("rep").size(), "referral_or_partner_share": mature.source.isin([0, 1]).groupby(mature.rep).mean(),
                     "win_rate": pd.Series(won_now).groupby(mature.rep.to_numpy()).mean(), "expected_win_rate": pd.Series(expected).groupby(mature.rep.to_numpy()).mean()})  # fmt: skip
O, E, V = (pd.Series(v).groupby(mature.rep.to_numpy()).sum() for v in (won_now, expected, expected * (1 - expected)))
theta = (O - E) / V
tau2 = max(theta.var(ddof=1) - (1 / V).mean(), 0.0)
reps["effect_raw"], reps["effect_shrunk"], reps["true_skill"] = (
    theta,
    theta * tau2 / (tau2 + 1 / V),
    np.array(deals.attrs["skill"]),
)
reps["rank_win_rate"], reps["rank_adjusted"], reps["rank_true"] = (
    reps[c].rank(ascending=False).astype(int) for c in ("win_rate", "effect_shrunk", "true_skill")
)
reps.index = [f"Rep {chr(65 + i)}" for i in reps.index]
rank_corr = pd.Series(
    {
        "win rate vs true skill": stats.spearmanr(reps.win_rate, reps.true_skill)[0],
        "adjusted vs true skill": stats.spearmanr(reps.effect_shrunk, reps.true_skill)[0],
    }
)
print(
    f"share of mature deals still open: {1 - (mature.close <= NOW).mean():.1%} | between-rep sd of log-odds, estimated {np.sqrt(tau2):.2f}, true {np.std(deals.attrs['skill'], ddof=1):.2f}"
)
print("Spearman rank correlation with true skill: " + " | ".join(f"{k} {v:.2f}" for k, v in rank_corr.items()))
reps.sort_values("rank_win_rate")

# %% [markdown]
# > **Insight.** The two reps at the top of the win-rate leaderboard, C and J, are the two who receive 61% of
# > their leads from referrals and partners, against about 24% for everyone else. Adjusted for the leads they
# > were given they rank 8th and 9th of 14, which is where their true skill (exactly average, by construction)
# > puts them. The rank correlation with true skill rises from 0.65 for win rate to 0.94 for the adjusted effect.
# >
# > **Decision.** Use the adjusted effect for coaching and recognition, and treat lead allocation as a decision
# > in its own right: on this evidence it moves a rep's win rate more than skill does.

# %% [markdown]
# ## 7 · The decision: what to commit, and when to close a stale deal
#
# **Why.** Two operating rules come out of the analysis. The commit number comes from section 5. The clean-up
# rule comes from section 3: past some number of idle days a deal is so unlikely to close that keeping it in
# the pipeline only inflates the coverage ratio managers use to judge whether there is enough pipeline.

# %%
CUTOFFS = [30, 45, 60, 90, 120, 150, 180, 240, 10_000]
total_pipeline, total_arrived, total_eventual = (
    scored.amount.sum(),
    (scored.amount * scored.y).sum(),
    (scored.amount * scored.eventual).sum(),
)


def stale_rule(cutoff: int) -> dict:
    gone = scored.days > cutoff
    kept = scored[~gone]
    return {"close_if_idle_more_than": "never" if cutoff >= 10_000 else f"{cutoff} days", "deals_removed": gone.mean(), "pipeline_removed": scored.amount[gone].sum() / total_pipeline,
            "quarter_revenue_removed": (scored.amount * scored.y)[gone].sum() / total_arrived, "eventual_revenue_removed": (scored.amount * scored.eventual)[gone].sum() / total_eventual,
            "win_rate_of_removed": scored.eventual[gone].mean() if gone.any() else np.nan, "coverage_ratio_after": kept.amount.sum() / (kept.amount * kept.y).sum()}  # fmt: skip


stale = pd.DataFrame([stale_rule(c) for c in CUTOFFS]).set_index("close_if_idle_more_than")
stale

# %% [markdown]
# > **Decision.**
# >
# > 1. **Commit the model's number and report the range from past errors.** For Q12 that was \$5.7M with a
# >    range of \$3.7M to \$7.6M; \$6.9M arrived. The CRM said \$12.3M.
# > 2. **Close deals that have not moved for 60 days.** The rule removes 31% of the stated pipeline and 1.3% of
# >    the revenue eventually won. Coverage, the ratio of pipeline to revenue arriving in the quarter, falls
# >    from 7.1 to 5.0, and the lower number is the true one. A 90-day rule removes 19% of the pipeline and
# >    0.1% of the revenue, so it can be switched on first with almost no risk.
# > 3. **Replace the CRM's fixed probabilities with the stage-and-idle-time table of section 3,** and weight
# >    by deal size. That is a configuration change, not a data science project.

# %% [markdown]
# ## 8 · Tests


# %%
def toy_competing_risks(n: int = 40_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two exponential causes with rates 1/40 (won) and 1/80 (lost), censored at a uniform time."""
    rng = np.random.default_rng(seed)
    t1, t2, c = rng.exponential(40, n), rng.exponential(80, n), rng.uniform(0, 120, n)
    t = np.minimum(np.minimum(t1, t2), c)
    return t, np.where(c <= np.minimum(t1, t2), 0, np.where(t1 < t2, 1, 2)), np.where(t1 < t2, 1, 2)


def test_aalen_johansen_without_censoring_is_the_empirical_share():
    t, _, cause = toy_competing_risks(5000)
    t_full = np.random.default_rng(1).exponential(30, 5000)
    aj = aalen_johansen(t_full, cause)
    for d in (10, 30, 90):
        assert at(aj, "advance", np.array([d]))[0] == pytest.approx(np.mean((t_full <= d) & (cause == 1)), abs=1e-12)
    assert aj.open.iloc[-1] == pytest.approx(0, abs=1e-12)


def test_aalen_johansen_survival_matches_statsmodels_kaplan_meier():
    t, cause, _ = toy_competing_risks(3000)
    km = sm.SurvfuncRight(t, (cause > 0).astype(int))
    ours = at(aalen_johansen(t, cause), "open", km.surv_times)
    assert np.allclose(ours, km.surv_prob, atol=1e-10)


def test_aalen_johansen_recovers_the_closed_form_and_dropping_censored_does_not():
    t, cause, _ = toy_competing_risks()
    days = np.array([20.0, 60.0, 100.0])
    exact = (1 / 40) / (1 / 40 + 1 / 80) * (1 - np.exp(-(1 / 40 + 1 / 80) * days))
    assert np.allclose(at(aalen_johansen(t, cause), "advance", days), exact, atol=0.012)
    naive = np.array([np.mean((t[cause > 0] <= d) & (cause[cause > 0] == 1)) for d in days])
    assert np.abs(naive - exact).max() > 0.05


def test_cumulative_incidences_and_open_share_sum_to_one():
    for c in curves:
        assert (
            np.allclose(c.advance + c.lost + c.open, 1)
            and (np.diff(c.advance) >= -1e-12).all()
            and (np.diff(c.open) <= 1e-12).all()
        )


def test_semi_markov_chain_matches_a_brute_force_simulation():
    """Four stages with known exponential times and no losses: the chain must reproduce the gamma distribution of their sum."""
    rng = np.random.default_rng(5)
    toy = [aalen_johansen(rng.exponential(12, 60_000), np.ones(60_000, int)) for _ in range(4)]
    W = win_from_entry(toy)
    assert W[0][Q] == pytest.approx(stats.gamma.cdf(Q, 4, scale=12), abs=0.02) and W[3][30] == pytest.approx(
        1 - np.exp(-30 / 12), abs=0.01
    )
    waited = win_within(toy, 3, np.array([0.0, 40.0]), horizon=20, W=win_from_entry(toy, 20))
    assert waited[0] == pytest.approx(waited[1], abs=0.03)  # exponential time has no memory


def test_stage_spells_partition_into_advance_lost_and_censored():
    for j in range(4):
        time, cause = stage_spells(deals, NOW, j)
        full_time, full_cause = stage_spells(deals[deals[f"entry_{j}"] <= NOW], 1e12, j)
        assert (time >= 0).all() and (full_cause > 0).all() and (time <= full_time + 1e-9).all()
        assert (full_cause[cause > 0] == cause[cause > 0]).all()


def test_fit_logit_matches_scikit_learn():
    s = snaps[snaps.q < 6]
    ours = fit_logit(design(s), s.y.to_numpy(), ridge=1.0)
    ref = LogisticRegression(C=1.0, max_iter=5000, tol=1e-10).fit(design(s), s.y)
    assert np.allclose(ours, np.r_[ref.intercept_, ref.coef_[0]], atol=2e-3)


def test_snapshot_contains_exactly_the_open_deals():
    s = snapshot(deals, 7)
    d = deals.set_index("deal").loc[s.deal]
    assert ((d.created <= 7 * Q) & (d.close > 7 * Q)).all() and len(s) == (
        (deals.created <= 7 * Q) & (deals.close > 7 * Q)
    ).sum()
    assert (s.days >= 0).all() and (s.days <= s.age + 1e-9).all() and (s.y <= s.eventual).all()


def test_forecast_uses_nothing_from_the_future():
    k = 8
    future = deals.copy()
    unknown = future.close > k * Q  # every outcome not yet known on the forecast day is rewritten
    future.loc[unknown, "won"] = ~future.loc[unknown, "won"]
    future = future[future.created <= k * Q]
    a, b = forecast_quarter(deals, k), forecast_quarter(future, k)
    for c in METHODS:
        assert np.allclose(a[c], b[c]), c


def test_error_range_has_nominal_coverage_for_normal_log_errors():
    rng = np.random.default_rng(2)
    r = rng.normal(-0.05, 0.2, (20_000, 6))
    lo_hi = np.array([error_range(1.0, row[:5]) for row in r[:4000]])
    assert abs(np.mean((np.exp(r[:4000, 5]) >= lo_hi[:, 0]) & (np.exp(r[:4000, 5]) <= lo_hi[:, 1])) - 0.80) < 0.03


def test_independent_range_brackets_the_point_forecast():
    s = scored[scored.q == 9]
    lo, hi = independent_range(s.amount.to_numpy(), s.p_logit.to_numpy())
    assert lo < (s.amount * s.p_logit).sum() < hi


def test_probabilities_are_valid():
    assert all(scored[c].between(0, 1).all() for c in METHODS) and not scored[list(METHODS)].isna().any().any()


def test_stale_rule_is_monotone():
    assert (
        stale.pipeline_removed.is_monotonic_decreasing
        and stale.eventual_revenue_removed.is_monotonic_decreasing
        and stale.pipeline_removed.iloc[-1] == 0
    )


def test_crm_overstates_every_quarter():
    assert (crm_q.overstatement_pct > 50).all() and crm_q.crm_forecast.sum() / crm_q.arrived.sum() > 1.9


def test_inspection_paradox_in_the_stage_table():
    assert (by_stage.won_eventually < by_stage.won_eventually_on_entering_stage - 0.1).all()
    assert (by_stage.crm_probability - by_stage.won_eventually_on_entering_stage).abs().iloc[2:].max() < 0.06


def test_idle_deals_rarely_close():
    assert by_idle.won_in_quarter.is_monotonic_decreasing and by_idle.won_in_quarter.iloc[0] > 0.25
    assert 0.2 < by_idle.pipeline_share.iloc[2:].sum() < 0.4 and by_idle.won_in_quarter.iloc[2:].max() < 0.02
    assert idle_curve.loc[0].to_numpy() == pytest.approx(by_stage.won_eventually_on_entering_stage.to_numpy(), abs=0.06)
    assert (idle_curve.loc[60] < 0.1).all() and (np.diff(idle_curve.to_numpy(), axis=0) <= 1e-9).all()


def test_finished_spells_only_overstate_and_aalen_johansen_does_not():
    assert (advance30["bias of finished-only, points"] > 4).all() and (
        advance30["Aalen-Johansen"] - advance30.truth
    ).abs().max() < 0.04


def test_three_corrections_in_the_score_table():
    bias, auc = score.total_bias_pct, score.auc
    assert (
        bias[METHODS["p_crm"]] > 90
        and 20 < bias[METHODS["p_stage"]] < 50
        and abs(bias[METHODS["p_aj"]] - bias[METHODS["p_stage"]]) < 10
    )
    assert abs(bias[METHODS["p_aj_seg"]]) < 15 and abs(bias[METHODS["p_logit"]]) < 10 and abs(bias[METHODS["p_gbm"]]) < 10
    assert auc[METHODS["p_aj"]] - auc[METHODS["p_stage"]] > 0.12 and auc[METHODS["p_gbm"]] > auc[METHODS["p_logit"]]
    assert (
        by_size.won_in_quarter.iloc[0] - by_size.won_in_quarter.iloc[-1] > 0.05
        and weighted.iloc[0] - weighted.iloc[1] > 0.02
    )


def test_ranges_across_forty_companies():
    cover = ranges.coverage_of_80pct_range
    assert cover["Independent deals"] < 0.65 and 0.74 < cover["Own past errors"] < 0.90 and len(study) == 240
    assert (
        ranges.median_width_pct_of_forecast["Own past errors"] / ranges.median_width_pct_of_forecast["Independent deals"]
        > 1.8
    )
    assert abs(accuracy["Logistic: mean bias, %"]) < 5 and accuracy["CRM: mean bias, %"] > 70


def test_rep_adjustment_recovers_true_skill():
    lucky = reps.loc[[f"Rep {chr(65 + i)}" for i in LUCKY]]
    assert (
        (lucky.rank_win_rate <= 3).all()
        and (lucky.rank_adjusted >= 6).all()
        and (lucky.referral_or_partner_share > 0.5).all()
    )
    assert (
        rank_corr["adjusted vs true skill"] > rank_corr["win rate vs true skill"] + 0.1
        and rank_corr["adjusted vs true skill"] > 0.85
    )


def test_sixty_day_rule_removes_pipeline_and_almost_no_revenue():
    rule = stale.loc["60 days"]
    assert (
        rule.pipeline_removed > 0.2
        and rule.eventual_revenue_removed < 0.03
        and stale.loc["90 days"].eventual_revenue_removed < 0.01
    )
    assert stale.coverage_ratio_after.iloc[-1] > rule.coverage_ratio_after


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **The forecast covers open deals only.** Revenue from deals created and won inside the quarter is a separate
#   stream. For short-cycle segments it is large and needs its own run-rate model.
# - **Twelve quarters, one team.** The range from past errors needs at least three earlier forecasts and is wide
#   with so few; it tightens only as history accumulates. The coverage figure comes from simulated companies
#   that share this notebook's assumptions about how much markets move.
# - **The chain assumes stages are independent given the current one.** Time in one stage does not inform time
#   in the next. Slow segments break this, which is why fitting by segment helped. A regression with frailty or
#   a discrete-time hazard model is the next step.
# - **Stage dates must be trustworthy.** Everything depends on when a deal entered its stage. In real CRMs reps
#   move deals in batches before reviews and push close dates. Data audit comes before modelling.
# - **Rep adjustment is observational.** Lead source, segment and size are adjusted for; territory, product mix
#   and account history are not. It is a better leaderboard, not a causal estimate of skill.
# - **The 60-day rule is a single cut-off.** Enterprise deals move at roughly half the speed of small ones, so a
#   production rule should scale the cut-off by segment.


# %% tags=["export"]
def records(frame: pd.DataFrame, key: str) -> list[dict]:
    return [
        {key: str(k)} | {c: (None if isinstance(v, float) and np.isnan(v) else float(v)) for c, v in row.items()}
        for k, row in frame.iterrows()
    ]


results = {
    "n_deals": int((deals.created > 0).sum()),
    "n_quarters": N_Q,
    "win_rate": float(deals.won.mean()),
    "median_cycle": float(np.median(deals.close - deals.created)),
    "open_deals": float(snaps.groupby("q").size().mean()),
    "open_value": float(snaps.groupby("q").amount.sum().mean()),
    "crm_q": records(crm_q, "quarter"),
    "by_stage": records(by_stage, "stage"),
    "by_idle": records(by_idle, "idle"),
    "advance30": records(advance30, "stage"),
    "idle_curve": {
        "days": list(range(0, 121, 3)),
        "stages": {name: win_within(curves, j, np.arange(0, 121, 3), W=W_now).tolist() for j, name in enumerate(STAGES)},
    },
    "crm_default": CRM_DEFAULT.tolist(),
    "by_q": records(by_q, "quarter"),
    "score": records(score, "method"),
    "methods": METHODS,
    "by_size": records(by_size, "size"),
    "weighted": [float(v) for v in weighted],
    "ranges": records(ranges, "range"),
    "accuracy": {k: float(v) for k, v in accuracy.items()},
    "main": records(main[["forecast", "crm", "ind_lo", "ind_hi", "err_lo", "err_hi", "arrived"]], "quarter"),
    "n_companies": int(study.seed.nunique()),
    "n_forecasts": len(study),
    "reps": records(reps, "rep"),
    "rank_corr": {k: float(v) for k, v in rank_corr.items()},
    "lucky": [f"Rep {chr(65 + i)}" for i in LUCKY],
    "stale": records(stale, "rule"),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da13_sales_pipeline.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | statsmodels {version('statsmodels')} | ran in {time.time() - T0:.0f} s"
)
