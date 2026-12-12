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
# # A model in production: knowing when it breaks, and when it has not
#
# **Question.** A churn model that worked at launch is still scoring customers two years later. Is it still
# right? How would anyone know before the business results show it, and when should it be retrained?
#
# **Why the obvious analysis fails.**
#
# - **"Watch the accuracy."** Whether a customer churned is known two months after they were scored. A model
#   that breaks today is measured as broken in two months, after sixty days of decisions.
# - **"Alarm when the inputs drift."** Most input drift is harmless: the customer mix changes and the model is
#   as good as before. A monitor that fires on every shift is switched off within a quarter. And the most
#   damaging change, a different relationship between inputs and outcome, moves no input at all.
# - **"Retrain every month."** A scheduled retrain learns from whatever arrived, including a month in which a
#   feed delivered days instead of months.
#
# **Approach.**
#
# 1. Simulate 24 months of scoring with three planted events: a harmless change in customer mix, a pipeline
#    bug in one feature, and a real change in customer behaviour.
# 2. Train and calibrate the model once, at launch.
# 3. Build the monitors: population stability index, written here and tested; an estimate of the model's AUC
#    that needs no labels; and a CUSUM chart on labels as they arrive late.
# 4. Score each monitor on what matters: did it fire for the harmful events, stay quiet for the harmless one,
#    and how many days of damage went by first.
# 5. Replay the two years under five retraining policies.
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
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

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
# ## 1 · Two years of scoring, with three events
#
# Every month 4,000 customers are scored for the chance that they leave within 60 days. Whether they did is
# known two months later. The true probability is a logistic function of six inputs:
#
# $$\operatorname{logit} \Pr(\text{churn}) = -1.6 - 0.035\,\text{tenure} + 0.022\,(\text{charge} - 70) + 0.35\,\text{tickets}
#   + 0.9\,\text{monthly contract} - 0.25 \log(\text{usage}) - 0.5\,\text{autopay}$$
#
# | Month | Event | Inputs change? | Relationship changes? | Harmful? |
# |---|---|---|---|---|
# | 7 onward | A new sales channel brings newer customers on monthly contracts | yes | no | no |
# | 11 and 12 | A feed delivers tenure in days instead of months | yes | no (the data is wrong) | yes |
# | 16 onward | A competitor's offer: price matters twice as much, autopay no longer protects | no | yes | yes |

# %%
FEATURES = ["tenure", "charge", "tickets", "monthly", "usage", "autopay"]
N_MONTH, MONTHS, DELAY = 4000, 24, 2
MIX_FROM, BUG_MONTHS, DRIFT_FROM = 7, (11, 12), 16


def make_month(month: int, seed: int, n: int = N_MONTH) -> pd.DataFrame:
    """Customers scored in `month` (1-based; months <= 0 are the pre-launch training period), with their outcome."""
    rng = np.random.default_rng(seed * 1000 + month + 500)
    new_channel = (rng.random(n) < 0.45) if month >= MIX_FROM else np.zeros(n, bool)
    tenure = np.where(new_channel, rng.gamma(1.2, 5.0, n), rng.gamma(2.5, 12.0, n))
    monthly = (rng.random(n) < np.where(new_channel, 0.85, 0.45)).astype(float)
    charge = rng.normal(70, 18, n).clip(20, 140)
    tickets = rng.poisson(0.6, n).astype(float)
    usage = rng.lognormal(3.0, 0.7, n)
    autopay = (rng.random(n) < 0.5).astype(float)
    drift = month >= DRIFT_FROM
    logit = (
        -1.6
        - 0.035 * tenure
        + (0.044 if drift else 0.022) * (charge - 70)
        + 0.35 * tickets
        + 0.9 * monthly
        - 0.25 * np.log(usage)
        - (0.0 if drift else 0.5) * autopay
    )
    p = expit(logit)
    df = pd.DataFrame(
        {
            "month": month,
            "tenure": tenure,
            "charge": charge,
            "tickets": tickets,
            "monthly": monthly,
            "usage": usage,
            "autopay": autopay,
            "p_true": p,
            "churn": (rng.random(n) < p).astype(int),
        }
    )
    if month in BUG_MONTHS:
        df["tenure"] *= 30.4  # days delivered where months were expected
    return df


launch = pd.concat([make_month(m, seed=10) for m in range(-7, 1)], ignore_index=True)  # eight months before launch
stream = {m: make_month(m, seed=10) for m in range(1, MONTHS + 1)}
print(
    f"launch data: {len(launch):,} customers, churn rate {launch.churn.mean():.1%} | production: {MONTHS} months of {N_MONTH:,} | labels arrive {DELAY} months after scoring"
)

# %% [markdown]
# ## 2 · The model at launch
#
# A gradient-boosted classifier trained on six pre-launch months and calibrated on the next two with a
# logistic map of its score (Platt scaling). Calibration matters more than usual here: section 3 estimates the
# model's performance from its own probabilities, which only works if "30%" means 30%.


# %%
def train_model(train: pd.DataFrame, calibrate: pd.DataFrame, seed: int = 0):
    """Boosted trees plus a Platt calibration. Returns a function frame -> calibrated churn probability."""
    gbm = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.06, max_depth=3, l2_regularization=1.0, random_state=seed
    ).fit(train[FEATURES], train.churn)
    raw = lambda d: gbm.decision_function(d[FEATURES])
    platt = LogisticRegression(C=1e6).fit(raw(calibrate).reshape(-1, 1), calibrate.churn)
    return lambda d: platt.predict_proba(raw(d).reshape(-1, 1))[:, 1]


fit_part, cal_part = launch[launch.month <= -2], launch[launch.month > -2]
model = train_model(fit_part, cal_part)
reference = cal_part.assign(score=model(cal_part))  # what the monitors compare every later month against
print(
    f"launch AUC on the calibration months: {roc_auc_score(reference.churn, reference.score):.3f} | mean predicted {reference.score.mean():.3f}, observed {reference.churn.mean():.3f}"
)

# %% [markdown]
# ## 3 · Three monitors
#
# **Population stability index.** Bin a variable by the deciles of the reference period and compare the share
# of customers in each bin, $\text{PSI} = \sum_b (q_b - p_b) \ln (q_b / p_b)$. It is a symmetrised
# Kullback-Leibler divergence. The folklore thresholds are 0.1 ("watch") and 0.25 ("act").
#
# **Estimated AUC, without labels.** If the probabilities are calibrated, each customer is a churner with
# probability $p_i$, and the AUC the model *should* have on this month's customers is
#
# $$\widehat{\text{AUC}} = \frac{\sum_{i,j} p_i (1 - p_j)\, \big[\mathbb 1(p_i > p_j) + \tfrac12 \mathbb 1(p_i = p_j)\big]}{\sum_i p_i \sum_j (1 - p_j)}$$
#
# This is confidence-based performance estimation. It answers "given who we are scoring now, how well should
# the model do?", which is the right question when the customer mix changes. It is blind, by construction, to a
# change in the relationship itself: it trusts the probabilities.
#
# **CUSUM on late labels.** When a month's outcomes arrive, $z_t = \sum_i (y_i - p_i) / \sqrt{\sum_i p_i (1 - p_i)}$
# is standard normal if the model is calibrated. A two-sided CUSUM, $C^\pm_t = \max(0,\ C^\pm_{t-1} \pm z_t - k)$
# with $k = 0.5$, accumulates small persistent departures and alarms when either side passes $h = 4$. After an
# alarm the chart restarts from zero.


# %%
def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index of `current` against `reference`, on the reference's quantile bins."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    p = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=len(edges) + 1) / len(reference)
    q = np.bincount(np.searchsorted(edges, current, side="right"), minlength=len(edges) + 1) / len(current)
    p, q = np.maximum(p, 1e-4), np.maximum(q, 1e-4)
    return float(((q - p) * np.log(q / p)).sum())


def estimated_auc(p: np.ndarray) -> float:
    """The AUC a calibrated model expects on these customers, from its probabilities alone."""
    order = np.argsort(p, kind="stable")
    ps = p[order]
    below = np.cumsum(1 - ps) - (1 - ps)  # mass of non-churners ranked strictly below, ignoring ties
    _, start, counts = np.unique(ps, return_index=True, return_counts=True)
    tie_mass = np.repeat(np.add.reduceat(1 - ps, start), counts)  # non-churner mass at the same score, self included
    below_strict = np.repeat(below[start], counts)
    return float((ps * (below_strict + 0.5 * tie_mass)).sum() / (ps.sum() * (1 - ps).sum()))


def cusum(z: np.ndarray, k: float = 0.5, h: float = 4.0, reset: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided CUSUM. Returns the upper path, the lower path and a boolean alarm series. After an alarm the chart restarts."""
    up, down, alarm, hi, lo = np.zeros(len(z)), np.zeros(len(z)), np.zeros(len(z), bool), 0.0, 0.0
    for t, v in enumerate(z):
        hi, lo = max(0.0, hi + v - k), max(0.0, lo - v - k)
        up[t], down[t], alarm[t] = hi, lo, hi > h or lo > h
        if alarm[t] and reset:
            hi = lo = 0.0
    return up, down, alarm


def monitor(score_fn, months=range(1, MONTHS + 1), ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per month: what each monitor would have shown, plus the truth that arrives later."""
    ref = reference if ref is None else ref
    rows = []
    for m in months:
        d = stream[m]
        s = score_fn(d)
        feature_psi = {f: psi(ref[f].to_numpy(), d[f].to_numpy()) for f in FEATURES}
        worst = max(feature_psi, key=feature_psi.get)
        rows.append({"month": m, "max feature PSI": feature_psi[worst], "feature": worst, "score PSI": psi(ref.score.to_numpy(), s), "estimated AUC": estimated_auc(s), "true AUC": roc_auc_score(d.churn, s),
                     "predicted churn": s.mean(), "observed churn": d.churn.mean(), "z": (d.churn - s).sum() / np.sqrt((s * (1 - s)).sum()), "log loss": -np.mean(d.churn * np.log(s) + (1 - d.churn) * np.log(1 - s))})  # fmt: skip
    out = pd.DataFrame(rows).set_index("month")
    out["cusum up"], out["cusum down"], out["cusum alarm"] = cusum(out.z.to_numpy())
    return out


log = monitor(model)
log["event"] = (
    ["none"] * (MIX_FROM - 1)
    + ["mix change"] * (BUG_MONTHS[0] - MIX_FROM)
    + ["pipeline bug"] * 2
    + ["mix change"] * (DRIFT_FROM - BUG_MONTHS[1] - 1)
    + ["behaviour change"] * (MONTHS - DRIFT_FROM + 1)
)
log[
    [
        "event",
        "max feature PSI",
        "feature",
        "score PSI",
        "estimated AUC",
        "true AUC",
        "predicted churn",
        "observed churn",
        "z",
        "cusum alarm",
    ]
].round(3)

# %%
fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5))
m = log.index
axes[0].plot(m, log["max feature PSI"].clip(upper=1.0), marker="o", ms=3, label="largest feature PSI (capped at 1)")
axes[0].plot(m, log["score PSI"].clip(upper=1.0), marker="s", ms=3, color="C1", label="score PSI")
axes[0].axhline(0.25, color=INK, lw=0.8, ls=":")
axes[0].set(title="Input and score drift", xlabel="month")
axes[1].plot(m, log["true AUC"], color=INK, lw=2, label="true AUC (known 2 months later)")
axes[1].plot(m, log["estimated AUC"], color="C0", marker="o", ms=3, label="estimated AUC (same day)")
axes[1].set(title="Is the model still ranking well?", xlabel="month", ylim=(0.45, 0.85))
axes[2].plot(m + DELAY, log["cusum up"], color="C1", label="observed above predicted")
axes[2].plot(m + DELAY, log["cusum down"], color="C2", label="observed below predicted")
axes[2].axhline(4.0, color=INK, lw=0.8, ls=":")
axes[2].set(title="CUSUM on labels, at the month they arrive", xlabel="month", yscale="symlog")
for ax in axes:
    for start in (MIX_FROM, BUG_MONTHS[0], DRIFT_FROM):
        ax.axvline(start - 0.5, color=INK, lw=0.5, alpha=0.5)
    ax.legend(frameon=False, fontsize=7)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Reading the three events off the charts:
# >
# > - **Mix change (month 7).** Tenure's PSI jumps to about 0.6 and the score PSI to 0.25 or more, and both stay
# >   there. Predicted churn rises from 7% to 10.5%, observed churn rises to 11%, and the AUC does not move. The
# >   customers changed; the model is fine. The estimated AUC says so on the same day.
# > - **Pipeline bug (months 11 and 12).** Tenure's PSI is 3.5. The model predicts 2.4% churn and 10% happens. The
# >   estimated AUC goes *up*, to 0.75, while the true AUC falls to 0.68: the estimate trusts probabilities
# >   that were computed from garbage.
# > - **Behaviour change (month 16).** No input moves. No drift statistic moves. The estimated AUC does not
# >   move. Predicted churn stays at 10.5% and 14.4% of customers leave. Only the labels show it, two months later.

# %% [markdown]
# ## 4 · Did the monitors do their job?
#
# **Why.** A monitor is a classifier of months. It has to be scored like one: which harmful events it caught,
# how late, and how often it fired when nothing was wrong. Five alarm rules are compared. "Days of damage" is
# the time between an event starting and the first alarm, counting the two months a label takes to arrive
# where the rule needs labels.


# %%
def gap_rule(d: pd.DataFrame) -> pd.Series:
    """The estimate and the score distribution disagree with the reference: something is wrong with the inputs."""
    return (d["score PSI"] > 0.25) & ((d["estimated AUC"] - reference_auc).abs() > 0.03)


reference_auc = estimated_auc(reference.score.to_numpy())
RULES = {
    "Any feature PSI above 0.25": lambda d: d["max feature PSI"] > 0.25,
    "Any feature PSI above 0.10": lambda d: d["max feature PSI"] > 0.10,
    "Any feature PSI above 1.0 (data-quality gate)": lambda d: d["max feature PSI"] > 1.0,
    "Estimated AUC falls 0.03 below launch": lambda d: d["estimated AUC"] < reference_auc - 0.03,
    "Score PSI above 0.25 and estimated AUC moves 0.03": gap_rule,
    "CUSUM on late labels": lambda d: d["cusum alarm"],
}  # fmt: skip
harmful = log.event.isin(["pipeline bug", "behaviour change"])


def first_alarm(alarm: pd.Series, start: int, end: int, lag: int) -> float:
    """Days from the start of an event to the first alarm. NaN if the rule never fires, or was already firing before the event."""
    if alarm[start - 1]:
        return np.nan  # a monitor that is already red carries no new information
    hits = [m for m in range(start, end + 1) if alarm[m]]
    return float(30 * (hits[0] - start + lag)) if hits else np.nan


rules = pd.DataFrame({name: {"months alarmed": int(rule(log).sum()), "alarms in harmless months": int((rule(log) & ~harmful).sum()), "harmless months": int((~harmful).sum()),
                             "days to detect the pipeline bug": first_alarm(rule(log), BUG_MONTHS[0], BUG_MONTHS[1], DELAY if "CUSUM" in name else 0),
                             "days to detect the behaviour change": first_alarm(rule(log), DRIFT_FROM, MONTHS, DELAY if "CUSUM" in name else 0)} for name, rule in RULES.items()}).T  # fmt: skip
rules

# %% [markdown]
# > **Insight.** The standard PSI alarm is red in 18 of 24 months, 7 of them harmless, and because it is already
# > red it carries no new signal when the bug arrives or when behaviour changes. Lowering the threshold to 0.10
# > changes nothing.
# >
# > Each of the other monitors does one job. A PSI above 1 is not drift, it is broken data: as a gate it fires
# > in exactly the two bug months, on the day. The label-free AUC estimate never fires, which is right for the
# > mix change and wrong for both harmful events. The CUSUM on late labels catches both harmful events with no
# > alarm in a harmless month, and it is 60 days late by construction.
# >
# > No single monitor is enough, and they fail in different directions. The stack that covers all three events
# > is a data-quality gate for the same day, the performance estimate to keep quiet about harmless drift, and a
# > label-based chart as the backstop.

# %% [markdown]
# ## 5 · What to do about it: five retraining policies
#
# **Why.** Detection is half of the job. The two years are replayed under five policies. Every retrain uses
# only customers whose outcome is known on the day of the retrain, and keeps the most recent labelled month for
# calibration.
#
# - **Never retrain.**
# - **Every month, all history.** The default pipeline.
# - **Every month, last six labelled months.**
# - **On alarm.** When the CUSUM fires, retrain on the labelled months since the estimated start of the change,
#   and keep retraining monthly for six months as post-change labels accumulate.
# - **On alarm, with a data-quality gate.** The same, and in addition months that fail a simple input check
#   (any feature PSI above 1) are neither scored with the model nor used for training: those customers get the
#   launch-period average instead, and the feed is fixed.
#
# The cost of a policy is its log-loss over the 24 months, and the share of churners in the top tenth of
# scores, which is what a retention team would actually use.


# %%
def top_decile_capture(y: np.ndarray, s: np.ndarray) -> float:
    return float(y[np.argsort(-s, kind="stable")[: len(y) // 10]].sum() / y.sum())


def replay(policy: str) -> pd.DataFrame:
    """Score every month with the model the policy would have had in production that month."""
    current, rows, up, down, change_start, retrains, recover_from, recover_until = model, [], 0.0, 0.0, None, 0, None, 0
    history = {m: launch[launch.month == m] for m in range(-7, 1)}
    for m in range(1, MONTHS + 1):
        d = stream[m]
        bad_feed = policy.endswith("gate") and max(psi(reference[f].to_numpy(), d[f].to_numpy()) for f in FEATURES) > 1.0
        s = np.full(len(d), reference.churn.mean()) if bad_feed else current(d)
        rows.append({"month": m, "log loss": -np.mean(d.churn * np.log(s) + (1 - d.churn) * np.log(1 - s)), "top decile capture": top_decile_capture(d.churn.to_numpy(), s + 1e-9 * np.arange(len(d))),
                     "auc": roc_auc_score(d.churn, s) if not bad_feed else 0.5, "retrained": False})  # fmt: skip
        if not bad_feed:
            history[m] = d.assign(score=s)
        arrived = m - DELAY  # the most recent month whose outcomes are known
        labelled = [k for k in history if k <= arrived]
        if policy.startswith("Every month"):
            use = labelled if "all history" in policy else labelled[-6:]
            current, retrains = (
                train_model(pd.concat([history[k] for k in use[:-1]]), history[use[-1]], seed=m),
                retrains + 1,
            )
            rows[-1]["retrained"] = True
        elif policy.startswith("On alarm"):
            if arrived >= 1 and arrived in history:
                a = history[arrived]
                z = (a.churn - a.score).sum() / np.sqrt((a.score * (1 - a.score)).sum())
                was_zero = up == 0 and down == 0
                up, down = max(0.0, up + z - 0.5), max(0.0, down - z - 0.5)
                if was_zero and (up > 0 or down > 0):
                    change_start = arrived  # the chart left zero here: the usual estimate of when the change began
                if up > 4 or down > 4:
                    recover_from, recover_until, up, down = change_start, m + 6, 0.0, 0.0
            use = [k for k in labelled if recover_from is not None and k >= recover_from]
            if (
                recover_from is not None and m <= recover_until and len(use) >= 2
            ):  # retrain monthly on post-change data while it accumulates
                current, retrains = (
                    train_model(pd.concat([history[k] for k in use[:-1]]), history[use[-1]], seed=m),
                    retrains + 1,
                )
                rows[-1]["retrained"] = True
                for k in history:
                    if k > arrived:
                        history[k] = history[k].assign(
                            score=current(history[k])
                        )  # months still waiting for labels are judged against the new model
    return pd.DataFrame(rows).set_index("month")


POLICIES = [
    "Never retrain",
    "Every month, all history",
    "Every month, last six labelled months",
    "On alarm",
    "On alarm, with a data-quality gate",
]
replays = {p: replay(p) for p in POLICIES}
phases = {"months 1-10": (1, 10), "bug, 11-12": (11, 12), "months 13-15": (13, 15), "after the change, 16-24": (16, 24)}
policies = pd.DataFrame({p: {"retrains": int(r.retrained.sum()), "log loss, all months": r["log loss"].mean()} | {f"log loss, {k}": r.loc[a:b, "log loss"].mean() for k, (a, b) in phases.items()}
                             | {"top-decile capture, all months": r["top decile capture"].mean(), "top-decile capture, 16-24": r.loc[16:, "top decile capture"].mean()} for p, r in replays.items()}).T  # fmt: skip
ideal = pd.Series(
    {
        m: -np.mean(stream[m].churn * np.log(stream[m].p_true) + (1 - stream[m].churn) * np.log(1 - stream[m].p_true))
        for m in stream
    }
)
print(f"log loss of the true probabilities (no model can beat this): {ideal.mean():.3f}")
policies

# %%
fig, ax = plt.subplots(figsize=(10.4, 3.4))
for j, p in enumerate(POLICIES):
    ax.plot(replays[p].index, replays[p]["log loss"].clip(upper=0.8), color=f"C{j}", marker="o", ms=3, label=p)
ax.plot(ideal.index, ideal, color=INK, lw=1, ls=":", label="true probabilities")
ax.set(xlabel="month", ylabel="log loss (capped at 0.8)", title="The same two years under five policies")
ax.legend(frameon=False, fontsize=7, ncol=3)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Retraining every month on all history is *worse* than never retraining (log-loss 0.323
# > against 0.320 over the two years). It scores the bug months badly, then learns from them when their labels
# > arrive, and is still paying in months 13 to 15 (0.327 against 0.301). A six-month window forgets the bug
# > sooner and ends about level with doing nothing.
# >
# > Retraining on alarm does the most for the behaviour change (0.362 after month 16, against 0.377 with no
# > retraining) with 8 retrains instead of 24, and catches 29% of churners in its top tenth against 26%. Without
# > a gate it also trains on the bugged months.
# >
# > The best policy overall is the one with a data-quality gate (0.311): during the bug it falls back to the
# > base rate instead of trusting the model, and it keeps the bugged months out of every later training set.
# > Most of its advantage comes from not learning the wrong thing.
# >
# > **Decision.**
# >
# > 1. **Gate the inputs before monitoring the model.** Range and unit checks on every feature, with an extreme
# >    PSI as the last line. A failed gate means: do not score with the model, do not train on the month.
# > 2. **Do not page anyone on PSI above 0.25.** Use a label-free performance estimate to decide whether a
# >    shift matters, and review drift weekly, not at 3 a.m.
# > 3. **Chart calibration on labels as they arrive.** It is the only monitor here that sees a change in
# >    behaviour. Its delay is the label delay, so anything that shortens that (a 30-day proxy for 60-day
# >    churn) is worth more than a better drift statistic.
# > 4. **Retrain on alarm, on post-change data, not on a calendar.**

# %% [markdown]
# ## 6 · Tests


# %%
def test_psi_is_zero_for_identical_samples_and_matches_a_hand_calculation():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0, abs=1e-12)
    ref, cur = np.r_[np.zeros(50), np.ones(50)], np.r_[np.zeros(80), np.ones(20)]
    assert psi(ref, cur, bins=2) == pytest.approx((0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5))


def test_psi_is_small_for_a_fresh_sample_and_large_for_a_shifted_one():
    rng = np.random.default_rng(1)
    a = rng.normal(size=4000)
    assert psi(a, rng.normal(size=4000)) < 0.02 < 0.25 < psi(a, rng.normal(0.8, 1, 4000))


def test_estimated_auc_equals_the_expected_auc_of_a_calibrated_model():
    rng = np.random.default_rng(2)
    p = rng.beta(2, 5, 20_000)
    realised = np.mean([roc_auc_score(y, p) for y in (rng.random((30, len(p))) < p).astype(int)])
    assert estimated_auc(p) == pytest.approx(realised, abs=0.004)


def test_estimated_auc_handles_ties_and_constants():
    assert estimated_auc(np.full(100, 0.3)) == pytest.approx(0.5)
    assert estimated_auc(np.r_[np.full(50, 0.999999), np.full(50, 0.000001)]) == pytest.approx(1.0, abs=1e-4)


def test_cusum_rarely_alarms_when_nothing_changed_and_fires_fast_when_something_did():
    rng = np.random.default_rng(3)
    false_alarm = np.mean([cusum(rng.normal(size=24))[2].any() for _ in range(2000)])
    detect = np.mean([np.argmax(cusum(rng.normal(1.5, 1, 24))[2]) + 1 for _ in range(500)])
    assert false_alarm < 0.12 and detect < 5


def test_launch_model_is_calibrated_before_any_event():
    quiet = log.loc[: MIX_FROM - 1]
    assert (quiet.z.abs() < 3).all() and abs((quiet["estimated AUC"] - quiet["true AUC"]).mean()) < 0.03


def test_every_retrain_uses_only_labels_that_had_arrived():
    r = replays["Every month, all history"]
    assert r.retrained.all() and replays["Never retrain"].retrained.sum() == 0 and replays["On alarm"].retrained.sum() < 24
    assert np.allclose(
        replays["Never retrain"]["log loss"], log["log loss"]
    )  # the replay with no retraining is the monitored model


def test_top_decile_capture_bounds():
    y = np.r_[np.ones(10), np.zeros(90)]
    assert top_decile_capture(y, y) == 1.0 and top_decile_capture(y, -y) == 0.0


def test_event_signatures():
    mix, bug, change = log.loc[MIX_FROM], log.loc[BUG_MONTHS[0]], log.loc[DRIFT_FROM]
    assert mix["max feature PSI"] > 0.25 and abs(mix.z) < 3 and abs(mix["estimated AUC"] - mix["true AUC"]) < 0.04
    assert bug["max feature PSI"] > 1 and bug.z > 10 and bug["estimated AUC"] > bug["true AUC"] + 0.03
    assert (
        abs(change["max feature PSI"] - log.loc[DRIFT_FROM - 1, "max feature PSI"]) < 0.1
        and change.z > 5
        and abs(change["estimated AUC"] - log.loc[DRIFT_FROM - 1, "estimated AUC"]) < 0.01
    )


def test_monitor_scorecard():
    r = rules
    assert r["alarms in harmless months"]["Any feature PSI above 0.25"] >= 5 and np.isnan(
        r["days to detect the pipeline bug"]["Any feature PSI above 0.25"]
    )
    assert (
        r["days to detect the pipeline bug"]["Any feature PSI above 1.0 (data-quality gate)"] == 0
        and r["months alarmed"]["Any feature PSI above 1.0 (data-quality gate)"] == 2
    )
    assert r["months alarmed"]["Estimated AUC falls 0.03 below launch"] == 0
    cus = r.loc["CUSUM on late labels"]
    assert (
        cus["alarms in harmless months"] == 0
        and cus["days to detect the pipeline bug"] == 60
        and cus["days to detect the behaviour change"] == 60
    )


def test_retraining_policy_claims():
    loss = policies["log loss, all months"]
    assert (
        loss["Every month, all history"] > loss["Never retrain"] > loss["On alarm, with a data-quality gate"] == loss.min()
    )
    assert (
        policies["log loss, months 13-15"]["Every month, all history"]
        > policies["log loss, months 13-15"]["Never retrain"] + 0.01
    )
    assert (
        policies["log loss, after the change, 16-24"]["On alarm"]
        < policies["log loss, after the change, 16-24"]["Never retrain"] - 0.005
    )
    assert (
        policies.retrains["On alarm"] < 12
        and policies["log loss, bug, 11-12"]["On alarm, with a data-quality gate"]
        < policies["log loss, bug, 11-12"]["Never retrain"]
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 7 · Limitations
#
# - **Three clean events.** Real drift is gradual, partial and overlapping, and a real bug affects 3% of rows,
#   not all of them. The scorecard method carries over; the detection delays would be longer.
# - **The label-free estimate needs calibration to hold.** It is right under a change of mix inside the range of
#   the training data and wrong otherwise, and nothing in the estimate itself says which case applies. Here it
#   was confidently wrong during the bug.
# - **One model family.** A linear model would have reacted to the unit bug far more violently than trees, which
#   clip at the last split. That changes how visible a bug is, not whether a gate is needed.
# - **Thresholds were not tuned on these 24 months,** and the CUSUM limits are textbook values. With one history
#   a tuned threshold would be fitted to three events.
# - **Costs are log-loss.** A retention team cares about offers sent and customers kept; the top-tenth capture
#   is reported for that reason, and it tells the same story with more noise.
# - **Retraining is refitting.** No feature work, no change of model class, no human review of what changed. In
#   practice an alarm should start an investigation, and the retrain is one possible outcome of it.


# %% tags=["export"]
def records(frame: pd.DataFrame, key: str) -> list[dict]:
    return [
        {key: str(k)}
        | {
            c: (
                None
                if isinstance(v, float) and np.isnan(v)
                else (v if isinstance(v, str) else (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)))
            )
            for c, v in row.items()
        }
        for k, row in frame.iterrows()
    ]


results = {
    "months": MONTHS,
    "n_month": N_MONTH,
    "delay": DELAY,
    "mix_from": MIX_FROM,
    "bug_months": list(BUG_MONTHS),
    "drift_from": DRIFT_FROM,
    "launch_auc": float(roc_auc_score(reference.churn, reference.score)),
    "reference_auc": reference_auc,
    "log": records(log, "month"),
    "rules": records(rules, "rule"),
    "policies": records(policies, "policy"),
    "ideal": float(ideal.mean()),
    "replays": {p: r["log loss"].round(4).tolist() for p, r in replays.items()},
    "ideal_by_month": ideal.round(4).tolist(),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds10_drift.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | ran in {time.time() - T0:.0f} s"
)
