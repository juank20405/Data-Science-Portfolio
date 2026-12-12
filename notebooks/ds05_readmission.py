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
# # Readmission risk: accurate, calibrated and fair
#
# **Question.** A hospital has nurses to phone one discharged patient in five during their first week at home.
# Which patients are likely to be back within 30 days, and can the score that picks them be trusted equally for
# every group of patients?
#
# **Why the obvious analysis fails.**
#
# - **"Fit a model and report the AUC."** One field in the extract is written after the patient has already
#   come back. A model that uses it scores 0.9 on paper and nothing in production.
# - **"Check that it is calibrated."** A score can be calibrated over all patients and wrong for one group of
#   them, when one of its inputs is recorded less completely for that group.
# - **"Run a fairness audit."** The usual fairness metrics cannot all hold at once when groups differ in risk,
#   so "is it fair?" has no answer until someone says which error matters. And every one of those metrics is
#   computed from the hospital's own record of who came back. If that record is itself less complete for one
#   group, the audit inherits the gap and reports that all is well.
# - **"Call everyone above a risk threshold."** At the price of a phone call the threshold is below almost every
#   patient's risk. The score does not decide who is worth calling. It rations nurses.
#
# **Approach.**
#
# 1. Simulate 60,000 discharges over two years with three planted problems: a leaked field, a predictor that is
#    under-recorded for uninsured patients, and an outcome that is under-recorded for the same patients.
# 2. Find the leak with a timestamp audit, not with intuition.
# 3. Write logistic regression from scratch (Newton's method, standard errors), check it against statsmodels,
#    and compare it with gradient boosting on a later period.
# 4. Measure calibration properly: in the large, slope, and by group.
# 5. Audit fairness on the recorded outcome, show why the metrics conflict, find the cause and fix it.
# 6. Audit again with a linked sample that sees readmissions to other hospitals, and correct the label.
# 7. Value each version of the score by readmissions prevented at the nurses' capacity.
#
# All data is simulated. Nothing here comes from an employer, a client or a real patient.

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
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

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
# ## 1 · Discharges, and what the records do not show
#
# Each row is one discharge. The true chance of a readmission within 30 days, to any hospital, is
#
# $$\operatorname{logit} p = -3.45 + 0.022\,(\text{age} - 60) + 0.45 \log(\text{days in hospital}) + 0.40\,\text{prior admissions}
#   + 0.28\,\text{chronic conditions} + 0.40\,\text{emergency} - (0.15 + 0.12\,\text{chronic})\,\text{follow-up booked} + 0.04\,(\text{medications} - 5)$$
#
# Three details matter later. The effect of length of stay is not linear. A booked follow-up visit protects
# chronically ill patients more than others. And earlier admissions are concentrated in a few patients: most
# have none, some have five (a gamma-Poisson count), as hospital use is in practice.
#
# Uninsured patients (15% of discharges) have no regular doctor. They arrive through the emergency room more
# often, leave with a follow-up visit less often, and use whichever hospital is nearest. That last fact produces
# two gaps in **this** hospital's records, and neither is visible from inside them:
#
# | What is true | What this hospital records | For insured patients | For uninsured patients |
# |---|---|---|---|
# | Admissions in the past year, anywhere | Admissions here | all of them | 30% of them |
# | Readmission within 30 days, anywhere | Readmission here | 92% of them | 75% of them |
#
# And one field is not what it seems. `case_manager_assigned` reads like something known at discharge. A few
# complex patients do get a case manager on the way out. Most of the assignments happen when a patient comes
# back.

# %%
FEATURES = ["age", "los", "prior", "chronic", "emergency", "followup", "meds"]
NICE = {
    "age": "Age (per year)",
    "los": "Days in hospital (per day)",
    "log_los": "Days in hospital (per log unit)",
    "prior": "Recorded admissions in the past year (each)",
    "chronic": "Chronic conditions (each)",
    "emergency": "Admitted through the emergency room",
    "followup": "Follow-up visit booked",
    "followup_x_chronic": "Follow-up booked, per chronic condition",
    "meds": "Medications (each)",
    "uninsured": "Records known to be incomplete (uninsured)",
    "prior_x_uninsured": "Recorded admissions, when records are incomplete (each)",
}
GROUPS = ["Private", "Public", "Uninsured"]
RECORDED_PRIOR = {
    "Private": 1.0,
    "Public": 1.0,
    "Uninsured": 0.30,
}  # share of earlier admissions that were to this hospital
RECORDED_OUTCOME = {"Private": 0.92, "Public": 0.92, "Uninsured": 0.75}  # share of readmissions that come back here
MONTHS, TRAIN_MONTHS = 24, 16
CAPACITY = 0.20  # the nurses can call one discharged patient in five
CALL_COST, READMISSION_COST, CALL_EFFECT = 40, 14_000, 0.20  # assumptions, used only in section 7


def true_logit(d: pd.DataFrame) -> np.ndarray:
    return (
        -3.45
        + 0.022 * (d.age - 60)
        + 0.45 * np.log(d.los)
        + 0.40 * d.prior_true
        + 0.28 * d.chronic
        + 0.40 * d.emergency
        - (0.15 + 0.12 * d.chronic) * d.followup
        + 0.04 * (d.meds - 5)
    ).to_numpy()


def make_discharges(n: int = 60_000, seed: int = 505) -> pd.DataFrame:
    """Discharges with the truth (any hospital) and what this hospital's system recorded."""
    rng = np.random.default_rng(seed)
    ins = rng.choice(GROUPS, n, p=[0.48, 0.37, 0.15])
    unins = ins == "Uninsured"
    age = np.clip(rng.normal(np.where(ins == "Public", 68, 52), 15), 18, 95).round()
    chronic = np.clip(rng.poisson(0.8 + (age - 18) / 35), 0, 7)
    d = pd.DataFrame(
        {
            "month": rng.integers(1, MONTHS + 1, n),
            "insurance": ins,
            "age": age,
            "los": np.clip(rng.gamma(2.2, 2.0, n), 1, 30).round(),
            "prior_true": np.minimum(rng.poisson(rng.gamma(0.8, (0.6 + 1.6 * unins) / 0.8)), 8),  # a few heavy users
            "chronic": chronic,
            "emergency": (rng.random(n) < np.where(unins, 0.75, 0.50)).astype(int),
            "followup": (rng.random(n) < np.where(unins, 0.35, 0.65)).astype(int),
            "meds": np.clip(rng.poisson(2 + 1.4 * chronic), 0, 20),
        }
    )
    d["p_true"] = expit(true_logit(d))
    d["readmit_true"] = (rng.random(n) < d.p_true).astype(int)
    d["prior"] = rng.binomial(d.prior_true, d.insurance.map(RECORDED_PRIOR).to_numpy())
    d["readmit"] = d.readmit_true * (rng.random(n) < d.insurance.map(RECORDED_OUTCOME).to_numpy())
    # the leak: a few case managers are assigned at discharge (day 0); most are assigned when the patient returns
    at_discharge = rng.random(n) < 0.06
    on_return = (d.readmit == 1) & (rng.random(n) < 0.80)
    d["case_manager_assigned"] = (at_discharge | on_return).astype(int)
    d["case_manager_day"] = np.where(
        at_discharge, 0, np.where(on_return, rng.integers(1, 31, n), np.nan)
    )  # day of the first assignment
    d["uninsured"] = unins.astype(int)
    return d.sort_values("month", kind="stable").reset_index(drop=True)


df = make_discharges()
train, test = df[df.month <= TRAIN_MONTHS].reset_index(drop=True), df[df.month > TRAIN_MONTHS].reset_index(drop=True)
overview = df.groupby("insurance").agg(
    discharges=("age", "size"),
    age=("age", "mean"),
    prior_true=("prior_true", "mean"),
    prior_recorded=("prior", "mean"),
    emergency=("emergency", "mean"),
    followup=("followup", "mean"),
    readmitted_anywhere=("readmit_true", "mean"),
    readmitted_here=("readmit", "mean"),
)
print(
    f"{len(df):,} discharges over {MONTHS} months | fit on months 1-{TRAIN_MONTHS} ({len(train):,}), tested on months {TRAIN_MONTHS + 1}-{MONTHS} ({len(test):,})"
)
print(f"readmitted within 30 days: {df.readmit_true.mean():.1%} anywhere, {df.readmit.mean():.1%} recorded here")
print(overview.to_string())

# %% [markdown]
# > **Insight.** From inside the hospital's records the three groups look alike on earlier admissions: 0.60,
# > 0.61 and 0.62 a year. In truth uninsured patients have 2.0. Their recorded readmission rate is 16.6% and
# > their true rate is 22.0%. Nothing in the extract hints at either gap.

# %% [markdown]
# ## 2 · A field that knows the answer
#
# Leakage is found by asking of every field: **could this value have been known at the moment the score is
# needed?** Two checks, both mechanical.
#
# - **A screen.** The AUC of each field on its own. A single administrative field that separates outcomes
#   better than age, diagnoses and history together is not a discovery. It is a timestamp problem.
# - **An audit.** For any field the screen flags, look at when its values were written.
#
# The AUC is computed here from its definition, the probability that a randomly chosen readmitted patient
# scores higher than a randomly chosen one who was not (ties count half), which is the Mann-Whitney statistic:
#
# $$\text{AUC} = \frac{\bar R_1 - (n_1 + 1)/2}{n_0}$$
#
# with $\bar R_1$ the mean rank of the scores of the $n_1$ readmitted patients among all $n_0 + n_1$.


# %%
def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve from ranks (ties get the average rank)."""
    y = np.asarray(y).astype(bool)
    ranks = stats.rankdata(score)
    return float((ranks[y].mean() - (y.sum() + 1) / 2) / (~y).sum())


screen = pd.Series(
    {f: max(a := auc(train.readmit, train[f]), 1 - a) for f in FEATURES + ["case_manager_assigned"]}
).sort_values(ascending=False)
print("AUC of each field on its own (training months):")
print(screen.to_string(float_format=lambda v: f"{v:.3f}"))
assigned = train[train.case_manager_assigned == 1]
after = float((assigned.case_manager_day > 0).mean())
as_of_discharge = (train.case_manager_day == 0).astype(int)
print(
    f"\ncase_manager_assigned: {len(assigned):,} assignments, {after:.0%} of them dated after the discharge (median day {assigned.case_manager_day[assigned.case_manager_day > 0].median():.0f})"
)
print(f"the same field rebuilt as of discharge day: AUC {auc(train.readmit, as_of_discharge):.3f}")

# %% [markdown]
# > **Insight.** On its own, `case_manager_assigned` has an AUC of 0.87. The best clinical field has 0.62.
# > Sixty per cent of its values were written after the discharge, typically on day 16. Rebuilt as it stood on
# > the day of discharge, the field has an AUC of 0.50. All of its signal was the outcome.
# >
# > **Decision.** Every field in the modelling extract carries a "known by" time, and the extract is built as of
# > the moment the score is needed. The field is dropped.

# %% [markdown]
# ## 3 · Logistic regression, from scratch
#
# The model is $\Pr(y = 1 \mid x) = \sigma(x^\top \beta)$. Its log-likelihood is concave, so Newton's method
# converges from zero in a handful of steps. With $p = \sigma(X\beta)$ and $W = \operatorname{diag}(p\,(1 - p))$:
#
# $$\beta \leftarrow \beta + (X^\top W X)^{-1} X^\top (y - p), \qquad \widehat{\operatorname{Var}}(\hat\beta) = (X^\top W X)^{-1}$$
#
# The same matrix that drives the iteration gives the standard errors. `fit_logistic` also takes an offset, a
# term with its coefficient fixed at 1, which section 4 needs.
#
# Three candidates are compared on months 17 to 24, which none of them has seen:
#
# 1. logistic regression on the seven fields as they are;
# 2. the same with two terms a clinician would suggest: the logarithm of length of stay, and follow-up
#    interacting with chronic conditions;
# 3. gradient boosting, which finds such shapes by itself.


# %%
def fit_logistic(
    X: np.ndarray, y: np.ndarray, offset: np.ndarray | None = None, iters: int = 50, tol: float = 1e-10
) -> dict:
    """Maximum-likelihood logistic regression by Newton's method. X must contain its own intercept column."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    offset = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    beta = np.zeros(X.shape[1])
    for it in range(1, iters + 1):
        p = expit(X @ beta + offset)
        information = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(information, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < tol:
            break
    p = expit(X @ beta + offset)
    cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    loglik = float(np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)))
    return dict(beta=beta, se=np.sqrt(np.diag(cov)), cov=cov, loglik=loglik, iterations=it)


TERMS = {
    "plain": FEATURES,
    "shaped": ["age", "log_los", "prior", "chronic", "emergency", "followup", "followup_x_chronic", "meds"],
    "fixed": [
        "age",
        "log_los",
        "prior",
        "chronic",
        "emergency",
        "followup",
        "followup_x_chronic",
        "meds",
        "uninsured",
        "prior_x_uninsured",
    ],
}


def design(d: pd.DataFrame, terms: list[str]) -> np.ndarray:
    """Design matrix with an intercept; derived terms are built here so that train and test get the same recipe."""
    cols = {
        "log_los": np.log(d.los),
        "followup_x_chronic": d.followup * d.chronic,
        "prior_x_uninsured": d.prior * d.uninsured,
    }
    return np.column_stack([np.ones(len(d))] + [np.asarray(cols[t] if t in cols else d[t], float) for t in terms])


def predict(model: dict, d: pd.DataFrame, terms: list[str]) -> np.ndarray:
    return expit(design(d, terms) @ model["beta"])


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


y_train, y_test = train.readmit.to_numpy(), test.readmit.to_numpy()
MODELS = {name: fit_logistic(design(train, TERMS[name]), y_train) for name in ("plain", "shaped")}
SCORES = {
    "Logistic regression, seven fields": predict(MODELS["plain"], test, TERMS["plain"]),
    "Logistic regression, two shaped terms": predict(MODELS["shaped"], test, TERMS["shaped"]),
}
gbm = HistGradientBoostingClassifier(
    max_iter=500,
    learning_rate=0.05,
    max_leaf_nodes=8,
    min_samples_leaf=100,
    early_stopping=True,
    validation_fraction=0.15,
    random_state=0,
).fit(train[FEATURES], y_train)
SCORES["Gradient boosting"] = gbm.predict_proba(test[FEATURES])[:, 1]
leaky = fit_logistic(design(train, FEATURES + ["case_manager_assigned"]), y_train)
SCORES["With the leaked field"] = predict(leaky, test, FEATURES + ["case_manager_assigned"])
ceiling = (
    test.p_true.to_numpy() * test.insurance.map(RECORDED_OUTCOME).to_numpy()
)  # the best any model of the recorded outcome could do
SCORES["Ceiling: the true recorded risk"] = ceiling
compare = pd.DataFrame(
    {
        name: {"AUC": auc(y_test, s), "Brier": brier(y_test, s), "log-loss": log_loss(y_test, s)}
        for name, s in SCORES.items()
    }
).T
print(
    f"Newton's method converged in {MODELS['shaped']['iterations']} iterations | test period: {len(test):,} discharges, {y_test.mean():.1%} recorded readmissions"
)
print(compare.to_string(float_format=lambda v: f"{v:.4f}"))


def paired_bootstrap(
    y: np.ndarray, a: np.ndarray, b: np.ndarray, metric, draws: int = 400, seed: int = 0
) -> tuple[float, float, float]:
    """Difference metric(a) - metric(b) on the same patients, with a 95% percentile interval."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        diffs.append(metric(y[i], a[i]) - metric(y[i], b[i]))
    return float(metric(y, a) - metric(y, b)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


gain_gbm = paired_bootstrap(y_test, SCORES["Gradient boosting"], SCORES["Logistic regression, seven fields"], auc)
gain_shape = paired_bootstrap(y_test, SCORES["Gradient boosting"], SCORES["Logistic regression, two shaped terms"], auc)
print(
    f"\nAUC, gradient boosting minus logistic on seven fields:   {gain_gbm[0]:+.4f}  (95% interval {gain_gbm[1]:+.4f} to {gain_gbm[2]:+.4f})"
)
print(
    f"AUC, gradient boosting minus logistic with shaped terms: {gain_shape[0]:+.4f}  (95% interval {gain_shape[1]:+.4f} to {gain_shape[2]:+.4f})"
)

# %% [markdown]
# The shaped model is the one carried forward. Its coefficients are odds ratios a clinician can read, with
# intervals from the Newton fit.

# %%
m = MODELS["shaped"]
odds = pd.DataFrame(
    {
        "odds ratio": np.exp(m["beta"][1:]),
        "low": np.exp(m["beta"][1:] - 1.96 * m["se"][1:]),
        "high": np.exp(m["beta"][1:] + 1.96 * m["se"][1:]),
        "truth": np.exp([0.022, 0.45, 0.40, 0.28, 0.40, -0.15, -0.12, 0.04]),
    },
    index=[NICE[t] for t in TERMS["shaped"]],
)
print(odds.to_string(float_format=lambda v: f"{v:.3f}"))

# %% [markdown]
# > **Insight.** Newton's method converges in seven iterations and reproduces statsmodels to six decimals (see
# > the tests).
# >
# > - **The leak is worth 0.19 of AUC on paper:** 0.93 with the field, against a ceiling of 0.74 for any honest
# >   model of this outcome.
# > - **Gradient boosting does not beat logistic regression.** 0.722 against 0.725 with the two shaped terms: a
# >   difference of -0.004, interval -0.006 to -0.001. The seven-field model is at 0.724.
# > - **The ceiling is close.** The true recorded risk itself scores 0.737. Readmission is mostly not predictable
# >   from what is known at discharge, and no algorithm changes that.
# > - **One odds ratio is off.** A booked follow-up looks more protective than it is: 0.77 (0.68 to 0.86) where
# >   the truth is 0.86. Something correlated with follow-up is missing from the model. Section 5 finds it.
# >
# > **Decision.** The logistic model with two shaped terms goes forward: nine numbers, each with an interval
# > and a clinical reading.

# %% [markdown]
# ## 4 · When it says 20%, do 20% come back?
#
# Ranking is not enough: the score will be read as a probability. Three measurements, in increasing detail
# (Van Calster et al., 2019):
#
# - **Calibration in the large.** Observed readmissions divided by expected (O/E). Formally, the intercept $a$
#   in $\operatorname{logit} \Pr(y) = a + \operatorname{logit}(\hat p)$, with the slope fixed at 1.
# - **Calibration slope.** The $b$ in $\operatorname{logit} \Pr(y) = a + b \operatorname{logit}(\hat p)$. Below 1,
#   predictions are too extreme (overfitting); above 1, too timid.
# - **The curve,** by tenth of predicted risk, and its average gap, the expected calibration error (ECE).
#
# All three are computed with the Newton routine above.


# %%
def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """O/E, calibration intercept (slope fixed at 1), calibration slope, ECE and the table behind the curve."""
    p, y = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9), np.asarray(y, float)
    lp = logit(p)
    large = fit_logistic(np.ones((len(y), 1)), y, offset=lp)
    slope = fit_logistic(np.column_stack([np.ones(len(y)), lp]), y)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    table = (
        pd.DataFrame({"bin": which, "p": p, "y": y})
        .groupby("bin")
        .agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    )
    table["se"] = np.sqrt(table.observed * (1 - table.observed) / table.n)
    return dict(
        oe=float(y.mean() / p.mean()),
        intercept=float(large["beta"][0]),
        intercept_se=float(large["se"][0]),
        slope=float(slope["beta"][1]),
        slope_se=float(slope["se"][1]),
        ece=float((table.n * (table.predicted - table.observed).abs()).sum() / table.n.sum()),
        table=table,
    )


def calibration_row(c: dict) -> dict:
    return {
        "O/E": c["oe"],
        "intercept": c["intercept"],
        "intercept SE": c["intercept_se"],
        "slope": c["slope"],
        "slope SE": c["slope_se"],
        "ECE": c["ece"],
    }


shaped = SCORES["Logistic regression, two shaped terms"]
CAL = {
    name: calibration(SCORES[name], y_test)
    for name in ("Logistic regression, two shaped terms", "Gradient boosting", "With the leaked field")
}
print("calibration on the test period, all patients:")
print(pd.DataFrame({name: calibration_row(c) for name, c in CAL.items()}).T.to_string(float_format=lambda v: f"{v:.3f}"))
by_group = pd.DataFrame(
    {
        g: calibration_row(calibration(shaped[(test.insurance == g).to_numpy()], y_test[(test.insurance == g).to_numpy()]))
        for g in GROUPS
    }
).T
by_group.insert(0, "predicted", [shaped[(test.insurance == g).to_numpy()].mean() for g in GROUPS])
by_group.insert(1, "recorded", [y_test[(test.insurance == g).to_numpy()].mean() for g in GROUPS])
print("\nthe shaped logistic model, by insurance:")
print(by_group.to_string(float_format=lambda v: f"{v:.3f}"))

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
t = CAL["Logistic regression, two shaped terms"]["table"]
axes[0].errorbar(t.predicted * 100, t.observed * 100, yerr=196 * t.se, fmt="o-", color="C0", ms=4, lw=1.5, capsize=2)
axes[0].set(title="All patients", xlabel="Predicted readmission (%)", ylabel="Recorded readmission (%)")
for g, colour in zip(GROUPS, ("C0", "C2", "C1")):
    mask = (test.insurance == g).to_numpy()
    t = calibration(shaped[mask], y_test[mask], bins=8)["table"]
    axes[1].errorbar(
        t.predicted * 100, t.observed * 100, yerr=196 * t.se, fmt="o-", color=colour, ms=4, lw=1.5, capsize=2, label=g
    )
axes[1].set(title="By insurance", xlabel="Predicted readmission (%)")
axes[1].legend(fontsize=8.5)
for ax in axes:
    ax.plot([0, 45], [0, 45], color=INK, lw=0.8, ls=":")
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** Over all patients the model is calibrated by every measure: O/E 0.995, slope 1.03 (SE 0.03),
# > ECE 0.004. By insurance it is not. Private patients are over-predicted by 10%. Uninsured patients are
# > under-predicted by 24%: the model says 12.8% and 15.9% come back. The overall figure is an average of two
# > errors with opposite signs.

# %% [markdown]
# ## 5 · Is it equally right for every group?
#
# The audit uses the decision the score is for: the nurses call the top fifth. For each group it reports
#
# - **O/E**, calibration within the group;
# - **share reached**: of the patients who did come back, how many were on the call list (the true-positive rate);
# - **false-positive rate**: of those who did not come back, how many were called;
# - **precision**: of those called, how many came back.
#
# **These cannot all be equal across groups.** For any group with base rate $\pi$, the three error measures are
# tied together (Chouldechova, 2017):
#
# $$\text{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}$$
#
# If two groups have different base rates and the score is equally precise for both, their true-positive and
# false-positive rates must differ. A fairness audit therefore starts by choosing. Here the intervention helps
# the person who receives it, so the error that matters is a patient at high risk whom the score ranks low.
# That is calibration within groups: the same score should mean the same risk whoever the patient is.


# %%
def audit(p: np.ndarray, y: np.ndarray, groups: pd.Series, capacity: float = CAPACITY) -> pd.DataFrame:
    """Group-level audit of a score used to call the top `capacity` share of patients."""
    cut = np.quantile(p, 1 - capacity)
    rows = {}
    for g in GROUPS:
        mask = (groups == g).to_numpy()
        yy, called = y[mask].astype(bool), p[mask] >= cut
        rows[g] = {
            "base rate": yy.mean(),
            "predicted": p[mask].mean(),
            "O/E": yy.mean() / p[mask].mean(),
            "share called": called.mean(),
            "share reached (TPR)": called[yy].mean(),
            "false-positive rate": called[~yy].mean(),
            "precision (PPV)": yy[called].mean(),
        }
    return pd.DataFrame(rows).T


audit_before = audit(shaped, y_test, test.insurance)
print("audit of the shaped model against the recorded outcome, calling the top fifth:")
print(audit_before.to_string(float_format=lambda v: f"{v:.3f}"))
identity = (
    audit_before["base rate"]
    / (1 - audit_before["base rate"])
    * (1 - audit_before["precision (PPV)"])
    / audit_before["precision (PPV)"]
    * audit_before["share reached (TPR)"]
)
print("\nfalse-positive rate implied by the identity: " + ", ".join(f"{g} {v:.3f}" for g, v in identity.items()))

# %% [markdown]
# > **Insight.** Calling the top fifth, the model reaches 37% of the private patients who return, 51% of the
# > public and 44% of the uninsured. False-positive rates are 12%, 23% and 17%, precision 25%, 27% and 33%. All
# > three measures differ between groups, and the identity reproduces each false-positive rate exactly. Making
# > one of them equal would move the others.
# >
# > The measure chosen above is the one that fails: O/E for uninsured patients is 1.24.

# %% [markdown]
# ### The cause, and three candidate fixes
#
# The model is too low for uninsured patients. Insurance is not one of its inputs, so the usual first
# suggestion, "remove the sensitive attribute", has already been tried. The cause is an input that means
# something different for this group: the hospital sees about a third of an uninsured patient's earlier
# admissions.
#
# 1. **Add the group as an intercept.** Corrects the average and nothing else.
# 2. **Add the group and let recorded admissions count differently within it.** This says what is actually
#    wrong with the data: for these patients a recorded admission is a sample of a longer history.
# 3. **Leave the model alone and lower the threshold for the group** until the same share of its readmitted
#    patients is reached as elsewhere (equal opportunity, Hardt et al., 2016).

# %%
MODELS["intercept"] = fit_logistic(design(train, TERMS["shaped"] + ["uninsured"]), y_train)
MODELS["fixed"] = fit_logistic(design(train, TERMS["fixed"]), y_train)
with_intercept = predict(MODELS["intercept"], test, TERMS["shaped"] + ["uninsured"])
fixed = predict(MODELS["fixed"], test, TERMS["fixed"])
SCORES["Logistic regression, fixed"] = fixed
audit_intercept, audit_after = audit(with_intercept, y_test, test.insurance), audit(fixed, y_test, test.insurance)
names = TERMS["fixed"]
b, se = MODELS["fixed"]["beta"], MODELS["fixed"]["se"]
i_prior, i_inter = 1 + names.index("prior"), 1 + names.index("prior_x_uninsured")
slope_unins = b[i_prior] + b[i_inter]
slope_unins_se = float(
    np.sqrt(
        MODELS["fixed"]["cov"][i_prior, i_prior]
        + MODELS["fixed"]["cov"][i_inter, i_inter]
        + 2 * MODELS["fixed"]["cov"][i_prior, i_inter]
    )
)
print(
    f"log-odds per recorded admission: insured {b[i_prior]:.3f} (SE {se[i_prior]:.3f}), uninsured {slope_unins:.3f} (SE {slope_unins_se:.3f}); the truth per real admission is 0.400"
)
print(
    f"likelihood-ratio test of the two added terms: chi2 = {2 * (MODELS['fixed']['loglik'] - MODELS['shaped']['loglik']):.1f} on 2 df, p = {stats.chi2.sf(2 * (MODELS['fixed']['loglik'] - MODELS['shaped']['loglik']), 2):.1e}"
)


def equal_opportunity_calls(p: np.ndarray, y: np.ndarray, groups: pd.Series, capacity: float = CAPACITY) -> np.ndarray:
    """Who is called when each group gets its own threshold, chosen so that every group has the same TPR at the same total capacity."""
    masks = {g: (groups == g).to_numpy() for g in GROUPS}

    def calls_at(tpr: float) -> np.ndarray:
        called = np.zeros(len(p), bool)
        for g, mask in masks.items():
            cut = np.quantile(p[mask & (y == 1)], 1 - tpr)
            called |= mask & (p >= cut)
        return called

    lo, hi = 0.0, 1.0
    for _ in range(40):  # bisection on the common TPR until the list has the right length
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if calls_at(mid).mean() < capacity else (lo, mid)
    return calls_at((lo + hi) / 2)


def audit_calls(called: np.ndarray, p: np.ndarray, y: np.ndarray, groups: pd.Series) -> pd.DataFrame:
    rows = {}
    for g in GROUPS:
        mask = (groups == g).to_numpy()
        yy = y[mask].astype(bool)
        rows[g] = {
            "O/E": yy.mean() / p[mask].mean(),
            "share called": called[mask].mean(),
            "share reached (TPR)": called[mask][yy].mean(),
            "precision (PPV)": yy[called[mask]].mean(),
        }
    return pd.DataFrame(rows).T


eo_calls = equal_opportunity_calls(shaped, y_test, test.insurance)
audit_eo = audit_calls(eo_calls, shaped, y_test, test.insurance)
fixes = pd.concat(
    {
        "No fix": audit_before[["O/E", "share called", "share reached (TPR)", "precision (PPV)"]],
        "1 · group intercept": audit_intercept[["O/E", "share called", "share reached (TPR)", "precision (PPV)"]],
        "2 · group and its own slope": audit_after[["O/E", "share called", "share reached (TPR)", "precision (PPV)"]],
        "3 · group thresholds": audit_eo,
    }
)
reached = {
    "No fix": y_test[shaped >= np.quantile(shaped, 1 - CAPACITY)].sum(),
    "1 · group intercept": y_test[with_intercept >= np.quantile(with_intercept, 1 - CAPACITY)].sum(),
    "2 · group and its own slope": y_test[fixed >= np.quantile(fixed, 1 - CAPACITY)].sum(),
    "3 · group thresholds": y_test[eo_calls].sum(),
}
print("\nthe audit under each fix (recorded outcome, top fifth called):")
print(fixes.to_string(float_format=lambda v: f"{v:.3f}"))
print(
    "\nrecorded readmissions on the call list: "
    + " | ".join(f"{k}: {v:,} ({v / y_test.sum():.1%})" for k, v in reached.items())
)
print(
    f"AUC within the uninsured group: no fix {auc(y_test[test.uninsured == 1], shaped[test.uninsured == 1]):.3f}, group intercept {auc(y_test[test.uninsured == 1], with_intercept[test.uninsured == 1]):.3f}, own slope {auc(y_test[test.uninsured == 1], fixed[test.uninsured == 1]):.3f}"
)
proxies = pd.DataFrame(
    {
        "before the fix": np.exp(
            MODELS["shaped"]["beta"][[1 + TERMS["shaped"].index(t) for t in ("followup", "emergency")]]
        ),
        "after the fix": np.exp(MODELS["fixed"]["beta"][[1 + TERMS["fixed"].index(t) for t in ("followup", "emergency")]]),
        "truth": np.exp([-0.15, 0.40]),
    },
    index=["Follow-up visit booked (odds ratio)", "Admitted through the emergency room (odds ratio)"],
)
print("\ntwo fields that are more common or rarer among uninsured patients:")
print(proxies.to_string(float_format=lambda v: f"{v:.3f}"))

# %% [markdown]
# > **Insight.**
# >
# > - **A group intercept does most of the work.** O/E for uninsured patients goes from 1.24 to 0.93, and the
# >   share of their returning patients on the call list from 44% to 63%. On about 480 events an O/E of 0.93 is
# >   within noise of 1.
# > - **The group's own slope is real and matters less.** A recorded admission is worth 0.58 log-odds for an
# >   uninsured patient and 0.39 for an insured one (likelihood-ratio chi-square 160 on 2 degrees of freedom).
# >   For these patients each admission the hospital saw stands for one and a half. That improves the ranking
# >   inside the group (AUC 0.714 to 0.719) and changes the totals by nothing measurable.
# > - **The model had been using proxies.** Before the fix a booked follow-up had an odds ratio of 0.77 and an
# >   emergency admission 1.57. After it they are 0.84 and 1.48, against true values of 0.86 and 1.49. Without the
# >   group in the model, "no follow-up" and "came through the emergency room" were partly standing in for it.
# > - **Group thresholds treat the symptom.** They equalise the share reached at 44.5% in every group, put fewer
# >   returning patients on the list than doing nothing (1,081 against 1,087), and leave the uninsured group's
# >   predictions as wrong as they were.
# >
# > **Decision.** Fix 2. Insurance status enters the model as what it is here: a flag that the patient's history
# > is incomplete.

# %% [markdown]
# ## 6 · The audit the hospital's own data cannot do
#
# Every number in sections 3 to 5 was computed against **readmission to this hospital**. That is the outcome
# the hospital has. It is not the outcome the programme exists to prevent, and it is missing for a patient who
# comes back somewhere else. No audit computed from the recorded outcome can detect a gap in the recorded
# outcome (Obermeyer et al., 2019, found a commercial risk score that was fair by every such measure and
# halved the number of Black patients flagged for extra care, because it predicted cost and not illness).
#
# The check needs outside data. Here that is a **linked sample**: 5,000 discharges from the training period,
# matched to a regional database that sees every hospital. In the simulation the link is simply the true
# outcome for those rows.
#
# If a readmission is recorded here with probability $s_g$ that depends on the patient's group and not
# otherwise on the patient, then $\Pr(\text{recorded} \mid x, g) = s_g \Pr(\text{readmitted} \mid x)$, and a model of the
# recorded outcome is corrected by dividing by $s_g$. The linked sample estimates $s_g$ as the share of true
# readmissions that the hospital recorded.


# %%
def wilson(k: int, n: int, z: float = float(stats.norm.ppf(0.975))) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    centre, half = (k + z**2 / 2) / (n + z**2), z * np.sqrt(k * (n - k) / n + z**2 / 4) / (n + z**2)
    return float(centre - half), float(centre + half)


def capture_rates(sample: pd.DataFrame) -> pd.DataFrame:
    """Share of true readmissions that this hospital recorded, by group, with Wilson intervals."""
    rows = {}
    for g in GROUPS:
        came_back = sample[(sample.insurance == g) & (sample.readmit_true == 1)]
        k, n = int(came_back.readmit.sum()), len(came_back)
        rows[g] = {
            "true readmissions in the sample": n,
            "recorded here": k,
            "capture rate": k / n,
            "low": wilson(k, n)[0],
            "high": wilson(k, n)[1],
            "truth": RECORDED_OUTCOME[g],
        }
    return pd.DataFrame(rows).T


N_LINKED = 5_000
linked = train.sample(N_LINKED, random_state=7)
capture = capture_rates(linked)
print(
    f"linked sample: {N_LINKED:,} discharges, {int(linked.readmit_true.sum()):,} readmitted anywhere, {int(linked.readmit.sum()):,} recorded here"
)
print(capture.to_string(float_format=lambda v: f"{v:.3f}"))
s_hat = test.insurance.map(capture["capture rate"]).to_numpy(float)
corrected = np.clip(fixed / s_hat, 0, 0.999)
SCORES["Fixed and corrected for the label"] = corrected
y_true = test.readmit_true.to_numpy()
direct = fit_logistic(design(linked, TERMS["fixed"]), linked.readmit_true.to_numpy())
SCORES["Fitted on the linked sample only"] = predict(direct, test, TERMS["fixed"])
truth_rows = {}
for name in (
    "Logistic regression, two shaped terms",
    "Logistic regression, fixed",
    "Fixed and corrected for the label",
    "Fitted on the linked sample only",
):
    s = SCORES[name]
    truth_rows[name] = {
        "AUC": auc(y_true, s),
        "log-loss": log_loss(y_true, s),
        **{
            f"O/E {g}": y_true[(test.insurance == g).to_numpy()].mean() / s[(test.insurance == g).to_numpy()].mean()
            for g in GROUPS
        },
    }
against_truth = pd.DataFrame(truth_rows).T
print("\nagainst readmission to ANY hospital (which the hospital cannot see outside the linked sample):")
print(against_truth.to_string(float_format=lambda v: f"{v:.3f}"))

# %%
sizes = [250, 500, 1000, 2000, 5000, 10000, 20000]
rng = np.random.default_rng(11)
spread = []
for n_link in sizes:
    est = [
        capture_rates(train.iloc[rng.choice(len(train), n_link, replace=False)]).loc["Uninsured", "capture rate"]
        for _ in range(60)
    ]
    spread.append(
        {
            "linked discharges": n_link,
            "mean": np.mean(est),
            "low": np.percentile(est, 2.5),
            "high": np.percentile(est, 97.5),
        }
    )
spread = pd.DataFrame(spread).set_index("linked discharges")
spread["O/E of the corrected score, uninsured: low"] = spread.low / RECORDED_OUTCOME["Uninsured"]
spread["high"] = spread.high
spread["O/E of the corrected score, uninsured: high"] = spread.high / RECORDED_OUTCOME["Uninsured"]
print("capture rate of uninsured readmissions estimated from linked samples of different sizes (60 draws each):")
print(spread.to_string(float_format=lambda v: f"{v:.3f}"))
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
stages = [
    ("Fixed model\nrecorded outcome", fixed, y_test),
    ("Fixed model\ntrue outcome", fixed, y_true),
    ("Corrected\ntrue outcome", corrected, y_true),
]
width = 0.25
for j, (g, colour) in enumerate(zip(GROUPS, ("C0", "C2", "C1"))):
    mask = (test.insurance == g).to_numpy()
    axes[0].bar(
        np.arange(3) + (j - 1) * width,
        [yy[mask].mean() / s[mask].mean() for _, s, yy in stages],
        width,
        color=colour,
        label=g,
    )
axes[0].axhline(1, color=INK, lw=0.8, ls=":")
axes[0].set(
    xticks=range(3), xticklabels=[s[0] for s in stages], ylabel="Observed / expected", title="The same model, audited twice"
)
axes[0].legend(fontsize=8.5)
axes[1].fill_between(spread.index, spread.low, spread.high, color="C1", alpha=0.25, lw=0)
axes[1].plot(spread.index, spread["mean"], "o-", color="C1", ms=4)
axes[1].axhline(RECORDED_OUTCOME["Uninsured"], color=INK, lw=0.8, ls=":")
axes[1].set(
    xscale="log",
    xlabel="Discharges in the linked sample",
    ylabel="Estimated capture rate, uninsured",
    title="How large a linked sample?",
    xticks=sizes,
    xticklabels=[f"{s:,}" for s in sizes],
)
axes[1].tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** The fixed model passed the audit of section 5. Against readmission to any hospital it fails
# > it: observed over expected is 1.24 for uninsured patients, 1.08 and 1.13 for the others. The audit and the
# > model were both built on the same incomplete outcome, so they agreed.
# >
# > - The linked sample puts the hospital's capture of uninsured readmissions at 78.5% (72% to 84%), against 93%
# >   for insured patients. The planted values are 75% and 92%.
# > - Dividing by the capture rate brings O/E to 0.98 for uninsured patients, and to 1.00 and 1.06 for the others.
# > - A model fitted on the 5,000 linked outcomes alone is almost as good (AUC 0.735 against 0.738). The
# >   corrected model keeps the precision of 40,000 records and borrows only one number per group from the link.
# > - That one number needs a real sample. From 1,000 linked discharges the uninsured capture rate comes out
# >   anywhere between 0.59 and 0.89. From 5,000 it is 0.69 to 0.80, and from 20,000 it is 0.74 to 0.78.

# %% [markdown]
# ## 7 · Who gets the call
#
# A call costs about \\$40 of a nurse's time. A readmission costs about \\$14,000. If a call prevents one
# readmission in five among the patients called (an assumption, and the weakest number in this notebook), a
# call is worth making whenever
#
# $$0.20 \times p \times \$14{,}000 > \$40 \quad\Longleftrightarrow\quad p > 1.4\%$$
#
# Every version of the score is valued the same way: rank the test-period patients, call the top fifth, count
# the readmissions to **any** hospital among them, and take one in five as prevented.


# %%
def programme(score: np.ndarray, capacity: float = CAPACITY) -> dict:
    """What calling the top `capacity` share by `score` achieves on the test period, per 10,000 discharges."""
    k = int(round(capacity * len(score)))
    called = np.zeros(len(score), bool)
    called[np.argsort(-score, kind="stable")[:k]] = True
    per = 10_000 / len(score)
    prevented = CALL_EFFECT * y_true[called].sum() * per
    return {
        "readmissions on the list": float(y_true[called].sum() * per),
        "share of all readmissions": float(y_true[called].sum() / y_true.sum()),
        "prevented": float(prevented),
        "net value ($)": float(prevented * READMISSION_COST - k * per * CALL_COST),
        "uninsured share of calls": float(test.uninsured.to_numpy()[called].mean()),
        "uninsured readmissions reached": float(
            y_true[called & (test.uninsured.to_numpy() == 1)].sum() / y_true[test.uninsured.to_numpy() == 1].sum()
        ),
        "insured readmissions reached": float(
            y_true[called & (test.uninsured.to_numpy() == 0)].sum() / y_true[test.uninsured.to_numpy() == 0].sum()
        ),
    }


rng = np.random.default_rng(3)
POLICIES = {
    "Call at random": rng.random(len(test)),
    "Shaped model, as first built": shaped,
    "Fixed for incomplete records": fixed,
    "Fixed and corrected for the label": corrected,
    "Perfect knowledge of true risk": test.p_true.to_numpy(),
}
value = pd.DataFrame({name: programme(s) for name, s in POLICIES.items()}).T
need = float(y_true[test.uninsured.to_numpy() == 1].sum() / y_true.sum())
print(
    f"calling the top {CAPACITY:.0%}, per 10,000 discharges; uninsured patients are {test.uninsured.mean():.0%} of discharges and {need:.0%} of true readmissions"
)
print(value.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}"))
worth_calling = float((test.p_true > CALL_COST / (CALL_EFFECT * READMISSION_COST)).mean())
print(
    f"\npatients whose true risk is above the break-even {CALL_COST / (CALL_EFFECT * READMISSION_COST):.1%}: {worth_calling:.0%}"
)

# %%
capacities = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]
sweep = {name: [programme(s, c) for c in capacities] for name, s in POLICIES.items()}
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
for (name, rows), colour, style in zip(sweep.items(), ("C5", "C3", "C2", "C0", INK), ("-", "-", "-", "-", ":")):
    axes[0].plot(
        [100 * c for c in capacities],
        [r["prevented"] for r in rows],
        style,
        color=colour,
        label=name,
        lw=1.4 if style == ":" else 2,
    )
    axes[1].plot(
        [100 * c for c in capacities],
        [100 * r["uninsured readmissions reached"] for r in rows],
        style,
        color=colour,
        lw=1.4 if style == ":" else 2,
    )
axes[0].set(
    xlabel="Patients called (%)", ylabel="Readmissions prevented per 10,000 discharges", title="What the nurses' time buys"
)
axes[0].legend(fontsize=8)
axes[1].set(xlabel="Patients called (%)", ylabel="Uninsured readmissions reached (%)", title="Who is reached")
for ax in axes:
    ax.axvline(100 * CAPACITY, color=INK, lw=0.7, ls=":")
plt.tight_layout()
plt.show()
by_capacity = pd.DataFrame(
    {name: [r["prevented"] for r in rows] for name, rows in sweep.items()}, index=[f"{c:.0%}" for c in capacities]
)
print("readmissions prevented per 10,000 discharges, by share of patients called:")
print(by_capacity.T.to_string(float_format=lambda v: f"{v:.0f}"))
marginal = [
    {
        "capacity": c,
        "risk of the last patient called": float(np.sort(corrected)[::-1][int(c * len(corrected)) - 1]),
        "value of that call ($)": float(
            CALL_EFFECT * READMISSION_COST * np.sort(corrected)[::-1][int(c * len(corrected)) - 1] - CALL_COST
        ),
    }
    for c in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
]
print(pd.DataFrame(marginal).set_index("capacity").to_string(float_format=lambda v: f"{v:,.3f}" if v < 1 else f"{v:,.0f}"))

# %% [markdown]
# > **Insight.** Per 10,000 discharges, with a fifth of patients called:
# >
# > | | Readmissions prevented | Uninsured readmissions reached | Insured readmissions reached |
# > |---|---|---|---|
# > | Calling at random | 55 | 19% | 20% |
# > | The model as first built | 124 | 44% | 45% |
# > | Fixed for incomplete records | 127 | 60% | 41% |
# > | Fixed and corrected for the label | 128 | 67% | 39% |
# > | Perfect knowledge of true risk | 132 | 71% | 40% |
# >
# > - **The two corrections add 3% to the total.** Nobody should sell them as an efficiency gain.
# > - **They change who is reached.** The first model reached uninsured patients slightly less often than
# >   insured ones, although their risk is twice as high. The corrected model reaches 67% of their readmissions,
# >   close to the 71% that perfect knowledge would. The first model's errors all fell on one group.
# > - **Every patient is above the break-even risk of 1.4%.** The last patient called at a capacity of one in
# >   five is still worth \$507 net, and at three in four \$133. Going from 20% to 30% of patients called
# >   prevents 37 more readmissions per 10,000 discharges, nine times what both corrections add. Under the stated
# >   assumptions the hospital is short of nurses, not of a better model.
# >
# > **Decision.**
# >
# > 1. **Build the modelling extract as of discharge** and drop `case_manager_assigned`.
# > 2. **Ship the logistic model** with the two shaped terms and the two incomplete-record terms. Not the
# >    boosted model: it is no better and cannot be read.
# > 3. **Report calibration by group every quarter,** not only overall.
# > 4. **Commission a linked sample of 5,000 discharges before go-live,** correct the outcome with it, and repeat
# >    it yearly. Without it the score under-serves the group with the highest risk and every internal audit
# >    says it does not.
# > 5. **Do not equalise error rates with group thresholds.**
# > 6. **Test the call itself.** The case for more nurses rests on one assumed number, a 20% reduction for every
# >    patient alike. Randomise who is called for one quarter before hiring on it.

# %% [markdown]
# ## 8 · Tests


# %%
def test_auc_matches_scikit_learn_including_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    score = np.round(rng.normal(y * 0.7, 1), 1)  # rounding creates many ties
    assert auc(y, score) == pytest.approx(roc_auc_score(y, score), abs=1e-12)
    assert auc(np.array([0, 0, 1, 1]), np.array([1, 2, 3, 4])) == 1.0 and auc(np.array([0, 1]), np.array([5, 5])) == 0.5


def test_newton_logistic_matches_statsmodels():
    X = design(train, TERMS["shaped"])
    reference = sm.Logit(y_train, X).fit(disp=0)
    assert np.allclose(MODELS["shaped"]["beta"], reference.params, atol=1e-6)
    assert np.allclose(MODELS["shaped"]["se"], reference.bse, rtol=1e-5)
    assert MODELS["shaped"]["loglik"] == pytest.approx(reference.llf, rel=1e-9)
    assert MODELS["shaped"]["iterations"] < 12


def test_score_equations_hold_at_the_optimum():
    X = design(train, TERMS["fixed"])
    p = expit(X @ MODELS["fixed"]["beta"])
    assert np.abs(X.T @ (y_train - p)).max() < 1e-5  # X'(y - p) = 0: among other things, mean prediction = mean outcome
    assert p.mean() == pytest.approx(y_train.mean(), abs=1e-9)


def test_offset_fixes_a_coefficient_at_one():
    rng = np.random.default_rng(1)
    x = rng.normal(size=20_000)
    y = (rng.random(20_000) < expit(0.3 + x)).astype(float)
    fit = fit_logistic(np.ones((len(y), 1)), y, offset=x)
    assert fit["beta"][0] == pytest.approx(0.3, abs=0.05)


def test_calibration_measures_on_a_known_distortion():
    rng = np.random.default_rng(2)
    p = rng.beta(2, 8, 60_000)
    y = (rng.random(len(p)) < p).astype(float)
    good = calibration(p, y)
    assert (
        good["oe"] == pytest.approx(1, abs=0.03)
        and good["slope"] == pytest.approx(1, abs=0.04)
        and abs(good["intercept"]) < 0.04
        and good["ece"] < 0.01
    )
    extreme = calibration(expit(2 * logit(p)), y)  # predictions pushed away from the middle: slope should be 1/2
    assert extreme["slope"] == pytest.approx(0.5, abs=0.03)
    low = calibration(p * 0.7, y)
    assert low["oe"] == pytest.approx(1 / 0.7, rel=0.03) and low["intercept"] > 0.3 and low["ece"] > 0.04


def test_fairness_identity_holds_exactly_in_every_group():
    for table in (audit_before, audit_after):
        pi, ppv, tpr = table["base rate"], table["precision (PPV)"], table["share reached (TPR)"]
        assert np.allclose(pi / (1 - pi) * (1 - ppv) / ppv * tpr, table["false-positive rate"], atol=1e-12)


def test_audit_uses_one_threshold_and_the_stated_capacity():
    cut = np.quantile(fixed, 1 - CAPACITY)
    weights = test.insurance.value_counts(normalize=True)
    assert (audit_after["share called"] * weights.reindex(GROUPS)).sum() == pytest.approx((fixed >= cut).mean(), abs=1e-12)
    assert (fixed >= cut).mean() == pytest.approx(CAPACITY, abs=0.002)


def test_equal_opportunity_calls_equalise_the_true_positive_rate_at_capacity():
    assert eo_calls.mean() == pytest.approx(CAPACITY, abs=0.003)
    assert audit_eo["share reached (TPR)"].max() - audit_eo["share reached (TPR)"].min() < 0.01


def test_wilson_interval_matches_statsmodels():
    from statsmodels.stats.proportion import proportion_confint

    for k, n in ((0, 20), (7, 20), (150, 220)):
        assert wilson(k, n) == pytest.approx(proportion_confint(k, n, method="wilson"), abs=1e-9)


def test_capture_rates_recover_the_planted_values():
    full = capture_rates(df)
    se = np.sqrt(full.truth * (1 - full.truth) / full["true readmissions in the sample"])
    assert ((full["capture rate"] - full.truth).abs() < 3 * se).all() and (se < 0.012).all()
    assert (capture.low < capture["capture rate"]).all() and (capture["capture rate"] < capture.high).all()


def test_recorded_fields_are_what_the_table_in_section_1_says():
    unins = df[df.insurance == "Uninsured"]
    assert unins.prior.sum() / unins.prior_true.sum() == pytest.approx(RECORDED_PRIOR["Uninsured"], abs=0.01)
    assert (df[df.insurance != "Uninsured"].prior == df[df.insurance != "Uninsured"].prior_true).all()
    assert (df.readmit <= df.readmit_true).all() and train.month.max() < test.month.min()


def test_programme_counts_calls_and_readmissions_correctly():
    everyone = programme(test.p_true.to_numpy(), 1.0)
    assert everyone["share of all readmissions"] == 1.0 and everyone["prevented"] == pytest.approx(
        CALL_EFFECT * y_true.mean() * 10_000
    )
    assert everyone["net value ($)"] == pytest.approx(everyone["prevented"] * READMISSION_COST - 10_000 * CALL_COST)
    assert programme(test.p_true.to_numpy(), 0.2)["prevented"] > programme(POLICIES["Call at random"], 0.2)["prevented"]


def test_paired_bootstrap_brackets_zero_for_identical_scores_and_excludes_it_for_a_better_one():
    assert paired_bootstrap(y_test, shaped, shaped, auc, draws=50) == (0.0, 0.0, 0.0)
    d, lo, hi = paired_bootstrap(y_test, ceiling, POLICIES["Call at random"], auc, draws=100)
    assert lo > 0.1 and lo < d < hi


def test_claims_leak_and_model_choice():
    assert screen.index[0] == "case_manager_assigned" and screen.iloc[0] > 0.85 > 0.65 > screen.iloc[1]
    assert after > 0.5 and abs(auc(train.readmit, as_of_discharge) - 0.5) < 0.02
    assert (
        compare.AUC["With the leaked field"] > 0.9
        and compare.AUC["With the leaked field"] > compare.AUC["Ceiling: the true recorded risk"] + 0.15
    )
    assert gain_shape[2] < 0 and abs(gain_shape[0]) < 0.01  # boosting is not better than the shaped logistic model
    assert compare.AUC["Ceiling: the true recorded risk"] - compare.AUC["Logistic regression, two shaped terms"] < 0.02
    assert odds.loc[NICE["followup"], "high"] < odds.loc[NICE["followup"], "truth"]


def test_claims_calibrated_overall_and_wrong_by_group():
    overall = CAL["Logistic regression, two shaped terms"]
    assert abs(overall["oe"] - 1) < 0.03 and abs(overall["slope"] - 1) < 0.08 and overall["ece"] < 0.01
    assert by_group.loc["Uninsured", "O/E"] > 1.15 and by_group.loc["Private", "O/E"] < 0.95
    assert by_group.loc["Uninsured", "intercept"] > 3 * by_group.loc["Uninsured", "intercept SE"]
    tpr = audit_before["share reached (TPR)"]
    assert (
        tpr.max() - tpr.min() > 0.1 and audit_before["precision (PPV)"].max() - audit_before["precision (PPV)"].min() > 0.05
    )


def test_claims_the_fixes():
    assert abs(audit_after.loc["Uninsured", "O/E"] - 1) < 0.1 and abs(audit_intercept.loc["Uninsured", "O/E"] - 1) < 0.1
    assert audit_after.loc["Uninsured", "share reached (TPR)"] > audit_before.loc["Uninsured", "share reached (TPR)"] + 0.1
    assert slope_unins > b[i_prior] + 2 * slope_unins_se
    assert reached["3 · group thresholds"] <= reached["No fix"] < reached["2 · group and its own slope"]
    assert abs(reached["2 · group and its own slope"] - reached["1 · group intercept"]) < 0.02 * reached["No fix"]
    assert (proxies["after the fix"] - proxies["truth"]).abs().sum() < (
        proxies["before the fix"] - proxies["truth"]
    ).abs().sum()


def test_claims_the_label():
    assert (
        against_truth.loc["Logistic regression, fixed", "O/E Uninsured"] > 1.15
    )  # passes on the recorded outcome, fails on the true one
    assert (against_truth.loc["Fixed and corrected for the label", [f"O/E {g}" for g in GROUPS]] - 1).abs().max() < 0.08
    assert capture.loc["Uninsured", "high"] < capture.loc["Private", "low"]
    assert against_truth.AUC["Fixed and corrected for the label"] >= against_truth.AUC["Fitted on the linked sample only"]
    assert spread.loc[1000, "high"] - spread.loc[1000, "low"] > 2 * (spread.loc[5000, "high"] - spread.loc[5000, "low"])


def test_claims_who_gets_the_call():
    prevented, reached_u = value["prevented"], value["uninsured readmissions reached"]
    assert prevented["Call at random"] < 0.5 * prevented["Shaped model, as first built"]
    assert prevented["Fixed and corrected for the label"] / prevented["Shaped model, as first built"] < 1.06
    assert reached_u["Fixed and corrected for the label"] > reached_u["Shaped model, as first built"] + 0.15
    assert (
        reached_u["Shaped model, as first built"] <= value["insured readmissions reached"]["Shaped model, as first built"]
    )
    assert prevented["Perfect knowledge of true risk"] >= prevented.max() - 1e-9 and worth_calling > 0.99
    assert by_capacity.loc["30%", "Fixed and corrected for the label"] - by_capacity.loc[
        "20%", "Fixed and corrected for the label"
    ] > 5 * (prevented["Fixed and corrected for the label"] - prevented["Shaped model, as first built"])


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **The gaps were planted, so they were found.** In real records nobody hands over the table of section 1.
#   The method carries over (calibration by group, then an outside outcome); the sizes do not.
# - **The capture rate is assumed constant within a group.** If the sickest uninsured patients are the ones
#   most likely to return elsewhere, dividing by one number per group under-corrects exactly where it matters.
#   The linked sample can check this by estimating capture within bands of predicted risk.
# - **The call's effect is assumed, not estimated.** One readmission in five prevented, for every patient
#   alike, carries the whole of section 7. Risk is not benefit: the patients most likely to return are not
#   necessarily those a phone call helps most. That needs a randomised comparison.
# - **Insurance status is used as an input.** Here it stands for "this history is incomplete", and leaving it
#   out is what harmed the group. Whether a protected or sensitive attribute may be used this way is a legal
#   and clinical decision, not a modelling one.
# - **Three groups, one test period.** Smaller and intersecting groups have too few events for the same audit,
#   and nothing drifts between the training and the test months.
# - **The linked sample is assumed random and perfectly matched.** Real linkage misses people, and not at
#   random.
# - **Calibration within groups was chosen as the fairness criterion.** Equal true-positive or false-positive
#   rates fail here by construction, and someone who holds one of those to be the right criterion would read
#   section 5 differently.


# %% tags=["export"]
def curve(p: np.ndarray, y: np.ndarray, bins: int = 6) -> dict:
    out = {}
    for g in GROUPS:
        mask = (test.insurance == g).to_numpy()
        t = calibration(p[mask], y[mask], bins=bins)["table"]
        out[g] = {
            "predicted": t.predicted.round(4).tolist(),
            "observed": t.observed.round(4).tolist(),
            "oe": float(y[mask].mean() / p[mask].mean()),
        }
    return out


fixed_model = MODELS["fixed"]
results = {
    "n": int(len(df)),
    "n_train": int(len(train)),
    "n_test": int(len(test)),
    "rate_true": float(df.readmit_true.mean()),
    "rate_recorded": float(df.readmit.mean()),
    "overview": overview.reset_index().to_dict("records"),
    "screen": {k: float(v) for k, v in screen.items()},
    "leak": {
        "after": after,
        "as_of_discharge_auc": auc(train.readmit, as_of_discharge),
        "median_day": float(assigned.case_manager_day[assigned.case_manager_day > 0].median()),
    },
    "compare": {k: {c: float(v) for c, v in row.items()} for k, row in compare.iterrows()},
    "gain_gbm": list(gain_gbm),
    "gain_shape": list(gain_shape),
    "iterations": int(MODELS["shaped"]["iterations"]),
    "odds": odds.reset_index(names="term").to_dict("records"),
    "calibration": {name: calibration_row(c) for name, c in CAL.items()},
    "by_group": by_group.reset_index(names="group").to_dict("records"),
    "audit_before": audit_before.reset_index(names="group").to_dict("records"),
    "audit_after": audit_after.reset_index(names="group").to_dict("records"),
    "audit_intercept": audit_intercept.reset_index(names="group").to_dict("records"),
    "audit_eo": audit_eo.reset_index(names="group").to_dict("records"),
    "reached": {k: int(v) for k, v in reached.items()},
    "recorded_events": int(y_test.sum()),
    "slopes": {
        "insured": float(b[i_prior]),
        "uninsured": float(slope_unins),
        "uninsured_se": slope_unins_se,
        "lr_chi2": float(2 * (MODELS["fixed"]["loglik"] - MODELS["shaped"]["loglik"])),
    },
    "proxies": proxies.reset_index(names="term").to_dict("records"),
    "capture": capture.reset_index(names="group").to_dict("records"),
    "n_linked": N_LINKED,
    "against_truth": against_truth.reset_index(names="model").to_dict("records"),
    "spread": spread.reset_index().to_dict("records"),
    "value": value.reset_index(names="policy").to_dict("records"),
    "need": need,
    "uninsured_share": float(test.uninsured.mean()),
    "worth_calling": worth_calling,
    "break_even": CALL_COST / (CALL_EFFECT * READMISSION_COST),
    "capacities": capacities,
    "sweep": {
        name: {
            k: [r[k] for r in rows]
            for k in (
                "prevented",
                "net value ($)",
                "uninsured readmissions reached",
                "insured readmissions reached",
                "uninsured share of calls",
            )
        }
        for name, rows in sweep.items()
    },
    "marginal": marginal,
    "stages": {
        "The model as first built, against the recorded outcome": curve(shaped, y_test),
        "After the fix for incomplete records, against the recorded outcome": curve(fixed, y_test),
        "The same fixed model, against readmission to any hospital": curve(fixed, y_true),
        "Corrected with the linked sample, against readmission to any hospital": curve(corrected, y_true),
    },
    "model": {
        "terms": TERMS["fixed"],
        "beta": fixed_model["beta"].tolist(),
        "se": fixed_model["se"].tolist(),
        "capture": {
            "Insured": float(capture.loc[["Private", "Public"], "capture rate"].mean()),
            "Uninsured": float(capture.loc["Uninsured", "capture rate"]),
        },
    },
    "assumptions": {
        "call_cost": CALL_COST,
        "readmission_cost": READMISSION_COST,
        "call_effect": CALL_EFFECT,
        "capacity": CAPACITY,
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds05_readmission.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scipy {version('scipy')} | scikit-learn {version('scikit-learn')} | statsmodels {version('statsmodels')} | ran in {time.time() - T0:.0f} s"
)
