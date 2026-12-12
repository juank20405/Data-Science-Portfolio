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
# # Survival analysis: how long subscribers stay, and what makes them stay
#
# **Question.** A subscription business wants three numbers: how long a customer stays, what a customer is
# worth, and how much a feature that "retained customers love" is really worth pushing.
#
# **Why the obvious analysis fails.** Each number has a standard shortcut, and each shortcut is wrong in a
# direction that can be predicted before looking at the data.
#
# - **Average tenure of customers who left** counts only the short stays. Customers who are still here, the
#   long stays, are not in it. This is censoring.
# - **Extrapolating a retention curve** past the months observed depends on the curve's assumed shape, and
#   most of a lifetime value sits in the part nobody has seen yet.
# - **"Adopters churn less"** compares customers who lived long enough to adopt a feature with customers who
#   did not. Nobody can adopt after leaving, so adopters are long-lived by construction. This is immortal-time
#   bias, and it survives any amount of data.
#
# **Approach.**
#
# 1. Simulate 14,000 subscribers over 30 months with staggered sign-up, plans, channels, early usage, an
#    unobserved propensity to stay, and a feature adopted over time that truly cuts the churn hazard by 25%.
# 2. Estimate retention with Kaplan-Meier and Greenwood intervals, written here and tested against `statsmodels`.
# 3. Compare channels with a log-rank test, written here.
# 4. Model the monthly hazard with a discrete-time proportional-hazards regression (complementary log-log link,
#    fitted by iteratively reweighted least squares, written here), checked against the `statsmodels` GLM and against Cox regression.
# 5. Test the proportional-hazards assumption where it must fail: annual plans.
# 6. Measure the feature's effect three ways, and repeat the comparison on 100 simulated companies.
# 7. Extrapolate to a ten-year lifetime with three parametric families and compare with the known truth.
# 8. Turn the results into lifetime value, payback by channel, and the value of an adoption campaign.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time as clock
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import optimize, stats

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore", category=RuntimeWarning)
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = clock.time()

# %% [markdown]
# ## 1 · The subscribers
#
# Billing is monthly, so time is discrete: a customer who is active at the start of month $t$ either renews or
# leaves. The probability of leaving in month $t$, given active until then, is the hazard. It follows a
# proportional-hazards model on the complementary log-log scale,
#
# $$h_i(t) = 1 - \exp\!\big(-\exp(\alpha_t + x_{it}^\top \beta + \log z_i)\big)$$
#
# which is what a continuous-time proportional-hazards process looks like when it is observed once a month.
# $\alpha_t$ falls with tenure. $z_i$ is a gamma-distributed frailty with mean 1 that nobody observes: some
# customers are simply more likely to leave, and they leave first.
#
# | Input | True effect on the hazard |
# |---|---|
# | Channel: paid ads / referral (against organic) | ×1.42 / ×0.78 |
# | Usage in the first week, per standard deviation | ×0.80 |
# | Annual plan | ×0.15 in months inside the contract, ×2.2 in a renewal month (12, 24, ...) |
# | Has adopted the integrations feature | ×0.75 from the month after adoption |
#
# Heavy users adopt the feature sooner, so usage confounds its effect. Customers sign up throughout the 30
# months and the data ends at month 30, so a customer who joined in month 24 can be observed for six months.

# %%
HORIZON = 30
A0, A_SLOPE, FRAILTY_VAR = np.log(0.19), -0.40, 0.5
B_PAID, B_REFERRAL, B_USAGE = 0.35, -0.25, -0.22
ANNUAL_LOCKED, ANNUAL_RENEWAL, ADOPT_HR = np.log(0.15), np.log(2.2), 0.75
CHANNELS = ["Organic", "Paid ads", "Referral"]


def simulate(n: int, seed: int, horizon: int | None = HORIZON, max_months: int = 120) -> pd.DataFrame:
    """Subscribers observed until `horizon` (calendar month). With horizon=None every customer is followed for `max_months`."""
    rng = np.random.default_rng(seed)
    start = rng.integers(0, horizon, n) if horizon else np.zeros(n, int)
    follow = (horizon - start) if horizon else np.full(n, max_months)
    annual, channel, usage = rng.random(n) < 0.30, rng.choice(3, n, p=[0.45, 0.35, 0.20]), rng.normal(0, 1, n)
    frailty = rng.gamma(1 / FRAILTY_VAR, FRAILTY_VAR, n)
    fixed = np.array([0.0, B_PAID, B_REFERRAL])[channel] + B_USAGE * usage + np.log(frailty)
    tenure, churned, adopt, alive = follow.copy(), np.zeros(n, bool), np.full(n, np.inf), np.ones(n, bool)
    for t in range(1, follow.max() + 1):
        plan = np.where(annual, ANNUAL_RENEWAL if t % 12 == 0 else ANNUAL_LOCKED, 0.0)
        eta = A0 + A_SLOPE * np.log(t) + fixed + plan + np.where(adopt < t, np.log(ADOPT_HR), 0.0)
        leave = alive & (follow >= t) & (rng.random(n) < 1 - np.exp(-np.exp(eta)))
        tenure[leave], churned[leave] = t, True
        alive &= ~leave
        new = alive & (follow > t) & np.isinf(adopt) & (rng.random(n) < np.minimum(0.04 * np.exp(0.6 * usage), 0.3))
        adopt[new] = t  # adopted during month t, protective from month t + 1
    return pd.DataFrame(
        {
            "start": start,
            "annual": annual,
            "channel": channel,
            "usage": usage,
            "tenure": tenure,
            "churned": churned,
            "adopt_month": adopt,
        }
    )


def person_months(s: pd.DataFrame) -> pd.DataFrame:
    """One row per customer per month at risk, with the event indicator and covariates as they stood that month."""
    reps = s.tenure.to_numpy()
    i = np.repeat(np.arange(len(s)), reps)
    month = np.arange(len(i)) - np.repeat(np.cumsum(reps) - reps, reps) + 1
    adopt = s.adopt_month.to_numpy()[i]
    return pd.DataFrame({"id": i, "month": month, "event": ((month == reps[i]) & s.churned.to_numpy()[i]).astype(float), "annual": s.annual.to_numpy()[i].astype(float),
                         "paid": (s.channel.to_numpy()[i] == 1).astype(float), "referral": (s.channel.to_numpy()[i] == 2).astype(float), "usage": s.usage.to_numpy()[i],
                         "adopted": (adopt < month).astype(float), "ever_adopted": np.isfinite(adopt).astype(float), "renewal": (month % 12 == 0).astype(float)})  # fmt: skip


subs = simulate(14_000, seed=13)
pm = person_months(subs)
truth = simulate(
    60_000, seed=99, horizon=None
)  # the same population followed for ten years: available only in a simulation
TRUE_S = np.r_[
    1.0, [np.mean(truth.tenure > t) for t in range(1, 121)]
]  # S(0), S(1), ..., S(120); an uncensored customer has tenure 120
TRUE_S[-1] = np.mean(~truth.churned)
print(
    f"{len(subs):,} subscribers, {len(pm):,} customer-months | churn observed for {subs.churned.mean():.1%}, still active (censored) {1 - subs.churned.mean():.1%}"
)
print(
    f"adopted the feature while observed: {np.isfinite(subs.adopt_month).mean():.1%} | truth over ten years: median stay {int(np.argmax(TRUE_S <= 0.5))} months, mean {TRUE_S[:-1].sum():.1f} months"
)

# %% [markdown]
# ## 2 · How long do they stay? Three wrong answers and Kaplan-Meier
#
# **Why.** The estimator has to use what a censored customer does tell us: that they stayed *at least* this
# long. With $n_t$ customers active at the start of month $t$ and $d_t$ of them leaving during it,
#
# $$\hat S(t) = \prod_{s \le t}\Big(1 - \frac{d_s}{n_s}\Big), \qquad
#   \widehat{\operatorname{Var}}\big[\log \hat S(t)\big] = \sum_{s \le t} \frac{d_s}{n_s (n_s - d_s)}$$
#
# The second expression is Greenwood's formula. The interval is built on the log-log scale so that it stays
# inside 0 and 1. The mean stay restricted to $\tau$ months is the area under the curve, $\sum_{t=0}^{\tau-1} \hat S(t)$.


# %%
def kaplan_meier(tenure: np.ndarray, churned: np.ndarray, z: float = 1.96) -> pd.DataFrame:
    """Kaplan-Meier survival by month with Greenwood standard errors and log-log confidence limits."""
    last = int(tenure.max())
    d = np.bincount(tenure[churned], minlength=last + 1)[1:]
    at_risk = len(tenure) - np.r_[0, np.bincount(tenure, minlength=last + 1)[1:].cumsum()[:-1]]
    S = np.cumprod(1 - d / at_risk)
    v = np.cumsum(d / (at_risk * np.maximum(at_risk - d, 1)))
    half = z * np.sqrt(v) / np.abs(np.log(S))
    return pd.DataFrame({"month": np.arange(1, last + 1), "at_risk": at_risk, "left": d, "S": S, "se": S * np.sqrt(v),
                         "low": np.exp(-np.exp(np.log(-np.log(S)) + half)), "high": np.exp(-np.exp(np.log(-np.log(S)) - half))})  # fmt: skip


def restricted_mean(S: np.ndarray, tau: int) -> float:
    """Mean months stayed within the first `tau` months. `S` starts at month 1."""
    return float(1 + S[: tau - 1].sum())


km = kaplan_meier(subs.tenure.to_numpy(), subs.churned.to_numpy())
median_km = int(km.month[km.S <= 0.5].iloc[0])
answers = pd.Series({
    "mean tenure of customers who left": subs.tenure[subs.churned].mean(),
    "mean tenure so far, all customers": subs.tenure.mean(),
    "1 / monthly churn rate": len(pm) / pm.event.sum(),
    "Kaplan-Meier: median stay": median_km,
    "Kaplan-Meier: mean stay within 30 months": restricted_mean(km.S.to_numpy(), 30),
    "truth: median stay": int(np.argmax(TRUE_S <= 0.5)),
    "truth: mean stay within 30 months": TRUE_S[:30].sum(),
    "truth: mean stay within 10 years": TRUE_S[:-1].sum(),
})  # fmt: skip
answers.to_frame("months").T

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
ax1.step(np.r_[0, km.month], np.r_[1, km.S], where="post", label="Kaplan-Meier")
ax1.fill_between(km.month, km.low, km.high, step="post", alpha=0.25)
ax1.plot(np.arange(31), TRUE_S[:31], color=INK, lw=1, ls=":", label="truth (10-year follow-up)")
naive_S = np.array([np.mean(subs.tenure[subs.churned] > t) for t in range(31)])
ax1.plot(np.arange(31), naive_S, color="C1", label="customers who left only")
ax1.set(xlabel="months since sign-up", ylabel="share still subscribed", title="Retention", ylim=(0, 1))
ax1.legend(frameon=False, fontsize=8)
ax2.bar(km.month, km.left / km.at_risk, color="C0")
ax2.set(xlabel="month of tenure", ylabel="share of active customers leaving", title="Monthly hazard")
fig.tight_layout()

# %% [markdown]
# > **Insight.** Customers who left had stayed 5.4 months on average. The median stay is 12 months, and over
# > ten years the mean is 36 months. The shortcut is not a rough version of the right answer; it answers a
# > different question, "how long did the short stays last?".
# >
# > "One over the monthly churn rate" gives 18.5 months and fails for a second reason. It assumes the hazard is
# > constant, and the right-hand chart shows it falling steeply: a customer in the first month is several times
# > as likely to leave as one in the third year.
# >
# > Kaplan-Meier, using the same data including the 50% of customers who are still active, gives a median of 12
# > months (truth: 12) and a mean within 30 months of 15.6 (truth: 15.5).

# %% [markdown]
# ## 3 · Are the channels different? The log-rank test
#
# **Why.** Three retention curves will always differ a little. The log-rank test compares, month by month, the
# number leaving from each channel with the number expected if all channels shared one hazard:
# $E_{g} = \sum_t n_{gt}\, d_t / n_t$. Under the null hypothesis the vector $O - E$ has a covariance matrix given
# by the hypergeometric distribution, and $(O-E)^\top V^{-1} (O-E) \sim \chi^2_{G-1}$.


# %%
def log_rank(tenure: np.ndarray, churned: np.ndarray, group: np.ndarray) -> tuple[float, float, pd.DataFrame]:
    """K-sample log-rank test. Returns the statistic, its p-value and observed vs expected exits per group."""
    groups, months = np.unique(group), np.arange(1, tenure.max() + 1)
    n_gt = np.array([[np.sum((group == g) & (tenure >= t)) for t in months] for g in groups], float)
    d_gt = np.array([[np.sum((group == g) & (tenure == t) & churned) for t in months] for g in groups], float)
    n_t, d_t = n_gt.sum(axis=0), d_gt.sum(axis=0)
    O, E = d_gt.sum(axis=1), (n_gt * d_t / n_t).sum(axis=1)
    share = n_gt / n_t
    scale = np.where(n_t > 1, d_t * (n_t - d_t) / np.maximum(n_t - 1, 1), 0.0)
    V = (share[:, None, :] * (np.eye(len(groups))[:, :, None] - share[None, :, :]) * scale).sum(axis=2)
    stat = float((O - E)[:-1] @ np.linalg.solve(V[:-1, :-1], (O - E)[:-1]))
    return stat, float(stats.chi2.sf(stat, len(groups) - 1)), pd.DataFrame({"observed": O, "expected": E}, index=groups)


lr_stat, lr_p, lr_table = log_rank(subs.tenure.to_numpy(), subs.churned.to_numpy(), subs.channel.to_numpy())
by_channel = {
    name: kaplan_meier(subs.tenure[subs.channel == g].to_numpy(), subs.churned[subs.channel == g].to_numpy())
    for g, name in enumerate(CHANNELS)
}
lr_table.index = CHANNELS
lr_table["S(12)"], lr_table["S(24)"] = [by_channel[c].S.iloc[11] for c in CHANNELS], [
    by_channel[c].S.iloc[23] for c in CHANNELS
]
lr_table["mean stay within 30 months"] = [restricted_mean(by_channel[c].S.to_numpy(), 30) for c in CHANNELS]
print(f"log-rank chi-square = {lr_stat:.1f} on 2 degrees of freedom, p = {lr_p:.1e}")
lr_table

# %% [markdown]
# > **Insight.** After a year 59% of referred customers are still subscribed, 50% of organic ones and 41% of
# > those from paid ads. The test leaves no doubt that the curves differ (p below 1e-50). It does not say the
# > channel is the cause: channels bring different mixes of plans and of early usage. That needs the model.

# %% [markdown]
# ## 4 · A hazard model in discrete time
#
# **Why.** Channel, plan and usage are mixed together in those curves. A regression on the hazard separates
# them. Because the data is monthly, with thousands of customers leaving in the same month, the natural model
# is the one the data was generated from: a binary regression on customer-months with a complementary log-log
# link and one intercept per month of tenure. Its coefficients are log hazard ratios, the same quantity Cox
# regression estimates, without Cox's approximations for tied times.
#
# Fitting is iteratively reweighted least squares. With $\eta = X\beta$, $\mu = 1 - e^{-e^{\eta}}$ and
# $g'(\mu)^{-1} = (1 - \mu)\, e^{\eta}$, each step solves a weighted least-squares problem with
# weights $w = \big[(1-\mu) e^{\eta}\big]^2 / \big[\mu (1 - \mu)\big]$ and working response $\eta + (y - \mu) / \big[(1 - \mu) e^{\eta}\big]$.


# %%
def fit_cloglog(X: np.ndarray, y: np.ndarray, iters: int = 60) -> tuple[np.ndarray, np.ndarray, float]:
    """Binary regression with a complementary log-log link by IRLS. Returns coefficients, their covariance and the log-likelihood."""
    beta = np.linalg.lstsq(X, np.full(len(y), np.log(-np.log(1 - y.mean()))), rcond=None)[0]  # start at the overall hazard
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 3)
        mu = np.clip(1 - np.exp(-np.exp(eta)), 1e-12, 1 - 1e-12)
        slope = (1 - mu) * np.exp(eta)
        w = slope**2 / (mu * (1 - mu))
        info = X.T @ (X * w[:, None])
        new = np.linalg.solve(info, X.T @ (w * (eta + (y - mu) / slope)))
        done = np.abs(new - beta).max() < 1e-9
        beta = new
        if done:
            break
    mu = np.clip(1 - np.exp(-np.exp(np.clip(X @ beta, -30, 3))), 1e-12, 1 - 1e-12)
    return beta, np.linalg.inv(info), float(np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu)))


def design(d: pd.DataFrame, terms: list[str], baseline: str = "months") -> tuple[np.ndarray, list[str]]:
    """Baseline hazard (one dummy per month, or intercept + log month) followed by the requested covariates."""
    if baseline == "months":
        base, names = np.eye(HORIZON)[d.month.to_numpy() - 1], [f"month {t}" for t in range(1, HORIZON + 1)]
    else:
        base, names = np.column_stack([np.ones(len(d)), np.log(d.month.to_numpy())]), ["intercept", "log month"]
    cols = {"annual_inside": d.annual * (1 - d.renewal), "annual_renewal": d.annual * d.renewal} | {
        c: d[c] for c in ("annual", "paid", "referral", "usage", "adopted", "ever_adopted")
    }
    return np.column_stack([base] + [cols[t].to_numpy() for t in terms]), names + terms


def hazard_model(d: pd.DataFrame, terms: list[str], baseline: str = "months") -> pd.DataFrame:
    X, names = design(d, terms, baseline)
    beta, cov, ll = fit_cloglog(X, d.event.to_numpy())
    out = pd.DataFrame({"coef": beta, "se": np.sqrt(np.diag(cov))}, index=names).loc[terms]
    out["hazard_ratio"], out["low"], out["high"] = (
        np.exp(out.coef),
        np.exp(out.coef - 1.96 * out.se),
        np.exp(out.coef + 1.96 * out.se),
    )
    out.attrs.update(loglik=ll, beta=beta, names=names)
    return out


BASE_TERMS = ["annual", "paid", "referral", "usage"]
ph = hazard_model(pm, BASE_TERMS)
cox_X = np.column_stack([subs.annual, subs.channel == 1, subs.channel == 2, subs.usage]).astype(float)
cox = pd.Series(
    sm.PHReg(subs.tenure.to_numpy(float), cox_X, status=subs.churned.to_numpy(int), ties="efron").fit().params,
    index=BASE_TERMS,
)
compare = pd.DataFrame(
    {
        "discrete-time model (this notebook)": ph.coef,
        "Cox, Efron ties (statsmodels)": cox,
        "generating value": [np.nan, B_PAID, B_REFERRAL, B_USAGE],
    }
)
compare

# %% [markdown]
# > **Insight.** The discrete-time model and Cox regression agree to the third decimal, as theory says they
# > should for grouped data. Both are slightly closer to zero than the values the data was generated with
# > (0.32 against 0.35 for paid ads, -0.21 against -0.22 for usage). That is not estimation error. Customers
# > differ in ways nobody measured, the fragile ones leave first, and a hazard ratio estimated on whoever is
# > still there understates the effect on any one customer. Every hazard ratio from observational retention
# > data carries this attenuation.

# %% [markdown]
# ## 5 · Where proportional hazards must fail: the annual plan
#
# **Why.** The model above gives the annual plan one hazard ratio for every month. A contract does not work
# like that: almost nobody leaves inside it and many leave when it comes up for renewal. A model can be tested
# against a richer one that lets the plan effect differ between contract months and renewal months. Twice the
# gain in log-likelihood is $\chi^2_1$ if the simpler model is right.

# %%
PLAN_TERMS = ["annual_inside", "annual_renewal", "paid", "referral", "usage"]
split = hazard_model(pm, PLAN_TERMS)
lr_ph = 2 * (split.attrs["loglik"] - ph.attrs["loglik"])
bands = {
    "months 1-11": (1, 11),
    "month 12": (12, 12),
    "months 13-23": (13, 23),
    "month 24": (24, 24),
    "months 25-30": (25, 30),
}
raw = pd.DataFrame(
    {
        k: {
            "monthly plan": pm.event[(pm.annual == 0) & pm.month.between(a, b)].mean(),
            "annual plan": pm.event[(pm.annual == 1) & pm.month.between(a, b)].mean(),
        }
        for k, (a, b) in bands.items()
    }
).T
raw["ratio"] = raw["annual plan"] / raw["monthly plan"]
print(
    f"one hazard ratio for the annual plan: {ph.hazard_ratio['annual']:.2f} | likelihood-ratio test against a split effect: chi-square {lr_ph:.0f}, p = {stats.chi2.sf(lr_ph, 1):.1e}"
)
display(raw, split[["hazard_ratio", "low", "high"]])

# %% [markdown]
# > **Insight.** "Annual customers churn 72% less" (hazard ratio 0.28) describes no month that exists. Inside
# > the contract the ratio is 0.19. In a renewal month it is 3.6: an annual customer is three and a half times
# > as likely to leave as a monthly customer of the same tenure. The test rejects the single ratio with a
# > chi-square of 759 on one degree of freedom.
# >
# > The renewal spike is larger than the ×2.2 built into the simulation. The contract does not make unhappy
# > customers happy; it holds them until month 12, and they leave together. Part of what an annual plan
# > reports as retention is churn that has been postponed.
# >
# > **Decision.** Retention effort for annual customers belongs in the weeks before renewal, and a forecast of
# > annual-plan revenue needs the renewal months modelled explicitly.

# %% [markdown]
# ## 6 · Is the feature worth pushing? Immortal time
#
# **Why.** Three analyses of the same question, "does adopting integrations reduce churn?".
#
# - **Ever adopted.** Label each customer by whether they ever adopted and compare. A customer who adopts in
#   month 9 is counted as an adopter for months 1 to 8 as well, months in which they could not have left and
#   still become an adopter. Those months are "immortal".
# - **Time-varying.** In customer-month data the adoption flag switches on only after adoption. This removes
#   immortal time. It does not remove confounding: heavy users adopt sooner and would stay longer anyway.
# - **Time-varying, adjusted for usage.** Both problems addressed. The true hazard ratio is 0.75.
#
# One dataset gives one estimate of each. The comparison is repeated on 100 simulated companies of 3,000
# subscribers so that the bias can be separated from sampling noise.

# %%
feature = pd.DataFrame({
    "ever adopted (immortal time)": hazard_model(pm, PLAN_TERMS + ["ever_adopted"]).loc["ever_adopted"],
    "time-varying, usage left out": hazard_model(pm, ["annual_inside", "annual_renewal", "paid", "referral", "adopted"]).loc["adopted"],
    "time-varying, adjusted for usage": hazard_model(pm, PLAN_TERMS + ["adopted"]).loc["adopted"],
}).T[["hazard_ratio", "low", "high"]]  # fmt: skip
full = hazard_model(pm, PLAN_TERMS + ["adopted"])


def immortal_study(reps: int = 100, n: int = 3000) -> pd.DataFrame:
    rows = []
    for r in range(reps):
        d = person_months(simulate(n, seed=10_000 + r))
        rows.append({"ever adopted (immortal time)": hazard_model(d, PLAN_TERMS + ["ever_adopted"], "log").hazard_ratio["ever_adopted"],
                     "time-varying, usage left out": hazard_model(d, ["annual_inside", "annual_renewal", "paid", "referral", "adopted"], "log").hazard_ratio["adopted"],
                     "time-varying, adjusted for usage": hazard_model(d, PLAN_TERMS + ["adopted"], "log").hazard_ratio["adopted"]})  # fmt: skip
    return pd.DataFrame(rows)


mc = immortal_study()
feature["mean over 100 companies"], feature["sd over 100 companies"] = mc.mean(), mc.std()
feature["share of companies below 0.75"] = (mc < ADOPT_HR).mean()
feature

# %%
fig, ax = plt.subplots(figsize=(7.6, 3.2))
for j, c in enumerate(mc.columns):
    ax.hist(mc[c], bins=np.linspace(0.2, 1.1, 46), alpha=0.75, color=f"C{j}", label=c)
ax.axvline(ADOPT_HR, color=INK, lw=1.2, ls="--")
ax.text(ADOPT_HR + 0.01, ax.get_ylim()[1] * 0.92, "true hazard ratio 0.75", color=INK, fontsize=9)
ax.set(xlabel="estimated hazard ratio for the feature", ylabel="companies", title="100 simulated companies, three analyses")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Labelling customers by whether they ever adopted gives a hazard ratio of 0.22: the feature
# > appears to remove 78% of churn. The truth is 25%. Letting the flag switch on at adoption gives 0.68, and
# > adjusting for early usage as well gives 0.76 with an interval of 0.71 to 0.83, which contains the truth.
# >
# > Across 100 simulated companies the immortal-time estimate is below 0.75 in every one, with a standard
# > deviation of 0.02. More data does not help: it makes the wrong answer more precise. The adjusted estimate
# > averages 0.78, slightly above 0.75, which is the frailty attenuation of section 4 again.
# >
# > The adjustment works here because early usage is the only confounder and it is measured. In real data that
# > is an assumption, and the clean way to settle the question is to randomise the prompt to adopt.

# %% [markdown]
# ## 7 · Beyond month 30: extrapolation
#
# **Why.** Lifetime value needs the retention curve for years that have not happened yet. Kaplan-Meier stops
# where the data stops. A parametric family continues, and the answer depends on the family. Three are fitted
# to the same data by maximum likelihood, treating a customer who left in month $t$ as having left somewhere in
# the interval $(t-1, t]$:
#
# $$\ell(\theta) = \sum_{\text{left}} \log\big[S_\theta(t_i - 1) - S_\theta(t_i)\big] + \sum_{\text{active}} \log S_\theta(t_i)$$
#
# One likelihood routine, written here, fits all three; it is checked against `scipy.stats` with interval-
# censored data. Because the data is simulated, each extrapolation can be compared with what happens.


# %%
FAMILIES = {
    "Weibull": (lambda t, a, b: np.exp(-((t / a) ** b)), (15.0, 0.8)),  # scale, shape
    "Log-normal": (
        lambda t, a, b: stats.norm.sf((np.log(np.maximum(t, 1e-12)) - np.log(a)) / b),
        (12.0, 1.5),
    ),  # median, sigma
    "Log-logistic": (lambda t, a, b: 1 / (1 + (t / a) ** b), (12.0, 1.0)),  # median, shape
}


def fit_interval(family: str, tenure: np.ndarray, churned: np.ndarray) -> dict:
    """Maximum likelihood for a two-parameter lifetime family with interval-censored exits and right-censored active customers."""
    S, start = FAMILIES[family]

    def nll(p: np.ndarray) -> float:
        a, b = np.exp(p)
        left = np.maximum(S(tenure[churned] - 1.0, a, b) - S(tenure[churned] * 1.0, a, b), 1e-300)
        return -(np.log(left).sum() + np.log(np.maximum(S(tenure[~churned] * 1.0, a, b), 1e-300)).sum())

    best = optimize.minimize(
        nll, np.log(start), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 4000}
    )
    a, b = np.exp(best.x)
    return {
        "a": float(a),
        "b": float(b),
        "loglik": float(-best.fun),
        "AIC": float(2 * 2 + 2 * best.fun),
        "S": lambda t: S(np.asarray(t, float), a, b),
    }


T_, E_ = subs.tenure.to_numpy(), subs.churned.to_numpy()
months120 = np.arange(0, 121)
fits = {name: fit_interval(name, T_, E_) for name in FAMILIES}
extrap = {name: np.r_[1.0, f["S"](months120[1:])] for name, f in fits.items()}
lifetime = pd.DataFrame(
    {
        name: {
            "AIC": fits[name]["AIC"],
            "S(30)": S[30],
            "S(60)": S[60],
            "S(120)": S[120],
            "mean stay within 10 years": S[:-1].sum(),
        }
        for name, S in extrap.items()
    }
).T
lifetime.loc["truth"] = [np.nan, TRUE_S[30], TRUE_S[60], TRUE_S[120], TRUE_S[:-1].sum()]
lifetime["error in the 10-year mean, %"] = 100 * (lifetime["mean stay within 10 years"] / TRUE_S[:-1].sum() - 1)
print(
    f"Weibull: scale {fits['Weibull']['a']:.2f}, shape {fits['Weibull']['b']:.3f}. A shape below 1 means the hazard falls with tenure."
)
lifetime

# %%
fig, ax = plt.subplots(figsize=(7.6, 3.4))
ax.step(np.r_[0, km.month], np.r_[1, km.S], where="post", color=INK, lw=1.6, label="Kaplan-Meier (observed, 30 months)")
for j, (name, S) in enumerate(extrap.items()):
    ax.plot(months120, S, color=f"C{j}", label=name)
ax.plot(months120, TRUE_S, color=INK, lw=1, ls=":", label="truth")
ax.axvline(30, color=INK, lw=0.6)
ax.set(
    xlabel="months since sign-up",
    ylabel="share still subscribed",
    title="Three extrapolations of the same data",
    ylim=(0, 1),
)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** The three families are almost indistinguishable inside the 30 months that were observed and
# > disagree afterwards. Weibull puts the ten-year mean stay at 30 months, 17% below the truth of 36. Log-normal
# > and log-logistic are within about 2%. The family with the best AIC, log-normal, is also the closest here.
# >
# > AIC scores the fit inside the window; nothing in the data can validate the tail. The practical rule is to
# > fit more than one family and carry the spread between them as the uncertainty of any lifetime figure.

# %% [markdown]
# ## 8 · The decisions: lifetime value, payback, and the adoption campaign
#
# **Why.** Retention only matters through money. A monthly plan earns \$40 of margin a month and an annual plan
# \$32. Future months are discounted at 1% a month. Acquisition costs \$60 for an organic customer, \$350 for a
# paid-ads customer and \$120 for a referral. Within the 30 observed months value needs no extrapolation; the
# ten-year figure does, and carries the uncertainty of section 7.
#
# For the adoption campaign the question is what one extra adopter is worth. The fitted hazard model gives the
# survival curve of a customer who adopts in month 1 and of the same customer who never adopts. The difference
# in discounted margin is the value. It is computed twice: with the hazard ratio from the immortal-time analysis
# and with the adjusted one.

# %%
MARGIN_MONTHLY, MARGIN_ANNUAL, DISCOUNT = 40.0, 32.0, 0.99
CAC = {"Organic": 60.0, "Paid ads": 350.0, "Referral": 120.0}


def discounted_margin(S_from_0: np.ndarray, margin: float, months: int) -> float:
    """Present value of `margin` per month for the months survived; S_from_0[t] is the share active after t months."""
    return float(margin * (S_from_0[:months] * DISCOUNT ** np.arange(months)).sum())


by_plan = {
    name: kaplan_meier(subs.tenure[subs.annual == flag].to_numpy(), subs.churned[subs.annual == flag].to_numpy())
    for name, flag in (("Monthly plan", False), ("Annual plan", True))
}
rows = {}
for g, name in enumerate(CHANNELS):
    m = subs.channel == g
    S = np.r_[1.0, by_channel[name].S.to_numpy()]
    margin = MARGIN_ANNUAL * subs.annual[m].mean() + MARGIN_MONTHLY * (1 - subs.annual[m].mean())
    cumulative = margin * np.cumsum(S[:30] * DISCOUNT ** np.arange(30))
    payback = int(np.argmax(cumulative >= CAC[name]) + 1) if (cumulative >= CAC[name]).any() else np.nan
    rows[name] = {
        "customers": int(m.sum()),
        "S(12)": S[12],
        "value in 30 months": cumulative[-1],
        "acquisition cost": CAC[name],
        "value / cost": cumulative[-1] / CAC[name],
        "payback month": payback,
    }
economics = pd.DataFrame(rows).T
mix_margin = MARGIN_ANNUAL * subs.annual.mean() + MARGIN_MONTHLY * (1 - subs.annual.mean())
ltv = pd.Series({"observed 30 months (Kaplan-Meier)": discounted_margin(np.r_[1.0, km.S.to_numpy()], mix_margin, 30)}
                | {f"10 years, {name}": discounted_margin(S, mix_margin, 120) for name, S in extrap.items()} | {"10 years, truth": discounted_margin(TRUE_S, mix_margin, 120)})  # fmt: skip
display(economics, ltv.to_frame("$ per customer").T)


# %%
def survival_curve(
    model: pd.DataFrame,
    annual: bool,
    paid: float,
    referral: float,
    usage: float,
    adopt_hr: float | None,
    months: int = HORIZON,
) -> np.ndarray:
    """S(0..months) for one customer profile from a fitted model with a monthly baseline. `adopt_hr` applies from month 2."""
    b = dict(zip(model.attrs["names"], model.attrs["beta"]))
    t = np.arange(1, months + 1)
    eta = np.array([b[f"month {k}"] for k in t]) + b["paid"] * paid + b["referral"] * referral + b["usage"] * usage
    if annual:
        eta = eta + np.where(t % 12 == 0, b["annual_renewal"], b["annual_inside"])
    if adopt_hr is not None:
        eta = eta + np.where(t >= 2, np.log(adopt_hr), 0.0)
    return np.r_[1.0, np.cumprod(np.exp(-np.exp(eta)))]


never = survival_curve(full, False, 0.35, 0.20, 0.0, None)
campaign = {}
for label, hr in (
    ("ever adopted (immortal time)", feature.hazard_ratio.iloc[0]),
    ("time-varying, adjusted for usage", feature.hazard_ratio.iloc[2]),
    ("truth", ADOPT_HR),
):
    adopter = survival_curve(full, False, 0.35, 0.20, 0.0, hr)
    campaign[label] = {"hazard ratio": hr, "extra months in 30": adopter[:30].sum() - never[:30].sum(),
                       "value of one extra adopter, $": discounted_margin(adopter, MARGIN_MONTHLY, 30) - discounted_margin(never, MARGIN_MONTHLY, 30)}  # fmt: skip
campaign = pd.DataFrame(campaign).T
campaign["break-even cost per customer reached at 15% conversion, $"] = 0.15 * campaign["value of one extra adopter, $"]
campaign

# %% [markdown]
# > **Decision.**
# >
# > 1. **Quote lifetime value as a range with its horizon.** \$520 per customer over the 30 months observed,
# >    which needs no extrapolation, and \$817 to \$916 over ten years depending on the family (truth: \$922).
# > 2. **Rein in paid acquisition.** A paid-ads customer returns 1.3 times the acquisition cost in 30 months and
# >    pays back in month 19. Organic and referred customers pay back in months 2 and 4. Either the cost per
# >    paid customer comes down or budget moves to referral incentives.
# > 3. **Budget the adoption campaign on \$69 per extra adopter, not \$298.** The immortal-time analysis
# >    overstates the feature's value by a factor of 4.3. At a 15% conversion rate the campaign breaks even at
# >    about \$10 per customer reached, not \$45.
# > 4. **Work annual renewals in month 11,** where the pent-up churn of section 5 is about to happen.

# %% [markdown]
# ## 9 · Tests


# %%
def test_kaplan_meier_and_greenwood_match_statsmodels():
    ref = sm.SurvfuncRight(subs.tenure.to_numpy(), subs.churned.to_numpy(int))
    ours = km.set_index("month").loc[ref.surv_times]
    assert np.allclose(ours.S, ref.surv_prob, atol=1e-12) and np.allclose(ours.se, ref.surv_prob_se, atol=1e-10)
    assert (km.low < km.S).all() and (km.S < km.high).all() and (km.high <= 1).all() and (km.low >= 0).all()


def test_log_log_interval_has_nominal_coverage():
    rng, hits, reps = np.random.default_rng(3), 0, 400
    for _ in range(reps):
        t = np.minimum(rng.geometric(0.08, 300), 40)
        c = rng.integers(5, 40, 300)
        k = kaplan_meier(np.minimum(t, c), t <= c).set_index("month")
        hits += k.low[10] <= 0.92**10 <= k.high[10]
    assert abs(hits / reps - 0.95) < 0.035


def test_kaplan_meier_without_censoring_is_the_empirical_survivor_function():
    t = np.random.default_rng(0).integers(1, 20, 500)
    ours = kaplan_meier(t, np.ones(500, bool))
    assert np.allclose(ours.S, [np.mean(t > m) for m in ours.month])


def test_log_rank_matches_statsmodels():
    ref_stat, ref_p = sm.duration.survdiff(subs.tenure.to_numpy(float), subs.churned.to_numpy(int), subs.channel.to_numpy())
    assert lr_stat == pytest.approx(ref_stat, rel=1e-8) and lr_p == pytest.approx(stats.chi2.sf(ref_stat, 2), rel=1e-6)
    same = log_rank(subs.tenure.to_numpy(), subs.churned.to_numpy(), np.random.default_rng(1).integers(0, 3, len(subs)))
    assert same[1] > 0.01  # random labels: no difference to find


def test_cloglog_irls_matches_statsmodels():
    d = pm[pm.id < 2500]
    X, _ = design(d, PLAN_TERMS + ["adopted"], "log")
    ours, cov, ll = fit_cloglog(X, d.event.to_numpy())
    ref = sm.GLM(d.event.to_numpy(), X, family=sm.families.Binomial(link=sm.families.links.CLogLog())).fit()
    assert (
        np.allclose(ours, ref.params, atol=1e-6)
        and np.allclose(np.sqrt(np.diag(cov)), ref.bse, rtol=1e-4)
        and ll == pytest.approx(ref.llf, rel=1e-8)
    )


def test_discrete_model_agrees_with_cox_and_recovers_the_generating_effects():
    assert np.allclose(ph.coef, cox, atol=0.06)
    # frailty is unobserved, so marginal effects are pulled toward zero: same sign, smaller size
    for term, true in (("paid", B_PAID), ("referral", B_REFERRAL), ("usage", B_USAGE)):
        assert 0.5 < full.coef[term] / true < 1.1, term


def test_time_varying_model_matches_cox_with_delayed_entry():
    """Each customer-month enters the Cox risk set just before its month and leaves at it: the counting-process form."""
    d = pm[pm.id < 2500]
    X, names = design(d, PLAN_TERMS + ["adopted"], "log")
    ref = pd.Series(
        sm.PHReg(
            d.month.to_numpy(float),
            X[:, 2:],
            status=d.event.to_numpy(int),
            entry=d.month.to_numpy(float) - 0.5,
            ties="efron",
        )
        .fit()
        .params,
        index=names[2:],
    )
    ours = hazard_model(d, PLAN_TERMS + ["adopted"])
    assert abs(ours.coef["adopted"] - ref["adopted"]) < 0.08 and abs(ours.coef["usage"] - ref["usage"]) < 0.05


def test_person_months_add_up():
    assert len(pm) == subs.tenure.sum() and pm.event.sum() == subs.churned.sum()
    assert (
        pm.groupby("id").adopted.sum().to_numpy()
        == np.clip(subs.tenure - subs.adopt_month.replace(np.inf, 1e9), 0, None).to_numpy()
    ).all()


def test_interval_censored_fits_match_scipy():
    m = np.arange(len(T_)) < 4000
    data = stats.CensoredData.interval_censored(
        np.where(E_[m], T_[m] - 1.0, T_[m] * 1.0), np.where(E_[m], T_[m] * 1.0, np.inf)
    )
    ours = {name: fit_interval(name, T_[m], E_[m]) for name in FAMILIES}
    shape, _, scale = stats.weibull_min.fit(data, floc=0)
    assert ours["Weibull"]["a"] == pytest.approx(scale, rel=0.02) and ours["Weibull"]["b"] == pytest.approx(shape, rel=0.02)
    sigma, _, median = stats.lognorm.fit(data, floc=0)
    assert ours["Log-normal"]["a"] == pytest.approx(median, rel=0.03) and ours["Log-normal"]["b"] == pytest.approx(
        sigma, rel=0.03
    )
    shape, _, median = stats.fisk.fit(data, floc=0)
    assert ours["Log-logistic"]["a"] == pytest.approx(median, rel=0.03) and ours["Log-logistic"]["b"] == pytest.approx(
        shape, rel=0.03
    )


def test_survival_curve_reproduces_the_fitted_hazards():
    S = survival_curve(full, True, 0.0, 0.0, 0.0, None)
    assert S[0] == 1 and (np.diff(S) < 0).all()
    assert (1 - S[12] / S[11]) > 5 * (1 - S[11] / S[10])  # the renewal month stands out for an annual customer


def test_restricted_mean_and_discounting():
    flat = np.ones(40)
    assert restricted_mean(flat, 30) == 30 and discounted_margin(np.ones(41), 10.0, 12) == pytest.approx(
        10 * (1 - 0.99**12) / 0.01
    )


def test_three_wrong_answers_and_the_right_one():
    assert (
        answers["mean tenure of customers who left"]
        < 0.5 * answers["Kaplan-Meier: median stay"]
        < answers["1 / monthly churn rate"]
    )
    assert abs(answers["Kaplan-Meier: median stay"] - answers["truth: median stay"]) <= 1
    assert abs(answers["Kaplan-Meier: mean stay within 30 months"] - answers["truth: mean stay within 30 months"]) < 0.4
    hazard = (km.left / km.at_risk).to_numpy()
    assert hazard[0] > 3 * hazard[24:].mean() and 0.45 < 1 - subs.churned.mean() < 0.55


def test_channels_differ():
    assert lr_p < 1e-30 and lr_table["S(12)"]["Referral"] > lr_table["S(12)"]["Organic"] > lr_table["S(12)"]["Paid ads"]


def test_annual_plan_violates_proportional_hazards():
    assert lr_ph > 300 and split.hazard_ratio["annual_inside"] < 0.3 and split.hazard_ratio["annual_renewal"] > 2.2
    assert raw.ratio["month 12"] > 2 and raw.ratio["months 1-11"] < 0.3 and 0.2 < ph.hazard_ratio["annual"] < 0.4


def test_immortal_time_bias_and_its_correction():
    hr = feature.hazard_ratio
    assert hr.iloc[0] < 0.3 < hr.iloc[1] < hr.iloc[2] and feature.low.iloc[2] < ADOPT_HR < feature.high.iloc[2]
    assert feature["share of companies below 0.75"].iloc[0] == 1.0 and feature["sd over 100 companies"].iloc[0] < 0.03
    assert (
        abs(feature["mean over 100 companies"].iloc[2] - ADOPT_HR)
        < 0.05
        < ADOPT_HR - feature["mean over 100 companies"].iloc[1]
    )


def test_extrapolations_agree_inside_the_window_and_not_beyond():
    fitted = lifetime.drop(index="truth")
    assert fitted["S(30)"].max() - fitted["S(30)"].min() < 0.04 and fitted["S(120)"].max() - fitted["S(120)"].min() > 0.06
    assert (
        lifetime["error in the 10-year mean, %"]["Weibull"] < -10
        and abs(lifetime["error in the 10-year mean, %"]["Log-normal"]) < 5
    )
    assert fitted.AIC.idxmin() == "Log-normal"


def test_channel_economics():
    assert (
        economics["payback month"]["Paid ads"] > 12
        and economics["payback month"]["Organic"] <= 3
        and economics["value / cost"]["Paid ads"] < 2
    )
    assert ltv["observed 30 months (Kaplan-Meier)"] < ltv[[k for k in ltv.index if k.startswith("10 years")]].min()


def test_campaign_value_is_overstated_by_the_immortal_time_analysis():
    value = campaign["value of one extra adopter, $"]
    assert value.iloc[0] / value.iloc[1] > 3 and abs(value.iloc[1] / value.iloc[2] - 1) < 0.2


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 10 · Limitations
#
# - **Censoring is assumed uninformative.** Here customers are censored only because the data ends. If a
#   migration, a pricing change or an account merge removes customers from the data for reasons related to
#   their risk, Kaplan-Meier is biased and no formula fixes it.
# - **One confounder, measured.** The feature analysis recovers the truth because early usage is the only
#   thing driving both adoption and retention, and it is in the data. With unmeasured confounders the
#   time-varying model still removes immortal time and still gives a biased effect. An experiment is the
#   answer; a marginal structural model is the fallback.
# - **Frailty is not modelled.** All hazard ratios are population averages and slightly attenuated. A shared
#   frailty model, or the mixture cure models used for contractual churn, would describe individuals better.
# - **The tail is an assumption.** Thirty months of data cannot distinguish curves that differ in year five.
#   Lifetime value beyond the window should be quoted with the family it came from.
# - **Margins and acquisition costs are fixed inputs.** Expansion revenue, plan switches and re-activations are
#   ignored; a customer who leaves is gone.
# - **Discrete months.** A customer who leaves on day 2 and one who leaves on day 29 are the same. For daily
#   products the same code applies with days as the unit.


# %% tags=["export"]
def records(frame: pd.DataFrame, key: str) -> list[dict]:
    return [{key: str(k)} | {c: (None if pd.isna(v) else float(v)) for c, v in row.items()} for k, row in frame.iterrows()]


results = {
    "n": len(subs),
    "person_months": len(pm),
    "censored": float(1 - subs.churned.mean()),
    "adopted": float(np.isfinite(subs.adopt_month).mean()),
    "answers": {k: float(v) for k, v in answers.items()},
    "km": {c: km[c].tolist() for c in ("month", "S", "low", "high")},
    "hazard": (km.left / km.at_risk).tolist(),
    "true_S": TRUE_S.tolist(),
    "leavers_S": naive_S.tolist(),
    "channels": {name: np.r_[1.0, by_channel[name].S.to_numpy()].tolist() for name in CHANNELS},
    "plans": {name: np.r_[1.0, k.S.to_numpy()].tolist() for name, k in by_plan.items()},
    "log_rank": {"stat": lr_stat, "p": lr_p},
    "lr_table": records(lr_table, "channel"),
    "compare": records(compare, "term"),
    "ph_single": float(ph.hazard_ratio["annual"]),
    "lr_ph": float(lr_ph),
    "raw": records(raw, "band"),
    "split": records(split[["hazard_ratio", "low", "high"]], "term"),
    "feature": records(feature, "analysis"),
    "mc": {c: mc[c].round(4).tolist() for c in mc.columns},
    "adopt_hr": ADOPT_HR,
    "lifetime": records(lifetime, "family"),
    "extrap": {k: v.tolist() for k, v in extrap.items()},
    "weibull": {"scale": fits["Weibull"]["a"], "shape": fits["Weibull"]["b"]},
    "economics": records(economics, "channel"),
    "ltv": {k: float(v) for k, v in ltv.items()},
    "campaign": records(campaign, "analysis"),
    "never": never.tolist(),
    "margin_monthly": MARGIN_MONTHLY,
    "discount": DISCOUNT,
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds13_survival.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scipy {version('scipy')} | statsmodels {version('statsmodels')} | ran in {clock.time() - T0:.0f} s"
)
