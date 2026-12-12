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
# # Marketing mix: what each channel returns, how sure we are, and what an experiment is worth
#
# **Question.** A company spends on TV, paid search, social and email, with three years of weekly data and no
# experiment to tell the channels apart. What does each channel return, how uncertain is that, and how should
# next year's budget be split?
#
# **Why the obvious analysis fails.**
#
# - **Regressing sales on this week's spend** ignores that advertising keeps working after it airs (carry-over)
#   and that the second million buys less than the first (saturation). Slow channels look weak.
# - **Search spend follows demand.** People search more in the weeks they were going to buy more anyway, and
#   search is billed per click. Any model fitted to observational data credits search with sales it did not
#   cause. More data does not fix this; it is confounding, not noise.
# - **A point estimate is not a budget.** TV and social run in the same flights, so the data cannot say which
#   one worked. An optimiser fed point estimates moves money toward whichever channel was overestimated, and
#   promises a gain that reality does not deliver.
#
# **Approach.**
#
# 1. Simulate 156 weeks with a known truth: carry-over, saturation, flighted TV and social, demand-driven search.
# 2. Fit the naive regression and see how wrong it is.
# 3. Write a marketing mix model: geometric adstock, saturating response, seasonal baseline, fitted by
#    separable least squares. Check that it recovers the truth when its assumptions hold.
# 4. Quantify uncertainty with a block bootstrap, and show which parameters the data cannot pin down.
# 5. Simulate a geo holdout experiment on search and use it to calibrate the model.
# 6. Optimise the budget three ways (point estimates, averaged over the bootstrap, calibrated) and score each
#    against the truth.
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
from scipy import optimize
from scipy.signal import lfilter
from scipy.special import expit, logit

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore", category=RuntimeWarning)
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.2f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · Three years with a known truth
#
# Weekly sales (in \$K) are a baseline plus what each channel adds, plus noise:
#
# $$y_t = \underbrace{b_t}_{\text{trend, season, holidays, promotions}} + \sum_c \beta_c \, \frac{A_{c,t}}{A_{c,t} + k_c} + \varepsilon_t,
#   \qquad A_{c,t} = x_{c,t} + \theta_c\, A_{c,t-1}$$
#
# $A_{c,t}$ is the *adstock*: this week's spend $x_{c,t}$ plus a fraction $\theta_c$ of last week's adstock.
# The fraction is the carry-over. The ratio $A / (A + k)$ is the saturation curve: it is half its maximum when
# the adstock equals $k_c$. With constant spend $s$ the adstock settles at $s / (1 - \theta)$, which gives each
# channel a steady-state response curve and a marginal return at any budget.
#
# | Channel | Spend, \$K / week | Carry-over $\theta$ | Planted complication |
# |---|---|---|---|
# | TV | 60 | 0.60 | runs in flights of several weeks |
# | Search | 35 | 0.10 | spend rises and falls with underlying demand |
# | Social | 30 | 0.30 | flighted together with TV |
# | Email | 6 | 0.00 | small and steady |

# %%
CHANNELS = ["TV", "Search", "Social", "Email"]
TRUE = pd.DataFrame(
    {"beta": [180.0, 140.0, 45.0, 30.0], "k": [120.0, 60.0, 40.0, 5.0], "theta": [0.60, 0.10, 0.30, 0.00]}, index=CHANNELS
)
WEEKS, NOISE = 156, 15.0


def adstock(x: np.ndarray, theta: float) -> np.ndarray:
    """Geometric carry-over: A_t = x_t + theta * A_{t-1}."""
    return lfilter([1.0], [1.0, -theta], x, axis=0)


def response(spend: np.ndarray, beta: float, k: float, theta: float) -> np.ndarray:
    """Weekly sales added by one channel's spend series."""
    a = adstock(spend, theta)
    return beta * a / (a + k)


def steady(spend: np.ndarray, params: pd.DataFrame) -> np.ndarray:
    """Weekly sales added by each channel when its spend is held constant, per channel."""
    a = np.asarray(spend, float) / (1 - params.theta.to_numpy())
    return params.beta.to_numpy() * a / (a + params.k.to_numpy())


def marginal(spend: np.ndarray, params: pd.DataFrame) -> np.ndarray:
    """Extra weekly sales per extra dollar of weekly spend at steady state (the derivative of `steady`)."""
    th, k = params.theta.to_numpy(), params.k.to_numpy()
    a = np.asarray(spend, float) / (1 - th)
    return params.beta.to_numpy() * k / (a + k) ** 2 / (1 - th)


def simulate(
    seed: int, endogenous: bool = True, flighted: bool = True, weeks: int = WEEKS, noise: float = NOISE
) -> pd.DataFrame:
    rng, WEEKS = np.random.default_rng(seed), weeks
    t = np.arange(WEEKS)
    week = t % 52
    season = 60 * np.sin(2 * np.pi * (week - 10) / 52) + 25 * np.cos(4 * np.pi * week / 52)
    holiday = np.isin(week, [47, 48, 50, 51]).astype(float)
    promo = (rng.random(WEEKS) < 0.15) * rng.uniform(0.1, 0.3, WEEKS)
    demand = (
        700 + 0.6 * t + season + 120 * holiday + rng.normal(0, 1.2 * noise, WEEKS)
    )  # what would sell with no advertising and no promotion
    on_air = (np.convolve(rng.random(WEEKS) < 0.14, np.ones(7), mode="same") > 0) if flighted else rng.random(WEEKS) < 0.5
    tv = np.where(on_air, rng.uniform(90, 150, WEEKS), rng.uniform(0, 12, WEEKS))
    social = (0.3 * tv + rng.uniform(0, 25, WEEKS)) if flighted else rng.uniform(5, 55, WEEKS)
    search = (0.045 * demand + rng.normal(0, 4, WEEKS)) if endogenous else rng.uniform(15, 55, WEEKS)
    email = rng.uniform(3, 9, WEEKS)
    df = pd.DataFrame(
        {
            "week": t,
            "TV": tv,
            "Search": np.maximum(search, 1),
            "Social": social,
            "Email": email,
            "promo": promo,
            "holiday": holiday,
            "demand": demand,
        }
    )
    for c in CHANNELS:
        df[f"true_{c}"] = response(df[c].to_numpy(), *TRUE.loc[c])
    df["baseline"] = demand + 400 * promo
    df["sales"] = df.baseline + df[[f"true_{c}" for c in CHANNELS]].sum(axis=1) + rng.normal(0, noise, WEEKS)
    return df


data = simulate(seed=11)
SPEND = data[CHANNELS].mean().to_numpy()
truth = pd.DataFrame(
    {"mean weekly spend": SPEND, "weekly sales added": [data[f"true_{c}"].mean() for c in CHANNELS]}, index=CHANNELS
)
truth["ROI (sales per $)"] = truth["weekly sales added"] / truth["mean weekly spend"]
truth["marginal ROI at current spend"] = marginal(SPEND, TRUE)
print(
    f"mean weekly sales ${data.sales.mean():,.0f}K, of which advertising adds ${truth['weekly sales added'].sum():,.0f}K | correlation of spend: TV-Social {data.TV.corr(data.Social):.2f}, Search-demand {data.Search.corr(data.demand):.2f}"
)
truth

# %% [markdown]
# ## 2 · The regression everyone runs first
#
# **Why.** Sales on this week's spend, with trend, season, holidays and promotions as controls. Its coefficient
# for a channel is read as "sales per dollar".


# %%
def baseline_design(df: pd.DataFrame) -> np.ndarray:
    w = 2 * np.pi * (df.week.to_numpy() % 52) / 52
    return np.column_stack(
        [np.ones(len(df)), df.week / 52, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w), df.holiday, df.promo]
    )


Z, X, y = baseline_design(data), data[CHANNELS].to_numpy(), data.sales.to_numpy()
ols = np.linalg.lstsq(np.column_stack([Z, X]), y, rcond=None)[0][Z.shape[1] :]
naive = pd.DataFrame(
    {
        "regression: sales per $": ols,
        "true ROI": truth["ROI (sales per $)"],
        "true marginal ROI": truth["marginal ROI at current spend"],
    },
    index=CHANNELS,
)
naive["error vs true ROI, %"] = 100 * (naive["regression: sales per $"] / naive["true ROI"] - 1)
naive

# %% [markdown]
# > **Insight.** The regression gets every channel wrong, in the directions predicted. TV is credited with
# > \$0.52 per dollar against a true \$1.22 and social with \$0.11 against \$0.64: their effect arrives over
# > several weeks and the regression looks only at one. Search is credited with \$3.18 against \$1.59, double
# > its true return, because its spend goes up in weeks when sales were going to be high anyway.

# %% [markdown]
# ## 3 · The model, and a check that it can be right
#
# **Why.** The marketing mix model has the same form as the truth. For fixed carry-over and saturation
# parameters $(\theta_c, k_c)$ it is linear in everything else, so the fit separates: an outer search over the
# eight non-linear parameters, and inside it an ordinary least-squares solve for the baseline and the $\beta_c$
# (variable projection). Carry-over is kept in $[0, 0.9]$ and $\beta_c$ non-negative. The half-saturation point
# $k$ is kept between a quarter and four times the channel's mean adstock. That last constraint is not a
# technicality. Without it a channel that is always on can be fitted as fully saturated, which makes its term a
# constant, and the model is then free to move any share of the baseline into that channel. It encodes one
# assumption: at current spend, no channel is below 20% or above 80% of its ceiling.
#
# Before it is trusted on the confounded data, the fit is run on a version of the world in which its
# assumptions hold: search spend set independently of demand, and TV and social scheduled independently.
# Three times: with no noise, to check the code; with the three years a company has; and with sixty years.


# %%
def transform(X: np.ndarray, theta: np.ndarray, k: np.ndarray) -> np.ndarray:
    a = np.column_stack([adstock(X[:, j], theta[j]) for j in range(X.shape[1])])
    return a / (a + k)


def unpack(u: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unconstrained search variables -> (theta in [0, 0.9], k between a quarter and four times the channel's mean adstock)."""
    n = len(scale)
    theta = 0.9 * expit(u[:n])
    return theta, scale / (1 - theta) * np.exp(np.log(4.0) * np.tanh(u[n:]))


def solve_linear(Z: np.ndarray, M: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least squares for baseline coefficients and non-negative betas. Returns (gamma, beta, SSE)."""
    active = np.ones(M.shape[1], bool)
    for _ in range(M.shape[1] + 1):
        coef = np.linalg.lstsq(np.column_stack([Z, M[:, active]]), y, rcond=None)[0]
        beta = np.zeros(M.shape[1])
        beta[active] = coef[Z.shape[1] :]
        if (beta >= 0).all():
            break
        active &= beta >= 0
    resid = y - Z @ coef[: Z.shape[1]] - M @ beta
    return coef[: Z.shape[1]], beta, float(resid @ resid)


def fit_mmm(
    X: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    start: np.ndarray | None = None,
    anchor: tuple | None = None,
    restarts: int = 4,
    seed: int = 0,
) -> dict:
    """Separable least squares.

    `anchor = (j, unit_effect, target)` pins channel j to an experiment: for any (theta, k) its beta is set so that
    `beta * unit_effect(theta, k) == target`, and only the other channels are fitted to the time series."""
    scale = X.mean(axis=0)

    def solve(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        theta, k = unpack(u, scale)
        M = transform(X, theta, k)
        if anchor is None:
            gamma, beta, sse = solve_linear(Z, M, y)
            return theta, k, gamma, beta, sse
        j, unit_effect, target = anchor
        pinned = target / max(unit_effect(theta[j], k[j]), 1e-9)
        others = [c for c in range(M.shape[1]) if c != j]
        gamma, rest, sse = solve_linear(Z, M[:, others], y - pinned * M[:, j])
        return theta, k, gamma, np.insert(rest, j, pinned), sse

    rng, best = np.random.default_rng(seed), None
    starts = (
        [start]
        if start is not None
        else [np.r_[rng.normal(0, 1.0, len(scale)), rng.normal(0, 0.5, len(scale))] for _ in range(restarts)]
    )
    for u0 in starts:
        res = optimize.minimize(
            lambda u: solve(u)[4], u0, method="Powell", options={"maxiter": 3000, "xtol": 1e-4, "ftol": 1e-9}
        )
        if best is None or res.fun < best.fun:
            best = res
    theta, k, gamma, beta, sse = solve(best.x)
    return {
        "params": pd.DataFrame({"beta": beta, "k": k, "theta": theta}, index=CHANNELS),
        "gamma": gamma,
        "sse": sse,
        "u": best.x,
        "fitted": Z @ gamma + transform(X, theta, k) @ beta,
    }


def contributions(df: pd.DataFrame, params: pd.DataFrame) -> pd.Series:
    return pd.Series({c: response(df[c].to_numpy(), *params.loc[c]).mean() for c in CHANNELS})


def recovery_error(df: pd.DataFrame) -> pd.Series:
    """Percentage error of each channel's estimated weekly sales added, on a history where the truth is known."""
    f = fit_mmm(df[CHANNELS].to_numpy(), baseline_design(df), df.sales.to_numpy())["params"]
    return 100 * (contributions(df, f) / np.array([df[f"true_{c}"].mean() for c in CHANNELS]) - 1)


WORLDS = {
    "3 years, no noise (checks the code)": dict(weeks=156, noise=0.0),
    "3 years, real noise": dict(weeks=156, noise=NOISE),
    "60 years, real noise": dict(weeks=3120, noise=NOISE),
}
recovery = pd.DataFrame(
    {name: recovery_error(simulate(seed=12, endogenous=False, flighted=False, **kw)) for name, kw in WORLDS.items()}
)
recovery.index.name = "error in weekly sales added, %"
recovery

# %% [markdown]
# > **Insight.** With no noise the fit returns the truth to two decimal places for all four channels: the code
# > is right. With real noise and three years of data it is off by 22% on TV, 60% on search, and assigns email
# > nothing at all, in a world built to satisfy every assumption of the model.
# >
# > Sixty years of data fix TV and search (1% and 6%) and still leave social and email 27% and 28% out. Those
# > two are never switched off, so their contribution is an extrapolation to a spend level the data never
# > visits. This is the limit of marketing mix models, and it is a limit of the data, not of the estimator.

# %% [markdown]
# ## 4 · The real data, with uncertainty
#
# **Why.** One fit gives one set of numbers, and with 156 weeks and correlated channels those numbers are soft.
# A moving-block bootstrap makes that visible: residuals are resampled in blocks of eight weeks (to keep their
# autocorrelation), added back to the fitted values, and the model is refitted 150 times. The spread of each
# channel's contribution across refits is its uncertainty. The correlation between two channels' contributions
# across refits shows whether the data can tell them apart.

# %%
fit = fit_mmm(X, Z, y)
resid = y - fit["fitted"]


def block_bootstrap(reps: int = 150, block: int = 8, seed: int = 1) -> list[pd.DataFrame]:
    rng, out = np.random.default_rng(seed), []
    for _ in range(reps):
        starts = rng.integers(0, WEEKS - block + 1, WEEKS // block + 1)
        e = np.concatenate([resid[s : s + block] for s in starts])[:WEEKS]
        out.append(fit_mmm(X, Z, fit["fitted"] + e, start=fit["u"])["params"])
    return out


boot = block_bootstrap()
boot_contrib = pd.DataFrame([contributions(data, p) for p in boot])
est = pd.DataFrame(
    {
        "true weekly sales added": truth["weekly sales added"],
        "MMM estimate": contributions(data, fit["params"]),
        "low": boot_contrib.quantile(0.05),
        "high": boot_contrib.quantile(0.95),
    }
)
est["true ROI"], est["MMM ROI"], est["ROI low"], est["ROI high"] = (
    truth["ROI (sales per $)"],
    est["MMM estimate"] / SPEND,
    est.low / SPEND,
    est.high / SPEND,
)
est["interval covers truth"] = (est.low <= est["true weekly sales added"]) & (est["true weekly sales added"] <= est.high)
together = pd.Series({"correlation of TV and Social contributions across refits": boot_contrib.TV.corr(boot_contrib.Social), "TV + Social: true": truth["weekly sales added"][["TV", "Social"]].sum(),
                      "TV + Social: estimate": est["MMM estimate"][["TV", "Social"]].sum(), "TV + Social: low": (boot_contrib.TV + boot_contrib.Social).quantile(0.05),
                      "TV + Social: high": (boot_contrib.TV + boot_contrib.Social).quantile(0.95)})  # fmt: skip
param_spread = pd.DataFrame({"theta: estimate": fit["params"].theta, "theta: 5%": [np.quantile([p.theta[c] for p in boot], 0.05) for c in CHANNELS], "theta: 95%": [np.quantile([p.theta[c] for p in boot], 0.95) for c in CHANNELS],
                             "true theta": TRUE.theta, "k: estimate": fit["params"].k, "k: 5%": [np.quantile([p.k[c] for p in boot], 0.05) for c in CHANNELS], "k: 95%": [np.quantile([p.k[c] for p in boot], 0.95) for c in CHANNELS], "true k": TRUE.k})  # fmt: skip
print(
    f"fit: R-squared {1 - fit['sse'] / ((y - y.mean()) ** 2).sum():.3f}, residual sd {resid.std():.1f} (noise sd {NOISE})"
)
display(est, together.to_frame("value").T, param_spread)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))
pos = np.arange(4)
ax1.bar(pos - 0.2, est["true ROI"], 0.4, color="C5", label="truth")
ax1.bar(
    pos + 0.2,
    est["MMM ROI"],
    0.4,
    color="C0",
    yerr=[est["MMM ROI"] - est["ROI low"], est["ROI high"] - est["MMM ROI"]],
    capsize=3,
    label="MMM, 90% interval",
)
ax1.scatter(pos + 0.2, naive["regression: sales per $"], marker="x", color="C1", zorder=5, label="naive regression")
ax1.set(xticks=pos, xticklabels=CHANNELS, ylabel="sales per $ of spend", title="Return by channel")
ax1.legend(frameon=False, fontsize=8)
ax2.scatter(boot_contrib.TV, boot_contrib.Social, s=10, color="C0")
ax2.scatter(
    [truth["weekly sales added"]["TV"]],
    [truth["weekly sales added"]["Social"]],
    marker="*",
    s=160,
    color="C1",
    zorder=5,
    label="truth",
)
ax2.set(
    xlabel="TV: weekly sales added ($K)",
    ylabel="Social: weekly sales added ($K)",
    title="150 refits: what the data cannot separate",
)
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Three things to read from these tables.
# >
# > - **Search is wrong and confidently so.** The model gives it \$109K a week with a 90% interval of \$79K to
# >   \$145K. The truth is \$54K. The interval is narrow because the bias is systematic: every bootstrap refit
# >   sees the same confounded data. An interval measures noise, not confounding.
# > - **TV and social cannot be told apart.** Their contributions move against each other across refits
# >   (correlation -0.68), the model swaps their carry-over (0.33 and 0.82, against a true 0.60 and 0.30), and
# >   social is estimated at twice its true value. Their *sum* is solid: \$133K against a true \$129K, interval
# >   \$107K to \$159K.
# > - **Email's interval runs from \$16K to \$106K.** The data knows almost nothing about it.

# %% [markdown]
# ## 5 · An experiment, and a calibrated model
#
# **Why.** No amount of modelling removes the confounding in search. An experiment does. The company's 40 sales
# regions are split at random; in 20 of them search is switched off for twelve weeks. The difference in the
# change of sales between the two groups, scaled to the whole country, estimates what search adds.
#
# The model is then refitted with search *pinned* to the experiment: for any carry-over and saturation, its
# $\beta$ is set so that the model reproduces the experimental effect, and only the other channels are fitted to
# the time series. A softer version, adding the experiment as a penalty, was tried first and did not move the
# estimate: the time series "explains" demand noise through search spend, and 156 confounded weeks outvote one
# unbiased number. When an estimate is known to be biased and not merely noisy, the unbiased evidence has to
# replace it, not be averaged with it.


# %%
def geo_experiment(seed: int = 3, geos: int = 40, weeks: int = 12, cut: float = 1.0) -> dict:
    """Randomised geo holdout on search, simulated from the true response. Returns the national weekly sales lost by the cut."""
    rng = np.random.default_rng(seed)
    share = rng.dirichlet(np.full(geos, 8.0))
    treated = rng.permutation(geos) < geos // 2
    pre, post = slice(WEEKS - 2 * weeks, WEEKS - weeks), slice(WEEKS - weeks, WEEKS)
    change = np.zeros(geos)
    for g in range(geos):
        spend = data.Search.to_numpy().copy()
        if treated[g]:
            spend[post] *= 1 - cut
        local = share[g] * (
            data.baseline.to_numpy()
            + sum(data[f"true_{c}"] for c in CHANNELS if c != "Search")
            + response(spend, *TRUE.loc["Search"])
        )
        local = local * (1 + rng.normal(0, 0.02)) + rng.normal(0, NOISE * np.sqrt(share[g]), WEEKS)
        change[g] = (local[post].mean() - local[pre].mean()) / share[g]  # in national-equivalent $K per week
    effect = change[~treated].mean() - change[treated].mean()
    se = np.sqrt(change[treated].var(ddof=1) / treated.sum() + change[~treated].var(ddof=1) / (~treated).sum())
    spend_cut = cut * data.Search.to_numpy()[post].mean()
    return {
        "sales_lost": float(effect),
        "se": float(se),
        "spend_cut": float(spend_cut),
        "roi_of_cut_spend": float(effect / spend_cut),
        "weeks": weeks,
        "cut": cut,
    }


def implied_loss(params: pd.DataFrame, weeks: int = 12, cut: float = 1.0) -> float:
    """What a model says the same twelve-week switch-off of search would cost, per week."""
    spend = data.Search.to_numpy()
    reduced = spend.copy()
    reduced[-weeks:] *= 1 - cut
    return float((response(spend, *params.loc["Search"]) - response(reduced, *params.loc["Search"]))[-weeks:].mean())


experiment = geo_experiment()


def search_unit_effect(theta: float, k: float) -> float:
    return implied_loss(pd.DataFrame({"beta": [1.0], "k": [k], "theta": [theta]}, index=["Search"]))


calibrated = fit_mmm(X, Z, y, anchor=(1, search_unit_effect, experiment["sales_lost"]))
cal_contrib = contributions(data, calibrated["params"])
search = pd.DataFrame({"sales lost per week with search off ($K)": {"truth": implied_loss(TRUE), "experiment": experiment["sales_lost"], "MMM": implied_loss(fit["params"]), "calibrated MMM": implied_loss(calibrated["params"])},
                       "search: weekly sales added ($K)": {"truth": truth["weekly sales added"]["Search"], "experiment": np.nan, "MMM": est["MMM estimate"]["Search"], "calibrated MMM": cal_contrib["Search"]},
                       "search ROI": {"truth": truth["ROI (sales per $)"]["Search"], "experiment": np.nan, "MMM": est["MMM ROI"]["Search"], "calibrated MMM": cal_contrib["Search"] / SPEND[1]}})  # fmt: skip
print(f"experiment: switching search off for {experiment['weeks']} weeks in 20 of 40 regions costs ${experiment['sales_lost']:.1f}K a week nationally (se {experiment['se']:.1f}); "
      f"the spend removed returned {experiment['roi_of_cut_spend']:.2f} per $")  # fmt: skip
all_models = pd.DataFrame(
    {
        "truth": truth["weekly sales added"],
        "naive regression": naive["regression: sales per $"] * SPEND,
        "MMM": est["MMM estimate"],
        "calibrated MMM": cal_contrib,
    }
)
display(search, all_models)

# %% [markdown]
# > **Insight.** The experiment says switching search off costs \$63K a week, give or take \$12K. The truth
# > is \$54K. The model said \$112K. Pinned to the experiment, the model's search return falls from \$3.21 to
# > \$1.82 per dollar, against a true \$1.59.
# >
# > The calibration fixes search and nothing else. Social is still put at twice its true value and email at
# > more than three times. One experiment buys the truth about one channel.

# %% [markdown]
# ## 6 · The budget
#
# **Why.** The allocation that maximises steady-state sales for a fixed total is the one at which every
# channel's marginal return is equal; otherwise a dollar could be moved from a lower one to a higher one.
# Three planners solve that problem with the same budget and the same limits (each channel between 40% and
# 220% of its current spend):
#
# - **Point estimates:** the model of section 4, taken at face value.
# - **Averaged over the bootstrap:** maximise the mean prediction over the 150 refits, which penalises moves
#   that only pay off under some of them.
# - **Calibrated:** the model of section 5.
# - **Only moves the evidence identifies:** the calibrated model, allowed to move money only between search
#   (which has an experiment) and the TV-plus-social bundle at its current ratio (whose *sum* the data pins
#   down, even though the split is unknown). Email is left alone.
#
# Each plan is then scored against the true response curves, which only a simulation can do.

# %%
BUDGET, LOW, HIGH = SPEND.sum(), 0.4, 2.2


def optimise(predict) -> np.ndarray:
    """Maximise `predict(spend) -> weekly sales added` over allocations with the same total, within the limits."""
    res = optimize.minimize(lambda s: -predict(s), SPEND, method="SLSQP", bounds=[(LOW * s, HIGH * s) for s in SPEND], constraints=[{"type": "eq", "fun": lambda s: s.sum() - BUDGET}],
                            options={"ftol": 1e-10, "maxiter": 300})  # fmt: skip
    return res.x


true_gain = lambda s: float(steady(s, TRUE).sum() - steady(SPEND, TRUE).sum())
PLANS = {"Point estimates": lambda s: steady(s, fit["params"]).sum(), "Averaged over the bootstrap": lambda s: np.mean([steady(s, p).sum() for p in boot]),
         "Calibrated with the experiment": lambda s: steady(s, calibrated["params"]).sum(), "Perfect knowledge": lambda s: steady(s, TRUE).sum()}  # fmt: skip
alloc = {name: optimise(f) for name, f in PLANS.items()}


def bundle_move(d: float) -> np.ndarray:
    """Move d ($K a week) from the TV + social bundle, at its current ratio, into search. Email is left alone."""
    s = SPEND.copy()
    s[[0, 2]] *= 1 - d / SPEND[[0, 2]].sum()
    s[1] += d
    return s


best_d = optimize.minimize_scalar(
    lambda d: -steady(bundle_move(d), calibrated["params"]).sum(),
    bounds=(-0.6 * SPEND[1], min(1.2 * SPEND[1], 0.6 * SPEND[[0, 2]].sum())),
    method="bounded",
).x
PLANS["Only moves the evidence identifies"] = PLANS["Calibrated with the experiment"]
alloc["Only moves the evidence identifies"] = bundle_move(best_d)
budget = pd.DataFrame(
    {
        name: dict(zip(CHANNELS, a))
        | {"promised gain, $K / week": PLANS[name](a) - PLANS[name](SPEND), "true gain, $K / week": true_gain(a)}
        for name, a in alloc.items()
    }
).T
budget.insert(0, "current", np.nan)
budget = budget.drop(columns="current")
budget.loc["Current plan"] = dict(zip(CHANNELS, SPEND)) | {"promised gain, $K / week": 0.0, "true gain, $K / week": 0.0}
budget = budget.loc[
    [
        "Current plan",
        "Point estimates",
        "Averaged over the bootstrap",
        "Calibrated with the experiment",
        "Only moves the evidence identifies",
        "Perfect knowledge",
    ]
]
budget["share of the possible gain"] = (
    budget["true gain, $K / week"] / budget.loc["Perfect knowledge", "true gain, $K / week"]
)
mroi = pd.DataFrame({"true marginal ROI, current plan": marginal(SPEND, TRUE), "true marginal ROI, calibrated plan": marginal(alloc["Calibrated with the experiment"], TRUE),
                     "true marginal ROI, best possible plan": marginal(alloc["Perfect knowledge"], TRUE)}, index=CHANNELS)  # fmt: skip
display(budget, mroi)


# %%
def planner_study(reps: int = 25) -> pd.DataFrame:
    """Repeat the whole exercise on new simulated histories: fit, optimise on point estimates, score against the truth."""
    rows = []
    for seed in range(200, 200 + reps):
        d = simulate(seed)
        spend = d[CHANNELS].mean().to_numpy()
        f = fit_mmm(d[CHANNELS].to_numpy(), baseline_design(d), d.sales.to_numpy(), restarts=2, seed=seed)["params"]
        res = optimize.minimize(
            lambda s: -steady(s, f).sum(),
            spend,
            method="SLSQP",
            bounds=[(LOW * s, HIGH * s) for s in spend],
            constraints=[{"type": "eq", "fun": lambda s: s.sum() - spend.sum()}],
        )
        rows.append({"promised": steady(res.x, f).sum() - steady(spend, f).sum(), "delivered": steady(res.x, TRUE).sum() - steady(spend, TRUE).sum(),
                     "search ROI estimate": contributions(d, f)["Search"] / spend[1], "search share of budget after": res.x[1] / spend.sum(), "search share before": spend[1] / spend.sum()})  # fmt: skip
    return pd.DataFrame(rows)


curse = planner_study()
curse_summary = pd.Series({"histories": len(curse), "mean promised gain, $K / week": curse.promised.mean(), "mean delivered gain, $K / week": curse.delivered.mean(),
                           "plans that delivered less than promised": (curse.delivered < curse.promised).mean(), "plans that lost sales": (curse.delivered < 0).mean(),
                           "mean search ROI estimate (truth %.2f)" % truth["ROI (sales per $)"]["Search"]: curse["search ROI estimate"].mean()})  # fmt: skip
curse_summary.to_frame("point-estimate planner, 25 simulated histories").T

# %% [markdown]
# > **Insight.** The best possible reallocation is worth \$9.9K a week, about 1% of sales. The current plan is
# > not far from optimal, which is the usual situation and the reason precision matters.
# >
# > The model, taken at face value, promises \$72K a week and delivers a loss of \$8.5K. Averaging over the
# > bootstrap does not help (-\$8.3K): all the refits share the same bias. The calibrated model promises less
# > (\$32K) and still loses \$9.0K, because it cuts TV to its floor to fund social and email, the two channels
# > it overestimates.
# >
# > Across 25 simulated histories the pattern is general: the point-estimate plan promises \$36K on average and
# > delivers \$2K, delivers less than promised every single time, and loses sales in a quarter of them. This is
# > the optimiser's curse. An optimiser searches for the largest predicted gain, and the largest predictions
# > are disproportionately the largest errors.
# >
# > The only plan that makes money is the one that refuses most of the model: move budget only between search,
# > which has an experiment, and the TV-plus-social bundle, whose total the data identifies. It delivers
# > \$5.4K a week, 55% of what perfect knowledge would.
# >
# > **Decision.**
# >
# > 1. **Do not reallocate the budget on a marketing mix model alone.** Use it to rank where the uncertainty is,
# >    not to set the split.
# > 2. **Move money only along directions the evidence identifies.** Here that is search against the
# >    TV-plus-social bundle: about \$280K a year on an unchanged budget.
# > 3. **Run the next experiment on the TV and social split.** It is the largest pool of spend whose allocation
# >    the data cannot resolve, and the remaining \$4.5K a week sits there and in email.
# > 4. **Report promised gains with the history of promised against delivered.** A plan that promises 7% and
# >    comes from a method that has delivered 0.2% on average should be read as 0.2%.

# %% [markdown]
# ## 7 · Tests


# %%
def test_adstock_matches_its_recursion_and_its_steady_state():
    x = np.array([10.0, 0.0, 0.0, 5.0])
    assert np.allclose(adstock(x, 0.5), [10, 5, 2.5, 6.25]) and np.allclose(adstock(x, 0.0), x)
    assert adstock(np.full(400, 7.0), 0.6)[-1] == pytest.approx(7 / 0.4)


def test_steady_state_response_and_marginal_are_consistent():
    s = np.array([60.0, 35.0, 30.0, 6.0])
    long_run = np.array([response(np.full(600, s[j]), *TRUE.iloc[j])[-1] for j in range(4)])
    assert np.allclose(steady(s, TRUE), long_run, rtol=1e-6)
    eps = 1e-4
    numeric = np.array(
        [(steady(s + eps * np.eye(4)[j], TRUE)[j] - steady(s - eps * np.eye(4)[j], TRUE)[j]) / (2 * eps) for j in range(4)]
    )
    assert np.allclose(marginal(s, TRUE), numeric, rtol=1e-5)


def test_saturation_curve_is_half_at_k_and_concave():
    assert response(np.array([120.0]), 180.0, 120.0, 0.0)[0] == pytest.approx(90.0)
    assert (marginal(np.full(4, 10.0), TRUE) > marginal(np.full(4, 100.0), TRUE)).all()


def test_linear_step_keeps_betas_non_negative_and_solves_least_squares():
    rng = np.random.default_rng(0)
    Zt, Mt = np.column_stack([np.ones(80), rng.normal(size=80)]), rng.random((80, 3))
    yt = Zt @ [5.0, 1.0] + Mt @ [2.0, 0.0, 3.0] + rng.normal(0, 0.01, 80)
    gamma, beta, sse = solve_linear(Zt, Mt, yt)
    assert (beta >= 0).all() and np.allclose(beta, [2.0, 0.0, 3.0], atol=0.05) and np.allclose(gamma, [5.0, 1.0], atol=0.05)
    _, beta_neg, _ = solve_linear(Zt, Mt, Zt @ [5.0, 1.0] - Mt @ [1.0, 0.0, 0.0])
    assert (beta_neg >= 0).all()


def test_parameter_transform_respects_bounds():
    theta, k = unpack(np.array([-50.0, 0.0, 50.0, 9.0, -9.0, 0.0]), np.array([10.0, 10.0, 10.0]))
    ratio = k / (10.0 / (1 - theta))
    assert theta.min() >= 0 and theta.max() <= 0.9 and ratio.min() >= 0.25 - 1e-9 and ratio.max() <= 4 + 1e-9


def test_model_recovers_contributions_when_its_assumptions_hold():
    assert (recovery.iloc[:, 0].abs() < 2).all()  # without noise the fit returns the truth


def test_optimiser_respects_budget_and_limits_and_equalises_marginal_returns():
    for a in alloc.values():
        assert (
            a.sum() == pytest.approx(BUDGET, rel=1e-6)
            and (a >= LOW * SPEND - 1e-6).all()
            and (a <= HIGH * SPEND + 1e-6).all()
        )
    restricted = alloc["Only moves the evidence identifies"]
    assert restricted[3] == pytest.approx(SPEND[3]) and restricted[0] / restricted[2] == pytest.approx(SPEND[0] / SPEND[2])
    best = alloc["Perfect knowledge"]
    inside = (best > LOW * SPEND + 1e-3) & (best < HIGH * SPEND - 1e-3)
    m = marginal(best, TRUE)[inside]
    assert inside.sum() >= 2 and m.max() - m.min() < 0.02
    assert true_gain(best) >= max(true_gain(a) for a in alloc.values()) - 1e-6


def test_bootstrap_refits_are_complete_and_calibration_moves_search_toward_the_experiment():
    assert len(boot) == 150 and all((p.beta >= 0).all() and p.theta.between(0, 0.9).all() for p in boot)
    assert implied_loss(calibrated["params"]) == pytest.approx(experiment["sales_lost"], rel=1e-6)


def test_experiment_estimates_the_true_effect_within_its_error():
    assert abs(experiment["sales_lost"] - implied_loss(TRUE)) < 3 * experiment["se"]
    repeats = np.array([geo_experiment(seed=s)["sales_lost"] for s in range(20, 60)])
    assert abs(repeats.mean() - implied_loss(TRUE)) < 3 * repeats.std(ddof=1) / np.sqrt(len(repeats))


def test_naive_regression_claims():
    e = naive["error vs true ROI, %"]
    assert e["Search"] > 50 and e["TV"] < -30 and e["Social"] < -30


def test_weak_identification_claims():
    assert (
        recovery.iloc[:, 1].abs().max() > 40
        and recovery.iloc[:2, 2].abs().max() < 12
        and recovery.iloc[2:, 2].abs().min() > 15
    )
    assert (
        together.iloc[0] < -0.4
        and together["TV + Social: low"] < together["TV + Social: true"] < together["TV + Social: high"]
    )
    assert not est["interval covers truth"]["Search"] and est["MMM ROI"]["Search"] > 1.5 * est["true ROI"]["Search"]
    assert est.high["Email"] / est.low["Email"] > 4


def test_calibration_claims():
    assert (
        abs(search["search ROI"]["calibrated MMM"] - search["search ROI"]["truth"])
        < 0.5
        < abs(search["search ROI"]["MMM"] - search["search ROI"]["truth"])
    )
    assert all_models["calibrated MMM"]["Social"] > 1.5 * all_models["truth"]["Social"]


def test_budget_claims():
    gain, promised = budget["true gain, $K / week"], budget["promised gain, $K / week"]
    assert (
        gain["Point estimates"] < 0 < promised["Point estimates"]
        and gain["Averaged over the bootstrap"] < 0
        and gain["Calibrated with the experiment"] < 0
    )
    assert (
        0 < gain["Only moves the evidence identifies"] <= gain["Perfect knowledge"]
        and promised["Point estimates"] > 4 * gain["Perfect knowledge"]
    )
    assert (
        curse_summary.iloc[1] > 5 * max(curse_summary.iloc[2], 1)
        and curse_summary.iloc[3] > 0.9
        and curse_summary.iloc[4] > 0.1
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 8 · Limitations
#
# - **The model has the same functional form as the truth.** Real response curves are not known to be
#   geometric-adstock and hyperbolic. Everything that goes wrong here goes wrong with the model correctly
#   specified; misspecification would add to it.
# - **Least squares, not a full Bayesian model.** Priors on carry-over and saturation are the standard way to
#   stabilise these fits and to bring experiments in. The constraint on $k$ and the pinning of search are the
#   same ideas in a cruder form, chosen so that every step can be checked.
# - **One experiment, taken at its point estimate.** Its own standard error (\$12K on \$63K) is not propagated
#   into the plan. With several experiments the natural next step is a hierarchical model that weighs them.
# - **Steady state.** The optimiser compares constant weekly budgets. Flighting, seasonality of response and
#   price are ignored.
# - **Sales, not profit.** A dollar of sales is not a dollar of margin; with a 40% margin none of these channels
#   pays for its last dollar, which would change the question from "how to split" to "how much to spend".
# - **The 25-history study varies the noise, not the world.** A company has one history. The study says what
#   this method does on average in this kind of world, which is the only way such a claim can be checked.


# %% tags=["export"]
def records(frame: pd.DataFrame, key: str) -> list[dict]:
    return [
        {key: str(k)}
        | {c: (None if pd.isna(v) else (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))) for c, v in row.items()}
        for k, row in frame.iterrows()
    ]


moves = np.linspace(-0.5 * SPEND[1], 1.2 * SPEND[1], 35)
results = {
    "weeks": WEEKS,
    "mean_sales": float(data.sales.mean()),
    "channels": CHANNELS,
    "spend": SPEND.tolist(),
    "truth": records(truth, "channel"),
    "naive": records(naive, "channel"),
    "recovery": records(recovery, "channel"),
    "est": records(est, "channel"),
    "together": {k: float(v) for k, v in together.items()},
    "param_spread": records(param_spread, "channel"),
    "experiment": experiment,
    "search": records(search, "source"),
    "all_models": records(all_models, "channel"),
    "budget": records(budget, "plan"),
    "mroi": records(mroi, "channel"),
    "curse": curse.round(2).to_dict("list"),
    "curse_summary": [float(v) for v in curse_summary],
    "boot": {c: boot_contrib[c].round(1).tolist() for c in CHANNELS},
    "bundle": {
        "d": moves.round(2).tolist(),
        "promised": [
            float(steady(bundle_move(d), calibrated["params"]).sum() - steady(SPEND, calibrated["params"]).sum())
            for d in moves
        ],
        "true": [true_gain(bundle_move(d)) for d in moves],
        "naive_promised": [
            float(steady(bundle_move(d), fit["params"]).sum() - steady(SPEND, fit["params"]).sum()) for d in moves
        ],
        "best_d": float(best_d),
    },
    "calibrated": records(calibrated["params"], "channel"),
    "base": float((Z @ calibrated["gamma"]).mean()),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds11_mmm.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
