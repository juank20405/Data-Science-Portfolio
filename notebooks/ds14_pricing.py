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
# # Price elasticity when prices are set by people who watch demand
#
# **Question.** A grocery chain wants to reprice four categories. Two years of its own sales say customers
# barely react to price. Should it believe that?
#
# **Why the obvious analysis fails.** Prices are not set at random. A pricing team raises prices when it
# expects demand to be strong, so high prices and high sales occur in the same weeks. A regression of units on
# price then understates how much customers react, sometimes to the point of the wrong sign.
#
# **Approach.**
#
# 1. Write the demand and pricing equations down and simulate a market from them, so the true elasticities are known.
# 2. Estimate elasticity three ways: product fixed effects, two-way fixed effects, and two-stage least squares
#    with two cost-side instruments. Standard errors are clustered by product.
# 3. Test the instruments: first-stage strength, endogeneity, overidentification.
# 4. Check the estimator itself with a Monte Carlo study: bias, interval coverage, and how both degrade when
#    the instruments are weak or invalid.
# 5. Pool information across products with empirical Bayes, because one product has too little data on its own.
# 6. Validate against an independent randomised price test.
# 7. Turn estimates into a pricing decision that accounts for estimation uncertainty, and score every plan
#    against the truth.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from linearmodels.iv import IV2SLS
from linearmodels.panel import PanelOLS

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 160)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · Model and identification
#
# Demand for product $i$ of category $c$ in week $t$ has constant elasticity $\varepsilon_i$:
#
# $$\log q_{it} = \alpha_i + \gamma_{ct} - \varepsilon_i \log p_{it} + d_{it} + e_{it}$$
#
# $\gamma_{ct}$ is whatever every product of a category shares in a week (season, holidays). The demand shock
# has two parts: $d_{it}$, which the pricing team sees coming (a local event, a heatwave) and the database never
# records, and $e_{it}$, which nobody anticipates. Prices follow costs, the season and the anticipated shock:
#
# $$\log p_{it} = \pi_1 z^{\text{cost}}_{it} + \pi_2 \, s_i \, fx_t + \rho \, \gamma_{ct} + \lambda \, d_{it} + v_{it}$$
#
# With $\lambda > 0$, price is correlated with the error of the demand equation. After removing product and
# category-week effects, the fixed-effects estimate of $-\varepsilon$ converges to
#
# $$-\varepsilon + \frac{\lambda \, \sigma_d^2}{\operatorname{Var}(\tilde p_{it})}$$
#
# so the estimated elasticity is too small by a term that grows with how actively the team prices to demand.
#
# **Instruments.** Two variables move price without touching demand:
#
# - $z^{\text{cost}}_{it}$: the supplier's cost index for the product.
# - $s_i \, fx_t$: the product's import share times the exchange rate, a shift-share instrument. The exchange
#   rate is common to all products, so the identifying variation is the exposure $s_i$.
#
# Two instruments for one endogenous regressor leave one overidentifying restriction, which can be tested.
# In this simulation both are valid by construction. Section 5 breaks that on purpose.

# %%
CATS = ("Pantry staples", "Snacks", "Beverages", "Personal care")


@dataclass(frozen=True)
class Market:
    """Parameters of the simulated market. The defaults are the base case used throughout."""

    eps: tuple = (1.2, 2.2, 3.0, 3.6)  # mean own-price elasticity by category
    cost_share: tuple = (0.78, 0.60, 0.70, 0.60)  # unit cost as a share of today's price
    base_units: tuple = (5200, 3100, 2600, 900)  # typical weekly units per product
    n_prod: int = 12  # products per category
    weeks: int = 104
    het_sd: float = 0.35  # spread of product elasticities around the category mean
    lam: float = 0.38  # response of price to anticipated demand: the source of endogeneity
    pi_cost: float = 0.55  # pass-through of supplier cost to price
    pi_fx: float = 0.60  # pass-through of import cost to price
    strength: float = 1.0  # multiplies both pass-through rates; below 1 weakens the instruments
    violation: float = 0.0  # direct effect of supplier cost on demand; 0 means the exclusion restriction holds


def ar1(rng: np.random.Generator, shape: tuple, rho: float, sd: float) -> np.ndarray:
    """AR(1) paths along the last axis, started from the stationary distribution."""
    x = np.empty(shape)
    x[..., 0] = rng.normal(0, sd / np.sqrt(1 - rho**2), shape[:-1])
    for t in range(1, shape[-1]):
        x[..., t] = rho * x[..., t - 1] + rng.normal(0, sd, shape[:-1])
    return x


def simulate(m: Market = Market(), seed: int = 0) -> pd.DataFrame:
    """One balanced product-week panel, sorted by category, product, week."""
    rng = np.random.default_rng(seed)
    C, n, T = len(CATS), m.n_prod, m.weeks
    N = C * n
    cat = np.repeat(np.arange(C), n)
    eps_i = np.asarray(m.eps)[cat] + rng.normal(0, m.het_sd, N)
    alpha = np.log(np.asarray(m.base_units)[cat] * rng.lognormal(0, 0.5, N))
    p0 = rng.uniform(2, 14, N)
    season = 0.18 * np.sin(2 * np.pi * (np.arange(T) + rng.integers(52, size=(C, 1))) / 52) + rng.normal(0, 0.05, (C, T))
    d = rng.normal(0, 0.16, (N, T))  # anticipated demand shock, never recorded
    e = rng.normal(0, 0.10, (N, T))  # unanticipated demand shock
    z_cost = ar1(rng, (N, T), 0.85, 0.035)  # supplier cost index, log deviation
    share = rng.uniform(0, 1, N)
    z_fx = share[:, None] * ar1(rng, (1, T), 0.90, 0.05)  # import exposure x exchange rate
    logp = (
        m.strength * (m.pi_cost * z_cost + m.pi_fx * z_fx) + 0.22 * season[cat] + m.lam * d + rng.normal(0, 0.012, (N, T))
    )
    logq = alpha[:, None] + season[cat] + d + e - eps_i[:, None] * logp + m.violation * z_cost
    rep = lambda a: np.repeat(a, T)
    return pd.DataFrame(
        {
            "category": pd.Categorical.from_codes(rep(cat), CATS),
            "pid": rep(np.arange(N)),
            "product": rep(np.array([f"{CATS[c][:3].upper()}-{j + 1:02d}" for c in range(C) for j in range(n)])),
            "week": np.tile(np.arange(T), N),
            "logp": logp.ravel(),
            "logq": logq.ravel(),
            "z_cost": z_cost.ravel(),
            "z_fx": z_fx.ravel(),
            "eps_true": rep(eps_i),
            "p0": rep(p0),
            "cost_share": rep(np.asarray(m.cost_share)[cat]),
        }
    )


BASE = Market()
df = simulate(BASE, seed=1414)
print(f"{df['product'].nunique()} products x {df.week.nunique()} weeks = {len(df):,} rows")
df.head()

# %% [markdown]
# `logp` is the log price relative to the product's base price `p0`, so a value of 0.05 is a price about 5%
# above usual. `eps_true` is carried along only to score estimates later. No estimator reads it.

# %%
show = df[df["product"] == "PER-01"]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
ax = axes[0]
ax.plot(show.week, 100 * show.logp, label="Price, % vs usual")
ax.plot(show.week, 100 * (show.logq - show.logq.mean()), label="Units, % vs usual", lw=1.2)
ax.set(title="One product: price and sales over two years", xlabel="Week")
ax.legend(loc="upper left", ncols=2)
ax = axes[1]
by_prod = df[df.category == "Personal care"].groupby("pid")[["logp", "logq"]].transform(lambda s: s - s.mean())
ax.scatter(100 * by_prod.logp, 100 * by_prod.logq, s=6, alpha=0.35, color="C5", linewidths=0)
slope = np.polyfit(by_prod.logp, by_prod.logq, 1)[0]
xs = np.array([-20, 20])
ax.plot(xs, slope * xs, color="C1", label=f"Fitted slope {slope:.2f}")
ax.plot(xs, -BASE.eps[3] * xs, color=INK, ls=":", label=f"True slope {-BASE.eps[3]:.1f}")
ax.set(
    title="Personal care, as recorded", xlabel="Price, % vs product mean", ylabel="Units, % vs product mean", ylim=(-90, 90)
)
ax.legend(loc="upper right")
fig.tight_layout()

# %% [markdown]
# The scatter is the trap in one picture. Within product, a 1% higher price goes with far less than the 3.6%
# drop in units that the true demand curve implies.
#
# ## 2 · Estimators
#
# The panel is balanced, so the two-way within transformation has a closed form: subtract the product mean and
# the category-week mean, add back the category mean. `tsls` is a small NumPy implementation of two-stage least
# squares with a cluster-robust variance. It exists for the Monte Carlo study, where it runs thousands of times.
# The estimates reported for the main sample come from `linearmodels`, and section 9 tests that the two agree
# to eight decimals.
#
# **What 2SLS estimates when products differ.** Each product has its own elasticity. A category-level 2SLS
# does not return their simple mean. Writing $\hat x_{it}$ for the first-stage fitted price,
#
# $$\hat\beta_{2SLS} \;\to\; \sum_i \omega_i \, \varepsilon_i, \qquad \omega_i \propto \sum_t \hat x_{it} \, x_{it}$$
#
# so products whose prices respond more to the instruments (here, the import-heavy ones) count for more.
# `category_estimates` reports both targets.


# %%
def within(data: pd.DataFrame, cols: list[str], week_effects: bool = True) -> pd.DataFrame:
    """Remove product effects and, optionally, category-week effects from `cols`.

    Requires a balanced panel sorted by category, product, week. For such a panel the two-way
    transformation is exact in one pass: x - mean_i(x) - mean_ct(x) + mean_c(x).
    """
    C, T = data.category.nunique(), data.week.nunique()
    out = {}
    for col in cols:
        x = data[col].to_numpy().reshape(C, -1, T)
        x = x - x.mean(axis=2, keepdims=True)
        if week_effects:
            x = x - x.mean(axis=1, keepdims=True)
        out[col] = x.ravel()
    return pd.DataFrame(out, index=data.index)


def tsls(y: np.ndarray, x: np.ndarray, Z: np.ndarray, groups: np.ndarray | None = None) -> dict:
    """2SLS with one endogenous regressor on demeaned data (no intercept).

    Passing Z = x gives OLS. With `groups`, the variance is cluster-robust with the G / (G - 1) correction
    (linearmodels with debiased=True); without, it is the homoskedastic variance. Also returns the first-stage
    F, the p-value of the Sargan overidentification test, and the fitted first stage `xhat`.
    """
    Z = Z.reshape(len(x), -1)
    xhat = Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    sxx = xhat @ xhat
    beta = xhat @ y / sxx
    resid = y - beta * x
    if groups is None:
        var = resid @ resid / len(y) / sxx
    else:
        score = np.bincount(groups, weights=xhat * resid)
        score = score[np.bincount(groups) > 0]
        var = len(score) / (len(score) - 1) * (score @ score) / sxx**2
    k, v = Z.shape[1], x - xhat
    F = (sxx / k) / (v @ v / (len(x) - k)) if v @ v > 1e-12 * sxx else np.inf
    J = (
        len(y) * (resid @ (Z @ np.linalg.lstsq(Z, resid, rcond=None)[0])) / (resid @ resid)
    )  # n * R^2 of residual on instruments
    return {
        "beta": float(beta),
        "se": float(np.sqrt(var)),
        "F": float(F),
        "sargan_p": float(stats.chi2.sf(J, k - 1)) if k > 1 else np.nan,
        "xhat": xhat,
    }


def category_estimates(data: pd.DataFrame) -> pd.DataFrame:
    """Fixed-effects and 2SLS estimates for every category of one market, using `tsls`.

    `truth` is the simple mean of the product elasticities. `truth_w` is what 2SLS converges to when
    products differ: the average weighted by each product's instrument-driven price variation, sum_t xhat_it * x_it.
    """
    w = within(data, ["logq", "logp"] + IV)
    out = []
    for c in CATS:
        k = (data.category == c).to_numpy()
        y, x, Z, g = w.logq.to_numpy()[k], w.logp.to_numpy()[k], w[IV].to_numpy()[k], data.pid.to_numpy()[k]
        ols, iv = tsls(y, x, x, g), tsls(y, x, Z, g)
        eps = data.eps_true.to_numpy()[k]
        out.append(
            {
                "category": c,
                "truth": eps.mean(),
                "truth_w": np.average(eps, weights=iv["xhat"] * x),
                "fe": -ols["beta"],
                "iv": -iv["beta"],
                "se_fe": ols["se"],
                "se_iv": iv["se"],
                "F": iv["F"],
                "sargan_p": iv["sargan_p"],
            }
        )
    return pd.DataFrame(out)


IV = ["z_cost", "z_fx"]
w1 = within(df, ["logq", "logp"], week_effects=False)  # product effects only
w2 = within(df, ["logq", "logp"] + IV)  # product and category-week effects

# %% [markdown]
# ## 3 · Estimates on the main sample
#
# One regression per category. Standard errors are clustered by product: the 104 weeks of one product are not
# independent draws. With only twelve clusters per category the variance carries the $G/(G-1)$ small-sample
# correction (`debiased=True`). The fixed effects are nested within clusters, so they need no further
# degrees-of-freedom adjustment.

# %%
rows, fits = [], {}
for c in CATS:
    k = (df.category == c).to_numpy()
    g = df.loc[k, "pid"]
    fe1 = IV2SLS(w1.logq[k], w1.logp[k], None, None).fit(cov_type="clustered", clusters=g, debiased=True)
    fe2 = IV2SLS(w2.logq[k], w2.logp[k], None, None).fit(cov_type="clustered", clusters=g, debiased=True)
    iv = IV2SLS(w2.logq[k], None, w2.logp[k], w2.loc[k, IV]).fit(cov_type="clustered", clusters=g, debiased=True)
    fits[c] = iv
    lo, hi = -iv.conf_int().loc["logp", ["upper", "lower"]]
    first = iv.first_stage.diagnostics.loc["logp"]
    rows.append(
        {
            "category": c,
            "true": BASE.eps[CATS.index(c)],
            "true_sample": df.loc[k, "eps_true"].mean(),
            "fe_product": -fe1.params["logp"],
            "fe_two_way": -fe2.params["logp"],
            "se_fe": fe2.std_errors["logp"],
            "iv": -iv.params["logp"],
            "se_iv": iv.std_errors["logp"],
            "ci_low": lo,
            "ci_high": hi,
            "first_stage_F_cluster": first["f.stat"],
            "partial_R2": first["partial.rsquared"],
            "wu_hausman_p": iv.wu_hausman().pval,
            "sargan_p": iv.sargan.pval,
            "wooldridge_overid_p": iv.wooldridge_overid.pval,
        }
    )
est = pd.DataFrame(rows).set_index("category")
fast = category_estimates(df).set_index("category")
est["true_weighted"], est["first_stage_F"] = fast.truth_w, fast.F
est[["true", "true_sample", "true_weighted", "fe_product", "fe_two_way", "iv", "se_iv", "ci_low", "ci_high"]]

# %% [markdown]
# Three truths appear in the table. `true` is the category mean the simulation draws from. `true_sample` is
# the mean over the twelve products actually drawn. `true_weighted` is the 2SLS estimand from section 2, and
# it is the fair benchmark for the `iv` column.

# %%
fig, ax = plt.subplots(figsize=(8.2, 3.9))
y = np.arange(len(CATS))[::-1]
ax.scatter(est.fe_product, y + 0.24, marker="s", color="C5", label="Product effects only", zorder=3)
ax.errorbar(
    est.fe_two_way, y + 0.08, xerr=1.96 * est.se_fe, fmt="o", color="C1", capsize=3, label="Two-way fixed effects, 95% CI"
)
ax.errorbar(est.iv, y - 0.08, xerr=1.96 * est.se_iv, fmt="o", color="C0", capsize=3, label="2SLS, 95% CI")
ax.scatter(est.true_weighted, y - 0.24, marker="D", color=INK, label="Truth (2SLS-weighted mean of products)", zorder=3)
ax.axvline(1, color=INK, lw=0.8, ls=":")
ax.text(1.03, y.max() + 0.42, "below 1: raising price raises revenue", fontsize=8, va="center")
ax.set(
    yticks=y,
    yticklabels=CATS,
    title="Elasticity by category and estimator",
    xlabel="Own-price elasticity (positive = units fall when price rises)",
)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2)
fig.tight_layout()

# %% [markdown]
# The fixed-effects estimates are tight and wrong: their intervals exclude the truth in every category, and for
# pantry staples the sign is wrong. Precision is not accuracy. 2SLS is less precise and centred in the right
# place. In this sample three of its four intervals contain the estimand. Personal care's does not: the estimate
# is low by almost three standard errors. That is the kind of draw a 95% interval allows, and it is kept here on
# purpose. Section 4 measures whether the intervals deserve their label, section 7 checks this category against
# an experiment, and section 8 shows why the miss does not change the decision.
#
# > **Insight.** A narrow confidence interval says an estimate is stable. It does not say the estimate is right.
# > Fixed effects is certain about the wrong number, and a business that prices from it will raise every price.
#
# ### Diagnostics
#
# - **First-stage F.** Instrument strength. The usual threshold is 10. For the 5% t-test to keep its size
#   without adjustment, Lee, McCrary, Moreira and Porter (2022) put the threshold at 104.7. Two versions are
#   shown: the classical F, and the cluster-robust F from `linearmodels`. With twelve clusters the robust version
#   is itself noisy, which is why it swings between categories. Both clear every threshold.
# - **Wu-Hausman.** Null hypothesis: price is exogenous, so fixed effects would do. A small p-value rejects it.
# - **Sargan and Wooldridge overidentification.** Null hypothesis: both instruments are valid. A small p-value
#   means at least one is not. These tests cannot detect two instruments that are invalid in the same direction.

# %%
est[["first_stage_F", "first_stage_F_cluster", "partial_R2", "wu_hausman_p", "sargan_p", "wooldridge_overid_p"]]

# %%
print(fits["Personal care"].summary)

# %% [markdown]
# ## 4 · Does the estimator behave? A Monte Carlo study
#
# One sample cannot show whether an interval that claims 95% coverage delivers it. Simulating the market 400
# times can. For each replication and category: the fixed-effects and 2SLS estimates, and whether the 95%
# interval contains the estimand.


# %%
def monte_carlo(m: Market, reps: int, seed0: int = 10_000) -> pd.DataFrame:
    mc = pd.concat([category_estimates(simulate(m, seed0 + s)) for s in range(reps)], ignore_index=True)
    for e in ("fe", "iv"):
        mc[f"cover_{e}"] = (mc[e] - mc.truth_w).abs() <= 1.96 * mc[f"se_{e}"]
    mc["cover_iv_simple_mean"] = (mc.iv - mc.truth).abs() <= 1.96 * mc.se_iv
    return mc


mc = monte_carlo(BASE, reps=400)
mc_summary = mc.groupby("category", observed=True, sort=False).apply(
    lambda g: pd.Series(
        {
            "bias_fe": (g.fe - g.truth_w).mean(),
            "bias_iv": (g.iv - g.truth_w).mean(),
            "rmse_fe": np.sqrt(((g.fe - g.truth_w) ** 2).mean()),
            "rmse_iv": np.sqrt(((g.iv - g.truth_w) ** 2).mean()),
            "coverage_fe": g.cover_fe.mean(),
            "coverage_iv": g.cover_iv.mean(),
            "coverage_iv_simple_mean": g.cover_iv_simple_mean.mean(),
            "mean_F": g.F.mean(),
        }
    ),
    include_groups=False,
)
mc_summary

# %% [markdown]
# Fixed effects: the same large bias in every category, the size the formula in section 1 predicts (section 9
# tests this), and intervals that never contain the truth. 2SLS: bias near zero and coverage near the nominal
# 95% for its own estimand. Against the simple mean of the product elasticities coverage is lower, because
# that is a different quantity. Anyone using a category-level estimate to price individual products should
# know which average they were given. Section 6 deals with products directly.
#
# > **Insight.** The business will only ever have one sample. What licenses acting on it is a property of the
# > procedure, checked here: about 95 of every 100 intervals built this way contain the quantity they claim to.
#
# ## 5 · Stress tests: weak and invalid instruments
#
# Two things can break 2SLS, and neither shows in a single point estimate.
#
# **Weak instruments.** Scale both pass-through rates down so costs barely move prices.
#
# **Invalid instrument.** Let supplier cost affect demand directly (say, suppliers cut quality when their costs
# rise). The exchange-rate instrument stays valid, so the overidentification test has something to detect.

# %%
focus = "Beverages"
weak = []
for s in (1.0, 0.5, 0.25, 0.12, 0.06):
    r = monte_carlo(replace(BASE, strength=s), reps=300, seed0=20_000).query("category == @focus")
    weak.append(
        {
            "strength": s,
            "median_F": r.F.median(),
            "median_iv": r.iv.median(),
            "median_fe": r.fe.median(),
            "truth": r.truth_w.mean(),
            "iqr_iv": r.iv.quantile(0.75) - r.iv.quantile(0.25),
            "coverage_iv": r.cover_iv.mean(),
        }
    )
weak = pd.DataFrame(weak)

invalid = []
for v in (0.0, 0.1, 0.2, 0.4):
    r = monte_carlo(replace(BASE, violation=v), reps=300, seed0=30_000).query("category == @focus")
    invalid.append(
        {
            "violation": v,
            "median_iv": r.iv.median(),
            "truth": r.truth_w.mean(),
            "coverage_iv": r.cover_iv.mean(),
            "sargan_rejects": (r.sargan_p < 0.05).mean(),
        }
    )
invalid = pd.DataFrame(invalid)
weak

# %%
invalid

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
ax = axes[0]
ax.plot(weak.median_F, weak.median_iv, "o-", label="2SLS, median estimate")
ax.fill_between(
    weak.median_F, weak.median_iv - weak.iqr_iv / 2, weak.median_iv + weak.iqr_iv / 2, alpha=0.15, color="C0", lw=0
)
ax.plot(weak.median_F, weak.median_fe, "s--", color="C1", label="Fixed effects, median")
ax.axhline(weak.truth.mean(), color=INK, ls=":", label="Truth")
ax.axvline(10, color="C5", lw=1)
ax.text(10.8, weak.median_fe.min() + 0.05, "F = 10", fontsize=8, color=plt.rcParams["axes.labelcolor"])
ax.set(
    xscale="log",
    xlabel="First-stage F (median over replications)",
    ylabel="Estimated elasticity",
    title=f"{focus}: weak instruments pull 2SLS toward the biased estimate",
)
ax.legend(loc="center right")
ax = axes[1]
ax.plot(weak.median_F, 100 * weak.coverage_iv, "o-")
ax.axhline(95, color=INK, ls=":")
ax.set(
    xscale="log",
    xlabel="First-stage F (median over replications)",
    ylabel="Coverage of the 95% interval, %",
    title="Interval coverage",
    ylim=(60, 100),
)
fig.tight_layout()

# %% [markdown]
# **Weak instruments.** With a strong first stage, 2SLS is centred on the truth. As it weakens, the estimate
# spreads out and drifts toward the fixed-effects value, and the interval stops covering.
#
# **Invalid instrument.** The estimate moves away from the truth while staying precise, so coverage collapses.
# The overidentification test is the only warning, and the `sargan_rejects` column shows how late it arrives:
# coverage is already badly damaged at violations the test rarely flags. It compares what the two instruments
# say, so its power is limited by the weaker of them. A passing Sargan test is not evidence of validity.
#
# The first row holds a second lesson. With both instruments valid the test should reject 5% of the time, and
# it rejects more often. The cause is the heterogeneity from section 2: the two instruments weight products
# differently, so they estimate slightly different averages, and the test reads that difference as a violation.
# With identical products the rejection rate returns to nominal (tested in section 9). A rejection, then, is
# not proof of an invalid instrument either.
#
# > **Decision.** With real data, require a first-stage F far above 10 before using these instruments, argue the
# > exclusion restriction from how suppliers and exchange rates work, and do not treat a passing
# > overidentification test as clearance. Where the stakes justify it, buy certainty with a price test.
#
# ## 6 · Product-level elasticities: partial pooling
#
# Pricing happens per product, and one product has 104 weeks. Per-product 2SLS is unbiased and too noisy to
# act on. The category estimate is precise and ignores real differences between products. Empirical Bayes sits
# between the two: assume $\varepsilon_i \sim N(\mu_c, \tau_c^2)$, estimate $\mu_c$ and $\tau_c^2$ from the
# spread of the noisy estimates, and shrink each product toward its category mean by
#
# $$\tilde\varepsilon_i = \mu_c + B_i \, (\hat\varepsilon_i - \mu_c), \qquad B_i = \frac{\tau_c^2}{\tau_c^2 + \mathrm{se}_i^2}$$


# %%
def shrink(estimate: np.ndarray, se: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Normal-normal empirical Bayes. Returns posterior means, posterior sds and tau^2 (DerSimonian-Laird)."""
    w = 1 / se**2
    mu = np.sum(w * estimate) / np.sum(w)
    Q = np.sum(w * (estimate - mu) ** 2)
    tau2 = max(0.0, (Q - (len(estimate) - 1)) / (np.sum(w) - np.sum(w**2) / np.sum(w)))
    B = tau2 / (tau2 + se**2)
    return mu + B * (estimate - mu), np.sqrt(B) * se, float(tau2)


def product_estimates(data: pd.DataFrame) -> pd.DataFrame:
    """Per-product 2SLS on two-way demeaned data, then shrinkage within category."""
    w = within(data, ["logq", "logp"] + IV)
    rows = []
    for pid, k in data.groupby("pid").indices.items():
        r = tsls(w.logq.to_numpy()[k], w.logp.to_numpy()[k], w[IV].to_numpy()[k])
        first = data.iloc[k[0]]
        rows.append(
            {
                "pid": pid,
                "product": first["product"],
                "category": first.category,
                "eps_true": first.eps_true,
                "raw": -r["beta"],
                "se": r["se"],
                "F": r["F"],
            }
        )
    prod = pd.DataFrame(rows)
    prod["pooled"] = prod.groupby("category", observed=True).raw.transform(
        lambda s: np.average(s, weights=1 / prod.loc[s.index, "se"] ** 2)
    )
    for c, g in prod.groupby("category", observed=True):
        prod.loc[g.index, "shrunk"], prod.loc[g.index, "post_sd"], _ = shrink(g.raw.to_numpy(), g.se.to_numpy())
    return prod


prod = product_estimates(df)
rmse = lambda col: float(np.sqrt(((prod[col] - prod.eps_true) ** 2).mean()))
pooling = pd.Series(
    {
        "No pooling: per-product 2SLS": rmse("raw"),
        "Complete pooling: category estimate": rmse("pooled"),
        "Partial pooling: empirical Bayes": rmse("shrunk"),
    },
    name="RMSE against the true product elasticity",
)
pooling.to_frame()

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharex=True, sharey=True)
lim = (prod.eps_true.min() - 0.6, prod.eps_true.max() + 0.6)
for ax, col, title in ((axes[0], "raw", "Per-product 2SLS"), (axes[1], "shrunk", "After empirical-Bayes shrinkage")):
    for j, c in enumerate(CATS):
        g = prod[prod.category == c]
        ax.scatter(g.eps_true, g[col], color=f"C{j}", s=22, label=c, zorder=3)
    ax.plot(lim, lim, color=INK, ls=":", lw=1)
    ax.set(
        title=f"{title} (RMSE {rmse(col):.2f})",
        xlabel="True product elasticity",
        xlim=lim,
        ylim=(lim[0] - 0.8, lim[1] + 0.8),
    )
axes[0].set_ylabel("Estimated elasticity")
axes[0].legend(loc="upper left")
fig.tight_layout()

# %% [markdown]
# Shrinkage is not a cosmetic step. It cuts the error of the product-level estimates, and section 9 tests that
# it does so on fresh data as well as on this sample.
#
# > **Decision.** Set category-wide moves from the category estimates. Use the shrunk product estimates to rank
# > products for review and to choose which ones get an individual move.
#
# ## 7 · An independent check: a randomised price test
#
# Observational estimates rest on assumptions about the instruments. A price test does not. For eight weeks,
# 30 of 60 stores sell Personal care 8% cheaper. The analysis is ANCOVA: regress test-period log units on
# treatment and the same store's pre-period log units, which removes most of the variance from store size.
# A category-wide price cut measures the volume-weighted response, so the benchmark is computed the same way.


# %%
def price_test(data: pd.DataFrame, category: str, seed: int, n_stores: int = 60, cut: float = 0.08, weeks: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    products = (
        data[data.category == category]
        .groupby("pid")
        .agg(eps=("eps_true", "first"), units=("logq", lambda s: np.exp(s).mean()))
    )
    share = (products.units / products.units.sum()).to_numpy()
    response = float(share @ (1 - cut) ** (-products.eps.to_numpy()))  # category volume multiplier under the cut
    size = rng.lognormal(5.2, 0.4, n_stores)
    treat = rng.permutation(n_stores) < n_stores // 2
    noise = lambda: rng.normal(0, 0.12 / np.sqrt(weeks), n_stores)
    stores = pd.DataFrame(
        {
            "treat": treat.astype(int),
            "pre": np.log(size) + noise(),
            "post": np.log(size * np.where(treat, response, 1.0)) + noise(),
        }
    )
    fit = smf.ols("post ~ treat + pre", stores).fit(cov_type="HC2")
    scale = -1 / np.log(1 - cut)
    unadjusted = smf.ols("post ~ treat", stores).fit(cov_type="HC2")
    return {
        "elasticity": scale * fit.params["treat"],
        "se": scale * fit.bse["treat"],
        "se_unadjusted": scale * unadjusted.bse["treat"],
        "truth": scale * np.log(response),
        "mde": (1.96 + 0.84) * scale * fit.bse["treat"],
    }


test = price_test(df, "Personal care", seed=77)
pc = est.loc["Personal care"]
pd.DataFrame(
    {"estimate": [test["elasticity"], pc.iv, pc.fe_two_way], "se": [test["se"], pc.se_iv, pc.se_fe]},
    index=["Randomised price test (ANCOVA)", "2SLS on sales history", "Two-way fixed effects on sales history"],
)

# %%
print(f"Volume-weighted truth for this price cut: {test['truth']:.2f}")
print(f"Pre-period adjustment cuts the standard error from {test['se_unadjusted']:.2f} to {test['se']:.2f}")
print(f"Smallest elasticity this design detects with 80% power: {test['mde']:.2f}")

# %% [markdown]
# > **Insight.** Two methods with different assumptions agree with each other and with the truth, and the
# > fixed-effects estimate is the outlier. The pre-period adjustment is what makes a 60-store test usable at all:
# > without it the standard error is seven times larger.
#
# ## 8 · From estimate to decision
#
# With constant elasticity and unit cost $k$ (as a share of today's price), profit after a relative price move
# $m$ is today's profit times
#
# $$R(m, \varepsilon) = (1+m)^{-\varepsilon} \, \frac{1 + m - k}{1 - k}$$
#
# and the unconstrained optimum is the Lerner price $p^* = p_0 \, k \, \varepsilon / (\varepsilon - 1)$. Company
# policy caps a move at ±10% per review.
#
# The elasticity is an estimate. If $\varepsilon \sim N(\hat\varepsilon, s^2)$, expected profit has a closed form,
# because $(1+m)^{-\varepsilon}$ is lognormal:
#
# $$E[R(m, \varepsilon)] = \exp\!\big(-\hat\varepsilon L + \tfrac12 s^2 L^2\big) \, \frac{1 + m - k}{1 - k}, \qquad L = \log(1+m)$$
#
# Each plan picks the move that maximises this. Four plans are scored against the true product elasticities:
#
# 1. **Naive**: one move per category from the fixed-effects estimates.
# 2. **2SLS by category**: one move per category.
# 3. **2SLS with shrinkage, by product**: one move per product from the empirical-Bayes posterior.
# 4. **Oracle**: one move per product from the true elasticities. Unattainable; it is the ceiling.

# %%
CAP = 0.10
GRID = np.linspace(-CAP, CAP, 81)
PLANS = ("Naive (fixed effects)", "2SLS by category", "2SLS + shrinkage by product", "Oracle (true elasticities)")


def profit_ratio(move, eps, cost_share):
    """Profit after a relative price move, as a multiple of today's profit."""
    return (1 + move) ** (-eps) * (1 + move - cost_share) / (1 - cost_share)


def best_move(eps_hat, se, cost_share) -> np.ndarray:
    """Move within the cap that maximises expected profit when the elasticity is N(eps_hat, se^2). Vectorised."""
    eps_hat, se, k = (np.atleast_1d(np.asarray(a, dtype=float))[:, None] for a in (eps_hat, se, cost_share))
    L = np.log1p(GRID)[None, :]
    expected = np.exp(-eps_hat * L + 0.5 * se**2 * L**2) * (1 + GRID[None, :] - k) / (1 - k)
    return GRID[expected.argmax(axis=1)]


def score_plans(data: pd.DataFrame, cat: pd.DataFrame, prod: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Price moves and realised change in annual profit, per product and plan.

    `cat` holds category estimates (fe, se_fe, iv, se_iv) indexed by category; `prod` comes from product_estimates.
    Realised profit uses the true product elasticities, which only a simulation can supply.
    """
    items = prod.merge(
        data.groupby("pid").agg(
            p0=("p0", "first"), cost_share=("cost_share", "first"), weekly_units=("logq", lambda s: np.exp(s).mean())
        ),
        on="pid",
    )
    items["profit_today"] = 52 * items.weekly_units * items.p0 * (1 - items.cost_share)
    c = cat.loc[items.category.astype(str)]
    moves = pd.DataFrame(
        {
            PLANS[0]: best_move(c.fe, c.se_fe, items.cost_share),
            PLANS[1]: best_move(c.iv, c.se_iv, items.cost_share),
            PLANS[2]: best_move(items.shrunk, items.post_sd, items.cost_share),
            PLANS[3]: best_move(items.eps_true, 0.0, items.cost_share),
        }
    )
    gain = moves.apply(lambda mv: items.profit_today * (profit_ratio(mv, items.eps_true, items.cost_share) - 1))
    cat_name = items.category.astype(str)
    return moves.assign(category=cat_name), gain.assign(category=cat_name, profit_today=items.profit_today)


moves, gain = score_plans(df, est.rename(columns={"fe_two_way": "fe"}), prod)
outcome = gain.groupby("category", sort=False)[list(PLANS)].sum()
outcome.loc["All categories"] = outcome.sum()
(outcome / 1e3).round(0).astype(int).rename_axis("Change in annual profit, $ thousand")

# %%
moves.groupby("category", sort=False).mean().rename_axis("Mean price move by plan").map("{:+.1%}".format)

# %% [markdown]
# **Direction before size.** Raising a price pays when $\varepsilon < 1/(1-k)$ and cutting pays above it. An
# estimation error matters to the extent that it crosses that line.

# %%
direction = pd.DataFrame(
    {
        "break_even": 1 / (1 - np.asarray(BASE.cost_share)),
        "truth": est.true_sample.to_numpy(),
        "fixed_effects": est.fe_two_way.to_numpy(),
        "iv": est.iv.to_numpy(),
    },
    index=est.index,
)
direction["iv_says"] = np.where(direction.iv < direction.break_even, "raise", "cut")
direction["prob_direction_wrong"] = stats.norm.cdf(-(direction.iv - direction.break_even).abs() / est.se_iv)
direction

# %% [markdown]
# Personal care: the 2SLS estimate is low in this sample, and both it and the truth sit far above the
# break-even, so the decision is the same. Snacks is the opposite case. The estimate lands almost on the line,
# the data cannot tell which side the truth is on, and the category plan barely moves the price. That is where
# the next price test should be run: it is the only category where better information would change the action.
#
# > **Decision.** Raise Pantry staples by the cap. Raise Beverages. Cut Personal care by the cap. Hold Snacks
# > near today's price and test it before moving.

# %%
total = outcome.loc["All categories"]
pc = est.loc["Personal care"]
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
ax.barh(total.index[::-1], total[::-1] / 1e6, color=["C5", "C2", "C0", "C1"])
ax.set(xlabel="Change in annual profit, $ million", title="Each plan, scored against the truth")
for i, v in enumerate(total[::-1] / 1e6):
    ax.text(v, i, f" ${v:.2f}M", va="center", fontsize=9)
ax.set_xlim(0, total.max() / 1e6 * 1.25)
ax.grid(axis="y", visible=False)
ax = axes[1]
k_pc = BASE.cost_share[3]
eps_draws = pc.iv + pc.se_iv * np.random.default_rng(5).standard_normal(4000)
wide = np.linspace(-0.2, 0.2, 81)
curves = 100 * (profit_ratio(wide[:, None], eps_draws[None, :], k_pc) - 1)
ax.fill_between(
    100 * wide,
    np.percentile(curves, 5, axis=1),
    np.percentile(curves, 95, axis=1),
    alpha=0.15,
    color="C0",
    lw=0,
    label="2SLS, 90% band",
)
ax.plot(100 * wide, curves.mean(axis=1), color="C0", label="2SLS, expected")
ax.plot(
    100 * wide,
    100 * (profit_ratio(wide, pc.fe_two_way, k_pc) - 1),
    color="C1",
    ls="--",
    label="What fixed effects predicts",
)
ax.plot(100 * wide, 100 * (profit_ratio(wide, pc.true_sample, k_pc) - 1), color=INK, ls=":", label="Truth")
ax.axvspan(-10, 10, color="C5", alpha=0.08, lw=0)
ax.set(xlabel="Price move, %", ylabel="Change in profit, %", title="Personal care: profit against price", ylim=(-45, 30))
ax.legend(loc="lower center", ncols=2)
fig.tight_layout()

# %% [markdown]
# One market is one draw. The same comparison over 200 simulated markets shows whether the ranking is a property
# of the methods or of this sample.


# %%
def policy_study(m: Market, reps: int, seed0: int = 60_000) -> pd.DataFrame:
    rows = []
    for s in range(reps):
        data = simulate(m, seed0 + s)
        _, g = score_plans(data, category_estimates(data).set_index("category"), product_estimates(data))
        rows.append(g[list(PLANS)].sum() / g.profit_today.sum())
    return pd.DataFrame(rows)


policy = policy_study(BASE, reps=200)
policy_summary = pd.DataFrame(
    {
        "mean_gain_pct_of_profit": 100 * policy.mean(),
        "p10": 100 * policy.quantile(0.10),
        "p90": 100 * policy.quantile(0.90),
        "share_of_oracle_gain": policy.mean() / policy[PLANS[3]].mean(),
        "beats_naive_in": policy.gt(policy[PLANS[0]], axis=0).mean(),
        "beats_2sls_by_category_in": policy.gt(policy[PLANS[1]], axis=0).mean(),
    }
)
policy_summary

# %% [markdown]
# Across markets the naive plan still earns something, because raising staples is right under any estimate, and
# it loses that on the categories where customers react. The 2SLS plans beat it in every simulated market and
# capture most of what the oracle earns. Product-level moves from the shrunk estimates add a small further gain,
# and not in every market: the honest reading is that shrinkage matters more for ranking products than for
# total profit under a ±10% cap.
#
# ## 9 · Tests
#
# The tests run inside the notebook with pytest. They cover the algebra (does the within transformation remove
# what it claims, does my 2SLS match the library), the statistics (recovery of planted parameters, coverage,
# direction of the bias predicted in section 1) and the decision logic (policy cap, Lerner optimum).


# %%
def test_within_removes_product_and_category_week_means():
    w = within(df, ["logq"])
    assert np.abs(w.logq.groupby(df.pid).mean()).max() < 1e-10
    assert np.abs(w.logq.groupby([df.category, df.week], observed=True).mean()).max() < 1e-10


def test_within_matches_panel_ols_with_two_way_effects():
    g = df[df.category == "Snacks"].set_index(["product", "week"])
    lib = PanelOLS(g.logq, g[["logp"]], entity_effects=True, time_effects=True).fit()
    k = (df.category == "Snacks").to_numpy()
    mine = tsls(w2.logq.to_numpy()[k], w2.logp.to_numpy()[k], w2.logp.to_numpy()[k])
    assert abs(lib.params["logp"] - mine["beta"]) < 1e-8


def test_tsls_matches_linearmodels():
    for c in CATS:
        k = (df.category == c).to_numpy()
        mine = tsls(w2.logq.to_numpy()[k], w2.logp.to_numpy()[k], w2[IV].to_numpy()[k], df.pid.to_numpy()[k])
        assert abs(mine["beta"] - fits[c].params["logp"]) < 1e-8
        assert abs(mine["se"] - fits[c].std_errors["logp"]) < 1e-8
        assert abs(mine["sargan_p"] - fits[c].sargan.pval) < 1e-8


def test_iv_estimates_are_within_three_standard_errors_of_their_estimand():
    z = (est.iv - est.true_weighted) / est.se_iv
    assert (z.abs() < 3).all()
    assert (z.abs() < 1.96).sum() == 3  # the prose in section 3 says three of four intervals cover


def test_fixed_effects_bias_has_the_sign_and_size_the_model_predicts():
    k = (df.category == "Beverages").to_numpy()
    predicted = BASE.lam * 0.16**2 / w2.logp[k].var()
    observed = mc.query("category == 'Beverages'").eval("truth_w - fe").mean()
    assert observed > 0 and abs(observed / predicted - 1) < 0.10


def test_iv_coverage_is_near_nominal():
    assert mc.cover_iv.mean() > 0.90 and mc.cover_fe.mean() < 0.05


def test_weak_instruments_lose_coverage_and_drift_to_ols():
    strong, weakest = weak.iloc[0], weak.iloc[-1]
    assert abs(strong.median_iv - strong.truth) < 0.05
    assert abs(weakest.median_iv - weakest.truth) > 0.3 and weakest.median_F < 10


def test_overidentification_test_gains_power_with_the_violation_but_trails_the_damage():
    assert invalid.sargan_rejects.is_monotonic_increasing and invalid.sargan_rejects.iloc[-1] > 0.5
    assert invalid.coverage_iv.iloc[2] < 0.70 and invalid.sargan_rejects.iloc[2] < 0.5


def test_sargan_has_nominal_size_only_when_products_are_identical():
    same = monte_carlo(replace(BASE, het_sd=0.0), reps=300, seed0=70_000)
    assert (same.sargan_p < 0.05).mean() < 0.08 < (mc.sargan_p < 0.05).mean()


def test_only_snacks_has_an_uncertain_direction():
    wrong = direction.prob_direction_wrong
    assert wrong["Snacks"] > 0.25 and (wrong.drop("Snacks") < 0.05).all()


def test_shrinkage_beats_no_pooling_on_fresh_markets():
    wins = 0
    for seed in range(8):
        p = product_estimates(simulate(BASE, 50_000 + seed))
        wins += ((p.shrunk - p.eps_true) ** 2).mean() < ((p.raw - p.eps_true) ** 2).mean()
    assert wins == 8


def test_price_test_agrees_with_truth_and_with_iv():
    assert abs(test["elasticity"] - test["truth"]) < 2 * test["se"]
    assert abs(test["elasticity"] - pc.iv) < 2 * np.hypot(test["se"], pc.se_iv)


def test_best_move_respects_cap_and_matches_lerner_when_interior():
    assert (moves[list(PLANS)].abs() <= CAP + 1e-12).all().all()
    eps, k = 3.0, 0.70  # Lerner: p* / p0 = k * eps / (eps - 1) = 1.05
    assert abs(best_move(eps, 0.0, k)[0] - 0.05) <= GRID[1] - GRID[0]


def test_closed_form_expected_profit_matches_brute_force_integration():
    eps = 2.5 + 0.4 * np.random.default_rng(1).standard_normal(200_000)
    brute = GRID[profit_ratio(GRID[:, None], eps[None, ::50], 0.6).mean(axis=1).argmax()]
    assert abs(best_move(2.5, 0.4, 0.6)[0] - brute) <= 2 * (GRID[1] - GRID[0])


def test_plan_ranking_holds_on_average_across_markets():
    mean = policy.mean()
    assert mean[PLANS[0]] < mean[PLANS[1]] < mean[PLANS[3]] and mean[PLANS[0]] < mean[PLANS[2]] < mean[PLANS[3]]


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 10 · Limitations and what I would do next
#
# - **Instrument validity is assumed, then probed.** Here the instruments are valid because the simulation
#   makes them so. With real data the exclusion restriction is an argument about how suppliers and exchange
#   rates work, supported by the overidentification test and a randomised test wherever one can be run.
# - **No cross-price effects.** Products in a category substitute for each other. A full treatment estimates
#   a demand system (nested logit or AIDS) and prices the category jointly.
# - **Constant elasticity.** Real demand has price thresholds and reference-price effects. The ±10% cap keeps
#   the plan inside the range where the approximation was estimated.
# - **Static.** Competitor response and stockpiling around promotions are not modelled; the first shifts the
#   long-run elasticity down, the second inflates short-run estimates.
# - **Twelve clusters per category.** Cluster-robust intervals are slightly narrow at this size (section 4).
#   A wild cluster bootstrap would be the next refinement.

# %% tags=["export"]
results = {
    "estimates": est.reset_index().to_dict("records"),
    "monte_carlo": mc_summary.reset_index().to_dict("records"),
    "weak": weak.to_dict("records"),
    "invalid": invalid.to_dict("records"),
    "pooling_rmse": pooling.to_dict(),
    "price_test": test,
    "plan_total": total.to_dict(),
    "plan_by_category": outcome.drop("All categories").to_dict(),
    "policy": policy_summary.reset_index(names="plan").to_dict("records"),
    "direction": direction.reset_index().to_dict("records"),
    "moves": moves.groupby("category", sort=False)[list(PLANS)].mean().reset_index().to_dict("records"),
    "mc_draws": mc.query("category == 'Beverages'")[["fe", "iv", "truth_w"]].round(4).to_dict("list"),
    "profit_today": float(gain.profit_today.sum()),
    "simulator": {
        "category": "Personal care",
        "cost_share": k_pc,
        "iv": float(pc.iv),
        "se_iv": float(pc.se_iv),
        "fe": float(pc.fe_two_way),
        "truth": float(pc.true_sample),
        "profit_today": float(gain.loc[gain.category == "Personal care", "profit_today"].sum()),
    },
    "n_products": int(df.pid.nunique()),
    "n_weeks": int(df.week.nunique()),
    "runtime_s": round(time.time() - T0, 1),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds14_pricing.results.json").write_text(json.dumps(results, indent=1, default=float))
packages = ("numpy", "pandas", "scipy", "statsmodels", "linearmodels", "matplotlib", "pytest")
print("Python", platform.python_version(), "|", ", ".join(f"{p} {version(p)}" for p in packages))
print(f"Executed in {results['runtime_s']} s")
