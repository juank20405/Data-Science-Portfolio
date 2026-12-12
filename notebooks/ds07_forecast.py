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
# # Demand forecasting, tested the way it will be used
#
# **Question.** A delivery service fixes its driver rota every Monday for the week that starts three weeks later.
# How many orders will each of six zones have on each of those days, how wrong can that be, and how many drivers
# should be scheduled?
#
# **Why the obvious analysis fails.** A forecast is usually judged by its error on a random sample of held-out
# days, with whatever features help. Neither matches how it is used. The planner stands on a Monday and knows
# nothing after it, so last week's demand for the target day does not exist yet. And the decision does not need
# the most likely value. Sending too few drivers costs more than sending too many, so the rota should aim at a
# specific quantile of demand, which requires intervals that are honest out of sample.
#
# **Approach.**
#
# 1. Simulate three years of daily orders in six zones, with trend, two weekly patterns, annual seasonality,
#    holidays, promotions, weather, and a competitor that enters one zone in the final year.
# 2. Backtest with a rolling origin that reproduces the planning calendar: 74 Mondays, each forecasting days 21
#    to 27 ahead.
# 3. Compare seasonal naive, exponential smoothing (ETS) and a global gradient-boosted model.
# 4. Show two ways the error is flattered: features that are not available on the planning date, and random
#    cross-validation.
# 5. Build prediction intervals three ways and measure their coverage, including after the market changes.
# 6. Reconcile zone and city forecasts so that the parts add up to the total.
# 7. Turn the forecast distribution into a staffing level with the newsvendor rule, and price it.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from statsmodels.tsa.holtwinters import ExponentialSmoothing

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

ipytest.autoconfig()
warnings.filterwarnings("ignore", message=".*optimization failed to converge.*")
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The city
#
# Orders in zone $z$ on day $t$ are negative-binomial around a mean with multiplicative components:
#
# $$\log \mu_{zt} = \underbrace{b_z + g_z \, t}_{\text{level, growth}} + \underbrace{w_{k(z), d(t)}}_{\text{weekday}}
# + \underbrace{s(t)}_{\text{annual}} + \underbrace{\beta_h H_t + \beta_e E_t}_{\text{holiday, eve}}
# + \underbrace{\beta_p P_{zt}}_{\text{promotion}} + \underbrace{\beta_r R_t + a_{zt}}_{\text{weather, AR(1) noise}}$$
#
# Two zones are business districts (busy on weekdays) and four are residential (busy at weekends). Holidays and
# promotions are known in advance. Rain and the autocorrelated term $a_{zt}$ are not, and form the irreducible
# part of the error at a three-week horizon. In week 124 a competitor opens in the North zone and its level
# drops by 22%. No model is told.

# %%
ZONES = ("Centre", "North", "East", "South", "West", "Harbour")
HOLIDAYS = (0, 45, 100, 146, 185, 245, 300, 329, 358)  # day of the 364-day year


@dataclass(frozen=True)
class City:
    weeks: int = 156
    base: tuple = (520, 340, 280, 260, 210, 150)  # orders a day at the start
    growth: tuple = (0.10, 0.22, 0.15, 0.05, 0.30, 0.18)  # log growth per year
    business: tuple = (1, 0, 0, 0, 0, 1)  # which zones follow the weekday-heavy pattern
    break_week: int = 124
    break_zone: int = 1
    break_drop: float = 0.22
    dispersion: float = 250.0  # negative-binomial size; lower is noisier


def simulate(c: City = City(), seed: int = 0) -> pd.DataFrame:
    """Daily orders per zone in long format, sorted by zone and day."""
    rng = np.random.default_rng(seed)
    T, Z = c.weeks * 7, len(ZONES)
    t = np.arange(T)
    weekday = np.array([[0.00, -0.04, -0.02, 0.03, 0.16, 0.24, 0.08], [0.10, 0.08, 0.08, 0.10, 0.14, -0.10, -0.22]])
    holiday = np.isin(t % 364, HOLIDAYS)
    eve = np.roll(holiday, -1)
    promo = np.zeros((Z, T), bool)
    for z in range(Z):
        for w in rng.choice(c.weeks, c.weeks // 9, replace=False):  # about six promotion weeks a year per zone
            promo[z, w * 7 : (w + 1) * 7] = True
    rain = rng.random(T) < 0.22
    ar = np.zeros((Z, T))
    for k in range(1, T):
        ar[:, k] = 0.97 * ar[:, k - 1] + rng.normal(0, 0.03, Z)
    log_mu = (
        np.log(c.base)[:, None]
        + np.array(c.growth)[:, None] * t / 364
        + weekday[np.array(c.business)][:, t % 7]
        + 0.10 * np.sin(2 * np.pi * t / 364)
        + 0.05 * np.cos(4 * np.pi * t / 364)
        - 0.45 * holiday
        + 0.20 * eve
        + 0.18 * promo
        + 0.08 * rain
        + ar
    )
    log_mu[c.break_zone, c.break_week * 7 :] += np.log(1 - c.break_drop)
    mu = np.exp(log_mu)
    orders = rng.negative_binomial(c.dispersion, c.dispersion / (c.dispersion + mu))
    rep = lambda a: np.tile(a, Z)
    return pd.DataFrame(
        {
            "z": np.repeat(np.arange(Z), T),
            "zone": np.repeat(ZONES, T),
            "t": rep(t),
            "week": rep(t // 7),
            "dow": rep(t % 7),
            "holiday": rep(holiday),
            "eve": rep(eve),
            "promo": promo.ravel(),
            "orders": orders.ravel(),
        }
    )


CITY = City()
data = simulate(CITY, seed=707)
city_total = data.groupby("t").orders.sum()
print(f"{len(data):,} zone-days | {city_total.mean():,.0f} orders a day city-wide | {CITY.weeks} weeks")
data.groupby("zone", sort=False).orders.agg(["mean", "std", "min", "max"]).round(0)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
weekly = data.groupby(["zone", "week"], sort=False).orders.sum().unstack(0)[list(ZONES)]
for j, zone in enumerate(ZONES):
    ax.plot(weekly.index, weekly[zone] / 1000, color=f"C{j}", lw=1.3, label=zone)
ax.axvline(CITY.break_week, color=INK, ls=":", lw=1)
ax.text(CITY.break_week + 1, weekly.max().max() / 1000 * 0.97, "competitor\nenters North", fontsize=8, va="top")
ax.set(title="Orders per week by zone", xlabel="Week", ylabel="Thousand orders")
ax.legend(ncols=3, loc="upper left", fontsize=8)
ax = axes[1]
profile = data[~data.holiday].groupby(["zone", "dow"], sort=False).orders.mean().unstack(0)
for j, zone in enumerate(ZONES):
    ax.plot(profile.index, profile[zone] / profile[zone].mean(), "o-", color=f"C{j}", lw=1.3, ms=3)
ax.set(title="Two weekly shapes", xlabel="Day of week (0 = Monday)", ylabel="Relative to the zone's average")
fig.tight_layout()

# %% [markdown]
# ## 2 · Features that exist on the planning date
#
# **Why.** On planning Monday $o$ the target days are $o+21$ to $o+27$. The most recent observation is day
# $o-1$, so for any target day the newest usable value of the series is 22 to 28 days old. Every lag feature
# is therefore at least 28 days long, which makes one model valid for all seven target days. Calendar,
# holidays and promotions are known ahead and enter as they are.
#
# Trees cannot extrapolate a trend: a model trained on last year's volumes predicts last year's volumes. So
# the model does not predict orders. It predicts orders **relative to the zone's recent level** (the mean of
# the four weeks ending 28 days before the target), and every lag is expressed relative to that level too.
# The forecast is the predicted ratio times the level. Growth then enters through the level and through
# `momentum`, the ratio of the last two four-week levels.
#
# A column `lag7_rel` (demand one week before the target day) is also built. It is the most predictive feature
# available and it does not exist on the planning date. It is kept to measure what using it would appear to buy.

# %%
HORIZON, LEAD = 28, 21  # newest usable lag; first target day after the planning Monday
FEATURES = [
    "z",
    "dow",
    "holiday",
    "eve",
    "promo",
    "lag28_rel",
    "lag35_rel",
    "lag42_rel",
    "lag49_rel",
    "same_dow_rel",
    "momentum",
    "sin1",
    "cos1",
    "sin2",
    "cos2",
]


def feature_table(d: pd.DataFrame) -> pd.DataFrame:
    """One row per zone-day with features computed from data at least HORIZON days older than the row."""
    f = d[["z", "t", "week", "dow", "holiday", "eve", "promo", "orders"]].copy()
    g = d.groupby("z").orders
    window = lambda newest, oldest: g.transform(lambda s: s.shift(newest).rolling(oldest - newest + 1).mean())
    f["level"] = window(28, 55)  # mean of the four weeks ending 28 days before the row
    f["momentum"] = f.level / window(56, 83)  # against the four weeks before those
    f["lag28"] = g.shift(28)
    for lag in (28, 35, 42, 49):
        f[f"lag{lag}_rel"] = g.shift(lag) / f.level  # the same weekday in earlier weeks, relative to the level
    f["same_dow_rel"] = f[["lag28_rel", "lag35_rel", "lag42_rel", "lag49_rel"]].mean(axis=1)
    for k in (1, 2):
        f[f"sin{k}"], f[f"cos{k}"] = np.sin(2 * np.pi * k * f.t / 364), np.cos(2 * np.pi * k * f.t / 364)
    f["lag7_rel"] = g.shift(7) / f.level  # NOT available at planning time: leak demonstration only
    return f


table = feature_table(data)
table.dropna().head(3)

# %% [markdown]
# ## 3 · A backtest with the planning calendar
#
# **Why.** The only evaluation that predicts how the forecast will perform is one that repeats the way it will
# be made. Each of 74 consecutive Mondays (weeks 78 to 151) plays the planner: fit on everything before that
# Monday, forecast days 21 to 27 ahead, move on a week. The first 26 origins are a burn-in used to calibrate
# intervals in section 5. The last 48, about a year of rotas, are the evaluation.
#
# Three forecasters:
#
# - **Seasonal naive**: the same weekday four weeks before the target, the latest one the planner has seen.
# - **ETS**: Holt-Winters exponential smoothing per zone, damped additive trend, multiplicative weekly season
#   (`statsmodels`). Smoothing parameters are re-estimated every 13 weeks and states are updated every week.
# - **Gradient boosting**: one global model across zones (`scikit-learn`, gamma loss on the ratio to the level),
#   refitted every four weeks.

# %%
FIRST_ORIGIN, FIRST_EVAL, LAST_ORIGIN = 78, 104, 151
ETS_KW = dict(trend="add", damped_trend=True, seasonal="mul", seasonal_periods=7)


def fit_gbm(rows: pd.DataFrame, features: list[str] = FEATURES) -> HistGradientBoostingRegressor:
    """Boosted model of orders relative to the lagged level, weighted by the level so large zones count in proportion."""
    cat = [features.index(c) for c in ("z", "dow") if c in features]
    model = HistGradientBoostingRegressor(
        loss="gamma",
        max_iter=110,
        learning_rate=0.1,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        categorical_features=cat,
        random_state=0,
    )
    return model.fit(rows[features], rows.orders / rows.level, sample_weight=rows.level)


def predict(model, rows: pd.DataFrame, features: list[str] = FEATURES) -> np.ndarray:
    return model.predict(rows[features]) * rows.level.to_numpy()


def backtest(
    d: pd.DataFrame,
    f: pd.DataFrame,
    ets: bool = True,
    features: list[str] = FEATURES,
    first: int | None = None,
    last: int | None = None,
) -> pd.DataFrame:
    """Rolling-origin forecasts. One row per zone and target day, with the origin that produced it."""
    f = f.dropna(subset=[c for c in features if c != "lag7_rel"])
    series = {z: g.orders.to_numpy().astype(float) for z, g in d.groupby("z")}
    out, gbm, ets_params = [], None, {}
    for i, week in enumerate(range(first or FIRST_ORIGIN, (last or LAST_ORIGIN) + 1)):
        o = week * 7
        target = f[(f.t >= o + LEAD) & (f.t < o + LEAD + 7)]
        if i % 4 == 0:
            train = f[f.t < o]
            gbm = fit_gbm(train, features)
            resid_sd = float(np.std(train.orders / predict(gbm, train, features) - 1))
        fc = target[["z", "t", "week", "dow", "holiday", "orders"]].assign(
            origin=week, naive=target.lag28, gbm=predict(gbm, target, features), sd_in=resid_sd
        )
        if ets:
            parts = []
            for z, y in series.items():
                if i % 13 == 0:
                    ets_params[z] = ExponentialSmoothing(y[:o], initialization_method="estimated", **ETS_KW).fit().params
                p = ets_params[z]
                fit = ExponentialSmoothing(y[:o], initialization_method="heuristic", **ETS_KW).fit(
                    smoothing_level=p["smoothing_level"],
                    smoothing_trend=p["smoothing_trend"],
                    smoothing_seasonal=p["smoothing_seasonal"],
                    damping_trend=p["damping_trend"],
                    optimized=False,
                )
                parts.append(fit.forecast(LEAD + 7)[LEAD:])
            fc["ets"] = np.concatenate(parts)
        out.append(fc)
    return pd.concat(out, ignore_index=True)


bt = backtest(data, table)
ev = bt[bt.origin >= FIRST_EVAL]
MODELS = {"naive": "Seasonal naive", "ets": "ETS (Holt-Winters)", "gbm": "Gradient boosting"}


def accuracy(d: pd.DataFrame, cols=MODELS) -> pd.DataFrame:
    naive_mae = (d.orders - d.naive).abs().mean()
    return pd.DataFrame(
        {
            cols[c]: {
                "MAE": (d.orders - d[c]).abs().mean(),
                "WAPE": (d.orders - d[c]).abs().sum() / d.orders.sum(),
                "bias": (d[c] - d.orders).sum() / d.orders.sum(),
                "MAE relative to naive": (d.orders - d[c]).abs().mean() / naive_mae,
            }
            for c in cols
        }
    ).T


scores = accuracy(ev)
before_break = accuracy(ev[(ev.week < CITY.break_week) | (ev.z != CITY.break_zone)]).add_suffix(
    ", excl. North after the break"
)
holidays = accuracy(ev[ev.holiday])[["WAPE"]].add_suffix(" on holidays")
scores.join(before_break[["WAPE, excl. North after the break"]]).join(holidays)

# %%
by_origin = (
    ev.assign(**{c: (ev.orders - ev[c]).abs() for c in MODELS})
    .groupby("origin")[list(MODELS)]
    .sum()
    .div(ev.groupby("origin").orders.sum(), axis=0)
)
gap = by_origin.ets - by_origin.gbm
rng = np.random.default_rng(1)
boot_gap = np.array([gap.sample(len(gap), replace=True, random_state=int(s)).mean() for s in rng.integers(0, 1e9, 2000)])
print(
    f"WAPE, ETS minus boosting, mean over {len(gap)} planning weeks: {gap.mean():+.4f} "
    f"(95% interval {np.quantile(boot_gap, 0.025):+.4f} to {np.quantile(boot_gap, 0.975):+.4f}, bootstrap over weeks)"
)
fig, ax = plt.subplots(figsize=(8.4, 3.5))
for j, c in enumerate(MODELS):
    ax.plot(by_origin.index + 3, 100 * by_origin[c], color=["C5", "C1", "C0"][j], label=MODELS[c], lw=1.6)
ax.axvline(CITY.break_week, color=INK, ls=":", lw=1)
ax.set(title="Error by target week, all zones", xlabel="Target week", ylabel="WAPE, %")
ax.legend(loc="upper left", ncols=3)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Boosting beats exponential smoothing by about two points of WAPE, and the interval for that gap
# > (bootstrapped over planning weeks) excludes zero. Most of the gap is holidays: ETS has no way to know one is
# > coming and is wrong by more than half on those days. On ordinary days the classical model is close, at a
# > fraction of the complexity. The naive forecast is not far behind either, which is the honest scale for all
# > of this: at a three-week horizon most of the remaining error is weather and local noise that no model sees.
#
# ## 4 · Two ways to flatter a forecast
#
# **Why.** Both mistakes below produce a better number in a notebook and nothing in production.
#
# 1. **A feature from the future.** `lag7_rel` is added to the model and the backtest is repeated. The backtest
#    runs, because the historical table has the column. On a real planning Monday it would be empty.
# 2. **Random cross-validation.** Rows are shuffled into five folds, ignoring time. Each test day has training
#    days on both sides of it, so the model interpolates through trend, noise and the competitor's arrival.

# %%
leak = backtest(data, table, ets=False, features=FEATURES + ["lag7_rel"], first=FIRST_EVAL)
leak_eval = leak[leak.origin >= FIRST_EVAL]
rows = table.dropna(subset=FEATURES)
rows = rows[(rows.t >= FIRST_EVAL * 7 + LEAD) & (rows.t < (LAST_ORIGIN + 1) * 7 + LEAD)]
cv_err = np.zeros(len(rows))
for tr, te in KFold(5, shuffle=True, random_state=0).split(rows):
    cv_err[te] = np.abs(rows.orders.to_numpy()[te] - predict(fit_gbm(rows.iloc[tr]), rows.iloc[te]))
wape = lambda err, y: float(np.sum(err) / np.sum(y))
flatter = pd.Series(
    {
        "Rolling-origin backtest, planning-date features (honest)": scores.WAPE["Gradient boosting"],
        "Same backtest with lag7_rel, which does not exist on the planning date": wape(
            (leak_eval.orders - leak_eval.gbm).abs(), leak_eval.orders
        ),
        "Random 5-fold cross-validation on the evaluation year": wape(cv_err, rows.orders),
    },
    name="WAPE of the gradient-boosted model",
)
flatter.to_frame()

# %% [markdown]
# > **Insight.** The same model looks a fifth better with a feature that will not exist on the day, and almost a
# > third better under random cross-validation. Random folds let the model interpolate slow-moving local
# > conditions from the days either side of each test day. On a planning Monday there are no days on the other
# > side.
#
# > **Decision.** Report forecast accuracy only from the rolling-origin backtest at the planning horizon. Any
# > other number sets an expectation the rota will not meet.
#
# ## 5 · Intervals that mean what they say
#
# **Why.** The rota needs a quantile of demand, and a quantile is only as good as the interval machinery behind
# it. Three constructions for a 90% interval around the boosted forecast:
#
# - **In-sample residuals.** Take the spread of the model's relative errors on its own training data and assume
#   a normal distribution. This is what most dashboards do.
# - **Conformal, expanding window.** Use the relative errors of *earlier backtest forecasts whose target date
#   has already passed*. They are out-of-sample errors at the right horizon. The interval is the forecast
#   times $(1 + q)$ for the empirical 5th and 95th percentiles of those errors, with the finite-sample
#   correction $\lceil (n+1)(1-\alpha) \rceil / n$. Under exchangeability this covers at least 90% by
#   construction, with no distributional assumption.
# - **Conformal, rolling window per zone.** The same, using only that zone's last ten weeks of realised errors.
#   It trades sample size for the ability to follow a change.
# - **Adaptive conformal inference** (Gibbs and Candès, 2021). Keep the expanding window, and let each zone's
#   miscoverage level move: $\alpha_{t+1} = \alpha_t + \gamma \, (\alpha - \text{miss}_t)$. Every observed miss
#   widens that zone's next intervals and every hit narrows them, so long-run coverage is held at the target
#   whatever the data does.

# %%
ALPHA, ROLL_WEEKS = 0.10, 10


def conformal_quantiles(past: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Empirical quantiles of past signed relative errors, with the split-conformal finite-sample correction."""
    n = len(past)
    adj = np.where(levels >= 0.5, np.ceil((n + 1) * levels) / n, np.floor((n + 1) * levels) / n)
    return np.quantile(past, np.clip(adj, 0, 1))


def add_intervals(b: pd.DataFrame, gamma: float = 0.005) -> pd.DataFrame:
    """Interval bounds for every forecast, each built only from errors already realised at its planning Monday."""
    b = b.assign(rel=b.orders / b.gbm - 1).reset_index(drop=True)
    t, y, zs, fc, rel = (b[c].to_numpy() for c in ("t", "orders", "z", "gbm", "rel"))
    col = {k: np.full(len(b), np.nan) for k in ("lo_exp", "hi_exp", "lo_roll", "hi_roll", "lo_aci", "hi_aci")}
    alpha, used, both = dict.fromkeys(np.unique(zs), ALPHA), np.zeros(len(b), bool), lambda a: np.array([a / 2, 1 - a / 2])
    for week, g in b.groupby("origin"):
        known = t < week * 7  # targets realised before this planning Monday
        if known.sum() < 200:
            continue
        for i in np.flatnonzero(known & ~used & ~np.isnan(col["lo_aci"])):  # adaptive step: react to newly observed misses
            miss = not (col["lo_aci"][i] <= y[i] <= col["hi_aci"][i])
            alpha[zs[i]] = float(np.clip(alpha[zs[i]] + gamma * (ALPHA - miss), 0.004, 0.5))
        used |= known
        q = conformal_quantiles(rel[known], both(ALPHA))
        idx = g.index.to_numpy()
        col["lo_exp"][idx], col["hi_exp"][idx] = fc[idx] * (1 + q[0]), fc[idx] * (1 + q[1])
        for z in alpha:
            m = idx[zs[idx] == z]
            qz = conformal_quantiles(rel[known & (zs == z) & (t >= (week - ROLL_WEEKS) * 7)], both(ALPHA))
            qa = conformal_quantiles(rel[known], both(alpha[z]))
            col["lo_roll"][m], col["hi_roll"][m] = fc[m] * (1 + qz[0]), fc[m] * (1 + qz[1])
            col["lo_aci"][m], col["hi_aci"][m] = fc[m] * (1 + qa[0]), fc[m] * (1 + qa[1])
    out = b.assign(**col, lo_in=b.gbm * (1 - 1.645 * b.sd_in), hi_in=b.gbm * (1 + 1.645 * b.sd_in))
    return out[out.origin >= FIRST_EVAL].reset_index(drop=True)


iv = add_intervals(bt)
KINDS = {
    "in": "Normal, in-sample residuals",
    "roll": "Conformal, rolling window per zone",
    "exp": "Conformal, expanding window",
    "aci": "Adaptive conformal (ACI)",
}
north_after = (iv.z == CITY.break_zone) & (iv.week >= CITY.break_week) & (iv.week < CITY.break_week + 12)
stable = (iv.z != CITY.break_zone) | (iv.week < CITY.break_week)
cover = lambda m, k: float(((iv.orders >= iv[f"lo_{k}"]) & (iv.orders <= iv[f"hi_{k}"]))[m].mean())
intervals = pd.DataFrame(
    {
        KINDS[k]: {
            "coverage, stable zones and periods": cover(stable, k),
            "coverage, North in the 12 weeks after the break": cover(north_after, k),
            "coverage, everything": cover(slice(None), k),
            "mean width, % of forecast": float(((iv[f"hi_{k}"] - iv[f"lo_{k}"]) / iv.gbm).mean()),
        }
        for k in KINDS
    }
).T
intervals

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
north = (
    iv[iv.z == CITY.break_zone]
    .groupby("week")
    .agg(
        orders=("orders", "sum"),
        gbm=("gbm", "sum"),
        lo=("lo_aci", "sum"),
        hi=("hi_aci", "sum"),
        lo_e=("lo_exp", "sum"),
        hi_e=("hi_exp", "sum"),
    )
)
ax.fill_between(
    north.index, north.lo / 1000, north.hi / 1000, color="C0", alpha=0.18, lw=0, label="Adaptive conformal band"
)
ax.plot(north.index, north.lo_e / 1000, color="C5", lw=1, ls="--", label="Expanding conformal band")
ax.plot(north.index, north.hi_e / 1000, color="C5", lw=1, ls="--")
ax.plot(north.index, north.gbm / 1000, color="C0", label="Forecast made 3 to 4 weeks earlier")
ax.plot(north.index, north.orders / 1000, color=INK, lw=1.4, label="Actual")
ax.axvline(CITY.break_week, color=INK, ls=":", lw=1)
ax.set(
    title="North zone, weekly orders: the forecast learns\nof the competitor a month late",
    xlabel="Target week",
    ylabel="Thousand orders",
)
ax.legend(loc="lower left", fontsize=8)
ax = axes[1]
roll_cov = (
    iv.assign(**{k: (iv.orders >= iv[f"lo_{k}"]) & (iv.orders <= iv[f"hi_{k}"]) for k in KINDS})
    .groupby("week")[list(KINDS)]
    .mean()
    .rolling(6)
    .mean()
)
for k, color in zip(KINDS, ("C5", "C3", "C1", "C0")):
    ax.plot(roll_cov.index, 100 * roll_cov[k], color=color, label=KINDS[k])
ax.axhline(90, color=INK, ls=":", lw=1)
ax.set(title="Coverage of the 90% interval, 6-week average", xlabel="Target week", ylabel="%", ylim=(50, 100))
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** The interval most dashboards show covers about three quarters of outcomes while claiming 90%.
# > In-sample residuals come from a model that has already seen those days, so they understate the error of a
# > forecast made three weeks out. Conformal intervals built from past out-of-sample errors deliver the stated
# > coverage with no distributional assumption.
#
# Two planted traps did not behave as intended, and both results are kept.
#
# The short per-zone window was meant to be the remedy for change. It is the worst conformal variant: local
# conditions are persistent, so ten weeks of one zone's errors hold far fewer independent observations than
# their count suggests, and the window that just ended is a poor sample of the weeks ahead.
#
# The competitor's arrival was meant to break the expanding-window intervals. It did not. The forecast is three
# to four weeks behind the drop, and at this horizon the honest interval is wide enough that a 22% shift mostly
# stays inside it. Adaptive conformal inference therefore had nothing to repair here and matches the expanding
# window. Its guarantee matters when a shift is larger than the interval. Even then it cannot act inside the
# feedback delay: a miss is only observed three weeks after the rota was fixed.
#
# > **Decision.** Use the expanding-window conformal interval. Keep the adaptive version running beside it as
# > insurance, since it costs nothing and bounds long-run miscoverage. Do not use short rolling windows.
#
# ## 6 · Parts that add up: hierarchical reconciliation
#
# **Why.** Finance plans on the city total and operations on the zones. If the city number comes from one model
# and the zones from another, they disagree, and somebody's plan is built on a number nobody else uses. With
# the summing matrix $S$ (one row for the total, an identity block for the zones), any set of base forecasts
# $\hat y$ can be projected onto the coherent subspace:
#
# $$\tilde y = S \, (S^\top S)^{-1} S^\top \, \hat y$$
#
# which is the ordinary-least-squares reconciliation of Hyndman et al. (2011). Three ways to get a city total
# are compared: sum the zone forecasts (bottom-up), forecast the total series directly, and reconcile both.

# %%
total = (
    data.groupby(["t", "week", "dow", "holiday", "eve"], as_index=False)
    .agg(orders=("orders", "sum"), promo=("promo", "mean"))
    .assign(z=0)
)
bt_total = backtest(total, feature_table(total), ets=False, first=FIRST_EVAL)
base = ev.pivot(index="t", columns="z", values="gbm")
direct = bt_total[bt_total.origin >= FIRST_EVAL].set_index("t").gbm.reindex(base.index)
actual = ev.pivot(index="t", columns="z", values="orders")
S = np.vstack([np.ones((1, len(ZONES))), np.eye(len(ZONES))])
P = S @ np.linalg.inv(S.T @ S) @ S.T
reconciled = np.column_stack([direct, base]) @ P.T  # columns: total, then the six zones
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
hierarchy = pd.DataFrame(
    {
        "MAE of the city total": [
            mae(base.sum(axis=1), actual.sum(axis=1)),
            mae(direct, actual.sum(axis=1)),
            mae(reconciled[:, 0], actual.sum(axis=1)),
        ],
        "MAE of zones, mean": [mae(base, actual), np.nan, mae(reconciled[:, 1:], actual)],
        "largest |total - sum of zones|": [
            0.0,
            float(np.abs(direct - base.sum(axis=1)).max()),
            float(np.abs(reconciled[:, 0] - reconciled[:, 1:].sum(axis=1)).max()),
        ],
    },
    index=["Bottom-up: sum of zone forecasts", "Direct forecast of the total", "OLS reconciliation of both"],
)
hierarchy

# %% [markdown]
# > **Insight.** Bottom-up wins here. The zone model is a single global model that already shares information
# > across zones, and summing its forecasts gives a better city total than modelling the total directly.
# > Reconciliation lands between the two base forecasts, as a projection must, and its value is coherence: one
# > set of numbers for finance and operations.
#
# > **Decision.** Publish the bottom-up total. Reconciliation earns its place when the top-level series carries
# > information the parts lack, which a direct model of this total does not.
#
# ## 7 · From forecast to rota: the newsvendor rule
#
# **Why.** One driver handles 25 orders a day. An order that cannot be served on time costs \$6 in refunds and
# lost repeat business. A slot of driver capacity that goes unused costs \$2.40. The capacity $q$ that minimises
# expected cost satisfies
#
# $$P(D \le q^*) = \frac{c_u}{c_u + c_o} = \frac{6}{6 + 2.4} \approx 0.71$$
#
# so the rota should aim at the 71st percentile of demand, not its mean. That percentile comes from the same
# conformal machinery: the forecast times one plus the 71st percentile of past relative errors.
#
# Capacity comes in whole drivers, 25 orders at a time, and that changes the rule. Rounding the quantile up
# always over-serves. The correct discrete rule compares expected cost at the neighbouring whole-driver
# capacities under the predictive distribution and takes the cheaper. Five policies are priced over the
# evaluation year, plus perfect foresight as the floor:
#
# 1. **Current practice**: last known same weekday plus a 10% buffer.
# 2. **Point forecast**: staff to the boosted forecast.
# 3. **Point forecast plus 10%**.
# 4. **Newsvendor quantile, rounded up.**
# 5. **Newsvendor in whole drivers**, chosen by expected cost.

# %%
PER_DRIVER, C_UNDER, C_OVER = 25, 6.0, 2.4
RATIO = C_UNDER / (C_UNDER + C_OVER)


def cost(capacity: np.ndarray, demand: np.ndarray, c_under: float = C_UNDER) -> np.ndarray:
    return c_under * np.maximum(0, demand - capacity) + C_OVER * np.maximum(0, capacity - demand)


def predictive(b: pd.DataFrame, levels: np.ndarray) -> np.ndarray:
    """Demand quantiles at `levels` for every evaluation forecast: forecast x (1 + quantile of the errors known at its origin)."""
    b = b.assign(rel=b.orders / b.gbm - 1)
    parts = [
        g.gbm.to_numpy()[:, None] * (1 + np.quantile(b.rel[b.t < week * 7], levels))[None, :]
        for week, g in b[b.origin >= FIRST_EVAL].groupby("origin")
    ]
    return np.vstack(parts)


def integer_newsvendor(scenarios: np.ndarray, c_under: float = C_UNDER) -> np.ndarray:
    """Capacity in whole drivers that minimises expected cost over equally likely demand scenarios (rows x scenarios)."""
    k0 = np.floor(np.quantile(scenarios, c_under / (c_under + C_OVER), axis=1) / PER_DRIVER)
    candidates = (k0[:, None] + np.arange(-3, 5)[None, :]) * PER_DRIVER
    expected = cost(candidates[:, :, None], scenarios[:, None, :], c_under).mean(axis=2)
    return candidates[np.arange(len(k0)), expected.argmin(axis=1)]


LEVELS = np.round(np.arange(0.40, 0.96, 0.025), 3)
ladder, scenarios = predictive(bt, LEVELS), predictive(bt, np.linspace(0.005, 0.995, 100))
to_capacity = lambda level: np.ceil(np.asarray(level) / PER_DRIVER) * PER_DRIVER
demand = iv.orders.to_numpy()
plans = {
    "Current practice: last known weekday + 10%": to_capacity(iv.naive * 1.10),
    "Point forecast": to_capacity(iv.gbm),
    "Point forecast + 10%": to_capacity(iv.gbm * 1.10),
    f"Newsvendor: {RATIO:.0%} quantile, rounded up": to_capacity(ladder[:, np.argmin(np.abs(LEVELS - RATIO))]),
    "Newsvendor: whole drivers chosen by expected cost": integer_newsvendor(scenarios),
    "Perfect foresight": to_capacity(demand),
}
weeks_eval = iv.week.nunique()
policy = pd.DataFrame(
    {
        name: {
            "annual_cost": cost(cap, demand).sum() * 52 / weeks_eval,
            "share_of_days_fully_served": (cap >= demand).mean(),
            "orders_not_served_pct": 100 * np.maximum(0, demand - cap).sum() / demand.sum(),
            "idle_capacity_pct": 100 * np.maximum(0, cap - demand).sum() / cap.sum(),
            "drivers_per_day": cap.sum() / PER_DRIVER / iv.t.nunique(),
        }
        for name, cap in plans.items()
    }
).T
curve = pd.Series(
    [cost(to_capacity(ladder[:, j]), demand).sum() * 52 / weeks_eval for j in range(len(LEVELS))], index=LEVELS
)
policy

# %%
annual = lambda cap, c_under: cost(cap, demand, c_under).sum() * 52 / weeks_eval
sensitivity = pd.DataFrame(
    [
        {
            "cost_of_an_unserved_order": c,
            "critical_ratio": c / (c + C_OVER),
            "point_forecast_plus_10pct": annual(plans["Point forecast + 10%"], c),
            "newsvendor_whole_drivers": annual(integer_newsvendor(scenarios, c), c),
        }
        for c in (2.0, 6.0, 12.0, 24.0)
    ]
).set_index("cost_of_an_unserved_order")
sensitivity["saving_pct"] = 100 * (1 - sensitivity.newsvendor_whole_drivers / sensitivity.point_forecast_plus_10pct)
sensitivity

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
ax = axes[0]
ax.plot(100 * curve.index, curve / 1e3, "o-", color="C0", ms=3)
ax.axvline(100 * RATIO, color=INK, ls=":", lw=1)
ax.text(100 * RATIO + 0.8, curve.max() / 1e3, f"critical ratio {RATIO:.0%}", fontsize=8, va="top")
ax.set(
    title="Annual cost against the quantile the rota aims at",
    xlabel="Target quantile of demand, %",
    ylabel="$ thousand a year",
)
ax = axes[1]
names = list(policy.index[:5])
short = [
    "Current practice",
    "Point forecast",
    "Point forecast + 10%",
    "Quantile, rounded up",
    "Whole drivers by expected cost",
]
ax.barh(short[::-1], policy.annual_cost[names][::-1] / 1e3, color=["C0", "C2", "C5", "C5", "C1"])
ax.axvline(policy.annual_cost["Perfect foresight"] / 1e3, color=INK, ls=":", lw=1)
ax.set(title="Annual cost of each policy (dotted: perfect foresight)", xlabel="$ thousand a year")
ax.grid(axis="y", visible=False)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Forecast accuracy and the staffing rule are worth roughly the same. Moving from last month's
# > weekday to a model, with the same 10% buffer, saves about a fifth of the cost. Against a well-chosen buffer
# > the newsvendor rule adds little at today's costs, because 10% happens to sit near the optimum for this cost
# > ratio and this much uncertainty. The second table is the argument for the rule. While an unserved order costs
# > between \$6 and \$12 the buffer is as good as the rule, and at \$12 it is marginally better out of sample.
# > At a third of today's cost (a quiet month) or four times it (a peak season, a service-level contract) the
# > fixed buffer is badly wrong, and the rule moves by itself.
#
# > **Decision.** Staff each zone-day to the whole number of drivers with the lowest expected cost under the
# > conformal predictive distribution. Re-price the two cost parameters each quarter. They, not the forecast,
# > set how much slack to carry.
#
# ## 8 · Tests


# %%
def test_features_ignore_everything_after_the_planning_date():
    cut = 700
    changed = data.assign(orders=np.where(data.t >= cut, data.orders * 3 + 7, data.orders))
    a, b = feature_table(data), feature_table(changed)
    usable = [c for c in FEATURES if c not in ("z",)]
    rows = (a.t >= cut) & (a.t < cut + HORIZON)  # targets up to 28 days after the cut see only data before it
    pd.testing.assert_frame_equal(a.loc[rows, usable], b.loc[rows, usable])
    assert not a.loc[rows, "lag7_rel"].equals(b.loc[rows, "lag7_rel"])  # and the leak column does change


def test_backtest_forecasts_do_not_depend_on_later_data():
    first = bt[bt.origin == FIRST_ORIGIN]
    truncated = data[data.t < FIRST_ORIGIN * 7 + LEAD + 7]
    scrambled = truncated.assign(orders=np.where(truncated.t >= FIRST_ORIGIN * 7, 1, truncated.orders))
    again = backtest(scrambled, feature_table(scrambled), last=FIRST_ORIGIN)
    again = again[again.origin == FIRST_ORIGIN]
    assert np.allclose(first.gbm.to_numpy(), again.gbm.to_numpy()) and np.allclose(
        first.ets.to_numpy(), again.ets.to_numpy()
    )


def test_both_models_beat_the_naive_forecast_and_boosting_beats_ets():
    assert (
        scores["MAE relative to naive"]["ETS (Holt-Winters)"] < 0.95
        and scores["MAE relative to naive"]["Gradient boosting"] < 0.85
    )
    assert np.quantile(boot_gap, 0.025) > 0 and abs(scores.bias["Gradient boosting"]) < 0.02


def test_holidays_are_where_ets_loses_most():
    assert holidays["WAPE on holidays"]["ETS (Holt-Winters)"] > 2 * holidays["WAPE on holidays"]["Gradient boosting"]


def test_the_two_flattering_evaluations_look_better_than_the_honest_one():
    assert flatter.iloc[1] < 0.88 * flatter.iloc[0] and flatter.iloc[2] < 0.80 * flatter.iloc[0]


def test_in_sample_intervals_undercover_and_conformal_covers():
    c = intervals["coverage, everything"]
    assert c["Normal, in-sample residuals"] < 0.80
    assert 0.88 < c["Conformal, expanding window"] < 0.95 and 0.88 < c["Adaptive conformal (ACI)"] < 0.95


def test_short_zone_window_undercovers_and_the_break_does_not_break_the_expanding_window():
    assert intervals["coverage, stable zones and periods"]["Conformal, rolling window per zone"] < 0.84
    assert intervals["coverage, North in the 12 weeks after the break"]["Conformal, expanding window"] > 0.85


def test_conformal_quantile_has_the_finite_sample_guarantee():
    rng = np.random.default_rng(0)
    hits = [
        rng.standard_normal() <= conformal_quantiles(rng.standard_normal(40), np.array([0.9]))[0] for _ in range(20_000)
    ]
    assert 0.90 <= np.mean(hits) < 0.93


def test_reconciliation_is_coherent_and_a_projection():
    assert np.allclose(P @ P, P) and np.allclose(P @ S, S)
    assert hierarchy["largest |total - sum of zones|"]["OLS reconciliation of both"] < 1e-6
    assert hierarchy["largest |total - sum of zones|"]["Direct forecast of the total"] > 1


def test_reconciled_total_is_no_worse_than_the_worse_base_forecast():
    m = hierarchy["MAE of the city total"]
    assert (
        m["OLS reconciliation of both"]
        <= max(m["Bottom-up: sum of zone forecasts"], m["Direct forecast of the total"]) + 1e-9
    )


def test_bottom_up_is_the_best_total_here():
    m = hierarchy["MAE of the city total"]
    assert m.idxmin() == "Bottom-up: sum of zone forecasts"


def test_whole_driver_newsvendor_is_cheapest_and_rounding_up_overserves():
    feasible = policy.annual_cost.drop("Perfect foresight")
    assert feasible.idxmin() == "Newsvendor: whole drivers chosen by expected cost"
    served = policy.share_of_days_fully_served
    assert (
        abs(served["Newsvendor: whole drivers chosen by expected cost"] - RATIO)
        < 0.05
        < served.filter(like="rounded up").iloc[0] - RATIO + 0.02
    )
    assert feasible["Point forecast + 10%"] < 0.85 * feasible["Current practice: last known weekday + 10%"]


def test_fixed_buffer_is_near_optimal_today_and_wrong_when_costs_move():
    assert sensitivity.saving_pct[[6.0, 12.0]].abs().max() < 5
    assert sensitivity.saving_pct[[2.0, 24.0]].min() > 10


def test_cost_function_and_critical_ratio():
    d = np.random.default_rng(1).gamma(20, 10, 200_000)
    grid = np.quantile(d, np.linspace(0.3, 0.95, 66))
    best = grid[np.argmin([cost(q, d).mean() for q in grid])]
    assert abs((d <= best).mean() - RATIO) < 0.02


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations and what I would do next
#
# - **Weather is noise here.** A three-week weather forecast has no skill, so that is right at this horizon.
#   A second, short-horizon forecast (two days ahead, with weather) would drive same-week adjustments such as
#   on-call drivers, and the two would be priced together.
# - **The break is found by waiting.** Every method learns about the competitor from lagged demand, a month
#   late. An explicit change-point monitor on forecast errors, or simply telling the model, shortens that.
# - **Reconciliation uses OLS weights.** MinT with a shrunk covariance of base errors weights reliable
#   series more and usually improves on it.
# - **Costs are linear and independent by zone.** Drivers can be moved between neighbouring zones during the
#   day, which pools risk and lowers the quantile each zone needs. That is a stochastic programme, not a
#   per-zone newsvendor.
# - **One simulated city.** The ranking of models is specific to this data. The evaluation design is the part
#   that transfers.

# %% tags=["export"]
weekly_total = iv.groupby("week").agg(
    orders=("orders", "sum"), gbm=("gbm", "sum"), lo=("lo_exp", "sum"), hi=("hi_exp", "sum"), naive=("naive", "sum")
)
history = data.groupby("week").orders.sum()
results = {
    "zones": list(ZONES),
    "weeks": CITY.weeks,
    "orders_per_day": float(city_total.mean()),
    "break_week": CITY.break_week,
    "scores": scores.join(before_break[["WAPE, excl. North after the break"]])
    .join(holidays)
    .reset_index(names="model")
    .to_dict("records"),
    "gap_ets_minus_gbm": [float(gap.mean()), float(np.quantile(boot_gap, 0.025)), float(np.quantile(boot_gap, 0.975))],
    "flatter": flatter.to_dict(),
    "intervals": intervals.reset_index(names="method").to_dict("records"),
    "hierarchy": hierarchy.reset_index(names="method").to_dict("records"),
    "policy": policy.reset_index(names="policy").to_dict("records"),
    "ratio": RATIO,
    "per_driver": PER_DRIVER,
    "c_under": C_UNDER,
    "c_over": C_OVER,
    "sensitivity": sensitivity.reset_index().to_dict("records"),
    "curve": {
        "levels": LEVELS.tolist(),
        "annual_cost": curve.round(0).tolist(),
        "not_served_pct": [
            float(100 * np.maximum(0, demand - to_capacity(ladder[:, j])).sum() / demand.sum()) for j in range(len(LEVELS))
        ],
        "idle_pct": [
            float(100 * np.maximum(0, to_capacity(ladder[:, j]) - demand).sum() / to_capacity(ladder[:, j]).sum())
            for j in range(len(LEVELS))
        ],
        "drivers": [float(to_capacity(ladder[:, j]).sum() / PER_DRIVER / iv.t.nunique()) for j in range(len(LEVELS))],
    },
    "replay": {
        "weeks": weekly_total.index.tolist(),
        "actual": weekly_total.orders.tolist(),
        "forecast": weekly_total.gbm.round(0).tolist(),
        "lo": weekly_total.lo.round(0).tolist(),
        "hi": weekly_total.hi.round(0).tolist(),
        "history_weeks": history.index[80:].tolist(),
        "history": history.iloc[80:].tolist(),
    },
    "runtime_s": round(time.time() - T0, 1),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds07_forecast.results.json").write_text(json.dumps(results, indent=1, default=float))
packages = ("numpy", "pandas", "scikit-learn", "statsmodels", "matplotlib", "pytest")
print("Python", platform.python_version(), "|", ", ".join(f"{p} {version(p)}" for p in packages))
print(f"Executed in {results['runtime_s']} s")
