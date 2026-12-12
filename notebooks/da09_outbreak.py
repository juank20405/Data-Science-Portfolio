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
# # Tracking an outbreak
#
# **Question.** Reported cases are noisy and late. How do you tell whether an epidemic is growing or shrinking,
# and whether measures worked?
#
# **Why the obvious analysis fails.**
#
# - **"Look at the curve of cases by the day people fell ill."** It is the right curve, and its last two weeks are
#   always too low, because the reports for those days have not all arrived. Every outbreak looks as if it is
#   turning, every day.
# - **"Then use the daily count of reports."** That count is complete, and it describes infections of a week and a
#   half ago. It is also bent by the weekend.
# - **"Regions that acted later had more cases, so that is what waiting costs."** The outbreak also arrived
#   later in some regions. The calendar date of a decision says little; how far the outbreak had got says a lot.
#
# **Approach.**
#
# 1. Simulate an outbreak in five regions as a renewal process, with a reporting system that has a delay and a
#    weekend, so the true reproduction number is known every day.
# 2. Estimate the reporting delay from an incomplete table of reports (chain ladder), by weekday.
# 3. Nowcast the last two weeks: what the curve will look like once all reports are in, with an interval.
# 4. Estimate the reproduction number with the method of Cori et al., implemented and tested here.
# 5. Replay the outbreak day by day. Four analysts, each with only the data available that day, say whether it is
#    growing or shrinking. Score when each one calls the two turns.
# 6. Measure what the measures did, and what ten more days of waiting cost, against the simulator's answer.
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
from scipy.signal import lfilter

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.2f}".format, "display.width", 190)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · An outbreak, and the reports it leaves
#
# Infections follow a renewal process: the people infected today are the people infected on earlier days, weighted
# by how infectious someone is $s$ days after infection (the generation interval $g_s$), times the reproduction
# number:
#
# $$I_t \sim \text{Poisson}\Big(R_t \sum_{s \ge 1} g_s\, I_{t-s}\Big), \qquad
# R_t = R_0\,(1 - c_t)\,\frac{S_t}{N}$$
#
# where $c_t$ is the share of contacts removed by measures and $S_t/N$ the share of people still susceptible.
# Measures remove 68% of contacts. The Capital and the Coast introduce them on day 45 and reopen partly on day
# 100; the other three regions introduce them on day 55. The outbreak does not start on the same day everywhere.
#
# The health system sees 40% of infections. A case appears in the data twice: with the day symptoms began, about
# five days after infection, and with the day the report was filed, a few days after that. Fewer reports are
# filed at weekends; most of those wait for Monday.

# %%
DAYS, DMAX = 150, 14
R0, CUT, RELAXED_CUT, ASCERTAINED, SEED_PER_DAY = 2.3, 0.68, 0.45, 0.40, 4
REGIONS = pd.DataFrame(
    {
        "population": [4.2e6, 2.1e6, 1.6e6, 1.2e6, 0.6e6],
        "arrival": [0, 4, 6, 12, 22],
        "measures": [45, 45, 55, 55, 55],
        "reopening": [100, 100, DAYS, DAYS, DAYS],
    },
    index=["Capital", "Coast", "North", "Valley", "Highlands"],
)
WEEKDAY = np.arange(DAYS) % 7  # day 0 is a Monday
REPORT_DAY = np.add.outer(np.arange(DAYS), np.arange(DMAX + 1))  # day each cell of the table is reported


def discrete_gamma(mean: float, sd: float, first: int, last: int) -> np.ndarray:
    """P(X = k) for k = first..last: a gamma with this mean and sd, cut into whole days and renormalised."""
    shape, scale = (mean / sd) ** 2, sd**2 / mean
    k = np.arange(first, last + 1)
    pmf = stats.gamma.cdf(k + 0.5, shape, scale=scale) - stats.gamma.cdf(np.maximum(k - 0.5, 0), shape, scale=scale)
    return pmf / pmf.sum()


def delay_by_weekday(base: np.ndarray, hold: float = 0.6) -> np.ndarray:
    """Reporting delay for each weekday of onset: a share `hold` of reports due at a weekend waits for Monday."""
    out = np.zeros((7, len(base)))
    for w in range(7):
        for d, p in enumerate(base):
            wait = {5: 2, 6: 1}.get((w + d) % 7, 0)
            moved = hold if wait else 0.0
            out[w, d] += p * (1 - moved)
            out[w, min(d + wait, len(base) - 1)] += p * moved
    return out


GEN = discrete_gamma(5.5, 2.5, 1, 20)  # infection to infection, days 1..20
INCUBATION = discrete_gamma(5.0, 2.4, 1, 14)  # infection to first symptoms, days 1..14
DELAY = delay_by_weekday(discrete_gamma(3.5, 2.4, 0, DMAX))  # symptoms to report, days 0..14, by weekday of onset


def simulate(
    population: float, arrival: int, measures: int, reopening: int = DAYS, rng=None
) -> tuple[np.ndarray, np.ndarray]:
    """Infections per day and the true reproduction number. With no generator, the expected path."""
    infections, r_true, susceptible = np.zeros(DAYS), np.zeros(DAYS), float(population)
    for t in range(DAYS):
        cut = 0.0 if t < measures else (CUT if t < reopening else RELAXED_CUT)
        past = infections[max(0, t - len(GEN)) : t][::-1]
        r_true[t] = R0 * (1 - cut) * susceptible / population
        mean = r_true[t] * (past @ GEN[: len(past)]) + SEED_PER_DAY * (arrival <= t < arrival + 5)
        infections[t] = min(mean if rng is None else rng.poisson(mean), susceptible)
        susceptible -= infections[t]
    return infections, r_true


def report_table(infections: np.ndarray, rng) -> np.ndarray:
    """Reported cases: one row per day of first symptoms, one column per day from symptoms to report."""
    found = rng.binomial(infections.astype(int), ASCERTAINED)
    onsets = np.zeros(DAYS + len(INCUBATION) + 1, dtype=int)
    for t in np.flatnonzero(found):
        onsets[t + 1 : t + 1 + len(INCUBATION)] += rng.multinomial(found[t], INCUBATION)
    return np.vstack([rng.multinomial(n, DELAY[t % 7]) for t, n in enumerate(onsets[:DAYS])])


def as_of(table: np.ndarray, T: int) -> np.ndarray:
    """The table as it stood at the end of day T: reports filed later are not in it."""
    return np.where(REPORT_DAY <= T, table, 0)


def by_report_day(table: np.ndarray) -> np.ndarray:
    """Reports filed each day, whatever the day of symptoms."""
    return np.bincount(REPORT_DAY.ravel(), weights=table.ravel(), minlength=DAYS + DMAX)[:DAYS]


def onset_truth(infections: np.ndarray, r_true: np.ndarray) -> np.ndarray:
    """Average true R at the moment of infection, among the people who fell ill on each day."""
    weight = lfilter(np.r_[0.0, INCUBATION], [1.0], infections)
    return lfilter(np.r_[0.0, INCUBATION], [1.0], infections * r_true) / np.where(weight > 0, weight, np.nan)


rng = np.random.default_rng(909)
INFECTIONS, R_TRUE, TABLE = {}, {}, {}
for name, region in REGIONS.iterrows():
    INFECTIONS[name], R_TRUE[name] = simulate(region.population, region.arrival, region.measures, region.reopening, rng)
    TABLE[name] = report_table(INFECTIONS[name], rng)
ONSETS = pd.DataFrame({name: TABLE[name].sum(axis=1) for name in REGIONS.index})  # final, once every report is in
REPORTS = pd.DataFrame({name: by_report_day(TABLE[name]) for name in REGIONS.index})
R_ONSET = pd.DataFrame({name: onset_truth(INFECTIONS[name], R_TRUE[name]) for name in REGIONS.index})

line_list = pd.concat(
    [
        pd.DataFrame({"region": name, "onset_day": t, "report_day": t + d, "cases": TABLE[name][t, d]})
        for name in REGIONS.index
        for t, d in [np.nonzero(TABLE[name])]
    ],
    ignore_index=True,
)
overview = REGIONS.assign(
    infected=[INFECTIONS[n].sum() / REGIONS.population[n] for n in REGIONS.index],
    reported=ONSETS.sum().to_numpy(),
    reports_peak_day=REPORTS.rolling(7).mean().iloc[:100].idxmax().to_numpy(),
)
overview["days from measures to the peak in reports"] = overview.reports_peak_day - overview.measures
print(f"{len(line_list):,} rows in the line list, {int(line_list.cases.sum()):,} reported cases")
display(line_list.sample(5, random_state=1).sort_values(["region", "onset_day"]))
display(overview.style.format({"population": "{:,.0f}", "infected": "{:.1%}", "reported": "{:,.0f}"}))

# %%
cap = TABLE["Capital"]
ratio = REPORTS.Capital / REPORTS.Capital.rolling(7, center=True).mean()
weekday_ratio = ratio.iloc[30:140].groupby(WEEKDAY[30:140]).mean()
weekday_ratio.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
seen_44 = as_of(cap, 44).sum(axis=1)
early = np.arange(25, 44)
growth = np.polyfit(early, np.log(ONSETS.Capital.to_numpy()[early]), 1)[0]
growth_seen = np.polyfit(np.arange(37, 44), np.log(seen_44[37:44]), 1)[0]
growth_final = np.polyfit(np.arange(37, 44), np.log(ONSETS.Capital.to_numpy()[37:44]), 1)[0]
print("reports filed, against the 7-day average around them:", weekday_ratio.round(2).to_dict())
print(f"doubling time before measures, complete data: {np.log(2) / growth:.1f} days")
print(
    f"last week before measures, as recorded on day 44: growing {np.expm1(growth_seen):+.1%} a day; "
    f"the same days once complete: {np.expm1(growth_final):+.1%} a day"
)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].bar(np.arange(DAYS), REPORTS.Capital, color="C0", alpha=0.35, width=1.0, label="Reports filed each day")
ax[0].plot(REPORTS.Capital.rolling(7).mean(), color="C0", lw=2, label="7-day average")
ax[0].axvline(45, color=INK, lw=0.8, ls=":"), ax[0].axvline(100, color=INK, lw=0.8, ls=":")
ax[0].set(title="Capital: reports by the day they were filed", xlabel="Day", ylabel="Cases")
ax[0].legend(frameon=False)
ax[1].plot(np.arange(20, 45), ONSETS.Capital[20:45], color=INK, lw=1.5, label="Once every report is in")
ax[1].bar(np.arange(20, 45), seen_44[20:45], color="C1", alpha=0.6, width=0.9, label="As recorded on day 44")
ax[1].set(title="Capital: cases by day of first symptoms, the day before measures", xlabel="Day", ylabel="Cases")
ax[1].legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** Reports filed on a Monday run at 2.1 times the average of the week around them, and on a Saturday
# > at 0.4. A count that swings by a factor of five inside every week cannot be read day by day. Over seven days
# > each weekday appears once and the pattern cancels.
#
# > **Insight.** On the day before the measures, the curve by day of symptoms showed its last week shrinking by
# > 7.9% a day. Once every report was in, that week had been growing by 16.9% a day, which doubles cases every 4.1
# > days. Nothing about the outbreak changed in between. The reports for those days had not arrived.
#
# > **Insight.** Reports peaked nine or ten days after the measures began, in every region. Anyone judging the
# > measures by the count of cases would have said for a week and a half that they had done nothing.

# %% [markdown]
# ## 2 · The reporting delay, from an incomplete table
#
# For a day of symptoms $t$ and a delay $d$, the table holds $n_{t,d}$ cases. On day $T$ only the cells with
# $t + d \le T$ are known, a triangle. The share of a day's cases reported within $d$ days, $F(d)$, cannot be read
# from recent rows, which are the incomplete ones, and old rows may no longer describe the system. The chain
# ladder uses every row for as far as it goes:
#
# $$\frac{F(d-1)}{F(d)} = \frac{\sum_{t \le T-d} N_{t,d-1}}{\sum_{t \le T-d} N_{t,d}}, \qquad
# N_{t,d} = \sum_{j \le d} n_{t,j}, \qquad F(D) = 1$$
#
# Each ratio compares the same rows at two ages, so growth in cases cancels. Because of the weekend, the delay
# depends on the weekday of symptoms; the estimate is made for each weekday separately.


# %%
def delay_cdf(table: np.ndarray, T: int, window: int = 56, weekday: bool = True) -> np.ndarray:
    """Share of a day's cases reported within d days, from the table as it stood on day T (chain ladder).

    Returns one row per weekday of onset (all seven rows are equal when `weekday` is False).
    """
    rows = np.arange(max(0, T - window + 1), T + 1)
    cum = as_of(table, T)[rows].cumsum(axis=1)
    F = np.ones((7, DMAX + 1))
    for w in range(7):
        mine = rows % 7 == w if weekday else np.ones(len(rows), dtype=bool)
        for d in range(DMAX, 0, -1):
            seen = mine & (rows + d <= T)
            top, bottom = cum[seen, d - 1].sum(), cum[seen, d].sum()
            F[w, d - 1] = F[w, d] * (top / bottom if bottom > 0 else 1.0)
    return F


TRUE_F = DELAY.cumsum(axis=1)
est_pooled, est_weekday = delay_cdf(cap, 44, weekday=False), delay_cdf(cap, 44)
delay_table = pd.DataFrame(
    {
        "truth, Monday onset": TRUE_F[0],
        "estimate, Monday onset": est_weekday[0],
        "truth, Thursday onset": TRUE_F[3],
        "estimate, Thursday onset": est_weekday[3],
        "one curve for every weekday": est_pooled[0],
    }
).rename_axis("days since symptoms")
display(delay_table.loc[[0, 1, 2, 3, 4, 5, 7, 10]].style.format("{:.0%}"))
print(
    f"mean delay: {(DELAY.mean(axis=0) @ np.arange(DMAX + 1)):.1f} days; half of a day's cases are reported within {int(np.argmax(TRUE_F.mean(axis=0) >= 0.5))} days"
)

# %% [markdown]
# > **Insight.** Half of a day's cases are reported within three days and the mean delay is 3.7 days, and the
# > weekday matters as much as the average. Two days after symptoms, 41% of Monday's cases are in and 28% of
# > Thursday's, whose third day is a Saturday. One curve for every weekday says 34% and is wrong for both.
#
# > **Insight.** Estimated on day 44 from a table in which every recent row is incomplete, the curve for each
# > weekday is within 5 points of the truth at every delay.

# %% [markdown]
# ## 3 · Nowcasting the last two weeks
#
# If $n_t(T)$ cases with symptoms on day $t$ have been reported by day $T$, and a share $F(T - t)$ of them should
# have been, the estimate of the final count is $n_t(T) / F(T - t)$. The cases still to come follow a negative
# binomial distribution (the number of failures before $n + 1$ successes of probability $F$), which gives an
# interval. The nowcast is scored the only honest way: replayed on every day of the outbreak, with the table as it
# stood that day, against the count that eventually came in.


# %%
def nowcast(table: np.ndarray, T: int, weekday: bool = True, draws: int = 0, rng=None):
    """Final cases by day of symptoms, estimated on day T. Returns the point estimate and, if asked, draws."""
    seen = as_of(table, T).sum(axis=1).astype(float)
    F = delay_cdf(table, T, weekday=weekday)
    share = np.where(np.arange(DAYS) <= T, F[WEEKDAY, np.clip(T - np.arange(DAYS), 0, DMAX)], 1.0)
    share = np.clip(
        np.nan_to_num(share, nan=1.0), 0.02, 1.0
    )  # a day with almost nothing reported yet carries no information
    point = seen / share
    if not draws:
        return point
    return point, seen + rng.negative_binomial(seen + 1, share, size=(draws, DAYS))


def score_nowcast(name: str, days=range(35, 136), lags=(1, 2, 3, 5, 7), draws: int = 200) -> pd.DataFrame:
    """Replay the nowcast on every day: error and interval coverage, by how recent the day being estimated is."""
    rng, final, rows = np.random.default_rng(2), ONSETS[name].to_numpy(), []
    for T in days:
        seen = as_of(TABLE[name], T).sum(axis=1)
        pooled = nowcast(TABLE[name], T, weekday=False)
        point, sims = nowcast(TABLE[name], T, draws=draws, rng=rng)
        lo, hi = np.percentile(sims, [5, 95], axis=0)
        for lag in lags:
            t = T - lag
            rows.append(
                {
                    "days since symptoms": lag,
                    "as recorded": abs(seen[t] / final[t] - 1),
                    "nowcast, one delay curve": abs(pooled[t] / final[t] - 1),
                    "nowcast, by weekday": abs(point[t] / final[t] - 1),
                    "inside the 90% interval": lo[t] <= final[t] <= hi[t],
                    "share reported so far": seen[t] / final[t],
                }
            )
    return pd.DataFrame(rows).groupby("days since symptoms").mean()


nowcast_score = score_nowcast("Capital")
display(nowcast_score.style.format("{:.1%}"))

T_SHOW = 62
point_show, sims_show = nowcast(cap, T_SHOW, draws=400, rng=np.random.default_rng(3))
lo_show, hi_show = np.percentile(sims_show, [5, 95], axis=0)
span = np.arange(T_SHOW - 20, T_SHOW + 1)
fig, ax = plt.subplots(figsize=(8.5, 3.6))
ax.bar(span, as_of(cap, T_SHOW).sum(axis=1)[span], color="C1", alpha=0.6, width=0.9, label=f"As recorded on day {T_SHOW}")
ax.fill_between(span[6:-1], lo_show[span[6:-1]], hi_show[span[6:-1]], color="C0", alpha=0.25, label="Nowcast, 90% interval")
ax.plot(span[6:-1], point_show[span[6:-1]], color="C0", lw=2, label="Nowcast")
ax.plot(span, ONSETS.Capital.to_numpy()[span], color=INK, lw=1.2, ls="--", label="Once every report is in")
ax.set(
    title=f"Capital, day {T_SHOW}: the last two weeks, as recorded and as nowcast",
    xlabel="Day of first symptoms",
    ylabel="Cases",
)
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# > **Insight.** Two days after symptoms, 36% of the cases have been reported, so the curve as recorded is 64% too
# > low there. The nowcast by weekday is off by 10% for that day, against 24% with a single delay curve. Seven
# > days back the three errors are 8%, 3% and 2%.
#
# > **Insight (the interval is a little narrow).** The 90% interval contains the final count 82% to 90% of the
# > time, depending on how recent the day is. It carries the uncertainty in the cases still to come, and not the
# > uncertainty in the delay curve itself. A nowcast used to plan hospital beds should be widened.

# %% [markdown]
# ## 4 · The reproduction number
#
# Cori et al. (2013) treat $R$ as constant over a window of $\tau$ days. With a gamma prior of shape $a$ and scale
# $b$ and Poisson cases, the posterior is again a gamma:
#
# $$R_t \mid \text{data} \sim \text{Gamma}\Big(a + \sum_{u=t-\tau+1}^{t} I_u,\;\;
# \text{rate} = \tfrac{1}{b} + \sum_{u=t-\tau+1}^{t} \Lambda_u\Big), \qquad \Lambda_u = \sum_{s \ge 1} g_s\, I_{u-s}$$
#
# so the estimate is, in effect, cases in the window over the infection pressure that produced them. It is run
# here on cases by day of symptoms. The truth it is compared with is the average $R$ at the moment of infection
# among the people who fell ill that day, which only the simulator can compute.


# %%
def cori(incidence: np.ndarray, window: int = 7, prior: tuple[float, float] = (1.0, 5.0)) -> tuple[np.ndarray, np.ndarray]:
    """Posterior of R for each day: gamma shape and rate, with R constant over the last `window` days."""
    incidence = np.nan_to_num(np.asarray(incidence, dtype=float))
    pressure = lfilter(np.r_[0.0, GEN], [1.0], incidence, axis=-1)
    box = np.ones(window)
    return prior[0] + lfilter(box, [1.0], incidence, axis=-1), 1 / prior[1] + lfilter(box, [1.0], pressure, axis=-1)


def summarise(shape, rate) -> pd.DataFrame:
    """Posterior mean, 95% interval and the probability that R is below 1."""
    return pd.DataFrame(
        {
            "R": shape / rate,
            "low": stats.gamma.ppf(0.025, shape, scale=1 / rate),
            "high": stats.gamma.ppf(0.975, shape, scale=1 / rate),
            "p_below": stats.gamma.cdf(1.0, shape, scale=1 / rate),
        }
    )


hindsight = {w: summarise(*cori(ONSETS.Capital.to_numpy(), w)) for w in (3, 7, 14)}
truth_cap = R_ONSET.Capital.to_numpy()
judge = np.arange(25, 140)
first_below = lambda series, start=40: int(start + np.argmax(np.asarray(series)[start:] < 1))
first_above = lambda series, start=95: int(start + np.argmax(np.asarray(series)[start:] > 1))
window_table = pd.DataFrame(
    {
        w: {
            "typical error against the truth": np.abs(hindsight[w].R.to_numpy()[judge] - truth_cap[judge]).mean(),
            "width of the 95% interval, day 60": hindsight[w].high[60] - hindsight[w].low[60],
            "day the estimate falls below 1": first_below(hindsight[w].R),
            "day the estimate rises above 1 again": first_above(hindsight[w].R),
            "truth inside the 95% interval": np.mean(
                (hindsight[w].low.to_numpy()[judge] <= truth_cap[judge])
                & (truth_cap[judge] <= hindsight[w].high.to_numpy()[judge])
            ),
        }
        for w in hindsight
    }
).rename_axis(columns="window, days")
display(window_table.style.format("{:.2f}"))
print(
    f"true R at infection falls below 1 on day 45 and rises above it on day 100; "
    f"among people falling ill, on day {first_below(truth_cap)} and day {first_above(truth_cap)}"
)

fig, ax = plt.subplots(figsize=(8.5, 3.6))
h7 = hindsight[7]
ax.fill_between(judge, h7.low[judge], h7.high[judge], color="C0", alpha=0.25)
ax.plot(judge, h7.R[judge], color="C0", lw=2, label="Estimate, complete data, 7-day window")
ax.plot(judge, truth_cap[judge], color=INK, lw=1.2, ls="--", label="Truth, by day of first symptoms")
ax.plot(judge, R_TRUE["Capital"][judge], color="C3", lw=1, ls=":", label="Truth, by day of infection")
ax.axhline(1, color=INK, lw=0.6)
ax.set(title="Capital: the reproduction number, with every report in", xlabel="Day", ylabel="R")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# > **Insight.** With every report in, the 7-day estimate follows the truth with a typical error of 0.07. $R$ at
# > infection drops from 2.3 to 0.73 on day 45 in one step. Among people falling ill the fall is spread over the
# > incubation period and crosses 1 on day 53. Eight of the days between a change and its detection are biology,
# > and no method that counts people with symptoms gets them back.
#
# > **Insight (the interval is too narrow here as well).** The 95% interval of the 7-day estimate contains the
# > truth on 78% of days, and on 68% with a 14-day window. The method assumes $R$ is constant inside the window,
# > so near a turn it is confidently between the old value and the new. A longer window is narrower and more
# > wrong: the 14-day estimate crosses 1 on day 60, five days after the 7-day one.

# %% [markdown]
# ## 5 · Calling the turn in real time
#
# Hindsight is not available during an outbreak. Four analysts are replayed through it; on each day $T$ each one
# has only the reports filed by day $T$:
#
# - **Daily reports.** Uses the count of reports by the day they were filed. Complete, and late.
# - **Symptoms, as recorded.** Uses cases by day of symptoms up to yesterday, as they stand.
# - **Symptoms, after ten days.** Uses the same curve but ignores its last ten days, when it is at least 97%
#   complete.
# - **Symptoms, nowcast.** Uses the nowcast up to two days ago and carries its uncertainty into the answer.
#
# Each announces "shrinking" when the probability that $R < 1$ reaches 95%, and "growing" when it falls to 5%.
# The truth has two turns in the Capital: down on day 45, up again on day 100.


# %%
ANALYSTS = {
    "Daily reports": 0,
    "Symptoms, as recorded": 1,
    "Symptoms, after ten days": 10,
    "Symptoms, nowcast": 2,
}


def real_time(name: str, windows=(7,), days=range(30, 146), draws: int = 200) -> pd.DataFrame:
    """What each analyst would have said on each day, using only the reports filed by then."""
    rng, rows = np.random.default_rng(5), []
    for T in days:
        known = as_of(TABLE[name], T)
        seen = known.sum(axis=1).astype(float)
        _, sims = nowcast(TABLE[name], T, draws=draws, rng=rng)
        series = {
            "Daily reports": by_report_day(known),
            "Symptoms, as recorded": seen,
            "Symptoms, after ten days": seen,
            "Symptoms, nowcast": sims,
        }
        for w in windows:
            for analyst, lag in ANALYSTS.items():
                shape, rate = cori(series[analyst], w)
                s, r = shape[..., T - lag], rate[..., T - lag]
                sample = rng.gamma(np.broadcast_to(s, (draws,)), 1 / np.broadcast_to(r, (draws,)), size=(20, draws))
                rows.append(
                    {
                        "region": name,
                        "T": T,
                        "window": w,
                        "analyst": analyst,
                        "R": float(np.mean(s / r)),
                        "low": float(np.percentile(sample, 2.5)),
                        "high": float(np.percentile(sample, 97.5)),
                        "p_below": float(np.mean(stats.gamma.cdf(1.0, s, scale=1 / r))),
                    }
                )
    return pd.DataFrame(rows)


def calls(rt: pd.DataFrame, measures: int = 45, reopening: int = 100, level: float = 0.95) -> dict:
    """When one analyst calls the two turns, and how often the call is wrong about the outbreak as it is that day."""
    d = rt.set_index("T")
    shrinking, growing = d.index[d.p_below >= level], d.index[d.p_below <= 1 - level]
    down = shrinking[shrinking >= measures - 15]
    up = growing[growing >= reopening]
    first_down = int(down.min()) if len(down) else None
    return {
        "calls the turn down on day": first_down,
        "days after it happened": None if first_down is None else first_down - measures,
        "calls the turn up on day": int(up.min()) if len(up) else None,
        "days after it happened ": int(up.min()) - reopening if len(up) else None,
        "days calling shrinking while growing": int(((shrinking < measures) | (shrinking >= reopening)).sum()),
        "days the call is withdrawn in the next four weeks": int(
            (
                (d.p_below < level)
                & (d.index > (first_down or 10**6))
                & (d.index <= (first_down or 0) + 28)
                & (d.index < reopening)
            ).sum()
        ),
        "R reported on day 44": float(d.R.get(44, np.nan)),
        "R reported on day 99": float(d.R.get(99, np.nan)),
        "R reported on day 130": float(d.R.get(130, np.nan)),
    }


WINDOWS = (3, 5, 7, 10, 14)
rt_cap = real_time("Capital", windows=WINDOWS)
rt_coast = real_time("Coast", windows=WINDOWS)
rt_high = real_time("Highlands", windows=WINDOWS)
call_table = pd.DataFrame({a: calls(rt_cap[(rt_cap.analyst == a) & (rt_cap.window == 7)]) for a in ANALYSTS}).T
call_table.loc["Truth"] = [45, 0, 100, 0, 0, 0, R_TRUE["Capital"][44], R_TRUE["Capital"][99], R_TRUE["Capital"][130]]
display(call_table.style.format("{:.2f}", subset=[c for c in call_table if c.startswith("R reported")], na_rep="never"))

window_calls = (
    pd.DataFrame(
        {
            (region, w): calls(rt[(rt.analyst == "Symptoms, nowcast") & (rt.window == w)], m, reopening)
            for region, rt, m, reopening in (
                ("Capital", rt_cap, 45, 100),
                ("Coast", rt_coast, 45, 100),
                ("Highlands", rt_high, 55, DAYS),
            )
            for w in WINDOWS
        }
    )
    .T.rename_axis(["region", "window, days"])
    .iloc[:, :6]
)
display(window_calls.style.format("{:.0f}", na_rep="no second turn"))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
for i, a in enumerate(ANALYSTS):
    d = rt_cap[(rt_cap.analyst == a) & (rt_cap.window == 7)]
    ax[0].plot(d["T"], d.R, color=f"C{i}", lw=1.6, label=a)
    ax[1].plot(d["T"], d.p_below, color=f"C{i}", lw=1.6)
ax[0].plot(np.arange(30, 146), R_TRUE["Capital"][30:146], color=INK, lw=1.2, ls="--", label="Truth that day")
ax[0].axhline(1, color=INK, lw=0.6)
ax[0].set(title="Capital: R as each analyst reports it that day", xlabel="Day of the report", ylabel="R")
ax[0].legend(frameon=False, fontsize=8)
ax[1].axhline(0.95, color=INK, lw=0.6, ls=":"), ax[1].axhline(0.05, color=INK, lw=0.6, ls=":")
ax[1].set(title="Probability that the outbreak is shrinking", xlabel="Day of the report", ylabel="P(R < 1)")
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** The curve as recorded reports $R = 1.41$ on day 44, when the truth is 2.29. It then calls the
# > first turn sooner than anyone, on day 53, because it leans towards "shrinking" and the outbreak happened to go
# > that way. On day 130, with the second wave a month old and $R$ at 1.25, it reports 0.85. It never calls the
# > second wave: on each of the 46 days from the reopening to the end of the replay it says "shrinking".
#
# > **Insight.** The nowcast calls the first turn on day 57 and the second on day 110, twelve and ten days after
# > they happened. Waiting ten days for complete data delays both calls by eight or nine more days (to days 65 and
# > 119). The daily count of reports is two days behind the nowcast both times (days 59 and 112), and it needs no
# > line list at all.
#
# > **Insight (where the twelve days go).** Day 45 to day 53 is the incubation period: among people falling ill,
# > $R$ has not yet crossed 1. Day 53 to day 55 is the 7-day window, which a complete record pays too. Day 55 to
# > day 57 is reporting: the nowcast stops two days short of today. Analysis can shorten only the last two parts.
#
# > **Insight (the window).** In the Capital and the Coast a 3-day window calls both turns two days sooner than the
# > 7-day habit and never takes a call back. In the Highlands, with a tenth of the cases, it calls three days
# > sooner and then withdraws the call on four of the next 28 days. A 5-day window withdraws it once and a 7-day
# > window never. The 7-day habit comes from the weekend, which cases by day of symptoms do not have.
#
# > **Decision.** Report the nowcast, and announce a turn when the probability reaches 95%: on a 3-day window
# > where there are thousands of cases a week, and on a 7-day window where there are hundreds. Say in advance
# > that an announcement comes ten to twelve days after the change it describes. Never publish the curve as
# > recorded without the nowcast. It is the only one of the four that misses a second wave.

# %% [markdown]
# ## 6 · Did the measures work, and what did waiting cost?
#
# **The effect of the measures** is the fall in $R$ across the day they began. Among people falling ill, nothing
# can change until the day after, and the change is complete once everyone falling ill was infected under the
# measures, two weeks on. The comparison is the week ending on the day of the measures against the week ending
# three weeks later.
#
# **The cost of waiting** is a counterfactual: the same region, the same measures, ten days earlier. The estimate
# projects the renewal equation forward from the earlier date, with $R$ moving from its level before to its level
# after as the incubation period allows:
#
# $$\hat I_t = R^{cf}_t \sum_{s \ge 1} g_s\, \hat I_{t-s}, \qquad
# R^{cf}_t = R_{\text{before}} + (R_{\text{after}} - R_{\text{before}})\, H(t - m')$$
#
# with $m'$ the earlier date and $H$ the share of incubation periods no longer than $t - m'$ days. Before it is
# trusted, the projection is asked to reproduce what did happen ($m' = m$). The truth is the simulator run again
# with the earlier date.


# %%
H = np.r_[0.0, INCUBATION.cumsum(), np.ones(DAYS)]  # H[k]: share of incubation periods of at most k days


def project(onsets: np.ndarray, r_before, r_after, switch: int) -> np.ndarray:
    """Cases by day of symptoms if measures had begun on day `switch`; days before it are kept as observed."""
    out = np.array(onsets, dtype=float)
    for t in range(switch, len(out)):
        past = out[max(0, t - len(GEN)) : t][::-1]
        out[t] = (r_before + (r_after - r_before) * H[t - switch]) * (past @ GEN[: len(past)])
    return out


def measure_effect(name: str, draws: int = 400, seed: int = 7) -> dict:
    """Fall in R across the measures, and the cost of the ten days before them, with 95% intervals."""
    rng, m, onsets = np.random.default_rng(seed), int(REGIONS.measures[name]), ONSETS[name].to_numpy()
    shape, rate = cori(onsets, 7)
    before = rng.gamma(shape[m], 1 / rate[m], draws)
    after = rng.gamma(shape[m + 21], 1 / rate[m + 21], draws)
    horizon = int(REGIONS.reopening[name])  # the first wave: up to the reopening where there is one
    total = lambda series: series[:horizon].sum()
    same = np.array([total(project(onsets, b, a, m)) for b, a in zip(before, after)])
    earlier = np.array([total(project(onsets, b, a, m - 10)) for b, a in zip(before, after)])
    truth_same = simulate(REGIONS.population[name], REGIONS.arrival[name], m)[0][: horizon - 5].sum()
    truth_earlier = simulate(REGIONS.population[name], REGIONS.arrival[name], m - 10)[0][: horizon - 5].sum()
    q = lambda x: np.percentile(x, [50, 2.5, 97.5])
    return {
        "R before": q(before),
        "R after": q(after),
        "contacts removed": q(1 - after / before),
        "true R before": R_ONSET[name][m - 6 : m + 1].mean(),
        "true R after": R_ONSET[name][m + 15 : m + 22].mean(),
        "projection of what happened / what happened": q(same / total(onsets)),
        "cases / cases had measures come ten days earlier": q(total(onsets) / earlier),
        "truth": truth_same / truth_earlier,
    }


effects = {name: measure_effect(name) for name in REGIONS.index}
show = lambda v: f"{v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})"
effect_table = pd.DataFrame(
    {
        name: {
            "R before, estimate": show(e["R before"]),
            "R before, truth": f"{e['true R before']:.2f}",
            "R after, estimate": show(e["R after"]),
            "R after, truth": f"{e['true R after']:.2f}",
            "contacts removed, estimate": show(e["contacts removed"]),
            "contacts removed, truth": f"{1 - e['true R after'] / e['true R before']:.2f}",
        }
        for name, e in effects.items()
    }
).T
display(effect_table)
waiting_table = pd.DataFrame(
    {
        name: {
            "projection reproduces what happened": show(e["projection of what happened / what happened"]),
            "cost of the ten days, estimate": show(e["cases / cases had measures come ten days earlier"]),
            "cost of the ten days, truth": f"{e['truth']:.2f}",
        }
        for name, e in effects.items()
    }
).T
display(waiting_table)

first_wave = ONSETS.iloc[:100].sum() / REGIONS.population * 1e5
late, early_regions = ["North", "Valley", "Highlands"], ["Capital", "Coast"]
naive_ratio = first_wave[late].mean() / first_wave[early_regions].mean()
regional = pd.DataFrame(
    {
        "measures on day": REGIONS.measures,
        "outbreak arrived on day": REGIONS.arrival,
        "days of outbreak before measures": REGIONS.measures - REGIONS.arrival,
        "cases per 100,000, first 100 days": first_wave,
        "daily cases per 100,000 when measures began": [
            ONSETS[n][int(REGIONS.measures[n])] / REGIONS.population[n] * 1e5 for n in REGIONS.index
        ],
    }
)
display(regional.style.format("{:,.0f}"))
true_cost = float(np.mean([e["truth"] for e in effects.values()]))
print(f"late regions against early regions, cases per person: {naive_ratio:.2f} times")
print(
    f"true cost of ten more days, average of the five regions: {true_cost:.2f} times, or {true_cost**0.1 - 1:.0%} more cases for each day"
)

fig, ax = plt.subplots(figsize=(8.5, 3.6))
north = ONSETS.North.to_numpy()
b, a = effects["North"]["R before"][0], effects["North"]["R after"][0]
ax.plot(north, color=INK, lw=1.4, label="North, as it happened (measures on day 55)")
ax.plot(project(north, b, a, 55), color="C0", lw=1.6, ls="--", label="Projection of what happened")
ax.plot(project(north, b, a, 45), color="C1", lw=2, label="Projection, measures on day 45")
ax.axvline(45, color="C1", lw=0.8, ls=":"), ax.axvline(55, color=INK, lw=0.8, ls=":")
ax.set(title="North: cases by day of first symptoms, and ten days earlier", xlabel="Day", ylabel="Cases", xlim=(20, 149))
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# > **Insight.** The measures are recovered in every region. The estimated fall in contacts runs from 67% (66% to
# > 69%) in the Capital to 70% (67% to 74%) in the Highlands, and every interval contains the 68% that was
# > planted. The Highlands have a tenth of the cases and an interval twice as wide.
#
# > **Insight (one miss in ten).** Of the ten intervals for $R$ before and after, nine contain the truth. In the
# > Valley, $R$ before the measures is put at 2.18 (2.11 to 2.27) and was 2.29.
#
# > **Insight (the projection is checked first, and runs high).** Asked to reproduce what did happen, the
# > projection gives 2% to 12% more cases than there were. It moves $R$ along the incubation curve. While cases
# > grow fast, the people falling ill on a given day are mostly the recently infected, so the true fall is quicker.
#
# > **Insight.** By the estimate the ten days multiplied cases by 4.6 to 4.8. The simulator says 4.6 to 5.1. Four
# > of the five intervals contain the truth; the Capital's (4.2 to 5.0) misses 5.02. The estimate is 5% low on
# > average, for the reason above: both projections run high, and the earlier one has longer to do so.
#
# > **Insight (the comparison across regions).** Regions that acted on day 55 had 2.9 times the cases per person
# > of regions that acted on day 45. The true cost of ten days is 4.9 times. The Highlands acted "late" and ended
# > with 578 cases per 100,000, between the Capital (523) and the Coast (602), because the outbreak reached them
# > three weeks later. When measures began, all three had about 20 new cases per 100,000 a day. The North had 112.
#
# > **Decision.** Time measures by how far the outbreak has got, not by the date. Each day of waiting multiplied
# > the cases of the first wave by 1.17. Do not judge the measures by the count of cases for two weeks: reports
# > peaked nine or ten days after the measures in every region, while $R$ had already fallen by two thirds.

# %% [markdown]
# ## 7 · Tests


# %%
def test_distributions_are_proper():
    for pmf, mean in ((GEN, 5.5), (INCUBATION, 5.0)):
        assert pmf.sum() == pytest.approx(1) and pmf @ np.arange(1, len(pmf) + 1) == pytest.approx(mean, abs=0.15)
    assert np.allclose(DELAY.sum(axis=1), 1)


def test_weekend_reports_wait_for_monday():
    # a Friday onset has less reported within two days than a Monday onset
    assert DELAY[4, :3].sum() < DELAY[0, :3].sum() - 0.05


def test_simulated_growth_matches_the_euler_lotka_rate():
    # r solves R0 * sum_s g_s exp(-r s) = 1
    rates = np.linspace(0.01, 0.4, 4000)
    r = rates[np.argmin(np.abs(R0 * (np.exp(-np.outer(rates, np.arange(1, 21))) @ GEN) - 1))]
    path, _ = simulate(1e12, 0, DAYS)
    assert np.polyfit(np.arange(60, 100), np.log(path[60:100]), 1)[0] == pytest.approx(r, abs=0.002)


def test_the_table_never_shows_the_future():
    known = as_of(TABLE["Capital"], 50)
    assert known[REPORT_DAY > 50].sum() == 0 and known[REPORT_DAY <= 50].sum() == TABLE["Capital"][REPORT_DAY <= 50].sum()
    assert by_report_day(known)[51:].sum() == 0


def test_chain_ladder_recovers_a_known_delay_exactly():
    # expected counts, growing 15% a day, no noise: the estimate must equal the truth for every weekday
    exact = np.vstack([1e6 * 1.15**t * DELAY[t % 7] for t in range(DAYS)])
    assert np.allclose(delay_cdf(exact, 80), TRUE_F, atol=1e-9)


def test_nowcast_is_exact_without_noise():
    exact = np.vstack([1e6 * 1.15**t * DELAY[t % 7] for t in range(DAYS)])
    assert np.allclose(nowcast(exact, 80)[60:81], exact.sum(axis=1)[60:81], rtol=1e-9)


def test_cori_by_hand():
    cases = np.array([0, 10, 20, 40, 30, 50.0])
    pressure = [sum(GEN[s - 1] * cases[t - s] for s in range(1, t + 1)) for t in range(6)]
    shape, rate = cori(cases, window=2, prior=(1.0, 5.0))
    assert shape[5] == pytest.approx(1 + 30 + 50) and rate[5] == pytest.approx(1 / 5 + pressure[4] + pressure[5])


def test_cori_recovers_a_constant_r_and_its_interval_covers():
    rng, inside, means = np.random.default_rng(0), 0, []
    for _ in range(300):
        cases = np.r_[np.full(20, 50.0), np.zeros(40)]
        for t in range(20, 60):
            cases[t] = rng.poisson(1.3 * (cases[t - 20 : t][::-1] @ GEN))
        s = summarise(*cori(cases, 7)).iloc[55]
        inside += s.low <= 1.3 <= s.high
        means.append(s.R)
    assert np.mean(means) == pytest.approx(1.3, abs=0.02) and inside / 300 > 0.9


def test_projection_reproduces_a_renewal_path():
    start = np.r_[np.full(20, 100.0), np.zeros(60)]
    truth = start.copy()
    for t in range(20, 80):
        truth[t] = (1.8 + (0.7 - 1.8) * H[max(t - 40, 0)]) * (truth[t - 20 : t][::-1] @ GEN)
    assert np.allclose(project(truth.copy(), 1.8, 0.7, 40), truth)


def test_claim_the_recorded_curve_droops_and_reports_peak_late():
    assert growth_seen < -0.05 and growth_final > 0.15
    assert overview["days from measures to the peak in reports"].between(9, 10).all()


def test_claim_the_weekday_changes_the_delay_and_the_estimate_finds_it():
    assert TRUE_F[0, 2] - TRUE_F[3, 2] > 0.10
    assert np.abs(est_weekday[[0, 3]] - TRUE_F[[0, 3]]).max() < 0.05


def test_claim_the_nowcast_by_weekday_is_the_most_accurate():
    s = nowcast_score
    assert (s["nowcast, by weekday"] < s["nowcast, one delay curve"]).all() and (
        s["nowcast, one delay curve"] < s["as recorded"]
    ).all()
    assert s.loc[2, "nowcast, by weekday"] < 0.11 and s.loc[2, "as recorded"] > 0.6
    assert 0.80 < s["inside the 90% interval"].min() and s["inside the 90% interval"].max() < 0.92


def test_claim_the_interval_of_r_is_too_narrow_and_long_windows_are_worse():
    cover = window_table.loc["truth inside the 95% interval"]
    assert cover[3] > cover[7] > cover[14] and cover[7] < 0.80
    assert window_table.loc["day the estimate falls below 1"].tolist() == [53, 55, 60]


def test_claim_the_recorded_curve_misses_the_second_wave():
    row = call_table.loc["Symptoms, as recorded"]
    assert (
        pd.isna(row["calls the turn up on day"])
        and row["R reported on day 130"] < 0.9
        and row["R reported on day 44"] < 1.5
    )
    assert row["days calling shrinking while growing"] == 46 and row["calls the turn down on day"] == 53


def test_claim_the_order_of_the_calls():
    down, up = call_table["calls the turn down on day"], call_table["calls the turn up on day"]
    assert (down["Symptoms, nowcast"], up["Symptoms, nowcast"]) == (57, 110)
    assert (down["Daily reports"], up["Daily reports"]) == (59, 112)
    assert (down["Symptoms, after ten days"], up["Symptoms, after ten days"]) == (65, 119)
    assert first_below(truth_cap) == 53 and first_below(hindsight[7].R) == 55


def test_claim_the_measures_are_recovered():
    for e in effects.values():
        assert e["contacts removed"][1] <= CUT <= e["contacts removed"][2]
    truth_inside = [
        e[f"R {when}"][1] <= e[f"true R {when}"] <= e[f"R {when}"][2]
        for e in effects.values()
        for when in ("before", "after")
    ]
    assert sum(truth_inside) == 9


def test_claim_the_cost_of_waiting():
    key = "cases / cases had measures come ten days earlier"
    estimate = np.array([e[key][0] for e in effects.values()])
    truth = np.array([e["truth"] for e in effects.values()])
    assert 4.5 < estimate.min() and estimate.max() < 4.9 and 4.5 < truth.min() and truth.max() < 5.2
    assert sum(e[key][1] <= e["truth"] <= e[key][2] for e in effects.values()) == 4
    assert estimate.mean() / truth.mean() == pytest.approx(0.95, abs=0.01)
    reproduce = [e["projection of what happened / what happened"][0] for e in effects.values()]
    assert 1.01 < min(reproduce) and max(reproduce) < 1.13
    assert 2.8 < naive_ratio < 3.0 and true_cost == pytest.approx(4.93, abs=0.02)


def test_claim_a_short_window_is_free_only_where_cases_are_many():
    down, back = "calls the turn down on day", "days the call is withdrawn in the next four weeks"
    for region in ("Capital", "Coast"):
        assert window_calls.loc[(region, 7), down] - window_calls.loc[(region, 3), down] == 2
        assert window_calls.loc[(region, 3), back] == 0
    assert [window_calls.loc[("Highlands", w), back] for w in (3, 5, 7)] == [4, 1, 0]
    assert window_calls.loc[("Highlands", 7), down] - window_calls.loc[("Highlands", 3), down] == 3


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 8 · Limitations
#
# - **The generation interval is taken as known.** Early in a real outbreak it is not. A wrong one leaves the
#   direction of $R$ right and its size wrong: too long an interval pushes every estimate away from 1.
# - **A constant share of infections is found.** If testing expands, cases rise faster than infections and $R$
#   reads too high for as long as the expansion lasts.
# - **The reporting delay is stable in the simulation.** In a real surge it lengthens, and the chain ladder then
#   uses a delay curve that is too optimistic exactly when the nowcast matters most.
# - **Both intervals are too narrow.** The nowcast ignores the uncertainty in the delay curve, and the estimate of
#   $R$ assumes Poisson cases and a constant $R$ inside the window. Real outbreaks have clusters, which widen both.
# - **One outbreak.** The analysts are two days apart in places. Across other simulated outbreaks the order would
#   hold, and the exact days would not.
# - **The counterfactual assumes the same measures would have had the same effect ten days earlier**, when fewer
#   people knew anyone who was ill.
# - **Simulated data.** The truth for $R$, and for what ten days cost, exists only because the outbreak was
#   generated. The value of the exercise is knowing how late and how wide a real estimate is.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
clean = lambda v: (
    None if v is None or (isinstance(v, float) and np.isnan(v)) else (v.tolist() if hasattr(v, "tolist") else v)
)
vintages = []
for T in range(32, 131, 2):
    point, sims = nowcast(cap, T, draws=300, rng=np.random.default_rng(T))
    lo, hi = np.percentile(sims, [5, 95], axis=0)
    days = np.arange(T - 27, T + 1)
    vintages.append(
        {
            "T": T,
            "days": days.tolist(),
            "seen": as_of(cap, T).sum(axis=1)[days].tolist(),
            "nowcast": point[days[:-1]].round(0).tolist(),
            "low": lo[days[:-1]].round(0).tolist(),
            "high": hi[days[:-1]].round(0).tolist(),
        }
    )
weekly = ONSETS.groupby(np.arange(DAYS) // 7).sum().iloc[:21] / REGIONS.population * 1e5
rt7 = rt_cap[rt_cap.window == 7]
results = {
    "line_list_rows": int(len(line_list)),
    "reported": int(line_list.cases.sum()),
    "regions": records(overview, "region"),
    "weekday_ratio": weekday_ratio.to_dict(),
    "doubling": float(np.log(2) / growth),
    "growth_seen": float(np.expm1(growth_seen)),
    "growth_final": float(np.expm1(growth_final)),
    "delay": records(delay_table, "days"),
    "mean_delay": float(DELAY.mean(axis=0) @ np.arange(DMAX + 1)),
    "nowcast_score": records(nowcast_score, "lag"),
    "windows": {int(w): {k: float(v) for k, v in window_table[w].items()} for w in window_table},
    "onset_turns": {"down": first_below(truth_cap), "up": first_above(truth_cap)},
    "calls": {
        a: {k.strip() if k.startswith("R ") else k: clean(v) for k, v in row.items()} for a, row in call_table.iterrows()
    },
    "window_calls": [
        {"region": r, "window": int(w), **{k: clean(v) for k, v in row.items()}} for (r, w), row in window_calls.iterrows()
    ],
    "effects": {n: {k: clean(np.asarray(v)) if np.ndim(v) else float(v) for k, v in e.items()} for n, e in effects.items()},
    "naive_ratio": float(naive_ratio),
    "true_cost": float(np.mean([e["truth"] for e in effects.values()])),
    "regional": records(regional, "region"),
    "capital": {
        "reports": REPORTS.Capital.tolist(),
        "average": REPORTS.Capital.rolling(7).mean().round(1).fillna(0).tolist(),
        "onsets": ONSETS.Capital.tolist(),
        "r_true": R_TRUE["Capital"].round(3).tolist(),
        "r_onset": np.nan_to_num(truth_cap).round(3).tolist(),
        "hindsight": {k: hindsight[7][k].round(3).tolist() for k in ("R", "low", "high")},
    },
    "vintages": vintages,
    "real_time": {
        a: {k: rt7[rt7.analyst == a][k].round(3).tolist() for k in ("T", "R", "low", "high", "p_below")} for a in ANALYSTS
    },
    "weekly": {n: weekly[n].round(1).tolist() for n in weekly},
    "north": {
        "actual": north.tolist(),
        "same": project(north, b, a, 55).round(0).tolist(),
        "earlier": project(north, b, a, 45).round(0).tolist(),
    },
    "sim": {"r0": R0, "cut": CUT, "relaxed": RELAXED_CUT, "ascertained": ASCERTAINED},
}


Path("_out").mkdir(exist_ok=True)
Path("_out/da09_outbreak.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
