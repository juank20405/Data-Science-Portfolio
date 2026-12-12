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
# # City air quality monitor
#
# **Question.** When and where is the air worst, which alarms are real, and did the low-emission zone work?
#
# **Why the obvious analysis fails.**
#
# - **"Average the readings we have."** Sensors do not fail at random. A particle sensor that saturates drops out
#   in exactly the hours that matter, and a station that is down for a week in the cleanest month makes the
#   city look dirtier. An average of what was recorded is an average of when the sensors felt well.
# - **"The reading is high, raise an alert."** A sensor network produces two kinds of unusual numbers: the air
#   changed, or the instrument did. One needs a public warning and the other a technician. A threshold on a
#   single station cannot tell them apart.
# - **"Nitrogen dioxide downtown fell after the zone opened, so the zone works."** Or it was a windy year. And if
#   the comparison stations include one whose sensor has been drifting upwards for months, the zone will look
#   better than it is.
#
# **Approach.**
#
# 1. Simulate two years of hourly readings at five stations, with the true concentrations kept aside and five
#    kinds of sensor trouble planted in what is recorded.
# 2. Audit the data: completeness, stuck values, drift against the rest of the network, and whether missing hours
#    are ordinary hours.
# 3. Fill the gaps with a model of station and hour, and compare annual figures three ways against the truth.
# 4. Separate events from faults by asking whether the network moved together.
# 5. Evaluate the low-emission zone by difference in differences with day fixed effects, before and after the
#    drift is corrected.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import duckdb
import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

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
# ## 1 · Five stations, two years
#
# Hourly nitrogen dioxide (NO₂, mostly traffic) and fine particles (PM2.5) at five stations. The whole city shares
# its weather: on a calm day everything is higher everywhere. What is planted:
#
# | Planted | Detail |
# |---|---|
# | A low-emission zone | From 1 January 2025, traffic NO₂ at Downtown and Riverside falls 18%. 2025 is also a calmer year, so the air disperses less. |
# | A smoke week | 12 to 18 August 2025: particles rise by up to 55 µg/m³ at every station. |
# | A sensor that saturates | Highway's particle sensor loses 70% of the hours above 55 µg/m³. |
# | A sensor that drifts | Harbor's NO₂ sensor gains 0.6 ppb a month from July 2024 until it is recalibrated in mid-June 2025. |
# | A sensor that sticks | Downtown's particle sensor repeats one value for 36 hours in November 2024. |
# | An outage | Hillside is down for nine days in March 2025. Every sensor also loses 1% of hours at random. |

# %%
HOURS = pd.date_range("2024-01-01", "2025-12-31 23:00", freq="h")
STATIONS = ["Highway", "Downtown", "Riverside", "Harbor", "Hillside"]
TRAFFIC = dict(zip(STATIONS, [30.0, 22.0, 18.0, 14.0, 8.0]))
PARTICLES = dict(zip(STATIONS, [15.0, 13.0, 12.0, 11.0, 7.0]))
ZONE, ZONE_START, ZONE_CUT = ["Downtown", "Riverside"], pd.Timestamp("2025-01-01"), 0.18
SMOKE = pd.date_range("2025-08-12", "2025-08-18")
DAILY_LIMIT, MIN_HOURS = 35.0, 18  # a day counts if at least 18 of its 24 hours are valid


def make_city(seed: int = 606) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recorded readings, the true concentrations behind them, and the daily weather."""
    rng = np.random.default_rng(seed)
    days = HOURS.normalize().unique()
    n, nd = len(HOURS), len(days)
    wind = np.empty(nd)
    x = 0.0
    for d in range(nd):  # log wind is a slow random walk around its mean: calm spells last days
        x = 0.75 * x + rng.normal(0, 0.28)
        wind[d] = np.exp(x - (0.08 if days[d].year == 2025 else 0.0))
    temperature = 12 - 9 * np.cos(2 * np.pi * (np.asarray(days.dayofyear) - 20) / 365) + rng.normal(0, 3, nd)
    weather = pd.DataFrame({"date": days, "wind": wind, "temperature": temperature})
    day_of = np.searchsorted(days, HOURS.normalize())
    hr, weekday, month = np.asarray(HOURS.hour), np.asarray(HOURS.dayofweek < 5), np.asarray(HOURS.month)
    rush = (
        np.where(
            weekday,
            0.9 * np.exp(-((hr - 8) ** 2) / 3) + 0.8 * np.exp(-((hr - 18) ** 2) / 4),
            0.25 * np.exp(-((hr - 13) ** 2) / 10),
        )
        + 0.12
    )
    cold_night = np.isin(month, [12, 1, 2]) & ((hr >= 19) | (hr <= 7))
    dispersion = wind[day_of] ** -0.6 * (1 + 0.35 * cold_night) * np.exp(rng.normal(0, 0.12, nd))[day_of]
    smoke = np.zeros(n)
    in_smoke = np.isin(HOURS.normalize(), SMOKE)
    smoke[in_smoke] = 55 * np.sin(np.pi * (np.arange(in_smoke.sum()) + 0.5) / in_smoke.sum()) ** 0.7
    true, seen = [], []
    for s in STATIONS:
        zone = np.where((s in ZONE) & (HOURS >= ZONE_START), 1 - ZONE_CUT, 1.0)
        no2 = (4.0 + TRAFFIC[s] * rush * zone) * dispersion * rng.lognormal(0, 0.20, n)
        pm = (PARTICLES[s] + 7.0 * cold_night) * dispersion * rng.lognormal(0, 0.30, n) + smoke * rng.lognormal(0, 0.10, n)
        no2_without_zone = no2 / (4.0 + TRAFFIC[s] * rush * zone) * (4.0 + TRAFFIC[s] * rush)
        true.append(pd.DataFrame({"time": HOURS, "station": s, "no2": no2, "pm": pm, "no2_without_zone": no2_without_zone}))
        o_no2, o_pm = no2 * rng.normal(1, 0.03, n), pm * rng.normal(1, 0.03, n)
        if s == "Harbor":
            months_adrift = np.clip(np.asarray((HOURS - pd.Timestamp("2024-07-01")).days) / 30.4, 0, None) * np.asarray(
                HOURS < pd.Timestamp("2025-06-15")
            )
            o_no2 = o_no2 + 0.6 * months_adrift
        if s == "Highway":
            o_pm = np.where((pm > 55) & (rng.random(n) < 0.70), np.nan, o_pm)
        if s == "Downtown":
            stuck = (HOURS >= "2024-11-10 06:00") & (HOURS < "2024-11-11 18:00")
            o_pm = np.where(stuck, o_pm[np.argmax(stuck) - 1], o_pm)
        lost = rng.random(n) < 0.01
        if s == "Hillside":
            lost |= (HOURS >= "2025-03-05") & (HOURS < "2025-03-14")
        o_no2, o_pm = np.where(lost, np.nan, o_no2), np.where(lost, np.nan, o_pm)
        seen.append(pd.DataFrame({"time": HOURS, "station": s, "no2": np.round(o_no2, 1), "pm": np.round(o_pm, 1)}))
    return pd.concat(seen, ignore_index=True), pd.concat(true, ignore_index=True), weather


readings, truth, weather = make_city()
wide = lambda frame, col: frame.pivot(index="time", columns="station", values=col)[STATIONS]
PM, NO2, PM_TRUE, NO2_TRUE = wide(readings, "pm"), wide(readings, "no2"), wide(truth, "pm"), wide(truth, "no2")
print(
    f"{len(readings):,} station-hours | recorded: {readings.pm.notna().mean():.1%} of particle readings, {readings.no2.notna().mean():.1%} of NO2 readings"
)
print(
    pd.DataFrame(
        {
            "NO2, recorded mean": NO2.mean(),
            "NO2, true mean": NO2_TRUE.mean(),
            "PM2.5, recorded mean": PM.mean(),
            "PM2.5, true mean": PM_TRUE.mean(),
        }
    ).to_string()
)

# %% [markdown]
# ## 2 · The audit
#
# Four checks, each of which a reading can fail without looking wrong on its own.
#
# 1. **Completeness** by station and month.
# 2. **Stuck values**: the same number repeated for six hours or more. Real air does not do that to one decimal.
# 3. **Drift**: each station's level relative to the median of the others, month by month. A station can be
#    dirtier than the rest; it cannot become steadily dirtier than the rest without a reason.
# 4. **Are missing hours ordinary hours?** If the other stations read high when one is silent, its gaps are not
#    random.


# %%
def stuck_runs(series: pd.Series, min_hours: int = 6) -> pd.Series:
    """True for every hour that belongs to a run of at least `min_hours` identical consecutive values."""
    v = series.to_numpy()
    same = np.r_[False, (v[1:] == v[:-1]) & ~np.isnan(v[1:])]
    run_id = np.cumsum(~same)
    length = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
    return pd.Series((length >= min_hours) & ~np.isnan(v), index=series.index)


completeness = pd.DataFrame(
    {
        "PM2.5": PM.notna().mean(),
        "NO2": NO2.notna().mean(),
        "worst month, PM2.5": PM.notna().groupby(PM.index.to_period("M")).mean().min(),
        "in": PM.notna().groupby(PM.index.to_period("M")).mean().idxmin().astype(str),
    }
)
print(completeness.to_string(float_format=lambda v: f"{v:.3f}"))
stuck = pd.DataFrame({s: stuck_runs(PM[s]) for s in STATIONS})
stuck_no2 = pd.DataFrame({s: stuck_runs(NO2[s]) for s in STATIONS})
print(
    "\nstuck hours (same value six times or more): "
    + ", ".join(f"{s} PM {int(stuck[s].sum())} / NO2 {int(stuck_no2[s].sum())}" for s in STATIONS)
)
if stuck.Downtown.any():
    print(
        f"Downtown particles: {int(stuck.Downtown.sum())} hours from {stuck.index[stuck.Downtown][0]} repeating {PM.Downtown[stuck.Downtown].iloc[0]}"
    )


def relative_level(table: pd.DataFrame) -> pd.DataFrame:
    """Monthly log ratio of each station to the median of the other stations, minus its own first-six-months average."""
    out = {}
    for s in table.columns:
        others = np.log(table.drop(columns=s)).median(axis=1)
        gap = (np.log(table[s]) - others).groupby(table.index.to_period("M")).mean()
        out[s] = gap - gap.iloc[:6].mean()
    return pd.DataFrame(out)


drift = relative_level(NO2)
clean_ref = np.log(NO2[["Highway", "Hillside"]]).mean(
    axis=1
)  # for the page's animation: every station against the two that turn out clean
against_clean = pd.DataFrame(
    {s: (np.log(NO2[s]) - clean_ref).groupby(NO2.index.to_period("M")).mean() for s in STATIONS}
).pipe(lambda d: d - d.iloc[:6].mean())
drift_pm = relative_level(PM)
print("\nNO2 against the rest of the network, change since the first half of 2024 (log points):")
print(drift.iloc[[5, 8, 11, 14, 16, 17, 20, 23]].to_string(float_format=lambda v: f"{v:+.3f}"))
print("largest absolute monthly change, PM2.5: " + ", ".join(f"{s} {drift_pm[s].abs().max():.3f}" for s in STATIONS))

others_when_missing = {
    s: (
        float(PM.drop(columns=s)[PM[s].isna()].median(axis=1).mean()),
        float(PM.drop(columns=s)[PM[s].notna()].median(axis=1).mean()),
    )
    for s in STATIONS
}
missing = pd.DataFrame(
    others_when_missing, index=["other stations when this one is silent", "other stations when it reports"]
).T
missing["ratio"] = missing.iloc[:, 0] / missing.iloc[:, 1]
print("\nparticles at the other stations (µg/m³):")
print(missing.to_string(float_format=lambda v: f"{v:.2f}"))

# %% [markdown]
# > **Insight.** Completeness looks excellent: 98.5% of particle readings exist. The two months that stand out are
# > Hillside in March 2025 (71%, the outage) and Highway in August 2025 (91%). The second is the dangerous one.
# > When Highway's particle sensor is silent, the other stations read 31 µg/m³; when it reports, they read 14. Its
# > missing hours are the dirtiest hours. For every other station the ratio is between 1.0 and 1.1.
# >
# > **Insight.** Downtown's particle sensor repeated 13.2 for 36 hours. Nothing about 13.2 is unusual, and no range
# > check would stop it.
# >
# > **Insight.** Harbor's NO₂ climbs against the rest of the network from the summer of 2024: 0.17 log points by
# > September, 0.41 by December, 0.65 by May 2025, then back to within 0.08 after June. No single reading is wrong
# > enough to notice, and the annual mean ends up 24% too high in 2025. The same table shows Downtown and
# > Riverside falling from January 2025, which is not a fault. That one is the zone.

# %% [markdown]
# ## 3 · Filling the gaps, and what the annual figures become
#
# The stuck hours are set to missing. Then each gap is filled from the hours when the station did report, using
# the fact that the city moves together:
#
# $$\log x_{s,t} \approx a_s + b_t$$
#
# where $a_s$ is the station's usual level and $b_t$ is the state of the city in hour $t$, estimated as the median
# over reporting stations of $\log x_{s,t} - a_s$. A missing reading is filled with $e^{a_s + b_t}$. Harbor's NO₂
# is first corrected for its drift, by removing its monthly change against reference stations. Which stations
# may serve as the reference turns out to matter, and both choices are kept.
#
# Three versions of every annual figure follow: from the readings as recorded, after cleaning and filling, and
# from the true concentrations.


# %%
def fill(table: pd.DataFrame, rounds: int = 3) -> pd.DataFrame:
    """Fill missing readings with station level times the city's state in that hour (in logs)."""
    logs = np.log(table.clip(lower=0.1))
    a = logs.mean()
    for _ in range(rounds):
        b = (logs - a).median(axis=1)
        a = (logs.sub(b, axis=0)).mean()
    estimate = np.exp(pd.DataFrame(np.add.outer(b.to_numpy(), a.to_numpy()), index=table.index, columns=table.columns))
    return table.where(table.notna(), estimate)


PM_CLEAN = PM.mask(stuck)
PM_FILLED = fill(PM_CLEAN)
months = NO2.index.to_period("M")


def remove_drift(reference: list[str]) -> pd.DataFrame:
    """NO2 with Harbor's monthly change against the given reference stations taken out (first half of 2024 = no change)."""
    gap = (np.log(NO2.Harbor) - np.log(NO2[reference]).mean(axis=1)).groupby(months).mean()
    change = (gap - gap.iloc[:6].mean()).where(lambda g: g.abs() > 0.05, 0.0)
    return NO2.assign(Harbor=NO2.Harbor * np.exp(-change.reindex(months).to_numpy()))


CLEAN_OUTSIDE = ["Highway", "Hillside"]  # outside the zone and with nothing found against them in the audit
NO2_NAIVE = remove_drift([s for s in STATIONS if s != "Harbor"])  # first attempt: the whole network as reference
NO2_CORRECTED = remove_drift(CLEAN_OUTSIDE)
NO2_FILLED = fill(NO2_CORRECTED)


def exceedance_days(table: pd.DataFrame, limit: float = DAILY_LIMIT) -> pd.Series:
    """Days whose 24-hour mean is above the limit, counting only days with at least 18 valid hours."""
    daily = table.resample("D").mean().where(table.resample("D").count() >= MIN_HOURS)
    return (daily > limit).sum()


annual = pd.concat(
    {
        "annual mean, recorded": PM.mean(),
        "annual mean, cleaned and filled": PM_FILLED.mean(),
        "annual mean, truth": PM_TRUE.mean(),
        "days over the limit, recorded": exceedance_days(PM),
        "days over the limit, cleaned and filled": exceedance_days(PM_FILLED),
        "days over the limit, truth": exceedance_days(PM_TRUE),
        "days not counted for lack of hours": (PM.resample("D").count() < MIN_HOURS).sum(),
    },
    axis=1,
)
print(annual.T.to_string(float_format=lambda v: f"{v:,.2f}" if v != int(v) else f"{v:,.0f}"))
smoke_hours = PM.index.normalize().isin(SMOKE)
gap_fit = pd.DataFrame(
    {
        "filled": PM_FILLED.Highway[smoke_hours & PM.Highway.isna()],
        "truth": PM_TRUE.Highway[smoke_hours & PM.Highway.isna()],
    }
)
print(
    f"\nHighway in the smoke week: {int((smoke_hours & PM.Highway.isna()).sum())} of {int(smoke_hours.sum())} hours missing | recorded mean {PM.Highway[smoke_hours].mean():.1f} | filled {PM_FILLED.Highway[smoke_hours].mean():.1f} | true {PM_TRUE.Highway[smoke_hours].mean():.1f}"
)
print(
    f"the filled hours against the truth: mean {gap_fit.filled.mean():.1f} against {gap_fit.truth.mean():.1f}, typical error {np.abs(gap_fit.filled - gap_fit.truth).median():.1f} µg/m³"
)
harbor = pd.DataFrame(
    {
        "recorded": NO2.Harbor.groupby(NO2.index.year).mean(),
        "drift removed, whole network as reference": NO2_NAIVE.Harbor.groupby(NO2.index.year).mean(),
        "drift removed, two clean stations as reference": NO2_CORRECTED.Harbor.groupby(NO2.index.year).mean(),
        "truth": NO2_TRUE.Harbor.groupby(NO2.index.year).mean(),
    }
)
print("\nHarbor NO2, annual mean (ppb):")
print(harbor.to_string(float_format=lambda v: f"{v:.2f}"))

# %% [markdown]
# > **Insight.** As recorded, Highway had 13 days over the daily particle limit in two years. In truth it had 30.
# > Its annual mean is only 3% low (19.3 against 19.8), which is why nobody would have looked: the sensor is
# > right almost always and absent when it matters. After cleaning and filling, the count is 28.
# >
# > **Insight.** In the smoke week Highway lost 65 of 168 hours. The recorded week averages 45 µg/m³, the true week
# > 53 and the filled week 59. The fill overshoots: the hours it reconstructs average 80 against a true 65. Smoke
# > added about the same amount at every station, and the model assumes every station moves in proportion, so
# > the dirtiest station is given too much. It is the better of two wrong numbers, and it is the one that gets the
# > count of bad days nearly right.
# >
# > **Insight (a correction that failed first).** Removing Harbor's drift against the whole network gives 9.35 ppb
# > for 2025, against a true 9.92: too low. Two of the four other stations are inside the zone, so "the rest of
# > the network" fell for a real reason and Harbor was pushed down with it. Against the two stations that are
# > outside the zone and passed the audit, the corrected figure is 9.72.
# >
# > **Decision.** Published figures come from the cleaned and filled table, with the share of filled hours shown
# > beside them. Highway's particle sensor is replaced by one with a higher range before the next fire season:
# > it is the only instrument at the dirtiest site and it is blind above 55 µg/m³.

# %% [markdown]
# ## 4 · Event or fault?
#
# Each day gets two numbers. The **city** number is the median across stations of the day's particle level,
# compared with the previous four weeks (a robust z-score: distance from the rolling median in units of the
# rolling median absolute deviation). The **station** number is how far one station sits from the rest of the
# network that day, compared with its own usual distance.
#
# - City number high: the air changed. Warn the public.
# - Station number high and city number ordinary: the instrument changed. Send a technician.


# %%
def robust_z(series: pd.Series, window: int = 28) -> pd.Series:
    """Distance from the median of the previous `window` days, in robust standard deviations."""
    past = series.shift(1)
    med = past.rolling(window, min_periods=14).median()
    mad = (past - med).abs().rolling(window, min_periods=14).median()
    return 0.6745 * (series - med) / mad


daily_pm = np.log(PM_CLEAN.resample("D").mean().where(PM_CLEAN.resample("D").count() >= MIN_HOURS))
city = daily_pm.median(axis=1)
city_z = robust_z(city)
events = city_z[city_z > 3.5]


def station_flags(table: pd.DataFrame, quiet: pd.Series) -> pd.DataFrame:
    """Robust z of each station's distance from the median of the other stations, on days when the city itself was ordinary."""
    daily = np.log(table.resample("D").mean().where(table.resample("D").count() >= MIN_HOURS))
    gap = pd.DataFrame({s: daily[s] - daily.drop(columns=s).median(axis=1) for s in table.columns})
    z = gap.apply(robust_z)
    z.loc[~quiet.reindex(z.index).fillna(False).to_numpy()] = np.nan
    return z


quiet = city_z.abs() <= 3.5
z_pm, z_no2 = station_flags(PM, quiet), station_flags(NO2, quiet)
flag_counts = pd.DataFrame(
    {"PM2.5 flags": (z_pm.abs() > 3.5).sum(), "NO2 flags": (z_no2.abs() > 3.5).sum(), "station-days": z_pm.notna().sum()}
)
flag_counts["share of days"] = (flag_counts["PM2.5 flags"] + flag_counts["NO2 flags"]) / (2 * flag_counts["station-days"])
harbor_flags = z_no2.index[z_no2.Harbor.abs() > 3.5]
downtown_flags = z_pm.index[z_pm.Downtown.abs() > 3.5]
first_flag = events.index[events.index >= SMOKE[0]].min()
print(
    f"city-wide events flagged: {len(events)} days, {int(events.index.isin(SMOKE).sum())} of them in the smoke week (first flag {first_flag.date()}, the smoke began {SMOKE[0].date()})"
)
print(
    f"events flagged outside the smoke week: {int((~events.index.isin(SMOKE)).sum())} in two years; the calmest of them had wind at {weather.set_index('date').wind.reindex(events.index[~events.index.isin(SMOKE)]).max():.2f} of normal"
)
print("\nsingle-station flags on days when the city was ordinary:")
print(flag_counts.to_string(float_format=lambda v: f"{v:.3f}"))
print(
    f"Harbor NO2: {len(harbor_flags)} flags in two years, {int(((harbor_flags >= '2024-07-01') & (harbor_flags < '2025-06-15')).sum())} during the eleven months of drift, {int(((harbor_flags >= '2025-06-15') & (harbor_flags < '2025-06-22')).sum())} in the week it was recalibrated"
)
zone_flags = z_no2.index[(z_no2[ZONE].abs() > 3.5).any(axis=1)]
zone_flags_early = int(((zone_flags >= ZONE_START) & (zone_flags < ZONE_START + pd.Timedelta(days=42))).sum())
stuck_flags = int(((downtown_flags >= "2024-11-10") & (downtown_flags <= "2024-11-11")).sum())
print(
    f"zone stations, NO2: {len(zone_flags)} flagged days, {zone_flags_early} of them in the six weeks after the zone opened"
)
print(f"Downtown particles: {stuck_flags} flags on the two days of the 36 stuck hours")
single = pd.Series(robust_z(np.log(PM_CLEAN.Highway.resample("D").mean())) > 3.5)
print(
    f"a threshold on Highway alone, same rule: {int(single.sum())} days flagged, {int(single[single.index.isin(SMOKE)].sum())} in the smoke week"
)
detected = pd.DataFrame(
    {
        "what": ["Smoke week", "Downtown sensor stuck", "Harbor NO2 drift", "Highway saturation", "Hillside outage"],
        "found by": [
            "city z-score",
            "stuck-value check",
            "level against the network",
            "missing hours against the network",
            "completeness",
        ],
        "evidence": [
            f"{int(events.index.isin(SMOKE).sum())} of {len(SMOKE)} days flagged",
            f"{int(stuck.Downtown.sum())} hours",
            f"{drift.Harbor.max():+.2f} log points by {drift.Harbor.idxmax()}",
            f"others read {missing.loc['Highway', 'ratio']:.1f} times higher when it is silent",
            f"{completeness.loc['Hillside', 'worst month, PM2.5']:.0%} complete in {completeness.loc['Hillside', 'in']}",
        ],
        "kind": ["event", "fault", "fault", "fault", "fault"],
    }
)
print()
print(detected.to_string(index=False))

# %% [markdown]
# > **Insight.** The city number flags five days in two years: four of the seven smoke days, starting on the first
# > one, and one calm day with wind at 38% of normal, which was a real episode. The same rule applied to Highway
# > alone flags no day of the smoke week. The station with the worst air cannot see its own event, because what
# > its sensor kept looks like a bad but ordinary day.
# >
# > **Insight.** The station number is quiet, under 1.5% of days at every station, and it does not find what
# > section 2 found. Harbor is flagged five times in eleven months of drift, no more than a healthy station: a
# > rolling baseline follows a slow drift. It is flagged three times in the week the sensor was repaired. The 36
# > stuck hours are not flagged at all.
# >
# > **Insight (an expectation that failed).** The station number was expected to light up when the zone opened,
# > since a real change at one site should look like a fault. It does not: of 23 flagged days at the two zone
# > stations, one falls in the six weeks after 1 January 2025. A 10% step is inside the day-to-day scatter of a
# > station against its neighbours. The station number is a tool for abrupt, large faults. Slow changes and
# > modest ones, whether a drift or a policy, are found only by comparing long periods, as sections 2 and 5 do.
# >
# > **Decision.** Public alerts are raised on the city number, never on one station. Each kind of fault keeps its
# > own check: stuck values hourly, silent hours against the network daily, drift monthly against a fixed
# > reference period. A recalibration is logged, so that the repair is not read as a new fault.

# %% [markdown]
# ## 5 · Did the low-emission zone work?
#
# Three answers, each less wrong than the one before.
#
# 1. **Before and after** at the two stations inside the zone: 2025 against 2024.
# 2. **Difference in differences**: the change at the zone's stations minus the change at the three outside it,
#    estimated on daily means with a fixed effect for every station and for every day:
#
#    $$\log \text{NO}_{2,s,d} = \alpha_s + \gamma_d + \beta \,\bigl[s \in \text{zone}\bigr]\bigl[d \ge \text{1 Jan 2025}\bigr] + \varepsilon_{s,d}$$
#
#    The day effect $\gamma_d$ absorbs the weather entirely, because the weather is the same for every station.
# 3. **The same, with Harbor dealt with.** Harbor is a comparison station, and its sensor climbs through exactly
#    the months that straddle the zone's start. It can be corrected, or left out.
#
# Intervals come from resampling whole weeks, since days within a week are not independent.


# %%
def did(table: pd.DataFrame, controls: list[str] | None = None, draws: int = 400, seed: int = 5) -> dict:
    """Difference in differences on daily log means with station and day fixed effects; week-block bootstrap interval."""
    cols = ZONE + (controls or [s for s in STATIONS if s not in ZONE])
    daily = np.log(table[cols].resample("D").mean().where(table[cols].resample("D").count() >= MIN_HOURS)).dropna()
    post = (daily.index >= ZONE_START).astype(float)
    within = daily.sub(daily.mean(axis=1), axis=0)  # removes the day effect
    gap = within[ZONE].mean(axis=1)  # zone stations against the day's average of all stations in the comparison
    scale = len(cols) / (len(cols) - len(ZONE))  # from "against the all-station average" to "against the controls"
    effect = lambda g, p: scale * (g[p == 1].mean() - g[p == 0].mean())
    week = (daily.index - daily.index[0]).days // 7
    groups = [np.flatnonzero(week == w) for w in np.unique(week)]
    rng = np.random.default_rng(seed)
    g, boot = gap.to_numpy(), []
    for _ in range(draws):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        boot.append(effect(g[i], post[i]))
    quarters = (scale * gap).groupby(daily.index.to_period("Q")).mean()
    return {
        "effect": float(effect(g, post)),
        "low": float(np.percentile(boot, 2.5)),
        "high": float(np.percentile(boot, 97.5)),
        "by quarter": quarters - quarters.iloc[:4].mean(),
    }


zone_no2 = np.log(NO2_FILLED[ZONE].resample("D").mean())
before_after = float(
    zone_no2[zone_no2.index >= ZONE_START].mean().mean() - zone_no2[zone_no2.index < ZONE_START].mean().mean()
)
controls_all = [s for s in STATIONS if s not in ZONE]
t = truth[truth.station.isin(ZONE) & (truth.time >= ZONE_START)]
true_effect = float(
    np.log(
        t.groupby([t.station, t.time.dt.normalize()]).no2.mean()
        / t.groupby([t.station, t.time.dt.normalize()]).no2_without_zone.mean()
    ).mean()
)
answers = {
    "Before and after, zone stations": {"effect": before_after, "low": np.nan, "high": np.nan},
    "Difference in differences, as recorded": did(NO2),
    "Drift removed, whole network as reference": did(NO2_NAIVE),
    "Drift removed, two clean stations as reference": did(NO2_CORRECTED),
    "Without Harbor": did(NO2, CLEAN_OUTSIDE),
}
zone_table = pd.DataFrame(
    {
        k: {"effect": np.expm1(v["effect"]), "low": np.expm1(v["low"]), "high": np.expm1(v["high"])}
        for k, v in answers.items()
    }
).T
zone_table["truth inside"] = (np.expm1(true_effect) >= zone_table.low) & (np.expm1(true_effect) <= zone_table.high)
print(zone_table.to_string(float_format=lambda v: f"{v:+.1%}"))
print(
    f"\ntrue effect of the zone on daily NO2 at its stations: {np.expm1(true_effect):+.1%} (traffic emissions fall {ZONE_CUT:.0%}; the background does not)"
)
wind_by_year = weather.groupby(weather.date.dt.year).wind.mean()
outside = np.log(NO2_TRUE[controls_all].resample("D").mean())
print(
    f"wind: {wind_by_year[2024]:.2f} in 2024, {wind_by_year[2025]:.2f} in 2025 | true NO2 at the stations outside the zone: {np.expm1(outside[outside.index >= ZONE_START].mean().mean() - outside[outside.index < ZONE_START].mean().mean()):+.1%} year on year"
)
event_study = pd.DataFrame(
    {
        "as recorded": answers["Difference in differences, as recorded"]["by quarter"],
        "drift removed": answers["Drift removed, two clean stations as reference"]["by quarter"],
    }
)
print("\nzone stations against the others, by quarter (log points, 2024 average = 0):")
print(event_study.T.to_string(float_format=lambda v: f"{v:+.3f}"))

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
for s, colour in zip(STATIONS, ["C4", "C0", "C0", "C1", "C4"]):
    axes[0].plot(
        drift.index.to_timestamp(),
        drift[s],
        color=colour,
        lw=1.6 if s in ZONE + ["Harbor"] else 1.0,
        alpha=1.0 if s in ZONE + ["Harbor"] else 0.6,
    )
axes[0].axvline(ZONE_START, color=INK, lw=0.8, ls=":")
axes[0].annotate(
    "Harbor",
    (drift.index.to_timestamp()[15], drift.Harbor.iloc[15]),
    xytext=(0, 6),
    textcoords="offset points",
    fontsize=8,
    color="C1",
)
axes[0].annotate(
    "zone stations",
    (drift.index.to_timestamp()[20], drift.Downtown.iloc[20]),
    xytext=(0, -12),
    textcoords="offset points",
    fontsize=8,
    color="C0",
)
axes[0].set(title="NO2 against the rest of the network (log points)")
q = event_study.index.to_timestamp()
axes[1].plot(q, event_study["as recorded"], "o-", color="C1", label="as recorded")
axes[1].plot(q, event_study["drift removed"], "o-", color="C0", label="drift removed")
axes[1].axhline(true_effect, color=INK, lw=0.8, ls=":")
axes[1].axvline(ZONE_START, color=INK, lw=0.8, ls=":")
axes[1].set(title="Zone stations against the others, by quarter")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** Before and after says the zone cut NO₂ by 6%. The truth is 10.6%. 2025 was a calmer year, wind at
# > 0.97 against 1.05, and the stations outside the zone rose 4.6%: the zone was working against the weather.
# >
# > **Insight.** Difference in differences on the readings as recorded says 13.2%, with an interval of 11.3% to
# > 15.3% that does not contain the truth. Harbor is one of three comparison stations and its sensor climbed
# > through the winter of 2024, so the comparison group appears to get dirtier and the zone is credited with
# > the difference. The quarterly series shows it before the zone opens: the gap is already 0.06 log points in
# > the last quarter of 2024. With the drift removed it is within 0.01 of zero in all four quarters of 2024.
# >
# > **Insight.** Two repairs give the right answer: correcting Harbor against the two clean stations (10.1%,
# > interval 9.3% to 11.0%) and leaving Harbor out (10.3%, 9.7% to 10.8%). The correction against the whole
# > network gives 9.1% and misses the truth on the other side.
# >
# > **Decision.** Report the zone's effect as a 10% reduction in NO₂ at its stations, with the interval, and say
# > that it comes from a comparison with two stations. Do not report 6% or 13%. A sensor that fails the audit is
# > not used as a comparison station until its correction has been checked against stations the policy did not
# > touch.

# %% [markdown]
# ## 6 · The dashboard's data
#
# The page's live dashboard reads the cleaned and filled readings grouped by month, station, type of day and part
# of the day.

# %%
long = pd.DataFrame({"pm": PM_FILLED.stack(), "no2": NO2_FILLED.stack(), "recorded": PM.notna().stack()}).reset_index()
long["year"], long["month"] = long.time.dt.year.astype(str), long.time.dt.to_period("M").astype(str)
long["daytype"] = np.where(long.time.dt.dayofweek < 5, "Weekday", "Weekend")
long["part"] = pd.cut(
    long.time.dt.hour, [-1, 5, 9, 15, 19, 23], labels=["Night", "Morning rush", "Midday", "Evening rush", "Evening"]
).astype(str)
CUBE_SQL = """
SELECT year, month, station, daytype, part,
       count(*)                                    AS hours,
       sum(pm)                                     AS pm_sum,
       sum(no2)                                    AS no2_sum,
       count(*) FILTER (WHERE pm > 35)             AS hours_over,
       count(*) FILTER (WHERE recorded)            AS recorded
FROM long GROUP BY ALL ORDER BY ALL
"""
cube = duckdb.sql(CUBE_SQL).df()
print(f"{len(cube):,} rows for {len(long):,} station-hours")

# %% [markdown]
# ## 7 · Tests


# %%
def test_stuck_runs_on_a_case_worked_by_hand():
    s = pd.Series([1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 4.0])
    assert (
        stuck_runs(s).tolist() == [False] + [True] * 6 + [False] * 8
    )  # six equal values are stuck; six missing ones are not
    assert not stuck_runs(pd.Series(np.arange(50.0))).any()


def test_fill_leaves_recorded_values_alone_and_recovers_a_planted_gap():
    rng = np.random.default_rng(0)
    b = np.cumsum(rng.normal(0, 0.1, 500))
    full = pd.DataFrame({s: np.exp(a + b + rng.normal(0, 0.05, 500)) for s, a in zip("ABCD", (1.0, 1.5, 2.0, 2.5))})
    holed = full.copy()
    holed.loc[100:139, "C"] = np.nan
    out = fill(holed)
    assert np.allclose(out[holed.notna()].fillna(0), holed.fillna(0)) and out.notna().all().all()
    assert np.abs(np.log(out.loc[100:139, "C"] / full.loc[100:139, "C"])).mean() < 0.06


def test_exceedance_days_respect_the_completeness_rule():
    idx = pd.date_range("2025-01-01", periods=72, freq="h")
    t = pd.DataFrame({"A": np.r_[np.full(24, 50.0), np.full(24, 50.0), np.full(24, 10.0)]}, index=idx)
    t.iloc[24:32, 0] = np.nan  # the second day has 16 valid hours: not counted
    assert exceedance_days(t).A == 1


def test_robust_z_ignores_the_day_it_scores():
    s = pd.Series(np.r_[np.random.default_rng(1).normal(0, 1, 60), 25.0])
    z = robust_z(s)
    assert z.iloc[-1] > 10 and z.iloc[:14].isna().all()


def test_did_recovers_a_planted_effect_and_ignores_shared_weather():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2024-01-01", "2025-12-31 23:00", freq="h")
    weather_shock = np.repeat(rng.normal(0, 0.4, len(idx) // 24), 24) - 0.2 * (idx.year == 2025)
    t = pd.DataFrame(
        {
            s: np.exp(a + weather_shock + rng.normal(0, 0.1, len(idx)) - 0.15 * ((s in ZONE) & (idx >= ZONE_START)))
            for s, a in zip(STATIONS, (3.0, 2.8, 2.6, 2.4, 2.0))
        },
        index=idx,
    )
    out = did(t, draws=100)
    assert out["effect"] == pytest.approx(-0.15, abs=0.01) and out["low"] < -0.15 < out["high"]


def test_recorded_readings_carry_the_planted_faults():
    assert PM.Hillside["2025-03-05":"2025-03-13"].isna().all() and NO2.Hillside["2025-03-05":"2025-03-13"].isna().all()
    assert (
        PM.Highway[PM_TRUE.Highway > 55].isna().mean() > 0.6
        and PM.Downtown["2024-11-10 06:00":"2024-11-11 17:00"].nunique() == 1
    )


def test_cube_reproduces_the_filled_table():
    assert (
        cube.hours.sum() == PM_FILLED.size
        and cube.pm_sum.sum() == pytest.approx(PM_FILLED.sum().sum())
        and cube.recorded.sum() == PM.notna().sum().sum()
    )


# The tests below pin the claims made in the text.


def test_claim_highway_is_silent_in_the_dirtiest_hours():
    assert missing.loc["Highway", "ratio"] > 1.8 and missing.drop(index="Highway").ratio.max() < 1.2
    assert (
        annual.loc["Highway", "days over the limit, recorded"] < 0.6 * annual.loc["Highway", "days over the limit, truth"]
    )
    assert (
        abs(
            annual.loc["Highway", "days over the limit, cleaned and filled"]
            - annual.loc["Highway", "days over the limit, truth"]
        )
        <= 3
    )
    assert abs(PM.Highway.mean() / PM_TRUE.Highway.mean() - 1) < 0.05


def test_claim_the_fill_overshoots_the_smoke_hours_and_still_beats_the_recorded_week():
    assert gap_fit.filled.mean() > 1.1 * gap_fit.truth.mean()
    week = lambda t: float(t.Highway[smoke_hours].mean())
    assert abs(week(PM_FILLED) - week(PM_TRUE)) < abs(week(PM) - week(PM_TRUE))


def test_claim_harbor_drifts_and_the_reference_stations_matter():
    assert drift.Harbor.max() > 0.5 and pd.Period("2025-03") <= drift.Harbor.idxmax() <= pd.Period("2025-06")
    assert harbor.loc[2025, "recorded"] > 1.15 * harbor.loc[2025, "truth"]
    naive, proper = (
        abs(harbor.loc[2025, c] / harbor.loc[2025, "truth"] - 1)
        for c in ("drift removed, whole network as reference", "drift removed, two clean stations as reference")
    )
    assert proper < 0.04 and proper < naive


def test_claim_the_city_number_sees_the_smoke_and_one_station_does_not():
    assert events.index.isin(SMOKE).sum() >= 4 and first_flag == SMOKE[0] and (~events.index.isin(SMOKE)).sum() <= 2
    assert single[single.index.isin(SMOKE)].sum() == 0


def test_claim_the_station_number_misses_the_drift_and_the_zone_and_catches_the_repair():
    assert (flag_counts["share of days"] < 0.02).all()
    assert ((harbor_flags >= "2024-07-01") & (harbor_flags < "2025-06-15")).sum() <= 8 and (
        (harbor_flags >= "2025-06-15") & (harbor_flags < "2025-06-22")
    ).sum() >= 2
    assert stuck_flags == 0 and zone_flags_early <= 3 and len(zone_flags) >= 10


def test_claim_three_answers_about_the_zone_and_which_ones_hold():
    effect = zone_table.effect
    assert (
        effect["Before and after, zone stations"] > np.expm1(true_effect) + 0.03
        and effect["Difference in differences, as recorded"] < np.expm1(true_effect) - 0.015
    )
    assert (
        zone_table.loc["Drift removed, two clean stations as reference", "truth inside"]
        and zone_table.loc["Without Harbor", "truth inside"]
    )
    assert (
        not zone_table.loc["Difference in differences, as recorded", "truth inside"]
        and not zone_table.loc["Drift removed, whole network as reference", "truth inside"]
    )
    assert event_study.loc["2024Q4", "as recorded"] < -0.04 and event_study["drift removed"].iloc[:4].abs().max() < 0.02


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 8 · Limitations
#
# - **Five stations.** With so few, "the rest of the network" is three or four sensors, and one bad one moves the
#   reference. Every relative check here would be steadier with fifteen stations and would need to be redone
#   with care if there were three.
# - **The fill assumes the city moves in proportion.** That is right for weather and wrong for smoke, which adds a
#   similar amount everywhere. A model with an additive term for episodes would stop the overshoot at the
#   dirtiest station.
# - **The comparison stations are assumed untouched by the zone.** If traffic was displaced to the roads around
#   it, Highway got dirtier because of the zone and the effect is overstated. Traffic counts would settle it.
# - **One policy, one start date, two stations.** The interval reflects day-to-day noise, not the chance that
#   something else changed downtown in January 2025.
# - **Hourly limits are simplified.** The daily limit and the 18-hour rule follow common practice; a regulator's
#   exact definition of a valid day and of an exceedance should replace them.
# - **The truth exists because the city is simulated.** In a real network the checks of section 2 are all there
#   is, which is the reason to test them here where the answer is known.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
limits = np.arange(15, 65, 5)
smoke_window = slice("2025-08-10", "2025-08-20")
nan_list = lambda v: [None if np.isnan(x) else float(x) for x in v]
results = {
    "station_hours": int(len(readings)),
    "recorded_share": {"pm": float(readings.pm.notna().mean()), "no2": float(readings.no2.notna().mean())},
    "completeness": records(completeness, "station"),
    "stuck": {"hours": int(stuck.Downtown.sum()), "value": float(PM.Downtown[stuck.Downtown].iloc[0])},
    "drift": {"months": [str(m) for m in against_clean.index], **{s: against_clean[s].tolist() for s in STATIONS}},
    "harbor_peak": {"value": float(drift.Harbor.max()), "month": str(drift.Harbor.idxmax())},
    "missing": records(missing, "station"),
    "annual": records(annual, "station"),
    "smoke_week": {
        "missing_hours": int((smoke_hours & PM.Highway.isna()).sum()),
        "hours": int(smoke_hours.sum()),
        "recorded": float(PM.Highway[smoke_hours].mean()),
        "filled": float(PM_FILLED.Highway[smoke_hours].mean()),
        "truth": float(PM_TRUE.Highway[smoke_hours].mean()),
        "filled_hours": float(gap_fit.filled.mean()),
        "true_hours": float(gap_fit.truth.mean()),
    },
    "smoke_series": {
        "time": [str(t)[:16] for t in PM.loc[smoke_window].index],
        "recorded": nan_list(PM.Highway.loc[smoke_window]),
        "filled": PM_FILLED.Highway.loc[smoke_window].tolist(),
        "truth": PM_TRUE.Highway.loc[smoke_window].tolist(),
        "city": PM_CLEAN.drop(columns="Highway").loc[smoke_window].median(axis=1).tolist(),
    },
    "harbor": records(harbor, "year"),
    "events": {
        "flagged": int(len(events)),
        "in_smoke": int(events.index.isin(SMOKE).sum()),
        "smoke_days": int(len(SMOKE)),
        "first": str(first_flag.date()),
        "highway_alone": int(single[single.index.isin(SMOKE)].sum()),
    },
    "flags": records(flag_counts, "station"),
    "harbor_flags": {
        "drift": int(((harbor_flags >= "2024-07-01") & (harbor_flags < "2025-06-15")).sum()),
        "repair": int(((harbor_flags >= "2025-06-15") & (harbor_flags < "2025-06-22")).sum()),
    },
    "zone_flags": {"all": int(len(zone_flags)), "early": zone_flags_early},
    "zone": records(zone_table, "answer"),
    "true_effect": float(np.expm1(true_effect)),
    "wind": {"2024": float(wind_by_year[2024]), "2025": float(wind_by_year[2025])},
    "outside_change": float(
        np.expm1(outside[outside.index >= ZONE_START].mean().mean() - outside[outside.index < ZONE_START].mean().mean())
    ),
    "event_study": {
        "quarter": [str(q) for q in event_study.index],
        "as recorded": event_study["as recorded"].tolist(),
        "drift removed": event_study["drift removed"].tolist(),
    },
    "limits": limits.tolist(),
    "over_limit": {
        "recorded": [int(exceedance_days(PM, v).Highway) for v in limits],
        "filled": [int(exceedance_days(PM_FILLED, v).Highway) for v in limits],
        "truth": [int(exceedance_days(PM_TRUE, v).Highway) for v in limits],
    },
    "cube": {c: cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da06_air_quality.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | duckdb {version('duckdb')} | ran in {time.time() - T0:.0f} s"
)
