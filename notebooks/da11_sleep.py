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
# # Sleep and lifestyle: when the obvious chart is wrong
#
# **Question.** A wellness survey shows that people who are more active sleep less. Should the programme stop
# recommending exercise?
#
# **Why the obvious analysis fails.**
#
# - **"The chart slopes down."** Nurses on shifts and construction workers move the most and sleep the least, for
#   reasons that have nothing to do with exercise. Inside every occupation the slope goes the other way.
# - **"Then adjust for everything in the survey."** Two of the survey's variables must not be adjusted for. One is
#   how the effect happens. The other is caused by both activity and sleep, and adjusting for it creates an
#   association that is not there.
# - **"The adjusted number is the effect."** Activity is self-reported, and a noisy measure pulls any slope
#   towards zero. And nobody asked about health, which moves activity and sleep together.
#
# **Approach.**
#
# 1. Simulate the survey from a known causal structure: 2,400 people in five occupations, 400 of whom also wore
#    a tracker.
# 2. Show the reversal, with intervals.
# 3. Fit five adjustment sets and say, from the structure, which is right and why the others are not.
# 4. Correct for the noise in self-reported activity with the tracker subsample (regression calibration).
# 5. Ask how strong a hidden confounder would have to be to change the answer, then reveal the one that was
#    planted.
# 6. Size the programme in minutes of sleep, and compare it with the lever that matters more.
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
import statsmodels.formula.api as smf
from scipy.special import expit

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 190)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The survey, and the structure behind it
#
# What causes what in the simulation:
#
# | Variable | Caused by | Role when asking what activity does to sleep |
# |---|---|---|
# | Occupation | | Confounder: sets both how much people move and when they must get up |
# | Age, stress | | Confounders: both lower activity and sleep |
# | Health problem | | Confounder, **not in the survey** |
# | Activity (true) | occupation, age, stress, health | The cause of interest |
# | Activity (reported) | true activity, plus error | What the survey has |
# | Tired at bedtime | activity | Mediator: part of how activity lengthens sleep |
# | Sleep | occupation, age, stress, health, screens, caffeine, activity, tiredness | The outcome |
# | Sleepy during the day | short sleep, and a little by exertion | Collider: a common effect of cause and outcome |
#
# The planted effect of activity is 0.008 hours of sleep per minute, half of it through tiredness at bedtime: 30
# more minutes of activity a day give 14.4 more minutes of sleep.

# %%
JOBS = {
    "Office": (22, 7.45),
    "Teacher": (36, 7.15),
    "Retail": (50, 6.85),
    "Nurse (shifts)": (64, 6.35),
    "Construction": (84, 6.05),
}
N_EACH, N_TRACKER = 480, 400
DIRECT, VIA_TIRED, TIRED_PER_MIN = 0.004, 0.10, 0.04  # hours per minute; hours per point of tiredness; points per minute
EFFECT = DIRECT + VIA_TIRED * TIRED_PER_MIN  # total effect, hours of sleep per minute of activity
AGE, STRESS, HEALTH, SCREENS, CAFFEINE = -0.010, -0.08, -0.45, -0.30, -0.15  # effects on sleep (hours)
REPORT_NOISE = 11.0
PER30 = 30 * 60  # turns hours per minute into minutes of sleep per 30 minutes of activity


def simulate(seed: int = 1111, report_noise: float = REPORT_NOISE) -> pd.DataFrame:
    """The survey, with the columns only the simulator has (true activity, health) kept alongside."""
    rng = np.random.default_rng(seed)
    n = N_EACH * len(JOBS)
    d = pd.DataFrame({"person": np.arange(n), "occupation": np.repeat(list(JOBS), N_EACH)})
    base_activity, base_sleep = (d.occupation.map({j: v[k] for j, v in JOBS.items()}).to_numpy() for k in (0, 1))
    d["age"] = np.clip(rng.normal(40, 11, n), 20, 65).round()
    d["stress"] = np.clip(rng.normal(5, 2, n), 0, 10).round(1)
    d["health_problem"] = (rng.random(n) < 0.12).astype(int)
    d["screens"] = np.clip(rng.normal(1.6, 0.8, n), 0, 5).round(1)
    d["caffeine"] = rng.poisson(1.1, n)
    d["activity_true"] = np.clip(
        base_activity - 0.3 * (d.age - 40) - 2.0 * (d.stress - 5) - 14 * d.health_problem + rng.normal(0, 12, n), 0, None
    )
    d["tired"] = np.clip(3 + TIRED_PER_MIN * d.activity_true + rng.normal(0, 1.2, n), 0, 10).round(1)
    d["sleep"] = (
        base_sleep
        + AGE * (d.age - 40)
        + STRESS * (d.stress - 5)
        + HEALTH * d.health_problem
        + SCREENS * (d.screens - 1.6)
        + CAFFEINE * (d.caffeine - 1.1)
        + DIRECT * (d.activity_true - base_activity)
        + VIA_TIRED * (d.tired - 3 - TIRED_PER_MIN * base_activity)
        + rng.normal(0, 0.5, n)
    ).round(2)
    d["sleepy"] = np.clip(5 + 0.03 * (d.activity_true - 50) - 1.2 * (d.sleep - 6.8) + rng.normal(0, 1.0, n), 0, 10).round(1)
    d["activity"] = np.clip(8 + 0.9 * d.activity_true + rng.normal(0, report_noise, n), 0, None).round()
    wears = np.zeros(n, dtype=bool)
    wears[rng.choice(n, N_TRACKER, replace=False)] = True
    d["tracker"] = np.where(wears, (d.activity_true + rng.normal(0, 3, n)).round(), np.nan)
    return d


full = simulate()
survey = full.drop(columns=["activity_true", "health_problem"])  # what the analyst has
print(
    f"{len(survey):,} people, {survey.tracker.notna().sum()} with a tracker, {(survey.sleep < 6).mean():.0%} sleep under six hours"
)
display(survey.sample(6, random_state=4))
display(
    survey.groupby("occupation", sort=False).agg(
        people=("person", "size"),
        activity=("activity", "mean"),
        sleep=("sleep", "mean"),
        under_six=("sleep", lambda s: (s < 6).mean()),
        stress=("stress", "mean"),
        sleepy=("sleepy", "mean"),
    )
)

# %% [markdown]
# ## 2 · The reversal
#
# The same question asked of the whole survey and of each occupation. Slopes are in minutes of sleep per 30
# minutes of daily activity; intervals come from 500 bootstrap resamples of people.

# %%
slope = lambda d, formula="sleep ~ activity": smf.ols(formula, d).fit().params["activity"] * PER30
rng = np.random.default_rng(2)
resamples = [survey.iloc[rng.integers(0, len(survey), len(survey))] for _ in range(500)]
interval = lambda formula: np.percentile([slope(b, formula) for b in resamples], [2.5, 97.5])
reversal = pd.DataFrame(
    {
        "everyone, one line": [slope(survey), *interval("sleep ~ activity")],
        "inside occupations": [
            slope(survey, "sleep ~ activity + C(occupation)"),
            *interval("sleep ~ activity + C(occupation)"),
        ],
    },
    index=["minutes of sleep per 30 minutes of activity", "low", "high"],
).T
by_job = pd.DataFrame(
    {
        job: {"slope": slope(d), "se": smf.ols("sleep ~ activity", d).fit().bse["activity"] * PER30}
        for job, d in survey.groupby("occupation", sort=False)
    }
).T
display(reversal)
display(by_job)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
show = survey.sample(900, random_state=3)
ax[0].scatter(show.activity, show.sleep, s=6, color=INK, alpha=0.25)
xs = np.array([0, 120])
fit0 = smf.ols("sleep ~ activity", survey).fit()
ax[0].plot(xs, fit0.params["Intercept"] + fit0.params["activity"] * xs, color="C1", lw=2.5)
ax[0].set(title="Everyone: more activity, less sleep", xlabel="Reported activity (minutes a day)", ylabel="Sleep (hours)")
for i, (job, d) in enumerate(survey.groupby("occupation", sort=False)):
    pts = show[show.occupation == job]
    ax[1].scatter(pts.activity, pts.sleep, s=6, color=f"C{i}", alpha=0.3)
    f = smf.ols("sleep ~ activity", d).fit()
    span = np.percentile(d.activity, [3, 97])
    ax[1].plot(span, f.params["Intercept"] + f.params["activity"] * span, color=f"C{i}", lw=2.5, label=job)
ax[1].set(title="Inside each occupation: more activity, more sleep", xlabel="Reported activity (minutes a day)")
ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** Across everyone, 30 more minutes of activity go with 19 minutes less sleep (−21 to −17). Inside
# > occupations they go with 18 minutes more (15 to 21), and the slope is positive in each of the five: 16, 21,
# > 17, 17 and 20 minutes.
#
# > **Insight.** Construction workers report 83 minutes of activity and sleep 6.0 hours. Office workers report 26
# > minutes and sleep 7.4 hours. The chart compares occupations and calls the difference exercise.

# %% [markdown]
# ## 3 · What to adjust for, and what to leave alone
#
# Five regressions of sleep on reported activity. Each adds to the one before, except the last two, which add one
# variable each to the third:
#
# 1. **Nothing.** The chart.
# 2. **Occupation.**
# 3. **The confounders in the survey:** occupation, age, stress, plus screens and caffeine, which only sharpen it.
# 4. **Those, and tiredness at bedtime.** Tiredness is caused by activity and causes sleep. Adjusting for it removes
#    the part of the effect that runs through it.
# 5. **Those, and sleepiness during the day.** Sleepiness is caused by short sleep and, a little, by exertion. Among
#    people who are equally sleepy, the more active must have slept more, or they would be sleepier. Activity and
#    sleep become associated for a reason that is not causal.
#
# Which set is right is decided by the structure in section 1, not by fit.

# %%
OFFICE = "C(occupation, Treatment('Office'))"
BASE = f"sleep ~ activity + {OFFICE} + age + stress + screens + caffeine"
MODELS = {
    "Nothing": "sleep ~ activity",
    "Occupation": "sleep ~ activity + C(occupation)",
    "The confounders in the survey": BASE,
    "... and tiredness (a mediator)": BASE + " + tired",
    "... and daytime sleepiness (a collider)": BASE + " + sleepy",
}
fits = {name: smf.ols(formula, survey).fit() for name, formula in MODELS.items()}
adjustment = pd.DataFrame(
    {
        name: {
            "minutes of sleep per 30 minutes of activity": f.params["activity"] * PER30,
            "low": f.conf_int().loc["activity", 0] * PER30,
            "high": f.conf_int().loc["activity", 1] * PER30,
            "R squared": f.rsquared,
        }
        for name, f in fits.items()
    }
).T
display(adjustment)
print(f"planted: {EFFECT * PER30:.1f} minutes in total, {DIRECT * PER30:.1f} of them not through tiredness")

# %% [markdown]
# > **Insight.** With the survey's confounders the estimate is 12.4 minutes (9.9 to 14.9). Occupation alone leaves
# > 18.2, because older and more stressed people both move less and sleep less.
#
# > **Insight (the mediator).** Adding tiredness at bedtime cuts the estimate to 7.2 minutes. That is the planted
# > part of the effect that does not run through tiredness. It is a correct answer to a question the programme is
# > not asking.
#
# > **Insight (the collider).** Adding daytime sleepiness raises the estimate to 15.1 minutes and gives the best fit
# > of the five models: $R^2$ = 0.66 against 0.56. A better fit is not evidence for an adjustment. The two models
# > that must not be used have the two highest $R^2$.

# %% [markdown]
# ## 4 · Self-reports are noisy
#
# If the survey's activity is the true value plus error, the slope on it is the true slope times a factor below
# one (attenuation). Four hundred people also wore a tracker. Regression calibration uses them to learn what the
# true activity is expected to be given the answer on the form and everything else known about the person,
#
# $$\hat x_i = E[\,\text{tracker}_i \mid \text{reported}_i, z_i\,],$$
#
# and then puts $\hat x$ in place of the reported value for everyone. Both steps are inside the bootstrap, so the
# interval carries the uncertainty of the first step. The simulator's own answer, the same regression on the
# true activity, is shown for comparison.


# %%
COVARIATES = f"{OFFICE} + age + stress + screens + caffeine"


def calibrate(d: pd.DataFrame) -> pd.Series:
    """Expected true activity for everyone, learned from the people who wore a tracker."""
    first = smf.ols(f"tracker ~ activity + {COVARIATES}", d[d.tracker.notna()]).fit()
    return first.predict(d)


def calibrated_fit(d: pd.DataFrame):
    """The outcome regression with calibrated activity in place of the reported one."""
    return smf.ols(f"sleep ~ calibrated + {COVARIATES}", d.assign(calibrated=calibrate(d))).fit()


survey["calibrated"] = calibrate(survey)
second = calibrated_fit(survey)
rng = np.random.default_rng(3)
boot = [
    calibrated_fit(survey.iloc[rng.integers(0, len(survey), len(survey))]).params["calibrated"] * PER30 for _ in range(400)
]
oracle = smf.ols(f"sleep ~ activity_true + {COVARIATES}", full).fit()
complete = smf.ols(f"sleep ~ activity_true + health_problem + {COVARIATES}", full).fit()
first_stage = smf.ols(f"tracker ~ activity + {COVARIATES}", survey[survey.tracker.notna()]).fit()
measurement = pd.DataFrame(
    {
        "reported activity, as it is": [
            fits["The confounders in the survey"].params["activity"] * PER30,
            *(fits["The confounders in the survey"].conf_int().loc["activity"] * PER30),
        ],
        "calibrated with the tracker": [second.params["calibrated"] * PER30, *np.percentile(boot, [2.5, 97.5])],
        "true activity (simulator only)": [
            oracle.params["activity_true"] * PER30,
            *(oracle.conf_int().loc["activity_true"] * PER30),
        ],
        "true activity and health (simulator only)": [
            complete.params["activity_true"] * PER30,
            *(complete.conf_int().loc["activity_true"] * PER30),
        ],
    },
    index=["minutes of sleep per 30 minutes of activity", "low", "high"],
).T
display(measurement)
print(
    f"one more reported minute is {first_stage.params['activity']:.2f} true minutes, other things equal; naive interval width {np.ptp(second.conf_int().loc['calibrated']) * PER30:.1f}, bootstrap {np.ptp(np.percentile(boot, [2.5, 97.5])):.1f}"
)

noise_levels = [0, 4, 8, 11, 16, 24]
attenuation = pd.Series(
    {s: smf.ols(BASE, simulate(report_noise=s)).fit().params["activity"] * PER30 for s in noise_levels},
    name="slope on the reported value",
)
display(attenuation.to_frame().rename_axis("noise in the self-report (minutes, sd)"))

# %% [markdown]
# > **Insight.** One more minute on the form is 0.56 true minutes. Calibrated with the tracker subsample, the
# > estimate rises from 12.4 to 22.0 minutes (17.2 to 27.0), which is what the simulator gets with the true
# > activity: 21.9. The correction does its job. With no noise on the form the slope would be 24.3 per reported
# > minute; at the survey's noise it is 12.4; with twice that noise it would be 4.3.
#
# > **Insight.** The bootstrap interval is 9.8 minutes wide and the second regression's own interval 8.9. Leaving
# > the first step out of the interval understates the uncertainty by a tenth.
#
# > **Insight (the corrected estimate is further from the truth).** The planted effect is 14.4 minutes. The
# > uncorrected 12.4 is closer to it than the corrected 22.0, because two errors were cancelling: noise on the form
# > pulling the estimate down, and a health problem nobody asked about pushing it up. Removing one exposed the
# > other. With true activity and health in the model the simulator returns 14.6.

# %% [markdown]
# ## 5 · How strong would a hidden confounder have to be?
#
# No survey measures everything. For a linear model the bias from leaving out a confounder $Z$ depends on two
# numbers only (Cinelli and Hazlett, 2020): how much of the remaining variation in the outcome $Z$ explains,
# $R^2_{Y \sim Z \mid D, X}$, and how much of the remaining variation in the treatment, $R^2_{D \sim Z \mid X}$:
#
# $$|\text{bias}| = \text{se}(\hat\beta)\,\sqrt{\text{df}}\;
# \sqrt{\frac{R^2_{Y \sim Z \mid D,X}\; R^2_{D \sim Z \mid X}}{1 - R^2_{D \sim Z \mid X}}}$$
#
# The **robustness value** is the strength, equal on both sides, that would bring the estimate to zero:
# $RV = \tfrac12\big(\sqrt{f^4 + 4f^2} - f^2\big)$ with $f = |t| / \sqrt{\text{df}}$. A hidden confounder is then
# compared with one that is in the survey: stress. The simulation did plant one, a health problem, and the last
# rows reveal it.


# %%
def partial_r2(fit, term: str) -> float:
    """Share of the remaining variation that one term explains, from its t statistic."""
    return float(fit.tvalues[term] ** 2 / (fit.tvalues[term] ** 2 + fit.df_resid))


def robustness_value(fit, term: str, q: float = 1.0) -> float:
    """Strength of confounding, equal with treatment and outcome, that removes a share q of the estimate."""
    f = q * abs(fit.tvalues[term]) / np.sqrt(fit.df_resid)
    return float(0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2))


def confounder_bias(fit, term: str, r2_outcome: float, r2_treatment: float) -> float:
    """Size of the bias from an omitted confounder with these two partial R squared."""
    return float(fit.bse[term] * np.sqrt(fit.df_resid) * np.sqrt(r2_outcome * r2_treatment / (1 - r2_treatment)))


treatment_model = smf.ols(f"calibrated ~ {COVARIATES}", survey).fit()
stress_strength = (partial_r2(second, "stress"), partial_r2(treatment_model, "stress"))
with_health = smf.ols(
    f"sleep ~ calibrated + health_problem + {COVARIATES}", survey.assign(health_problem=full.health_problem)
).fit()
health_strength = (
    partial_r2(with_health, "health_problem"),
    partial_r2(
        smf.ols(f"calibrated ~ health_problem + {COVARIATES}", survey.assign(health_problem=full.health_problem)).fit(),
        "health_problem",
    ),
)
estimate = second.params["calibrated"] * PER30
known = survey.assign(health_problem=full.health_problem)  # the survey, had it asked about health
both_steps = smf.ols(
    f"sleep ~ calibrated + health_problem + {COVARIATES}",
    known.assign(
        calibrated=smf.ols(f"tracker ~ activity + health_problem + {COVARIATES}", known[known.tracker.notna()])
        .fit()
        .predict(known)
    ),
).fit()
MULTIPLES = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5]
sensitivity = pd.DataFrame(
    {
        "outcome R squared": [k * stress_strength[0] for k in MULTIPLES],
        "treatment R squared": [k * stress_strength[1] for k in MULTIPLES],
        "estimate after the confounder": [
            estimate - confounder_bias(second, "calibrated", k * stress_strength[0], k * stress_strength[1]) * PER30
            for k in MULTIPLES
        ],
    },
    index=pd.Index(MULTIPLES, name="hidden confounder, in multiples of stress"),
)
display(sensitivity)
revealed = pd.Series(
    {
        "estimate": estimate,
        "robustness value (to bring it to zero)": robustness_value(second, "calibrated"),
        "robustness value (to halve it)": robustness_value(second, "calibrated", 0.5),
        "stress: outcome R squared": stress_strength[0],
        "stress: treatment R squared": stress_strength[1],
        "health problem: outcome R squared": health_strength[0],
        "health problem: treatment R squared": health_strength[1],
        "bias the formula gives for the health problem": confounder_bias(second, "calibrated", *health_strength) * PER30,
        "estimate with the health problem in the model": with_health.params["calibrated"] * PER30,
        "estimate had the survey asked about health (both steps)": both_steps.params["calibrated"] * PER30,
        "planted effect": EFFECT * PER30,
    }
)
display(revealed.to_frame("value"))

# %% [markdown]
# > **Insight.** To bring the estimate to zero, a hidden confounder would have to explain 18% of what is left of
# > both activity and sleep, and 9% to halve it. Stress, the strongest variable in the survey, explains 5% of sleep
# > and 20% of activity. One more confounder like stress would leave 9.4 minutes. Two would reverse the sign.
#
# > **Insight (the reveal).** The planted health problem explains 8.4% of sleep and 6.6% of activity. The formula
# > puts its bias at 8.6 minutes, and that is exactly what putting it back in the regression removes. Had the
# > survey asked about health, and the calibration used it, the estimate would be 14.4: the planted effect.
#
# > **Decision.** Report 22 minutes as the reading if nothing is missing and 9 minutes if something like stress
# > is. The sign survives one such confounder and not two. Ask about health in the next survey.

# %% [markdown]
# ## 6 · What the programme is worth
#
# The programme: people who report under 40 minutes of activity a day are offered a plan that adds 15 minutes.
# Its value is the estimate times 15 minutes, with three readings: the chart, the adjusted and calibrated estimate,
# and that estimate after a hidden confounder as strong as stress. Next to it, what the survey says about the
# occupations themselves.

# %%
eligible = full[full.activity < 40]
ADDED = 15
per_minute = {
    "the chart": fits["Nothing"].params["activity"],
    "adjusted for the survey's confounders": fits["The confounders in the survey"].params["activity"],
    "adjusted and calibrated": second.params["calibrated"],
    "... after a confounder as strong as stress": sensitivity.loc[1, "estimate after the confounder"] / PER30,
    "truth": EFFECT,
}
programme = pd.DataFrame(
    {
        name: {
            "minutes of sleep gained per person": b * ADDED * 60,
            "people under six hours, before": (eligible.sleep < 6).mean(),
            "people under six hours, after": (eligible.sleep + b * ADDED < 6).mean(),
        }
        for name, b in per_minute.items()
    }
).T
display(programme)
occupation_gap = (
    (second.params.filter(like="occupation") * 60)
    .rename(lambda s: s.split("[T.")[1].rstrip("]"))
    .rename("minutes of sleep against an office worker, other things equal")
)
display(occupation_gap.to_frame())
short_by_job = survey[survey.sleep < 6].occupation.value_counts(normalize=True)
print(
    f"of the people who sleep under six hours, {short_by_job[['Nurse (shifts)', 'Construction']].sum():.0%} are nurses on shifts or construction workers"
)
print(
    f"{len(eligible):,} people are eligible ({len(eligible) / len(full):.0%}); {eligible.occupation.value_counts(normalize=True).round(2).to_dict()}"
)

# %% [markdown]
# > **Insight.** The programme reaches 764 people (32%), half of them office workers. Read from the chart, it
# > would cost each of them 9.6 minutes of sleep and would be cancelled. The adjusted and calibrated estimate says
# > 11.0 minutes gained and the cautious one 4.7. The truth is 7.2, and the share of them sleeping under six hours
# > falls from 8.8% to 6.9%.
#
# > **Insight.** Other things equal, a nurse on shifts sleeps 98 minutes less than an office worker and a
# > construction worker 126 minutes less. Those two occupations are 82% of the people who sleep under six hours
# > and 4% of the people the programme reaches.
#
# > **Decision.** Keep recommending exercise, and budget on 5 to 11 minutes of sleep per participant. Do not
# > present it as the answer to short sleep. For the people who sleep least the lever is the roster and the start
# > time, which no exercise plan moves. Keep the tracker subsample: without it the estimate is half its size.

# %% [markdown]
# ## 7 · The summary table behind the dashboard

# %%
band = lambda s, edges, labels: pd.cut(s, edges, right=False, labels=labels).astype(str)
cube = (
    survey.assign(
        activity_band=band(
            survey.activity, [0, 20, 40, 60, 80, 1000], ["Under 20", "20 to 39", "40 to 59", "60 to 79", "80 and over"]
        ),
        age_band=band(survey.age, [0, 30, 40, 50, 100], ["Under 30", "30 to 39", "40 to 49", "50 and over"]),
        stress_band=band(survey.stress, [0, 4, 6, 11], ["Low", "Medium", "High"]),
        under_six=(survey.sleep < 6).astype(int),
    )
    .groupby(["occupation", "activity_band", "age_band", "stress_band"], as_index=False)
    .agg(people=("person", "size"), sleep=("sleep", "sum"), activity=("activity", "sum"), under_six=("under_six", "sum"))
)
print(f"{len(cube):,} rows for {len(survey):,} people")

# %% [markdown]
# ## 8 · Tests


# %%
def test_the_planted_effect_is_what_the_simulator_delivers():
    # with the true activity and every cause in the model, the regression returns the planted total effect
    assert complete.params["activity_true"] == pytest.approx(EFFECT, abs=2.5 * complete.bse["activity_true"])
    assert smf.ols(f"sleep ~ activity_true + health_problem + tired + {COVARIATES}", full).fit().params[
        "activity_true"
    ] == pytest.approx(DIRECT, abs=0.0012)


def test_regression_calibration_undoes_attenuation():
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.normal(50, 15, n)
    d = pd.DataFrame(
        {
            "occupation": "a",
            "age": 0.0,
            "stress": rng.normal(5, 2, n),
            "screens": 0.0,
            "caffeine": 0.0,
            "activity": x + rng.normal(0, 15, n),
        }
    )
    d["sleep"] = 7 + 0.01 * x - 0.05 * d.stress + rng.normal(0, 0.3, n)
    d["tracker"] = np.where(np.arange(n) < 3000, x, np.nan)
    naive = smf.ols("sleep ~ activity + stress", d).fit().params["activity"]
    fixed = (
        smf.ols(
            "sleep ~ calibrated + stress",
            d.assign(calibrated=smf.ols("tracker ~ activity + stress", d[d.tracker.notna()]).fit().predict(d)),
        )
        .fit()
        .params["calibrated"]
    )
    assert naive == pytest.approx(0.005, abs=0.0005) and fixed == pytest.approx(0.01, abs=0.0006)


def test_the_bias_formula_is_an_identity():
    # the formula must give exactly the change in the estimate when the omitted variable is put back
    assert confounder_bias(second, "calibrated", *health_strength) == pytest.approx(
        abs(second.params["calibrated"] - with_health.params["calibrated"]), rel=1e-6
    )


def test_robustness_value_brings_the_estimate_to_zero():
    rv = robustness_value(second, "calibrated")
    assert confounder_bias(second, "calibrated", rv, rv) == pytest.approx(abs(second.params["calibrated"]), rel=1e-6)


def test_the_collider_depends_on_both_and_the_mediator_on_activity():
    collider = smf.ols("sleepy ~ activity_true + sleep", full).fit()
    assert collider.params["activity_true"] > 0.02 and collider.params["sleep"] < -1
    assert smf.ols("tired ~ activity_true", full).fit().params["activity_true"] == pytest.approx(TIRED_PER_MIN, abs=0.004)


def test_dashboard_table_adds_back():
    assert (
        cube.people.sum() == len(survey)
        and cube.sleep.sum() == pytest.approx(survey.sleep.sum())
        and cube.under_six.sum() == (survey.sleep < 6).sum()
    )


def test_claim_the_reversal():
    assert reversal.loc["everyone, one line", "high"] < -15 and reversal.loc["inside occupations", "low"] > 15
    assert (by_job.slope > 15).all()


def test_claim_adjustment_sets():
    a = adjustment["minutes of sleep per 30 minutes of activity"]
    assert a["The confounders in the survey"] == pytest.approx(12.4, abs=0.1)
    assert a["... and tiredness (a mediator)"] == pytest.approx(DIRECT * PER30, abs=0.3)
    assert a["... and daytime sleepiness (a collider)"] - a["The confounders in the survey"] > 2
    assert adjustment["R squared"].nlargest(2).index.tolist() == [
        "... and daytime sleepiness (a collider)",
        "... and tiredness (a mediator)",
    ]


def test_claim_calibration_matches_the_true_activity_and_overshoots_the_truth():
    m, truth = measurement["minutes of sleep per 30 minutes of activity"], EFFECT * PER30
    assert abs(m["calibrated with the tracker"] - m["true activity (simulator only)"]) < 1
    assert abs(m["reported activity, as it is"] - truth) < abs(m["calibrated with the tracker"] - truth)
    assert (
        measurement.loc["true activity and health (simulator only)", "low"]
        < truth
        < measurement.loc["true activity and health (simulator only)", "high"]
    )
    assert np.ptp(np.percentile(boot, [2.5, 97.5])) > 1.05 * np.ptp(second.conf_int().loc["calibrated"]) * PER30
    assert attenuation.is_monotonic_decreasing and attenuation[24] < 0.2 * attenuation[0]


def test_claim_sensitivity_and_the_reveal():
    rv = revealed["robustness value (to bring it to zero)"]
    assert rv == pytest.approx(0.18, abs=0.005) and max(health_strength) < rv
    assert (
        sensitivity.loc[1, "estimate after the confounder"] > 8 and sensitivity.loc[2, "estimate after the confounder"] < 0
    )
    assert both_steps.params["calibrated"] * PER30 == pytest.approx(EFFECT * PER30, abs=0.5)


def test_claim_the_programme_and_the_occupations():
    g = programme["minutes of sleep gained per person"]
    assert (
        g["the chart"] < -9 and g["... after a confounder as strong as stress"] < g["truth"] < g["adjusted and calibrated"]
    )
    assert occupation_gap["Nurse (shifts)"] < -90 and occupation_gap["Construction"] < -120
    assert short_by_job[["Nurse (shifts)", "Construction"]].sum() > 0.8
    assert eligible.occupation.isin(["Nurse (shifts)", "Construction"]).mean() < 0.05


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **One survey, one moment.** People who slept badly move less the next day. A cross-section cannot separate
#   that from activity improving sleep; a two-week diary with a tracker could.
# - **The effect is taken to be a straight line.** Real benefits flatten, and exercise late in the evening may
#   work the other way. Neither is in the simulation.
# - **The calibration assumes the tracker is right and the form's error has nothing to do with sleep.** A tired
#   person who overstates how much they moved breaks it.
# - **The sensitivity analysis compares a hidden confounder with stress informally**, by giving it stress's own
#   two partial $R^2$. It answers "how strong", never "is there one".
# - **The gaps between occupations are not effects of the roster.** People choose occupations. The gap says where
#   to look, and a change of roster would have to be tried to know what it gives.
# - **Simulated data.** The structure in section 1 is known because it was written down first. In a real survey
#   that table is the hardest part of the analysis, and it cannot be tested with the survey's own data.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
pick = survey.sample(900, random_state=3)
results = {
    "people": int(len(survey)),
    "tracker": int(survey.tracker.notna().sum()),
    "under_six": float((survey.sleep < 6).mean()),
    "by_occupation": records(
        survey.groupby("occupation", sort=False).agg(
            activity=("activity", "mean"), sleep=("sleep", "mean"), under_six=("sleep", lambda s: (s < 6).mean())
        ),
        "occupation",
    ),
    "reversal": records(reversal, "reading"),
    "by_job": records(by_job, "occupation"),
    "adjustment": records(adjustment, "model"),
    "measurement": records(measurement, "model"),
    "first_stage": float(first_stage.params["activity"]),
    "attenuation": [{"noise": int(k), "slope": float(v)} for k, v in attenuation.items()],
    "sensitivity": records(sensitivity, "multiple"),
    "revealed": revealed.to_dict(),
    "programme": records(programme, "reading"),
    "eligible": int(len(eligible)),
    "short_in_two_jobs": float(short_by_job[["Nurse (shifts)", "Construction"]].sum()),
    "interval_width": {
        "naive": float(np.ptp(second.conf_int().loc["calibrated"]) * PER30),
        "bootstrap": float(np.ptp(np.percentile(boot, [2.5, 97.5]))),
    },
    "eligible_mix": eligible.occupation.value_counts(normalize=True).to_dict(),
    "occupation_gap": occupation_gap.to_dict(),
    "planted": {"total": EFFECT * PER30, "direct": DIRECT * PER30},
    "explore": {c: pick[c].tolist() for c in ["activity", "sleep", "stress", "screens", "caffeine", "occupation"]},
    "cube": {c: cube[c].round(2).tolist() if cube[c].dtype.kind == "f" else cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da11_sleep.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | statsmodels {version('statsmodels')} | ran in {time.time() - T0:.0f} s"
)
