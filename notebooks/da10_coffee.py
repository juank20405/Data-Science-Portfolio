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
# # What makes a coffee score higher
#
# **Question.** A cooperative grades every lot it buys. Which things a farmer controls move the score, and where
# do they stop helping?
#
# **Why the obvious analysis fails.**
#
# - **"The score is the score."** It is three people tasting. Some graders are harsher than others, they sit at
#   different buying stations, and the price jumps at 85 points. Before asking what moves the score, the score
#   has to be measured.
# - **"Put every variable in one regression."** Sorting works by removing defects. With defects in the model,
#   sorting has nothing left to explain and looks useless.
# - **"Farms that pick riper cherries score higher, so that is what picking is worth."** Better farmers pick
#   riper, sort more and dry better, all at once. Comparing farms credits one habit with all of their skill.
#
# **Approach.**
#
# 1. Simulate two harvests: 240 farms, about 3,800 lots, each cupped by three of twelve graders, with a true
#    score that only the simulator sees.
# 2. Measure the measurement: each grader's severity and noise, and how much of a score is the coffee.
# 3. Score grading protocols on how often they put a lot on the wrong side of 85, and what that costs.
# 4. Estimate what each practice is worth, within farms and without the mediator, against the planted effects.
# 5. Price a point of score, including the jump at 85, and rank three training programmes by their return.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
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
# ## 1 · Farms, lots and graders
#
# The true score of a lot is
#
# $$s = \beta_0 + \beta_a \min(\text{altitude}, 1900) + k_f + \beta_r\,\text{ripe} - \beta_d\,\text{defects}
# - \beta_m (\text{moisture} - 11)^2 + \beta_p[\text{process}] + \varepsilon$$
#
# with $k_f$ the skill of the farm. Defects are not a choice. They are a count that falls with riper picking and
# with every extra sorting pass, and rises with natural processing. Skilled farms pick riper, sort more and dry
# closer to 11% moisture.
#
# A cupping is the true score plus the grader's severity plus the grader's noise, recorded to a quarter point.
# Each lot is cupped by two graders of its own buying station and one visitor. The official score is the mean of
# the three, and the price per pound rises 4.5% a point, with an 18% premium from 85 points up ("specialty").

# %%
N_FARMS, BREAK, LINE, PREMIUM = 240, 1900, 85.0, 0.18
BASE, ALT, RIPE, DEFECT, MOIST, LOT_SD = 82.2, 0.45, 6.0, 0.30, 0.55, 0.60
PROCESS = {"Washed": 0.0, "Natural": 0.7, "Honey": 0.3}
REGIONS = {
    "Sierra Alta": 1750,
    "Valle Verde": 1350,
    "Costa Norte": 1050,
    "Monte Azul": 1950,
    "Rio Claro": 1500,
    "Las Nubes": 1650,
}
STATIONS = {
    "North station": ["Sierra Alta", "Monte Azul"],
    "Central station": ["Valle Verde", "Rio Claro"],
    "Coast station": ["Costa Norte", "Las Nubes"],
}
STATION_OF = {r: s for s, rs in STATIONS.items() for r in rs}
GRADERS = [f"G{i:02d}" for i in range(1, 13)]  # four per station, in the order of STATIONS
STATION_LEAN = {"North station": -0.5, "Central station": 0.0, "Coast station": 0.4}  # the North tastes harshly
CUPS = 7  # three on record, four held back to try other grading protocols


def defect_rate(ripe, passes, natural) -> np.ndarray:
    """Expected defects in a sample of the lot."""
    return np.exp(1.45 - 0.45 * (np.asarray(passes) - 1) - 1.2 * (np.asarray(ripe) - 0.72) + 0.35 * np.asarray(natural))


def price_per_lb(score, noise=0.0) -> np.ndarray:
    """What the cooperative pays for a pound at a given official score."""
    score = np.asarray(score, dtype=float)
    return 2.10 * np.exp(0.045 * (score - 80)) * np.where(score >= LINE, 1 + PREMIUM, 1.0) * np.exp(noise)


def simulate(seed: int = 1010) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Farms, lots (with the true score), every cupping, and the planted grader effects."""
    rng = np.random.default_rng(seed)
    farms = pd.DataFrame({"farm": np.arange(N_FARMS), "region": rng.choice(list(REGIONS), N_FARMS)})
    farms["altitude"] = np.clip(farms.region.map(REGIONS) + rng.normal(0, 170, N_FARMS), 850, 2300).round(-1)
    farms["skill"] = rng.normal(0, 0.7, N_FARMS)
    farms["natural_share"] = np.clip(0.55 - (farms.altitude - 1000) / 2000 + rng.normal(0, 0.15, N_FARMS), 0.02, 0.9)
    lots = pd.concat(
        [farms.loc[farms.index.repeat(rng.poisson(6, N_FARMS) + 2)].assign(harvest=h) for h in (2024, 2025)],
        ignore_index=True,
    )
    n, skill = len(lots), lots.skill.to_numpy()
    lots.insert(0, "lot", np.arange(n))
    lots["ripe"] = np.clip(0.72 + 0.07 * skill + rng.normal(0, 0.08, n), 0.40, 0.98).round(2)
    lots["passes"] = 1 + rng.binomial(2, expit(0.2 + 0.9 * skill))
    natural = rng.random(n) < lots.natural_share
    lots["process"] = np.where(natural, "Natural", np.where(rng.random(n) < 0.7, "Washed", "Honey"))
    lots["defects"] = rng.poisson(defect_rate(lots.ripe, lots.passes, natural))
    lots["moisture"] = np.clip(rng.normal(11.4 - 0.2 * skill, 0.8), 9, 14).round(1)
    lots["lbs"] = np.exp(rng.normal(np.log(2800), 0.5, n)).round(-1)
    lots["true_score"] = (
        BASE
        + ALT * (np.minimum(lots.altitude, BREAK) - 1000) / 100
        + skill
        + RIPE * (lots.ripe - 0.72)
        - DEFECT * lots.defects
        - MOIST * (lots.moisture - 11) ** 2
        + lots.process.map(PROCESS)
        + rng.normal(0, LOT_SD, n)
    )
    lots["station"] = lots.region.map(STATION_OF)
    severity = pd.Series(np.repeat(list(STATION_LEAN.values()), 4) + rng.normal(0, 0.35, 12), GRADERS)
    severity -= severity.mean()
    noise = pd.Series(rng.uniform(0.6, 1.3, 12), GRADERS)
    home = {s: GRADERS[4 * i : 4 * i + 4] for i, s in enumerate(STATIONS)}
    order = []
    for station in lots.station:  # two of the home station, a visitor, then four more held back
        mine = list(rng.permutation(home[station]))
        others = list(rng.permutation([g for g in GRADERS if g not in home[station]]))
        order.append(mine[:2] + others[:1] + list(rng.permutation(mine[2:] + others[1:]))[: CUPS - 3])
    cup = pd.DataFrame(
        {
            "lot": np.repeat(lots.lot.to_numpy(), CUPS),
            "cupping": np.tile(np.arange(1, CUPS + 1), n),
            "grader": np.concatenate(order),
        }
    )
    raw = (
        np.repeat(lots.true_score.to_numpy(), CUPS)
        + cup.grader.map(severity).to_numpy()
        + rng.normal(0, cup.grader.map(noise).to_numpy())
    )
    cup["score"] = np.round(raw * 4) / 4
    lots["official"] = cup[cup.cupping <= 3].groupby("lot").score.mean().to_numpy()
    lots["price"] = price_per_lb(lots.official, rng.normal(0, 0.04, n)).round(3)
    return farms, lots, cup, {"severity": severity, "noise": noise}


farms, lots, all_cuppings, planted = simulate()
cuppings = all_cuppings[all_cuppings.cupping <= 3]  # what the cooperative has on record
hidden = lots[["lot", "true_score", "skill"]]
print(
    f"{len(farms)} farms, {len(lots):,} lots, {len(cuppings):,} cuppings on record, {(lots.official >= LINE).mean():.0%} of lots graded specialty"
)
display(lots.drop(columns=["skill", "natural_share", "true_score"]).sample(5, random_state=2))
display(cuppings.merge(lots[["lot", "region"]]).head(6))

# %% [markdown]
# ## 2 · Measuring the measurement
#
# A cupping of lot $l$ by grader $j$ is modelled as $y_{lj} = s_l + g_j + e_{lj}$, with
# $e_{lj} \sim N(0, \sigma_j^2)$.
#
# - **Severity** $g_j$ comes from lots that graders share. Inside a lot the coffee is the same, so any systematic
#   difference between two graders is theirs. Subtracting each lot's mean and regressing on grader indicators
#   gives $\hat g_j$, as long as visitors connect the stations.
# - **Noise** $\sigma_j^2$ comes from pairs. Once severity is removed, the squared difference between two graders
#   on the same lot has expectation $\sigma_j^2 + \sigma_k^2$, and a least-squares fit over all pairs separates
#   them (Grubbs' estimator).
# - **Reliability** is the share of the variance of a score that is the coffee:
#   $\sigma_s^2 / (\sigma_s^2 + \text{error variance})$.


# %%
def grader_severity(cup: pd.DataFrame) -> pd.Series:
    """Each grader's severity against the average grader, from within-lot comparisons."""
    y = cup.score - cup.groupby("lot").score.transform("mean")
    D = pd.get_dummies(cup.grader).astype(float)
    D = D - D.groupby(cup.lot).transform("mean")
    beta = np.linalg.lstsq(D.to_numpy(), y.to_numpy(), rcond=None)[0]
    return pd.Series(beta - beta.mean(), D.columns)


def grader_noise(cup: pd.DataFrame, severity: pd.Series) -> pd.Series:
    """Each grader's own standard deviation, from squared differences between pairs on the same lot."""
    wide = cup.assign(
        adjusted=cup.score - cup.grader.map(severity), g=cup.grader.map({g: i for i, g in enumerate(severity.index)})
    )
    a, g = (
        wide.pivot(index="lot", columns="cupping", values="adjusted").to_numpy(),
        wide.pivot(index="lot", columns="cupping", values="g").to_numpy(),
    )
    X, y = [], []
    for i, j in combinations(range(a.shape[1]), 2):
        rows = np.zeros((len(a), len(severity)))
        rows[np.arange(len(a)), g[:, i]] = 1
        rows[np.arange(len(a)), g[:, j]] = 1
        X.append(rows), y.append((a[:, i] - a[:, j]) ** 2)
    variance = np.linalg.lstsq(np.vstack(X), np.concatenate(y), rcond=None)[0]
    return pd.Series(np.sqrt(np.clip(variance, 1e-6, None)), severity.index)


severity = grader_severity(cuppings)
noise = grader_noise(cuppings, severity)
graders = pd.DataFrame(
    {
        "station": np.repeat(list(STATIONS), 4),
        "cuppings": cuppings.grader.value_counts().reindex(GRADERS),
        "severity, estimate": severity,
        "severity, planted": planted["severity"],
        "noise, estimate": noise,
        "noise, planted": planted["noise"],
    }
)
display(graders)

lots["corrected"] = (cuppings.score - cuppings.grader.map(severity)).groupby(cuppings.lot).mean().to_numpy()
var_noise, var_grader = float((noise**2).mean()), float(severity.var(ddof=0))
var_lot = float(lots.corrected.var() - var_noise / 3)
components = pd.Series({"the coffee (lot)": var_lot, "the grader's severity": var_grader, "the grader's noise": var_noise})
reliability = pd.DataFrame(
    {
        "predicted from the components": [
            var_lot / (var_lot + var_grader + var_noise),
            var_lot / (var_lot + (var_grader + var_noise) / 3),
            var_lot / (var_lot + var_noise / 3),
        ],
        "truth (squared correlation with the true score)": [
            np.corrcoef(all_cuppings[all_cuppings.cupping == 1].score, lots.true_score)[0, 1] ** 2,
            np.corrcoef(lots.official, lots.true_score)[0, 1] ** 2,
            np.corrcoef(lots.corrected, lots.true_score)[0, 1] ** 2,
        ],
    },
    index=["one cupping", "mean of three (the official score)", "mean of three, corrected for the grader"],
)
display(components.to_frame("variance").assign(share=lambda d: d.variance / d.variance.sum()))
display(reliability)

by_region = lots.groupby("region").agg(
    official=("official", "mean"), corrected=("corrected", "mean"), truth=("true_score", "mean"), lots=("lot", "size")
)
by_region["station"] = by_region.index.map(STATION_OF)
by_region["official minus truth"] = by_region.official - by_region.truth
by_region["corrected minus truth"] = by_region.corrected - by_region.truth
by_region["specialty, official"] = lots.groupby("region").apply(lambda d: (d.official >= LINE).mean())
by_region["specialty, truth"] = lots.groupby("region").apply(lambda d: (d.true_score >= LINE).mean())
display(by_region.sort_values("truth", ascending=False))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
colours = np.repeat(["C0", "C1", "C2"], 4)
ax[0].scatter(planted["severity"], severity, c=colours, s=45)
span = [planted["severity"].min() - 0.1, planted["severity"].max() + 0.1]
ax[0].plot(span, span, color=INK, lw=0.7, ls=":")
ax[0].set(title="Grader severity: estimate against planted", xlabel="Planted (points)", ylabel="Estimated (points)")
for station, colour in zip(STATIONS, ["C0", "C1", "C2"]):
    ax[0].scatter([], [], c=colour, label=station)
ax[0].legend(frameon=False, fontsize=8)
order = by_region.sort_values("truth").index
ax[1].barh(
    np.arange(6) + 0.2, by_region.loc[order, "official minus truth"], height=0.38, color="C1", label="Official score"
)
ax[1].barh(
    np.arange(6) - 0.2,
    by_region.loc[order, "corrected minus truth"],
    height=0.38,
    color="C0",
    label="Corrected for the grader",
)
ax[1].set_yticks(np.arange(6), order)
ax[1].axvline(0, color=INK, lw=0.6)
ax[1].set(title="Average score of a region, minus the truth", xlabel="Points")
ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** The twelve severities are recovered within 0.10 points and the noise within 0.08. All four graders
# > at the North station are harsh (−0.31 to −0.82) and three of the four at the Coast are lenient (+0.36 to
# > +0.94). The harshest and the most lenient grader are 1.8 points apart on the same coffee.
#
# > **Insight.** The score is mostly coffee: 79% of the variance of one cupping, 92% of the official mean of three
# > and 94% once the grader is corrected for. Those are predictions from the three variance components. Against the
# > true score the simulator shows 77%, 91% and 93%.
#
# > **Insight (reliable is not fair).** The official score puts the two regions that sell to the North station 0.27
# > and 0.30 points below the truth, and the two Coast regions 0.24 and 0.25 above it. Monte Azul has 58% specialty
# > lots and is graded at 51%. Corrected for the grader, every region is within 0.02 points of the truth.

# %% [markdown]
# ## 3 · The 85-point line
#
# A lot graded 85 or more earns the premium. A grading protocol is judged on how often it puts a lot on the wrong
# side of the line, and on the money that moves with the mistake. Seven cuppings were simulated for every lot;
# three are the record, and the other four let other protocols be tried. Severity and noise are always the ones
# estimated from the record.


# %%
wide_score = all_cuppings.pivot(index="lot", columns="cupping", values="score").to_numpy()
wide_grader = all_cuppings.pivot(index="lot", columns="cupping", values="grader")
wide_adjusted = wide_score - wide_grader.apply(lambda col: col.map(severity)).to_numpy()
wide_weight = 1 / wide_grader.apply(lambda col: col.map(noise)).to_numpy() ** 2
truth, lbs = lots.true_score.to_numpy(), lots.lbs.to_numpy()


def judge(grade: np.ndarray, cups_used, true: np.ndarray = truth, pounds: np.ndarray = lbs) -> dict:
    """How a way of grading does against the true score: errors at the line and the premium that moves with them."""
    up, down = (grade >= LINE) & (true < LINE), (grade < LINE) & (true >= LINE)
    premium = pounds * price_per_lb(np.minimum(true, LINE - 0.01)) * PREMIUM  # what the premium is worth on this lot
    near = np.abs(true - LINE) < 1
    return {
        "cuppings per lot": float(np.mean(cups_used)),
        "lots on the wrong side": float((up | down).mean()),
        "wrong side, lots within a point of the line": float((up | down)[near].mean()),
        "premium paid in error ($)": float(premium[up].sum()),
        "premium withheld in error ($)": float(premium[down].sum()),
        "typical error (points)": float(np.sqrt(np.mean((grade - true) ** 2))),
    }


three = wide_adjusted[:, :3].mean(axis=1)
close = np.abs(three - LINE) < 0.75
protocols = pd.DataFrame(
    {
        "One cupping": judge(wide_score[:, 0], 1),
        "Three, averaged (today)": judge(wide_score[:, :3].mean(axis=1), 3),
        "Three, corrected for the grader": judge(three, 3),
        "Three, corrected and weighted by precision": judge(
            (wide_adjusted[:, :3] * wide_weight[:, :3]).sum(axis=1) / wide_weight[:, :3].sum(axis=1), 3
        ),
        "Three, and two more within 0.75 of the line": judge(
            np.where(close, wide_adjusted[:, :5].mean(axis=1), three), np.where(close, 5, 3)
        ),
        "Five, corrected": judge(wide_adjusted[:, :5].mean(axis=1), 5),
    }
).T
display(
    protocols.style.format(
        {
            "lots on the wrong side": "{:.1%}",
            "wrong side, lots within a point of the line": "{:.1%}",
            "premium paid in error ($)": "{:,.0f}",
            "premium withheld in error ($)": "{:,.0f}",
            "cuppings per lot": "{:.2f}",
            "typical error (points)": "{:.2f}",
        }
    )
)
by_cups = pd.DataFrame({m: judge(wide_adjusted[:, :m].mean(axis=1), m) for m in range(1, CUPS + 1)}).T.rename_axis(
    "cuppings"
)
north = lots.station.eq("North station").to_numpy()
official_grade = wide_score[:, :3].mean(axis=1)
station_errors = pd.DataFrame(
    {
        s: {
            "truly specialty": (truth[m] >= LINE).mean(),
            "graded specialty, official": (official_grade[m] >= LINE).mean(),
            "graded specialty, corrected": (three[m] >= LINE).mean(),
            "premium withheld in error, official ($)": (lbs * price_per_lb(LINE - 0.01) * PREMIUM)[
                m & (official_grade < LINE) & (truth >= LINE)
            ].sum(),
            "premium paid in error, official ($)": (lbs * price_per_lb(LINE - 0.01) * PREMIUM)[
                m & (official_grade >= LINE) & (truth < LINE)
            ].sum(),
        }
        for s in STATIONS
        for m in [lots.station.eq(s).to_numpy()]
    }
).T
display(
    station_errors.style.format(
        {c: "{:.1%}" for c in station_errors.columns[:3]} | {c: "{:,.0f}" for c in station_errors.columns[3:]}
    )
)

# %% [markdown]
# > **Insight.** Today's protocol puts 7.8% of lots on the wrong side of 85, and a quarter of the lots within a
# > point of it. Over two harvests, \$216,000 of premium went to lots that had not earned it and \$224,000 was
# > withheld from lots that had, on sales of \$31 million.
#
# > **Insight.** Correcting for the grader costs nothing and takes the errors to 6.6%. It also ends a transfer
# > between stations. Under the official score the North's farmers lost \$159,000 of premium they had earned and
# > received \$53,000 they had not. At the Coast it was \$29,000 lost against \$93,000 received.
#
# > **Insight (an expectation that failed).** Weighting each grader by precision was expected to help again. It
# > lowers the typical error of a score from 0.58 to 0.55 points and does nothing at the line: 6.7% against 6.6%.
#
# > **Insight.** Two more cuppings for the lots within 0.75 of the line match five cuppings for every lot (5.9%
# > wrong) at 3.4 cuppings a lot. More tasting helps slowly: seven cuppings still leave 4.7% on the wrong side.
#
# > **Decision.** Correct every score for its grader, keep visitors rotating so the correction stays possible, and
# > re-cup the lots within 0.75 of the line.

# %% [markdown]
# ## 4 · What each practice is worth
#
# The outcome is the corrected score. Three models, each answering a slightly different question:
#
# - **Everything in.** Every recorded variable, defects included, lots treated as independent.
# - **Without the mediator.** Defects are dropped, because picking, sorting and processing work through them.
# - **Within farms.** A random intercept for the farm, plus each practice's farm average as a covariate
#   (Mundlak's device). The coefficient on the lot's own value then compares lots of the same farm:
#
# $$y_{lf} = \alpha + \beta_w\, x_{lf} + (\beta_b - \beta_w)\, \bar x_f + u_f + e_{lf}$$
#
# If $\beta_b \ne \beta_w$, farms that do more of $x$ differ in other ways too. Altitude belongs to the farm, so
# it is identified between farms only, with 240 farms and not 3,800 lots behind it. The truth for each practice is
# its total effect in the simulator, defects included.

# %%
lots["ripe10"] = lots.ripe * 10
lots["moist2"] = (lots.moisture - 11) ** 2
lots["natural"], lots["honey"] = (lots.process == "Natural").astype(float), (lots.process == "Honey").astype(float)
lots["pass2"], lots["pass3"] = (lots.passes == 2).astype(float), (lots.passes == 3).astype(float)
PRACTICES = ["ripe10", "pass2", "pass3", "moist2", "natural", "honey"]
for p in PRACTICES:
    lots[f"{p}_farm"] = lots.groupby("farm")[p].transform("mean")


def with_break(d: pd.DataFrame, at: float) -> pd.DataFrame:
    """Altitude split at a break: hundreds of metres below it and above it."""
    return d.assign(alt_low=np.minimum(d.altitude, at) / 100, alt_high=np.maximum(d.altitude - at, 0) / 100)


rhs = " + ".join(PRACTICES)
profile = pd.Series(
    {b: smf.ols(f"corrected ~ {rhs} + alt_low + alt_high", with_break(lots, b)).fit().ssr for b in range(1500, 2201, 50)}
)
BREAK_HAT = int(profile.idxmin())
lots = with_break(lots, BREAK_HAT)
everything = smf.ols(f"corrected ~ {rhs} + defects + alt_low + alt_high", lots).fit()
no_mediator = smf.ols(f"corrected ~ {rhs} + alt_low + alt_high", lots).fit(
    cov_type="cluster", cov_kwds={"groups": lots.farm}
)
within = smf.mixedlm(
    f"corrected ~ {rhs} + {' + '.join(p + '_farm' for p in PRACTICES)} + alt_low + alt_high + C(harvest)",
    lots,
    groups=lots.farm,
).fit()

one_pass = defect_rate(lots.ripe, 1, lots.natural)  # defects every lot would have with a single pass
true_effect = pd.Series(
    {
        "ripe10": RIPE / 10
        + DEFECT * float(np.mean(defect_rate(lots.ripe, lots.passes, lots.natural) * (1 - np.exp(-0.12)))),
        "pass2": DEFECT * float(np.mean(one_pass * (1 - np.exp(-0.45)))),
        "pass3": DEFECT * float(np.mean(one_pass * (1 - np.exp(-0.90)))),
        "moist2": -MOIST,
        "natural": PROCESS["Natural"]
        - DEFECT * float(np.mean(defect_rate(lots.ripe, lots.passes, 0) * (np.exp(0.35) - 1))),
        "honey": PROCESS["Honey"],
        "alt_low": ALT,
        "alt_high": 0.0,
    }
)
LABELS = {
    "ripe10": "10 more points of ripe cherries",
    "pass2": "two sorting passes against one",
    "pass3": "three sorting passes against one",
    "moist2": "drying one point away from 11% moisture",
    "natural": "natural against washed",
    "honey": "honey against washed",
    "alt_low": f"100 m of altitude, below {BREAK_HAT:,} m",
    "alt_high": f"100 m of altitude, above {BREAK_HAT:,} m",
}
effects = pd.DataFrame(
    {
        "everything in": everything.params[list(LABELS)],
        "se ": everything.bse[list(LABELS)],
        "without the mediator": no_mediator.params[list(LABELS)],
        "se  ": no_mediator.bse[list(LABELS)],
        "within farms": within.params[list(LABELS)],
        "se": within.bse[list(LABELS)],
        "truth": true_effect,
    }
)
effects["truth inside the within-farm interval"] = (effects.truth - effects["within farms"]).abs() < 1.96 * effects.se
display(effects.rename(index=LABELS))
between_gap = pd.DataFrame(
    {
        "between minus within": within.params[[p + "_farm" for p in PRACTICES]],
        "se": within.bse[[p + "_farm" for p in PRACTICES]],
    }
)
between_gap["z"] = between_gap["between minus within"] / between_gap.se
display(between_gap.rename(index={p + "_farm": LABELS[p] for p in PRACTICES}))
print(f"altitude stops helping at {BREAK_HAT:,} m (planted: {BREAK:,} m)")
print(
    f"standard error of altitude, lots treated as independent: {everything.bse['alt_low']:.3f}; with farms: {within.bse['alt_low']:.3f}"
)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
grid = np.linspace(9.2, 13.8, 60)
ax[0].plot(grid, within.params["moist2"] * (grid - 11) ** 2, color="C0", lw=2, label="Estimate, within farms")
ax[0].plot(grid, -MOIST * (grid - 11) ** 2, color=INK, lw=1, ls="--", label="Planted")
ax[0].set(title="Score against moisture after drying", xlabel="Moisture (%)", ylabel="Points, against 11%")
ax[0].legend(frameon=False)
bands = lots.groupby(pd.cut(lots.altitude, np.arange(800, 2400, 100)), observed=True).agg(
    altitude=("altitude", "mean"), score=("corrected", "mean"), n=("lot", "size")
)
ax[1].scatter(bands.altitude, bands.score, s=bands.n / 6, color="C0", alpha=0.7)
ax[1].axvline(BREAK_HAT, color=INK, lw=0.8, ls=":")
ax[1].set(title="Average corrected score by altitude", xlabel="Altitude (m)", ylabel="Points")
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight (the mediator).** With defects in the model, a second sorting pass is worth 0.26 points. Within farms
# > and without defects it is 0.60, and 0.53 was planted. Sorting works by removing defects, and holding defects
# > fixed asks what sorting does when it removes nothing. The same control makes natural processing look twice as
# > good as it is, 0.73 against a true 0.34, by hiding the defects it adds.
#
# > **Insight (the farm).** Across all lots, ten more points of ripe cherries are worth 1.01 points and a second
# > pass 0.81. Within farms they are worth 0.71 and 0.60, and 0.71 and 0.53 were planted. Farms that pick riper and
# > sort more score another 0.80 and 0.61 points higher for reasons that are neither ($z$ = 11 and 3).
#
# > **Insight (where things stop helping).** Altitude is worth 0.45 points per 100 m up to 1,900 m and nothing
# > detectable above it (0.06, standard error 0.04). The break is found where it was planted. A third sorting pass
# > adds 0.32 points to the second's 0.60. Drying costs 0.54 points at one point of moisture away from 11% and
# > 2.2 points at two, on either side.
#
# > **Insight.** All eight planted effects are inside the within-farm intervals. Treating lots as independent
# > gives altitude a standard error of 0.006; altitude belongs to the farm, and with farms in the model it is 0.009.

# %% [markdown]
# ## 5 · What a point is worth, and which programme pays
#
# The price is set on the official score, so the premium at 85 can be read directly: a line fitted to log price
# on each side of 85, within two points, and the gap between the two lines at 85.
#
# Three programmes the cooperative could fund for the 2025 lots that need them, each with a cost per pound:
# picking training (8 more points of ripe cherries where the share is under 75%), a second sorting pass where
# there is one, and drying to 11% where a lot is more than 0.8 points away. The gain on a lot is its pounds times
# the change in price when its score moves. A programme is valued three times: with the effects from "everything
# in", with the within-farm effects, and with the truth.

# %%
window = lots[(lots.official - LINE).abs() < 2].assign(
    above=lambda d: (d.official >= LINE).astype(float), x=lambda d: d.official - LINE
)
rd = smf.ols("np.log(price) ~ above + x + above:x", window).fit(cov_type="HC1")
print(
    f"premium at 85: {np.expm1(rd.params['above']):.1%} (95% interval {np.expm1(rd.conf_int().loc['above', 0]):.1%} to {np.expm1(rd.conf_int().loc['above', 1]):.1%}; planted {PREMIUM:.0%})"
)
print(
    f"a point below the line is worth {np.expm1(rd.params['x']):.1%}, above it {np.expm1(rd.params['x'] + rd.params['above:x']):.1%} (planted 4.6%)"
)


def price_hat(score) -> np.ndarray:
    """The estimated price schedule: one line each side of 85."""
    x = np.asarray(score, dtype=float) - LINE
    above = (x >= 0).astype(float)
    return np.exp(
        rd.params["Intercept"] + rd.params["above"] * above + rd.params["x"] * x + rd.params["above:x"] * above * x
    )


now = lots[lots.harvest == 2025]
rate_now = defect_rate(now.ripe, now.passes, now.natural)
PROGRAMMES = {
    "Picking training": {
        "who": now.ripe < 0.75,
        "cost": 0.04,
        "coef": ("ripe10", 0.8),
        "truth": RIPE * 0.08 + DEFECT * rate_now * (1 - np.exp(-1.2 * 0.08)),
    },
    "A second sorting pass": {
        "who": now.passes == 1,
        "cost": 0.06,
        "coef": ("pass2", 1.0),
        "truth": DEFECT * rate_now * (1 - np.exp(-0.45)),
    },
    "Drying to 11%": {
        "who": (now.moisture - 11).abs() > 0.8,
        "cost": 0.02,
        "coef": ("moist2", None),
        "truth": MOIST * now.moist2,
    },
}


def value(name: str, target_reach: bool = False) -> dict:
    """Cost and gain of a programme on the 2025 lots it applies to, under three sets of effects."""
    spec = PROGRAMMES[name]
    key, step = spec["coef"]
    dose = -now.moist2 if step is None else step
    moves = {
        "everything in": everything.params[key] * dose,
        "within farms": within.params[key] * dose,
        "truth": spec["truth"],
    }
    who = spec["who"]
    if target_reach:  # only lots the within-farm estimate would carry over the line
        who = who & (now.official < LINE) & (now.official + moves["within farms"] >= LINE)
    out = {
        "lots": int(who.sum()),
        "cost ($)": float((now.lbs * spec["cost"])[who].sum()),
        "points gained, truth": float(np.mean(np.broadcast_to(moves["truth"], len(now))[who])),
    }
    for label, move in moves.items():
        schedule = price_per_lb if label == "truth" else price_hat
        out[f"gain, {label} ($)"] = float((now.lbs * (schedule(now.official + move) - schedule(now.official)))[who].sum())
    out["return per dollar, truth"] = out["gain, truth ($)"] / out["cost ($)"]
    out["lots carried over the line, truth"] = int(
        ((now.official < LINE) & (now.official + moves["truth"] >= LINE))[who].sum()
    )
    return out


programmes = pd.DataFrame({name: value(name) for name in PROGRAMMES}).T
targeted = pd.DataFrame({name: value(name, target_reach=True) for name in PROGRAMMES}).T
money = {c: "{:,.0f}" for c in programmes.columns if "$" in c} | {
    "lots": "{:,.0f}",
    "lots carried over the line, truth": "{:,.0f}",
    "points gained, truth": "{:.2f}",
    "return per dollar, truth": "{:.2f}",
}
display(programmes.style.format(money))
display(targeted.style.format(money))

# %% [markdown]
# > **Insight.** The premium at the line is 18.3% (17.5% to 19.1%; 18% planted) and a point is worth 4.5%
# > elsewhere. A point that carries a lot across 85 is worth five ordinary points.
#
# > **Insight.** Per dollar spent, drying to 11% returns \$8.18, picking training \$2.60 and a second sorting pass
# > \$1.47. The within-farm effects value the three at \$360,000, \$367,000 and \$149,000. The true gains are
# > \$370,000, \$386,000 and \$131,000.
#
# > **Insight (the wrong model reverses a decision).** With everything in, the sorting pass is valued at \$57,000
# > against a cost of \$89,000 and would be cancelled. It returns \$1.47 for every dollar. The same model
# > overvalues picking training by 26%.
#
# > **Insight (the money is at the line).** In the picking programme, 84 of 1,175 lots produce \$152,000 of the
# > \$386,000. In the drying programme, 90 of 727 lots produce \$172,000 of the \$370,000. Aimed only at lots
# > within reach of 85, drying returns \$31 per dollar, picking \$14 and sorting \$7.
#
# > **Decision.** Fund drying first: moisture meters and a target of 11%. Run picking training and the second
# > sorting pass where a lot is within reach of 85, and for the rest only if the budget allows. Value practices
# > with the within-farm model, never with the model that includes defects.

# %% [markdown]
# ## 6 · The summary table behind the dashboard

# %%
lots["grade"] = pd.cut(
    lots.official, [0, 80, 82.5, LINE, 200], right=False, labels=["Under 80", "80 to 82.5", "82.5 to 85", "85 and over"]
).astype(str)
cube = (
    lots.assign(
        harvest=lots.harvest.astype(str),
        specialty=(lots.official >= LINE).astype(int),
        score_sum=lots.official,
        revenue=lots.lbs * lots.price,
    )
    .groupby(["harvest", "region", "station", "process", "grade"], as_index=False)
    .agg(
        lots=("lot", "size"),
        lbs=("lbs", "sum"),
        revenue=("revenue", "sum"),
        score_sum=("score_sum", "sum"),
        specialty=("specialty", "sum"),
        defects=("defects", "sum"),
    )
)
print(f"{len(cube):,} rows for {len(lots):,} lots")

# %% [markdown]
# ## 7 · Tests


# %%
def test_severity_is_recovered_exactly_without_noise():
    rng = np.random.default_rng(0)
    g = pd.Series([0.6, -0.2, -0.4, 0.3, -0.3], list("ABCDE"))
    rows = [(l, c + 1, j) for l in range(200) for c, j in enumerate(rng.choice(list("ABCDE"), 3, replace=False))]
    cup = pd.DataFrame(rows, columns=["lot", "cupping", "grader"])
    cup["score"] = 84 + cup.lot % 5 + cup.grader.map(g)
    assert np.allclose(grader_severity(cup), g - g.mean(), atol=1e-9)


def test_noise_is_recovered_on_a_large_panel():
    rng = np.random.default_rng(1)
    sd = pd.Series([0.5, 1.0, 1.5, 0.8], list("ABCD"))
    rows = [(l, c + 1, j) for l in range(6000) for c, j in enumerate(rng.choice(list("ABCD"), 3, replace=False))]
    cup = pd.DataFrame(rows, columns=["lot", "cupping", "grader"])
    cup["score"] = 84 + rng.normal(0, cup.grader.map(sd))
    assert np.allclose(grader_noise(cup, pd.Series(0.0, sd.index)), sd, atol=0.06)


def test_every_lot_has_two_home_graders_and_a_visitor():
    record = cuppings.merge(lots[["lot", "station"]]).assign(
        home=lambda d: d.grader.map({g: s for i, s in enumerate(STATIONS) for g in GRADERS[4 * i : 4 * i + 4]}) == d.station
    )
    assert (record.groupby("lot").home.sum() == 2).all() and (record.groupby("lot").grader.nunique() == 3).all()
    assert all_cuppings.groupby("lot").grader.nunique().eq(CUPS).all()


def test_price_schedule_jumps_only_at_the_line():
    assert price_per_lb(85.0) / price_per_lb(84.99) == pytest.approx(1 + PREMIUM, rel=1e-3)
    assert price_per_lb(84.0) / price_per_lb(83.0) == pytest.approx(np.exp(0.045))


def test_judge_on_a_hand_case():
    out = judge(np.array([85.2, 86.0, 84.0, 84.8]), 3, true=np.array([84.2, 86.0, 84.9, 85.1]), pounds=np.full(4, 1000.0))
    assert out["lots on the wrong side"] == pytest.approx(0.5) and out[
        "wrong side, lots within a point of the line"
    ] == pytest.approx(2 / 3)
    assert out["premium paid in error ($)"] == pytest.approx(1000 * price_per_lb(84.2) * PREMIUM)


def test_mundlak_coefficients_equal_the_fixed_effects_estimator():
    demeaned = lots[["corrected", *PRACTICES]] - lots.groupby("farm")[["corrected", *PRACTICES]].transform("mean")
    fe = np.linalg.lstsq(demeaned[PRACTICES].to_numpy(), demeaned.corrected.to_numpy(), rcond=None)[0]
    assert np.allclose(within.params[PRACTICES], fe, atol=0.03)


def test_dashboard_table_adds_back():
    assert cube.lots.sum() == len(lots) and cube.revenue.sum() == pytest.approx((lots.lbs * lots.price).sum())
    assert cube.score_sum.sum() / cube.lots.sum() == pytest.approx(lots.official.mean())


def test_claim_graders_are_recovered_and_stations_lean():
    assert (graders["severity, estimate"] - graders["severity, planted"]).abs().max() < 0.11
    assert (graders["noise, estimate"] - graders["noise, planted"]).abs().max() < 0.09
    assert (graders.loc[graders.station == "North station", "severity, estimate"] < -0.3).all()
    assert (graders.loc[graders.station == "Coast station", "severity, estimate"] > 0.35).sum() == 3
    assert severity.max() - severity.min() == pytest.approx(1.76, abs=0.02)


def test_claim_reliability_follows_from_the_components():
    assert np.allclose(reliability.iloc[:, 0], [0.79, 0.92, 0.94], atol=0.006)
    assert (reliability.iloc[:, 0] - reliability.iloc[:, 1]).abs().max() < 0.03


def test_claim_the_official_score_moves_regions_and_the_correction_does_not():
    north, coast = by_region[by_region.station == "North station"], by_region[by_region.station == "Coast station"]
    assert (north["official minus truth"] < -0.25).all() and (coast["official minus truth"] > 0.23).all()
    assert by_region["corrected minus truth"].abs().max() < 0.02
    assert by_region.loc["Monte Azul", "specialty, truth"] - by_region.loc["Monte Azul", "specialty, official"] > 0.06


def test_claim_grading_protocols():
    wrong = protocols["lots on the wrong side"]
    assert wrong["Three, averaged (today)"] == pytest.approx(0.078, abs=0.001) and wrong[
        "Three, corrected for the grader"
    ] == pytest.approx(0.066, abs=0.001)
    assert abs(wrong["Three, corrected and weighted by precision"] - wrong["Three, corrected for the grader"]) < 0.002
    assert wrong["Three, and two more within 0.75 of the line"] <= wrong["Five, corrected"] + 0.001
    assert (
        protocols.loc["Three, and two more within 0.75 of the line", "cuppings per lot"] < 3.5
        and by_cups.loc[7, "lots on the wrong side"] > 0.045
    )
    s = station_errors
    assert (
        s.loc["North station", "premium withheld in error, official ($)"]
        > 2.9 * s.loc["North station", "premium paid in error, official ($)"]
    )
    assert (
        s.loc["Coast station", "premium paid in error, official ($)"]
        > 3 * s.loc["Coast station", "premium withheld in error, official ($)"]
    )


def test_claim_within_farm_effects_contain_the_truth():
    assert effects["truth inside the within-farm interval"].all() and BREAK_HAT == BREAK
    assert within.bse["alt_low"] / everything.bse["alt_low"] == pytest.approx(1.5, abs=0.1)


def test_claim_the_mediator_and_the_farm():
    e = effects
    assert (
        e.loc["pass2", "everything in"] < 0.5 * e.loc["pass2", "truth"]
        and e.loc["natural", "everything in"] > 2 * e.loc["natural", "truth"]
    )
    assert e.loc["ripe10", "without the mediator"] > 1.4 * e.loc["ripe10", "truth"]
    assert between_gap.loc["ripe10_farm", "z"] > 10 and between_gap.loc["pass2_farm", "z"] > 3


def test_claim_the_premium_and_the_programmes():
    assert rd.conf_int().loc["above", 0] < np.log(1 + PREMIUM) < rd.conf_int().loc["above", 1]
    back = programmes["return per dollar, truth"]
    assert back["Drying to 11%"] > back["Picking training"] > back["A second sorting pass"] > 1
    sorting = programmes.loc["A second sorting pass"]
    assert sorting["gain, everything in ($)"] < sorting["cost ($)"] < sorting["gain, truth ($)"]
    assert (programmes["gain, within farms ($)"] / programmes["gain, truth ($)"] - 1).abs().max() < 0.16
    assert (targeted["return per dollar, truth"] > 2.5 * back).all()


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 8 · Limitations
#
# - **A grader's severity is one number.** A grader who is harsh on naturals and fair on washed coffees, or who
#   drifts through a harvest, is not captured. That needs a grader-by-process term and a calibration lot tasted
#   by everyone every week.
# - **Within a farm, practices are taken as good as random.** A farmer who gives the best plot the ripest picking
#   and the extra sorting pass would make both look better than they are.
# - **The programme costs are assumptions**, and so is the claim that training moves the ripe share by eight
#   points. The ranking is only as good as those two numbers.
# - **The price schedule is held fixed.** If many more lots cross 85, the buyer's premium may not stay at 18%.
# - **Aiming at lots near the line uses a score with error in it.** Some lots "within reach" are there by luck
#   and will fall back; the returns of the targeted programmes are upper bounds.
# - **Simulated data.** The true score, the planted grader effects and the true gains exist only because the
#   cooperative was generated. The method for a real one is the same; the check against the truth is not available.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
pick = lots.sample(700, random_state=2)
near = lots[(lots.true_score - LINE).abs() < 3].sample(600, random_state=3).index.to_numpy()
results = {
    "farms": int(len(farms)),
    "lots": int(len(lots)),
    "cuppings": int(len(cuppings)),
    "specialty": float((lots.official >= LINE).mean()),
    "specialty_true": float((lots.true_score >= LINE).mean()),
    "graders": records(graders, "grader"),
    "components": components.to_dict(),
    "reliability": records(reliability, "score"),
    "by_region": records(by_region, "region"),
    "protocols": records(protocols, "protocol"),
    "by_cups": records(by_cups, "cuppings"),
    "stations": records(station_errors, "station"),
    "effects": records(
        effects.rename(columns={"se ": "se_everything", "se  ": "se_no_mediator", "se": "se_within"}), "term"
    ),
    "labels": LABELS,
    "between_gap": records(between_gap, "term"),
    "break": BREAK_HAT,
    "revenue": float((lots.lbs * lots.price).sum()),
    "lbs": float(lots.lbs.sum()),
    "alt_se": {"independent": float(everything.bse["alt_low"]), "farms": float(within.bse["alt_low"])},
    "rd": {
        "premium": float(np.expm1(rd.params["above"])),
        "low": float(np.expm1(rd.conf_int().loc["above", 0])),
        "high": float(np.expm1(rd.conf_int().loc["above", 1])),
        "point": float(np.expm1(rd.params["x"])),
    },
    "programmes": records(programmes, "programme"),
    "targeted": records(targeted, "programme"),
    "explore": {
        c: pick[c].round(2).tolist() if pick[c].dtype.kind == "f" else pick[c].tolist()
        for c in ["altitude", "ripe", "passes", "defects", "moisture", "corrected", "process"]
    },
    "line": {
        "truth": truth[near].round(2).tolist(),
        "one": wide_score[near, 0].tolist(),
        "official": wide_score[near, :3].mean(axis=1).round(2).tolist(),
        "corrected": three[near].round(2).tolist(),
        "five": wide_adjusted[near, :5].mean(axis=1).round(2).tolist(),
        "seven": wide_adjusted[near, :7].mean(axis=1).round(2).tolist(),
    },
    "cube": {c: cube[c].round(2).tolist() if cube[c].dtype.kind == "f" else cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da10_coffee.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | statsmodels {version('statsmodels')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
