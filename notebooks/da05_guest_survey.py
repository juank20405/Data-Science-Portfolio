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
# # Guest survey: what moves the score
#
# **Question.** Thousands of guests rate their visit to a restaurant chain. Which part of the experience should
# be fixed first, and in which restaurants?
#
# **Why the obvious analysis fails.**
#
# - **"The score fell three points, something is wrong."** A Net Promoter Score is the difference of two
#   proportions, and it is far noisier than the percentages it is made of. Three points on a few hundred answers
#   is nothing.
# - **"These five restaurants are at the bottom of the league, send the regional manager."** With a hundred
#   answers per restaurant, most of a quarterly league table is luck. The bottom five improve next quarter
#   whether anyone visits them or not.
# - **"The people who answered are our guests."** Loyalty members answer three times as often and delivery
#   customers hardly at all. The score describes the respondents.
# - **"Food correlates most with the overall score, so invest in food."** Every aspect correlates with the
#   overall score, because a guest in a good mood rates everything higher. And some aspects only matter when
#   they go wrong: a long wait ruins a visit, a short one is not noticed. A correlation cannot see that.
#
# **Approach.**
#
# 1. Simulate every guest and the survey they may or may not answer, so that the truth about the whole guest
#    base and about each fix is known.
# 2. Put a standard error on the score.
# 3. Weight the answers back to the guests who visited (raking).
# 4. Shrink restaurant scores towards the chain and check that the shrunk score predicts the next quarter better.
# 5. Measure the importance of each aspect three ways and compare each with the truth.
# 6. Size feasible fixes in points of score, with intervals.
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
from scipy import stats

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
# ## 1 · Guests, and the ones who answer
#
# Forty restaurants, eight quarters. Every guest has an opinion on six aspects of the visit (1 to 5) and a
# likelihood to recommend (0 to 10); a minority answer the survey. The score that matters is
#
# $$\text{NPS} = 100 \times \bigl(\Pr[\text{score} \ge 9] - \Pr[\text{score} \le 6]\bigr)$$
#
# What is planted:
#
# | Planted | Detail |
# |---|---|
# | A good mood | Each guest has a personal leniency that lifts all six ratings and the overall score together. |
# | Aspects that work differently | Food, service and value move the score in proportion. A wait rated 1 or 2 costs 1.6 points and a wait rated 5 earns nothing. Cleanliness rated 1 or 2 costs 2.2 points and is rare. Atmosphere only matters when it is a 5. |
# | Waits getting longer | Wait ratings drift down through 2025. Delivery customers rate the wait 0.7 lower than everyone else. |
# | Restaurants that differ a little | Each restaurant has its own level on each aspect, mostly on wait and service. |
# | Answers that are not a sample | Loyalty members, 30% of guests, answer 2.8 times as often and are a little happier. Delivery customers answer a third as often as lunch guests. Given who they are, answering does not depend on the score. |

# %%
ASPECTS = ["Food", "Service", "Wait time", "Value", "Cleanliness", "Atmosphere"]
MEAN = dict(zip(ASPECTS, [4.1, 4.2, 3.7, 3.7, 4.4, 3.9]))
SPREAD = dict(zip(ASPECTS, [0.80, 0.80, 0.95, 0.85, 0.60, 0.85]))
BETWEEN_RESTAURANTS = dict(zip(ASPECTS, [0.15, 0.25, 0.35, 0.10, 0.20, 0.20]))
VISITS, VISIT_SHARE, VISIT_RESPONSE = (
    ["Dine-in lunch", "Dine-in dinner", "Takeaway", "Delivery"],
    [0.24, 0.34, 0.20, 0.22],
    [1.0, 1.2, 0.7, 0.35],
)
PARTIES, PARTY_SHARE = ["Solo", "Couple", "Family", "Group"], [0.20, 0.36, 0.28, 0.16]
QUARTERS = [f"{y} Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4)]
N_RESTAURANTS, LOYAL_SHARE = 40, 0.30


def recommend(r: pd.DataFrame, mood: np.ndarray, loyal: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Likelihood to recommend (0-10) from the six ratings: the simulator's rule for how a visit becomes a score."""
    latent = (
        7.9
        + 0.9 * (r["Food"] - 4)
        + 0.5 * (r["Service"] - 4)
        + 0.35 * (r["Value"] - 3.7)
        - 1.6 * (r["Wait time"] <= 2)
        - 0.3 * (r["Wait time"] == 3)
        - 2.2 * (r["Cleanliness"] <= 2)
        + 0.5 * (r["Atmosphere"] == 5)
        + 0.8 * mood
        + 0.3 * loyal
        + noise
    )
    return np.clip(np.rint(latent), 0, 10)


def make_guests(n: int = 420_000, seed: int = 505) -> tuple[pd.DataFrame, dict]:
    """Every guest visit with its ratings and whether the survey was answered, and the hidden parts of the simulation."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame(
        {
            "quarter": rng.integers(0, 8, n),
            "restaurant": rng.integers(0, N_RESTAURANTS, n),
            "visit": rng.choice(4, n, p=VISIT_SHARE),
            "party": rng.choice(4, n, p=PARTY_SHARE),
            "loyal": rng.random(n) < LOYAL_SHARE,
        }
    )
    mood = rng.normal(0, 0.45, n)
    level = {a: rng.normal(0, BETWEEN_RESTAURANTS[a], N_RESTAURANTS) for a in ASPECTS}
    for a in ASPECTS:
        x = MEAN[a] + level[a][g.restaurant] + mood + 0.15 * g.loyal + rng.normal(0, SPREAD[a], n)
        if a == "Wait time":
            x = x - 0.7 * (g.visit == 3) - 0.06 * np.clip(g.quarter - 3, 0, None)
        if a == "Value":
            x = x - 0.4 * (g.party == 2)
        g[a] = np.clip(np.rint(x), 1, 5).astype(int)
    noise = rng.normal(0, 1.2, n)
    g["score"] = recommend(g, mood, g.loyal.to_numpy(), noise).astype(int)
    answer = 0.062 * np.where(g.loyal, 2.8, 1.0) * np.array(VISIT_RESPONSE)[g.visit]
    g["answered"] = rng.random(n) < answer
    g["quarter"], g["visit"], g["party"] = (
        np.array(QUARTERS)[g.quarter],
        np.array(VISITS)[g.visit],
        np.array(PARTIES)[g.party],
    )
    return g, {"mood": mood, "noise": noise, "level": level}


def nps(score) -> float:
    """Net Promoter Score, in points."""
    score = np.asarray(score)
    return float(100 * ((score >= 9).mean() - (score <= 6).mean()))


guests, hidden = make_guests()
survey = guests[guests.answered].drop(columns="answered").reset_index(drop=True)
print(
    f"{len(guests):,} guest visits | {len(survey):,} survey answers ({len(survey) / len(guests):.1%}) | about {len(survey) / N_RESTAURANTS / 8:.0f} answers per restaurant and quarter"
)
print(
    f"NPS of the answers: {nps(survey.score):.1f} | NPS of all guests, known only to the simulator: {nps(guests.score):.1f}"
)
print(survey[ASPECTS + ["score"]].describe().loc[["mean", "std"]].round(2).to_string())

# %% [markdown]
# ## 2 · How sure is a score?
#
# Code each answer as $z = +1$ for a promoter (9 or 10), $-1$ for a detractor (0 to 6) and $0$ otherwise. The
# score is $100\,\bar z$, so its standard error is the standard error of a mean:
#
# $$\text{SE}(\text{NPS}) = 100 \sqrt{\frac{p + d - (p - d)^2}{n}}$$
#
# with $p$ and $d$ the shares of promoters and detractors. A percentage near 50% on the same $n$ has a
# standard error of $50/\sqrt n$; a Net Promoter Score has about one and a half times that.


# %%
def nps_se(score) -> float:
    """Standard error of a Net Promoter Score, in points."""
    score = np.asarray(score)
    p, d = (score >= 9).mean(), (score <= 6).mean()
    return float(100 * np.sqrt((p + d - (p - d) ** 2) / len(score)))


by_quarter = survey.groupby("quarter").score.agg(answers="size", nps=nps, se=nps_se)
by_quarter["low"], by_quarter["high"] = by_quarter.nps - 1.96 * by_quarter.se, by_quarter.nps + 1.96 * by_quarter.se
by_quarter["change"] = by_quarter.nps.diff()
by_quarter["change, in standard errors"] = by_quarter.change / np.sqrt(by_quarter.se**2 + by_quarter.se.shift() ** 2)
print(by_quarter.to_string(float_format=lambda v: f"{v:,.1f}"))
year = survey.groupby(survey.quarter.str[:4]).score.agg(nps=nps, se=nps_se)
fall = year.nps["2025"] - year.nps["2024"]
print(
    f"\n2024 {year.nps['2024']:.1f}, 2025 {year.nps['2025']:.1f}: a fall of {-fall:.1f} points, {abs(fall) / np.hypot(*year.se):.1f} standard errors"
)
cell = survey.groupby(["restaurant", "quarter"]).score.agg(answers="size", nps=nps, se=nps_se)
print(
    f"one restaurant, one quarter: {cell.answers.mean():.0f} answers, standard error {cell.se.mean():.1f} points, so a 95% interval of plus or minus {1.96 * cell.se.mean():.0f}"
)
print(
    f"answers needed to see a 5-point change between two quarters with 80% power: {2 * (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) ** 2 * (by_quarter.se.mean() ** 2 * by_quarter.answers.mean()) / 25:,.0f} per quarter"
)

# %% [markdown]
# > **Insight.** A quarter's score, on 4,300 answers, carries a standard error of 1.2 points. No quarter-to-quarter
# > move in two years is larger than 1.5 standard errors, including the 2.4-point drop that would have made a
# > headline. The fall from 2024 to 2025, 2.2 points on a year of answers each, is 2.6 standard errors: that one
# > is real, and section 6 finds its cause.
# >
# > **Insight.** One restaurant in one quarter has 109 answers and an interval of plus or minus 15 points. To see a
# > 5-point change between two quarters four times out of five takes about 3,800 answers a quarter, which is the
# > whole chain.
# >
# > **Decision.** The chain's score is reported with its interval and compared year on year. Quarterly movements
# > of a point or two are not discussed.

# %% [markdown]
# ## 3 · Weighting the answers back to the guests
#
# The till knows who visited: the mix of visit types and the share of loyalty members. The survey has a different
# mix. **Raking** finds one weight per answer so that the weighted survey matches the till on each of those
# margins in turn, repeating until both hold at once:
#
# $$w_i \leftarrow w_i \times \frac{\text{target share of } i\text{'s group}}{\text{weighted share of } i\text{'s group}} \quad \text{for each margin, until nothing moves.}$$
#
# Weights cost precision. The effective number of answers is $(\sum w)^2 / \sum w^2$.


# %%
def rake(frame: pd.DataFrame, targets: dict[str, pd.Series], tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """Weights (mean 1) that make the weighted shares of each column in `targets` equal to its target shares."""
    w = np.ones(len(frame))
    for _ in range(max_iter):
        biggest = 0.0
        for col, target in targets.items():
            share = pd.Series(w).groupby(frame[col].to_numpy()).sum() / w.sum()
            factor = (target / share).reindex(frame[col]).to_numpy()
            biggest = max(biggest, float(np.abs(factor - 1).max()))
            w = w * factor
        if biggest < tol:
            break
    return w / w.mean()


def weighted_nps(score, w) -> tuple[float, float]:
    """Weighted Net Promoter Score and its standard error (linearisation)."""
    z = np.where(np.asarray(score) >= 9, 1.0, np.where(np.asarray(score) <= 6, -1.0, 0.0))
    w = np.asarray(w, float)
    est = np.sum(w * z) / w.sum()
    return float(100 * est), float(100 * np.sqrt(np.sum(w**2 * (z - est) ** 2)) / w.sum())


TILL = {"visit": guests.visit.value_counts(normalize=True), "loyal": guests.loyal.value_counts(normalize=True)}
survey["weight"] = rake(survey, TILL)
mix = pd.DataFrame(
    {
        "guests (till)": pd.concat([TILL["visit"].reindex(VISITS), pd.Series({"Loyalty member": TILL["loyal"][True]})]),
        "survey answers": pd.concat(
            [survey.visit.value_counts(normalize=True).reindex(VISITS), pd.Series({"Loyalty member": survey.loyal.mean()})]
        ),
        "NPS of the answers": pd.concat(
            [
                survey.groupby("visit").score.apply(nps).reindex(VISITS),
                pd.Series({"Loyalty member": nps(survey.score[survey.loyal])}),
            ]
        ),
    }
)
print(mix.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 1 else f"{v:,.1f}"))
raw, raw_se = nps(survey.score), nps_se(survey.score)
adj, adj_se = weighted_nps(survey.score, survey.weight)
n_eff = survey.weight.sum() ** 2 / (survey.weight**2).sum()
print(
    f"\nunweighted {raw:.1f} (SE {raw_se:.2f}) | raked {adj:.1f} (SE {adj_se:.2f}) | all guests, simulator {nps(guests.score):.1f}"
)
print(
    f"weights from {survey.weight.min():.2f} to {survey.weight.max():.2f}; {len(survey):,} answers are worth {n_eff:,.0f} ({n_eff / len(survey):.0%})"
)
visit_w = pd.DataFrame(
    {
        "unweighted": survey.groupby("visit").score.apply(nps),
        "raked": survey.groupby("visit").apply(lambda f: weighted_nps(f.score, f.weight)[0]),
        "all guests (simulator)": guests.groupby("visit").score.apply(nps),
    }
).reindex(VISITS)
print()
print(visit_w.to_string(float_format=lambda v: f"{v:,.1f}"))

# %% [markdown]
# > **Insight.** The survey says 19.4. The guests say 12.8. Loyalty members are 30% of guests and 54% of answers,
# > and score 29; delivery customers are 22% of guests and 9% of answers, and score 9. Raking to the till's two
# > margins gives 12.6, with a standard error of 0.5, on the truth.
# >
# > **Insight.** The correction has a price: 34,771 answers weigh as much as 22,845 once delivery answers count
# > nearly four times and members less than half. It is the right trade. An unweighted score is precise about
# > the wrong population.
# >
# > **Insight.** Raking works here because, given who a guest is, answering does not depend on the score. That is an
# > assumption about this simulator, checked in a test, and not a property of surveys. When unhappy guests answer
# > more often for their own sake, no weighting on the till's variables removes it.
# >
# > **Decision.** The published score is the raked one, with the till's mix refreshed every quarter. Delivery gets
# > its own survey invitation in the app: 3,145 answers in two years is thin for the segment with the worst score.

# %% [markdown]
# ## 4 · Restaurants: a league table made of luck
#
# A restaurant's score in a quarter is its true level plus sampling noise. If the true levels differ with
# variance $\tau^2$ and the noise has variance $\text{SE}^2$, the best guess of the true level is not the score
# it got but a weighted average of that score and the chain's:
#
# $$\hat\theta_j = \bar y + B\,(y_j - \bar y), \qquad B = \frac{\hat\tau^2}{\hat\tau^2 + \text{SE}_j^2}$$
#
# $\hat\tau^2$ is the variance of the observed scores minus the average noise variance. The claim is checked the
# only way that counts: does the shrunk score of one quarter predict the next quarter's score better than the
# raw one?

# %%
league = cell.nps.unstack("quarter")[QUARTERS]
noise_var = (cell.se**2).unstack("quarter")[QUARTERS]
chain = league.mean()
tau2 = max(float((league.var(ddof=1) - noise_var.mean()).mean()), 0.0)
B = tau2 / (tau2 + noise_var)
shrunk = chain + B * (league - chain)
true_level = guests.groupby("restaurant").score.apply(nps)
print(
    f"spread of restaurant scores in a quarter: SD {np.sqrt(league.var(ddof=1).mean()):.1f} points | sampling noise: SD {np.sqrt(noise_var.mean().mean()):.1f} | true spread between restaurants: SD {np.sqrt(tau2):.1f} (simulator: {true_level.std(ddof=1):.1f})"
)
print(
    f"shrinkage factor: {B.mean().mean():.2f}, so {1 - B.mean().mean():.0%} of a restaurant's distance from the chain average is expected to be noise"
)

rows = []
for a, b in zip(QUARTERS[:-1], QUARTERS[1:]):
    bottom = league[a].nsmallest(5).index
    rows.append(
        {
            "quarter": a,
            "rank correlation with next quarter": stats.spearmanr(league[a], league[b]).statistic,
            "bottom five, this quarter": league.loc[bottom, a].mean() - chain[a],
            "same five, next quarter": league.loc[bottom, b].mean() - chain[b],
            "bottom five that are truly in the bottom ten": np.isin(bottom, true_level.nsmallest(10).index).mean(),
            "error of the raw score": np.sqrt(((league[a] - chain[a] + chain[b] - league[b]) ** 2).mean()),
            "error of the shrunk score": np.sqrt(((shrunk[a] - chain[a] + chain[b] - league[b]) ** 2).mean()),
        }
    )
luck = pd.DataFrame(rows).set_index("quarter")
print()
print(luck.to_string(float_format=lambda v: f"{v:,.2f}"))
pooled = survey.groupby("restaurant").score.agg(answers="size", nps=nps, se=nps_se)
pooled["shrunk"] = pooled.nps.mean() + tau2 / (tau2 + pooled.se**2) * (pooled.nps - pooled.nps.mean())
pooled["truth"] = true_level
pooled["flag"] = np.where(
    pooled.nps + 3 * pooled.se < pooled.nps.mean(),
    "below",
    np.where(pooled.nps - 3 * pooled.se > pooled.nps.mean(), "above", ""),
)
print(
    f"\nall eight quarters pooled: {pooled.answers.mean():.0f} answers a restaurant, standard error {pooled.se.mean():.1f}; correlation with the truth {np.corrcoef(pooled.nps, pooled.truth)[0, 1]:.2f} (one quarter alone: {np.mean([np.corrcoef(league[q], true_level)[0, 1] for q in QUARTERS]):.2f})"
)
print(
    f"restaurants more than three standard errors from the chain average: {int((pooled.flag == 'below').sum())} below, {int((pooled.flag == 'above').sum())} above"
)

fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
axes[0].scatter(league[QUARTERS[-2]], league[QUARTERS[-1]], s=16, color="C0")
lims = [league.min().min() - 2, league.max().max() + 2]
axes[0].plot(lims, lims, ":", color=INK, lw=1)
axes[0].set(
    title="The same 40 restaurants, two quarters running", xlabel=f"NPS, {QUARTERS[-2]}", ylabel=f"NPS, {QUARTERS[-1]}"
)
order = pooled.truth.sort_values().index
axes[1].errorbar(
    np.arange(N_RESTAURANTS),
    pooled.nps[order] - pooled.nps.mean(),
    yerr=1.96 * pooled.se[order],
    fmt="o",
    ms=3,
    color="C0",
    lw=0.8,
    label="eight quarters pooled, 95% interval",
)
axes[1].plot(
    np.arange(N_RESTAURANTS), pooled.truth[order] - pooled.truth.mean(), color="C1", lw=1.6, label="true level (simulator)"
)
axes[1].set(title="Restaurants ordered by their true level", xlabel="Restaurant", ylabel="NPS against the chain average")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** In a quarter, restaurant scores spread with a standard deviation of 10.4 points, of which 7.5 is
# > sampling noise and 7.2 is real. About half of any restaurant's distance from the chain average is luck. The
# > ranking of one quarter correlates between 0.35 and 0.56 with the ranking of the next.
# >
# > **Insight.** The bottom five restaurants of a quarter sit 17 points below the chain on average. The same five,
# > a quarter later and with nothing done, sit 7.5 below. A regional manager who visits them will see an
# > "improvement" of nine points and believe the visit caused it.
# >
# > **Insight.** Shrinking each score halfway to the chain average predicts the next quarter better than the raw
# > score in all seven quarter pairs: a typical error of 9.4 points against 10.9. Pooling eight quarters does
# > more: 869 answers a restaurant, a standard error of 2.6, a correlation of 0.91 with the true level against
# > 0.66 for a single quarter, and 15 restaurants more than three standard errors from the average.
# >
# > **Decision.** No quarterly league table. Restaurants are reviewed on eight pooled quarters with the
# > three-standard-error rule: six get an operations review and nine are asked what they do differently.

# %% [markdown]
# ## 5 · What drives the score: three methods against the truth
#
# The simulator can do what no survey can: replay every guest's visit with one thing changed. The reference for
# each aspect is the gain in NPS, over all guests, if **half of its ratings of 1 or 2 became a 4**. That is the
# kind of change an operations team can deliver, and it is what "importance" should mean when the question is
# what to fix.
#
# Three ways of estimating importance from the survey alone:
#
# 1. **Correlation** of each rating with the overall score: the usual key-driver chart.
# 2. **Regression** of the score on all six ratings at once, coefficients per standard deviation.
# 3. **Penalty and reward**: for each aspect, what a rating of 1 or 2 costs and what a 5 earns, against a 4, with
#    the other aspects held fixed. The fix is then sized directly: the share of low ratings, times half, times
#    the penalty, in points of NPS.


# %%
def replay(aspect: str, share: float, seed: int = 9) -> float:
    """NPS over all guests if `share` of the ratings of 1 or 2 on `aspect` had been a 4 (same guests, same luck)."""
    r = guests[ASPECTS].copy()
    low = (r[aspect] <= 2).to_numpy()
    fixed = low & (np.random.default_rng(seed).random(len(r)) < share)
    r.loc[fixed, aspect] = 4
    return nps(recommend(r, hidden["mood"], guests.loyal.to_numpy(), hidden["noise"]))


base_all = nps(guests.score)
truth = pd.Series({a: replay(a, 0.5) - base_all for a in ASPECTS})
w = survey.weight.to_numpy()
z = np.where(survey.score >= 9, 1.0, np.where(survey.score <= 6, -1.0, 0.0))
X6 = survey[ASPECTS].to_numpy(float)


def wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares coefficients."""
    Xw = X * w[:, None]
    return np.linalg.solve(X.T @ Xw, Xw.T @ y)


def design(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Intercept, then for each aspect a column for a rating of 1-2, of 3 and of 5 (a 4 is the reference), then who the guest is."""
    cols, names = [np.ones(len(frame))], ["intercept"]
    for a in ASPECTS:
        for label, hit in (("low", frame[a] <= 2), ("middle", frame[a] == 3), ("top", frame[a] == 5)):
            cols.append(hit.to_numpy(float))
            names.append(f"{a}: {label}")
    for v in VISITS[1:]:
        cols.append((frame.visit == v).to_numpy(float))
        names.append(v)
    cols.append(frame.loyal.to_numpy(float))
    names.append("loyal")
    return np.column_stack(cols), names


D, NAMES = design(survey)


def penalty_reward(index: np.ndarray | None = None) -> pd.DataFrame:
    """Points of NPS that a low rating costs and a top rating earns, per aspect, and the size of the half-fix."""
    i = np.arange(len(survey)) if index is None else index
    beta = pd.Series(wls(D[i], 100 * z[i], w[i]), index=NAMES)
    low_share = pd.Series({a: np.average(X6[i][:, k] <= 2, weights=w[i]) for k, a in enumerate(ASPECTS)})
    out = pd.DataFrame(
        {
            "penalty of a 1 or 2": [beta[f"{a}: low"] for a in ASPECTS],
            "reward of a 5": [beta[f"{a}: top"] for a in ASPECTS],
            "share rated 1 or 2": low_share.to_numpy(),
        },
        index=ASPECTS,
    )
    out["gain from the half-fix"] = -0.5 * out["share rated 1 or 2"] * out["penalty of a 1 or 2"]
    return out


pr = penalty_reward()
corr = pd.Series({a: np.corrcoef(survey[a], survey.score)[0, 1] for a in ASPECTS})
Z = (X6 - np.average(X6, axis=0, weights=w)) / X6.std(axis=0)
beta_std = pd.Series(wls(np.column_stack([np.ones(len(Z)), Z]), survey.score.to_numpy(float), w)[1:], index=ASPECTS)
importance = pd.DataFrame(
    {
        "correlation": corr,
        "regression (per SD)": beta_std,
        "penalty of a 1 or 2": pr["penalty of a 1 or 2"],
        "reward of a 5": pr["reward of a 5"],
        "share rated 1 or 2": pr["share rated 1 or 2"],
        "half-fix, estimated": pr["gain from the half-fix"],
        "half-fix, truth": truth,
    }
)
print(importance.to_string(float_format=lambda v: f"{v:,.2f}"))
ranks = (
    importance[["correlation", "regression (per SD)", "half-fix, estimated", "half-fix, truth"]]
    .rank(ascending=False)
    .astype(int)
)
print("\nrank, 1 = most important:")
print(ranks.to_string())
agreement = pd.Series(
    {
        c: stats.spearmanr(importance[c], truth).statistic
        for c in ("correlation", "regression (per SD)", "half-fix, estimated")
    }
)
print("\nrank agreement with the truth: " + ", ".join(f"{k} {v:.2f}" for k, v in agreement.items()))
print(
    f"correlation between the six ratings themselves: {np.corrcoef(X6.T)[np.triu_indices(6, 1)].mean():.2f} on average (the good mood)"
)

# %% [markdown]
# > **Insight.** The key-driver chart and the regression agree: food first, wait time second. The truth, the gain
# > from halving each aspect's bad ratings, puts wait time first by a factor of five over food (5.5 points
# > against 1.0) and value second. Food is rated 1 or 2 by 4% of guests; the wait by 20%.
# >
# > **Insight.** The aspects do not work alike, and a correlation cannot show it. A wait rated 1 or 2 costs 64
# > points of NPS against a 4; a wait rated 5 earns one point. Atmosphere is the reverse: a low rating costs 8 and
# > a 5 earns 20. Food works both ways, minus 65 and plus 34.
# >
# > **Insight (what the method gets wrong).** Penalty and reward ranks the fixes almost exactly as the truth does
# > (rank agreement 0.94, against 0.66 for correlation and for regression) and overstates every size: 6.3 points
# > for wait against a true 5.5, 1.8 against 1.5 for value, 1.3 against 1.0 for food. Guests in a bad mood rate
# > the wait low and the visit low, and the model books both to the wait. It also finds 0.3 points in fixing
# > atmosphere, where there are none.

# %% [markdown]
# ## 6 · What to fix first, in points of score
#
# The same half-fix, with an interval from 300 bootstrap resamples of the survey, set against the truth. And one
# level down: where the low wait ratings are.

# %%
rng = np.random.default_rng(6)
boot = np.array(
    [penalty_reward(rng.integers(0, len(survey), len(survey)))["gain from the half-fix"].to_numpy() for _ in range(300)]
)
fixes = pd.DataFrame(
    {
        "estimate": pr["gain from the half-fix"],
        "low": np.percentile(boot, 2.5, axis=0),
        "high": np.percentile(boot, 97.5, axis=0),
        "truth": truth,
        "share rated 1 or 2": pr["share rated 1 or 2"],
    }
).sort_values("estimate", ascending=False)
fixes["truth inside the interval"] = (fixes.truth >= fixes.low) & (fixes.truth <= fixes.high)
print(fixes.to_string(float_format=lambda v: f"{v:,.2f}"))

SHARES = np.arange(0, 1.01, 0.1)
curve_est = pd.DataFrame(
    {a: -SHARES * pr.loc[a, "share rated 1 or 2"] * pr.loc[a, "penalty of a 1 or 2"] for a in ASPECTS}, index=SHARES
)
curve_true = pd.DataFrame({a: [replay(a, s) - base_all for s in SHARES] for a in ("Wait time", "Food")}, index=SHARES)

wait_low = survey.assign(low=survey["Wait time"] <= 2)
where = pd.DataFrame(
    {
        "answers": wait_low.groupby("visit").size(),
        "wait rated 1 or 2": wait_low.groupby("visit").apply(lambda f: np.average(f.low, weights=f.weight)),
        "NPS": wait_low.groupby("visit").apply(lambda f: weighted_nps(f.score, f.weight)[0]),
    }
).reindex(VISITS)
where["share of all low wait ratings"] = (
    wait_low[wait_low.low].groupby("visit").weight.sum() / wait_low[wait_low.low].weight.sum()
).reindex(VISITS)
print()
print(where.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 1 else f"{v:,.1f}"))
trend = wait_low.groupby("quarter").apply(
    lambda f: pd.Series(
        {"wait rated 1 or 2": np.average(f.low, weights=f.weight), "NPS, raked": weighted_nps(f.score, f.weight)[0]}
    )
)
print()
print(trend.T.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 1 else f"{v:,.1f}"))
by_rest = wait_low.groupby("restaurant").low.mean()
print(
    f"\nrestaurants: share of low wait ratings from {by_rest.min():.0%} to {by_rest.max():.0%}; the ten worst hold {wait_low[wait_low.restaurant.isin(by_rest.nlargest(10).index)].low.sum() / wait_low.low.sum():.0%} of all low wait ratings"
)

# %% [markdown]
# > **Insight.** The bootstrap interval for the wait fix is 6.0 to 6.5 and the truth is 5.5. For four of the six
# > aspects the truth lies outside the interval. The interval measures how much the estimate would move with
# > another sample of guests, and says nothing about the bias a good mood puts in every sample. The sizes are
# > upper bounds; the order is reliable.
# >
# > **Insight.** The bad waits have an address. Delivery customers rate the wait 1 or 2 in 35% of answers against
# > 15% for everyone else: 22% of guests, 39% of the bad waits and a score of 3 against 15. Over two years the
# > share of bad waits rose from 17% to 24%, which is the fall in the score. And ten restaurants hold 43% of them.
# >
# > **Decision.** Fix the wait first, where it is: the delivery process, and the ten restaurants. Run it as a
# > trial, five of the ten restaurants first, so that the effect is measured against the other five and not read
# > off a model that is known to overstate it by about 15%.
# >
# > **Decision.** Nothing on food on the strength of the key-driver chart. And atmosphere is a different kind of
# > project: it earns from 5s, not from removing 1s, so it belongs with the brand team and not on the
# > operations list.

# %% [markdown]
# ## 7 · The dashboard's data
#
# The page's live dashboard reads the answers grouped by quarter, visit type, party and loyalty, with raked
# weights already applied, so that the score it shows is the score of the guests and not of the respondents.

# %%
CUBE_SQL = """
SELECT quarter, visit, party, CASE WHEN loyal THEN 'Member' ELSE 'Not a member' END AS loyalty,
       count(*)                                                AS answers,
       sum(weight)                                             AS guests,
       sum(weight) FILTER (WHERE score >= 9)                   AS promoters,
       sum(weight) FILTER (WHERE score <= 6)                   AS detractors,
       sum(weight) FILTER (WHERE "Wait time" <= 2)             AS low_wait,
       sum(weight * "Food")                                    AS food,
       sum(weight * "Service")                                 AS service,
       sum(weight * "Wait time")                               AS wait,
       sum(weight * "Value")                                   AS value
FROM survey GROUP BY ALL ORDER BY ALL
"""
cube = duckdb.sql(CUBE_SQL).df().fillna(0.0)
print(f"{len(cube):,} rows for {len(survey):,} answers")

# %% [markdown]
# ## 8 · Tests


# %%
def test_nps_and_its_standard_error():
    s = np.array([10, 9, 9, 8, 7, 6, 3, 0, 10, 5])
    assert nps(s) == pytest.approx(0.0) and nps([10, 10, 0]) == pytest.approx(100 / 3)
    rng = np.random.default_rng(0)
    pop = rng.choice(11, 200_000, p=np.array([2, 1, 1, 2, 3, 5, 8, 14, 22, 22, 20]) / 100)
    draws = [nps(rng.choice(pop, 400)) for _ in range(3000)]
    assert nps_se(rng.choice(pop, 400)) == pytest.approx(np.std(draws), rel=0.08)
    assert nps_se(pop[:400]) > 1.3 * 100 * np.sqrt(0.25 / 400)  # noisier than a percentage on the same answers


def test_raking_hits_every_margin_and_equals_post_stratification_with_one_margin():
    for col, target in TILL.items():
        got = survey.groupby(col).weight.sum() / survey.weight.sum()
        assert np.allclose(got.reindex(target.index), target, atol=1e-8)
    one = rake(survey, {"visit": TILL["visit"]})
    expected = (TILL["visit"] / survey.visit.value_counts(normalize=True)).reindex(survey.visit).to_numpy()
    assert np.allclose(one, expected / expected.mean()) and survey.weight.mean() == pytest.approx(1)


def test_weighted_nps_with_equal_weights_is_the_plain_one():
    est, se = weighted_nps(survey.score, np.ones(len(survey)))
    assert est == pytest.approx(nps(survey.score)) and se == pytest.approx(nps_se(survey.score), rel=1e-3)


def test_answering_depends_on_who_the_guest_is_and_not_on_the_score():
    g = guests.assign(z=np.where(guests.score >= 9, 1, np.where(guests.score <= 6, -1, 0)))
    gap = g.groupby(["visit", "loyal", "answered"]).z.mean().unstack("answered")
    assert (gap[True] - gap[False]).abs().max() < 0.06  # within a group, respondents score like non-respondents


def test_shrinkage_factor_and_limits():
    assert 0 < B.min().min() and B.max().max() < 1 and ((shrunk - chain).abs() <= (league - chain).abs() + 1e-9).all().all()
    assert np.allclose(shrunk.mean(), chain, atol=1.0)


def test_replay_with_nothing_changed_is_the_original_score():
    assert replay("Wait time", 0.0) == pytest.approx(base_all) and np.array_equal(
        recommend(guests[ASPECTS], hidden["mood"], guests.loyal.to_numpy(), hidden["noise"]).astype(int),
        guests.score.to_numpy(),
    )
    assert replay("Wait time", 1.0) > replay("Wait time", 0.5) > base_all


def test_weighted_least_squares_matches_statsmodels():
    import statsmodels.api as sm

    ref = sm.WLS(100 * z, D, weights=w).fit()
    assert np.allclose(wls(D, 100 * z, w), ref.params, atol=1e-8)


def test_design_has_a_four_as_the_reference():
    row = survey.iloc[[0]].copy()
    row[ASPECTS] = 4
    d, names = design(row)
    assert d[0, 1 : 1 + 3 * len(ASPECTS)].sum() == 0 and len(names) == d.shape[1] == 1 + 18 + 3 + 1


def test_cube_reproduces_the_raked_score():
    assert 100 * (cube.promoters.sum() - cube.detractors.sum()) / cube.guests.sum() == pytest.approx(
        adj
    ) and cube.answers.sum() == len(survey)


# The tests below pin the claims made in the text.


def test_claim_the_survey_flatters_and_raking_recovers_the_guests():
    assert raw - nps(guests.score) > 4 and abs(adj - nps(guests.score)) < 2 * adj_se and 0.5 < n_eff / len(survey) < 0.8
    assert (
        mix.loc["Loyalty member", "survey answers"] > 1.5 * mix.loc["Loyalty member", "guests (till)"]
        and mix.loc["Delivery", "survey answers"] < 0.5 * mix.loc["Delivery", "guests (till)"]
    )


def test_claim_quarterly_moves_are_noise_and_the_yearly_fall_is_not():
    assert by_quarter["change, in standard errors"].abs().max() < 2 and abs(fall) / np.hypot(*year.se) > 2
    assert 12 < 1.96 * cell.se.mean() < 18


def test_claim_the_league_table_is_half_luck_and_shrinkage_predicts_better():
    assert 0.35 < B.mean().mean() < 0.65 and luck["rank correlation with next quarter"].max() < 0.7
    assert luck["same five, next quarter"].mean() / luck["bottom five, this quarter"].mean() < 0.6
    assert (luck["error of the shrunk score"] < luck["error of the raw score"]).all()
    assert np.corrcoef(pooled.nps, pooled.truth)[0, 1] > 0.85 and 10 <= (pooled.flag != "").sum() <= 20


def test_claim_correlation_says_food_and_the_truth_says_wait():
    assert (
        ranks.loc["Food", "correlation"] == 1
        and ranks.loc["Food", "regression (per SD)"] == 1
        and ranks.loc["Wait time", "half-fix, truth"] == 1
    )
    assert truth["Wait time"] > 4 * truth["Food"] and agreement["half-fix, estimated"] > 0.9 > agreement["correlation"]


def test_claim_aspects_work_differently():
    assert abs(pr.loc["Wait time", "reward of a 5"]) < 0.1 * abs(pr.loc["Wait time", "penalty of a 1 or 2"])
    assert pr.loc["Atmosphere", "reward of a 5"] > 2 * abs(pr.loc["Atmosphere", "penalty of a 1 or 2"])


def test_claim_the_sizes_are_overstated_and_the_interval_misses_the_truth():
    for a in ("Wait time", "Value", "Food"):
        assert 1.05 < fixes.loc[a, "estimate"] / fixes.loc[a, "truth"] < 1.35, a
    assert not fixes.loc["Wait time", "truth inside the interval"] and (~fixes["truth inside the interval"]).sum() >= 3


def test_claim_the_bad_waits_have_an_address():
    assert where.loc["Delivery", "share of all low wait ratings"] > 0.35 and mix.loc["Delivery", "guests (till)"] < 0.25
    assert trend["wait rated 1 or 2"].iloc[-1] - trend["wait rated 1 or 2"].iloc[0] > 0.04
    assert wait_low[wait_low.restaurant.isin(by_rest.nlargest(10).index)].low.sum() / wait_low.low.sum() > 0.35


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **The truth exists only because the guests are simulated.** With real answers there is no replay; the
#   comparison of methods is the reason to simulate, and the 15% overstatement is a property of this simulator's
#   good-mood effect, not a constant to carry to another survey.
# - **Raking fixes who answered, not why.** It assumes that within a visit type and a loyalty status, respondents
#   score like everyone else. A follow-up of non-respondents is the only check.
# - **Two margins.** The till also knows the daypart, the party size and the restaurant. Raking on more margins
#   corrects more and costs more effective answers; with small cells the weights need trimming.
# - **Penalty and reward treats ratings as causes.** A guest who waited long may rate the food lower too. The
#   model holds the other ratings fixed, which removes that path and with it part of the true effect of a wait.
#   Here the mood bias is larger and the net is an overstatement.
# - **Restaurants are assumed stable.** Pooling eight quarters is right if a restaurant's level does not change.
#   A new manager or a refit breaks that, and a shorter window with shrinkage is the compromise.
# - **A score is not revenue.** Nothing here links a point of NPS to visits or spend. That link, from the
#   loyalty data, is what turns "5 points" into a budget.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
order = true_level.sort_values().index
results = {
    "guests": int(len(guests)),
    "answers": int(len(survey)),
    "per_cell": float(cell.answers.mean()),
    "nps": {
        "answers": raw,
        "answers_se": raw_se,
        "raked": adj,
        "raked_se": adj_se,
        "all_guests": nps(guests.score),
        "effective": float(n_eff),
    },
    "by_quarter": records(by_quarter, "quarter"),
    "year": {
        "2024": float(year.nps["2024"]),
        "2025": float(year.nps["2025"]),
        "fall_in_se": float(abs(fall) / np.hypot(*year.se)),
    },
    "cell_interval": float(1.96 * cell.se.mean()),
    "mix": records(mix, "group"),
    "by_visit": records(visit_w, "visit"),
    "league": {
        "quarters": QUARTERS,
        "raw": {q: league.loc[order, q].tolist() for q in QUARTERS},
        "shrunk": {q: shrunk.loc[order, q].tolist() for q in QUARTERS},
        "se": {q: np.sqrt(noise_var.loc[order, q]).tolist() for q in QUARTERS},
        "truth": true_level[order].tolist(),
    },
    "spread": {
        "observed": float(np.sqrt(league.var(ddof=1).mean())),
        "noise": float(np.sqrt(noise_var.mean().mean())),
        "true": float(np.sqrt(tau2)),
        "shrink": float(B.mean().mean()),
    },
    "luck": records(luck, "quarter"),
    "pooled": {
        "answers": float(pooled.answers.mean()),
        "se": float(pooled.se.mean()),
        "corr": float(np.corrcoef(pooled.nps, pooled.truth)[0, 1]),
        "corr_one_quarter": float(np.mean([np.corrcoef(league[q], true_level)[0, 1] for q in QUARTERS])),
        "below": int((pooled.flag == "below").sum()),
        "above": int((pooled.flag == "above").sum()),
    },
    "importance": records(importance, "aspect"),
    "ranks": records(ranks, "aspect"),
    "agreement": agreement.to_dict(),
    "fixes": records(fixes, "aspect"),
    "shares": SHARES.tolist(),
    "curve_estimated": {a: curve_est[a].tolist() for a in ASPECTS},
    "curve_truth": {a: curve_true[a].tolist() for a in curve_true},
    "where": records(where, "visit"),
    "trend": records(trend, "quarter"),
    "ten_worst": float(wait_low[wait_low.restaurant.isin(by_rest.nlargest(10).index)].low.sum() / wait_low.low.sum()),
    "cube": {c: cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da05_guest_survey.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | duckdb {version('duckdb')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
