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
# # Sixteen years of a video game market
#
# **Question.** Who wins a hit-driven market, how long does a console stay relevant, and do regions buy the same
# games?
#
# **Why the obvious analysis fails.**
#
# - **"Rank publishers by average units per game."** A few titles carry the market, so a year's average is one or
#   two hits and a lot of luck. The ranking has to be made on a scale where a hit does not outvote forty titles.
# - **"Sequels sell more than new titles, so make sequels."** Only hits get sequels. Next to its own original, the
#   typical sequel sells less. Both statements are true, and neither says which originals deserve a sequel.
# - **"The new console has sold this much, so its lifetime will be..."** A curve fitted to a console's first years
#   has not seen the peak and can put it anywhere.
# - **"This publisher does not sell in Asia."** It makes shooters, and shooters do not sell in Asia.
#
# **Approach.**
#
# 1. Simulate a catalogue of 4,800 titles over sixteen years: ten publishers, six consoles, seven genres, three
#    regions, with franchises whose appeal persists and luck that does not.
# 2. Measure concentration, test what kind of tail the sales have, and ask what a ranking of publishers is worth.
# 3. Separate the franchise from the luck, and turn it into a rule for which originals get a sequel.
# 4. Fit a life-cycle curve to each console and forecast the ones still in mid-life, three ways, with a backtest.
# 5. Model regional tastes with genre held fixed, and see which publishers still stand out.
#
# All data is simulated: fictional publishers and consoles. Nothing here comes from an employer or a client.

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
from scipy import optimize, stats
from statsmodels.stats.multitest import multipletests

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
# ## 1 · A catalogue with franchises
#
# Units sold by a title, in millions, are generated on the log scale:
#
# $$\log u_i = \mu + s_{p(i)} + g_{k(i)} + \gamma \log a_{c(i),t} + \beta\,[\text{sequel}] + \delta^{n_i} f_i +
# \varepsilon_i, \qquad f_i \sim N(0, \sigma_f^2), \quad \varepsilon_i \sim N(0, \sigma_\varepsilon^2)$$
#
# with $s_p$ the publisher's skill, $g_k$ the genre, $a_{c,t}$ how strongly console $c$ is selling in year $t$,
# $f_i$ the appeal of the franchise and $\varepsilon_i$ the luck of one release. A sequel (generation $n_i \ge 1$)
# inherits the franchise appeal, slightly faded, gets new luck, and pays a price $\beta < 0$ for not being new. Publishers make a sequel, two or three years
# later, of 70% of the titles that sold at least 0.8 million.
#
# A console's sales over its life follow a Bass curve. With $p$ the pull on first buyers and $q$ the pull of
# existing owners on the rest, the share of lifetime sales made by $t$ years after launch is
#
# $$F(t) = \frac{1 - e^{-(p+q)t}}{1 + \frac{q}{p}\, e^{-(p+q)t}}$$

# %%
YEARS, PER_YEAR = np.arange(2010, 2026), 300
PUBLISHERS = [
    "Aurora Forge",
    "Blue Lantern",
    "Cobalt Fox",
    "Driftwood",
    "Ember Lake",
    "Fable Works",
    "Giant Leap",
    "Hollow Tree",
    "Iron Kite",
    "Juniper",
]
GENRES = ["Action", "Shooter", "Sports", "RPG", "Racing", "Puzzle", "Simulation"]
REGIONS = ["North America", "Europe", "Asia"]
CONSOLES = pd.DataFrame(
    {
        "launch": [2008, 2011, 2013, 2016, 2019, 2021],
        "size": [1.0, 0.8, 1.2, 1.1, 0.9, 1.3],
        "q": [0.85, 0.95, 0.90, 1.00, 0.88, 0.93],
    },
    index=["Orion", "Vega", "Pulse", "Orion 2", "Vega X", "Pulse Pro"],
)
P_BASS, MU, SKILL_SD, SIGMA_F, SIGMA_E = 0.02, -1.35, 0.25, 0.80, 1.00
SEQUEL_EFFECT, DECAY, GAMMA, HIT = -0.25, 0.90, 0.40, 0.8
SEQUEL_CHANCE = 0.45  # in each of two years: 70% of hits get a sequel
GENRE_SHARE = np.array([0.24, 0.16, 0.14, 0.16, 0.08, 0.12, 0.10])
GENRE_EFFECT = np.array([0.15, 0.25, 0.10, 0.05, -0.10, -0.30, -0.20])
TASTE = {"RPG": [0.8, 0.8, 1.9], "Shooter": [1.5, 1.0, 0.4], "Sports": [0.9, 1.5, 0.5], "Puzzle": [0.8, 0.9, 1.5]}
HOME = {"Juniper": [1.0, 1.0, 1.5]}  # the one publisher with a real regional edge
SPECIALISTS = {"Cobalt Fox": "Shooter", "Ember Lake": "Sports", "Juniper": "RPG", "Hollow Tree": "Puzzle"}


def bass_cdf(t, p: float, q: float) -> np.ndarray:
    """Share of a console's lifetime sales made by t years after launch."""
    e = np.exp(-(p + q) * np.maximum(np.asarray(t, dtype=float), 0.0))
    return (1 - e) / (1 + q / p * e)


def bass_year(age, p: float, q: float) -> np.ndarray:
    """Share of lifetime sales made in the year that starts `age` years after launch (zero before launch)."""
    age = np.asarray(age, dtype=float)
    return np.where(age >= 0, bass_cdf(age + 1, p, q) - bass_cdf(age, p, q), 0.0)


def simulate(seed: int = 808) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The catalogue, the hidden franchise appeal of every title, and the planted publisher effects."""
    rng = np.random.default_rng(seed)
    skill, base, trend = rng.normal(0, SKILL_SD, 10), rng.dirichlet(np.ones(10) * 3), rng.normal(0, 0.9, 10)
    mix = np.vstack([rng.dirichlet(GENRE_SHARE * 14) for _ in PUBLISHERS])
    for name, genre in SPECIALISTS.items():
        row = 0.6 * mix[PUBLISHERS.index(name)]
        row[GENRES.index(genre)] += 0.4
        mix[PUBLISHERS.index(name)] = row
    rows, hidden, made = [], [], set()
    for year in YEARS:
        pull = (CONSOLES["size"] * bass_year(year - CONSOLES.launch, P_BASS, CONSOLES.q)).to_numpy()
        slots = []
        for i, r in enumerate(rows):  # sequels first: hits of two or three years ago that have none yet
            if year - r[1] in (2, 3) and r[9] >= HIT and i not in made and rng.random() < SEQUEL_CHANCE:
                made.add(i)
                slots.append((r[2], r[4], hidden[i], r[6] + 1, i))
        weights = base * np.exp(trend * (year - 2017) / 8)
        for _ in range(PER_YEAR - len(slots)):
            pub = rng.choice(10, p=weights / weights.sum())
            slots.append((PUBLISHERS[pub], GENRES[rng.choice(7, p=mix[pub])], rng.normal(0, SIGMA_F), 0, -1))
        for pub, genre, appeal, generation, parent in slots:
            c = rng.choice(len(CONSOLES), p=pull**0.6 / (pull**0.6).sum())
            log_units = (
                MU
                + skill[PUBLISHERS.index(pub)]
                + GENRE_EFFECT[GENRES.index(genre)]
                + GAMMA * np.log(pull[c] / 0.2)
                + SEQUEL_EFFECT * (generation > 0)
                + DECAY**generation * appeal
                + rng.normal(0, SIGMA_E)
            )
            w = (
                np.array([0.42, 0.33, 0.25])
                * TASTE.get(genre, [1, 1, 1])
                * HOME.get(pub, [1, 1, 1])
                * np.exp(rng.normal(0, 0.25, 3))
            )
            units = float(np.exp(log_units))
            rows.append(
                (
                    len(rows),
                    year,
                    pub,
                    CONSOLES.index[c],
                    genre,
                    "Sequel" if generation else "New",
                    generation,
                    parent,
                    pull[c],
                    units,
                    *(units * w / w.sum()),
                )
            )
            hidden.append(appeal)
    cols = ["title", "year", "publisher", "console", "genre", "kind", "generation", "parent", "pull", "units", *REGIONS]
    games = pd.DataFrame(rows, columns=cols)
    return (
        games,
        pd.DataFrame({"title": games.title, "appeal": hidden}),
        {"skill": pd.Series(skill, PUBLISHERS), "mix": pd.DataFrame(mix, PUBLISHERS, GENRES)},
    )


games, hidden, planted = simulate()
games["age"] = games.year - games.console.map(CONSOLES.launch)
print(f"{len(games):,} titles, {games.units.sum():,.0f} million units, {(games.kind == 'Sequel').mean():.0%} sequels")
display(games.drop(columns=["pull"]).sample(6, random_state=3).sort_values("year").round(2))
display(
    games.groupby("publisher")
    .agg(
        titles=("title", "size"),
        units=("units", "sum"),
        average=("units", "mean"),
        median=("units", "median"),
        sequels=("generation", lambda g: (g > 0).mean()),
    )
    .assign(share=lambda d: d.units / d.units.sum())
    .sort_values("units", ascending=False)
)

# %% [markdown]
# ## 2 · A market of hits
#
# Three questions. How concentrated are sales? What kind of tail do they have, since a power law and a lognormal
# make very different promises about the next record? And what is a ranking of publishers by average units worth
# from one year to the next?
#
# For the tail, both models are fitted by maximum likelihood to the titles above the 90th percentile $x_m$. The
# power law has density $\frac{\alpha - 1}{x_m}\left(\frac{x}{x_m}\right)^{-\alpha}$, with
# $\hat\alpha = 1 + n / \sum_i \log(x_i / x_m)$. The lognormal is truncated at $x_m$. Vuong's statistic compares
# them: $z = \sqrt{n}\,\bar d / s_d$, with $d_i$ the difference in log-likelihood on title $i$.


# %%
def top_share(units: np.ndarray, top: float) -> float:
    """Share of all units sold by the best-selling `top` fraction of titles."""
    ordered = np.sort(units)[::-1]
    return ordered[: max(int(round(top * len(ordered))), 1)].sum() / ordered.sum()


def gini(units: np.ndarray) -> float:
    """Gini coefficient: 0 if every title sells the same, 1 if one title sells everything."""
    x, n = np.sort(units), len(units)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def fit_tails(units: np.ndarray, quantile: float = 0.90) -> dict:
    """Power law and truncated lognormal above a quantile, by maximum likelihood, with Vuong's test."""
    xm = np.quantile(units, quantile)
    x = units[units >= xm]
    alpha = 1 + len(x) / np.log(x / xm).sum()
    ll_power = np.log((alpha - 1) / xm) - alpha * np.log(x / xm)

    def ll_lognormal(theta):
        m, s = theta[0], np.exp(theta[1])
        return stats.norm.logpdf(np.log(x), m, s) - np.log(x) - stats.norm.logsf(np.log(xm), m, s)

    best = optimize.minimize(lambda th: -ll_lognormal(th).sum(), [np.log(xm) - 1, 0.0], method="Nelder-Mead")
    d = ll_lognormal(best.x) - ll_power
    z = np.sqrt(len(x)) * d.mean() / d.std(ddof=1)
    return {
        "xm": xm,
        "n": len(x),
        "alpha": alpha,
        "m": best.x[0],
        "s": np.exp(best.x[1]),
        "z": z,
        "p": 2 * stats.norm.sf(abs(z)),
    }


def largest_title(tail: dict, draws: int = 4000, seed: int = 0) -> pd.DataFrame:
    """The best seller among as many tail titles as the catalogue has, under each model."""
    rng = np.random.default_rng(seed)
    u = rng.random((draws, tail["n"]))
    power = tail["xm"] * u ** (-1 / (tail["alpha"] - 1))
    floor = stats.norm.cdf(np.log(tail["xm"]), tail["m"], tail["s"])
    lognormal = np.exp(stats.norm.ppf(floor + u * (1 - floor), tail["m"], tail["s"]))
    return pd.DataFrame(
        {m: np.percentile(x.max(axis=1), [50, 5, 95]) for m, x in (("power law", power), ("lognormal", lognormal))},
        index=["median", "5%", "95%"],
    ).T


units = games.units.to_numpy()
boot = np.random.default_rng(1).choice(units, (500, len(units)))
concentration = pd.DataFrame(
    {
        "share of units": [top_share(units, t) for t in (0.01, 0.05, 0.10, 0.25, 0.50)],
        "low": [np.percentile([top_share(b, t) for b in boot], 2.5) for t in (0.01, 0.05, 0.10, 0.25, 0.50)],
        "high": [np.percentile([top_share(b, t) for b in boot], 97.5) for t in (0.01, 0.05, 0.10, 0.25, 0.50)],
    },
    index=pd.Index(["1%", "5%", "10%", "25%", "50%"], name="best-selling titles"),
)
display(concentration.style.format("{:.1%}"))
tail = fit_tails(units)
record = largest_title(tail)
print(f"Gini {gini(units):.2f}; average title {units.mean():.2f} million, median {np.median(units):.2f}")
print(
    f"tail above {tail['xm']:.2f} million ({tail['n']} titles): power law alpha {tail['alpha']:.2f}; "
    f"Vuong z {tail['z']:+.2f} in favour of the lognormal (p = {tail['p']:.4f})"
)
print(f"best seller in the catalogue: {units.max():.1f} million")
display(record.round(1))

# a ranking of publishers, one year against the next
yearly = (
    games.assign(log_units=np.log(games.units))
    .groupby(["year", "publisher"])
    .agg(average=("units", "mean"), typical=("log_units", "mean"), titles=("title", "size"))
)
wide = {k: yearly[k].unstack("publisher") for k in ("average", "typical")}
rank_keeps = {k: float(np.mean([stats.spearmanr(w.loc[y], w.loc[y + 1])[0] for y in YEARS[:-1]])) for k, w in wide.items()}
whole = (
    games.assign(log_units=np.log(games.units))
    .groupby("publisher")
    .agg(average=("units", "mean"), typical=("log_units", "mean"))
)
league = pd.DataFrame(
    {
        "rank correlation, one year with the next": rank_keeps,
        "correlation with planted skill, one year": {
            k: float(np.mean([np.corrcoef(w.loc[y], planted["skill"][w.columns])[0, 1] for y in YEARS]))
            for k, w in wide.items()
        },
        "correlation with planted skill, sixteen years": {
            k: float(np.corrcoef(whole[k], planted["skill"][whole.index])[0, 1]) for k in wide
        },
    }
).rename(index={"average": "average units per title", "typical": "mean of log units (the typical title)"})
display(league)
top_by_year = wide["average"].idxmax(axis=1)
print(f"publishers that topped the yearly table of average units at least once: {top_by_year.nunique()} of 10")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ordered = np.sort(units)[::-1]
ax[0].plot(np.arange(1, len(ordered) + 1) / len(ordered) * 100, ordered.cumsum() / ordered.sum() * 100, color="C0", lw=2)
ax[0].plot([0, 100], [0, 100], color=INK, lw=0.6, ls=":")
ax[0].set(
    title="Share of units sold by the best-selling titles",
    xlabel="Titles, best seller first (%)",
    ylabel="Share of units (%)",
)
grid = np.logspace(np.log10(tail["xm"]), np.log10(units.max() * 3), 200)
x_tail = np.sort(units[units >= tail["xm"]])
ax[1].loglog(
    x_tail, 1 - np.arange(len(x_tail)) / len(x_tail), ".", color=INK, ms=3, label="Titles above the 90th percentile"
)
ax[1].loglog(grid, (grid / tail["xm"]) ** (1 - tail["alpha"]), color="C1", lw=1.6, label="Power law")
ax[1].loglog(
    grid,
    stats.norm.sf(np.log(grid), tail["m"], tail["s"]) / stats.norm.sf(np.log(tail["xm"]), tail["m"], tail["s"]),
    color="C0",
    lw=1.6,
    label="Lognormal",
)
ax[1].set(
    title="The tail: share of top titles selling more than x", xlabel="Units (millions)", ylabel="Share", ylim=(5e-4, 1.2)
)
ax[1].legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** The top 10% of titles sell 53% of all units (95% interval 50% to 56%) and the top 1% sell 16%. The
# > average title sells 0.52 million and the median 0.21 million. The average describes almost no title.
#
# > **Insight (the tail is not settled).** Vuong's test leans towards the lognormal, $z = 2.05$ and $p = 0.04$ on
# > 480 titles. That is thin evidence for a question with large stakes. For the best seller among the next 480 top
# > titles, the lognormal expects 25 million units (15 to 55) and the power law 81 million (31 to 446). The
# > catalogue's record, 38.5 million, is inside both ranges. Sixteen years do not say how big the next record is.
#
# > **Insight.** A year's table of average units per title is mostly luck. Its ranking has a correlation of 0.29
# > with the next year's, and eight of the ten publishers topped it at least once. The mean of log units, which
# > describes the typical title, raises the correlation with the planted skill in a single year from 0.47 to 0.65.
# > Over sixteen years both measures find it (0.91 and 0.99).
#
# > **Decision.** Compare publishers, studios and teams on the typical title, over several years. Budget on the
# > average, because the hits are where the units are. Do not use one number for both jobs.

# %% [markdown]
# ## 3 · Sequels: the franchise and the luck
#
# A title's sales are part franchise and part luck, and only the franchise carries over. If an original sold $y$
# (in logs, against what its publisher, genre and console would predict), the best guess for its sequel is
#
# $$E[\,y_{\text{sequel}} \mid y\,] = \beta + \lambda\, y, \qquad
# \lambda = \delta\, \frac{\sigma_f^2}{\sigma_f^2 + \sigma_\varepsilon^2}$$
#
# so the sequel keeps a fraction $\lambda$ of whatever made the original stand out. $\lambda$ is the slope of a
# regression of sequels on their originals. That sequels exist only for hits is selection on the regressor, which
# leaves the slope alone. A slot spent on a sequel is a slot not spent on a new title, so a sequel is worth making
# when its expected units beat a new title's. Expectations of units need the variance as well as the mean:
# $E[u] = \exp(m + s^2/2)$.

# %%
new = games[games.kind == "New"]
baseline = smf.ols(
    "np.log(units) ~ C(publisher) + C(genre) + np.log(pull)", new
).fit()  # what a new title is expected to sell
games["expected"] = baseline.predict(games)
games["standout"] = np.log(games.units) - games.expected
pairs = games[games.generation == 1].merge(
    games[["title", "units", "standout"]], left_on="parent", right_on="title", suffixes=("", "_original")
)
carry = smf.ols("standout ~ standout_original", pairs).fit(cov_type="HC1")
s_new, s_seq = games.standout[games.kind == "New"].std(), carry.resid.std()
lam_true = DECAY * SIGMA_F**2 / (SIGMA_F**2 + SIGMA_E**2)
sequel_facts = pd.Series(
    {
        "sequels with an original on record": len(pairs),
        "median sequel / median new title": pairs.units.median() / new.units.median(),
        "median of sequel / its own original": (pairs.units / pairs.units_original).median(),
        "share of sequels that outsell their original": (pairs.units > pairs.units_original).mean(),
        "carry-over, estimate": carry.params["standout_original"],
        "carry-over, standard error": carry.bse["standout_original"],
        "carry-over, planted": lam_true,
        "sequel effect, estimate": carry.params["Intercept"],
        "sequel effect, standard error": carry.bse["Intercept"],
        "sequel effect, planted": SEQUEL_EFFECT,
    }
)
display(sequel_facts.to_frame("value"))

# which originals deserve a sequel? gain of a sequel over a new title, in units, for every new title in the catalogue
orig = games[games.kind == "New"].merge(hidden, on="title")
par = np.exp(orig.expected)  # what a title in that slot is expected to sell
ratio = np.exp(orig.standout)  # the original, as a multiple of what was expected of it
gain_est = par * (
    np.exp(carry.params["Intercept"] + carry.params["standout_original"] * orig.standout + s_seq**2 / 2)
    - np.exp(s_new**2 / 2)
)
gain_naive = par * (ratio - np.exp(s_new**2 / 2))  # "the sequel will sell what the original sold"
gain_true = par * (np.exp(SEQUEL_EFFECT + DECAY * orig.appeal + SIGMA_E**2 / 2) - np.exp((SIGMA_F**2 + SIGMA_E**2) / 2))
THRESHOLDS = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0])


def score(chosen: pd.Series) -> dict:
    """A rule for which originals get a sequel, scored on the units it adds over spending the slots on new titles."""
    return {
        "sequels made": int(chosen.sum()),
        "gain, truth": gain_true[chosen].sum(),
        "gain, as estimated": gain_est[chosen].sum(),
        "gain, if a sequel sold what its original did": gain_naive[chosen].sum(),
        "sequels that lose to a new title": float((gain_true[chosen] < 0).mean()),
    }


policy = pd.DataFrame(
    [score(ratio >= x) for x in THRESHOLDS],
    index=pd.Index(THRESHOLDS, name="sequel if the original sold at least this many times what was expected"),
)
habit = score(orig.units >= HIT)
policy.loc["the habit: every original above 0.8 million units"] = habit
display(policy.style.format({"sequels made": "{:,.0f}", "sequels that lose to a new title": "{:.0%}"}, precision=0))
break_even = float(np.exp(((s_new**2 - s_seq**2) / 2 - carry.params["Intercept"]) / carry.params["standout_original"]))
break_even_true = float(
    np.exp(
        (
            (SIGMA_F**2 + SIGMA_E**2) / 2
            - SIGMA_E**2 / 2
            - DECAY**2 * SIGMA_F**2 * SIGMA_E**2 / (SIGMA_F**2 + SIGMA_E**2) / 2
            - SEQUEL_EFFECT
        )
        / lam_true
    )
)
rules = policy.iloc[:-1]
boot_rng, boot_break_even = np.random.default_rng(4), []
for _ in range(1000):  # how well is the break-even known? resample the pairs
    i = boot_rng.integers(0, len(pairs), len(pairs))
    x, y = pairs.standout_original.to_numpy()[i], pairs.standout.to_numpy()[i]
    slope, intercept = np.polyfit(x, y, 1)
    spread = (y - intercept - slope * x).std()
    boot_break_even.append(np.exp(((s_new**2 - spread**2) / 2 - intercept) / slope) if slope > 0.02 else np.inf)
break_even_interval = np.percentile(boot_break_even, [2.5, 97.5])
print(f"95% interval for the break-even, by bootstrap: {break_even_interval[0]:.1f} to {break_even_interval[1]:.1f} times")
print(
    f"a sequel beats a new title when its original sold more than {break_even:.1f} times what was expected of it (planted: {break_even_true:.1f})"
)
print(
    f"best threshold by the estimate: {rules['gain, as estimated'].idxmax()}; by the truth: {rules['gain, truth'].idxmax()}"
)

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.scatter(pairs.standout_original, pairs.standout, s=8, color="C0", alpha=0.45)
line = np.array([pairs.standout_original.min(), pairs.standout_original.max()])
ax.plot(
    line,
    carry.params["Intercept"] + carry.params["standout_original"] * line,
    color="C1",
    lw=2,
    label=f"Fitted: slope {carry.params['standout_original']:.2f}",
)
ax.plot(line, line, color=INK, lw=0.8, ls=":", label="A sequel that repeats its original")
ax.axhline(0, color=INK, lw=0.5)
ax.set(
    title="Sequels against their originals",
    xlabel="Original: log units above expectation",
    ylabel="Sequel: log units above expectation",
)
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# > **Insight.** Three statements, all true. The median sequel sells 1.6 times the median new title. The median
# > sequel sells 21% of what its own original sold, and 11% of sequels outsell their original. A sequel keeps a
# > quarter of whatever made its original stand out: the carry-over is 0.25 with a standard error of 0.10, and 0.35
# > was planted.
#
# > **Insight.** "A sequel will sell what its original sold" overstates the gain from sequels by a factor of
# > nine. For the habit of this industry it predicts 952 million extra units. The truth is 100 million.
#
# > **Insight (the rule this analysis would have recommended is worse than the habit).** The estimate puts the
# > break-even at originals that sold 1.7 times what was expected of them. The planted answer is 3.2 times. Acting
# > on the estimate makes 1,268 sequels and gains 86 million units. The habit, a sequel for every original above
# > 0.8 million units, makes 644 and gains 100 million. The best rule, four times expectations, gains 114 million.
#
# > **Insight (why).** The carry-over is a slope, and 380 pairs are enough for a slope. The break-even also needs
# > the intercept: what being a sequel costs an ordinary original. No ordinary original has a sequel. The intercept
# > is −0.03 with a standard error of 0.20 (planted −0.25), and the bootstrap interval for the break-even runs from
# > zero to 4.1 times. The data cannot place the line.
#
# > **Decision.** Keep the habit, and do not replace it with the estimated rule. Even the habit makes sequels that
# > lose to a new title 47% of the time. To find the line, commission sequels of a few titles that sold between one
# > and three times expectations. Forecast a sequel from a quarter of its original's excess, never from its sales.

# %% [markdown]
# ## 4 · How long does a console stay relevant?
#
# Units sold on a console in the year that starts $a$ years after launch are modelled as
# $m\,[F(a+1) - F(a)]$, with $m$ the lifetime total. Three consoles have a complete record and one (Orion,
# launched two years before the data starts) is missing its first two years. Two are in mid-life and need a
# forecast, which is made three ways:
#
# - **Share so far.** Divide sales to date by the share of lifetime sales that complete consoles had made by the
#   same age.
# - **Own curve.** Fit $m$, $p$ and $q$ to the console's own years.
# - **Shared shape.** Take $p$ and $q$ from the complete consoles and fit only $m$.
#
# The backtest hides the later years of each complete console and forecasts its lifetime from the first
# $k = 2, \dots, 6$ years, with the other consoles as the reference.


# %%
by_console = games.groupby(["console", "age"]).units.sum().unstack("console").reindex(columns=CONSOLES.index)
COMPLETE, MIDLIFE = ["Vega", "Pulse", "Orion 2"], ["Vega X", "Pulse Pro"]


def fit_bass(ages: np.ndarray, sales: np.ndarray, shape: tuple[float, float] | None = None) -> tuple[float, float, float]:
    """Least-squares (m, p, q). With a given (p, q), only the lifetime total m is fitted, in closed form."""
    if shape is not None:
        x = bass_year(ages, *shape)
        return float(x @ sales / (x @ x)), *shape
    fit = optimize.least_squares(
        lambda th: th[0] * bass_year(ages, th[1], th[2]) - sales,
        x0=[sales.sum() * 1.5, 0.03, 0.8],
        bounds=([sales.sum(), 0.002, 0.2], [sales.sum() * 40, 0.3, 2.5]),
    )
    return tuple(float(v) for v in fit.x)


def shared_shape(consoles: list[str]) -> tuple[float, float]:
    """One (p, q) for a set of consoles, each with its own size, using every year on record."""
    data = [(by_console[c].dropna().index.to_numpy(), by_console[c].dropna().to_numpy()) for c in consoles]

    def residuals(th):
        return np.concatenate([fit_bass(a, s, (th[0], th[1]))[0] * bass_year(a, th[0], th[1]) - s for a, s in data])

    return tuple(float(v) for v in optimize.least_squares(residuals, x0=[0.03, 0.8], bounds=([0.002, 0.2], [0.3, 2.5])).x)


def forecast_lifetime(console: str, k: int, reference: list[str]) -> dict:
    """Lifetime units of a console from its first k years on record, by the three methods."""
    sales = by_console[console].dropna()
    ages, seen = sales.index.to_numpy()[:k], sales.to_numpy()[:k]
    share = np.mean([by_console[c].loc[: ages[-1]].sum() / by_console[c].sum() for c in reference if c in COMPLETE])
    return {
        "share so far": seen.sum() / share,
        "own curve": fit_bass(ages, seen)[0],
        "shared shape": fit_bass(ages, seen, shared_shape(reference))[0],
    }


fits = pd.DataFrame(
    {c: fit_bass(by_console[c].dropna().index.to_numpy(), by_console[c].dropna().to_numpy()) for c in ["Orion", *COMPLETE]},
    index=["m", "p", "q"],
).T
fits["peak, years after launch"] = np.log(fits.q / fits.p) / (fits.p + fits.q)
fits["planted q"] = CONSOLES.q
display(fits)
backtest = pd.DataFrame(
    [
        {"console": c, "years on record": k, "method": m, "error": v / by_console[c].sum() - 1}
        for c in COMPLETE
        for k in range(2, 7)
        for m, v in forecast_lifetime(c, k, [x for x in ["Orion", *COMPLETE] if x != c]).items()
    ]
)
backtest_table = backtest.assign(error=backtest.error.abs()).pivot_table(
    index="years on record", columns="method", values="error", aggfunc="median"
)
display(backtest_table.style.format("{:.0%}"))

SHAPE = shared_shape(["Orion", *COMPLETE])
relevance = pd.Series(bass_year(np.arange(14), *SHAPE), name="share of lifetime").rename_axis("years after launch")
quarter_of_peak = int(np.argmax((relevance < 0.25 * relevance.max()) & (relevance.index > relevance.idxmax())))
midlife = pd.DataFrame(
    {
        c: {
            "years on record": int(by_console[c].notna().sum()),
            "sold so far": by_console[c].sum(),
            **forecast_lifetime(c, int(by_console[c].notna().sum()), ["Orion", *COMPLETE]),
            "planted curve implies": by_console[c].sum() / bass_cdf(by_console[c].notna().sum(), P_BASS, CONSOLES.q[c]),
        }
        for c in MIDLIFE
    }
).T
display(midlife)
print(
    f"shared shape: p = {SHAPE[0]:.3f}, q = {SHAPE[1]:.2f}; peak {np.log(SHAPE[1] / SHAPE[0]) / sum(SHAPE):.1f} years after launch"
)
print(
    f"yearly sales fall below a quarter of the peak year in year {quarter_of_peak + 1}; {bass_cdf(quarter_of_peak, *SHAPE):.0%} of lifetime sales are made by then"
)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for i, c in enumerate(CONSOLES.index):
    ax[0].plot(by_console[c].dropna(), color=f"C{i}", lw=1.6, marker="o", ms=3, label=c)
ax[0].set(title="Units sold on each console, by years since launch", xlabel="Years after launch", ylabel="Units (millions)")
ax[0].legend(frameon=False, fontsize=8)
ages = np.arange(0, 12)
ax[1].bar(
    by_console["Pulse Pro"].dropna().index,
    by_console["Pulse Pro"].dropna(),
    color="C5",
    alpha=0.6,
    label="Pulse Pro, on record",
)
for label, shape, colour in (("Own curve", None, "C1"), ("Shared shape", SHAPE, "C0")):
    m, p, q = fit_bass(
        by_console["Pulse Pro"].dropna().index.to_numpy(), by_console["Pulse Pro"].dropna().to_numpy(), shape
    )
    ax[1].plot(ages, m * bass_year(ages, p, q), color=colour, lw=2, label=f"{label}: {m:,.0f} million lifetime")
ax[1].set(title="Pulse Pro: two forecasts from five years", xlabel="Years after launch", ylabel="Units (millions)")
ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** The consoles share a shape. Fitted one at a time, sales peak 3.6 to 4.2 years after launch; with
# > one shape for all, 3.9 years. By the eighth year, yearly sales are below a quarter of the peak year and 94% of
# > lifetime sales have been made.
#
# > **Insight (a console's own early years cannot forecast it).** With two to five years on record, the curve
# > fitted to a console's own data misses its lifetime sales by 29% to 73% (median), and twice by more than 700%.
# > It becomes usable in the sixth year (3%), when the peak is behind.
#
# > **Insight (an expectation that failed).** The model with a shared shape was expected to beat dividing by the
# > share sold so far. It does not: 35%, 11%, 11%, 8% and 3% from two to six years, against 38%, 13%, 11%, 6% and
# > 2%. Both borrow the same thing from the complete consoles, and the division borrows it as well as the model.
# > For Vega X the model puts lifetime sales at 311 million, which is what the console has already sold: least
# > squares fits each year and not the running total.
#
# > **Decision.** Forecast a console in mid-life from the share that complete consoles had sold at the same age:
# > 329 million for Vega X and 441 million for Pulse Pro, both 3% below what the planted curves imply. Expect an
# > error of about 11% with three or four years on record. Plan a console's last new titles for its seventh year.

# %% [markdown]
# ## 5 · Do regions buy the same games?
#
# Each title's units are split over three regions. For title $i$ the contrast between two regions is a log ratio,
# and the model is
#
# $$\log \frac{u_{i,\text{Asia}}}{u_{i,\text{N. America}}} = \theta_{k(i)} + \pi_{p(i)} + \eta_i$$
#
# with $\theta_k$ the taste of the region for genre $k$ and $\pi_p$ whatever is left for the publisher. The crude
# reading of a publisher drops $\theta$. Each publisher is compared with the average publisher, and twenty tests
# (ten publishers, two contrasts) are corrected with Benjamini-Hochberg.

# %%
taste = games.groupby("genre")[REGIONS].sum()
taste_index = (taste / taste.sum()).div(games.groupby("genre").units.sum() / games.units.sum(), axis=0).reindex(GENRES)
display(taste_index.style.format("{:.2f}"))


def publisher_effects(contrast: str, adjust: bool) -> pd.DataFrame:
    """Each publisher against the average publisher on a regional log ratio, with or without genre held fixed."""
    y = np.log(games[contrast] / games["North America"]).rename("y")
    fit = smf.ols("y ~ C(publisher)" + (" + C(genre)" if adjust else ""), games.assign(y=y)).fit(cov_type="HC1")
    names = [f"C(publisher)[T.{p}]" for p in PUBLISHERS[1:]]
    rows = {}
    for j, pub in enumerate(PUBLISHERS):
        weights = pd.Series(0.0, index=fit.params.index)
        weights[names] = -1 / len(PUBLISHERS)
        if j:
            weights[names[j - 1]] += 1
        test = fit.t_test(weights.to_numpy())
        rows[pub] = {"effect": float(test.effect[0]), "se": float(test.sd[0, 0]), "p": float(test.pvalue)}
    return pd.DataFrame(rows).T


regional = pd.concat(
    {
        (contrast, "adjusted" if adjust else "crude"): publisher_effects(contrast, adjust)
        for contrast in ("Asia", "Europe")
        for adjust in (False, True)
    },
    names=["against North America", "reading", "publisher"],
)
MIN_EFFECT = np.log(1.10)  # a publisher is worth a flag only if it differs from the average by more than 10%
regional["p_min"] = stats.norm.sf((regional.effect.abs() - MIN_EFFECT) / regional.se)
for reading in ("crude", "adjusted"):
    mask = regional.index.get_level_values("reading") == reading
    regional.loc[mask, "differs from the average"] = multipletests(regional.loc[mask, "p"], alpha=0.05, method="fdr_bh")[0]
    regional.loc[mask, "differs by more than 10%"] = multipletests(
        regional.loc[mask, "p_min"], alpha=0.05, method="fdr_bh"
    )[0]
regional[["differs from the average", "differs by more than 10%"]] = regional[
    ["differs from the average", "differs by more than 10%"]
].astype(bool)
regional["times the average publisher"] = np.exp(regional.effect)
asia = (
    regional.loc["Asia"]["times the average publisher"]
    .unstack("reading")[["crude", "adjusted"]]
    .assign(specialist=pd.Series(SPECIALISTS), planted=pd.Series({p: HOME.get(p, [1, 1, 1])[2] for p in PUBLISHERS}))
)
display(asia.sort_values("crude").style.format({"crude": "{:.2f}", "adjusted": "{:.2f}", "planted": "{:.1f}"}, na_rep=""))
flags = (
    regional.groupby(["against North America", "reading"])[["differs from the average", "differs by more than 10%"]]
    .sum()
    .unstack("reading")
)
display(flags)
flagged = (
    lambda column, reading: regional[regional[column] & (regional.index.get_level_values("reading") == reading)]
    .index.droplevel("reading")
    .tolist()
)
print("adjusted for genre, differs from the average:", flagged("differs from the average", "adjusted"))
print("adjusted for genre, differs by more than 10%:", flagged("differs by more than 10%", "adjusted"))
print("crude, differs by more than 10%:", flagged("differs by more than 10%", "crude"))

fig, ax = plt.subplots(figsize=(8.5, 3.8))
order = asia.sort_values("crude").index
ax.barh(np.arange(10) + 0.2, asia.crude[order] - 1, height=0.38, color="C1", label="Crude")
ax.barh(np.arange(10) - 0.2, asia.adjusted[order] - 1, height=0.38, color="C0", label="Genre held fixed")
ax.set_yticks(np.arange(10), [f"{p} ({SPECIALISTS[p]})" if p in SPECIALISTS else p for p in order])
ax.axvline(0, color=INK, lw=0.6)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
ax.set(
    title="Asia against North America: each publisher against the average publisher",
    xlabel="More or less of its sales in Asia",
)
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# > **Insight.** Tastes are regional. Role-playing games sell 1.69 times their worldwide share in Asia and shooters
# > 0.39 times. Sports games sell 1.51 times their share in Europe.
#
# > **Insight.** Read crudely, five publisher-region pairs are more than 10% from the average publisher. Cobalt Fox
# > sells 41% less in Asia and 19% less in Europe, Hollow Tree 34% more in Asia, Ember Lake 19% more in Europe and
# > Juniper 59% more in Asia. With genre held fixed, one remains: Juniper, 44% more in Asia, which is the planted
# > edge. The other three publishers specialise in shooters, puzzle games and sports, and sell those where they sell.
#
# > **Insight (significant is not the same as different).** With genre held fixed, plain significance still flags
# > Aurora Forge and Driftwood, 8% and 4% below the average. Part of that is Juniper: one publisher 44% above pulls
# > the average up by 4%, and with hundreds of titles 4% is detectable. A test against a difference of 10% leaves
# > Juniper alone.
#
# > **Decision.** Plan regional marketing by genre. For a partner in Asia, Juniper is the only publisher with an
# > edge of its own; the others' regional records are their genre mix.

# %% [markdown]
# ## 6 · The summary table behind the dashboard
#
# The dashboard at the top of the page recalculates from one table with a row for every year, publisher, console,
# genre and kind of title. A test below checks that it adds back to the catalogue.

# %%
cube = (
    games.assign(year=games.year.astype(str), million_sellers=(games.units >= 1).astype(int))
    .groupby(["year", "publisher", "console", "genre", "kind"], as_index=False)
    .agg(titles=("title", "size"), units=("units", "sum"), million_sellers=("million_sellers", "sum"))
)
print(f"{len(cube):,} rows for {len(games):,} titles")

# %% [markdown]
# ## 7 · Tests


# %%
def test_bass_curve_is_a_distribution_and_peaks_where_the_formula_says():
    ages = np.arange(0, 60)
    assert bass_year(ages, 0.02, 0.9).sum() == pytest.approx(1, abs=1e-6) and bass_year(-1, 0.02, 0.9) == 0
    fine = np.linspace(0, 12, 12001)
    density = np.gradient(bass_cdf(fine, 0.02, 0.9), fine)
    assert fine[density.argmax()] == pytest.approx(np.log(0.9 / 0.02) / 0.92, abs=0.01)


def test_fit_bass_recovers_a_noise_free_console():
    ages = np.arange(0, 10)
    m, p, q = fit_bass(ages, 500 * bass_year(ages, 0.02, 0.9))
    assert (m, p, q) == pytest.approx((500, 0.02, 0.9), rel=1e-3)
    assert fit_bass(ages[:4], 500 * bass_year(ages[:4], 0.02, 0.9), (0.02, 0.9))[0] == pytest.approx(500)


def test_top_share_and_gini_on_hand_cases():
    assert top_share(np.array([1.0, 1, 1, 7]), 0.25) == pytest.approx(0.7)
    assert gini(np.ones(50)) == pytest.approx(0) and gini(np.r_[np.zeros(99), 1.0]) == pytest.approx(0.99)


def test_tail_fit_recovers_a_power_law_and_prefers_it():
    x = np.random.default_rng(0).pareto(1.5, 40000) + 1  # density exponent 2.5
    t = fit_tails(x, 0.5)
    assert t["alpha"] == pytest.approx(2.5, abs=0.05) and t["z"] < 1.5


def test_every_sequel_has_an_original_that_was_a_hit():
    seq = games[games.kind == "Sequel"].merge(
        games[["title", "units", "year", "publisher", "genre"]], left_on="parent", right_on="title", suffixes=("", "_o")
    )
    assert len(seq) == (games.kind == "Sequel").sum() and (seq.units_o >= HIT).all()
    assert (
        seq.year.sub(seq.year_o).isin([2, 3]).all()
        and (seq.publisher == seq.publisher_o).all()
        and (seq.genre == seq.genre_o).all()
    )


def test_regions_add_up_to_the_title():
    assert np.allclose(games[REGIONS].sum(axis=1), games.units)


def test_publisher_effects_are_deviations_from_the_average():
    for adjust in (False, True):
        assert publisher_effects("Asia", adjust).effect.sum() == pytest.approx(0, abs=1e-9)


def test_dashboard_table_adds_back_to_the_catalogue():
    assert cube.titles.sum() == len(games) and cube.units.sum() == pytest.approx(games.units.sum())
    assert cube.million_sellers.sum() == (games.units >= 1).sum()


def test_claim_concentration_and_the_average():
    assert concentration.loc["10%", "share of units"] == pytest.approx(0.53, abs=0.01)
    assert (
        concentration.loc["1%", "share of units"] == pytest.approx(0.16, abs=0.01) and units.mean() / np.median(units) > 2.4
    )


def test_claim_the_tail_is_not_settled():
    assert tail["z"] > 0 and 0.01 < tail["p"] < 0.05
    assert record.loc["power law", "median"] > 3 * record.loc["lognormal", "median"]
    assert (
        record.loc["lognormal", "5%"] < units.max() < record.loc["lognormal", "95%"]
        and record.loc["power law", "5%"] < units.max()
    )


def test_claim_a_yearly_table_of_averages_is_mostly_luck():
    average, typical = league.iloc[0], league.iloc[1]
    assert average["rank correlation, one year with the next"] < 0.3 and top_by_year.nunique() == 8
    assert typical["correlation with planted skill, one year"] - average["correlation with planted skill, one year"] > 0.15
    assert average["correlation with planted skill, sixteen years"] > 0.9


def test_claim_three_true_statements_about_sequels():
    f = sequel_facts
    assert f["median sequel / median new title"] > 1.5 and f["median of sequel / its own original"] < 0.25
    assert f["share of sequels that outsell their original"] < 0.12
    assert abs(f["carry-over, estimate"] - lam_true) < 1.1 * f["carry-over, standard error"]
    assert abs(f["sequel effect, estimate"] - SEQUEL_EFFECT) < 1.2 * f["sequel effect, standard error"]


def test_claim_the_estimated_rule_is_worse_than_the_habit():
    truth = rules["gain, truth"]
    assert rules["gain, as estimated"].idxmax() == 2.0 and truth.idxmax() == 4.0
    assert truth[2.0] < habit["gain, truth"] < truth[4.0]
    assert habit["gain, if a sequel sold what its original did"] > 9 * habit["gain, truth"]
    assert break_even_interval[0] < 0.1 and break_even_true < break_even_interval[1]
    assert habit["sequels that lose to a new title"] == pytest.approx(0.47, abs=0.01)


def test_claim_console_forecasts():
    b = backtest_table
    assert b["own curve"].loc[2:5].min() > 0.25 and b["own curve"].loc[6] < 0.05 and (backtest.error > 7).sum() == 2
    assert (b["shared shape"] - b["share so far"]).abs().max() < 0.05
    assert midlife.loc["Vega X", "shared shape"] < midlife.loc["Vega X", "sold so far"] and quarter_of_peak + 1 == 8
    for c in MIDLIFE:
        assert midlife.loc[c, "share so far"] / midlife.loc[c, "planted curve implies"] == pytest.approx(0.97, abs=0.01)


def test_claim_only_one_publisher_has_a_regional_edge():
    assert flagged("differs by more than 10%", "adjusted") == [("Asia", "Juniper")]
    assert (
        len(flagged("differs by more than 10%", "crude")) == 5 and len(flagged("differs from the average", "adjusted")) == 3
    )
    assert {p for _, p in flagged("differs by more than 10%", "crude")} - {"Juniper"} <= set(SPECIALISTS)
    assert asia.loc["Juniper", "adjusted"] == pytest.approx(np.exp(0.9 * np.log(1.5)), abs=0.03)


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 8 · Limitations
#
# - **Units, not revenue.** Prices differ by region, by genre and by year, so revenue would be concentrated
#   differently, and a sequel's price is not its original's.
# - **A sequel is assumed to cost what a new title costs.** Sequels reuse technology and an audience. If they are
#   cheaper to make and to market, the break-even is lower than the one here.
# - **The sequel model is linear in logs.** A franchise that keeps all of its appeal above some level, or loses it
#   after the third instalment, would not be found by one slope.
# - **Three complete consoles.** The shape is shared in the simulation by construction. A new generation with a
#   longer life would be forecast too low by every method here.
# - **The dearest lesson is a negative one.** The data cannot place the line for sequels, and no amount of
#   modelling on the same catalogue will. That needs titles nobody has made yet.
# - **Simulated data.** The publishers and consoles are fictional, and the planted effects are what make it
#   possible to say which readings were right.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
curves = {}
for c in COMPLETE:
    reference = [x for x in ["Orion", *COMPLETE] if x != c]
    shape_c = shared_shape(reference)
    sales = by_console[c].dropna()
    curves[c] = {"actual": sales.round(1).tolist(), "lifetime": float(sales.sum()), "frames": []}
    for k in range(2, 8):
        own, shared = fit_bass(sales.index.to_numpy()[:k], sales.to_numpy()[:k]), fit_bass(
            sales.index.to_numpy()[:k], sales.to_numpy()[:k], shape_c
        )
        curves[c]["frames"].append(
            {
                "k": k,
                "own": (own[0] * bass_year(np.arange(len(sales)), own[1], own[2])).round(1).tolist(),
                "shared": (shared[0] * bass_year(np.arange(len(sales)), shared[1], shared[2])).round(1).tolist(),
                "own_total": own[0],
                "shared_total": shared[0],
            }
        )
cumulative = (
    games.pivot_table(index="year", columns="publisher", values="units", aggfunc="sum")
    .reindex(columns=PUBLISHERS)
    .fillna(0)
    .cumsum()
)
results = {
    "titles": int(len(games)),
    "units": float(games.units.sum()),
    "sequel_share": float((games.kind == "Sequel").mean()),
    "mean": float(units.mean()),
    "median": float(np.median(units)),
    "gini": gini(units),
    "max": float(units.max()),
    "concentration": records(concentration, "top"),
    "tail": {k: float(v) for k, v in tail.items()},
    "record": records(record, "model"),
    "league": records(league, "measure"),
    "tops": int(top_by_year.nunique()),
    "sequel": {k: float(v) for k, v in sequel_facts.items()},
    "policy": [{"rule": str(k), **{c: float(v) for c, v in row.items()}} for k, row in policy.iterrows()],
    "break_even": break_even,
    "break_even_true": break_even_true,
    "break_even_interval": [float(v) for v in break_even_interval],
    "best": {"estimate": float(rules["gain, as estimated"].idxmax()), "truth": float(rules["gain, truth"].idxmax())},
    "pairs": {"x": pairs.standout_original.round(2).tolist(), "y": pairs.standout.round(2).tolist()},
    "fits": records(fits, "console"),
    "backtest": records(backtest_table, "k"),
    "backtest_rows": backtest.to_dict("records"),
    "midlife": records(midlife, "console"),
    "shape": {
        "p": SHAPE[0],
        "q": SHAPE[1],
        "peak": float(np.log(SHAPE[1] / SHAPE[0]) / sum(SHAPE)),
        "quarter_year": quarter_of_peak + 1,
        "share_by_then": float(bass_cdf(quarter_of_peak, *SHAPE)),
    },
    "relevance": relevance.round(4).tolist(),
    "by_console": {c: by_console[c].dropna().round(1).tolist() for c in by_console},
    "launch": CONSOLES.launch.to_dict(),
    "curves": curves,
    "taste": records(taste_index, "genre"),
    "regional": regional.reset_index().to_dict("records"),
    "specialists": SPECIALISTS,
    "race": {"periods": [str(y) for y in YEARS], "items": PUBLISHERS, "values": cumulative.round(1).to_numpy().tolist()},
    "cube": {c: cube[c].round(3).tolist() if cube[c].dtype.kind == "f" else cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da08_games.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | statsmodels {version('statsmodels')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
