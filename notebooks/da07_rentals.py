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
# # Short-term rentals: what sets the price
#
# **Question.** What makes one listing worth more per night than another, and are overpriced listings leaving
# money on the table?
#
# **Why the obvious analysis fails.**
#
# - **"The model explains most of the price, so a listing above its estimate is overpriced."** What the model
#   leaves unexplained is two things at once: the host's own idea of a price, and everything about the listing
#   that the data does not record, such as the photos, the view and the host. One is a mistake and the other
#   is worth paying for.
# - **"Listings priced above the estimate are just as full, so guests do not mind paying more."** The better
#   listings charge more and fill more. Across listings, price and quality cannot be told apart.
# - **"So everyone should raise prices."** The only clean evidence on what a price does is the same listing at
#   different prices. That evidence says something else, and it is not the same for every listing.
#
# **Approach.**
#
# 1. Simulate a coastal city's listings and a year of monthly prices and bookings, with a quality that only the
#    simulator sees and a demand that punishes a premium harder than it rewards a discount.
# 2. Fit a hedonic model of price, and read it in dollars.
# 3. Test it on parts of town held out whole, and check what is left in the residuals on the map. (This is the
#    check that was expected to hurt, and did not.)
# 4. Ask whether overpriced listings are emptier, across listings and then within each listing.
# 5. Turn the answer into a pricing rule and score three rules against the truth.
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import NearestNeighbors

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
# ## 1 · Listings, and a year of bookings
#
# A coastal city 12 km long and 8 km deep, six neighbourhoods, 6,000 listings. The price of a listing is
#
# $$\log p_i = \underbrace{h(x_i)}_{\text{what its features justify}} + \underbrace{0.12\,q_i}_{\text{quality nobody records}} + \underbrace{g_i}_{\text{the host's own idea}}$$
#
# and each month the host moves the price a little. A listing fills according to its quality, the season, and the
# gap $g$ between its price and its fair price. What is planted:
#
# | Planted | Detail |
# |---|---|
# | The beach matters more for whole homes | Each km inland takes 9% off an entire home and 3% off a room. |
# | Two premium neighbourhoods | Marina +15%, Old Port +10%, on top of everything else. |
# | Quality that is not in the data | It raises the price by 12% per standard deviation and fills the calendar. |
# | A kinked demand | Above its fair price a listing loses bookings more than three times as fast as it gains them below. |
# | Hosts who experiment | Monthly prices move around each host's own level by about 8%, for no reason related to demand. |

# %%
HOODS = np.array([["Old Port", "Marina", "Palm Heights"], ["Midtown", "Lakeside", "Uplands"]])
PREMIUM = {"Marina": 0.15, "Old Port": 0.10}
ROOMS = ["Entire home", "Private room", "Shared room"]
SEASON = 0.55 * np.sin(2 * np.pi * (np.arange(12) - 3.5) / 12)  # demand peaks in midsummer
K_ABOVE, K_BELOW = 5.0, 1.5


def fair_log_price(d: pd.DataFrame) -> np.ndarray:
    """What a listing's recorded features justify, in log dollars per night."""
    entire = (d.room == "Entire home").to_numpy()
    return (
        4.25
        + 0.42 * entire
        - 0.50 * (d.room == "Shared room")
        + 0.22 * (d.bedrooms - 1)
        + np.where(entire, -0.09, -0.03) * d.dist
        + 0.12 * (d.pool == "Yes")
        + 0.05 * (d.parking == "Yes")
        + 0.25 * (d.rating - 4.5)
        + d.nbhd.map(PREMIUM).fillna(0.0)
    ).to_numpy()


def occupancy(quality, rating, superhost, gap, season) -> np.ndarray:
    """Share of nights booked: the simulator's demand, with its kink at the fair price."""
    k = np.where(gap > 0, K_ABOVE, K_BELOW)
    return 1 / (1 + np.exp(-(0.4 + 0.9 * quality + 0.8 * (rating - 4.5) + 0.2 * superhost + season - k * gap)))


def make_market(n: int = 6000, seed: int = 707) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Listings, their monthly prices and booked nights for a year, and what only the simulator knows."""
    rng = np.random.default_rng(seed)
    x, dist = rng.uniform(0, 12, n), rng.uniform(0, 8, n)
    room = rng.choice(ROOMS, n, p=[0.60, 0.32, 0.08])
    L = pd.DataFrame(
        {
            "listing": np.arange(n),
            "x": x,
            "dist": dist,
            "nbhd": HOODS[(dist > 3.5).astype(int), np.minimum((x / 4).astype(int), 2)],
            "room": room,
            "bedrooms": np.where(room == "Entire home", rng.choice([1, 2, 3, 4], n, p=[0.35, 0.35, 0.20, 0.10]), 1),
            "rating": np.clip(rng.normal(4.6, 0.3, n), 3.5, 5).round(1),
            "pool": np.where(rng.random(n) < 0.25, "Yes", "No"),
            "parking": np.where(rng.random(n) < 0.50, "Yes", "No"),
            "superhost": np.where(rng.random(n) < 0.30, "Yes", "No"),
        }
    )
    quality, host_gap = rng.normal(0, 1, n), rng.normal(0, 0.18, n)
    fair = fair_log_price(L) + 0.12 * quality  # the price at which this listing, quality included, is fairly priced
    move = rng.normal(0, 0.08, (n, 12))
    gap = host_gap[:, None] + move
    occ = occupancy(
        quality[:, None], L.rating.to_numpy()[:, None], (L.superhost == "Yes").to_numpy()[:, None], gap, SEASON[None, :]
    )
    panel = pd.DataFrame(
        {
            "listing": np.repeat(np.arange(n), 12),
            "month": np.tile(np.arange(1, 13), n),
            "price": np.exp(fair[:, None] + gap).ravel().round(0),
            "nights": rng.binomial(30, occ).ravel(),
        }
    )
    L["price"] = panel.groupby("listing").price.mean().to_numpy().round(0)
    L["occupancy"] = (panel.groupby("listing").nights.sum() / 360).to_numpy()
    L["revenue"] = (panel.price * panel.nights).groupby(panel.listing).sum().to_numpy()
    return L, panel, pd.DataFrame({"listing": np.arange(n), "quality": quality, "host_gap": host_gap, "fair": fair})


listings, panel, hidden = make_market()
print(
    f"{len(listings):,} listings, {len(panel):,} listing-months | median price ${listings.price.median():,.0f} a night | occupancy {listings.occupancy.mean():.1%} | revenue ${listings.revenue.sum() / 1e6:,.1f} million a year"
)
print(
    listings.groupby("room")
    .agg(
        listings=("price", "size"), price=("price", "median"), occupancy=("occupancy", "mean"), revenue=("revenue", "mean")
    )
    .reindex(ROOMS)
    .to_string(float_format=lambda v: f"{v:,.2f}" if v < 1 else f"{v:,.0f}")
)
print(
    listings.groupby("nbhd")
    .agg(listings=("price", "size"), price=("price", "median"), km_inland=("dist", "mean"))
    .sort_values("price", ascending=False)
    .to_string(float_format=lambda v: f"{v:,.1f}")
)

# %% [markdown]
# ## 2 · What sets the price
#
# A hedonic model: the log of the nightly price regressed on what the listing offers, so that each coefficient
# reads as a percentage. The distance to the beach is allowed a different slope for entire homes, because a
# family renting a house and a traveller renting a room do not pay for the same thing. Standard errors are
# robust to unequal variance.

# %%
listings["log_price"] = np.log(listings.price)
listings["entire"] = (listings.room == "Entire home").astype(int)
FORMULA = "log_price ~ C(room, Treatment('Private room')) + bedrooms + dist + dist:entire + rating + C(pool) + C(parking) + C(superhost) + C(nbhd, Treatment('Uplands'))"
hedonic = smf.ols(FORMULA, listings).fit(cov_type="HC1")
names = {
    "C(room, Treatment('Private room'))[T.Entire home]": "Entire home (at the beach)",
    "C(room, Treatment('Private room'))[T.Shared room]": "Shared room",
    "bedrooms": "Each extra bedroom",
    "dist": "Each km inland, rooms",
    "dist:entire": "Each km inland, extra for entire homes",
    "rating": "Each rating point",
    "C(pool)[T.Yes]": "Pool",
    "C(parking)[T.Yes]": "Parking",
    "C(superhost)[T.Yes]": "Superhost",
    "C(nbhd, Treatment('Uplands'))[T.Marina]": "Marina",
    "C(nbhd, Treatment('Uplands'))[T.Old Port]": "Old Port",
    "C(nbhd, Treatment('Uplands'))[T.Palm Heights]": "Palm Heights",
    "C(nbhd, Treatment('Uplands'))[T.Midtown]": "Midtown",
    "C(nbhd, Treatment('Uplands'))[T.Lakeside]": "Lakeside",
}
PLANTED = {
    "Entire home (at the beach)": 0.42,
    "Shared room": -0.50,
    "Each extra bedroom": 0.22,
    "Each km inland, rooms": -0.03,
    "Each km inland, extra for entire homes": -0.06,
    "Each rating point": 0.25,
    "Pool": 0.12,
    "Parking": 0.05,
    "Superhost": 0.0,
    "Marina": 0.15,
    "Old Port": 0.10,
    "Palm Heights": 0.0,
    "Midtown": 0.0,
    "Lakeside": 0.0,
}
coef = pd.DataFrame({"coefficient": hedonic.params, "se": hedonic.bse}).rename(index=names).loc[list(names.values())]
coef["effect on price"] = np.expm1(coef.coefficient)
coef["low"], coef["high"] = np.expm1(coef.coefficient - 1.96 * coef.se), np.expm1(coef.coefficient + 1.96 * coef.se)
coef["planted"] = pd.Series(PLANTED).map(np.expm1)
coef["planted inside"] = (coef.planted >= coef.low) & (coef.planted <= coef.high)
print(coef[["effect on price", "low", "high", "planted", "planted inside"]].to_string(float_format=lambda v: f"{v:+.1%}"))
print(
    f"\nR² {hedonic.rsquared:.3f} on {int(hedonic.nobs):,} listings | residual spread {hedonic.resid.std():.3f} log points: a typical listing is priced {np.expm1(hedonic.resid.abs().median()):.0%} away from what its features justify"
)
listings["expected"] = np.exp(hedonic.fittedvalues)
listings["residual"] = hedonic.resid
typical = listings[(listings.room == "Entire home") & (listings.bedrooms == 2)].expected.median()
print(
    f"in dollars, for a typical two-bedroom home at ${typical:,.0f} a night: a pool ${typical * coef.loc['Pool', 'effect on price']:,.0f}, each km inland ${typical * np.expm1(coef.loc['Each km inland, rooms', 'coefficient'] + coef.loc['Each km inland, extra for entire homes', 'coefficient']):,.0f}, Marina ${typical * coef.loc['Marina', 'effect on price']:,.0f}"
)

# %% [markdown]
# > **Insight.** The model explains 77% of the variation in log price and recovers what was planted. An entire home
# > is worth about 49% more than a private room at the beach; each km inland costs a room 3% and an entire home
# > nearly 9%; a pool is worth 12%, Marina 16% and Old Port 11% over the inland neighbourhoods. For a typical
# > two-bedroom home at \$101 a night, that is \$12 for the pool, \$9 less per km inland and \$16 for a Marina
# > address.
# >
# > **Insight.** Superhost status is worth nothing on the price (0.4%, with an interval from −0.8% to 1.6%). It will
# > matter for occupancy instead.
# >
# > **Insight (the estimate against the truth).** Twelve of fourteen planted effects fall inside their 95%
# > intervals. The two that do not are the premium for an entire home, a little low, and the value of a bedroom,
# > a little high. Only entire homes have more than one bedroom, so the two are estimated from the same listings
# > and err in opposite directions together.
# >
# > **Insight.** A typical listing is priced 16% away from what its features justify. The rest of the notebook is
# > about that 16%.

# %% [markdown]
# ## 3 · Does the model travel, and is anything left on the map?
#
# Two questions about location.
#
# **How good is the model away from its training data?** The same models are scored twice by cross-validation:
# with listings assigned to folds at random, and with the city cut into twelve blocks of 3 km by 2.7 km and
# whole blocks held out. A gradient-boosted model that is given the coordinates is added, because a flexible
# model can memorise a place.
#
# **Is anything about location left in the residuals?** Moran's $I$ measures whether neighbours have similar
# residuals. With $w_{ij} = 1$ when $j$ is one of the eight nearest listings to $i$,
#
# $$I = \frac{n}{\sum_{ij} w_{ij}} \cdot \frac{\sum_{ij} w_{ij}\, e_i e_j}{\sum_i e_i^2}$$
#
# is near zero when residuals are scattered at random on the map, and its significance comes from shuffling
# them.


# %%
def morans_i(values: np.ndarray, xy: np.ndarray, k: int = 8, shuffles: int = 199, seed: int = 0) -> tuple[float, float]:
    """Moran's I with k-nearest-neighbour weights, and the share of shuffles with an I at least as large."""
    idx = NearestNeighbors(n_neighbors=k + 1).fit(xy).kneighbors(xy, return_distance=False)[:, 1:]
    e = values - values.mean()
    stat = lambda v: float((v[:, None] * v[idx]).sum() / k / (v**2).sum())
    observed, rng = stat(e), np.random.default_rng(seed)
    return observed, float(np.mean([stat(rng.permutation(e)) >= observed for _ in range(shuffles)]))


XY = listings[["x", "dist"]].to_numpy()
block = (np.minimum(listings.x // 3, 3) + 4 * np.minimum(listings.dist // (8 / 3), 2)).astype(int).to_numpy()
X_gbm = pd.get_dummies(
    listings[["room", "bedrooms", "dist", "x", "rating", "pool", "parking", "superhost", "nbhd"]], dtype=float
)
NO_PLACE = "log_price ~ C(room) + bedrooms + rating + C(pool) + C(parking) + C(superhost)"
NO_HOOD = "log_price ~ C(room, Treatment('Private room')) + bedrooms + dist + dist:entire + rating + C(pool) + C(parking) + C(superhost)"


def cv_error(kind: str, splitter, groups=None) -> float:
    """Median absolute error in dollars, out of fold."""
    errors = []
    for tr, te in splitter.split(listings, groups=groups):
        if kind == "boosted":
            pred = (
                HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0)
                .fit(X_gbm.iloc[tr], listings.log_price.iloc[tr])
                .predict(X_gbm.iloc[te])
            )
        else:
            pred = (
                smf.ols({"hedonic": FORMULA, "no neighbourhoods": NO_HOOD}[kind], listings.iloc[tr])
                .fit()
                .predict(listings.iloc[te])
            )
        errors.append(np.abs(np.exp(pred) - listings.price.iloc[te]))
    return float(np.median(np.concatenate(errors)))


random_cv, block_cv = KFold(6, shuffle=True, random_state=0), GroupKFold(6)
validation = pd.DataFrame(
    {
        "Hedonic regression": {
            "random folds": cv_error("hedonic", random_cv),
            "whole blocks held out": cv_error("hedonic", block_cv, block),
        },
        "Hedonic, distance only, no neighbourhoods": {
            "random folds": cv_error("no neighbourhoods", random_cv),
            "whole blocks held out": cv_error("no neighbourhoods", block_cv, block),
        },
        "Boosted trees with coordinates": {
            "random folds": cv_error("boosted", random_cv),
            "whole blocks held out": cv_error("boosted", block_cv, block),
        },
    }
).T
validation["worse by"] = validation["whole blocks held out"] / validation["random folds"] - 1
print("median absolute error, dollars a night:")
print(validation.to_string(float_format=lambda v: f"{v:,.2f}" if v > 1 else f"{v:+.1%}"))
moran = pd.DataFrame(
    {
        name: dict(zip(["Moran's I", "p-value"], morans_i(smf.ols(f, listings).fit().resid.to_numpy(), XY)))
        for name, f in (
            ("No location at all", NO_PLACE),
            ("Distance to the beach only", NO_HOOD),
            ("Distance and neighbourhood", FORMULA),
        )
    }
).T
print("\nare neighbours' residuals alike?")
print(moran.to_string(float_format=lambda v: f"{v:.3f}"))

# %% [markdown]
# > **Insight (an expectation that failed).** Holding out whole blocks of the city was expected to show that random
# > folds flatter the model. It does not: the hedonic model's typical error is \$11.97 a night with random folds
# > and \$12.01 with whole blocks held out. The boosted trees, which are given the coordinates and could have
# > memorised places, move from \$12.69 to \$12.76, and are worse than the regression either way.
# >
# > **Insight.** Moran's $I$ says why, and says it before any cross-validation is run. With no location in the
# > model, neighbours' residuals are strongly alike (0.43). With distance to the beach they are almost unrelated
# > (0.04), and with neighbourhoods added there is nothing left (−0.003, p = 0.74). What the model does not know
# > about a listing is not where it is. A model can only be flattered by its neighbours when the neighbours
# > share something the model has not been told.
# >
# > **Decision.** Use the regression, which is the more accurate model and the one whose coefficients can be read.
# > Keep the Moran check in the pipeline: the day it turns significant is the day blocked validation starts to
# > matter.

# %% [markdown]
# ## 4 · Are overpriced listings emptier? Across listings
#
# A listing's residual from the hedonic model is the usual measure of over- or under-pricing: how far its price
# sits from what its features justify. The obvious check is whether listings with a high residual have emptier
# calendars.

# %%
listings["gap_group"] = pd.qcut(listings.residual, 5, labels=["Cheapest fifth", "2", "3", "4", "Dearest fifth"])
across = listings.groupby("gap_group", observed=True).agg(
    residual=("residual", "mean"), price=("price", "mean"), occupancy=("occupancy", "mean"), revenue=("revenue", "mean")
)
across["true quality"] = hidden.quality.groupby(listings.gap_group, observed=True).mean()
across["true gap to fair price"] = hidden.host_gap.groupby(listings.gap_group, observed=True).mean()
print(across.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 5 else f"{v:,.0f}"))
naive = smf.ols("occupancy ~ residual + rating + C(superhost) + C(room)", listings).fit(cov_type="HC1")
print(
    f"\nacross listings: each 10% of price above the model's estimate goes with {naive.params['residual'] * 0.0953 * 100:+.2f} points of occupancy (SE {naive.bse['residual'] * 0.0953 * 100:.2f})"
)
print(
    f"what the residual is made of: correlation with quality {np.corrcoef(listings.residual, hidden.quality)[0, 1]:.2f}, with the host's gap {np.corrcoef(listings.residual, hidden.host_gap)[0, 1]:.2f}"
)

# %% [markdown]
# > **Insight.** Across listings, price above the estimate has no relation to occupancy: minus 0.01 points per 10%
# > of price, with a standard error of 0.12. The dearest fifth, priced 35% above the model, is exactly as full as
# > the cheapest fifth, priced 26% below (53% both), and earns nearly twice the revenue.
# >
# > **Insight.** The reason is in the two columns only the simulator has. The dearest fifth is three quarters of a
# > standard deviation better in quality, and priced 20% above its own fair price. The two cancel in the
# > occupancy. The residual correlates 0.83 with the host's mispricing and 0.55 with quality, and nothing in a
# > single cross-section separates them.

# %% [markdown]
# ## 5 · The same listing at different prices
#
# Every listing changes its price a little from month to month. Comparing a listing with itself removes
# everything that does not change, quality included. The model has an effect for each listing and for each
# month:
#
# $$\text{occupancy}_{i,m} = \alpha_i + \gamma_m + \beta \log p_{i,m} + \varepsilon_{i,m}$$
#
# estimated by subtracting each listing's own average and each month's average from both sides (the within
# estimator). $\beta$ is in points of occupancy per unit of log price, so $0.1\,\beta$ is the effect of a 10%
# price rise. Standard errors are clustered by listing. The estimate is then repeated within each fifth of the
# residual, since a kinked demand would show up as a different slope for dear and for cheap listings.


# %%
def within(frame: pd.DataFrame, y: str, x: str) -> tuple[float, float, int]:
    """Two-way fixed-effects slope of y on x (listing and month effects), with a standard error clustered by listing."""
    demean = lambda s: s - s.groupby(frame.listing).transform("mean") - s.groupby(frame.month).transform("mean") + s.mean()
    yd, xd = demean(frame[y]).to_numpy(), demean(frame[x]).to_numpy()
    beta = float(xd @ yd / (xd @ xd))
    score = pd.Series(xd * (yd - beta * xd)).groupby(frame.listing.to_numpy()).sum().to_numpy()
    g = len(score)
    return beta, float(np.sqrt(g / (g - 1) * (score**2).sum()) / (xd @ xd)), g


panel["occupancy"], panel["log_price"] = panel.nights / 30, np.log(panel.price)
panel = panel.merge(listings[["listing", "gap_group", "residual"]], on="listing")
beta_all, se_all, _ = within(panel, "occupancy", "log_price")
print(
    f"within listings: a 10% price rise changes occupancy by {beta_all * 0.0953 * 100:+.2f} points (SE {se_all * 0.0953 * 100:.2f}); across listings the figure was {naive.params['residual'] * 0.0953 * 100:+.2f}"
)
rows = {}
for group, f in panel.groupby("gap_group", observed=True):
    b, se, g = within(f, "occupancy", "log_price")
    occ = f.occupancy.mean()
    rows[group] = {
        "listings": g,
        "occupancy": occ,
        "points of occupancy per 10% of price": b * 0.0953 * 100,
        "se": se * 0.0953 * 100,
        "elasticity of occupancy": b / occ,
        "revenue change from +10%": np.expm1(0.0953) + (1 + np.expm1(0.0953)) * b * 0.0953 / occ,
    }
by_group = pd.DataFrame(rows).T
true_slope = pd.Series(
    {
        g: float(
            np.mean(-np.where(hidden.host_gap[listings.gap_group == g].to_numpy()[:, None] > 0, K_ABOVE, K_BELOW) * 0.24)
        )
        for g in by_group.index
    }
)  # logistic slope at about 60% occupancy
by_group["share truly above fair price"] = (hidden.host_gap > 0).groupby(listings.gap_group, observed=True).mean()
print()
print(by_group.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 20 else f"{v:,.0f}"))

# %% [markdown]
# > **Insight.** Within a listing, a 10% price rise costs 5.9 points of occupancy, with a standard error of 0.06.
# > Across listings the same number was zero. Comparing a listing with itself removes its quality, and what is
# > left is what the price does.
# >
# > **Insight.** The effect is not the same for everyone. In the cheapest fifth a 10% rise costs 3.3 points and
# > raises revenue by 3.2%. In the dearest fifth it costs 8.4 points and lowers revenue by 7.3%. The kink in
# > demand shows up as a slope that steepens across the fifths: 4% of the cheapest fifth is truly above its fair
# > price, and 96% of the dearest.

# %% [markdown]
# ## 6 · Pricing rules, scored against the truth
#
# Revenue is price times nights. A price rise of 10% pays when occupancy falls by less than about 9% of itself.
# Four rules are compared:
#
# 1. **Raise every price by 10%**, which is what the comparison across listings suggests.
# 2. **Move with the evidence**: cut 10% in the fifths where the within-listing estimate says a rise loses
#    revenue, raise 10% where it says a rise gains, hold elsewhere.
# 3. **Move only where the evidence is strong**: the same, but hold wherever the predicted gain is under 3%.
# 4. **What a host who knew the fair price would do**: move each price to it. Only the simulator can score this.
#
# Each rule is scored on expected revenue over the twelve months, using the simulator's own demand.


# %%
def revenue_under(multiplier: np.ndarray) -> np.ndarray:
    """Expected annual revenue per listing if every monthly price is multiplied by `multiplier` (one value per listing)."""
    h = hidden.set_index("listing")
    gap = (h.host_gap.to_numpy() + np.log(multiplier))[:, None]
    occ = occupancy(
        h.quality.to_numpy()[:, None],
        listings.rating.to_numpy()[:, None],
        (listings.superhost == "Yes").to_numpy()[:, None],
        gap,
        SEASON[None, :],
    )
    return (np.exp(h.fair.to_numpy() + gap[:, 0])[:, None] * 30 * occ).sum(axis=1)


base_revenue = revenue_under(np.ones(len(listings)))
advice = by_group["revenue change from +10%"]
move = (
    listings.gap_group.map(lambda g: 1.10 if advice[g] > 0.01 else (1 / 1.10 if advice[g] < -0.01 else 1.0))
    .astype(float)
    .to_numpy()
)
strong = (
    listings.gap_group.map(lambda g: 1.10 if advice[g] > 0.03 else (1 / 1.10 if advice[g] < -0.03 else 1.0))
    .astype(float)
    .to_numpy()
)
RULES = {
    "Raise every price by 10%": np.full(len(listings), 1.10),
    "Move with the within-listing evidence": move,
    "Move only where the predicted gain is above 3%": strong,
    "Each listing at its fair price (simulator only)": np.exp(-hidden.host_gap.to_numpy()),
}
predicted = {
    "Raise every price by 10%": float(
        np.expm1(0.0953) + 1.10 * naive.params["residual"] * 0.0953 / listings.occupancy.mean()
    ),
    "Move with the within-listing evidence": float(
        np.average(
            np.where(
                move > 1,
                advice.reindex(listings.gap_group).to_numpy(),
                np.where(move < 1, -advice.reindex(listings.gap_group).to_numpy() / 1.1, 0.0),
            ),
            weights=listings.revenue,
        )
    ),
}
rules = pd.DataFrame(
    {
        name: {
            "revenue change, truth": revenue_under(m).sum() / base_revenue.sum() - 1,
            "dollars a year": revenue_under(m).sum() - base_revenue.sum(),
            "listings that gain": float(np.mean(revenue_under(m) > base_revenue + 1)),
            "listings that lose": float(np.mean(revenue_under(m) < base_revenue - 1)),
            "revenue change, as the analysis predicted": predicted.get(name, np.nan),
        }
        for name, m in RULES.items()
    }
).T
print(
    f"what the rule does, by fifth of the residual: "
    + ", ".join(f"{g}: {'raise' if advice[g] > 0.01 else 'cut' if advice[g] < -0.01 else 'hold'}" for g in advice.index)
)
print(rules.to_string(float_format=lambda v: f"{v:+.3f}" if abs(v) < 5 else f"{v:,.0f}"))
moved = revenue_under(move)
by_fifth = pd.DataFrame(
    {
        "advice": ["raise 10%" if advice[g] > 0.01 else "cut 10%" if advice[g] < -0.01 else "hold" for g in advice.index],
        "predicted": [
            advice[g] if advice[g] > 0.01 else -advice[g] / 1.1 if advice[g] < -0.01 else 0.0 for g in advice.index
        ],
        "truth": [
            moved[(listings.gap_group == g).to_numpy()].sum() / base_revenue[(listings.gap_group == g).to_numpy()].sum() - 1
            for g in advice.index
        ],
    },
    index=advice.index,
)
print()
print(by_fifth.to_string(float_format=lambda v: f"{v:+.3f}"))
STEPS = np.round(np.arange(-0.20, 0.2001, 0.05), 2)
curves = pd.DataFrame(
    {
        g: [
            revenue_under(np.where(listings.gap_group == g, 1 + s, 1.0))[(listings.gap_group == g).to_numpy()].sum()
            / base_revenue[(listings.gap_group == g).to_numpy()].sum()
            - 1
            for s in STEPS
        ]
        for g in ("Cheapest fifth", "3", "Dearest fifth")
    },
    index=STEPS,
)
curves_est = pd.DataFrame(
    {
        g: [(1 + s) * (1 + by_group.loc[g, "elasticity of occupancy"] * np.log1p(s)) - 1 for s in STEPS]
        for g in curves.columns
    },
    index=STEPS,
)
print("\nrevenue change by price move, truth (first three columns) and as estimated within listings (last three):")
print(pd.concat([curves, curves_est.add_suffix(", est.")], axis=1).to_string(float_format=lambda v: f"{v:+.3f}"))

# %% [markdown]
# > **Insight.** Raising every price by 10%, the advice of the comparison across listings, was predicted to add 10%
# > to revenue. It loses 3.9%, \$4.5 million a year, and 61% of listings are worse off.
# >
# > **Insight.** Moving with the within-listing evidence gains 1.8%, \$2.0 million a year. The analysis predicted
# > 3.6%. It is right at the two ends: the cheapest fifth gains 2.9% from a rise (3.2% predicted) and the dearest
# > gains 5.1% from a cut (6.6% predicted).
# >
# > **Insight (where the rule is wrong).** Next to the middle it fails. For the second fifth the estimate says a
# > rise gains 1.4% and the truth is a loss of 0.6%. For the middle fifth it says a cut gains 1.4% and the truth
# > is a loss of 1.5%. These are the listings nearest their fair price, some just above and some just below, and
# > one straight line fitted through a kink describes neither kind. The same happens with larger moves: the
# > estimate says a 20% rise gains the cheapest fifth 5.7%, and the truth is 2.6%, because the rise carries them
# > past the kink.
# >
# > **Insight.** Acting only where the predicted gain is above 3% leaves those two fifths alone and does better
# > with less: 2.2% of revenue, \$2.5 million, with 18% of listings worse off instead of 39%. A host who knew each
# > listing's fair price would gain 11.0%, \$12.7 million. No rule by fifths gets near that. The rest needs a
# > price test per listing, not a better regression.
# >
# > **Decision.** Advise the dearest two fifths to cut by 10% and the cheapest fifth to raise by 10%, and tell the
# > rest to hold. Do not publish a single "raise" or "cut" message. For any host who wants more than a rule of
# > thumb, the tool is a two-month price test on their own listing, and the platform already has the calendar
# > to run it.

# %% [markdown]
# ## 7 · Tests


# %%
def test_market_is_built_as_stated():
    assert len(panel) == 12 * len(listings) and panel.nights.between(0, 30).all() and listings.occupancy.between(0, 1).all()
    assert np.allclose(listings.revenue, (panel.price * panel.nights).groupby(panel.listing).sum())
    assert set(listings[listings.dist <= 3.5].nbhd) == set(HOODS[0]) and set(listings[listings.dist > 3.5].nbhd) == set(
        HOODS[1]
    )


def test_occupancy_is_kinked_at_the_fair_price():
    lo, mid, hi = (float(occupancy(0.0, 4.5, 0, g, 0.0)) for g in (-0.1, 0.0, 0.1))
    assert lo > mid > hi and (mid - hi) > 2.5 * (lo - mid)


def test_morans_i_is_zero_for_noise_and_large_for_a_gradient():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 10, (1500, 2))
    i_noise, p_noise = morans_i(rng.normal(size=1500), xy, shuffles=99)
    i_trend, p_trend = morans_i(xy[:, 0] + rng.normal(0, 1, 1500), xy, shuffles=99)
    assert abs(i_noise) < 0.05 and p_noise > 0.05 and i_trend > 0.5 and p_trend < 0.02


def test_within_estimator_matches_dummy_variable_regression():
    sample = panel[panel.listing < 150]
    ref = smf.ols("occupancy ~ log_price + C(listing) + C(month)", sample).fit()
    b, se, g = within(sample, "occupancy", "log_price")
    assert b == pytest.approx(ref.params["log_price"], rel=1e-8) and g == 150
    clustered = smf.ols("occupancy ~ log_price + C(listing) + C(month)", sample).fit(
        cov_type="cluster", cov_kwds={"groups": sample.listing}
    )
    assert se == pytest.approx(clustered.bse["log_price"], rel=0.10)


def test_within_estimator_removes_a_listing_level_confounder():
    rng = np.random.default_rng(2)
    q = np.repeat(rng.normal(0, 1, 800), 12)
    f = pd.DataFrame({"listing": np.repeat(np.arange(800), 12), "month": np.tile(np.arange(12), 800)})
    f["lp"] = 0.5 * q + rng.normal(0, 0.1, len(f))
    f["y"] = 2.0 * q - 0.7 * f.lp + rng.normal(0, 0.05, len(f))
    assert within(f, "y", "lp")[0] == pytest.approx(-0.7, abs=0.02) and smf.ols("y ~ lp", f).fit().params["lp"] > 2


def test_revenue_under_no_change_is_the_expected_revenue_of_the_data():
    assert base_revenue.sum() == pytest.approx(listings.revenue.sum(), rel=0.02)
    assert (revenue_under(np.exp(-hidden.host_gap.to_numpy())) >= base_revenue * 0.97).mean() > 0.95


def test_blocks_are_whole_areas():
    assert len(np.unique(block)) == 12
    for tr, te in block_cv.split(listings, groups=block):
        assert not set(block[tr]) & set(block[te])


# The tests below pin the claims made in the text.


def test_claim_the_hedonic_model_recovers_what_was_planted():
    assert coef["planted inside"].sum() >= 12 and 0.72 < hedonic.rsquared < 0.82
    assert (
        coef.loc["Superhost", "low"] < 0 < coef.loc["Superhost", "high"]
        and coef.loc["Each km inland, extra for entire homes", "high"] < -0.03
    )


def test_claim_blocked_validation_changes_nothing_and_moran_says_why():
    assert (
        validation["worse by"].abs().max() < 0.03
        and validation.loc["Hedonic regression", "random folds"]
        < validation.loc["Boosted trees with coordinates", "random folds"]
    )
    assert (
        moran.loc["No location at all", "Moran's I"] > 0.3
        and abs(moran.loc["Distance and neighbourhood", "Moran's I"]) < 0.02
        and moran.loc["Distance and neighbourhood", "p-value"] > 0.05
    )


def test_claim_across_listings_price_and_occupancy_are_unrelated():
    assert abs(naive.params["residual"]) < 2 * naive.bse["residual"]
    assert (
        abs(across.occupancy.iloc[0] - across.occupancy.iloc[-1]) < 0.01
        and across["true quality"].iloc[-1] > 0.6
        and across["true gap to fair price"].iloc[-1] > 0.15
    )


def test_claim_within_listings_price_empties_the_calendar_and_more_so_for_dear_listings():
    assert beta_all * 0.0953 * 100 < -5 and abs(beta_all) > 50 * se_all
    slope = by_group["points of occupancy per 10% of price"]
    assert slope.is_monotonic_decreasing and slope.iloc[-1] < 2 * slope.iloc[0]
    assert by_group["revenue change from +10%"].iloc[0] > 0.02 and by_group["revenue change from +10%"].iloc[-1] < -0.05


def test_claim_the_pricing_rules():
    truth_ = rules["revenue change, truth"]
    assert (
        truth_["Raise every price by 10%"] < -0.02
        and rules.loc["Raise every price by 10%", "revenue change, as the analysis predicted"] > 0.08
    )
    assert (
        0
        < truth_["Move with the within-listing evidence"]
        < rules.loc["Move with the within-listing evidence", "revenue change, as the analysis predicted"]
    )
    assert (
        truth_["Each listing at its fair price (simulator only)"]
        > 3 * truth_["Move only where the predicted gain is above 3%"]
    )
    assert truth_["Move only where the predicted gain is above 3%"] > truth_["Move with the within-listing evidence"]
    assert (
        by_fifth.loc["3", "truth"] < 0 < by_fifth.loc["Dearest fifth", "truth"]
        and by_fifth.loc["2", "truth"] < 0 < by_fifth.loc["Cheapest fifth", "truth"]
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 8 · Limitations
#
# - **Hosts in the simulation change prices at random.** That is what makes the within-listing comparison clean.
#   Real hosts raise prices when they expect demand, which biases the same estimate towards zero. A real study
#   needs price changes that are not responses to demand: an experiment, or a rule change that moved prices.
# - **One city, one year, monthly data.** Events, weekends and lead times are averaged away. The season is common
#   to all listings here; in a real city it differs by neighbourhood and type.
# - **A straight line through a kink.** The within-listing model has one slope per fifth. The truth has two slopes
#   per listing and a kink whose position nobody observes. The rule is therefore safe only for small moves.
# - **Quality is assumed fixed.** A listing that was renovated mid-year changes its quality and its price
#   together, and the listing effect no longer removes it.
# - **Revenue is not profit.** Cleaning costs and the host's time rise with occupancy, which shifts the best price
#   upwards for everyone.
# - **Simulated data.** The planted coefficients and the scoring of the rules exist only because the market was
#   generated. The value of the exercise is knowing which of the three readings of the data to trust when it
#   is not.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
sample = listings.sample(1200, random_state=1).sort_values("listing")
monthly_occ = (
    panel[panel.listing.isin(sample.listing)]
    .pivot(index="listing", columns="month", values="occupancy")
    .loc[sample.listing]
)
scatter = panel.sample(1500, random_state=2)
demean = lambda s: s - s.groupby(panel.listing).transform("mean") - s.groupby(panel.month).transform("mean") + s.mean()
results = {
    "listings": int(len(listings)),
    "listing_months": int(len(panel)),
    "median_price": float(listings.price.median()),
    "occupancy": float(listings.occupancy.mean()),
    "revenue": float(listings.revenue.sum()),
    "r2": float(hedonic.rsquared),
    "typical_gap": float(np.expm1(hedonic.resid.abs().median())),
    "coef": records(coef, "feature"),
    "params": {k: float(v) for k, v in hedonic.params.items()},
    "typical_home": float(typical),
    "validation": records(validation, "model"),
    "moran": records(moran, "model"),
    "across": records(across, "fifth"),
    "naive": {"points": float(naive.params["residual"] * 0.0953 * 100), "se": float(naive.bse["residual"] * 0.0953 * 100)},
    "residual_corr": {
        "quality": float(np.corrcoef(listings.residual, hidden.quality)[0, 1]),
        "gap": float(np.corrcoef(listings.residual, hidden.host_gap)[0, 1]),
    },
    "within": {"points": float(beta_all * 0.0953 * 100), "se": float(se_all * 0.0953 * 100)},
    "by_group": records(by_group, "fifth"),
    "rules": records(rules, "rule"),
    "by_fifth": records(by_fifth, "fifth"),
    "steps": STEPS.tolist(),
    "curves": {g: curves[g].tolist() for g in curves},
    "curves_estimated": {g: curves_est[g].tolist() for g in curves_est},
    "map": {
        "x": sample.x.round(2).tolist(),
        "y": sample.dist.round(2).tolist(),
        "price": sample.price.tolist(),
        "residual": sample.residual.round(3).tolist(),
        "occupancy": {int(m): monthly_occ[m].round(2).tolist() for m in monthly_occ},
    },
    "scatter": {
        "across_x": listings.residual.sample(1500, random_state=3).round(3).tolist(),
        "across_y": listings.occupancy.sample(1500, random_state=3).round(3).tolist(),
        "within_x": demean(panel.log_price)[scatter.index].round(3).tolist(),
        "within_y": demean(panel.occupancy)[scatter.index].round(3).tolist(),
        "group": scatter.gap_group.astype(str).tolist(),
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da07_rentals.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | statsmodels {version('statsmodels')} | scikit-learn {version('scikit-learn')} | ran in {time.time() - T0:.0f} s"
)
