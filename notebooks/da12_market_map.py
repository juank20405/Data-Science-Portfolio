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
# # Where to open the next three stores
#
# **Question.** A retailer has four stores in a metro area. Which neighbourhoods are underserved, and where would
# three new stores win the most customers?
#
# **Why the obvious analysis fails.**
#
# - **"Open where the fewest households are customers."** A low share has three causes: no store nearby, a rival
#   next door, or a neighbourhood that buys little. Only the first is an opening.
# - **"Open where the most households are."** That is the old centre, where three of the four stores stand. How
#   many of a new store's customers would come from our own stores depends on how saturated the centre is. That
#   has to be measured. Here it was expected to rule the centre out, and it did not.
# - **"A new store will do what the average store does."** A store's own sales say nothing about how many of its
#   customers used to shop at the store down the road.
#
# **Approach.**
#
# 1. Simulate a metro area of 140 zones with a choice model: each household picks one of our stores, a rival, or
#    nobody, by distance and appeal.
# 2. Fit that model by maximum likelihood from loyalty-card counts by zone and store.
# 3. Backtest it on the store that opened last year: fit on the year before, predict the opening and what it took
#    from the other stores, and compare with what happened.
# 4. Map what a store would add in every zone, net of what it takes from our own stores.
# 5. Choose three sites five ways, find the best three by trying every combination, and score all of them against
#    the simulator's truth.
# 6. Ask how sure the choice is, given the uncertainty in the model.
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
from statsmodels.tools.numdiff import approx_hess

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
# ## 1 · A metro area and a model of where people shop
#
# A household in zone $i$ chooses among our stores $j$, the rival's stores $c$ and buying from neither. The
# attraction of a store falls with distance $d$, and the share of the zone's households that shop at our store
# $j$ is
#
# $$P_{ij} = \frac{a_j\, e^{-d_{ij}/\lambda}}
# {\sum_k a_k\, e^{-d_{ik}/\lambda} \;+\; r \sum_c e^{-d_{ic}/\lambda} \;+\; e^{\,u_0 - \gamma\,\text{income}_i - t_i}}$$
#
# with $a_j$ the appeal of the store, $\lambda$ how far people will travel, $r$ the appeal of a rival store,
# $u_0$ the pull of not buying at all, $\gamma$ the effect of income and $t_i$ a local taste that no variable
# records. This is a Huff model with an outside option. A new store adds a term to the denominator of every other
# store, which is how it takes customers from them.
#
# The chain has three older stores around the old centre and a fourth, East, opened at the start of 2025. The
# rival has three. Loyalty cards give customers by zone and store for 2024 and 2025.

# %%
NX, NY, KM = 14, 10, 1.5
TRUE = {"lam": 2.2, "u0": 1.5, "gamma": 0.4, "rival": 1.1}
OWN = pd.DataFrame(
    {"x": [3, 5, 4, 7], "y": [4, 3, 6, 5], "appeal": [1.0, 1.2, 0.8, 1.0], "opened": [2015, 2017, 2019, 2025]},
    index=["Centre", "Market", "North", "East"],
)
RIVALS = pd.DataFrame({"x": [10, 11, 2], "y": [6, 2, 8]}, index=["Rival A", "Rival B", "Rival C"])
TASTE_SD = 0.25


def make_zones(seed: int = 1212) -> pd.DataFrame:
    """The 140 zones: households, an income index, and the local taste only the simulator knows."""
    rng = np.random.default_rng(seed)
    gx, gy = (g.ravel() for g in np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij"))
    bump = lambda cx, cy, s: np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * s * s))
    hh = (40 + 5200 * bump(4, 4, 2.2) + 3600 * bump(10.5, 6.5, 1.6) + 2600 * bump(11, 1.5, 1.3)) * rng.lognormal(
        0, 0.25, NX * NY
    )
    stores = set(zip(OWN.x, OWN.y)) | set(zip(RIVALS.x, RIVALS.y))
    central = [i for i in range(NX * NY) if np.hypot(gx[i] - 4.5, gy[i] - 4.5) < 3.2 and (gx[i], gy[i]) not in stores]
    hh[rng.choice(central, 12, replace=False)] = rng.integers(25, 80, 12)  # parks and industrial blocks
    centres = {"Old centre": (4, 4), "East": (10.5, 6.5), "South-east": (11, 1.5)}
    nearest = np.array([[np.hypot(gx - cx, gy - cy) for cx, cy in centres.values()]]).squeeze().T
    return pd.DataFrame(
        {
            "zone": [f"{chr(65 + y)}{x + 1}" for x, y in zip(gx, gy)],
            "x": gx,
            "y": gy,
            "households": hh.round().astype(int),
            "income": np.clip(rng.normal(0, 1, NX * NY) * 0.6 + 0.8 * bump(10.5, 6.5, 2.5) - 0.2, -1.5, 1.8).round(2),
            "district": np.where(nearest.min(axis=1) < 3.5, np.array(list(centres))[nearest.argmin(axis=1)], "Outskirts"),
            "taste": rng.normal(0, TASTE_SD, NX * NY),
        }
    )


ZONES = make_zones()
H = ZONES.households.to_numpy()
XY = ZONES[["x", "y"]].to_numpy(dtype=float)
distance = lambda points: np.hypot(
    XY[:, [0]] - np.asarray(points, dtype=float)[:, 0], XY[:, [1]] - np.asarray(points, dtype=float)[:, 1]
)
D_RIVAL = distance(RIVALS[["x", "y"]].to_numpy())


def choice_shares(theta: dict, appeal: np.ndarray, own_xy: np.ndarray, taste=None) -> np.ndarray:
    """Share of each zone's households that shop at each of our stores (zones by stores)."""
    pull = np.asarray(appeal) * np.exp(-distance(own_xy) / theta["lam"])
    rival = theta["rival"] * np.exp(-D_RIVAL / theta["lam"]).sum(axis=1)
    nobody = np.exp(theta["u0"] - theta["gamma"] * ZONES.income.to_numpy() - (0 if taste is None else taste))
    return pull / (pull.sum(axis=1) + rival + nobody)[:, None]


def draw_customers(stores: pd.DataFrame, rng) -> pd.DataFrame:
    """Loyalty-card customers by zone and store for one year."""
    P = choice_shares(TRUE, stores.appeal.to_numpy(), stores[["x", "y"]].to_numpy(), ZONES.taste.to_numpy())
    counts = np.vstack([rng.multinomial(h, np.r_[p, 1 - p.sum()])[:-1] for h, p in zip(H, P)])
    return pd.DataFrame(counts, columns=stores.index)


rng = np.random.default_rng(12)
CUSTOMERS = {2024: draw_customers(OWN[OWN.opened < 2025], rng), 2025: draw_customers(OWN, rng)}
ZONES["customers"] = CUSTOMERS[2025].sum(axis=1)
ZONES["share"] = ZONES.customers / ZONES.households
ZONES["km_to_store"] = (distance(OWN[["x", "y"]].to_numpy()).min(axis=1) * KM).round(1)
ZONES["km_to_rival"] = (D_RIVAL.min(axis=1) * KM).round(1)
by_store = pd.DataFrame({y: c.sum() for y, c in CUSTOMERS.items()}).reindex(OWN.index)
by_store["change"] = by_store[2025] / by_store[2024] - 1
print(
    f"{len(ZONES)} zones, {H.sum():,} households; customers {by_store[2024].sum():,.0f} in 2024 and {by_store[2025].sum():,.0f} in 2025"
)
display(by_store)
display(ZONES.drop(columns="taste").sample(6, random_state=1))

# %% [markdown]
# ## 2 · Fitting the model
#
# For each zone the data are the counts $n_{ij}$ at each store and the $H_i - \sum_j n_{ij}$ households that are
# not customers. The log-likelihood is multinomial:
#
# $$\ell(\theta) = \sum_i \Big[\sum_j n_{ij} \log P_{ij}(\theta) + \big(H_i - \textstyle\sum_j n_{ij}\big)
# \log\big(1 - \textstyle\sum_j P_{ij}(\theta)\big)\Big]$$
#
# The rival's customers are never seen. Its appeal is identified anyway, by the customers we do not have in the
# zones around its stores. The local taste $t_i$ is not in the model, so counts vary more than a multinomial
# allows; the standard errors are widened by the Pearson dispersion $\hat\phi$.

# %%
NAMES = ["lam", "u0", "gamma", "rival"]


def unpack(v: np.ndarray, n_stores: int) -> tuple[dict, np.ndarray]:
    """Parameter vector to (theta, appeals). The first store's appeal is fixed at 1."""
    return {"lam": np.exp(v[0]), "u0": v[1], "gamma": v[2], "rival": np.exp(v[3])}, np.r_[1.0, np.exp(v[4 : 3 + n_stores])]


def negative_loglik(v: np.ndarray, counts: np.ndarray, own_xy: np.ndarray) -> float:
    theta, appeal = unpack(v, counts.shape[1])
    P = choice_shares(theta, appeal, own_xy)
    return -float((counts * np.log(P)).sum() + ((H - counts.sum(axis=1)) * np.log(1 - P.sum(axis=1))).sum())


def fit_model(counts: pd.DataFrame, stores: pd.DataFrame) -> dict:
    """Maximum-likelihood fit, with a covariance widened for overdispersion."""
    n, own_xy = counts.shape[1], stores[["x", "y"]].to_numpy()
    start = np.r_[np.log(2.0), 1.0, 0.0, 0.0, np.zeros(n - 1)]
    best = optimize.minimize(negative_loglik, start, args=(counts.to_numpy(), own_xy), method="BFGS")
    theta, appeal = unpack(best.x, n)
    expected = H[:, None] * choice_shares(theta, appeal, own_xy)
    cells = np.c_[counts.to_numpy(), H - counts.to_numpy().sum(axis=1)], np.c_[expected, H - expected.sum(axis=1)]
    dispersion = float(((cells[0] - cells[1]) ** 2 / cells[1]).sum() / (cells[0].size - len(H) - len(best.x)))
    cov = np.linalg.inv(approx_hess(best.x, negative_loglik, args=(counts.to_numpy(), own_xy))) * max(dispersion, 1.0)
    return {
        "v": best.x,
        "theta": theta,
        "appeal": pd.Series(appeal, stores.index),
        "cov": cov,
        "dispersion": dispersion,
        "stores": stores,
    }


model = fit_model(CUSTOMERS[2025], OWN)
se = np.sqrt(np.diag(model["cov"]))
estimates = pd.DataFrame(
    {
        "estimate": [
            model["theta"]["lam"] * KM,
            model["theta"]["u0"],
            model["theta"]["gamma"],
            model["theta"]["rival"],
            *model["appeal"].iloc[1:],
        ],
        "low": [
            np.exp(model["v"][0] - 1.96 * se[0]) * KM,
            model["v"][1] - 1.96 * se[1],
            model["v"][2] - 1.96 * se[2],
            *np.exp(model["v"][3:] - 1.96 * se[3:]),
        ],
        "high": [
            np.exp(model["v"][0] + 1.96 * se[0]) * KM,
            model["v"][1] + 1.96 * se[1],
            model["v"][2] + 1.96 * se[2],
            *np.exp(model["v"][3:] + 1.96 * se[3:]),
        ],
        "planted": [TRUE["lam"] * KM, TRUE["u0"], TRUE["gamma"], TRUE["rival"], *OWN.appeal.iloc[1:]],
    },
    index=[
        "distance at which pull falls to 37% (km)",
        "pull of buying from nobody",
        "effect of income",
        "appeal of a rival store",
        *[f"appeal of {s}" for s in OWN.index[1:]],
    ],
)
estimates["planted inside"] = (estimates.low <= estimates.planted) & (estimates.planted <= estimates.high)
display(estimates)
print(f"dispersion: {model['dispersion']:.1f} times the variance a multinomial allows")

# %% [markdown]
# > **Insight.** All seven planted values are inside their intervals. How far people will travel is pinned down
# > tightly: the pull of a store falls to 37% at 3.3 km (3.2 to 3.4). The appeal of a rival store is not: 1.25,
# > anywhere from 0.82 to 1.92, because it is inferred only from the customers we do not have around its stores.
#
# > **Insight.** The counts vary 2.9 times more than a multinomial allows. Without the correction every interval
# > above would be 1.7 times too narrow.

# %% [markdown]
# ## 3 · The backtest: last year's opening
#
# Before the model is asked about three new stores, it is asked about the one that already opened. Fitted on 2024
# only, with three stores, it predicts 2025: the customers of East, taken as a store of average appeal, and the
# customers each older store keeps. The forecast most planning decks would make is next to it: East will do what
# the average store did, and the others will not notice.

# %%
before = fit_model(CUSTOMERS[2024], OWN[OWN.opened < 2025])
appeal_2025 = np.r_[before["appeal"].to_numpy(), 1.0]  # East assumed to be an average store
predicted = pd.Series(
    (H[:, None] * choice_shares(before["theta"], appeal_2025, OWN[["x", "y"]].to_numpy())).sum(axis=0), OWN.index
)
naive = pd.Series([*by_store[2024].iloc[:3], by_store[2024].iloc[:3].mean()], OWN.index)
backtest = pd.DataFrame(
    {
        "2024": by_store[2024],
        "2025, actual": by_store[2025],
        "2025, model fitted on 2024": predicted,
        "2025, average-store forecast": naive,
    }
)
backtest.loc["All stores"] = backtest.sum()
backtest["model error"] = backtest["2025, model fitted on 2024"] / backtest["2025, actual"] - 1
backtest["average-store error"] = backtest["2025, average-store forecast"] / backtest["2025, actual"] - 1
display(backtest)
old = OWN.index[:3]
taken = {
    "actual": by_store.loc[old, 2024].sum() - by_store.loc[old, 2025].sum(),
    "model": by_store.loc[old, 2024].sum() - predicted[old].sum(),
}
net_actual = by_store[2025].sum() - by_store[2024].sum()
print(
    f"East won {by_store.loc['East', 2025]:,.0f} customers; the three older stores lost {taken['actual']:,.0f} (the model said {taken['model']:,.0f})"
)
print(
    f"net gain for the chain: {net_actual:,.0f}, which is {net_actual / by_store.loc['East', 2025]:.0%} of East's customers"
)

# %% [markdown]
# > **Insight.** Fitted on 2024 alone, the model put East at 7,106 customers. It had 7,160. The model said the
# > three older stores would lose 841 customers between them. They lost 918. Every store is within 1.6%.
#
# > **Insight.** The average-store forecast was 4% high for East and 4% to 5% high for each older store, because it
# > cannot move a customer from one store to another. In this market that error is small: the chain's net gain
# > from East was 87% of East's own customers.

# %% [markdown]
# ## 4 · What a store would add, zone by zone
#
# For a candidate zone, the **gross** figure is the customers a standard store there would have. The **net** figure
# is what the chain gains: the gross figure minus what the new store takes from the four we have. Net is the
# number that answers "underserved". It is high where many households are far from us and not next to a rival.


# %%
CANDIDATES = np.array(
    [i for i in range(len(ZONES)) if (ZONES.x[i], ZONES.y[i]) not in set(zip(OWN.x, OWN.y)) | set(zip(RIVALS.x, RIVALS.y))]
)
D_CAND = distance(XY[CANDIDATES])


def parts(theta: dict, appeal: np.ndarray, taste=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pull of our stores on each zone, pull of everything else, and the pull a new store would add from each site."""
    own = (np.asarray(appeal) * np.exp(-distance(OWN[["x", "y"]].to_numpy()) / theta["lam"])).sum(axis=1)
    other = theta["rival"] * np.exp(-D_RIVAL / theta["lam"]).sum(axis=1) + np.exp(
        theta["u0"] - theta["gamma"] * ZONES.income.to_numpy() - (0 if taste is None else taste)
    )
    return own, other, np.exp(-D_CAND / theta["lam"])


def surfaces(own: np.ndarray, other: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Net and gross customers of one more standard store, for every candidate site."""
    now = own / (own + other)
    net = (H[:, None] * ((own[:, None] + V) / (own[:, None] + V + other[:, None]) - now[:, None])).sum(axis=0)
    gross = (H[:, None] * V / (own[:, None] + V + other[:, None])).sum(axis=0)
    return net, gross


def evaluate(sites, own: np.ndarray, other: np.ndarray, V: np.ndarray) -> dict:
    """Customers gained by the chain and customers of the new stores, for a set of sites (indices into CANDIDATES)."""
    added = V[:, list(sites)].sum(axis=1)
    gross = float((H * added / (own + added + other)).sum())
    net = float((H * ((own + added) / (own + added + other) - own / (own + other))).sum())
    return {"net": net, "gross": gross, "taken from our own stores": 1 - net / gross if gross else 0.0}


def greedy(own: np.ndarray, other: np.ndarray, V: np.ndarray, k: int = 3, by: str = "net") -> list[int]:
    """Add one store at a time, each where it adds most (net) or sells most (gross)."""
    sites, own = [], own.copy()
    for _ in range(k):
        score = surfaces(own, other, V)[0 if by == "net" else 1]
        score[sites] = -np.inf
        sites.append(int(score.argmax()))
        own = own + V[:, sites[-1]]
    return sites


FITTED = parts(model["theta"], model["appeal"].to_numpy())
TRUTH = parts(TRUE, OWN.appeal.to_numpy(), ZONES.taste.to_numpy())
net_surface, gross_surface = surfaces(*FITTED)
ZONES["net"], ZONES["gross"] = np.nan, np.nan
ZONES.loc[CANDIDATES, "net"], ZONES.loc[CANDIDATES, "gross"] = net_surface, gross_surface
big = ZONES[ZONES.households >= 300]
cols = ["zone", "district", "households", "share", "km_to_store", "km_to_rival", "net"]
lowest_share = big.nsmallest(8, "share")[cols].assign(
    rank_by_net=big.net.rank(ascending=False).loc[big.nsmallest(8, "share").index].astype(int)
)
highest_net = big.nlargest(8, "net")[cols].assign(
    rank_by_share=big.share.rank().loc[big.nlargest(8, "net").index].astype(int)
)
display(lowest_share.style.format({"share": "{:.1%}", "net": "{:,.0f}", "households": "{:,.0f}"}))
display(highest_net.style.format({"share": "{:.1%}", "net": "{:,.0f}", "households": "{:,.0f}"}))
overlap = len(set(big.nsmallest(20, "share").index) & set(big.nlargest(20, "net").index))
print(
    f"zones with at least 300 households: {len(big)}; of the 20 with the lowest share, {overlap} are among the 20 where a store would add most"
)
print(
    f"rank correlation between a low share and what a store would add: {(-big.share).corr(big.net, method='spearman'):.2f}"
)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
grid = lambda col: ZONES.pivot(index="y", columns="x", values=col).to_numpy()
for a, (col, title) in zip(
    ax, [("households", "Households"), ("share", "Share that are customers"), ("net", "Customers a store here would add")]
):
    a.imshow(grid(col), origin="lower", cmap="Blues", aspect="auto")
    a.scatter(OWN.x, OWN.y, marker="s", s=38, color="C1", edgecolor="white", label="Our stores")
    a.scatter(RIVALS.x, RIVALS.y, marker="X", s=48, color=INK, edgecolor="white", label="Rival stores")
    a.set(title=title, xticks=[], yticks=[])
ax[0].legend(frameon=False, fontsize=7, loc="upper right")
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** A low share is a poor guide to where a store would add customers. Among the 120 zones with at
# > least 300 households the two rankings run against each other (rank correlation −0.43), and one of the 20
# > zones with the lowest share is among the 20 where a store would add most.
#
# > **Insight.** The eight lowest shares are on the eastern and south-eastern edge, around 10 km from our stores,
# > most with a few hundred households and several within 5 km of a rival. The eight best sites have thousands of
# > households around them. Six are in the East district, 2 to 6 km from our nearest store, and two are in the old
# > centre, next to our own stores, where 22% and 32% of households are already customers.

# %% [markdown]
# ## 5 · Choosing three sites
#
# Five ways of choosing, and then the answer by brute force:
#
# - **Lowest share.** The three zones, of those with at least 300 households, where the fewest are customers.
# - **Most households far from us.** The three largest zones more than 3 km from any of our stores.
# - **Best-selling sites.** One at a time, where the new store itself would have the most customers.
# - **Greedy on net gain.** One at a time, where the chain gains most, given the stores already chosen.
# - **Every combination.** All triples of the 133 candidate zones, scored with the fitted model.
#
# Each choice is then scored with the simulator's own parameters and local tastes, and compared with the best
# three under that truth.


# %%
def best_triple(own: np.ndarray, other: np.ndarray, V: np.ndarray) -> tuple[list[int], float]:
    """The three sites with the highest net gain, by trying every combination."""
    now, m, best, sites = (H * own / (own + other)).sum(), V.shape[1], -np.inf, None
    for a in range(m - 2):
        for b in range(a + 1, m - 1):
            pull = own + V[:, a] + V[:, b]
            total = (H[:, None] * (pull[:, None] + V[:, b + 1 :]) / (pull[:, None] + V[:, b + 1 :] + other[:, None])).sum(
                axis=0
            )
            if total.max() > best:
                best, sites = float(total.max()), [a, b, b + 1 + int(total.argmax())]
    return sites, best - now


position = {zone: k for k, zone in enumerate(CANDIDATES)}
far = ZONES[(ZONES.km_to_store > 3) & ZONES.index.isin(CANDIDATES)]
choices = {
    "Lowest share": [position[i] for i in big[big.index.isin(CANDIDATES)].nsmallest(3, "share").index],
    "Most households far from us": [position[i] for i in far.nlargest(3, "households").index],
    "Best-selling sites": greedy(*FITTED, by="gross"),
    "Greedy on net gain": greedy(*FITTED, by="net"),
    "Every combination": best_triple(*FITTED)[0],
}
truly_best, truly_best_net = best_triple(*TRUTH)
name = lambda sites: ", ".join(ZONES.zone[CANDIDATES[sorted(sites)]])
strategies = pd.DataFrame(
    {
        label: {
            "sites": name(sites),
            "net gain, model": evaluate(sites, *FITTED)["net"],
            "net gain, truth": evaluate(sites, *TRUTH)["net"],
            "customers of the new stores, truth": evaluate(sites, *TRUTH)["gross"],
            "taken from our own stores": evaluate(sites, *TRUTH)["taken from our own stores"],
            "share of the best possible": evaluate(sites, *TRUTH)["net"] / truly_best_net,
        }
        for label, sites in choices.items()
    }
).T
display(
    strategies.style.format(
        {
            "net gain, model": "{:,.0f}",
            "net gain, truth": "{:,.0f}",
            "customers of the new stores, truth": "{:,.0f}",
            "taken from our own stores": "{:.0%}",
            "share of the best possible": "{:.0%}",
        }
    )
)
print(
    f"best three under the truth: {name(truly_best)} with {truly_best_net:,.0f} customers; today the chain has {by_store[2025].sum():,.0f}"
)

ladder = pd.DataFrame(
    [
        {
            "stores": k,
            **{f"{key}, model": v for key, v in evaluate(greedy(*FITTED, k=k), *FITTED).items()},
            **{f"{key}, truth": v for key, v in evaluate(greedy(*FITTED, k=k), *TRUTH).items()},
        }
        for k in range(1, 7)
    ]
).set_index("stores")
ladder["added by the last store, truth"] = ladder["net, truth"].diff().fillna(ladder["net, truth"])
display(
    ladder[
        ["net, model", "net, truth", "gross, truth", "taken from our own stores, truth", "added by the last store, truth"]
    ]
)

# %% [markdown]
# > **Insight.** Adding one store at a time where the chain gains most finds the same three zones as trying all
# > 383,306 combinations, and they are also the best three under the simulator's truth: E5, G10 and F11, worth
# > 16,745 customers on top of today's 28,555.
#
# > **Insight.** Chasing the lowest share gets 47% of that. The three largest zones far from our stores get 89%.
#
# > **Insight (an expectation that failed).** The centre was expected to be saturated. It is not. One of the best
# > three sites, E5, is 1.5 km from two of our own stores. Choosing sites by their own sales, with no regard for
# > what they take from us, reaches 99% of the best. New stores take 15% of their customers from our own, because
# > next to a store most households still buy from nobody.
#
# > **Insight.** The gain per store falls slowly: 6,159, 5,557 and 5,029 customers for the first three, and 4,703
# > for a fourth. Nothing in these numbers says to stop at three.

# %% [markdown]
# **When would a store's own sales mislead?** The same city is run again with the pull of buying from nobody
# lowered, so that more of the households next to a store are already customers. No refitting: each world is
# scored with its own true parameters.


# %%
def saturation(u0: float) -> dict:
    """Best-selling sites against the best three, in a world where fewer households buy from nobody."""
    world = parts({**TRUE, "u0": u0}, OWN.appeal.to_numpy(), ZONES.taste.to_numpy())
    best_sites, best_net = best_triple(*world)
    selling, careful = greedy(*world, by="gross"), greedy(*world, by="net")
    return {
        "households that are customers today": float((H * world[0] / (world[0] + world[1])).sum() / H.sum()),
        "best-selling sites": name(selling),
        "taken from our own stores": evaluate(selling, *world)["taken from our own stores"],
        "best-selling sites, share of the best": evaluate(selling, *world)["net"] / best_net,
        "greedy on net gain, share of the best": evaluate(careful, *world)["net"] / best_net,
        "best three": name(best_sites),
    }


saturated = pd.DataFrame({u0: saturation(u0) for u0 in (1.5, 0.5, -0.5, -1.5)}).T.rename_axis("pull of buying from nobody")
display(saturated.style.format({c: "{:.0%}" for c in saturated.columns if "share" in c or "taken" in c or "today" in c}))

# %% [markdown]
# > **Insight (when it would matter).** In this city 14% of households are customers. Run again with 26%, sites
# > chosen by their own sales take 31% of their customers from our stores and reach 96% of the best. At 39% they
# > take 44% and reach 90%. At 49% they take 54% and reach 84%, and the best three sites no longer include the
# > centre. Choosing by net gain stays within 0.2% of the best in all four.
#
# > **Decision.** Open in E5, G10 and F11. Rank sites by what the chain gains, which costs nothing extra and is
# > right at every level of saturation. Do not rank them by share of households: it sends stores to the edge of
# > the map.

# %% [markdown]
# ## 6 · How sure is the choice?
#
# The fitted parameters are uncertain, and a different $\lambda$ could move the best sites. Four hundred parameter
# sets are drawn from the estimate's sampling distribution (normal, with the widened covariance). For each, the
# greedy choice is made again, and the sites chosen from the point estimate are scored against that draw's own
# best.

# %%
rng = np.random.default_rng(6)
draws = rng.multivariate_normal(model["v"], model["cov"], 400)
chosen, picks, regret, nets = choices["Greedy on net gain"], [], [], []
for v in draws:
    theta, appeal = unpack(v, len(OWN))
    p = parts(theta, appeal)
    alt = greedy(*p)
    picks.append(tuple(sorted(alt)))
    nets.append(evaluate(chosen, *p)["net"])
    regret.append(1 - nets[-1] / evaluate(alt, *p)["net"])
site_frequency = pd.Series([s for pick in picks for s in pick]).value_counts() / len(draws)
site_frequency.index = ZONES.zone[CANDIDATES[site_frequency.index]].to_numpy()
certainty = pd.Series(
    {
        "draws in which the same three sites are chosen": float(np.mean([p == tuple(sorted(chosen)) for p in picks])),
        "different sets chosen across draws": len(set(picks)),
        "net gain of the chosen sites, median": float(np.median(nets)),
        "net gain, 5th percentile": float(np.percentile(nets, 5)),
        "net gain, 95th percentile": float(np.percentile(nets, 95)),
        "largest shortfall against a draw's own best": float(np.max(regret)),
        "net gain, truth": evaluate(chosen, *TRUTH)["net"],
    }
)
display(certainty.to_frame("value"))
display(site_frequency.head(8).to_frame("share of draws in which the zone is chosen"))

# %% [markdown]
# > **Insight.** The choice does not depend on the uncertainty in the model. In 98.5% of 400 draws the same three
# > zones are chosen. In the rest F11 gives way to its neighbour E6, and the chosen sites fall short of that
# > draw's best by at most 0.5%. The expected gain is 16,600 customers (16,100 to 17,100), and the truth is 16,745.

# %% [markdown]
# ## 7 · The summary table behind the dashboard

# %%
band = lambda s, edges, labels: pd.cut(s, edges, right=False, labels=labels).astype(str)
frames = []
for year, counts in CUSTOMERS.items():
    stores = OWN[OWN.opened <= year]
    frames.append(
        pd.DataFrame(
            {
                "year": str(year),
                "district": ZONES.district,
                "to_store": band(
                    distance(stores[["x", "y"]].to_numpy()).min(axis=1) * KM,
                    [0, 1.5, 3, 6, 100],
                    ["Under 1.5 km", "1.5 to 3 km", "3 to 6 km", "Over 6 km"],
                ),
                "to_rival": band(ZONES.km_to_rival, [0, 3, 6, 100], ["Under 3 km", "3 to 6 km", "Over 6 km"]),
                "income": band(ZONES.income, [-9, -0.3, 0.3, 9], ["Lower", "Middle", "Higher"]),
                "households": H,
                "customers": counts.sum(axis=1),
            }
        )
    )
cube = (
    pd.concat(frames)
    .groupby(["year", "district", "to_store", "to_rival", "income"], as_index=False)[["households", "customers"]]
    .sum()
)
print(f"{len(cube):,} rows for {len(ZONES)} zones and two years")

# %% [markdown]
# ## 8 · Tests


# %%
def test_shares_are_proper_and_fall_with_distance():
    P = choice_shares(TRUE, OWN.appeal.to_numpy(), OWN[["x", "y"]].to_numpy())
    assert (P > 0).all() and (P.sum(axis=1) < 1).all()
    centre = ZONES.index[(ZONES.x == 3) & (ZONES.y == 4)][0]
    far_away = ZONES.index[(ZONES.x == 13) & (ZONES.y == 9)][0]
    assert P[centre, 0] > 20 * P[far_away, 0]


def test_likelihood_by_hand_for_one_zone():
    theta, appeal = unpack(model["v"], 4)
    P = choice_shares(theta, appeal, OWN[["x", "y"]].to_numpy())
    n = CUSTOMERS[2025].to_numpy()
    by_hand = -sum(
        sum(n[i, j] * np.log(P[i, j]) for j in range(4)) + (H[i] - n[i].sum()) * np.log(1 - P[i].sum())
        for i in range(len(H))
    )
    assert negative_loglik(model["v"], n, OWN[["x", "y"]].to_numpy()) == pytest.approx(by_hand)


def test_fit_recovers_the_parameters_from_expected_counts():
    # no sampling noise and no local taste: the maximum of the likelihood must be at the planted values
    expected = pd.DataFrame(
        H[:, None] * choice_shares(TRUE, OWN.appeal.to_numpy(), OWN[["x", "y"]].to_numpy()), columns=OWN.index
    )
    exact = fit_model(expected, OWN)
    assert [exact["theta"][k] for k in NAMES] == pytest.approx([TRUE[k] for k in NAMES], rel=2e-3)
    assert exact["appeal"].to_numpy() == pytest.approx(OWN.appeal.to_numpy(), rel=2e-3)


def test_net_is_never_more_than_gross_and_no_store_adds_nothing():
    assert evaluate([], *FITTED)["net"] == 0 and (net_surface <= gross_surface + 1e-9).all() and (net_surface > 0).all()


def test_evaluate_agrees_with_the_choice_model():
    sites = [5, 40, 90]
    stores_xy = np.vstack([OWN[["x", "y"]].to_numpy(), XY[CANDIDATES[sites]]])
    appeal = np.r_[model["appeal"].to_numpy(), 1.0, 1.0, 1.0]
    P = choice_shares(model["theta"], appeal, stores_xy)
    now = choice_shares(model["theta"], model["appeal"].to_numpy(), OWN[["x", "y"]].to_numpy())
    assert evaluate(sites, *FITTED)["net"] == pytest.approx((H[:, None] * P).sum() - (H[:, None] * now).sum())
    assert evaluate(sites, *FITTED)["gross"] == pytest.approx((H[:, None] * P[:, 4:]).sum())


def test_every_combination_is_at_least_as_good_as_any_other_choice():
    top = evaluate(choices["Every combination"], *FITTED)["net"]
    assert all(evaluate(s, *FITTED)["net"] <= top + 1e-6 for s in choices.values())
    rng = np.random.default_rng(0)
    assert all(evaluate(list(rng.choice(len(CANDIDATES), 3, replace=False)), *FITTED)["net"] <= top for _ in range(300))


def test_dashboard_table_adds_back():
    assert (
        cube[cube.year == "2025"].customers.sum() == CUSTOMERS[2025].to_numpy().sum()
        and cube[cube.year == "2024"].households.sum() == H.sum()
    )


def test_claim_the_model_recovers_what_was_planted():
    assert estimates["planted inside"].all() and model["dispersion"] == pytest.approx(2.85, abs=0.05)
    rival = estimates.loc["appeal of a rival store"]
    assert rival.high / rival.low > 2 and estimates.loc["distance at which pull falls to 37% (km)", "high"] < 3.5


def test_claim_the_backtest():
    assert backtest["model error"].abs().max() < 0.016 and backtest["average-store error"].min() > 0.035
    assert taken["model"] == pytest.approx(841, abs=1) and taken["actual"] == 918
    assert net_actual / by_store.loc["East", 2025] == pytest.approx(0.87, abs=0.005)


def test_claim_a_low_share_is_not_an_opening():
    assert overlap == 1 and (-big.share).corr(big.net, method="spearman") < -0.4
    assert (lowest_share.km_to_store > 6).all() and (highest_net.households > 1300).all()
    assert (highest_net.district == "East").sum() == 6 and (highest_net.district == "Old centre").sum() == 2


def test_claim_the_five_ways_of_choosing():
    share = strategies["share of the best possible"]
    assert (
        strategies.loc["Greedy on net gain", "sites"]
        == strategies.loc["Every combination", "sites"]
        == name(truly_best)
        == "E5, G10, F11"
    )
    assert share["Lowest share"] == pytest.approx(0.47, abs=0.01) and share["Most households far from us"] == pytest.approx(
        0.89, abs=0.01
    )
    assert share["Best-selling sites"] > 0.99 and strategies.loc[
        "Greedy on net gain", "taken from our own stores"
    ] == pytest.approx(0.15, abs=0.005)
    assert len(CANDIDATES) * (len(CANDIDATES) - 1) * (len(CANDIDATES) - 2) // 6 == 383306
    assert (
        ladder["added by the last store, truth"].is_monotonic_decreasing
        and ladder.loc[4, "added by the last store, truth"] > 4700
    )


def test_claim_saturation_is_what_makes_own_sales_misleading():
    assert (
        saturated["taken from our own stores"].is_monotonic_increasing
        and saturated["best-selling sites, share of the best"].is_monotonic_decreasing
    )
    assert (
        saturated.loc[-1.5, "best-selling sites, share of the best"] < 0.85
        and "E5" not in saturated.loc[-1.5, "best three"]
    )
    assert saturated["greedy on net gain, share of the best"].min() > 0.997


def test_claim_the_choice_is_robust():
    assert (
        certainty["draws in which the same three sites are chosen"] > 0.98
        and certainty["largest shortfall against a draw's own best"] < 0.006
    )
    assert certainty["net gain, 5th percentile"] < certainty["net gain, truth"] < certainty["net gain, 95th percentile"]


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **The fitted model is the model that made the data.** Real shoppers also choose by parking, by what is next
#   door and by habit. The backtest on a real opening is the step that says how much that matters.
# - **Straight-line distance.** A river, a motorway or a one-way system changes who is near whom.
# - **Customers, not profit.** Rent is highest where the model wants to go, and a customer in the centre may not
#   spend what a customer in the suburbs does.
# - **The rival stands still.** A rival that answers a new store with one of its own, or with prices, is outside
#   the model. Its appeal is also the least certain number here.
# - **A new store is assumed to have average appeal.** East turned out at 1.04. A format that draws less would
#   shrink every number in proportion and could reorder close sites.
# - **Simulated data.** The local tastes and the true best three exist only because the city was generated.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
steps, own_now = [], FITTED[0].copy()
for k, site in enumerate(choices["Greedy on net gain"]):
    net_k = surfaces(own_now, FITTED[1], FITTED[2])[0]
    full_grid = np.full(len(ZONES), np.nan)
    full_grid[CANDIDATES] = net_k
    steps.append(
        {
            "step": k + 1,
            "site": ZONES.zone[CANDIDATES[site]],
            "x": int(ZONES.x[CANDIDATES[site]]),
            "y": int(ZONES.y[CANDIDATES[site]]),
            "gain": float(net_k[site]),
            "z": np.nan_to_num(full_grid).reshape(NX, NY).T.round(0).tolist(),
        }
    )
    own_now = own_now + FITTED[2][:, site]
results = {
    "zones": int(len(ZONES)),
    "households": int(H.sum()),
    "by_store": records(by_store.rename(columns=str), "store"),
    "estimates": records(estimates, "parameter"),
    "dispersion": model["dispersion"],
    "backtest": records(backtest, "store"),
    "taken": taken,
    "net_actual": float(net_actual),
    "underserved": {
        "overlap": overlap,
        "big": int(len(big)),
        "rank_corr": float((-big.share).corr(big.net, method="spearman")),
    },
    "lowest_share": lowest_share.to_dict("records"),
    "highest_net": highest_net.to_dict("records"),
    "strategies": records(strategies, "strategy"),
    "best": {"sites": name(truly_best), "net": truly_best_net},
    "ladder": records(ladder, "stores"),
    "saturated": records(saturated, "u0"),
    "certainty": certainty.to_dict(),
    "site_frequency": site_frequency.head(8).to_dict(),
    "steps": steps,
    "own": OWN.reset_index(names="store").to_dict("records"),
    "rivals": RIVALS.reset_index(names="store").to_dict("records"),
    "chosen": [
        {"zone": ZONES.zone[CANDIDATES[s]], "x": int(ZONES.x[CANDIDATES[s]]), "y": int(ZONES.y[CANDIDATES[s]])}
        for s in choices["Greedy on net gain"]
    ],
    "cells": [
        {
            "x": int(r.x),
            "y": int(r.y),
            "name": f"Zone {r.zone}",
            "households": int(r.households),
            "customers": int(r.customers),
            "share": float(r.share),
            "net": float(0 if np.isnan(r.net) else r.net),
        }
        for r in ZONES.itertuples()
    ],
    "cube": {c: cube[c].tolist() for c in cube.columns},
}
Path("_out").mkdir(exist_ok=True)
Path("_out/da12_market_map.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scipy {version('scipy')} | statsmodels {version('statsmodels')} | ran in {time.time() - T0:.0f} s"
)
