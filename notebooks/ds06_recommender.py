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
# # Product recommendations: three approaches, one scoreboard
#
# **Question.** "Customers also bought" is easy to build and hard to evaluate. Which approach predicts what a
# shopper buys next, and is that the approach that sells more?
#
# **Why the obvious analysis fails.**
#
# - **"Hide one purchase per shopper and see which model guesses it."** The purchase log is not a sample of what
#   shoppers like. It is a sample of what they liked **among the things the site put in front of them**, and
#   the site puts best sellers in front of everyone. A model that recommends best sellers is rewarded for
#   agreeing with the old home page.
# - **"Then run it live and count sales from the widget."** A shopper who would have found the best seller on
#   the home page anyway buys it from the widget instead. The widget is credited with a sale that was never
#   in doubt.
# - **"The offline winner is the one to ship."** A recommendation is worth the purchases it adds. Hit rate
#   measures the purchases it predicts. The two rank models differently, and the gap is largest for the
#   models that look best.
#
# **Approach.**
#
# 1. Simulate a shop where what a shopper likes and what a shopper was shown are separate, so that the purchase
#    log has the bias real logs have and the truth is known.
# 2. Build three recommenders from scratch: best sellers, item-to-item similarity, and matrix factorisation for
#    implicit feedback by alternating least squares.
# 3. Score them the usual way: hold one purchase out, top-5 hit rate, with intervals.
# 4. Score them against the simulator's truth: sales through the widget, and sales the widget added.
# 5. Repair the offline metric with the impression log (inverse propensity weighting), and see whether the
#    repaired metric would have picked the right model without the simulator.
# 6. Change what is ranked: from "likely to buy" to "likely to buy and unlikely to have seen".
# 7. Size the live test that would confirm it.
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
from scipy.special import expit

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore", category=RuntimeWarning)
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 180)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · A shop where liking and seeing are different things
#
# Forty-eight products in six categories. Each shopper has a main category, sometimes a second one, and a lean
# towards budget or premium versions that holds across categories. Whether shopper $u$ **likes** product $i$:
#
# $$\Pr(L_{ui} = 1) = \sigma\bigl(-2.0 + 2.2\,[\text{main category}] + 1.2\,[\text{second category}] + 0.9\, s_u t_i + 0.5 \log a_i\bigr)$$
#
# with $s_u$ the shopper's lean, $t_i$ the product's tier and $a_i$ its general appeal.
#
# Whether the shopper was **shown** the product is a different matter. The home page lists best sellers and the
# category pages favour them, so exposure rises steeply with appeal and is higher in the shopper's main
# category:
#
# $$e_{ui} = \Pr(\text{shown}) = \min\bigl(0.9,\; 0.16\,(a_i / \bar a)^{1.2}\,(1 + 1.5\,[\text{main category}])\bigr)$$
#
# A purchase is logged when both happen: $B_{ui} = L_{ui} \cdot [\text{shown}]$. The log therefore contains every
# liked product the shopper happened to see and none of the liked products they did not. The site also keeps
# an **impression log**: how many shoppers each product was shown to.

# %%
CATALOG = {
    "Coffee & tea": [
        "Pour-over kettle",
        "Burr grinder",
        "Espresso machine",
        "Cold brew jar",
        "Loose-leaf sampler",
        "Milk frother",
        "Travel press",
        "Ceramic dripper",
    ],
    "Kitchen": [
        "Cast-iron skillet",
        "Chef's knife",
        "Stand mixer",
        "Silicone spatulas",
        "Dutch oven",
        "Digital scale",
        "Knife sharpener",
        "Sheet pan set",
    ],
    "Fitness": [
        "Yoga mat",
        "Resistance bands",
        "Adjustable dumbbells",
        "Foam roller",
        "Jump rope",
        "Kettlebell",
        "Running belt",
        "Heart-rate strap",
    ],
    "Outdoor": [
        "Two-person tent",
        "Trekking poles",
        "Camp stove",
        "Headlamp",
        "Sleeping pad",
        "Water filter",
        "Daypack",
        "Insulated bottle",
    ],
    "Home office": [
        "Monitor arm",
        "Mechanical keyboard",
        "Desk lamp",
        "Laptop stand",
        "Webcam",
        "Cable organiser",
        "Footrest",
        "Noise-cancelling headset",
    ],
    "Travel": [
        "Carry-on suitcase",
        "Packing cubes",
        "Neck pillow",
        "Universal adapter",
        "Toiletry bag",
        "Luggage scale",
        "Passport wallet",
        "Compression socks",
    ],
}
ITEMS = [(name, cat) for cat, names in CATALOG.items() for name in names]
CATEGORIES = list(CATALOG)
N_ITEMS, TOP = len(ITEMS), 5
NOTICED = 0.25  # share of recommended products that a shopper actually looks at
ITEM_CAT = np.array([CATEGORIES.index(c) for _, c in ITEMS])


def make_shop(n_users: int = 8000, seed: int = 606) -> dict:
    """Who likes what, who was shown what, and the purchase log that results."""
    rng = np.random.default_rng(seed)
    tier, appeal = rng.uniform(-1, 1, N_ITEMS), rng.lognormal(0, 0.7, N_ITEMS)
    main = rng.choice(6, n_users, p=[0.22, 0.20, 0.18, 0.14, 0.14, 0.12])
    second = np.where(rng.random(n_users) < 0.55, rng.choice(6, n_users), -1)
    lean = rng.normal(0, 1, n_users)
    in_main = ITEM_CAT[None, :] == main[:, None]
    affinity = expit(
        -2.0
        + 2.2 * in_main
        + 1.2 * (ITEM_CAT[None, :] == second[:, None])
        + 0.9 * lean[:, None] * tier[None, :]
        + 0.5 * np.log(appeal)[None, :]
    )
    exposure = np.minimum(0.9, 0.16 * (appeal / appeal.mean())[None, :] ** 1.2 * (1 + 1.5 * in_main))
    likes = rng.random(affinity.shape) < affinity
    shown = rng.random(exposure.shape) < exposure
    return dict(
        tier=tier,
        appeal=appeal,
        main=main,
        lean=lean,
        affinity=affinity,
        exposure=exposure,
        likes=likes,
        shown=shown,
        bought=(likes & shown).astype(float),
    )


shop = make_shop()
B, LIKES, EXPOSURE = shop["bought"], shop["likes"], shop["exposure"]
n_users = len(B)
impressions = shop["shown"].sum(axis=0)  # the site's impression log, per product
print(
    f"{n_users:,} shoppers, {N_ITEMS} products | liked products per shopper {LIKES.sum(axis=1).mean():.1f}, shown {shop['shown'].sum(axis=1).mean():.1f}, bought {B.sum(axis=1).mean():.1f}"
)
print(
    f"of the products a shopper likes, {B.sum() / LIKES.sum():.0%} are in the log | shoppers with at least two purchases: {(B.sum(axis=1) >= 2).mean():.0%}"
)
by_pop = np.argsort(-B.sum(axis=0))
ten = by_pop[:10]
print(
    f"the ten best sellers: {B[:, ten].sum() / B.sum():.0%} of purchases, {LIKES[:, ten].sum() / LIKES.sum():.0%} of what shoppers like, shown to {shop['shown'][:, ten].mean():.0%} of shoppers each (the other 38: {shop['shown'][:, by_pop[10:]].mean():.0%})"
)
print(
    f"correlation across products between purchases and impressions: {np.corrcoef(B.sum(axis=0), impressions)[0, 1]:.2f}; between purchases and how many shoppers like the product: {np.corrcoef(B.sum(axis=0), LIKES.sum(axis=0))[0, 1]:.2f}"
)

# %% [markdown]
# > **Insight.** A shopper likes 10.3 of the 48 products on average and has bought 3.0. The log holds 29% of what
# > shoppers like. The ten best sellers account for 52% of purchases and 27% of what shoppers like: each was
# > shown to 45% of shoppers, against 14% for the other 38 products. Across products, purchases follow
# > impressions (correlation 0.99) more closely than they follow liking (0.92).

# %% [markdown]
# ## 2 · Three recommenders, from scratch
#
# One purchase per shopper is hidden (section 3). The models see the rest, the matrix $R$.
#
# **Best sellers.** The same list for everyone: products by number of purchases.
#
# **Item to item** ("customers also bought"). The similarity of two products is the cosine between their columns
# of $R$, and a shopper's score for a product is the sum of its similarities to what they bought:
#
# $$\text{sim}(i, j) = \frac{\sum_u R_{ui} R_{uj}}{\sqrt{n_i\, n_j}}, \qquad \text{score}_{uj} = \sum_{i \in \text{bought}_u} \text{sim}(i, j)$$
#
# **Matrix factorisation for implicit feedback** (Hu, Koren and Volinsky, 2008). A purchase is weak evidence of
# liking and a non-purchase is weaker evidence of anything, so every cell is fitted, with more confidence in
# the purchases. Each shopper gets a vector $x_u$ and each product a vector $y_i$ of $k$ numbers:
#
# $$\min_{x, y} \sum_{u, i} c_{ui}\,(R_{ui} - x_u^\top y_i)^2 + \lambda \Bigl(\sum_u \lVert x_u \rVert^2 + \sum_i \lVert y_i \rVert^2\Bigr), \qquad c_{ui} = 1 + \alpha R_{ui}$$
#
# With the products fixed, each shopper's vector has a closed form, and the same with the roles exchanged:
#
# $$x_u = \bigl(Y^\top C_u Y + \lambda I\bigr)^{-1} Y^\top C_u R_u$$
#
# Alternating the two (alternating least squares) lowers the objective at every half-step. $Y^\top C_u Y = Y^\top Y +
# \alpha \sum_{i \in \text{bought}_u} y_i y_i^\top$, so each solve costs only the shopper's purchases.


# %%
def item_similarity(R: np.ndarray) -> np.ndarray:
    """Cosine similarity between product columns, with a zero diagonal."""
    co = R.T @ R
    norm = np.sqrt(np.maximum(np.diag(co), 1e-12))
    sim = co / np.outer(norm, norm)
    np.fill_diagonal(sim, 0.0)
    return sim


def als_loss(R: np.ndarray, X: np.ndarray, Y: np.ndarray, alpha: float, lam: float) -> float:
    return float(np.sum((1 + alpha * R) * (R - X @ Y.T) ** 2) + lam * (np.sum(X**2) + np.sum(Y**2)))


def als_half_step(R: np.ndarray, Y: np.ndarray, alpha: float, lam: float) -> np.ndarray:
    """Exact minimiser over the row factors X given the column factors Y (all rows at once)."""
    k = Y.shape[1]
    outer = (Y[:, :, None] * Y[:, None, :]).reshape(len(Y), k * k)  # y_i y_i' for every column
    A = (Y.T @ Y + lam * np.eye(k))[None, :, :] + alpha * (R @ outer).reshape(len(R), k, k)
    b = (1 + alpha) * R @ Y
    return np.linalg.solve(A, b[:, :, None])[:, :, 0]


def fit_als(R: np.ndarray, k: int = 8, alpha: float = 10.0, lam: float = 5.0, sweeps: int = 12, seed: int = 0) -> dict:
    """Implicit-feedback matrix factorisation by alternating least squares."""
    rng = np.random.default_rng(seed)
    Y = rng.normal(0, 0.1, (R.shape[1], k))
    losses = []
    for _ in range(sweeps):
        X = als_half_step(R, Y, alpha, lam)
        Y = als_half_step(R.T, X, alpha, lam)
        losses.append(als_loss(R, X, Y, alpha, lam))
    return dict(X=X, Y=Y, losses=losses)


# %% [markdown]
# ## 3 · The usual scoreboard
#
# One purchase is hidden for every shopper with at least two. Each model ranks the products the shopper has
# not bought, and scores a hit if the hidden one is in its top five. The **hit rate** is the share of shoppers
# with a hit. NDCG at 10 gives partial credit by position, and coverage is the share of the catalogue that
# appears in anyone's top five. Intervals come from resampling shoppers.

# %%
rng = np.random.default_rng(1)
eligible = np.flatnonzero(B.sum(axis=1) >= 2)
held = np.array([rng.choice(np.flatnonzero(B[u])) for u in eligible])
R = B.copy()
R[eligible, held] = 0.0
valid = rng.random(len(eligible)) < 0.3  # shoppers used to choose settings; the rest are only ever scored


def ranks(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rank of each eligible shopper's hidden purchase (0 = top) and everyone's top-five list, never recommending a purchase."""
    masked = np.where(R > 0, -np.inf, scores)
    hidden = masked[eligible, held]
    return (masked[eligible] > hidden[:, None]).sum(axis=1), np.argsort(-masked, axis=1, kind="stable")[:, :TOP]


def scoreboard(scores: np.ndarray, who: np.ndarray | None = None) -> dict:
    who = ~valid if who is None else who
    rank, top = ranks(scores)
    return {
        "hit rate at 5": float((rank[who] < TOP).mean()),
        "NDCG at 10": float(np.where(rank[who] < 10, 1 / np.log2(rank[who] + 2), 0).mean()),
        "catalogue coverage": float(len(np.unique(top)) / N_ITEMS),
        "share of slots given to the ten best sellers": float(np.isin(top, np.argsort(-R.sum(axis=0))[:10]).mean()),
    }


popularity = np.tile(R.sum(axis=0), (n_users, 1))
sim = item_similarity(R)
grid = [(k, alpha, lam) for k in (4, 8, 16) for alpha in (2.0, 10.0, 40.0) for lam in (1.0, 5.0, 20.0)]
tuning = pd.DataFrame(
    [
        {
            "k": k,
            "alpha": a,
            "lambda": l,
            "hit rate (validation shoppers)": scoreboard((f := fit_als(R, k, a, l, sweeps=8))["X"] @ f["Y"].T, valid)[
                "hit rate at 5"
            ],
        }
        for k, a, l in grid
    ]
)
best_k, best_alpha, best_lam = tuning.sort_values("hit rate (validation shoppers)", ascending=False).iloc[0][
    ["k", "alpha", "lambda"]
]
als = fit_als(R, int(best_k), float(best_alpha), float(best_lam), sweeps=15)
SCORES = {
    "Random": np.random.default_rng(2).random(R.shape),
    "Best sellers": popularity,
    "Item to item": R @ sim,
    "Matrix factorisation": als["X"] @ als["Y"].T,
    "Knowing what each shopper likes": shop["affinity"],
}
board = pd.DataFrame({name: scoreboard(s) for name, s in SCORES.items()}).T
print(
    f"{len(eligible):,} shoppers with a hidden purchase ({int(valid.sum()):,} used to choose settings, {int((~valid).sum()):,} scored) | matrix factorisation: k = {int(best_k)}, alpha = {best_alpha:g}, lambda = {best_lam:g}"
)
print(
    f"ALS objective over 15 sweeps: {als['losses'][0]:,.0f} -> {als['losses'][-1]:,.0f}; last change {(als['losses'][-2] - als['losses'][-1]) / als['losses'][-1]:.1e}"
)
print(board.to_string(float_format=lambda v: f"{v:.3f}"))


def bootstrap_gap(a: str, b: str, metric, draws: int = 500, seed: int = 0) -> tuple[float, float, float]:
    """metric(a) - metric(b) over scored shoppers, with a percentile interval from resampling shoppers."""
    va, vb = metric(SCORES[a]), metric(SCORES[b])
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(va), (draws, len(va)))
    d = va[idx].mean(axis=1) - vb[idx].mean(axis=1)
    return float(va.mean() - vb.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


hit = lambda s: (ranks(s)[0][~valid] < TOP).astype(float)
gap_mf_item = bootstrap_gap("Matrix factorisation", "Item to item", hit)
gap_item_pop = bootstrap_gap("Item to item", "Best sellers", hit)
print(
    f"\nhit rate, matrix factorisation minus item to item: {gap_mf_item[0]:+.3f} ({gap_mf_item[1]:+.3f} to {gap_mf_item[2]:+.3f}) | item to item minus best sellers: {gap_item_pop[0]:+.3f} ({gap_item_pop[1]:+.3f} to {gap_item_pop[2]:+.3f})"
)

# %% [markdown]
# > **Insight.** By the usual scoreboard item to item wins with a hit rate of 0.495, ahead of matrix
# > factorisation (0.418; the difference is 7.7 points, interval 6.3 to 9.0) and best sellers (0.399).
# >
# > Two details deserve more attention than the ranking. Best sellers, with no personalisation at all, reach
# > four fifths of the winner's score. And a recommender that knew exactly what every shopper likes would score
# > 0.578. The ceiling of this metric is far below 1, because which liked product a shopper bought depended on
# > which ones they were shown.

# %% [markdown]
# ## 4 · What the simulator knows
#
# The simulator can answer the question the log cannot: what happens when a shopper is shown each model's five
# products? Two quantities, both per 100 shoppers.
#
# - **Sales through the widget.** A shopper looks at one recommended product in four ($q = 0.25$, an
#   assumption) and buys it if they like it: $q \sum_{i \in \text{list}} L_{ui}$. This is what a dashboard that counts
#   widget conversions reports.
# - **Sales the widget added.** A liked product the shopper would have come across anyway (with probability
#   $e_{ui}$) would have sold without the recommendation. The recommendation adds $q \sum_{i \in \text{list}} L_{ui}\,(1 - e_{ui})$.
#   This is what a randomised test against "no widget" measures.


# %%
def live(scores: np.ndarray) -> dict:
    """Sales per 100 shoppers when every shopper is shown this model's top five, by the simulator's truth."""
    top = ranks(scores)[1]
    rows = np.arange(n_users)[:, None]
    liked = LIKES[rows, top] & (B[rows, top] == 0)
    return {
        "sales through the widget": float(100 * NOTICED * liked.sum(axis=1).mean()),
        "sales the widget added": float(100 * NOTICED * (liked * (1 - EXPOSURE[rows, top])).sum(axis=1).mean()),
        "share of widget sales that would have happened anyway": float(
            (liked * EXPOSURE[rows, top]).sum() / max(liked.sum(), 1)
        ),
    }


SCORES["Knowing what adds a sale (the ceiling)"] = shop["affinity"] * (1 - EXPOSURE)
truth = pd.DataFrame({name: live(s) for name, s in SCORES.items()}).T
both = board.join(truth, how="right")[
    [
        "hit rate at 5",
        "sales through the widget",
        "sales the widget added",
        "share of widget sales that would have happened anyway",
    ]
]
print(both.to_string(float_format=lambda v: f"{v:.3f}" if v < 1.5 else f"{v:.1f}"))
MODELS = ["Best sellers", "Item to item", "Matrix factorisation"]

# %% [markdown]
# > **Insight.** Per 100 shoppers:
# >
# > - **Best sellers sell 14.9 through the widget and add 7.4.** Half of the widget's sales (51%) would have
# >   happened without it.
# > - **Five products chosen at random add 15.7,** twice what best sellers add. Random lists are rarely liked, but
# >   when they are, the shopper would not have found the product alone.
# > - **Item to item adds 18.3 and matrix factorisation 19.6.** Offline, matrix factorisation was barely above
# >   best sellers (0.418 against 0.399) and well below item to item. In sales added it is 2.6 times best sellers
# >   and slightly ahead of item to item.
# >
# > The hit rate and the widget's own sales counter make the same mistake. Both give credit for agreeing with
# > what the shop already shows.

# %% [markdown]
# ## 5 · Repairing the offline metric
#
# The simulator is not available for a real shop. The impression log is. It gives, for every product, the share
# of shoppers it was shown to, $\hat e_i$, an estimate of the exposure probability (the same for every shopper,
# which is cruder than the truth).
#
# A hidden purchase of product $i$ was only observable because the shopper saw $i$, which happens with
# probability $e_i$. Weighting each hidden purchase by $1 / \hat e_i$ undoes that selection (inverse propensity
# scoring; Schnabel et al., 2016; Yang et al., 2018), and estimates the hit rate over **everything shoppers
# like**, seen or not. Weighting by $(1 - \hat e_i) / \hat e_i$ goes one step further and estimates the hit rate
# over liked products the shopper **would not have seen**, which is what a recommendation adds:
#
# $$\widehat{\text{HR}}_w = \frac{\sum_u w_{i(u)}\,\mathbf{1}[\text{hit}_u]}{\sum_u w_{i(u)}}, \qquad w_i = \frac{1}{\hat e_i} \quad\text{or}\quad w_i = \frac{1 - \hat e_i}{\hat e_i}$$

# %%
e_hat = np.clip(impressions / n_users, 0.01, 0.99)


def weighted_hit_rate(scores: np.ndarray, weights: np.ndarray, who: np.ndarray | None = None) -> float:
    who = ~valid if who is None else who
    w = weights[held][who]
    return float(np.sum(w * (ranks(scores)[0][who] < TOP)) / np.sum(w))


W_LIKED, W_ADDED = 1 / e_hat, (1 - e_hat) / e_hat
repaired = pd.DataFrame(
    {
        name: {
            "hit rate at 5": board.loc[name, "hit rate at 5"],
            "weighted for exposure": weighted_hit_rate(SCORES[name], W_LIKED),
            "weighted for what is added": weighted_hit_rate(SCORES[name], W_ADDED),
            "truth: sales through the widget": truth.loc[name, "sales through the widget"],
            "truth: sales the widget added": truth.loc[name, "sales the widget added"],
        }
        for name in MODELS
    }
).T
print(repaired.to_string(float_format=lambda v: f"{v:.3f}" if v < 1.5 else f"{v:.1f}"))
print(
    f"\nexposure estimated from the impression log against the simulator's mean exposure per product: correlation {np.corrcoef(e_hat, EXPOSURE.mean(axis=0))[0, 1]:.3f}"
)
print(
    f"effective number of hidden purchases behind each weighted figure: plain {int((~valid).sum()):,}, exposure {np.sum(W_LIKED[held][~valid]) ** 2 / np.sum(W_LIKED[held][~valid] ** 2):,.0f}, added {np.sum(W_ADDED[held][~valid]) ** 2 / np.sum(W_ADDED[held][~valid] ** 2):,.0f}"
)

# %% [markdown]
# > **Insight.** Weighted for exposure, the hit rates are 0.171, 0.356 and 0.340. Weighted for what a
# > recommendation adds, 0.102, 0.315 and 0.316. Best sellers fall to a third of the others, and matrix
# > factorisation draws level with item to item. That is the order of the simulator's added sales (7.4, 18.3,
# > 19.6), obtained without the simulator, from one extra column: how often each product was shown.
# >
# > The price is precision. The weights concentrate on rarely shown products, and the 4,682 hidden purchases
# > are worth about 2,200 after weighting.

# %% [markdown]
# ## 6 · Ranking by what a recommendation adds
#
# If the goal is added sales, the score to rank by is not "how likely is this shopper to buy this" but that
# probability times the chance they would not have seen it. A model's score estimates purchases in the log,
# which are roughly $e_i \cdot \Pr(\text{like})$. So $\Pr(\text{like}) \approx \text{score} / \hat e_i$, and the added-sales score is
#
# $$\text{score}^{+}_{ui} = \text{score}_{ui} \cdot \Bigl(\frac{1 - \hat e_i}{\hat e_i}\Bigr)^{\beta}$$
#
# with $\beta = 1$ the full correction and $\beta = 0$ none. Model scores are not calibrated probabilities, so
# $\beta$ is chosen on the validation shoppers with the offline metric of section 5 that targets added sales,
# and then checked against the simulator.

# %%
BETAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
positive = {
    name: np.maximum(SCORES[name], 1e-6) for name in ("Item to item", "Matrix factorisation")
}  # scores are estimates of a purchase probability


def reranked(name: str, beta: float) -> np.ndarray:
    return positive[name] * ((1 - e_hat) / e_hat)[None, :] ** beta


sweep = []
for name in positive:
    for beta in BETAS:
        s = reranked(name, beta)
        sweep.append(
            {
                "model": name,
                "beta": beta,
                "hit rate at 5": scoreboard(s)["hit rate at 5"],
                "offline, weighted for what is added (validation)": weighted_hit_rate(s, W_ADDED, valid),
                "truth: sales through the widget": live(s)["sales through the widget"],
                "truth: sales the widget added": live(s)["sales the widget added"],
                "catalogue coverage": scoreboard(s)["catalogue coverage"],
            }
        )
sweep = pd.DataFrame(sweep)
chosen = sweep.loc[sweep.groupby("model")["offline, weighted for what is added (validation)"].idxmax()].set_index("model")
print(sweep.to_string(index=False, float_format=lambda v: f"{v:.3f}" if v < 3 else f"{v:.1f}"))
print(
    "\nbeta chosen offline: "
    + " | ".join(
        f"{m}: {r.beta:g} (added sales {r['truth: sales the widget added']:.1f} per 100; the best beta by the simulator gives {sweep[sweep.model == m]['truth: sales the widget added'].max():.1f})"
        for m, r in chosen.iterrows()
    )
)
for name in positive:
    SCORES[f"{name}, ranked for added sales"] = reranked(name, float(chosen.loc[name, "beta"]))
final = pd.DataFrame({name: {**scoreboard(s), **live(s)} for name, s in SCORES.items() if name != "Random"}).T[
    [
        "hit rate at 5",
        "sales through the widget",
        "sales the widget added",
        "catalogue coverage",
        "share of slots given to the ten best sellers",
    ]
]
print("\n" + final.to_string(float_format=lambda v: f"{v:.3f}" if v < 1.5 else f"{v:.1f}"))

# %%
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6))
names = MODELS + ["Item to item, ranked for added sales", "Matrix factorisation, ranked for added sales"]
short = ["Best sellers", "Item to item", "Matrix fact.", "Item to item,\nadded sales", "Matrix fact.,\nadded sales"]
colours = ["C5", "C0", "C2", "C0", "C2"]
for ax, col, title in zip(
    axes,
    ("hit rate at 5", "sales through the widget", "sales the widget added"),
    ("Offline hit rate at 5", "Sales through the widget, per 100", "Sales the widget added, per 100"),
):
    bars = ax.bar(range(len(names)), final.loc[names, col], color=colours)
    for bar in bars[3:]:
        bar.set_hatch("//")
        bar.set_edgecolor("white")
    ax.set(title=title, xticks=range(len(names)), xticklabels=short)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.title.set_fontsize(9.5)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** With $\beta$ chosen on the validation shoppers (0.25 for item to item, 0.5 for matrix
# > factorisation):
# >
# > - **Added sales rise by 36% and 26%:** from 18.3 to 24.9 per 100 shoppers for item to item, from 19.6 to 24.6
# >   for matrix factorisation.
# > - **The plain hit rate falls,** from 0.495 to 0.409 and from 0.418 to 0.321. On the usual scoreboard both
# >   changes are regressions and would have been rejected.
# > - **The offline choice under-corrects.** The simulator's best $\beta$ gives 30.6 and 30.5. The repaired metric
# >   found the direction and about half of the gain. The rest needs a live test.
# > - **The best possible list for added sales (43.3) has a hit rate of 0.260,** below best sellers. An evaluation
# >   by hit rate would discard it first.
# > - After re-ranking the two models are level, so the simpler one goes forward.

# %% [markdown]
# ## 7 · The test that would confirm it
#
# The simulator's verdict has to be earned again on the real site. The right test randomises shoppers between
# widgets and compares **total purchases per shopper**, not purchases through the widget. The number of shoppers
# per arm for a two-sided test at 5% with 80% power, for a difference $\delta$ in mean purchases with standard
# deviation $\sigma$ per shopper:
#
# $$n = \frac{2\,(z_{0.975} + z_{0.80})^2\,\sigma^2}{\delta^2}$$

# %%
rng = np.random.default_rng(8)
organic = LIKES & (B == 0) & (rng.random(B.shape) < EXPOSURE)  # what each shopper would buy next period with no widget
noticed = rng.random(B.shape) < NOTICED  # which products a shopper would look at if they were recommended


def total_purchases(scores: np.ndarray | None) -> np.ndarray:
    """Purchases per shopper next period: organic ones, plus liked recommendations not already bought."""
    bought = organic.copy()
    if scores is not None:
        top = ranks(scores)[1]
        rows = np.arange(n_users)[:, None]
        bought[rows, top] |= LIKES[rows, top] & (B[rows, top] == 0) & noticed[rows, top]
    return bought.sum(axis=1)


def shoppers_per_arm(a: np.ndarray, b: np.ndarray, power: float = 0.8, level: float = 0.05) -> float:
    delta, sigma2 = a.mean() - b.mean(), (a.var(ddof=1) + b.var(ddof=1)) / 2
    return float(2 * (stats.norm.ppf(1 - level / 2) + stats.norm.ppf(power)) ** 2 * sigma2 / delta**2)


none = total_purchases(None)
arms = {
    name: total_purchases(SCORES[name]) for name in ("Best sellers", "Item to item", "Item to item, ranked for added sales")
}
plan = pd.DataFrame(
    {
        "purchases per shopper": {"No widget": none.mean(), **{k: v.mean() for k, v in arms.items()}},
        "lift over no widget": {"No widget": 0.0, **{k: v.mean() / none.mean() - 1 for k, v in arms.items()}},
        "shoppers per arm to detect it against no widget": {
            "No widget": np.nan,
            **{k: shoppers_per_arm(v, none) for k, v in arms.items()},
        },
    }
)
head_to_head = shoppers_per_arm(arms["Item to item, ranked for added sales"], arms["Item to item"])
print(plan.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 50 else f"{v:,.0f}"))
print(f"\nshoppers per arm to separate the re-ranked model from the plain one: {head_to_head:,.0f}")

# %% [markdown]
# > **Insight.** A test against "no widget" is cheap for the personalised lists and expensive for best sellers,
# > whose effect is small: about 4,700 shoppers per arm for best sellers against a few hundred for item to item.
# > Separating the re-ranked list from the plain one takes several thousand per arm. That is still a short test
# > for a shop with this many visitors, and it is the only measurement in this notebook that does not rest on
# > the simulator.
# >
# > **Decision.**
# >
# > 1. **Stop choosing recommenders by held-out hit rate alone.** Report it next to the same metric weighted by
# >    the impression log. Where the two disagree, the weighted one is closer to what a recommendation adds.
# > 2. **Take best sellers out of the widget.** They add less than five random products, because the home page
# >    already shows them.
# > 3. **Ship item to item, ranked for added sales,** as the candidate. Matrix factorisation is no better after
# >    the same correction and is harder to explain to a merchandiser.
# > 4. **Judge the live test on total purchases per shopper,** against no widget and against the plain list. Not
# >    on purchases through the widget.
# > 5. **Log impressions per shopper, not only per product.** The correction here assumes every shopper saw a
# >    product with the same probability, which is the crudest version available.

# %% [markdown]
# ## 8 · Tests


# %%
def test_item_similarity_is_cosine_with_a_zero_diagonal():
    M = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 0], [0, 0, 1]], float)
    s = item_similarity(M)
    assert (
        s[0, 1] == pytest.approx(2 / np.sqrt(3 * 2)) and s[1, 2] == 0 and np.allclose(s, s.T) and np.allclose(np.diag(s), 0)
    )


def test_als_half_step_is_the_exact_minimiser():
    r = np.random.default_rng(0)
    M, Y = (r.random((30, 12)) < 0.3).astype(float), r.normal(size=(12, 3))
    X = als_half_step(M, Y, alpha=7.0, lam=2.0)
    gradient = -2 * ((1 + 7.0 * M) * (M - X @ Y.T)) @ Y + 2 * 2.0 * X
    assert np.abs(gradient).max() < 1e-8
    assert als_loss(M, X, Y, 7.0, 2.0) < als_loss(M, X + 0.01 * r.normal(size=X.shape), Y, 7.0, 2.0)


def test_als_objective_never_increases():
    assert all(b <= a + 1e-6 for a, b in zip(als["losses"][:-1], als["losses"][1:]))


def test_als_recovers_a_low_rank_structure():
    r = np.random.default_rng(1)
    groups = r.integers(0, 3, 600)
    M = (r.random((600, 30)) < np.where(np.arange(30)[None, :] % 3 == groups[:, None], 0.6, 0.03)).astype(float)
    f = fit_als(M, k=3, alpha=10, lam=1, sweeps=10)
    fitted, own_group = f["X"] @ f["Y"].T, np.arange(30)[None, :] % 3 == groups[:, None]
    assert fitted[own_group].mean() > 5 * abs(fitted[~own_group].mean())


def test_hidden_purchase_is_removed_from_training_and_never_recommended_away():
    assert (R[eligible, held] == 0).all() and (B[eligible, held] == 1).all() and R.sum() == B.sum() - len(eligible)
    rank, top = ranks(SCORES["Item to item"])
    assert (R[np.arange(n_users)[:, None], top] == 0).all() and rank.min() >= 0 and rank.max() < N_ITEMS


def test_a_perfect_score_hits_every_hidden_purchase():
    perfect = np.zeros_like(R)
    perfect[eligible, held] = 1.0
    assert scoreboard(perfect)["hit rate at 5"] == 1.0 and weighted_hit_rate(perfect, W_ADDED) == 1.0


def test_weighted_hit_rate_with_equal_weights_is_the_plain_hit_rate():
    assert weighted_hit_rate(SCORES["Item to item"], np.ones(N_ITEMS)) == pytest.approx(
        board.loc["Item to item", "hit rate at 5"]
    )


def test_inverse_propensity_weighting_recovers_an_unbiased_mean():
    r = np.random.default_rng(3)
    value, seen_p = r.random(200_000), r.uniform(0.05, 0.9, 200_000)
    target = value + seen_p  # correlated with being seen, so the seen sample is biased
    seen = r.random(200_000) < seen_p
    naive, weighted = target[seen].mean(), np.sum(target[seen] / seen_p[seen]) / np.sum(1 / seen_p[seen])
    assert abs(weighted - target.mean()) < 0.01 < abs(naive - target.mean())


def test_live_counts_only_liked_products_not_already_bought():
    always_bought_first = np.where(B > 0, 1.0, 0.0) + np.random.default_rng(0).random(B.shape) * 0.01
    assert live(shop["affinity"])["sales through the widget"] > live(SCORES["Random"])["sales through the widget"]
    assert (
        live(SCORES["Best sellers"])["sales the widget added"] <= live(SCORES["Best sellers"])["sales through the widget"]
    )
    assert 0 <= live(always_bought_first)["share of widget sales that would have happened anyway"] <= 1


def test_simulated_log_has_the_planted_bias():
    assert (B <= LIKES).all() and (B <= shop["shown"]).all()
    assert np.corrcoef(e_hat, EXPOSURE.mean(axis=0))[0, 1] > 0.99


def test_sample_size_formula_matches_a_known_case():
    r = np.random.default_rng(4)
    a, b = r.normal(1.0, 1.0, 400_000), r.normal(
        0.9, 1.0, 400_000
    )  # delta 0.1, sigma 1: 2 * (1.96 + 0.84)^2 / 0.01 = 1,570
    assert shoppers_per_arm(a, b) == pytest.approx(1570, rel=0.08)


def test_claims_the_usual_scoreboard():
    hr = board["hit rate at 5"]
    assert hr["Item to item"] > hr["Matrix factorisation"] > hr["Best sellers"] > 3 * hr["Random"]
    assert gap_mf_item[2] < 0 < gap_item_pop[1] and hr["Knowing what each shopper likes"] < 0.7
    assert hr["Best sellers"] > 0.75 * hr["Item to item"]


def test_claims_what_the_simulator_knows():
    added, through = truth["sales the widget added"], truth["sales through the widget"]
    assert (
        added["Best sellers"] < 0.6 * added["Random"] < added["Item to item"]
        and added["Matrix factorisation"] > 2 * added["Best sellers"]
    )
    assert truth.loc["Best sellers", "share of widget sales that would have happened anyway"] > 0.45
    assert added["Matrix factorisation"] > added["Item to item"] and (added <= through + 1e-9).all()
    assert added["Knowing what adds a sale (the ceiling)"] == added.max()


def test_claims_the_repaired_metric():
    w = repaired["weighted for what is added"]
    assert (
        w["Best sellers"] < 0.5 * min(w["Item to item"], w["Matrix factorisation"])
        and abs(w["Item to item"] - w["Matrix factorisation"]) < 0.03
    )
    assert (
        np.argsort(repaired["weighted for what is added"].to_numpy()).tolist()[0]
        == np.argsort(repaired["truth: sales the widget added"].to_numpy()).tolist()[0]
        == 0
    )
    assert repaired.loc["Matrix factorisation", "hit rate at 5"] < repaired.loc["Item to item", "hit rate at 5"] - 0.05


def test_claims_ranking_for_added_sales():
    for name in positive:
        plain, new = final.loc[name], final.loc[f"{name}, ranked for added sales"]
        assert (
            chosen.loc[name, "beta"] > 0
            and new["sales the widget added"] > 1.2 * plain["sales the widget added"]
            and new["hit rate at 5"] < plain["hit rate at 5"] - 0.05
        )
        assert sweep[sweep.model == name]["truth: sales the widget added"].max() > new["sales the widget added"]
    assert final.loc["Knowing what adds a sale (the ceiling)", "hit rate at 5"] < final.loc["Best sellers", "hit rate at 5"]
    assert (
        abs(
            final.loc["Item to item, ranked for added sales", "sales the widget added"]
            - final.loc["Matrix factorisation, ranked for added sales", "sales the widget added"]
        )
        < 2
    )


def test_claims_the_test_plan():
    n = plan["shoppers per arm to detect it against no widget"]
    assert n["Best sellers"] > 5 * n["Item to item, ranked for added sales"] and head_to_head > n["Item to item"]
    assert (
        plan.loc["Item to item, ranked for added sales", "lift over no widget"]
        > plan.loc["Item to item", "lift over no widget"]
        > plan.loc["Best sellers", "lift over no widget"]
        > 0
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **Exposure does not react.** In the simulator what a shopper is shown is fixed. A deployed recommender
#   changes it, tomorrow's log is shaped by today's recommendations, and a popularity bias compounds. Nothing
#   here models that loop.
# - **Every added sale is counted as new revenue.** No substitution between products, no budget, no effect of
#   position within the list, and a fixed one-in-four chance that a recommendation is looked at.
# - **Exposure is estimated per product.** In truth it also depends on the shopper. The weights are right on
#   average and wrong for individuals.
# - **The weights are noisy.** Rarely shown products carry large weights, and the weighted metrics rest on about
#   half the effective sample. With a longer tail than 48 products they would need clipping, which brings
#   bias back.
# - **Forty-eight products.** Real catalogues are thousands of times larger and far more skewed. The mechanism
#   is the same and stronger; the numbers are not transferable.
# - **The hidden purchase was chosen at random, not last in time.** There is no time in this simulator.
# - **The exponent of the re-ranking was chosen offline and is too small.** The simulator says so; a shop
#   without a simulator would have to learn it from a live test.

# %% tags=["export"]
show = [i for c in range(6) for i in np.flatnonzero(ITEM_CAT == c)[np.argsort(-R.sum(axis=0)[ITEM_CAT == c])[:5]]]
beta_item = float(chosen.loc["Item to item", "beta"])
sim_added = sim * ((1 - e_hat) / e_hat)[None, :] ** beta_item
five = [
    "Best sellers",
    "Item to item",
    "Matrix factorisation",
    "Item to item, ranked for added sales",
    "Matrix factorisation, ranked for added sales",
]
results = {
    "n_users": int(n_users),
    "n_items": N_ITEMS,
    "noticed": NOTICED,
    "shop": {
        "liked": float(LIKES.sum(axis=1).mean()),
        "bought": float(B.sum(axis=1).mean()),
        "in_log": float(B.sum() / LIKES.sum()),
        "top10_purchases": float(B[:, ten].sum() / B.sum()),
        "top10_likes": float(LIKES[:, ten].sum() / LIKES.sum()),
        "top10_shown": float(shop["shown"][:, ten].mean()),
        "rest_shown": float(shop["shown"][:, by_pop[10:]].mean()),
    },
    "als": {
        "k": int(best_k),
        "alpha": float(best_alpha),
        "lambda": float(best_lam),
        "losses": [float(v) for v in als["losses"]],
    },
    "board": board.reset_index(names="model").to_dict("records"),
    "gap_mf_item": list(gap_mf_item),
    "gap_item_pop": list(gap_item_pop),
    "truth": truth.reset_index(names="model").to_dict("records"),
    "repaired": repaired.reset_index(names="model").to_dict("records"),
    "effective_n": {
        "plain": int((~valid).sum()),
        "added": float(np.sum(W_ADDED[held][~valid]) ** 2 / np.sum(W_ADDED[held][~valid] ** 2)),
    },
    "sweep": sweep.to_dict("records"),
    "chosen": {m: float(r.beta) for m, r in chosen.iterrows()},
    "best_by_simulator": {m: float(sweep[sweep.model == m]["truth: sales the widget added"].max()) for m in positive},
    "final": final.reset_index(names="model").to_dict("records"),
    "weighted_added": {name: weighted_hit_rate(SCORES[name], W_ADDED) for name in five},
    "plan": plan.reset_index(names="arm").to_dict("records"),
    "head_to_head": head_to_head,
    "widget": {
        "items": [ITEMS[i][0] for i in show],
        "cat": [ITEMS[i][1] for i in show],
        "sim": np.round(sim_added[np.ix_(show, show)], 4).tolist(),
        "sim_plain": np.round(sim[np.ix_(show, show)], 4).tolist(),
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds06_recommender.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
