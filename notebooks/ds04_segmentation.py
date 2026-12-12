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
# # Customer segmentation: finding the groups that are really there
#
# **Question.** A retailer sends every customer the same offer. How many distinct kinds of customer are there,
# how do you know the groups are real and not an accident of the method, and what is a segmentation worth?
#
# **Why the obvious analysis fails.**
#
# - **"Run k-means on the customer table."** K-means measures distance, so the column with the largest numbers
#   decides. Basket size in dollars outvotes a share between 0 and 1, and the "segments" are slices of one
#   variable.
# - **"Read the number of groups off the elbow."** The elbow is wherever the eye wants it. Different validity
#   indices give different answers to "how many", and each has a known bias.
# - **"The groups look separate in the plot."** K-means returns $k$ groups from any table, including one with no
#   structure at all. A partition proves nothing until it is compared with what the same procedure does to
#   noise, and until it survives being refitted on a different sample.
# - **"The segmentation is done when the clusters are named."** Internal validity is not usefulness. A
#   segmentation earns its keep only if the best action differs between segments, and that is an experiment,
#   not a silhouette score.
#
# **Approach.**
#
# 1. Simulate 12,000 customers from five planted personas, with skewed columns on very different scales and two
#    columns of pure noise. Hide the labels.
# 2. Write k-means (with k-means++ seeding), the adjusted Rand index, the silhouette, the gap statistic and a
#    Gaussian mixture fitted by EM, and check each against scikit-learn.
# 3. Show what preparation does to the result with the algorithm held fixed.
# 4. Ask "how many groups?" five ways and compare the answers with the truth.
# 5. Run the same pipeline on structureless data.
# 6. Measure stability by refitting on subsamples, cluster by cluster, and measure how sure each customer's
#    label is.
# 7. Value the segmentation: a randomised test of three offers, the best offer per segment, and the profit of
#    that policy on customers it was not learned from.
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
from scipy.special import expit, logit, logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore")
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 180)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · Customers
#
# Five personas are planted. Each customer is drawn around their persona's centre on a transformed scale (logs
# for counts and money, logits for shares), with enough spread that neighbouring personas overlap.
#
# | Persona | Share | What marks them |
# |---|---|---|
# | Loyal regulars | 22% | order often, many categories, rarely use a coupon |
# | Big-basket occasionals | 15% | few orders, very large baskets |
# | Bargain hunters | 25% | small baskets, most orders on a coupon, many returns |
# | New and exploring | 18% | joined recently, order through the app |
# | Lapsing | 20% | long-standing, have not ordered for months |
#
# Two more columns are in the table and mean nothing: newsletter opens and a marketing score from a vendor.
# The analyst does not know that.

# %%
PERSONAS = ["Loyal regulars", "Big-basket occasionals", "Bargain hunters", "New and exploring", "Lapsing"]
SHARES = [0.22, 0.15, 0.25, 0.18, 0.20]
COLUMNS = [
    "orders",
    "basket",
    "recency",
    "coupon_share",
    "categories",
    "return_rate",
    "app_share",
    "tenure",
    "newsletter_opens",
    "vendor_score",
]
NICE = {
    "orders": "Orders a year",
    "basket": "Average basket ($)",
    "recency": "Days since last order",
    "coupon_share": "Orders with a coupon",
    "categories": "Categories bought",
    "return_rate": "Items returned",
    "app_share": "Orders through the app",
    "tenure": "Months as a customer",
    "newsletter_opens": "Newsletter opens",
    "vendor_score": "Vendor marketing score",
}
LOGGED, SHARED = ["orders", "basket", "recency", "categories", "tenure", "newsletter_opens"], [
    "coupon_share",
    "return_rate",
    "app_share",
]
# persona centres: orders, basket, recency, coupon share, categories, return rate, app share, tenure
CENTRES = np.array(
    [
        [np.log(22), np.log(48), np.log(9), logit(0.12), np.log(7.0), logit(0.05), logit(0.45), np.log(40)],
        [np.log(4), np.log(190), np.log(45), logit(0.10), np.log(2.5), logit(0.06), logit(0.30), np.log(30)],
        [np.log(11), np.log(27), np.log(20), logit(0.72), np.log(4.0), logit(0.22), logit(0.50), np.log(26)],
        [np.log(5), np.log(42), np.log(12), logit(0.35), np.log(3.0), logit(0.10), logit(0.82), np.log(4)],
        [np.log(3), np.log(50), np.log(170), logit(0.25), np.log(2.5), logit(0.08), logit(0.25), np.log(52)],
    ]
)
SPREAD = np.array([0.65, 0.61, 0.94, 1.19, 0.56, 1.02, 1.28, 0.71])  # wide enough that neighbouring personas overlap


def make_customers(n: int = 12_000, seed: int = 404) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    persona = rng.choice(len(PERSONAS), n, p=SHARES)
    z = CENTRES[persona] + rng.normal(size=(n, 8)) * SPREAD
    d = pd.DataFrame(
        {
            "orders": np.maximum(np.exp(z[:, 0]).round(), 1),
            "basket": np.exp(z[:, 1]).round(2),
            "recency": np.maximum(np.exp(z[:, 2]).round(), 1),
            "coupon_share": expit(z[:, 3]),
            "categories": np.maximum(np.exp(z[:, 4]).round(), 1),
            "return_rate": expit(z[:, 5]),
            "app_share": expit(z[:, 6]),
            "tenure": np.maximum(np.exp(z[:, 7]).round(), 1),
            "newsletter_opens": rng.poisson(rng.gamma(2.0, 6.0, n)) + 1.0,
            "vendor_score": rng.normal(500, 100, n).round(),
        }
    )
    d["persona"] = persona
    return d


df = make_customers()
truth = df.persona.to_numpy()
profile = df.groupby("persona")[COLUMNS].median().rename(index=dict(enumerate(PERSONAS)), columns=NICE)
print(
    f"{len(df):,} customers, {len(COLUMNS)} columns (two of them noise) | spend a year ranges from ${(df.orders * df.basket).min():,.0f} to ${(df.orders * df.basket).max():,.0f}"
)
print(profile.T.to_string(float_format=lambda v: f"{v:,.2f}"))
print("\nstandard deviation of each raw column: " + ", ".join(f"{c} {df[c].std():,.2f}" for c in COLUMNS))

# %% [markdown]
# ## 2 · K-means, from scratch
#
# K-means looks for $k$ centres $c_1..c_k$ that minimise the within-cluster sum of squares
#
# $$W_k = \sum_{i} \min_{j} \lVert x_i - c_j \rVert^2$$
#
# Lloyd's algorithm alternates two steps, each of which can only lower $W_k$: assign every point to its nearest
# centre, then move every centre to the mean of its points. It converges to a local minimum that depends on
# where the centres start. **k-means++** (Arthur and Vassilvitskii, 2007) picks the first centre at random and
# each further one with probability proportional to its squared distance from the centres already chosen,
# which spreads them out and bounds the expected $W_k$ within a factor of $O(\log k)$ of the optimum. The fit
# is repeated from several seedings and the lowest $W_k$ is kept.
#
# Two partitions are compared with the **adjusted Rand index**: the share of pairs of customers on which the
# two agree (together in both, or apart in both), rescaled so that random labelling scores 0 and identical
# partitions score 1.


# %%
def squared_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    return np.maximum((X**2).sum(axis=1)[:, None] - 2 * X @ C.T + (C**2).sum(axis=1)[None, :], 0.0)


def kmeans_pp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding: each new centre is drawn with probability proportional to its squared distance from those chosen."""
    centres = [X[rng.integers(len(X))]]
    d2 = squared_distances(X, np.array(centres))[:, 0]
    for _ in range(k - 1):
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])
        d2 = np.minimum(d2, squared_distances(X, np.array(centres[-1:]))[:, 0])
    return np.array(centres)


def lloyd(X: np.ndarray, centres: np.ndarray, iters: int = 200) -> dict:
    """Lloyd's algorithm from the given centres, until no point changes cluster."""
    labels = np.full(len(X), -1)
    for it in range(1, iters + 1):
        new = squared_distances(X, centres).argmin(axis=1)
        if (new == labels).all():
            break
        labels = new
        for j in range(len(centres)):
            if (labels == j).any():
                centres[j] = X[labels == j].mean(axis=0)
    return dict(
        centres=centres, labels=labels, inertia=float(squared_distances(X, centres).min(axis=1).sum()), iterations=it
    )


def kmeans(X: np.ndarray, k: int, n_init: int = 5, seed: int = 0) -> dict:
    """Best of `n_init` runs of Lloyd's algorithm from k-means++ seedings."""
    rng = np.random.default_rng(seed)
    return min((lloyd(X, kmeans_pp(X, k, rng).copy()) for _ in range(n_init)), key=lambda fit: fit["inertia"])


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index from the contingency table of two labellings."""
    table = pd.crosstab(a, b).to_numpy()
    pairs = lambda v: (v * (v - 1) / 2).sum()
    together, rows, cols, total = (
        pairs(table),
        pairs(table.sum(axis=1)),
        pairs(table.sum(axis=0)),
        len(a) * (len(a) - 1) / 2,
    )
    expected = rows * cols / total
    return float((together - expected) / ((rows + cols) / 2 - expected))


def prepare(d: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Logs for counts and money, logits for shares, then every column to mean 0 and standard deviation 1."""
    out = {}
    for c in columns:
        v = d[c].to_numpy(float)
        v = np.log(v) if c in LOGGED else logit(np.clip(v, 0.005, 0.995)) if c in SHARED else v
        out[c] = (v - v.mean()) / v.std()
    return np.column_stack(list(out.values()))


SIGNAL = COLUMNS[:8]
X = prepare(df, SIGNAL)
fit5 = kmeans(X, 5, n_init=10)
print(
    f"k = 5 on the eight behavioural columns, prepared: W = {fit5['inertia']:,.0f} after {fit5['iterations']} iterations | agreement with the planted personas (adjusted Rand) {adjusted_rand(fit5['labels'], truth):.3f}"
)
random_start = [lloyd(X, X[np.random.default_rng(s).choice(len(X), 5, replace=False)].copy())["inertia"] for s in range(30)]
plus_start = [lloyd(X, kmeans_pp(X, 5, np.random.default_rng(s)).copy())["inertia"] for s in range(30)]
print(
    f"30 single runs from random starting points: W from {min(random_start):,.0f} to {max(random_start):,.0f}, {np.mean(np.array(random_start) > 1.02 * fit5['inertia']):.0%} of runs end more than 2% above the best"
)
print(
    f"30 single runs from k-means++ seedings:     W from {min(plus_start):,.0f} to {max(plus_start):,.0f}, {np.mean(np.array(plus_start) > 1.02 * fit5['inertia']):.0%} of runs end more than 2% above the best"
)

# %% [markdown]
# > **Insight.** With the right number of groups and prepared columns, k-means agrees with the planted personas
# > at 0.80. It cannot reach 1: the personas overlap by construction, and a customer in the overlap belongs to
# > neither side with certainty.
# >
# > The seeding matters for single runs. From random starting points, 13% of runs stop more than 2% above the
# > best solution found. From k-means++ seedings, 3% do. Both reach the same best value within 30 runs, so with
# > several restarts the seeding changes the cost of the search, not its result.

# %% [markdown]
# ## 3 · Preparation decides the result
#
# The algorithm is now held fixed (k-means, $k = 5$, ten seedings) and only the table it is given changes.

# %%
raw = df[SIGNAL].to_numpy(float)
standardised = (raw - raw.mean(axis=0)) / raw.std(axis=0)
versions = {
    "Raw columns": raw,
    "Standardised only": standardised,
    "Logs and logits, then standardised": X,
    "The same, with the two noise columns": prepare(df, COLUMNS),
}
prep = {}
for name, table in versions.items():
    fit = kmeans(table, 5, n_init=10)
    sizes = np.bincount(fit["labels"], minlength=5) / len(df)
    prep[name] = {
        "adjusted Rand vs personas": adjusted_rand(fit["labels"], truth),
        "smallest group": sizes.min(),
        "largest group": sizes.max(),
    }
    if name == "Raw columns":
        raw_labels = fit["labels"]
prep = pd.DataFrame(prep).T
print(prep.to_string(float_format=lambda v: f"{v:.3f}"))
share_of_distance = raw.var(axis=0) / raw.var(axis=0).sum()
print(
    "\nshare of the squared distance between two raw rows that comes from each column: "
    + ", ".join(f"{c} {v:.1%}" for c, v in zip(SIGNAL, share_of_distance))
)
r2_basket = 1 - sum(df.basket[raw_labels == j].var() * (raw_labels == j).sum() for j in range(5)) / (
    df.basket.var() * len(df)
)
r2_recency = 1 - sum(df.recency[raw_labels == j].var() * (raw_labels == j).sum() for j in range(5)) / (
    df.recency.var() * len(df)
)
print(
    f"the raw-column 'segments' explain {r2_recency:.0%} of the variance of recency, {r2_basket:.0%} of basket size, and {1 - sum(df.coupon_share[raw_labels == j].var() * (raw_labels == j).sum() for j in range(5)) / (df.coupon_share.var() * len(df)):.0%} of coupon share"
)
junk = {}
for extra in (0, 2, 4, 8, 16):
    noise = np.random.default_rng(extra).normal(size=(len(df), extra))
    junk[extra] = adjusted_rand(kmeans(np.column_stack([X, noise]), 5, n_init=5)["labels"], truth)
print("adjusted Rand with extra columns of pure noise: " + ", ".join(f"{k} columns {v:.3f}" for k, v in junk.items()))

# %% [markdown]
# > **Insight.** Same algorithm, same $k$, four tables:
# >
# > - **Raw columns: 0.11.** One "segment" holds 79% of the customers and another 0.3%. Recency supplies 73% of
# >   the squared distance between two customers and basket size 21%. The other six columns share 6%. The
# >   segments explain 86% of the variance of recency and 6% of the variance of coupon use. They are recency
# >   bands.
# > - **Standardised only: 0.47.** Every column now has a vote, but the columns are skewed, and a handful of
# >   very long absences and very large baskets stretch the axes.
# > - **Logs and logits, then standardised: 0.80.**
# > - **Noise columns did not hurt.** I expected the two meaningless columns to blur the result, and added up to
# >   sixteen more to find the breaking point. Agreement stayed at 0.80 (0.799 to 0.804). Independent noise adds
# >   about the same amount to every distance, and with 12,000 customers the centres average it out. That would
# >   not hold for a few hundred customers, or for junk that is itself clustered, such as a store code.

# %% [markdown]
# ## 4 · How many groups?
#
# Five ways of asking, each computed here.
#
# - **The elbow.** $W_k$ against $k$. It always falls; the eye looks for a bend.
# - **The silhouette** (Rousseeuw, 1987). For each point, $s = (b - a) / \max(a, b)$, with $a$ its mean distance to
#   its own cluster and $b$ to the nearest other cluster. Averaged over points; higher is better.
# - **The gap statistic** (Tibshirani, Walther and Hastie, 2001). Compares $\log W_k$ with its expectation for data
#   with no clusters, drawn uniformly over the box spanned by the principal axes of the data:
#
#   $$\text{Gap}(k) = \mathbb{E}^*[\log W_k^*] - \log W_k, \qquad \hat k = \min\{k : \text{Gap}(k) \ge \text{Gap}(k + 1) - s_{k+1}\}$$
#
# - **BIC of a Gaussian mixture.** A probability model with $k$ components, each a Gaussian with its own mean and
#   covariance, fitted by EM. $\text{BIC} = -2 \log L + (\text{parameters}) \log n$ penalises the extra parameters.
# - **Stability** (Ben-Hur, Elisseeff and Guyon, 2002). Fit on two random subsamples and measure the agreement of
#   the two partitions on the customers the subsamples share. Real structure reproduces.


# %%
def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette width from the full distance matrix (use on a few thousand points at most)."""
    D = np.sqrt(squared_distances(X, X))
    ks = np.unique(labels)
    mean_to = np.column_stack([D[:, labels == k].mean(axis=1) for k in ks])  # mean distance to every cluster
    own = np.searchsorted(ks, labels)
    counts = np.bincount(own)
    a = mean_to[np.arange(len(X)), own] * counts[own] / np.maximum(counts[own] - 1, 1)  # exclude the point itself
    mean_to[np.arange(len(X)), own] = np.inf
    b = mean_to.min(axis=1)
    return float(np.where(counts[own] > 1, (b - a) / np.maximum(a, b), 0.0).mean())


def gap_statistic(X: np.ndarray, ks: list[int], refs: int = 8, seed: int = 0) -> pd.DataFrame:
    """Gap(k) and its standard error, with reference data uniform over the box of the principal axes."""
    rng = np.random.default_rng(seed)
    centred = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(centred, full_matrices=False)
    rotated = centred @ Vt.T
    lo, hi = rotated.min(axis=0), rotated.max(axis=0)
    rows = []
    for k in ks:
        log_w = np.log(kmeans(X, k, n_init=4, seed=seed)["inertia"])
        ref = np.array(
            [
                np.log(kmeans(rng.uniform(lo, hi, size=rotated.shape) @ Vt, k, n_init=2, seed=seed + b)["inertia"])
                for b in range(refs)
            ]
        )
        rows.append({"k": k, "gap": float(ref.mean() - log_w), "se": float(ref.std() * np.sqrt(1 + 1 / refs))})
    return pd.DataFrame(rows).set_index("k")


def gap_choice(table: pd.DataFrame) -> int:
    """Smallest k whose gap is within one standard error of the next one's; the largest k if none qualifies."""
    ks = list(table.index)
    for a, b in zip(ks[:-1], ks[1:]):
        if table.gap[a] >= table.gap[b] - table.se[b]:
            return a
    return ks[-1]


def fit_gmm(X: np.ndarray, k: int, labels: np.ndarray, iters: int = 300, tol: float = 1e-7, reg: float = 1e-6) -> dict:
    """Gaussian mixture with full covariances by EM, started from a hard partition."""
    n, d = X.shape
    resp = np.eye(k)[labels]
    previous = -np.inf
    for it in range(1, iters + 1):
        weight = resp.sum(axis=0)  # M step
        means = resp.T @ X / weight[:, None]
        log_p = np.empty((n, k))
        covs = []
        for j in range(k):
            centred = X - means[j]
            cov = (resp[:, j, None] * centred).T @ centred / weight[j] + reg * np.eye(d)
            covs.append(cov)
            L = np.linalg.cholesky(cov)
            solved = np.linalg.solve(L, centred.T)
            log_p[:, j] = (
                np.log(weight[j] / n) - 0.5 * (d * np.log(2 * np.pi) + (solved**2).sum(axis=0)) - np.log(np.diag(L)).sum()
            )
        total = logsumexp(log_p, axis=1)  # E step
        resp = np.exp(log_p - total[:, None])
        loglik = float(total.sum())
        if loglik - previous < tol * abs(loglik):
            break
        previous = loglik
    parameters = k - 1 + k * d + k * d * (d + 1) / 2
    return dict(
        weights=weight / n,
        means=means,
        covs=np.array(covs),
        resp=resp,
        loglik=loglik,
        bic=float(-2 * loglik + parameters * np.log(n)),
        iterations=it,
    )


def stability(X: np.ndarray, k: int, draws: int = 8, frac: float = 0.8, seed: int = 0) -> float:
    """Mean adjusted Rand index between partitions fitted on pairs of random subsamples, on the points they share."""
    rng = np.random.default_rng(seed)
    scores = []
    for b in range(draws):
        i, j = (rng.choice(len(X), int(frac * len(X)), replace=False) for _ in range(2))
        fit_i, fit_j = kmeans(X[i], k, n_init=3, seed=seed + b), kmeans(X[j], k, n_init=3, seed=seed + 100 + b)
        common = np.intersect1d(i, j)
        scores.append(
            adjusted_rand(
                squared_distances(X[common], fit_i["centres"]).argmin(axis=1),
                squared_distances(X[common], fit_j["centres"]).argmin(axis=1),
            )
        )
    return float(np.mean(scores))


KS = list(range(2, 9))
sub = np.random.default_rng(1).choice(len(X), 2500, replace=False)
FITS = {k: kmeans(X, k, n_init=8) for k in KS}
GMMS = {k: fit_gmm(X, k, FITS[k]["labels"]) for k in KS}
gap = gap_statistic(X, [1] + KS + [9])
choose = pd.DataFrame(
    {
        "W": [FITS[k]["inertia"] for k in KS],
        "silhouette": [silhouette(X[sub], FITS[k]["labels"][sub]) for k in KS],
        "gap": gap.gap[KS].to_numpy(),
        "gap SE": gap.se[KS].to_numpy(),
        "mixture BIC": [GMMS[k]["bic"] for k in KS],
        "stability": [stability(X, k) for k in KS],
        "adjusted Rand vs personas": [adjusted_rand(FITS[k]["labels"], truth) for k in KS],
    },
    index=pd.Index(KS, name="k"),
)
drop = -np.diff(choose.W) / choose.W.to_numpy()[:-1]
answers = {
    "Elbow (largest change in slope)": int(KS[1 + int(np.argmax(drop[:-1] - drop[1:]))]),
    "Silhouette": int(choose.silhouette.idxmax()),
    "Gap statistic": gap_choice(gap),
    "Mixture BIC": int(choose["mixture BIC"].idxmin()),
    "Stability (largest k above 0.9)": int(max([k for k in KS if choose.stability[k] > 0.9], default=2)),
}
print(choose.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 100 else f"{v:,.0f}"))
print("\nhow many groups? " + " | ".join(f"{name}: {k}" for name, k in answers.items()) + " | planted: 5")

# %%
fig, axes = plt.subplots(1, 4, figsize=(11.6, 3.2))
for ax, col, title in zip(
    axes,
    ("W", "silhouette", "gap", "stability"),
    ("Within-cluster sum of squares", "Silhouette", "Gap statistic", "Stability across subsamples"),
):
    ax.plot(KS, choose[col], "o-", color="C0", ms=4)
    ax.axvline(5, color=INK, lw=0.7, ls=":")
    ax.set(title=title, xlabel="k", xticks=KS)
    ax.title.set_fontsize(9.5)
axes[2].errorbar(KS, choose.gap, yerr=choose["gap SE"], fmt="none", ecolor="C0", capsize=2)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** The gap statistic, the mixture's BIC, stability and the elbow all say five. The silhouette says
# > four (0.226 against 0.208), and it is the index most often reported. It rewards compact, well-separated
# > groups, and two of the planted personas overlap enough that merging them scores better.
# >
# > Stability is not monotone: 0.997, 0.992, 0.887, 0.953, 0.832 for two to six groups. Four groups reproduce
# > less well than five, because there are several almost equally good ways to merge five groups into four and
# > different subsamples pick different ones. A dip followed by a recovery marks a level that is not natural.
# >
# > Agreement with the planted personas peaks at five (0.80) and falls to 0.58 at eight.

# %% [markdown]
# ## 5 · Would it have found groups in noise?
#
# The same pipeline is run on a table with the same number of customers, the same means and the same
# correlations between columns, and no groups: one multivariate Gaussian. If k-means with $k = 5$ returns five
# tidy-looking segments here too, tidy-looking segments are not evidence.

# %%
rng = np.random.default_rng(9)
null = rng.multivariate_normal(X.mean(axis=0), np.cov(X.T), size=len(X))
null = (null - null.mean(axis=0)) / null.std(axis=0)
null_fit = kmeans(null, 5, n_init=8)
null_gap = gap_statistic(null, [1] + KS + [9])
null_gmm = {
    k: fit_gmm(null, k, kmeans(null, k, n_init=3)["labels"] if k > 1 else np.zeros(len(null), int))["bic"]
    for k in (1, 2, 3, 5)
}
real_gmm1 = fit_gmm(X, 1, np.zeros(len(X), int))["bic"]
against_noise = pd.DataFrame(
    {
        "Customers": {
            "silhouette at k = 5": choose.silhouette[5],
            "stability at k = 5": choose.stability[5],
            "gap at k = 5": gap.gap[5],
            "groups chosen by the gap statistic": gap_choice(gap),
            "components chosen by mixture BIC": min(
                {1: real_gmm1} | {k: GMMS[k]["bic"] for k in KS},
                key=lambda k: ({1: real_gmm1} | {k: GMMS[k]["bic"] for k in KS})[k],
            ),
            "smallest group at k = 5": np.bincount(fit5["labels"]).min() / len(X),
        },
        "No structure": {
            "silhouette at k = 5": silhouette(null[sub], null_fit["labels"][sub]),
            "stability at k = 5": stability(null, 5),
            "gap at k = 5": null_gap.gap[5],
            "groups chosen by the gap statistic": gap_choice(null_gap),
            "components chosen by mixture BIC": min(null_gmm, key=null_gmm.get),
            "smallest group at k = 5": np.bincount(null_fit["labels"]).min() / len(null),
        },
    }
)
print(against_noise.to_string(float_format=lambda v: f"{v:.3f}"))


def two_axes(table: np.ndarray) -> np.ndarray:
    centred = table - table.mean(axis=0)
    return centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T


fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
show = np.random.default_rng(2).choice(len(X), 1500, replace=False)
for ax, table, fit, title in (
    (axes[0], X, fit5, "Customers: five groups found"),
    (axes[1], null, null_fit, "No structure: five groups 'found'"),
):
    xy = two_axes(table)
    for j in range(5):
        m = fit["labels"][show] == j
        ax.scatter(xy[show][m, 0], xy[show][m, 1], s=6, alpha=0.6, lw=0, color=f"C{j}")
    ax.set(title=title, xlabel="First principal axis", ylabel="Second principal axis")
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** On a table with no groups at all, k-means with $k = 5$ returns five segments as balanced as the
# > real ones (the smallest holds 17% of the customers, against 16% for the real table), and the two
# > scatterplots are not easy to tell apart. What separates them:
# >
# > | | Customers | No structure |
# > |---|---|---|
# > | Silhouette at five groups | 0.21 | 0.11 |
# > | Stability at five groups | 0.95 | 0.74 |
# > | Groups chosen by the gap statistic | 5 | 1 |
# > | Components chosen by mixture BIC | 5 | 1 |
# >
# > A silhouette of 0.21 is below the 0.25 that the usual rule of thumb requires for "any structure". The five
# > planted groups are there all the same. The number means little alone and a good deal next to its value on
# > data with no structure.

# %% [markdown]
# ## 6 · Which groups hold, and how sure is each label?
#
# Stability in section 4 was one number for the whole partition. The question a marketing team asks is about
# each segment: if this were redone next quarter on a different sample, would "bargain hunters" still exist?
#
# - **Per-cluster Jaccard** (Hennig, 2007). Refit on a subsample; for each original cluster take the best
#   overlap $|A \cap B| / |A \cup B|$ with any new cluster. Repeated, a mean above about 0.75 marks a cluster that
#   keeps reappearing; below 0.5 it is dissolving.
# - **Posterior membership.** The Gaussian mixture gives every customer a probability for each component. The
#   largest of them says how firmly that customer sits in their segment.


# %%
def cluster_jaccard(
    X: np.ndarray, labels: np.ndarray, k: int, draws: int = 20, frac: float = 0.8, seed: int = 0
) -> np.ndarray:
    """Mean best-match Jaccard overlap of each original cluster with the clusters of refits on subsamples."""
    rng = np.random.default_rng(seed)
    out = np.zeros((draws, k))
    for b in range(draws):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        new = kmeans(X[idx], k, n_init=3, seed=seed + b)["labels"]
        for j in range(k):
            mine = labels[idx] == j
            out[b, j] = max((mine & (new == m)).sum() / max((mine | (new == m)).sum(), 1) for m in range(k))
    return out.mean(axis=0)


names = [
    PERSONAS[pd.Series(truth[fit5["labels"] == j]).mode()[0]] for j in range(5)
]  # name each cluster by its majority persona
purity = float(np.mean([np.mean(truth[fit5["labels"] == j] == PERSONAS.index(names[j])) for j in range(5)]))
JACCARD = {k: cluster_jaccard(X, fit5["labels"] if k == 5 else FITS[k]["labels"], k, draws=10) for k in KS}
jac5, jac8 = JACCARD[5], JACCARD[8]
certainty = GMMS[5]["resp"].max(axis=1)
gmm_labels = GMMS[5]["resp"].argmax(axis=1)
segments = pd.DataFrame(
    {
        "share of customers": np.bincount(fit5["labels"]) / len(X),
        "of which the planted persona": [np.mean(truth[fit5["labels"] == j] == PERSONAS.index(names[j])) for j in range(5)],
        "Jaccard under resampling": jac5,
        "customers with membership below 0.8": [
            np.mean(certainty[gmm_labels == pd.Series(gmm_labels[fit5["labels"] == j]).mode()[0]] < 0.8) for j in range(5)
        ],
    },
    index=names,
)
print(segments.to_string(float_format=lambda v: f"{v:.3f}"))
majority = np.array(
    [pd.Series(truth[gmm_labels == j]).mode()[0] for j in range(5)]
)  # the persona each mixture component mostly holds
wrong = majority[gmm_labels] != truth
unsure = certainty < 0.8
print(
    f"\nk-means and the mixture agree at {adjusted_rand(fit5['labels'], gmm_labels):.3f} | mixture vs personas {adjusted_rand(gmm_labels, truth):.3f}, k-means vs personas {adjusted_rand(fit5['labels'], truth):.3f}"
)
print(
    f"customers with membership below 0.8: {unsure.mean():.1%}, of whom {wrong[unsure].mean():.0%} are in the wrong segment; above 0.8: {wrong[~unsure].mean():.1%} | overall {wrong.mean():.1%}"
)
print(
    f"at k = 8, per-cluster Jaccard ranges from {jac8.min():.2f} to {jac8.max():.2f}; {int((jac8 < 0.75).sum())} of 8 clusters are below 0.75"
)

# %% [markdown]
# > **Insight.** Each of the five clusters reappears on every resample (Jaccard 0.99 or more) and is 86% to 94%
# > one planted persona. At eight clusters, six of the eight fall below 0.75, the lowest at 0.39: they are
# > splits of real groups, and the split lands somewhere else on each sample.
# >
# > The mixture adds what k-means cannot give, a membership probability for each customer. For 13.6% of
# > customers the largest membership is below 0.8. Of those, 38% are in the wrong segment, against 3.2% of
# > everyone else. Knowing which labels are doubtful is worth more than a slightly better partition (the
# > mixture's agreement with the personas is 0.82, k-means' 0.80).

# %% [markdown]
# ## 7 · A segmentation is worth what it changes
#
# The retailer can send one of three offers, or nothing. Each has a cost, and each works on some customers and
# is wasted on others. In the simulator the incremental profit per customer over the next month is:
#
# | Persona | 10% coupon | Early access | Free-shipping win-back |
# |---|---|---|---|
# | Loyal regulars | -3 | +6 | -1 |
# | Big-basket occasionals | -5 | +9 | 0 |
# | Bargain hunters | +5 | 0 | +1 |
# | New and exploring | +2 | +3 | 0 |
# | Lapsing | +1 | 0 | +6 |
#
# The analyst does not have this table. They have a **randomised test**: every customer was sent one of the four
# options at random, and their profit over the month was recorded, with a great deal of noise.
#
# A policy is a rule that maps a segment to an offer. It is learned on half of the customers (the best-looking
# offer in each segment) and valued on the other half. Because the offers were assigned at random, the value
# of a policy $\pi$ over sending nothing needs no model: within each segment $s$, compare the customers who
# happened to receive what the policy would send with those who happened to receive nothing, and weight the
# segments by their size:
#
# $$\hat V(\pi) = \sum_s \frac{n_s}{n} \bigl( \bar y_{s,\,\pi(s)} - \bar y_{s,\,0} \bigr), \qquad
#   \widehat{\operatorname{SE}}^2 = \sum_s \Bigl(\frac{n_s}{n}\Bigr)^2 \Bigl( \frac{\hat\sigma^2_{s,\pi(s)}}{n_{s,\pi(s)}} + \frac{\hat\sigma^2_{s,0}}{n_{s,0}} \Bigr)$$

# %%
OFFERS = ["Nothing", "10% coupon", "Early access", "Free-shipping win-back"]
EFFECT = np.array(
    [[0, -3, 6, -1], [0, -5, 9, 0], [0, 5, 0, 1], [0, 2, 3, 0], [0, 1, 0, 6]], float
)  # persona x offer, $ per customer
BASELINE = np.array([60.0, 80.0, 25.0, 20.0, 5.0])  # monthly profit with no offer
rng = np.random.default_rng(77)
arm = rng.integers(0, 4, len(df))
profit = BASELINE[truth] + EFFECT[truth, arm] + rng.normal(0, 15, len(df))
half = rng.random(len(df)) < 0.5
FOLDS = [half, ~half]  # each half learns a policy that is valued on the other


def learn_policy(segment: np.ndarray, learn: np.ndarray) -> np.ndarray:
    """Best-looking offer for each segment, from the customers in `learn`."""
    policy = np.zeros(segment.max() + 1, int)
    for seg in range(segment.max() + 1):
        cells = [learn & (segment == seg) & (arm == a) for a in range(4)]
        policy[seg] = int(np.argmax([profit[c].mean() if c.sum() >= 5 else -np.inf for c in cells]))
    return policy


def policy_value(segment: np.ndarray, policy: np.ndarray, hold: np.ndarray) -> dict:
    """Incremental profit per customer of sending policy[segment] to the customers in `hold`, against sending nothing."""
    estimate, variance = 0.0, 0.0
    for seg in np.unique(segment[hold]):
        here = hold & (segment == seg)
        if policy[seg] == 0:
            continue
        treated, control = profit[here & (arm == policy[seg])], profit[here & (arm == 0)]
        weight = here.sum() / hold.sum()
        estimate += weight * (treated.mean() - control.mean())
        variance += weight**2 * (treated.var(ddof=1) / len(treated) + control.var(ddof=1) / len(control))
    return {
        "true": float(EFFECT[truth[hold], policy[segment[hold]]].mean()),
        "estimate": float(estimate),
        "se": float(np.sqrt(variance)),
    }


def cross_value(segment: np.ndarray) -> dict:
    """Learn on each half, value on the other, and average the two."""
    parts = [policy_value(segment, learn_policy(segment, fold), ~fold) for fold in FOLDS]
    return {
        "true value ($ per customer)": float(np.mean([p["true"] for p in parts])),
        "estimated from the test": float(np.mean([p["estimate"] for p in parts])),
        "standard error": float(np.sqrt(sum(p["se"] ** 2 for p in parts)) / 2),
    }


rfm = (
    pd.qcut(df.recency, 2, labels=False).to_numpy() * 2 + pd.qcut(df.orders * df.basket, 2, labels=False).to_numpy()
).astype(
    int
)  # recency x spend, a common rule of thumb
candidates = {
    "One offer for everyone (best single)": np.zeros(len(df), int),
    "Raw-column k-means, 5 groups": raw_labels,
    "Recency x spend, 4 groups": rfm,
    **{f"Prepared k-means, {k} groups": FITS[k]["labels"] for k in KS},
    "The planted personas (not available in practice)": truth,
}
value = pd.DataFrame({name: cross_value(seg) for name, seg in candidates.items()}).T
best_possible = float(EFFECT[truth].max(axis=1).mean())
five_policy = learn_policy(fit5["labels"], FOLDS[0])
single_offer = learn_policy(np.zeros(len(df), int), FOLDS[0])[0]
print(
    f"{len(df):,} customers in the test, each half learning a policy valued on the other | the best any policy could do: ${best_possible:.2f} per customer"
)
print(value.to_string(float_format=lambda v: f"{v:,.2f}"))
print("\nwhat the five-group policy sends: " + " | ".join(f"{names[j]}: {OFFERS[five_policy[j]]}" for j in range(5)))
print("the single best offer for everyone: " + OFFERS[single_offer])
wrong_offer = float(np.mean(five_policy[fit5["labels"]] != EFFECT.argmax(axis=1)[truth]))
print(f"customers who get an offer other than their persona's best under the five-group policy: {wrong_offer:.1%}")

# %% [markdown]
# > **Insight.** In the simulator, per customer per month:
# >
# > - **One offer for everyone** (early access): \$3.20.
# > - **Two segments: \$2.13.** Worse than no segmentation. Each of two coarse groups mixes personas that respond
# >   in opposite directions to the same offer, so the "best" offer per group is close to a coin toss that the
# >   noise decides.
# > - **Raw-column segments \$3.72, the recency-by-spend rule of thumb \$3.94, three and four clusters \$3.92
# >   and \$4.11.** All about the same.
# > - **Five segments: \$5.24.** That is 64% more than the best single offer and 92% of what knowing the planted
# >   personas would give (\$5.66). Six, seven and eight segments: \$5.20 to \$5.24. Nothing more.
# >
# > The value steps up exactly where the statistics of section 4 said the structure is, and it does not grow
# > with further splitting. The remaining \$0.43 is the 7.3% of customers whom overlap puts in the wrong
# > segment.
# >
# > The test itself is less sure than the simulator. It estimates the five-segment policy at \$4.91 (standard
# > error 0.53) and the single offer at \$3.29 (0.81). A test of 12,000 customers, with this much noise in a
# > month of profit, shows a difference of this size at well under two standard errors.
# >
# > **Decision.**
# >
# > 1. **Prepare before clustering:** logs for counts and money, logits for shares, then standardise. On raw
# >    columns the result is a recency report.
# > 2. **Five segments, not eight.** The extra three add no profit and do not survive a resample.
# > 3. **Show the null.** Any segmentation presented internally comes with the same pipeline run on structureless
# >    data beside it.
# > 4. **Send early access to loyal regulars, big-basket occasionals and new customers, the coupon to bargain
# >    hunters and free shipping to lapsing customers.** Stop sending coupons to everyone: for two personas they
# >    cost money.
# > 5. **Treat the 14% with membership below 0.8 as unassigned** for anything expensive.
# > 6. **Run the offer test again, larger, before booking the gain.** The direction is supported; the size is not
# >    yet measured.

# %% [markdown]
# ## 8 · Tests


# %%
def test_lloyd_matches_scikit_learn_from_the_same_start():
    start = kmeans_pp(X, 5, np.random.default_rng(3))
    ours = lloyd(X, start.copy())
    theirs = KMeans(5, init=start, n_init=1, algorithm="lloyd", tol=0, max_iter=500).fit(X)
    assert (
        ours["inertia"] == pytest.approx(theirs.inertia_, rel=1e-6)
        and adjusted_rand(ours["labels"], theirs.labels_) > 0.999
    )


def test_lloyd_never_increases_the_objective():
    centres = X[np.random.default_rng(0).choice(len(X), 6, replace=False)].copy()
    previous = np.inf
    for _ in range(15):
        step = lloyd(X, centres, iters=2)  # one assignment and one update
        assert step["inertia"] <= previous + 1e-6
        previous, centres = step["inertia"], step["centres"]


def test_kmeans_pp_spreads_the_first_centres():
    rng = np.random.default_rng(0)
    blobs = np.vstack([rng.normal(c, 0.1, size=(200, 2)) for c in ((0, 0), (5, 0), (0, 5), (5, 5))])
    hits = [len({tuple(np.round(c / 5)) for c in kmeans_pp(blobs, 4, np.random.default_rng(s))}) for s in range(50)]
    assert np.mean(np.array(hits) == 4) > 0.7  # usually one seed in each blob; uniform seeding manages that 9% of the time


def test_adjusted_rand_matches_scikit_learn_and_its_fixed_points():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 4, 3000), rng.integers(0, 6, 3000)
    assert adjusted_rand(a, b) == pytest.approx(adjusted_rand_score(a, b), abs=1e-12)
    assert adjusted_rand(a, a) == 1.0 and adjusted_rand(a, (a + 1) % 4) == 1.0 and abs(adjusted_rand(a, b)) < 0.01


def test_silhouette_matches_scikit_learn():
    i = np.random.default_rng(2).choice(len(X), 800, replace=False)
    assert silhouette(X[i], fit5["labels"][i]) == pytest.approx(silhouette_score(X[i], fit5["labels"][i]), abs=1e-9)


def test_gap_statistic_finds_planted_blobs_and_finds_one_group_in_a_single_blob():
    rng = np.random.default_rng(5)
    blobs = np.vstack([rng.normal(c, 0.5, size=(150, 2)) for c in ((0, 0), (6, 0), (3, 6))])
    assert gap_choice(gap_statistic(blobs, [1, 2, 3, 4, 5], refs=6)) == 3
    assert gap_choice(gap_statistic(rng.normal(size=(450, 2)), [1, 2, 3, 4], refs=6)) == 1


def test_em_matches_scikit_learn_and_increases_the_likelihood():
    ours = GMMS[5]
    theirs = GaussianMixture(
        5,
        covariance_type="full",
        means_init=ours["means"],
        weights_init=ours["weights"],
        precisions_init=np.linalg.inv(ours["covs"]),
        reg_covar=1e-6,
        tol=1e-9,
        max_iter=500,
    ).fit(X)
    assert ours["loglik"] / len(X) == pytest.approx(theirs.score(X), abs=2e-3)
    short, long = fit_gmm(X, 5, fit5["labels"], iters=3), fit_gmm(X, 5, fit5["labels"], iters=30)
    assert long["loglik"] > short["loglik"] and np.allclose(ours["resp"].sum(axis=1), 1)


def test_prepare_standardises_every_column():
    assert np.allclose(X.mean(axis=0), 0, atol=1e-9) and np.allclose(X.std(axis=0), 1, atol=1e-9)


def test_stability_is_high_for_separated_blobs_and_low_for_noise():
    rng = np.random.default_rng(6)
    blobs = np.vstack([rng.normal(c, 0.4, size=(300, 2)) for c in ((0, 0), (5, 0), (0, 5))])
    assert stability(blobs, 3, draws=4) > 0.95 and stability(rng.normal(size=(900, 6)), 5, draws=4) < 0.6


def test_cluster_jaccard_is_one_when_the_partition_is_reproduced():
    rng = np.random.default_rng(7)
    blobs = np.vstack([rng.normal(c, 0.2, size=(200, 2)) for c in ((0, 0), (8, 0), (0, 8))])
    labels = np.repeat([0, 1, 2], 200)
    assert cluster_jaccard(blobs, labels, 3, draws=5).min() > 0.99


def test_policy_value_estimator_is_unbiased_for_a_known_policy():
    hold, one = FOLDS[1], np.zeros(len(df), int)
    everyone_early = policy_value(one, np.array([2]), hold)
    assert everyone_early["true"] == pytest.approx(EFFECT[truth[hold], 2].mean())
    assert abs(everyone_early["estimate"] - everyone_early["true"]) < 3 * everyone_early["se"]
    assert everyone_early["estimate"] == pytest.approx(profit[hold & (arm == 2)].mean() - profit[hold & (arm == 0)].mean())
    nothing = policy_value(one, np.array([0]), hold)
    assert nothing["true"] == 0 and nothing["estimate"] == 0
    by_persona = policy_value(truth, EFFECT.argmax(axis=1), np.ones(len(df), bool))
    assert (
        by_persona["true"] == pytest.approx(best_possible)
        and abs(by_persona["estimate"] - best_possible) < 3 * by_persona["se"]
    )


def test_policy_is_learned_and_valued_on_different_customers():
    saved = profit.copy()
    profit[~FOLDS[0]] += 1000 * arm[~FOLDS[0]]  # distort only the half the policy is valued on
    try:
        assert (learn_policy(fit5["labels"], FOLDS[0]) == five_policy).all()
    finally:
        profit[:] = saved


def test_claims_preparation_and_seeding():
    ari = prep["adjusted Rand vs personas"]
    assert ari["Raw columns"] < 0.2 < ari["Standardised only"] < 0.6 < 0.75 < ari["Logs and logits, then standardised"]
    assert (
        share_of_distance[SIGNAL.index("recency")] > 0.6
        and prep.loc["Raw columns", "largest group"] > 0.7
        and r2_recency > 0.8
    )
    assert max(junk.values()) - min(junk.values()) < 0.02  # noise columns did not hurt
    assert np.mean(np.array(plus_start) > 1.02 * fit5["inertia"]) < np.mean(np.array(random_start) > 1.02 * fit5["inertia"])
    assert min(plus_start) == pytest.approx(min(random_start), rel=1e-6)


def test_claims_how_many_groups():
    assert (
        answers["Silhouette"] == 4
        and answers["Gap statistic"] == 5
        and answers["Mixture BIC"] == 5
        and answers["Stability (largest k above 0.9)"] == 5
    )
    assert choose.stability[4] < choose.stability[5] and choose.stability[5] > choose.stability[6]
    assert choose["adjusted Rand vs personas"].idxmax() == 5 and choose["adjusted Rand vs personas"][8] < 0.65


def test_claims_structure_against_noise():
    real, none = against_noise["Customers"], against_noise["No structure"]
    assert none["groups chosen by the gap statistic"] == 1 and none["components chosen by mixture BIC"] == 1
    assert real["groups chosen by the gap statistic"] == 5 and real["components chosen by mixture BIC"] == 5
    assert (
        none["silhouette at k = 5"] < 0.6 * real["silhouette at k = 5"] < 0.25
        and none["stability at k = 5"] < 0.8 < 0.9 < real["stability at k = 5"]
    )
    assert none["smallest group at k = 5"] > 0.12  # noise gives balanced-looking segments too


def test_claims_stability_and_certainty():
    assert jac5.min() > 0.95 and (jac8 < 0.75).sum() >= 5 and segments["of which the planted persona"].min() > 0.8
    assert wrong[unsure].mean() > 5 * wrong[~unsure].mean() and 0.08 < unsure.mean() < 0.2


def test_claims_what_the_segmentation_is_worth():
    v = value["true value ($ per customer)"]
    single, five = v["One offer for everyone (best single)"], v["Prepared k-means, 5 groups"]
    assert five > single + 1.5 and five > 0.9 * best_possible and v["Prepared k-means, 2 groups"] < single
    assert (
        abs(v["Prepared k-means, 8 groups"] - five) < 0.1
        and v["Raw-column k-means, 5 groups"] < five - 1
        and v["Recency x spend, 4 groups"] < five - 1
    )
    assert v["The planted personas (not available in practice)"] == pytest.approx(best_possible, abs=0.02)
    assert ((value["estimated from the test"] - v).abs() < 2.5 * value["standard error"]).all()
    assert [OFFERS[a] for a in five_policy] == [OFFERS[EFFECT[PERSONAS.index(n)].argmax()] for n in names]


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **The personas are Gaussian clouds on the very scale the preparation produces.** That is the case k-means
#   is built for. Real customers form a continuum with denser regions, not five clouds. The comparison with
#   structureless data and the resampling are how to find out which it is; they are not a guarantee of the
#   answer found here.
# - **Response was planted by persona.** The segments are worth money because the offers work differently on
#   exactly the groups that behaviour separates. Nothing forces that in practice: customers who look alike can
#   respond differently. Modelling the response directly (uplift, as in DS-01) does not depend on it.
# - **One snapshot.** Customers move between segments, new ones arrive with no history, and nothing here says
#   how often the segmentation has to be refitted.
# - **The null is one multivariate Gaussian.** Skewed data with a single mode can look clustered against it. The
#   gap statistic's uniform reference has the opposite bias.
# - **The offer test is small for its noise.** The difference between five segments and one offer is under two
#   standard errors, and each segment's best offer was itself chosen from noisy means.
# - **K-means assumes round clusters of similar size.** The mixture relaxes that and agreed here; on real data
#   the two can differ a great deal.

# %% tags=["export"]
show2 = np.random.default_rng(4).choice(len(X), 700, replace=False)
xy, xy_null = two_axes(X), two_axes(null)
scale_xy = lambda a: np.round(a / np.abs(xy).max(), 3)
jac_stats = {k: {"min": float(JACCARD[k].min()), "below": int((JACCARD[k] < 0.75).sum())} for k in KS}
results = {
    "n": int(len(df)),
    "personas": PERSONAS,
    "shares": SHARES,
    "prep": prep.reset_index(names="table").to_dict("records"),
    "share_of_distance": dict(zip(SIGNAL, share_of_distance.tolist())),
    "r2_recency": float(r2_recency),
    "junk": {str(k): float(v) for k, v in junk.items()},
    "seeding": {
        "random": float(np.mean(np.array(random_start) > 1.02 * fit5["inertia"])),
        "plus": float(np.mean(np.array(plus_start) > 1.02 * fit5["inertia"])),
    },
    "choose": choose.reset_index().to_dict("records"),
    "answers": answers,
    "against_noise": against_noise.reset_index(names="measure").to_dict("records"),
    "segments": segments.reset_index(names="segment").to_dict("records"),
    "certainty": {
        "unsure": float(unsure.mean()),
        "wrong_unsure": float(wrong[unsure].mean()),
        "wrong_sure": float(wrong[~unsure].mean()),
        "gmm_ari": adjusted_rand(gmm_labels, truth),
        "kmeans_ari": adjusted_rand(fit5["labels"], truth),
    },
    "jaccard": {str(k): v for k, v in jac_stats.items()},
    "value": value.reset_index(names="policy").to_dict("records"),
    "best_possible": best_possible,
    "wrong_offer": wrong_offer,
    "policy": {names[j]: OFFERS[five_policy[j]] for j in range(5)},
    "single_offer": OFFERS[single_offer],
    "points": scale_xy(xy[show2]).tolist(),
    "labels": {str(k): FITS[k]["labels"][show2].tolist() for k in KS},
    "points_null": scale_xy(xy_null[show2]).tolist(),
    "labels_null": null_fit["labels"][show2].tolist(),
    "widget_points": np.round(xy[show2[:420]], 3).tolist(),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds04_segmentation.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | ran in {time.time() - T0:.0f} s"
)
