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
# # Inventory: reorder points under lumpy demand and unreliable lead times
#
# **Question.** A distributor stocks 300 products from three kinds of supplier. Its rule is two weeks of extra
# stock for everything. It still runs out of some products while others gather dust. What should each product's
# reorder point be, and what is the right service level to aim for in the first place?
#
# **Why the obvious analysis fails.** The textbook answer is a safety-stock formula with a z-score. It assumes
# that demand during the lead time is normally distributed. For a product that sells a few times a month in
# uneven quantities and arrives from overseas in anything between three and seven weeks, that distribution is
# strongly skewed, and a normal quantile lands in the wrong place. The formula also takes the service target as
# given. A single target for every product is a second mistake: what a stockout costs and what a unit on the
# shelf costs differ by product, so the economic service level does too.
#
# **Approach.**
#
# 1. Simulate 300 products with four demand patterns, three supplier types and their costs, plus two years of
#    history of the kind a planner would actually have.
# 2. Classify demand with the Syntetos-Boylan scheme.
# 3. Set reorder points four ways: the rule of thumb, the normal formula, a gamma fit, and a bootstrap of
#    lead-time demand. Measure the service each one actually delivers against the target it was asked for.
# 4. Derive each product's economic service level from its costs, and check the formula against brute force.
# 5. Compare whole policies with a stock-and-flow simulation under common random numbers, and trace the
#    efficient frontier between money in stock and orders filled.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The catalogue
#
# Daily demand for product $i$ is a compound process: on any day there is demand with probability $\pi_i$, and
# when there is, its size is $1 + \text{NegBin}(r_i, p_i)$ with mean $m_i$:
#
# $$D_{it} = B_{it} \, (1 + N_{it}), \qquad B_{it} \sim \text{Bernoulli}(\pi_i), \quad N_{it} \sim \text{NegBin}(r_i, p_i)$$
#
# Four planted patterns cover the range a real catalogue shows: **smooth** (every day, steady size),
# **erratic** (every day, very uneven size), **intermittent** (occasional, steady size) and **lumpy**
# (occasional and uneven). A replenishment order placed on day $t$ arrives after a gamma-distributed lead time
# that depends on the supplier: local (about 4 days, reliable), regional (about 10) or import (about 32, with a
# coefficient of variation of 0.35).
#
# Stock is managed with an $(s, nQ)$ policy reviewed daily: when the inventory position (on hand plus on order)
# falls to $s$ or below, order enough multiples of $Q$ to bring it back above $s$. Unmet demand is lost. $Q$ is
# the economic order quantity. The decision studied here is $s$.

# %%
PATTERNS = ("smooth", "erratic", "intermittent", "lumpy")
SUPPLIERS = pd.DataFrame(
    {
        "supplier": ["Local", "Regional", "Import"],
        "lead_mean": [4.0, 10.0, 32.0],
        "lead_cv": [0.15, 0.25, 0.35],
        "share": [0.45, 0.35, 0.20],
    }
).set_index("supplier")
HOLDING_RATE, ORDER_COST, HISTORY_DAYS = 0.22, 40.0, 730


@dataclass(frozen=True)
class Catalogue:
    n: int = 300
    pattern_share: tuple = (0.40, 0.20, 0.25, 0.15)


def make_catalogue(c: Catalogue = Catalogue(), seed: int = 0) -> pd.DataFrame:
    """One row per product: demand parameters, supplier, costs and order quantity."""
    rng = np.random.default_rng(seed)
    pattern = rng.choice(len(PATTERNS), c.n, p=c.pattern_share)
    occur = np.select([pattern == 2, pattern == 3], [rng.uniform(0.10, 0.40, c.n), rng.uniform(0.06, 0.25, c.n)], 1.0)
    size = np.select(
        [pattern == 0, pattern == 1, pattern == 2],
        [rng.lognormal(2.2, 0.5, c.n), rng.lognormal(1.8, 0.5, c.n), rng.uniform(1.5, 4.0, c.n)],
        rng.lognormal(2.0, 0.5, c.n),
    ).clip(1.2)
    shape = np.array([8.0, 0.6, 6.0, 0.5])[pattern]  # negative-binomial shape: low means uneven sizes
    supplier = rng.choice(len(SUPPLIERS), c.n, p=SUPPLIERS.share)
    unit_cost = rng.lognormal(3.0, 0.9, c.n)
    sku = pd.DataFrame(
        {
            "sku": [f"P{i:03d}" for i in range(c.n)],
            "pattern": np.array(PATTERNS)[pattern],
            "supplier": SUPPLIERS.index[supplier],
            "occur": occur,
            "size_mean": size,
            "size_shape": shape,
            "lead_mean": SUPPLIERS.lead_mean.to_numpy()[supplier],
            "lead_cv": SUPPLIERS.lead_cv.to_numpy()[supplier],
            "unit_cost": unit_cost,
            "margin": unit_cost * rng.uniform(0.25, 0.60, c.n),
        }
    )
    sku["daily_mean"] = sku.occur * sku.size_mean
    sku["holding"] = HOLDING_RATE * sku.unit_cost  # $ per unit per year
    sku["Q"] = np.maximum(1, np.round(np.sqrt(2 * ORDER_COST * 365 * sku.daily_mean / sku.holding)))
    return sku


def draw_demand(sku: pd.DataFrame, shape: tuple, rng: np.random.Generator) -> np.ndarray:
    """Daily demand with dimensions (products, *shape)."""
    full = (len(sku), *shape)
    expand = lambda col: sku[col].to_numpy().reshape(-1, *([1] * len(shape)))
    r, m = expand("size_shape"), expand("size_mean")
    return (rng.random(full) < expand("occur")) * (1 + rng.negative_binomial(r, r / (r + m - 1), full))


def draw_lead(sku: pd.DataFrame, shape: tuple, rng: np.random.Generator) -> np.ndarray:
    """Lead times in whole days, at least one, with dimensions (products, *shape)."""
    expand = lambda col: sku[col].to_numpy().reshape(-1, *([1] * len(shape)))
    k = 1 / expand("lead_cv") ** 2
    return np.maximum(1, np.round(rng.gamma(k, expand("lead_mean") / k, (len(sku), *shape)))).astype(int)


SKU = make_catalogue(seed=1515)
rng_hist = np.random.default_rng(15)
history = draw_demand(SKU, (HISTORY_DAYS,), rng_hist)  # what the planner has: two years of daily demand
n_orders = (
    np.maximum(4, np.round(HISTORY_DAYS * SKU.daily_mean / SKU.Q)).to_numpy().astype(int)
)  # and the lead times of past purchase orders
po_history = [draw_lead(SKU.iloc[[i]], (n_orders[i],), rng_hist)[0] for i in range(len(SKU))]
SKU["annual_value"] = 365 * SKU.daily_mean * SKU.unit_cost
print(
    f"{len(SKU)} products | annual cost of goods ${SKU.annual_value.sum() / 1e6:.1f}M | purchase orders on record per product: "
    f"median {int(np.median(n_orders))}, min {n_orders.min()}"
)
SKU.groupby(["pattern", "supplier"], sort=False).size().unstack(fill_value=0).reindex(PATTERNS)[list(SUPPLIERS.index)]

# %% [markdown]
# ## 2 · Reading the demand pattern from history
#
# **Why.** The planner does not know which pattern a product follows. The Syntetos-Boylan classification
# recovers it from two statistics of the sales history: the average interval between days with demand (ADI)
# and the squared coefficient of variation of the non-zero sizes (CV²). The cut-offs, 1.32 and 0.49, come from
# comparing the error of forecasting methods for intermittent demand and are the standard in the field.


# %%
def classify(hist: np.ndarray) -> pd.DataFrame:
    """ADI, CV^2 of non-zero demand and the Syntetos-Boylan class for every row of `hist`."""
    nonzero = hist > 0
    sizes = np.where(nonzero, hist, np.nan)
    adi = hist.shape[1] / np.maximum(nonzero.sum(axis=1), 1)
    cv2 = (np.nanstd(sizes, axis=1) / np.nanmean(sizes, axis=1)) ** 2
    label = np.select(
        [(adi < 1.32) & (cv2 < 0.49), (adi < 1.32), (cv2 < 0.49)], ["smooth", "erratic", "intermittent"], "lumpy"
    )
    return pd.DataFrame({"adi": adi, "cv2": cv2, "class": label})


CLS = classify(history)
SKU["class"] = CLS["class"].to_numpy()
confusion = pd.crosstab(SKU.pattern, SKU["class"]).reindex(index=PATTERNS, columns=PATTERNS, fill_value=0)
print(
    f"Share of products whose planted pattern is recovered from two years of history: {(SKU.pattern == SKU['class']).mean():.1%}"
)
confusion

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw={"width_ratios": [1, 1.3]})
ax = axes[0]
for j, pat in enumerate(PATTERNS):
    m = (SKU.pattern == pat).to_numpy()
    ax.scatter(CLS.adi[m], CLS.cv2[m], s=12, color=f"C{j}", label=pat, alpha=0.8, linewidths=0)
ax.axvline(1.32, color=INK, ls=":", lw=1)
ax.axhline(0.49, color=INK, ls=":", lw=1)
ax.set(
    xscale="log",
    yscale="log",
    xlabel="Average days between demands (ADI)",
    ylabel="CV² of demand size",
    title="Four patterns, two statistics",
)
ax.legend(loc="upper left", fontsize=8)
ax = axes[1]
example = [int(np.flatnonzero((SKU.pattern == pat).to_numpy())[0]) for pat in ("smooth", "lumpy")]
for row, (i, color) in enumerate(zip(example, ("C0", "C3"))):
    ax.vlines(
        np.arange(120), 1.15 * (1 - row), 1.15 * (1 - row) + history[i, :120] / history[i, :120].max(), color=color, lw=1.3
    )
    ax.text(121, 1.15 * (1 - row) + 0.45, SKU.pattern[i], fontsize=9, color=color, va="center")
ax.set(
    yticks=[],
    xlabel="Day",
    title="120 days of a smooth and a lumpy product (each scaled to its own maximum)",
    xlim=(0, 135),
)
ax.grid(visible=False)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Two statistics separate the four patterns cleanly with two years of history. The classes matter
# > below because the methods fail on different ones.
#
# ## 3 · Five ways to set a reorder point
#
# **Why.** The reorder point must cover demand over the **protection period**: the lead time plus the one day
# between reviews. Call that random quantity $X$. For a target cycle service level $\alpha$ (the share of
# replenishment cycles with no stockout), the reorder point is the $\alpha$-quantile of $X$. The five methods
# differ only in how they estimate that quantile from the same history:
#
# - **Rule of thumb.** Expected demand over the lead time plus fourteen days of average demand. No $\alpha$.
# - **Normal formula.** $s = \mu_X + z_\alpha \sigma_X$ with $\mu_X = \mu_L \mu_D$ and
#   $\sigma_X^2 = \mu_L \sigma_D^2 + \mu_D^2 \sigma_L^2$, the textbook safety-stock formula.
# - **Gamma fit.** The same mean and variance, with a gamma distribution in place of the normal. It is
#   non-negative and right-skewed, as demand over a protection period is.
# - **Bootstrap.** Resample a lead time from the purchase-order record, pick a random start day, and add up
#   that many consecutive days of the product's own history. Repeat, and read the quantile off the result.
#   It assumes no distributional shape and inherits whatever structure the history has.
# - **Bootstrap with pooled lead times.** The same, drawing lead times from every purchase order placed with
#   the product's supplier and not only its own. A slow product has a handful of orders on record; its supplier
#   has hundreds.

# %%
Z = stats.norm.ppf
PROTECT = 1  # days of review added to the lead time


def moments(hist: np.ndarray, leads: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and variance of demand over the protection period, from history."""
    mu_d, var_d = hist.mean(axis=1), hist.var(axis=1, ddof=1)
    mu_l = np.array([l.mean() for l in leads]) + PROTECT
    var_l = np.array([l.var(ddof=1) for l in leads])
    return mu_l * mu_d, mu_l * var_d + mu_d**2 * var_l


def bootstrap_draws(hist: np.ndarray, leads: list[np.ndarray], draws: int = 4000, seed: int = 0) -> list[np.ndarray]:
    """Resampled demand over the protection period, one array of `draws` values per product."""
    rng = np.random.default_rng(seed)
    cum = np.concatenate([np.zeros((len(hist), 1)), np.cumsum(hist, axis=1)], axis=1)
    out = []
    for i in range(len(hist)):
        span = rng.choice(leads[i], draws) + PROTECT
        start = (rng.random(draws) * (hist.shape[1] - span + 1)).astype(int)
        out.append(cum[i, start + span] - cum[i, start])
    return out


po_pooled = SKU.supplier.map(
    {
        sup: np.concatenate([po_history[i] for i in np.flatnonzero((SKU.supplier == sup).to_numpy())])
        for sup in SUPPLIERS.index
    }
).tolist()
MU, VAR = moments(history, po_history)
BOOT, BOOT_POOLED = bootstrap_draws(history, po_history), bootstrap_draws(history, po_pooled, seed=1)


def reorder_points(alpha: np.ndarray | float) -> pd.DataFrame:
    """Reorder point of every product under each method, for target cycle service level(s) `alpha`."""
    alpha = np.broadcast_to(np.asarray(alpha, dtype=float), MU.shape)
    lead_mean = np.array([l.mean() for l in po_history])
    return pd.DataFrame(
        {
            "Rule of thumb: lead time + 14 days": history.mean(axis=1) * (lead_mean + 14),
            "Normal formula": MU + Z(alpha) * np.sqrt(VAR),
            "Gamma fit": stats.gamma.ppf(alpha, MU**2 / VAR, scale=VAR / MU),
            "Bootstrap, own lead times": np.array([np.quantile(b, a) for b, a in zip(BOOT, alpha)]),
            "Bootstrap, lead times pooled by supplier": np.array([np.quantile(b, a) for b, a in zip(BOOT_POOLED, alpha)]),
        }
    ).apply(np.ceil)


def true_protection_demand(sku: pd.DataFrame, draws: int = 20_000, seed: int = 1) -> np.ndarray:
    """Demand over the protection period drawn from the true process, shape (products, draws)."""
    rng = np.random.default_rng(seed)
    days = draw_lead(sku, (draws,), rng) + PROTECT
    k = rng.binomial(days, sku.occur.to_numpy()[:, None])  # days with demand
    r, m = sku.size_shape.to_numpy()[:, None], sku.size_mean.to_numpy()[:, None]
    return k + np.where(k > 0, rng.negative_binomial(np.maximum(k, 1) * r, r / (r + m - 1)), 0)


TRUE_X = true_protection_demand(SKU)
TARGET = 0.95
S95 = reorder_points(TARGET)
achieved = pd.DataFrame({name: (TRUE_X <= S95[name].to_numpy()[:, None]).mean(axis=1) for name in S95})
calibration = achieved.groupby(SKU.pattern.to_numpy()).mean().reindex(PATTERNS)
calibration.loc["all products"] = achieved.mean()
by_supplier = achieved.groupby(SKU.supplier.to_numpy()).mean().reindex(SUPPLIERS.index)
spread = pd.DataFrame(
    {
        "share of products within 2 points of the target": ((achieved - TARGET).abs() <= 0.02).mean(),
        "share below 90%": (achieved < 0.90).mean(),
        "share above 99%": (achieved > 0.99).mean(),
        "mean absolute miss, few orders on record (under 10)": (achieved - TARGET).abs()[n_orders < 10].mean(),
        "mean absolute miss, 10 orders or more": (achieved - TARGET).abs()[n_orders >= 10].mean(),
    }
)
pd.concat([calibration, by_supplier]).rename_axis("achieved cycle service; target 95%")

# %%
spread

# %%
targets = [0.90, 0.95, 0.98, 0.99, 0.995]
stockout = pd.DataFrame(
    {
        f"{t:.1%}": {
            name: 1 - (TRUE_X <= col.to_numpy()[:, None]).mean()
            for name, col in reorder_points(t).drop(columns=S95.columns[0]).items()
        }
        for t in targets
    }
)
stockout.loc["Intended stockout probability"] = [1 - t for t in targets]
stockout.rename_axis("stockout probability per cycle, by target").map("{:.2%}".format)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
worst = int(((SKU.pattern == "lumpy") & (SKU.supplier == "Import")).to_numpy().argmax())
x = TRUE_X[worst]
ax.hist(x, bins=60, density=True, color="C5", alpha=0.6, label="True demand over the protection period")
grid = np.linspace(0, np.quantile(x, 0.999), 300)
ax.plot(
    grid, stats.norm.pdf(grid, MU[worst], np.sqrt(VAR[worst])), color="C1", label="Normal with the same mean and variance"
)
ax.plot(
    grid,
    stats.gamma.pdf(grid, MU[worst] ** 2 / VAR[worst], scale=VAR[worst] / MU[worst]),
    color="C0",
    label="Gamma with the same mean and variance",
)
for name, color in (("Normal formula", "C1"), ("Gamma fit", "C0"), ("Bootstrap, lead times pooled by supplier", "C2")):
    ax.axvline(S95[name][worst], color=color, ls="--", lw=1.2)
ax.axvline(np.quantile(x, TARGET), color=INK, ls=":", lw=1.5)
ax.set(
    title=f"{SKU.sku[worst]}: lumpy demand, import supplier", xlabel="Units demanded over the protection period", yticks=[]
)
ax.legend(loc="upper right", fontsize=8)
ax = axes[1]
w = 0.16
for j, name in enumerate(S95):
    ax.bar(
        np.arange(len(PATTERNS)) + (j - 2) * w,
        100 * calibration.loc[list(PATTERNS), name],
        w,
        color=["C5", "C1", "C0", "C3", "C2"][j],
        label=name.split(":")[0],
    )
ax.axhline(100 * TARGET, color=INK, ls=":", lw=1.2)
ax.set(
    xticks=np.arange(len(PATTERNS)),
    xticklabels=PATTERNS,
    ylim=(80, 101),
    ylabel="Achieved cycle service, %",
    title="Asked for 95%. Delivered:",
)
ax.legend(loc="lower left", fontsize=8)
ax.grid(axis="x", visible=False)
fig.tight_layout()

# %% [markdown]
# > **Insight.** The rule of thumb does not carry too little stock or too much. It does both. A fixed fourteen
# > days over-protects products with short, reliable lead times and under-protects imports, where the uncertainty
# > about when the order arrives dwarfs fourteen days of demand.
#
# > **Insight.** At a 95% target the normal formula is only slightly optimistic. Its failure is in the tail.
# > Asked for 99.5%, it runs out almost four times as often as intended, because demand over a protection period
# > is right-skewed and a normal quantile sits too low. The gamma fit, with the same two moments, is accurate at
# > every target.
#
# > **Insight.** The amount of evidence matters as much as the method. A product's own purchase-order record is
# > short: a median of fourteen orders and as few as four. Drawing lead times from all of a supplier's orders
# > puts about four products in five within two points of the target, against two in three without pooling.
#
# > **Decision.** Estimate lead-time uncertainty at supplier level. Use the pooled bootstrap for targets up to
# > 98% and the gamma fit above that, where two years of history are too few to resample the far tail.
#
# ## 4 · What service level is worth paying for?
#
# **Why.** A 95% target for every product treats a \$3 gasket and a \$400 motor alike. The economic target
# balances the two costs at the margin. Raising $s$ by one unit adds one unit to average stock, which costs $h$
# per year. It saves the margin $p$ on one lost sale in each cycle that would have run out, and there are
# $D/Q$ cycles a year. With lost sales the optimum satisfies
#
# $$P(X > s^*) = \frac{h \, Q}{h \, Q + p \, D} \qquad \Longleftrightarrow \qquad \alpha^* = \frac{p \, D}{h \, Q + p \, D}$$
#
# Expensive, slow, low-margin products get a lower target; cheap, fast, high-margin ones a higher one. The
# formula is checked in section 6 against a brute-force search over reorder points in the simulator. A second
# route to the same answer skips the formula: simulate each product over a grid of reorder points, using only
# resampled history, and keep the cheapest. Both are carried into section 5.


# %%
def economic_alpha(sku: pd.DataFrame, stockout_weight: float = 1.0) -> np.ndarray:
    """Cost-optimal cycle service level per product. `stockout_weight` scales the cost of a lost sale."""
    annual = 365 * sku.daily_mean
    return (
        stockout_weight * sku.margin * annual / (sku.holding * sku.Q + stockout_weight * sku.margin * annual)
    ).to_numpy()


SKU["alpha_star"] = economic_alpha(SKU)
SKU.groupby("supplier", sort=False).alpha_star.describe()[["min", "25%", "50%", "75%", "max"]].reindex(SUPPLIERS.index)

# %% [markdown]
# ## 5 · Whole policies, simulated
#
# **Why.** Cycle service is the textbook target, and it is not what the business feels. What matters is units
# on the shelf (money tied up) and units not sold (margin lost). Both depend on the full dynamics: order sizes,
# overlapping orders, the undershoot below $s$ when a large demand triggers an order. So each policy is run
# through a daily stock-and-flow simulation of all 300 products for a year, six times over, after a 60-day
# warm-up.
#
# Every policy faces **the same demand and the same lead times** (common random numbers). Differences between
# policies are then differences in policy, not in luck, and far fewer replications are needed to see them.


# %%
def simulate(
    s: np.ndarray, Q: np.ndarray, demand: np.ndarray, lead: np.ndarray, burn: int = 60, track: int | None = None
) -> dict:
    """Daily (s, nQ) policy with lost sales. demand and lead have shape (products, replications, days).

    Returns per-product yearly averages over replications; with `track`, also the on-hand path of that product.
    """
    N, R, T = demand.shape
    on_hand = np.repeat((s + Q)[:, None], R, axis=1).astype(float)
    on_order = np.zeros((N, R))
    arrivals = np.zeros((N, R, T + int(lead.max()) + 2))
    sold, lost, stock = np.zeros((N, R)), np.zeros((N, R)), np.zeros((N, R))
    received, sold_all, start_stock, path = np.zeros((N, R)), np.zeros((N, R)), on_hand.copy(), []
    for t in range(T):
        on_hand += arrivals[:, :, t]
        on_order -= arrivals[:, :, t]
        received += arrivals[:, :, t]
        sale = np.minimum(on_hand, demand[:, :, t])
        on_hand -= sale
        sold_all += sale
        if t >= burn:
            sold += sale
            lost += demand[:, :, t] - sale
            stock += on_hand
        position = on_hand + on_order
        qty = np.where(position <= s[:, None], np.ceil((s[:, None] - position + 1) / Q[:, None]), 0) * Q[:, None]
        i, r = np.nonzero(qty)
        np.add.at(arrivals, (i, r, t + 1 + lead[i, r, t]), qty[i, r])
        on_order += qty
        if track is not None:
            path.append(on_hand[track, 0])
    years = (T - burn) / 365
    return {
        "fill": sold.sum(axis=1) / np.maximum((sold + lost).sum(axis=1), 1),
        "on_hand": stock.mean(axis=1) / (T - burn),
        "lost": lost.mean(axis=1) / years,
        "sold": sold.mean(axis=1) / years,
        "path": np.array(path),
        "balance": float(np.abs(start_stock + received - sold_all - on_hand).max()),
    }


def score(run: dict, sku: pd.DataFrame = None) -> dict:
    """Catalogue-level outcome of a simulated policy, in dollars a year."""
    sku = SKU if sku is None else sku
    stock_value, holding, lost_margin = (
        run["on_hand"] @ sku.unit_cost,
        run["on_hand"] @ sku.holding,
        run["lost"] @ sku.margin,
    )
    return {
        "stock_value": stock_value,
        "holding_cost": holding,
        "lost_margin": lost_margin,
        "total_cost": holding + lost_margin,
        "fill_rate": run["sold"].sum() / (run["sold"] + run["lost"]).sum(),
        "value_fill_rate": (run["sold"] @ sku.margin) / ((run["sold"] + run["lost"]) @ sku.margin),
    }


def optimise_by_simulation(
    levels: np.ndarray = np.linspace(0.50, 0.999, 26), reps: int = 4, days: int = 425, seed: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Reorder point per product that minimises simulated cost, using only what the planner has.

    Demand is resampled day by day from each product's history and lead times from its supplier's purchase orders.
    Every candidate level faces the same resampled year (common random numbers). Returns (s, level chosen).
    """
    rng = np.random.default_rng(seed)
    days_idx = rng.integers(0, HISTORY_DAYS, (len(SKU), reps, days))
    demand = np.take_along_axis(np.repeat(history[:, None, :], reps, axis=1), days_idx, axis=2)
    lead = np.stack([rng.choice(po_pooled[i], (reps, days)) for i in range(len(SKU))])
    candidates = np.ceil(np.stack([np.quantile(b, levels) for b in BOOT_POOLED]))
    cost = np.empty(candidates.shape)
    for j in range(len(levels)):
        run = simulate(candidates[:, j], SKU.Q.to_numpy(), demand, lead)
        cost[:, j] = run["on_hand"] * SKU.holding + run["lost"] * SKU.margin
    best = cost.argmin(axis=1)
    return candidates[np.arange(len(SKU)), best], levels[best]


REPS, DAYS = 6, 425
rng_sim = np.random.default_rng(2026)
DEMAND, LEAD = draw_demand(SKU, (REPS, DAYS), rng_sim), draw_lead(SKU, (REPS, DAYS), rng_sim)
Q = SKU.Q.to_numpy()
POOLED = "Bootstrap, lead times pooled by supplier"
S_ECON = reorder_points(SKU.alpha_star.to_numpy())[POOLED]
S_OPT, SKU["alpha_sim"] = optimise_by_simulation()
policies = {
    "Rule of thumb: lead time + 14 days": S95["Rule of thumb: lead time + 14 days"],
    "Normal formula at 95%": S95["Normal formula"],
    "Bootstrap at 95%": S95[POOLED],
    "Bootstrap at the closed-form economic level": S_ECON,
    "Reorder point optimised by simulation": pd.Series(S_OPT),
}
runs = {name: simulate(s.to_numpy(), Q, DEMAND, LEAD) for name, s in policies.items()}
outcome = pd.DataFrame({name: score(run) for name, run in runs.items()}).T
outcome.assign(
    stock_value=outcome.stock_value / 1e3,
    holding_cost=outcome.holding_cost / 1e3,
    lost_margin=outcome.lost_margin / 1e3,
    total_cost=outcome.total_cost / 1e3,
).rename_axis("money in $ thousand")

# %%
print(
    f"Economic service level, median over products: closed form {SKU.alpha_star.median():.3f}, chosen by simulation {SKU.alpha_sim.median():.3f}; "
    f"rank correlation {stats.spearmanr(SKU.alpha_star, SKU.alpha_sim)[0]:.2f}"
)
SKU.groupby("supplier", sort=False)[["alpha_star", "alpha_sim"]].median().reindex(SUPPLIERS.index)

# %%
detail = (
    pd.DataFrame(
        {
            name: pd.DataFrame({"h": run["on_hand"] * SKU.holding, "l": run["lost"] * SKU.margin})
            .groupby(SKU.supplier.to_numpy())
            .sum()
            .stack()
            for name, run in runs.items()
        }
    ).T
    / 1e3
)
detail.columns = [f"{sup}: {'holding' if kind == 'h' else 'lost margin'}" for sup, kind in detail.columns]
detail[[c for sup in SUPPLIERS.index for c in detail.columns if c.startswith(sup)]].rename_axis(
    "$ thousand a year, by supplier"
)

# %% [markdown]
# The frontier asks the allocation question directly. For a given amount of money in stock, how many orders
# can be filled? Two families of policy are traced: one target for every product, from 80% to 99.5%, and the
# economic rule with the cost of a lost sale scaled up or down, which moves along the same trade-off while
# keeping each product's target proportionate to its own costs.

# %%
uniform_levels = [0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]
weights = [0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.7, 3.0, 6.0]
frontier = []
for a in uniform_levels:
    frontier.append(
        {"family": "One target for all", "setting": a}
        | score(simulate(reorder_points(a)[POOLED].to_numpy(), Q, DEMAND, LEAD))
    )
for wgt in weights:
    s = reorder_points(economic_alpha(SKU, wgt))[POOLED].to_numpy()
    frontier.append({"family": "Economic target per product", "setting": wgt} | score(simulate(s, Q, DEMAND, LEAD)))
frontier = pd.DataFrame(frontier)
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
ax = axes[0]
for fam, color in (("One target for all", "C5"), ("Economic target per product", "C0")):
    f = frontier[frontier.family == fam]
    ax.plot(f.stock_value / 1e3, 100 * f.value_fill_rate, "o-", color=color, ms=4, label=fam)
for name, marker in (("Rule of thumb: lead time + 14 days", "s"), ("Normal formula at 95%", "^")):
    ax.scatter(
        outcome.stock_value[name] / 1e3,
        100 * outcome.value_fill_rate[name],
        marker=marker,
        color="C1",
        zorder=3,
        s=45,
        label=name.split(":")[0],
    )
ax.set(
    xlabel="Average stock, $ thousand",
    ylabel="Margin-weighted fill rate, %",
    title="Efficient frontier: stock against service",
)
ax.legend(loc="lower right", fontsize=8)
ax = axes[1]
ax.barh([n.split(":")[0] for n in outcome.index][::-1], outcome.holding_cost[::-1] / 1e3, color="C0", label="Holding cost")
ax.barh(
    [n.split(":")[0] for n in outcome.index][::-1],
    outcome.lost_margin[::-1] / 1e3,
    left=outcome.holding_cost[::-1] / 1e3,
    color="C1",
    label="Lost margin",
)
ax.set(xlabel="$ thousand a year", title="Total cost of each policy")
ax.set_xlim(0, (outcome.holding_cost + outcome.lost_margin).max() / 1e3 * 1.4)  # room for the legend beside the bars
ax.legend(loc="lower right", fontsize=8)
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", visible=False)
fig.tight_layout()

# %%
uni, eco = (
    frontier[frontier.family == f].sort_values("stock_value") for f in ("One target for all", "Economic target per product")
)
at_same_stock = np.interp(uni.stock_value, eco.stock_value, eco.value_fill_rate) - uni.value_fill_rate.to_numpy()
overlap = (uni.stock_value >= eco.stock_value.min()) & (uni.stock_value <= eco.stock_value.max())
print(
    f"Margin-weighted fill rate, economic targets minus one target, at the same money in stock: "
    f"{100 * at_same_stock[overlap.to_numpy()].mean():+.2f} points on average over the overlapping range"
)
cheapest = frontier.loc[
    frontier.groupby("family").total_cost.idxmin(), ["family", "setting", "stock_value", "total_cost", "value_fill_rate"]
]
cheapest

# %% [markdown]
# > **Insight.** Leaving the rule of thumb is worth about a fifth of the cost, with less money in stock and less
# > lost margin at the same time, because stock moves from products that did not need it to products that did.
# > After that the curve is flat: every calibrated policy lands within a few percent of every other.
#
# > **Insight.** Two refinements that should help on paper do not. Product-specific economic service levels
# > shift cost from lost margin to holding and leave the total where it was, and at equal money in stock they
# > fill no more orders than a single target. The formula is not the problem: it is within a few percent of the
# > brute-force optimum (section 6). The cost curve is simply flat near its minimum. Optimising each reorder
# > point by simulation is no better out of sample and is worse on imports, where two years of resampled history
# > are too few and the search fits noise.
#
# > **Decision.** Adopt one target between 95% and 97%, set with the pooled bootstrap. Show finance the frontier
# > as the real choice: each point trades a known amount of cash in stock for a known amount of lost margin. Do
# > not invest in per-product optimisation until there is more history than two years.
#
# ## 6 · Tests


# %%
def test_simulator_conserves_stock():
    assert all(run["balance"] < 1e-6 for run in runs.values())


def test_simulator_on_a_case_with_a_known_answer():
    demand = np.full((2, 1, 200), 5.0)
    lead = np.full((2, 1, 200), 3)
    exact = simulate(
        np.array([20.0, 14.0]), np.array([50.0, 50.0]), demand, lead, burn=20
    )  # needs 5 x (3 + 1) = 20 to never run out
    assert exact["fill"][0] == 1.0 and exact["fill"][1] < 1.0 and exact["lost"][0] == 0


def test_demand_generator_matches_its_parameters():
    big = draw_demand(SKU.iloc[:40], (40_000,), np.random.default_rng(0))
    assert np.allclose(big.mean(axis=1), SKU.daily_mean[:40], rtol=0.06)


def test_classification_recovers_the_planted_patterns():
    assert (SKU.pattern == SKU["class"]).mean() > 0.85


def test_protection_period_moments_match_the_formula():
    k = n_orders >= 20
    assert np.median(np.abs(TRUE_X[k].mean(axis=1) / MU[k] - 1)) < 0.08
    assert np.median(np.abs(TRUE_X[k].var(axis=1) / VAR[k] - 1)) < 0.35


def test_common_random_numbers():
    a, b = simulate(policies["Bootstrap at 95%"].to_numpy(), Q, DEMAND, LEAD), runs["Bootstrap at 95%"]
    assert np.array_equal(a["sold"], b["sold"])
    assert np.allclose(
        (runs["Normal formula at 95%"]["sold"] + runs["Normal formula at 95%"]["lost"]), b["sold"] + b["lost"]
    )


def test_closed_form_economic_level_is_close_to_brute_force_on_the_true_process():
    picks = np.flatnonzero(n_orders >= 12)[:16]
    grid = np.linspace(0.5, 0.999, 40)
    sub = SKU.iloc[np.repeat(picks, len(grid))].reset_index(drop=True)
    s = np.ceil(np.concatenate([np.quantile(TRUE_X[i], grid) for i in picks]))
    rng = np.random.default_rng(5)
    demand = np.repeat(
        draw_demand(SKU.iloc[picks], (6, 790), rng), len(grid), axis=0
    )  # the same years for every candidate level
    lead = np.repeat(draw_lead(SKU.iloc[picks], (6, 790), rng), len(grid), axis=0)
    run = simulate(s, sub.Q.to_numpy(), demand, lead)
    cost = (run["on_hand"] * sub.holding + run["lost"] * sub.margin).to_numpy().reshape(len(picks), len(grid))
    at_formula = cost[
        np.arange(len(picks)), np.abs(grid[None, :] - SKU.alpha_star.to_numpy()[picks][:, None]).argmin(axis=1)
    ]
    globals()["FORMULA_GAP"] = float(np.median(at_formula / cost.min(axis=1)))
    assert FORMULA_GAP < 1.10


def test_rule_of_thumb_overprotects_local_and_underprotects_import():
    thumb = by_supplier["Rule of thumb: lead time + 14 days"]
    assert thumb["Local"] > 0.97 and thumb["Import"] < 0.86


def test_normal_formula_fails_in_the_tail_and_gamma_does_not():
    assert (
        float(stockout.loc["Normal formula", "99.0%"]) > 2 * 0.01
        and float(stockout.loc["Normal formula", "99.5%"]) > 3 * 0.005
    )
    assert abs(float(stockout.loc["Gamma fit", "99.0%"]) / 0.01 - 1) < 0.3


def test_pooling_lead_times_tightens_calibration():
    col = "share of products within 2 points of the target"
    assert spread[col][POOLED] > spread[col]["Bootstrap, own lead times"] + 0.08
    few = "mean absolute miss, few orders on record (under 10)"
    assert spread[few][POOLED] < 0.8 * spread[few]["Bootstrap, own lead times"]


def test_calibrated_methods_beat_the_rule_of_thumb_and_differ_little_among_themselves():
    cost = outcome.total_cost
    calibrated = cost.drop("Rule of thumb: lead time + 14 days")
    assert cost["Rule of thumb: lead time + 14 days"] > 1.18 * calibrated.max()
    assert calibrated.max() / calibrated.min() < 1.05


def test_economic_levels_trade_stock_for_lost_margin_without_lowering_total_cost():
    a, b = outcome.loc["Bootstrap at 95%"], outcome.loc["Bootstrap at the closed-form economic level"]
    assert b.lost_margin < 0.85 * a.lost_margin and b.stock_value > 1.03 * a.stock_value
    assert abs(b.total_cost / a.total_cost - 1) < 0.03


def test_simulation_optimisation_does_not_beat_the_simple_rule_out_of_sample():
    assert outcome.total_cost["Reorder point optimised by simulation"] > 0.99 * outcome.total_cost["Bootstrap at 95%"]
    imports = "Import: lost margin"
    assert detail[imports]["Reorder point optimised by simulation"] > 2 * detail[imports]["Bootstrap at 95%"]


def test_per_product_targets_fill_no_more_at_the_same_stock_and_the_best_single_target_is_95_to_97():
    assert abs(100 * at_same_stock[overlap.to_numpy()].mean()) < 0.3
    best_uniform = frontier[frontier.family == "One target for all"].set_index("setting").total_cost.idxmin()
    assert 0.95 <= best_uniform <= 0.97


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"
print(
    f"Cost at the closed-form economic level relative to the brute-force optimum, median over 16 products: {FORMULA_GAP:.3f}"
)

# %% [markdown]
# ## 7 · Limitations and what I would do next
#
# - **Demand history is assumed to be demand.** Real sales records are censored by the stockouts themselves:
#   a day with nothing on the shelf records zero. Reorder points fitted to censored history are too low, and
#   the correction (an uncensoring model, or recording lost orders) comes before any of this.
# - **Stationary demand.** No trend, season or promotion. With those, the protection-period distribution
#   comes from a forecast and its error distribution, product by product.
# - **Order quantity is fixed at the EOQ.** $Q$ and $s$ interact: a larger $Q$ means fewer cycles and
#   fewer chances to run out. Optimising them jointly, with minimum order quantities and container sizes, is
#   the next model.
# - **Products are independent.** A shared budget, shared warehouse space or a supplier minimum per order
#   couples them. The frontier in section 5 is the unconstrained version of that problem.
# - **Two years of history.** Section 3 shows that the amount of lead-time evidence matters as much as the
#   method. The same is true of demand for the slowest products.

# %% tags=["export"]
TRACKED = worst
track_runs = {
    name: simulate(policies[name].to_numpy(), Q, DEMAND, LEAD, track=TRACKED)["path"]
    for name in ("Rule of thumb: lead time + 14 days", "Bootstrap at 95%")
}
uniform = frontier[frontier.family == "One target for all"]
results = {
    "n": int(len(SKU)),
    "cogs": float(SKU.annual_value.sum()),
    "orders_median": int(np.median(n_orders)),
    "orders_min": int(n_orders.min()),
    "calibration": calibration.reset_index(names="group").to_dict("records"),
    "by_supplier": by_supplier.reset_index(names="group").to_dict("records"),
    "spread": spread.reset_index(names="method").to_dict("records"),
    "stockout": stockout.astype(float).reset_index(names="method").to_dict("records"),
    "outcome": outcome.reset_index(names="policy").to_dict("records"),
    "detail": detail.reset_index(names="policy").to_dict("records"),
    "alpha": {
        "closed_form_median": float(SKU.alpha_star.median()),
        "simulated_median": float(SKU.alpha_sim.median()),
        "formula_gap": FORMULA_GAP,
    },
    "frontier": frontier.to_dict("records"),
    "frontier_gain_points": float(100 * at_same_stock[overlap.to_numpy()].mean()),
    "dial": {
        "levels": uniform.setting.tolist(),
        "stock_value": uniform.stock_value.tolist(),
        "holding_cost": uniform.holding_cost.tolist(),
        "lost_margin": uniform.lost_margin.tolist(),
        "total_cost": uniform.total_cost.tolist(),
        "fill": uniform.fill_rate.tolist(),
    },
    "track": {
        "sku": SKU.sku[TRACKED],
        "pattern": SKU.pattern[TRACKED],
        "supplier": SKU.supplier[TRACKED],
        "daily_mean": float(SKU.daily_mean[TRACKED]),
        "paths": {k: v.tolist() for k, v in track_runs.items()},
        "reorder": {k: float(policies[k][TRACKED]) for k in track_runs},
    },
    "runtime_s": round(time.time() - T0, 1),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds15_inventory.results.json").write_text(json.dumps(results, indent=1, default=float))
packages = ("numpy", "pandas", "scipy", "matplotlib", "pytest")
print("Python", platform.python_version(), "|", ", ".join(f"{p} {version(p)}" for p in packages))
print(f"Executed in {results['runtime_s']} s")
