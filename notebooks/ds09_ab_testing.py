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
# # An A/B test that survives noisy metrics, peeking, a broken split and subgroup hunting
#
# **Question.** A grocery delivery app tests a new recommendations module on 120,000 customers for two weeks.
# Spend per customer goes up. Is the lift real, how large is it, and should it ship to everyone?
#
# **Why the obvious analysis fails.** A t-test on spend answers a narrower question than the one being asked,
# and four routine practices break it. Spend is so noisy that a real lift of under 2% is borderline. Looking at the
# dashboard every morning and stopping at the first significant day multiplies false positives. An assignment
# bug that drops a few percent of one arm biases the comparison while every chart looks normal. And slicing by
# segment after the fact produces winners from noise.
#
# **Approach.**
#
# 1. Simulate the experiment from an explicit model, with known effects by segment.
# 2. Cut the variance with pre-experiment data (CUPED) and size the test accordingly.
# 3. Handle a ratio metric with the delta method.
# 4. Detect a sample-ratio mismatch, and show the bias it causes.
# 5. Monitor daily without inflating error: O'Brien-Fleming boundaries and always-valid p-values.
# 6. Estimate segment effects with multiplicity control and partial pooling.
# 7. Turn the result into a ship decision with expected loss and a guardrail.
# 8. Verify every claim with a simulation study and tests.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit
from statsmodels.stats.multitest import multipletests

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.4f}".format, "display.width", 160)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The experiment
#
# Each customer $i$ has a spend level $m_i$ (log dollars per two-week window) and orders in a given window with
# probability $a_i$, which rises with $m_i$. Spend in a window is
#
# $$Y_i = A_i \, \exp(m_i + \epsilon_i) \, (1 + \tau_{s(i)} W_i), \qquad A_i \sim \text{Bernoulli}(a_i)$$
#
# where $W_i$ is the treatment indicator and $\tau_s$ the true relative lift of segment $s$. The module shows on
# the app's home screen, so the planted effect is large for new app customers, small for loyal ones, and zero on
# the web. The pre-experiment covariate $X_i$ is the same customer's spend in the four weeks before the test.
# It shares $m_i$ with $Y_i$ and cannot be affected by the treatment.

# %%
SEG = pd.DataFrame(
    {
        "device": ["app"] * 3 + ["web"] * 3,
        "tenure": ["new", "mid", "loyal"] * 2,
        "share": [0.65 * 0.25, 0.65 * 0.45, 0.65 * 0.30, 0.35 * 0.25, 0.35 * 0.45, 0.35 * 0.30],
        "lift": [0.05, 0.02, 0.01, 0.0, 0.0, 0.0],  # true relative lift in spend
        "level": [-0.30, 0.0, 0.25] * 2,  # shift in log spend level
    }
)
SEG["segment"] = SEG.device + " / " + SEG.tenure


@dataclass(frozen=True)
class Design:
    """One experiment. Defaults are the test as it was run."""

    n: int = 60_000  # customers per arm
    days: int = 14  # customers enter the test evenly over these days
    mu: float = 4.6  # mean log spend per window among buyers
    sd_level: float = 0.6  # spread of spend level across customers
    sd_window: float = 0.45  # window-to-window noise within a customer
    lift_scale: float = 1.0  # multiplies every segment's true lift; 0 gives an A/A test
    web_loss: float = 0.0  # share of treated web customers silently dropped by an assignment bug
    contact_rate: float = 0.040  # guardrail: share of customers who contact support
    contact_effect: float = 0.001  # true change in that share under treatment


def simulate(d: Design = Design(), seed: int = 0) -> pd.DataFrame:
    """Customer-level data for one experiment. `effect` is each customer's true dollar effect, kept for scoring."""
    rng = np.random.default_rng(seed)
    N = 2 * d.n
    arm = rng.permutation(N) < d.n
    seg = rng.choice(len(SEG), N, p=SEG.share)
    level = rng.normal(d.mu, d.sd_level, N) + SEG.level.to_numpy()[seg]
    p_active = expit(1.2 + 0.8 * (level - d.mu))
    window = lambda: (rng.random(N) < p_active) * np.exp(level + rng.normal(0, d.sd_window, N))
    x = window() + window()  # spend in the four weeks before the test
    y0 = window()
    lift = d.lift_scale * SEG.lift.to_numpy()[seg]
    y = y0 * (1 + lift * arm)
    orders = np.where(y0 > 0, 1 + rng.poisson(0.8 * np.exp(0.3 * (level - d.mu))), 0)
    contact = rng.random(N) < d.contact_rate + d.contact_effect * arm
    out = pd.DataFrame(
        {
            "arm": arm,
            "seg": seg,
            "day": rng.integers(0, d.days, N),
            "x": x,
            "y": y,
            "orders": orders,
            "contact": contact,
            "effect": y0 * lift,
        }
    )
    if d.web_loss > 0:  # the bug loses low spenders more often
        lost = arm & (seg >= 3) & (rng.random(N) < 2 * d.web_loss * expit(-2 * (level - d.mu)))
        out = out[~lost].reset_index(drop=True)
    return out


RUN = Design()
df = simulate(RUN, seed=909)
truth = df.effect.mean()
print(
    f"{len(df):,} customers | control mean ${df.y[~df.arm].mean():.2f} | true average effect ${truth:.3f} "
    f"({truth / df.y[~df.arm].mean():.2%}) | sd / effect = {df.y.std() / truth:.0f} | corr(X, Y) = {np.corrcoef(df.x, df.y)[0, 1]:.3f}"
)
df.head()

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
ax = axes[0]
buyers = df.y[df.y > 0]
ax.hist(np.clip(buyers, 0, 600), bins=60, color="C0", alpha=0.85)
ax.set(
    title=f"Spend per customer: {np.mean(df.y == 0):.0%} spend nothing, the rest is skewed",
    xlabel="Spend in the test window, $ (buyers only, clipped at 600)",
    ylabel="Customers",
)
ax = axes[1]
s = df.sample(2500, random_state=1)
ax.scatter(s.x, s.y, s=5, alpha=0.35, color="C5", linewidths=0)
ax.set(
    title="Past spend predicts test-window spend",
    xlabel="Spend in the four weeks before, $",
    ylabel="Spend in the test window, $",
    xlim=(0, 900),
    ylim=(0, 600),
)
fig.tight_layout()

# %% [markdown]
# > **Insight.** The metric's standard deviation is larger than its mean, and the true effect is about one
# > eighty-fifth of it. That is why this experiment needs sixty thousand customers per arm, and why anything
# > that removes variance is worth more than extra traffic.
#
# ## 2 · Variance reduction with pre-experiment data (CUPED)
#
# **Why.** The precision of a difference in means is set by the variance of the metric. Most of that variance
# is between customers (big spenders stay big spenders) and has nothing to do with the treatment. Subtracting
# what past spend already predicts removes it. With $\theta = \operatorname{Cov}(Y, X) / \operatorname{Var}(X)$,
#
# $$\tilde Y_i = Y_i - \theta \, (X_i - \bar X), \qquad \operatorname{Var}(\tilde Y) = (1 - \rho^2) \operatorname{Var}(Y)$$
#
# The adjusted mean difference is still unbiased, because $X$ was measured before assignment and so has the
# same distribution in both arms. $\theta$ is estimated on the pooled sample for the same reason.


# %%
def compare(t: np.ndarray, c: np.ndarray) -> dict:
    """Difference in means with Welch standard error, plus the relative lift with a delta-method interval."""
    mt, mc, vt, vc = t.mean(), c.mean(), t.var(ddof=1) / len(t), c.var(ddof=1) / len(c)
    diff, se = mt - mc, np.sqrt(vt + vc)
    rel, se_rel = mt / mc - 1, np.sqrt(vt / mc**2 + mt**2 * vc / mc**4)
    return {
        "diff": diff,
        "se": se,
        "lo": diff - 1.96 * se,
        "hi": diff + 1.96 * se,
        "p": 2 * stats.norm.sf(abs(diff / se)),
        "rel": rel,
        "rel_lo": rel - 1.96 * se_rel,
        "rel_hi": rel + 1.96 * se_rel,
    }


def cuped(y: np.ndarray, x: np.ndarray, arm: np.ndarray) -> dict:
    """CUPED-adjusted comparison. Also reports theta and the share of variance removed."""
    theta = np.cov(x, y)[0, 1] / x.var(ddof=1)
    adj = y - theta * (x - x.mean())
    return compare(adj[arm], adj[~arm]) | {"theta": theta, "var_reduction": 1 - adj.var() / y.var()}


def cuped_df(d: pd.DataFrame) -> dict:
    return cuped(d.y.to_numpy(), d.x.to_numpy(), d.arm.to_numpy())


y, x, arm = df.y.to_numpy(), df.x.to_numpy(), df.arm.to_numpy()
raw, adj = compare(y[arm], y[~arm]), cuped(y, x, arm)
boot_rng = np.random.default_rng(3)
boot = np.array(
    [
        y[arm][boot_rng.integers(0, arm.sum(), arm.sum())].mean()
        - y[~arm][boot_rng.integers(0, (~arm).sum(), (~arm).sum())].mean()
        for _ in range(400)
    ]
)
main = pd.DataFrame({"Difference in means (Welch)": raw, "CUPED": adj}).T[
    ["diff", "se", "lo", "hi", "p", "rel", "rel_lo", "rel_hi"]
]
main.loc["Bootstrap of the raw difference"] = {
    "diff": boot.mean(),
    "se": boot.std(ddof=1),
    "lo": np.quantile(boot, 0.025),
    "hi": np.quantile(boot, 0.975),
}
print(f"True effect ${truth:.3f} | theta = {adj['theta']:.3f} | variance removed by CUPED: {adj['var_reduction']:.1%}")
main

# %% [markdown]
# The bootstrap row answers a fair objection: with a metric this skewed, is a normal interval for the mean
# trustworthy? At this sample size it is. The bootstrap interval, which assumes nothing about the shape, matches
# the Welch interval.
#
# CUPED turns the same data into a tighter interval. The price of that precision in traffic is the next cell:
# the classic sample size for a two-sided test at level $\alpha$ with power $1-\beta$ is
#
# $$n = \frac{2 \, (z_{1-\alpha/2} + z_{1-\beta})^2 \, \sigma^2}{\delta^2} \quad \text{per arm, and CUPED multiplies it by } (1 - \rho^2)$$


# %%
def sample_size(sd: float, delta: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Customers per arm to detect an absolute difference `delta` in a mean with standard deviation `sd`."""
    return 2 * (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) ** 2 * sd**2 / delta**2


sd_y, mean_c = y[~arm].std(ddof=1), y[~arm].mean()
sizing = pd.DataFrame(
    [
        {
            "relative lift to detect": f"{r:.1%}",
            "customers per arm, raw": sample_size(sd_y, r * mean_c),
            "customers per arm, CUPED": sample_size(sd_y, r * mean_c) * (1 - adj["var_reduction"]),
        }
        for r in (0.010, 0.016, 0.020, 0.030)
    ]
)
sizing.set_index("relative lift to detect").round(0).astype(int)

# %% [markdown]
# > **Decision.** Use CUPED as the primary analysis and size tests with it. For this metric it delivers the
# > precision of a test roughly 40% larger, at no cost in traffic or time.
#
# ## 3 · A ratio metric: spend per order
#
# **Why.** Product teams also watch basket size, which is total spend divided by total orders. Its unit of
# analysis (the order) is not the unit of randomisation (the customer). Orders from one customer are correlated,
# so treating orders as independent understates the variance. The delta method keeps the customer as the unit:
#
# $$\operatorname{Var}\!\left(\frac{\bar Y}{\bar O}\right) \approx \frac{1}{n \, \bar O^2}\left(s_Y^2 - 2 R \, s_{YO} + R^2 s_O^2\right), \qquad R = \frac{\bar Y}{\bar O}$$


# %%
def ratio_delta(num: np.ndarray, den: np.ndarray) -> tuple[float, float]:
    """Ratio of means and its delta-method standard error, with the customer as the unit."""
    R = num.mean() / den.mean()
    cov = np.cov(num, den)
    return R, float(np.sqrt((cov[0, 0] - 2 * R * cov[0, 1] + R**2 * cov[1, 1]) / len(num)) / den.mean())


def ratio_naive_se(num: np.ndarray, den: np.ndarray) -> float:
    """What you get by treating every order as an independent observation of basket size."""
    k = den > 0
    basket, R = num[k] / den[k], num.sum() / den.sum()
    return float(np.sqrt(np.sum(den[k] * (basket - R) ** 2) / den.sum() / den.sum()))


o = df.orders.to_numpy()
(rt, st), (rc, sc) = ratio_delta(y[arm], o[arm]), ratio_delta(y[~arm], o[~arm])
naive_se = np.hypot(ratio_naive_se(y[arm], o[arm]), ratio_naive_se(y[~arm], o[~arm]))
print(f"Basket size: treatment ${rt:.2f}, control ${rc:.2f}, difference ${rt - rc:.3f}")
print(f"Standard error of the difference: delta method {np.hypot(st, sc):.3f}, orders-as-independent {naive_se:.3f}")

# %% [markdown]
# The naive standard error is the smaller of the two, which is the dangerous direction. Section 8 measures
# what each does to the false-positive rate.
#
# ## 4 · Is the split what we asked for? Sample-ratio mismatch
#
# **Why.** The comparison is only valid if the two arms are the populations randomisation intended. A redirect
# that fails for some browsers, a logging filter, a bot rule that triggers on one variant: each removes
# customers from one arm selectively. The outcome charts look normal. The arm counts do not. A chi-square test
# of the observed split against the designed 50/50 is the cheapest check in experimentation and the one most
# often skipped.


# %%
def srm_p(n_t: int, n_c: int, share_t: float = 0.5) -> float:
    """Chi-square test of the observed split against the designed one."""
    return float(stats.chisquare([n_t, n_c], [(n_t + n_c) * share_t, (n_t + n_c) * (1 - share_t)]).pvalue)


bug = simulate(replace(RUN, web_loss=0.08), seed=909)
rows = []
for name, d in (("Clean assignment", df), ("Bug: 8% of treated web customers lost", bug)):
    est, plain = cuped_df(d), compare(d.y[d.arm].to_numpy(), d.y[~d.arm].to_numpy())
    rows.append(
        {
            "scenario": name,
            "treatment": int(d.arm.sum()),
            "control": int((~d.arm).sum()),
            "srm_p_value": srm_p(d.arm.sum(), (~d.arm).sum()),
            "raw_estimate": plain["diff"],
            "cuped_estimate": est["diff"],
            "se": est["se"],
            "true_effect": truth,
        }
    )
srm = pd.DataFrame(rows).set_index("scenario")
srm

# %% [markdown]
# The bug removes under 3% of the treatment arm. No outcome dashboard would show it. The lost customers are
# low spenders, so the treatment arm's average rises and the raw estimate is roughly double the truth. CUPED
# removes part of that bias, because the lost customers also had low past spend, and not all of it: the
# adjustment can only correct for the imbalance its covariate sees.
#
# > **Decision.** Run the sample-ratio test before reading any outcome. If it fails at $p < 0.001$, the result is
# > not interpretable and the fix is in the assignment pipeline, not in the analysis.
#
# ## 5 · Looking every day without lying to yourself
#
# **Why.** A p-value below 0.05 has a 5% false-positive rate only if you look once. Check fourteen mornings and
# stop the first time it dips below 0.05, and the test has fourteen chances to be fooled. Two repairs:
#
# - **Group-sequential boundaries (O'Brien-Fleming).** Spend almost none of the error budget early and nearly
#   all of it at the end: reject at look $k$ of $K$ only if $|Z_k| \ge c \sqrt{K/k}$. The constant $c$ is set so
#   that the chance of ever crossing under no effect is exactly $\alpha$. The joint distribution of the $Z_k$
#   is that of a random walk observed at $K$ times, so $c$ can be computed by simulating that walk.
# - **Always-valid p-values (mixture SPRT).** With a $N(0, \tau^2)$ prior over the effect as a mixing
#   distribution, the likelihood ratio against zero after an estimate $\hat\delta$ with standard error $s$ is
#   $\Lambda = \sqrt{s^2 / (s^2 + \tau^2)} \, \exp\!\big(\hat\delta^2 \tau^2 / (2 s^2 (s^2 + \tau^2))\big)$. The running minimum
#   of $1/\Lambda$ is a p-value that stays valid at every look and any stopping rule, with no fixed horizon.

# %%
K, ALPHA = RUN.days, 0.05


def obf_constant(looks: int, alpha: float = ALPHA, sims: int = 400_000, seed: int = 0) -> float:
    """c such that P(|Z_k| >= c * sqrt(K / k) for some k) = alpha under no effect, by simulating the walk."""
    walk = np.cumsum(np.random.default_rng(seed).standard_normal((sims, looks)), axis=1)
    return float(np.quantile(np.abs(walk).max(axis=1), 1 - alpha) / np.sqrt(looks))


def always_valid_p(diff: np.ndarray, se: np.ndarray, tau: float) -> np.ndarray:
    """Mixture-SPRT p-values along the last axis: the running minimum of 1 / likelihood ratio."""
    lam = np.sqrt(se**2 / (se**2 + tau**2)) * np.exp(diff**2 * tau**2 / (2 * se**2 * (se**2 + tau**2)))
    return np.minimum.accumulate(np.minimum(1.0, 1 / lam), axis=-1)


def stopping(diff: np.ndarray, se: np.ndarray, tau: float, c: float) -> pd.DataFrame:
    """For each path (row): did each monitoring rule reject, and at which look did it stop (K if it never did)."""
    z = np.abs(diff / se)
    look = np.arange(1, diff.shape[1] + 1)
    rules = {
        "Fixed horizon: one look at the end": np.where(look == look[-1], z >= 1.96, False),
        "Peeking: stop at the first p < 0.05": z >= 1.96,
        "O'Brien-Fleming boundary": z >= c * np.sqrt(look[-1] / look),
        "Always-valid p-value (mSPRT)": always_valid_p(diff, se, tau) <= ALPHA,
    }
    out = {}
    for name, hit in rules.items():
        out[name, "rejects"] = hit.any(axis=1)
        out[name, "stops_at"] = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, look[-1])
    return pd.DataFrame(out)


def walk_paths(reps: int, drift: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Running estimate and standard error at each look, in units where one look carries unit information."""
    steps = np.random.default_rng(seed).standard_normal((reps, K)) + drift
    look = np.arange(1, K + 1)
    return np.cumsum(steps, axis=1) / look, np.broadcast_to(1 / np.sqrt(look), (reps, K))


C_OBF = obf_constant(K)
DRIFT = (1.96 + 0.84) / np.sqrt(K)  # an effect the fixed-horizon test detects with 80% power
null, alt = stopping(*walk_paths(100_000, 0.0, 1), DRIFT, C_OBF), stopping(*walk_paths(100_000, DRIFT, 2), DRIFT, C_OBF)
rules = list(null.columns.get_level_values(0).unique())
monitor = pd.DataFrame(
    {
        "false_positive_rate": [null[r, "rejects"].mean() for r in rules],
        "power": [alt[r, "rejects"].mean() for r in rules],
        "mean_stopping_day_if_real": [alt[r, "stops_at"].mean() for r in rules],
        "mean_stopping_day_if_null": [null[r, "stops_at"].mean() for r in rules],
    },
    index=rules,
)
print(
    f"O'Brien-Fleming constant for {K} looks: c = {C_OBF:.3f}; final-look threshold |Z| >= {C_OBF:.3f}, first-look threshold {C_OBF * np.sqrt(K):.2f}"
)
monitor

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
d_null, s_null = walk_paths(60, 0.0, 7)
look = np.arange(1, K + 1)
for zpath in d_null / s_null:
    crossed = np.abs(zpath) >= 1.96
    ax.plot(
        look,
        zpath,
        color="C1" if crossed.any() else "C5",
        lw=1.1 if crossed.any() else 0.7,
        alpha=0.9 if crossed.any() else 0.5,
    )
ax.plot(look, C_OBF * np.sqrt(K / look), color="C0", lw=2, label="O'Brien-Fleming boundary")
ax.plot(look, -C_OBF * np.sqrt(K / look), color="C0", lw=2)
ax.axhline(1.96, color=INK, ls=":", lw=1.2, label="|Z| = 1.96")
ax.axhline(-1.96, color=INK, ls=":", lw=1.2)
ax.set(
    ylim=(-5, 5),
    xlabel="Day of the test",
    ylabel="Z statistic",
    title="60 tests with no effect: orange ones cross 1.96 at some point",
)
ax.legend(loc="upper right")
ax = axes[1]
ax.barh([r.split(":")[0] for r in rules][::-1], 100 * monitor.false_positive_rate[::-1], color=["C2", "C0", "C1", "C5"])
ax.axvline(5, color=INK, ls=":")
ax.set(xlabel="False-positive rate, %", title="Chance of declaring a win\nwhen nothing changed")
ax.grid(axis="y", visible=False)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Daily peeking with a fixed 0.05 threshold is not a small sin. It turns a 5% false-positive
# > rate into one in four or five. O'Brien-Fleming keeps the rate at 5%, costs almost no power, and still stops
# > days early on average when the effect is real. The always-valid p-value needs no planned horizon and no
# > fixed number of looks, and pays for that freedom with much lower power at any given horizon.
#
# > **Decision.** Monitor every test daily, with O'Brien-Fleming boundaries when the duration is fixed in
# > advance and always-valid p-values when it is not. Nobody stops a test on an unadjusted p-value.
#
# ## 6 · Who is the effect for? Segments without the garden of forking paths
#
# **Why.** The average lift hides who benefits, and the roll-out decision depends on it. The risk is the
# opposite one: with six segments, the chance that at least one shows $p < 0.05$ under no effect at all is
# $1 - 0.95^6 \approx 26\%$. Two safeguards are used together. Benjamini-Hochberg controls the false discovery
# rate across the segment tests. Empirical-Bayes shrinkage pulls noisy segment estimates toward the overall
# mean in proportion to their noise, which removes the winner's curse from the largest ones.


# %%
def shrink(estimate: np.ndarray, se: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal-normal empirical Bayes: posterior means and sds, with tau^2 from DerSimonian-Laird."""
    w = 1 / se**2
    mu = np.sum(w * estimate) / np.sum(w)
    tau2 = max(0.0, (np.sum(w * (estimate - mu) ** 2) - (len(estimate) - 1)) / (np.sum(w) - np.sum(w**2) / np.sum(w)))
    B = tau2 / (tau2 + se**2)
    return mu + B * (estimate - mu), np.sqrt(B) * se


def segment_effects(d: pd.DataFrame) -> pd.DataFrame:
    """CUPED estimate per segment, in relative terms, with BH-adjusted p-values and shrunk estimates."""
    rows = []
    for s, g in d.groupby("seg"):
        est = cuped_df(g)
        rows.append(
            {
                "segment": SEG.segment[s],
                "n": len(g),
                "true_lift": g.effect.mean() / (g.y[~g.arm].mean()),
                "lift": est["rel"],
                "se": (est["rel_hi"] - est["rel_lo"]) / 3.92,
                "p": est["p"],
            }
        )
    out = pd.DataFrame(rows).set_index("segment")
    out["p_bh"] = multipletests(out.p, method="fdr_bh")[1]
    out["shrunk"], out["post_sd"] = shrink(out.lift.to_numpy(), out.se.to_numpy())
    return out


segments = segment_effects(df)
app, web = df[df.seg < 3], df[df.seg >= 3]
e_app, e_web = (cuped_df(g) for g in (app, web))
z_int = (e_app["rel"] - e_web["rel"]) / np.hypot(
    (e_app["rel_hi"] - e_app["rel_lo"]) / 3.92, (e_web["rel_hi"] - e_web["rel_lo"]) / 3.92
)
print(
    f"App lift {e_app['rel']:.2%} [{e_app['rel_lo']:.2%}, {e_app['rel_hi']:.2%}] | web lift {e_web['rel']:.2%} [{e_web['rel_lo']:.2%}, {e_web['rel_hi']:.2%}] "
    f"| pre-registered interaction test z = {z_int:.2f}, p = {2 * stats.norm.sf(abs(z_int)):.4f}"
)
segments

# %%
fig, ax = plt.subplots(figsize=(8.2, 3.8))
pos = np.arange(len(segments))[::-1]
ax.errorbar(
    100 * segments.lift,
    pos + 0.14,
    xerr=196 * segments.se,
    fmt="o",
    color="C5",
    capsize=3,
    label="Segment estimate, 95% CI",
)
ax.errorbar(
    100 * segments.shrunk, pos - 0.02, xerr=196 * segments.post_sd, fmt="o", color="C0", capsize=3, label="After shrinkage"
)
ax.scatter(100 * segments.true_lift, pos - 0.18, marker="D", color=INK, label="True lift", zorder=3)
ax.axvline(0, color=INK, lw=0.8, ls=":")
ax.set(yticks=pos, yticklabels=segments.index, xlabel="Relative lift in spend, %", title="Lift by segment")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=3)
fig.tight_layout()

# %% [markdown]
# > **Insight.** The lift lives in the app, concentrated in new customers. On the web the estimate is
# > indistinguishable from zero, which is what the product logic predicts: the module is a home-screen component.
# > The one hypothesis worth a dedicated test was written down before the data: app against web.
#
# ## 7 · Ship or not: expected loss and a guardrail
#
# **Why.** "Significant" is not a decision rule. The decision is to ship or not, and the cost of each mistake is
# measured in dollars. Treating the CUPED estimate as a normal posterior for the true effect $\delta$ (a flat
# prior, defensible at this sample size), the expected loss of shipping is what is lost in the worlds where the
# effect is negative:
#
# $$E[\max(0, -\delta)] = s \, \varphi(\hat\delta / s) - \hat\delta \, \Phi(-\hat\delta / s)$$
#
# and symmetrically for not shipping. The guardrail is support contacts: the module must not raise the
# contact rate by more than 0.3 percentage points. That is a non-inferiority test: the guardrail passes only if
# the upper confidence bound of the difference is below the margin.

# %%
CUSTOMERS, WINDOWS_PER_YEAR, MARGIN = 400_000, 26, 0.003


def expected_loss(estimate: float, se: float) -> dict:
    """Expected dollar loss per customer-window of each action, and the probability the effect is positive."""
    z = estimate / se
    return {
        "p_positive": float(stats.norm.cdf(z)),
        "loss_if_ship": float(se * stats.norm.pdf(z) - estimate * stats.norm.cdf(-z)),
        "loss_if_hold": float(se * stats.norm.pdf(z) + estimate * stats.norm.cdf(z)),
    }


def decision_row(name: str, d: pd.DataFrame, share: float) -> dict:
    est = cuped_df(d)
    loss, scale = expected_loss(est["diff"], est["se"]), CUSTOMERS * share * WINDOWS_PER_YEAR
    scale = scale / 1e6  # report in $ million a year
    return {
        "scope": name,
        "effect_per_customer": est["diff"],
        "p_positive": loss["p_positive"],
        "annual_value": est["diff"] * scale,
        "annual_low": est["lo"] * scale,
        "annual_high": est["hi"] * scale,
        "expected_annual_loss_if_ship": loss["loss_if_ship"] * scale,
        "expected_annual_loss_if_hold": loss["loss_if_hold"] * scale,
    }


ship = pd.DataFrame(
    [
        decision_row("All customers", df, 1.0),
        decision_row("App only", app, SEG.share[:3].sum()),
        decision_row("Web only", web, SEG.share[3:].sum()),
    ]
).set_index("scope")
ct, cc = df.contact[df.arm].mean(), df.contact[~df.arm].mean()
se_contact = np.sqrt(ct * (1 - ct) / df.arm.sum() + cc * (1 - cc) / (~df.arm).sum())
n_guard = (
    (1.645 + 0.84) ** 2 * 2 * cc * (1 - cc) / (MARGIN - RUN.contact_effect) ** 2
)  # per arm, 80% power, if the true rise is 0.1 points
guard = {
    "difference": ct - cc,
    "upper_95_one_sided": ct - cc + 1.645 * se_contact,
    "margin": MARGIN,
    "p_non_inferiority": float(stats.norm.cdf((ct - cc - MARGIN) / se_contact)),
    "n_needed_per_arm": n_guard,
}
print(
    f"Guardrail, support contact rate: {100 * guard['difference']:+.2f} points, one-sided upper bound {100 * guard['upper_95_one_sided']:+.2f}, "
    f"margin {100 * MARGIN:+.1f} -> {'pass' if guard['upper_95_one_sided'] < MARGIN else 'not demonstrated'}"
)
print(f"Customers per arm needed to demonstrate non-inferiority with 80% power: {n_guard:,.0f} (this test had {RUN.n:,})")
ship.round(3).rename_axis("scope; money in $ million a year")

# %%
fig, ax = plt.subplots(figsize=(8.2, 3.6))
grid = np.linspace(-1.2, 3.2, 400)
for j, scope in enumerate(ship.index):
    est = cuped_df((df, app, web)[j])
    dens = stats.norm.pdf(grid, est["diff"], est["se"])
    ax.plot(grid, dens, color=f"C{j}", label=f"{scope}: P(effect > 0) = {ship.p_positive[scope]:.1%}")
    ax.fill_between(grid, dens, where=grid < 0, color=f"C{j}", alpha=0.25, lw=0)
ax.axvline(0, color=INK, lw=0.8, ls=":")
ax.set(
    xlabel="True effect on spend per customer per window, $",
    ylabel="Posterior density",
    yticks=[],
    title="What the test says about the true effect; the shaded area is the risk in shipping",
)
ax.legend(loc="upper right")
fig.tight_layout()

# %% [markdown]
# > **Decision.** Ship to the app. The probability that the effect there is positive is essentially one, and the
# > expected loss of shipping is negligible next to the expected loss of holding. Do not ship to the web: the
# > estimate is centred near zero, so shipping buys maintenance cost and no revenue.
#
# > **Decision.** The guardrail is not cleared. The point estimate is inside the margin and the confidence bound
# > is not: this test was sized for spend and has about half the customers a non-inferiority claim on support
# > contacts needs. Ship to the app behind a 5% holdout and re-test the contact rate when the combined sample
# > reaches the size printed above. Saying "no significant increase in contacts" would be the wrong summary.
#
# ## 8 · Does the analysis do what it claims? A simulation study
#
# Every method above makes a promise about error rates. Promises are checked here on customer-level data
# drawn from the model of section 1: 400 experiments with no effect and 300 with the planted effects.

# %%
SMALL = replace(RUN, n=12_000)


def daily_path(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Running difference in means and its standard error after each day of enrolment."""
    agg = d.assign(y2=d.y**2).groupby(["day", "arm"])[["y", "y2"]].agg(["sum", "count"])
    cum = agg.unstack("arm").cumsum()
    out = {}
    for a in (False, True):
        n, s, s2 = cum[("y", "count", a)], cum[("y", "sum", a)], cum[("y2", "sum", a)]
        out[a] = (s / n, (s2 / n - (s / n) ** 2) / n)
    return (out[True][0] - out[False][0]).to_numpy(), np.sqrt(out[True][1] + out[False][1]).to_numpy()


def replicate(design: Design, seed: int) -> dict:
    d = simulate(design, seed)
    y, x, arm, o = d.y.to_numpy(), d.x.to_numpy(), d.arm.to_numpy(), d.orders.to_numpy()
    raw, adj, true_effect = compare(y[arm], y[~arm]), cuped(y, x, arm), d.effect.mean()
    (rt, st), (rc, sc) = ratio_delta(y[arm], o[arm]), ratio_delta(y[~arm], o[~arm])
    naive = np.hypot(ratio_naive_se(y[arm], o[arm]), ratio_naive_se(y[~arm], o[~arm]))
    seg_p = np.array([cuped_df(g)["p"] for _, g in d.groupby("seg")])
    diff, se = daily_path(d)
    return {
        "raw_p": raw["p"],
        "cuped_p": adj["p"],
        "raw_se": raw["se"],
        "cuped_se": adj["se"],
        "raw_covers": raw["lo"] <= true_effect <= raw["hi"],
        "cuped_covers": adj["lo"] <= true_effect <= adj["hi"],
        "cuped_error": adj["diff"] - true_effect,
        "ratio_delta_rejects": abs(rt - rc) / np.hypot(st, sc) > 1.96,
        "ratio_naive_rejects": abs(rt - rc) / naive > 1.96,
        "any_segment_raw": (seg_p < 0.05).any(),
        "any_segment_bh": multipletests(seg_p, method="fdr_bh")[0].any(),
        "srm_p": srm_p(arm.sum(), (~arm).sum()),
        "path_diff": diff,
        "path_se": se,
    }


aa = pd.DataFrame([replicate(replace(SMALL, lift_scale=0.0), 1_000 + s) for s in range(400)])
ab = pd.DataFrame([replicate(replace(SMALL, lift_scale=2.5), 5_000 + s) for s in range(300)])
aa_stop = stopping(np.vstack(aa.path_diff), np.vstack(aa.path_se), 0.02 * mean_c, C_OBF)
study = pd.Series(
    {
        "False-positive rate, Welch": (aa.raw_p < 0.05).mean(),
        "False-positive rate, CUPED": (aa.cuped_p < 0.05).mean(),
        "Coverage of the 95% interval under a real effect, Welch": ab.raw_covers.mean(),
        "Coverage of the 95% interval under a real effect, CUPED": ab.cuped_covers.mean(),
        "Power, Welch": (ab.raw_p < 0.05).mean(),
        "Power, CUPED": (ab.cuped_p < 0.05).mean(),
        "Ratio metric false-positive rate, delta method": aa.ratio_delta_rejects.mean(),
        "Ratio metric false-positive rate, orders as independent": aa.ratio_naive_rejects.mean(),
        "Any of 6 segments 'significant' under no effect, raw p": aa.any_segment_raw.mean(),
        "Any of 6 segments 'significant' under no effect, Benjamini-Hochberg": aa.any_segment_bh.mean(),
        "Customer-level data, peeking daily: false-positive rate": aa_stop[
            "Peeking: stop at the first p < 0.05", "rejects"
        ].mean(),
        "Customer-level data, O'Brien-Fleming: false-positive rate": aa_stop["O'Brien-Fleming boundary", "rejects"].mean(),
        "Customer-level data, always-valid p-value: false-positive rate": aa_stop[
            "Always-valid p-value (mSPRT)", "rejects"
        ].mean(),
    },
    name="rate over simulated experiments",
)
study.to_frame()

# %% [markdown]
# > **Insight.** Each safeguard does what it promises and each shortcut fails the way theory says. CUPED keeps
# > the false-positive rate at its nominal level and buys a large gain in power. Treating orders as independent
# > more than doubles the false-positive rate of the basket-size metric. Unadjusted subgroup reading finds a
# > "winning" segment in about a quarter of experiments in which nothing happened. The sequential rules, derived
# > for a random walk, hold on skewed, zero-inflated customer data.
#
# ## 9 · Tests


# %%
def test_cuped_equals_regression_adjustment_and_removes_rho_squared():
    ols = smf.ols("y ~ arm + x", df.assign(arm=df.arm.astype(int))).fit()
    assert abs(ols.params["arm"] - adj["diff"]) < 0.01 * abs(adj["diff"]) + 1e-3
    assert abs(adj["var_reduction"] - np.corrcoef(df.x, df.y)[0, 1] ** 2) < 0.005


def test_cuped_is_unbiased_and_tighter():
    assert abs(ab.cuped_error.mean()) < 3 * ab.cuped_error.std() / np.sqrt(len(ab))
    assert ab.cuped_se.mean() < 0.85 * ab.raw_se.mean()


def test_error_rates_of_the_primary_analysis():
    assert 0.02 < (aa.raw_p < 0.05).mean() < 0.085 and 0.02 < (aa.cuped_p < 0.05).mean() < 0.085
    assert ab.cuped_covers.mean() > 0.91 and (ab.cuped_p < 0.05).mean() > (ab.raw_p < 0.05).mean() + 0.10


def test_main_estimate_recovers_the_planted_effect():
    assert adj["lo"] <= truth <= adj["hi"] and adj["p"] < 0.01


def test_sample_size_formula_gives_the_power_it_promises():
    n = sample_size(1.0, 0.1)
    z = stats.norm.rvs(loc=0.1 / np.sqrt(2 / n), size=200_000, random_state=1)
    assert abs((np.abs(z) > 1.96).mean() - 0.80) < 0.01


def test_delta_method_holds_its_size_and_the_naive_ratio_does_not():
    assert aa.ratio_delta_rejects.mean() < 0.085 and aa.ratio_naive_rejects.mean() > 1.5 * aa.ratio_delta_rejects.mean()


def test_srm_flags_the_bug_and_not_the_clean_split():
    assert srm.srm_p_value["Clean assignment"] > 0.01 and srm.srm_p_value.iloc[1] < 1e-3
    assert (aa.srm_p < 0.001).mean() < 0.01
    assert srm.cuped_estimate.iloc[1] - truth > srm.cuped_estimate.iloc[0] - truth


def test_peeking_inflates_and_the_two_repairs_hold_alpha():
    fp = monitor.false_positive_rate
    assert fp["Peeking: stop at the first p < 0.05"] > 0.18
    assert abs(fp["O'Brien-Fleming boundary"] - 0.05) < 0.004 and fp["Always-valid p-value (mSPRT)"] <= 0.05


def test_obrien_fleming_costs_little_power_and_stops_early():
    assert monitor.power["Fixed horizon: one look at the end"] - monitor.power["O'Brien-Fleming boundary"] < 0.03
    assert monitor.mean_stopping_day_if_real["O'Brien-Fleming boundary"] < 0.85 * K


def test_sequential_rules_hold_on_customer_level_data():
    assert aa_stop["Peeking: stop at the first p < 0.05", "rejects"].mean() > 0.14
    assert aa_stop["O'Brien-Fleming boundary", "rejects"].mean() < 0.085
    assert aa_stop["Always-valid p-value (mSPRT)", "rejects"].mean() < 0.05


def test_multiplicity_control():
    assert aa.any_segment_raw.mean() > 0.18 and aa.any_segment_bh.mean() < 0.085


def test_segment_story():
    assert (segments.p_bh[:3] < 0.10).sum() >= 1 and (segments.p_bh[3:] > 0.05).all()
    assert ((segments.shrunk - segments.true_lift) ** 2).mean() <= ((segments.lift - segments.true_lift) ** 2).mean()


def test_expected_loss_matches_brute_force_and_decision():
    draws = stats.norm.rvs(0.7, 0.4, size=400_000, random_state=2)
    loss = expected_loss(0.7, 0.4)
    assert (
        abs(loss["loss_if_ship"] - np.maximum(0, -draws).mean()) < 2e-3
        and abs(loss["loss_if_hold"] - np.maximum(0, draws).mean()) < 2e-3
    )
    assert (
        ship.p_positive["App only"] > 0.99
        and ship.expected_annual_loss_if_ship["App only"] < 0.01 * ship.annual_value["App only"]
    )
    assert ship.expected_annual_loss_if_ship["Web only"] > ship.expected_annual_loss_if_hold["Web only"]


def test_guardrail_is_inconclusive_as_the_prose_says():
    assert guard["difference"] < MARGIN < guard["upper_95_one_sided"] and guard["n_needed_per_arm"] > 1.5 * RUN.n


def test_scale_of_the_problem_as_the_prose_says():
    assert 70 < df.y.std() / truth < 100 and 0.25 < adj["var_reduction"] < 0.36
    assert srm.raw_estimate.iloc[1] > 1.7 * truth and truth < srm.cuped_estimate.iloc[1] < srm.raw_estimate.iloc[1]


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 10 · Limitations and what I would do next
#
# - **Novelty and learning effects.** Two weeks measures the first reaction. A holdout kept after launch
#   would show whether the lift persists.
# - **Interference.** Customers are treated as independent. In a marketplace with shared inventory or delivery
#   capacity, treatment can take from control, and the unit of randomisation should be a market or time slice.
# - **Sequential analysis here uses the raw metric.** Combining CUPED with sequential monitoring is valid and
#   more powerful; the covariate adjustment has to be recomputed at each look.
# - **The normal posterior in section 7 uses a flat prior.** A prior built from the organisation's past
#   experiments would shrink the estimate and is the natural next step once a history of tests exists.
# - **Segments were fixed in advance.** Searching for heterogeneity over many attributes needs honest methods
#   (causal forests with sample splitting), not more subgroup tables.

# %% tags=["export"]
show_paths = walk_paths(40, 0.0, 7)
results = {
    "n": int(len(df)),
    "truth": float(truth),
    "control_mean": float(mean_c),
    "sd": float(sd_y),
    "rho": float(np.corrcoef(df.x, df.y)[0, 1]),
    "raw": raw,
    "cuped": {k: v for k, v in adj.items()},
    "sizing": sizing.to_dict("records"),
    "srm": srm.reset_index().to_dict("records"),
    "obf_c": C_OBF,
    "looks": K,
    "monitor": monitor.reset_index(names="rule").to_dict("records"),
    "segments": segments.reset_index().to_dict("records"),
    "app": e_app,
    "web": e_web,
    "interaction_z": float(z_int),
    "ship": ship.reset_index().to_dict("records"),
    "guardrail": guard,
    "study": study.to_dict(),
    "z_paths": np.round(show_paths[0] / show_paths[1], 3).tolist(),
    "runtime_s": round(time.time() - T0, 1),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds09_ab_testing.results.json").write_text(json.dumps(results, indent=1, default=float))
packages = ("numpy", "pandas", "scipy", "statsmodels", "matplotlib", "pytest")
print("Python", platform.python_version(), "|", ", ".join(f"{p} {version(p)}" for p in packages))
print(f"Executed in {results['runtime_s']} s")
