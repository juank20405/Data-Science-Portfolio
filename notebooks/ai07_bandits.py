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
# # Bandits: learning while earning
#
# **Question.** A classic A/B test sends a third of visitors to the worst version for the whole campaign. Can an
# algorithm learn which version is best and switch to it as the evidence comes in?
#
# **Why the obvious analysis fails.**
#
# - **"The bandit wins more conversions, so use it instead of the test."** It does win more. It also leaves the
#   losing versions with so few visitors, chosen in such a way, that the usual estimate of what each version
#   converts at is biased and its confidence interval does not hold. The campaign earns more and learns less.
# - **"It adapts, so it is safe to leave running."** It adapts to evidence, and old evidence counts as much as
#   new. When the best version changes, a bandit that was sure is the last to notice.
# - **"Feedback is instant."** A purchase can come days after the visit. A bandit that decides before the results
#   are in is deciding on the past.
#
# **Approach.**
#
# 1. Write five allocation rules from scratch (even split, test then commit, epsilon-greedy, UCB1, Thompson
#    sampling) and run each on the same campaign 1,000 times.
# 2. Score them on conversions lost against always showing the best version (regret), and on whether they end up
#    naming the right winner.
# 3. Measure what can be said afterwards: the bias and the interval coverage of the usual estimates, and of
#    estimates weighted by the probability of assignment.
# 4. Change the world mid-campaign, and delay the feedback, and see which rules cope.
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
# ## 1 · A campaign and five ways to split it
#
# Three versions of a page convert at 4.0%, 4.6% and 5.2%; nobody knows which is which. The campaign has 30,000
# visitors, who arrive in batches of 100. Before each batch a rule decides how to split it, using the results of
# the batches before.
#
# - **Even split.** A third each, to the end. The classic test.
# - **Test, then commit.** Even split for the first third of the campaign, then everything to the leader.
# - **Epsilon-greedy.** 90% to the current leader, 10% spread evenly.
# - **UCB1.** Everything to the version with the highest optimistic estimate,
#   $\hat p_a + \sqrt{2 \ln t / n_a}$, where $n_a$ is the version's visitors so far and $t$ the total.
# - **Thompson sampling.** Each version has a Beta posterior, $\text{Beta}(1 + \text{conversions},\,
#   1 + \text{misses})$. For every visitor one value is drawn from each posterior and the visitor goes to the
#   highest draw. A version is shown in proportion to the probability that it is the best.
#
# Each rule is a function from what has been seen so far to the share of the next batch for each version.
# Returning shares, and not only assignments, is what makes the weighting in section 3 possible.

# %%
RATES = np.array([0.040, 0.046, 0.052])
VISITORS, BATCH, RUNS = 30_000, 100, 1000
STEPS = VISITORS // BATCH
NAMES = ["A", "B", "C"]


def even(n, s, t, rng):
    return np.full(n.shape, 1 / n.shape[1])


def explore_then_commit(n, s, t, rng, explore: float = 1 / 3):
    if t < explore * STEPS:
        return even(n, s, t, rng)
    return np.eye(n.shape[1])[(s / np.maximum(n, 1)).argmax(axis=1)]


def epsilon_greedy(n, s, t, rng, epsilon: float = 0.10):
    lead = np.eye(n.shape[1])[(s / np.maximum(n, 1)).argmax(axis=1)]
    return (1 - epsilon) * lead + epsilon / n.shape[1]


def ucb1(n, s, t, rng):
    if t < n.shape[1]:  # each version once before the formula applies
        return np.tile(np.eye(n.shape[1])[t], (len(n), 1))
    index = s / n + np.sqrt(2 * np.log(n.sum(axis=1, keepdims=True)) / n)
    return np.eye(n.shape[1])[index.argmax(axis=1)]


def thompson(n, s, t, rng, draws: int = BATCH):
    """Share of the batch for each version: how often it has the highest of the posterior draws."""
    sample = rng.beta(1 + s[:, None, :], 1 + (n - s)[:, None, :], size=(len(n), draws, n.shape[1]))
    return np.eye(n.shape[1])[sample.argmax(axis=2)].mean(axis=1)


def thompson_floor(n, s, t, rng, floor: float = 0.10):
    """Thompson sampling that never gives a version less than a fixed share."""
    return floor + (1 - floor * n.shape[1]) * thompson(n, s, t, rng)


RULES = {
    "Even split": even,
    "Test, then commit": explore_then_commit,
    "Epsilon-greedy": epsilon_greedy,
    "UCB1": ucb1,
    "Thompson sampling": thompson,
    "Thompson with a 10% floor": thompson_floor,
}


def simulate(
    rule, rates_at=lambda t: RATES, runs: int = RUNS, seed: int = 0, delay: int = 0, discount: float = 1.0
) -> dict:
    """Run a rule on `runs` independent campaigns at once. Returns per-batch shares, visitors and conversions."""
    rng = np.random.default_rng(seed)
    k = len(RATES)
    n, s = np.zeros((runs, k)), np.zeros((runs, k))  # what the rule knows
    shares, visitors, conversions = (np.zeros((STEPS, runs, k)) for _ in range(3))
    for t in range(STEPS):
        share = rule(n, s, t, rng)
        split = rng.multinomial(BATCH, share)
        won = rng.binomial(split, rates_at(t))
        shares[t], visitors[t], conversions[t] = share, split, won
        if t >= delay:  # results of batch t - delay arrive now
            n, s = discount * n + visitors[t - delay], discount * s + conversions[t - delay]
    return {"shares": shares, "visitors": visitors, "conversions": conversions}


runs = {name: simulate(rule, seed=i) for i, (name, rule) in enumerate(RULES.items())}
print(f"{len(RULES)} rules, {RUNS:,} campaigns each, {VISITORS:,} visitors a campaign in {STEPS} batches")

# %% [markdown]
# ## 2 · Earning: regret
#
# The regret of a campaign is the number of conversions it would have gained by sending every visitor to the best
# version: $\sum_a n_a\,(p^\ast - p_a)$. It is computed from the true rates, so it has no sampling noise from the
# conversions themselves.


# %%
def regret(run: dict, rates_at=lambda t: RATES) -> np.ndarray:
    """Expected conversions lost in each campaign."""
    gap = np.array([rates_at(t).max() - rates_at(t) for t in range(STEPS)])
    return (run["visitors"] * gap[:, None, :]).sum(axis=(0, 2))


def summary(run: dict) -> dict:
    n, s = run["visitors"].sum(axis=0), run["conversions"].sum(axis=0)
    r = regret(run)
    leader = (s / np.maximum(n, 1)).argmax(axis=1)
    return {
        "conversions lost (regret)": r.mean(),
        "se": r.std(ddof=1) / np.sqrt(len(r)),
        "worst 5% of campaigns": np.percentile(r, 95),
        "visitors sent to the worst version": n[:, 0].mean() / VISITORS,
        "visitors sent to the best version": n[:, 2].mean() / VISITORS,
        "campaigns that end naming the best version": (leader == 2).mean(),
    }


earning = pd.DataFrame({name: summary(run) for name, run in runs.items()}).T
earning["regret against an even split"] = (
    earning["conversions lost (regret)"] / earning.loc["Even split", "conversions lost (regret)"] - 1
)
display(earning)
print(
    f"always showing the best version converts {VISITORS * RATES.max():,.0f}; an even split converts {VISITORS * RATES.mean():,.0f}"
)

cumulative = {
    name: (run["visitors"] * (RATES.max() - RATES)).sum(axis=2).cumsum(axis=0).mean(axis=1) for name, run in runs.items()
}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
for i, (name, curve) in enumerate(cumulative.items()):
    ax[0].plot(np.arange(1, STEPS + 1) * BATCH, curve, color=f"C{i}", lw=1.8, label=name)
ax[0].set(title="Conversions lost so far, average of 1,000 campaigns", xlabel="Visitors", ylabel="Regret")
ax[0].legend(frameon=False, fontsize=8)
ts_share = runs["Thompson sampling"]["shares"].mean(axis=1)
for a in range(3):
    ax[1].plot(
        np.arange(1, STEPS + 1) * BATCH, ts_share[:, a], color=f"C{a}", lw=1.8, label=f"Version {NAMES[a]} ({RATES[a]:.1%})"
    )
ax[1].set(title="Thompson sampling: share of each batch", xlabel="Visitors", ylabel="Share", ylim=(0, 1))
ax[1].legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** An even split loses 180 conversions against always showing the best version. Thompson sampling
# > loses 50, which is 72% less, and sends 6% of visitors to the worst version where the even split sends 33%.
# > Testing for a third of the campaign and then committing loses 67.
#
# > **Insight.** UCB1, the textbook rule, loses 149: barely better than not adapting. Its optimism bonus is sized
# > for rewards anywhere between 0 and 1 and is far too cautious for conversion rates near 5%.
#
# > **Insight.** Epsilon-greedy looks good on average (62) and is the only rule whose bad campaigns are worse
# > than an even split: in the worst 5% it loses 184, because it can settle on the wrong leader and keep 90% of
# > the traffic there. It names the right winner in 91% of campaigns; every other rule does in 97% or more.

# %% [markdown]
# ## 3 · Learning: what can be said afterwards
#
# After the campaign someone asks what each version converts at, and how much better the winner is. The usual
# answer is conversions over visitors, with a normal interval. Under an even split that is correct. Under an
# adaptive rule the number of visitors a version gets depends on its own early results: a version that starts
# badly is abandoned and never gets the visitors that would have corrected the estimate.
#
# Because the share $\pi_{a,t}$ each version was given in each batch is known, the estimate can be weighted by
# it (Hájek's form of inverse-probability weighting):
#
# $$\hat p_a = \frac{\sum_t y_{a,t} / \pi_{a,t}}{\sum_t n_{a,t} / \pi_{a,t}}$$
#
# with $y_{a,t}$ and $n_{a,t}$ the conversions and visitors of version $a$ in batch $t$.


# %%
def naive_estimate(run: dict) -> tuple[np.ndarray, np.ndarray]:
    """Conversions over visitors for each version, and the usual standard error."""
    n, s = run["visitors"].sum(axis=0), run["conversions"].sum(axis=0)
    p = s / np.maximum(n, 1)
    return p, np.sqrt(p * (1 - p) / np.maximum(n, 1))


def weighted_estimate(run: dict) -> np.ndarray:
    """Each batch weighted by one over the share the version was given in it."""
    w = 1 / np.clip(run["shares"], 1e-3, None)
    return (run["conversions"] * w).sum(axis=0) / np.maximum((run["visitors"] * w).sum(axis=0), 1e-9)


def learning(run: dict) -> dict:
    p, se = naive_estimate(run)
    w = weighted_estimate(run)
    n = run["visitors"].sum(axis=0)
    lift, lift_se = p[:, 2] - p[:, 0], np.sqrt(se[:, 2] ** 2 + se[:, 0] ** 2)
    return {
        "visitors on version A (median)": float(np.median(n[:, 0])),
        "bias of the usual estimate for A": float((p[:, 0] - RATES[0]).mean()),
        "95% interval for A contains the truth": float((np.abs(p[:, 0] - RATES[0]) <= 1.96 * se[:, 0]).mean()),
        "bias of the weighted estimate for A": float((w[:, 0] - RATES[0]).mean()),
        "spread of the usual estimate for A (sd)": float(p[:, 0].std()),
        "spread of the weighted estimate for A (sd)": float(w[:, 0].std()),
        "bias of the lift of C over A": float((lift - (RATES[2] - RATES[0])).mean()),
        "95% interval for the lift contains the truth": float(
            (np.abs(lift - (RATES[2] - RATES[0])) <= 1.96 * lift_se).mean()
        ),
        "width of that interval": float((2 * 1.96 * lift_se).mean()),
    }


knowing = pd.DataFrame({name: learning(run) for name, run in runs.items()}).T
display(
    knowing.style.format(
        {c: "{:.4f}" for c in knowing.columns if "bias" in c or "spread" in c or "width" in c}
        | {c: "{:.1%}" for c in knowing.columns if "contains" in c}
        | {"visitors on version A (median)": "{:,.0f}"}
    )
)

# %% [markdown]
# > **Insight (what the bandit costs in knowledge).** After Thompson sampling, the usual estimate for version A
# > averages 3.59% where the truth is 4.0%. Its 95% interval contains the truth in 88% of campaigns, and the lift
# > of C over A is overstated by a third (1.58 points against 1.2). The typical campaign gives A 1,400 visitors,
# > and gives them only for as long as A looks good.
#
# > **Insight (an expectation that failed).** Weighting by the probability of assignment was expected to remove
# > the bias. It reduces it from −0.41 to −0.26 points and widens the spread of the estimate by a third. The
# > weights are largest in exactly the batches where a version got almost no visitors, and those batches carry
# > almost no information.
#
# > **Insight.** A floor does what the weighting could not. Thompson sampling that never gives a version less
# > than 10% of a batch has a bias of −0.05 points and an interval that holds in 94% of campaigns. It loses 87
# > conversions instead of 50, still half of what the even split loses.
#
# > **Decision.** If the campaign only has to earn, use Thompson sampling. If anyone will ask afterwards how much
# > better the winner is, use Thompson sampling with a floor, or test and then commit: both keep the estimate
# > honest (intervals hold in 94% to 96% of campaigns) and give up 20 to 40 conversions for it.

# %% [markdown]
# ## 4 · When the best version changes
#
# Halfway through, version C stops working: its novelty wears off and it falls from 5.2% to 3.8%. B, at 4.6%, is
# now the best. Thompson sampling has 15,000 visitors of evidence that C is best. A variant that **discounts**
# old evidence multiplies every count by 0.97 before adding each new batch, which gives it a memory of about
# 3,300 visitors.

# %%
shifted = lambda t: RATES if t < STEPS // 2 else np.array([0.040, 0.046, 0.038])
change = {
    "Even split": simulate(even, shifted, seed=20),
    "Test, then commit": simulate(explore_then_commit, shifted, seed=21),
    "Thompson sampling": simulate(thompson, shifted, seed=22),
    "Thompson, old evidence discounted": simulate(thompson, shifted, seed=23, discount=0.97),
}
after = slice(STEPS // 2, STEPS)


def after_change(run: dict) -> dict:
    gap = np.array([shifted(t).max() - shifted(t) for t in range(STEPS)])
    lost = run["visitors"] * gap[:, None, :]
    on_b = run["shares"][after, :, 1].mean(axis=1)
    return {
        "regret before the change": lost[: STEPS // 2].sum(axis=(0, 2)).mean(),
        "regret after the change": lost[after].sum(axis=(0, 2)).mean(),
        "regret, whole campaign": lost.sum(axis=(0, 2)).mean(),
        "visitors after the change until most go to B": float(
            (np.argmax(on_b > 0.5) if (on_b > 0.5).any() else np.nan) * BATCH
        ),
        "share to the new best in the last 1,000 visitors": float(run["shares"][-10:, :, 1].mean()),
    }


changing = pd.DataFrame({name: after_change(run) for name, run in change.items()}).T
display(changing)
stationary_cost = summary(simulate(thompson, seed=24, discount=0.97))["conversions lost (regret)"]
print(
    f"what the discount costs when nothing changes: regret {stationary_cost:.0f} against {earning.loc['Thompson sampling', 'conversions lost (regret)']:.0f} without it"
)

# %% [markdown]
# > **Insight.** After the change, Thompson sampling loses 79 conversions in the second half, more than the even
# > split (70). By the end of the campaign it is still sending less than half of the traffic to the new best
# > version. Fifteen thousand visitors of evidence for C take as long to outvote as they took to collect.
#
# > **Insight.** Discounting old evidence cuts the loss after the change to 53 and moves most of the traffic to B
# > within 5,700 visitors. The price is paid when nothing changes: regret of 100 instead of 50. Forgetting is
# > insurance, and the premium is half the bandit's advantage.

# %% [markdown]
# ## 5 · When the results arrive late
#
# A visitor converts, or not, some time after the visit. If the result of a batch reaches the rule $d$ batches
# later, the rule decides on stale counts.

# %%
DELAYS = [0, 5, 10, 20, 40, 80]
late = pd.DataFrame(
    {
        d: {
            name: summary(simulate(rule, seed=30 + i, delay=d, runs=400))["conversions lost (regret)"]
            for i, (name, rule) in enumerate(
                [("Thompson sampling", thompson), ("UCB1", ucb1), ("Epsilon-greedy", epsilon_greedy)]
            )
        }
        for d in DELAYS
    }
).T.rename_axis("batches of delay")
late["visitors of delay"] = late.index * BATCH
late["Even split"] = earning.loc["Even split", "conversions lost (regret)"]
display(late)

# %% [markdown]
# > **Insight (an expectation that failed).** Late results were expected to hurt Thompson sampling badly. They
# > hardly do: regret is 52 with no delay, 57 with results 2,000 visitors late, and 89 when they are 8,000 visitors
# > late, which is more than a quarter of the campaign. Because it randomises, it keeps exploring while it waits.
#
# > **Insight.** The rules that commit to a leader are the ones that suffer. Epsilon-greedy goes from 65 to 152
# > at the longest delay, close to the even split's 180.
#
# > **Decision.** With conversions that arrive days later, prefer Thompson sampling to any rule that sends most
# > of a batch to one version. If the audience or the offer can change during the campaign, discount old evidence
# > and accept the cost, or restart the bandit when the change is known.

# %% [markdown]
# ## 6 · Tests


# %%
def test_rules_return_shares_that_add_to_one():
    rng, n, s = np.random.default_rng(0), np.array([[50.0, 60, 40], [10, 10, 10]]), np.array([[2.0, 4, 1], [1, 0, 0]])
    for rule in RULES.values():
        share = rule(n, s, 150, rng)
        assert share.shape == (2, 3) and np.allclose(share.sum(axis=1), 1) and (share >= 0).all()


def test_ucb_index_by_hand():
    n, s = np.array([[100.0, 100, 50]]), np.array([[5.0, 4, 3]])
    index = [
        5 / 100 + np.sqrt(2 * np.log(250) / 100),
        4 / 100 + np.sqrt(2 * np.log(250) / 100),
        3 / 50 + np.sqrt(2 * np.log(250) / 50),
    ]
    assert ucb1(n, s, 10, None)[0].argmax() == int(np.argmax(index)) == 2


def test_thompson_shares_are_the_probability_of_being_best():
    # posteriors Beta(31, 71) and Beta(21, 81): P(first is larger) computed by brute force
    rng = np.random.default_rng(1)
    exact = (rng.beta(31, 71, 400_000) > rng.beta(21, 81, 400_000)).mean()
    share = thompson(np.array([[100.0, 100]]), np.array([[30.0, 20]]), 5, np.random.default_rng(2), draws=200_000)
    assert share[0, 0] == pytest.approx(exact, abs=0.005)


def test_regret_of_an_even_split_is_known_in_closed_form():
    run = runs["Even split"]
    assert regret(run).mean() == pytest.approx(VISITORS * (RATES.max() - RATES.mean()), rel=0.01)


def test_weighted_estimate_equals_the_usual_one_under_an_even_split():
    run = runs["Even split"]
    assert np.allclose(weighted_estimate(run), naive_estimate(run)[0])


def test_delay_and_discount_change_what_the_rule_knows():
    seen = []
    spy = lambda n, s, t, rng: (seen.append(n.sum()), even(n, s, t, rng))[1]
    simulate(spy, runs=1, delay=3)
    assert seen[:4] == [0, 0, 0, 0] and seen[4] == BATCH and seen[10] == 7 * BATCH
    seen.clear()
    simulate(spy, runs=1, discount=0.5)
    assert seen[-1] == pytest.approx(2 * BATCH, rel=1e-6)


def test_claim_regret_ranking():
    r = earning["conversions lost (regret)"]
    assert (
        r["Even split"] == pytest.approx(180, abs=1)
        and r["Thompson sampling"] == pytest.approx(50, abs=2)
        and r["Test, then commit"] == pytest.approx(67, abs=2)
    )
    assert (
        r["UCB1"] > 0.8 * r["Even split"] and earning.loc["Thompson sampling", "visitors sent to the worst version"] < 0.06
    )
    assert earning.loc["Epsilon-greedy", "worst 5% of campaigns"] > earning.loc["Even split", "worst 5% of campaigns"]
    assert (
        earning.loc["Epsilon-greedy", "campaigns that end naming the best version"]
        < 0.92
        < earning["campaigns that end naming the best version"].drop("Epsilon-greedy").min()
    )


def test_claim_the_bandit_biases_what_is_learned():
    ts, floor = knowing.loc["Thompson sampling"], knowing.loc["Thompson with a 10% floor"]
    assert (
        ts["bias of the usual estimate for A"] == pytest.approx(-0.0041, abs=0.0003)
        and ts["95% interval for A contains the truth"] < 0.89
    )
    assert ts["bias of the lift of C over A"] > 0.0035 and ts["bias of the weighted estimate for A"] < -0.002
    assert ts["spread of the weighted estimate for A (sd)"] > 1.25 * ts["spread of the usual estimate for A (sd)"]
    assert abs(floor["bias of the usual estimate for A"]) < 0.0007 and floor["95% interval for A contains the truth"] > 0.93
    assert knowing.loc[["Even split", "Test, then commit"], "95% interval for A contains the truth"].min() > 0.95


def test_claim_change_and_forgetting():
    after = changing["regret after the change"]
    assert after["Thompson sampling"] > after["Even split"] > after["Thompson, old evidence discounted"]
    assert changing.loc["Thompson sampling", "share to the new best in the last 1,000 visitors"] < 0.5
    assert changing.loc["Thompson, old evidence discounted", "visitors after the change until most go to B"] == 5700
    assert stationary_cost == pytest.approx(2 * earning.loc["Thompson sampling", "conversions lost (regret)"], rel=0.1)


def test_claim_delay_hurts_greedy_rules_more():
    assert (
        late.loc[20, "Thompson sampling"] < 1.15 * late.loc[0, "Thompson sampling"]
        and late.loc[80, "Thompson sampling"] < 0.5 * late.loc[80, "Even split"]
    )
    assert late.loc[80, "Epsilon-greedy"] > 2.2 * late.loc[0, "Epsilon-greedy"]


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 7 · Limitations
#
# - **Three versions with fixed gaps.** With two versions half a point apart, every rule needs longer and the
#   differences between rules shrink. With twenty versions the bandit's advantage grows.
# - **Visitors are interchangeable.** A version that is best for new visitors and worst for returning ones needs a
#   contextual bandit, and a wrong answer here would be an average over the two.
# - **The weighting used is the simplest one.** Estimators built for adaptive experiments (adaptively weighted
#   AIPW) do better than plain inverse-probability weights. The floor is the cheaper fix and the one tested here.
# - **One kind of change.** A sudden drop at the halfway point. A slow drift, or a weekly cycle, would favour a
#   different discount, and a cycle can fool any rule that adapts faster than the cycle.
# - **Conversions are all worth the same.** With revenue per visitor the rewards have heavy tails, and a Beta
#   posterior no longer applies.
# - **Simulated data.** Regret can be computed exactly only because the true rates are known.

# %% tags=["export"]
records = lambda frame, name: frame.reset_index(names=name).to_dict("records")
grid = list(range(0, STEPS, 5))
results = {
    "rates": RATES.tolist(),
    "visitors": VISITORS,
    "runs": RUNS,
    "earning": records(earning, "rule"),
    "knowing": records(knowing, "rule"),
    "changing": records(changing, "rule"),
    "stationary_cost": float(stationary_cost),
    "late": records(late, "delay"),
    "cumulative": {name: curve[grid].round(1).tolist() for name, curve in cumulative.items()},
    "grid": [(g + 1) * BATCH for g in grid],
    "ts_share": ts_share[grid].round(3).T.tolist(),
    "change_share": {
        name: run["shares"].mean(axis=1)[grid].round(3).T.tolist() for name, run in change.items() if "Thompson" in name
    },
    "a_estimates": {
        name: np.percentile(naive_estimate(run)[0][:, 0], [2.5, 25, 50, 75, 97.5]).round(5).tolist()
        for name, run in runs.items()
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ai07_bandits.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | ran in {time.time() - T0:.0f} s"
)
