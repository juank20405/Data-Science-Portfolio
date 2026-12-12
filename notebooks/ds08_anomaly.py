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
# # Security anomaly detection: unusual for whom?
#
# **Question.** A security team watches 112 machines and can open about eight investigations a day. Which eight?
# A laptop that is being drained of data sends a fraction of what a busy server sends every hour as routine.
#
# **Why the obvious analysis fails.**
#
# - **"Alert on large numbers."** A limit high enough to keep the servers quiet is far above anything a laptop
#   will ever send. The tickets go to the busiest machines, which are the least suspicious ones.
# - **"Run an anomaly model."** Isolation Forest on the raw numbers finds the points that are rare in the whole
#   network. Those are, again, the servers. The question was never "rare in the network". It is "rare for this
#   machine at this hour".
# - **"Three standard deviations from each machine's mean."** Traffic is skewed and has a daily rhythm, so the mean
#   and the standard deviation describe no hour that actually happens. And a z-score of 4 is not a probability
#   of 1 in 30,000 when the data has heavy tails: with 2,700 machine-hours a day, the difference between those
#   two decides whether the team gets one false ticket a week or twenty.
# - **"Score every hour."** An attacker who sends 60% more than usual for four days never has an unusual hour.
#
# **Approach.**
#
# 1. Simulate four weeks of hourly activity for four kinds of machine, with planted incidents of four kinds,
#    harmless bursts, machines that join mid-way, and a baseline period that is not clean.
# 2. Fix the yardstick first: tickets per day, scored per incident, not per row.
# 3. Write Isolation Forest from scratch, check it against scikit-learn, and see where it puts its alerts.
# 4. Build each machine's own normal: a profile by kind and hour of the week, a robust level and scale for
#    volume, a Poisson model for the counts, and shrinkage towards the kind for machines with little history.
# 5. Turn deviations into probabilities that can be trusted in the tail: split calibration with a generalised
#    Pareto tail.
# 6. Add two channels for changes that last: two unusual hours in a row, and a CUSUM for changes that are small
#    every hour and large over days.
# 7. Compare everything at the same budget, as a ladder: what each ingredient bought.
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
from sklearn.ensemble import IsolationForest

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
# ## 1 · A network with four kinds of machine
#
# Every machine reports three numbers an hour: megabytes sent out, failed logins, and how many different machines
# it contacted. For machine $h$ of kind $k$ at hour $t$:
#
# $$\text{MB}_{ht} = \underbrace{m_k}_{\text{kind}} \cdot \underbrace{\ell_h}_{\text{own level}} \cdot
#   \underbrace{s_k(t)}_{\text{hour of the week}} \cdot \underbrace{e^{\sigma_h \varepsilon_{ht}}}_{\text{noise}} \cdot
#   \underbrace{b_{ht}}_{\text{burst}}$$
#
# - Kinds differ by a factor of 500: a laptop sends about 12 MB in a working hour, a database server 6,000.
# - Each machine has its own level $\ell_h$ (log-normal, $\pm 50\%$) and its own noise $\sigma_h$.
# - Office machines are quiet outside working hours. Servers run a backup at 02:00 that multiplies their traffic
#   by six, every night. It is large, and it is normal.
# - **Harmless bursts.** In 0.4% of machine-hours a machine sends 4 to 10 times its usual volume for one hour
#   (a large upload, a video call). Nothing is wrong. Any detector has to live with these.
# - **New machines.** Ten laptops are deployed during the monitored fortnight and have no history at all.
#
# The planted incidents:
#
# | Incident | Where | What changes | For how long |
# |---|---|---|---|
# | Loud exfiltration | 8 office machines, 2 new laptops | data out ×3 plus about 80 MB | 3 hours |
# | Slow exfiltration | 6 office machines | data out ×1.6, every hour | 4 days |
# | Password guessing | 8 servers | about 4.5 extra failed logins an hour | 2 hours |
# | Network scan | 8 office machines | about 11 extra machines contacted | 2 hours |
#
# Four of the machines that scan in the monitored fortnight **already scanned for 12 hours in the first week**,
# before monitoring began. Nobody labelled that. The baseline a detector learns from is rarely clean.

# %%
DAYS, FIT_DAYS, CAL_DAYS = 28, 7, 7
LIVE_FROM, END = (FIT_DAYS + CAL_DAYS) * 24, DAYS * 24
METRICS = ["mb_out", "failed_logins", "destinations"]
NICE = {"mb_out": "Data sent out", "failed_logins": "Failed logins", "destinations": "Machines contacted"}
KINDS = {
    "Laptop": dict(n=60, mb=12, fails=0.15, dests=6, office=True),
    "Workstation": dict(n=24, mb=60, fails=0.2, dests=10, office=True),
    "Server": dict(n=12, mb=2500, fails=0.6, dests=60, office=False),
    "Database": dict(n=6, mb=6000, fails=0.3, dests=25, office=False),
}
KIND_NAMES = list(KINDS)
GROUP_OF_KIND = np.array([0, 0, 1, 1])  # office machines, infrastructure
NEW_HOSTS, BURST_RATE = 10, 0.004
BUDGET = 8  # tickets the team can open a day


def hour_shape(kind: str, hours: np.ndarray) -> np.ndarray:
    """Share of the kind's working-hour activity at each hour (hour 0 is a Monday, 00:00)."""
    hod, weekday = hours % 24, (hours // 24) % 7 < 5
    if KINDS[kind]["office"]:
        work = (hod >= 8) & (hod <= 18) & weekday
        return np.where(work, np.where(hod == 12, 0.7, 1.0), 0.12)
    return 0.7 + 0.3 * np.sin(2 * np.pi * (hod - 3) / 24) ** 2


def make_network(seed: int = 808) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hourly activity, the machines (with their true parameters) and the planted incidents."""
    rng = np.random.default_rng(seed)
    rows, frames = [], []
    for code, (kind, spec) in enumerate(KINDS.items()):
        for i in range(spec["n"] + (NEW_HOSTS if kind == "Laptop" else 0)):
            new = i >= spec["n"]
            rows.append(
                dict(
                    host=len(rows),
                    name=f"{kind[:2].upper()}-{i + 1:02d}",
                    kind=kind,
                    kind_code=code,
                    new=new,
                    joined=int(LIVE_FROM + rng.integers(0, 7 * 24)) if new else 0,
                    level=rng.lognormal(0, 0.5),
                    sigma=0.45 * rng.lognormal(0, 0.2),
                    fan=rng.lognormal(0, 0.3),
                    fumble=rng.lognormal(0, 0.4),
                )
            )
    hosts = pd.DataFrame(rows)
    for h in hosts.itertuples():
        spec, hours = KINDS[h.kind], np.arange(h.joined, END)
        shape = hour_shape(h.kind, hours)
        backup = np.where((hours % 24 == 2) & (not spec["office"]), 6.0, 1.0)
        burst = rng.random(len(hours)) < BURST_RATE
        mb = (
            spec["mb"]
            * h.level
            * shape
            * backup
            * rng.lognormal(0, h.sigma, len(hours))
            * np.where(burst, rng.uniform(4, 10, len(hours)), 1.0)
        )
        fails = rng.poisson(spec["fails"] * h.fumble * (shape if spec["office"] else np.ones(len(hours))))
        dests = rng.poisson(np.maximum(spec["dests"] * h.fan * shape, 0.3))
        frames.append(
            pd.DataFrame(
                {
                    "host": h.host,
                    "kind_code": h.kind_code,
                    "hour": hours,
                    "mb_out": mb,
                    "failed_logins": fails.astype(float),
                    "destinations": dests.astype(float),
                    "burst": burst,
                }
            )
        )
    hosts["first_row"] = np.cumsum([0] + [len(f) for f in frames[:-1]])
    act = pd.concat(frames, ignore_index=True)
    act["event"] = -1
    first, joined, events = hosts.first_row.to_numpy(), hosts.joined.to_numpy(), []

    def plant(host: int, start: int, length: int, label: str, metric: str, change) -> None:
        a = first[host] + start - joined[host]
        col = act.columns.get_loc(metric)
        act.iloc[a : a + length, col] = change(act.iloc[a : a + length, col].to_numpy())
        act.iloc[a : a + length, act.columns.get_loc("event")] = len(events)
        events.append(
            dict(
                event=len(events),
                host=int(host),
                kind=hosts.kind[host],
                type=label,
                start=int(start),
                end=int(start + length - 1),
                live=bool(start >= LIVE_FROM),
                new_host=bool(hosts.new[host]),
            )
        )

    office = rng.permutation(hosts.host[hosts.kind.isin(["Laptop", "Workstation"]) & ~hosts.new].to_numpy())
    infra = hosts.host[hosts.kind.isin(["Server", "Database"])].to_numpy()
    loud = lambda v: v * 3 + 80 * rng.lognormal(0, 0.5, len(v))
    scan = lambda v: v + rng.poisson(11, len(v))
    for h in office[:8]:
        plant(h, rng.integers(LIVE_FROM, END - 3), 3, "Loud exfiltration", "mb_out", loud)
    for h in rng.choice(hosts.host[hosts.new].to_numpy(), 2, replace=False):
        plant(h, joined[h] + rng.integers(12, 48), 3, "Loud exfiltration", "mb_out", loud)
    for h in office[8:14]:
        plant(h, rng.integers(LIVE_FROM, END - 96), 96, "Slow exfiltration", "mb_out", lambda v: v * 1.6)
    for h in office[14:22]:
        plant(h, rng.integers(LIVE_FROM, END - 2), 2, "Network scan", "destinations", scan)
    for h in office[14:18]:  # the same machines scanned before monitoring began; nobody labelled it
        plant(h, rng.integers(0, FIT_DAYS * 24 - 12), 12, "Network scan, before monitoring", "destinations", scan)
    for h in rng.choice(infra, 8, replace=False):
        plant(
            h,
            rng.integers(LIVE_FROM, END - 2),
            2,
            "Password guessing",
            "failed_logins",
            lambda v: v + rng.poisson(4.5, len(v)),
        )
    events = pd.DataFrame(events)
    assert events[events.live].host.is_unique
    return act, hosts, events


act, hosts, events = make_network()
EV = events[events.live].reset_index(drop=True)
base, live = act[act.hour < LIVE_FROM], act[act.hour >= LIVE_FROM].reset_index(drop=True)
fit_week, cal_week = act[act.hour < FIT_DAYS * 24], act[(act.hour >= FIT_DAYS * 24) & (act.hour < LIVE_FROM)]
live["day"] = live.hour // 24
ev_id, ev_start, ev_end = np.full(len(hosts), -1), np.zeros(len(hosts), int), np.zeros(len(hosts), int)
ev_id[EV.host], ev_start[EV.host], ev_end[EV.host] = EV.event, EV.start, EV.end
clean = (live.event < 0).to_numpy()
print(
    f"{len(hosts)} machines ({int(hosts.new.sum())} deployed during monitoring) | {len(base):,} baseline machine-hours | {len(live):,} monitored machine-hours over {DAYS - FIT_DAYS - CAL_DAYS} days"
)
print(
    f"monitored fortnight: {len(EV)} incidents covering {int((live.event >= 0).sum()):,} machine-hours ({(live.event >= 0).mean():.2%}) | {int(live.burst.sum())} harmless bursts"
)
print(
    EV.groupby("type")
    .agg(
        incidents=("event", "size"),
        hours_each=("start", lambda s: int((EV.end[s.index] - s + 1).iloc[0])),
        on_new_machines=("new_host", "sum"),
    )
    .to_string()
)

# %% [markdown]
# The difficulty in one picture. A laptop under loud exfiltration and a server doing its job, on the same axis.

# %%
ex = EV[(EV.type == "Loud exfiltration") & ~EV.new_host].iloc[0]
server = hosts[hosts.kind == "Server"].host.iloc[0]
window = (act.hour >= ex.start - 36) & (act.hour <= ex.start + 18)
limit_mb = float(base.mb_out.quantile(0.999))
fig, ax = plt.subplots(figsize=(7.8, 3.6))
for h, colour, label in (
    (server, "C5", f"{hosts.name[server]}, a server on an ordinary day"),
    (ex.host, "C0", f"{hosts.name[ex.host]}, a laptop being drained of data"),
):
    d = act[window & (act.host == h)]
    ax.plot(d.hour - ex.start, d.mb_out, color=colour, label=label)
ax.axvspan(0, ex.end - ex.start + 1, color="C1", alpha=0.15, lw=0)
ax.axhline(limit_mb, color=INK, lw=1, ls=":")
ax.text(
    -35,
    limit_mb * 1.15,
    f"a fixed limit at the 99.9th percentile of all traffic: {limit_mb:,.0f} MB",
    fontsize=8.5,
    color=INK,
)
ax.set(
    yscale="log",
    xlabel="Hours from the start of the incident (shaded)",
    ylabel="MB sent out per hour",
    title="The laptop's worst hour is below the server's quietest",
)
ax.legend(loc="center left", fontsize=8.5)
plt.show()
peak = float(act[(act.host == ex.host) & (act.event == ex.event)].mb_out.max())
usual = float(base[(base.host == ex.host) & (base.hour % 24 >= 8) & (base.hour % 24 <= 18)].mb_out.median())
print(
    f"laptop: usual working hour {usual:,.0f} MB, incident peak {peak:,.0f} MB ({peak / usual:,.0f}x its own normal) | server median {base[base.host == server].mb_out.median():,.0f} MB | fixed limit {limit_mb:,.0f} MB"
)

# %% [markdown]
# > **Insight.** The laptop's worst hour is 156 MB: 24 times its own normal, a tenth of what the server sends in
# > an ordinary hour, and 280 times below a limit that keeps the servers quiet. No threshold on the raw number
# > separates the two machines. The information is in the ratio to the machine's own past.

# %% [markdown]
# ## 2 · The yardstick: tickets, not rows
#
# Before any detector, fix how detectors are compared. Four choices matter more than the model.
#
# - **The unit of work is a ticket: one machine on one day.** An analyst who opens a laptop looks at the whole
#   day. Forty alerting hours on one machine are one ticket, not forty.
# - **The budget is per day.** The team opens the `BUDGET` highest-scoring machines each day. Ranking all 14
#   days at once would let a detector spend Monday's budget on Thursday.
# - **An incident that has been found is closed.** It takes one ticket, not one a day for as long as it lasts.
#   A false ticket closes nothing: a detector that is wrong about a noisy server pays for it again every morning.
# - **Success is per incident.** An incident is found if a ticket is opened on its machine and the hours that
#   produced the ticket's score overlap the incident. For a score computed from one hour, that hour must lie
#   inside the incident. A ticket on the right machine for the wrong reason does not count.
#
# Row-level metrics such as average precision reward a detector for flagging the 96th hour of an incident it
# already found. `evaluate` never does.


# %%
def candidates(score: np.ndarray, back: np.ndarray | None = None) -> pd.DataFrame:
    """One candidate ticket per machine per day: its top-scoring hour, and the incident behind it (-1 if none).

    `back` is the number of earlier hours that entered each score (0 when a score uses its own hour only).
    """
    f = live[["host", "day", "hour", "kind_code", "burst"]].assign(
        score=np.where(np.isfinite(score), score, -np.inf), back=0 if back is None else back
    )
    top = f.loc[f.groupby(["day", "host"]).score.idxmax()].copy()
    h = top.host.to_numpy()
    hit = (ev_id[h] >= 0) & (top.hour.to_numpy() >= ev_start[h]) & (top.hour.to_numpy() - top.back.to_numpy() <= ev_end[h])
    top["event"] = np.where(hit & np.isfinite(top.score.to_numpy()), ev_id[h], -1)
    return top[np.isfinite(top.score)]


def open_tickets(cands: pd.DataFrame, k: int = BUDGET) -> pd.DataFrame:
    """Day by day: the k highest-scoring machines, skipping incidents that an earlier ticket already found."""
    found, out = set(), []
    for day, g in cands.groupby("day"):
        t = g[~g.event.isin(found)].nlargest(k, "score")
        found |= set(t.event[t.event >= 0])
        out.append(t)
    return pd.concat(out)


def evaluate(cands: pd.DataFrame, k: int = BUDGET) -> dict:
    """Incident-level results when the team opens k tickets a day."""
    t = open_tickets(cands, k)
    found = EV.event.isin(t.event).to_numpy()
    first = t[t.event >= 0].groupby("event").hour.min()
    info = EV.set_index("event").loc[first.index]
    delay = first - info.start
    return {
        "found": float(found.mean()),
        "by_type": EV.assign(found=found).groupby("type").found.mean().to_dict(),
        "real": float((t.event >= 0).mean()) if len(t) else float("nan"),
        "delay": delay.groupby(info.type).median().to_dict(),
        "tickets": int(len(t)),
        "false_by_kind": (
            t[t.event < 0].kind_code.value_counts(normalize=True).reindex(range(len(KINDS)), fill_value=0.0)
        ).tolist(),
        "false_bursts": float(t[t.event < 0].burst.mean()) if (t.event < 0).any() else float("nan"),
    }


SCORES: dict[str, np.ndarray] = {}
limits = base[METRICS].quantile(0.999).to_numpy()
SCORES["One fixed limit for every machine"] = (live[METRICS].to_numpy() / limits).max(axis=1)
length_of = np.where(ev_id >= 0, ev_end - ev_start + 1, 1)[live.host.to_numpy()]
oracle = evaluate(candidates(np.where(live.event >= 0, 1 + 1 / length_of, -np.inf)))
fixed = evaluate(candidates(SCORES["One fixed limit for every machine"]))
print(
    f"budget: {BUDGET} tickets a day x {live.day.nunique()} days = {BUDGET * live.day.nunique()} tickets, {BUDGET / live.groupby('day').host.nunique().mean():.1%} of machine-days"
)
print(
    f"perfect knowledge: {oracle['found']:.0%} of incidents found, {oracle['real']:.0%} of tickets real (the ceiling: there are only {len(EV)} incidents)"
)
print(
    f"one fixed limit:   {fixed['found']:.0%} found, {fixed['real']:.0%} of tickets real | false tickets by kind: "
    + ", ".join(f"{k} {v:.0%}" for k, v in zip(KIND_NAMES, fixed["false_by_kind"]))
)
print("   by type: " + ", ".join(f"{k} {v:.0%}" for k, v in fixed["by_type"].items()))

# %% [markdown]
# > **Insight.** One fixed limit finds 6 of the 32 incidents, all of them password guessing on servers. It finds
# > no exfiltration and no scan. Of its false tickets, 97% are servers and databases doing their job.

# %% [markdown]
# ## 3 · Isolation Forest, from scratch
#
# The off-the-shelf answer is an anomaly model. Isolation Forest (Liu, Ting and Zhou, 2008) is the usual one,
# and it is short enough to write out, which is the only way to see what it is actually asked to find.
#
# - A tree is grown on a random sample of 256 points. At each node it picks a feature at random and a cut point
#   uniformly between the feature's minimum and maximum in that node.
# - A point that sits alone is separated from the rest after few cuts. Its **path length** $h(x)$ is short.
# - A node that stops early with $n$ points still in it gets the average depth those points would have needed,
#   which is the average cost of an unsuccessful search in a binary search tree:
#
# $$c(n) = 2\,(\ln(n - 1) + \gamma) - \frac{2\,(n - 1)}{n}, \qquad s(x) = 2^{-\,\mathbb{E}[h(x)]\,/\,c(256)}$$
#
# A score near 1 means isolated almost immediately; 0.5 means average.


# %%
def c_factor(n) -> np.ndarray:
    """Average path length of an unsuccessful search in a binary search tree of n points."""
    n = np.asarray(n, float)
    big = 2 * (np.log(np.maximum(n - 1, 1)) + np.euler_gamma) - 2 * (n - 1) / np.maximum(n, 1)
    return np.where(n > 2, big, np.where(n == 2, 1.0, 0.0))


def grow_tree(X: np.ndarray, rng: np.random.Generator, max_depth: int) -> tuple[np.ndarray, ...]:
    """One isolation tree as flat arrays: feature (-1 for a leaf), threshold, left child, right child, size."""
    feature, threshold, left, right, size = [], [], [], [], []

    def add(idx: np.ndarray, depth: int) -> int:
        node = len(feature)
        feature.append(-1), threshold.append(0.0), left.append(-1), right.append(-1), size.append(len(idx))
        if depth >= max_depth or len(idx) <= 1:
            return node
        lo, hi = X[idx].min(axis=0), X[idx].max(axis=0)
        usable = np.flatnonzero(hi > lo)
        if len(usable) == 0:
            return node
        f = int(rng.choice(usable))
        cut = rng.uniform(lo[f], hi[f])
        goes_left = X[idx, f] < cut
        feature[node], threshold[node] = f, cut
        left[node], right[node] = add(idx[goes_left], depth + 1), add(idx[~goes_left], depth + 1)
        return node

    add(np.arange(len(X)), 0)
    return np.array(feature), np.array(threshold), np.array(left), np.array(right), np.array(size)


def path_length(tree: tuple[np.ndarray, ...], X: np.ndarray) -> np.ndarray:
    """Depth at which each row of X comes to rest, plus c(size) for the points it shares the leaf with."""
    feature, threshold, left, right, size = tree
    node, depth = np.zeros(len(X), int), np.zeros(len(X))
    moving = feature[node] >= 0
    while moving.any():
        i = np.flatnonzero(moving)
        n = node[i]
        node[i] = np.where(X[i, feature[n]] < threshold[n], left[n], right[n])
        depth[i] += 1
        moving = feature[node] >= 0
    return depth + c_factor(size[node])


def iforest_fit(X: np.ndarray, n_trees: int = 100, sample: int = 256, seed: int = 0) -> tuple[list, int]:
    rng = np.random.default_rng(seed)
    sample = min(sample, len(X))
    return [
        grow_tree(X[rng.choice(len(X), sample, replace=False)], rng, int(np.ceil(np.log2(sample)))) for _ in range(n_trees)
    ], sample


def iforest_score(forest: tuple[list, int], X: np.ndarray) -> np.ndarray:
    trees, sample = forest
    return 2 ** (-np.mean([path_length(t, X) for t in trees], axis=0) / c_factor(sample))


X_base, X_live = np.log1p(base[METRICS].to_numpy()), np.log1p(live[METRICS].to_numpy())
own_forest = iforest_fit(X_base, n_trees=200, seed=0)
own_scores = iforest_score(own_forest, X_live)
sk_scores = -IsolationForest(n_estimators=200, random_state=0).fit(X_base).score_samples(X_live)
agreement = stats.spearmanr(own_scores, sk_scores).statistic
SCORES["Isolation Forest on the raw numbers"] = sk_scores
raw_forest = evaluate(candidates(sk_scores))
mine = evaluate(candidates(own_scores))
print(
    f"own implementation against scikit-learn: Spearman {agreement:.3f} over {len(X_live):,} machine-hours | incidents found {mine['found']:.0%} (own) and {raw_forest['found']:.0%} (scikit-learn)"
)
print(
    f"Isolation Forest on raw numbers: {raw_forest['found']:.0%} found, {raw_forest['real']:.0%} of tickets real | false tickets by kind: "
    + ", ".join(f"{k} {v:.0%}" for k, v in zip(KIND_NAMES, raw_forest["false_by_kind"]))
)
top_share = (
    pd.Series(live.kind_code[np.argsort(-sk_scores)[:500]]).value_counts(normalize=True).reindex(range(4), fill_value=0)
)
print(
    "the 500 most isolated machine-hours: "
    + ", ".join(f"{k} {v:.0%}" for k, v in zip(KIND_NAMES, top_share))
    + f" | share of all machine-hours: "
    + ", ".join(f"{v:.0%}" for v in live.kind_code.value_counts(normalize=True).sort_index())
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
sub = np.random.default_rng(0).choice(len(live), 4000, replace=False)
axes[0].scatter(sk_scores[sub], own_scores[sub], s=5, alpha=0.4, color="C0", lw=0)
axes[0].set(
    xlabel="scikit-learn score", ylabel="Score from the code above", title=f"Same ranking (Spearman {agreement:.2f})"
)
for code, colour in zip(range(4), ("C0", "C2", "C1", "C3")):
    m = (live.kind_code.to_numpy() == code)[sub]
    axes[1].scatter(X_live[sub][m, 0], X_live[sub][m, 2], s=6, alpha=0.45, color=colour, lw=0, label=KIND_NAMES[code])
inc = (live.event >= 0).to_numpy()
axes[1].scatter(X_live[inc, 0], X_live[inc, 2], s=14, facecolors="none", edgecolors=INK, lw=0.7, label="incident hours")
axes[1].set(
    xlabel="log(1 + MB sent out)", ylabel="log(1 + machines contacted)", title="Where the incidents are in raw space"
)
axes[1].legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** The code above ranks machine-hours like scikit-learn's (Spearman 0.99), so what follows is not
# > one library's quirk. Isolation Forest on the raw numbers finds 19% of the incidents, all of them password
# > guessing: what the fixed limit finds. Servers and databases are 16% of machine-hours and 72% of the 500 most
# > isolated points.
# >
# > The model answered the question it was asked: which points are rare in this network? An anomaly model does
# > not remove the need to say "anomalous relative to what". That has to be built first.

# %% [markdown]
# ## 4 · Each machine's own normal
#
# Change the question from "is this number large?" to "is this unusual for this machine at this hour?". The
# two kinds of metric need two models.
#
# **Volume.** On the log scale the model is additive:
#
# $$\log \text{MB}_{ht} = \underbrace{\pi_{k(h),\,s(t)}}_{\text{profile of the kind, 48 slots}} + \underbrace{a_h}_{\text{machine's level}} + \underbrace{\sigma_h}_{\text{machine's scale}}\, z_{ht}$$
#
# - **The profile is shared within a kind** (hour of day, separately for weekdays and weekends). A machine alone
#   has one or two observations per slot in a week. Sixty laptops together have hundreds. The nightly backup
#   becomes part of what a server is expected to do.
# - **Level and scale are per machine, and robust.** A baseline that contains bursts, or an incident nobody
#   noticed, inflates a mean and a standard deviation. The estimator here is Huber's: the level $\mu$ that solves
#
#   $$\sum_t \psi\!\Bigl(\frac{r_t - \mu}{s}\Bigr) = 0, \qquad \psi(u) = \max(-1.5,\, \min(1.5,\, u))$$
#
#   A mean that stops listening beyond 1.5 scale units. The scale is winsorised the same way.
#
# **Counts.** Failed logins and machines contacted are small integers, often zero. They get the model that
# small integers have:
#
# $$x_{ht} \sim \text{Poisson}\bigl(\lambda_h \cdot \rho_{k(h),\,s(t)}\bigr), \qquad \lambda_h \sim \text{Gamma}(a, a)$$
#
# - $\rho$ is the kind's rate in each slot and $\lambda_h$ the machine's multiplier. The Gamma prior makes the
#   estimate $\hat\lambda_h = (a + \sum x) / (a + \sum \rho)$: a machine with no failed login all week gets a small
#   rate, not a rate of zero. The strength $a$ is measured from how much machines of a kind differ.
# - Each hour's count is capped at the 99th percentile of its fitted distribution before it enters the sums,
#   and the sums are compared with what capped counts are expected to be. That keeps the estimate consistent on
#   clean data and stops 12 hours of scanning from becoming the machine's new normal.
# - The deviation of a count is its **quantile residual** (Dunn and Smyth, 1996): the standard normal value
#   with the same upper-tail probability, $z = \Phi^{-1}\bigl(1 - \Pr(X > x) - \tfrac12 \Pr(X = x)\bigr)$. Counts and
#   volumes then live on one scale.
#
# **What did not work.** The first version of this notebook treated counts like volumes: a square-root
# transform, then a median and a median absolute deviation per machine. The median of a count is a count, so
# each machine's level was off by up to half a step, and for a machine with mostly zeros the deviation scale
# collapsed. Hour by hour that looked harmless. The CUSUM of section 6 adds every hour up, and it turned those
# half steps into machines that alarmed every day for a fortnight. The cell below prints the symptom.
#
# The plain version of the model (means and standard deviations, no likelihood for counts) is kept as
# `fit_plain`: it is what the ladder in section 8 climbs from.


# %%
COUNTS = ["failed_logins", "destinations"]


def log_volume(frame: pd.DataFrame) -> np.ndarray:
    """Log of MB sent, floored at 1 KB so that an idle hour stays finite."""
    return np.log(np.maximum(frame.mb_out.to_numpy(), 1e-3))


def transform(frame: pd.DataFrame) -> np.ndarray:
    """All three metrics on a roughly symmetric scale: logs for volume, the Anscombe square root for counts."""
    return np.column_stack(
        [
            log_volume(frame),
            2 * np.sqrt(frame.failed_logins.to_numpy() + 0.375),
            2 * np.sqrt(frame.destinations.to_numpy() + 0.375),
        ]
    )


def raw(frame: pd.DataFrame) -> np.ndarray:
    return frame[METRICS].to_numpy(float)


def cell_of(frame: pd.DataFrame) -> np.ndarray:
    """Index of (kind, slot): 24 weekday hours and 24 weekend hours for each kind."""
    hours = frame.hour.to_numpy()
    return frame.kind_code.to_numpy() * 48 + hours % 24 + 24 * ((hours // 24) % 7 >= 5)


N_CELLS = len(KINDS) * 48


def robust_scale(r: np.ndarray) -> np.ndarray:
    """1.4826 x MAD of each column. Where more than half the values are tied it falls back to the IQR, then to the SD."""
    r = np.asarray(r, float)
    mad = 1.4826 * np.median(np.abs(r - np.median(r, axis=0)), axis=0)
    iqr = (np.percentile(r, 75, axis=0) - np.percentile(r, 25, axis=0)) / 1.349
    return np.where(mad > 0, mad, np.where(iqr > 0, iqr, r.std(axis=0)))


HUBER_C = 1.5
HUBER_BETA = 0.7785  # E[min(Z^2, c^2)] for a standard normal Z and c = 1.5: makes the winsorised scale consistent


def huber(r: np.ndarray, iters: int = 10) -> tuple[float, float]:
    """Huber's M-estimate of location, started at the median with the MAD as scale, and one winsorised step for the scale."""
    r = np.asarray(r, float)
    mu, s0 = float(np.median(r)), float(robust_scale(r))
    if s0 <= 0:
        return mu, 0.0
    for _ in range(iters):
        mu += s0 * np.clip((r - mu) / s0, -HUBER_C, HUBER_C).mean()
    u = np.clip((r - mu) / s0, -HUBER_C, HUBER_C)
    return mu, float(s0 * np.sqrt((u**2).mean() / HUBER_BETA))


def group_sum(values: np.ndarray, keys: np.ndarray, size: int) -> np.ndarray:
    return np.column_stack([np.bincount(keys, weights=values[:, j], minlength=size) for j in range(values.shape[1])])


def capped(x: np.ndarray, mu: np.ndarray, q: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    """Counts capped at the q-quantile of their fitted Poisson distribution, and the expectation of a capped count."""
    cap = stats.poisson.ppf(q, mu)
    return np.minimum(x, cap), mu * stats.poisson.cdf(cap - 1, mu) + cap * stats.poisson.sf(cap, mu)


def fit_counts(x: np.ndarray, host: np.ndarray, cell: np.ndarray, sweeps: int = 5) -> dict:
    """Poisson rates by kind and slot, a multiplier per machine with a Gamma(a, a) prior, and the fitted a."""
    kind, H = hosts.kind_code.to_numpy(), len(hosts)
    seen = np.bincount(host, minlength=H) > 0
    rate = group_sum(x, cell, N_CELLS) / np.maximum(np.bincount(cell, minlength=N_CELLS), 1)[:, None]
    mult, a = np.ones((H, x.shape[1])), np.ones(x.shape[1])
    for _ in range(sweeps):
        c, e = capped(x, np.maximum(mult[host] * rate[cell], 1e-9))
        mult = (a + group_sum(c, host, H)) / (a + group_sum(e / mult[host], host, H))
        c, e = capped(x, np.maximum(mult[host] * rate[cell], 1e-9))
        rate = rate * group_sum(c, cell, N_CELLS) / np.maximum(group_sum(e, cell, N_CELLS), 1e-12)
        for k in range(len(KINDS)):  # identify the split: the typical machine of a kind has multiplier 1
            centre = mult[seen & (kind == k)].mean(axis=0)
            mult[kind == k] /= centre
            rate[k * 48 : (k + 1) * 48] *= centre
        exposure = np.maximum(group_sum(rate[cell], host, H), 1e-9)
        between = np.mean(
            [
                mult[seen & (kind == k)].var(axis=0) - (mult / exposure)[seen & (kind == k)].mean(axis=0)
                for k in range(len(KINDS))
            ],
            axis=0,
        )
        a = 1 / np.maximum(between, 0.02)
    mult[~seen] = np.nan
    return dict(rate=rate, mult=mult, prior=a)


def fit_own(train: pd.DataFrame) -> dict:
    """Each machine's own normal: Huber polish on log volume, Poisson rates for the two counts."""
    host, cell, kind = train.host.to_numpy(), cell_of(train), hosts.kind_code.to_numpy()
    y = log_volume(train)
    profile, level, scale = np.zeros(N_CELLS), np.zeros(len(hosts)), np.full(len(hosts), np.nan)
    by_cell, by_host = pd.Series(cell).groupby(cell).indices, pd.Series(host).groupby(host).indices
    for _ in range(3):
        r = y - np.nan_to_num(level)[host]
        for c, idx in by_cell.items():
            profile[c] = huber(r[idx])[0]
        r = y - profile[cell]
        level = np.full(len(hosts), np.nan)
        for h, idx in by_host.items():
            level[h], scale[h] = huber(r[idx])
    for k in range(len(KINDS)):  # levels are relative to the typical machine of the kind
        shift = np.nanmedian(level[kind == k])
        level[kind == k] -= shift
        profile[k * 48 : (k + 1) * 48] += shift
    kind_scale = np.array([np.nanmedian(scale[kind == k]) for k in range(len(KINDS))])
    return dict(
        profile=profile,
        level=level,
        scale=scale,
        kind_scale=kind_scale,
        **fit_counts(train[COUNTS].to_numpy(float), host, cell),
    )


def quantile_residual(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Mid-p quantile residual of a Poisson count: N(0, 1) under the model, large when the count is surprisingly high."""
    mu = np.maximum(mu, 1e-9)
    p = stats.poisson.sf(x, mu) + 0.5 * stats.poisson.pmf(x, mu)
    return np.clip(stats.norm.isf(np.clip(p, 1e-300, 1 - 1e-16)), -8.0, 12.0)


def deviations(model: dict, frame: pd.DataFrame) -> np.ndarray:
    """Deviations of the three metrics. NaN for machines the model has never seen."""
    host, cell = frame.host.to_numpy(), cell_of(frame)
    z_volume = (log_volume(frame) - model["profile"][cell] - model["level"][host]) / model["scale"][host]
    z_counts = quantile_residual(frame[COUNTS].to_numpy(float), model["mult"][host] * model["rate"][cell])
    return np.column_stack([z_volume, z_counts])


def fit_plain(train: pd.DataFrame, values: np.ndarray, use_profile: bool = True) -> dict:
    """The plain version: the same additive split with means, and a standard deviation per machine."""
    host, cell = train.host.to_numpy(), cell_of(train)
    profile, offset = np.zeros((N_CELLS, values.shape[1])), np.zeros((len(hosts), values.shape[1]))
    frame = pd.DataFrame(values)
    for _ in range(3):
        if use_profile:
            profile = (frame - offset[host]).groupby(cell).mean().reindex(range(N_CELLS)).fillna(0.0).to_numpy()
        offset = (frame - profile[cell]).groupby(host).mean().reindex(range(len(hosts))).fillna(0.0).to_numpy()
    scale = (frame - profile[cell] - offset[host]).groupby(host).std(ddof=0).reindex(range(len(hosts))).to_numpy()
    kind = hosts.kind_code.to_numpy()
    kind_scale = np.array([np.nanmedian(scale[kind == k], axis=0) for k in range(len(KINDS))])
    return dict(profile=profile, offset=offset, scale=np.maximum(scale, 0.25 * kind_scale[kind]), kind_scale=kind_scale)


def plain_deviations(model: dict, frame: pd.DataFrame, values: np.ndarray, min_hours: int = 24) -> np.ndarray:
    """(value - profile - mean) / SD. A new machine uses the mean and SD of its own earlier hours once it has `min_hours`."""
    host = frame.host.to_numpy()
    r = values - model["profile"][cell_of(frame)]
    z = (r - model["offset"][host]) / model["scale"][host]
    for h in hosts.host[hosts.new]:
        rows = np.flatnonzero(host == h)
        if len(rows) == 0:
            continue
        n = np.arange(len(rows))[:, None]
        before = np.vstack([np.zeros(r.shape[1]), np.cumsum(r[rows], axis=0)[:-1]])
        before_sq = np.vstack([np.zeros(r.shape[1]), np.cumsum(r[rows] ** 2, axis=0)[:-1]])
        mean = before / np.maximum(n, 1)
        sd = np.sqrt(np.maximum(before_sq / np.maximum(n, 1) - mean**2, 0))
        z[rows] = np.where(
            n >= min_hours, (r[rows] - mean) / np.maximum(sd, 0.25 * model["kind_scale"][hosts.kind_code[h]]), np.nan
        )
    return z


own = fit_own(base)
old = ~hosts.new.to_numpy()
within = lambda v: v - pd.Series(v).groupby(hosts.kind_code[old].to_numpy()).transform("mean").to_numpy()
r_level = np.corrcoef(within(own["level"][old]), within(np.log(hosts.level[old].to_numpy())))[0, 1]
r_sigma = np.corrcoef(np.log(own["scale"][old]), np.log(hosts.sigma[old]))[0, 1]
r_fails = np.corrcoef(within(np.log(own["mult"][old, 0])), within(np.log(hosts.fumble[old].to_numpy())))[0, 1]
r_dests = np.corrcoef(within(np.log(own["mult"][old, 1])), within(np.log(hosts.fan[old].to_numpy())))[0, 1]
print(
    f"fitted on {len(base):,} baseline machine-hours | correlation with the simulator's truth: volume level {r_level:.3f}, volume noise {r_sigma:.3f}, failed-login rate {r_fails:.3f}, contact rate {r_dests:.3f}"
)
print(
    f"median fitted noise scale {np.median(own['scale'][old]):.3f} (true median {hosts.sigma[old].median():.3f}) | prior strength a: failed logins {own['prior'][0]:.1f}, machines contacted {own['prior'][1]:.1f}"
)
z_base = deviations(own, base)
print(
    "deviations on the baseline, mean and SD by metric: "
    + " | ".join(f"{NICE[m]} {np.nanmean(z_base[:, j]):+.2f}, {np.nanstd(z_base[:, j]):.2f}" for j, m in enumerate(METRICS))
)
anscombe = pd.Series(2 * np.sqrt(base.failed_logins.to_numpy() + 0.375)).groupby(base.host.to_numpy())
silent = int((base.groupby("host").failed_logins.sum() == 0).sum())
print(
    f"what did not work, on failed logins: the per-machine median takes {anscombe.median().nunique()} distinct values across {anscombe.ngroups} machines and the MAD is zero for {int((anscombe.apply(lambda v: np.median(np.abs(v - np.median(v)))) == 0).sum())} of them"
)
print(
    f"   the Poisson multiplier takes {len(np.unique(own['mult'][old, 0].round(6)))} | machines with no failed login in the baseline: {silent}, smallest fitted multiplier {np.nanmin(own['mult'][:, 0]):.2f}"
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
for code, colour in zip(range(4), ("C0", "C2", "C1", "C3")):
    axes[0].plot(np.arange(24), np.exp(own["profile"][code * 48 : code * 48 + 24]), color=colour, label=KIND_NAMES[code])
axes[0].set(
    yscale="log",
    xlabel="Hour of a weekday",
    ylabel="Expected MB sent out",
    title="What each kind of machine is expected to do",
    xticks=range(0, 24, 4),
)
axes[0].legend(fontsize=8, ncol=2)
d = act[(act.host == ex.host) & (act.hour >= ex.start - 60) & (act.hour <= ex.start + 20)]
axes[1].plot(d.hour - ex.start, deviations(own, d)[:, 0], color="C0")
axes[1].axvspan(0, ex.end - ex.start + 1, color="C1", alpha=0.15, lw=0)
axes[1].axhline(0, color=INK, lw=0.6)
axes[1].set(
    xlabel="Hours from the start of the incident (shaded)",
    ylabel="Deviation from its own normal (scale units)",
    title=f"The same laptop as in section 1 ({hosts.name[ex.host]})",
)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** The fit recovers what the simulator planted: each machine's level (correlation 0.999), its noise
# > (0.97) and its two rates (0.91 and 0.99). The deviations come out centred, on one scale for all three metrics.
# >
# > The printout also shows why the first version failed. On failed logins the per-machine median takes two
# > values across 102 machines, and the MAD is zero for 97 of them. Neither can tell one machine from another.
# > The Poisson multiplier can, and the Gamma prior keeps the lowest one at 0.21, not at zero.

# %% [markdown]
# ### Machines with no history
#
# Ten laptops arrive during the monitored fortnight. Three policies are possible.
#
# 1. **Wait** until a machine has a week of history. For that week it is not monitored at all, and a freshly
#    deployed machine is a favourite target.
# 2. **Use what there is**: the machine's own level, scale and rates from the hours seen so far. With six hours
#    of history all of them are badly estimated. An underestimated scale turns ordinary hours into alarms, and a
#    machine that has not yet had a failed login has an estimated rate of zero, so its first one is impossible.
# 3. **Shrink.** Start from the typical machine of the kind and move towards the machine's own values as hours
#    accumulate. For the counts this is the Gamma prior above, unchanged: $\hat\lambda_h(n) = (a + \sum x) / (a +
#    \sum \rho)$ over the $n$ hours seen. For the volume:
#
# $$\hat a_h(n) = \frac{n}{n + n_0^{a}}\;\tilde a_h(n), \qquad \log \hat\sigma_h(n) = \frac{n}{n + n_0^{\sigma}}\,\log \tilde\sigma_h(n) + \frac{n_0^{\sigma}}{n + n_0^{\sigma}}\,\log \sigma_k$$
#
# This is the empirical-Bayes posterior mean when machines of a kind differ with variance $\tau^2$ and an
# estimate from $n$ hours has sampling variance $c / n$: then $n_0 = c / \tau^2$. Neither constant is assumed.
# `learn_shrinkage` measures both on the established machines: $\tau^2$ from how much they differ, and $c$ by
# re-estimating each machine from random short windows of the second week and comparing with its first-week value.


# %%
def short_estimate(r: np.ndarray, prior_scale: float) -> tuple[float, float]:
    """Volume level and scale from a short history; a scale of zero (one or two hours) carries no information."""
    level, scale = huber(r)
    return level, (scale if scale > 0 else prior_scale)


def learn_shrinkage(
    model: dict, frame: pd.DataFrame, windows=(3, 6, 12, 24, 48, 96), draws: int = 4, seed: int = 0
) -> dict:
    """n0 for the volume level and scale, and the error of raw and shrunk short-history estimates on fresh windows."""
    rng = np.random.default_rng(seed)
    resid = log_volume(frame) - model["profile"][cell_of(frame)]
    kind = hosts.kind_code.to_numpy()
    by_host = pd.Series(frame.host.to_numpy()).groupby(frame.host.to_numpy()).indices
    seen = np.array(sorted(by_host))

    def sample(passes: int) -> np.ndarray:
        """Rows of (window, machine, level, log scale), each estimated from one random window."""
        out = []
        for n in windows:
            for h, idx in by_host.items():
                for _ in range(passes):
                    a = rng.integers(0, len(idx) - n + 1)
                    level, scale = short_estimate(resid[idx[a : a + n]], model["kind_scale"][kind[h]])
                    out.append((n, h, level, np.log(scale)))
        return np.array(out)

    s = sample(draws)
    n, h = s[:, 0], s[:, 1].astype(int)
    c_level = np.mean(n * (s[:, 2] - model["level"][h]) ** 2)  # the sampling variance of an n-hour estimate is c / n
    c_scale = np.mean(n * (s[:, 3] - np.log(model["scale"][h])) ** 2)
    tau_level = np.mean([np.var(model["level"][seen][kind[seen] == k]) for k in range(len(KINDS))])
    tau_scale = np.mean([np.var(np.log(model["scale"][seen][kind[seen] == k])) for k in range(len(KINDS))])
    n0_level, n0_scale = c_level / tau_level, c_scale / tau_scale
    t = sample(2)  # fresh windows to measure the error
    n, h = t[:, 0], t[:, 1].astype(int)
    w_level, w_scale = n / (n + n0_level), n / (n + n0_scale)
    err = pd.DataFrame(
        {
            "hours": n.astype(int),
            "level_raw": (t[:, 2] - model["level"][h]) ** 2,
            "level_shrunk": (w_level * t[:, 2] - model["level"][h]) ** 2,
            "scale_raw": (t[:, 3] - np.log(model["scale"][h])) ** 2,
            "scale_shrunk": (
                w_scale * t[:, 3] + (1 - w_scale) * np.log(model["kind_scale"][kind[h]]) - np.log(model["scale"][h])
            )
            ** 2,
        }
    )
    return dict(level=float(n0_level), scale=float(n0_scale), curve=np.sqrt(err.groupby("hours").mean()))


def online_deviations(model: dict, frame: pd.DataFrame, shrink: dict | None = None, min_hours: int = 24) -> np.ndarray:
    """Deviations for new machines, hour by hour: the estimate at hour t uses only the hours before t.

    Without `shrink` the machine is not scored until it has `min_hours` of history. With it, scoring starts at hour 0.
    """
    z = np.full((len(frame), 3), np.nan)
    host, cell = frame.host.to_numpy(), cell_of(frame)
    y, x, rate = log_volume(frame) - model["profile"][cell], frame[COUNTS].to_numpy(float), model["rate"][cell]
    for h in hosts.host[hosts.new]:
        rows = np.flatnonzero(host == h)
        prior = model["kind_scale"][hosts.kind_code[h]]
        start = 0 if shrink else min_hours
        if len(rows) <= start:
            continue
        seen_x = np.vstack([np.zeros(2), np.cumsum(x[rows], axis=0)[:-1]])  # counts and expected counts before each hour
        seen_rate = np.vstack([np.zeros(2), np.cumsum(rate[rows], axis=0)[:-1]])
        mult = (model["prior"] + seen_x) / (model["prior"] + seen_rate) if shrink else seen_x / np.maximum(seen_rate, 1e-9)
        z[rows[start:], 1:] = quantile_residual(x[rows], mult * rate[rows])[start:]
        for t in range(start, len(rows)):
            level, scale = short_estimate(y[rows[:t]], prior) if t else (0.0, prior)
            if shrink:
                level *= t / (t + shrink["level"])
                w = t / (t + shrink["scale"])
                scale = float(np.exp(w * np.log(scale) + (1 - w) * np.log(prior)))
            z[rows[t], 0] = (y[rows[t]] - level) / max(scale, 0.25 * prior)
    return z


week1 = fit_own(fit_week)  # the model that will be calibrated on week 2
shrink = learn_shrinkage(week1, cal_week)
print(
    f"hours of history worth as much as the prior, volume: level {shrink['level']:.1f}, scale {shrink['scale']:.1f} | counts, in expected events: failed logins {week1['prior'][0]:.1f}, machines contacted {week1['prior'][1]:.1f}"
)
print("\nerror of a short-history estimate for data sent out (RMSE, log units), measured on fresh windows:")
print(shrink["curve"].to_string())

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
for ax, key, title in zip(axes, ("level", "scale"), ("Machine's level", "Machine's noise scale (log)")):
    ax.plot(shrink["curve"].index, shrink["curve"][f"{key}_raw"], "o-", color="C5", label="own hours only")
    ax.plot(shrink["curve"].index, shrink["curve"][f"{key}_shrunk"], "o-", color="C0", label="shrunk towards the kind")
    ax.set(
        xscale="log",
        xlabel="Hours of history",
        ylabel="RMSE against the full-week estimate",
        title=title,
        xticks=list(shrink["curve"].index),
        xticklabels=list(shrink["curve"].index),
    )
    ax.legend(fontsize=8.5)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** A machine's level is learned almost at once: the prior is worth about one hour of data. Its noise
# > scale is not: the prior is worth 42 hours. From three hours of history the machine's own scale is wrong by
# > 1.6 log units on average, a factor of five, against 0.24 with shrinkage. "Wait a day" is about right for the
# > scale and unnecessary for the level. Shrinkage handles both without anyone choosing a waiting time.

# %% [markdown]
# ## 5 · From a deviation to a probability
#
# A deviation of 4.2 on failed logins and one of 3.8 on data volume: which is the more surprising? To rank
# across metrics and kinds of machine, and to say how many false tickets a threshold will cost, deviations have
# to become probabilities. The textbook conversion is the normal tail, $\Pr(Z > 4) = 3 \times 10^{-5}$. It is
# wrong here for two reasons: harmless bursts make the tail of the volume metric far heavier than normal, and
# the parameters were fitted on the same data the deviations are computed from.
#
# Two changes fix this.
#
# - **Split calibration.** Fit the model on week 1. Compute deviations on week 2, which the model has not seen.
#   The probability of a deviation is then read off from where it falls among those out-of-sample deviations
#   (this is a split-conformal p-value). The model that is deployed afterwards is the fit on both weeks. Its
#   parameters are better estimated than those the tails were measured with, which errs on the safe side.
# - **A model for the far tail.** With $n$ calibration points the smallest p-value that can be read off is
#   $1/n$, and a daily budget of eight tickets among 2,700 machine-hours lives below it. Extreme-value theory
#   (Pickands, Balkema and de Haan) says the excess over a high threshold $u$ is approximately generalised
#   Pareto, whatever the parent distribution:
#
# $$\Pr(Z > z) = \Pr(Z > u)\,\Bigl(1 + \xi\,\frac{z - u}{\beta}\Bigr)^{-1/\xi}, \qquad z > u$$
#
# The threshold $u$ is the 98th percentile of the calibration deviations; $\xi$ and $\beta$ are fitted by maximum
# likelihood to the excesses. A fitted $\xi < 0$ implies a hard upper limit that a few hundred points cannot
# establish, so the tail falls back to exponential ($\xi = 0$).


# %%
def fit_tail(z: np.ndarray, q: float = 0.98) -> dict:
    """Empirical distribution below the q-th percentile, generalised Pareto above it."""
    z = np.sort(z[np.isfinite(z)])
    u = float(np.quantile(z, q))
    excess = z[z > u] - u
    shape, _, scale = stats.genpareto.fit(excess, floc=0)
    if shape < 0:  # a bounded tail is not credible from this many points
        shape, scale = 0.0, float(excess.mean())
    return dict(sorted=z, u=u, p_u=len(excess) / len(z), shape=float(shape), scale=float(scale))


def tail_p(tail: dict, z: np.ndarray) -> np.ndarray:
    """Pr(Z >= z) for a clean machine-hour. NaN deviations (machine not yet scored) carry no evidence: p = 1."""
    z = np.asarray(z, float)
    empirical = 1 - np.searchsorted(tail["sorted"], z, side="left") / len(tail["sorted"])
    pareto = tail["p_u"] * stats.genpareto.sf(np.maximum(z - tail["u"], 0), tail["shape"], scale=tail["scale"])
    p = np.where(z > tail["u"], pareto, np.maximum(empirical, tail["p_u"]))
    return np.where(np.isfinite(z), np.clip(p, 1e-15, 1.0), 1.0)


def fit_tails(z: np.ndarray, kind_code: np.ndarray) -> list[list[dict]]:
    """One tail per (office / infrastructure, metric): deviations are pooled within the group."""
    group = GROUP_OF_KIND[kind_code]
    return [[fit_tail(z[group == g, m]) for m in range(z.shape[1])] for g in (0, 1)]


def p_values(tails: list[list[dict]], z: np.ndarray, kind_code: np.ndarray) -> np.ndarray:
    group, p = GROUP_OF_KIND[kind_code], np.ones(z.shape)
    for g in (0, 1):
        for m in range(z.shape[1]):
            p[group == g, m] = tail_p(tails[g][m], z[group == g, m])
    return p


z_cal = deviations(week1, cal_week)  # week-1 model on week 2: out of sample
tails = fit_tails(z_cal, cal_week.kind_code.to_numpy())
z_live = deviations(own, live)  # the deployed two-week model, established machines; new ones are added in section 7
established = np.isfinite(z_live).all(axis=1)
P_live = p_values(tails, z_live, live.kind_code.to_numpy())
# the textbook alternative, for comparison: a normal tail, on the plain deviations and on this section's
plain = fit_plain(base, transform(base))
z_plain, z_robust = plain_deviations(plain, live, transform(live)), z_live
quiet = clean & established
rows = []
for alpha in (1e-2, 1e-3, 1e-4):
    rows.append(
        {
            "nominal false-alarm rate": alpha,
            "normal tail, mean and SD": float((stats.norm.sf(z_plain[quiet]) <= alpha).mean()),
            "normal tail, own-normal model": float((stats.norm.sf(z_robust[quiet]) <= alpha).mean()),
            "split calibration + Pareto tail": float((P_live[quiet] <= alpha).mean()),
            "expected count": alpha * quiet.sum() * 3,
            "observed count (calibrated)": int((P_live[quiet] <= alpha).sum()),
        }
    )
calibration = pd.DataFrame(rows).set_index("nominal false-alarm rate")
pd.set_option("display.float_format", "{:,.5f}".format)
print(f"realised false-alarm rate on {quiet.sum():,} clean machine-hours x 3 metrics in the monitored fortnight")
print(calibration.to_string())
by_metric = pd.DataFrame(
    {NICE[METRICS[m]]: [float((P_live[quiet, m] <= a).mean()) for a in (1e-2, 1e-3)] for m in range(3)},
    index=["nominal 0.01", "nominal 0.001"],
)
print("\ncalibrated method, by metric:")
print(by_metric.to_string())
pd.set_option("display.float_format", "{:,.3f}".format)
print(
    "\nfitted tails (shape xi, scale beta): "
    + " | ".join(
        f"{'office' if g == 0 else 'infra'} {NICE[METRICS[m]]}: {tails[g][m]['shape']:.2f}, {tails[g][m]['scale']:.2f}"
        for g in (0, 1)
        for m in range(3)
    )
)

# %%
fig, ax = plt.subplots(figsize=(7.4, 3.8))
grid = np.logspace(-5, -1, 25)
for z, label, colour, conv in (
    (z_plain, "normal tail, mean and SD", "C5", stats.norm.sf),
    (z_robust, "normal tail, own-normal model", "C1", stats.norm.sf),
    (None, "split calibration + Pareto tail", "C0", None),
):
    p = P_live[quiet] if z is None else conv(z[quiet])
    ax.plot(grid, [(p <= a).mean() for a in grid], color=colour, label=label)
ax.plot(grid, grid, color=INK, lw=0.8, ls=":", label="what was promised")
ax.set(
    xscale="log",
    yscale="log",
    xlabel="False-alarm rate the threshold was set for",
    ylabel="False-alarm rate that happened",
    title="Does a 1-in-10,000 threshold fire 1 time in 10,000?",
)
ax.legend(fontsize=8.5)
plt.show()

# %% [markdown]
# > **Insight.** A threshold set to fire once in 10,000 clean machine-hours fires 76 times in 10,000 with means,
# > standard deviations and a normal tail. With this notebook's model and a normal tail it still fires 13 times.
# > With split calibration and a Pareto tail it fires 0.6 times (6 observed, 10 expected).
# >
# > The network produces about 8,000 metric-hours a day. At that volume the first figure is 60 false alarms a day
# > and the last is fewer than one. The detector is the same in all three. Only the conversion from deviation to
# > probability differs.
# >
# > The calibration is not perfect metric by metric: at a nominal 0.001 the volume metric runs at 0.002 and
# > failed logins well below. One tail is shared by all office machines, and they are not identical.

# %% [markdown]
# ## 6 · Changes that last
#
# Scoring each hour on its own has two blind spots, and they are opposite.
#
# **One unusual hour is cheap.** Harmless bursts produce a dozen of them a day. Incidents driven by a person
# last longer than an hour. The statistic for that is the smaller of two consecutive deviations:
#
# $$R_t = \min(z_{t-1},\, z_t)$$
#
# A burst followed by an ordinary hour gives an ordinary $R_t$. Two high hours in a row give a high one, and
# among clean hours that is far rarer than one high hour.
#
# **A small change is invisible in any single hour.** A machine sending 60% more than usual is about one scale
# unit above its normal. Ninety-six such hours in a row are not ordinary. The cumulative sum (CUSUM, Page
# 1954) accumulates the evidence:
#
# $$S_t = \max\bigl(0,\; S_{t-1} + \min(z_t, 3) - k\bigr)$$
#
# - $k$ is the allowance. The textbook value is half the shift worth detecting, here $k = 0.5$ for a shift of
#   one scale unit. That value assumes the machine's level is known. Here it is estimated from two weeks, and a
#   statistic that adds up every hour also adds up every estimation error: a level that is 0.1 scale units too
#   low is a permanent drift of 0.1 an hour. The table after the code measures what $k$ costs and buys.
# - Each hour's contribution is capped at 3, so one harmless burst cannot fire the chart alone.
#
# Both statistics become probabilities exactly as in section 5: their own distribution on the calibration week,
# with a Pareto tail. A machine-hour then has three p-values per metric: this hour, two hours in a row, and the
# accumulated past. They are combined with Bonferroni corrections (3 metrics, then the number of channels),
# which is conservative and needs no assumption about how the channels depend on each other.


# %%
def pair_by_host(z: np.ndarray, host: np.ndarray) -> np.ndarray:
    """The smaller of this hour's and the previous hour's deviation, per machine. NaN in a machine's first hour."""
    out = np.full(z.shape, np.nan)
    for idx in pd.Series(host).groupby(host).indices.values():
        out[idx[1:]] = np.minimum(z[idx[1:]], z[idx[:-1]])
    return out


K_SLOW = 0.75  # the allowance; chosen from the table below


def cusum_by_host(z: np.ndarray, host: np.ndarray, k: float = K_SLOW, cap: float = 3.0, with_run: bool = False):
    """Upper CUSUM of each column of z, restarted at zero for every machine. Rows must be in time order per machine.

    With `with_run`, also the number of consecutive hours the sum has been above zero: the hours of evidence behind it.
    """
    out, run = np.zeros(z.shape), np.zeros(z.shape, int)
    step = np.minimum(np.nan_to_num(z), cap) - k
    for idx in pd.Series(host).groupby(host).indices.values():
        s, r = np.zeros(z.shape[1]), np.zeros(z.shape[1], int)
        for i in idx:
            s = np.maximum(0.0, s + step[i])
            r = np.where(s > 0, r + 1, 0)
            out[i], run[i] = s, r
    return (out, run) if with_run else out


def combine(*channels: np.ndarray) -> np.ndarray:
    """One p-value per machine-hour: Bonferroni over the metrics within a channel, then over the channels."""
    per_channel = [np.minimum(1.0, p.shape[1] * p.min(axis=1)) for p in channels]
    return np.minimum(1.0, len(per_channel) * np.min(per_channel, axis=0))


cal_host, cal_kind = cal_week.host.to_numpy(), cal_week.kind_code.to_numpy()
TAILS = {
    "hour": tails,
    "pair": fit_tails(pair_by_host(z_cal, cal_host), cal_kind),
    "slow": fit_tails(cusum_by_host(z_cal, cal_host), cal_kind),
}
R_live, C_live = pair_by_host(z_live, live.host.to_numpy()), cusum_by_host(z_live, live.host.to_numpy())
PR_live = p_values(TAILS["pair"], R_live, live.kind_code.to_numpy())
PC_live = p_values(TAILS["slow"], np.where(np.isfinite(z_live), C_live, np.nan), live.kind_code.to_numpy())
bursts = (live.burst & clean & established).to_numpy()
loud_hours = (live.event.isin(EV.event[(EV.type == "Loud exfiltration") & ~EV.new_host])).to_numpy()
print("median p-value of the data-volume metric, by channel:")
print(
    pd.DataFrame(
        {
            "harmless burst hours": [np.median(P_live[bursts, 0]), np.median(PR_live[bursts, 0])],
            "loud exfiltration, second and third hours": [
                np.median(P_live[loud_hours, 0][1::3].tolist() + P_live[loud_hours, 0][2::3].tolist()),
                np.median(PR_live[loud_hours, 0][1::3].tolist() + PR_live[loud_hours, 0][2::3].tolist()),
            ],
        },
        index=["this hour", "two hours in a row"],
    ).to_string(float_format=lambda v: f"{v:.1e}")
)
slow = EV[EV.type == "Slow exfiltration"].iloc[0]
d = live[(live.host == slow.host) & (live.hour >= slow.start - 48) & (live.hour <= slow.end + 24)]
fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.0), sharex=True)
axes[0].plot(d.hour - slow.start, z_live[d.index, 0], color="C0", lw=1.2)
axes[0].axhline(tails[0][0]["u"], color=INK, lw=0.8, ls=":")
axes[0].text(-47, tails[0][0]["u"] + 0.25, "98th percentile of a clean hour", fontsize=8.5)
axes[0].set(ylabel="Hourly deviation", title=f"{hosts.name[slow.host]}: sending 60% more than usual for four days")
axes[1].plot(d.hour - slow.start, C_live[d.index, 0], color="C1")
axes[1].axhline(TAILS["slow"][0][0]["u"], color=INK, lw=0.8, ls=":")
axes[1].set(xlabel="Hours from the start of the incident (shaded)", ylabel="CUSUM of the same deviations")
for ax in axes:
    ax.axvspan(0, slow.end - slow.start + 1, color="C1", alpha=0.12, lw=0)
plt.tight_layout()
plt.show()
slow_hours = (live.event.isin(EV.event[EV.type == "Slow exfiltration"])).to_numpy()
print(
    f"inside the six slow incidents: median hourly deviation {np.median(z_live[slow_hours, 0]):.2f} | hours above the 98th percentile {np.mean(z_live[slow_hours, 0] > tails[0][0]['u']):.0%} | median hourly p-value {np.median(P_live[slow_hours, 0]):.2f}"
)

# %%
never_attacked = (
    ev_id[live.host.to_numpy()] < 0
) & established  # machines with no incident at all: nothing for a CUSUM to remember
rows = []
for k in (0.5, 0.75, 1.0):
    t_k = fit_tails(cusum_by_host(z_cal, cal_host, k=k), cal_kind)
    p_k = p_values(t_k, cusum_by_host(z_live, live.host.to_numpy(), k=k), live.kind_code.to_numpy())
    cross = [np.flatnonzero(p_k[(live.event == e).to_numpy(), 0] < 1e-4) for e in EV.event[EV.type == "Slow exfiltration"]]
    rows.append(
        {
            "allowance k": k,
            "false-alarm rate at a nominal 0.001": float((p_k[never_attacked] <= 1e-3).mean()),
            "false-alarm rate at a nominal 0.0001": float((p_k[never_attacked] <= 1e-4).mean()),
            "slow incidents that reach 1 in 10,000": sum(len(c) > 0 for c in cross),
            "hours to reach it, median": (
                float(np.median([c[0] for c in cross if len(c)])) if any(len(c) for c in cross) else float("nan")
            ),
            "hours to reach it, slowest": (
                float(max(c[0] for c in cross if len(c))) if any(len(c) for c in cross) else float("nan")
            ),
        }
    )
allowance = pd.DataFrame(rows).set_index("allowance k")
print(
    f"the CUSUM channel on {never_attacked.sum():,} machine-hours of machines that were never attacked, and on the six slow incidents:"
)
print(allowance.to_string(float_format=lambda v: f"{v:.5f}" if v < 0.1 else f"{v:.0f}"))

# %% [markdown]
# > **Insight.** The two channels see what a single hour cannot.
# >
# > - **Two hours in a row.** A harmless burst has a median p-value of 0.001 in its own hour and 0.3 on the
# >   two-hour statistic: it disappears. The second and third hours of a loud exfiltration go the other way, from
# >   0.0005 to 0.00000002. Hour by hour the two were indistinguishable.
# > - **CUSUM.** Inside the slow incidents the median hourly deviation is 1.1 and the median hourly p-value is
# >   0.14. The CUSUM reaches 1 in 10,000 in a median of 12 hours.
# > - **The allowance.** With $k = 1$ the chart is the best calibrated and loses one of the six slow incidents.
# >   With $k = 0.75$ all six are reached and the false-alarm rate is 1.2 per thousand at a nominal 1. In the far
# >   tail the channel stays optimistic, 3 in 10,000 at a nominal 1: machines whose level is slightly
# >   underestimated own that tail, and a pooled calibration averages them with the rest.

# %% [markdown]
# ## 7 · New machines, scored
#
# The policies of section 4 on the ten laptops that arrived mid-fortnight, plus the tempting fourth: use the
# machine's own numbers from its third hour. Two of the ten were attacked between 12 and 48 hours after
# deployment.


# %%
def full_scores(
    model: dict, shrink_new: dict | None, min_hours: int, channels: tuple[str, ...] = ("hour", "pair", "slow")
) -> dict:
    """Deviations, p-values and the combined score for every monitored machine-hour, new machines included."""
    z = deviations(model, live)
    new_rows = ~np.isfinite(z).all(axis=1)
    z[new_rows] = online_deviations(model, live, shrink_new, min_hours)[new_rows]
    scored = np.isfinite(z).all(axis=1)
    host, kind = live.host.to_numpy(), live.kind_code.to_numpy()
    S, run = cusum_by_host(z, host, with_run=True)
    stat = {"hour": z, "pair": pair_by_host(z, host), "slow": np.where(scored[:, None], S, np.nan)}
    P = {c: p_values(TAILS[c], stat[c], kind) for c in channels}
    p = combine(*P.values())
    # which channel and metric produced the score, and how many earlier hours went into it
    winner = np.array(channels)[np.argmin([P[c].min(axis=1) for c in channels], axis=0)]
    slow_back = np.maximum(run[np.arange(len(z)), P["slow"].argmin(axis=1)] - 1, 0) if "slow" in channels else 0
    back = np.where(winner == "slow", slow_back, np.where(winner == "pair", 1, 0))
    return dict(z=z, P=P, p=p, scored=scored, score=np.where(scored, -np.log10(p), -np.inf), channel=winner, back=back)


policies = {
    "Wait for a week of history": full_scores(own, None, 168),
    "Own hours only, after the first day": full_scores(own, None, 24),
    "Own hours only, from the third hour": full_scores(own, None, 3),
    "Shrunk towards the kind, from the first hour": full_scores(own, shrink, 0),
}
is_new = hosts.new.to_numpy()[live.host.to_numpy()]
age = live.hour.to_numpy() - hosts.joined.to_numpy()[live.host.to_numpy()]
new_events = EV[EV.new_host]
rows = []
for name, s in policies.items():
    t = open_tickets(candidates(s["score"], s["back"]))
    hour_p = np.minimum(1.0, 3 * s["P"]["hour"].min(axis=1))
    q = is_new & clean & s["scored"]
    early = q & (age < 48)
    rows.append(
        {
            "policy": name,
            "new machine-hours monitored": float((is_new & s["scored"]).sum() / is_new.sum()),
            "incidents on new machines found": int(new_events.event.isin(t.event).sum()),
            "false-alarm rate in the first 48 hours (nominal 0.01)": (
                float((hour_p[early] <= 1e-2).mean()) if early.any() else float("nan")
            ),
            "false-alarm rate, all hours (nominal 0.01)": float((hour_p[q] <= 1e-2).mean()) if q.any() else float("nan"),
            "false tickets on new machines": int(((t.event < 0) & hosts.new.to_numpy()[t.host.to_numpy()]).sum()),
        }
    )
cold = pd.DataFrame(rows).set_index("policy")
print(f"{int(is_new.sum()):,} machine-hours on new machines, {len(new_events)} incidents on them")
print(cold.to_string())

# %% [markdown]
# > **Insight.** Waiting for a week of history leaves 70% of the new machines' hours unmonitored and misses both
# > incidents. Scoring from the third hour on the machine's own numbers finds both, with a false-alarm rate of
# > 3.8% at a nominal 1% in the first 48 hours and six false tickets. Shrinkage finds both at 0.4% and three
# > false tickets.
# >
# > Two incidents are an anecdote. The false-alarm rates rest on 2,413 machine-hours, and the error curves of
# > section 4 on thousands of windows.

# %% [markdown]
# ## 8 · The ladder: what each ingredient bought
#
# Every method gets the same budget of eight tickets a day and is scored on incidents found. Each rung adds one
# ingredient to the rung above it, so the difference between two rows is the value of that ingredient on this
# network. Two Isolation Forests stand beside the ladder: on raw numbers (section 3), and on each machine's own
# deviations, which asks whether a multivariate model adds anything once the deviations exist.


# %%
def ladder_score(model: dict, values_fn) -> np.ndarray:
    """Largest deviation across the three metrics, with means and SDs; new machines after their first day."""
    z = plain_deviations(model, live, values_fn(live))
    return np.where(np.isfinite(z).all(axis=1), np.nanmax(z, axis=1), -np.inf)


SCORES["Each machine: mean and SD, raw units"] = ladder_score(fit_plain(base, raw(base), use_profile=False), raw)
SCORES["+ log and square-root scales"] = ladder_score(fit_plain(base, transform(base), use_profile=False), transform)
SCORES["+ profile by kind and hour of the week"] = ladder_score(plain, transform)
z_own = z_robust.copy()
z_own[~established] = online_deviations(own, live, None, 24)[~established]
SCORES["+ robust volume, Poisson counts"] = np.where(np.isfinite(z_own).all(axis=1), np.nanmax(z_own, axis=1), -np.inf)
FULL = {
    "+ calibrated tail probabilities": full_scores(own, None, 24, ("hour",)),
    "+ two hours in a row": full_scores(own, None, 24, ("hour", "pair")),
    "+ CUSUM for slow changes": policies["Own hours only, after the first day"],
    "+ shrinkage for new machines": policies["Shrunk towards the kind, from the first hour"],
}
SCORES.update({name: s["score"] for name, s in FULL.items()})
z_if = np.where(np.isfinite(z_robust), z_robust, 0.0)
forest_dev = (
    -IsolationForest(n_estimators=200, random_state=0).fit(np.clip(z_base, -3, 12)).score_samples(np.clip(z_if, -3, 12))
)
SCORES["Isolation Forest on each machine's deviations"] = np.where(established, forest_dev, -np.inf)
LADDER = [
    "One fixed limit for every machine",
    "Each machine: mean and SD, raw units",
    "+ log and square-root scales",
    "+ profile by kind and hour of the week",
    "+ robust volume, Poisson counts",
    "+ calibrated tail probabilities",
    "+ two hours in a row",
    "+ CUSUM for slow changes",
    "+ shrinkage for new machines",
]
BESIDE = ["Isolation Forest on the raw numbers", "Isolation Forest on each machine's deviations"]
CANDS = {name: candidates(SCORES[name], FULL[name]["back"] if name in FULL else None) for name in LADDER + BESIDE}
RESULTS = {name: evaluate(CANDS[name]) for name in CANDS}
TYPES = ["Loud exfiltration", "Slow exfiltration", "Network scan", "Password guessing"]
ladder = pd.DataFrame(
    {
        name: {
            "incidents found": r["found"],
            **{t: r["by_type"][t] for t in TYPES},
            "tickets that are real": r["real"],
            "false tickets that are bursts": r["false_bursts"],
            "hours to find a slow exfiltration": r["delay"].get("Slow exfiltration", float("nan")),
        }
        for name, r in RESULTS.items()
    }
).T


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    centre, half = (k + z**2 / 2) / (n + z**2), z * np.sqrt(k * (n - k) / n + z**2 / 4) / (n + z**2)
    return centre - half, centre + half


print(f"{BUDGET} tickets a day, {len(EV)} incidents")
print(ladder.to_string(float_format=lambda v: f"{v:.2f}"))
print(
    "\n95% intervals: "
    + " | ".join(
        f"{name.replace('+ ', '')}: {wilson(round(RESULTS[name]['found'] * len(EV)), len(EV))[0]:.0%} to {wilson(round(RESULTS[name]['found'] * len(EV)), len(EV))[1]:.0%}"
        for name in (LADDER[0], LADDER[3], LADDER[4], LADDER[-1])
    )
)
best = FULL["+ shrinkage for new machines"]
final = open_tickets(CANDS["+ shrinkage for new machines"])
by_channel = pd.crosstab(
    best["channel"][final.index],
    np.where(final.event >= 0, "real", np.where(final.burst, "false: harmless burst", "false: other")),
)
print("\nthe final rung's tickets, by the channel that produced the score:")
print(by_channel.to_string())

# %%
fig, ax = plt.subplots(figsize=(8.6, 4.6))
names = (LADDER + BESIDE)[::-1]
left = np.zeros(len(names))
counts = EV.type.value_counts()
for t, colour in zip(TYPES, ("C0", "C1", "C2", "C3")):
    width = np.array([RESULTS[n]["by_type"][t] * counts[t] for n in names])
    ax.barh(names, width, left=left, color=colour, label=t, height=0.62, edgecolor="none")
    left += width
ax.axvline(len(EV), color=INK, lw=0.8, ls=":")
ax.set(xlabel=f"Incidents found, of {len(EV)}", title=f"Same budget ({BUDGET} tickets a day), one ingredient at a time")
ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.4, -0.3))
ax.tick_params(axis="y", labelsize=8.5)
plt.show()

# %% [markdown]
# > **Insight.** Reading the ladder from the top:
# >
# > - **A mean and SD per machine, in raw units: 34%.** It finds 7 of 10 loud exfiltrations, because 80 MB is
# >   enormous next to a laptop's own spread. It finds no scan and no slow incident.
# > - **Logs and square roots alone make it worse: 16%.** On the log scale the largest thing in an office
# >   machine's data is the difference between day and night, and the standard deviation absorbs it. The
# >   transformation pays only together with the profile (31%).
# > - **The right model for each metric: 31% to 59%.** The largest single step. Scans found go from 1 in 8 to 5.
# > - **Calibrated tails: 66%.** Nothing about any deviation changed. They became comparable across metrics and
# >   kinds of machine.
# > - **Two hours in a row: 78%. CUSUM: 88%,** with all six slow incidents, ticketed a median of 20 hours after
# >   they began. **Shrinkage: 91%,** one more incident, on a new machine.
# > - **Isolation Forest on the deviations: 31%.** Once the deviations exist, a multivariate model on top of them
# >   loses to taking the largest. It has no notion of time and its score is not a probability.
# >
# > The channel table is the sharpest result. Single unusual hours, the alert every monitoring tool ships with,
# > produced 41 tickets, of which one was real and 32 were harmless bursts. Two hours in a row produced 40
# > tickets and 20 incidents.
# >
# > With 32 incidents one incident is three points, and the interval on the final 91% runs from 76% to 97%. The
# > large steps are far outside that noise. The order of neighbouring rungs that differ by one or two incidents
# > is not.

# %% [markdown]
# ### A baseline that is not clean
#
# Four of the eight machines that scan the network in the monitored fortnight had already scanned for 12 hours
# inside the baseline. The table isolates what that does to each estimator, machine by machine: the scale and
# the level computed on all baseline hours against the same machine's untouched hours, and the size of the
# later scan as each estimator sees it.

# %%
dirty = events[events.type == "Network scan, before monitoring"]
T_base, cell_base = transform(base), cell_of(base)
rows = []
for e in dirty.itertuples():
    b = (base.host == e.host).to_numpy()
    untouched = (base.event[b] < 0).to_numpy()
    resid = (T_base - plain["profile"][cell_base])[b, 2]
    x, rho, a = base.destinations.to_numpy()[b], own["rate"][cell_base[b], 1], own["prior"][1]
    clean_rate = (a + x[untouched].sum()) / (a + rho[untouched].sum())
    live_scan = (live.event == ev_id[e.host]).to_numpy()
    rows.append(
        {
            "machine": hosts.name[e.host],
            "SD: all hours / clean hours": resid.std() / resid[untouched].std(),
            "rate, plain average: all / clean": ((a + x.sum()) / (a + rho.sum())) / clean_rate,
            "rate, capped (this notebook): all / clean": own["mult"][e.host, 1] / clean_rate,
            "later scan, deviation: mean and SD": z_plain[live_scan, 2].max(),
            "later scan, deviation: this notebook": z_robust[live_scan, 2].max(),
        }
    )
masking = pd.DataFrame(rows).set_index("machine")
masking.loc["average"] = masking.mean()
print("'machines contacted' on the four machines whose baseline contains 12 hours of scanning:")
print(masking.T.to_string(float_format=lambda v: f"{v:.2f}"))

# %% [markdown]
# > **Insight.** Twelve hours of scanning in a two-week baseline inflate the machine's standard deviation by 28%
# > and a plain average of its rate by 11%. With capping the rate moves 4%. The later scan measures 3.4 standard
# > deviations with means and SDs and 5.5 on this notebook's scale. Most of that difference comes from using the
# > right likelihood for a count. The capping adds the rest.

# %% [markdown]
# ### How many tickets a day?
#
# The budget was fixed at eight to compare methods. It is a decision, and it has two versions.
#
# - **A fixed number a day.** Simple to staff. It also opens eight tickets on a day when nothing happened.
# - **A false-discovery rate.** Open every ticket the evidence supports and no others: Benjamini-Hochberg at
#   level $q$ on one p-value per machine-day (the smallest hourly p-value, times 24). Among the tickets opened,
#   the expected share of false ones is at most $q$. On a quiet day that is zero tickets.

# %%
SWEEP = [
    "One fixed limit for every machine",
    "Isolation Forest on the raw numbers",
    "+ robust volume, Poisson counts",
    "+ shrinkage for new machines",
]
sweep = []
for k in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30):
    row = {"tickets a day": k}
    for name in SWEEP:
        r = evaluate(CANDS[name], k)
        row[name] = r["found"]
        if name == SWEEP[-1]:
            row["tickets that are real"], row["false tickets a day"] = (
                r["real"],
                r["tickets"] * (1 - r["real"]) / live.day.nunique(),
            )
            row.update({f"found: {t}": r["by_type"][t] for t in TYPES})
    sweep.append(row)
sweep = pd.DataFrame(sweep).set_index("tickets a day")
print(sweep.iloc[:, :6].to_string(float_format=lambda v: f"{v:.2f}"))


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """Boolean mask of rejected hypotheses at false-discovery rate q."""
    order = np.argsort(p)
    passed = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    keep = np.zeros(len(p), bool)
    if passed.any():
        keep[order[: np.flatnonzero(passed).max() + 1]] = True
    return keep


host_day = CANDS["+ shrinkage for new machines"].copy()  # one row per machine-day: its most significant hour
host_day["p_day"] = np.minimum(1.0, 24 * 10**-host_day.score)
fdr = []
for q in (0.05, 0.1, 0.2, 0.4):
    found, out = set(), []
    for day, g in host_day.groupby("day"):  # as with the fixed budget, a found incident is closed
        g = g[~g.event.isin(found)]
        t = g[benjamini_hochberg(g.p_day.to_numpy(), q)]
        found |= set(t.event[t.event >= 0])
        out.append(t)
    t = pd.concat(out)
    per_day = t.groupby("day").size().reindex(sorted(live.day.unique()), fill_value=0)
    fdr.append(
        {
            "target false-discovery rate": q,
            "tickets a day (mean)": per_day.mean(),
            "busiest day": int(per_day.max()),
            "days with no ticket": int((per_day == 0).sum()),
            "realised share of false tickets": float((t.event < 0).mean()) if len(t) else float("nan"),
            "incidents found": float(EV.event.isin(t.event).mean()),
        }
    )
fdr = pd.DataFrame(fdr).set_index("target false-discovery rate")
print("\nBenjamini-Hochberg on machine-days:")
print(fdr.to_string(float_format=lambda v: f"{v:.2f}"))

# %%
fig, ax = plt.subplots(figsize=(7.6, 3.9))
for name, colour in zip(SWEEP, ("C5", "C3", "C1", "C0")):
    ax.plot(sweep.index, sweep[name] * 100, "o-", color=colour, label=name.replace("+ ", "ladder up to: "), ms=4)
ax.scatter(
    fdr["tickets a day (mean)"],
    fdr["incidents found"] * 100,
    marker="D",
    color=INK,
    zorder=5,
    s=28,
    label="false-discovery rate 5%, 10%, 20%, 40%",
)
ax.set(
    xscale="log",
    xlabel="Tickets a day",
    ylabel="Incidents found (%)",
    title="What the next analyst buys",
    xticks=[1, 2, 4, 8, 16, 30],
    xticklabels=[1, 2, 4, 8, 16, 30],
    ylim=(0, 105),
)
ax.legend(fontsize=8, loc="lower right")
plt.show()

# %% [markdown]
# > **Insight.** Four tickets a day find 88% of the incidents (28 of 32), and half of those tickets are real. The
# > next four tickets a day buy one more incident and four more false tickets a day. One ticket a day already
# > finds 41%, with 13 of 14 tickets real.
# >
# > Letting the evidence set the number works, with a caveat. At a 5% target, Benjamini-Hochberg opens 1.9
# > tickets a day, finds 72% of the incidents, and opens none on two of the fourteen days. The realised share of
# > false tickets is 12%, not 5%: three false tickets among 26 where one or two were promised. The guarantee
# > needs valid p-values, and section 6 showed that the CUSUM channel's are optimistic in the far tail.
# >
# > **Decision.**
# >
# > 1. **Replace fixed limits with each machine's own normal.** Profile by kind and hour of the week, a robust
# >    level for volume, a Poisson rate for counts. On this network that alone takes the same eight tickets from
# >    19% of incidents to 59%.
# > 2. **Stop opening tickets on one unusual hour.** Require two in a row or accumulated evidence. One of 41
# >    single-hour tickets was real.
# > 3. **Staff four tickets a day, not eight.** Or let a false-discovery rate set the number and expect about
# >    two a day, with the realised rate checked against the target every month.
# > 4. **Monitor new machines from their first hour,** with estimates shrunk towards their kind.
# > 5. **Treat the calibration table as the detector's health check.** If a 1-in-1,000 threshold stops firing 1
# >    time in 1,000 on machines with no incident, the baseline has moved and needs refitting.
# > 6. **Leave Isolation Forest out.** On raw numbers it reproduces the fixed limit. On deviations it loses to
# >    the largest deviation.

# %% [markdown]
# ## 9 · Tests


# %%
def test_c_factor_matches_the_harmonic_number_formula():
    harmonic = lambda n: sum(1 / i for i in range(1, n + 1))
    for n, tolerance in ((10, 0.04), (64, 0.01), (256, 0.01)):  # ln(n - 1) + gamma approximates the harmonic number
        assert float(c_factor(n)) == pytest.approx(2 * harmonic(n - 1) - 2 * (n - 1) / n, rel=tolerance)
    assert float(c_factor(1)) == 0 and float(c_factor(2)) == 1


def test_an_isolated_point_gets_a_short_path_and_a_high_score():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(500, 2)), [[9.0, 9.0]]])
    scores = iforest_score(iforest_fit(X, n_trees=100, seed=1), X)
    assert scores.argmax() == 500 and scores[500] > 0.7 and np.median(scores) < 0.5


def test_own_isolation_forest_ranks_like_scikit_learn():
    rng = np.random.default_rng(3)
    X = np.vstack([rng.normal(size=(2000, 3)), rng.normal(4, 2, size=(60, 3))])
    ours = iforest_score(iforest_fit(X, n_trees=200, seed=0), X)
    theirs = -IsolationForest(n_estimators=200, random_state=0).fit(X).score_samples(X)
    assert stats.spearmanr(ours, theirs).statistic > 0.93
    assert agreement > 0.9


def test_tree_paths_never_exceed_the_depth_limit_plus_the_leaf_adjustment():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(256, 3))
    tree = grow_tree(X, rng, 8)
    assert path_length(tree, X).max() <= 8 + float(c_factor(256)) and (tree[4][tree[0] < 0].sum() == 256)


def test_robust_scale_matches_sd_on_normal_data_and_ignores_outliers():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2.0, 20_000)
    assert float(robust_scale(x)) == pytest.approx(2.0, rel=0.03)
    assert float(robust_scale(np.r_[x, np.full(600, 500.0)])) == pytest.approx(2.0, rel=0.08)
    assert float(robust_scale(np.r_[np.zeros(90), np.ones(10)])) > 0


def test_huber_agrees_with_mean_and_sd_on_normal_data_and_resists_contamination():
    rng = np.random.default_rng(4)
    x = rng.normal(3.0, 2.0, 20_000)
    level, scale = huber(x)
    assert level == pytest.approx(x.mean(), abs=0.03) and scale == pytest.approx(2.0, rel=0.03)
    dirty_x = np.r_[x, np.full(1000, 60.0)]  # 5% gross outliers
    level, scale = huber(dirty_x)
    assert level == pytest.approx(3.0, abs=0.25) and scale == pytest.approx(2.0, rel=0.2) and dirty_x.std() > 6


def test_huber_solves_its_estimating_equation_and_handles_constant_data():
    x = np.random.default_rng(6).lognormal(0, 1, 500)
    level, _ = huber(x)
    assert abs(np.clip((x - level) / float(robust_scale(x)), -HUBER_C, HUBER_C).mean()) < 1e-6
    assert np.median(x) < level < x.mean()  # between the median and the mean on skewed data
    assert huber(np.full(20, 2.0)) == (2.0, 0.0)


def test_capped_poisson_estimate_is_consistent_and_resists_a_scan():
    rng = np.random.default_rng(8)
    mu = np.repeat([0.3, 2.0, 9.0], 30_000)
    c, e = capped(rng.poisson(mu).astype(float), mu)
    assert c.sum() / e.sum() == pytest.approx(1.0, abs=0.01)  # capped counts match their expectation under the truth
    x = rng.poisson(np.full(336, 1.0)).astype(float)
    x[100:112] += 11  # 12 hours of scanning
    naive, lam = x.mean(), 1.0
    for _ in range(6):
        c, e = capped(x, np.full(336, lam))
        lam *= c.sum() / e.sum()
    assert naive > 1.3 and abs(lam - 1) < 0.5 * (naive - 1)


def test_quantile_residuals_are_standard_normal_under_the_model():
    rng = np.random.default_rng(9)
    for mu, tolerance in ((0.3, 0.08), (2.0, 0.03), (30.0, 0.01)):  # mid-p residuals lean slightly positive for tiny rates
        z = quantile_residual(rng.poisson(mu, 200_000).astype(float), np.full(200_000, mu))
        assert abs(z.mean()) < tolerance, mu
    z = quantile_residual(rng.poisson(30.0, 200_000).astype(float), np.full(200_000, 30.0))
    assert z.std() == pytest.approx(1.0, abs=0.02)
    assert float(quantile_residual(np.array([40.0]), np.array([2.0]))[0]) == 12.0 and float(
        quantile_residual(np.array([0.0]), np.array([1e-12]))[0]
    ) == pytest.approx(0.0, abs=1e-6)


def test_baseline_recovers_the_planted_parameters():
    assert r_level > 0.98 and r_sigma > 0.9 and r_fails > 0.85 and r_dests > 0.95
    assert np.median(own["scale"][old]) == pytest.approx(hosts.sigma[old].median(), rel=0.05)
    assert np.abs(np.nanmean(z_base, axis=0)).max() < 0.1


def test_a_machine_with_no_failed_logins_keeps_a_positive_rate():
    assert np.nanmin(own["mult"]) > 0 and np.isfinite(z_robust[established]).all()


def test_profile_contains_the_nightly_backup():
    server_profile = np.exp(own["profile"][2 * 48 : 2 * 48 + 24])
    assert server_profile.argmax() == 2 and server_profile[2] / np.median(server_profile) > 4


def test_plain_fit_is_exact_for_additive_data_without_noise():
    frame = base[base.host < 6]
    values = np.column_stack([frame.host.to_numpy() * 0.5 + (frame.hour.to_numpy() % 24) * 0.1] * 3)
    m = fit_plain(frame, values)
    assert np.abs(values - m["profile"][cell_of(frame)] - m["offset"][frame.host.to_numpy()]).max() < 1e-9


def test_online_deviations_never_look_ahead():
    changed = live.copy()
    h = int(hosts.host[hosts.new].iloc[0])
    rows = np.flatnonzero(changed.host.to_numpy() == h)
    changed.loc[rows[60:], ["mb_out", "destinations"]] *= 50
    a, b = online_deviations(week1, live, shrink, 0)[rows[:60]], online_deviations(week1, changed, shrink, 0)[rows[:60]]
    assert np.allclose(a, b)
    z = plain_deviations(plain, live, transform(live))[rows]
    assert np.isnan(z[:24]).all() and np.isfinite(z[24:]).all()
    assert np.allclose(z[24:60], plain_deviations(plain, changed, transform(changed))[rows[24:60]])


def test_shrinkage_starts_at_the_prior_and_ends_at_the_data():
    h = int(hosts.host[hosts.new].iloc[0])
    rows = np.flatnonzero(live.host.to_numpy() == h)
    shrunk, own_hours = online_deviations(week1, live, shrink, 0)[rows], online_deviations(week1, live, None, 24)[rows]
    first = live.iloc[rows[:1]]
    assert shrunk[0, 0] == pytest.approx(
        (log_volume(first)[0] - week1["profile"][cell_of(first)[0]]) / week1["kind_scale"][0]
    )
    assert np.allclose(shrunk[0, 1:], quantile_residual(first[COUNTS].to_numpy(float), week1["rate"][cell_of(first)])[0])
    assert shrunk[-1, 0] == pytest.approx(own_hours[-1, 0], abs=0.35)


def test_unscored_hours_stay_unscored_and_never_become_tickets():
    s = policies["Wait for a week of history"]
    assert np.isneginf(s["score"][~s["scored"]]).all()
    t = open_tickets(candidates(s["score"]))
    assert (
        np.isfinite(t.score).all()
        and not (
            hosts.new.to_numpy()[t.host.to_numpy()] & (t.hour.to_numpy() - hosts.joined.to_numpy()[t.host.to_numpy()] < 168)
        ).any()
    )


def test_tail_p_is_monotone_continuous_and_right_for_a_known_heavy_tail():
    rng = np.random.default_rng(2)
    sample = stats.t.rvs(4, size=30_000, random_state=rng)
    tail = fit_tail(sample)
    grid = np.linspace(-3, 12, 400)
    p = tail_p(tail, grid)
    assert (np.diff(p) <= 1e-12).all() and (p > 0).all() and (p <= 1).all()
    assert tail_p(tail, tail["u"] + 1e-9) == pytest.approx(tail["p_u"], rel=0.05)
    truth_far = stats.t.sf(8.0, 4)
    assert truth_far / 3 < float(tail_p(tail, 8.0)) < truth_far * 3
    assert stats.norm.sf(8.0 / sample.std()) < truth_far / 100  # the normal tail is off by orders of magnitude
    assert float(tail_p(tail, np.nan)) == 1.0


def test_bounded_tail_falls_back_to_exponential():
    tail = fit_tail(np.random.default_rng(0).uniform(0, 1, 5000))
    assert tail["shape"] == 0.0 and float(tail_p(tail, 5.0)) > 0


def test_cusum_matches_a_hand_calculation_and_restarts_per_machine():
    z = np.array([[1.0], [1.0], [-2.0], [9.0], [0.2], [2.0]])
    out, run = cusum_by_host(z, np.array([0, 0, 0, 0, 1, 1]), k=0.5, cap=3.0, with_run=True)
    assert out[:, 0].tolist() == pytest.approx([0.5, 1.0, 0.0, 2.5, 0.0, 1.5])
    assert run[:, 0].tolist() == [1, 2, 0, 1, 0, 1]


def test_bonferroni_combination_is_bounded_and_monotone():
    p = np.array([[0.5, 0.01, 0.9], [1e-9, 1.0, 1.0]])
    assert combine(p).tolist() == pytest.approx([0.03, 3e-9])
    assert combine(p, np.ones_like(p)).tolist() == pytest.approx([0.06, 6e-9])
    assert combine(p, np.ones_like(p), np.ones_like(p)).tolist() == pytest.approx([0.09, 9e-9])
    assert combine(np.ones((1, 3)), np.ones((1, 3)))[0] == 1.0


def test_pair_statistic_needs_two_high_hours_in_a_row():
    z = np.array([[0.1], [6.0], [0.2], [4.0], [5.0], [7.0]])
    out = pair_by_host(z, np.array([0, 0, 0, 0, 0, 1]))
    assert np.isnan(out[0, 0]) and np.isnan(out[5, 0]) and out[1:5, 0].tolist() == pytest.approx([0.1, 0.2, 0.2, 4.0])


def test_a_perfect_score_finds_every_incident_and_the_budget_is_respected():
    assert oracle["found"] == 1.0
    for name, cands in CANDS.items():
        t = open_tickets(cands)
        assert t.groupby("day").size().max() <= BUDGET, name
        assert cands.groupby(["day", "host"]).size().max() == 1


def test_evidence_window_decides_whether_a_late_ticket_counts():
    e = EV[EV.end + 10 < END].iloc[0]
    after = ((live.host == e.host) & (live.hour == e.end + 10)).to_numpy()
    score = np.where(after, 9.0, 0.0)
    assert e.event not in set(candidates(score).event)  # a one-hour score ten hours after the end is a different event
    assert e.event in set(candidates(score, np.where(after, 20, 0)).event)  # a score built on the last 20 hours is not


def test_a_found_incident_takes_one_ticket_and_a_false_alarm_takes_one_every_day():
    e = EV[EV.type == "Slow exfiltration"].iloc[0]
    noisy = int(hosts.host[hosts.kind == "Server"].iloc[0])
    score = np.where(
        live.event.to_numpy() == e.event, 9.0, np.where((live.host.to_numpy() == noisy) & (ev_id[noisy] < 0), 8.0, 0.0)
    )
    t = open_tickets(candidates(score), 2)
    assert (t.event == e.event).sum() == 1 and ((t.host == noisy) & (t.event < 0)).sum() == live.day.nunique()


def test_a_ticket_on_the_right_machine_at_the_wrong_hour_does_not_count():
    e = EV.iloc[0]
    score = np.zeros(len(live))
    wrong = (live.host == e.host) & ((live.hour < e.start - 30) | (live.hour > e.end + 30))
    score[np.flatnonzero(wrong.to_numpy())] = 5.0
    assert e.event not in set(candidates(score).event)


def test_benjamini_hochberg_matches_a_hand_calculation():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert benjamini_hochberg(p, 0.05).sum() == 2
    assert benjamini_hochberg(np.full(10, 0.5), 0.2).sum() == 0 and benjamini_hochberg(np.full(10, 1e-6), 0.05).all()


def test_wilson_interval_matches_known_values():
    lo, hi = wilson(29, 32)
    assert lo == pytest.approx(0.758, abs=0.005) and hi == pytest.approx(0.968, abs=0.005)
    assert wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-9) and wilson(10, 10)[1] == pytest.approx(1.0)


def test_claims_raw_numbers_find_the_servers():
    assert (
        fixed["by_type"]["Loud exfiltration"] == 0
        and fixed["by_type"]["Slow exfiltration"] == 0
        and fixed["by_type"]["Network scan"] == 0
    )
    assert fixed["false_by_kind"][2] + fixed["false_by_kind"][3] > 0.9
    assert raw_forest["found"] <= fixed["found"] + 0.04 and top_share[2] + top_share[3] > 0.6
    assert peak < 0.2 * base[base.host == server].mb_out.median() and peak / usual > 10


def test_claims_the_ladder():
    found = {name: RESULTS[name]["found"] for name in RESULTS}
    assert found["+ log and square-root scales"] < found["Each machine: mean and SD, raw units"]
    assert found["+ robust volume, Poisson counts"] > found["+ profile by kind and hour of the week"] + 0.15
    assert found["+ shrinkage for new machines"] >= 0.85 and found["+ shrinkage for new machines"] == max(found.values())
    assert found["Isolation Forest on each machine's deviations"] < found["+ robust volume, Poisson counts"]
    assert (
        RESULTS["+ two hours in a row"]["by_type"]["Slow exfiltration"]
        < 1
        == RESULTS["+ CUSUM for slow changes"]["by_type"]["Slow exfiltration"]
    )
    assert (
        by_channel.loc["hour", "real"] <= 3
        and by_channel.loc["hour", "false: harmless burst"] > 20
        and by_channel.loc["pair", "real"] >= 15
    )


def test_claims_tail_calibration():
    row = calibration.loc[1e-4]
    assert row["normal tail, mean and SD"] > 30e-4 and row["normal tail, own-normal model"] > 5e-4
    assert 0.2e-4 <= row["split calibration + Pareto tail"] <= 3e-4
    assert calibration.loc[1e-3, "split calibration + Pareto tail"] == pytest.approx(1e-3, rel=0.5)


def test_claims_the_two_channels():
    assert np.median(PR_live[bursts, 0]) > 0.05 > 0.005 > np.median(P_live[bursts, 0])
    assert np.median(P_live[slow_hours, 0]) > 0.05 and np.median(z_live[slow_hours, 0]) < 1.5
    assert (
        allowance.loc[0.75, "slow incidents that reach 1 in 10,000"]
        == 6
        > allowance.loc[1.0, "slow incidents that reach 1 in 10,000"]
    )
    assert allowance.loc[0.75, "false-alarm rate at a nominal 0.001"] < 2e-3


def test_claims_new_machines_and_dirty_baselines():
    assert shrink["scale"] > 10 * shrink["level"]
    assert shrink["curve"].loc[3, "scale_shrunk"] < 0.25 * shrink["curve"].loc[3, "scale_raw"]
    fa = "false-alarm rate in the first 48 hours (nominal 0.01)"
    assert (
        cold.loc["Shrunk towards the kind, from the first hour", "incidents on new machines found"]
        == 2
        > cold.loc["Wait for a week of history", "incidents on new machines found"]
    )
    assert (
        cold.loc["Shrunk towards the kind, from the first hour", fa]
        < 0.015
        < 0.025
        < cold.loc["Own hours only, from the third hour", fa]
    )
    m = masking.loc["average"]
    assert (
        m["SD: all hours / clean hours"] > 1.2
        and m["rate, capped (this notebook): all / clean"] < m["rate, plain average: all / clean"]
    )
    assert m["later scan, deviation: this notebook"] > m["later scan, deviation: mean and SD"] + 1


def test_claims_the_budget():
    assert sweep.loc[4, "+ shrinkage for new machines"] >= 0.8 and sweep.loc[1, "tickets that are real"] > 0.8
    assert sweep.loc[8, "+ shrinkage for new machines"] - sweep.loc[4, "+ shrinkage for new machines"] < 0.07
    assert (np.diff(sweep["tickets that are real"]) <= 0.02).all()
    row = fdr.loc[0.05]
    assert (
        row["tickets a day (mean)"] < 3
        and 0.05 < row["realised share of false tickets"] < 0.2
        and row["incidents found"] > 0.6
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 10 · Limitations
#
# - **The incidents were planted by the person who built the detector.** Bursts last one hour and incidents at
#   least two, so "two hours in a row" is built for this simulation. An attacker who finishes inside one hour
#   looks like a burst here and is caught only when the hour is extreme.
# - **One simulated fortnight, 32 incidents.** One incident is three points. The big steps of the ladder are
#   robust to that; the order of neighbouring rungs is not, and nothing here was repeated over many simulated
#   networks.
# - **Counts are exactly Poisson in the simulator.** Real counts are over-dispersed, and the model for them
#   would be negative binomial. Split calibration protects the false-alarm rate either way, because the tail is
#   read from held-out data and not from the model. Power is what would suffer.
# - **Nothing drifts.** Each machine's normal is fixed for four weeks. Real baselines need rolling refits, and a
#   refit that follows the data will also follow an attacker who goes slowly enough. A CUSUM also adds up
#   estimation error, which is why its far-tail probabilities are optimistic here.
# - **Probabilities below about 1 in 100,000 are extrapolations** from a few hundred exceedances. They are good
#   for ranking. The false-discovery experiment shows what happens when they are trusted as numbers: 12%
#   against a target of 5%.
# - **One tail per group of machines.** Calibration assumes that machines of a group are interchangeable once
#   standardised. The volume metric shows they are not quite.
# - **Analysts are perfect.** A ticket on a real incident finds it, and a found incident is closed. Triage
#   quality, fatigue and the cost of a missed incident are outside this notebook; so is any price in dollars.

# %% tags=["export"]
ex_slow = EV[EV.type == "Slow exfiltration"].iloc[0]
d = live[(live.host == ex_slow.host) & (live.hour >= ex_slow.start - 48) & (live.hour <= ex_slow.end + 48)]
S_best = cusum_by_host(best["z"], live.host.to_numpy())
last_ticket = float(final.groupby("day").score.min().median())
per_hour = np.minimum(1.0, 3 * best["P"]["hour"].min(axis=1))
per_slow = np.minimum(1.0, 3 * best["P"]["slow"].min(axis=1))
results = {
    "machines": int(len(hosts)),
    "new_machines": int(hosts.new.sum()),
    "incidents": int(len(EV)),
    "bursts": int(live.burst.sum()),
    "machine_hours": int(len(live)),
    "budget": BUDGET,
    "types": TYPES,
    "type_counts": {t: int(counts[t]) for t in TYPES},
    "example": {
        "usual": usual,
        "peak": peak,
        "server": float(base[base.host == server].mb_out.median()),
        "limit": limit_mb,
    },
    "fixed": {"found": fixed["found"], "by_type": fixed["by_type"], "false_by_kind": fixed["false_by_kind"]},
    "forest": {
        "agreement": float(agreement),
        "found": raw_forest["found"],
        "top_share": top_share.tolist(),
        "share": live.kind_code.value_counts(normalize=True).sort_index().tolist(),
    },
    "ladder": [
        {
            "name": n,
            "found": RESULTS[n]["found"],
            "by_type": RESULTS[n]["by_type"],
            "real": RESULTS[n]["real"],
            "slow_delay": RESULTS[n]["delay"].get("Slow exfiltration"),
            "interval": list(wilson(round(RESULTS[n]["found"] * len(EV)), len(EV))),
        }
        for n in LADDER + BESIDE
    ],
    "n_ladder": len(LADDER),
    "channels": {c: {k: int(v) for k, v in by_channel.loc[c].items()} for c in by_channel.index},
    "calibration": [{"nominal": float(a), **{k: float(v) for k, v in row.items()}} for a, row in calibration.iterrows()],
    "pair": {"burst_hour": float(np.median(P_live[bursts, 0])), "burst_pair": float(np.median(PR_live[bursts, 0]))},
    "slow": {"median_z": float(np.median(z_live[slow_hours, 0])), "median_p": float(np.median(P_live[slow_hours, 0]))},
    "allowance": [
        {"k": float(k), **{c: (None if isinstance(v, float) and np.isnan(v) else float(v)) for c, v in row.items()}}
        for k, row in allowance.iterrows()
    ],
    "shrink": {"level": shrink["level"], "scale": shrink["scale"], "curve": shrink["curve"].reset_index().to_dict("list")},
    "cold": [
        {"policy": k, **{c: (None if isinstance(v, float) and np.isnan(v) else float(v)) for c, v in row.items()}}
        for k, row in cold.iterrows()
    ],
    "masking": {k: float(v) for k, v in masking.loc["average"].items()},
    "sweep": {"k": [int(k) for k in sweep.index], **{c: sweep[c].tolist() for c in sweep.columns}},
    "sweep_methods": SWEEP,
    "fdr": [{"q": float(q), **{c: float(v) for c, v in row.items()}} for q, row in fdr.iterrows()],
    "slow_example": {
        "name": hosts.name[ex_slow.host],
        "hours": (d.hour - ex_slow.start).tolist(),
        "length": int(ex_slow.end - ex_slow.start + 1),
        "mb": d.mb_out.round(2).tolist(),
        "expected": np.exp(own["profile"][cell_of(d)] + own["level"][ex_slow.host]).round(2).tolist(),
        "hour_score": (-np.log10(per_hour[d.index])).round(3).tolist(),
        "slow_score": (-np.log10(per_slow[d.index])).round(3).tolist(),
        "cusum": S_best[d.index, 0].round(3).tolist(),
        "last_ticket": last_ticket,
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds08_anomaly.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scipy {version('scipy')} | scikit-learn {version('scikit-learn')} | ran in {time.time() - T0:.0f} s"
)
