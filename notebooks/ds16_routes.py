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
# # Delivery routes: a capacitated routing problem, with evidence of how close to optimal
#
# **Question.** A courier delivers to about 120 addresses a day with a small fleet of vans. An experienced
# dispatcher divides the city into zones around the depot and each driver goes to the nearest remaining stop.
# How much driving does that waste, how sure can we be about the answer, and what should the plan optimise?
#
# **Why the obvious analysis fails.** "The optimiser found a route 20% shorter" is a claim about one heuristic
# on one day. It does not say how far that route is from the best possible, whether the saving holds on other
# days, or whether the plan that is shortest on a map is one that drivers can finish inside a shift when traffic
# is bad. A routing result needs a reference, a distribution and a robustness check before it is a business case.
#
# **Approach.**
#
# 1. Generate days of deliveries in a city with neighbourhoods, parcel counts and van capacity.
# 2. Build routes three ways: the dispatcher's zones, the Clarke-Wright savings algorithm, and savings followed
#    by a local search written here (2-opt within routes, relocation between routes).
# 3. Solve the same days with Google OR-Tools as a reference, compute a certified lower bound, and check the
#    local search against exact dynamic programming on small instances.
# 4. Compare all methods over thirty days with paired intervals.
# 5. Drive every plan through random traffic and count shifts that run over and parcels that arrive late.
# 6. Price the plans, including what a cap on shift length costs and what it buys.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import ipytest
import pytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.2f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The problem
#
# A day is a set of stops $i = 1, \dots, n$ with parcel counts $q_i$, a depot $0$, and a matrix of driving
# distances $d_{ij}$. A plan is a set of routes, each starting and ending at the depot, such that every stop is
# on exactly one route and no route carries more than the van capacity $C$:
#
# $$\min \sum_{r} \sum_{(i,j) \in r} d_{ij} \quad \text{subject to} \quad \sum_{i \in r} q_i \le C \ \ \forall r$$
#
# This is the capacitated vehicle routing problem. It is NP-hard: with 120 stops no method can guarantee the
# optimum in useful time, which is why the question "how good is this plan?" needs its own evidence.
#
# The city is 30 by 20 km with five neighbourhoods and a scatter of other addresses. Road distance is straight-
# line distance times 1.3. A van carries 90 parcels, drives at 25 km/h on average and spends five minutes per stop.

# %%
N_STOPS, CAPACITY, FLEET, DETOUR, SPEED, STOP_MIN = 120, 90, 5, 1.3, 25.0, 5.0
DEPOT = np.array([15.0, 10.0])


def make_day(seed: int, n: int = N_STOPS) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates (depot first) and parcel counts for one day."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform([3, 3], [27, 17], (5, 2))
    home = rng.integers(0, 5, n)
    clustered = rng.random(n) < 0.7
    pts = np.where(clustered[:, None], centres[home] + rng.normal(0, 1.6, (n, 2)), rng.uniform([0, 0], [30, 20], (n, 2)))
    pts = np.clip(pts, [0, 0], [30, 20])
    demand = np.concatenate([[0], rng.choice([1, 2, 3, 4, 6], n, p=[0.35, 0.30, 0.20, 0.10, 0.05])])
    return np.vstack([DEPOT, pts]), demand


def distances(pts: np.ndarray) -> np.ndarray:
    return DETOUR * np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)


def route_km(route: list[int], D: np.ndarray) -> float:
    path = [0, *route, 0]
    return float(D[path[:-1], path[1:]].sum())


def plan_km(plan: list[list[int]], D: np.ndarray) -> float:
    return sum(route_km(r, D) for r in plan)


def route_hours(route: list[int], D: np.ndarray) -> float:
    return route_km(route, D) / SPEED + STOP_MIN * len(route) / 60


def check_plan(plan: list[list[int]], demand: np.ndarray) -> None:
    """Raise unless every stop is visited exactly once and every route respects capacity."""
    visited = sorted(i for r in plan for i in r)
    assert visited == list(range(1, len(demand))), "a stop is missing or repeated"
    assert all(demand[r].sum() <= CAPACITY for r in plan), "a route is over capacity"


def dispatcher(pts: np.ndarray, demand: np.ndarray, cap: int = CAPACITY) -> list[list[int]]:
    """What an experienced dispatcher does by eye: sweep round the depot filling one van at a time, then send
    each driver to the nearest unvisited stop."""
    d = distances(pts)
    order = np.argsort(np.arctan2(pts[1:, 1] - pts[0, 1], pts[1:, 0] - pts[0, 0])) + 1
    zones, load = [[]], 0
    for i in order:
        if load + demand[i] > cap:
            zones.append([])
            load = 0
        zones[-1].append(int(i))
        load += int(demand[i])
    plan = []
    for zone in zones:
        left, at, route = set(zone), 0, []
        while left:
            at = min(left, key=lambda j: d[at, j])
            route.append(at)
            left.remove(at)
        plan.append(route)
    return plan


PTS, DEMAND = make_day(seed=1616)
D = distances(PTS)
today = dispatcher(PTS, DEMAND)
check_plan(today, DEMAND)
print(
    f"{N_STOPS} stops, {DEMAND.sum()} parcels, capacity {CAPACITY} per van | dispatcher's plan: {plan_km(today, D):.1f} km in {len(today)} vans, "
    f"longest shift {max(route_hours(r, D) for r in today):.1f} h"
)

# %% [markdown]
# ## 2 · A constructive heuristic: Clarke-Wright savings
#
# **Why.** Start from the worst plan, one van per stop, and repeatedly make the merge that saves the most.
# Serving $i$ and $j$ on one route instead of two saves
#
# $$s_{ij} = d_{0i} + d_{0j} - d_{ij}$$
#
# Pairs are taken in decreasing order of $s_{ij}$ and merged when $i$ and $j$ are at the ends of different
# routes and the combined load fits. It is sixty years old, takes a few lines, and is still the standard first
# solution in commercial solvers, including the one used as a reference below.


# %%
def savings(D: np.ndarray, demand: np.ndarray, cap: int = CAPACITY, max_hours: float | None = None) -> list[list[int]]:
    """Parallel Clarke-Wright savings. `max_hours` optionally caps the planned duration of every route."""
    n = len(D)
    route_of = {i: [i] for i in range(1, n)}
    load = {i: int(demand[i]) for i in range(1, n)}  # keyed by a route's first stop
    pairs = sorted(combinations(range(1, n), 2), key=lambda p: D[0, p[0]] + D[0, p[1]] - D[p[0], p[1]], reverse=True)
    for i, j in pairs:
        a, b = route_of[i], route_of[j]
        if a is b or load[a[0]] + load[b[0]] > cap:
            continue
        if a[-1] == i and b[0] == j:
            merged = a + b
        elif b[-1] == j and a[0] == i:
            merged = b + a
        elif a[0] == i and b[0] == j:
            merged = a[::-1] + b
        elif a[-1] == i and b[-1] == j:
            merged = a + b[::-1]
        else:
            continue
        if max_hours is not None and route_hours(merged, D) > max_hours:
            continue
        total = load.pop(a[0]) + load.pop(b[0])
        load[merged[0]] = total
        for k in merged:
            route_of[k] = merged
    return [list(r) for r in {id(r): r for r in route_of.values()}.values()]


cw = savings(D, DEMAND)
check_plan(cw, DEMAND)
print(f"Savings: {plan_km(cw, D):.1f} km in {len(cw)} vans")

# %% [markdown]
# > **Insight.** One pass of a sixty-year-old algorithm is 17% shorter than the dispatcher's plan on this day
# > (290 km against 348 km), with the same four vans. The dispatcher's method is not careless: sweeping round
# > the depot gives compact zones. It loses distance in two places, the order of stops inside a zone and the
# > shape of the zones themselves, and the next section separates the two.

# %% [markdown]
# ## 3 · Local search: 2-opt and relocation
#
# **Why.** A constructive heuristic never revisits a decision. Local search does: it applies small changes
# that shorten the plan until none is left.
#
# - **2-opt** (within a route). Remove two legs and reconnect the route the other way, which reverses the
#   stretch between them. It removes every crossing. The change in length for reversing the stops between
#   positions $a$ and $b$ is $d_{a-1,b} + d_{a,b+1} - d_{a-1,a} - d_{b,b+1}$.
# - **Relocation** (between routes). Take one stop out of its route and insert it at the best position of any
#   route with room for its parcels.
#
# The two alternate until neither finds an improvement. The result is a local optimum for both moves, which is
# a weaker statement than optimal. Section 4 measures how much weaker.


# %%
def two_opt(route: list[int], D: np.ndarray) -> list[int]:
    """Apply improving 2-opt reversals until none remains."""
    path = [0, *route, 0]
    improved = True
    while improved:
        improved = False
        for a in range(1, len(path) - 2):
            b = np.arange(a + 1, len(path) - 1)
            delta = (
                D[path[a - 1], np.take(path, b)]
                + D[path[a], np.take(path, b + 1)]
                - D[path[a - 1], path[a]]
                - D[np.take(path, b), np.take(path, b + 1)]
            )
            k = int(delta.argmin())
            if delta[k] < -1e-9:
                path[a : b[k] + 1] = path[a : b[k] + 1][::-1]
                improved = True
    return path[1:-1]


def relocate(
    plan: list[list[int]], D: np.ndarray, demand: np.ndarray, cap: int = CAPACITY, max_hours: float | None = None
) -> bool:
    """Move single stops to their best position in any route while that shortens the plan. Returns True if anything moved."""
    moved_any, moved = False, True
    while moved:
        moved = False
        for a in range(len(plan)):
            for i in list(plan[a]):
                p = plan[a].index(i)
                before, after = (plan[a][p - 1] if p else 0), (plan[a][p + 1] if p + 1 < len(plan[a]) else 0)
                gain = D[before, i] + D[i, after] - D[before, after]
                best = (1e-9, None, None)
                for b in range(len(plan)):
                    if b != a and demand[plan[b]].sum() + demand[i] > cap:
                        continue
                    host = [0, *(plan[b] if b != a else plan[a][:p] + plan[a][p + 1 :]), 0]
                    cost = D[host[:-1], i] + D[i, host[1:]] - D[host[:-1], host[1:]]
                    if max_hours is not None and b != a:  # the receiving route must still fit the shift cap
                        cost = np.where(route_hours(plan[b], D) + cost / SPEED + STOP_MIN / 60 <= max_hours, cost, np.inf)
                    q = int(cost.argmin())
                    if gain - cost[q] > best[0] and not (b == a and q == p):
                        best = (gain - cost[q], b, q)
                if best[1] is not None:
                    plan[a].remove(i)
                    plan[best[1]].insert(best[2], i)
                    moved = moved_any = True
    plan[:] = [r for r in plan if r]
    return moved_any


def local_search(
    plan: list[list[int]], D: np.ndarray, demand: np.ndarray, cap: int = CAPACITY, max_hours: float | None = None
) -> list[list[int]]:
    """Alternate 2-opt inside routes and relocation between routes until neither move helps."""
    plan = [list(r) for r in plan]
    while True:
        plan = [two_opt(r, D) for r in plan]
        if not relocate(plan, D, demand, cap, max_hours):
            return [two_opt(r, D) for r in plan]


fixed_order = [two_opt(r, D) for r in today]  # keep the dispatcher's zones, fix only the order within each
ls = local_search(cw, D, DEMAND)
check_plan(ls, DEMAND)
print(
    f"Zones with 2-opt order: {plan_km(fixed_order, D):.1f} km | savings + local search: {plan_km(ls, D):.1f} km in {len(ls)} vans"
)

# %% [markdown]
# > **Insight.** Keeping the dispatcher's zones and changing only the order of stops inside each one takes the
# > day from 348 km to 294 km. Rebuilding the zones as well reaches 281 km. Most of the waste is in the order
# > of stops, which can be fixed without moving a single address from one driver to another.

# %% [markdown]
# ## 4 · How good is that? A reference solver, a lower bound and an exact check
#
# **Why.** Three independent pieces of evidence, each answering a different doubt.
#
# - **A stronger solver.** Google OR-Tools with guided local search, a metaheuristic that escapes local optima
#   by penalising the legs it keeps getting stuck on. It is given the same instance and a few seconds. It is not
#   exact either, and it is the best-known solution used as the yardstick.
# - **A certified lower bound.** In any feasible plan every stop has exactly two legs, and the depot has two
#   legs per van, with at least $K_{\min} = \lceil \sum q_i / C \rceil$ vans. Each leg is counted at both of its
#   ends, so half the sum of every node's cheapest admissible legs cannot exceed the length of any plan:
#   $$LB = \tfrac12 \Big( \sum_{i \ge 1} \big(d_i^{(1)} + d_i^{(2)}\big) + \sum_{k=1}^{2 K_{\min}} d_0^{(k)} \Big)$$
#   It is loose, and it is a proof: no plan of any kind is shorter.
# - **An exact check where exactness is possible.** For a single route of ten stops, the Held-Karp dynamic
#   programme finds the true optimum over all 3.6 million orders. Running 2-opt on 300 such instances shows how
#   often the local search is exactly right and how far off it is when it is not.


# %%
def solve_ortools(
    D: np.ndarray, demand: np.ndarray, vehicles: int = FLEET, seconds: int = 4, cap: int = CAPACITY
) -> list[list[int]]:
    """Reference solution: savings start, guided local search, fixed time limit."""
    manager = pywrapcp.RoutingIndexManager(len(D), vehicles, 0)
    model = pywrapcp.RoutingModel(manager)
    metres = np.rint(D * 1000).astype(int)
    arc = model.RegisterTransitCallback(lambda i, j: int(metres[manager.IndexToNode(i), manager.IndexToNode(j)]))
    model.SetArcCostEvaluatorOfAllVehicles(arc)
    load = model.RegisterUnaryTransitCallback(lambda i: int(demand[manager.IndexToNode(i)]))
    model.AddDimensionWithVehicleCapacity(load, 0, [cap] * vehicles, True, "load")
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.SAVINGS
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromSeconds(seconds)
    solution = model.SolveWithParameters(params)
    plan = []
    for v in range(vehicles):
        index, route = solution.Value(model.NextVar(model.Start(v))), []
        while not model.IsEnd(index):
            route.append(manager.IndexToNode(index))
            index = solution.Value(model.NextVar(index))
        if route:
            plan.append(route)
    return plan


def lower_bound(D: np.ndarray, demand: np.ndarray, cap: int = CAPACITY) -> float:
    """Half the sum of each node's cheapest legs: two per stop, two per van at the depot. Valid for every feasible plan."""
    k_min = int(np.ceil(demand.sum() / cap))
    stops = np.sort(D[1:, :] + np.where(np.eye(len(D))[1:] == 1, np.inf, 0), axis=1)[:, :2].sum()
    depot = np.sort(D[0, 1:])[: 2 * k_min].sum()
    return float((stops + depot) / 2)


def held_karp(D: np.ndarray) -> float:
    """Exact length of the shortest tour from node 0 through all others and back (dynamic programme over subsets)."""
    n = len(D) - 1
    best = {(1 << k, k): D[0, k + 1] for k in range(n)}
    for size in range(2, n + 1):
        for subset in combinations(range(n), size):
            bits = sum(1 << k for k in subset)
            for k in subset:
                prev = bits & ~(1 << k)
                best[bits, k] = min(best[prev, m] + D[m + 1, k + 1] for m in subset if m != k)
    full = (1 << n) - 1
    return float(min(best[full, k] + D[k + 1, 0] for k in range(n)))


ref = solve_ortools(D, DEMAND)
check_plan(ref, DEMAND)
LB = lower_bound(D, DEMAND)
rng = np.random.default_rng(4)
exact_gap = []
for _ in range(300):
    small = distances(np.vstack([DEPOT, rng.uniform([0, 0], [30, 20], (10, 2))]))
    start = [int(i) for i in rng.permutation(10) + 1]
    exact_gap.append(route_km(two_opt(start, small), small) / held_karp(small) - 1)
exact_gap = np.array(exact_gap)
methods = {
    "Dispatcher: zones, nearest stop next": today,
    "Same zones, order fixed by 2-opt": fixed_order,
    "Clarke-Wright savings": cw,
    "Savings + local search (this notebook)": ls,
    "OR-Tools, guided local search": ref,
}
one_day = pd.DataFrame(
    {
        name: {
            "km": plan_km(p, D),
            "vans": len(p),
            "longest_shift_h": max(route_hours(r, D) for r in p),
            "above_reference_pct": 100 * (plan_km(p, D) / plan_km(ref, D) - 1),
            "above_lower_bound_pct": 100 * (plan_km(p, D) / LB - 1),
        }
        for name, p in methods.items()
    }
).T
print(
    f"Certified lower bound {LB:.1f} km | 2-opt against the exact optimum on 300 ten-stop routes: exactly optimal in {np.mean(exact_gap < 1e-9):.0%}, "
    f"mean excess {100 * exact_gap.mean():.2f}%, worst {100 * exact_gap.max():.1f}%"
)
one_day

# %%
budget = pd.DataFrame(
    [{"seconds": sec, "km": plan_km(ref if sec == 4 else solve_ortools(D, DEMAND, seconds=sec), D)} for sec in (1, 2, 4, 8)]
)
budget["vs_this_notebook_pct"] = 100 * (budget.km / plan_km(ls, D) - 1)
budget.set_index("seconds").T

# %%
fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharex=True, sharey=True)
for ax, (name, plan) in zip(
    axes, (("Dispatcher's zones", today), ("Savings + local search", ls), ("OR-Tools reference", ref))
):
    for j, r in enumerate(plan):
        path = PTS[[0, *r, 0]]
        ax.plot(path[:, 0], path[:, 1], color=f"C{j % 6}", lw=1.3)
        ax.scatter(PTS[r, 0], PTS[r, 1], s=8, color=f"C{j % 6}", zorder=3)
    ax.scatter(*DEPOT, marker="s", s=50, color=INK, zorder=4)
    ax.set(title=f"{name}: {plan_km(plan, D):.0f} km", xticks=[], yticks=[], aspect="equal")
    ax.grid(visible=False)
fig.tight_layout()

# %% [markdown]
# > **Insight.** Three pieces of evidence, of different strength.
# >
# > - **Reference solver.** OR-Tools reaches 277 km, 1.5% shorter than the local search written here. Giving it
# >   one second or eight changes nothing on this day: its search settles within the first second.
# > - **Exact check.** On 300 ten-stop routes 2-opt finds the true optimum 59% of the time and is 1.3% long on
# >   average, 11% at worst. It is a good move, and it is not a guarantee.
# > - **Lower bound.** The certified bound is 206 km, so the best plan found is 34% above it. That gap measures
# >   how weak a simple bound is, not how bad the plan is. A tight bound needs branch-and-cut, which is outside
# >   this notebook; the honest statement is "within about 2% of a strong commercial-grade solver", not
# >   "within 2% of optimal".

# %% [markdown]
# ## 5 · Thirty days, not one
#
# **Why.** One day is one draw of addresses. The business case is the average over many days, with an interval,
# and the comparison is paired: every method plans the same thirty days.


# %%
def plan_day(seed: int, reference_seconds: int = 1) -> dict:
    pts, demand = make_day(seed)
    d = distances(pts)
    base = dispatcher(pts, demand)
    plans = {"zones": base, "zones_2opt": [two_opt(r, d) for r in base], "savings": savings(d, demand)}
    plans["local_search"] = local_search(plans["savings"], d, demand)
    plans["ortools"] = solve_ortools(d, demand, seconds=reference_seconds)
    for p in plans.values():
        check_plan(p, demand)
    out = {f"km_{k}": plan_km(p, d) for k, p in plans.items()} | {f"vans_{k}": len(p) for k, p in plans.items()}
    return (
        out
        | {f"hours_{k}": sum(route_hours(r, d) for r in p) for k, p in plans.items()}
        | {"lower_bound": lower_bound(d, demand), "seed": seed}
    )


days = pd.DataFrame([plan_day(s) for s in range(100, 130)])
KM = [c for c in days if c.startswith("km_")]
NAMES = {
    "km_zones": "Dispatcher's zones",
    "km_zones_2opt": "Same zones, 2-opt order",
    "km_savings": "Clarke-Wright savings",
    "km_local_search": "Savings + local search",
    "km_ortools": "OR-Tools reference",
}


def paired_ci(x: pd.Series, reps: int = 4000, seed: int = 0) -> tuple[float, float]:
    draws = np.random.default_rng(seed).choice(x.to_numpy(), (reps, len(x))).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


saving = lambda col: 1 - days[col] / days.km_zones
thirty = pd.DataFrame(
    {
        NAMES[c]: {
            "mean_km": days[c].mean(),
            "saving_vs_dispatcher_pct": 100 * saving(c).mean(),
            "saving_low": 100 * paired_ci(saving(c))[0],
            "saving_high": 100 * paired_ci(saving(c))[1],
            "above_reference_pct": 100 * (days[c] / days.km_ortools - 1).mean(),
            "above_lower_bound_pct": 100 * (days[c] / days.lower_bound - 1).mean(),
            "mean_vans": days[c.replace("km_", "vans_")].mean(),
            "driver_hours": days[c.replace("km_", "hours_")].mean(),
        }
        for c in KM
    }
).T
thirty

# %% [markdown]
# > **Insight.** Over thirty days the dispatcher drives 334 km a day. Savings followed by local search drives
# > 267 km, a saving of 19.8% with a 95% interval of 18.2% to 21.4%. Re-ordering stops inside the dispatcher's own
# > zones saves about 14%, which is roughly three quarters of the total.
# >
# > The reference solver, held to one second per day, averages 276 km: level with plain savings and 3% behind
# > the local search here. On the single day above it was 1.5% ahead. A metaheuristic with a time limit is a
# > strong reference and not a fixed point; the test in section 8 allows the sign of this gap to change.

# %% [markdown]
# ## 6 · Will drivers finish? Random travel times
#
# **Why.** Distance is certain on a map and nothing else is. Each leg's driving time is multiplied by a
# day-wide congestion factor and a leg-specific one, both lognormal. Every plan for the reference day is driven
# 4,000 times. What matters to operations is how often some van exceeds the eight-hour shift, and how unequal
# the shifts are, because the shortest total distance is sometimes bought with one very long route.

# %%
SHIFT_H = 8.0


def simulate_shifts(plan: list[list[int]], D: np.ndarray, sims: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Drive a plan `sims` times under random congestion.

    Returns the duration of every route, shape (sims, routes), and the number of stops reached after the shift
    has ended, shape (sims,)."""
    rng = np.random.default_rng(seed)
    day = rng.lognormal(0, 0.12, (sims, 1))
    hours, late = [], np.zeros(sims)
    for r in plan:
        legs = D[[0, *r], [*r, 0]] / SPEED
        drive = np.cumsum(legs[None, :] * rng.lognormal(0, 0.25, (sims, len(legs))), axis=1) * day
        arrive = drive[:, :-1] + STOP_MIN / 60 * np.arange(len(r))  # clock time at each stop's door
        late += (arrive > SHIFT_H).sum(axis=1)
        hours.append(drive[:, -1] + STOP_MIN * len(r) / 60)
    return np.column_stack(hours), late


def shift_hours(plan: list[list[int]], D: np.ndarray, sims: int = 4000, seed: int = 0) -> np.ndarray:
    return simulate_shifts(plan, D, sims, seed)[0]


robust = {}
for name, plan in methods.items():
    h, late = simulate_shifts(plan, D)
    robust[name] = {
        "km": plan_km(plan, D),
        "mean_longest_shift_h": h.max(axis=1).mean(),
        "p_any_van_over_8h": (h.max(axis=1) > SHIFT_H).mean(),
        "overtime_hours_per_day": np.maximum(0, h - SHIFT_H).sum(axis=1).mean(),
        "late_stops_per_day": late.mean(),
        "shortest_to_longest_shift": (h.min(axis=1) / h.max(axis=1)).mean(),
    }
robust = pd.DataFrame(robust).T
robust

# %% [markdown]
# > **Insight.** The shortest plans are the least reliable. On this heavy day (280 parcels, four full vans)
# > the dispatcher's zones with the order fixed see some van run past eight hours on 44% of simulated days.
# > The shorter plans do so on 73% to 91% of days, and they deliver more parcels late. Savings-type methods fill
# > vans until capacity stops them, which builds a few long routes; the dispatcher's zones are balanced by
# > construction. Distance is the wrong single objective when the shift is the binding constraint.

# %% [markdown]
# ## 7 · The decision: how long a shift to plan for
#
# **Why.** The shortest plan fills vans until capacity stops it, which produces a few long routes. The lever a
# planner actually has is the longest shift the plan may contain. A tighter cap means more vans and more
# kilometres, and fewer late deliveries. Both heuristics accept the cap as a hard constraint: the savings merge
# and the relocation move refuse any route whose planned duration exceeds it.
#
# The trade-off is priced per day: \$0.85 per kilometre, \$27 per driver-hour, time and a half beyond eight
# hours, \$95 per van on the road, and \$9 for every parcel that reaches a door after the shift has ended and
# has to be attempted again. Twelve days are planned under each cap and each plan is driven 1,000 times.

# %%
KM_COST, HOUR_COST, VAN_COST, LATE_COST = 0.85, 27.0, 95.0, 9.0
CAPS = (6.0, 6.5, 7.0, 7.5, 8.0, None)


def day_cost(km: float, hours: float, overtime: float, vans: float, late: float) -> float:
    return KM_COST * km + HOUR_COST * (hours + 0.5 * overtime) + VAN_COST * vans + LATE_COST * late


def evaluate(label: str, planner, seeds=range(100, 112)) -> list[dict]:
    """Plan twelve days with `planner(pts, demand, d)` and drive each plan 1,000 times."""
    rows = []
    for s in seeds:
        pts, demand = make_day(s)
        d = distances(pts)
        plan = planner(pts, demand, d)
        check_plan(plan, demand)
        h, late = simulate_shifts(plan, d, sims=1000, seed=s)
        rows.append(
            {
                "plan": label,
                "seed": s,
                "km": plan_km(plan, d),
                "vans": len(plan),
                "driver_hours": h.sum(axis=1).mean(),
                "late_stops": late.mean(),
                "overtime_hours": np.maximum(0, h - SHIFT_H).sum(axis=1).mean(),
                "p_any_van_over_8h": (h.max(axis=1) > SHIFT_H).mean(),
                "longest_planned_h": max(route_hours(r, d) for r in plan),
            }
        )
    return rows


def capped(max_hours: float | None):
    return lambda pts, demand, d: local_search(savings(d, demand, max_hours=max_hours), d, demand, max_hours=max_hours)


cap_label = lambda c: "Local search, no cap" if c is None else f"Local search, cap {c:.1f} h"
cap_days = pd.DataFrame(
    evaluate("Dispatcher's zones", lambda pts, demand, d: dispatcher(pts, demand))
    + evaluate("Same zones, 2-opt order", lambda pts, demand, d: [two_opt(r, d) for r in dispatcher(pts, demand)])
    + [row for c in CAPS for row in evaluate(cap_label(c), capped(c))]
)
caps = cap_days.drop(columns="seed").groupby("plan", sort=False).mean()
caps["cost_per_day"] = day_cost(caps.km, caps.driver_hours, caps.overtime_hours, caps.vans, caps.late_stops)
free, chosen = caps.loc[cap_label(None)], caps.loc[cap_label(7.0)]
breakeven_late_cost = LATE_COST + (chosen.cost_per_day - free.cost_per_day) / (free.late_stops - chosen.late_stops)
print(
    f"A 7-hour cap costs ${chosen.cost_per_day - free.cost_per_day:.0f} a day more than no cap. It pays for itself only if a late parcel costs more than ${breakeven_late_cost:.0f}."
)
caps

# %%
runs = cap_days[cap_days.plan.str.startswith("Local search")]
uncapped = runs[runs.plan == cap_label(None)].set_index("seed").km
best_of_caps = runs.groupby("seed").km.min()
restart = pd.Series(
    {
        "uncapped local search, km": uncapped.mean(),
        "best of the six runs, km": best_of_caps.mean(),
        "days on which a capped run was shorter": int((best_of_caps < uncapped - 1e-9).sum()),
        "OR-Tools on the same days, km": days.set_index("seed").km_ortools.loc[uncapped.index].mean(),
    }
)
restart.to_frame("twelve days").T

# %%
ladder = caps.loc[[cap_label(c) for c in CAPS]]
ticks = [f"{c:.1f} h" if c else "none" for c in CAPS]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.5))
ax1.plot(ticks, ladder.cost_per_day, marker="o", label="local search under a cap")
ax1.axhline(caps.cost_per_day["Dispatcher's zones"], color="C1", ls="--", lw=1.2, label="dispatcher's zones")
ax1.axhline(caps.cost_per_day["Same zones, 2-opt order"], color="C2", ls="--", lw=1.2, label="same zones, 2-opt order")
ax1.set(xlabel="longest planned shift", ylabel="$ per day", title="Cost per day")
ax1.legend(frameon=False, fontsize=8)
ax2.plot(ticks, 100 * ladder.p_any_van_over_8h, marker="o", color="C1", label="some van over 8 h, % of days")
ax2.plot(ticks, 100 * ladder.late_stops, marker="s", color="C3", label="late parcels per 100 days")
ax2.set(xlabel="longest planned shift", title="Reliability")
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** A constraint cannot improve an optimum, and here it did: on 5 of the 12 days the plan built
# > under a shift cap is *shorter* than the plan built without one. That is direct evidence that the uncapped
# > local search stops at a local optimum. It is also a free improvement. Keeping the best of the six runs
# > averages 269 km against 272 km, and is 3% shorter than the reference solver on the same days.
#
# > **Decision.** Priced in full, the dispatcher's plan costs \$1,325 a day. Local search without a cap costs
# > \$1,171 (12% less) and with a seven-hour cap \$1,189 (10% less). The cap adds \$18 a day, mostly a fourth
# > van on light days, and cuts the days on which some driver runs past eight hours from 31% to 4%.
# > At \$9 per late parcel the cap does not pay; it pays once a late parcel costs more than \$37, which a
# > redelivery plus a customer contact usually does. The recommendation is the seven-hour cap.
# >
# > The first step needs no new zones at all: re-ordering stops inside the dispatcher's existing zones costs
# > \$1,213 a day, which is 72% of the full saving, and can start tomorrow.

# %%
value = pd.Series(
    {
        "dispatcher": caps.cost_per_day["Dispatcher's zones"],
        "reorder_only": caps.cost_per_day["Same zones, 2-opt order"],
        "no_cap": free.cost_per_day,
        "cap_7h": chosen.cost_per_day,
    }
)
WORKING_DAYS = 300
print(
    f"Per depot and year ({WORKING_DAYS} working days): re-ordering saves ${WORKING_DAYS * (value.dispatcher - value.reorder_only) / 1e3:.0f}K, "
    f"local search with a 7-hour cap ${WORKING_DAYS * (value.dispatcher - value.cap_7h) / 1e3:.0f}K, without a cap ${WORKING_DAYS * (value.dispatcher - value.no_cap) / 1e3:.0f}K"
)

# %% [markdown]
# ## 8 · Tests


# %%
def test_every_plan_visits_each_stop_once_within_capacity():
    for plan in methods.values():
        check_plan(plan, DEMAND)


def test_check_plan_rejects_bad_plans():
    for bad in ([r[:] for r in ls[:-1]], [[*ls[0], ls[1][0]], *ls[1:]]):
        try:
            check_plan(bad, DEMAND)
        except AssertionError:
            continue
        raise AssertionError("an invalid plan was accepted")


def test_two_opt_never_lengthens_and_removes_crossings_on_a_circle():
    angles = np.linspace(0, 2 * np.pi, 13)[:-1]
    ring = distances(
        np.vstack([[0.0, 0.0], np.column_stack([np.cos(angles), np.sin(angles)]) * 5])
    )  # depot at the centre of a circle
    shuffled = [int(i) for i in np.random.default_rng(0).permutation(12) + 1]
    fixed = two_opt(shuffled, ring)
    assert route_km(fixed, ring) <= route_km(shuffled, ring) + 1e-9
    assert abs(route_km(fixed, ring) - route_km(list(range(1, 13)), ring)) < 1e-6  # the optimum goes round the circle


def test_held_karp_equals_brute_force():
    from itertools import permutations

    small = distances(np.random.default_rng(1).uniform(0, 10, (7, 2)))
    brute = min(route_km(list(p), small) for p in permutations(range(1, 7)))
    assert abs(held_karp(small) - brute) < 1e-9


def test_two_opt_is_near_exact_on_small_routes():
    assert np.mean(exact_gap < 1e-9) > 0.5 and exact_gap.mean() < 0.03


def test_lower_bound_is_below_every_plan_on_every_day():
    assert (days[KM].min(axis=1) >= days.lower_bound).all() and LB <= one_day.km.min()


def test_savings_formula_on_three_stops():
    tri = distances(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 1.0], [-10.0, 0.0]]))
    plan = savings(tri, np.array([0, 1, 1, 1]), cap=2)
    assert sorted(map(sorted, plan)) == [[1, 2], [3]]


def test_ranking_of_methods_over_thirty_days():
    m = thirty.mean_km
    assert (
        m["Savings + local search"] <= m["Clarke-Wright savings"] < m["Same zones, 2-opt order"] < m["Dispatcher's zones"]
    )
    assert thirty.saving_low["Savings + local search"] > 5 and thirty.saving_low["Same zones, 2-opt order"] > 2


def test_own_local_search_is_close_to_the_reference():
    assert (
        abs(thirty.above_reference_pct["Savings + local search"]) < 8
    )  # the reference has a time limit, so the sign may flip
    assert budget.km.iloc[-1] <= budget.km.iloc[0] + 1e-6  # more search time never hurts the reference


def test_local_search_is_a_local_optimum_for_both_moves():
    again = local_search(ls, D, DEMAND)
    assert abs(plan_km(again, D) - plan_km(ls, D)) < 1e-9


def test_shift_simulation_matches_the_deterministic_duration_on_average():
    h = shift_hours(ls, D, sims=20_000, seed=3)
    exact = np.array([route_hours(r, D) for r in ls])
    drive = np.array([route_km(r, D) / SPEED for r in ls])
    expected = exact + drive * (np.exp(0.12**2 / 2 + 0.25**2 / 2) - 1)
    assert np.allclose(h.mean(axis=0), expected, rtol=0.02)


def test_shift_cap_is_respected():
    capped = local_search(savings(D, DEMAND, max_hours=6.0), D, DEMAND, max_hours=6.0)
    check_plan(capped, DEMAND)
    assert max(route_hours(r, D) for r in capped) <= 6.0 + 1e-9 and len(capped) >= len(ls)


def test_cap_table_is_monotone_where_it_must_be():
    assert (ladder.longest_planned_h.iloc[:-1].to_numpy() <= np.array(CAPS[:-1]) + 1e-9).all()
    assert ladder.vans.iloc[0] >= ladder.vans.iloc[-1] and ladder.late_stops.iloc[0] <= ladder.late_stops.iloc[-1]


def test_late_stops_are_zero_when_every_route_ends_early():
    tiny = [[1, 2], [3]]
    h, late = simulate_shifts(tiny, D, sims=500)
    assert h.shape == (500, 2) and late.sum() == 0


def test_day_cost_is_linear_in_its_parts():
    assert day_cost(100, 10, 2, 3, 4) == pytest.approx(0.85 * 100 + 27 * 11 + 95 * 3 + 9 * 4)


def test_one_day_claims():
    km = one_day.km
    assert 0.80 < km["Clarke-Wright savings"] / km["Dispatcher: zones, nearest stop next"] < 0.86
    assert (
        km["Savings + local search (this notebook)"]
        < km["Same zones, order fixed by 2-opt"]
        < km["Dispatcher: zones, nearest stop next"]
    )
    assert abs(km["OR-Tools, guided local search"] / km["Savings + local search (this notebook)"] - 1) < 0.03
    assert budget.km.max() / budget.km.min() - 1 < 0.02 and one_day.above_lower_bound_pct.min() > 25


def test_thirty_day_claims():
    ls_saving, order_saving = (
        thirty.saving_vs_dispatcher_pct["Savings + local search"],
        thirty.saving_vs_dispatcher_pct["Same zones, 2-opt order"],
    )
    assert 17 < ls_saving < 23 and 12 < order_saving < 17 and order_saving / ls_saving > 0.65
    assert np.mean(exact_gap < 1e-9) > 0.5 and exact_gap.mean() < 0.02


def test_shortest_plan_is_not_the_most_reliable_on_the_heavy_day():
    p = robust.p_any_van_over_8h
    assert (
        p["Same zones, order fixed by 2-opt"]
        < p["Savings + local search (this notebook)"]
        < p["Dispatcher: zones, nearest stop next"]
    )


def test_priced_decision():
    c = caps.cost_per_day
    assert c[cap_label(None)] < c[cap_label(7.0)] < c["Same zones, 2-opt order"] < c["Dispatcher's zones"]
    assert caps.p_any_van_over_8h[cap_label(7.0)] < 0.10 < caps.p_any_van_over_8h[cap_label(None)]
    assert 15 < breakeven_late_cost < 80
    assert 0.6 < (value.dispatcher - value.reorder_only) / (value.dispatcher - value.no_cap) < 0.85


def test_restarting_under_caps_never_hurts_and_sometimes_helps():
    assert (best_of_caps <= uncapped + 1e-9).all() and restart["days on which a capped run was shorter"] >= 1


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **Distances are straight lines times 1.3.** A real network is asymmetric, has one-way streets and rivers,
#   and speeds that depend on the hour. The algorithms take any distance matrix; the numbers would change.
# - **No time windows, pickups or breaks.** Each one is an extra constraint on the same moves. Time windows in
#   particular can erase much of the saving from pure distance optimisation.
# - **No optimality certificate.** The lower bound is loose, and the reference is another heuristic under a time
#   limit. The claim supported here is "close to a strong solver", checked on thirty days.
# - **The dispatcher is a model.** Sweep zones with nearest-stop ordering is a fair description of manual planning,
#   and real dispatchers know things no matrix does. The saving has to be confirmed against GPS traces of actual
#   routes, in a pilot at one depot, before it goes into a budget.
# - **Traffic is simplified.** One day-wide factor and independent leg factors. Real congestion is correlated in
#   space and time, which makes long routes riskier than this simulation says.
# - **The day is known in advance.** Same-day additions and failed deliveries are not modelled.
# - **Costs are assumptions.** The break-even cost of a late parcel is reported so the decision can be re-read
#   with other prices.


# %% tags=["export"]
def table(frame: pd.DataFrame, key: str) -> list[dict]:
    return [{key: k} | {c: float(v) for c, v in row.items()} for k, row in frame.iterrows()]


plan7 = capped(7.0)(PTS, DEMAND, D)
results = {
    "n_stops": N_STOPS,
    "parcels": int(DEMAND.sum()),
    "capacity": CAPACITY,
    "detour": DETOUR,
    "speed": SPEED,
    "stop_min": STOP_MIN,
    "shift_h": SHIFT_H,
    "one_day": table(one_day, "method"),
    "thirty": table(thirty, "method"),
    "robust": table(robust, "method"),
    "caps": table(caps, "plan"),
    "budget": budget.to_dict("list"),
    "restart": {k: float(v) for k, v in restart.items()},
    "breakeven_late_cost": float(breakeven_late_cost),
    "value": {k: float(v) for k, v in value.items()},
    "working_days": WORKING_DAYS,
    "lower_bound": float(LB),
    "exact": {
        "share_optimal": float(np.mean(exact_gap < 1e-9)),
        "mean_excess": float(exact_gap.mean()),
        "worst": float(exact_gap.max()),
    },
    "cap_labels": [cap_label(c) for c in CAPS],
    "cap_ticks": ticks,
    "points": np.round(PTS, 2).tolist(),
    "demand": DEMAND.tolist(),
    "plans": {
        "dispatcher": today,
        "reorder": fixed_order,
        "savings": cw,
        "local_search": ls,
        "ortools": ref,
        "cap7": plan7,
    },
    "days": days[["seed", *KM]].round(2).to_dict("list"),
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds16_routes.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | ortools {version('ortools')} | ran in {time.time() - T0:.0f} s"
)
