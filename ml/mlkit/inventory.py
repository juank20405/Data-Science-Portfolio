"""Inventory: what an ordering rule does to shelves and money, and a small shop where an agent learns to order.

Part 1 runs an order-up-to rule over many store-products at once and turns the result into the KPIs of operations:
fill rate, OTIF, inventory turnover, days of inventory, the cost of stock-outs and the cost of holding stock.

Part 2 is one product in one shop, small enough to solve exactly. The same problem is then handed to the classic
(s, S) rule, to Q-learning and to a policy-gradient agent, and all of them are measured against the exact optimum.
Every policy is scored without simulation noise: the shop is a Markov chain, so the long-run cost of a policy is computed
from its stationary distribution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import stats as st


# ============================================================================================ part 1: order-up-to at scale
def run_order_up_to(
    demand: np.ndarray, levels: np.ndarray, start_stock: np.ndarray, lead_time: int = 2, review: int = 7
) -> dict[str, np.ndarray]:
    """Simulate a periodic-review rule. Day 0 is an order day; orders go out before opening every `review` days and arrive
    before opening `lead_time` days later. `levels[:, j]` is the stock each series is brought up to by order j.
    Sales that find the shelf empty are lost."""
    demand = np.asarray(demand, dtype=np.int64)
    n, days = demand.shape
    sold, lost, on_hand = (np.zeros((n, days), dtype=np.int64) for _ in range(3))
    ordered = np.zeros((n, levels.shape[1]), dtype=np.int64)
    stock, coming, order = np.asarray(start_stock, dtype=np.int64).copy(), np.zeros(n, dtype=np.int64), 0
    for t in range(days):
        if t % review == lead_time % review and t >= lead_time:
            stock, coming = stock + coming, np.zeros(n, dtype=np.int64)
        if t % review == 0:
            coming = np.maximum(0, np.ceil(levels[:, order]).astype(np.int64) - stock)
            ordered[:, order] = coming
            order += 1
        sold[:, t] = np.minimum(demand[:, t], stock)
        lost[:, t] = demand[:, t] - sold[:, t]
        stock = stock - sold[:, t]
        on_hand[:, t] = stock
    return {"sold": sold, "lost": lost, "on_hand": on_hand, "ordered": ordered}


def kpis(run: dict, price: np.ndarray, unit_cost: np.ndarray, holding_rate: float, goodwill: float) -> dict[str, float]:
    """The operations KPIs of one simulated period. `price` is (series x days); `unit_cost` has one value per series."""
    sold, lost, on_hand = run["sold"], run["lost"], run["on_hand"]
    wanted = sold + lost
    days = sold.shape[1]
    cost = np.asarray(unit_cost, float)[:, None]
    lines = wanted > 0
    stock_value = (on_hand * cost).sum(0).mean()
    cogs_year = (sold * cost).sum() * 365 / days
    stockout_cost = float((lost * (price - cost + goodwill * price)).sum())
    holding_cost = float((on_hand * cost * holding_rate).sum())
    turnover = float(cogs_year / stock_value)
    return {
        "fill rate": float(sold.sum() / wanted.sum()),
        "OTIF": float((lost[lines] == 0).mean()),
        "inventory turnover": turnover,
        "days of inventory": 365 / turnover,
        "cost of stock-outs": stockout_cost,
        "cost of holding stock": holding_cost,
        "total cost": stockout_cost + holding_cost,
        "units lost": float(lost.sum()),
        "average stock value": float(stock_value),
    }


def cost_per_series(
    run: dict, price: np.ndarray, unit_cost: np.ndarray, holding_rate: float, goodwill: float
) -> np.ndarray:
    """Stock-out cost plus holding cost of each series over the period (for intervals and paired comparisons)."""
    cost = np.asarray(unit_cost, float)[:, None]
    return (run["lost"] * (price - cost + goodwill * price)).sum(1) + (run["on_hand"] * cost * holding_rate).sum(1)


# ====================================================================================== part 2: one product in one shop
@dataclass
class Shop:
    """One product, ordered every evening and delivered before opening. Everything an agent can know about its world."""

    max_stock: int = 60  # what fits on the shelf and in the back room
    pack: int = 8  # units in a case
    max_packs: int = 5  # the most cases one order may ask for
    order_cost: float = 6.0  # paid every time a delivery is made, whatever its size
    holding: float = 0.03  # per unit left at closing time, per day
    penalty: float = 1.50  # per unit a customer wanted and did not find
    mean: float = 9.0  # average units wanted on an average day
    week: tuple = (0.88, 0.86, 0.90, 0.96, 1.14, 1.28, 0.98)  # Monday to Sunday
    actions: int = field(init=False)

    def __post_init__(self) -> None:
        self.actions = self.max_packs + 1

    def tables(self) -> tuple[np.ndarray, np.ndarray]:
        """Expected cost and transition probabilities: cost[x, d, a], move[x, d, a, x'] for stock x at closing time,
        weekday d of the next day and a cases ordered. The weekday always moves on by one."""
        m = self.max_stock
        cost = np.zeros((m + 1, 7, self.actions))
        move = np.zeros((m + 1, 7, self.actions, m + 1))
        for d in range(7):
            pmf = st.poisson.pmf(np.arange(4 * m), self.mean * self.week[d])
            for x in range(m + 1):
                for a in range(self.actions):
                    packs = min(a, (m - x) // self.pack)
                    stock = x + packs * self.pack
                    wanted = np.arange(len(pmf))
                    sold = np.minimum(wanted, stock)
                    left = stock - sold
                    cost[x, d, a] = self.order_cost * (packs > 0) + pmf @ (
                        self.holding * left + self.penalty * (wanted - sold)
                    )
                    np.add.at(move[x, d, a], left, pmf)
                    move[x, d, a] /= move[x, d, a].sum()
        return cost, move


def average_cost(policy: np.ndarray, cost: np.ndarray, move: np.ndarray) -> float:
    """Long-run cost per day of a policy. `policy` is either a table of actions [x, d] or of probabilities [x, d, a]."""
    m1, _, n_actions = cost.shape
    probs = np.eye(n_actions)[policy] if policy.ndim == 2 else policy
    step_cost = (probs * cost).sum(2)  # [x, d]
    step_move = np.einsum("xda,xday->xdy", probs, move)  # [x, d, x']
    dist = np.full((m1, 7), 1 / (m1 * 7))
    for _ in range(4000):  # power iteration on the chain (x, d) -> (x', d + 1)
        new = np.zeros_like(dist)
        for d in range(7):
            new[:, (d + 1) % 7] = dist[:, d] @ step_move[:, d, :]
        if np.abs(new - dist).max() < 1e-12:
            dist = new
            break
        dist = new
    return float((dist * step_cost).sum())


def optimal_policy(cost: np.ndarray, move: np.ndarray, gamma: float = 0.999, sweeps: int = 6000) -> np.ndarray:
    """The best possible policy, by value iteration: possible only because this small world is fully known."""
    m1 = cost.shape[0]
    value = np.zeros((m1, 7))
    for _ in range(sweeps):
        nxt = np.roll(value, -1, axis=1)  # the value on weekday d + 1, aligned with d
        q = cost + gamma * np.einsum("xday,yd->xda", move, nxt)
        new = q.min(2)
        if np.abs(new - value).max() < 1e-9:
            value = new
            break
        value = new
    return q.argmin(2)


def s_S_policy(s: int, S: int, shop: Shop) -> np.ndarray:
    """The classic rule: when the stock at closing time is at or below s, order up to S (in whole cases); otherwise order nothing."""
    x = np.arange(shop.max_stock + 1)
    packs = np.where(x <= s, np.clip(np.round((S - x) / shop.pack), 1, shop.max_packs), 0).astype(int)
    return np.repeat(packs[:, None], 7, axis=1)


def tune_s_S(shop: Shop, cost: np.ndarray, move: np.ndarray) -> tuple[int, int, float, np.ndarray]:
    """Try every (s, S) and keep the cheapest. Returns s, S, its cost per day and the whole grid of costs."""
    m = shop.max_stock
    grid = np.full((m + 1, m + 1), np.nan)
    for s in range(0, m // 2 + 1):
        for S in range(s + 1, m + 1):
            grid[s, S] = average_cost(s_S_policy(s, S, shop), cost, move)
    s, S = np.unravel_index(np.nanargmin(grid), grid.shape)
    return int(s), int(S), float(grid[s, S]), grid


@njit(cache=True)
def _step(
    x: int, d: int, a: int, lam: np.ndarray, max_stock: int, pack: int, order_cost: float, holding: float, penalty: float
):
    packs = min(a, (max_stock - x) // pack)
    stock = x + packs * pack
    wanted = np.random.poisson(lam[d])
    sold = min(wanted, stock)
    left = stock - sold
    return left, (d + 1) % 7, (order_cost if packs > 0 else 0.0) + holding * left + penalty * (wanted - sold)


@njit(cache=True)
def _q_learning(
    lam,
    max_stock,
    pack,
    n_actions,
    order_cost,
    holding,
    penalty,
    steps,
    gamma,
    start_value,
    eps_end,
    explore_share,
    snapshots,
    seed,
):
    np.random.seed(seed)
    q = np.full((max_stock + 1, 7, n_actions), start_value)
    visits = np.zeros((max_stock + 1, 7, n_actions))
    kept = np.zeros((snapshots, max_stock + 1, 7), dtype=np.int64)
    every = steps // snapshots
    x, d = max_stock // 2, 0
    for t in range(steps):
        eps = max(eps_end, 1.0 - (1.0 - eps_end) * t / (explore_share * steps))
        if np.random.random() < eps:
            a = np.random.randint(n_actions)
        else:
            a = int(np.argmin(q[x, d]))
        x2, d2, cost = _step(x, d, a, lam, max_stock, pack, order_cost, holding, penalty)
        visits[x, d, a] += 1
        alpha = max(0.01, 1.0 / visits[x, d, a] ** 0.6)
        q[x, d, a] += alpha * (cost + gamma * q[x2, d2].min() - q[x, d, a])
        x, d = x2, d2
        if (t + 1) % every == 0:
            for i in range(max_stock + 1):
                for j in range(7):
                    kept[(t + 1) // every - 1, i, j] = np.argmin(q[i, j])
    return q, kept, visits


def q_learning(
    shop: Shop,
    steps: int = 2_000_000,
    gamma: float = 0.95,
    start_value: float = 60.0,
    eps_end: float = 0.05,
    explore_share: float = 0.6,
    snapshots: int = 40,
    seed: int = 0,
):
    """Tabular Q-learning. The agent only sees (stock, weekday), tries an order, pays the cost and updates one cell of its table:
    Q[state, order] moves towards cost + gamma x the best Q of the state it landed in. `start_value` is what every cell holds
    before any experience. Returns the table, the greedy policy at `snapshots` moments of the training, and the visit counts.
    """
    lam = shop.mean * np.array(shop.week)
    return _q_learning(
        lam,
        shop.max_stock,
        shop.pack,
        shop.actions,
        shop.order_cost,
        shop.holding,
        shop.penalty,
        steps,
        gamma,
        start_value,
        eps_end,
        explore_share,
        snapshots,
        seed,
    )


@njit(cache=True)
def _policy_gradient(
    lam, max_stock, pack, n_actions, order_cost, holding, penalty, episodes, length, gamma, rate, critic, snapshots, seed
):
    np.random.seed(seed)
    theta = np.zeros((max_stock + 1, 7, n_actions))
    value = np.zeros((max_stock + 1, 7))
    seen = np.zeros((max_stock + 1, 7))
    kept = np.zeros((snapshots, max_stock + 1, 7, n_actions))
    every = episodes // snapshots
    xs, ds, acts = (
        np.zeros(length + 1, dtype=np.int64),
        np.zeros(length + 1, dtype=np.int64),
        np.zeros(length, dtype=np.int64),
    )
    costs = np.zeros(length)
    for e in range(episodes):
        x, d = np.random.randint(max_stock + 1), np.random.randint(7)
        for t in range(length):
            z = theta[x, d] - theta[x, d].max()
            p = np.exp(z) / np.exp(z).sum()
            u, a, c = np.random.random(), 0, p[0]
            while u > c and a < n_actions - 1:
                a += 1
                c += p[a]
            xs[t], ds[t], acts[t] = x, d, a
            x, d, costs[t] = _step(x, d, a, lam, max_stock, pack, order_cost, holding, penalty)
        xs[length], ds[length] = x, d
        g = 0.0
        for t in range(length - 1, -1, -1):
            i, j, a = xs[t], ds[t], acts[t]
            seen[i, j] += 1
            if critic:  # judge the order by the next step only: cost paid + what the critic expects from the next state
                target = costs[t] + gamma * value[xs[t + 1], ds[t + 1]]
                advantage = value[i, j] - target
                value[i, j] += (target - value[i, j]) * max(0.02, 1.0 / seen[i, j] ** 0.6)
            else:  # judge the order by everything that followed in the episode
                g = costs[t] + gamma * g
                value[i, j] += (g - value[i, j]) / min(seen[i, j], 200.0)
                advantage = value[i, j] - g
            z = theta[i, j] - theta[i, j].max()
            p = np.exp(z) / np.exp(z).sum()
            for k in range(n_actions):  # positive advantage (cheaper than usual from here): make this order more likely
                theta[i, j, k] += rate * advantage * ((1.0 if k == a else 0.0) - p[k])
        if (e + 1) % every == 0:
            for i in range(max_stock + 1):
                for j in range(7):
                    z = theta[i, j] - theta[i, j].max()
                    kept[(e + 1) // every - 1, i, j] = np.exp(z) / np.exp(z).sum()
    return theta, kept


def policy_gradient(
    shop: Shop,
    episodes: int = 100_000,
    length: int = 28,
    gamma: float = 0.95,
    rate: float = 0.02,
    critic: bool = False,
    snapshots: int = 40,
    seed: int = 0,
):
    """Policy gradient. The agent keeps a preference for every order in every state and turns them into probabilities.
    After each episode it makes more likely the orders that were followed by a lower cost than usual, and less likely the others.
    `critic=False` is REINFORCE with a baseline (an order is judged by all the cost that followed in the episode);
    `critic=True` is a one-step actor-critic (an order is judged by the next cost plus a learned estimate of the rest).
    Returns the preferences and the policy (probabilities) at `snapshots` moments of the training."""
    lam = shop.mean * np.array(shop.week)
    return _policy_gradient(
        lam,
        shop.max_stock,
        shop.pack,
        shop.actions,
        shop.order_cost,
        shop.holding,
        shop.penalty,
        episodes,
        length,
        gamma,
        rate,
        critic,
        snapshots,
        seed,
    )
