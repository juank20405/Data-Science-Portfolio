"""Multi-armed bandits: choosing between versions while the evidence is still coming in.

Each visitor is shown one arm (a version of the page) and answers yes or no. A policy decides which arm the next
visitor gets from what the previous ones did. Three classic policies are written out here, next to the fixed
equal split of an A/B test, and run many times over so that their average behaviour can be compared:

- epsilon-greedy: with probability epsilon pick an arm at random (explore), otherwise the best so far (exploit).
- UCB1: pick the arm whose rate could plausibly be highest, i.e. its mean plus a bonus that shrinks as it is tried.
- Thompson sampling: draw a plausible rate for each arm from what is known about it, and pick the highest draw.

Regret is what the policy gave up: the expected successes of always showing the best arm minus its own.
"""

from __future__ import annotations

import numpy as np
from numba import njit

POLICIES = {"Equal split (A/B test)": 0, "Epsilon-greedy": 1, "UCB1": 2, "Thompson sampling": 3}


@njit(cache=True)
def _simulate(policy, rates, horizon, runs, seed, epsilon, delay, marks):  # pragma: no cover - compiled
    arms = len(rates)
    best = rates.max()
    regret = np.zeros(len(marks))
    pulls = np.zeros((runs, arms))
    wins = np.zeros(runs)
    np.random.seed(seed)
    chosen = np.zeros(horizon, np.int64)
    outcome = np.zeros(horizon, np.int64)
    for r in range(runs):
        n = np.zeros(arms)  # answers seen per arm
        s = np.zeros(arms)  # successes seen per arm
        shown = np.zeros(arms)
        lost, mark = 0.0, 0
        for t in range(horizon):
            if t > delay:  # the answer of an earlier visitor arrives: with no delay, that of the visitor just before
                a0 = chosen[t - 1 - delay]
                n[a0] += 1
                s[a0] += outcome[t - 1 - delay]
            if policy == 0:
                a = t % arms
            elif policy == 1:
                if np.random.random() < epsilon or n.min() == 0:
                    a = np.random.randint(arms)
                else:
                    a = np.argmax(s / n)
            elif policy == 2:
                a = -1
                for k in range(arms):
                    if n[k] == 0:
                        a = k
                        break
                if a < 0:
                    total = n.sum()
                    a = np.argmax(s / n + np.sqrt(2.0 * np.log(total) / n))
            else:
                top = -1.0
                a = 0
                for k in range(arms):
                    draw = np.random.beta(1.0 + s[k], 1.0 + n[k] - s[k])
                    if draw > top:
                        top, a = draw, k
            chosen[t] = a
            outcome[t] = 1 if np.random.random() < rates[a] else 0
            shown[a] += 1
            wins[r] += outcome[t]
            lost += best - rates[a]
            if mark < len(marks) and t + 1 == marks[mark]:
                regret[mark] += lost
                mark += 1
        pulls[r] = shown
    return regret / runs, pulls, wins


def simulate(policy: str, rates: np.ndarray, horizon: int, runs: int = 200, seed: int = 0, epsilon: float = 0.1, delay: int = 0, points: int = 60) -> dict:
    """Run a policy `runs` times over `horizon` visitors whose true success rates per arm are `rates`.

    `delay` is how many visitors pass before an answer is known (a click is immediate, a subscription is not).
    Returns the average regret along the way, how often each arm was shown, and the successes of every run.
    """
    marks = np.unique(np.linspace(1, horizon, points).astype(np.int64))
    regret, pulls, wins = _simulate(POLICIES[policy], np.asarray(rates, float), horizon, runs, seed, epsilon, delay, marks)
    return {
        "visitors": marks,
        "regret": regret,
        "share": pulls.mean(0) / horizon,
        "share_best": float((pulls[:, int(np.argmax(rates))] / horizon).mean()),
        "picked_best": float((pulls.argmax(1) == int(np.argmax(rates))).mean()),
        "successes": wins,
        "pulls": pulls,
    }
