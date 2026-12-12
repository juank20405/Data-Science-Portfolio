"""From segments and rules to money: KPIs per segment, the value of tailored offers, and the value of a suggestion at the checkout."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data_gen import simulate as sim

WINDOW_MONTHS = sim.WINDOW_DAYS / sim.MONTH


def kpis(table: pd.DataFrame, after: pd.DataFrame, labels) -> pd.DataFrame:
    """The sales KPIs of each group over the window: revenue, average order value, repurchase frequency, gross margin."""
    g = table.assign(came_back=after["came_back"].to_numpy()).groupby(np.asarray(labels))
    out = pd.DataFrame(
        {
            "members": g.size(),
            "revenue": g["spend"].sum(),
            "gross margin": g["gross_margin"].sum(),
            "visits": g["visits"].sum(),
        }
    )
    out["share of members"] = out["members"] / out["members"].sum()
    out["share of revenue"] = out["revenue"] / out["revenue"].sum()
    out["AOV"] = out["revenue"] / out["visits"]
    out["visits per member per month"] = out["visits"] / out["members"] / WINDOW_MONTHS
    out["margin rate"] = out["gross margin"] / out["revenue"]
    out["gross margin per member per month"] = out["gross margin"] / out["members"] / WINDOW_MONTHS
    out["came back next quarter"] = g["came_back"].mean()
    return out.drop(columns="visits")


def clv(
    margin_per_month: pd.Series, quarterly_retention: pd.Series, months: int = 36, annual_discount: float = 0.10
) -> pd.Series:
    """Customer lifetime value over a horizon: each month's margin, times the chance of still being a member, discounted."""
    monthly_retention, monthly_discount = quarterly_retention ** (1 / 3), (1 + annual_discount) ** (1 / 12)
    t = np.arange(1, months + 1)
    return pd.Series(
        {
            name: float((margin_per_month[name] * monthly_retention[name] ** t / monthly_discount**t).sum())
            for name in margin_per_month.index
        }
    )


def best_offers(labels, effect: np.ndarray) -> dict:
    """For each group, the offer with the largest total effect over its members (what a large enough trial would pick)."""
    labels = np.asarray(labels)
    return {group: int(effect[labels == group].sum(0).argmax()) for group in pd.unique(labels)}


def plan_value(labels, effect: np.ndarray, offers: dict | None = None) -> np.ndarray:
    """Extra margin of each member when every group gets its offer. `effect` is member x offer (the simulator's truth)."""
    labels = np.asarray(labels)
    offers = offers if offers is not None else best_offers(labels, effect)
    return effect[np.arange(len(labels)), pd.Series(labels).map(offers).to_numpy()]


def run_trial(
    labels,
    truth: pd.DataFrame,
    members: np.ndarray,
    next_margin: np.ndarray,
    per_arm: int,
    seed: int,
    usual: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """A trial as the club would run it: in each group, `per_arm` members per offer and as many held out as control.

    The outcome is next-quarter margin (what happened anyway, plus what the offer added). If `usual` is given (each
    member's own margin per quarter before the trial), the outcome is the CHANGE against it, which removes the large
    differences between members that have nothing to do with the offer. Returns the measured lift of each offer in
    each group, the offer picked per group (the largest measured lift) and the rows that took part."""
    rng = np.random.default_rng(seed)
    labels, rows, used = np.asarray(labels), [], []
    outcome = next_margin if usual is None else next_margin - usual
    chosen = {}
    for group in pd.unique(labels):
        pool = rng.permutation(np.flatnonzero(labels == group))
        arms = np.array_split(pool[: per_arm * (len(sim.OFFERS) + 1)], len(sim.OFFERS) + 1)
        control = outcome[arms[-1]]
        lifts = []
        for o, arm in enumerate(arms[:-1]):
            seen = outcome[arm] + sim.pilot(truth, members[arm], np.full(len(arm), o), seed + o)
            lift, se = seen.mean() - control.mean(), np.sqrt(
                seen.var(ddof=1) / len(seen) + control.var(ddof=1) / len(control)
            )
            rows.append((group, sim.OFFERS[o], len(arm), lift, se, lift - 1.96 * se, lift + 1.96 * se))
            lifts.append(lift)
        chosen[group] = int(np.argmax(lifts))
        used.append(pool[: per_arm * (len(sim.OFFERS) + 1)])
    table = pd.DataFrame(rows, columns=["group", "offer", "members", "measured lift", "standard error", "lower", "upper"])
    return table, chosen, np.concatenate(used)


# --------------------------------------------------------------------------------------------- checkout suggestion
def true_uptake(has: np.ndarray, segment: np.ndarray, products: pd.DataFrame, share: np.ndarray) -> np.ndarray:
    """Receipt x product: the true chance that the receipt adds the product when it is suggested (0 if already bought)."""
    base, planted = sim.uptake(products, share)
    chance = np.broadcast_to(base, has.shape).copy()
    for wanted, added, p, only in planted:
        fits = has[:, wanted].all(1) if only is None else has[:, wanted].all(1) & (segment == only)
        chance[fits, added] = np.maximum(chance[fits, added], p)
    pid = {name: i for i, name in enumerate(products["product"])}
    a, b = (pid[s.replace("_", " ")] for s in sim.SUBSTITUTES)
    chance[has[:, a], b], chance[has[:, b], a] = sim.UPTAKE_SUBSTITUTE, sim.UPTAKE_SUBSTITUTE
    chance[has] = 0.0
    return chance


def suggest_by_rules(has: np.ndarray, rules: pd.DataFrame, score: str, fallback: np.ndarray) -> np.ndarray:
    """One suggestion per receipt: the right-hand side of the best-scoring rule whose left-hand side is in the receipt
    and whose right-hand side is not; when no rule applies, the first product of `fallback` the receipt lacks."""
    suggestion = np.full(len(has), -1)
    for a, b in rules.sort_values(score)[["a", "b"]].itertuples(
        index=False
    ):  # worst first, so the best rule has the last word
        fits = has[:, list(a)].all(1) & ~has[:, b]
        suggestion[fits] = b
    return np.where(suggestion >= 0, suggestion, suggest_popular(has, fallback))


def suggest_popular(has: np.ndarray, ranking: np.ndarray) -> np.ndarray:
    """The best seller the receipt does not already have."""
    lacks = ~has[:, ranking]
    return ranking[lacks.argmax(1)]
