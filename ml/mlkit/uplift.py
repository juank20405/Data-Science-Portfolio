"""Uplift: who changes what they do because they were contacted, and how to score a ranking of them.

A response model answers "who will buy?". An uplift model answers "who will buy BECAUSE of the campaign?". Nobody is
ever seen in both worlds, so the effect on one customer cannot be observed; it is estimated by comparing treated and
control customers who look alike. The four learners below do that comparison in four ways.

Every function takes `e`, the chance each customer had of being treated. In a balanced experiment it is 0.5 for all.
When the design holds out a different share in each segment, treated and control customers are a different mix of
segments, and every count is weighted by 1 / e (treated) or 1 / (1 - e) (control) so that both groups describe the
same population again (inverse-probability weighting).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats


def _proba(model, X) -> np.ndarray:
    """Chance of a response from a fitted classifier."""
    return model.predict_proba(X)[:, 1]


def _propensity(e, n: int) -> np.ndarray:
    return np.full(n, 0.5) if e is None else np.asarray(e, dtype=float)


# ----------------------------------------------------------------------------------------------------------- learners
class SLearner:
    """One model for everybody, with 'was contacted' as one more input. Uplift = prediction with it on - with it off."""

    name = "S-learner"

    def __init__(self, make, interactions: bool = False):
        self.make, self.interactions = make, interactions

    def _design(self, X: pd.DataFrame, t) -> pd.DataFrame:
        Z = X.copy()
        Z["contacted"] = np.asarray(t, dtype=float)
        if self.interactions:  # a linear model can only give a different effect to different customers through these
            for column in X.select_dtypes("number").columns:
                Z[f"contacted x {column}"] = Z["contacted"] * X[column].fillna(X[column].median())
        return Z

    def fit(self, X, t, y, e=None):
        self.model = self.make().fit(self._design(X, t), y)
        return self

    def outcomes(self, X) -> tuple[np.ndarray, np.ndarray]:
        n = len(X)
        return _proba(self.model, self._design(X, np.zeros(n))), _proba(self.model, self._design(X, np.ones(n)))

    def predict(self, X, e=None) -> np.ndarray:
        alone, contacted = self.outcomes(X)
        return contacted - alone


class TLearner:
    """Two models: one learns from the control group, one from the treated group. Uplift = their difference."""

    name = "T-learner"

    def __init__(self, make):
        self.make = make

    def fit(self, X, t, y, e=None):
        t, y = np.asarray(t), np.asarray(y)
        self.control = self.make().fit(X[t == 0], y[t == 0])
        self.treated = self.make().fit(X[t == 1], y[t == 1])
        return self

    def outcomes(self, X) -> tuple[np.ndarray, np.ndarray]:
        return _proba(self.control, X), _proba(self.treated, X)

    def predict(self, X, e=None) -> np.ndarray:
        alone, contacted = self.outcomes(X)
        return contacted - alone


class XLearner:
    """Künzel et al. (2019). Step 1: the two models of the T-learner. Step 2: for every treated customer, what
    happened minus what the control model says would have happened alone (and the mirror image for control
    customers). Step 3: two models learn those individual effects, and they are blended with the propensity."""

    name = "X-learner"

    def __init__(self, make, make_effect):
        self.make, self.make_effect = make, make_effect

    def fit(self, X, t, y, e=None):
        t, y = np.asarray(t), np.asarray(y, dtype=float)
        self.base = TLearner(self.make).fit(X, t, y)
        effect_treated = y[t == 1] - _proba(self.base.control, X[t == 1])  # observed - what would have happened alone
        effect_control = _proba(self.base.treated, X[t == 0]) - y[t == 0]  # what would have happened if contacted - observed
        self.from_treated = self.make_effect().fit(X[t == 1], effect_treated)
        self.from_control = self.make_effect().fit(X[t == 0], effect_control)
        return self

    def predict(self, X, e=None) -> np.ndarray:
        g = _propensity(e, len(X))  # where most customers are treated, the estimate built on the control model's errors gets the weight
        return g * self.from_control.predict(X) + (1 - g) * self.from_treated.predict(X)


class ClassTransformation:
    """Jaskowski and Jaroszewicz (2012). One classifier predicts Z = 1 for 'treated and responded' or 'control and did
    not respond'. With both groups weighted to the same size, uplift = 2 x P(Z = 1) - 1."""

    name = "Class transformation"

    def __init__(self, make, weighted: bool = True):
        self.make, self.weighted = make, weighted

    def fit(self, X, t, y, e=None):
        t, y = np.asarray(t), np.asarray(y)
        z = (t == y).astype(int)
        g = _propensity(e, len(X))
        weight = np.where(t == 1, 0.5 / g, 0.5 / (1 - g)) if self.weighted else np.ones(len(X))
        self.model = self.make().fit(X, z, sample_weight=weight)
        return self

    def predict(self, X, e=None) -> np.ndarray:
        return 2 * _proba(self.model, X) - 1


# -------------------------------------------------------------------------------------------- curves for a response model
def gain_curve(y, score) -> pd.DataFrame:
    """Cumulative gain and lift of a ranking: contacting the top x% finds what share of all responders?"""
    y = np.asarray(y, dtype=float)
    order = np.argsort(-np.asarray(score), kind="stable")
    found = np.cumsum(y[order])
    share = np.arange(1, len(y) + 1) / len(y)
    return pd.DataFrame({"share": share, "gain": found / found[-1], "lift": (found / np.arange(1, len(y) + 1)) / y.mean()})


# ----------------------------------------------------------------------------------------- curves for an uplift model
def _order(score, seed: int = 0) -> np.ndarray:
    """Best score first; equal scores in random order, so a ranking with ties is not helped by the order of the file."""
    score = np.asarray(score, dtype=float)
    return np.lexsort((np.random.default_rng(seed).random(len(score)), -score))


def _cumulative(y, t, e, order, count=None) -> dict[str, np.ndarray]:
    """Running totals down the ranking: weighted customers and weighted responders of each group."""
    y, t = np.asarray(y, dtype=float)[order], np.asarray(t)[order]
    g = _propensity(e, len(y))[order]
    c = np.ones(len(y)) if count is None else np.asarray(count, dtype=float)[order]
    w_t, w_c = c * (t == 1) / g, c * (t == 0) / (1 - g)
    return {"k": np.cumsum(c), "n_t": np.cumsum(w_t), "n_c": np.cumsum(w_c), "r_t": np.cumsum(w_t * y), "r_c": np.cumsum(w_c * y)}


def _curves(run: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Share contacted, uplift curve and Qini curve, both in incremental responses per customer of the whole base."""
    n = run["k"][-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_t = np.where(run["n_t"] > 0, run["r_t"] / run["n_t"], 0.0)
        rate_c = np.where(run["n_c"] > 0, run["r_c"] / run["n_c"], 0.0)
        qini = run["r_t"] - np.where(run["n_c"] > 0, run["r_c"] * run["n_t"] / run["n_c"], 0.0)
    uplift = (rate_t - rate_c) * run["k"]
    return run["k"] / n, uplift / n, qini / n


def uplift_curve(y, t, score, e=None, points: int = 200, seed: int = 0) -> pd.DataFrame:
    """One row per cut-off of the ranking.

    uplift: (response rate of the treated in the top - response rate of the control in the top) x customers in the top.
    qini: treated responders in the top - control responders in the top scaled to the size of the treated (Radcliffe).
    Both are divided by the number of customers, so they read as incremental responses per customer of the base, and
    both end at the same point: the average effect of contacting everybody.
    """
    share, uplift, qini = _curves(_cumulative(y, t, e, _order(score, seed)))
    keep = np.unique(np.linspace(0, len(share) - 1, points).round().astype(int))
    frame = pd.DataFrame({"share": share[keep], "uplift": uplift[keep], "qini": qini[keep]})
    return pd.concat([pd.DataFrame({"share": [0.0], "uplift": [0.0], "qini": [0.0]}), frame], ignore_index=True)


def _area(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def auuc(curve: pd.DataFrame) -> float:
    """Area under the uplift curve. Random targeting scores half the average effect; a better ranking scores more."""
    return _area(curve["share"].to_numpy(), curve["uplift"].to_numpy())


def qini_coefficient(curve: pd.DataFrame) -> float:
    """Area between the Qini curve and the straight line of random targeting. Zero = no better than random."""
    x, q = curve["share"].to_numpy(), curve["qini"].to_numpy()
    return _area(x, q - x * q[-1])


def true_curve(effect, score, points: int = 200, seed: int = 0) -> pd.DataFrame:
    """The curve no real team can draw: the same ranking scored with the true effect of every customer (simulator only)."""
    effect = np.asarray(effect, dtype=float)[_order(score, seed)]
    gained = np.cumsum(effect) / len(effect)
    share = np.arange(1, len(effect) + 1) / len(effect)
    keep = np.unique(np.linspace(0, len(share) - 1, points).round().astype(int))
    frame = pd.DataFrame({"share": share[keep], "uplift": gained[keep], "qini": gained[keep]})
    return pd.concat([pd.DataFrame({"share": [0.0], "uplift": [0.0], "qini": [0.0]}), frame], ignore_index=True)


def bootstrap(y, t, e, scores: dict[str, np.ndarray], n_boot: int = 400, bins: int = 100, seed: int = 0) -> dict[str, pd.DataFrame]:
    """AUUC and Qini coefficient of several rankings on the SAME resampled customers, n_boot times.

    Each resample draws customers with replacement. Using the same draw for every ranking makes the comparison
    paired: the luck of the draw moves all rankings together, and what is left is the difference between them.
    The curve is read at `bins` cut-offs, which is enough for an area.
    """
    y, t = np.asarray(y, dtype=np.float32), np.asarray(t)
    g = _propensity(e, len(y)).astype(np.float32)
    n = len(y)
    rng = np.random.default_rng(seed)
    cuts = np.linspace(0, n, bins + 1).round().astype(int)[:-1]
    w_t, w_c = (t == 1) / g, (t == 0) / (1 - g)
    parts = {"k": np.ones(n, dtype=np.float32), "n_t": w_t, "n_c": w_c, "r_t": w_t * y, "r_c": w_c * y}
    orders = {name: _order(score, seed) for name, score in scores.items()}
    out = {"auuc": {name: [] for name in scores}, "qini": {name: [] for name in scores}}
    done = 0
    while done < n_boot:
        size = min(50, n_boot - done)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.float32)  # how many times each customer is drawn
        for name, order in orders.items():
            drawn = counts[:, order]
            run = {key: np.cumsum(np.add.reduceat(drawn * value[order], cuts, axis=1), axis=1, dtype=np.float64) for key, value in parts.items()}
            for b in range(size):
                share, uplift, qini = _curves({key: value[b] for key, value in run.items()})
                share, uplift, qini = np.r_[0.0, share], np.r_[0.0, uplift], np.r_[0.0, qini]
                out["auuc"][name].append(_area(share, uplift))
                out["qini"][name].append(_area(share, qini - share * qini[-1]))
        done += size
    return {measure: pd.DataFrame(values) for measure, values in out.items()}


def compare(draws: pd.DataFrame, a: str, b: str, observed: float, measure: str = "AUUC") -> stats.Result:
    """Is ranking `a` better than ranking `b`? Paired bootstrap of the difference in their areas."""
    diff = (draws[a] - draws[b]).to_numpy()
    lo, hi = np.percentile(diff, [2.5, 97.5])
    below, above = (np.sum(diff <= 0) + 1) / (len(diff) + 1), (np.sum(diff >= 0) + 1) / (len(diff) + 1)
    p = float(min(1.0, 2 * min(below, above)))
    spread = float(diff.std(ddof=1))
    z = observed / spread if spread > 0 else np.inf
    size = "negligible" if abs(z) < 1 else "small" if abs(z) < 2 else "medium" if abs(z) < 4 else "large"
    return stats.Result(
        f"Paired bootstrap of the difference in {measure}", float(z), p, f"difference in {measure}", float(observed), size, ci=(float(lo), float(hi)),
        assumptions=[("customers are independent of each other", True, "one row per account"),
                     ("both rankings are scored on the same resamples", True, f"{len(diff):,} paired draws")],
        extra={"draws": diff, "se": spread},
    )  # fmt: skip


# ----------------------------------------------------------------------------------------------------------- money
def profit_curve(y, t, score, e, value_contacted: float, value_alone: float, cost: float, points: int = 200, seed: int = 0) -> pd.DataFrame:
    """Profit of contacting the top of a ranking instead of nobody, per customer of the base.

    A contacted customer who responds is worth `value_contacted` (the margin after the offer's discount); the same
    customer responding alone would have been worth `value_alone` (full price). Contacting costs `cost` each.
    """
    run = _cumulative(y, t, e, _order(score, seed))
    n = run["k"][-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_t = np.where(run["n_t"] > 0, run["r_t"] / run["n_t"], 0.0)
        rate_c = np.where(run["n_c"] > 0, run["r_c"] / run["n_c"], 0.0)
    profit = (rate_t * value_contacted - rate_c * value_alone - cost) * run["k"] / n
    incremental = (rate_t - rate_c) * run["k"] / n
    keep = np.unique(np.linspace(0, len(profit) - 1, points).round().astype(int))
    frame = pd.DataFrame(
        {"share": run["k"][keep] / n, "profit": profit[keep], "incremental": incremental[keep], "responders": rate_t[keep] * run["k"][keep] / n,
         "alone": rate_c[keep] * run["k"][keep] / n}
    )  # fmt: skip
    return pd.concat([pd.DataFrame({c: [0.0] for c in frame.columns}), frame], ignore_index=True)


def policy_value(y, t, e, chosen, value_contacted: float, value_alone: float, cost: float, count=None) -> dict[str, float]:
    """What a targeting rule is worth, per customer of the base: contact the `chosen` customers, leave the rest alone.

    Measured inside the chosen set with the experiment's two groups (weighted by the design): the response rate if
    contacted, the rate if left alone, and from them the incremental responses and the profit against contacting nobody.
    """
    y, t, chosen = np.asarray(y, dtype=float), np.asarray(t), np.asarray(chosen, dtype=bool)
    g = _propensity(e, len(y))
    c = np.ones(len(y)) if count is None else np.asarray(count, dtype=float)
    w_t, w_c = c * chosen * (t == 1) / g, c * chosen * (t == 0) / (1 - g)
    share = float((c * chosen).sum() / c.sum())
    rate_t = float((w_t * y).sum() / w_t.sum()) if w_t.sum() > 0 else 0.0
    rate_c = float((w_c * y).sum() / w_c.sum()) if w_c.sum() > 0 else 0.0
    return {
        "share": share,
        "responders": rate_t * share,
        "alone": rate_c * share,
        "incremental": (rate_t - rate_c) * share,
        "profit": (rate_t * value_contacted - rate_c * value_alone - cost) * share,
    }


def policy_bootstrap(y, t, e, policies: dict[str, np.ndarray], value_contacted: float, value_alone: float, cost: float, n_boot: int = 400, seed: int = 0) -> pd.DataFrame:
    """Profit per customer of several targeting rules on the same resampled customers (one column per rule)."""
    y, t = np.asarray(y, dtype=np.float32), np.asarray(t)
    g = _propensity(e, len(y)).astype(np.float32)
    n = len(y)
    rng = np.random.default_rng(seed)
    w_t, w_c = (t == 1) / g, (t == 0) / (1 - g)
    columns = []
    for chosen in policies.values():
        chosen = np.asarray(chosen, dtype=np.float32)
        columns += [chosen, chosen * w_t, chosen * w_t * y, chosen * w_c, chosen * w_c * y]
    design = np.column_stack(columns).astype(np.float32)
    out = {name: [] for name in policies}
    done = 0
    while done < n_boot:
        size = min(50, n_boot - done)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.float32)
        sums = counts @ design
        for i, name in enumerate(policies):
            k, n_t, r_t, n_c, r_c = (sums[:, 5 * i + j].astype(float) for j in range(5))
            with np.errstate(divide="ignore", invalid="ignore"):
                rate_t, rate_c = np.where(n_t > 0, r_t / n_t, 0.0), np.where(n_c > 0, r_c / n_c, 0.0)
            out[name] += list((rate_t * value_contacted - rate_c * value_alone - cost) * k / n)
        done += size
    return pd.DataFrame(out)
