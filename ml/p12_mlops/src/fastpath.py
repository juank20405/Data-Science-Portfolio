"""The same fitted pipeline, compiled to plain arithmetic for one customer at a time.

The scikit-learn pipeline is written for tables. Asked for one row, it still builds a DataFrame, checks column
types and walks five transformers: milliseconds of overhead for a few dozen multiplications. `compile_pipeline`
reads the numbers the fitted pipeline learned (clipping limits, medians, means and scales, category lists, city
rates, weights) and returns a scorer that does the same arithmetic on a dictionary. A test in the notebook checks
that both give the same probability on thousands of customers, missing values included.
"""
from __future__ import annotations

import math

import numpy as np

from p01_retention.src import features as F


def _engineered(row: dict) -> dict:
    """The seven hand-built columns of ML-01 (`add_features`), for one customer."""
    hours, charge, tenure = row["hours_watched_30d"], row["monthly_charge"], row["tenure_months"]
    return {"tickets_per_year": 12 * row["support_tickets_90d"] / max(tenure, 3), "charge_per_profile": charge / row["n_profiles"],
            "hours_per_dollar": hours / charge, "barely_watching": float(hours < 3), "log_hours": math.log1p(hours), "log_tenure": math.log1p(tenure),
            "new_and_hit": float(row["contract"] == "Monthly" and row["price_increase_pct"] >= 10 and tenure < 6)}


class FastScorer:
    def __init__(self, pipeline):
        columns = pipeline.named_steps["prepare"].named_steps["columns"]
        num, model = columns.named_transformers_["num"], pipeline.named_steps["model"]
        self.numeric = F.NUMERIC + F.ENGINEERED
        self.low, self.high = num.named_steps["clip"].low_, num.named_steps["clip"].high_
        fill = num.named_steps["fill"]
        self.median, self.flagged = fill.statistics_, list(fill.indicator_.features_)
        self.mean, self.scale = num.named_steps["scale"].mean_, num.named_steps["scale"].scale_
        self.ordinal = [{v: float(i) for i, v in enumerate(cats)} for cats in columns.named_transformers_["ord"].categories_]
        hot = columns.named_transformers_["hot"]
        self.hot = [(name, [c for j, c in enumerate(cats) if drop is None or j != drop])
                    for name, cats, drop in zip(F.ONEHOT, hot.categories_, hot.drop_idx_)]
        tgt = columns.named_transformers_["tgt"]
        rate = tgt.named_steps["rate"]
        self.city = dict(zip(rate.categories_[0], np.ravel(rate.encodings_[0])))
        self.city_default = float(np.ravel(rate.target_mean_)[0])
        self.city_mean, self.city_scale = float(tgt.named_steps["scale"].mean_[0]), float(tgt.named_steps["scale"].scale_[0])
        self.weights, self.intercept = model.coef_[0], float(model.intercept_[0])

    def prepare(self, row: dict) -> np.ndarray:
        """One customer as the row of numbers the model multiplies. Same order as the pipeline's matrix."""
        full = {**row, **_engineered(row)}
        raw = np.array([np.nan if full[c] is None else full[c] for c in self.numeric], float)
        missing = np.isnan(raw)
        filled = np.where(missing, self.median, np.clip(raw, self.low, self.high))
        numbers = (np.concatenate([filled, missing[self.flagged].astype(float)]) - self.mean) / self.scale
        rest = [float(row[c]) for c in F.BINARY] + [codes[row[c]] for codes, c in zip(self.ordinal, F.ORDINAL)]
        for name, kept in self.hot:
            rest.extend(float(row[name] == value) for value in kept)
        rest.append((self.city.get(row["city"], self.city_default) - self.city_mean) / self.city_scale)
        return np.concatenate([numbers, rest])

    def score(self, row: dict) -> float:
        return 1.0 / (1.0 + math.exp(-(float(self.prepare(row) @ self.weights) + self.intercept)))


def compile_pipeline(pipeline) -> FastScorer:
    return FastScorer(pipeline)
