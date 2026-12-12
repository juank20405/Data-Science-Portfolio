"""A credit scorecard: bins, weight of evidence (WoE), information value (IV), a logistic regression on the WoE, and points."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


class Scorecard:
    """Fit on training applications only. Numeric columns are cut into bins at quantiles of the training data (a list of
    cut points can be given instead); categories are their own bins; a missing value is its own bin."""

    def __init__(
        self,
        columns: list[str],
        bins: int = 5,
        cuts: dict[str, list[float]] | None = None,
        pdo: float = 20.0,
        base_score: float = 600.0,
        base_odds: float = 30.0,
    ):
        self.columns, self.bins, self.cuts, self.pdo, self.base_score, self.base_odds = (
            columns,
            bins,
            dict(cuts or {}),
            pdo,
            base_score,
            base_odds,
        )

    def _bin(self, X: pd.DataFrame, col: str) -> pd.Series:
        s = X[col]
        if col in self.edges_:
            label = pd.cut(s, self.edges_[col], include_lowest=True).astype(str)
            return label.where(s.notna(), "missing")
        return s.astype(str).where(s.notna(), "missing")

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Scorecard":
        y = np.asarray(y)
        self.edges_, tables = {}, []
        for col in self.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                inner = self.cuts.get(col) or list(
                    np.unique(np.quantile(X[col].dropna(), np.linspace(0, 1, self.bins + 1))[1:-1])
                )
                self.edges_[col] = [-np.inf, *inner, np.inf]
            b = self._bin(X, col)
            t = pd.DataFrame({"bin": b, "bad": y}).groupby("bin")["bad"].agg(n="size", bad="sum")
            t["good"] = t["n"] - t["bad"]
            share_good, share_bad = (t["good"] + 0.5) / (t["good"].sum() + 0.5 * len(t)), (t["bad"] + 0.5) / (
                t["bad"].sum() + 0.5 * len(t)
            )
            t["woe"] = np.log(share_good / share_bad)  # positive: more good payers than average in this bin
            t["iv"] = (share_good - share_bad) * t["woe"]
            t["bad rate"] = t["bad"] / t["n"]
            if col in self.edges_:  # keep numeric bins in their natural order
                order = pd.cut(
                    pd.Series(self.edges_[col][1:-1] + [self.edges_[col][-2] + 1] if len(self.edges_[col]) > 2 else [0.0]),
                    self.edges_[col],
                    include_lowest=True,
                ).astype(str)
                t = t.reindex([o for o in pd.unique(order) if o in t.index] + [i for i in t.index if i == "missing"])
            tables.append(t.assign(column=col).reset_index())
        self.table_ = pd.concat(tables, ignore_index=True)
        self.iv_ = self.table_.groupby("column", sort=False)["iv"].sum()
        W = self.woe(X)
        self.model_ = LogisticRegression(C=1e4, max_iter=500).fit(W, y)
        factor = self.pdo / np.log(2)
        offset = self.base_score - factor * np.log(self.base_odds)
        beta = pd.Series(self.model_.coef_[0], index=self.columns)
        # the model predicts log-odds of BAD; points rise with the odds of being good
        self.table_["points"] = (
            (
                -(self.table_["column"].map(beta) * self.table_["woe"] + self.model_.intercept_[0] / len(self.columns))
                * factor
                + offset / len(self.columns)
            )
            .round()
            .astype(int)
        )
        self.factor_, self.offset_ = factor, offset
        return self

    def woe(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.columns:
            lookup = self.table_[self.table_["column"] == col].set_index("bin")["woe"]
            out[col] = self._bin(X, col).map(lookup).fillna(0.0).to_numpy()
        return pd.DataFrame(out, index=X.index)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self.woe(X))[:, 1]

    def points(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.columns:
            lookup = self.table_[self.table_["column"] == col].set_index("bin")["points"]
            out[col] = self._bin(X, col).map(lookup).to_numpy()
        return pd.DataFrame(out, index=X.index)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.points(X).sum(axis=1).to_numpy()
