"""Learning to rank: a second stage that reorders the candidates of several recommenders.

Stage one is cheap and wide: each recommender proposes its best titles for an account. Stage two is a model that
looks at every (account, candidate) pair with more information than any single recommender has: what each of them
thinks of the pair, how the title is doing (how often it is finished, how new it is), what the account is like and
how well the two match. It is trained with LambdaMART, gradient-boosted trees whose loss is built around NDCG:
swapping two candidates matters more the higher up the list the swap happens.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse

from . import recommend as rec

LEVEL = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
PAIR_FEATURES = ["share of the account's history in the title's topic", "topic declared at sign-up", "levels apart"]
ITEM_FEATURES = ["title: accounts that started it (log)", "title: started in the last 4 weeks (log)", "title: share of starts that were finished", "title: days since release", "title: minutes"]
USER_FEATURES = ["account: titles started (log)", "account: share finished"]


@dataclass
class Context:
    """Everything the ranker may know at a given day: summaries of the history up to that day, never beyond it."""

    item: np.ndarray  # titles x item features
    user: np.ndarray  # accounts x user features
    user_topic: np.ndarray  # accounts x topics: share of the account's starts in each topic
    item_topic: np.ndarray
    item_level: np.ndarray
    declared_topics: np.ndarray  # accounts x 2
    declared_level: np.ndarray


def context(log: pd.DataFrame, items: pd.DataFrame, users: pd.DataFrame, n_users: int, today: int) -> Context:
    """Summaries of the log before `today`. The finish rate of a title is shrunk towards the average when few started it."""
    log = log[log["day"] < today]
    n_items = len(items)
    topics = {t: k for k, t in enumerate(sorted(items["topic"].unique()))}
    item_topic = items["topic"].map(topics).to_numpy()
    starts = np.bincount(log["item_id"], minlength=n_items)
    recent = np.bincount(log.loc[log["day"] >= today - 28, "item_id"], minlength=n_items)
    done = np.bincount(log["item_id"], weights=log["completed"], minlength=n_items)
    prior = 20.0
    finish = (done + prior * log["completed"].mean()) / (starts + prior)
    item = np.column_stack([np.log1p(starts), np.log1p(recent), finish, np.clip(today - items["release_day"].to_numpy(), 0, 1500), items["minutes"].to_numpy()]).astype(np.float32)
    u_starts = np.bincount(log["user_id"], minlength=n_users)
    u_done = np.bincount(log["user_id"], weights=log["completed"], minlength=n_users)
    user = np.column_stack([np.log1p(u_starts), (u_done + 2.0) / (u_starts + 4.0)]).astype(np.float32)
    by_topic = sparse.csr_matrix((np.ones(len(log), np.float32), (log["user_id"].to_numpy(), item_topic[log["item_id"].to_numpy()])), shape=(n_users, len(topics))).toarray()
    by_topic /= np.maximum(by_topic.sum(1, keepdims=True), 1.0)
    declared = np.full((n_users, 2), -1)
    declared[users["user_id"].to_numpy()] = np.column_stack([users["interest_1"].map(topics), users["interest_2"].map(topics)])
    level = np.full(n_users, 0)
    level[users["user_id"].to_numpy()] = users["declared_level"].map(LEVEL).to_numpy()
    return Context(item, user, by_topic, item_topic, items["level"].map(LEVEL).to_numpy(), declared, level)


def table(models: dict, ctx: Context, users: np.ndarray, seen: sparse.csr_matrix, per_model: int = 30, allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One row per (account, candidate). Returns the features, the account of each row and the title of each row.

    A title is a candidate for an account when it is among the `per_model` best of at least one recommender.
    """
    rows_u, rows_i, parts = [], [], []
    for start in range(0, len(users), rec.BLOCK):
        block = users[start : start + rec.BLOCK]
        scores = {name: rec.standardise(model.scores(block)) for name, model in models.items()}
        mask = np.zeros((len(block), ctx.item.shape[0]), dtype=bool)
        taken = seen[block]
        bu, bi = np.repeat(np.arange(len(block)), np.diff(taken.indptr)), taken.indices
        for s in scores.values():
            if allowed is not None:
                s[:, ~allowed] = -np.inf
            s[bu, bi] = -np.inf
            np.put_along_axis(mask, np.argpartition(s, -per_model, axis=1)[:, -per_model:], True, axis=1)
        u, i = np.nonzero(mask)
        account = block[u]
        from_models = [np.where(np.isfinite(s[u, i]), s[u, i], -5.0) for s in scores.values()]
        pair = [ctx.user_topic[account, ctx.item_topic[i]], (ctx.declared_topics[account] == ctx.item_topic[i][:, None]).any(1), np.abs(ctx.declared_level[account] - ctx.item_level[i])]
        parts.append(np.column_stack([*from_models, *pair, ctx.item[i], ctx.user[account]]).astype(np.float32))
        rows_u.append(account)
        rows_i.append(i)
    return np.vstack(parts), np.concatenate(rows_u), np.concatenate(rows_i)


def feature_names(models: dict) -> list[str]:
    return [f"score of {name}" for name in models] + PAIR_FEATURES + ITEM_FEATURES + USER_FEATURES


def labels(users: np.ndarray, items: np.ndarray, started: sparse.csr_matrix, finished: sparse.csr_matrix) -> np.ndarray:
    """Graded relevance of each row in the weeks that followed: 2 if the account finished the title, 1 if it only started it."""
    key = lambda m: np.sort((m.tocoo().row.astype(np.int64) * m.shape[1] + m.tocoo().col))  # noqa: E731
    asked = users.astype(np.int64) * started.shape[1] + items

    def inside(sorted_keys):
        position = np.searchsorted(sorted_keys, asked).clip(0, len(sorted_keys) - 1)
        return sorted_keys[position] == asked

    return inside(key(started)).astype(np.int32) + inside(key(finished)).astype(np.int32)


def fit(X: np.ndarray, y: np.ndarray, account: np.ndarray, names: list[str], seed: int = 0, rounds: int = 400) -> tuple[lgb.Booster, dict]:
    """LambdaMART with LightGBM. One account in five is held out to decide when to stop adding trees."""
    ids = np.unique(account)
    rng = np.random.default_rng(seed)
    held = np.isin(account, rng.choice(ids, len(ids) // 5, replace=False))
    sizes = lambda rows: np.unique(account[rows], return_counts=True)[1]  # noqa: E731  rows of one account are contiguous
    params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [10], "label_gain": [0, 1, 3], "learning_rate": 0.06, "num_leaves": 31, "min_data_in_leaf": 80,
              "feature_fraction": 0.8, "lambda_l2": 5.0, "seed": seed, "deterministic": True, "force_col_wise": True, "num_threads": 2, "verbose": -1}  # fmt: skip
    train = lgb.Dataset(X[~held], label=y[~held], group=sizes(~held))  # the readable feature names stay outside: LightGBM does not accept colons in them
    valid = lgb.Dataset(X[held], label=y[held], group=sizes(held))
    history: dict = {}
    booster = lgb.train(params, train, num_boost_round=rounds, valid_sets=[valid], valid_names=["held-out accounts"], callbacks=[lgb.early_stopping(30, verbose=False), lgb.record_evaluation(history)])
    return booster, {"ndcg": history["held-out accounts"]["ndcg@10"], "best": booster.best_iteration, "rows": int((~held).sum()), "accounts": int(len(ids) - held.any() * len(ids) // 5)}


class Ranker:
    """The two stages behind one `scores` method, so the ranker can be evaluated and served like any other model."""

    def __init__(self, booster: lgb.Booster, models: dict, ctx: Context, seen: sparse.csr_matrix, per_model: int = 30, allowed: np.ndarray | None = None):
        self.booster, self.models, self.ctx, self.seen, self.per_model, self.allowed = booster, models, ctx, seen, per_model, allowed

    def scores(self, users: np.ndarray) -> np.ndarray:
        X, account, item = table(self.models, self.ctx, users, self.seen, self.per_model, self.allowed)
        out = np.full((len(users), self.ctx.item.shape[0]), -np.inf, dtype=np.float32)
        row = np.searchsorted(users, account) if np.all(np.diff(users) > 0) else pd.Series(np.arange(len(users)), index=users).loc[account].to_numpy()
        out[row, item] = self.booster.predict(X, num_threads=2)
        return out
