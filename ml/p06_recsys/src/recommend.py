"""Recommenders for implicit feedback: every one answers the same question, "score every title for these accounts".

All models share one interface, `scores(users) -> (accounts x titles)`, so that the same code ranks, evaluates and
builds candidate lists for any of them. The interaction matrix has one row per account and one column per title;
a cell holds 1 when the account started the title (2 when it finished it, where a model wants that).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

BLOCK = 4_000  # accounts scored at a time: 4,000 x 5,000 scores fit comfortably in memory


def matrix(log: pd.DataFrame, n_users: int, n_items: int, finished_counts: float = 1.0) -> sparse.csr_matrix:
    """Accounts x titles. A started title is 1; a finished one is `finished_counts`."""
    value = np.where(log["completed"].to_numpy(), finished_counts, 1.0).astype(np.float32)
    out = sparse.csr_matrix((value, (log["user_id"].to_numpy(), log["item_id"].to_numpy())), shape=(n_users, n_items))
    out.sum_duplicates()
    return out


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """The k best titles of each row, best first."""
    part = np.argpartition(scores, -k, axis=1)[:, -k:]
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1)
    return np.take_along_axis(part, order, 1)


def recommend(model, users: np.ndarray, k: int, seen: sparse.csr_matrix | None = None, allowed: np.ndarray | None = None) -> np.ndarray:
    """Top-k titles for each account. Titles in `seen` (already started) and outside `allowed` are never recommended."""
    out = np.empty((len(users), k), dtype=np.int32)
    for start in range(0, len(users), BLOCK):
        block = users[start : start + BLOCK]
        scores = model.scores(block)
        if allowed is not None:
            scores[:, ~allowed] = -np.inf
        if seen is not None:
            rows = seen[block]
            scores[np.repeat(np.arange(len(block)), np.diff(rows.indptr)), rows.indices] = -np.inf
        out[start : start + BLOCK] = top_k(scores, k)
    return out


# --------------------------------------------------------------------------------------------------- no personalising
class Popular:
    """The same ranking for everybody: titles by how many accounts started them (optionally in the last days only)."""

    def __init__(self, counts: np.ndarray):
        self.item_scores = counts.astype(np.float32)

    def scores(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.item_scores, (len(users), 1))


class TopicPopular:
    """Popular titles, weighted by how much of the account's own history falls in each topic. A strong simple heuristic."""

    def __init__(self, R: sparse.csr_matrix, item_topic: np.ndarray, counts: np.ndarray, smooth: float = 0.5):
        n_topics = item_topic.max() + 1
        onehot = sparse.csr_matrix((np.ones(len(item_topic), np.float32), (np.arange(len(item_topic)), item_topic)), shape=(len(item_topic), n_topics))
        self.user_topic = (R > 0).astype(np.float32) @ onehot  # accounts x topics: titles started per topic
        self.item_topic, self.counts, self.smooth = item_topic, np.log1p(counts).astype(np.float32), smooth

    def scores(self, users: np.ndarray) -> np.ndarray:
        mix = np.asarray(self.user_topic[users].todense(), dtype=np.float32)
        mix = (mix + self.smooth / mix.shape[1]) / (mix.sum(1, keepdims=True) + self.smooth)
        return np.log(mix[:, self.item_topic]) + self.counts[None, :]


# --------------------------------------------------------------------------------------------- neighbours (memory-based)
def cosine_items(R: sparse.csr_matrix, keep: int = 50, shrink: float = 10.0) -> sparse.csr_matrix:
    """Title-to-title similarity: cosine between their columns, shrunk when few accounts support it, top `keep` kept."""
    B = (R > 0).astype(np.float32).tocsc()
    co = (B.T @ B).toarray()  # accounts that started both
    norm = np.sqrt(np.diag(co))
    sim = co / (np.outer(norm, norm) + 1e-9) * (co / (co + shrink))
    np.fill_diagonal(sim, 0.0)
    cut = np.partition(sim, -keep, axis=1)[:, -keep][:, None]
    sim[sim < cut] = 0.0
    return sparse.csr_matrix(sim.astype(np.float32))


class ItemKNN:
    """Item-item collaborative filtering: a title scores high when it resembles the titles the account started."""

    def __init__(self, R: sparse.csr_matrix, keep: int = 50, shrink: float = 10.0):
        self.R = (R > 0).astype(np.float32).tocsr()
        self.similarity = cosine_items(R, keep, shrink)

    def scores(self, users: np.ndarray) -> np.ndarray:
        return (self.R[users] @ self.similarity).toarray()


class UserKNN:
    """User-user collaborative filtering: titles started by the accounts whose history most resembles this one."""

    def __init__(self, R: sparse.csr_matrix, neighbours: int = 50):
        self.R = (R > 0).astype(np.float32).tocsr()
        norm = np.sqrt(np.asarray(self.R.sum(1)).ravel())
        self.unit = sparse.diags(1.0 / np.maximum(norm, 1e-9)).astype(np.float32) @ self.R
        self.unit_t = self.unit.T.tocsr()
        self.neighbours = neighbours

    def scores(self, users: np.ndarray) -> np.ndarray:
        out = np.zeros((len(users), self.R.shape[1]), dtype=np.float32)
        for start in range(0, len(users), 500):  # the similarity block is accounts x ALL accounts: this is what does not scale
            block = users[start : start + 500]
            sim = (self.unit[block] @ self.unit_t).toarray()
            sim[np.arange(len(block)), block] = 0.0
            cut = np.partition(sim, -self.neighbours, axis=1)[:, -self.neighbours][:, None]
            sim[sim < cut] = 0.0
            out[start : start + 500] = (sparse.csr_matrix(sim) @ self.R).toarray()
        return out


# ---------------------------------------------------------------------------------------------- factors (model-based)
class SVD:
    """Truncated SVD of the interaction matrix: every account and title becomes a short vector; score = their product."""

    def __init__(self, R: sparse.csr_matrix, factors: int = 32, seed: int = 0):
        B = (R > 0).astype(np.float32)
        weight = np.log(R.shape[0] / (1.0 + np.asarray(B.sum(0)).ravel()))  # a title everybody starts says little about taste
        U, s, Vt = randomized_svd(B @ sparse.diags(weight.astype(np.float32)), n_components=factors, n_iter=4, random_state=seed)
        self.user, self.item, self.singular = (U * s).astype(np.float32), Vt.T.astype(np.float32), s

    def scores(self, users: np.ndarray) -> np.ndarray:
        return self.user[users] @ self.item.T


@njit(parallel=True, fastmath=True, cache=True)
def _solve_side(indptr, indices, data, other, gram, reg, out):  # pragma: no cover - compiled
    """One half-step of ALS: with the other side fixed, each row's vector is the solution of a small linear system."""
    n, f = out.shape
    for u in prange(n):
        if indptr[u] == indptr[u + 1]:
            out[u, :] = 0.0
            continue
        A = gram.copy()
        b = np.zeros(f)
        for p in range(indptr[u], indptr[u + 1]):
            y = other[indices[p]]
            c = data[p]  # confidence above 1
            for a in range(f):
                b[a] += (1.0 + c) * y[a]
                ya = c * y[a]
                for d in range(f):
                    A[a, d] += ya * y[d]
        for a in range(f):
            A[a, a] += reg
        out[u, :] = np.linalg.solve(A, b)


class ALS:
    """Matrix factorisation for implicit feedback (Hu, Koren and Volinsky, 2008), fitted by alternating least squares.

    Every cell of the matrix is a preference (1 if started, 0 if not) held with a confidence: 1 for the cells that are
    empty, 1 + alpha for a started title (more for a finished one). The loss is a weighted squared error plus a penalty
    on the size of the vectors. With the titles fixed, each account's best vector solves a small linear system, and the
    other way round; the two are alternated.
    """

    def __init__(self, R: sparse.csr_matrix, factors: int = 16, reg: float = 8.0, alpha: float = 12.0, iterations: int = 8, seed: int = 0, start: "ALS | None" = None):
        C = (R * alpha).astype(np.float64).tocsr()
        Ct = C.T.tocsr()
        rng = np.random.default_rng(seed)
        if start is None:
            self.user = np.zeros((R.shape[0], factors))
            self.item = rng.normal(scale=0.1, size=(R.shape[1], factors))
        else:  # continue from a fit on less data: accounts and titles keep their vectors
            self.user, self.item = start.user.astype(np.float64).copy(), start.item.astype(np.float64).copy()
        self.loss = []
        for _ in range(iterations):
            _solve_side(C.indptr, C.indices, C.data, self.item, self.item.T @ self.item, reg, self.user)
            _solve_side(Ct.indptr, Ct.indices, Ct.data, self.user, self.user.T @ self.user, reg, self.item)
            self.loss.append(self._loss(C, reg))
        self.user, self.item = self.user.astype(np.float32), self.item.astype(np.float32)

    def _loss(self, C: sparse.csr_matrix, reg: float) -> float:
        """The quantity ALS lowers at every half-step (per cell of the matrix)."""
        gram_u, gram_i = self.user.T @ self.user, self.item.T @ self.item
        all_cells = float((gram_u * gram_i).sum())  # sum over every cell of (prediction)^2
        rows = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
        pred = np.einsum("nf,nf->n", self.user[rows], self.item[C.indices])
        filled = float(((1.0 + C.data) * (1.0 - pred) ** 2 - pred**2).sum())
        penalty = reg * float((self.user**2).sum() + (self.item**2).sum())
        return (all_cells + filled + penalty) / (C.shape[0] * C.shape[1])

    def scores(self, users: np.ndarray) -> np.ndarray:
        return self.user[users] @ self.item.T


# -------------------------------------------------------------------------------------------------------- content
def content_vectors(items: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """What the catalogue says about each title, as numbers: topic, area, level, format and length. One row per title."""
    length = pd.cut(items["minutes"], [0, 45, 90, 180, 10_000], labels=["under 45 min", "45 to 90 min", "90 to 180 min", "over 3 hours"])
    blocks = {"topic": (items["topic"], 1.0), "area": (items["area"], 0.6), "level": (items["level"], 0.5), "format": (items["format"], 0.3), "length": (length, 0.3)}
    parts, names = [], []
    for name, (column, weight) in blocks.items():
        dummies = pd.get_dummies(column).astype(np.float32)
        parts.append(dummies.to_numpy() * weight)
        names += [f"{name}: {c}" for c in dummies.columns]
    X = np.hstack(parts)
    return X / np.linalg.norm(X, axis=1, keepdims=True), names


class Content:
    """Content-based: an account's profile is the average of the titles it started (plus what it said when it signed up).

    It needs no other account's behaviour, so it can recommend a title nobody has started yet and serve an account
    with no history, from the interests it declared.
    """

    def __init__(self, R: sparse.csr_matrix, X: np.ndarray, declared: np.ndarray, declared_weight: float = 2.0):
        self.X = X
        history = R @ X  # sum of the vectors of the titles started (finished ones count more when R says so)
        self.profile = history + declared_weight * declared
        self.profile /= np.maximum(np.linalg.norm(self.profile, axis=1, keepdims=True), 1e-9)
        self.profile = self.profile.astype(np.float32)

    def scores(self, users: np.ndarray) -> np.ndarray:
        return self.profile[users] @ self.X.T


def declared_profile(users: pd.DataFrame, items: pd.DataFrame, names: list[str], n_users: int) -> np.ndarray:
    """The sign-up form turned into a vector in the same space as the titles: two interests and a level."""
    out = np.zeros((n_users, len(names)), dtype=np.float32)
    column = {name: j for j, name in enumerate(names)}
    area_of = items.drop_duplicates("topic").set_index("topic")["area"]
    ids = users["user_id"].to_numpy()
    for field, weight in (("interest_1", 1.0), ("interest_2", 0.7)):
        out[ids, users[field].map(lambda t: column[f"topic: {t}"]).to_numpy()] += weight
        out[ids, users[field].map(lambda t: column[f"area: {area_of[t]}"]).to_numpy()] += 0.6 * weight
    out[ids, users["declared_level"].map(lambda v: column[f"level: {v}"]).to_numpy()] += 0.5
    return out


# --------------------------------------------------------------------------------------------------------- hybrid
def standardise(scores: np.ndarray) -> np.ndarray:
    """Put each account's scores on a common scale (mean 0, spread 1) so that two models can be added."""
    scores -= scores.mean(1, keepdims=True)
    scores /= scores.std(1, keepdims=True) + 1e-9
    return scores


class Hybrid:
    """A weighted sum of several models, each first put on a common scale per account.

    `weights` are for accounts with history; an account with fewer than `cold_below` started titles uses `cold`
    weights instead, which lean on content and popularity because collaborative models know nothing about it.
    """

    def __init__(self, models: dict, weights: dict[str, float], cold: dict[str, float], history: np.ndarray, cold_below: int = 3):
        self.models, self.weights, self.cold, self.history, self.cold_below = models, weights, cold, history, cold_below

    def scores(self, users: np.ndarray) -> np.ndarray:
        is_cold = self.history[users] < self.cold_below
        out = np.zeros((len(users), next(iter(self.models.values())).scores(users[:1]).shape[1]), dtype=np.float32)
        for name, model in self.models.items():
            weight = np.where(is_cold, self.cold.get(name, 0.0), self.weights.get(name, 0.0)).astype(np.float32)
            if weight.any():
                out += weight[:, None] * standardise(model.scores(users))
        return out
