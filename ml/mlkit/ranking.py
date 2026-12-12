"""How good is a ranked list? The measures used to judge a recommender, written out so they can be checked.

A recommender returns k titles per account, best first. `hits` marks which of them the account really went on to
choose; every accuracy measure is computed from that table of hits, one value per account, so that two recommenders
can be compared account by account with a paired test. Coverage and diversity look at the lists themselves.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def hits(recs: np.ndarray, relevant: sparse.csr_matrix, users: np.ndarray) -> np.ndarray:
    """(accounts x k) table: is the title in each slot one of the account's relevant titles?"""
    n_items = relevant.shape[1]
    rows = relevant[users].tocoo()
    key = np.sort(rows.row.astype(np.int64) * n_items + rows.col)
    asked = np.arange(len(users))[:, None].astype(np.int64) * n_items + recs
    position = np.searchsorted(key, asked).clip(0, max(len(key) - 1, 0))
    return key[position] == asked if len(key) else np.zeros(recs.shape, bool)


def gains(recs: np.ndarray, relevance: sparse.csr_matrix, users: np.ndarray) -> np.ndarray:
    """(accounts x k) table of graded relevance: the value stored in `relevance` for each recommended title, 0 if absent."""
    out = np.zeros(recs.shape, dtype=np.float32)
    rows = relevance[users].tocsr()
    for j in range(recs.shape[1]):
        out[:, j] = np.asarray(rows[np.arange(len(users)), recs[:, j]]).ravel()
    return out


def precision_at_k(hit: np.ndarray) -> np.ndarray:
    """Share of the k slots that were right."""
    return hit.mean(1)


def recall_at_k(hit: np.ndarray, n_relevant: np.ndarray) -> np.ndarray:
    """Share of the account's relevant titles that made it into the k slots."""
    return hit.sum(1) / np.maximum(n_relevant, 1)


def hit_rate(hit: np.ndarray) -> np.ndarray:
    """1 when at least one slot was right."""
    return hit.any(1).astype(float)


def reciprocal_rank(hit: np.ndarray) -> np.ndarray:
    """1 / position of the first right slot (0 when none): the mean over accounts is the MRR."""
    first = hit.argmax(1)
    return np.where(hit.any(1), 1.0 / (first + 1), 0.0)


def average_precision(hit: np.ndarray, n_relevant: np.ndarray) -> np.ndarray:
    """Precision measured at each right slot, averaged: the mean over accounts is the MAP. Rewards hits near the top."""
    k = hit.shape[1]
    precision_here = np.cumsum(hit, axis=1) / np.arange(1, k + 1)
    return (precision_here * hit).sum(1) / np.maximum(np.minimum(n_relevant, k), 1)


def dcg(gain: np.ndarray) -> np.ndarray:
    """Discounted cumulative gain: each slot's gain divided by log2(position + 1)."""
    return (gain / np.log2(np.arange(2, gain.shape[1] + 2))).sum(1)


def ndcg_at_k(hit: np.ndarray, n_relevant: np.ndarray) -> np.ndarray:
    """DCG divided by the best DCG possible for that account (all its relevant titles at the top): between 0 and 1."""
    k = hit.shape[1]
    best = np.cumsum(1.0 / np.log2(np.arange(2, k + 2)))
    ideal = best[np.minimum(np.maximum(n_relevant, 1), k).astype(int) - 1]
    return dcg(hit.astype(float)) / ideal


def ndcg_graded(gain: np.ndarray, ideal_gains: np.ndarray) -> np.ndarray:
    """NDCG with graded relevance: `ideal_gains` holds each account's best possible gains, sorted, k of them."""
    best = dcg(ideal_gains)
    return np.where(best > 0, dcg(gain) / np.maximum(best, 1e-12), 0.0)


def coverage(recs: np.ndarray, n_items: int) -> float:
    """Share of the catalogue that appears in at least one account's list."""
    return float(len(np.unique(recs)) / n_items)


def diversity(recs: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Per account: 1 - average cosine similarity between the titles of its list (0 = ten copies of the same thing)."""
    V = vectors[recs]  # accounts x k x features, rows of unit length
    k = recs.shape[1]
    total = np.einsum("ukf,ulf->u", V, V)  # sum of all pairwise similarities, including each title with itself
    return 1.0 - (total - k) / (k * (k - 1))


def concentration(recs: np.ndarray, n_items: int, top: int = 50) -> float:
    """Share of all recommended slots taken by the `top` most recommended titles."""
    counts = np.sort(np.bincount(recs.ravel(), minlength=n_items))[::-1]
    return float(counts[:top].sum() / counts.sum())


def evaluate(recs: np.ndarray, relevant: sparse.csr_matrix, users: np.ndarray) -> dict[str, np.ndarray]:
    """Every accuracy measure, one value per account."""
    hit = hits(recs, relevant, users)
    n_relevant = np.diff(relevant[users].indptr)
    return {
        "Precision@K": precision_at_k(hit),
        "Recall@K": recall_at_k(hit, n_relevant),
        "NDCG@K": ndcg_at_k(hit, n_relevant),
        "MAP@K": average_precision(hit, n_relevant),
        "MRR": reciprocal_rank(hit),
        "Hit rate": hit_rate(hit),
    }
