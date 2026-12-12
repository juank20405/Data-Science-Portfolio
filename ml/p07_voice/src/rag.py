"""Answering questions from the rulebook: cut the documents into passages, find the right ones, and check what was answered.

Finding passages is done four ways (word overlap with BM25, TF-IDF, a dense vector per passage, and a blend), all
behind the same `search(question, k)` call, so that they can be compared on the same questions. The passages and
their vectors live in a small vector database: a FAISS index for the vectors and a table for what a filter needs
(is the document still in force?).

Checking answers is done by rule, against the simulator's answer key: every fact of the rulebook is a number, a
date or a short phrase, so "did the answer state the right value" and "did it state a value that is not in the
passages it was given" are questions with exact answers.
"""

from __future__ import annotations

import re
import time

import faiss
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from . import text as tx

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
ABSTAIN = re.compile(r"\b(?:i (?:do not|don't|cannot|can't) (?:know|find|answer)|not (?:mentioned|stated|specified|provided|covered|included|available|in the (?:passages|context|documents))|no information|"
                     r"does not (?:say|mention|specify|state|provide)|doesn't (?:say|mention|specify)|unable to (?:find|answer)|cannot be (?:determined|answered)|not enough information|unknown)\b", re.I)  # fmt: skip
VALUE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s?%|\d+(?:\.\d+)?\s?(?:business days|days|hours|minutes|months|years|year|weeks|cards|repairs|times|inch|billing cycles|am|pm)\b", re.I)


def chunk(docs: pd.DataFrame, sentences: int = 3, overlap: int = 1) -> pd.DataFrame:
    """Cut each document into passages of a few sentences that overlap by one, each carrying its document's title."""
    rows = []
    for d in docs.itertuples():
        head, _, body = d.text.partition(". ")  # the first sentence is the title line
        parts = SENTENCE.split(body)
        status_line, parts = parts[0], parts[1:]
        step = sentences - overlap
        for start in range(0, max(1, len(parts) - overlap), step):
            piece = " ".join(parts[start : start + sentences])
            rows.append(dict(doc_id=d.doc_id, title=d.title, status=d.status, area=d.area, text=f"{d.title}. {status_line} {piece}"))
    out = pd.DataFrame(rows)
    out.insert(0, "chunk_id", np.arange(len(out)))
    return out


class BM25:
    """Okapi BM25: word overlap, where rare words count more, repeated words count less each time, and long passages are not favoured."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.vec = CountVectorizer(tokenizer=tx.words, preprocessor=tx.normalise, token_pattern=None)
        tf = self.vec.fit_transform(texts).astype(np.float32).tocsc()
        length = np.asarray(tf.sum(1)).ravel()
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (len(texts) - df + 0.5) / (df + 0.5))
        tf = tf.tocoo()
        norm = k1 * (1 - b + b * length[tf.row] / length.mean())
        self.matrix = sp.csr_matrix((tf.data * (k1 + 1) / (tf.data + norm) * self.idf[tf.col], (tf.row, tf.col)), shape=tf.shape)

    def scores(self, question: str) -> np.ndarray:
        q = self.vec.transform([question])
        return np.asarray((self.matrix @ (q > 0).astype(np.float32).T).todense()).ravel()


class Tfidf:
    def __init__(self, texts: list[str]):
        self.vec = TfidfVectorizer(tokenizer=tx.words, preprocessor=tx.normalise, token_pattern=None, sublinear_tf=True)
        self.matrix = self.vec.fit_transform(texts)

    def scores(self, question: str) -> np.ndarray:
        return np.asarray((self.matrix @ self.vec.transform([question]).T).todense()).ravel()


class VectorStore:
    """A vector database in miniature: vectors in a FAISS index, everything else in a table, a filter between the two.

    kind: 'flat' compares the question with every passage (exact); 'hnsw' walks a graph of neighbours and
    'ivf' looks only inside the nearest clusters (approximate, faster on large collections).
    """

    def __init__(self, vectors: np.ndarray, table: pd.DataFrame, kind: str = "flat", seed: int = 0):
        self.table = table.reset_index(drop=True)
        self.vectors = np.ascontiguousarray(vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9), dtype=np.float32)
        dim = self.vectors.shape[1]
        if kind == "flat":
            self.index = faiss.IndexFlatIP(dim)
        elif kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = 32
        else:
            cells = max(2, min(int(np.sqrt(len(self.vectors))), len(self.vectors) // 40))  # FAISS wants about 40 points per cluster to place them well
            self.index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, cells, faiss.METRIC_INNER_PRODUCT)
            self.index.cp.seed = seed
            self.index.train(self.vectors)
            self.index.nprobe = 4
        self.index.add(self.vectors)

    def search(self, query: np.ndarray, k: int = 5, where: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Row numbers and similarities of the k nearest passages. `where` is a boolean column of the table: rows that may be returned."""
        q = np.ascontiguousarray(np.atleast_2d(query) / np.maximum(np.linalg.norm(np.atleast_2d(query), axis=1, keepdims=True), 1e-9), dtype=np.float32)
        if where is None:
            sims, rows = self.index.search(q, k)
            return rows, sims
        selector = faiss.IDSelectorBatch(np.flatnonzero(where).astype(np.int64))
        sims, rows = self.index.search(q, k, params=faiss.SearchParametersIVF(sel=selector, nprobe=self.index.nprobe) if hasattr(self.index, "nprobe") else (
            faiss.SearchParametersHNSW(sel=selector) if hasattr(self.index, "hnsw") else faiss.SearchParameters(sel=selector)))  # fmt: skip
        return rows, sims

    def save(self, path: str) -> None:
        faiss.write_index(self.index, path)


def fuse(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: a passage's score is the sum of 1 / (60 + its rank) over the searches; it rewards agreeing near the top."""
    n = len(rankings[0])
    score = np.zeros(n)
    for order in rankings:
        rank = np.empty(n, dtype=int)
        rank[order] = np.arange(n)
        score += 1.0 / (k + 1 + rank)
    return np.argsort(-score, kind="stable")


def retrieval_scores(orders: list[np.ndarray], gold_doc: np.ndarray, chunk_doc: np.ndarray, ks=(1, 3, 5)) -> dict[str, float]:
    """Recall at k (is a passage of the right document among the first k?) and mean reciprocal rank, over the questions."""
    first = np.array([np.flatnonzero(chunk_doc[o] == g)[0] if (chunk_doc[o] == g).any() else 10**6 for o, g in zip(orders, gold_doc)])
    out = {f"recall@{k}": float((first < k).mean()) for k in ks}
    out["MRR"] = float((1.0 / (first + 1)).mean())
    return out


def timed(fn, repeat: int = 3) -> tuple[object, float]:
    """Result and best time in milliseconds over a few runs."""
    best, out = 1e9, None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, (time.perf_counter() - t0) * 1000)
    return out, best


# ---------------------------------------------------------------------------------------------------------------
# Marking an answer
# ---------------------------------------------------------------------------------------------------------------
def _norm_value(v: str) -> str:
    return re.sub(r"\s+", " ", v.lower().replace(",", "").replace("$ ", "$")).strip()


def values_in(text: str) -> set[str]:
    """The amounts, percentages and durations a text states, in one spelling."""
    return {_norm_value(v) for v in VALUE.findall(text)}


def mark(answer: str, value: str, answerable: bool, passages: str = "") -> dict[str, bool]:
    """Mark one answer against the answer key.

    abstained: it says it does not know. correct: it states the value of the answer key (for a question the
    rulebook does not cover, the only correct answer is to abstain). grounded: every amount, percentage or duration
    it states can be found in the passages it was given. hallucinated: it states a specific value that is neither
    in the passages nor the right one, or answers a question the rulebook does not cover.
    """
    said = answer.strip()
    abstained = bool(ABSTAIN.search(said)) or not said
    stated = values_in(said)
    key = _norm_value(value)
    has_key = bool(key) and (key in _norm_value(said) or (key in stated))
    if not answerable:
        return dict(abstained=abstained, correct=abstained and not stated, grounded=stated <= values_in(passages), hallucinated=not abstained or bool(stated - values_in(passages)))
    grounded = stated <= values_in(passages) if passages else not stated
    wrong_values = {v for v in stated - values_in(passages) if v not in key and key not in v}
    return dict(abstained=abstained and not has_key, correct=has_key, grounded=grounded, hallucinated=bool(wrong_values) or (not has_key and not abstained and not passages and bool(stated)))
