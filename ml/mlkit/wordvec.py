"""Word vectors three ways, on the same footing: Word2Vec and FastText (trained with gensim) and GloVe (written out here).

Word2Vec slides a window over the text and learns vectors that predict a word from its neighbours. FastText does
the same but builds each word from its character n-grams, so a misspelt word still gets a sensible vector. GloVe
first counts, once, how often every pair of words appears together, and then fits vectors whose dot product
reproduces the logarithm of those counts.
"""

from __future__ import annotations

import zlib

import numpy as np
import scipy.sparse as sp
import torch
from gensim.models import FastText, Word2Vec


def _stable_hash(word: str) -> int:  # gensim seeds each word's vector from a hash; Python's own changes from run to run
    return zlib.crc32(word.encode("utf8"))


def word2vec(sentences: list[list[str]], dim: int = 50, window: int = 4, min_count: int = 3, epochs: int = 8, seed: int = 0) -> Word2Vec:
    """Skip-gram with negative sampling. One worker and a fixed hash make the result the same on every run."""
    return Word2Vec(sentences, vector_size=dim, window=window, min_count=min_count, sg=1, negative=5, epochs=epochs, workers=1, seed=seed, hashfxn=_stable_hash)


def fasttext(sentences: list[list[str]], dim: int = 50, window: int = 4, min_count: int = 3, epochs: int = 8, seed: int = 0) -> FastText:
    """Like word2vec, with every word also described by its pieces of 3 to 5 characters."""
    return FastText(sentences, vector_size=dim, window=window, min_count=min_count, sg=1, negative=5, epochs=epochs, workers=1, seed=seed, min_n=3, max_n=5, bucket=50_000, hashfxn=_stable_hash)


def cooccurrence(sentences: list[list[str]], index: dict[str, int], window: int = 4) -> sp.coo_matrix:
    """How often each pair of words appears within `window` words of each other; a neighbour d words away counts 1/d."""
    rows, cols, vals = [], [], []
    for sentence in sentences:
        ids = [index[w] for w in sentence if w in index]
        for i, a in enumerate(ids):
            for d in range(1, window + 1):
                if i + d < len(ids):
                    rows += [a, ids[i + d]]
                    cols += [ids[i + d], a]
                    vals += [1.0 / d, 1.0 / d]
    return sp.coo_matrix((vals, (rows, cols)), shape=(len(index), len(index))).tocsr().tocoo()


def glove(counts: sp.coo_matrix, dim: int = 50, epochs: int = 30, x_max: float = 50.0, alpha: float = 0.75, lr: float = 0.05, batch: int = 8192, seed: int = 0) -> tuple[np.ndarray, list[float]]:
    """Fit vectors so that w_i . c_j + b_i + b_j is close to log(count_ij), with frequent pairs weighing more, up to a cap.

    Returns the word vectors (the sum of the two sets GloVe learns) and the loss per epoch.
    """
    torch.manual_seed(seed)
    n = counts.shape[0]
    w, c = torch.nn.Parameter(torch.randn(n, dim) * 0.1), torch.nn.Parameter(torch.randn(n, dim) * 0.1)
    bw, bc = torch.nn.Parameter(torch.zeros(n)), torch.nn.Parameter(torch.zeros(n))
    i, j, x = torch.from_numpy(counts.row.astype(np.int64)), torch.from_numpy(counts.col.astype(np.int64)), torch.from_numpy(counts.data.astype(np.float32))
    weight, target = torch.clamp(x / x_max, max=1.0) ** alpha, torch.log(x)
    opt = torch.optim.Adagrad([w, c, bw, bc], lr=lr)
    rng, losses = np.random.default_rng(seed), []
    for _ in range(epochs):
        order, total = torch.from_numpy(rng.permutation(len(x))), 0.0
        for k in range(0, len(x), batch):
            p = order[k : k + batch]
            err = (w[i[p]] * c[j[p]]).sum(1) + bw[i[p]] + bc[j[p]] - target[p]
            loss = (weight[p] * err**2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        losses.append(total / len(x))
    return (w + c).detach().numpy(), losses


def load_text_vectors(path: str, keep: set[str] | None = None) -> dict[str, np.ndarray]:
    """Read vectors stored as text, one word per line (the format pre-trained GloVe is published in)."""
    import gzip

    out = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf8") as f:
        for line in f:
            word, _, rest = line.partition(" ")
            if keep is None or word in keep:
                values = rest.split()
                if len(values) > 2:  # skips a header line, if there is one
                    out[word] = np.asarray(values, dtype=np.float32)
    return out


def neighbours(vectors: np.ndarray, words: list[str], word: str, k: int = 5) -> list[tuple[str, float]]:
    """The k words whose vectors point most nearly the same way (cosine similarity)."""
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    sims = unit @ unit[words.index(word)]
    best = [i for i in np.argsort(-sims) if words[i] != word][:k]
    return [(words[i], float(sims[i])) for i in best]


def text_vectors(sentences: list[list[str]], lookup, dim: int, weights: dict[str, float] | None = None) -> np.ndarray:
    """One vector per text: the (optionally weighted) mean of its words' vectors. `lookup(word)` returns a vector or None."""
    out = np.zeros((len(sentences), dim), dtype=np.float32)
    for k, sentence in enumerate(sentences):
        total, mass = np.zeros(dim, dtype=np.float32), 0.0
        for word in sentence:
            v = lookup(word)
            if v is not None:
                a = 1.0 if weights is None else weights.get(word, 1.0)
                total += a * v
                mass += a
        if mass:
            out[k] = total / mass
    return out
