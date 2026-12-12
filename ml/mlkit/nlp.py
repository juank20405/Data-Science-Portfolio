"""Measures for text: agreement between labellers, overlap between two texts, entity scores, and a small language model.

Each function is short enough to read. They are written out instead of imported so that the notebook can show what
BLEU, ROUGE, METEOR, perplexity or Cohen's kappa count, and so that a number on the page can be traced to a line.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------------------------------------------
# Agreement between two labellers
# ---------------------------------------------------------------------------------------------------------------
def cohen_kappa(a, b) -> dict[str, float]:
    """Agreement between two labellers beyond what chance would give.

    observed: share of items on which they agree. expected: the agreement two labellers would reach if each kept
    their own mix of labels but assigned them at random. kappa = (observed - expected) / (1 - expected).
    """
    a, b = np.asarray(a), np.asarray(b)
    labels = np.unique(np.concatenate([a, b]))
    observed = float((a == b).mean())
    expected = float(sum((a == k).mean() * (b == k).mean() for k in labels))
    return {"kappa": (observed - expected) / (1 - expected) if expected < 1 else 1.0, "observed": observed, "expected": expected}


def kappa_interval(a, b, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of kappa, resampling items."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    draws = [cohen_kappa(a[i], b[i])["kappa"] for i in (rng.integers(0, len(a), size=len(a)) for _ in range(n_boot))]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def kappa_size(k: float) -> str:
    """The usual reading of kappa (Landis and Koch, 1977)."""
    return "poor" if k < 0.2 else "fair" if k < 0.4 else "moderate" if k < 0.6 else "substantial" if k < 0.8 else "almost perfect"


# ---------------------------------------------------------------------------------------------------------------
# Scores for many labels at once
# ---------------------------------------------------------------------------------------------------------------
def f1_table(truth: np.ndarray, said: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Precision, recall and F1 per label (columns of 0/1), then the three ways of averaging them.

    micro: pool every decision and compute one F1 (frequent labels dominate). macro: plain mean of the per-label F1
    (every label counts the same, rare ones included). weighted: mean of the per-label F1 weighted by how many
    true cases each label has.
    """
    truth, said = np.asarray(truth).astype(bool), np.asarray(said).astype(bool)
    tp, fp, fn = (truth & said).sum(0), (~truth & said).sum(0), (truth & ~said).sum(0)
    precision, recall = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    table = pd.DataFrame({"true cases": tp + fn, "said": tp + fp, "precision": precision, "recall": recall, "F1": f1}, index=names)
    support = (tp + fn) / max(1, (tp + fn).sum())
    micro_p, micro_r = tp.sum() / max(1, (tp + fp).sum()), tp.sum() / max(1, (tp + fn).sum())
    table.loc["micro average"] = [(tp + fn).sum(), (tp + fp).sum(), micro_p, micro_r, 2 * tp.sum() / max(1, 2 * tp.sum() + fp.sum() + fn.sum())]
    table.loc["macro average"] = [(tp + fn).sum(), (tp + fp).sum(), precision.mean(), recall.mean(), f1.mean()]
    table.loc["weighted average"] = [(tp + fn).sum(), (tp + fp).sum(), (precision * support).sum(), (recall * support).sum(), (f1 * support).sum()]
    return table


def one_hot(labels, classes: list) -> np.ndarray:
    return (np.asarray(labels)[:, None] == np.asarray(classes)[None, :]).astype(int)


def paired_bootstrap(score, truth, a, b, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """Difference score(truth, a) - score(truth, b) on resampled items: the same items for both, so the two are compared fairly."""
    truth, a, b = np.asarray(truth), np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for k in range(n_boot):
        i = rng.integers(0, len(truth), size=len(truth))
        out[k] = score(truth[i], a[i]) - score(truth[i], b[i])
    return out


# ---------------------------------------------------------------------------------------------------------------
# Overlap between a text and a reference: BLEU, ROUGE, METEOR
# ---------------------------------------------------------------------------------------------------------------
def grams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu(candidate: list[str], reference: list[str], max_n: int = 4) -> dict[str, float]:
    """BLEU: how many of the candidate's word sequences (1 to 4 words) are in the reference, with a penalty for being short.

    Precision per sequence length is clipped (a word cannot be credited more often than the reference has it) and
    smoothed by adding one to numerator and denominator from 2-grams on, so that one missing 4-gram does not make
    the whole score zero on a single sentence.
    """
    if not candidate:
        return {"bleu": 0.0, "brevity": 0.0, **{f"p{n}": 0.0 for n in range(1, max_n + 1)}}
    precisions = []
    for n in range(1, max_n + 1):
        cand, ref = grams(candidate, n), grams(reference, n)
        hit, total = sum(min(c, ref[g]) for g, c in cand.items()), max(sum(cand.values()), 0)
        precisions.append((hit + (n > 1)) / (total + (n > 1)) if total + (n > 1) > 0 else 0.0)
    brevity = 1.0 if len(candidate) > len(reference) else math.exp(1 - len(reference) / len(candidate))
    score = brevity * math.exp(sum(math.log(p) for p in precisions) / max_n) if min(precisions) > 0 else 0.0
    return {"bleu": score, "brevity": brevity, **{f"p{n + 1}": p for n, p in enumerate(precisions)}}


def rouge_n(candidate: list[str], reference: list[str], n: int = 1) -> dict[str, float]:
    """ROUGE-N: how many of the reference's n-grams the candidate recovered (recall), with precision and their F1."""
    cand, ref = grams(candidate, n), grams(reference, n)
    hit = sum(min(c, cand[g]) for g, c in ref.items())
    p, r = hit / max(1, sum(cand.values())), hit / max(1, sum(ref.values()))
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def _lcs(a: list[str], b: list[str]) -> int:
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def rouge_l(candidate: list[str], reference: list[str]) -> dict[str, float]:
    """ROUGE-L: the longest sequence of words the two share in the same order, not necessarily next to each other."""
    hit = _lcs(candidate, reference)
    p, r = hit / max(1, len(candidate)), hit / max(1, len(reference))
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def meteor(candidate: list[str], reference: list[str], stem=None, alpha: float = 0.9, beta: float = 3.0, gamma: float = 0.5) -> dict[str, float]:
    """METEOR with exact and stem matching.

    Words are aligned one to one, first by exact form and then by stem. The score is a recall-weighted mean of
    precision and recall, reduced when the matched words are scattered: `chunks` counts the runs of matched words
    that sit next to each other in both texts. The full METEOR also matches synonyms through WordNet; that module
    is left out here, which makes this version stricter.
    """
    stem = stem or (lambda w: w)
    used, pairs = set(), []
    for stage in (lambda w: w, stem):
        where = {}
        for j, w in enumerate(reference):
            if j not in used:
                where.setdefault(stage(w), []).append(j)
        for i, w in enumerate(candidate):
            if any(i == a for a, _ in pairs):
                continue
            options = where.get(stage(w))
            if options:
                j = options.pop(0)
                used.add(j)
                pairs.append((i, j))
    m = len(pairs)
    if m == 0:
        return {"meteor": 0.0, "precision": 0.0, "recall": 0.0, "chunks": 0, "matches": 0}
    pairs.sort()
    chunks = 1 + sum(1 for (i1, j1), (i2, j2) in zip(pairs, pairs[1:]) if not (i2 == i1 + 1 and j2 == j1 + 1))
    p, r = m / len(candidate), m / len(reference)
    f_mean = p * r / (alpha * p + (1 - alpha) * r)
    return {"meteor": f_mean * (1 - gamma * (chunks / m) ** beta), "precision": p, "recall": r, "chunks": chunks, "matches": m}


# ---------------------------------------------------------------------------------------------------------------
# Named things: scored as whole entities, not word by word
# ---------------------------------------------------------------------------------------------------------------
def spans_from_tags(tags: list[str], offsets: list[tuple[int, int]]) -> set[tuple[int, int, str]]:
    """BIO tags per token (B-DATE, I-DATE, O) to character spans."""
    spans, start, end, kind = set(), None, None, None
    for tag, (s, e) in zip(list(tags) + ["O"], list(offsets) + [(0, 0)]):
        if tag.startswith("I-") and kind == tag[2:]:
            end = e
            continue
        if kind is not None:
            spans.add((start, end, kind))
        start, end, kind = (s, e, tag[2:]) if tag != "O" else (None, None, None)
    return spans


def tags_from_spans(spans, offsets: list[tuple[int, int]]) -> list[str]:
    """Character spans to BIO tags: a token belongs to an entity when it lies inside its characters."""
    tags = ["O"] * len(offsets)
    for s, e, kind in sorted(spans):
        inside = [k for k, (a, b) in enumerate(offsets) if a >= s and b <= e]
        for n, k in enumerate(inside):
            tags[k] = ("B-" if n == 0 else "I-") + kind
    return tags


def entity_f1(gold: list[set], said: list[set], kinds: list[str]) -> pd.DataFrame:
    """Entity-level precision, recall and F1: a hit needs the same characters and the same type. Half an entity is a miss and a false alarm."""
    rows = {}
    for kind in kinds + ["all types"]:
        keep = (lambda span: True) if kind == "all types" else (lambda span, k=kind: span[2] == k)
        tp = sum(len({s for s in g if keep(s)} & {s for s in p if keep(s)}) for g, p in zip(gold, said))
        n_gold, n_said = sum(sum(keep(s) for s in g) for g in gold), sum(sum(keep(s) for s in p) for p in said)
        precision, recall = tp / max(1, n_said), tp / max(1, n_gold)
        rows[kind] = {"in the answer key": n_gold, "found": n_said, "precision": precision, "recall": recall, "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------------------------------------------
# A language model small enough to read: counts of one, two and three words in a row
# ---------------------------------------------------------------------------------------------------------------
class NgramModel:
    """Next-word probabilities from counts, mixing trigram, bigram and unigram estimates (Jelinek-Mercer interpolation).

    Perplexity is two to the power of the average number of bits the model needs per word: the size of the list
    of equally likely words the model is, in effect, choosing from at each step. Lower means less surprised.
    """

    def __init__(self, weights: tuple[float, float, float] = (0.55, 0.30, 0.15), min_count: int = 2):
        self.weights, self.min_count = weights, min_count

    def _prepare(self, tokens: list[str]) -> list[str]:
        return ["<s>", "<s>"] + [t if t in self.vocab else "<unk>" for t in tokens] + ["</s>"]

    def fit(self, texts: list[list[str]]) -> "NgramModel":
        counts = Counter(t for text in texts for t in text)
        self.vocab = {t for t, c in counts.items() if c >= self.min_count} | {"<unk>", "</s>"}
        self.c1, self.c2, self.c3, self.h1, self.h2 = Counter(), Counter(), Counter(), Counter(), Counter()
        for text in texts:
            seq = self._prepare(text)
            for i in range(2, len(seq)):
                self.c1[seq[i]] += 1
                self.c2[(seq[i - 1], seq[i])] += 1
                self.c3[(seq[i - 2], seq[i - 1], seq[i])] += 1
                self.h1[seq[i - 1]] += 1
                self.h2[(seq[i - 2], seq[i - 1])] += 1
        self.total = sum(self.c1.values())
        return self

    def log2_probs(self, tokens: list[str]) -> list[float]:
        seq, (w3, w2, w1), v = self._prepare(tokens), self.weights, len(self.vocab)
        out = []
        for i in range(2, len(seq)):
            a, b, c = seq[i - 2], seq[i - 1], seq[i]
            p1 = (self.c1[c] + 1) / (self.total + v)
            p2 = self.c2[(b, c)] / self.h1[b] if self.h1[b] else p1
            p3 = self.c3[(a, b, c)] / self.h2[(a, b)] if self.h2[(a, b)] else p2
            out.append(math.log2(w3 * p3 + w2 * p2 + w1 * p1))
        return out

    def perplexity(self, texts: list[list[str]]) -> float:
        logs = [x for text in texts for x in self.log2_probs(text)]
        return float(2 ** (-np.mean(logs)))

    def surprise(self, tokens: list[str]) -> float:
        """Perplexity of one text."""
        return float(2 ** (-np.mean(self.log2_probs(tokens))))


def perplexity_from_nll(nll_sum: float, n_tokens: int) -> float:
    """Perplexity from a sum of negative log-likelihoods in nats, as neural models report them."""
    return float(math.exp(nll_sum / max(1, n_tokens)))


# ---------------------------------------------------------------------------------------------------------------
# Topics: are the top words of a topic words that really occur together?
# ---------------------------------------------------------------------------------------------------------------
def npmi_coherence(top_words: list[list[int]], presence) -> np.ndarray:
    """Mean normalised pointwise mutual information between the top words of each topic.

    presence: documents by vocabulary, 1 where the word occurs (a sparse matrix is fine). +1 means the words always
    come together, 0 that they are independent, negative that they avoid each other.
    """
    n = presence.shape[0]
    out = []
    for words in top_words:
        sub = presence[:, words]
        joint = np.asarray((sub.T @ sub).todense() if hasattr(sub, "todense") else sub.T @ sub, dtype=float) / n
        single = np.diag(joint)
        values = []
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                if joint[i, j] > 0:
                    values.append(math.log(joint[i, j] / (single[i] * single[j])) / -math.log(joint[i, j]))
                else:
                    values.append(-1.0)
        out.append(float(np.mean(values)))
    return np.array(out)
