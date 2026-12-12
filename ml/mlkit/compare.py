"""Is model A really better than model B? Tests for comparing two classifiers, written out so they can be checked.

A higher score on one split proves nothing: the gap may be the luck of the split. These tests ask how often a gap
this large would appear if the two models were equally good.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold


def mcnemar(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """McNemar's test on one test set: looks only at the cases where exactly one of the two models is right."""
    right_a, right_b = pred_a == y, pred_b == y
    only_a, only_b = int(np.sum(right_a & ~right_b)), int(np.sum(~right_a & right_b))
    n = only_a + only_b
    p = float(st.binomtest(only_a, n, 0.5).pvalue) if n else 1.0           # exact: under "equally good" each case is a coin flip
    chi2 = (abs(only_a - only_b) - 1) ** 2 / n if n else 0.0                  # the textbook statistic with continuity correction
    return {"only_a": only_a, "only_b": only_b, "statistic": float(chi2), "p": p}


def paired_t_folds(scores_a: np.ndarray, scores_b: np.ndarray) -> dict:
    """Paired t-test on per-fold scores. Shown because it is common, not because it is right: the folds share
    training data, so the differences are not independent and the variance is too small."""
    d = np.asarray(scores_a) - np.asarray(scores_b)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return {"statistic": float(t), "p": float(2 * st.t.sf(abs(t), len(d) - 1)), "mean_diff": float(d.mean())}


def corrected_resampled_t(scores_a: np.ndarray, scores_b: np.ndarray, n_train: int, n_test: int) -> dict:
    """Nadeau and Bengio's (2003) correction: the variance is inflated by n_test / n_train to account for the
    overlap between training sets."""
    d = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(d)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * d.var(ddof=1))
    return {"statistic": float(t), "p": float(2 * st.t.sf(abs(t), k - 1)), "mean_diff": float(d.mean())}


def cv_5x2(model_a, model_b, X, y, score, seed: int = 0) -> dict:
    """Dietterich's (1998) 5x2cv paired t-test: five repetitions of 2-fold cross-validation.

    In 2-fold cross-validation the two training sets do not overlap, which is what makes the variance estimate honest.
    """
    y = np.asarray(y)
    rows = (lambda idx: X.iloc[idx]) if hasattr(X, "iloc") else (lambda idx: X[idx])      # works on tables and on arrays
    diffs = np.empty((5, 2))
    for rep in range(5):
        folds = StratifiedKFold(2, shuffle=True, random_state=seed + rep)
        for j, (tr, te) in enumerate(folds.split(X, y)):
            a = clone(model_a).fit(rows(tr), y[tr])
            b = clone(model_b).fit(rows(tr), y[tr])
            diffs[rep, j] = score(a, rows(te), y[te]) - score(b, rows(te), y[te])
    var = ((diffs - diffs.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)       # variance of each repetition
    t = diffs[0, 0] / np.sqrt(var.mean())
    return {"statistic": float(t), "p": float(2 * st.t.sf(abs(t), 5)), "mean_diff": float(diffs.mean()), "diffs": diffs}


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    xs = x[order]
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(len(x))
    out[order] = ranks
    return out


def delong(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict:
    """DeLong's test for two AUCs measured on the same cases (fast algorithm of Sun and Xu, 2014)."""
    y = np.asarray(y).astype(bool)
    pos = np.vstack([score_a[y], score_b[y]])
    neg = np.vstack([score_a[~y], score_b[~y]])
    m, n = pos.shape[1], neg.shape[1]
    tx = np.vstack([_midrank(p) for p in pos])
    ty = np.vstack([_midrank(q) for q in neg])
    tz = np.vstack([_midrank(np.concatenate([p, q])) for p, q in zip(pos, neg)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "statistic": float(z), "p": float(2 * st.norm.sf(abs(z))),
            "se": float(np.sqrt(var))}
