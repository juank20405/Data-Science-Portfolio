"""Clustering pieces written out in full, so the notebook can show what each algorithm does at every step.

k-means with its history (Lloyd's algorithm), k-medoids (the centre is a real row), k-prototypes (numbers and
categories together), the EM algorithm for a Gaussian mixture, and two helpers: matching found groups to known
ones, and reading the elbow of a curve.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def plus_plus(x: np.ndarray, k: int, rng) -> np.ndarray:
    """k-means++ seeding: the first centre at random, each next one far from those already chosen (chance ~ squared distance)."""
    centres = [x[rng.integers(len(x))]]
    for _ in range(k - 1):
        d2 = cdist(x, np.array(centres), "sqeuclidean").min(1)
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    return np.array(centres)


def kmeans(x: np.ndarray, k: int, seed: int = 0, init: str = "k-means++", max_iter: int = 100) -> dict:
    """Lloyd's algorithm: assign every row to its nearest centre, move each centre to the mean of its rows, repeat.

    Returns the labels, the centres, the inertia (sum of squared distances to the own centre) and the whole history,
    one entry per iteration, so the path of the centres can be drawn."""
    rng = np.random.default_rng(seed)
    centres = plus_plus(x, k, rng) if init == "k-means++" else x[rng.choice(len(x), k, replace=False)]
    history = []
    for _ in range(max_iter):
        d2 = cdist(x, centres, "sqeuclidean")
        labels = d2.argmin(1)
        history.append({"centres": centres.copy(), "labels": labels, "inertia": float(d2[np.arange(len(x)), labels].sum())})
        new = np.array([x[labels == j].mean(0) if (labels == j).any() else centres[j] for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return {"labels": labels, "centres": centres, "inertia": history[-1]["inertia"], "history": history}


def kmedoids(distance: np.ndarray, k: int, seed: int = 0, n_init: int = 3, max_swaps: int = 200) -> dict:
    """k-medoids by PAM (partitioning around medoids) on a matrix of distances.

    Like k-means, but each centre must be one of the rows (the medoid), so it works with any distance and one extreme
    row cannot drag a centre away. Build: seed the medoids far apart, then let each group pick its most central row.
    Swap: try replacing a medoid by a non-medoid and keep the swap that lowers the total distance most, until none does.
    Started `n_init` times; the cheapest result is kept."""
    rng = np.random.default_rng(seed)
    n, rows, best = len(distance), np.arange(len(distance)), None
    for _ in range(n_init):
        medoids = [int(rng.integers(n))]
        for _ in range(k - 1):
            d = distance[:, medoids].min(1) ** 2
            medoids.append(int(rng.choice(n, p=d / d.sum())))
        medoids = np.array(medoids)
        for _ in range(50):  # build: assign, then move each medoid to the most central row of its group
            labels = distance[:, medoids].argmin(1)
            new = np.array(
                [
                    (
                        np.flatnonzero(labels == j)[distance[np.ix_(labels == j, labels == j)].sum(0).argmin()]
                        if (labels == j).any()
                        else medoids[j]
                    )
                    for j in range(k)
                ]
            )
            if np.array_equal(new, medoids):
                break
            medoids = new
        for _ in range(
            max_swaps
        ):  # swap: the change in total distance of replacing medoid j by row c, for every (c, j) at once
            to_medoids = distance[:, medoids]
            labels = to_medoids.argmin(1)
            nearest = to_medoids[rows, labels]
            second = np.partition(to_medoids, 1, axis=1)[:, 1]
            gain = np.minimum(distance - nearest[:, None], 0).sum(0)  # rows that would move to c anyway
            change = np.empty((n, k))
            for j in range(k):
                own = labels == j  # rows that lose their medoid go to c or to their second choice
                change[:, j] = gain + (
                    np.minimum(distance[own], second[own, None])
                    - nearest[own, None]
                    - np.minimum(distance[own] - nearest[own, None], 0)
                ).sum(0)
            c, j = np.unravel_index(change.argmin(), change.shape)
            if change[c, j] >= -1e-9:
                break
            medoids[j] = c
        labels = distance[:, medoids].argmin(1)
        cost = float(distance[rows, medoids[labels]].sum())
        if best is None or cost < best["cost"]:
            best = {"labels": labels, "medoids": medoids.copy(), "cost": cost}
    return best


def kprototypes(
    numbers: np.ndarray, categories: np.ndarray, k: int, gamma: float, seed: int = 0, n_init: int = 5, max_iter: int = 50
) -> dict:
    """k-prototypes (Huang, 1998) for mixed data. The distance of a row to a centre is the squared Euclidean distance
    on the numeric columns plus gamma times the number of categorical columns that differ from the centre's most
    common category. `categories` holds integer codes. Started `n_init` times; the cheapest result is kept."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centres = plus_plus(numbers, k, rng)
        modes = categories[
            cdist(centres, numbers, "sqeuclidean").argmin(1)
        ].copy()  # each centre starts with the categories of its nearest row
        labels = np.full(len(numbers), -1)
        for _ in range(max_iter):
            cost = cdist(numbers, centres, "sqeuclidean") + gamma * (categories[:, None, :] != modes[None, :, :]).sum(2)
            new = cost.argmin(1)
            if np.array_equal(new, labels):
                break
            labels = new
            for j in range(k):
                rows = labels == j
                if rows.any():
                    centres[j] = numbers[rows].mean(0)
                    modes[j] = [np.bincount(col).argmax() for col in categories[rows].T]
        total = float(cost[np.arange(len(numbers)), labels].sum())
        if best is None or total < best["cost"]:
            best = {"labels": labels.copy(), "centres": centres.copy(), "modes": modes.copy(), "cost": total}
    return best


def _log_density(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, (x - mean).T)
    return -0.5 * (z**2).sum(0) - np.log(np.diag(chol)).sum() - 0.5 * x.shape[1] * np.log(2 * np.pi)


def em_mixture(x: np.ndarray, k: int, n_iter: int = 50, seed: int = 0, reg: float = 1e-6) -> dict:
    """The EM algorithm for a mixture of k Gaussians, written out.

    E step: given the current bells, the probability that each row belongs to each of them (its responsibilities).
    M step: given those probabilities, the weight, centre and shape of each bell that best fit the rows.
    Each round can only raise the log-likelihood, which is how convergence is seen."""
    rng = np.random.default_rng(seed)
    n, p = x.shape
    means = plus_plus(x, k, rng)
    covs = np.array([np.cov(x, rowvar=False) + reg * np.eye(p)] * k)
    weights = np.full(k, 1 / k)
    history = []
    for _ in range(n_iter):
        log_p = np.column_stack([np.log(weights[j]) + _log_density(x, means[j], covs[j]) for j in range(k)])  # E step
        top = log_p.max(1, keepdims=True)
        log_total = top[:, 0] + np.log(np.exp(log_p - top).sum(1))
        resp = np.exp(log_p - log_total[:, None])
        history.append(
            {
                "means": means.copy(),
                "covs": covs.copy(),
                "weights": weights.copy(),
                "log_likelihood": float(log_total.mean()),
                "labels": resp.argmax(1),
            }
        )
        mass = resp.sum(0)  # M step
        weights = mass / n
        means = (resp.T @ x) / mass[:, None]
        for j in range(k):
            centred = x - means[j]
            covs[j] = (resp[:, j, None] * centred).T @ centred / mass[j] + reg * np.eye(p)
    return {"means": means, "covs": covs, "weights": weights, "resp": resp, "labels": resp.argmax(1), "history": history}


def match(truth: np.ndarray, labels: np.ndarray) -> tuple[dict, float]:
    """Pair each found group with a known one so that as many rows as possible agree (Hungarian method).
    Returns {found label: known label} and the share of rows that agree. Noise rows (label -1) count as wrong."""
    known, found = np.unique(truth), np.unique(labels[labels >= 0])
    table = np.array([[np.sum((labels == f) & (truth == t)) for t in known] for f in found])
    rows, cols = linear_sum_assignment(-table)
    return {found[r]: known[c] for r, c in zip(rows, cols)}, float(table[rows, cols].sum() / len(truth))


def elbow(ks, values) -> int:
    """The elbow of a falling curve: the point farthest from the straight line that joins its two ends."""
    ks, values = np.asarray(ks, dtype=float), np.asarray(values, dtype=float)
    x, y = (ks - ks[0]) / (ks[-1] - ks[0]), (values - values[-1]) / (values[0] - values[-1])
    return int(ks[np.argmax(1 - x - y)])
