"""A two-layer GraphSAGE (mean aggregator) written with NumPy, so every step of a graph neural network can be read.

Each layer gives a node a new description built from its own description and the average of its neighbours':
    h_new = relu(h @ W_self + (A @ h) @ W_neigh + b)        A is the row-normalised adjacency matrix
After two layers a node "knows" about nodes two steps away. A purchase is then scored from the descriptions of its
account and its merchant plus the purchase's own columns, with a logistic output. Training is plain backpropagation
(the gradient formulas are written out below) with the Adam optimiser and a weighted log-loss."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def init(n_in: int, n_edge: int, hidden: int = 16, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    glorot = lambda a, b: (rng.normal(0, np.sqrt(2 / (a + b)), (a, b))).astype(np.float32)  # noqa: E731
    return {
        "Ws1": glorot(n_in, hidden),
        "Wn1": glorot(n_in, hidden),
        "b1": np.zeros(hidden, np.float32),
        "Ws2": glorot(hidden, hidden),
        "Wn2": glorot(hidden, hidden),
        "b2": np.zeros(hidden, np.float32),
        "u": (rng.normal(0, 0.1, 2 * hidden + n_edge)).astype(np.float32),
        "c": np.zeros(1, np.float32),
    }


def embed(p: dict, x: np.ndarray, adjacency: sparse.csr_matrix, ax: np.ndarray | None = None) -> dict:
    """The two layers. Returns every intermediate value, which the backward pass needs."""
    ax = adjacency @ x if ax is None else ax
    z1 = x @ p["Ws1"] + ax @ p["Wn1"] + p["b1"]
    h1 = np.maximum(z1, 0)
    ah1 = adjacency @ h1
    z2 = h1 @ p["Ws2"] + ah1 @ p["Wn2"] + p["b2"]
    return {"ax": ax, "z1": z1, "h1": h1, "ah1": ah1, "z2": z2, "h2": np.maximum(z2, 0)}


def _pair(h2: np.ndarray, src: np.ndarray, dst: np.ndarray, edge_x: np.ndarray) -> np.ndarray:
    padded = np.vstack([h2, np.zeros((1, h2.shape[1]), h2.dtype)])  # index -1 (node not in the graph) reads a row of zeros
    return np.hstack([padded[src], padded[dst], edge_x])


def score(
    p: dict,
    x: np.ndarray,
    adjacency: sparse.csr_matrix,
    src: np.ndarray,
    dst: np.ndarray,
    edge_x: np.ndarray,
    ax: np.ndarray | None = None,
) -> np.ndarray:
    logit = _pair(embed(p, x, adjacency, ax)["h2"], src, dst, edge_x) @ p["u"] + p["c"]
    return 1 / (1 + np.exp(-logit))


def loss_and_gradient(
    p: dict,
    x: np.ndarray,
    adjacency: sparse.csr_matrix,
    src: np.ndarray,
    dst: np.ndarray,
    edge_x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    ax: np.ndarray | None = None,
    pick: tuple | None = None,
) -> tuple[float, dict]:
    f = embed(p, x, adjacency, ax)
    e = _pair(f["h2"], src, dst, edge_x)
    prob = 1 / (1 + np.exp(-(e @ p["u"] + p["c"])))
    total = weight.sum()
    loss = float(-(weight * (y * np.log(prob + 1e-12) + (1 - y) * np.log(1 - prob + 1e-12))).sum() / total)
    d_logit = (weight * (prob - y) / total).astype(
        x.dtype
    )  # derivative of the weighted log-loss with respect to each logit
    grad = {"u": e.T @ d_logit, "c": np.array([d_logit.sum()], x.dtype)}
    hidden, n = f["h2"].shape[1], len(x)
    d_e = d_logit[:, None] * p["u"][None, : 2 * hidden]
    if pick is None:  # which purchase touches which node, as two sparse matrices (built once by the caller when training)
        pick = incidence(src, dst, n)
    d_h2 = (pick[0] @ d_e[:, :hidden] + pick[1] @ d_e[:, hidden:])[:n]
    d_z2 = d_h2 * (f["z2"] > 0)
    grad["Ws2"], grad["Wn2"], grad["b2"] = f["h1"].T @ d_z2, f["ah1"].T @ d_z2, d_z2.sum(0)
    d_h1 = d_z2 @ p["Ws2"].T + adjacency.T @ (d_z2 @ p["Wn2"].T)
    d_z1 = d_h1 * (f["z1"] > 0)
    grad["Ws1"], grad["Wn1"], grad["b1"] = x.T @ d_z1, f["ax"].T @ d_z1, d_z1.sum(0)
    return loss, grad


def incidence(src: np.ndarray, dst: np.ndarray, n: int) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    rows = np.arange(len(src))
    one = np.ones(len(src), np.float32)
    make = lambda idx: sparse.csr_matrix((one, (np.where(idx >= 0, idx, n), rows)), shape=(n + 1, len(src)))  # noqa: E731
    return make(src), make(dst)


def train(
    x: np.ndarray,
    adjacency: sparse.csr_matrix,
    src: np.ndarray,
    dst: np.ndarray,
    edge_x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    hidden: int = 16,
    epochs: int = 120,
    rate: float = 0.01,
    seed: int = 0,
) -> tuple[dict, list[float]]:
    """Full-batch training with Adam. Returns the weights and the loss after each pass."""
    p = init(x.shape[1], edge_x.shape[1], hidden, seed)
    ax, pick = adjacency @ x, incidence(src, dst, len(x))
    m, v, history = {k: np.zeros_like(w) for k, w in p.items()}, {k: np.zeros_like(w) for k, w in p.items()}, []
    for step in range(1, epochs + 1):
        loss, grad = loss_and_gradient(p, x, adjacency, src, dst, edge_x, y, weight, ax, pick)
        history.append(loss)
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * grad[k]
            v[k] = 0.999 * v[k] + 0.001 * grad[k] ** 2
            p[k] = (p[k] - rate * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)).astype(np.float32)
    return p, history
