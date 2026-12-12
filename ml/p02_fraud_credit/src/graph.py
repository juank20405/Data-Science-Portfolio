"""The account-merchant graph, as the bank could see it each Monday morning.

For every week a snapshot is built from the purchases of the four weeks before it. Nodes are accounts and merchants,
an edge joins an account to a merchant it bought from. A purchase made during week w is scored with the snapshot
built before week w started, so nothing from the future is used. Confirmed frauds enter only after the 14-day delay."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

WINDOW_WEEKS, FIRST_WEEK, LABEL_DELAY = 4, 4, 14
ACCOUNT_COLUMNS = [
    "purchases",
    "merchants used",
    "share at its main merchant",
    "average amount",
    "share online",
    "account age",
    "has a confirmed fraud",
]
MERCHANT_COLUMNS = [
    "purchases",
    "customers",
    "purchases per customer",
    "weeks since first sale",
    "share online",
    "confirmed fraud share",
]
HAND_MADE = [
    "merchant: customers",
    "merchant: purchases per customer",
    "merchant: weeks since first sale",
    "merchant: confirmed fraud share",
    "merchant: share of customers with a confirmed fraud",
    "merchant: customers who shop at confirmed-fraud merchants",
    "account: merchants used",
    "account: share at its main merchant",
    "account: has a confirmed fraud",
    "account: confirmed fraud share of its merchants",
    "account: its merchants' customers with a confirmed fraud",
]


@dataclass
class Graph:
    x: np.ndarray  # node features, standardised: [is account, 7 account columns, is merchant, 6 merchant columns]
    adjacency: sparse.csr_matrix  # row-normalised: A @ h is the average of each node's neighbours
    account_node: np.ndarray  # for each transaction, the row of its account in the snapshot of its week (-1: not there)
    merchant_node: np.ndarray
    hand_made: pd.DataFrame  # the neighbour averages a person would build by hand, one row per transaction
    node_week: np.ndarray
    node_id: np.ndarray  # account or merchant id of each node
    node_is_merchant: np.ndarray


def build(tx: pd.DataFrame, n_accounts: int, n_merchants: int) -> Graph:
    t, a, m = tx["time"].to_numpy(), tx["account"].to_numpy(), tx["merchant"].to_numpy()
    amount, online, fraud, age = (
        np.log(tx["amount"].to_numpy()),
        (tx["channel"] == "online").to_numpy().astype(float),
        tx["is_fraud"].to_numpy().astype(float),
        tx["account_age_days"].to_numpy(),
    )
    week = (t // 7).astype(int)
    first_sale = np.full(n_merchants, np.inf)
    np.minimum.at(first_sale, m, t)
    blocks, rows, cols, raw_a, raw_m, offset = [], [], [], [], [], 0
    account_node, merchant_node = np.full(len(tx), -1), np.full(len(tx), -1)
    node_week, node_id, node_is_merchant = [], [], []
    for w in range(FIRST_WEEK, int(week.max()) + 1):
        inside = (week >= w - WINDOW_WEEKS) & (week < w)
        ai, mi = a[inside], m[inside]
        known = fraud[inside] * (t[inside] <= 7 * w - LABEL_DELAY)  # frauds already confirmed on that Monday
        ua, ia = np.unique(ai, return_inverse=True)
        um, im = np.unique(mi, return_inverse=True)
        pair, pair_count = np.unique(ia.astype(np.int64) * len(um) + im, return_counts=True)
        pa, pm = pair // len(um), pair % len(um)
        n_a, n_m = np.bincount(ia), np.bincount(im)
        top = np.zeros(len(ua))
        np.maximum.at(top, pa, pair_count)
        acc = np.c_[
            np.log1p(n_a),
            np.log1p(np.bincount(pa)),
            top / n_a,
            np.bincount(ia, amount[inside]) / n_a,
            np.bincount(ia, online[inside]) / n_a,
            np.log1p(np.bincount(ia, age[inside]) / n_a),
            (np.bincount(ia, known) > 0).astype(float),
        ]
        customers = np.bincount(pm, minlength=len(um))
        mer = np.c_[
            np.log1p(n_m),
            np.log1p(customers),
            np.log(n_m / customers),
            np.minimum((7 * w - first_sale[um]) / 7, 8.0),
            np.bincount(im, online[inside]) / n_m,
            np.bincount(im, known) / n_m,
        ]
        raw_a.append(acc), raw_m.append(mer)
        blocks.append((offset, len(ua), len(um)))
        rows.append(offset + pa), cols.append(offset + len(ua) + pm)
        now = week == w
        lookup_a, lookup_m = np.full(n_accounts, -1), np.full(n_merchants, -1)
        lookup_a[ua], lookup_m[um] = offset + np.arange(len(ua)), offset + len(ua) + np.arange(len(um))
        account_node[now], merchant_node[now] = lookup_a[a[now]], lookup_m[m[now]]
        node_week += [np.full(len(ua) + len(um), w)]
        node_id += [ua, um]
        node_is_merchant += [np.zeros(len(ua), bool), np.ones(len(um), bool)]
        offset += len(ua) + len(um)
    A, M = np.vstack(raw_a), np.vstack(raw_m)
    scale = lambda v: (v - v.mean(0)) / (v.std(0) + 1e-9)  # noqa: E731
    x = np.zeros((offset, 2 + A.shape[1] + M.shape[1]), np.float32)
    raw = np.zeros(
        (offset, 4)
    )  # unscaled columns for the hand-made neighbour averages: [account flag, merchant fraud share, is account, is merchant]
    za, zm, ia_all, im_all = scale(A), scale(M), 0, 0
    for start, na, nm in blocks:
        x[start : start + na, 0], x[start : start + na, 1 : 1 + A.shape[1]] = 1, za[ia_all : ia_all + na]
        x[start + na : start + na + nm, 1 + A.shape[1]], x[start + na : start + na + nm, 2 + A.shape[1] :] = (
            1,
            zm[im_all : im_all + nm],
        )
        raw[start : start + na, 0], raw[start + na : start + na + nm, 1] = (
            A[ia_all : ia_all + na, 6],
            M[im_all : im_all + nm, 5],
        )
        ia_all, im_all = ia_all + na, im_all + nm
    r, c = np.concatenate(rows), np.concatenate(cols)
    adjacency = sparse.csr_matrix((np.ones(2 * len(r), np.float32), (np.r_[r, c], np.r_[c, r])), shape=(offset, offset))
    adjacency = sparse.diags(1 / np.maximum(adjacency.sum(1).A1, 1)).dot(adjacency).tocsr().astype(np.float32)
    hop1 = (
        adjacency @ raw[:, :2]
    )  # for a merchant: share of customers with a confirmed fraud; for an account: confirmed fraud share of its merchants
    hop2 = adjacency @ hop1
    padded = lambda v: np.r_[v, [np.nan]]  # noqa: E731  index -1 (node not in the snapshot) reads the trailing NaN
    Ap, Mp = np.vstack([np.full((1, 7), np.nan)] * 0 + [A]), M
    acc_rows, mer_rows = np.full(offset, -1), np.full(offset, -1)
    ia_all = im_all = 0
    for start, na, nm in blocks:
        acc_rows[start : start + na], mer_rows[start + na : start + na + nm] = ia_all + np.arange(na), im_all + np.arange(
            nm
        )
        ia_all, im_all = ia_all + na, im_all + nm
    take = lambda table, col, nodes, rows_of: np.where(
        nodes >= 0, table[np.maximum(rows_of[np.maximum(nodes, 0)], 0), col], np.nan
    )  # noqa: E731
    hand = pd.DataFrame(
        {
            "merchant: customers": take(Mp, 1, merchant_node, mer_rows),
            "merchant: purchases per customer": take(Mp, 2, merchant_node, mer_rows),
            "merchant: weeks since first sale": take(Mp, 3, merchant_node, mer_rows),
            "merchant: confirmed fraud share": take(Mp, 5, merchant_node, mer_rows),
            "merchant: share of customers with a confirmed fraud": padded(hop1[:, 0])[merchant_node],
            "merchant: customers who shop at confirmed-fraud merchants": padded(hop2[:, 1])[merchant_node],
            "account: merchants used": take(Ap, 1, account_node, acc_rows),
            "account: share at its main merchant": take(Ap, 2, account_node, acc_rows),
            "account: has a confirmed fraud": take(Ap, 6, account_node, acc_rows),
            "account: confirmed fraud share of its merchants": padded(hop1[:, 1])[account_node],
            "account: its merchants' customers with a confirmed fraud": padded(hop2[:, 0])[account_node],
        },
        index=tx.index,
    )[HAND_MADE]
    return Graph(
        x,
        adjacency,
        account_node,
        merchant_node,
        hand,
        np.concatenate(node_week),
        np.concatenate(node_id),
        np.concatenate(node_is_merchant),
    )
