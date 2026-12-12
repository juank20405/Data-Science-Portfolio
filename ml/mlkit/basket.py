"""Market-basket analysis written out: two ways of finding what is often bought together, and the three numbers of a rule.

Apriori and FP-Growth return exactly the same frequent itemsets. They differ in how they get there: Apriori counts
candidates level by level and uses the fact that an itemset can only be frequent if all its parts are; FP-Growth
compresses the baskets into a tree once and never generates a candidate.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd


def apriori(has: np.ndarray, min_support: float, max_len: int = 3) -> tuple[pd.DataFrame, dict]:
    """`has` is a baskets x products table of True/False. Returns the frequent itemsets and, per level, how many
    candidates were counted out of how many exist (the saving of the Apriori principle)."""
    n, p = has.shape
    need = int(np.ceil(min_support * n))
    bits = np.packbits(has.T, axis=1)  # one row of bits per product: "and" two rows, count the ones, and that is a support
    counts = has.sum(0)
    frequent = {(i,): int(counts[i]) for i in range(p) if counts[i] >= need}
    out, level, work = dict(frequent), sorted(frequent), {1: (p, p)}
    carried = {key: bits[key[0]] for key in level}  # the baskets that hold each frequent itemset, reused at the next level
    for size in range(2, max_len + 1):
        previous = set(level)
        candidates = [
            a + (b[-1],) for a, b in combinations(level, 2) if a[:-1] == b[:-1]
        ]  # join two sets that share all but the last item
        candidates = [
            c for c in candidates if all(c[:i] + c[i + 1 :] in previous for i in range(size))
        ]  # prune: every part must be frequent
        work[size] = (len(candidates), int(np.prod([p - i for i in range(size)]) // np.prod(range(1, size + 1))))
        kept = {}
        for c in candidates:
            rows = carried[c[:-1]] & bits[c[-1]]
            count = int(np.bitwise_count(rows).sum())
            if count >= need:
                out[c], kept[c] = count, rows
        carried, level = kept, sorted(kept)
        if not level:
            break
    table = pd.DataFrame({"items": list(out), "count": list(out.values())})
    table["support"] = table["count"] / n
    return table, work


class _Node:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item, parent):
        self.item, self.count, self.parent, self.children = item, 0, parent, {}


def _tree(baskets: dict, need: int):
    """Build an FP-tree from {tuple of items: how many baskets}. Items are ordered from most to least frequent, so
    baskets that share popular items share a branch."""
    freq = Counter()
    for items, count in baskets.items():
        for item in items:
            freq[item] += count
    freq = {item: c for item, c in freq.items() if c >= need}
    rank = {item: r for r, (item, _) in enumerate(sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])))}
    root, nodes = _Node(None, None), defaultdict(list)
    for items, count in baskets.items():
        node = root
        for item in sorted((i for i in items if i in rank), key=rank.__getitem__):
            child = node.children.get(item)
            if child is None:
                child = node.children[item] = _Node(item, node)
                nodes[item].append(child)
            child.count += count
            node = child
    return nodes, freq, rank


def _mine(baskets: dict, need: int, suffix: tuple, max_len: int, out: dict) -> None:
    nodes, freq, rank = _tree(baskets, need)
    for item in sorted(freq, key=rank.__getitem__, reverse=True):  # from the least frequent item up
        found = tuple(sorted(suffix + (item,)))
        out[found] = freq[item]
        if len(found) >= max_len:
            continue
        conditional = Counter()  # the baskets that contain `item`, reduced to the items above it in the tree
        for node in nodes[item]:
            path, up = [], node.parent
            while up.item is not None:
                path.append(up.item)
                up = up.parent
            if path:
                conditional[tuple(path)] += node.count
        if conditional:
            _mine(conditional, need, suffix + (item,), max_len, out)


def fpgrowth(has: np.ndarray, min_support: float, max_len: int = 3) -> pd.DataFrame:
    """FP-Growth on the same True/False table. Returns the same frequent itemsets as `apriori`."""
    n = len(has)
    rows, cols = np.nonzero(has)
    edges = np.flatnonzero(np.diff(rows)) + 1
    baskets = Counter(tuple(part) for part in np.split(cols, edges))
    out: dict = {}
    _mine(baskets, int(np.ceil(min_support * n)), (), max_len, out)
    table = pd.DataFrame({"items": list(out), "count": list(out.values())})
    table["support"] = table["count"] / n
    return table


def rules(itemsets: pd.DataFrame, names: list[str] | None = None) -> pd.DataFrame:
    """Turn frequent itemsets into rules "if the basket has A, it also has b" with one product on the right.

    support = share of baskets with A and b; confidence = share of the baskets with A that also have b;
    lift = confidence / share of all baskets with b (1 = no relation, above 1 = bought together more than chance)."""
    support = dict(zip(itemsets["items"], itemsets["support"]))
    count = dict(zip(itemsets["items"], itemsets["count"]))
    label = (lambda i: names[i]) if names is not None else str
    rows = []
    for items, s in support.items():
        if len(items) < 2:
            continue
        for b in items:
            a = tuple(i for i in items if i != b)
            confidence = s / support[a]
            rows.append(
                (
                    a,
                    b,
                    " + ".join(label(i) for i in a),
                    label(b),
                    count[items],
                    s,
                    confidence,
                    confidence / support[(b,)],
                    s - support[a] * support[(b,)],
                )
            )
    out = pd.DataFrame(
        rows, columns=["a", "b", "if the basket has", "then", "baskets", "support", "confidence", "lift", "leverage"]
    )
    return out.sort_values("lift", ascending=False).reset_index(drop=True)
