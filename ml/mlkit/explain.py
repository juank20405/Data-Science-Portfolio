"""Explaining one prediction of any model: a local surrogate (LIME) and counterfactuals, written out so every step shows.

Both work on a table of raw features and a function that returns the model's probability for such a table, so they
do not care what the model is.
"""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pandas as pd


def lime(predict, row: pd.Series, background: pd.DataFrame, numeric: list[str], categorical: list[str], n_samples: int = 4000, width: float | None = None,
         ridge: float = 1.0, seed: int = 0) -> dict:  # fmt: skip
    """LIME for one row of a table.

    1. Draw neighbours of the row: each number from a normal with the spread of the training data, centred on the row;
       each category from its frequencies in the training data.
    2. Ask the model for its probability on every neighbour.
    3. Weigh neighbours by closeness (an exponential kernel on the standardised distance).
    4. Fit a weighted linear model to those probabilities. Its coefficients are the explanation: for a number, the change
       in probability per standard deviation; for a category, the change from keeping the row's own value.
    Returns the weights, the local model's intercept and how well it fits near the row (weighted R-squared)."""
    rng = np.random.default_rng(seed)
    sd = background[numeric].std().replace(0, 1.0).to_numpy()
    centre = row[numeric].to_numpy(float)
    centre = np.where(np.isnan(centre), background[numeric].median().to_numpy(), centre)
    z = rng.normal(0, 1, (n_samples, len(numeric)))
    z[0] = 0
    neighbours = pd.DataFrame(centre + z * sd, columns=numeric)
    for name in numeric:
        if np.isnan(row[name]):  # a missing value stays missing: the model was trained to read it that way
            neighbours[name] = np.nan
            z[:, numeric.index(name)] = 0
    same = np.ones((n_samples, len(categorical)))
    for k, name in enumerate(categorical):
        freq = background[name].value_counts(normalize=True)
        draw = rng.choice(freq.index.to_numpy(), n_samples, p=freq.to_numpy())
        draw[0] = row[name]
        neighbours[name] = draw
        same[:, k] = draw == row[name]
    y = np.asarray(predict(neighbours[numeric + categorical]), float)
    design = np.column_stack([z, same])
    distance = np.sqrt((z**2).sum(1) + ((1 - same) ** 2).sum(1))
    width = width if width is not None else 0.75 * np.sqrt(design.shape[1])
    weight = np.exp(-(distance**2) / width**2)
    x = np.column_stack([np.ones(n_samples), design])
    penalty = ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0
    beta = np.linalg.solve(x.T @ (x * weight[:, None]) + penalty, x.T @ (weight * y))
    fitted = x @ beta
    r2 = 1 - (weight * (y - fitted) ** 2).sum() / (weight * (y - np.average(y, weights=weight)) ** 2).sum()
    table = pd.DataFrame({"feature": numeric + categorical, "value": [row[c] for c in numeric + categorical], "weight": beta[1:]})
    return {"weights": table, "intercept": float(beta[0]), "prediction": float(y[0]), "local prediction": float(fitted[0]), "r2": float(r2), "width": float(width)}


def lime_stability(predict, row, background, numeric, categorical, seeds: range = range(10), **kwargs) -> pd.DataFrame:
    """Run LIME with different random neighbours and report, per feature, the mean weight and how much it moves."""
    runs = pd.concat([lime(predict, row, background, numeric, categorical, seed=s, **kwargs)["weights"].set_index("feature")["weight"] for s in seeds], axis=1)
    return pd.DataFrame({"mean weight": runs.mean(1), "sd across runs": runs.std(1), "same sign in all runs": (np.sign(runs).nunique(axis=1) == 1)})


def counterfactuals(predict, row: pd.Series, actions: dict[str, list], costs: dict[str, callable] | None = None, target: float | None = None, max_changes: int = 2,
                    columns: list[str] | None = None) -> pd.DataFrame:  # fmt: skip
    """What would have to change for this prediction to change? Only the features in `actions` may move, each to one of
    its listed values, at most `max_changes` at a time. Returns every combination tried, with the new probability, the
    number of changes and the cost, cheapest and most effective first. `target` marks the ones that get below it."""
    columns = columns or list(row.index)
    names = list(actions)
    rows, notes = [], []
    for k in range(1, max_changes + 1):
        for chosen in combinations(names, k):
            for values in product(*[actions[c] for c in chosen]):
                if any(row[c] == v for c, v in zip(chosen, values)):
                    continue
                new = row.copy()
                for c, v in zip(chosen, values):
                    new[c] = v
                rows.append(new[columns])
                cost = sum(costs[c](row, v) for c, v in zip(chosen, values)) if costs else float(k)
                notes.append({"changes": " and ".join(f"{c} to {v:.3g}" if isinstance(v, (int, float)) else f"{c} to {v}" for c, v in zip(chosen, values)), "n": k, "cost": cost})
    out = pd.DataFrame(notes)
    out["probability"] = np.asarray(predict(pd.DataFrame(rows)[columns]), float)
    out["from"] = float(predict(pd.DataFrame([row[columns]]))[0])
    out["drop"] = out["from"] - out["probability"]
    if target is not None:
        out["reaches target"] = out["probability"] < target
    return out.sort_values(["n", "cost", "probability"]).reset_index(drop=True)
