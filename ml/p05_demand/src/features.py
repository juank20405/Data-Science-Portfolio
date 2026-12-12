"""Tables for the models that learn from all series at once.

One row is (store-product, forecast origin, days ahead). Everything about the past is measured on the morning of the
origin and uses only days before it; everything about the day to forecast is what the planners already know then:
the calendar, the promotion plan and the shelf price. The competitor's price is the last one collected.

`table` builds the rows for gradient boosting on lags and rolling windows; `windows` builds the sequences for the
recurrent networks. Both divide the past by the recent level of the series, so a product that sells 40 a day and one
that sells 2 look alike to the model, and the forecast is multiplied back at the end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .prepare import Panel

WEEK, HORIZON, LAGS, PAST = 7, 14, 7, 28
WINDOWS = (7, 14, 28, 56)
STATIC = ["product", "family", "setting", "floor_m2", "ref_price"]
CATEGORICAL = ["product", "family", "setting", "weekday"]


def origins(first: int, last: int, step: int = WEEK) -> list[int]:
    """Mondays from `first` to `last` (inclusive), every `step` days."""
    return list(range(first, last + 1, step))


def _level(history: np.ndarray) -> np.ndarray:
    """Recent level of each series: the average of the last 28 days, never below a small floor."""
    return np.nanmean(history[:, -28:], axis=1) + 0.05


def _past(panel: Panel, demand: np.ndarray, origin: int) -> dict[str, np.ndarray]:
    """One value per series, measured on the morning of `origin`."""
    history = demand[:, :origin]
    level = _level(history)
    out = {"log_level": np.log(level)}
    for lag in range(1, LAGS + 1):
        out[f"lag_{lag}"] = history[:, -lag] / level
    for window in WINDOWS:
        out[f"mean_{window}"] = history[:, -window:].mean(1) / level
    out["std_28"] = history[:, -28:].std(1) / level
    out["zero_share_56"] = (history[:, -56:] == 0).mean(1)
    sold = history[:, -56:][:, ::-1] > 0
    out["days_since_sale"] = np.where(sold.any(1), sold.argmax(1), 56).astype(float)
    out["promo_share_7"] = panel.promo[:, origin - 7 : origin].mean(1)
    out["promo_share_28"] = panel.promo[:, origin - 28 : origin].mean(1)
    out["stockout_share_28"] = panel.stockout[:, origin - 28 : origin].mean(1)
    out["price_28"] = panel.price[:, origin - 28 : origin].mean(1)
    return out


def table(
    panel: Panel, demand: np.ndarray, origin_days: list[int], target: np.ndarray | None = None, horizon: int = HORIZON
) -> pd.DataFrame:
    """Rows for gradient boosting. `demand` is the repaired history the features are computed from; `target`, when
    given, is what the rows are scored against (the default is `demand` itself)."""
    target = demand if target is None else target
    cal = panel.calendar
    angle = 2 * np.pi * cal["day_of_year"].to_numpy() / 365.25
    festive = np.maximum(cal["is_holiday"], cal["is_eve"]).to_numpy()
    n = panel.shape[0]
    ref = panel.series["ref_price"].to_numpy()
    static = {
        "product": panel.series["product_id"].astype("category").cat.codes.to_numpy(),
        "family": panel.series["family"].astype("category").cat.codes.to_numpy(),
        "setting": panel.series["setting"].astype("category").cat.codes.to_numpy(),
        "floor_m2": panel.series["floor_m2"].to_numpy(float),
        "ref_price": ref,
    }
    blocks = []
    for origin in origin_days:
        past = _past(panel, demand, origin)
        level = np.exp(past["log_level"])
        competitor = panel.competitor[:, origin - 1] / ref
        for h in range(1, horizon + 1):
            day = origin + h - 1
            k = int(np.ceil(h / WEEK))
            same_weekday = np.stack([demand[:, day - WEEK * (k + j)] for j in range(4)], axis=1)
            block = {"series": np.arange(n), "origin": np.full(n, origin), "h": np.full(n, h), "day": np.full(n, day)}
            block.update(past)
            block.update(static)
            block.update(
                {
                    "same_weekday_4": same_weekday.mean(1) / level,
                    "same_weekday_last": same_weekday[:, 0] / level,
                    "weekday": np.full(n, cal["weekday"].iat[day]),
                    "year_sin": np.full(n, np.sin(angle[day])),
                    "year_cos": np.full(n, np.cos(angle[day])),
                    "holiday_or_eve": np.full(n, festive[day]),
                    "promo": panel.promo[:, day],
                    "after_promo": panel.after_promo[:, day],
                    "price_ratio": panel.price[:, day] / ref,
                    "price_change": panel.price[:, day] / past["price_28"],
                    "competitor_ratio": competitor,
                    "offset": past["log_level"],
                    "target": target[:, day],
                }
            )
            blocks.append(pd.DataFrame(block))
    return pd.concat(blocks, ignore_index=True)


def feature_names(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in ("series", "origin", "day", "offset", "target", "price_28")]


def windows(
    panel: Panel,
    demand: np.ndarray,
    origin_days: list[int],
    target: np.ndarray | None = None,
    horizon: int = HORIZON,
    past: int = PAST,
):
    """Sequences for the recurrent networks: (past, known, target, scale, series, origin).

    past   (windows, 28 days, 3): units / level, promotion flag, sold-out flag
    known  (windows, 2 x horizon + 3): promotion plan and holidays of the days ahead, time of year, log of the level
    target (windows, horizon): units / level"""
    target = demand if target is None else target
    cal = panel.calendar
    angle = 2 * np.pi * cal["day_of_year"].to_numpy() / 365.25
    festive = np.maximum(cal["is_holiday"], cal["is_eve"]).to_numpy().astype(float)
    n = panel.shape[0]
    seqs, knowns, targets, scales, ids, starts = [], [], [], [], [], []
    for origin in origin_days:
        level = _level(demand[:, :origin]) + 0.45
        back, ahead = slice(origin - past, origin), slice(origin, origin + horizon)
        seqs.append(np.stack([demand[:, back] / level[:, None], panel.promo[:, back], panel.stockout[:, back]], axis=2))
        knowns.append(
            np.column_stack(
                [
                    panel.promo[:, ahead],
                    np.tile(festive[ahead], (n, 1)),
                    np.full(n, np.sin(angle[origin])),
                    np.full(n, np.cos(angle[origin])),
                    np.log(level),
                ]
            )
        )
        targets.append(target[:, ahead] / level[:, None])
        scales.append(level)
        ids.append(np.arange(n))
        starts.append(np.full(n, origin))
    stack = lambda parts: np.concatenate(parts).astype(np.float32)  # noqa: E731
    return stack(seqs), stack(knowns), stack(targets), np.concatenate(scales), np.concatenate(ids), np.concatenate(starts)
