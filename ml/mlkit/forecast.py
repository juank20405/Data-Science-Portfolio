"""Forecasting basics: how wrong a forecast is, the forecasts every model must beat, and how to fill holes in a series.

Arrays are (series x days) unless stated: one row per store-product, one column per day. A forecast made at an origin
uses only the columns before it.

- Error measures: MAE, RMSE, MAPE, sMAPE, WAPE, MASE, bias, pinball loss and the coverage of an interval. Each answers a
  different question, and some stop working when a series has zeros.
- Benchmarks: the naive forecast, the seasonal naive forecast and moving averages.
- Intermittent demand: Croston's method and its bias-corrected variant (Syntetos-Boylan), plus the classification of a
  series by how often and how unevenly it sells.
- Imputation in a time series: five ways of filling a missing day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WEEK = 7


# ------------------------------------------------------------------------------------------------------ error measures
def mae(y, f) -> float:
    """Mean absolute error: the average miss, in units."""
    return float(np.nanmean(np.abs(np.asarray(f, float) - np.asarray(y, float))))


def rmse(y, f) -> float:
    """Root mean squared error: like the MAE, but a miss twice as big counts four times."""
    return float(np.sqrt(np.nanmean((np.asarray(f, float) - np.asarray(y, float)) ** 2)))


def mape(y, f) -> tuple[float, float]:
    """Mean absolute percentage error over the days that sold something, and the share of days it has to leave out."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    ok = y > 0
    return float(np.mean(np.abs(f[ok] - y[ok]) / y[ok])) if ok.any() else float("nan"), float(1 - ok.mean())


def smape(y, f) -> float:
    """Symmetric MAPE: the miss over the average of forecast and actual; between 0 and 2, and 0 when both are zero."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    total = np.abs(y) + np.abs(f)
    return float(np.mean(np.where(total > 0, 2 * np.abs(f - y) / np.where(total > 0, total, 1), 0.0)))


def wape(y, f) -> float:
    """Weighted absolute percentage error: all the misses added up, over all the units sold."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.nansum(np.abs(f - y)) / np.nansum(np.abs(y)))


def bias(y, f) -> float:
    """Forecast bias: units forecast minus units sold, over units sold. Positive = the forecast runs high."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.nansum(f - y) / np.nansum(y))


def seasonal_scale(history: np.ndarray, m: int = WEEK) -> np.ndarray:
    """The yardstick of the MASE: the average miss, inside the history, of repeating the value of m days earlier."""
    history = np.atleast_2d(np.asarray(history, float))
    return np.nanmean(np.abs(history[:, m:] - history[:, :-m]), axis=1)


def mase(y, f, scale) -> np.ndarray:
    """Mean absolute scaled error per series: below 1 the forecast beats the seasonal naive forecast of the history."""
    y, f = np.atleast_2d(np.asarray(y, float)), np.atleast_2d(np.asarray(f, float))
    return np.nanmean(np.abs(f - y), axis=1) / np.maximum(np.asarray(scale, float), 1e-9)


def pinball(y, q, tau: float) -> float:
    """Quantile (pinball) loss: being below the actual costs tau per unit, being above costs 1 - tau."""
    y, q = np.asarray(y, float), np.asarray(q, float)
    return float(np.nanmean(np.maximum(tau * (y - q), (tau - 1) * (y - q))))


def coverage(y, low, high) -> float:
    """Share of actual values that fall inside the interval."""
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(low, float)) & (y <= np.asarray(high, float))))


def scores(y: np.ndarray, f: np.ndarray, scale: np.ndarray) -> dict[str, float]:
    """All point-forecast measures for one model: y and f are (series x days), scale has one value per series."""
    percentage, left_out = mape(y, f)
    scaled = mase(y, f, scale)
    return {
        "MAE": mae(y, f),
        "RMSE": rmse(y, f),
        "MAPE": percentage,
        "MAPE leaves out": left_out,
        "sMAPE": smape(y, f),
        "WAPE": wape(y, f),
        "MASE": float(np.mean(scaled)),
        "bias": bias(y, f),
    }


# ---------------------------------------------------------------------------------------------------------- benchmarks
def naive(history: np.ndarray, horizon: int) -> np.ndarray:
    """Tomorrow, and every day after, will be like the last day seen."""
    return np.repeat(np.asarray(history, float)[:, -1:], horizon, axis=1)


def seasonal_naive(history: np.ndarray, horizon: int, m: int = WEEK) -> np.ndarray:
    """Each day will be like the same weekday of last week."""
    last = np.asarray(history, float)[:, -m:]
    return np.tile(last, (1, int(np.ceil(horizon / m))))[:, :horizon]


def moving_average(history: np.ndarray, horizon: int, window: int) -> np.ndarray:
    """Every day will be like the average of the last `window` days."""
    return np.repeat(np.nanmean(np.asarray(history, float)[:, -window:], axis=1, keepdims=True), horizon, axis=1)


def weekday_average(history: np.ndarray, horizon: int, weeks: int = 4, m: int = WEEK) -> np.ndarray:
    """Each day will be like the average of the same weekday over the last `weeks` weeks (a seasonal moving average)."""
    history = np.asarray(history, float)
    recent = history[:, -weeks * m :].reshape(len(history), weeks, m)
    return np.tile(np.nanmean(recent, axis=1), (1, int(np.ceil(horizon / m))))[:, :horizon]


def exponential_smoothing(history: np.ndarray, alpha: float) -> np.ndarray:
    """Simple exponential smoothing: the level after the last day, one value per series."""
    history = np.asarray(history, float)
    level = history[:, 0].copy()
    for t in range(1, history.shape[1]):
        level = alpha * history[:, t] + (1 - alpha) * level
    return level


# -------------------------------------------------------------------------------------------------- intermittent demand
def demand_class(history: np.ndarray) -> pd.DataFrame:
    """Sort series by how often they sell (ADI) and how uneven the sizes are (CV²), with the usual cut-offs 1.32 and 0.49."""
    history = np.asarray(history, float)
    sells = history > 0
    n_sales = np.maximum(sells.sum(1), 1)
    adi = history.shape[1] / n_sales
    mean_size = np.where(sells, history, 0).sum(1) / n_sales
    var_size = (np.where(sells, (history - mean_size[:, None]) ** 2, 0)).sum(1) / n_sales
    cv2 = var_size / np.maximum(mean_size, 1e-9) ** 2
    kind = np.where(adi < 1.32, np.where(cv2 < 0.49, "smooth", "erratic"), np.where(cv2 < 0.49, "intermittent", "lumpy"))
    return pd.DataFrame({"ADI": adi, "CV2": cv2, "class": kind})


def croston(history: np.ndarray, alpha: float = 0.1, variant: str = "classic") -> np.ndarray:
    """Croston's forecast of units per day, one value per series.

    Two things are smoothed separately, and only on the days that sold: the size of a sale and the number of days
    between sales. The forecast is size / interval. `variant="sba"` multiplies by 1 - alpha / 2, the correction of
    Syntetos and Boylan for the upward bias of the classic method.
    """
    history = np.asarray(history, float)
    n, days = history.shape
    size, interval, since = np.full(n, np.nan), np.full(n, np.nan), np.ones(n)
    for t in range(days):
        sold = history[:, t] > 0
        first = sold & np.isnan(size)
        size = np.where(first, history[:, t], np.where(sold, alpha * history[:, t] + (1 - alpha) * size, size))
        interval = np.where(first, since, np.where(sold, alpha * since + (1 - alpha) * interval, interval))
        since = np.where(sold, 1.0, since + 1)
    rate = np.where(np.isnan(size), 0.0, size / np.where(np.isnan(interval), 1.0, interval))
    return rate * (1 - alpha / 2) if variant == "sba" else rate


# ------------------------------------------------------------------------------------------ imputation in a time series
def impute(series: np.ndarray, how: str, m: int = WEEK, weeks: int = 4) -> np.ndarray:
    """Fill the missing days (NaN) of each row.

    how = "zero":      write 0, as if nothing had been sold
          "mean":      the average of the whole series
          "forward":   repeat the last day seen
          "linear":    a straight line between the neighbours
          "seasonal":  the average of the same weekday in the `weeks` weeks before and after
    """
    frame = pd.DataFrame(np.asarray(series, float))
    if how == "zero":
        filled = frame.fillna(0.0)
    elif how == "mean":
        filled = frame.T.fillna(frame.mean(axis=1)).T
    elif how == "forward":
        filled = frame.ffill(axis=1).bfill(axis=1)
    elif how == "linear":
        filled = frame.interpolate(axis=1, limit_direction="both")
    elif how == "seasonal":
        values = frame.to_numpy()
        total, count = np.zeros_like(values), np.zeros_like(values)
        for k in range(-weeks, weeks + 1):
            if k == 0:
                continue
            shifted = np.full_like(values, np.nan)
            if k > 0:
                shifted[:, k * m :] = values[:, : -k * m]
            else:
                shifted[:, : k * m] = values[:, -k * m :]
            seen = ~np.isnan(shifted)
            total, count = total + np.where(seen, shifted, 0.0), count + seen
        neighbours = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        filled = pd.DataFrame(np.where(np.isnan(values), neighbours, values)).interpolate(axis=1, limit_direction="both")
    else:
        raise ValueError(how)
    return filled.to_numpy()
