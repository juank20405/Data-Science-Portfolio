"""The classical forecasting models, fitted one series at a time.

Each function takes one series and returns the forecasts of every model at every origin. The parameters of the
exponential-smoothing and ARIMA models are estimated once, on the history before the first origin; at later origins
the same parameters are run over the longer history, so the model's state is up to date but nothing is re-estimated.
Prophet has no state to update, so it is fitted again at every origin.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

WEEK = 7
LB_LAGS = 14  # two weeks of autocorrelations are tested in the residuals
ETS_FORMS = {
    "level only (A,N,N)": (None, False, None),
    "level + week (A,N,A)": (None, False, "add"),
    "level + damped trend + week (A,Ad,A)": ("add", True, "add"),
}
ARIMA_ORDER, SEASONAL_ORDER = (1, 1, 1), ((1, 0, 1), (0, 1, 1, WEEK))
CLASSICAL = ["ETS", "Holt-Winters", "ARIMA", "SARIMA", "ARIMAX", "Prophet"]


def _white(residuals: np.ndarray, fitted: int) -> float:
    """Ljung-Box p-value of the residuals of a model with `fitted` estimated dynamic parameters."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    return float(acorr_ljungbox(np.asarray(residuals)[WEEK:], lags=[LB_LAGS], model_df=fitted)["lb_pvalue"].iloc[0])


def _ets(y: np.ndarray, origin_days: list[int], horizon: int) -> tuple[np.ndarray, str, float]:
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    first, best, chosen = y[: origin_days[0]], None, ""
    for name, (trend, damped, seasonal) in ETS_FORMS.items():
        fit = ETSModel(
            first,
            error="add",
            trend=trend,
            damped_trend=damped,
            seasonal=seasonal,
            seasonal_periods=WEEK if seasonal else None,
        ).fit(disp=False)
        if best is None or fit.aicc < best.aicc:
            best, chosen = fit, name
    trend, damped, seasonal = ETS_FORMS[chosen]
    out = [best.forecast(horizon)]
    for origin in origin_days[1:]:
        model = ETSModel(
            y[:origin],
            error="add",
            trend=trend,
            damped_trend=damped,
            seasonal=seasonal,
            seasonal_periods=WEEK if seasonal else None,
        )
        out.append(model.smooth(best.params).forecast(horizon))
    return np.asarray(out), chosen, _white(best.resid, 0)


def _holt_winters(y: np.ndarray, origin_days: list[int], horizon: int) -> tuple[np.ndarray, float, dict]:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    form = {"trend": "add", "damped_trend": True, "seasonal": "add", "seasonal_periods": WEEK}
    first = ExponentialSmoothing(y[: origin_days[0]], **form).fit()
    keep = {k: first.params[k] for k in ("smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend")}
    start = {
        "initialization_method": "known",
        "initial_level": first.params["initial_level"],
        "initial_trend": first.params["initial_trend"],
        "initial_seasonal": first.params["initial_seasons"],
    }
    out = [first.forecast(horizon)]
    for origin in origin_days[1:]:  # same smoothing constants and same starting state, run over the longer history
        out.append(ExponentialSmoothing(y[:origin], **form, **start).fit(optimized=False, **keep).forecast(horizon))
    return np.asarray(out), _white(first.resid, 0), keep


def _arima(
    y: np.ndarray, origin_days: list[int], horizon: int, order, seasonal=(0, 0, 0, 0), exog: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    first = origin_days[0]
    fit = SARIMAX(
        y[:first], exog=None if exog is None else exog[:first], order=order, seasonal_order=seasonal, concentrate_scale=True
    ).fit(disp=False, maxiter=40)
    out = [fit.forecast(horizon, exog=None if exog is None else exog[first : first + horizon])]
    for origin in origin_days[1:]:
        later = fit.apply(y[:origin], exog=None if exog is None else exog[:origin])
        out.append(later.forecast(horizon, exog=None if exog is None else exog[origin : origin + horizon]))
    return np.asarray(out), _white(fit.resid, order[0] + order[2] + seasonal[0] + seasonal[2])


def _prophet(
    y: np.ndarray, dates: pd.DatetimeIndex, holidays: pd.DataFrame, promo: np.ndarray, origin_days: list[int], horizon: int
) -> np.ndarray:
    from prophet import Prophet

    from cmdstanpy.utils import get_logger

    get_logger().setLevel(logging.ERROR)  # its first call sets the level to DEBUG: without this every fit prints two lines
    out = []
    for origin in origin_days:
        model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False,
            holidays=holidays,
            seasonality_mode="additive",
            uncertainty_samples=0,
        )
        model.add_regressor("promo")
        model.fit(pd.DataFrame({"ds": dates[:origin], "y": y[:origin], "promo": promo[:origin]}))
        ahead = pd.DataFrame({"ds": dates[origin : origin + horizon], "promo": promo[origin : origin + horizon]})
        out.append(model.predict(ahead)["yhat"].to_numpy())
    return np.asarray(out)


def one_series(
    y: np.ndarray, exog: np.ndarray, dates: pd.DatetimeIndex, holidays: pd.DataFrame, origin_days: list[int], horizon: int
) -> dict:
    """All classical models for one series. `exog` has the columns promotion, week after promotion, holiday or eve, log price."""
    warnings.filterwarnings("ignore")
    for noisy in ("cmdstanpy", "prophet"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    y = np.asarray(y, float)
    ets, form, white_ets = _ets(y, origin_days, horizon)
    holt_winters, white_hw, smoothing = _holt_winters(y, origin_days, horizon)
    arima, white_arima = _arima(y, origin_days, horizon, ARIMA_ORDER)
    sarima, white_sarima = _arima(y, origin_days, horizon, *SEASONAL_ORDER)
    arimax, white_arimax = _arima(y, origin_days, horizon, *SEASONAL_ORDER, exog=exog)
    out = {
        "ETS": ets,
        "Holt-Winters": holt_winters,
        "ARIMA": arima,
        "SARIMA": sarima,
        "ARIMAX": arimax,
        "Prophet": _prophet(y, dates, holidays, exog[:, 0], origin_days, horizon),
    }
    return {
        "forecasts": {name: np.maximum(f, 0.0) for name, f in out.items()},
        "ets form": form,
        "ljung-box p": {
            "ETS": white_ets,
            "Holt-Winters": white_hw,
            "ARIMA": white_arima,
            "SARIMA": white_sarima,
            "ARIMAX": white_arimax,
        },
        "smoothing": smoothing,
    }


def classical(
    demand: np.ndarray,
    exog: np.ndarray,
    dates: pd.DatetimeIndex,
    holidays: pd.DataFrame,
    origin_days: list[int],
    horizon: int,
    jobs: int = 2,
) -> tuple[dict, pd.DataFrame]:
    """Run `one_series` over the rows of `demand` (series x days), in parallel. `exog` is (series x days x 4).
    Returns model -> forecasts (series x origins x horizon), and one row per series with the ETS form chosen, the
    Ljung-Box p-value of each model's residuals and the smoothing constants of Holt-Winters."""
    results = Parallel(n_jobs=jobs)(
        delayed(one_series)(demand[i], exog[i], dates, holidays, origin_days, horizon) for i in range(len(demand))
    )
    forecasts = {name: np.stack([r["forecasts"][name] for r in results]) for name in CLASSICAL}
    notes = pd.DataFrame(
        [
            {"ets form": r["ets form"], **{f"Ljung-Box p, {k}": v for k, v in r["ljung-box p"].items()}, **r["smoothing"]}
            for r in results
        ]
    )
    return forecasts, notes
