"""Tests for series ordered in time: does it wander, is something left in the residuals, does one series announce another,
do two series move together, did the series change at a known date, and is one forecast more accurate than another.

Three tests ask whether a series is stationary, and they do not ask it the same way:

- ADF and Phillips-Perron start from "the series is a random walk" and look for evidence against it;
- KPSS starts from "the series is stationary" and looks for evidence against that.

Used together they give four possible readings, which `stationarity` spells out. The other tests here are Ljung-Box
(autocorrelation left in residuals), Granger (do the past values of x improve the forecast of y), Engle-Granger and
Johansen (cointegration), Chow (a break at a known date) and Diebold-Mariano (accuracy of two forecasts).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats as st
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import acf, adfuller, coint, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from .stats import ALPHA, Result, fmt_p


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coefficients, residuals and standard errors of a least-squares fit."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return beta, resid, se


def _deterministic(n: int, regression: str) -> np.ndarray:
    columns = [np.ones(n)] + ([np.arange(1, n + 1, dtype=float)] if regression == "ct" else [])
    return np.column_stack(columns)


# --------------------------------------------------------------------------------------------------------- stationarity
def adf(x, regression: str = "c") -> Result:
    """Augmented Dickey-Fuller. Null hypothesis: the series has a unit root (it wanders like a random walk)."""
    x = np.asarray(x, float)
    statistic, p, critical, store = adfuller(x, regression=regression, autolag="AIC", regresults=True)
    lags, nobs = store.usedlag, store.nobs
    root = 1 + float(store.resols.params[0])  # 1 = random walk; well below 1 = it is pulled back
    return Result(
        "Augmented Dickey-Fuller",
        float(statistic),
        float(p),
        "root",
        root,
        "pulled back to its level" if p < ALPHA else "unit root not rejected",
        extra={
            "null": "unit root",
            "lags": int(lags),
            "nobs": int(nobs),
            "critical 5%": float(critical["5%"]),
            "stationary": bool(p < ALPHA),
        },
    )


def phillips_perron(x, regression: str = "c", lags: int | None = None) -> Result:
    """Phillips-Perron. Same null as the ADF (unit root); instead of adding lags to the regression it corrects the
    statistic for autocorrelation and changing variance with a Newey-West estimate of the long-run variance."""
    x = np.asarray(x, float)
    y, lagged = x[1:], x[:-1]
    n = len(y)
    X = np.column_stack([lagged, _deterministic(n, regression)])
    beta, u, se = _ols(y, X)
    k = X.shape[1]
    lags = int(np.ceil(12 * (n / 100) ** 0.25)) if lags is None else lags
    s2 = u @ u / (n - k)
    gamma0 = u @ u / n
    lam2 = gamma0 + 2 * sum((1 - j / (lags + 1)) * (u[j:] @ u[:-j]) / n for j in range(1, lags + 1))
    rho, sigma = beta[0], se[0]
    tau = np.sqrt(gamma0 / lam2) * (rho - 1) / sigma - 0.5 * (lam2 - gamma0) / np.sqrt(lam2) * (n * sigma / np.sqrt(s2))
    p = float(mackinnonp(tau, regression=regression, N=1))
    return Result(
        "Phillips-Perron",
        float(tau),
        p,
        "root",
        float(rho),
        "pulled back to its level" if p < ALPHA else "unit root not rejected",
        extra={"null": "unit root", "lags": lags, "nobs": n, "stationary": bool(p < ALPHA)},
    )


def kpss_test(x, regression: str = "c") -> Result:
    """KPSS. Null hypothesis: the series is stationary (around a level with "c", around a straight line with "ct").
    Its p-value comes from a table that only spans 0.01 to 0.10, so it is reported as a bound outside that range."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        statistic, p, lags, critical = kpss(np.asarray(x, float), regression=regression, nlags="auto")
    return Result(
        "KPSS",
        float(statistic),
        float(p),
        "statistic over its 5% critical value",
        float(statistic / critical["5%"]),
        "stationarity rejected" if p < ALPHA else "stationarity not rejected",
        extra={
            "null": "stationary",
            "lags": int(lags),
            "critical 5%": float(critical["5%"]),
            "stationary": bool(p >= ALPHA),
            "bound": "≤ 0.01" if p <= 0.01 else "≥ 0.10" if p >= 0.10 else "",
        },
    )


def stationarity(x, regression: str = "c") -> dict:
    """The three tests on one series, and the reading of their verdicts taken together."""
    results = {
        "ADF": adf(x, regression),
        "Phillips-Perron": phillips_perron(x, regression),
        "KPSS": kpss_test(x, regression),
    }
    unit_root_rejected = results["ADF"].significant and results["Phillips-Perron"].significant
    unit_root_kept = not results["ADF"].significant and not results["Phillips-Perron"].significant
    stationary_kept = not results["KPSS"].significant
    if unit_root_rejected and stationary_kept:
        verdict = "stationary"
    elif unit_root_kept and not stationary_kept:
        verdict = "not stationary: difference it"
    elif unit_root_rejected and not stationary_kept:
        verdict = "pulled back, but its level moves: remove the trend or the break"
    else:
        verdict = "the tests disagree or lack evidence"
    return {**results, "verdict": verdict}


# ------------------------------------------------------------------------------------------------------------ residuals
def ljung_box(residuals, lags: int = 14, model_df: int = 0) -> Result:
    """Ljung-Box. Null hypothesis: the first `lags` autocorrelations are all zero (what is left is noise)."""
    residuals = np.asarray(residuals, float)
    residuals = residuals[~np.isnan(residuals)]
    table = acorr_ljungbox(residuals, lags=[lags], model_df=model_df)
    correlations = acf(residuals, nlags=lags, fft=True)[1:]
    worst = int(np.argmax(np.abs(correlations)))
    size = abs(float(correlations[worst]))
    return Result(
        "Ljung-Box",
        float(table["lb_stat"].iloc[0]),
        float(table["lb_pvalue"].iloc[0]),
        f"largest autocorrelation (lag {worst + 1})",
        float(correlations[worst]),
        "negligible" if size < 0.1 else "small" if size < 0.3 else "medium" if size < 0.5 else "large",
        extra={"lags": lags, "worst lag": worst + 1, "acf": correlations},
    )


# ------------------------------------------------------------------------------------------------------ does x announce y
def _lags(v: np.ndarray, lags: int) -> np.ndarray:
    return np.column_stack([v[lags - j : len(v) - j] for j in range(1, lags + 1)])


def granger(cause, effect, lags: int) -> Result:
    """Granger test. Null hypothesis: once the past of `effect` is known, the past of `cause` adds nothing to its forecast.
    It is a statement about forecasting order, not about what causes what."""
    x, y = np.asarray(cause, float), np.asarray(effect, float)
    target = y[lags:]
    own = np.column_stack([np.ones(len(target)), _lags(y, lags)])
    both = np.column_stack([own, _lags(x, lags)])
    _, resid_own, _ = _ols(target, own)
    _, resid_both, _ = _ols(target, both)
    ssr_own, ssr_both = resid_own @ resid_own, resid_both @ resid_both
    df = len(target) - both.shape[1]
    f = ((ssr_own - ssr_both) / lags) / (ssr_both / df)
    p = float(st.f.sf(f, lags, df))
    gain = float((ssr_own - ssr_both) / ssr_own)  # share of the unexplained variance that the past of x removes
    return Result(
        "Granger F test",
        float(f),
        p,
        "share of the remaining error removed",
        gain,
        "negligible" if gain < 0.01 else "small" if gain < 0.06 else "medium" if gain < 0.14 else "large",
        extra={"lags": lags, "df": (lags, df)},
    )


# -------------------------------------------------------------------------------------------------------- cointegration
def engle_granger(y, x) -> Result:
    """Engle-Granger. Null hypothesis: no cointegration (the gap between the two series wanders without limit).
    Step 1 regresses y on x; step 2 runs a unit-root test on the residuals, with its own critical values."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    statistic, p, critical = coint(y, x, trend="c", autolag="aic")
    beta, resid, _ = _ols(y, np.column_stack([np.ones(len(x)), x]))
    pull = float(_ols(resid[1:], resid[:-1, None])[0][0])  # how much of last week's gap is still there this week
    half_life = float(np.log(0.5) / np.log(pull)) if 0 < pull < 1 else float("inf")
    return Result(
        "Engle-Granger",
        float(statistic),
        float(p),
        "share of the gap left after one period",
        pull,
        "the gap closes" if p < ALPHA else "the gap is not shown to close",
        extra={
            "slope": float(beta[1]),
            "half-life": half_life,
            "critical 5%": float(critical[1]),
            "r2": float(1 - resid.var() / y.var()),
        },
    )


def johansen(frame: pd.DataFrame, lags: int = 1, deterministic: str = "none") -> pd.DataFrame:
    """Johansen trace test: how many independent long-run relations tie the columns together.
    One row per hypothesis "at most r relations"; it is rejected when the statistic is above the critical value.

    deterministic = "none":     for series that wander without drifting; they are measured from their first value and
                                no constant is estimated
                    "constant": for series that drift; on series that do not, this version rejects too often"""
    values = frame.to_numpy(float)
    fit = coint_johansen(
        values - values[0] if deterministic == "none" else values,
        det_order=-1 if deterministic == "none" else 0,
        k_ar_diff=lags,
    )
    rows = []
    for r in range(frame.shape[1]):
        rows.append(
            {
                "hypothesis": f"at most {r} relation{'s' if r != 1 else ''}",
                "trace statistic": float(fit.lr1[r]),
                "critical value 5%": float(fit.cvt[r, 1]),
                "critical value 1%": float(fit.cvt[r, 2]),
                "rejected at 5%": bool(fit.lr1[r] > fit.cvt[r, 1]),
            }
        )
    table = pd.DataFrame(rows)
    rank = 0
    for rejected in table["rejected at 5%"]:
        if not rejected:
            break
        rank += 1
    table.attrs["rank"] = rank
    table.attrs["vector"] = np.real(fit.evec[:, 0] / fit.evec[0, 0])
    return table


# ----------------------------------------------------------------------------------------------------- structural break
def chow(y, X, break_at: int) -> Result:
    """Chow test. Null hypothesis: one set of coefficients fits the whole series; alternative: they change at `break_at`.
    X must contain the constant. The F statistic compares one regression with two, one on each side of the date."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    k = X.shape[1]
    _, resid_all, _ = _ols(y, X)
    beta_a, resid_a, _ = _ols(y[:break_at], X[:break_at])
    beta_b, resid_b, _ = _ols(y[break_at:], X[break_at:])
    ssr_all, ssr_split = resid_all @ resid_all, resid_a @ resid_a + resid_b @ resid_b
    df = len(y) - 2 * k
    f = ((ssr_all - ssr_split) / k) / (ssr_split / df)
    p = float(st.f.sf(f, k, df))
    before, after = float((X[:break_at] @ beta_a).mean()), float((X[break_at:] @ beta_b).mean())
    change = after / before - 1 if before else float("nan")
    resid = np.concatenate([resid_a, resid_b])
    ratio = float(max(resid_a.var(), resid_b.var()) / min(resid_a.var(), resid_b.var()))
    serial = ljung_box(resid, lags=min(8, len(y) // 5))
    size = abs(change)
    return Result(
        "Chow F test",
        float(f),
        p,
        "change of the fitted level",
        float(change),
        "negligible" if size < 0.02 else "small" if size < 0.1 else "medium" if size < 0.2 else "large",
        assumptions=[
            ("similar variance on both sides", ratio < 2.0, f"variance ratio {ratio:.2f}"),
            ("no autocorrelation left in the residuals", not serial.significant, f"Ljung-Box p {fmt_p(serial.p)}"),
        ],
        extra={"df": (k, df), "before": before, "after": after},
    )


def chow_scan(y, X, first: int, last: int) -> pd.DataFrame:
    """The Chow F statistic at every candidate date from `first` to `last`, for one series or for several at once
    (`y` with one series per row). Where it peaks is where a series most likely changed. The peak of many tests is not
    distributed as one F, so its p-value cannot be read from the F table: compare it with `scan_threshold`."""
    Y, X = np.atleast_2d(np.asarray(y, float)).T, np.asarray(X, float)  # (time, series)
    n, k = X.shape
    ssr = lambda rows: ((Y[rows] - X[rows] @ np.linalg.lstsq(X[rows], Y[rows], rcond=None)[0]) ** 2).sum(0)  # noqa: E731
    ssr_all = ssr(slice(None))
    out = {}
    for at in range(first, last):
        ssr_split = ssr(slice(None, at)) + ssr(slice(at, None))
        out[at] = ((ssr_all - ssr_split) / k) / (ssr_split / (n - 2 * k))
    return pd.DataFrame(out).T


def scan_threshold(
    y, X, first: int, last: int, block: int = 13, draws: int = 500, level: float = 0.95, seed: int = 0
) -> float:
    """What the largest F of a scan reaches by chance when nothing changed and the residuals remember their past.
    Series without a break are built by stringing together blocks of `block` consecutive residuals drawn at random
    (a moving-block bootstrap, which keeps whatever memory the residuals have inside a block), and the scan is run
    on each. Returns the `level` quantile of the largest F."""
    Y, X = np.atleast_2d(np.asarray(y, float)).T, np.asarray(X, float)
    resid = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]  # (time, series)
    n, m = resid.shape
    rng = np.random.default_rng(seed)
    pieces = int(np.ceil(n / block))
    starts, columns = rng.integers(0, n - block + 1, (draws, pieces)), rng.integers(0, m, (draws, pieces))
    built = np.stack(
        [np.concatenate([resid[s : s + block, c] for s, c in zip(starts[d], columns[d])])[:n] for d in range(draws)]
    )
    return float(np.quantile(chow_scan(built, X, first, last).max(0), level))


# --------------------------------------------------------------------------------------------- accuracy of two forecasts
def diebold_mariano(errors_a, errors_b, horizon: int = 1, power: int = 1) -> Result:
    """Diebold-Mariano with the small-sample correction of Harvey, Leybourne and Newbold.
    Null hypothesis: the two forecasts are equally accurate. The errors are in time order; `horizon` is how many steps
    ahead they were made, because errors of forecasts that overlap are correlated up to horizon - 1 steps."""
    a, b = np.abs(np.asarray(errors_a, float)) ** power, np.abs(np.asarray(errors_b, float)) ** power
    d = a - b
    n = len(d)
    centred = d - d.mean()
    long_run = centred @ centred / n + 2 * sum(centred[k:] @ centred[:-k] / n for k in range(1, horizon))
    if long_run <= 0:  # can happen with few points and long horizons: fall back on the plain variance
        long_run = centred @ centred / n
    dm = d.mean() / np.sqrt(long_run / n)
    dm *= np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    p = float(2 * st.t.sf(abs(dm), n - 1))
    relative = float(d.mean() / b.mean())  # negative = the first forecast has the smaller loss
    size = abs(relative)
    return Result(
        "Diebold-Mariano",
        float(dm),
        p,
        "loss of the first relative to the second",
        relative,
        "negligible" if size < 0.02 else "small" if size < 0.1 else "medium" if size < 0.2 else "large",
        extra={"n": n, "horizon": horizon, "mean difference": float(d.mean())},
    )
