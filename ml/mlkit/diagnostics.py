"""Diagnostics of a linear regression fitted with statsmodels: does the model respect its own assumptions?

Every function returns a `stats.Result` whose effect size says how large the problem is, not only whether it exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan, het_white, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson as _dw

from .stats import Result


def _size(r2: float) -> str:
    return "negligible" if r2 < 0.01 else "small" if r2 < 0.09 else "medium" if r2 < 0.25 else "large"


def breusch_pagan(res) -> Result:
    """Do the squared residuals grow or shrink with the inputs? Regresses them on the model's own columns."""
    lm, p, _, _ = het_breuschpagan(res.resid, res.model.exog)
    r2 = lm / res.nobs
    return Result("Breusch-Pagan", float(lm), float(p), "share of the residual spread explained by the inputs (R²)", float(r2), _size(r2))


def white(res, columns: list[int] | None = None) -> Result:
    """Like Breusch-Pagan, adding squares and cross-products, so it also catches spread that changes in curves."""
    exog = res.model.exog if columns is None else res.model.exog[:, columns]
    lm, p, _, _ = het_white(res.resid, exog)
    r2 = lm / res.nobs
    return Result("White", float(lm), float(p), "share of the residual spread explained (R²)", float(r2), _size(r2))


def durbin_watson(res) -> dict:
    """2 means no link between one residual and the next; towards 0, each error repeats the one before."""
    dw = float(_dw(res.resid))
    return {"dw": dw, "rho": 1 - dw / 2}


def breusch_godfrey(res, lags: int = 3) -> Result:
    """Are the residuals related to the previous `lags` residuals? A formal test of what Durbin-Watson suggests."""
    lm, p, _, _ = acorr_breusch_godfrey(res, nlags=lags)
    r2 = lm / res.nobs
    return Result(f"Breusch-Godfrey ({lags} lags)", float(lm), float(p), "share of a residual explained by the ones before it (R²)", float(r2), _size(r2))


def reset(res, power: int = 3) -> Result:
    """Ramsey's RESET: if powers of the fitted values still explain the target, the straight-line form is missing a curve."""
    t = linear_reset(res, power=power, use_f=True)
    f, df1, df2 = float(t.fvalue), float(t.df_num), float(t.df_denom)
    gain = f * df1 / (f * df1 + df2)  # partial R² of the added powers
    return Result("Ramsey RESET", f, float(t.pvalue), "share of the remaining error the missing curve would explain (partial R²)", float(gain), _size(gain))


def _nested(name: str, rss_small: float, rss_big: float, df_added: int, df_resid: int) -> Result:
    f = ((rss_small - rss_big) / df_added) / (rss_big / df_resid)
    gain = (rss_small - rss_big) / rss_small
    return Result(name, float(f), float(st.f.sf(f, df_added, df_resid)), "share of the remaining error explained (partial R²)", float(gain), _size(gain),
                  extra={"df": (df_added, df_resid)})


def chow(y, X, after) -> Result:
    """Does one equation fit both periods, or does each period need its own coefficients?"""
    y, X, after = np.asarray(y, dtype=float), np.asarray(X, dtype=float), np.asarray(after, dtype=bool)
    rss = lambda m: float(sm.OLS(y[m], X[m]).fit().ssr)  # noqa: E731
    k = X.shape[1]
    return _nested("Chow", rss(np.ones(len(y), dtype=bool)), rss(~after) + rss(after), k, len(y) - 2 * k)


def partial_f(small, big) -> Result:
    """Do the extra columns of `big` explain more than chance would? `small` must be nested in `big`."""
    return _nested("Partial F", float(small.ssr), float(big.ssr), int(small.df_resid - big.df_resid), int(big.df_resid))


def likelihood_ratio(small, big) -> Result:
    """The same question asked with likelihoods: twice the gain in log-likelihood follows a chi-square."""
    lr, df = 2 * (big.llf - small.llf), int(small.df_resid - big.df_resid)
    gain = 1 - np.exp(-lr / big.nobs)
    return Result("Likelihood-ratio", float(lr), float(st.chi2.sf(lr, df)), "share of the remaining error explained (partial R²)", float(gain), _size(gain),
                  extra={"df": df})


def vif(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each column: 1 / (1 - R²) of that column explained by all the others."""
    Z = sm.add_constant(X.astype(float))
    return pd.Series({c: variance_inflation_factor(Z.to_numpy(), i + 1) for i, c in enumerate(X.columns)}, name="VIF")
