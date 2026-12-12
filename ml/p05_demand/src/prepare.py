"""From the till file to a demand history a model can learn from.

Three steps: remove what is plainly wrong (rows loaded twice), put the file in the shape the models use (one row per
store-product, one column per day), and repair the two ways in which sales understate demand: records that were lost,
and days on which the shelf was empty.

The repair uses a Poisson regression per product. A sold-out day is not thrown away and not taken at face value: it
enters the fit as "at least this many were wanted" (a censored observation). The same regression is later a forecasting
model of its own, and its coefficients are compared with the effects the simulator planted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as st

WEEK = 7


@dataclass
class Panel:
    """The chain as arrays: rows are store-products (series), columns are days."""

    series: pd.DataFrame  # one row per series: store, product, family, setting, tills, floor, reference price, unit cost
    calendar: pd.DataFrame
    units: np.ndarray  # recorded sales; NaN where the record was lost
    on_hand: np.ndarray  # stock at closing time; NaN where the record was lost
    stockout: np.ndarray  # 1 when the shelf was empty at closing time
    price: np.ndarray
    promo: np.ndarray
    after_promo: np.ndarray  # 1 in the week after a promotion ended
    competitor: np.ndarray  # competitor price known on each day (collected on Mondays)
    regular: np.ndarray  # own shelf price before promotions

    @property
    def missing(self) -> np.ndarray:
        return np.isnan(self.units)

    @property
    def shape(self) -> tuple[int, int]:
        return self.units.shape


def clean(sales: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop the rows that were loaded twice and report what the file contains."""
    tidy = (
        sales.drop_duplicates(["date", "store_id", "product_id"])
        .sort_values(["store_id", "product_id", "date"], kind="stable")
        .reset_index(drop=True)
    )
    report = {
        "rows received": len(sales),
        "rows loaded twice": len(sales) - len(tidy),
        "rows kept": len(tidy),
        "records lost (no units)": int(tidy["units"].isna().sum()),
        "days with an empty shelf at closing": int(tidy["stockout"].sum()),
    }
    return tidy, report


def to_panel(
    tidy: pd.DataFrame, stores: pd.DataFrame, products: pd.DataFrame, calendar: pd.DataFrame, market: pd.DataFrame
) -> Panel:
    """Reshape the tidy file into (series x days) arrays. The file is complete: every store, product and day has a row."""
    n_series, days = tidy.groupby(["store_id", "product_id"], sort=False).ngroups, len(calendar)
    assert len(tidy) == n_series * days, "a store-product is missing days: reshape would misalign"
    grid = lambda column: tidy[column].to_numpy().reshape(n_series, days)  # noqa: E731
    keys = tidy.iloc[::days][["store_id", "product_id"]].reset_index(drop=True)
    series = keys.merge(stores, on="store_id").merge(products, on="product_id")
    series.insert(0, "series", np.arange(n_series))
    week = calendar["week"].to_numpy()
    by_week = (
        lambda column: market.pivot(index="product_id", columns="week", values=column).loc[series["product_id"]].to_numpy()
    )  # noqa: E731
    competitor, regular = by_week("competitor_price")[:, week], by_week("regular_price")[:, week]
    promo = grid("promo").astype(int)
    after = np.zeros_like(promo)
    after[:, WEEK:] = (promo[:, :-WEEK] == 1) & (promo[:, WEEK:] == 0)
    return Panel(
        series,
        calendar.reset_index(drop=True),
        grid("units").astype(float),
        grid("on_hand").astype(float),
        grid("stockout").astype(int),
        grid("price").astype(float),
        promo,
        after,
        competitor,
        regular,
    )


# ---------------------------------------------------------------------------------- the Poisson regression of a product
FOURIER = 2  # pairs of yearly waves


def _calendar_columns(calendar: pd.DataFrame) -> dict[str, np.ndarray]:
    angle = 2 * np.pi * calendar["day_of_year"].to_numpy() / 365.25
    columns = {f"year_{f}{k}": getattr(np, f)(k * angle) for k in range(1, FOURIER + 1) for f in ("sin", "cos")}
    columns["holiday_or_eve"] = np.maximum(calendar["is_holiday"], calendar["is_eve"]).to_numpy().astype(float)
    columns["christmas_day"] = (calendar["holiday"] == "Christmas Day").to_numpy().astype(float)
    return columns


def design(
    panel: Panel, product_id: str, opened: dict[str, int] | None = None, competitor: np.ndarray | None = None
) -> tuple[pd.DataFrame, np.ndarray]:
    """Design matrix of one product: all its stores, all days. Returns the matrix and the series index of each row.

    A level and a trend per store, a weekly profile per kind of location, a yearly wave, holidays, the promotion and
    its hangover, the own price and the competitor's price (both in logs, relative to the reference price), and, for
    the stores listed in `opened`, a step from the day the competitor opened next door."""
    key = (product_id, tuple(sorted(opened.items())) if opened else (), competitor is None)
    cache = panel.__dict__.setdefault("_designs", {})  # the design of a product is built once and reused by every fit
    if key in cache:
        return cache[key]
    rows = panel.series.index[panel.series["product_id"] == product_id].to_numpy()
    days = panel.shape[1]
    cal = panel.calendar
    stores = panel.series.loc[rows, "store_id"].to_numpy()
    settings = panel.series.loc[rows, "setting"].to_numpy()
    ref = float(panel.series.loc[rows[0], "ref_price"])
    t = np.arange(days) / 364
    weekday = cal["weekday"].to_numpy()
    blocks = {}
    for i, store in enumerate(stores):
        here = np.zeros((len(rows), days))
        here[i] = 1.0
        blocks[f"level_{store}"], blocks[f"trend_{store}"] = here.ravel(), (here * t).ravel()
    for setting in sorted(set(settings)):
        mask = (settings == setting)[:, None]
        for d in range(1, WEEK):
            blocks[f"weekday{d}_{setting}"] = (mask & (weekday == d)[None, :]).astype(float).ravel()
    for name, column in _calendar_columns(cal).items():
        blocks[name] = np.tile(column, len(rows))
    blocks["promo"] = panel.promo[rows].astype(float).ravel()
    blocks["after_promo"] = panel.after_promo[rows].astype(float).ravel()
    blocks["log_price"] = np.log(panel.price[rows] / ref).ravel()
    blocks["log_competitor"] = np.log((panel.competitor[rows] if competitor is None else competitor[rows]) / ref).ravel()
    if opened:
        step = np.zeros((len(rows), days))
        for i, store in enumerate(stores):
            if store in opened:
                step[i, opened[store] :] = 1.0
        if step.any():
            blocks["competitor_opened"] = step.ravel()
    built = (pd.DataFrame(blocks), np.repeat(rows, days))
    if competitor is None:
        cache[key] = built
    return built


@dataclass
class PoissonFit:
    """A fitted Poisson regression (log link): coefficients, their standard errors and how scattered the counts are."""

    params: pd.Series
    bse: pd.Series  # standard errors, already widened by the dispersion
    dispersion: (
        float  # Pearson chi-square over degrees of freedom: 1 for a true Poisson, above 1 when counts are more scattered
    )
    nobs: int
    censored: int  # sold-out days that entered as "at least this many"
    rounds: int  # passes of the censoring loop


def poisson_irls(
    X: np.ndarray, y: np.ndarray, start: np.ndarray | None = None, max_iter: int = 50, tol: float = 1e-9
) -> tuple[np.ndarray, np.ndarray]:
    """Maximum likelihood for a Poisson regression by iteratively reweighted least squares. Returns coefficients and fitted means."""
    if start is None:
        beta, mu = np.zeros(X.shape[1]), y + 0.5
        eta = np.log(mu)
    else:
        beta, eta = start, X @ start
        mu = np.exp(eta)
    for _ in range(max_iter):
        weighted = X.T * mu
        new = np.linalg.solve(weighted @ X, weighted @ (eta + (y - mu) / mu))
        moved = np.abs(new - beta).max()
        beta, eta = new, X @ new
        mu = np.exp(eta)
        if moved < tol:
            break
    return beta, mu


def at_least(sold: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Expected demand of a Poisson with this mean, given that at least `sold` units were wanted: E[D | D >= sold]."""
    sold, mean = np.asarray(sold, float), np.asarray(mean, float)
    tail = np.maximum(st.poisson.sf(sold - 1, mean), 1e-300)
    return np.maximum(mean * st.poisson.sf(sold - 2, mean) / tail, sold)


def fit_product(
    panel: Panel,
    product_id: str,
    until: int,
    opened: dict[str, int] | None = None,
    how: str = "censored",
    target: np.ndarray | None = None,
    rounds: int = 3,
    start: pd.Series | None = None,
) -> tuple[PoissonFit, pd.DataFrame, np.ndarray]:
    """Fit one product on the days before `until`. Returns the fit, the design of all days and the series of each row.

    how = "ignore":   sales are taken as demand on every recorded day
          "drop":     sold-out days are left out
          "censored": a sold-out day says "at least this many". The fit alternates between filling those days with
                      E[D | D >= sold] under the current fit and refitting, until it settles (an EM algorithm; it is
                      exact here because the Poisson likelihood is linear in the count)
    `target` replaces the recorded sales (used once, to fit on the true demand that only the simulator has).
    `start` gives coefficients to start from (a fit of the same product), which saves iterations."""
    X, row_series = design(panel, product_id, opened)
    rows = np.unique(row_series)
    days = panel.shape[1]
    in_time = np.tile(np.arange(days) < until, len(rows))
    recorded = (~panel.missing)[rows].ravel() & in_time
    sold_out = (panel.stockout[rows].ravel() == 1) & recorded
    y = np.nan_to_num(panel.units[rows]).ravel() if target is None else np.asarray(target, float)[rows].ravel()
    keep_columns = np.abs(X.to_numpy()[in_time]).sum(0) > 0  # a product that is never promoted has no promotion column
    names, Xn = X.columns[keep_columns], X.to_numpy()[:, keep_columns]
    if target is not None:
        use, loops = in_time, 0
    elif how == "ignore":
        use, loops = recorded, 0
    else:
        use, loops = recorded & ~sold_out, rounds if how == "censored" else 0
    beta, mu = poisson_irls(Xn[use], y[use], None if start is None else start.reindex(names).fillna(0.0).to_numpy())
    plain = use.copy()  # the rows whose count is known exactly: they measure the dispersion
    if loops:
        use, filled = recorded, y.copy()
        for _ in range(loops):
            filled[sold_out] = at_least(y[sold_out], np.exp(Xn[sold_out] @ beta))
            beta, mu = poisson_irls(Xn[use], filled[use], beta)
    mu_plain = np.exp(Xn[plain] @ beta)
    dispersion = float(((y[plain] - mu_plain) ** 2 / mu_plain).sum() / (plain.sum() - len(beta)))
    covariance = np.linalg.inv((Xn[use].T * np.exp(Xn[use] @ beta)) @ Xn[use]) * max(dispersion, 1.0)
    fit = PoissonFit(
        pd.Series(beta, index=names),
        pd.Series(np.sqrt(np.diag(covariance)), index=names),
        dispersion,
        int(use.sum()),
        int(sold_out.sum()) if loops else 0,
        loops,
    )
    return fit, X.loc[:, keep_columns], row_series


@dataclass
class ProductModels:
    """One Poisson regression per product, and what it expects for every series and day."""

    fits: dict  # product_id -> PoissonFit
    expected: np.ndarray  # (series x days): expected units with the competitor price of each day
    without_competitor: np.ndarray  # (series x days): linear predictor without the competitor term
    kappa: np.ndarray  # one value per series: coefficient of the competitor price

    @property
    def dispersion(self) -> pd.Series:
        return pd.Series({product: fit.dispersion for product, fit in self.fits.items()})

    def at_origin(self, panel: Panel, origin: int, days: np.ndarray) -> np.ndarray:
        """Forecast for `days` made on the morning of `origin`: the competitor price of the future is not known,
        so the last one collected (the Monday before) is used for every day ahead."""
        ref = panel.series["ref_price"].to_numpy()
        last_known = panel.competitor[:, max(origin - 1, 0)]
        return np.exp(self.without_competitor[:, days] + (self.kappa * np.log(last_known / ref))[:, None])


def fit_products(
    panel: Panel,
    until: int,
    opened: dict[str, int] | None = None,
    how: str = "censored",
    start: ProductModels | None = None,
) -> ProductModels:
    """Fit the regression of every product on the days before `until`. `start` gives fits to start from, which saves iterations."""
    n, days = panel.shape
    expected, base, kappa, fits = np.zeros((n, days)), np.zeros((n, days)), np.zeros(n), {}
    for product_id in panel.series["product_id"].unique():
        fit, X, row_series = fit_product(
            panel, product_id, until, opened, how, start=None if start is None else start.fits[product_id].params
        )
        rows = np.unique(row_series)
        eta = (X.to_numpy() @ fit.params.to_numpy()).reshape(len(rows), days)
        ref = float(panel.series.loc[rows[0], "ref_price"])
        expected[rows] = np.exp(eta)
        kappa[rows] = fit.params["log_competitor"]
        base[rows] = eta - fit.params["log_competitor"] * np.log(panel.competitor[rows] / ref)
        fits[product_id] = fit
    return ProductModels(fits, expected, base, kappa)


# ------------------------------------------------------------------------------------------------- repairing the history
def trailing_ratio(units: np.ndarray, expected: np.ndarray, usable: np.ndarray, window: int = 28) -> np.ndarray:
    """For each day, recorded units over expected units in the `window` days before it, counting only usable days
    (1 when there are none). It says how far the series has drifted from what the regression expects, using the past only.
    """
    sold = np.cumsum(np.where(usable, np.nan_to_num(units), 0.0), axis=1)
    wanted = np.cumsum(np.where(usable, expected, 0.0), axis=1)
    pad = lambda a: np.concatenate([np.zeros((len(a), 1)), a], axis=1)  # noqa: E731
    sold, wanted = pad(sold), pad(wanted)
    days = units.shape[1]
    start = np.maximum(np.arange(days) - window, 0)
    recent_sold = sold[:, np.arange(days)] - sold[:, start]
    recent_wanted = wanted[:, np.arange(days)] - wanted[:, start]
    return np.clip(np.where(recent_wanted > 0, recent_sold / np.maximum(recent_wanted, 1e-9), 1.0), 0.3, 3.0)


def repair(panel: Panel, expected: np.ndarray, window: int = 28) -> np.ndarray:
    """The demand history used for modelling. A lost record becomes what the regression expects, scaled by how the
    series has been doing lately. A sold-out day becomes the expected demand given that at least what was sold was wanted.
    Both use the past only, so the same repair can run every morning."""
    usable = (~panel.missing) & (panel.stockout == 0)
    guess = expected * trailing_ratio(panel.units, expected, usable, window)
    recorded = np.nan_to_num(panel.units)
    return np.where(panel.missing, guess, np.where(panel.stockout == 1, at_least(recorded, guess), recorded))
