"""Feature engineering and the preprocessing pipeline of ML-03.

Everything that learns from data (medians for imputing, scales, the neighbourhood encoding) sits inside the pipeline,
so it is fitted on training rows only and nothing from validation or test leaks into it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

BREAK = 24  # the month the market turned, found in chapter 4 and confirmed by the Chow test in chapter 8
RAW_NUMERIC = ["living_area", "lot_size", "bedrooms", "bathrooms", "rooms_total", "year_built", "condition", "renovated", "garage", "pool",
               "distance_km", "school_rating", "x_km", "y_km", "sale_month", "listing_photos", "odd_street_number"]
ENGINEERED = ["log_area", "age", "age_sq", "log_lot", "months_after_break", "log_area_after_break"]
NUMERIC = ["log_area", "bedrooms", "bathrooms", "rooms_total", "age", "age_sq", "condition", "renovated", "garage", "pool", "log_lot",
           "distance_km", "school_rating", "x_km", "y_km", "sale_month", "months_after_break", "log_area_after_break",
           "listing_photos", "odd_street_number"]
WITH_GAPS = ["age", "age_sq", "condition", "log_lot"]  # columns that get a "was missing" flag
ONEHOT = ["property_type"]
TARGET_ENCODED = ["neighbourhood"]


def sale_year(month) -> np.ndarray:
    return 2026 - (36 - np.asarray(month)) // 12


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Columns derived from one row at a time, so they cannot leak anything between rows."""
    out = df.copy()
    if "sale_month" not in out:
        out["sale_month"] = 36  # a property for sale today is valued at today's market
    out["log_area"] = np.log(out["living_area"])
    out["age"] = sale_year(out["sale_month"]) - out["year_built"]
    out["age_sq"] = out["age"] ** 2
    out["log_lot"] = np.log(out["lot_size"])
    out["months_after_break"] = np.clip(out["sale_month"] - BREAK, 0, None)
    out["log_area_after_break"] = (out["log_area"] - np.log(1500)) * (out["sale_month"] > BREAK)
    return out


def make_preprocessor(columns: list[str] | None = None, scale: bool = True, encode_hood: bool = True) -> Pipeline:
    """Raw rows in, a numeric table out. `columns` restricts the numeric inputs (default: all of NUMERIC)."""
    numeric = list(columns) if columns is not None else NUMERIC
    plain = [c for c in numeric if c not in WITH_GAPS]
    gaps = [c for c in numeric if c in WITH_GAPS]
    steps = lambda *s: Pipeline([*s, ("scale", StandardScaler())] if scale else [*s])  # noqa: E731
    parts = [("num", steps(("impute", SimpleImputer(strategy="median"))), plain)]
    if gaps:
        parts.append(("gap", steps(("impute", SimpleImputer(strategy="median", add_indicator=True))), gaps))
    parts.append(("type", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), ONEHOT))
    if encode_hood:  # the average target of each neighbourhood, computed out of fold so a row never sees its own price
        parts.append(("hood", steps(("encode", TargetEncoder(target_type="continuous", cv=KFold(5, shuffle=True, random_state=0)))), TARGET_ENCODED))
    table = ColumnTransformer(parts, verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([("features", FunctionTransformer(add_features)), ("table", table)])


def make_model(estimator, log_target: bool = True, **pre):
    """Preprocessing plus an estimator. With `log_target` the estimator learns the log of the price and answers in dollars."""
    pipe = Pipeline([("pre", make_preprocessor(**pre)), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp) if log_target else pipe


def inference_frame(X: pd.DataFrame, fill: dict | None = None, hoods: bool = True) -> tuple[pd.DataFrame, dict]:
    """Unscaled inputs for a statsmodels regression, so each weight reads in its own units (per bedroom, per year).
    Gaps in age and condition are filled with `fill` (the training medians, returned on the first call); with `hoods`
    every neighbourhood gets its own intercept."""
    d = add_features(X)
    fill = fill or {"age": float(d["age"].median()), "condition": float(d["condition"].median())}
    out = pd.DataFrame(index=X.index)
    out["log_area"] = d["log_area"] - np.log(1500)
    out[["bedrooms", "bathrooms", "rooms_total"]] = d[["bedrooms", "bathrooms", "rooms_total"]]
    out["age"] = d["age"].fillna(fill["age"])
    out["age_sq"] = out["age"] ** 2
    out["condition"] = d["condition"].fillna(fill["condition"])
    out[["renovated", "garage", "pool"]] = d[["renovated", "garage", "pool"]]
    out["log_lot"] = np.log(d["lot_size"] / 6000).fillna(0.0)
    out["no_lot_size"] = d["lot_size"].isna()
    out[["sale_month", "months_after_break", "log_area_after_break"]] = d[["sale_month", "months_after_break", "log_area_after_break"]]
    out[["listing_photos", "odd_street_number"]] = d[["listing_photos", "odd_street_number"]]
    out["townhouse"], out["condo"] = d["property_type"] == "Townhouse", d["property_type"] == "Condo"
    if hoods:
        out = out.join(pd.get_dummies(d["neighbourhood"], prefix="hood").iloc[:, 1:])
    return out.astype(float), fill


class InferenceFrame(BaseEstimator, TransformerMixin):
    """`inference_frame` as a pipeline step: the fill values and the list of neighbourhoods are learned in `fit`."""

    def fit(self, X: pd.DataFrame, y=None):
        frame, self.fill_ = inference_frame(X)
        self.columns_ = list(frame.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return inference_frame(X, self.fill_)[0].reindex(columns=self.columns_, fill_value=0.0)


def linear_model() -> TransformedTargetRegressor:
    """The readable finalist: least squares on the log of the price, with one intercept per neighbourhood."""
    return TransformedTargetRegressor(regressor=Pipeline([("frame", InferenceFrame()), ("ols", LinearRegression())]), func=np.log, inverse_func=np.exp)


def price_per_sqft(train: pd.DataFrame) -> pd.Series:
    """Median price per square foot of each neighbourhood, from training sales."""
    return (train["sale_price"] / train["living_area"]).groupby(train["neighbourhood"]).median()


def plausible(df: pd.DataFrame, medians: pd.Series, price: str = "sale_price", factor: float = 4.0) -> pd.Series:
    """True when the price per square foot is within `factor` times the neighbourhood's median, either way.
    A price with a zero too many, or an area typed in square metres, lands about ten times off and fails."""
    ratio = (df[price] / df["living_area"]) / df["neighbourhood"].map(medians).fillna(medians.median())
    return ratio.between(1 / factor, factor)
