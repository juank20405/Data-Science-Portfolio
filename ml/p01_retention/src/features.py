"""Preparation for the retention project: engineered features and one preprocessing pipeline.

Everything that is learned from data (clipping limits, medians, scales, category rates) is learned inside the
pipeline, so in any train/validation split it only ever sees the training rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

NUMERIC = ["tenure_months", "monthly_charge", "price_increase_pct", "discount_pct", "hours_watched_30d", "hours_change_pct",
           "days_since_last_login", "support_tickets_90d", "payment_failures_6m", "satisfaction_score", "n_profiles", "age",
           "household_income_k", "app_version_minor"]
BINARY = ["has_kids_profile", "autopay"]
ORDINAL = {"plan": ["Basic", "Standard", "Premium"], "email_engagement": ["Low", "Medium", "High"]}
ONEHOT = ["contract", "payment_method", "acquisition_channel", "device_main", "signup_weekday"]
TARGET_ENCODED = ["city"]
ENGINEERED = ["tickets_per_year", "charge_per_profile", "hours_per_dollar", "barely_watching", "log_hours", "log_tenure", "new_and_hit"]
RAW_FEATURES = NUMERIC + BINARY + list(ORDINAL) + ONEHOT + TARGET_ENCODED


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Columns a retention analyst would build by hand. They use only the customer's own row, so nothing is learned."""
    out = df.copy()
    out["tickets_per_year"] = 12 * out["support_tickets_90d"] / out["tenure_months"].clip(lower=3)
    out["charge_per_profile"] = out["monthly_charge"] / out["n_profiles"]
    out["hours_per_dollar"] = out["hours_watched_30d"] / out["monthly_charge"]
    out["barely_watching"] = (out["hours_watched_30d"] < 3).astype(int)
    out["log_hours"] = np.log1p(out["hours_watched_30d"])
    out["log_tenure"] = np.log1p(out["tenure_months"])
    out["new_and_hit"] = ((out["contract"] == "Monthly") & (out["price_increase_pct"] >= 10) & (out["tenure_months"] < 6)).astype(int)
    return out


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to the range seen in training (0.1st to 99.9th percentile): impossible values stop steering the model."""

    def __init__(self, lower: float = 0.001, upper: float = 0.999):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_, self.high_ = np.nanquantile(X, self.lower, axis=0), np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)


def make_preprocessor(engineer: bool = True, scale: bool = True, indicator: bool = True) -> Pipeline:
    """Raw customer table -> numeric matrix. Clip, fill gaps (and flag them), scale, encode categories three ways."""
    numeric = NUMERIC + (ENGINEERED if engineer else [])
    number_steps = [("clip", Winsorizer()), ("fill", SimpleImputer(strategy="median", add_indicator=indicator))]
    if scale:
        number_steps.append(("scale", StandardScaler()))
    columns = ColumnTransformer([
        ("num", Pipeline(number_steps), numeric),
        ("bin", "passthrough", BINARY),
        ("ord", OrdinalEncoder(categories=list(ORDINAL.values())), list(ORDINAL)),
        ("hot", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), ONEHOT),
        ("tgt", Pipeline([("rate", TargetEncoder(target_type="binary", cv=KFold(5, shuffle=True, random_state=0))),
                          ("scale", StandardScaler() if scale else "passthrough")]), TARGET_ENCODED),
    ], verbose_feature_names_out=False)
    steps = [("engineer", FunctionTransformer(add_features))] if engineer else []
    return Pipeline(steps + [("columns", columns)])


def feature_names(pre: Pipeline) -> list[str]:
    """Names of the matrix columns a fitted preprocessor produces."""
    names = list(pre.named_steps["columns"].get_feature_names_out())
    return [n.replace("missingindicator_", "missing: ") for n in names]
