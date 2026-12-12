"""The models compared in ML-03, from the appraiser's rule of thumb to gradient boosting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, GammaRegressor, HuberRegressor, LassoCV, LinearRegression, RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

SVR_ROWS = 5_000  # support vector regression is trained on a sample: its cost grows with the square of the rows
ALPHAS = np.logspace(-4, 1, 40)


class CompsRule(BaseEstimator, RegressorMixin):
    """What an appraiser does on the back of an envelope: the neighbourhood's median price per square foot, times
    the living area. It takes raw rows and answers in dollars."""

    def fit(self, X: pd.DataFrame, y):
        ppsf = pd.Series(np.asarray(y, dtype=float) / X["living_area"].to_numpy(), index=X.index)
        self.medians_ = ppsf.groupby(X["neighbourhood"]).median()
        self.city_ = float(ppsf.median())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (X["neighbourhood"].map(self.medians_).fillna(self.city_) * X["living_area"]).to_numpy()


def zoo(seed: int = 0) -> dict[str, tuple[object, str, bool]]:
    """name -> (estimator, family, learns the log of the price?)."""
    return {
        "Linear regression": (LinearRegression(), "linear", True),
        "Polynomial regression (degree 2)": (Pipeline([("poly", PolynomialFeatures(2, include_bias=False)), ("ols", LinearRegression())]), "linear", True),
        "Ridge": (RidgeCV(alphas=np.logspace(-3, 3, 25)), "linear", True),
        "Lasso": (LassoCV(alphas=ALPHAS, cv=5, random_state=seed, max_iter=5000), "linear", True),
        "Elastic Net": (ElasticNetCV(l1_ratio=0.5, alphas=ALPHAS, cv=5, random_state=seed, max_iter=5000), "linear", True),
        "Huber regression": (HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=500), "linear", True),
        "Gamma GLM": (GammaRegressor(alpha=1e-4, max_iter=1000), "linear", False),
        "Regression tree": (DecisionTreeRegressor(max_depth=9, min_samples_leaf=25, random_state=seed), "tree", True),
        "Random forest": (RandomForestRegressor(300, min_samples_leaf=3, max_features=0.5, n_jobs=2, random_state=seed), "ensemble", True),
        "Gradient boosting": (GradientBoostingRegressor(n_estimators=400, learning_rate=0.08, max_depth=4, subsample=0.8, random_state=seed), "ensemble", True),
        "XGBoost": (XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, n_jobs=2, random_state=seed), "ensemble", True),
        "LightGBM": (LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   n_jobs=2, random_state=seed, verbose=-1), "ensemble", True),
        "CatBoost": (CatBoostRegressor(iterations=800, learning_rate=0.06, depth=6, random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False),
                     "ensemble", True),
        "SVR (RBF kernel)": (SVR(C=3.0, epsilon=0.03, gamma="scale"), "kernel", True),
        "k-NN regression": (KNeighborsRegressor(n_neighbors=12, weights="distance"), "neighbours", True),
        "MLP regressor": (MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=2e-3, max_iter=400, early_stopping=True, random_state=seed), "neural", True),
    }
