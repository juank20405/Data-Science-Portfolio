"""The models of ML-02: four detectors that need no labels, the boosted model for purchases, and the loan benchmark."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM
from xgboost import XGBClassifier

DETECTOR_ROWS = {
    "Isolation Forest": 100_000,
    "LOF": 20_000,
    "One-Class SVM": 8_000,
    "Autoencoder": 60_000,
}  # training purchases each one can afford


def detectors(seed: int) -> dict:
    return {
        "Isolation Forest": IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=2),
        "LOF": LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=2),
        "One-Class SVM": OneClassSVM(nu=0.01, gamma="scale"),
        "Autoencoder": MLPRegressor(
            hidden_layer_sizes=(10, 4, 10), activation="tanh", max_iter=60, early_stopping=True, random_state=seed
        ),
    }


def fit_detector(name: str, model, X: np.ndarray):
    return model.fit(X, X) if name == "Autoencoder" else model.fit(X)


def unusualness(name: str, model, X: np.ndarray) -> np.ndarray:
    """Higher means more unusual, for every detector."""
    if name == "Autoencoder":
        return ((model.predict(X) - X) ** 2).mean(axis=1)  # how badly the purchase is rebuilt
    return -model.score_samples(X)


def boosted(seed: int, **overrides) -> XGBClassifier:
    params = dict(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=2,
        random_state=seed,
        eval_metric="aucpr",
    )
    return XGBClassifier(**{**params, **overrides})


def loan_benchmark(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=2,
        random_state=seed,
        eval_metric="logloss",
    )
