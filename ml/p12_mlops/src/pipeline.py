"""Train, measure, gate, register: the steps a release goes through, as functions and as a command line.

The notebook calls the functions. The continuous-integration workflow (`deploy/ci.yml`) calls the command line:

    python -m p12_mlops.src.pipeline train --registry DIR     train the candidate on ML-01's training customers and log the run
    python -m p12_mlops.src.pipeline gate  --registry DIR     compare it with the model in production and move it to Staging if it passes
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mlkit import calibration
from p01_retention.data_gen import simulate as p1
from p01_retention.src import features as F
from p12_mlops.src.registry import Registry, fingerprint_files, fingerprint_frame

FEATURES = list(F.RAW_FEATURES)
CONTACT_SHARE = 0.10
FLOOR_AUC = 0.78           # a candidate below this is not released, whatever it is compared with
TOLERANCE_AUC = 0.005      # a candidate may not be worse than the model in production by more than this
CEILING_ECE = 0.03
CODE = [Path(__file__), Path(F.__file__), Path(p1.__file__)]


def ml01_split() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """The customers of ML-01 and the same three-way split it used (60% train, 20% validation, 20% test)."""
    raw, _, _ = p1.simulate()
    y = raw["churned"].to_numpy()
    i_train, i_rest = train_test_split(np.arange(len(raw)), train_size=0.6, stratify=y, random_state=p1.SEED)
    i_val, i_test = train_test_split(i_rest, test_size=0.5, stratify=y[i_rest], random_state=p1.SEED)
    return raw, i_train, i_val, i_test


def make_model(kind: str = "logistic", seed: int = 0) -> Pipeline:
    """The model of ML-01 as one object (raw customer table in, probability out), or its gradient-boosting challenger."""
    model = (LogisticRegression(max_iter=3000) if kind == "logistic" else
             LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.8, n_jobs=2, random_state=seed, verbose=-1))
    return Pipeline([("prepare", F.make_preprocessor()), ("model", model)])


def scorecard(y: np.ndarray, p: np.ndarray) -> dict:
    """The four numbers every version is judged on."""
    k = int(CONTACT_SHARE * len(y))
    return {"ROC AUC": float(roc_auc_score(y, p)), "leavers in top 10%": float(y[np.argsort(-p, kind="stable")[:k]].mean()),
            "ECE": float(calibration.ece(y, p)), "log-loss": float(log_loss(y, p))}


def train_candidate(registry: Registry, when: str = "2026-12-15", kind: str = "logistic") -> str:
    raw, i_train, i_val, _ = ml01_split()
    model = make_model(kind).fit(raw.iloc[i_train][FEATURES], raw["churned"].to_numpy()[i_train])
    metrics = scorecard(raw["churned"].to_numpy()[i_val], model.predict_proba(raw.iloc[i_val][FEATURES])[:, 1])
    return registry.log_run(f"{kind}, ML-01 training customers", model, {"model": kind, "rows": len(i_train), "features": len(FEATURES)},
                            {k: round(v, 4) for k, v in metrics.items()}, fingerprint_frame(raw.iloc[i_train]), fingerprint_files(CODE), p1.SEED, when)


def gate(registry: Registry, when: str = "2026-12-15") -> dict:
    """Release rule: good enough in absolute terms, calibrated, and not worse than what is in production."""
    runs = registry.runs()
    run_id, candidate = runs.index[-1], runs.iloc[-1]
    live = registry.version_in("Production")
    live_auc = registry.lineage(live)["metrics"]["ROC AUC"] if live else None
    checks = {"AUC above the floor": candidate["ROC AUC"] >= FLOOR_AUC, "calibrated": candidate["ECE"] <= CEILING_ECE,
              "not worse than production": live_auc is None or candidate["ROC AUC"] >= live_auc - TOLERANCE_AUC}
    passed = all(checks.values())
    if passed:
        version = registry.register(run_id, when, "ci")
        registry.transition(version, "Staging", when, "ci", "passed the release gate")
    return {"run": run_id, "passed": bool(passed), "checks": {k: bool(v) for k, v in checks.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "gate"])
    parser.add_argument("--registry", default=os.environ.get("REGISTRY", "registry"))
    args = parser.parse_args()
    store = Registry(args.registry)
    print(json.dumps({"run": train_candidate(store)} if args.step == "train" else gate(store)))
    raise SystemExit(0 if args.step == "train" or store.version_in("Staging") else 1)
