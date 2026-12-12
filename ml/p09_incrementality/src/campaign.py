"""The upgrade campaign: cleaning the CRM export, splitting it, the models' ingredients and the campaign's accounting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..data_gen import simulate as sim

TREATED, CONTROL = "Campaign", "Control"
NUMERIC = ["employees", "seats", "tenure_months", "plan_fill", "usage_trend", "days_since_login", "features_used", "tried_pro_feature", "email_open_rate",
           "prior_contacts_90d", "support_tickets_90d", "nps_last"]  # fmt: skip
CATEGORICAL = ["segment", "industry", "billing"]
FEATURES = NUMERIC + CATEGORICAL  # everything here is known the day before the campaign starts
POST_CAMPAIGN = ["campaign_emails_opened", "call_connected", "offer_redeemed", "plan_after", "logins_during_campaign", "upgrade_day"]  # filled in afterwards

# what one upgrade is worth in its first year
REVENUE_ALONE = sim.EXTRA_REVENUE  # $600: twelve months of the price difference, paid in full
REVENUE_OFFER = sim.EXTRA_REVENUE - sim.DISCOUNT  # $550: the first month at the Starter price
MARGIN_ALONE = REVENUE_ALONE - sim.COST_TO_SERVE * sim.EXTRA_REVENUE  # $480 after the cost of serving Pro
MARGIN_OFFER = REVENUE_OFFER - sim.COST_TO_SERVE * sim.EXTRA_REVENUE  # $430
COST = sim.CONTACT_COST  # $6 per account contacted


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The export as an analysis table, and a log of every repair with the number of rows it touched."""
    log = []
    frame = raw.drop_duplicates("account_id", keep="first").reset_index(drop=True)
    log.append(("accounts exported twice", len(raw) - len(frame), "kept one row per account_id"))
    impossible = frame["tenure_months"] < 0
    frame.loc[impossible, "tenure_months"] = np.nan
    log.append(("negative tenure (sign-up dated after the export)", int(impossible.sum()), "set to missing: the true value is unknown"))
    no_industry = frame["industry"].isna()
    frame["industry"] = frame["industry"].fillna("Unknown")
    log.append(("industry missing", int(no_industry.sum()), "own category 'Unknown'"))
    log.append(("employees missing", int(frame["employees"].isna().sum()), "left missing; the models are told it is missing"))
    log.append(("satisfaction score missing (survey not answered)", int(frame["nps_last"].isna().sum()), "left missing; not answering is information too"))
    frame["plan_fill"] = frame["invoices_30d"] / sim.PLAN_LIMIT  # share of the plan's monthly allowance in use
    frame["treated"] = (frame["group"] == TREATED).astype(int)
    frame["propensity"] = frame["segment"].map(sim.TREATED_SHARE).astype(float)  # chance the design gave each account of being contacted
    return frame, pd.DataFrame(log, columns=["problem", "rows", "what was done"])


def split(frame: pd.DataFrame, seed: int, shares: tuple[float, float] = (0.40, 0.15)) -> np.ndarray:
    """'train', 'validation' or 'test' for every account, at random inside each segment and group so all three look alike."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(frame), dtype=object)
    for _, rows in frame.groupby(["segment", "group"]).indices.items():
        rows = rng.permutation(rows)
        a, b = int(round(shares[0] * len(rows))), int(round((shares[0] + shares[1]) * len(rows)))
        fold[rows[:a]], fold[rows[a:b]], fold[rows[b:]] = "train", "validation", "test"
    return fold


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """The inputs of every model: only what was known before the campaign."""
    X = frame[FEATURES].copy()
    for column in CATEGORICAL:
        X[column] = pd.Categorical(X[column], categories=sorted(frame[column].unique()))
    return X


def _numeric_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in CATEGORICAL]


def logistic(C: float = 1.0):
    """Logistic regression: missing numbers get the median plus a 'was missing' flag, numbers are standardised, categories one-hot."""
    numbers = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    prepare = make_column_transformer((numbers, _numeric_columns), (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL))
    return make_pipeline(prepare, LogisticRegression(C=C, max_iter=500))


class _Weighted:
    """A pipeline whose last step accepts sample weights under the plain name `sample_weight`."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def fit(self, X, y, sample_weight=None):
        extra = {} if sample_weight is None else {"logisticregression__sample_weight": sample_weight}
        self.pipeline.fit(X, y, **extra)
        return self

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)


def logistic_weighted(C: float = 1.0):
    return _Weighted(logistic(C))


BOOST = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
             reg_lambda=5.0, verbose=-1, n_jobs=2, random_state=0)  # fmt: skip


def boosted(**changes):
    """Gradient-boosted trees for a yes/no outcome. Small trees and large leaves: an effect of two points needs many accounts to be seen."""
    return LGBMClassifier(**(BOOST | changes))


def boosted_effect(**changes):
    """The same trees predicting a number (the X-learner's second step predicts an effect, not a yes/no)."""
    return LGBMRegressor(**(BOOST | {"n_estimators": 150} | changes))


def kpis(contacted: float, responders: float, alone: float) -> dict[str, float]:
    """The campaign's scorecard, both ways of counting.

    contacted: accounts contacted. responders: how many of them upgraded. alone: how many of them would have
    upgraded without the campaign (from the control group). The 'attributed' numbers credit the campaign with every
    responder; the 'incremental' ones only with the responders it created.
    """
    spend = contacted * COST
    incremental = responders - alone
    revenue = responders * REVENUE_OFFER
    extra_revenue = revenue - alone * REVENUE_ALONE
    extra_margin = responders * MARGIN_OFFER - alone * MARGIN_ALONE
    return {
        "accounts contacted": contacted,
        "spend": spend,
        "responders": responders,
        "would have upgraded anyway": alone,
        "incremental responders": incremental,
        "incremental lift": incremental / alone if alone > 0 else np.nan,
        "CPA": spend / responders if responders > 0 else np.nan,
        "cost per incremental response": spend / incremental if incremental > 0 else np.nan,
        "attributed revenue": revenue,
        "ROAS": revenue / spend if spend > 0 else np.nan,
        "incremental revenue": extra_revenue,
        "incremental ROAS": extra_revenue / spend if spend > 0 else np.nan,
        "incremental margin": extra_margin,
        "profit": extra_margin - spend,
        "ROI": (extra_margin - spend) / spend if spend > 0 else np.nan,
    }
