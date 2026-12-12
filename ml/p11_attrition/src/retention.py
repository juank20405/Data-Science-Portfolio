"""Models of who will resign, the lists they produce, and what a round of stay conversations is worth."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import people as pp

NUMERIC = pp.NUMERIC + ["tenure_log"]
CATEGORICAL = pp.CATEGORICAL
FEATURES = NUMERIC + CATEGORICAL
RULE_DEPARTMENTS = ["Customer Support", "Operations", "Sales"]  # where HR holds its stay conversations today
CAPACITY = 750  # conversations the HR partners can hold in a half-year: about one person in twenty
VACANCY_LOSS = 0.5  # share of a salary lost per day a position is empty (the rest is covered by colleagues, with overtime)
RAMP_MONTHS = {1: 0.9, 2: 1.5, 3: 2.1, 4: 2.7}  # months of salary lost while a new person reaches full speed, by level
INDUCTION = 2400.0  # three weeks of paid training for a new person in an hourly role

LABELS = {
    "tenure_months": "tenure (months)", "tenure_log": "tenure (log)", "level": "level", "pay_position": "pay against the market", "last_raise": "last raise",
    "months_since_promotion": "months since promotion", "promotions": "promotions so far", "rating": "performance rating", "absence_per_month": "absence days per month",
    "absence_change": "absences, last 3 months against the 3 before", "leave_per_month": "booked days off per month", "overtime": "overtime hours per month", "commute_km": "commute (km)",
    "months_with_manager": "months with the current manager", "no_manager": "team without a manager", "team_size": "team size", "team_resignations": "resignations in the team, last 12 months",
    "team_engagement": "team engagement (survey)", "team_response_rate": "team survey response rate", "part_time": "part time", "department": "department", "site": "site",
    "work_mode": "where they work", "hire_source": "how they were hired", "manager_flag": "manager's flight-risk mark",
}  # fmt: skip


def design(table: pd.DataFrame) -> pd.DataFrame:
    """Add the columns computed from other columns (no statistic of the data is used, so there is nothing to leak)."""
    return table.assign(tenure_log=np.log1p(table["tenure_months"]))


def split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """By date, never at random: what happened before 2025 to learn, 2025 to choose, 2026 kept apart to score."""
    return table[table["date"] < "2025-01-01"], table[(table["date"] >= "2025-01-01") & (table["date"] < "2026-01-01")], table[table["date"] >= "2026-01-01"]


def forward_folds(table: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds that respect time: learn on the first k prediction dates, check on the next one."""
    dates = np.sort(table["date"].unique())
    position = np.arange(len(table))
    return [(position[(table["date"] < d).to_numpy()], position[(table["date"] == d).to_numpy()]) for d in dates[1:]]


def preprocess(numeric: list[str] = NUMERIC, categorical: list[str] = CATEGORICAL, scale: bool = True) -> ColumnTransformer:
    """Fill gaps with the training median and flag them, put numbers on one scale, and turn categories into columns.
    Everything is learned from the rows the pipeline is fitted on, and only from them."""
    steps = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if scale else [])
    return ColumnTransformer([("num", make_pipeline(*steps), numeric), ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)], verbose_feature_names_out=False)


def logistic(c: float = 0.1, penalty: str = "l2", numeric: list[str] = NUMERIC, categorical: list[str] = CATEGORICAL) -> Pipeline:
    solver = {"l2": "lbfgs", "l1": "liblinear"}[penalty]
    return make_pipeline(preprocess(numeric, categorical), LogisticRegression(C=c, l1_ratio=1.0 if penalty == "l1" else 0.0, solver=solver, max_iter=3000, tol=1e-3, random_state=0))  # liblinear visits the columns in a random order: fixed, so that every run gives the same list


def tree(depth: int = 3, min_leaf: int = 300, numeric: list[str] = NUMERIC, categorical: list[str] = CATEGORICAL) -> Pipeline:
    return make_pipeline(preprocess(numeric, categorical, scale=False), DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf, random_state=0))


def forest(min_leaf: int = 40, trees: int = 150, max_features: float = 0.25, numeric: list[str] = NUMERIC, categorical: list[str] = CATEGORICAL, seed: int = 0) -> Pipeline:
    model = RandomForestClassifier(trees, min_samples_leaf=min_leaf, max_features=max_features, max_samples=0.5, oob_score=True, n_jobs=2, random_state=seed)
    return make_pipeline(preprocess(numeric, categorical, scale=False), model)


def score(model: Pipeline, table: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(table)[:, 1]


def forward_auc(make, table: pd.DataFrame) -> list[float]:
    """AUC of a model on each forward fold."""
    out = []
    for fit_rows, check_rows in forward_folds(table):
        model = make().fit(table.iloc[fit_rows], table.iloc[fit_rows]["leaves"])
        out.append(roc_auc_score(table.iloc[check_rows]["leaves"], score(model, table.iloc[check_rows])))
    return out


# ------------------------------------------------------------------------------- what the company does without a model
def hr_rule(table: pd.DataFrame) -> np.ndarray:
    """Today's rule as a score: people with 6 to 24 months in the three departments with most turnover first (the newest
    of them at the top), everybody else after, in no particular order."""
    in_rule = table["department"].isin(RULE_DEPARTMENTS) & table["tenure_months"].between(6, 24)
    return np.where(in_rule, 2 - table["tenure_months"] / 100, 0.0)


TENURE_BANDS = [0, 6, 12, 24, 48, 96, 1000]


def spreadsheet(train: pd.DataFrame) -> pd.Series:
    """The benchmark a careful analyst would build in a spreadsheet: the resignation rate of each department and tenure
    band in the past, smoothed towards the department's own rate when a cell is small."""
    band = pd.cut(train["tenure_months"].fillna(36), TENURE_BANDS, right=False)
    cell = train.groupby([train["department"], band], observed=True)["leaves"].agg(["sum", "size"])
    dept = train.groupby("department")["leaves"].mean()
    return ((cell["sum"] + 30 * cell.index.get_level_values(0).map(dept)) / (cell["size"] + 30)).rename("rate")


def spreadsheet_score(rates: pd.Series, table: pd.DataFrame) -> np.ndarray:
    band = pd.cut(table["tenure_months"].fillna(36), TENURE_BANDS, right=False)
    return rates.reindex(pd.MultiIndex.from_arrays([table["department"], band])).fillna(rates.mean()).to_numpy()


def pick(table: pd.DataFrame, scores: np.ndarray, capacity: int = CAPACITY, seed: int = 0) -> np.ndarray:
    """The `capacity` people with the highest score on each prediction date (ties broken by a fixed draw)."""
    tie = np.random.default_rng(seed).random(len(table))
    order = pd.DataFrame({"date": table["date"].to_numpy(), "score": scores, "tie": tie}).sort_values(["score", "tie"], ascending=False)
    chosen = np.zeros(len(table), bool)
    chosen[order.groupby("date").head(capacity).index.to_numpy()] = True
    return chosen


def list_quality(leaves: np.ndarray, chosen: np.ndarray, scores: np.ndarray | None = None) -> dict:
    """Precision, recall and balanced accuracy of a list, and the AUC of the score behind it."""
    leaves, chosen = np.asarray(leaves, bool), np.asarray(chosen, bool)
    tp, fp, fn, tn = (chosen & leaves).sum(), (chosen & ~leaves).sum(), (~chosen & leaves).sum(), (~chosen & ~leaves).sum()
    recall, specificity = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    out = {"on the list": int(chosen.sum()), "resigned": int(tp), "precision": tp / max(tp + fp, 1), "recall": recall, "specificity": specificity,
           "balanced accuracy": (recall + specificity) / 2, "accuracy": (tp + tn) / len(leaves)}  # fmt: skip
    if scores is not None:
        out["AUC"] = roc_auc_score(leaves, scores)
    return out


# -------------------------------------------------------------------------------------------- what a resignation costs
def replacement_cost(table: pd.DataFrame, requisitions: pd.DataFrame, before: str, vacancy_loss: float = VACANCY_LOSS) -> pd.DataFrame:
    """What it costs to replace each person if they resign: recruiting (the company's own average for the department and
    level), the weeks the position stays empty, and the months the new person takes to reach full speed. Uses only
    vacancies filled before `before`."""
    filled = requisitions[requisitions["hired_employee_id"].notna() & (requisitions["start_date"] < before)].copy()
    filled["cost"] = filled[pp.COST_COLUMNS].sum(axis=1)
    filled["days_empty"] = (filled["start_date"] - filled["opened"]).dt.days
    filled["level"] = filled["level"].map({"Associate": 1, "Specialist": 2, "Senior": 3, "Manager": 4})
    by_cell = filled.groupby(["department", "level"])["cost"].agg(["mean", "size"])
    by_level = filled.groupby("level")["cost"].mean()
    cell = pd.MultiIndex.from_arrays([table["department"], table["level"]])
    shrunk = (by_cell["mean"] * by_cell["size"]).reindex(cell).fillna(0).to_numpy() + 20 * table["level"].map(by_level).to_numpy()
    recruiting = shrunk / (by_cell["size"].reindex(cell).fillna(0).to_numpy() + 20)
    days = table["department"].map(filled.groupby("department")["days_empty"].median()).fillna(filled["days_empty"].median()).to_numpy()
    salary = table["salary"].to_numpy()
    hourly = table["overtime"].notna().to_numpy()
    out = pd.DataFrame({"recruiting": recruiting, "empty position": days * salary / 365 * vacancy_loss, "reaching full speed": table["level"].map(RAMP_MONTHS).to_numpy() * salary / 12,
                        "induction": np.where(hourly, INDUCTION, 0.0)}, index=table.index)  # fmt: skip
    out["total"] = out.sum(axis=1)
    return out


def conversation_cost(table: pd.DataFrame, plan: dict) -> pd.DataFrame:
    """What a stay conversation costs for each person under the company's policy: the time of the manager and the HR
    partner, and a pay correction for whoever is far below the market. Computable before the conversation."""
    position = table["pay_position"].to_numpy()
    market = table["salary"].to_numpy() / position
    fix = position < plan["pay threshold"]
    pay = np.where(fix, (plan["pay corrected to"] - position) * market, 0.0)
    return pd.DataFrame({"pay corrected": fix, "pay": pay, "total": plan["cost of the conversation"] + pay}, index=table.index)


def pilot_effect(pilot: pd.DataFrame, emp: pd.DataFrame, start: str, months: int = pp.HORIZON_MONTHS) -> dict:
    """The randomised pilot read as an experiment: resignations in the six months after, by arm."""
    start = pd.Timestamp(start)
    f = pilot.merge(emp[["employee_id", "leave_type", "resignation_notice_date"]], on="employee_id")
    f["resigned"] = (f["leave_type"] == "Resignation") & (f["resignation_notice_date"] >= start) & (f["resignation_notice_date"] < start + pd.DateOffset(months=months))
    g = f.groupby("arm")["resigned"].agg(["sum", "size", "mean"])
    x0, n0, x1, n1 = g.loc["Control", "sum"], g.loc["Control", "size"], g.loc["Conversation", "sum"], g.loc["Conversation", "size"]
    rr = (x1 / n1) / (x0 / n0)
    se = np.sqrt(1 / x1 - 1 / n1 + 1 / x0 - 1 / n0)
    return {"table": g, "counts": (int(x0), int(n0), int(x1), int(n1)), "risk ratio": float(rr), "risk ratio low": float(np.exp(np.log(rr) - 1.96 * se)), "risk ratio high": float(np.exp(np.log(rr) + 1.96 * se)),
            "cost per conversation": float(f.loc[f["arm"] == "Conversation", "cost"].mean()), "share pay corrected": float(f.loc[f["arm"] == "Conversation", "pay_corrected"].mean())}  # fmt: skip
