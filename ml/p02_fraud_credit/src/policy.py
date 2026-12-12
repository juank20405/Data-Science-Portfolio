"""From a probability to a decision and to dollars: which purchases to block, which loans to approve."""

from __future__ import annotations

import numpy as np
import pandas as pd


# ------------------------------------------------------------------------------------------------ purchases
def block_by_expected_cost(p_fraud: np.ndarray, amount: np.ndarray, cost_false_block: float) -> np.ndarray:
    """Block when letting the purchase through is expected to cost more than blocking it:
    p * amount (the fraud loss, if it is fraud)  >  (1 - p) * cost of blocking a good purchase."""
    return p_fraud * amount > (1 - p_fraud) * cost_false_block


def fraud_outcome(blocked: np.ndarray, is_fraud: np.ndarray, amount: np.ndarray, cost_false_block: float) -> dict:
    blocked, is_fraud = np.asarray(blocked, bool), np.asarray(is_fraud, bool)
    avoided, false_blocks = float(amount[blocked & is_fraud].sum()), int((blocked & ~is_fraud).sum())
    return {
        "blocked": int(blocked.sum()),
        "frauds blocked": int((blocked & is_fraud).sum()),
        "fraud loss avoided": avoided,
        "fraud loss suffered": float(amount[~blocked & is_fraud].sum()),
        "false blocks": false_blocks,
        "false block rate": false_blocks / max(int((~is_fraud).sum()), 1),
        "cost of false blocks": false_blocks * cost_false_block,
        "net saving": avoided - false_blocks * cost_false_block,
    }


# ------------------------------------------------------------------------------------------------ loans
def margin_if_repaid(amount: np.ndarray, term_months: np.ndarray, margin_rate: float, average_balance: float) -> np.ndarray:
    """Net interest margin a loan earns over its life when it is repaid."""
    return amount * average_balance * margin_rate * term_months / 12


def expected_loss(pd_: np.ndarray, lgd: float | np.ndarray, ead: np.ndarray) -> np.ndarray:
    """PD x LGD x EAD: chance of default, share lost if it defaults, balance owed at that moment."""
    return pd_ * lgd * ead


def expected_profit(
    pd_: np.ndarray,
    amount: np.ndarray,
    term_months: np.ndarray,
    lgd: float,
    ead_share: float,
    margin_rate: float,
    average_balance: float,
) -> np.ndarray:
    return (1 - pd_) * margin_if_repaid(amount, term_months, margin_rate, average_balance) - expected_loss(
        pd_, lgd, ead_share * amount
    )


def cutoff_pd(
    term_months: np.ndarray, lgd: float, ead_share: float, margin_rate: float, average_balance: float
) -> np.ndarray:
    """The probability of default at which a loan stops paying for itself. It depends on the term, not on the amount."""
    margin = average_balance * margin_rate * np.asarray(term_months) / 12
    return margin / (margin + lgd * ead_share)


def realised_profit(
    default: np.ndarray,
    amount: np.ndarray,
    term_months: np.ndarray,
    lgd: np.ndarray,
    ead: np.ndarray,
    margin_rate: float,
    average_balance: float,
) -> np.ndarray:
    return np.where(default == 1, -lgd * ead, margin_if_repaid(amount, term_months, margin_rate, average_balance))


def turnover(amount: np.ndarray, term_months: np.ndarray) -> float:
    """Portfolio turnover in the first year: principal collected divided by the average balance outstanding."""
    years = np.asarray(term_months) / 12
    collected, balance = amount / years, amount * (1 - 1 / (2 * years))
    return float(collected.sum() / balance.sum())


def book(
    approved: np.ndarray, loans: pd.DataFrame, truth: pd.DataFrame, margin_rate: float, average_balance: float
) -> dict:
    """What a set of approvals turns into: how many, how many go bad, what they earn and lose."""
    a = np.asarray(approved, bool)
    profit = realised_profit(
        loans["default"].to_numpy(),
        loans["loan_amount"].to_numpy(),
        loans["term_months"].to_numpy(),
        truth["lgd"].to_numpy(),
        truth["ead"].to_numpy(),
        margin_rate,
        average_balance,
    )
    lent = float(loans["loan_amount"].to_numpy()[a].sum())
    return {
        "applications": len(a),
        "approved": int(a.sum()),
        "approval rate": float(a.mean()),
        "delinquency rate": float(loans["default"].to_numpy()[a].mean()) if a.any() else 0.0,
        "lent": lent,
        "profit": float(profit[a].sum()),
        "credit loss": float(-profit[a & (loans["default"].to_numpy() == 1)].sum()),
        "portfolio turnover": (
            turnover(loans["loan_amount"].to_numpy()[a], loans["term_months"].to_numpy()[a]) if a.any() else 0.0
        ),
    }


def underwriters_rule(loans: pd.DataFrame) -> np.ndarray:
    """Today's rule of thumb: no late payment in two years, debt under 45% of income, at least a year of credit history."""
    return (
        (loans["past_delinquencies"] == 0) & (loans["debt_to_income"] < 0.45) & (loans["credit_history_months"] >= 12)
    ).to_numpy()
