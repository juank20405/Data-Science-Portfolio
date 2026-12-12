"""The money side: rules for accepting bookings above capacity, the price response, and the hotels' profit and loss.

A rule for accepting bookings cannot be judged on the bookings the hotel already has, because the bookings it
turned away are not in the export. The simulator kept every request, so `run` plays the three years again under
another rule and returns the nights it would have produced. The rules never see what the simulator knows about a
guest: the model rule works with the probabilities of the notebook's own classifier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as st

from ..data_gen import simulate as sim

SHAPE = (len(sim.HOTELS), sim.NIGHTS)
TAX_RATE = sim.TAX_RATE
HOTEL_INDEX = {name: k for k, name in enumerate(sim.HOTELS)}


# ----------------------------------------------------------------------------------------------- the request pool
def pool_frame(world: sim.World, days_left: int | np.ndarray | None = None, price: np.ndarray | None = None) -> pd.DataFrame:
    """Every request the hotels received, accepted or not, with the inputs the classifier uses.

    days_left: the moment the question is asked (default: the day the request was made). price: the price index of
    each hotel and night (default: the prices of history), because the rate a guest pays is one of the inputs."""
    pool = world.pool
    price = pool["price"] if price is None else price
    days = sim.calendar()
    arrive = pool["arrive"]
    left = pool["lead"] if days_left is None else np.broadcast_to(days_left, arrive.shape)
    return pd.DataFrame(
        {
            "days_left": left,
            "nights": pool["stay"],
            "adults": pool["adults"],
            "children": pool["children"],
            "repeat_guest": pool["repeat"],
            "previous_cancellations": pool["previous"],
            "special_requests": pool["requests"],
            "adr": np.round(pool["rate_base"] * price[pool["hotel"], arrive], 2),
            "hotel": np.array(sim.HOTELS)[pool["hotel"]],
            "channel": np.array(sim.CHANNELS)[pool["channel"]],
            "deposit_type": np.array(sim.DEPOSITS)[pool["deposit"]],
            "month": days["month"].to_numpy()[arrive],
            "weekday": days["weekday"].to_numpy()[arrive],
        }
    )


def show_table(predict_gone, world: sim.World, price: np.ndarray | None = None) -> np.ndarray:
    """Chance of turning up of every request at each checkpoint, according to `predict_gone(frame) -> P(does not arrive)`."""
    table = np.empty((len(world.pool["hotel"]), len(sim.GRID)))
    for j, days in enumerate(sim.GRID):
        table[:, j] = 1 - predict_gone(pool_frame(world, int(days), price))
    return table


# ------------------------------------------------------------------------------------------------------ the rules
def caution(margin: np.ndarray, walk_cost: np.ndarray) -> np.ndarray:
    """How many standard deviations of safety to keep, from the two costs (the newsvendor's critical ratio).

    One more booking is worth accepting while (chance the hotel is not full) × margin of a room exceeds
    (chance it is full) × cost of walking the guest: the hotel should be full with probability margin / (margin + walk)."""
    return st.norm.ppf(walk_cost / (margin + walk_cost))


def per_hotel(values) -> np.ndarray:
    """A value per hotel, or the same for both, as the table per hotel and night the engine reads."""
    return np.broadcast_to(np.asarray(values, dtype=float).reshape(-1, 1), SHAPE).copy()


def run(world: sim.World, rule: str = "today", extra=0.0, table: np.ndarray | None = None, z=0.0, price: np.ndarray | None = None, stress: float = 1.0, elasticity=None) -> sim.Run:
    """Play every request again under a rule for accepting bookings.

    "today": sell while the bookings on the books are below the number of rooms. "flat": the same with `extra`
    (a share of the rooms, one value or one per hotel) on top. "model": sell while the guests expected to turn up,
    plus `z` standard deviations, fit in the hotel, with the chances in `table`. "oracle": knows who will come.
    `stress` and `elasticity` change the world itself (how often guests cancel in 2026, how they answer to price) for the "what if" questions."""
    if rule in ("today", "flat"):
        limit = np.round(sim.ROOMS[:, None] * (1 + per_hotel(extra if rule == "flat" else 0.0)))
        return sim.replay(world, price=price, limit=limit, stress=stress, elasticity=elasticity)
    if rule == "model":
        return sim.replay(world, price=price, mode=np.ones(SHAPE, dtype=np.int64), caution=per_hotel(z), show_table=table, stress=stress, elasticity=elasticity)
    if rule == "oracle":
        return sim.replay(world, price=price, mode=np.full(SHAPE, 2, dtype=np.int64), stress=stress, elasticity=elasticity)
    raise ValueError(rule)


# ------------------------------------------------------------------------------------------------------ the money
def ledger(nights: pd.DataFrame, walk_scale: float = 1.0) -> pd.DataFrame:
    """Every hotel-night in money: revenue, what goes to the channels, cost of the occupied rooms, cost of the walks."""
    k = nights["hotel"].map(HOTEL_INDEX).to_numpy()
    out = nights.copy()
    out["revenue"] = out["room_revenue"] + out["fees"]
    out["variable_cost"] = sim.VARIABLE_COST[k] * out["occupied"]
    out["walk_cost"] = sim.WALK_COST[k] * walk_scale * out["walked"]
    out["contribution"] = out["revenue"] - out["commission"] - out["variable_cost"] - out["walk_cost"]
    return out


def scorecard(nights: pd.DataFrame, year: int | None = 2026, walk_scale: float = 1.0) -> pd.Series:
    """The KPIs of a set of nights (one hotel or both)."""
    rows = ledger(nights if year is None else nights[nights["date"].dt.year == year], walk_scale)
    available = rows["rooms"].sum()
    return pd.Series(
        {
            "occupancy": rows["occupied"].sum() / available,
            "ADR": rows["room_revenue"].sum() / rows["occupied"].sum(),
            "RevPAR": rows["room_revenue"].sum() / available,
            "revenue per night": rows["room_revenue"].sum() / rows["date"].nunique(),
            "room revenue": rows["room_revenue"].sum(),
            "fees kept": rows["fees"].sum(),
            "guests walked": rows["walked"].sum(),
            "nights with a walk": float((rows["walked"] > 0).sum()),
            "requests turned away": rows["turned_away"].sum(),
            "contribution": rows["contribution"].sum(),
        }
    )


def pnl(nights: pd.DataFrame, year: int = 2026, walk_scale: float = 1.0) -> pd.DataFrame:
    """Profit and loss of the year, by hotel and for the company: from room revenue down to net profit and cash flow."""
    rows = ledger(nights[nights["date"].dt.year == year], walk_scale)
    table = rows.groupby("hotel", sort=False)[["room_revenue", "fees", "commission", "variable_cost", "walk_cost"]].sum().T
    table = table[sim.HOTELS]
    fixed, depreciation, interest = sim.FIXED_COST_YEAR, sim.DEPRECIATION_YEAR, sim.INTEREST_YEAR
    revenue = table.loc["room_revenue"] + table.loc["fees"]
    ebitda = revenue - table.loc["commission"] - table.loc["variable_cost"] - table.loc["walk_cost"] - fixed
    before_tax = ebitda - depreciation - interest
    tax = TAX_RATE * before_tax.clip(lower=0)
    net = before_tax - tax
    out = pd.DataFrame(
        {
            "Room revenue": table.loc["room_revenue"],
            "Cancellation and no-show fees": table.loc["fees"],
            "Revenue": revenue,
            "Channel commissions": -table.loc["commission"],
            "Variable cost of occupied rooms": -table.loc["variable_cost"],
            "Cost of walking guests": -table.loc["walk_cost"],
            "Fixed costs": -fixed,
            "EBITDA": ebitda,
            "Depreciation": -depreciation,
            "Interest": -interest,
            "Tax": -tax,
            "Net profit": net,
            "Cash flow from operations": net + depreciation,
        }
    ).T
    out["Company"] = out.sum(axis=1)
    return out


def margins(table: pd.DataFrame) -> pd.DataFrame:
    """EBITDA margin and net margin from a profit and loss table."""
    return pd.DataFrame({"EBITDA margin": table.loc["EBITDA"] / table.loc["Revenue"], "net margin": table.loc["Net profit"] / table.loc["Revenue"]}).T


def room_margin(nights: pd.DataFrame) -> pd.Series:
    """What one more occupied room leaves, per hotel: the average rate, less the channel's share and the variable cost."""
    rows = ledger(nights)
    by = rows.groupby("hotel", sort=False)[["room_revenue", "commission", "variable_cost", "occupied"]].sum().loc[sim.HOTELS]
    return (by["room_revenue"] - by["commission"] - by["variable_cost"]) / by["occupied"]


# ---------------------------------------------------------------------------------------------- one night, drawn
def draw_night(p_show: np.ndarray, draws: int = 20_000, seed: int = 0) -> np.ndarray:
    """Monte Carlo of one night: each booking turns up or not with its own probability; returns guests per draw."""
    rng = np.random.default_rng(seed)
    return (rng.random((draws, len(p_show))) < p_show[None, :]).sum(axis=1)


def extra_bookings(p_show: np.ndarray, p_new: float, rooms: int, margin: float, walk_cost: float, most: int = 30, draws: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """Expected result of accepting k more bookings like `p_new` on a night that already holds the bookings in `p_show`."""
    rng = np.random.default_rng(seed)
    base = (rng.random((draws, len(p_show))) < p_show[None, :]).sum(axis=1)
    added = np.cumsum(rng.random((draws, most)) < p_new, axis=1)
    rows = [(0, base.mean(), np.minimum(base, rooms).mean(), np.maximum(base - rooms, 0).mean(), (base > rooms).mean())]
    for k in range(1, most + 1):
        guests = base + added[:, k - 1]
        rows.append((k, guests.mean(), np.minimum(guests, rooms).mean(), np.maximum(guests - rooms, 0).mean(), (guests > rooms).mean()))
    out = pd.DataFrame(rows, columns=["extra bookings", "guests expected", "rooms filled", "guests walked", "chance of a walk"])
    out["profit"] = margin * out["rooms filled"] - walk_cost * out["guests walked"]
    out["gain"] = out["profit"] - out["profit"].iloc[0]
    return out


# ---------------------------------------------------------------------------------------------- price and demand
def demand_frame(log: pd.DataFrame) -> pd.DataFrame:
    """One row per hotel and night for the price regression: log of the requests received and log of the price index."""
    frame = log[log["requests"] > 0].copy()
    frame["log_requests"] = np.log(frame["requests"])
    frame["log_price"] = np.log(frame["price_index"])
    frame["in_test"] = frame["price_test"].notna()
    frame["trend"] = (frame["date"] - frame["date"].min()).dt.days / 365
    frame["spell"] = np.where(frame["date"] < pd.Timestamp("2025-01-01"), "first", "second")
    return frame


def fit_price(frame: pd.DataFrame, how: str):
    """Three ways of estimating how requests answer to price, for the rows of one hotel.

    "naive": log requests on log price, nothing else. "controlled": adding season, weekday, event and trend.
    "experiment": only the nights of the price test, where the price was moved by a draw; weekday, event and spell
    as controls to tighten the estimate. Standard errors allow for one night's surprise carrying over to the next
    (Newey-West, seven lags)."""
    if how == "experiment":
        frame = frame[frame["in_test"]]
    columns = [frame[["log_price"]].astype(float)]
    if how != "naive":
        columns.append(pd.get_dummies(frame["weekday"], prefix="weekday", drop_first=True, dtype=float))
        columns.append(frame[["event"]].astype(float))
    if how == "controlled":
        columns.append(pd.get_dummies(frame["season"], prefix="season", drop_first=True, dtype=float))
        columns.append(frame[["trend"]])
    if how == "experiment":
        columns.append(pd.get_dummies(frame["spell"], prefix="spell", drop_first=True, dtype=float))
    X = sm.add_constant(pd.concat(columns, axis=1))
    X = X.loc[:, X.nunique() > 1].assign(const=1.0)
    plain = sm.OLS(frame["log_requests"], X).fit()
    return plain, plain.get_robustcov_results(cov_type="HAC", maxlags=7)


def price_table(low: float = -0.15, high: float = 0.15, step: float = 0.05) -> np.ndarray:
    return np.round(np.arange(low, high + 1e-9, step), 2)


def reprice(world: sim.World, change, floor: float = 0.85, ceiling: float | None = None) -> np.ndarray:
    """The price index of history multiplied by (1 + change) for each hotel, kept inside the range the hotels have used."""
    base = world.pool["price"]
    ceiling = float(base.max()) if ceiling is None else ceiling
    return np.clip(np.round(base * (1 + per_hotel(change)), 3), floor, ceiling)


def predicted_change(night_year: pd.DataFrame, change: float, elasticity: float, variable_cost: float) -> dict:
    """Back-of-envelope effect of a price change on one hotel's year, from the estimated elasticity and its own nights.

    On a night that turned requests away the hotel loses nothing until demand falls below what it sold; on the
    other nights sales move with demand. Revenue and commissions move with sales and price, variable costs with sales."""
    demand = (1 + change) ** elasticity
    accepted = (night_year["requests"] - night_year["turned_away"]).clip(lower=1)
    kept = np.where(night_year["turned_away"] > 0, np.minimum(night_year["requests"] * demand, accepted) / accepted, demand)
    revenue = (night_year["room_revenue"] * kept * (1 + change)).sum()
    commission = (night_year["commission"] * kept * (1 + change)).sum()
    variable = (variable_cost * night_year["occupied"] * kept).sum()
    before = night_year["room_revenue"].sum() - night_year["commission"].sum() - variable_cost * night_year["occupied"].sum()
    return {"room revenue": float(revenue / night_year["room_revenue"].sum() - 1), "contribution": float(revenue - commission - variable - before), "rooms": float((night_year["occupied"] * kept).sum() / night_year["occupied"].sum() - 1)}
