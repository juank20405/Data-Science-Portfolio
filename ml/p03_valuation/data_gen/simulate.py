"""Simulator for ML-03: a city's housing market with a known truth.

Everything is generated here, from a fixed seed. Nothing comes from an employer or a client.

What is planted on purpose, so that every method in the notebook can be checked against it:

- **A fair value for every property**, built from a formula (`_log_value`). The sale price is that value plus
  negotiation luck. Real data never shows the fair value; here it is kept in the `truth` tables.
- **Non-linear effects**: each extra square foot is worth less than the one before (elasticity 0.72), age follows a
  U shape (new and historic homes carry a premium), and space is worth more in prime neighbourhoods (an interaction).
- **Three places the data never names**: a waterfront, a park and a transit hub raise the value of whatever lies
  within a couple of kilometres. No column says so; only the coordinates do. Poor condition also costs more in an
  old home than in a recent one, and a fourth bedroom is worth more where schools are good.
- **Heteroscedasticity**: prices of large and of very old homes scatter more around their fair value.
- **Multicollinearity**: bedrooms, bathrooms and total rooms are all driven by living area.
- **A structural break**: the market rises 0.6% a month for 24 months and then falls 0.8% a month, and after the
  break buyers pay less for extra space (elasticity 0.66).
- **Autocorrelation**: the market index carries month-to-month shocks that fade slowly.
- **Outliers of two kinds**: data-entry errors (a price with one zero too many or too few, an area typed in square
  metres) and genuine luxury homes, which are not errors.
- **Missing values**: year built (at random), condition (more often in cheaper neighbourhoods), lot size (absent
  for condos by construction).
- **Two columns that mean nothing**: the number of photos in the listing and the parity of the street number.
- **Mispriced listings**: most sellers ask a little above fair value; a minority in a hurry asks well below it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 20261210
N = 20_000  # properties sold over three years
N_LISTINGS = 2_000  # properties for sale today
N_HOODS = 40
MONTHS = 36
BREAK = 24  # last month of the rising market
ELASTICITY, ELASTICITY_AFTER = 0.72, 0.66  # of price to living area, before and after the break
TREND, TREND_AFTER = 0.006, -0.008  # monthly change of the market, in log points
NOISE = ["listing_photos", "odd_street_number"]
AMENITIES = {"waterfront": (6.0, 3.5, 0.30), "park": (-4.5, 5.0, 0.22), "transit hub": (-2.0, -6.5, 0.18)}  # x km, y km, premium in log points
AMENITY_REACH = 2.0  # kilometres over which an amenity's premium fades to about a third

# the investment case used in chapter 10
CLOSING_COST = 0.03  # paid on top of the purchase price
SELLING_COST = 0.06  # paid when the property is sold again
OPERATING_SHARE = 0.28  # of rent: taxes, insurance, management
VACANCY = 0.06  # share of the year without a tenant
HOLD_YEARS = 5
DISCOUNT_RATE = 0.07  # the fund's required annual return
APPRECIATION = 0.035  # expected yearly rise of values

DICTIONARY = {
    "neighbourhood": "One of 40 neighbourhoods of the city.",
    "property_type": "House, townhouse or condo.",
    "living_area": "Heated living area, in square feet.",
    "lot_size": "Size of the lot, in square feet. Empty for condos.",
    "bedrooms": "Number of bedrooms.",
    "bathrooms": "Number of bathrooms (halves allowed).",
    "rooms_total": "All rooms, including bedrooms and bathrooms.",
    "year_built": "Year the property was built.",
    "condition": "Inspector's score from 1 (poor) to 5 (excellent).",
    "renovated": "1 if it had a major renovation.",
    "garage": "Garage spaces.",
    "pool": "1 if it has a pool.",
    "distance_km": "Distance to the city centre, in kilometres.",
    "school_rating": "Rating of the assigned school, 1 to 10.",
    "x_km": "Position east of the city centre, in kilometres.",
    "y_km": "Position north of the city centre, in kilometres.",
    "sale_month": "Month of the sale, 1 to 36.",
    "listing_photos": "Number of photos in the listing.",
    "odd_street_number": "1 if the street number is odd.",
    "sale_price": "Price paid, in dollars. The target.",
}


@dataclass
class Market:
    sales: pd.DataFrame  # what a data team would receive: 20,000 sold properties
    truth: pd.DataFrame  # what only the simulator knows about each sale
    listings: pd.DataFrame  # 2,000 properties for sale today
    listings_truth: pd.DataFrame  # fair value, true rent and true investment result of each listing
    repairs: pd.DataFrame  # repair bills of the fund's current rentals, one row per property and year
    hoods: pd.DataFrame  # the 40 neighbourhoods
    index: pd.Series  # the market index by month, in log points


def _hoods(rng: np.random.Generator) -> pd.DataFrame:
    angle, radius = rng.uniform(0, 2 * np.pi, N_HOODS), rng.uniform(1.0, 16.0, N_HOODS)
    luck = rng.normal(0, 0.11, N_HOODS)
    premium = 0.50 * np.exp(-radius / 7.0) - 0.16 + luck  # log points over the city average
    return pd.DataFrame(
        {
            "neighbourhood": [f"N{i + 1:02d}" for i in range(N_HOODS)],
            "cx": radius * np.cos(angle),
            "cy": radius * np.sin(angle),
            "premium": premium,
            "school": np.clip(5.6 + 7.0 * luck + 2.0 * (premium - premium.mean()) + rng.normal(0, 0.9, N_HOODS), 1, 10).round(1),
            "rent_yield": np.clip(0.0068 - 0.0030 * premium + rng.normal(0, 0.0003, N_HOODS), 0.0040, 0.0095),  # monthly rent / value
            "weight": rng.gamma(2.2, 1.0, N_HOODS) + 0.35,  # how many homes change hands there
        }
    )


def _market(rng: np.random.Generator) -> pd.Series:
    months = np.arange(1, MONTHS + 1)
    trend = np.where(months <= BREAK, TREND * months, TREND * BREAK + TREND_AFTER * (months - BREAK))
    shock = np.zeros(MONTHS)
    for t in range(1, MONTHS):
        shock[t] = 0.75 * shock[t - 1] + rng.normal(0, 0.011)
    return pd.Series(trend + shock, index=months, name="market")


def _properties(n: int, hoods: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    h = rng.choice(N_HOODS, n, p=hoods["weight"] / hoods["weight"].sum())
    centre_dist = np.hypot(hoods["cx"], hoods["cy"]).to_numpy()[h]
    p_condo = np.clip(0.42 - 0.028 * centre_dist, 0.04, 0.50)
    u = rng.uniform(size=n)
    kind = np.where(u < p_condo, "Condo", np.where(u < p_condo + 0.18, "Townhouse", "House"))
    typical = pd.Series(kind).map({"House": 2000.0, "Townhouse": 1500.0, "Condo": 950.0}).to_numpy()
    area = np.clip(typical * np.exp(rng.normal(0, 0.32, n)), 350, 8000).round()
    bedrooms = np.clip(np.round(0.9 + area / 650 + rng.normal(0, 0.55, n)), 1, 7)
    bathrooms = np.clip(np.round(2 * (0.5 + area / 900 + rng.normal(0, 0.40, n))) / 2, 1, 6)
    rooms = bedrooms + np.ceil(bathrooms) + np.clip(np.round(2 + area / 900 + rng.normal(0, 0.6, n)), 2, 9)
    age = np.clip(rng.gamma(2.0, 16.0, n) + np.clip(18 - 1.6 * centre_dist, 0, None) * rng.uniform(0, 2, n), 0, 115).round()
    renovated = (rng.uniform(size=n) < np.clip(0.04 + 0.006 * age, 0, 0.55)).astype(int)
    condition = np.clip(np.round(4.1 - 0.022 * age + 0.9 * renovated + rng.normal(0, 0.75, n)), 1, 5)
    house = kind == "House"
    lot = np.where(kind == "Condo", np.nan, np.round(area * np.exp(rng.normal(np.where(house, 1.15, 0.45), 0.35, n))))
    return pd.DataFrame(
        {
            "hood": h,
            "neighbourhood": hoods["neighbourhood"].to_numpy()[h],
            "property_type": kind,
            "living_area": area,
            "lot_size": lot,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "rooms_total": rooms,
            "age": age,
            "condition": condition,
            "renovated": renovated,
            "garage": np.where(kind == "Condo", rng.binomial(1, 0.5, n), rng.binomial(3, 0.45, n)),
            "pool": (house & (rng.uniform(size=n) < 0.13)).astype(int),
            "x_km": (hoods["cx"].to_numpy()[h] + rng.normal(0, 0.9, n)).round(2),
            "y_km": (hoods["cy"].to_numpy()[h] + rng.normal(0, 0.9, n)).round(2),
            "school_rating": hoods["school"].to_numpy()[h],
            "listing_photos": rng.poisson(18, n),
            "odd_street_number": rng.integers(0, 2, n),
            "luxury": (rng.uniform(size=n) < 0.005).astype(int),
        }
    ).assign(distance_km=lambda d: np.hypot(d["x_km"], d["y_km"]).round(2))


def _log_value(p: pd.DataFrame, hoods: pd.DataFrame, month: np.ndarray, index: pd.Series) -> pd.DataFrame:
    """The planted formula. Each column is one contribution to the log of the fair value, so the truth can be read."""
    premium = hoods["premium"].to_numpy()[p["hood"]]
    size = np.log(p["living_area"] / 1500)
    after = month > BREAK
    c = pd.DataFrame(index=p.index)
    c["base"] = 12.62
    c["living area"] = np.where(after, ELASTICITY_AFTER, ELASTICITY) * size
    c["property type"] = p["property_type"].map({"House": 0.0, "Townhouse": -0.03, "Condo": -0.06}).to_numpy()
    c["age (U shape)"] = -0.0065 * p["age"] + 0.000055 * p["age"] ** 2
    c["condition"] = 0.055 * (p["condition"] - 3)
    c["renovated"] = 0.04 * p["renovated"]
    c["garage and pool"] = 0.035 * np.minimum(p["garage"], 2) + 0.06 * p["pool"]
    c["neighbourhood"] = premium
    c["space in prime areas"] = 0.10 * premium * size
    c["school"] = 0.012 * (p["school_rating"] - 5.6)
    c["hidden amenities"] = sum(a * np.exp(-np.hypot(p["x_km"] - x, p["y_km"] - y) / AMENITY_REACH) for x, y, a in AMENITIES.values())
    c["poor condition in an old home"] = -0.06 * np.clip(3 - p["condition"], 0, None) * (p["age"] > 50)
    c["fourth bedroom near good schools"] = 0.08 * ((p["bedrooms"] >= 4) & (p["school_rating"] >= 6.5))
    c["lot"] = np.where(p["lot_size"].notna(), 0.05 * np.log(p["lot_size"].fillna(6000) / 6000), 0.0)
    c["luxury finish"] = 0.50 * p["luxury"]
    c["market"] = index.to_numpy()[month - 1]
    return c


def _noise_sd(p: pd.DataFrame) -> np.ndarray:
    """Negotiation luck is wider for large homes and for very old ones: the planted heteroscedasticity."""
    return 0.065 + 0.055 * np.clip(np.log(p["living_area"] / 1500), 0, None) + 0.03 * (p["age"] > 70)


def _observe(p: pd.DataFrame, month: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """What ends up in the registry: gaps and all."""
    n = len(p)
    out = p[["neighbourhood", "property_type", "living_area", "lot_size", "bedrooms", "bathrooms", "rooms_total"]].copy()
    out["year_built"] = np.where(rng.uniform(size=n) < 0.03, np.nan, 2026 - (MONTHS - month) // 12 - p["age"])  # missing at random
    cheap = p["hood_premium"] < p["hood_premium"].median()
    out["condition"] = np.where(rng.uniform(size=n) < np.where(cheap, 0.13, 0.03), np.nan, p["condition"])  # missing more in cheap areas
    out["lot_size"] = np.where(rng.uniform(size=n) < 0.04, np.nan, out["lot_size"])
    for col in ["renovated", "garage", "pool", "distance_km", "school_rating", "x_km", "y_km"]:
        out[col] = p[col].to_numpy()
    out["sale_month"] = month
    for col in NOISE:
        out[col] = p[col].to_numpy()
    return out


def simulate(n: int = N, seed: int = SEED) -> Market:
    rng = np.random.default_rng(seed)
    hoods, index = _hoods(rng), _market(rng)

    # ---- three years of sales
    p = _properties(n, hoods, rng)
    p["hood_premium"] = hoods["premium"].to_numpy()[p["hood"]]
    month = rng.integers(1, MONTHS + 1, n)
    parts = _log_value(p, hoods, month, index)
    log_value = parts.sum(axis=1).to_numpy()
    sd = _noise_sd(p).to_numpy()
    wide = rng.uniform(size=n) < 0.05  # one sale in twenty is a rushed or a contested one
    luck = rng.normal(0, 1, n) * sd * np.where(wide, 2.5, 1.0)
    price = np.exp(log_value + luck)
    sales = _observe(p, month, rng)
    error = rng.choice(["none", "price x10", "price /10", "area in m2"], n, p=[0.994, 0.002, 0.002, 0.002])
    price = np.where(error == "price x10", price * 10, np.where(error == "price /10", price / 10, price))
    sales["living_area"] = np.where(error == "area in m2", (sales["living_area"] / 10.764).round(), sales["living_area"])
    sales["sale_price"] = (price / 100).round() * 100
    truth = pd.DataFrame(
        {"fair_value": np.exp(log_value), "log_value": log_value, "noise_sd": sd, "entry_error": error, "luxury": p["luxury"], "hood": p["hood"]}
    )
    order = np.argsort(month, kind="stable")  # the registry lists sales in the order they happened
    sales, truth, parts = (t.iloc[order].reset_index(drop=True) for t in (sales, truth, parts))
    truth = pd.concat([truth, parts.add_prefix("part: ")], axis=1)

    # ---- properties for sale today (the last month of the data)
    q = _properties(N_LISTINGS, hoods, rng)
    q["hood_premium"] = hoods["premium"].to_numpy()[q["hood"]]
    now = np.full(N_LISTINGS, MONTHS)
    fair = np.exp(_log_value(q, hoods, now, index).sum(axis=1).to_numpy())
    hurry = rng.uniform(size=N_LISTINGS) < 0.15  # sellers who need to sell fast
    asking = fair * np.exp(np.where(hurry, rng.normal(-0.10, 0.05, N_LISTINGS), rng.normal(0.035, 0.07, N_LISTINGS)))
    rent = fair * hoods["rent_yield"].to_numpy()[q["hood"]] * np.exp(rng.normal(0, 0.06, N_LISTINGS))
    listings = _observe(q, now, rng).drop(columns="sale_month")
    listings["list_price"] = (asking / 1000).round() * 1000
    listings["rent_estimate"] = (rent * np.exp(rng.normal(0, 0.05, N_LISTINGS)) / 10).round() * 10  # from a rental-comparables service
    listings_truth = pd.DataFrame(
        {"fair_value": fair, "monthly_rent": rent, "in_a_hurry": hurry.astype(int), "repairs_per_year": _repair_mean(q), "hood": q["hood"]}
    )

    # ---- repair bills of the fund's current rentals: many years with no bill at all, a few large ones
    r = _properties(3000, hoods, rng)
    years = np.repeat(np.arange(3000), 2)
    r2 = r.iloc[years].reset_index(drop=True)
    bills = rng.poisson(_repair_rate(r2))
    cost = np.array([rng.gamma(2.0, s / 2.0, k).sum() if k else 0.0 for k, s in zip(bills, _repair_size(r2))])
    repairs = r2[["property_type", "living_area", "age", "condition"]].assign(repair_cost=cost.round(), true_mean=_repair_mean(r2))
    return Market(sales, truth, listings, listings_truth, repairs, hoods, index)


def _repair_rate(p: pd.DataFrame) -> np.ndarray:
    return 0.30 * np.exp(0.012 * p["age"] + 0.25 * (3 - p["condition"])).to_numpy()  # bills per year


def _repair_size(p: pd.DataFrame) -> np.ndarray:
    return 1900.0 * ((p["living_area"] / 1500) ** 0.6).to_numpy()  # average dollars per bill


def _repair_mean(p: pd.DataFrame) -> np.ndarray:
    return _repair_rate(p) * _repair_size(p)
