"""Twenty convenience stores and the warehouse that restocks them: three years of daily sales of 25 products.

Everything here is invented. The generator builds what customers wanted to buy each day (the demand) from causes
it knows exactly: a level per store and product, growth, local conditions that wander, a weekly and a yearly rhythm,
public holidays, promotions and their hangover, the shelf price and the competitor's price, and a competitor that opens
next to five stores.
It then runs the rule the chain uses today to restock, so the file an analyst receives has what a real one has:
sales that stop when the shelf is empty, records lost for three different reasons, and a few duplicated rows.
Because the truth is kept next to the data, every method in the notebook can be scored against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 20270111
N_STORES, WEEKS = 20, 156
DAYS = WEEKS * 7  # 1,092 days: three years of whole weeks
START = "2023-01-02"  # a Monday, so every week starts on a Monday
TEST_WEEKS, VALID_WEEKS = (
    26,
    13,
)  # the last half year is never used to build anything; the 13 weeks before it tune the models

# ---------------------------------------------------------------------------------------------- how stores are restocked
ORDER_WEEKDAY, LEAD_TIME, REVIEW = (
    0,
    2,
    7,
)  # every store orders on Monday morning and the lorry arrives on Wednesday morning
PROTECTION = LEAD_TIME + REVIEW  # an order has to cover the 9 days until the next order arrives
WINDOW_TODAY, SAFETY_DAYS_TODAY, MIN_SHELF = 28, 4, 2  # today's rule: average of the last 28 days, 4 days of extra cover
HOLDING_RATE = (
    0.004  # cost of keeping one unit one day, as a share of what it cost: capital, shelf space, handling, write-offs
)
GOODWILL = (
    0.25  # an empty shelf loses the margin of the sale plus this share of the price (the customer buys the rest elsewhere)
)

# ------------------------------------------------------------------------------------------------- what moves the demand
BREAK_WEEK, N_BREAK_STORES, BREAK_DROP = (
    88,
    5,
    0.25,
)  # a competitor opens next to five stores: a quarter of their sales goes
PROMO_SHARE, PROMO_CUT, HANGOVER = 0.09, 0.20, 0.15  # share of weeks on promotion, price cut, dip of the week after
DISPERSION = 15.0  # counts are more scattered than a Poisson: variance = mean + mean² / 15
GROWTH = (0.03, 0.04)  # yearly growth of a store-product: mean and spread
DRIFT_KEEP, DRIFT_STEP = (
    0.995,
    0.012,
)  # local conditions wander: each day keeps 99.5% of yesterday's deviation and adds a little noise
OLD_TILLS, P_MCAR, P_MAR, P_DUPLICATE = 6, 0.012, 0.10, 0.002

WEEKEND = np.array([0.88, 0.86, 0.90, 0.96, 1.14, 1.28, 0.98])  # Monday to Sunday, mean 1
COMMUTER = np.array([1.13, 1.15, 1.13, 1.10, 1.05, 0.77, 0.67])
FLAT = np.array([1.00, 0.98, 0.98, 1.00, 1.04, 1.06, 0.94])
# amp: size of the yearly swing (log scale) · peak: day of the year it peaks · week: weekly profile · holiday: lift on a public
# holiday and its eve · beta: lift of a promotion beyond its price cut · eps: own-price elasticity · kappa: competitor-price elasticity
FAMILIES = {
    "Soft drinks": dict(amp=0.22, peak=200, week=WEEKEND, holiday=0.30, beta=0.45, eps=1.6, kappa=0.9, promoted=True),
    "Water": dict(amp=0.38, peak=205, week=FLAT, holiday=0.15, beta=0.30, eps=1.2, kappa=0.7, promoted=True),
    "Snacks": dict(amp=0.06, peak=180, week=WEEKEND, holiday=0.40, beta=0.50, eps=1.4, kappa=0.6, promoted=True),
    "Ice cream": dict(amp=0.85, peak=198, week=WEEKEND, holiday=0.20, beta=0.40, eps=1.5, kappa=0.5, promoted=True),
    "Hot drinks": dict(amp=0.45, peak=15, week=COMMUTER, holiday=-0.25, beta=0.25, eps=1.0, kappa=0.5, promoted=True),
    "Household": dict(amp=0.0, peak=0, week=FLAT, holiday=0.0, beta=0.0, eps=0.6, kappa=0.2, promoted=False),
    "Occasional": dict(amp=0.0, peak=0, week=FLAT, holiday=0.0, beta=0.0, eps=0.3, kappa=0.0, promoted=False),
}
# product, family, units a day in an average store, reference shelf price, share of the price that is cost
CATALOGUE = [
    ("Cola 500 ml", "Soft drinks", 26.0, 2.20, 0.58),
    ("Cola zero 500 ml", "Soft drinks", 18.0, 2.20, 0.58),
    ("Lemon soda 500 ml", "Soft drinks", 12.0, 2.00, 0.60),
    ("Orange soda 500 ml", "Soft drinks", 10.0, 2.00, 0.60),
    ("Energy drink 250 ml", "Soft drinks", 14.0, 2.80, 0.55),
    ("Still water 1.5 l", "Water", 30.0, 1.20, 0.55),
    ("Sparkling water 1 l", "Water", 16.0, 1.30, 0.55),
    ("Still water 6-pack", "Water", 9.0, 4.50, 0.62),
    ("Salted crisps", "Snacks", 16.0, 1.90, 0.56),
    ("Paprika crisps", "Snacks", 11.0, 1.90, 0.56),
    ("Chocolate bar", "Snacks", 20.0, 1.50, 0.60),
    ("Salted peanuts", "Snacks", 7.0, 2.40, 0.58),
    ("Cereal bar", "Snacks", 9.0, 1.60, 0.57),
    ("Ice cream tub", "Ice cream", 4.5, 5.50, 0.60),
    ("Ice lolly", "Ice cream", 7.0, 1.80, 0.52),
    ("Ice cream cone", "Ice cream", 6.0, 2.40, 0.54),
    ("Canned coffee", "Hot drinks", 8.0, 2.30, 0.55),
    ("Tea bags", "Hot drinks", 5.0, 3.20, 0.60),
    ("Instant soup cup", "Hot drinks", 6.0, 2.10, 0.56),
    ("Toilet paper 4-pack", "Household", 3.5, 3.90, 0.66),
    ("Kitchen roll", "Household", 2.2, 2.90, 0.66),
    ("Phone charger cable", "Occasional", 0.12, 12.00, 0.50),
    ("AA batteries 4-pack", "Occasional", 0.35, 6.50, 0.55),
    ("Umbrella", "Occasional", 0.10, 9.00, 0.50),
    ("Motor oil 1 l", "Occasional", 0.08, 14.00, 0.62),
]
N_PRODUCTS = len(CATALOGUE)
N_SERIES = N_STORES * N_PRODUCTS
SETTINGS = {
    "city centre": COMMUTER**0.5,
    "residential": FLAT**0.0,
    "roadside": WEEKEND**0.6,
}  # how the place tilts the week
RAIN_SHARE, RAIN_LIFT = 0.08, 30.0  # umbrellas sell on the days it rains, and nobody tells the till that it rained

SALES_DICTIONARY = {
    "date": "day of the record",
    "store_id": "store, S01 to S20",
    "product_id": "product, P01 to P25",
    "units": "units sold that day according to the till; empty when the record was lost",
    "on_hand": "units on the shelf and in the back room at closing time; empty when the record was lost",
    "stockout": "1 when the shelf was empty at closing time: the sales of that day may be less than what customers wanted",
    "price": "shelf price of the day, promotion included",
    "promo": "1 on the days of a promotion week (price cut and a display at the entrance)",
}
STORE_DICTIONARY = {
    "store_id": "store",
    "setting": "city centre, residential or roadside",
    "floor_m2": "sales floor in square metres",
    "tills": "old or new tills; the old ones lose records when the shop is busy",
}
PRODUCT_DICTIONARY = {
    "product_id": "product",
    "product": "name",
    "family": "product family",
    "ref_price": "reference shelf price",
    "unit_cost": "what the chain pays for one unit",
}
MARKET_DICTIONARY = {
    "week": "Monday of the week",
    "product_id": "product",
    "regular_price": "the chain's own shelf price before promotions",
    "competitor_price": "price of the same product at the main competitor, collected every Monday",
    "fuel_index": "price index of diesel, the same for all products (delivery cost)",
}


@dataclass
class Chain:
    """The files an analyst receives, and what only the simulator knows."""

    sales: pd.DataFrame  # one row per store, product and day, as recorded (with its flaws)
    stores: pd.DataFrame
    products: pd.DataFrame
    market: pd.DataFrame  # one row per product and week: own regular price, competitor price, fuel index
    calendar: pd.DataFrame  # one row per day: weekday, week number, public holidays
    truth: (
        pd.DataFrame
    )  # one row per store, product and day: what customers wanted, its expected value, what was lost and why a record is missing
    series: pd.DataFrame  # one row per store-product: the constants behind its demand
    arrays: dict  # the same truth as (series x day) arrays, for scoring and for simulating inventory


def holidays(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Public holidays of the three years, built from the calendar rules so that no outside table is needed."""
    rows = []
    for year in sorted(set(dates.year)):
        may, september, november = (pd.date_range(f"{year}-{m:02d}-01", f"{year}-{m:02d}-30") for m in (5, 9, 11))
        may = may.append(pd.DatetimeIndex([f"{year}-05-31"]))
        rows += [
            (pd.Timestamp(year, 1, 1), "New Year's Day"),
            (may[may.weekday == 0][-1], "Memorial Day"),
            (pd.Timestamp(year, 7, 4), "Independence Day"),
            (september[september.weekday == 0][0], "Labor Day"),
            (november[november.weekday == 3][3], "Thanksgiving"),
            (pd.Timestamp(year, 12, 25), "Christmas Day"),
        ]
    table = pd.DataFrame(rows, columns=["date", "holiday"])
    return table[table["date"].isin(dates)].reset_index(drop=True)


def calendar() -> pd.DataFrame:
    dates = pd.date_range(START, periods=DAYS, freq="D")
    cal = pd.DataFrame(
        {
            "date": dates,
            "day": np.arange(DAYS),
            "week": np.arange(DAYS) // 7,
            "weekday": dates.weekday,
            "day_of_year": dates.dayofyear,
        }
    )
    named = holidays(dates).set_index("date")["holiday"]
    cal["holiday"] = cal["date"].map(named).fillna("")
    cal["is_holiday"] = (cal["holiday"] != "").astype(int)
    cal["is_eve"] = cal["is_holiday"].shift(-1, fill_value=0).astype(int)
    cal["is_christmas"] = (cal["holiday"] == "Christmas Day").astype(int)
    return cal


def split_days() -> dict[str, int]:
    """First day of the validation weeks and of the test weeks."""
    return {"valid": (WEEKS - TEST_WEEKS - VALID_WEEKS) * 7, "test": (WEEKS - TEST_WEEKS) * 7, "end": DAYS}


def _history(rng, demand: np.ndarray, start_stock: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run today's restocking rule over the whole period: what was sold, what was left at closing time, what was lost."""
    n, days = demand.shape
    sales, on_hand, lost = (np.zeros((n, days), dtype=np.int64) for _ in range(3))
    stock, coming = start_stock.astype(np.int64).copy(), np.zeros(n, dtype=np.int64)
    for t in range(days):
        weekday = t % 7
        if weekday == (ORDER_WEEKDAY + LEAD_TIME) % 7:  # the lorry arrives before opening
            stock, coming = stock + coming, np.zeros(n, dtype=np.int64)
        if weekday == ORDER_WEEKDAY:  # the order goes out before opening, from the sales the till recorded
            recent = sales[:, max(0, t - WINDOW_TODAY) : t].mean(1) if t else demand[:, :7].mean(1)
            target = np.maximum(MIN_SHELF, np.ceil((PROTECTION + SAFETY_DAYS_TODAY) * recent)).astype(np.int64)
            coming = np.maximum(0, target - stock)
        sales[:, t] = np.minimum(demand[:, t], stock)
        lost[:, t] = demand[:, t] - sales[:, t]
        stock = stock - sales[:, t]
        on_hand[:, t] = stock
    return sales, on_hand, lost


def simulate(seed: int = SEED) -> Chain:
    rng = np.random.default_rng(seed)
    cal = calendar()
    t, weekday, week = cal["day"].to_numpy(), cal["weekday"].to_numpy(), cal["week"].to_numpy()

    # ------------------------------------------------------------------------------------------------ stores and products
    stores = pd.DataFrame(
        {
            "store_id": [f"S{i + 1:02d}" for i in range(N_STORES)],
            "setting": rng.choice(list(SETTINGS), N_STORES, p=[0.35, 0.40, 0.25]),
            "size": np.exp(rng.normal(0, 0.35, N_STORES)),
        }
    )
    stores["floor_m2"] = (stores["size"] * 180).round(-1).astype(int)
    stores["tills"] = np.where(np.isin(np.arange(N_STORES), rng.choice(N_STORES, OLD_TILLS, replace=False)), "old", "new")
    hit = np.isin(
        np.arange(N_STORES), rng.choice(N_STORES, N_BREAK_STORES, replace=False)
    )  # the stores the competitor opens next to
    products = pd.DataFrame(CATALOGUE, columns=["product", "family", "base", "ref_price", "cost_share"])
    products.insert(0, "product_id", [f"P{i + 1:02d}" for i in range(N_PRODUCTS)])
    products["unit_cost"] = (products["ref_price"] * products["cost_share"]).round(2)
    fam = products["family"].map(FAMILIES)
    field = lambda name: np.array([f[name] for f in fam], dtype=float)  # noqa: E731

    # ---------------------------------------------------------------------------- prices: own, competitor, fuel (weekly)
    walk = np.cumsum(rng.normal(0, 0.012, (N_PRODUCTS, WEEKS)), axis=1)  # the competitor's price wanders
    spread = np.zeros((N_PRODUCTS, WEEKS))
    for w in range(1, WEEKS):  # the chain follows the competitor: the gap between them always comes back
        spread[:, w] = 0.7 * spread[:, w - 1] + rng.normal(0, 0.015, N_PRODUCTS)
    competitor = products["ref_price"].to_numpy()[:, None] * np.exp(walk)
    regular = np.round(competitor * np.exp(spread - 0.01), 2)
    competitor = np.round(competitor, 2)
    fuel = 100 * np.exp(np.cumsum(rng.normal(0, 0.018, WEEKS)))  # wanders on its own: tied to nothing on the shelf
    promoted = field("promoted").astype(bool)
    promo_week = (rng.random((N_PRODUCTS, WEEKS)) < PROMO_SHARE) & promoted[:, None]
    promo_week[:, :2] = False
    after_promo = np.roll(promo_week, 1, axis=1) & ~promo_week
    after_promo[:, 0] = False
    price_week = np.round(np.where(promo_week, regular * (1 - PROMO_CUT), regular), 2)
    market = pd.DataFrame(
        {
            "week": np.tile(cal["date"].to_numpy()[::7], N_PRODUCTS),
            "product_id": np.repeat(products["product_id"].to_numpy(), WEEKS),
            "regular_price": regular.ravel(),
            "competitor_price": competitor.ravel(),
            "fuel_index": np.tile(np.round(fuel, 2), N_PRODUCTS),
        }
    )

    # -------------------------------------------------------------------- the expected demand of every series, every day
    store_of, product_of = np.repeat(np.arange(N_STORES), N_PRODUCTS), np.tile(np.arange(N_PRODUCTS), N_STORES)
    affinity = np.exp(
        rng.normal(0, 0.30, N_SERIES)
    )  # this product sells better or worse in this store, for no stated reason
    growth = rng.normal(*GROWTH, N_SERIES)
    level = products["base"].to_numpy()[product_of] * stores["size"].to_numpy()[store_of] * affinity
    tilt = np.array([SETTINGS[s] for s in stores["setting"]])  # (store, weekday)
    weekly = np.array([f["week"] for f in fam])[product_of] * tilt[store_of]
    weekly = weekly / weekly.mean(1, keepdims=True)
    yearly = np.exp(
        field("amp")[:, None]
        * np.cos(2 * np.pi * (cal["day_of_year"].to_numpy()[None, :] - field("peak")[:, None]) / 365.25)
    )
    festive = np.exp(field("holiday")[:, None] * np.maximum(cal["is_holiday"], cal["is_eve"]).to_numpy()[None, :])
    festive = festive * np.where(
        cal["is_christmas"].to_numpy()[None, :] == 1, 0.6, 1.0
    )  # short opening hours on Christmas Day
    price_day, promo_day, after_day = (a[:, week] for a in (price_week, promo_week, after_promo))
    competitor_day = competitor[:, week]
    ref = products["ref_price"].to_numpy()[:, None]
    commercial = (
        np.exp(field("beta")[:, None] * promo_day - HANGOVER * after_day)
        * (price_day / ref) ** (-field("eps")[:, None])
        * (competitor_day / ref) ** (field("kappa")[:, None])
    )
    by_product = yearly * festive * commercial  # (product, day)
    opened = np.where(hit[store_of][:, None] & (t[None, :] >= BREAK_WEEK * 7), 1 - BREAK_DROP, 1.0)
    local = np.zeros((N_SERIES, DAYS))  # road works, a new office nearby, a manager who cares: nobody records them
    local[:, 0] = rng.normal(0, DRIFT_STEP / np.sqrt(1 - DRIFT_KEEP**2), N_SERIES)
    shocks = rng.normal(0, DRIFT_STEP, (N_SERIES, DAYS))
    for day in range(1, DAYS):
        local[:, day] = DRIFT_KEEP * local[:, day - 1] + shocks[:, day]
    lam = (
        level[:, None]
        * np.exp(growth[:, None] * t[None, :] / 364 + local)
        * weekly[:, weekday]
        * by_product[product_of]
        * opened
    )
    occasional = (products["family"] == "Occasional").to_numpy()[product_of]
    umbrella = (products["product"] == "Umbrella").to_numpy()[product_of]
    rain = rng.random((N_STORES, DAYS)) < RAIN_SHARE  # it rains on a store, not on a product
    lam = np.where(
        umbrella[:, None],
        lam * np.where(rain[store_of], RAIN_LIFT, 0.25) / (RAIN_SHARE * RAIN_LIFT + (1 - RAIN_SHARE) * 0.25),
        lam,
    )

    # ------------------------------------------------------------------------------------------------ what customers wanted
    scatter = rng.gamma(DISPERSION, 1 / DISPERSION, lam.shape)
    demand = rng.poisson(lam * np.where(occasional[:, None], 1.0, scatter))
    several = rng.choice(
        [1, 2, 3], lam.shape, p=[0.8, 0.15, 0.05]
    )  # an occasional product is sometimes bought two or three at a time
    demand = np.where(occasional[:, None] & ~umbrella[:, None], demand * several, demand).astype(np.int64)

    # ------------------------------------------------- what the till recorded under today's restocking rule, and its flaws
    start_stock = np.maximum(MIN_SHELF, np.ceil(lam[:, :7].mean(1) * (PROTECTION + SAFETY_DAYS_TODAY)))
    sold, on_hand, lost = _history(rng, demand, start_stock)
    mcar = rng.random(lam.shape) < P_MCAR  # a transfer fails: nothing to do with the store, the day or the sales
    old = (stores["tills"] == "old").to_numpy()[store_of]
    mar = (
        old[:, None] & (weekday >= 5)[None, :] & (rng.random(lam.shape) < P_MAR) & ~mcar
    )  # old tills drop records at weekends
    missing = mcar | mar

    index = pd.MultiIndex.from_product(
        [stores["store_id"], products["product_id"], cal["date"]], names=["store_id", "product_id", "date"]
    )
    flat = lambda a: np.asarray(a).reshape(-1)  # noqa: E731
    wide = lambda a: np.broadcast_to(a[product_of], lam.shape)  # noqa: E731
    sales = pd.DataFrame(
        {
            "units": np.where(flat(missing), np.nan, flat(sold)),
            "on_hand": np.where(flat(missing), np.nan, flat(on_hand)),
            "stockout": flat((on_hand == 0).astype(int)),
            "price": flat(wide(price_day)),
            "promo": flat(wide(promo_day).astype(int)),
        },
        index=index,
    ).reset_index()[["date", "store_id", "product_id", "units", "on_hand", "stockout", "price", "promo"]]
    doubled = sales.sample(frac=P_DUPLICATE, random_state=seed)  # the nightly load ran twice for a few rows
    sales = (
        pd.concat([sales, doubled]).sort_values(["store_id", "product_id", "date"], kind="stable").reset_index(drop=True)
    )

    truth = pd.DataFrame(
        {
            "demand": flat(demand),
            "expected": flat(lam),
            "lost": flat(lost),
            "missing": np.where(flat(mcar), "MCAR", np.where(flat(mar), "MAR", "")),
        },
        index=index,
    ).reset_index()
    series = pd.DataFrame(
        {
            "series": np.arange(N_SERIES),
            "store_id": stores["store_id"].to_numpy()[store_of],
            "product_id": products["product_id"].to_numpy()[product_of],
            "family": products["family"].to_numpy()[product_of],
            "level": level,
            "growth": growth,
            "competitor_opened": hit[store_of],
            "beta": field("beta")[product_of],
            "eps": field("eps")[product_of],
            "kappa": field("kappa")[product_of],
        }
    )
    arrays = {
        "demand": demand,
        "expected": lam,
        "sold": sold,
        "on_hand": on_hand,
        "lost": lost,
        "missing": missing,
        "mcar": mcar,
        "mar": mar,
        "price": price_day[product_of],
        "promo": promo_day[product_of].astype(int),
        "after_promo": after_day[product_of].astype(int),
        "competitor": competitor_day[product_of],
        "store_of": store_of,
        "product_of": product_of,
        "rain": rain[store_of],
        "local": local,
    }
    stores = stores.drop(columns="size")
    products = products.drop(columns=["base", "cost_share"])
    return Chain(sales, stores, products, market, cal.drop(columns="is_christmas"), truth, series, arrays)
