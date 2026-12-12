"""Two hotels of one small company, their bookings for three years, and a booking engine that can be run again.

Everything here is invented. The generator first decides what only it can know: every booking request that could
have reached each hotel, how long before the stay it was made, the daily chance that the guest cancels, and how
demand answers to the price. Then it plays those requests through the hotels' booking engine as it works today
(a room is sold only while a room is free, and the rate of each night follows a rate card that the revenue
manager nudges up when demand looks strong) and writes what a hotel really has: the reservations export, with the
flaws of a real one, and a log with one row per hotel and night.

The engine is part of the project. `replay` runs the same requests again under another rule for accepting bookings
(a limit above capacity, or a limit that follows the chance that each booking on the books turns up) or under
other prices. Because every request and every cancellation is fixed in advance, the effect of a rule is known
exactly and every method in the notebook can be scored against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit

SEED = 20270518
FIRST_NIGHT = "2024-01-01"
NIGHTS = 1096  # 1 January 2024 to 31 December 2026
MAX_LEAD = 365  # nobody books more than a year ahead
MAX_STAY = 5

HOTELS = ["Downtown", "Airport"]  # a business hotel in the city centre and a hotel by the airport
ROOMS = np.array([104, 72])
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
SEASON_OF_MONTH = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
RATE_CARD = {  # dollars per room and night before any adjustment
    "Downtown": {"Winter": 139.0, "Spring": 178.0, "Summer": 128.0, "Autumn": 184.0},  # conference seasons are spring and autumn
    "Airport": {"Winter": 97.0, "Spring": 105.0, "Summer": 131.0, "Autumn": 102.0},  # summer is when people fly
}
WEEKDAY_RATE = np.array([[1.07, 1.08, 1.08, 1.06, 0.93, 0.86, 0.94], [1.00, 0.98, 0.98, 1.00, 1.04, 1.03, 1.02]])  # Monday first
SEASON_DEMAND = np.array([[0.86, 1.14, 0.80, 1.20], [0.86, 0.96, 1.30, 0.90]])  # how busy each hotel is in each season
WEEKDAY_DEMAND = np.array([[1.22, 1.28, 1.25, 1.10, 0.74, 0.62, 0.86], [1.00, 0.92, 0.92, 1.00, 1.12, 1.06, 1.06]])
BASE_DEMAND = np.array([70.0, 64.0])  # requests per night at the lowest price the simulator considers, before season and weekday
EVENT_DEMAND, EVENT_RATE = 1.42, 0.10  # a conference week (Downtown) or a holiday week (Airport): more requests, and the manager adds 10%
GROWTH = 0.04  # demand grows 4% a year

# how demand answers to price: a 1% higher rate loses this many % of requests (constant elasticity, hotel by hotel)
ELASTICITY = np.array([-0.65, -1.45])  # business travellers barely react; airport guests shop around
LOWEST_PRICE = 0.80  # the request pool is drawn for a rate 20% under the card; dearer rates thin it out
PRICE_TEST = [("2024-09-02", "2024-10-27"), ("2025-02-03", "2025-03-30")]  # two eight-week spells in which the rate of each night was moved at random
TEST_ARMS = np.array([0.85, 0.95, 1.05, 1.15])

CHANNELS = ["Corporate", "Direct", "Online travel agency", "Travel agent"]
CHANNEL_MIX = np.array([[0.52, 0.22, 0.18, 0.08], [0.14, 0.30, 0.46, 0.10]])  # by hotel, for arrivals from Monday to Thursday
CHANNEL_WEEKEND = np.array([[0.10, 0.32, 0.44, 0.14], [0.10, 0.32, 0.48, 0.10]])  # and from Friday to Sunday: leisure guests take over
CHANNEL_CONFERENCE = np.array([0.22, 0.13, 0.20, 0.45])  # Downtown in a conference week: the organiser's agency holds rooms for the delegates
BLOCK_FLEXIBLE = 0.90  # and nearly all of those are held without a deposit
PREPAID_HOLIDAY = 0.60  # in holiday weeks the airport hotel sells park-sleep-fly packages: this share of bookings turns non-refundable
CHANNEL_RATE = np.array([0.90, 1.00, 1.00, 0.93])  # negotiated corporate rates, agent net rates
COMMISSION = np.array([0.00, 0.00, 0.15, 0.08])  # share of room revenue paid to the channel
DEPOSITS = ["Flexible", "First night deposit", "Non-refundable"]
DEPOSIT_MIX = np.array([[0.95, 0.03, 0.02], [0.62, 0.10, 0.28], [0.70, 0.02, 0.28], [0.40, 0.45, 0.15]])  # by channel
DEPOSIT_RATE = np.array([1.00, 0.97, 0.88])  # the non-refundable rate is 12% cheaper
LEAD = [(1.15, 7.5), (3.05, 1.00), (3.55, 1.00), (4.20, 0.70)]  # days between booking and arrival, by channel: a gamma for corporate, log-normal for the rest
STAY_MIX = np.array([[0.46, 0.30, 0.14, 0.06, 0.04], [0.62, 0.24, 0.09, 0.03, 0.02]])  # nights, by hotel

# the truth about cancellations: a constant chance per day of cancelling while the booking waits, plus a chance of not turning up
HAZARD_BASE = -4.80  # log of the daily chance for a flexible, direct, first-time booking
HAZARD_DEPOSIT = np.array([0.0, -0.95, -2.70])
HAZARD_CHANNEL = np.array([-0.55, 0.0, 0.45, 0.40])
HAZARD_REPEAT, HAZARD_PREVIOUS, HAZARD_REQUEST, HAZARD_PARTY, HAZARD_AIRPORT, HAZARD_PRICE = -0.50, 0.38, -0.24, 0.12, 0.15, 0.60
DRIFT_DAY = "2025-07-01"  # for stays from this day on, the largest online agency made "book now, pay at the hotel" its default offer
HAZARD_DRIFT = 0.34  # and its guests, who now hold rooms in several hotels at once, cancel more
LATE_DAYS = 2  # a flexible booking can be cancelled free of charge until the day of arrival, and many guests decide at the end:
LATE_FACTOR = np.array([[3.0, 1.0, 1.0], [4.0, 1.0, 1.0], [7.0, 1.0, 1.0], [10.0, 1.0, 1.0]])  # in the last two days the daily chance is this many times higher (channel by deposit type)
NO_SHOW = np.array([[0.070, 0.030, 0.010], [0.040, 0.020, 0.010], [0.110, 0.025, 0.012], [0.060, 0.020, 0.010]])  # chance of not turning up (channel by deposit type); a booking paid at the hotel costs nothing to abandon
SAME_DAY = 0.4  # somebody who books today or tomorrow nearly always comes: the chance of not turning up is multiplied by this

# money
VARIABLE_COST = np.array([27.0, 22.0])  # per occupied room and night: housekeeping, laundry, amenities, energy
WALK_COST = np.array([340.0, 240.0])  # per guest and night sent to another hotel: the room there, transport, compensation
FIXED_COST_YEAR = np.array([2_450_000.0, 1_180_000.0])  # payroll, maintenance, insurance, marketing, administration
DEPRECIATION_YEAR = np.array([400_000.0, 200_000.0])
INTEREST_YEAR = np.array([220_000.0, 100_000.0])
TAX_RATE = 0.25
GRID = np.array([0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365])  # days to arrival at which a booking is re-scored


@dataclass
class World:
    """What the company has (bookings, nights) and what only the generator knows (pool, truth)."""

    bookings: pd.DataFrame
    nights: pd.DataFrame
    costs: pd.DataFrame
    pool: dict = field(default_factory=dict)
    truth: dict = field(default_factory=dict)


def calendar() -> pd.DataFrame:
    """One row per night: date, weekday, month, season."""
    dates = pd.date_range(FIRST_NIGHT, periods=NIGHTS, freq="D")
    return pd.DataFrame({"date": dates, "weekday": dates.dayofweek, "month": dates.month, "year": dates.year, "season": [SEASON_OF_MONTH[m] for m in dates.month]})


def hazard(pool: dict, price: np.ndarray, stress: float = 1.0) -> np.ndarray:
    """The truth about cancellations: the chance per day that each request, once booked, is cancelled.

    `stress` multiplies it for stays of 2026, to ask what happens if guests change their habits again."""
    late = (pool["arrive"] >= pool["drift_day"]) & (pool["channel"] == 2)
    log_rate = (
        HAZARD_BASE
        + HAZARD_DEPOSIT[pool["deposit"]]
        + HAZARD_CHANNEL[pool["channel"]]
        + HAZARD_REPEAT * pool["repeat"]
        + HAZARD_PREVIOUS * np.minimum(pool["previous"], 3)
        + HAZARD_REQUEST * pool["requests"]
        + HAZARD_PARTY * (pool["adults"] + pool["children"] >= 3)
        + HAZARD_AIRPORT * pool["hotel"]
        + HAZARD_PRICE * np.log(price[pool["hotel"], pool["arrive"]])
        + HAZARD_DRIFT * late
    )
    return np.exp(log_rate) * np.where(pool["arrive"] >= pool["stress_day"], stress, 1.0)


def exposure(days: np.ndarray, channel: np.ndarray, deposit: np.ndarray) -> np.ndarray:
    """Days of waiting as the guest's patience counts them: each of the last two days counts several times for a flexible booking."""
    return days + (LATE_FACTOR[channel, deposit] - 1) * np.minimum(days, LATE_DAYS)


def show_chance(pool: dict, price: np.ndarray, days_left: np.ndarray | None = None) -> np.ndarray:
    """True chance that a booking turns up, seen `days_left` days before arrival (by default, on the day it is made)."""
    days = pool["lead"] if days_left is None else days_left
    return (1 - pool["no_show_chance"]) * np.exp(-hazard(pool, price) * exposure(days, pool["channel"], pool["deposit"]))


@njit(cache=True)
def _engine(book_day, arrive, stay, hotel, exists, release_day, release_from, will_show, show_table, grid_low, grid_weight, capacity, limit, caution, mode, release_order, n_nights):
    """Play the requests in the order they were made. Returns which ones were accepted.

    mode per hotel and night: 0 = sell while the bookings on the books are under `limit`; 1 = sell while the expected
    number of guests who turn up, plus `caution` standard deviations, fits in the hotel; 2 = sell while the number
    of guests who will really turn up fits (only the simulator can do this).
    """
    n = len(book_day)
    accepted = np.zeros(n, dtype=np.bool_)
    on_books = np.zeros((2, n_nights + MAX_STAY + 1))
    real = np.zeros((2, n_nights + MAX_STAY + 1))
    expected = np.zeros((2, n_nights + MAX_STAY + 1))
    variance = np.zeros((2, n_nights + MAX_STAY + 1))
    any_model = mode.max() == 1
    first_day, last_day = book_day[0], n_nights + MAX_STAY
    i, released, window = 0, 0, 0
    for today in range(first_day, last_day + 1):
        while released < n and release_day[release_order[released]] <= today:  # cancellations and no-shows free their rooms
            j = release_order[released]
            released += 1
            if accepted[j] and release_day[j] >= 0:
                for night in range(max(release_from[j], 0), arrive[j] + stay[j]):
                    on_books[hotel[j], night] -= 1
        if any_model and today >= -MAX_LEAD:  # once a day, every booking on the books is asked again how likely it is to turn up
            for night in range(max(today, 0), min(today + MAX_LEAD + MAX_STAY + 1, n_nights + MAX_STAY + 1)):
                expected[0, night], expected[1, night], variance[0, night], variance[1, night] = 0.0, 0.0, 0.0, 0.0
            while window < n and book_day[window] < today - MAX_LEAD - MAX_STAY - 1:
                window += 1
            for j in range(window, i):
                if not accepted[j] or arrive[j] + stay[j] <= today:
                    continue
                if release_day[j] >= 0 and release_day[j] <= today:
                    if arrive[j] >= today or not will_show[j]:  # cancelled, or a no-show whose room was released
                        continue
                left = arrive[j] - today
                if left > 0:
                    low = grid_low[left]
                    chance = show_table[j, low] * (1 - grid_weight[left]) + show_table[j, low + 1] * grid_weight[left]
                elif left == 0:
                    chance = show_table[j, 0]
                else:
                    chance = 1.0  # already in the house
                for night in range(max(arrive[j], today), arrive[j] + stay[j]):
                    expected[hotel[j], night] += chance
                    variance[hotel[j], night] += chance * (1 - chance)
        while i < n and book_day[i] == today:
            if exists[i]:
                h, room = hotel[i], True
                left = arrive[i] - today
                low = grid_low[left]
                chance = show_table[i, low] * (1 - grid_weight[left]) + show_table[i, low + 1] * grid_weight[left]
                for night in range(arrive[i], arrive[i] + stay[i]):
                    rule = mode[h, min(night, n_nights - 1)]
                    if rule == 0:
                        room = on_books[h, night] < limit[h, min(night, n_nights - 1)]
                    elif rule == 1:
                        spread = np.sqrt(variance[h, night] + chance * (1 - chance))
                        room = expected[h, night] + chance + caution[h, min(night, n_nights - 1)] * spread <= capacity[h] and on_books[h, night] < 2 * capacity[h]
                    else:
                        room = real[h, night] < capacity[h] or not will_show[i]
                    if not room:
                        break
                if room:
                    accepted[i] = True
                    for night in range(arrive[i], arrive[i] + stay[i]):
                        on_books[h, night] += 1
                        expected[h, night] += chance
                        variance[h, night] += chance * (1 - chance)
                        if will_show[i]:
                            real[h, night] += 1
            i += 1
    return accepted


def _grid_lookup() -> tuple[np.ndarray, np.ndarray]:
    """For every number of days to arrival: the grid point below it and how far it is towards the next one."""
    days = np.arange(MAX_LEAD + 1)
    low = np.clip(np.searchsorted(GRID, days, side="right") - 1, 0, len(GRID) - 2)
    weight = (days - GRID[low]) / (GRID[low + 1] - GRID[low])
    return low.astype(np.int64), weight.astype(np.float64)


def true_gone(world: "World", rows: np.ndarray, days_left: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """What only the simulator knows about these requests: the true chance of not arriving, and the true daily chance of cancelling."""
    pool = world.pool
    part = {key: (value[rows] if isinstance(value, np.ndarray) and value.shape == pool["hotel"].shape else value) for key, value in pool.items()}
    return 1 - show_chance(part, pool["price"], days_left), hazard(part, pool["price"])


def true_show_table(pool: dict, price: np.ndarray) -> np.ndarray:
    """The true chance of turning up of every request at each number of days to arrival of GRID (simulator only)."""
    rate = hazard(pool, price)
    days = exposure(GRID[None, :], pool["channel"][:, None], pool["deposit"][:, None])
    return ((1 - pool["no_show_chance"])[:, None] * np.exp(-rate[:, None] * days)).astype(np.float64)


@dataclass
class Run:
    """One pass of the booking engine: which requests existed and were accepted, what happened to them, and the nights."""

    exists: np.ndarray
    accepted: np.ndarray
    cancelled: np.ndarray
    no_show: np.ndarray
    cancel_day: np.ndarray
    rate: np.ndarray
    nights: pd.DataFrame


def replay(world_or_pool, price: np.ndarray | None = None, limit: np.ndarray | None = None, caution: np.ndarray | None = None, mode: np.ndarray | None = None, show_table: np.ndarray | None = None,
           stress: float = 1.0, elasticity: np.ndarray | None = None) -> Run:  # fmt: skip
    """Run every request through the booking engine again.

    price: multiplier of the rate card per hotel and night (default: the prices of history).
    limit: bookings the engine may hold per hotel and night under rule 0 (default: the number of rooms).
    caution, mode, show_table: see `_engine`; show_table is the chance of turning up of every request at each GRID point.
    stress: multiplier of the true daily chance of cancelling for stays of 2026 (1 = the world as it is).
    elasticity: another answer of demand to price, per hotel, to ask what happens if guests are more sensitive than planted.
    """
    pool = world_or_pool.pool if isinstance(world_or_pool, World) else world_or_pool
    price = pool["price"] if price is None else price
    shape = (2, NIGHTS)
    limit = np.broadcast_to(ROOMS[:, None].astype(float), shape).copy() if limit is None else limit
    caution = np.zeros(shape) if caution is None else caution
    mode = np.zeros(shape, dtype=np.int64) if mode is None else mode.astype(np.int64)
    h, a, lead = pool["hotel"], pool["arrive"], pool["lead"]
    answer = ELASTICITY if elasticity is None else np.asarray(elasticity, dtype=float)
    exists = pool["taste"] < (price[h, a] / LOWEST_PRICE) ** answer[h]  # a dearer night loses the requests most sensitive to price
    rate = hazard(pool, price, stress)
    patience = pool["patience"] / rate  # days of waiting the guest can stand, as `exposure` counts them
    calm = np.maximum(lead - LATE_DAYS, 0)  # days before the last two
    cancelled = patience < exposure(lead, pool["channel"], pool["deposit"])
    wait = np.where(patience < calm, patience, calm + (patience - calm) / LATE_FACTOR[pool["channel"], pool["deposit"]])
    cancel_day = np.where(cancelled, np.minimum(a - lead + np.floor(wait).astype(np.int64) + 1, a), -1)
    no_show = ~cancelled & (pool["luck"] < pool["no_show_chance"])
    will_show = ~cancelled & ~no_show
    release_day = np.where(cancelled, cancel_day, np.where(no_show, a + 1, -1)).astype(np.int64)
    release_from = np.where(cancelled, a, a + 1).astype(np.int64)
    table = true_show_table(pool, price) if show_table is None else show_table.astype(np.float64)
    low, weight = _grid_lookup()
    order = np.argsort(np.where(release_day < 0, np.iinfo(np.int64).max, release_day), kind="stable").astype(np.int64)
    accepted = _engine(pool["book_day"], a, pool["stay"], h, exists, release_day, release_from, will_show, table, low, weight, ROOMS.astype(np.float64), limit.astype(np.float64),
                       caution.astype(np.float64), mode, order, NIGHTS)  # fmt: skip
    return Run(exists, accepted, cancelled, no_show, cancel_day, pool["rate_base"] * price[h, a], _nights(pool, exists, accepted, will_show, cancelled, no_show, pool["rate_base"] * price[h, a], price))


def _nights(pool, exists, accepted, will_show, cancelled, no_show, rate, price) -> pd.DataFrame:
    """One row per hotel and night: what was sold, who turned up, who had to be sent away, and the money."""
    h, a, stay = pool["hotel"], pool["arrive"], pool["stay"]
    width = NIGHTS + MAX_STAY + 1
    shows, room_revenue, commission, held = np.zeros((2, width)), np.zeros((2, width)), np.zeros((2, width)), np.zeros((2, width))
    guests = accepted & will_show
    booked = accepted & ~cancelled
    for extra in range(MAX_STAY):
        in_house = guests & (stay > extra)
        np.add.at(shows, (h[in_house], a[in_house] + extra), 1)
        np.add.at(room_revenue, (h[in_house], a[in_house] + extra), rate[in_house])
        np.add.at(commission, (h[in_house], a[in_house] + extra), rate[in_house] * COMMISSION[pool["channel"][in_house]])
        expected_in = booked & (stay > extra) & ~(no_show & (extra > 0))  # a no-show keeps its room for the first night only
        np.add.at(held, (h[expected_in], a[expected_in] + extra), 1)
    lost = accepted & ~will_show
    kept = np.where(pool["deposit"] == 2, rate * stay, np.where((pool["deposit"] == 1) | no_show, rate, 0.0))  # what the hotel keeps from a guest who does not come
    fees = np.zeros((2, width))
    np.add.at(fees, (h[lost], a[lost]), kept[lost])
    denied, asked = np.zeros((2, width)), np.zeros((2, width))
    np.add.at(denied, (h[exists & ~accepted], a[exists & ~accepted]), 1)
    np.add.at(asked, (h[exists], a[exists]), 1)
    frames = []
    days = calendar()
    for k, name in enumerate(HOTELS):
        occupied = np.minimum(shows[k, :NIGHTS], ROOMS[k])
        walked = np.maximum(shows[k, :NIGHTS] - ROOMS[k], 0)
        mean_rate = np.divide(room_revenue[k, :NIGHTS], shows[k, :NIGHTS], out=np.zeros(NIGHTS), where=shows[k, :NIGHTS] > 0)
        frames.append(
            days.assign(hotel=name, rooms=ROOMS[k], price_index=price[k], requests=asked[k, :NIGHTS], turned_away=denied[k, :NIGHTS], on_books=held[k, :NIGHTS], arrivals_expected=shows[k, :NIGHTS],
                        occupied=occupied, walked=walked, room_revenue=room_revenue[k, :NIGHTS] - walked * mean_rate, fees=fees[k, :NIGHTS],
                        commission=commission[k, :NIGHTS] * np.divide(occupied, shows[k, :NIGHTS], out=np.ones(NIGHTS), where=shows[k, :NIGHTS] > 0))
        )  # fmt: skip
    return pd.concat(frames, ignore_index=True)


def _pool(rng: np.random.Generator) -> dict:
    """Every booking request that could reach the two hotels, at the lowest price considered, with what will happen to it."""
    days = calendar()
    season = days["season"].map({s: i for i, s in enumerate(SEASONS)}).to_numpy()
    weekday = days["weekday"].to_numpy()
    week = ((days["date"] - pd.Timestamp(FIRST_NIGHT)).dt.days // 7).to_numpy()
    month, day_of_month = days["month"].to_numpy(), days["date"].dt.day.to_numpy()
    event = np.zeros((2, NIGHTS), dtype=bool)
    year = days["year"].to_numpy()
    for this_year in np.unique(year):
        weeks_of_year = np.unique(week[year == this_year])
        busy = [w for w in weeks_of_year if season[np.flatnonzero(week == w)[0]] in (1, 3)]  # conferences come in spring and autumn
        chosen = rng.choice(busy, 7, replace=False)
        event[0] |= np.isin(week, chosen) & (weekday <= 3)
    event[1] = ((month == 12) & (day_of_month >= 20)) | ((month == 1) & (day_of_month <= 3)) | ((month == 8) & (day_of_month <= 21)) | ((month == 4) & (day_of_month >= 10) & (day_of_month <= 18))
    shock = np.zeros((2, NIGHTS))  # what moves demand from one night to the next: weather, flights, a fair in town
    noise = rng.normal(0, 0.085, (2, NIGHTS))
    for t in range(1, NIGHTS):
        shock[:, t] = 0.70 * shock[:, t - 1] + noise[:, t]
    growth = (1 + GROWTH) ** (np.arange(NIGHTS) / 365)
    test_night = np.zeros(NIGHTS, dtype=bool)
    for start, end in PRICE_TEST:
        test_night |= ((days["date"] >= start) & (days["date"] <= end)).to_numpy()
    arm = np.where(test_night[None, :], rng.choice(TEST_ARMS, (2, NIGHTS)), 1.0)
    manager = np.clip(1 + 0.42 * shock + rng.normal(0, 0.012, (2, NIGHTS)), 0.90, 1.16)  # the revenue manager sees part of the shock and moves the rate
    manager = np.where(test_night[None, :], 1.0, manager)
    price = np.round(manager * (1 + EVENT_RATE * event) * arm, 3)
    card = np.array([[RATE_CARD[name][SEASONS[s]] for s in season] for name in HOTELS]) * np.array([WEEKDAY_RATE[k][weekday] for k in range(2)])

    mean_requests = BASE_DEMAND[:, None] * np.array([SEASON_DEMAND[k][season] * WEEKDAY_DEMAND[k][weekday] for k in range(2)]) * np.where(event, EVENT_DEMAND, 1.0) * np.exp(shock) * growth[None, :]
    count = rng.poisson(mean_requests)
    hotel = np.repeat(np.repeat([0, 1], NIGHTS), count.ravel())
    arrive = np.repeat(np.tile(np.arange(NIGHTS), 2), count.ravel())
    n = len(hotel)
    weekend = weekday[arrive] >= 4
    pick = rng.random(n)
    conference = (hotel == 0) & event[0][arrive]
    mix = np.where(weekend[:, None], CHANNEL_WEEKEND[hotel], CHANNEL_MIX[hotel])
    edges = np.cumsum(np.where(conference[:, None], CHANNEL_CONFERENCE[None, :], mix), axis=1)
    channel = (pick[:, None] > edges[:, :-1]).sum(axis=1)
    pick = rng.random(n)
    edges = np.cumsum(DEPOSIT_MIX, axis=1)[channel]
    deposit = (pick > edges[:, 0]).astype(int) + (pick > edges[:, 1]).astype(int)
    package = (hotel == 1) & event[1][arrive] & (channel != 0) & (rng.random(n) < PREPAID_HOLIDAY)
    deposit = np.where(package, 2, deposit)
    block = conference & (channel == 3) & (rng.random(n) < BLOCK_FLEXIBLE)
    deposit = np.where(block, 0, deposit)
    lead = np.select(
        [channel == 0, channel == 1, channel == 2],
        [rng.gamma(LEAD[0][0], LEAD[0][1], n), rng.lognormal(LEAD[1][0], LEAD[1][1], n), rng.lognormal(LEAD[2][0], LEAD[2][1], n)],
        default=rng.lognormal(LEAD[3][0], LEAD[3][1], n),
    )
    lead = np.clip(np.round(lead * np.where(hotel == 1, 0.80, 1.0)), 0, MAX_LEAD).astype(np.int64)
    pick = rng.random(n)
    stay = 1 + (pick[:, None] > np.cumsum(STAY_MIX, axis=1)[hotel][:, :-1]).sum(axis=1)
    adults = np.where(channel == 0, 1 + (rng.random(n) < 0.12), 1 + rng.binomial(2, np.where(hotel == 1, 0.42, 0.30), n))
    children = np.where(channel == 0, 0, rng.binomial(2, np.where(hotel == 1, 0.14, 0.05), n))
    repeat = (rng.random(n) < np.array([0.46, 0.22, 0.06, 0.10])[channel]).astype(int)
    previous = rng.poisson(np.where(repeat == 1, 0.35, 0.03) * np.where(channel == 2, 2.2, 1.0))
    requests = rng.binomial(3, np.where(channel == 1, 0.30, 0.16), n)
    rate_base = card[hotel, arrive] * CHANNEL_RATE[channel] * DEPOSIT_RATE[deposit] * np.exp(rng.normal(0, 0.03, n))
    no_show_chance = NO_SHOW[channel, deposit] * np.where(lead <= 1, SAME_DAY, 1.0)
    book_day = arrive - lead
    minute = rng.random(n)  # time of day of the request: decides who asks first
    order = np.lexsort((minute, book_day))
    pool = {
        "hotel": hotel, "arrive": arrive, "lead": lead, "stay": stay.astype(np.int64), "channel": channel, "deposit": deposit, "adults": adults, "children": children, "repeat": repeat,
        "previous": previous, "requests": requests, "rate_base": rate_base, "no_show_chance": no_show_chance, "book_day": book_day.astype(np.int64),
        "taste": rng.random(n), "patience": rng.exponential(1.0, n), "luck": rng.random(n),
    }  # fmt: skip
    pool = {key: value[order] for key, value in pool.items()}
    first = pd.Timestamp(FIRST_NIGHT)
    pool.update(price=price, card=card, event=event, shock=shock, arm=arm, test_night=test_night, drift_day=(pd.Timestamp(DRIFT_DAY) - first).days, stress_day=(pd.Timestamp("2026-01-01") - first).days,
                mean_requests=mean_requests)  # fmt: skip
    return pool


def _export(pool: dict, run: Run, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    """The reservations as the property-management system exports them, flaws included; and the pool row of each booking."""
    rows = np.flatnonzero(run.accepted)
    first = pd.Timestamp(FIRST_NIGHT)
    arrive, lead, stay = pool["arrive"][rows], pool["lead"][rows], pool["stay"][rows]
    arrival = first + pd.to_timedelta(arrive, unit="D")
    cancelled, no_show = run.cancelled[rows], run.no_show[rows]
    status = np.where(cancelled, "Cancelled", np.where(no_show, "No-show", "Checked out"))
    kept = np.where(pool["deposit"][rows] == 2, run.rate[rows] * stay, np.where((pool["deposit"][rows] == 1) | no_show, run.rate[rows], 0.0))  # what the hotel keeps when the guest does not come
    status_day = np.where(cancelled, run.cancel_day[rows], np.where(no_show, arrive, arrive + stay))
    frame = pd.DataFrame(
        {
            "booking_id": 4_000_000 + rng.permutation(len(rows)),
            "hotel": np.array(HOTELS)[pool["hotel"][rows]],
            "booked_on": first + pd.to_timedelta(arrive - lead, unit="D"),
            "arrival_date": arrival,
            "nights": stay,
            "lead_time": lead,
            "channel": np.array(CHANNELS)[pool["channel"][rows]],
            "deposit_type": np.array(DEPOSITS)[pool["deposit"][rows]],
            "adults": pool["adults"][rows],
            "children": pool["children"][rows].astype(float),
            "repeat_guest": pool["repeat"][rows],
            "previous_cancellations": pool["previous"][rows],
            "special_requests": pool["requests"][rows],
            "adr": np.round(run.rate[rows], 2),
            "status": status,
            "status_date": first + pd.to_timedelta(status_day, unit="D"),
            "room_number": np.where(status == "Checked out", rng.integers(100, 900, len(rows)).astype(float), np.nan),
            "cancellation_fee": np.where(cancelled | no_show, np.round(kept, 2), np.nan),
            "agent_id": np.where(np.isin(pool["channel"][rows], [2, 3]), rng.integers(1, 60, len(rows)).astype(float), np.nan),
            "company_id": np.where(pool["channel"][rows] == 0, rng.integers(1, 240, len(rows)).astype(float), np.nan),
        }
    )
    frame["pool_row"] = rows
    n = len(frame)
    frame.loc[rng.choice(n, 420, replace=False), "children"] = np.nan  # the agencies' feed leaves the field empty when there are none
    typo = rng.choice(n, 170, replace=False)  # the decimal point was lost when the rate was typed by hand
    frame.loc[typo, "adr"] = (frame.loc[typo, "adr"] * 100).round(0)
    clock = rng.choice(n, 210, replace=False)  # the lead time was computed with the wrong time zone and came out negative
    frame.loc[clock, "lead_time"] = -rng.integers(1, 3, len(clock))
    twice = frame.iloc[rng.choice(n, 950, replace=False)].copy()  # a booking changed at the agency is exported again; the first copy says it is still due
    twice["status"], twice["status_date"], twice["room_number"] = "Due in", pd.NaT, np.nan
    frame = pd.concat([twice, frame], ignore_index=True).sample(frac=1.0, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
    pool_row = frame.pop("pool_row").to_numpy()
    return frame, pool_row


def simulate(seed: int = SEED) -> World:
    """The two hotels, always the same for the same seed."""
    rng = np.random.default_rng(seed)
    pool = _pool(rng)
    history = replay(pool)
    bookings, pool_row = _export(pool, history, rng)
    nights = history.nights.copy()
    nights["event"] = np.concatenate([pool["event"][0], pool["event"][1]])
    nights["price_test"] = np.concatenate([np.where(pool["test_night"], pool["arm"][k], np.nan) for k in range(2)])
    log = nights[["date", "hotel", "rooms", "weekday", "season", "event", "price_index", "price_test", "requests", "turned_away"]].copy()
    costs = pd.DataFrame(
        {"variable cost per occupied room": VARIABLE_COST, "cost of walking a guest": WALK_COST, "fixed costs per year": FIXED_COST_YEAR, "depreciation per year": DEPRECIATION_YEAR,
         "interest per year": INTEREST_YEAR},
        index=HOTELS,
    )  # fmt: skip
    truth = {"history": history, "pool_row": pool_row, "elasticity": ELASTICITY.copy(), "nights": nights}
    return World(bookings, log, costs, pool, truth)
