"""A services company of about 15,000 people, lived month by month, and what its HR systems export.

Everything here is invented. The generator keeps a fixed set of positions (18 departments, about 1,500 teams, each
with a manager) and plays 19 years of working life over them, one month at a time: people are hired, their pay
follows a yearly merit budget while the market moves at its own pace, some are promoted, some start looking for
another job and some of those resign, others are dismissed, laid off or retire, and every position left empty opens
a requisition that takes weeks to fill. The first 14 years are only there so that tenures, pay positions and teams
look like those of a company with a past. The last five (2022 to 2026) are what the HR systems export, with the
flaws of real exports.

What makes somebody leave is decided here and written down as numbers (`EFFECTS`), so every method in the notebook
can be scored against the truth: pay below the market, a career that stopped moving, a weak or a new manager,
overtime, a long commute, colleagues who left, age and tenure. Resigning takes two steps, as it does in life: a
person first starts looking (the month-by-month chance is what those causes move) and only then, some months later,
hands in a notice. While they look they are absent more often, which is the only trace the data keeps of it.

Nothing is read from any real company. Rates and delays were set so that the totals stay inside public statistics
for the United States (quits, tenure, absences, time to fill a vacancy); `src/people.py` lists those references.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 20270911
FIRST_YEAR, LAST_YEAR, EXPORT_YEAR = 2008, 2026, 2022
MONTHS = (LAST_YEAR - FIRST_YEAR + 1) * 12
EXPORT_FROM = (EXPORT_YEAR - FIRST_YEAR) * 12  # first month the HR systems export
EXPORT_DATE = "2026-12-31"
SNAPSHOT_YEARS = [2023, 2024, 2025, 2026]  # on 1 January and 1 July of these years the notebook asks: who resigns in the next six months?
HORIZON = 6

# ------------------------------------------------------------------------------------------------ the company
# positions, share of women, paid by the hour, usual age when hired, median days to get an offer accepted, market pay of
# the first level in 2022, where people work (on site, hybrid, remote), share part-time, monthly chance of dismissal,
# monthly chance that somebody with nothing pushing them starts looking for another job (set by calibration)
_D = [
    ("Customer Support", 4650, 0.62, True, 26, 25, 41_000, (0.35, 0.40, 0.25), 0.16, 0.0048, 0.0166),
    ("Operations", 3950, 0.55, True, 29, 24, 43_000, (0.80, 0.20, 0.00), 0.12, 0.0044, 0.0130),
    ("Field Services", 2000, 0.17, True, 31, 32, 52_000, (1.00, 0.00, 0.00), 0.03, 0.0040, 0.0122),
    ("Sales", 1560, 0.44, False, 30, 38, 58_000, (0.25, 0.55, 0.20), 0.03, 0.0038, 0.0138),
    ("Technology", 1500, 0.28, False, 31, 52, 92_000, (0.05, 0.50, 0.45), 0.02, 0.0014, 0.0098),
    ("Finance", 540, 0.55, False, 32, 45, 66_000, (0.20, 0.70, 0.10), 0.05, 0.0014, 0.0086),
    ("Marketing", 340, 0.60, False, 30, 41, 62_000, (0.10, 0.70, 0.20), 0.05, 0.0016, 0.0100),
    ("Human Resources", 300, 0.72, False, 32, 40, 60_000, (0.20, 0.70, 0.10), 0.07, 0.0014, 0.0092),
    ("Product", 270, 0.40, False, 32, 50, 88_000, (0.05, 0.55, 0.40), 0.02, 0.0014, 0.0095),
    ("Facilities", 250, 0.30, True, 35, 28, 40_000, (1.00, 0.00, 0.00), 0.08, 0.0036, 0.0105),
    ("Procurement", 115, 0.48, False, 34, 42, 61_000, (0.20, 0.70, 0.10), 0.04, 0.0014, 0.0082),
    ("Legal", 46, 0.55, False, 36, 58, 98_000, (0.10, 0.80, 0.10), 0.04, 0.0012, 0.0086),
    ("Compliance", 38, 0.52, False, 35, 55, 80_000, (0.10, 0.80, 0.10), 0.03, 0.0012, 0.0086),
    ("Health & Safety", 31, 0.42, False, 36, 48, 68_000, (0.60, 0.40, 0.00), 0.03, 0.0012, 0.0086),
    ("Internal Audit", 28, 0.50, False, 34, 55, 78_000, (0.10, 0.80, 0.10), 0.00, 0.0012, 0.0086),
    ("Corporate Communications", 24, 0.62, False, 33, 46, 70_000, (0.10, 0.75, 0.15), 0.04, 0.0012, 0.0086),
    ("Treasury", 19, 0.45, False, 35, 55, 82_000, (0.10, 0.80, 0.10), 0.00, 0.0012, 0.0086),
    ("Investor Relations", 12, 0.50, False, 36, 60, 96_000, (0.10, 0.80, 0.10), 0.00, 0.0012, 0.0086),
]
DEPARTMENTS = [d[0] for d in _D]
SLOTS = np.array([d[1] for d in _D])
WOMEN = np.array([d[2] for d in _D])
HOURLY = np.array([d[3] for d in _D])
HIRE_AGE = np.array([d[4] for d in _D], float)
DAYS_TO_ACCEPT = np.array([d[5] for d in _D], float) * 1.3
PAY_2022 = np.array([d[6] for d in _D], float)
WORK_MIX = np.array([d[7] for d in _D])
PART_TIME = np.array([d[8] for d in _D])
DISMISSAL = np.array([d[9] for d in _D]) * 1.15
SEARCH_BASE = np.array([d[10] for d in _D])
SMALL = [d[0] for d in _D if d[1] < 60]  # departments so small that a percentage means little
OFFICE = [d[0] for d in _D if not d[3] and d[0] not in ("Sales", "Technology")]  # the corporate functions, comparable to each other

LEVELS = ["Associate", "Specialist", "Senior", "Manager"]
LEVEL_PAY = np.array([1.00, 1.28, 1.62, 2.05])
SITES = ["North campus", "South campus", "East hub", "West hub", "Central office"]
SITE_PAY = np.array([1.00, 0.94, 1.06, 0.97, 1.03])
WORK_MODES = ["On site", "Hybrid", "Remote"]
SOURCES = ["Job board", "Referral", "Careers site", "Agency", "Campus"]
SOURCE_SHARE = np.array([0.40, 0.22, 0.19, 0.14, 0.05])
TEAM_SIZE = 10.5

# market pay growth by year (the first value is 2008) and the company's merit budget, which follows it late
MARKET_GROWTH = np.array([0.030, 0.015, 0.018, 0.022, 0.025, 0.025, 0.027, 0.028, 0.028, 0.030, 0.032, 0.033, 0.022, 0.045, 0.058, 0.046, 0.038, 0.034, 0.033])
MERIT = np.clip(MARKET_GROWTH - 0.004, 0.020, 0.038)
# how easy it is to find another job, year by year (log scale; 2022 was the year everybody was hiring)
LABOUR_MARKET = np.array([0.00, -0.25, -0.22, -0.12, -0.06, -0.03, 0.00, 0.03, 0.03, 0.05, 0.06, 0.05, -0.20, 0.20, 0.28, 0.10, 0.00, -0.06, -0.06])
SEASON = np.array([0.10, 0.05, 0.20, 0.10, 0.00, -0.05, -0.05, 0.12, 0.10, 0.00, -0.10, -0.25])  # people move after the bonus (March) and after the summer
TENURE_EDGES = np.array([3, 12, 24, 48, 96, 180])  # months
TENURE_EFFECT = np.array([0.90, 1.70, 1.45, 1.00, 0.68, 0.48, 0.36])  # too new to look, then the risky first two years, then it settles

LEAVE_SEASON = np.array([0.7, 0.8, 0.9, 1.0, 0.9, 1.1, 1.6, 1.7, 0.8, 0.8, 0.8, 1.5])  # booked days off by month: summer and December
RESIGN, GIVE_UP = 0.17, 0.06  # each month a person who is looking resigns with the first chance, or else stops looking with the second

EFFECTS = {  # what moves the monthly chance of starting to look (log scale: 0.30 is about +35%)
    "pay gap": 2.0,  # per unit of (1 - pay / market pay): 3% under the market is +0.06
    "pay gap beyond 6%": 6.0,  # and it bites harder once the gap passes 6%: 10% under is +0.44, 15% under is +0.84
    "pay gap x performance": 0.4,  # strong performers have more offers: the same gap weighs up to 40% more per point of performance
    "stalled": 0.30,  # per 30 months beyond the first 30 without a promotion (first three levels), more for strong performers
    "stalled x performance": 0.8,
    "stalled senior": 0.10,
    "manager quality": -0.25,  # per standard deviation of the manager's quality, which no system records
    "new manager": 0.18,  # in the six months after a team's manager changes
    "team exits": 1.2,  # per share of the team that resigned in the last six months
    "overtime": 0.012,  # per monthly hour above 6 (hourly staff)
    "commute on site": 0.20,  # per 30 km beyond 15
    "commute hybrid": 0.08,
    "commute hybrid after the return to the office": 0.60,  # from January 2026 hybrid staff come in four days instead of two
    "age under 27": 0.28,
    "age 27 to 34": 0.12,
    "age 45 to 54": -0.12,
    "age 55 and over": -0.25,
    "performance": 0.05,
    "part time": 0.08,
    "referral": -0.20,
    "agency": 0.12,
    "campus": 0.10,
    "after a layoff": 0.20,  # eight months in the departments that had one
    "internal audit": 1.50,  # from July 2025: the one small department where something was changed on purpose
    "wellbeing programme": -0.14,  # twelve months from enrolment
    "frailty sd": 0.40,  # personal inclination to move, never observed
}
RETURN_TO_OFFICE = (2026, 1)
LAYOFF = (2024, 10, ["Sales", "Marketing"], 0.08)
AUDIT_SHOCK = (2025, 7)  # a new head of Internal Audit arrives in July 2025

# the stay conversation: what a structured talk with the HR partner and the manager changes (known only here)
CONVERSATION = {
    "stops looking": 0.30,  # share of those already looking who stop after being heard
    "stops looking, development plan": 0.45,
    "stops looking, pay corrected": 0.55,
    "chance of starting to look": 0.85,  # multiplier for six months
    "chance of starting to look, development plan": 0.72,
    "pay corrected to": 0.92,  # of the market, for whoever is below 0.87
    "pay threshold": 0.87,
    "cost of the conversation": 160.0,
}
PILOT = (2025, 1, ["Customer Support", "Operations", "Sales"], 6, 24)  # January 2025: tenure 6 to 24 months in these departments, half drawn at random
PROGRAMME = {"enrol": [(2025, 2), (2025, 8)], "after months": 4, "engagement": 0.25, "absences": 0.85, "pulse per engagement point": 2.0, "second wave drift": 0.05, "pulse noise": 1.2}


@dataclass
class World:
    employees: pd.DataFrame  # the HR master file, as exported on 31 December 2026
    monthly: pd.DataFrame  # the month-end headcount file: one row per person and month they ended employed
    reviews: pd.DataFrame  # yearly performance ratings
    promotions: pd.DataFrame
    talent: pd.DataFrame  # the manager's "flight risk" mark at each talent review
    survey: pd.DataFrame  # the yearly engagement survey, by team (never by person)
    survey_totals: pd.DataFrame  # the same survey added up by department, as the supplier's summary page shows it
    requisitions: pd.DataFrame  # every vacancy and what it cost to fill
    pulse: pd.DataFrame  # satisfaction before and after the wellbeing programme
    pilot: pd.DataFrame  # the randomised pilot of stay conversations
    bands: pd.DataFrame  # market pay by department, level, site and year
    teams: pd.DataFrame
    truth: dict  # what only the simulator knows


def _calendar():
    idx = np.arange(MONTHS)
    year, month = FIRST_YEAR + idx // 12, idx % 12 + 1
    start = np.array([np.datetime64(f"{y}-{m:02d}-01") for y, m in zip(year, month)]).astype("datetime64[D]").astype(int)
    days = np.diff(np.append(start, np.datetime64(f"{LAST_YEAR + 1}-01-01").astype("datetime64[D]").astype(int)))
    return year, month, start, days


def month_index(year: int, month: int) -> int:
    return (year - FIRST_YEAR) * 12 + month - 1


def pay_year(m: int) -> int:
    """The pay survey is published in April, with the merit round: from January to March last year's figures still apply."""
    return max(m - 3, 0) // 12


def market_pay() -> np.ndarray:
    """Market pay of the first level by year and department (the pay survey the company buys)."""
    growth = np.tile(MARKET_GROWTH[:, None], (1, len(DEPARTMENTS)))
    years = np.arange(FIRST_YEAR, LAST_YEAR + 1)
    tech = [DEPARTMENTS.index(d) for d in ("Technology", "Product")]
    front = [DEPARTMENTS.index(d) for d in ("Customer Support", "Operations")]
    growth[np.ix_((years >= 2015) & (years <= 2022), tech)] += 0.012
    growth[np.ix_(years >= 2023, tech)] -= 0.008
    growth[np.ix_((years >= 2021) & (years <= 2023), front)] += 0.008
    index = np.cumprod(1 + growth, axis=0)
    return PAY_2022[None, :] * index / index[EXPORT_YEAR - FIRST_YEAR]


def pay_pressure(position: np.ndarray, performance: np.ndarray) -> np.ndarray:
    """What the distance between a person's pay and the market adds to the chance of starting to look (log scale)."""
    gap = np.clip(1 - position, -0.25, 0.35)
    return (EFFECTS["pay gap"] * gap + EFFECTS["pay gap beyond 6%"] * np.maximum(gap - 0.06, 0)) * (1 + EFFECTS["pay gap x performance"] * np.clip(performance, 0, 2))


def six_month_risk(looking: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """Chance of resigning within six months, given whether the person is looking today and the monthly chance of starting
    to look in each of the six months (columns). The same three steps the simulation plays every month."""
    a, b = 1.0 - looking.astype(float), looking.astype(float)
    gone = np.zeros(len(a))
    for k in range(chance.shape[1]):
        gone += b * RESIGN
        a, b = a * (1 - chance[:, k]) + b * (1 - RESIGN) * GIVE_UP, b * (1 - RESIGN) * (1 - GIVE_UP) + a * chance[:, k]
    return gone


def risk_at_pay(truth_rows: pd.DataFrame, position: np.ndarray | float) -> np.ndarray:
    """The true six-month risk of the same people if their pay stood at another position against the market and nothing
    else changed. Only the simulator can answer this; the notebook uses it to check what a model claims about pay."""
    position = np.broadcast_to(np.asarray(position, float), (len(truth_rows),))
    perf = truth_rows["performance"].to_numpy()
    shift = np.exp(pay_pressure(position, perf) - pay_pressure(truth_rows["pay_position"].to_numpy(), perf))
    path = truth_rows[[f"chance_{k + 1}" for k in range(HORIZON)]].to_numpy() * shift[:, None]
    return six_month_risk(truth_rows["looking"].to_numpy(), np.clip(path, 0, 0.6))


def conversation_plan(pay_position: np.ndarray, stalled: np.ndarray, market: np.ndarray) -> dict:
    """What a stay conversation does to each person: who gets a pay correction or a development plan, what it costs, and
    how it changes the two chances (stop looking now; start looking in the next six months)."""
    c = CONVERSATION
    fix = pay_position < c["pay threshold"]
    plan = stalled > 0.5
    stop = np.full(len(pay_position), c["stops looking"])
    stop[plan] = c["stops looking, development plan"]
    stop[fix] = c["stops looking, pay corrected"]
    slow = np.where(plan, c["chance of starting to look, development plan"], c["chance of starting to look"])
    gap_closed = np.where(fix, c["pay corrected to"] - pay_position, 0.0)
    return {"pay corrected": fix, "development plan": plan & ~fix, "stop": stop, "slow": slow, "new position": pay_position + gap_closed, "pay cost": gap_closed * market,
            "cost": c["cost of the conversation"] + gap_closed * market}  # fmt: skip


def simulate(seed: int = SEED) -> World:  # noqa: C901, PLR0912, PLR0915  one long story told in order
    rng = np.random.default_rng(seed)
    year_of, month_of, month_start, month_days = _calendar()
    nd = len(DEPARTMENTS)
    market = market_pay()

    # ---------------------------------------------------------------------------------------- positions and teams
    slot_dept, slot_team, slot_leads, slot_site = [], [], [], []
    team_dept, team_site, team_kind = [], [], []
    for d in range(nd):
        n_teams = max(1, int(round(SLOTS[d] / TEAM_SIZE)))
        sizes = 4 + rng.multinomial(SLOTS[d] - 4 * n_teams, np.ones(n_teams) / n_teams) if SLOTS[d] >= 4 * n_teams else np.array([SLOTS[d]])
        site_share = rng.dirichlet(np.ones(len(SITES)) * 1.5)
        for size in sizes:
            t = len(team_dept)
            site = rng.choice(len(SITES), p=site_share)
            team_dept.append(d), team_site.append(site), team_kind.append(0)
            slot_dept += [d] * size
            slot_site += [site] * size
            slot_team += [-1] + [t] * (size - 1)  # the first position of each team is its manager, placed in a leadership team below
            slot_leads += [t] + [-1] * (size - 1)
    slot_dept, slot_team, slot_leads, slot_site = map(np.array, (slot_dept, slot_team, slot_leads, slot_site))
    n_regular = len(team_dept)
    for d in range(nd):  # managers report to a director; directors are outside the export, their teams are not
        managers = np.flatnonzero((slot_dept == d) & (slot_leads >= 0))
        for chunk in np.array_split(managers, max(1, int(round(len(managers) / 8)))):
            t = len(team_dept)
            team_dept.append(d), team_site.append(slot_site[chunk[0]]), team_kind.append(1)
            slot_team[chunk] = t
    team_dept, team_site, team_kind = map(np.array, (team_dept, team_site, team_kind))
    S, T = len(slot_dept), len(team_dept)
    is_mgr = slot_leads >= 0
    team_mgr_slot = np.full(T, -1)
    team_mgr_slot[slot_leads[is_mgr]] = np.flatnonzero(is_mgr)
    team_slots = np.bincount(slot_team, minlength=T)
    team_q = rng.normal(0, 1, T)  # the manager as the team lives them: nobody records this
    team_lenient = rng.normal(0, 1, T)
    team_since = -rng.integers(6, 60, T)
    team_manager = np.full(T, -1)  # employee number of the manager (directors get a code of their own)
    director = 900_000 + np.arange(T)
    team_exits = np.zeros((T, 6))

    # ------------------------------------------------------------------------------------------------- people
    N = 150_000
    e = {k: np.zeros(N, dtype=t) for k, t in dict(slot=int, dept=int, team=int, site=int, hire_m=int, hire_day=int, female=bool, level=int, mode=int, source=int, promo_m=int, npromo=int,
                                                  rating=int, prev_rating=int, term_type=int, notice_day=int, term_day=int, exit_m=int, notice_m=int, flag=bool, looking=bool, leaving=bool,
                                                  birth=float, fte=float, commute=float, u=float, p=float, absent=float, mood=float, load=float, salary=float, raise_pct=float,
                                                  slow=float, slow_until=int, programme_m=int).items()}  # fmt: skip
    e["programme_m"][:] = -999
    e["slow"][:] = 1.0
    n_emp = 0
    slot_emp = np.full(S, -1)
    slot_fill = np.full(S, -1)  # month in which the next person starts
    slot_start_day = np.zeros(S, int)
    slot_req = np.full(S, -1)
    req: dict[str, list] = {k: [] for k in ("slot", "dept", "level", "site", "opened", "accepted", "start", "source", "advertising", "agency_fee", "referral_bonus", "recruiter_cost", "screening", "reason", "hired")}
    promos: list[tuple] = []

    def hire(slots: np.ndarray, m: int, start_day: np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
        nonlocal n_emp
        k = len(slots)
        ids = np.arange(n_emp, n_emp + k)
        n_emp += k
        d = slot_dept[slots]
        mgr = is_mgr[slots]
        level = np.where(HOURLY[d], rng.choice([1, 2, 3], k, p=[0.80, 0.17, 0.03]), rng.choice([1, 2, 3], k, p=[0.50, 0.36, 0.14]))
        tenure = np.zeros(k) if prior is None else prior
        if prior is not None:  # the people already there on the first day: longer tenure, higher level
            r = rng.random(k)
            level = 1 + (r < 1 - np.exp(-tenure / 45)) + (r < 0.6 * (1 - np.exp(-tenure / 110)))
        level = np.where(mgr, 4, level)
        age = 19 + rng.gamma(2.0, (HIRE_AGE[d] - 19) / 1.68, k) + np.array([0, 0, 2, 5, 8])[level]
        age = np.clip(age, 18, 58)
        e["slot"][ids], e["dept"][ids], e["team"][ids], e["site"][ids] = slots, d, slot_team[slots], slot_site[slots]
        e["hire_m"][ids] = m - np.round(tenure).astype(int)
        e["hire_day"][ids] = start_day
        e["birth"][ids] = FIRST_YEAR + m / 12 - tenure / 12 - age
        female = rng.random(k) < np.where(mgr, WOMEN[d] * 0.85, WOMEN[d])
        e["female"][ids], e["level"][ids] = female, level
        e["fte"][ids] = np.where(rng.random(k) < PART_TIME[d] * np.where(female, 1.45, 0.45) * ~mgr, 0.6, 1.0)
        mode = np.minimum((rng.random(k)[:, None] > np.cumsum(WORK_MIX[d], axis=1)).sum(1), 2)
        e["mode"][ids] = mode
        commute = np.clip(rng.lognormal(2.6, 0.75, k), 1, 140)
        e["commute"][ids] = np.where(mode == 2, np.nan, commute)
        src = rng.choice(len(SOURCES), k, p=SOURCE_SHARE)
        agency_more = np.isin(d, [DEPARTMENTS.index(x) for x in ("Technology", "Finance", "Legal", "Product")]) & (rng.random(k) < 0.14)
        e["source"][ids] = np.where(agency_more, 3, src)
        e["u"][ids], e["p"][ids] = rng.normal(0, EFFECTS["frailty sd"], k), rng.normal(0, 1, k)
        e["absent"][ids], e["mood"][ids], e["load"][ids] = rng.normal(0, 0.5, k), rng.normal(0, 1, k), rng.normal(0, 1, k)
        mid = market[pay_year(min(m, MONTHS - 1)), d] * LEVEL_PAY[level - 1] * SITE_PAY[slot_site[slots]]
        e["salary"][ids] = mid * (rng.normal(0.98, 0.07, k) if prior is not None else rng.normal(1.0, 0.055, k))
        e["promo_m"][ids] = e["hire_m"][ids] if prior is None else m - np.round(tenure * rng.random(k) * (level > 1)).astype(int) - np.round(tenure * (level == 1)).astype(int)
        e["npromo"][ids] = 0 if prior is None else np.maximum(level - 1 - (rng.random(k) < 0.4), 0) * ~mgr
        e["rating"][ids] = e["prev_rating"][ids] = 0
        e["programme_m"][ids] = -999
        e["slow"][ids] = 1.0
        slot_emp[slots] = ids
        lead = slot_leads[slots]
        new_team = lead[lead >= 0]
        team_q[new_team], team_lenient[new_team] = rng.normal(0, 1, len(new_team)), rng.normal(0, 1, len(new_team))
        team_since[new_team] = m if prior is None else m - rng.integers(3, 60, len(new_team))
        team_manager[new_team] = ids[lead >= 0]
        return ids

    first = rng.random(S) < 0.975
    prior = np.minimum(rng.exponential(52, first.sum()), 330)
    hire(np.flatnonzero(first), 0, month_start[0] - np.round(prior * 30.44).astype(int) - rng.integers(0, 30, first.sum()), prior)
    empty = np.flatnonzero(~first)
    slot_fill[empty] = rng.integers(1, 4, len(empty))
    slot_start_day[empty] = month_start[slot_fill[empty]] + rng.integers(0, 28, len(empty))

    monthly_rows, review_rows, talent_rows, survey_rows, snapshots = [], [], [], [], {}
    pulse_rows, pilot_rows, programme_log = [], [], []
    layoff_until = np.full(nd, -1)
    audit = DEPARTMENTS.index("Internal Audit")
    truth_enps = {}

    def pay_position(ids: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
        mid = market[pay_year(m), e["dept"][ids]] * LEVEL_PAY[e["level"][ids] - 1] * SITE_PAY[e["site"][ids]]
        return e["salary"][ids] / mid, mid

    def stalled(ids: np.ndarray, m: int) -> np.ndarray:
        return np.clip((m - e["promo_m"][ids] - 30) / 30, 0, 1.5)

    def pressure(ids: np.ndarray, m: int, overtime: np.ndarray) -> np.ndarray:
        """Everything that pushes a person towards looking for another job this month, on a log scale."""
        f = EFFECTS
        ratio, _ = pay_position(ids, m)
        s, lvl, t, d = stalled(ids, m), e["level"][ids], e["team"][ids], e["dept"][ids]
        age = FIRST_YEAR + m / 12 - e["birth"][ids]
        km = np.clip((np.nan_to_num(e["commute"][ids], nan=15.0) - 15) / 30, -0.5, 2.5)
        back = (year_of[m], month_of[m]) >= RETURN_TO_OFFICE
        lp = pay_pressure(ratio, e["p"][ids])
        lp += np.where(lvl < 3, f["stalled"] * s * (1 + f["stalled x performance"] * np.maximum(e["p"][ids], 0)), f["stalled senior"] * s)
        lp += f["manager quality"] * team_q[t] + f["new manager"] * ((m - team_since[t]) < 6)
        lp += f["team exits"] * team_exits[t].sum(1) / np.maximum(team_slots[t], 1)
        lp += f["overtime"] * (np.nan_to_num(overtime, nan=6.0) - 6)
        lp += np.where(e["mode"][ids] == 0, f["commute on site"], np.where(e["mode"][ids] == 1, f["commute hybrid after the return to the office"] if back else f["commute hybrid"], 0.0)) * km
        lp += np.select([age < 27, age < 35, age < 45, age < 55], [f["age under 27"], f["age 27 to 34"], 0.0, f["age 45 to 54"]], f["age 55 and over"])
        lp += f["performance"] * e["p"][ids] + f["part time"] * (e["fte"][ids] < 1)
        lp += np.array([0.0, f["referral"], 0.0, f["agency"], f["campus"]])[e["source"][ids]]
        lp += f["after a layoff"] * (layoff_until[d] > m) + f["internal audit"] * ((d == audit) & ((year_of[m], month_of[m]) >= AUDIT_SHOCK))
        lp += f["wellbeing programme"] * ((m - e["programme_m"][ids] >= 0) & (m - e["programme_m"][ids] < 12))
        return lp + e["u"][ids]

    def chance_of_looking(ids: np.ndarray, m: int, lp: np.ndarray, at: int | None = None) -> np.ndarray:
        at = m if at is None else min(at, MONTHS - 1)
        tenure = at - e["hire_m"][ids]
        base = SEARCH_BASE[e["dept"][ids]] * np.exp(LABOUR_MARKET[at // 12] + SEASON[at % 12]) * TENURE_EFFECT[np.searchsorted(TENURE_EDGES, tenure, side="right")]
        return np.clip(base * np.exp(lp), 0, 0.6)

    def engagement(ids: np.ndarray, m: int, overtime: np.ndarray) -> np.ndarray:
        """How a person feels about the job on a 1 to 5 scale (before the noise of any questionnaire)."""
        ratio, _ = pay_position(ids, m)
        on_programme = (m - e["programme_m"][ids] >= 1) & (m - e["programme_m"][ids] < 13)
        return (3.60 + 0.30 * team_q[e["team"][ids]] - 2.2 * np.clip(1 - ratio, -0.25, 0.35) - 0.22 * stalled(ids, m) * (e["level"][ids] < 3) - 0.55 * e["looking"][ids]
                - 0.015 * (np.nan_to_num(overtime, nan=6.0) - 6) + PROGRAMME["engagement"] * on_programme + 0.40 * e["mood"][ids])  # fmt: skip

    def pulse(ids: np.ndarray, m: int, overtime: np.ndarray, drift: float = 0.0) -> np.ndarray:
        score = 1.2 + PROGRAMME["pulse per engagement point"] * (engagement(ids, m, overtime) + drift - 1) + rng.normal(0, PROGRAMME["pulse noise"], len(ids))
        return np.clip(np.round(score), 0, 10)

    def open_requisition(slots: np.ndarray, m: int, from_day: np.ndarray, free_day: np.ndarray, reason: str, freeze: int = 0) -> None:
        k = len(slots)
        if k == 0:
            return
        d, lvl = slot_dept[slots], np.where(is_mgr[slots], 4, 1)
        opened = from_day + freeze
        wait = rng.lognormal(np.log(DAYS_TO_ACCEPT[d] * np.where(lvl == 4, 1.35, 1.0)) + 0.35 * LABOUR_MARKET[m // 12], 0.45)
        accepted = opened + np.maximum(np.round(wait), 3).astype(int)
        start = np.maximum(accepted + rng.integers(10, 39, k) + 14 * (lvl == 4), free_day + rng.integers(1, 8, k))
        next_month = month_start[min(m + 1, MONTHS - 1)]
        start = np.maximum(start, next_month + rng.integers(0, 5, k))  # the position is free from the month after the last day
        fill = np.searchsorted(month_start, start, side="right") - 1
        slot_fill[slots], slot_start_day[slots] = np.where(start >= month_start[-1] + month_days[-1], MONTHS + 1, fill), start
        slot_req[slots] = len(req["slot"]) + np.arange(k)
        src = rng.choice(len(SOURCES), k, p=SOURCE_SHARE)
        days_open = accepted - opened
        for name, values in (("slot", slots), ("dept", d), ("level", lvl), ("site", slot_site[slots]), ("opened", opened), ("accepted", accepted), ("start", start), ("source", src),
                             ("advertising", np.where(np.isin(src, [0, 2, 4]), rng.lognormal(np.log(620), 0.6, k), rng.lognormal(np.log(120), 0.5, k))),
                             ("agency_fee", np.where(src == 3, rng.uniform(0.18, 0.24, k), 0.0)), ("referral_bonus", (src == 1).astype(float)),  # turned into money on the first day
                             ("recruiter_cost", (11 + 0.32 * days_open + rng.normal(0, 3, k)).clip(4) * 68.0), ("screening", rng.uniform(220, 560, k) + 2200 * (lvl == 4) * (rng.random(k) < 0.25)),
                             ("reason", [reason] * k), ("hired", [-1] * k)):  # fmt: skip
            req[name].extend(np.asarray(values).tolist())

    # ------------------------------------------------------------------------------------------- month by month
    for m in range(MONTHS):
        y, mo = year_of[m], month_of[m]
        exporting = m >= EXPORT_FROM
        # 1. the people whose first day falls in this month take their positions
        due = np.flatnonzero((slot_emp < 0) & (slot_fill >= 0) & (slot_fill <= m))
        if len(due):
            late = slot_start_day[due] < month_start[m]  # the previous person was still working out their notice
            slot_start_day[due] = np.where(late, month_start[m] + rng.integers(0, 6, len(due)), slot_start_day[due])
            new = hire(due, m, slot_start_day[due])
            for r_, id_, day_ in zip(slot_req[due], new, slot_start_day[due]):
                if r_ >= 0:
                    req["hired"][r_], req["start"][r_], req["level"][r_] = int(id_), int(day_), int(e["level"][id_])
                    e["source"][id_] = req["source"][r_]
                    req["agency_fee"][r_] *= float(e["salary"][id_])
                    req["referral_bonus"][r_] *= 3000.0 if e["level"][id_] >= 3 else 1500.0
            slot_fill[due], slot_req[due] = -1, -1
        for t_ in np.flatnonzero((team_kind == 1) & (rng.random(T) < 0.01)):  # a director changes about once in eight years
            team_q[t_], team_lenient[t_], team_since[t_] = rng.normal(), rng.normal(), m
            director[t_] += T
        ids = slot_emp[slot_emp >= 0]
        d = e["dept"][ids]
        tenure = m - e["hire_m"][ids]

        # 2. the yearly cycle
        if mo == 3:  # performance review: what the manager writes, which is the person's work seen through the manager's habits
            rated = tenure >= 6
            score = 3.15 + 0.70 * e["p"][ids] + 0.30 * team_lenient[e["team"][ids]] + rng.normal(0, 0.55, len(ids))
            e["prev_rating"][ids] = np.where(rated, e["rating"][ids], e["prev_rating"][ids])
            e["rating"][ids] = np.where(rated, np.clip(np.round(score), 1, 5), 0)
            if exporting:
                review_rows.append((m, ids[rated], e["rating"][ids][rated]))
        if mo == 4:  # merit increase, the pay floor every other year, and promotions
            rating = e["rating"][ids]
            pct = np.where(rating > 0, MERIT[y - FIRST_YEAR] + 0.008 * (rating - 3) + rng.normal(0, 0.004, len(ids)), MERIT[y - FIRST_YEAR] * 0.5).clip(0)
            e["salary"][ids] *= 1 + pct
            e["raise_pct"][ids] = pct
            ratio, mid = pay_position(ids, m)
            if y % 2 == 0:
                low = ratio < 0.84
                e["raise_pct"][ids[low]] = (1 + pct[low]) * (0.86 * mid[low] / e["salary"][ids[low]]) - 1
                e["salary"][ids[low]] = 0.86 * mid[low]
            in_level = m - e["promo_m"][ids]
            lvl = e["level"][ids]
            chance = 1 / (1 + np.exp(-(-3.3 + 0.95 * e["p"][ids] + 0.05 * np.minimum(in_level, 48) - 0.9 * (lvl == 2))))
            up = (lvl < 3) & (in_level >= 12) & ~e["leaving"][ids] & (rng.random(len(ids)) < chance)
            who = ids[up]
            e["level"][who] += 1
            _, mid_new = pay_position(who, m)
            new_pay = np.maximum(e["salary"][who] * 1.08, 0.92 * mid_new)
            e["raise_pct"][who] = (1 + e["raise_pct"][who]) * new_pay / e["salary"][who] - 1
            e["salary"][who], e["promo_m"][who] = new_pay, m
            e["npromo"][who] += 1
            promos.append((np.full(len(who), month_start[m] + 0), who, e["level"][who]))

        # 3. what pushes each person this month
        vacant = np.bincount(slot_team[slot_emp < 0], minlength=T) / np.maximum(team_slots, 1)
        busy = np.where(np.isin(mo, [11, 12, 1]), 3.0, 0.0) * (d == 0) + np.where(np.isin(mo, [6, 7, 8]), 2.0, 0.0) * (d == 2)
        overtime = np.where(HOURLY[d], np.clip(5 + 16 * vacant[e["team"][ids]] + busy + 2.5 * e["load"][ids] + rng.normal(0, 2.5, len(ids)), 0, 45), np.nan)
        lp = pressure(ids, m, overtime)
        present = tenure > 0  # in last month's headcount file
        choosable = present & ~e["leaving"][ids]

        if mo in (1, 7) and exporting:  # talent review, closed the week before: the manager marks who they think may leave
            z = (lp - lp.mean()) / lp.std()
            mark = rng.random(len(ids)) < 1 / (1 + np.exp(-(-3.1 + 1.9 * e["looking"][ids] + 0.9 * z - 0.85 * e["female"][ids])))  # managers underestimate that a woman may leave
            e["flag"][ids] = mark & present
            talent_rows.append((m, ids[present], e["flag"][ids][present]))
        if mo in (1, 7) and y in SNAPSHOT_YEARS:  # the truth on each date the notebook makes a prediction
            who = ids[choosable]
            lp_w = lp[choosable]
            path = np.column_stack([chance_of_looking(who, m, lp_w, at=m + k) for k in range(HORIZON)])
            ratio, mid = pay_position(who, m)
            s_w = stalled(who, m) * (e["level"][who] < 3)
            plan = conversation_plan(ratio, s_w, mid)
            base = six_month_risk(e["looking"][who], path)
            eased = path * (plan["slow"] * np.exp(pay_pressure(plan["new position"], e["p"][who]) - pay_pressure(ratio, e["p"][who])))[:, None]
            a0 = e["looking"][who].astype(float)
            talked = six_month_risk(np.zeros(len(who), bool), eased) * (1 - a0 * (1 - plan["stop"])) + six_month_risk(np.ones(len(who), bool), eased) * a0 * (1 - plan["stop"])
            snapshots[m] = pd.DataFrame({"employee_id": who, "true_risk": base, "risk_if_talked": talked, "looking": e["looking"][who], "pay_position": ratio, "stalled": s_w,
                                         "manager_quality": team_q[e["team"][who]], "frailty": e["u"][who], "pay_corrected": plan["pay corrected"], "development_plan": plan["development plan"],
                                         "pay_cost": plan["pay cost"], "cost": plan["cost"], "pressure": lp_w, "performance": e["p"][who], "market_pay": mid,
                                         **{f"chance_{k + 1}": path[:, k] for k in range(HORIZON)}})  # fmt: skip
        if (y, mo) == PILOT[:2]:  # the pilot: half of the people HR already worries about get a stay conversation
            pick = choosable & np.isin(d, [DEPARTMENTS.index(x) for x in PILOT[2]]) & (tenure >= PILOT[3]) & (tenure <= PILOT[4]) & (e["level"][ids] < 4)
            arm = rng.random(len(ids)) < 0.5
            who = ids[pick & arm]
            ratio, mid = pay_position(who, m)
            plan = conversation_plan(ratio, stalled(who, m) * (e["level"][who] < 3), mid)
            e["looking"][who] &= rng.random(len(who)) >= plan["stop"]
            e["salary"][who] += plan["pay cost"]
            e["slow"][who], e["slow_until"][who] = plan["slow"], m + HORIZON
            pilot_rows.append(pd.DataFrame({"employee_id": ids[pick], "arm": np.where(arm[pick], "Conversation", "Control")}))
            pilot_cost = pd.DataFrame({"employee_id": who, "pay_cost": plan["pay cost"], "cost": plan["cost"], "pay_corrected": plan["pay corrected"]})
            lp = pressure(ids, m, overtime)
        for wave, (py, pm) in enumerate(PROGRAMME["enrol"]):  # the wellbeing programme: two intakes, each measured before and four months later
            if (y, mo) == (py, pm):
                before = pulse(ids, m, overtime)
                age = FIRST_YEAR + m / 12 - e["birth"][ids]
                join = choosable & (e["programme_m"][ids] < 0) & (rng.random(len(ids)) < 1 / (1 + np.exp(-(-3.05 - 0.45 * (before - 6.4) + 0.5 * e["female"][ids] + 0.02 * (age - 35) + 0.03 * (np.nan_to_num(overtime, nan=6.0) - 6)))))
                panel = choosable & ~join & (e["programme_m"][ids] < 0) & (rng.random(len(ids)) < 0.26)
                e["programme_m"][ids[join]] = m
                programme_log.append({"wave": wave + 1, "m": m, "ids": np.concatenate([ids[join], ids[panel]]), "participant": np.concatenate([np.ones(join.sum(), bool), np.zeros(panel.sum(), bool)]),
                                      "before": np.concatenate([before[join], before[panel]])})  # fmt: skip
            if (y, mo) == (py + (pm + PROGRAMME["after months"] - 1) // 12, (pm + PROGRAMME["after months"] - 1) % 12 + 1):
                log = programme_log[wave]
                still = np.isin(log["ids"], ids)
                pos = {v: i for i, v in enumerate(ids)}
                where_ = np.array([pos.get(v, 0) for v in log["ids"]])
                after = pulse(ids[where_], m, overtime[where_], drift=PROGRAMME["second wave drift"])
                feel = engagement(ids[where_], m, overtime[where_])
                answered = still & (rng.random(len(still)) < np.where(log["participant"], 1 / (1 + np.exp(-(1.9 + 0.5 * (feel - 3.5)))), 0.85))
                pulse_rows.append(pd.DataFrame({"employee_id": log["ids"], "intake": log["wave"], "group": np.where(log["participant"], "Programme", "Comparison"), "satisfaction_before": log["before"],
                                                "satisfaction_after": np.where(answered, after, np.nan)}))  # fmt: skip
        if mo == 10 and exporting:  # the engagement survey: answered by person, reported by team, hidden under five answers
            feel = engagement(ids, m, overtime)
            item = np.clip(np.round(2.3 * feel - 0.4 + rng.normal(0, 1.3, len(ids))), 0, 10)
            score = np.clip(feel + rng.normal(0, 0.45, len(ids)), 1, 5)
            answered = rng.random(len(ids)) < 1 / (1 + np.exp(-(1.4 + 0.9 * (feel - 3.55) - 0.8 * e["looking"][ids] - 0.25 * HOURLY[d])))
            t = e["team"][ids]
            n_inv, n_ans = np.bincount(t, minlength=T), np.bincount(t[answered], minlength=T)
            survey_rows.append(pd.DataFrame({"year": y, "team_id": np.arange(T), "invited": n_inv, "responses": n_ans,
                                             "engagement": np.bincount(t[answered], score[answered], T) / np.maximum(n_ans, 1),
                                             "promoters": np.bincount(t[answered & (item >= 9)], minlength=T), "detractors": np.bincount(t[answered & (item <= 6)], minlength=T)}))  # fmt: skip
            truth_enps[int(y)] = {"everyone": float(100 * ((item >= 9).mean() - (item <= 6).mean())), "answered": float(100 * ((item[answered] >= 9).mean() - (item[answered] <= 6).mean())),
                                  "response rate": float(answered.mean())}  # fmt: skip

        # 4. looking, resigning, and the other ways of leaving
        chance = chance_of_looking(ids, m, lp) * np.where(e["slow_until"][ids] > m, e["slow"][ids], 1.0)
        looking = e["looking"][ids] & choosable
        r1, r2, r3 = rng.random(len(ids)), rng.random(len(ids)), rng.random(len(ids))
        resign = looking & (r1 < RESIGN)
        e["looking"][ids] = (looking & ~resign & (r2 >= GIVE_UP)) | (choosable & ~looking & (r3 < chance))
        age = FIRST_YEAR + m / 12 - e["birth"][ids]
        weak = e["p"][ids] < -1.0
        fired = choosable & ~resign & (rng.random(len(ids)) < DISMISSAL[d] * np.where(weak, 3.5, 0.75) * np.where(tenure < 6, 1.8, 1.0))
        retire = choosable & ~resign & ~fired & (rng.random(len(ids)) < np.select([age >= 67, age >= 64, age >= 60], [0.06, 0.025, 0.009], 0.0))
        laid_off = np.zeros(len(ids), bool)
        if (y, mo) == LAYOFF[:2]:
            in_scope = choosable & ~resign & ~fired & ~retire & np.isin(d, [DEPARTMENTS.index(x) for x in LAYOFF[2]])
            laid_off = in_scope & (rng.random(len(ids)) < LAYOFF[3] * np.where(e["rating"][ids] <= 2, 2.6, 0.8))
            layoff_until[[DEPARTMENTS.index(x) for x in LAYOFF[2]]] = m + 8
        day = month_start[m] + (rng.random(len(ids)) * month_days[m]).astype(int)
        mgr = e["level"][ids] == 4
        for mask, kind, notice in ((resign, 1, np.where(mgr, 30, 14)), (fired, 2, 0), (laid_off, 3, 0), (retire, 4, 60)):
            who = ids[mask]
            if len(who) == 0:
                continue
            notice_day = day[mask]
            last = notice_day + (notice[mask] if isinstance(notice, np.ndarray) else notice)
            e["term_type"][who], e["notice_day"][who], e["term_day"][who] = kind, notice_day, last
            e["notice_m"][who], e["leaving"][who], e["looking"][who] = m, True, False
            e["exit_m"][who] = np.where(last >= month_start[-1] + month_days[-1], MONTHS + 1, np.searchsorted(month_start, last, side="right") - 1)
            slots = e["slot"][who]
            reason = "Replacement"
            if kind == 3:
                open_requisition(slots, m, last, last, "Reopened after restructuring", freeze=365 + int(rng.integers(0, 90)))
            else:
                open_requisition(slots, m, notice_day + rng.integers(2, 16, len(who)) + (15 if kind == 2 else 0), last, reason)
            if kind == 1:
                np.add.at(team_exits[:, m % 6], e["team"][who], 1)

        # 5. the month as the systems record it
        searching = e["looking"][ids] | (e["leaving"][ids] & (e["term_type"][ids] == 1))
        on_leave = rng.poisson(1.2 * LEAVE_SEASON[mo - 1] * e["fte"][ids] * np.where(searching, 1.5, 1.0))  # booked days off: interviews happen on them
        absent = rng.poisson(np.where(HOURLY[d], 0.40, 0.21) * np.exp(e["absent"][ids]) * np.where(searching, 2.2, 1.0)
                             * (1 + 0.012 * (np.nan_to_num(overtime, nan=6.0) - 6)) * np.where(np.isin(mo, [12, 1, 2]), 1.25, 1.0)
                             * np.where((m - e["programme_m"][ids] >= 1) & (m - e["programme_m"][ids] < 13), PROGRAMME["absences"], 1.0) * e["fte"][ids])  # fmt: skip
        gone = e["leaving"][ids] & (e["exit_m"][ids] <= m)
        if exporting:
            stay = ~gone
            t = e["team"][ids][stay]
            boss = np.where(team_kind[t] == 1, director[t], team_manager[t])
            monthly_rows.append(np.column_stack([np.full(stay.sum(), m), ids[stay], t, boss, e["level"][ids][stay], np.round(e["salary"][ids][stay]), e["fte"][ids][stay] * 100,
                                                 np.round(np.nan_to_num(overtime[stay], nan=-1) * 10), np.minimum(absent[stay], 21), e["looking"][ids][stay], np.minimum(on_leave[stay], 21)]).astype(np.int32))  # fmt: skip
        out = ids[gone]
        slots = e["slot"][out]
        slot_emp[slots] = -1
        lead = slot_leads[slots]
        lead = lead[lead >= 0]
        team_q[lead], team_manager[lead], team_since[lead] = -0.6, -1, m  # a team without a manager
        team_exits[:, (m + 1) % 6] = 0

    # ------------------------------------------------------------------------------------------------ the exports
    return _export(rng, e, n_emp, market, month_start, monthly_rows, review_rows, talent_rows, survey_rows, snapshots, pulse_rows, pilot_rows, pilot_cost, req, promos,
                   {"team_dept": team_dept, "team_site": team_site, "team_kind": team_kind, "team_slots": team_slots, "enps": truth_enps})  # fmt: skip


def _export(rng, e, n, market, month_start, monthly_rows, review_rows, talent_rows, survey_rows, snapshots, pulse_rows, pilot_rows, pilot_cost, req, promos, team) -> World:  # noqa: PLR0913, PLR0915
    """Write what the HR systems would export on 31 December 2026, flaws included, and keep the truth apart."""
    as_date = lambda days: np.datetime64("1970-01-01") + np.asarray(days).astype("timedelta64[D]")  # noqa: E731
    number = lambda idx: 100_000 + np.asarray(idx)  # noqa: E731  employee numbers as the payroll prints them
    export_day = int(np.datetime64(EXPORT_DATE).astype("datetime64[D]").astype(int))
    first_day = month_start[EXPORT_FROM]
    e = {k: v[:n] for k, v in e.items()}
    left = e["term_type"] > 0
    keep = np.flatnonzero((e["hire_day"] <= export_day) & (~left | (e["term_day"] >= first_day)))
    k = len(keep)
    kind = e["term_type"][keep]
    term_day, notice_day = e["term_day"][keep], e["notice_day"][keep]
    gone = (kind > 0) & (term_day <= export_day)
    labels = {1: (["Resignation", "RESIGNED", "Voluntary - other employment", "Vol - personal reasons", "resignation "], [0.46, 0.10, 0.26, 0.14, 0.04]),
              2: (["Involuntary - performance", "Dismissal", "End of probation", "Involuntary - attendance"], [0.45, 0.25, 0.20, 0.10]),
              3: (["Position eliminated", "Layoff"], [0.70, 0.30]), 4: (["Retirement", "RETIRED"], [0.85, 0.15])}  # fmt: skip
    reason = np.full(k, None, dtype=object)
    for code, (names, share) in labels.items():
        mask = kind == code
        reason[mask] = rng.choice(names, mask.sum(), p=share)
    no_reason = (kind > 0) & (rng.random(k) < 0.02)  # the form was closed without a reason
    reason[no_reason] = None
    interview = (kind == 1) & gone & (rng.random(k) < 0.62)
    employees = pd.DataFrame({
        "employee_id": number(keep), "hire_date": as_date(e["hire_day"][keep]), "birth_year": np.floor(e["birth"][keep]).astype(int), "gender": np.where(e["female"][keep], "F", "M"),
        "department": np.array(DEPARTMENTS)[e["dept"][keep]], "site": np.array(SITES)[e["site"][keep]], "team_id": e["team"][keep], "work_mode": np.array(WORK_MODES)[e["mode"][keep]],
        "contract_hours": np.where(e["fte"][keep] < 1, "Part time", "Full time"), "hire_source": np.array(SOURCES)[e["source"][keep]], "commute_km": np.round(e["commute"][keep], 1),
        "termination_date": np.where(kind > 0, as_date(term_day), np.datetime64("NaT")), "resignation_notice_date": np.where(np.isin(kind, [1, 4]), as_date(notice_day), np.datetime64("NaT")),
        "termination_reason": reason,
        # four columns that are filled in after somebody leaves: a model must never see them
        "status": np.where(gone, "Terminated", "Active"), "exit_interview_date": np.where(interview, as_date(term_day - rng.integers(0, 6, k)), np.datetime64("NaT")),
        "rehire_eligible": np.where(gone, np.where((kind == 2) | (rng.random(k) < 0.06), "No", "Yes"), None), "last_login_date": as_date(np.where(gone, term_day, export_day - rng.integers(0, 4, k))),
    })  # fmt: skip
    people = pd.DataFrame({"employee_id": number(keep), "leave_type": np.array(["", "Resignation", "Dismissal", "Layoff", "Retirement"])[kind], "hire_date": as_date(e["hire_day"][keep]),
                           "birth_year": np.floor(e["birth"][keep]).astype(int), "performance": e["p"][keep], "frailty": e["u"][keep], "reason_missing": no_reason})  # fmt: skip
    # the flaws of a real master file
    flaws = {}
    bad_birth = rng.choice(k, 45, replace=False)
    employees.loc[bad_birth, "birth_year"] = 1900  # the default the old system wrote when the date was not typed
    bad_hire = rng.choice(np.flatnonzero(gone), 60, replace=False)
    employees.loc[bad_hire, "hire_date"] = employees.loc[bad_hire, "termination_date"] + pd.to_timedelta(rng.integers(5, 400, 60), unit="D")  # a rehire form typed over the old record
    lost = (employees["work_mode"] != "Remote") & (rng.random(k) < 0.06)
    employees.loc[lost, "commute_km"] = np.nan  # no address on file: missing completely at random
    twice = rng.choice(k, int(0.008 * k), replace=False)
    flaws.update({"birth year 1900": len(bad_birth), "hired after leaving": len(bad_hire), "commute missing (not remote)": int(lost.sum()), "rows exported twice": len(twice),
                  "leavers without a reason": int(no_reason.sum()), "bad_birth": number(keep[bad_birth]), "bad_hire": number(keep[bad_hire])})  # fmt: skip
    employees = pd.concat([employees, employees.iloc[twice]], ignore_index=True).sample(frac=1, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)

    rows = np.concatenate(monthly_rows)
    boss = rows[:, 3].astype(float)
    boss = np.where(boss < 0, np.nan, np.where(boss >= 900_000, boss, boss + 100_000))
    month_end = as_date(np.append(month_start[1:], month_start[-1] + 31) - 1)
    monthly = pd.DataFrame({"month": month_end[rows[:, 0]], "employee_id": number(rows[:, 1]), "team_id": rows[:, 2], "manager_id": boss, "level": pd.Categorical.from_codes(rows[:, 4] - 1, LEVELS),
                            "base_salary": rows[:, 5].astype(float), "fte": rows[:, 6] / 100, "overtime_hours": np.where(rows[:, 7] < 0, np.nan, rows[:, 7] / 10), "absence_days": rows[:, 8], "leave_days": rows[:, 10]})  # fmt: skip
    looking = rows[:, 9].astype(bool)
    slip = rng.choice(len(monthly), 300, replace=False)  # salaries typed per month instead of per year, or with one zero too many
    monthly.loc[slip[:180], "base_salary"] = np.round(monthly.loc[slip[:180], "base_salary"] / 12)
    monthly.loc[slip[180:], "base_salary"] *= 10
    flaws.update({"salaries typed per month": 180, "salaries with a zero too many": 120, "salary_slips": slip})

    year_of = lambda m: FIRST_YEAR + np.asarray(m) // 12  # noqa: E731
    reviews = pd.concat([pd.DataFrame({"year": year_of(m), "employee_id": number(i), "rating": r}) for m, i, r in review_rows], ignore_index=True)
    field = reviews["employee_id"].map(dict(zip(number(keep), e["dept"][keep]))).eq(DEPARTMENTS.index("Field Services")).to_numpy()
    skipped = field & (rng.random(len(reviews)) < 0.12)  # in Field Services one form in eight is never filed: missing at random given the department
    reviews = reviews[~skipped].reset_index(drop=True)
    flaws["reviews never filed (Field Services)"] = int(skipped.sum())
    talent = pd.concat([pd.DataFrame({"review_date": as_date(month_start[m] - 1), "employee_id": number(i), "flight_risk_flag": f}) for m, i, f in talent_rows], ignore_index=True)
    survey = pd.concat(survey_rows, ignore_index=True)
    survey = survey[survey["invited"] > 0].reset_index(drop=True)
    by_dept = survey.assign(department=np.array(DEPARTMENTS)[team["team_dept"][survey["team_id"]]], points=survey["engagement"] * survey["responses"])
    survey_totals = by_dept.groupby(["year", "department"], as_index=False)[["invited", "responses", "promoters", "detractors", "points"]].sum()
    survey_totals["engagement"] = (survey_totals.pop("points") / survey_totals["responses"]).round(3)
    hidden = survey["responses"] < 5  # the survey supplier never shows a group of fewer than five answers
    survey["true_engagement"] = survey["engagement"]
    survey.loc[hidden, ["engagement", "promoters", "detractors"]] = np.nan
    survey_truth = survey[["year", "team_id", "true_engagement"]].copy()
    survey = survey.drop(columns="true_engagement")

    r = pd.DataFrame(req)
    r = r[r["opened"] >= first_day].reset_index(drop=True)
    filled = r["hired"] >= 0
    requisitions = pd.DataFrame({
        "requisition_id": 500_000 + np.arange(len(r)), "department": np.array(DEPARTMENTS)[r["dept"]], "level": np.where(filled, np.array(LEVELS)[r["level"].to_numpy() - 1], None),
        "site": np.array(SITES)[r["site"]], "reason": r["reason"], "opened": as_date(r["opened"]), "offer_accepted": np.where(r["accepted"] <= export_day, as_date(r["accepted"]), np.datetime64("NaT")),
        "start_date": np.where(filled, as_date(r["start"]), np.datetime64("NaT")), "source": np.where(r["accepted"] <= export_day, np.array(SOURCES)[r["source"]], None),
        "advertising": np.round(r["advertising"], 2), "agency_fee": np.where(filled, np.round(r["agency_fee"], 2), np.nan), "referral_bonus": np.where(filled, r["referral_bonus"], np.nan),
        "recruiter_cost": np.round(r["recruiter_cost"], 2), "screening": np.round(r["screening"], 2), "hired_employee_id": np.where(filled, number(r["hired"]), np.nan),
    })  # fmt: skip
    promotions = pd.concat([pd.DataFrame({"date": as_date(dd), "employee_id": number(i), "to_level": np.array(LEVELS)[lv - 1]}) for dd, i, lv in promos], ignore_index=True)
    promotions = promotions[promotions["employee_id"].isin(set(number(keep)))].reset_index(drop=True)
    pulse = pd.concat(pulse_rows, ignore_index=True)
    pulse["employee_id"] = number(pulse["employee_id"])
    pilot = pd.concat(pilot_rows, ignore_index=True)
    pilot["employee_id"] = number(pilot["employee_id"])
    pilot_cost = pilot_cost.assign(employee_id=number(pilot_cost["employee_id"]))
    pilot = pilot.merge(pilot_cost, on="employee_id", how="left")
    years = np.arange(EXPORT_YEAR, LAST_YEAR + 1)
    grid = pd.MultiIndex.from_product([years, range(len(DEPARTMENTS)), range(len(LEVELS)), range(len(SITES))], names=["year", "d", "l", "s"]).to_frame(index=False)
    bands = pd.DataFrame({"pay_year": grid["year"], "department": np.array(DEPARTMENTS)[grid["d"]], "level": np.array(LEVELS)[grid["l"]], "site": np.array(SITES)[grid["s"]],
                          "market_pay": np.round(market[grid["year"] - FIRST_YEAR, grid["d"]] * LEVEL_PAY[grid["l"]] * SITE_PAY[grid["s"]], -1)})  # fmt: skip
    teams = pd.DataFrame({"team_id": np.arange(len(team["team_dept"])), "department": np.array(DEPARTMENTS)[team["team_dept"]], "site": np.array(SITES)[team["team_site"]],
                          "kind": np.where(team["team_kind"] == 1, "Leadership team", "Team"), "positions": team["team_slots"]})  # fmt: skip
    truth = {
        "snapshots": {str(as_date(month_start[m])): s.assign(employee_id=number(s["employee_id"])) for m, s in snapshots.items()},
        "people": people, "looking": looking, "survey": survey_truth, "enps": team["enps"], "flaws": flaws, "effects": EFFECTS, "conversation": CONVERSATION, "programme": PROGRAMME,
        "changed department": "Internal Audit", "pilot cost": pilot_cost,
    }  # fmt: skip
    return World(employees, monthly, reviews, promotions, talent, survey, survey_totals, requisitions, pulse, pilot, bands, teams, truth)
