"""A company that sells invoicing software to small businesses: an upgrade campaign and a sales pipeline.

Everything here is invented. The generator first decides what only it can know, and then produces what a marketing
and a sales team really have.

Part one is a campaign. 200,000 accounts on the Starter plan are offered the Pro plan: three e-mails, one call and
the first month of Pro at the Starter price. For every account the generator fixes two probabilities: of upgrading in
the next 45 days if left alone, and if contacted. Their difference is the true effect of the campaign on that
account, and it is not the same for everybody: some accounts upgrade anyway, some only when asked, some never, and
a few are put off by the call. The campaign is assigned at random inside each lifecycle segment, with a different
share of accounts held out in each one. The export the team works with has the flaws of a real CRM file.

Part two is the pipeline of the sales-assisted plan (Business): 30,000 leads over two years with the date of every
stage they reached, the marketing spend that brought them, and the truth behind them: the chance of winning each
lead if it is called quickly and if it is called late.

Because every outcome is drawn from the truth, every method in the notebook can be scored against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEED = 20270409
N_ACCOUNTS, N_LEADS = 200_000, 30_000

# ------------------------------------------------------------------------------------------------------ the campaign
WINDOW_DAYS = 45  # an upgrade counts if it happens within 45 days of the first e-mail
STARTER_FEE, PRO_FEE = 29.0, 79.0  # monthly price of each plan
EXTRA_REVENUE = 12 * (PRO_FEE - STARTER_FEE)  # what an upgrade adds in its first year at full price: $600
COST_TO_SERVE = 0.20  # share of that revenue spent on serving the Pro features (payments, support)
OFFER_MONTHS = 1  # the campaign offers the first month of Pro at the Starter price
DISCOUNT = OFFER_MONTHS * (PRO_FEE - STARTER_FEE)  # $50 less revenue from every upgrade made with the offer
CONTACT_COST = 6.0  # per account contacted: three e-mails and one call attempt by the customer success team

SEGMENTS = ["Onboarding", "Expanding", "Steady", "Cooling", "Dormant"]  # lifecycle stage the CRM assigns by rule
TREATED_SHARE = {"Onboarding": 0.50, "Expanding": 0.70, "Steady": 0.50, "Cooling": 0.60, "Dormant": 0.30}  # the design
INDUSTRIES = ["Professional services", "Retail", "Construction", "Manufacturing", "Health practices", "Nonprofit", "Technology", "Logistics"]
INDUSTRY_SHARE = [0.24, 0.18, 0.13, 0.09, 0.11, 0.07, 0.10, 0.08]
PLAN_LIMIT = 100  # invoices a month included in Starter; accounts can go over it for a fee
FEATURES = 12  # product features an account can use

# what only the generator knows about the campaign
BASE = -5.20  # log-odds of upgrading alone for an account with no pressure to do it
OVER_LIMIT = 5.0  # how fast the pressure grows as the account fills its plan
FRUSTRATED_TICKETS = 3  # with this many support tickets in 90 days, a sales call backfires
FATIGUE_CONTACTS = 5  # with this many campaign contacts in 90 days, another one is ignored or resented

# ------------------------------------------------------------------------------------------------------ the pipeline
FIRST_DAY = "2025-01-01"
MONTHS = 24  # leads created from January 2025 to December 2026
AS_OF = "2027-01-01"  # the day the CRM was exported: later stages have not happened yet
SEAT_PRICE = 38.0  # Business plan, per seat and month
CHANNELS = ["Organic search", "Paid search", "Paid social", "Content download", "Webinar", "Partner referral", "Outbound", "Events"]
CHANNEL_SHARE = [0.22, 0.18, 0.14, 0.12, 0.10, 0.07, 0.11, 0.06]
COST_PER_LEAD = [16.0, 92.0, 58.0, 34.0, 71.0, 118.0, 135.0, 240.0]  # what marketing pays per lead, on average
CHANNEL_QUALITY = [0.25, 0.15, -0.75, -0.55, 0.00, 0.80, -0.25, -0.10]  # how good the leads of each channel are
JOB_LEVELS = ["Owner or executive", "Director", "Manager", "Staff", "Student or other"]
JOB_QUALITY = [0.60, 0.40, 0.00, -0.45, -2.40]
TOOLS = ["Spreadsheets", "A competitor", "Nothing yet"]
REGIONS = ["North America", "Europe", "Latin America", "Asia-Pacific"]
STAGES = ["created", "mql", "sql", "opportunity", "proposal", "closed"]
REPS = 14
REP_COST_MONTH = 9_500.0  # fully loaded cost of one sales representative
FAST_HOURS = 4.0  # a first call within four working hours counts as fast
SLOW_FACTOR = 0.60  # a lead called late is accepted by sales this much as often as the same lead called fast
FAST_SHARE = 0.40  # share of the leads the team manages to call fast
MATURITY_DAYS = 120  # after this many days almost every lead has been closed, one way or the other
LOST_REASONS = ["No budget", "Chose a competitor", "No decision", "Not a fit", "Stopped answering"]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class World:
    """What the teams have (accounts, leads, spend) and what only the generator knows (truth)."""

    accounts: pd.DataFrame
    leads: pd.DataFrame
    spend: pd.DataFrame
    truth: dict = field(default_factory=dict)


# ====================================================================================================== the campaign
def effect(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The truth of the campaign: (chance of upgrading if left alone, chance if contacted), for clean account rows.

    Four kinds of account come out of it. Accounts over their plan limit upgrade anyway (sure things). Accounts that
    are close to the limit, or that tried a Pro feature, or that are new and engaged, upgrade when asked
    (persuadables); the campaign only works on them if it reaches them, and it reaches those who read e-mail.
    Dormant accounts do not upgrade either way (lost causes). Accounts with several open support tickets, or
    contacted too often, upgrade less after the call than they would have alone (sleeping dogs).
    """
    fill = frame["invoices_30d"].to_numpy() / PLAN_LIMIT
    seats = frame["seats"].to_numpy()
    tried = frame["tried_pro_feature"].to_numpy()
    used = frame["features_used"].to_numpy()
    segment = frame["segment"].to_numpy()
    growing = frame["usage_trend"].to_numpy() > 1.15
    logit = (
        BASE
        + OVER_LIMIT * np.clip(fill - 0.50, 0, 0.95)
        + 0.15 * tried
        + 0.25 * np.log(seats)
        + 1.10 * growing
        + 0.05 * (used - 5)
        - 1.30 * (segment == "Dormant")
        - 0.35 * (segment == "Cooling")
    )
    alone = _sigmoid(logit)

    reach = (0.25 + 0.75 * frame["email_open_rate"].to_numpy() ** 0.6) * np.where(frame["prior_contacts_90d"].to_numpy() >= 4, 0.5, 1.0)
    below_limit = _sigmoid((1.0 - fill) / 0.05)  # 1 while the account still fits in its plan, 0 once it is over
    near_limit = np.exp(-(((fill - 0.72) / 0.16) ** 2))  # a bump for accounts that are filling the plan
    want = (
        0.004
        + 0.155 * tried * below_limit
        + 0.115 * near_limit
        + 0.120 * ((segment == "Onboarding") & (used >= 5))
        + 0.035 * (seats >= 4) * below_limit
    )
    want = want * np.where(segment == "Dormant", 0.12, 1.0) * np.where(growing, 0.45, 1.0)  # growing accounts are already on their way
    lift = reach * want
    frustrated = frame["support_tickets_90d"].to_numpy() >= FRUSTRATED_TICKETS
    tired = frame["prior_contacts_90d"].to_numpy() >= FATIGUE_CONTACTS
    lift = np.where(frustrated, -0.45 * alone - 0.004, lift)
    lift = np.where(tired & ~frustrated, 0.25 * lift - 0.20 * alone, lift)
    contacted = np.clip(alone + lift, 0.0005, 0.98)
    return alone, contacted


def _accounts(rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    n = N_ACCOUNTS
    engaged = rng.normal(0, 1, n)  # how much the account lives in the product; never exported
    employees = np.clip(np.round(np.exp(rng.normal(2.2, 0.95, n))), 1, 400)
    seats = np.clip(1 + rng.poisson(0.38 * employees**0.62), 1, 40)
    tenure = np.clip(rng.gamma(1.2, 15.0, n), 0.2, 96.0).round(1)
    invoices = np.round(PLAN_LIMIT * np.clip(np.exp(-1.36 + 0.50 * engaged + 0.22 * np.log(employees) + rng.normal(0, 0.38, n)), 0, 4.0))
    trend = np.exp(rng.normal(0.02 + 0.07 * engaged, 0.22, n)).round(2)
    idle = np.clip(np.round(rng.exponential(8.0 * np.exp(-0.90 * engaged))), 0, 150)  # days since the last login
    used = rng.binomial(FEATURES, _sigmoid(-0.45 + 0.80 * engaged))
    tried = rng.binomial(1, _sigmoid(-1.75 + 0.60 * engaged + 0.55 * (used >= 7)))
    reads = rng.random(n) < 0.80  # one in five accounts never opens a marketing e-mail
    open_rate = np.where(reads, rng.beta(1.6, 2.4, n), 0.0).round(2)
    prior = np.clip(rng.poisson(1.5, n), 0, 9)
    upset = rng.random(n) < 0.055  # a bad stretch with the product: several support tickets
    tickets = rng.poisson(np.where(upset, 3.6, 0.45 * np.exp(0.25 * engaged)))
    nps = np.clip(np.round(rng.normal(7.6 + 0.45 * engaged - 2.6 * upset, 1.9, n)), 0, 10)
    answered = rng.random(n) < _sigmoid(-0.75 + 0.55 * engaged)  # only some accounts answer the survey
    annual = rng.binomial(1, 0.34, n)
    industry = rng.choice(INDUSTRIES, n, p=INDUSTRY_SHARE)

    segment = np.select(
        [tenure < 3, idle > 30, trend < 0.80, (trend > 1.15) & (invoices > 0.45 * PLAN_LIMIT)],
        ["Onboarding", "Dormant", "Cooling", "Expanding"],
        default="Steady",
    )
    frame = pd.DataFrame(
        {
            "account_id": 100_000 + rng.permutation(n),
            "segment": segment,
            "industry": industry,
            "employees": employees,
            "seats": seats,
            "tenure_months": tenure,
            "billing": np.where(annual == 1, "Annual", "Monthly"),
            "invoices_30d": invoices,
            "usage_trend": trend,
            "days_since_login": idle,
            "features_used": used,
            "tried_pro_feature": tried,
            "email_open_rate": open_rate,
            "prior_contacts_90d": prior,
            "support_tickets_90d": tickets,
            "nps_last": np.where(answered, nps, np.nan),
        }
    )
    alone, contacted = effect(frame)

    # the experiment: inside each segment, a random set of accounts of the planned size gets the campaign
    treated = np.zeros(n, dtype=int)
    for name in SEGMENTS:
        members = np.flatnonzero(segment == name)
        chosen = rng.permutation(members)[: int(round(TREATED_SHARE[name] * len(members)))]
        treated[chosen] = 1
    luck = rng.random(n)  # one draw per account decides both worlds, so the truth of each account is consistent
    upgraded = (luck < np.where(treated == 1, contacted, alone)).astype(int)
    frame["group"] = np.where(treated == 1, "Campaign", "Control")
    frame["upgraded"] = upgraded
    frame["upgrade_day"] = np.where(upgraded == 1, np.clip(np.round(rng.gamma(2.2, 7.5, n)), 1, WINDOW_DAYS), np.nan)

    # columns the CRM filled in AFTER the campaign started: they describe what happened, not who to contact
    opened = rng.binomial(3, np.clip(0.10 + 0.85 * open_rate, 0, 1))
    connected = rng.binomial(1, np.clip(0.22 + 0.25 * open_rate + 0.10 * (engaged > 0), 0, 1))
    frame["campaign_emails_opened"] = np.where(treated == 1, opened, np.nan)
    frame["call_connected"] = np.where(treated == 1, connected, np.nan)
    frame["offer_redeemed"] = np.where(treated == 1, upgraded * rng.binomial(1, 0.93, n), np.nan)
    frame["plan_after"] = np.where(upgraded == 1, "Pro", "Starter")
    frame["logins_during_campaign"] = rng.poisson(np.clip(9.0 * np.exp(0.6 * engaged) * np.where(idle > 30, 0.15, 1.0), 0.05, 60) * (1 + 0.9 * upgraded))

    truth = {
        "account_id": frame["account_id"].to_numpy().copy(),
        "alone": alone,
        "contacted": contacted,
        "effect": contacted - alone,
        "treated": treated.copy(),
        "segment": segment.copy(),
        "engaged": engaged,
    }

    # the flaws of a CRM export
    frame.loc[rng.random(n) < 0.07, "employees"] = np.nan
    frame.loc[rng.random(n) < 0.04, "industry"] = None
    wrong_clock = rng.choice(n, 320, replace=False)
    frame.loc[wrong_clock, "tenure_months"] = -frame.loc[wrong_clock, "tenure_months"]  # sign-up date after the export date
    merged = frame.iloc[rng.choice(n, 1_400, replace=False)].copy()  # accounts exported twice after a CRM merge
    frame = pd.concat([frame, merged], ignore_index=True).sample(frac=1.0, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
    return frame, truth


# ====================================================================================================== the pipeline
def quality(frame: pd.DataFrame) -> np.ndarray:
    """The truth of the pipeline: how good a lead is, from what is known the day it is created (before the luck)."""
    size = frame["employees_true"].to_numpy()
    fit = -0.55 * (np.log(size / 60.0) / 1.25) ** 2  # the plan suits firms of 20 to 200 people; smaller and larger fit worse
    job = frame["job_level"].map(dict(zip(JOB_LEVELS, JOB_QUALITY))).to_numpy()
    channel = frame["channel_true"].map(dict(zip(CHANNELS, CHANNEL_QUALITY))).to_numpy()
    demo = frame["requested_demo"].to_numpy()
    decides = frame["job_level"].isin(JOB_LEVELS[:2]).to_numpy()
    return (
        fit
        + job
        + channel
        + 0.70 * (frame["email_type"].to_numpy() == "Company")
        + 0.85 * demo
        + 0.45 * demo * decides
        + 0.28 * np.minimum(frame["pricing_page_views"].to_numpy(), 4)
        + 0.05 * np.minimum(frame["pages_viewed"].to_numpy(), 20)
        + 0.55 * frame["uses_starter"].to_numpy()
        + 0.25 * (frame["current_tool"].to_numpy() == "A competitor")
        - 0.15 * (frame["current_tool"].to_numpy() == "Nothing yet")
    )


# log-odds of passing each stage for a lead of quality 0, and how much quality matters at each one
STAGE_BASE = {"mql": -0.55, "sql": -0.55, "opportunity": -0.30, "proposal": 0.00, "won": -0.80}
STAGE_SLOPE = {"mql": 0.85, "sql": 0.80, "opportunity": 0.55, "proposal": 0.40, "won": 0.45}


def stage_chances(q: np.ndarray, noise: np.ndarray) -> dict[str, np.ndarray]:
    """Chance of passing each stage, given the quality of the lead and what the CRM never sees (timing, the buyer's mood)."""
    return {s: _sigmoid(STAGE_BASE[s] + STAGE_SLOPE[s] * (q + noise)) for s in STAGE_BASE}


def _leads(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    n = N_LEADS
    first, as_of = pd.Timestamp(FIRST_DAY), pd.Timestamp(AS_OF)
    days = (as_of - first).days
    day_axis = np.arange(days)
    weekday = (first.dayofweek + day_axis) % 7
    pace = (1 + 0.55 * day_axis / days) * np.where(weekday >= 5, 0.28, 1.0)  # the pipeline grows; weekends are quiet
    day = rng.choice(day_axis, n, p=pace / pace.sum())
    hour = np.clip(rng.normal(13, 4.2, n), 0, 23.99)
    created = first + pd.to_timedelta(day, unit="D") + pd.to_timedelta(np.round(hour * 60), unit="m")

    channel = rng.choice(len(CHANNELS), n, p=CHANNEL_SHARE)
    event_days = np.array([70, 160, 300, 430, 520, 660])  # trade shows: their leads arrive in bursts
    is_event = channel == CHANNELS.index("Events")
    burst = rng.choice(event_days, n) + rng.integers(0, 4, n)
    day = np.where(is_event, burst, day)
    created = np.where(is_event, (first + pd.to_timedelta(day, unit="D") + pd.to_timedelta(np.round(hour * 60), unit="m")).to_numpy(), created.to_numpy())
    created = pd.DatetimeIndex(created).as_unit("ns")

    big = np.isin(channel, [CHANNELS.index(c) for c in ("Outbound", "Events", "Partner referral")])
    small = np.isin(channel, [CHANNELS.index(c) for c in ("Paid social", "Content download")])
    employees = np.clip(np.round(np.exp(rng.normal(3.6 + 0.55 * big - 0.75 * small, 1.15, n))), 1, 5_000)
    job_p = np.array([[0.20, 0.18, 0.32, 0.24, 0.06]] * len(CHANNELS))
    job_p[CHANNELS.index("Paid social")] = [0.10, 0.08, 0.24, 0.36, 0.22]
    job_p[CHANNELS.index("Content download")] = [0.09, 0.10, 0.28, 0.35, 0.18]
    job_p[CHANNELS.index("Outbound")] = [0.30, 0.34, 0.30, 0.06, 0.00]
    job_p[CHANNELS.index("Partner referral")] = [0.38, 0.26, 0.28, 0.08, 0.00]
    job = np.array([rng.choice(len(JOB_LEVELS), p=job_p[c]) for c in channel])
    company_mail = rng.random(n) < np.clip(0.80 - 0.33 * small + 0.12 * big - 0.45 * (job == 4), 0.03, 0.97)
    demo_p = np.array([0.30, 0.36, 0.07, 0.05, 0.12, 0.46, 0.18, 0.15])[channel]
    demo = rng.binomial(1, demo_p)
    pricing = rng.poisson(0.35 + 0.9 * demo + 0.25 * (channel == 0))
    pages = rng.negative_binomial(2, 0.28 - 0.08 * demo, n)
    starter = rng.binomial(1, np.clip(0.06 + 0.10 * (channel == 0) + 0.05 * (employees < 30), 0, 1))
    tool = rng.choice(TOOLS, n, p=[0.48, 0.34, 0.18])
    region = rng.choice(REGIONS, n, p=[0.52, 0.24, 0.14, 0.10])

    frame = pd.DataFrame(
        {
            "lead_id": 500_000 + rng.permutation(n),
            "created_at": created,
            "channel_true": np.array(CHANNELS)[channel],
            "region": region,
            "employees_true": employees,
            "job_level": np.array(JOB_LEVELS)[job],
            "email_type": np.where(company_mail, "Company", "Free webmail"),
            "requested_demo": demo,
            "pricing_page_views": pricing,
            "pages_viewed": pages,
            "uses_starter": starter,
            "current_tool": tool,
        }
    )
    q = quality(frame)
    noise = rng.normal(0, 0.85, n)
    chance = stage_chances(q, noise)

    # who gets a fast first call: the team answers in order of arrival, so it depends on the hour and the day, not on the lead
    weekday_of = created.dayofweek.to_numpy()
    office = (weekday_of < 5) & (hour >= 8) & (hour < 15)
    fast = rng.random(n) < np.where(office, 0.72, 0.10)
    touch = np.where(fast, np.clip(rng.lognormal(0.2, 0.6, n), 0.1, FAST_HOURS), rng.lognormal(3.6, 0.55, n) + FAST_HOURS)
    touch = touch + np.where(~fast & (weekday_of >= 4), 48.0, 0.0)  # leads of Friday afternoon and the weekend wait until Monday

    win_fast = chance["mql"] * chance["sql"] * chance["opportunity"] * chance["proposal"] * chance["won"]
    seats = np.clip(np.round(0.32 * employees**0.92 * np.exp(rng.normal(0, 0.35, n))), 2, 900)
    amount = np.round(12 * SEAT_PRICE * seats * np.exp(rng.normal(-0.06, 0.12, n)), -1)  # first-year contract value if won

    luck = rng.random((n, 5))
    passed_mql = luck[:, 0] < chance["mql"]
    passed_sql = passed_mql & (luck[:, 1] < chance["sql"] * np.where(fast, 1.0, SLOW_FACTOR))
    passed_opp = passed_sql & (luck[:, 2] < chance["opportunity"])
    passed_prop = passed_opp & (luck[:, 3] < chance["proposal"])
    won = passed_prop & (luck[:, 4] < chance["won"])

    slow_firm = (employees / 60.0) ** 0.16  # larger companies take longer to buy
    d_mql = rng.exponential(1.2, n)
    d_sql = touch / 24.0 + rng.lognormal(0.9, 0.6, n)
    d_opp = rng.lognormal(2.0, 0.55, n) * slow_firm
    d_prop = rng.lognormal(2.45, 0.50, n) * slow_firm
    d_close = np.where(won, rng.lognormal(2.75, 0.50, n), rng.lognormal(3.35, 0.60, n)) * slow_firm  # lost deals linger
    d_drop = rng.lognormal(2.6, 0.7, n)  # how long a lead that stalls stays open before somebody closes it as lost

    mql_at = created + pd.to_timedelta(d_mql, unit="D")
    sql_at = mql_at + pd.to_timedelta(d_sql, unit="D")
    opp_at = sql_at + pd.to_timedelta(d_opp, unit="D")
    prop_at = opp_at + pd.to_timedelta(d_prop, unit="D")
    last_stage = np.select([passed_prop, passed_opp, passed_sql, passed_mql], [4, 3, 2, 1], default=0)
    reached = [created, mql_at, sql_at, opp_at, prop_at]
    last_date = pd.DatetimeIndex(np.stack([r.to_numpy() for r in reached])[last_stage, np.arange(n)])
    closed_at = last_date + pd.to_timedelta(np.where(passed_prop, d_close, d_drop), unit="D")

    def seen(stamp: pd.DatetimeIndex, mask: np.ndarray) -> pd.DatetimeIndex:
        """A stage date exists in the export only if the lead reached the stage before the day of the export."""
        return pd.DatetimeIndex(np.where(mask & (stamp < as_of), stamp.to_numpy(), np.datetime64("NaT", "ns"))).floor("D")

    is_closed = closed_at < as_of
    frame["first_touch_hours"] = np.where(passed_mql & (mql_at + pd.to_timedelta(touch, unit="h") < as_of), touch.round(1), np.nan)
    frame["mql_at"] = seen(mql_at, passed_mql)
    frame["sql_at"] = seen(sql_at, passed_sql)
    frame["opportunity_at"] = seen(opp_at, passed_opp)
    frame["proposal_at"] = seen(prop_at, passed_prop)
    frame["closed_at"] = seen(closed_at, np.ones(n, dtype=bool))
    frame["outcome"] = np.where(~is_closed, "Open", np.where(won, "Won", "Lost"))
    frame["amount"] = np.where(passed_prop & (prop_at < as_of), amount, np.nan)
    lost_p = np.array([0.24, 0.22, 0.20, 0.18, 0.16])
    frame["lost_reason"] = np.where(is_closed & ~won, rng.choice(LOST_REASONS, n, p=lost_p), None)
    frame["owner"] = np.where(passed_mql, np.char.add("Rep ", (1 + rng.integers(0, REPS, n)).astype(str)), None)
    frame["meetings"] = np.where(passed_sql, 1 + rng.poisson(0.6 + 1.3 * passed_opp + 1.2 * passed_prop + 0.8 * won), 0)

    truth = {
        "lead_id": frame["lead_id"].to_numpy().copy(),
        "quality": q,
        "noise": noise,
        "win_fast": win_fast,
        "win_slow": SLOW_FACTOR * win_fast,
        "qualified": passed_mql.copy(),
        "win_if_qualified": win_fast / chance["mql"],
        "amount": amount,
        "fast": fast.copy(),
        "won": won.copy(),
        "close_day": (closed_at - created).days.to_numpy(),
        "channel": frame["channel_true"].to_numpy().copy(),
        "employees": employees.copy(),
    }

    # marketing spend per month and channel: what was paid for the leads, with the noise of real invoices
    month = created.to_period("M")
    counts = pd.crosstab(month, frame["channel_true"]).reindex(columns=CHANNELS, fill_value=0)
    unit = np.array(COST_PER_LEAD) * np.exp(rng.normal(0, 0.10, counts.shape))
    spend = (counts * unit).round(-1).rename_axis(index="month", columns="channel").stack().rename("spend").reset_index()
    spend["month"] = spend["month"].astype(str)
    spend["leads"] = counts.stack().to_numpy()

    # the flaws of a CRM export
    frame["employees"] = frame["employees_true"].where(rng.random(n) >= np.where(company_mail, 0.08, 0.26))
    label = frame["channel_true"].to_numpy().astype(object)
    messy = rng.random(n) < 0.07
    variants = {"Paid search": ["PPC", "paid search"], "Organic search": ["SEO", "organic search "], "Paid social": ["Social ads"], "Events": ["Trade show"]}
    for good, bad in variants.items():
        rows = np.flatnonzero(messy & (label == good))
        label[rows] = rng.choice(bad, len(rows))
    frame["channel"] = label
    swapped = np.flatnonzero((frame["outcome"] != "Open").to_numpy() & passed_prop & (rng.random(n) < 0.03))  # typed in the wrong box
    frame.loc[swapped, ["proposal_at", "closed_at"]] = frame.loc[swapped, ["closed_at", "proposal_at"]].to_numpy()
    early = np.flatnonzero(np.asarray(created < as_of - pd.Timedelta(days=25)))
    again = frame.iloc[rng.choice(early, 320, replace=False)].copy()  # the same person filled in the form twice
    again["created_at"] = again["created_at"] + pd.to_timedelta(rng.integers(1, 20, len(again)), unit="D")
    again["lead_id"] = 900_000 + np.arange(len(again))
    for column in ("mql_at", "sql_at", "opportunity_at", "proposal_at", "closed_at"):
        again[column] = pd.NaT
    again["outcome"], again["lost_reason"], again["owner"] = "Lost", "Duplicate", None
    again["amount"], again["first_touch_hours"], again["meetings"] = np.nan, np.nan, 0
    again["closed_at"] = again["created_at"].dt.floor("D") + pd.Timedelta(days=1)
    frame["email_hash"] = [f"{v:08x}" for v in rng.integers(0, 1 << 32, n)]
    again["email_hash"] = frame.loc[again.index, "email_hash"].to_numpy()
    truth["duplicate_ids"] = again["lead_id"].to_numpy().copy()
    frame = pd.concat([frame, again], ignore_index=True).sort_values("created_at").reset_index(drop=True)
    order = ["lead_id", "email_hash", "created_at", "channel", "region", "employees", "job_level", "email_type", "requested_demo", "pricing_page_views",
             "pages_viewed", "uses_starter", "current_tool", "first_touch_hours", "owner", "meetings", "mql_at", "sql_at", "opportunity_at", "proposal_at",
             "closed_at", "outcome", "amount", "lost_reason"]  # fmt: skip
    return frame[order], spend, truth


def simulate(seed: int = SEED) -> World:
    """Both halves of the company, always the same for the same seed."""
    rng = np.random.default_rng(seed)
    accounts, campaign_truth = _accounts(rng)
    leads, spend, pipeline_truth = _leads(np.random.default_rng(seed + 1))
    return World(accounts, leads, spend, {"campaign": campaign_truth, "pipeline": pipeline_truth})
