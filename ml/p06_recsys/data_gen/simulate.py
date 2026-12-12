"""A subscription app for short online courses: 100,000 accounts, 5,000 titles and the home page that recommends them.

Everything here is invented. The generator first decides what only it can know: a taste for every user, a position
for every title, and from the two how much each user would like each title. From that truth it produces what a
product team really has: which days each account opened the app, which titles it started and whether it finished
them, who pays, and the ten "most popular" titles the home page showed everybody.

The second half is the live product. `Experiment` takes any set of home pages (ten titles per user and arm), decides
who shows up during the test and draws what they do: clicks on the row, titles started and finished, and whether a
free account starts paying. It also plants a logging bug on one day of one arm. Because every draw comes from the
truth, the effect of each home page is known exactly and every method in the notebook can be scored against it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEED = 20270301
N_USERS, N_ITEMS, DIM = 100_000, 5_000, 10
MONTH = 28  # the product reports in four-week months
HISTORY = 7 * MONTH  # 196 days of logged history: seven months
AA_DAYS, TEST_DAYS = 14, 28  # an A/A test of two weeks, then the experiment of four
TOTAL_DAYS = HISTORY + AA_DAYS + TEST_DAYS
FIRST_SIGNUP = -392  # the oldest accounts opened 14 months before the log starts
K = 10  # titles in the home-page row
ACTIVATION_DAYS = 7  # a new account is "activated" when it finishes a first title within a week

AREAS = {
    "Data": ["Python", "SQL", "Statistics", "Machine learning"],
    "Business": ["Finance", "Marketing", "Management", "Entrepreneurship"],
    "Design": ["Graphic design", "UX design", "Photography", "Video editing"],
    "Technology": ["Web development", "Cloud", "Cybersecurity", "Spreadsheets"],
    "Languages": ["English", "Spanish", "French", "German"],
    "Personal growth": ["Productivity", "Public speaking", "Writing", "Wellbeing"],
}
TOPICS = [t for topics in AREAS.values() for t in topics]
AREA_OF = [a for a, topics in AREAS.items() for _ in topics]
LEVELS = ["Beginner", "Intermediate", "Advanced"]
FORMATS = ["Video", "Interactive", "Audio"]
DEVICES = ["iOS", "Android", "Android (old app)", "Web"]
CHANNELS = ["Organic", "Paid social", "Referral", "Partner"]
REGIONS = ["Americas", "Europe", "Asia-Pacific"]

# ----------------------------------------------------------------------------------------- how much a user likes a title
TASTE_SCALE = 2.2  # affinity of a user for a title on their main topic is about this, and about 0 off topic
ITEM_SPREAD, USER_SPREAD = 0.42, 0.22  # how far a title and a user stray from the centre of their topics
LEVEL_GAP = 0.55  # affinity lost per level of distance between the user and the title
QUALITY_WEIGHT = 0.35  # a well-made title is liked a little more by everybody
FAME_FROM_QUALITY = 0.60  # famous titles are somewhat better made than the rest, not much

# ------------------------------------------------------------------------------------------ what people do in the app
WEEKDAY = np.array([1.10, 1.12, 1.10, 1.06, 0.98, 0.80, 0.84])  # a learning app is used on working days
DORMANT = 0.15  # share of accounts that hardly ever come back
FIRST_DAY_VISIT = 0.40  # share of new accounts that use the app on the day they sign up
ORGANIC_PER_VISIT = 0.80  # titles a visitor finds through search and browsing, per day in the app
ORGANIC_TASTE, ORGANIC_APPEAL = 2.2, 0.90  # search follows taste; well-known titles are easier to find
EXAMINE = 0.078 * np.array([1.00, 0.82, 0.68, 0.56, 0.46, 0.38, 0.31, 0.25, 0.20, 0.16])  # chance of looking at each slot on a visit
REPLACES_SEARCH = 0.40  # time is limited: a title started from the home page replaces one the account would have searched for, this often
CLICK = (-1.9, 1.00, 0.85)  # a slot that is looked at is clicked: intercept, taste, how famous the title is
FINISH = (-0.2, 1.20, 0.50)  # a started title is finished: intercept, taste, quality. Fame plays no part.
CLICK_CENTRE, FINISH_CENTRE = 1.0, 1.5

# ------------------------------------------------------------------------------------------------------- who pays
PRICE_MONTHLY, PRICE_ANNUAL, SHARE_ANNUAL = 14.99, 119.88, 0.30
CONVERT = (-5.25, 1.50)  # a free account starts paying in a month: intercept, log(1 + titles finished that month)
CONVERT_DEVICE = np.array([0.25, 0.00, -0.70, -0.10])
CONVERT_CHANNEL = np.array([0.00, -0.35, 0.30, -0.10])
CHURN_MONTHLY, CHURN_IDLE, CHURN_ANNUAL = 0.045, 0.11, 0.008  # a paying account cancels in a month
SAVE = (-2.6, 0.9)  # "My list": chance of saving a title in a month, by log(1 + titles started)

# ------------------------------------------------------------------------------------------------- the planted bug
BUG_DAY, BUG_ARM = 8, 1  # ninth day of the experiment, first variant
NEWSLETTER_BOOST = 3.2  # a newsletter goes out that morning: many dormant accounts come back


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class World:
    """What the company has on file, and (in `truth`) what only the simulator knows."""

    users: pd.DataFrame
    items: pd.DataFrame
    interactions: pd.DataFrame  # one row per title started in the logged history
    sessions: pd.DataFrame  # one row per account and day with a visit, history only
    subscriptions: pd.DataFrame  # one row per paid spell
    saves: pd.DataFrame  # one row per account and month in which "My list" was used
    home: pd.DataFrame  # the ten titles of the home page, week by week
    truth: dict = field(repr=False)


# ------------------------------------------------------------------------------------------------------ catalogue
def _centroids(rng: np.random.Generator) -> np.ndarray:
    """One direction per topic; topics of the same area lean the same way."""
    area = {a: rng.normal(size=DIM) for a in AREAS}
    out = np.array([0.55 * area[a] / np.linalg.norm(area[a]) + 0.85 * (v := rng.normal(size=DIM)) / np.linalg.norm(v) for a in AREA_OF])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def catalogue(rng: np.random.Generator, centroids: np.ndarray) -> tuple[pd.DataFrame, dict]:
    share = (np.arange(1, len(TOPICS) + 1) ** -0.55)[rng.permutation(len(TOPICS))]
    topic = rng.choice(len(TOPICS), N_ITEMS, p=share / share.sum())
    level = rng.choice(3, N_ITEMS, p=[0.50, 0.35, 0.15])
    fmt = rng.choice(3, N_ITEMS, p=[0.60, 0.25, 0.15])
    minutes = np.round(np.exp(rng.normal(np.array([4.2, 4.6, 3.8])[fmt], 0.45))).clip(15, 480).astype(int)
    # most titles were published before the log starts; about one in nine comes out while it runs
    release = np.where(rng.random(N_ITEMS) < 0.885, rng.integers(-1100, 0, N_ITEMS), rng.integers(0, HISTORY, N_ITEMS))
    quality = rng.normal(size=N_ITEMS)
    appeal = 0.85 * rng.standard_t(6, N_ITEMS) + FAME_FROM_QUALITY * quality  # fame: a few titles everybody has heard of
    vectors = centroids[topic] + rng.normal(scale=ITEM_SPREAD, size=(N_ITEMS, DIM))
    number = pd.Series(topic).groupby(topic).cumcount().to_numpy() + 1  # titles are named by topic and a running number
    items = pd.DataFrame(
        {
            "item_id": np.arange(N_ITEMS),
            "title": [f"{TOPICS[t]} {n:03d}" for t, n in zip(topic, number)],
            "topic": np.array(TOPICS)[topic],
            "area": np.array(AREA_OF)[topic],
            "level": np.array(LEVELS)[level],
            "format": np.array(FORMATS)[fmt],
            "minutes": minutes,
            "release_day": release,
        }
    )
    return items, {"item_vector": vectors.astype(np.float32), "appeal": appeal, "quality": quality, "item_topic": topic, "item_level": level}


# ---------------------------------------------------------------------------------------------------------- users
def accounts(rng: np.random.Generator, centroids: np.ndarray, topic_share: np.ndarray) -> tuple[pd.DataFrame, dict]:
    # sign-ups grow by about 4% a month, up to a week before the experiment ends
    last = TOTAL_DAYS - 7
    span = last - FIRST_SIGNUP
    u = rng.random(N_USERS)
    growth = 0.0014
    signup = (FIRST_SIGNUP + np.log1p(u * np.expm1(growth * span)) / growth).astype(int)
    first = rng.choice(len(TOPICS), N_USERS, p=topic_share)
    same_area = np.array([[AREA_OF[a] == AREA_OF[b] and a != b for b in range(len(TOPICS))] for a in range(len(TOPICS))], float)

    def another(base: np.ndarray, stay: float) -> np.ndarray:
        weights = same_area[base] * stay / 3 + (1 - stay) * topic_share[None, :]
        weights[np.arange(len(base)), base] = 0
        weights /= weights.sum(1, keepdims=True)
        return (weights.cumsum(1) > rng.random(len(base))[:, None]).argmax(1)

    second, third = another(first, 0.6), another(first, 0.3)
    has_second, has_third = rng.random(N_USERS) < 0.60, rng.random(N_USERS) < 0.22
    taste = centroids[first] + 0.6 * has_second[:, None] * centroids[second] + 0.4 * (has_second & has_third)[:, None] * centroids[third]
    taste /= np.linalg.norm(taste, axis=1, keepdims=True)
    taste = TASTE_SCALE * (taste + rng.normal(scale=USER_SPREAD, size=(N_USERS, DIM)))
    level = rng.choice(3, N_USERS, p=[0.45, 0.40, 0.15])
    # what the account ticked when it signed up: usually its real interests, not always
    says_first = np.where(rng.random(N_USERS) < 0.78, first, rng.choice(len(TOPICS), N_USERS, p=topic_share))
    says_second = np.where(has_second & (rng.random(N_USERS) < 0.60), second, rng.choice(len(TOPICS), N_USERS, p=topic_share))
    device = rng.choice(4, N_USERS, p=[0.34, 0.30, 0.12, 0.24])
    channel = rng.choice(4, N_USERS, p=[0.45, 0.25, 0.15, 0.15])
    region = rng.choice(3, N_USERS, p=[0.48, 0.34, 0.18])
    rate = rng.beta(0.85, 4.6, N_USERS)  # share of days an account opens the app: most rarely, a few daily
    rate = np.where(rng.random(N_USERS) < DORMANT, 0.04 * rate, rate)  # some accounts were opened and all but abandoned
    users = pd.DataFrame(
        {
            "user_id": np.arange(N_USERS),
            "signup_day": signup,
            "device": np.array(DEVICES)[device],
            "channel": np.array(CHANNELS)[channel],
            "region": np.array(REGIONS)[region],
            "interest_1": np.array(TOPICS)[says_first],
            "interest_2": np.array(TOPICS)[says_second],
            "declared_level": np.array(LEVELS)[np.where(rng.random(N_USERS) < 0.8, level, rng.choice(3, N_USERS))],
        }
    )
    truth = {"user_vector": taste.astype(np.float32), "user_level": level, "rate": rate, "device": device, "channel": channel, "main_topic": first}
    return users, truth


# ------------------------------------------------------------------------------------------------- the truth, on call
class Taste:
    """How much any user likes any title, and what that does to clicking and finishing."""

    def __init__(self, truth: dict):
        self.P, self.Q = truth["user_vector"], truth["item_vector"]
        self.user_level, self.item_level = truth["user_level"], truth["item_level"]
        self.appeal, self.quality = truth["appeal"], truth["quality"]
        # what a title's level and quality add for a user of each level (3 x titles), ready to add to a block
        self._by_level = np.stack([QUALITY_WEIGHT * self.quality - LEVEL_GAP * np.abs(level - self.item_level) for level in range(3)]).astype(np.float32)

    def affinity(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        """Affinity of each listed user for each of their listed titles. `items` is (users x anything)."""
        users, items = np.asarray(users), np.asarray(items)
        dot = np.einsum("ud,ukd->uk", self.P[users], self.Q[items])
        gap = np.abs(self.user_level[users][:, None] - self.item_level[items])
        return dot - LEVEL_GAP * gap + QUALITY_WEIGHT * self.quality[items]

    def block(self, users: np.ndarray) -> np.ndarray:
        """Affinity of a block of users for every title (users x 5,000)."""
        out = self.P[users] @ self.Q.T
        out += self._by_level[self.user_level[users]]
        return out

    def click(self, affinity: np.ndarray, items: np.ndarray) -> np.ndarray:
        return sigmoid(CLICK[0] + CLICK[1] * (affinity - CLICK_CENTRE) + CLICK[2] * self.appeal[items])

    def finish(self, affinity: np.ndarray, items: np.ndarray) -> np.ndarray:
        return sigmoid(FINISH[0] + FINISH[1] * (affinity - FINISH_CENTRE) + FINISH[2] * self.quality[items])


# ---------------------------------------------------------------------------------------------- the logged history
def _visits(rng: np.random.Generator, signup: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Which days each account opens the app, for the whole period (history, A/A test and experiment)."""
    weekday = WEEKDAY[np.arange(TOTAL_DAYS) % 7].astype(np.float32)
    active = np.zeros((N_USERS, TOTAL_DAYS), dtype=bool)
    for start in range(0, N_USERS, 20_000):
        rows = slice(start, start + 20_000)
        draw = rng.random((len(rate[rows]), TOTAL_DAYS), dtype=np.float32)
        active[rows] = draw < (rate[rows, None].astype(np.float32) * weekday[None, :])
    active &= np.arange(TOTAL_DAYS)[None, :] >= signup[:, None]
    # many accounts are opened from the website and first use the app on a later day
    opened = (signup >= 0) & (signup < TOTAL_DAYS) & (rng.random(N_USERS) < FIRST_DAY_VISIT)
    active[np.flatnonzero(opened), signup[opened]] = True
    return active


def home_pages(items: pd.DataFrame, truth: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Today's home page: the ten most popular titles of the week, the same for everybody."""
    rows = []
    release, appeal = items["release_day"].to_numpy(), truth["appeal"]
    drift = rng.normal(scale=0.25, size=N_ITEMS)
    for week in range(TOTAL_DAYS // 7):
        drift = 0.9 * drift + rng.normal(scale=0.11, size=N_ITEMS)
        score = np.where(release < week * 7, appeal + drift, -np.inf)
        rows += [(week, slot, int(i)) for slot, i in enumerate(np.argsort(-score)[:K])]
    return pd.DataFrame(rows, columns=["week", "slot", "item_id"])


def _organic(rng: np.random.Generator, taste: Taste, counts: np.ndarray, release: np.ndarray, available_until: int) -> tuple[np.ndarray, np.ndarray]:
    """Titles each account finds by itself: drawn without repeats, by taste and by how well known the title is."""
    cap = 150
    counts = np.minimum(counts, cap)
    bonus = np.where(release < available_until, ORGANIC_APPEAL * taste.appeal, -np.inf).astype(np.float32)
    users_out, items_out = [], []
    for start in range(0, N_USERS, 4_000):
        block = np.arange(start, min(start + 4_000, N_USERS))
        want = counts[block]
        if want.max() == 0:
            continue
        logits = taste.block(block)
        logits *= ORGANIC_TASTE
        logits += bonus[None, :]
        noise = rng.random(logits.shape, dtype=np.float32)  # Gumbel noise: the top picks are then a weighted draw without repeats
        np.log(noise + 1e-12, out=noise)
        np.log(-noise, out=noise)
        logits -= noise
        top = min(int(want.max()), N_ITEMS - 1)
        picks = np.argpartition(-logits, top - 1, axis=1)[:, :top]
        order = np.argsort(-np.take_along_axis(logits, picks, 1), axis=1)
        picks = np.take_along_axis(picks, order, 1)
        keep = np.arange(top)[None, :] < want[:, None]
        users_out.append(np.repeat(block, keep.sum(1)))
        items_out.append(picks[keep])
    return np.concatenate(users_out), np.concatenate(items_out)


def _place(rng: np.random.Generator, active: np.ndarray, users: np.ndarray, not_before: np.ndarray, until: int) -> np.ndarray:
    """A visit day for each (account, title): one of the account's days in the app, on or after the title came out."""
    who, when = np.nonzero(active[:, :until])  # every visit, ordered by account and day
    key = who.astype(np.int64) * 1000 + when
    ends = np.searchsorted(who, np.arange(N_USERS), side="right")
    low = np.searchsorted(key, users.astype(np.int64) * 1000 + np.clip(not_before, 0, None))
    high = ends[users]
    pick = low + (rng.random(len(users)) * (high - low)).astype(np.int64)
    return np.where(high > low, when[np.minimum(pick, len(when) - 1)], -1)


def history(rng: np.random.Generator, users: pd.DataFrame, items: pd.DataFrame, truth: dict, home: pd.DataFrame, active: np.ndarray) -> pd.DataFrame:
    taste = Taste(truth)
    release = items["release_day"].to_numpy()
    visits = active[:, :HISTORY].sum(1)
    # 1 · what each account finds by itself
    who, what = _organic(rng, taste, rng.poisson(ORGANIC_PER_VISIT * visits), release, HISTORY)
    day = _place(rng, active, who, release[what], HISTORY)
    keep = day >= 0
    organic = pd.DataFrame({"user_id": who[keep], "item_id": what[keep], "day": day[keep], "source": "search"})
    # 2 · what the home page puts in front of everybody: clicked for taste, and for fame
    shown = home[home["week"] < HISTORY // 7]
    row_items = shown.pivot(index="week", columns="slot", values="item_id").to_numpy()
    by_week = active[:, :HISTORY].reshape(N_USERS, HISTORY // 7, 7)
    visits_week = by_week.sum(2)
    parts = []
    for week in range(HISTORY // 7):
        here = np.flatnonzero(visits_week[:, week] > 0)
        listed = np.broadcast_to(row_items[week], (len(here), K))
        chance = EXAMINE[None, :] * taste.click(taste.affinity(here, listed), listed)
        started = rng.random(chance.shape) < 1 - (1 - chance) ** visits_week[here, week][:, None]
        u, slot = np.nonzero(started)
        # the click happens on one of that week's visits
        nth = (rng.random(len(u)) * visits_week[here[u], week]).astype(int)
        days = np.argsort(~by_week[here[u], week], axis=1, kind="stable")[np.arange(len(u)), nth]
        parts.append(pd.DataFrame({"user_id": here[u], "item_id": listed[u, slot], "day": week * 7 + days, "source": "home"}))
    log = pd.concat([organic, *parts], ignore_index=True).sort_values(["user_id", "day"], kind="stable")
    log = log.drop_duplicates(["user_id", "item_id"], keep="first").reset_index(drop=True)
    u, i = log["user_id"].to_numpy(), log["item_id"].to_numpy()
    affinity = taste.affinity(u, i[:, None])[:, 0]
    log["completed"] = rng.random(len(log)) < taste.finish(affinity, i)
    share = np.where(log["completed"], 1.0, rng.uniform(0.05, 0.6, len(log)))
    log["minutes"] = np.round(items["minutes"].to_numpy()[i] * share).astype(int)
    truth["affinity_logged"] = affinity.astype(np.float32)
    return log


def subscriptions(rng: np.random.Generator, users: pd.DataFrame, log: pd.DataFrame, active: np.ndarray, truth: dict) -> pd.DataFrame:
    """Who pays, month by month. A free account that finishes titles is more likely to start paying."""
    months = HISTORY // MONTH
    signup = users["signup_day"].to_numpy()
    finished = np.zeros((N_USERS, months), int)
    done = log[log["completed"]]
    np.add.at(finished, (done["user_id"].to_numpy(), done["day"].to_numpy() // MONTH), 1)
    visits = active[:, :HISTORY].reshape(N_USERS, months, MONTH).sum(2)
    base = CONVERT[0] + CONVERT_DEVICE[truth["device"]] + CONVERT_CHANNEL[truth["channel"]]
    # accounts older than the log: some already pay when it starts
    old = signup < 0
    paying = old & (rng.random(N_USERS) < sigmoid(-1.9 + 4.0 * truth["rate"] + 0.6 * base - 0.6 * CONVERT[0]))
    start = np.where(paying, np.maximum(signup, -rng.integers(1, 365, N_USERS)), -1)
    annual = rng.random(N_USERS) < SHARE_ANNUAL
    spells = []
    for m in range(months):
        begin, end = m * MONTH, (m + 1) * MONTH
        here = signup < end
        # cancellations at the end of the month
        risk = np.where(annual, CHURN_ANNUAL, np.where(visits[:, m] == 0, CHURN_IDLE, CHURN_MONTHLY))
        leaves = paying & (rng.random(N_USERS) < risk)
        for u in np.flatnonzero(leaves):
            spells.append((u, start[u], end - 1, annual[u]))
        paying &= ~leaves
        # free accounts that used the app this month may start paying
        free = here & ~paying & ~leaves & (visits[:, m] > 0)
        joins = free & (rng.random(N_USERS) < sigmoid(base + CONVERT[1] * np.log1p(finished[:, m])))
        day = begin + (rng.random(N_USERS) * MONTH).astype(int)
        start = np.where(joins, np.maximum(day, signup), start)
        annual = np.where(joins, rng.random(N_USERS) < SHARE_ANNUAL, annual)
        paying |= joins
    for u in np.flatnonzero(paying):
        spells.append((u, start[u], -1, annual[u]))
    table = pd.DataFrame(spells, columns=["user_id", "start_day", "end_day", "annual"])
    table["plan"] = np.where(table["annual"], "Annual", "Monthly")
    table["monthly_fee"] = np.where(table["annual"], PRICE_ANNUAL / 12, PRICE_MONTHLY).round(2)
    truth["paying_at_end"] = paying.copy()
    truth["convert_base"] = base
    return table.drop(columns="annual").sort_values(["user_id", "start_day"]).reset_index(drop=True)


def my_list(rng: np.random.Generator, log: pd.DataFrame) -> pd.DataFrame:
    """The "My list" feature: an account saves titles for later in some months, more often when it starts more."""
    started = log.groupby(["user_id", log["day"] // MONTH]).size().rename("started").reset_index().rename(columns={"day": "month"})
    used = rng.random(len(started)) < sigmoid(SAVE[0] + SAVE[1] * np.log1p(started["started"]))
    return started.loc[used, ["user_id", "month"]].reset_index(drop=True)


def simulate(seed: int = SEED) -> World:
    rng = np.random.default_rng(seed)
    centroids = _centroids(rng)
    items, truth = catalogue(rng, centroids)
    topic_share = np.bincount(truth["item_topic"], minlength=len(TOPICS)) / N_ITEMS
    users, more = accounts(rng, centroids, topic_share)
    truth |= more
    active = _visits(rng, users["signup_day"].to_numpy(), truth["rate"])
    home = home_pages(items, truth, rng)
    log = history(rng, users, items, truth, home, active)
    paid = subscriptions(rng, users, log, active, truth)
    saves = my_list(rng, log)
    who, when = np.nonzero(active[:, :HISTORY])
    sessions = pd.DataFrame({"user_id": who.astype(np.int32), "day": when.astype(np.int16)})
    truth |= {"active": active, "centroids": centroids}
    known = users[users["signup_day"] < HISTORY].reset_index(drop=True)  # accounts that exist when the log ends
    return World(users=known, items=items, interactions=log, sessions=sessions, subscriptions=paid, saves=saves, home=home, truth=truth | {"all_users": users})


# ===================================================================================================== the live product
METRICS = ["visits", "row_clicks", "started", "finished", "minutes", "converted", "revenue", "saved", "search_sessions", "tickets", "unsubscribed", "rated_app"]
NULL_METRICS = ["visits", "search_sessions", "tickets", "unsubscribed", "rated_app"]  # nothing on the home page can move these


class Experiment:
    """A period of the live product. Give it a home page per arm and it returns what the logs would show.

    Who visits, and on which days, is decided once and does not depend on the arm. What visitors do with the row
    depends on the ten titles they are shown: `run` draws one outcome for the arm each account is in, and
    `potential` gives the average outcome of every arm over all accounts, which no real experiment can observe.
    """

    def __init__(self, world: World, start: int, days: int, exclude: np.ndarray | None = None, newsletter_day: int | None = None, seed: int = 0):
        self.world, self.start, self.days = world, start, days
        truth = world.truth
        self.taste = Taste(truth)
        users = truth["all_users"]
        rng = np.random.default_rng([SEED, start, seed])
        active = truth["active"][:, start : start + days].copy()
        if newsletter_day is not None:  # dormant accounts come back on the newsletter day
            signup = users["signup_day"].to_numpy()
            back = (rng.random(N_USERS) < np.minimum(NEWSLETTER_BOOST * truth["rate"] * WEEKDAY[(start + newsletter_day) % 7], 0.9)) & (signup <= start + newsletter_day)
            active[:, newsletter_day] |= back
        free = ~truth["paying_at_end"]
        if exclude is not None:
            free = free.copy()
            free[exclude] = False
        seen = active.any(1) & free
        ids = np.flatnonzero(seen)
        self.users = ids
        self.active = active[ids]
        self.first_day = self.active.argmax(1)
        self.visits = self.active.sum(1)
        signup = users["signup_day"].to_numpy()[ids]
        self.new = signup >= start  # opened the account during the period
        self.signup = signup
        self.base = truth["convert_base"][ids]
        self.device, self.channel = truth["device"][ids], truth["channel"][ids]
        self.rate = truth["rate"][ids]
        # titles each account has already started: a home page gains nothing by showing them again
        log = world.interactions
        self._seen = np.sort(log["user_id"].to_numpy().astype(np.int64) * N_ITEMS + log["item_id"].to_numpy())
        # how often an account finishes what it finds by itself: its own record with search, pulled towards the average
        search = log[log["source"] == "search"]
        typical = search["completed"].mean()
        done = search.groupby("user_id")["completed"].agg(["sum", "count"]).reindex(ids).fillna(0)
        self.own_finish = ((done["sum"] + 3.0 * typical) / (done["count"] + 3.0)).to_numpy()
        self.frame = pd.DataFrame(
            {
                "user_id": ids,
                "first_day": self.first_day,
                "visits": self.visits,
                "new_account": self.new,
                "device": np.array(DEVICES)[self.device],
                "channel": np.array(CHANNELS)[self.channel],
                "region": users["region"].to_numpy()[ids],
            }
        )

    # ------------------------------------------------------------------------------------------------ the mechanics
    def _chances(self, lists: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For each account and slot: chance of starting the title on a visit, and of finishing it once started."""
        listed = lists[self.users]
        affinity = self.taste.affinity(self.users, listed)
        key = self.users[:, None].astype(np.int64) * N_ITEMS + listed
        position = np.searchsorted(self._seen, key).clip(0, len(self._seen) - 1)
        fresh = self._seen[position] != key
        look = EXAMINE[None, : listed.shape[1]] * self.taste.click(affinity, listed) * fresh
        return look, self.taste.finish(affinity, listed)

    def _draw(self, rng: np.random.Generator, look: np.ndarray, finish: np.ndarray, rows: np.ndarray | slice = slice(None), shared: dict | None = None) -> dict:
        """One possible month for the given accounts under the given home page."""
        v = self.visits[rows]
        n = len(v)
        u = shared or {}
        start_draw = u["start"] if shared else rng.random((n, look.shape[1]))
        finish_draw = u["finish"] if shared else rng.random((n, look.shape[1]))
        started_home = start_draw < 1 - (1 - look) ** v[:, None]
        finished_home = started_home & (finish_draw < finish)
        per_visit = 1 - np.prod(1 - look, axis=1)
        if shared:  # for the truth, the expected number of visits with a click is exact
            touched_first, row_clicks = per_visit, v * per_visit
        else:
            touched_first = rng.random(n) < per_visit
            row_clicks = touched_first + rng.binomial(v - 1, per_visit)
        search_started = u["search"] if shared else rng.poisson(ORGANIC_PER_VISIT * v)
        search_finished = u["search_done"] if shared else rng.binomial(search_started, self.own_finish[rows])
        # titles started from the row take the place of some the account would have found by itself
        luck = u["replace"] if shared else rng.random((n, 2))
        replaced = np.floor(REPLACES_SEARCH * np.minimum(search_started, started_home.sum(1)) + luck[:, 0])
        replaced_finished = np.floor(replaced * search_finished / np.maximum(search_started, 1) + luck[:, 1])
        search_started, search_finished = search_started - replaced, np.maximum(search_finished - replaced_finished, 0)
        started = started_home.sum(1) + search_started
        finished = finished_home.sum(1) + search_finished
        chance = sigmoid(self.base[rows] + CONVERT[1] * np.log1p(finished))
        converted = (u["convert"] if shared else rng.random(n)) < chance
        annual = (u["annual"] if shared else rng.random(n)) < SHARE_ANNUAL
        revenue = converted * np.where(annual, PRICE_ANNUAL, PRICE_MONTHLY)
        minutes = np.round((38.0 * finished + 9.0 * (started - finished)) * (u["minutes"] if shared else rng.lognormal(0, 0.35, n)), 1)
        saved = (u["saved"] if shared else rng.random(n)) < sigmoid(SAVE[0] + SAVE[1] * np.log1p(started))
        out = {
            "visits": v,
            "touched_first": touched_first,
            "row_clicks": row_clicks,
            "started": started,
            "finished": finished,
            "home_started": started_home.sum(1),
            "home_finished": finished_home.sum(1),
            "minutes": minutes,
            "converted": converted,
            "revenue": revenue,
            "saved": saved,
        }
        if not shared:  # measures no home page can move
            out |= {
                "search_sessions": rng.poisson(0.7 * v),
                "tickets": rng.poisson(0.012 * v + 0.01),
                "unsubscribed": rng.random(n) < 0.021,
                "rated_app": rng.random(n) < 0.034,
            }
        # new accounts: did they finish a first title, and how many days after opening the account
        new, got = self.new[rows], finished > 0
        nth_visit = np.ceil(v * (1 - (1 - (u["first"] if shared else rng.random(n))) ** (1 / np.maximum(finished, 1)))).clip(1, None)
        visit_number = np.cumsum(self.active[rows], axis=1)
        day = ((visit_number == nth_visit[:, None]) & self.active[rows]).argmax(1)
        days = np.maximum(self.start + day - self.signup[rows], 0)
        watched_a_week = self.signup[rows] <= self.start + self.days - 1 - ACTIVATION_DAYS  # a full week of the account is in the period
        out["activated"] = np.where(new & watched_a_week, got & (days <= ACTIVATION_DAYS), np.nan)
        out["days_to_first_value"] = np.where(new & got, days, np.nan)
        return out

    # ------------------------------------------------------------------------------------------------- what is logged
    def run(self, pages: dict[str, np.ndarray], arm: np.ndarray, seed: int = 0, bug: bool = False) -> pd.DataFrame:
        """What the experiment platform logs: one row per account, with the arm it was assigned to.

        `pages[name]` holds ten titles for every account (all accounts x 10); `arm` gives the arm of each visitor, as a
        position in `pages`. With `bug=True` the first variant loses, on one day, the visitors who did not touch the row.
        """
        rng = np.random.default_rng([SEED, self.start, 1000 + seed])
        names = list(pages)
        parts = []
        for k, name in enumerate(names):
            rows = np.flatnonzero(arm == k)
            look, finish = self._chances(pages[name])
            out = self._draw(rng, look[rows], finish[rows], rows)
            part = self.frame.iloc[rows].assign(arm=name, **out)
            if bug and k == BUG_ARM:
                # that day the variant logged a visitor only when the row was touched; the others never reached the log
                lost = (part["first_day"] == BUG_DAY) & ~part["touched_first"]
                part = part[~lost]
            parts.append(part.drop(columns="touched_first"))
        return pd.concat(parts).sort_values("user_id").reset_index(drop=True)

    def replay(self, pages: dict[str, np.ndarray], arm: np.ndarray, replays: int, seed: int = 0, drop_day: int | None = None) -> dict[str, np.ndarray]:
        """The same experiment run again and again (same accounts, same arms, new luck): sums per arm and measure."""
        rng = np.random.default_rng([SEED, self.start, 5000 + seed])
        names = list(pages)
        keep = np.ones(len(self.users), bool) if drop_day is None else self.first_day != drop_day
        chances = [self._chances(pages[name]) for name in names]
        rows = [np.flatnonzero((arm == k) & keep) for k in range(len(names))]
        out = {m: np.zeros((replays, len(names))) for m in METRICS} | {m + "_sq": np.zeros((replays, len(names))) for m in METRICS}
        for r in range(replays):
            for k in range(len(names)):
                draw = self._draw(rng, chances[k][0][rows[k]], chances[k][1][rows[k]], rows[k])
                for m in METRICS:
                    x = np.asarray(draw[m], float)
                    out[m][r, k] = x.sum()
                    out[m + "_sq"][r, k] = (x * x).sum()
        out["n"] = np.array([len(r) for r in rows])
        return out

    # ------------------------------------------------------------------------------- what no experiment can observe
    def potential(self, pages: dict[str, np.ndarray], replays: int = 40, seed: int = 0) -> pd.DataFrame:
        """Average outcome of every arm if ALL visitors had been in it: the truth an experiment estimates.

        The same luck is used for every arm (same draws), so the differences between arms are very precise.
        """
        rng = np.random.default_rng([SEED, self.start, 9000 + seed])
        n = len(self.users)
        chances = {name: self._chances(page) for name, page in pages.items()}
        keys = ["row_clicks", "started", "finished", "home_started", "home_finished", "minutes", "converted", "revenue", "saved", "activated"]
        total = {name: dict.fromkeys(keys, 0.0) for name in pages}
        for _ in range(replays):
            shared = {
                "start": rng.random((n, K)),
                "finish": rng.random((n, K)),
                "search": rng.poisson(ORGANIC_PER_VISIT * self.visits),
                "convert": rng.random(n),
                "annual": rng.random(n),
                "minutes": rng.lognormal(0, 0.35, n),
                "saved": rng.random(n),
                "first": rng.random(n),
                "replace": rng.random((n, 2)),
            }
            shared["search_done"] = rng.binomial(shared["search"], self.own_finish)
            for name, (look, finish) in chances.items():
                draw = self._draw(rng, look, finish, slice(None), shared)
                for key in keys:
                    total[name][key] += float(np.nanmean(draw[key]))
        table = pd.DataFrame(total).T / replays
        table["visits"] = self.visits.mean()
        return table
