"""An invented appliance retailer, two years of it: orders, what went wrong with them, and what customers wrote.

The simulator plays 330,000 orders. Each one may arrive late, be installed badly, break, be returned or need a
repair, with probabilities written down below. Customers who had something to say write a review or open a support
ticket, in words assembled by `textgen` from the phrase bank in `lexicon`. Because the text is written from the
order's story, the simulator knows what every text is about, whether it is a complaint, and which characters name a
product, a person or a date. None of that is exported: the company only sees the text, the stars and the labels its
own team gave to one text in twenty.

Four things were planted on purpose, to see which methods find them:

1. From March 2026 the South region's deliveries of large appliances go to a new contractor, and get late.
2. Dishwashers of one model (Tessaro DW-4120) sold from June to August 2026 leak.
3. On 1 September 2026 the return window for large appliances goes from 30 to 15 days and a restocking fee appears.
4. For two weeks of November 2025 the website's checkout fails for one order in seven.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import lexicon as lex
from . import policies, textgen as tg

SEED = 20271103
START, END = "2025-01-01", "2026-12-31"
N_ORDERS = 330_000
ASPECTS = lex.ASPECTS
A = {a: i for i, a in enumerate(ASPECTS)}
SENTIMENTS = ["negative", "neutral", "positive"]

# ---- what was planted --------------------------------------------------------------------------------------------
COURIER = dict(region="South", start="2026-03-01", late=0.36, mean_delay=6.5, damage=0.05, rude=0.06)
LEMON = dict(brand="Tessaro", code="DW-4120", start="2026-06-01", end="2026-08-31", defect=0.26)
POLICY = dict(date=policies.CHANGE, window_before=30, window_after=15, restock=0.15)
CHECKOUT_BUG = dict(start="2025-11-10", end="2025-11-24", rate=0.14)

# ---- how often things go wrong on an ordinary day ----------------------------------------------------------------
LATE = {"large": 0.09, "small": 0.06}  # share of deliveries at least one day late
MEAN_DELAY = 2.6
DAMAGE = {"large": 0.022, "small": 0.010}
RUDE = 0.02  # the driver left it outside, would not carry it in
INSTALL_BAD, INSTALL_GOOD = 0.075, 0.50
DEFECT = {"refrigerator": 0.045, "washer": 0.040, "dryer": 0.030, "dishwasher": 0.040, "range": 0.030, "microwave": 0.035, "vacuum": 0.055, "air conditioner": 0.045, "coffee machine": 0.050}
DISAPPOINTING, DELIGHT = 0.055, 0.46  # not a defect: loud, smaller than it looked; and the opposite
PRICE_DROP, MATCH_DENIED, FEE_SURPRISE, PROMO_FAIL, GOOD_DEAL = 0.05, 0.42, 0.022, 0.015, 0.20
WEB_BAD, WEB_GOOD = 0.05, 0.15
RETURN_CHANGE_OF_MIND, RETURN_IF_DEFECT = 0.035, 0.45
REFUND_SLOW = 0.16  # share of refunds that take longer than two weeks
WARRANTY_DENIED, WARRANTY_SLOW, WARRANTY_GOOD = 0.12, 0.30, 0.45

# ---- how a bad or good experience moves satisfaction (in units of the latent score) and the chance of buying again
HURT = {"delivery": -1.05, "installation": -1.15, "product": -1.55, "price": -0.70, "service": -1.00, "returns": -1.10, "warranty": -1.20, "website": -0.50}
PLEASE = {"delivery": 0.25, "installation": 0.30, "product": 0.50, "price": 0.25, "service": 0.40, "returns": 0.30, "warranty": 0.40, "website": 0.15}
REPURCHASE_BASE = 0.16  # buys again within 180 days
REPURCHASE = {"delivery": -0.35, "installation": -0.40, "product": -0.60, "price": -0.25, "service": -0.50, "returns": -0.40, "warranty": -0.50, "website": -0.15}  # log-odds, complaint
RECOVERY = 0.30  # log-odds back when support handled a problem well
MEMBER = 0.50

# ---- who writes, and what they mention -----------------------------------------------------------------------------
REVIEW_BASE, REVIEW_IF_BAD, REVIEW_IF_GREAT = 0.052, 0.113, 0.030
MENTION_BAD = {"delivery": 0.88, "installation": 0.88, "product": 0.92, "price": 0.70, "service": 0.85, "returns": 0.88, "warranty": 0.88, "website": 0.60}
MENTION_GOOD = {"delivery": 0.36, "installation": 0.42, "product": 0.58, "price": 0.32, "service": 0.55, "returns": 0.50, "warranty": 0.55, "website": 0.14}
SARCASM, SPANISH_CUSTOMERS, SPANISH_WRITES = 0.05, 0.06, 0.65
TICKET = {"delivery": 0.20, "installation": 0.28, "product": 0.28, "price": 0.15, "returns": 0.15, "warranty": 0.40, "website": 0.08}  # chance that a problem of each kind opens a ticket
QUESTION_TICKETS = 5_200  # tickets that only ask how a rule works
RESOLUTION_MEDIAN_H = {"delivery": 20, "installation": 30, "product": 46, "price": 14, "service": 26, "returns": 40, "warranty": 70, "website": 8, "question": 4}

# ---- what things cost the company, in dollars ---------------------------------------------------------------------
COST = dict(contact=6.5, late_credit=22.0, redelivery=45.0, damage=210.0, install_redo=130.0, defect=165.0, refund_admin=18.0, warranty_visit=140.0, margin_rate=0.22, repeat_margin=150.0)

# ---- the labelling team ----------------------------------------------------------------------------------------------
LABELLED = dict(queue=1_400, random_2025=500, random_h1=400, random_h2=700)  # 3,000 reviews, 5% of the texts
ANNOTATOR = {"A": dict(miss_second=0.14, confuse=0.05, sarcasm=0.15, mixed=0.14, slip=0.03), "B": dict(miss_second=0.26, confuse=0.09, sarcasm=0.38, mixed=0.22, slip=0.05)}
CONFUSABLE = {"returns": "warranty", "warranty": "returns", "delivery": "installation", "installation": "delivery", "service": "returns", "price": "returns", "website": "delivery", "product": "warranty"}


@dataclass
class World:
    """What the company can export, and `truth`: what only the simulator knows."""

    catalog: pd.DataFrame
    orders: pd.DataFrame
    reviews: pd.DataFrame
    tickets: pd.DataFrame
    labels: pd.DataFrame
    entities: pd.DataFrame
    entity_sample: pd.DataFrame
    csat: pd.DataFrame
    nps: pd.DataFrame
    ces: pd.DataFrame
    docs: pd.DataFrame
    questions: pd.DataFrame
    truth: dict


def day(text: str) -> np.datetime64:
    return np.datetime64(text, "D")


def _catalog(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for cat, info in tg.CATEGORIES.items():
        n = 7 if info["large"] else 6
        numbers = rng.choice(np.setdiff1d(np.arange(11, 99), [41]), size=n, replace=False) * 100 + rng.choice([10, 20, 30, 40, 50], size=n)  # 41xx is kept for the planted model
        for k in range(n):
            lo, hi = info["price"]
            rows.append(dict(category=cat, brand=tg.BRANDS[(k + len(rows)) % len(tg.BRANDS)], code=f"{info['code']}-{int(numbers[k])}", list_price=float(np.round(lo + (hi - lo) * (k + 0.5) / n + rng.normal(0, 20), -1) - 1),
                             large=info["large"], popularity=float(rng.gamma(4.0, 1.0))))  # fmt: skip
    cat = pd.DataFrame(rows)
    lemon = cat.index[(cat["category"] == "dishwasher")][2]  # the model that will leak
    cat.loc[lemon, ["brand", "code", "popularity"]] = [LEMON["brand"], LEMON["code"], cat["popularity"].max() * 1.6]
    cat.insert(0, "sku", np.arange(len(cat)))
    return cat


def _orders(rng: np.random.Generator, cat: pd.DataFrame) -> pd.DataFrame:
    """Every order and everything that happened to it. Columns ending in '_exp' are the experience per aspect: -1 bad, 0 nothing to say, +1 good."""
    n = N_ORDERS
    days = np.arange(day(START), day(END) + 1)
    month = days.astype("datetime64[M]").astype(int) % 12
    weight = np.array([0.92, 0.88, 0.97, 1.0, 1.04, 1.06, 1.05, 1.0, 0.98, 1.02, 1.32, 1.28])[month] * np.where((days.astype(int) + 3) % 7 >= 5, 1.18, 1.0)
    weight = weight * (1 + 0.10 * (days >= day("2026-01-01")))  # the business grows a little
    date = np.sort(rng.choice(days, size=n, p=weight / weight.sum()))
    m = date.astype("datetime64[M]").astype(int) % 12
    region_names = list(tg.REGIONS)
    region = rng.choice(len(region_names), size=n, p=[0.22, 0.24, 0.20, 0.18, 0.16])
    city = np.array([tg.REGIONS[r] for r in region_names])[region, rng.integers(0, 3, size=n)]
    channel = rng.choice(["web", "app", "store", "phone"], size=n, p=[0.46, 0.16, 0.32, 0.06])
    # what was bought: air conditioners sell in summer
    season = np.ones((n, len(cat)))
    is_ac = (cat["category"] == "air conditioner").to_numpy()
    season[:, is_ac] = np.where(np.isin(m, [4, 5, 6, 7]), 2.6, 0.45)[:, None]
    p = cat["popularity"].to_numpy()[None, :] * season
    sku = (rng.random(n)[:, None] > np.cumsum(p / p.sum(1, keepdims=True), axis=1)).sum(1).clip(0, len(cat) - 1)
    category, brand, code, large = (cat[c].to_numpy()[sku] for c in ("category", "brand", "code", "large"))
    paid = np.round(cat["list_price"].to_numpy()[sku] * rng.choice([1.0, 0.95, 0.9, 0.85, 0.8], size=n, p=[0.52, 0.16, 0.16, 0.10, 0.06]), 0)
    customers = int(n * 0.72)
    customer = rng.integers(0, customers, size=n)
    member = (np.random.default_rng([SEED, 2]).random(customers) < 0.18)[customer]
    install_p = np.array([tg.CATEGORIES[c]["install"] for c in cat["category"]])[sku]
    installed = rng.random(n) < install_p
    promised = date + np.where(large, rng.integers(3, 11, size=n), rng.integers(2, 6, size=n)).astype("timedelta64[D]")

    exp = np.zeros((n, len(ASPECTS)), dtype=np.int8)
    u = lambda: rng.random(n)  # noqa: E731
    # -- delivery
    courier = (region == region_names.index(COURIER["region"])) & (date >= day(COURIER["start"])) & large
    late_p = np.where(courier, COURIER["late"], np.where(large, LATE["large"], LATE["small"]))
    late = u() < late_p
    delay = np.where(late, rng.geometric(1 / np.where(courier, COURIER["mean_delay"], MEAN_DELAY), size=n), 0)
    damaged = u() < np.where(courier, COURIER["damage"], np.where(large, DAMAGE["large"], DAMAGE["small"]))
    rude = u() < np.where(courier, COURIER["rude"], RUDE)
    delivered = promised + delay.astype("timedelta64[D]")
    exp[:, A["delivery"]] = np.where((delay >= 2) | damaged | rude, -1, np.where((delay == 0) & (u() < 0.55), 1, 0))
    # -- installation
    bad_install = installed & (u() < INSTALL_BAD * np.where(courier, 1.6, 1.0))
    exp[:, A["installation"]] = np.where(bad_install, -1, np.where(installed & (u() < INSTALL_GOOD), 1, 0))
    # -- product
    lemon = (code == LEMON["code"]) & (date >= day(LEMON["start"])) & (date <= day(LEMON["end"]))
    defect_p = np.array([DEFECT[c] for c in cat["category"]])[sku]
    defect = u() < np.where(lemon, LEMON["defect"], defect_p)
    fail_after = np.where(defect, np.minimum(rng.exponential(26, size=n), 150).round() * (u() > 0.18), 0)  # 0 days: dead on arrival
    disappointing = ~defect & (u() < DISAPPOINTING)
    exp[:, A["product"]] = np.where(defect | disappointing, -1, np.where(u() < DELIGHT, 1, 0))
    # -- price and fees
    drop = u() < PRICE_DROP
    denied_match = drop & (u() < MATCH_DENIED)
    surprise = (u() < FEE_SURPRISE) | ((channel != "store") & (u() < PROMO_FAIL))
    exp[:, A["price"]] = np.where(denied_match | surprise, -1, np.where((drop & ~denied_match) | (u() < GOOD_DEAL * (1 + (paid < cat["list_price"].to_numpy()[sku]))), 1, 0))
    # -- website and app
    online = np.isin(channel, ["web", "app"])
    bug = online & (date >= day(CHECKOUT_BUG["start"])) & (date <= day(CHECKOUT_BUG["end"]))
    exp[:, A["website"]] = np.where(online & (u() < np.where(bug, CHECKOUT_BUG["rate"] + WEB_BAD, WEB_BAD)), -1, np.where(online & (u() < WEB_GOOD), 1, 0))
    # -- returns: who sends it back, and how that goes
    window = np.where(large, np.where(date >= day(POLICY["date"]), POLICY["window_after"], POLICY["window_before"]), 30)
    wants_back = (defect & (u() < RETURN_IF_DEFECT)) | (u() < RETURN_CHANGE_OF_MIND) | (disappointing & (u() < 0.30))
    asked_after = np.where(defect, fail_after + rng.integers(1, 6, size=n), rng.integers(2, 26, size=n))
    refused = wants_back & (asked_after > window) & ~(defect & (fail_after <= 30))
    returned = wants_back & ~refused
    fee = returned & large & (date >= day(POLICY["date"])) & ~defect & (u() < 0.85)
    refund_days = np.where(returned, np.where(u() < REFUND_SLOW, rng.integers(15, 46, size=n), rng.integers(3, 11, size=n)), 0)
    exp[:, A["returns"]] = np.where(refused | fee | (refund_days > 14), -1, np.where(returned & (u() < 0.62), 1, 0))
    # -- warranty and repairs: a defect that was not returned becomes a claim
    claim = defect & ~returned & (u() < 0.80)
    outcome = u()
    claim_bad = claim & (outcome < WARRANTY_DENIED + WARRANTY_SLOW)
    repair_wait = np.where(claim, np.where(outcome < WARRANTY_DENIED + WARRANTY_SLOW, rng.integers(12, 50, size=n), rng.integers(2, 9, size=n)), 0)
    exp[:, A["warranty"]] = np.where(claim_bad, -1, np.where(claim & (outcome > 1 - WARRANTY_GOOD), 1, 0))

    o = pd.DataFrame(dict(order_id=np.arange(100_000, 100_000 + n) * 2 + 13, customer_id=customer, order_date=date, region=np.array(region_names)[region], city=city, channel=channel, sku=sku, category=category,
                          brand=brand, code=code, large=large, paid=paid, member=member, installation=installed, promised=promised, delivered=delivered, delay_days=delay, damaged=damaged, returned=returned,
                          return_refused=refused, restocking_fee=np.where(fee, np.round(paid * POLICY["restock"]), 0.0), refund_days=refund_days, warranty_claim=claim, repair_wait_days=repair_wait))  # fmt: skip
    hidden = pd.DataFrame(dict(defect=defect, fail_after=fail_after, disappointing=disappointing, rude=rude, bad_install=bad_install, denied_match=denied_match, surprise_fee=surprise, lemon=lemon, courier=courier,
                               bug=bug, asked_after=asked_after))  # fmt: skip
    return o, exp, hidden


def _support(rng: np.random.Generator, o: pd.DataFrame, exp: np.ndarray, hidden: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Which problems open a ticket, how support handles it, and what that does to the 'service' experience."""
    n = len(o)
    rows = []
    for a in ("delivery", "installation", "product", "price", "returns", "warranty", "website"):
        bad = exp[:, A[a]] == -1
        opened = bad & (rng.random(n) < TICKET[a])
        if a == "returns":  # people also write just to start a return
            opened |= o["returned"].to_numpy() & (rng.random(n) < 0.10)
        idx = np.flatnonzero(opened)
        rows.append(pd.DataFrame(dict(order_pos=idx, topic=a)))
    t = pd.concat(rows, ignore_index=True)
    t = t.sample(frac=1.0, random_state=int(rng.integers(1 << 30))).drop_duplicates("order_pos").sort_values("order_pos").reset_index(drop=True)  # one ticket per order: the worst problem wins at random
    k = len(t)
    pos = t["order_pos"].to_numpy()
    delivered = o["delivered"].to_numpy()[pos]
    lag = {"delivery": 0, "installation": 2, "product": 0, "price": 12, "returns": 14, "warranty": 6, "website": -3}
    base = np.where(t["topic"].isin(["product", "warranty"]), delivered + hidden["fail_after"].to_numpy()[pos].astype("timedelta64[D]"), delivered)
    base = np.where(t["topic"] == "delivery", o["promised"].to_numpy()[pos] + np.minimum(o["delay_days"].to_numpy()[pos], 2).astype("timedelta64[D]"), base)
    created = base + (t["topic"].map(lag).to_numpy() + rng.integers(0, 4, size=k)).astype("timedelta64[D]")
    # the South region's queue backs up while its deliveries are late
    crisis = hidden["courier"].to_numpy()[pos] & (t["topic"] == "delivery").to_numpy()
    median = t["topic"].map(RESOLUTION_MEDIAN_H).to_numpy() * np.where(crisis, 1.9, 1.0)
    hours = median * np.exp(rng.normal(0, 0.75, size=k))
    contacts = 1 + rng.poisson(np.clip(hours / 62, 0.10, 3.0))
    hold = np.clip(rng.lognormal(np.log(14), 0.8, size=k) * np.where(crisis, 2.2, 1.0), 1, 240)
    handled_badly = rng.random(k) < np.clip(0.12 + 0.17 * (contacts - 1) + 0.0022 * hold, 0, 0.85)
    handled_well = ~handled_badly & (rng.random(k) < 0.55)
    service = np.zeros(len(o), dtype=np.int8)
    service[pos] = np.where(handled_badly, -1, np.where(handled_well, 1, 0))
    t = t.assign(created=created, resolution_hours=np.round(hours, 1), contacts=contacts, hold_minutes=np.round(hold), handled_well=handled_well, handled_badly=handled_badly)
    return t, service


# ---------------------------------------------------------------------------------------------------------------
# From an order's story to a text
# ---------------------------------------------------------------------------------------------------------------
def _writers(n: int) -> dict[str, np.ndarray]:
    """How each customer types: drawn once per customer."""
    r = np.random.default_rng([SEED, 3])
    return dict(typo=np.where(r.random(n) < 0.42, 0.0, np.clip(r.beta(1.2, 10, size=n) * 0.5, 0, 0.25)), no_apostrophes=r.random(n) < 0.22, lower=r.random(n) < 0.14, shouts=r.random(n) < 0.03,
                abbreviates=r.random(n) < 0.06, emphatic=r.random(n) < 0.12, emoji=r.random(n) < 0.06, spanish=r.random(n) < SPANISH_CUSTOMERS)  # fmt: skip


def _writer(w: dict, c: int, angry: bool) -> tg.Writer:
    return tg.Writer(float(w["typo"][c]), bool(w["no_apostrophes"][c]), bool(w["lower"][c]), bool(w["shouts"][c]) and angry, bool(w["abbreviates"][c]), bool(w["emphatic"][c]), bool(w["emoji"][c]))


def _sentiment(mentions: list[tuple[str, int]]) -> int:
    """What the words say overall: 0 negative, 1 neutral or mixed, 2 positive. A complaint weighs more than a compliment."""
    score = sum(0.6 if pol > 0 else -1.0 for _, pol in mentions)
    return 0 if score <= -0.5 else (2 if score >= 0.5 else 1)


def _review_text(story: tg.Story, mentions: list[tuple[str, int, bool]], mood: int, writer: tg.Writer, rng: np.random.Generator, spanish: bool, extras: dict) -> tuple[str, list, int]:
    """Assemble a review. Returns the text, the characters of every named thing, and how many clauses name no subject."""
    clauses, implicit = [], 0
    tone = ("neg", "neu", "pos")[mood]
    if spanish:
        for aspect, pol, _ in mentions[:2]:
            bank = lex.SPANISH[aspect][0 if pol < 0 else 1]
            piece = tg.clause(bank[int(rng.integers(len(bank)))], story, rng)
            if clauses and pol != last and rng.random() < 0.6:
                piece = [[str(rng.choice(lex.SPANISH_CONTRAST)).capitalize() + " ", None]] + tg.lower_first(piece)
            clauses.append(piece)
            last = pol
        if not mentions or rng.random() < 0.3:
            bank = lex.SPANISH_GENERIC[tone]
            clauses.append(tg.clause(bank[int(rng.integers(len(bank)))], story, rng))
        return (*tg.join(clauses), 0)
    if rng.random() < 0.28:
        clauses.append(tg.clause(lex.CONTEXT[int(rng.integers(len(lex.CONTEXT)))], story, rng))
    last, detailed = None, False
    for aspect, pol, sarcastic in mentions:
        bank = lex.SARCASM[aspect] if sarcastic else (lex.NEG[aspect] if pol < 0 else lex.POS[aspect])
        picks = [int(rng.integers(len(bank)))]
        if pol < 0 and not sarcastic and not detailed and aspect != "product" and rng.random() < 0.40:  # the main complaint gets a second sentence (a product has one fault, not two)
            picks.append(int(rng.integers(len(bank))))
            detailed = True
        for k in dict.fromkeys(picks):
            implicit += bank[k].startswith("~")
            piece = tg.clause(bank[k], story, rng)
            if last is not None and pol != last and rng.random() < 0.6:
                piece = [[tg.cap(str(rng.choice(lex.CONTRAST))) + " ", None]] + tg.lower_first(piece)
            clauses.append(piece)
            last = pol
    if not mentions:
        bank = lex.GENERIC[tone]
        for k in dict.fromkeys(rng.integers(len(bank), size=1 + (rng.random() < 0.25)).tolist()):
            clauses.append(tg.clause(bank[k], story, rng))
    elif rng.random() < 0.35:
        bank = lex.CLOSERS[tone]
        clauses.append(tg.clause(bank[int(rng.integers(len(bank)))], story, rng))
    if extras.get("contact"):
        clauses.append([[extras["contact"], None]])
    clauses = [tg.scuff(c, writer, rng, tone) if k == len(clauses) - 1 else tg.scuff(c, tg.Writer(writer.typo_rate, writer.no_apostrophes, writer.lower_case, writer.shouts, writer.abbreviates, writer.emphatic, False), rng, tone)
               for k, c in enumerate(clauses)]  # fmt: skip
    if extras.get("injection"):
        clauses.append([[extras["injection"], None]])
    if extras.get("html"):  # the review form of the old mobile app stored markup
        clauses = [[[t.replace("'", "&#39;") if g is None else t, g] for t, g in c] + ([["<br>", None]] if k < len(clauses) - 1 else []) for k, c in enumerate(clauses)]
    return (*tg.join(clauses), implicit)


def _messages(o: pd.DataFrame, exp: np.ndarray, hidden: pd.DataFrame, t: pd.DataFrame, rulebook: policies.Rulebook):
    """Reviews and tickets, with the answer key for each."""
    rng = np.random.default_rng([SEED, 4])
    n = len(o)
    w = _writers(int(o["customer_id"].max()) + 1)
    customer = o["customer_id"].to_numpy()
    bad, good = (exp == -1), (exp == 1)
    satisfaction = 0.55 + (bad * np.array([HURT[a] for a in ASPECTS])).sum(1) + (good * np.array([PLEASE[a] for a in ASPECTS])).sum(1) + rng.normal(0, 0.5, size=n)
    writes = rng.random(n) < REVIEW_BASE + REVIEW_IF_BAD * bad.any(1) + REVIEW_IF_GREAT * (good.sum(1) >= 2) + 0.013 * np.isin(o["channel"], ["web", "app"])
    ticket_of = pd.Series(np.arange(len(t)), index=t["order_pos"].to_numpy())
    end = day(END)
    people = np.array(tg.PEOPLE)

    col = {c: o[c].to_numpy() for c in ("category", "brand", "code", "city", "order_id", "delay_days", "refund_days", "repair_wait_days", "paid", "restocking_fee")}
    promised = o["promised"].to_numpy().astype("datetime64[D]")
    t_hold, t_contacts = t["hold_minutes"].to_numpy(), t["contacts"].to_numpy()

    def story_of(i: int, r: np.random.Generator, owned: float) -> tg.Story:
        k = ticket_of.get(i)
        return tg.Story(col["category"][i], col["brand"][i], col["code"][i], col["city"][i], int(col["order_id"][i]), promised[i], late_days=float(col["delay_days"][i]), owned_days=owned,
                        waiting_days=float(col["refund_days"][i] or col["repair_wait_days"][i] or r.integers(6, 30)), paid=float(col["paid"][i]), amount=float(np.round(col["paid"][i] * r.uniform(0.06, 0.2), -1) + 9),
                        fee=float(col["restocking_fee"][i] or r.choice([29, 39, 49, 59, 79, 89, 99, 129])), refund=float(col["paid"][i] - col["restocking_fee"][i]), hold_minutes=float(t_hold[k]) if k is not None else float(r.integers(15, 90)),
                        contacts=int(t_contacts[k]) + 1 if k is not None else int(r.integers(2, 5)), person=str(people[int(r.integers(len(people)))]))  # fmt: skip

    # ---- reviews
    rows, truth, spans = [], [], []
    delivered = o["delivered"].to_numpy().astype("datetime64[D]")
    fail_after = hidden["fail_after"].to_numpy()
    for i in np.flatnonzero(writes):
        r = np.random.default_rng([SEED, 5, int(i)])
        wait = max(fail_after[i] if bad[i, A["product"]] else 0, o["refund_days"].iat[i] * 0.7 if bad[i, A["returns"]] else 0, o["repair_wait_days"].iat[i] * 0.8 if bad[i, A["warranty"]] else 0)
        when = delivered[i] + np.timedelta64(int(wait + r.geometric(1 / 6.0)), "D")
        if when > end:
            continue
        mentions = [(a, -1, bool(r.random() < SARCASM)) for a in ASPECTS if bad[i, A[a]] and r.random() < MENTION_BAD[a]]
        praise = [(a, 1, False) for a in ASPECTS if good[i, A[a]] and r.random() < MENTION_GOOD[a]]
        r.shuffle(praise)
        mentions = (mentions + praise)[:4]
        if r.random() < 0.35:
            r.shuffle(mentions)
        c = int(customer[i])
        spanish = bool(w["spanish"][c]) and r.random() < SPANISH_WRITES
        mood = _sentiment([(a, p) for a, p, _ in mentions]) if mentions else (0 if satisfaction[i] < -0.2 else (2 if satisfaction[i] > 0.75 else 1))
        extras = {}
        if r.random() < 0.025 and not spanish:
            extras["contact"] = str(r.choice([f"Call me at 555-01{int(r.integers(10, 99))}.", f"You can reach me at {str(people[int(r.integers(30))]).lower()}{int(r.integers(10, 99))}@example.com."]))
        if mood == 0 and r.random() < 0.004 and not spanish:
            extras["injection"] = str(r.choice(lex.INJECTION))
        if o["channel"].iat[i] == "app" and when < day("2025-07-01") and r.random() < 0.35:
            extras["html"] = True
        text, ents, implicit = _review_text(story_of(i, r, float(max(1, (when - delivered[i]).astype(int)))), mentions, mood, _writer(w, c, mood == 0), r, spanish, extras)
        u = satisfaction[i] + r.normal(0, 0.45)
        stars = 1 + int(u > -0.85) + int(u > -0.42) + int(u > 0.08) + int(u > 0.52)
        misclick = r.random() < 0.02
        stars = 6 - stars if misclick else stars
        flags = np.zeros(len(ASPECTS), dtype=np.int8)
        for a, p, _ in mentions:
            flags[A[a]] = p
        rows.append(dict(order_pos=int(i), order_id=int(o["order_id"].iat[i]), customer_id=c, date=when, stars=stars, text=text))
        truth.append(dict(sentiment=mood, **{a: int(flags[A[a]]) for a in ASPECTS}, sarcasm=any(s for _, _, s in mentions), implicit=int(implicit), spanish=spanish, spam=False, duplicate=False, injection="injection" in extras,
                          contact="contact" in extras, html="html" in extras, misclick=bool(misclick), n_mentions=len(mentions)))  # fmt: skip
        spans.append(ents)
    reviews, rtruth = pd.DataFrame(rows), pd.DataFrame(truth)
    # spam, and reviews posted twice
    k_spam, k_dup = int(0.011 * len(reviews)), int(0.008 * len(reviews))
    days = np.arange(day(START), end + 1)
    spam_story = tg.Story("vacuum", "Halden", "VC-0000", "Marlow", 0, day(START))
    spam = pd.DataFrame(dict(order_pos=-1, order_id=pd.NA, customer_id=rng.integers(900_000, 900_200, size=k_spam), date=rng.choice(days, size=k_spam), stars=5,
                             text=[tg.join([tg.clause(str(rng.choice(lex.SPAM)), spam_story, rng)])[0] for _ in range(k_spam)]))  # fmt: skip
    dup_of = rng.choice(len(reviews), size=k_dup, replace=False)
    dup = reviews.iloc[dup_of].copy()
    blank = dict(sentiment=1, **{a: 0 for a in ASPECTS}, sarcasm=False, implicit=0, spanish=False, spam=True, duplicate=False, injection=False, contact=False, html=False, misclick=False, n_mentions=0)
    rtruth = pd.concat([rtruth, pd.DataFrame([blank] * k_spam), rtruth.iloc[dup_of].assign(duplicate=True)], ignore_index=True)
    spans = spans + [[] for _ in range(k_spam)] + [spans[j] for j in dup_of]
    reviews = pd.concat([reviews, spam, dup], ignore_index=True)
    order = np.argsort(reviews["date"].to_numpy(), kind="stable")
    reviews, rtruth, spans = reviews.iloc[order].reset_index(drop=True), rtruth.iloc[order].reset_index(drop=True), [spans[j] for j in order]
    reviews.insert(0, "review_id", np.arange(len(reviews)) + 500_000)

    # ---- tickets: problems, follow-up complaints, and questions about the rules
    rows, truth, tspans = [], [], []
    for k in range(len(t)):
        i = int(t["order_pos"].iat[k])
        r = np.random.default_rng([SEED, 6, k])
        topic = t["topic"].iat[k]
        when = t["created"].iat[k].to_datetime64().astype("datetime64[D]")
        if when > end or when < day(START):
            continue
        st = story_of(i, r, float(max(1, fail_after[i] or r.integers(3, 40))))
        c = int(customer[i])
        spanish = bool(w["spanish"][c]) and r.random() < 0.25
        clauses = [tg.clause(lex.TICKETS[topic][int(r.integers(len(lex.TICKETS[topic])))], st, r)]
        if r.random() < 0.35:
            clauses.append(tg.clause(lex.NEG[topic][int(r.integers(len(lex.NEG[topic])))], st, r))
        if spanish:
            clauses = [tg.clause(lex.SPANISH[topic][0][int(r.integers(len(lex.SPANISH[topic][0])))], st, r), [[f"Pedido KB-{int(o['order_id'].iat[i])}.", None]]]
        text, ents = tg.join([tg.scuff(cl, _writer(w, c, False), r) for cl in clauses] if not spanish else clauses)
        rows.append(dict(order_pos=i, order_id=int(o["order_id"].iat[i]), customer_id=c, created=when, text=text, resolution_hours=float(t["resolution_hours"].iat[k]), contacts=int(t["contacts"].iat[k]), hold_minutes=float(t["hold_minutes"].iat[k]),
                         region=o["region"].iat[i]))  # fmt: skip
        truth.append(dict(topic=topic, question=False, question_id=-1, spanish=spanish, handled_badly=bool(t["handled_badly"].iat[k]), handled_well=bool(t["handled_well"].iat[k])))
        tspans.append(ents)
        if t["handled_badly"].iat[k] and r.random() < 0.30:  # a second message, about the handling itself
            again = when + np.timedelta64(int(1 + t["resolution_hours"].iat[k] // 30), "D")
            if again <= end:
                text2, ents2 = tg.join([tg.scuff(tg.clause(lex.TICKETS["service"][int(r.integers(len(lex.TICKETS["service"])))], st, r), _writer(w, c, True), r)])
                rows.append(dict(order_pos=i, order_id=int(o["order_id"].iat[i]), customer_id=c, created=again, text=text2, resolution_hours=float(np.round(RESOLUTION_MEDIAN_H["service"] * np.exp(r.normal(0, 0.7)), 1)), contacts=int(1 + r.poisson(1.0)),
                                 hold_minutes=float(r.integers(5, 60)), region=o["region"].iat[i]))  # fmt: skip
                truth.append(dict(topic="service", question=False, question_id=-1, spanish=False, handled_badly=False, handled_well=False))
                tspans.append(ents2)
    # questions: asked by anybody, about the rules; after the return rules change, people ask about them more
    q = rulebook.questions
    area = rulebook.docs.set_index("doc_id")["area"].reindex(q["doc_id"]).to_numpy()
    topic_of = np.where(q["kind"].isin(["error_code", "maintenance", "clearance", "recall_notice"]), "product", np.where(q["kind"].isin(["store_hours", "support_hours", "spanish_hours"]), "service",
                        pd.Series(area).map({"Returns": "returns", "Delivery": "delivery", "Installation": "installation", "Warranty": "warranty", "Money": "price", "Help": "website"}).fillna("service").to_numpy()))  # fmt: skip
    popular = np.where(q["kind"].isin(["return_window", "restocking_fee", "delivery_fee", "delivery_free", "install_fee", "refund_card", "warranty_years", "match_days", "damage_report", "express_fee"]), 4.0, 1.0)
    popular = np.where(q["answerable"], popular, 0.6)
    weights_day = np.ones(len(days)) * (1 + 0.10 * (days >= day("2026-01-01")))
    when_all = np.sort(rng.choice(days, size=QUESTION_TICKETS, p=weights_day / weights_day.sum()))
    returns_q = q["kind"].isin(["return_window", "restocking_fee", "pickup_fee"]).to_numpy()
    for k, when in enumerate(when_all):
        r = np.random.default_rng([SEED, 7, k])
        p = popular * np.where(returns_q & (when >= day(POLICY["date"])), 3.0, 1.0)
        j = int(r.choice(len(q), p=p / p.sum()))
        c = int(r.integers(0, len(w["typo"])))
        writer = tg.Writer(float(w["typo"][c]) * 0.6, bool(w["no_apostrophes"][c]), bool(w["lower"][c]))
        lead = str(r.choice(["", "", "", "Hi, ", "Hello, ", "Quick question: ", "Before I order: "]))
        text = tg.join([tg.scuff([[lead + (q["text"].iat[j][:1].lower() + q["text"].iat[j][1:] if lead else q["text"].iat[j]), None]], writer, r)])[0]
        rows.append(dict(order_pos=-1, order_id=pd.NA, customer_id=c, created=when, text=text, resolution_hours=float(np.round(RESOLUTION_MEDIAN_H["question"] * np.exp(r.normal(0, 0.8)), 1)), contacts=1, hold_minutes=float(r.integers(1, 25)),
                         region=str(r.choice(list(tg.REGIONS)))))  # fmt: skip
        truth.append(dict(topic=str(topic_of[j]), question=True, question_id=int(q["question_id"].iat[j]), spanish=q["lang"].iat[j] == "es", handled_badly=False, handled_well=True))
        tspans.append([])
    tickets, ttruth = pd.DataFrame(rows), pd.DataFrame(truth)
    order = np.argsort(tickets["created"].to_numpy(), kind="stable")
    tickets, ttruth, tspans = tickets.iloc[order].reset_index(drop=True), ttruth.iloc[order].reset_index(drop=True), [tspans[j] for j in order]
    r = np.random.default_rng([SEED, 8])
    said = ttruth["topic"].to_numpy().copy()
    slip = r.random(len(said))
    said = np.where(slip < 0.07, "other", np.where(slip < 0.18, pd.Series(said).map(CONFUSABLE).fillna("other").to_numpy(), said))  # the agent picks the category from a drop-down, in a hurry
    tickets.insert(0, "ticket_id", np.arange(len(tickets)) + 800_000)
    tickets["category"] = said
    tickets["channel"] = r.choice(["email", "chat", "phone"], size=len(tickets), p=[0.40, 0.36, 0.24])
    tickets["first_contact_resolution"] = tickets["contacts"] == 1
    spans = _complete_key(reviews["text"].tolist(), spans, rtruth["spam"].to_numpy())
    tspans = _complete_key(tickets["text"].tolist(), tspans, np.zeros(len(tickets), bool))
    return reviews, rtruth, spans, tickets, ttruth, tspans, satisfaction


_BRAND = "|".join(tg.BRANDS)
_CITY = "|".join(c for cities in tg.REGIONS.values() for c in cities)
_FIXED = [
    ("ORDER", re.compile(r"#?\bKB[- ]?\d{6}\b|#\d{6}\b", re.I)),
    ("PRODUCT", re.compile(rf"\b(?:{_BRAND})\b", re.I)),
    ("LOCATION", re.compile(rf"\b(?:{_CITY})\b", re.I)),
    ("DATE", re.compile(r"\b(?:last )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)),
]


def _complete_key(texts: list[str], spans: list[list], skip: np.ndarray) -> list[list]:
    """Most named things reach a text through a slot, which records its characters. A few arrive inside a fixed phrase
    (the brand in a question about a warranty, the order number of a ticket in Spanish, the weekday in 'ordered Monday').
    Brands, cities, order numbers and weekdays cannot appear in a text by accident, so those are added to the key here.
    Spam carries no key: the annotation guide says to flag it and move on."""
    out = []
    for text, known, spam in zip(texts, spans, skip):
        known = [tuple(k) for k in known]
        if not spam:
            for kind, pattern in _FIXED:
                for m in pattern.finditer(text):
                    if not any(m.start() < e and s < m.end() for s, e, _ in known):
                        known.append((m.start(), m.end(), kind))
        out.append(sorted(known))
    return out


# ---------------------------------------------------------------------------------------------------------------
# What the company's own people add: labels on one review in twenty, and three surveys
# ---------------------------------------------------------------------------------------------------------------
def _labels(reviews: pd.DataFrame, rtruth: pd.DataFrame, spans: list, tickets: pd.DataFrame, tspans: list) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two annotators read 3,000 reviews: overall sentiment, and which of the eight things the customer complains about."""
    rng = np.random.default_rng([SEED, 9])
    date = reviews["date"].to_numpy().astype("datetime64[D]")
    y25, h1, h2 = date < day("2026-01-01"), (date >= day("2026-01-01")) & (date < day("2026-07-01")), date >= day("2026-07-01")
    low = y25 & (reviews["stars"].to_numpy() <= 2)
    queue = rng.choice(np.flatnonzero(low), size=int(LABELLED["queue"] * 0.88), replace=False)  # the complaints queue: mostly one and two stars
    queue = np.concatenate([queue, rng.choice(np.setdiff1d(np.flatnonzero(y25), queue), size=LABELLED["queue"] - len(queue), replace=False)])
    r25 = rng.choice(np.setdiff1d(np.flatnonzero(y25), queue), size=LABELLED["random_2025"], replace=False)
    rh1, rh2 = rng.choice(np.flatnonzero(h1), size=LABELLED["random_h1"], replace=False), rng.choice(np.flatnonzero(h2), size=LABELLED["random_h2"], replace=False)
    chosen = np.concatenate([queue, r25, rh1, rh2])
    batch = np.repeat(["complaints queue 2025", "random 2025", "random first half 2026", "random second half 2026"], [len(queue), len(r25), len(rh1), len(rh2)])
    complaints = (rtruth[ASPECTS].to_numpy() < 0).astype(int)
    praise = rtruth[ASPECTS].to_numpy() > 0
    out = {}
    for who, prof in ANNOTATOR.items():
        sent, flags, spam = np.zeros(len(chosen), int), np.zeros((len(chosen), len(ASPECTS)), int), np.zeros(len(chosen), bool)
        for k, i in enumerate(chosen):
            t = rtruth.iloc[i]
            if t.spam:
                spam[k], sent[k] = rng.random() < 0.97, 1
                continue
            s = int(t.sentiment)
            misread = bool(t.sarcasm) and rng.random() < prof["sarcasm"]
            mixed = complaints[i].any() and praise[i].any()
            if misread:
                s = 2
            elif mixed and rng.random() < prof["mixed"]:
                s = int(np.clip(s + (rng.choice([-1, 1]) if s == 1 else (1 - s)), 0, 2))
            elif rng.random() < prof["slip"]:
                s = int(np.clip(s + rng.choice([-1, 1]), 0, 2))
            sent[k] = s
            mine = np.flatnonzero(complaints[i])
            for n_seen, a in enumerate(rng.permutation(mine)):
                if misread or (n_seen > 0 and rng.random() < prof["miss_second"]):
                    continue
                if rng.random() < prof["confuse"]:
                    a = A[CONFUSABLE[ASPECTS[a]]]
                flags[k, a] = 1
            for a in np.flatnonzero(praise[i]):  # praise read as a complaint, now and then
                if rng.random() < 0.015:
                    flags[k, a] = 1
        out[who] = (sent, flags, spam)
    (sa, fa, pa), (sb, fb, pb) = out["A"], out["B"]
    truth_s, truth_f = rtruth["sentiment"].to_numpy()[chosen], complaints[chosen]
    senior = rng.random(len(chosen)) < 0.85  # where the two disagree a senior decides, and is right most of the time
    final_s = np.where(sa == sb, sa, np.where(senior, truth_s, sa))
    final_f = np.where(fa == fb, fa, np.where((rng.random(fa.shape) < 0.85), truth_f, fa))
    labels = pd.DataFrame(dict(review_id=reviews["review_id"].to_numpy()[chosen], batch=batch, sentiment_a=np.array(SENTIMENTS)[sa], sentiment_b=np.array(SENTIMENTS)[sb], sentiment=np.array(SENTIMENTS)[final_s], spam=pa | pb))
    for j, a in enumerate(ASPECTS):
        labels[f"a_{a}"], labels[f"b_{a}"], labels[a] = fa[:, j], fb[:, j], final_f[:, j]
    # the same team marked the named things (products, people, places, dates, amounts, order numbers) in those reviews and in 2,000 tickets; a few are missed
    created = tickets["created"].to_numpy().astype("datetime64[D]")
    t25, th1, th2 = np.flatnonzero(created < day("2026-01-01")), np.flatnonzero((created >= day("2026-01-01")) & (created < day("2026-07-01"))), np.flatnonzero(created >= day("2026-07-01"))
    picked = np.concatenate([rng.choice(t25, size=1_000, replace=False), rng.choice(th1, size=400, replace=False), rng.choice(th2, size=600, replace=False)])
    rows, marked = [], []
    for source, ids, texts, where, chosen_rows in (("review", reviews["review_id"].to_numpy(), reviews["text"].to_numpy(), spans, chosen), ("ticket", tickets["ticket_id"].to_numpy(), tickets["text"].to_numpy(), tspans, picked)):
        for i in chosen_rows:
            marked.append(dict(source=source, text_id=int(ids[i])))
            for s, e, g in where[i]:
                if rng.random() > 0.03:
                    rows.append(dict(source=source, text_id=int(ids[i]), start=s, end=e, type=g, text=texts[i][s:e]))
    return labels.sort_values("review_id").reset_index(drop=True), pd.DataFrame(rows), pd.DataFrame(marked)


def _surveys(o: pd.DataFrame, exp: np.ndarray, satisfaction: np.ndarray, tickets: pd.DataFrame):
    rng = np.random.default_rng([SEED, 10])
    n = len(o)
    bad, good = exp == -1, exp == 1
    # CSAT: asked three days after delivery, so it knows about the delivery and the purchase, not about what breaks later
    early = [A[a] for a in ("delivery", "installation", "price", "website")]
    e = 0.62 + (bad[:, early] * np.array([HURT[ASPECTS[a]] for a in early])).sum(1) + (good[:, early] * np.array([PLEASE[ASPECTS[a]] for a in early])).sum(1) + rng.normal(0, 0.55, size=n)
    answers = rng.random(n) < np.clip(0.13 + 0.09 * np.abs(e - 0.7), 0, 0.6)
    csat = pd.DataFrame(dict(order_id=o["order_id"], date=o["delivered"] + pd.Timedelta(days=3), score=1 + (e > -0.9).astype(int) + (e > -0.3) + (e > 0.25) + (e > 0.75)))[answers]
    csat = csat[csat["date"] <= END].reset_index(drop=True)
    # NPS: a sample of the quarter's customers, asked at the end of the quarter
    quarter = o["delivered"].dt.to_period("Q")
    rows = []
    for q, idx in o.groupby(quarter).indices.items():
        if q.end_time > pd.Timestamp(END) + pd.Timedelta(days=1):
            continue
        pick = rng.choice(idx, size=min(12_000, len(idx)), replace=False)
        u = satisfaction[pick] + rng.normal(0, 0.45, size=len(pick))
        score = np.clip(np.round(7.45 + 1.75 * u + rng.normal(0, 1.1, size=len(pick))), 0, 10).astype(int)
        rows.append(pd.DataFrame(dict(customer_id=o["customer_id"].to_numpy()[pick], region=o["region"].to_numpy()[pick], quarter=str(q), score=score, answered=rng.random(len(pick)) < np.clip(0.16 + 0.10 * np.abs(u - 0.8), 0, 0.6))))
    nps_all = pd.concat(rows, ignore_index=True)
    # CES: asked when a ticket closes; 1 very hard to 7 very easy
    k = len(tickets)
    effort = 5.9 - 0.60 * (tickets["contacts"].to_numpy() - 1) - 0.012 * tickets["hold_minutes"].to_numpy() - 0.30 * np.log(np.maximum(tickets["resolution_hours"].to_numpy(), 1) / 10) + rng.normal(0, 1.0, size=k)
    score = np.clip(np.round(effort), 1, 7).astype(int)
    ces = pd.DataFrame(dict(ticket_id=tickets["ticket_id"], score=score))[rng.random(k) < np.clip(0.22 + 0.04 * np.abs(score - 4.5), 0, 0.6)].reset_index(drop=True)
    return csat, nps_all[nps_all["answered"]].drop(columns="answered").reset_index(drop=True), nps_all, ces


def simulate(seed: int = SEED) -> World:
    """Play the two years and return the exports with the truth behind them. The seed is fixed: every figure quoted in the notebook belongs to exactly these texts."""
    assert seed == SEED, "the figures quoted in the notebook belong to the texts of seed 20271103"
    rng = np.random.default_rng([SEED, 1])
    catalog = _catalog(rng)
    o, exp, hidden = _orders(rng, catalog)
    t, service = _support(rng, o, exp, hidden)
    exp[:, A["service"]] = service
    rulebook = policies.build(SEED)
    reviews, rtruth, spans, tickets, ttruth, tspans, satisfaction = _messages(o, exp, hidden, t, rulebook)
    labels, entities, entity_sample = _labels(reviews, rtruth, spans, tickets, tspans)
    csat, nps, nps_all, ces = _surveys(o, exp, satisfaction, tickets)
    # buying again within 180 days: the known price of each kind of bad experience
    r = np.random.default_rng([SEED, 11])
    bad, good = exp == -1, exp == 1
    logit = np.log(REPURCHASE_BASE / (1 - REPURCHASE_BASE)) + (bad * np.array([REPURCHASE.get(a, 0.0) for a in ASPECTS])).sum(1) + RECOVERY * good[:, A["service"]] + MEMBER * o["member"].to_numpy() + 0.2 * good[:, A["product"]]
    p_again = 1 / (1 + np.exp(-logit))
    again = r.random(len(o)) < p_again
    known = o["delivered"] <= pd.Timestamp(END) - pd.Timedelta(days=180)
    o["bought_again_180d"] = np.where(known, again, np.nan)
    # star-only reviews: some people leave no words
    blank = np.random.default_rng([SEED, 12]).random(len(reviews)) < np.where((rtruth["n_mentions"] == 0) & ~rtruth["spam"], 0.05, 0.0)
    blank &= ~reviews["review_id"].isin(labels["review_id"]).to_numpy()
    reviews.loc[blank, "text"] = ""
    truth = dict(
        orders=pd.concat([hidden, pd.DataFrame(exp, columns=[f"{a}_exp" for a in ASPECTS])], axis=1).assign(satisfaction=satisfaction, p_again=p_again, bought_again=again),
        reviews=rtruth.assign(blank=blank), spans=spans, tickets=ttruth, ticket_spans=tspans, nps_all=nps_all, facts=rulebook.facts,
        planted=dict(courier=COURIER, lemon=LEMON, policy=POLICY, checkout_bug=CHECKOUT_BUG), cost=COST, hurt=HURT, repurchase=REPURCHASE, variety=tg.variety(),
        flaws={"reviews posted twice": int(rtruth["duplicate"].sum()), "spam reviews": int(rtruth["spam"].sum()), "reviews in Spanish": int(rtruth["spanish"].sum()), "reviews with markup from the old app": int(rtruth["html"].sum()),
               "reviews with a phone number or an email": int(rtruth["contact"].sum()), "reviews with no words": int(blank.sum()), "reviews that try to instruct an AI": int(rtruth["injection"].sum()),
               "stars clicked the wrong way round": int(rtruth["misclick"].sum()), "ticket categories set to 'other' or to the wrong one": int((tickets["category"] != ttruth["topic"]).sum())},
    )  # fmt: skip
    drop = ["order_pos"]
    return World(catalog.drop(columns="popularity"), o, reviews.drop(columns=drop), tickets.drop(columns=drop), labels, entities, entity_sample, csat, nps, ces, rulebook.docs, rulebook.questions, truth)
