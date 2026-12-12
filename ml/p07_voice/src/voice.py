"""The customer indicators, a watch on what customers write about, and what each kind of bad experience costs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def nps(scores) -> float:
    """Net promoter score, in points: share of 9-10 minus share of 0-6 to 'would you recommend us?'."""
    s = np.asarray(scores)
    return float(100 * ((s >= 9).mean() - (s <= 6).mean())) if len(s) else float("nan")


def nps_interval(scores, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    s, rng = np.asarray(scores), np.random.default_rng(seed)
    draws = [nps(s[rng.integers(0, len(s), size=len(s))]) for _ in range(n_boot)]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def csat(scores) -> float:
    """Customer satisfaction: share of answers of 4 or 5 on a five-point scale."""
    return float((np.asarray(scores) >= 4).mean())


def ces(scores) -> float:
    """Customer effort score: mean answer to 'how easy was it to get this sorted?', 1 (very hard) to 7 (very easy)."""
    return float(np.mean(scores))


def resolution(tickets: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Resolution time and its companions: the median, the slow tail, and the share solved at the first contact."""
    def one(g: pd.DataFrame) -> pd.Series:
        return pd.Series({"tickets": len(g), "median hours": g["resolution_hours"].median(), "90% within (hours)": g["resolution_hours"].quantile(0.9), "solved at first contact": g["first_contact_resolution"].mean(),
                          "mean contacts": g["contacts"].mean()})  # fmt: skip

    return one(tickets).to_frame().T if by is None else tickets.groupby(by).apply(one)


def weekly(frame: pd.DataFrame, when: str, flag: np.ndarray | str | None = None) -> pd.DataFrame:
    """Per week (starting Monday): how many rows, and how many with the flag."""
    week = pd.to_datetime(frame[when]).dt.to_period("W-SUN").dt.start_time
    hit = np.ones(len(frame), bool) if flag is None else (frame[flag].to_numpy() if isinstance(flag, str) else np.asarray(flag))
    return pd.DataFrame({"week": week.to_numpy(), "hit": hit.astype(int)}).groupby("week")["hit"].agg(n="size", hits="sum").assign(share=lambda d: d["hits"] / d["n"])


def alarm(series: pd.DataFrame, baseline_until: str, start: str, sigmas: float = 3.0, run: int = 2) -> dict:
    """A control chart for a weekly share: the usual level and its noise come from the weeks before `baseline_until`.

    The alarm rings in the first week from `start` that closes a run of `run` consecutive weeks above the upper
    limit (the usual level plus `sigmas` standard errors for that week's number of texts).
    """
    base = series[series.index < pd.Timestamp(baseline_until)]
    p0 = base["hits"].sum() / base["n"].sum()
    limit = p0 + sigmas * np.sqrt(p0 * (1 - p0) / series["n"].clip(lower=1))
    above = (series["share"] > limit) & (series.index >= pd.Timestamp(start))
    streak = above.rolling(run).sum() >= run
    rung = streak[streak].index.min() if streak.any() else None
    return {"level": float(p0), "limit": limit, "rang": rung, "above": above}


def bad_experience_cost(orders: pd.DataFrame, hidden: pd.DataFrame, cost: dict, repurchase: dict, base: float, aspects: list[str]) -> pd.DataFrame:
    """What each order's bad experiences cost, by aspect, using the simulator's own price list (only the simulator can do this).

    Direct costs (credits, second deliveries, replacements, repair visits, refunds) plus the margin of the repeat
    order that is now less likely: the drop in the chance of buying again times the margin of an average order.
    """
    bad = {a: hidden[f"{a}_exp"].to_numpy() == -1 for a in aspects}
    logit0 = np.log(base / (1 - base))
    lost = {a: (1 / (1 + np.exp(-logit0)) - 1 / (1 + np.exp(-(logit0 + repurchase.get(a, 0.0))))) * cost["repeat_margin"] for a in aspects}
    out = pd.DataFrame(index=orders.index)
    out["delivery"] = bad["delivery"] * (cost["late_credit"] * (orders["delay_days"].to_numpy() >= 2) + cost["damage"] * orders["damaged"].to_numpy() + cost["redelivery"] * hidden["rude"].to_numpy() + lost["delivery"])
    out["installation"] = bad["installation"] * (cost["install_redo"] + lost["installation"])
    out["product"] = bad["product"] * (cost["defect"] * hidden["defect"].to_numpy() + lost["product"])
    out["price"] = bad["price"] * lost["price"]
    out["service"] = bad["service"] * (2 * cost["contact"] + lost["service"])
    out["returns"] = bad["returns"] * (cost["refund_admin"] + lost["returns"])
    out["warranty"] = bad["warranty"] * (cost["warranty_visit"] + lost["warranty"])
    out["website"] = bad["website"] * lost["website"]
    return out


# What a careful analyst would try before any model: a list of words per topic.
KEYWORDS = {
    "delivery": ["deliver", "driver", "courier", "late", "showed up", "arrived", "waiting", "reschedul", "dented", "damaged", "curb", "no show"],
    "installation": ["install", "hook", "haul away", "level", "plumber", "water line", "drain hose"],
    "product": ["broke", "stopped working", "loud", "nois", "leak", "error", "dead on arrival", "junk", "flimsy", "smell", "rattl", "lemon", "doesn't", "does not", "won't", "worst", "not as described", "quit"],
    "price": ["price", "fee", "charged", "expensive", "overpriced", "promo", "coupon", "cheaper", "financing", "discount"],
    "service": ["customer service", "support", "on hold", "the rep", "agent", "called", "manager", "chat", "rude", "call back", "callback"],
    "returns": ["return", "refund", "restocking", "sent it back", "pickup", "money back", "store credit"],
    "warranty": ["warranty", "repair", "claim", "protection plan", "backorder", "technician", "the tech"],
    "website": ["website", "the site", "the app", "checkout", "log in", "login", "online", "tracking", "password"],
}
BENCHMARKS = [
    ("Share of orders that get a review", "about 10%", "Growave, 2026 (a commonly cited baseline for e-commerce)", "https://www.growave.io/blog/how-many-customers-leave-reviews"),
    ("Shape of star ratings", "J-shaped: mostly 5 stars, some 1 star, few in between", "Hu, Pavlou and Zhang, Communications of the ACM, 2009", "https://doi.org/10.1145/1562764.1562800"),
    ("Tickets solved at the first contact", "about 70% across industries", "SQM Group, as reported by Maven AGI, 2026", "https://www.mavenagi.com/blog/first-contact-resolution-statistics"),
    ("Net promoter score of big-box retail", "37", "Qualtrics XM Institute, 2025 rankings", "https://www.qualtrics.com/articles/customer-experience/2025-nps-rankings-infographic/"),
]


def keyword_complaints(clean: pd.Series, stars: np.ndarray, aspects: list[str]) -> np.ndarray:
    """The benchmark: a review complains about a topic when it has three stars or fewer and contains one of the topic's words."""
    low = stars <= 3
    return np.column_stack([low & clean.str.contains("|".join(KEYWORDS[a]), regex=True).to_numpy() for a in aspects]).astype(int)


def stars_to_sentiment(stars: np.ndarray) -> np.ndarray:
    """The baseline for sentiment: the stars the customer clicked. One or two is negative, three neutral, four or five positive."""
    return np.where(stars <= 2, "negative", np.where(stars == 3, "neutral", "positive"))
