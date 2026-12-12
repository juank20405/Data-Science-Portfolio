"""A membership warehouse club: 30,000 members, one year of till lines, and the truth behind them.

Everything here is invented. The generator plants five kinds of member (the segments a good method should find),
eleven pairs of products that are bought together for a reason, four pairs that look related and are not, and the
flaws a real till file has: returns, double scans, missing prices, cards shared at the till and a few resellers.
Because the truth is kept next to the data, every method in the notebook can be scored against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 20261212
N_MEMBERS, DAYS, MONTH = 30_000, 360, 30
WINDOW_DAYS = 270  # months 1-9 are what the segmentation may look at; months 10-12 are "the next quarter"
SUMMER = (150, 240)  # days on which barbecue charcoal and ice cream sell

SEGMENTS = ["Family stock-up", "Small business", "Deal seeker", "Premium food and wine", "Occasional"]
SHARE = np.array([0.32, 0.09, 0.22, 0.13, 0.24])
CHANNELS = ["warehouse", "delivery", "click and collect"]
TIERS = ["value", "standard", "premium"]

# name:tier (v value, s standard, p premium), ten products per department
CATALOGUE = {
    "Fresh produce": "bananas:s apples:s salad_mix:s tomatoes:s avocados:p berries:p potatoes_10_kg:v onions_5_kg:v lemons:s organic_vegetable_box:p",
    "Meat and fish": "chicken_breast:s minced_beef:s burger_patties:s sausages:v salmon_fillet:p sirloin_steak:p bacon:s chicken_wings:v king_prawns:p turkey_mince:v",
    "Dairy and eggs": "milk:s eggs:s butter:s yoghurt:s cheddar_block:v cheese_slices:s parmesan:p aged_cheese_selection:p oat_drink:p cooking_cream:v",
    "Bakery": "sliced_bread:s burger_buns:s croissants:s baguettes:s tortilla_wraps:s muffins:v sourdough_loaf:p bagels:s white_loaf_twin_pack:v celebration_cake:p",
    "Pantry": "pasta:s tomato_sauce:s rice_10_kg:v extra_virgin_olive_oil:p flour:v canned_tomatoes:v breakfast_cereal:s coffee_beans_1_kg:s tea_bags:s balsamic_vinegar:p",
    "Snacks and soft drinks": "tortilla_chips:s salsa_dip:s crisps_multipack:v chocolate_bars:s Polar_cola:s Rio_cola:s sparkling_water:v orange_juice:s tonic_water:s roasted_nuts:p",
    "Frozen": "frozen_pizza:s ice_cream:s frozen_vegetables:v fish_fingers:s oven_fries:v frozen_berries:p lasagne_ready_meal:s frozen_prawns:p ice_lollies:v garlic_bread:s",
    "Baby and kids": "nappies:s baby_wipes:s baby_food_pouches:s infant_formula:p kids_yoghurt:s juice_cartons:v kids_snack_bars:s baby_shampoo:s training_pants:s lunchbox_crackers:v",
    "Household": "toilet_paper:s kitchen_roll:s dishwasher_tablets:s rinse_aid:s laundry_detergent:s bin_bags:v washing-up_liquid:v surface_cleaner:v barbecue_charcoal:s eco_laundry_pods:p",
    "Wine, beer and spirits": "red_wine:s white_wine:s prosecco:s craft_beer:p lager_multipack:v gin:p single_malt_whisky:p cider:v champagne:p rosé_wine:s",
    "Deli and gourmet": "olives:v hummus:s cured_ham:p smoked_salmon:p fresh_pasta:s pesto:s artisan_crackers:p pâté:s antipasti_platter:p sushi_platter:p",
    "Office and catering": "paper_cups:s napkins:v printer_paper:s ink_cartridges:p sugar_sachets:v disposable_cutlery:v catering_wipes:s bottled_water_pallet:v takeaway_boxes:s filter_coffee_2_kg:s",
}
DEPARTMENTS = list(CATALOGUE)

# ------------------------------------------------------------------------------------ what each kind of member is like
# share of the lines of a basket that falls in each department (rows follow SEGMENTS, columns follow DEPARTMENTS)
DEPT = np.array(
    [
        [0.14, 0.12, 0.14, 0.08, 0.10, 0.10, 0.09, 0.10, 0.09, 0.02, 0.01, 0.01],
        [0.03, 0.03, 0.06, 0.05, 0.10, 0.14, 0.02, 0.00, 0.17, 0.03, 0.02, 0.35],
        [0.09, 0.10, 0.10, 0.07, 0.16, 0.12, 0.14, 0.03, 0.13, 0.04, 0.01, 0.01],
        [0.13, 0.10, 0.10, 0.06, 0.06, 0.04, 0.03, 0.01, 0.04, 0.21, 0.21, 0.01],
        [0.10, 0.09, 0.11, 0.08, 0.11, 0.13, 0.09, 0.04, 0.11, 0.08, 0.04, 0.02],
    ]
)
DEPT_FOCUS = np.array([40.0, 30.0, 25.0, 30.0, 12.0])  # how closely a member follows the segment's mix (higher = closer)
TIER = np.array([[0.25, 0.60, 0.15], [0.45, 0.50, 0.05], [0.55, 0.40, 0.05], [0.05, 0.40, 0.55], [0.30, 0.55, 0.15]])
VISITS = np.array([0.755, 1.53, 0.56, 0.505, 0.18])  # visits per 30 days
LINES = np.array([4.2, 6.0, 3.4, 3.4, 2.2])  # different products per basket
EXTRA_UNITS = np.array([0.4, 2.2, 0.6, 0.2, 0.2])  # units per line beyond the first
PROMO = np.array(
    [0.58, 0.55, 0.88, 0.45, 0.55]
)  # taste for promotions: 0.5 is indifferent, 1 always hunts for the promoted product
WEEKEND = np.array([0.62, 0.10, 0.45, 0.50, 0.45])
MORNING = np.array([0.35, 0.75, 0.40, 0.30, 0.40])
CHANNEL = np.array([[0.72, 0.10, 0.18], [0.45, 0.45, 0.10], [0.85, 0.05, 0.10], [0.50, 0.35, 0.15], [0.80, 0.10, 0.10]])
BUSINESS_CARD = np.array([0.03, 0.70, 0.03, 0.03, 0.03])  # holds a business membership
GOLD_CARD = np.array([0.20, 0.25, 0.06, 0.45, 0.05])  # among the others, holds the gold tier
ONLINE_SIGNUP = np.array([0.30, 0.40, 0.20, 0.50, 0.35])
AGE_BANDS = ["18-29", "30-44", "45-59", "60+"]
AGE = np.array(
    [
        [0.10, 0.55, 0.28, 0.07],
        [0.08, 0.40, 0.40, 0.12],
        [0.22, 0.30, 0.25, 0.23],
        [0.08, 0.32, 0.38, 0.22],
        [0.30, 0.28, 0.22, 0.20],
    ]
)
SATISFACTION = np.array(
    [72.0, 66.0, 70.0, 78.0, 68.0]
)  # mean answer to "how satisfied are you with the range, 0-100": depends on the segment
SURVEY_DICTIONARY = {
    "member_id": "the member who answered (about one in ten; frequent visitors answer more often)",
    "satisfaction": "how satisfied are you with our range, 0 to 100",
    "renewal_intent": "how likely are you to renew your membership, 0 to 100",
}

# ------------------------------------------------------------------------------------------- what is bought together
# (the basket has, then this is added, with this probability, only for this segment, kind)
RULES = [
    (("pasta",), "tomato_sauce", 0.45, None, "complement"),
    (("pasta", "tomato_sauce"), "parmesan", 0.40, None, "complement"),
    (("nappies",), "baby_wipes", 0.55, None, "complement"),
    (("tortilla_chips",), "salsa_dip", 0.50, None, "complement"),
    (("burger_patties",), "burger_buns", 0.50, None, "complement"),
    (("burger_patties", "burger_buns"), "cheese_slices", 0.35, None, "complement"),
    (("gin",), "tonic_water", 0.50, None, "complement"),
    (("dishwasher_tablets",), "rinse_aid", 0.35, None, "complement"),
    (("printer_paper",), "ink_cartridges", 0.40, None, "complement"),
    (("red_wine",), "aged_cheese_selection", 0.30, "Premium food and wine", "complement, one segment only"),
    (("coffee_beans_1_kg",), "paper_cups", 0.55, "Small business", "complement, one segment only"),
]
STAPLES = {"bananas": 0.16, "milk": 0.22}  # dropped into any basket, independently of everything else
SUBSTITUTES = ("Polar_cola", "Rio_cola")  # a basket with both loses the second one 85% of the time
SEASONAL = {"barbecue_charcoal": (0.07, 0.004), "ice_cream": (0.10, 0.012)}  # chance of being added: in summer, otherwise

# ------------------------------------------------------------------------------- how members answer five kinds of offer
OFFERS = ["Bulk-bundle discount", "Trade account with delivery", "Deals booklet", "Tasting evening", "Win-back voucher"]
# extra gross margin per member over the next quarter, net of the cost of the offer (rows SEGMENTS, columns OFFERS)
RESPONSE = np.array(
    [
        [9.0, 0.5, 2.0, 1.5, -3.0],
        [3.0, 24.0, -1.0, 0.5, -4.0],
        [1.5, 0.0, 3.5, -0.5, -2.0],
        [1.0, 0.0, -5.0, 14.0, -3.0],
        [0.5, 0.0, 1.0, 0.5, 4.0],
    ]
)
COST_PER_SEGMENT = 6_000.0  # designing and running one more tailored offer for a quarter
UPTAKE_BASE, UPTAKE_POPULAR, UPTAKE_RULE, UPTAKE_SUBSTITUTE = 0.012, 0.08, 0.35, 0.002

MEMBER_DICTIONARY = {
    "member_id": "the card number",
    "joined_day": "day the member joined (0 = already a member when the year starts)",
    "membership": "personal, gold or business card",
    "signup_channel": "where the card was opened: warehouse or online",
    "age_band": "age band stated at signup; missing when the member declined, and older members decline more often (MNAR)",
    "household_size": "people in the household stated at signup; often skipped by those who signed up online (MAR)",
    "home_warehouse": "kind of area of the member's nearest warehouse",
}
LINE_DICTIONARY = {
    "basket_id": "one visit to the till or one online order",
    "member_id": "card swiped at the till",
    "day": "day of the year, 0 to 359 (twelve months of 30 days)",
    "hour": "hour of the day",
    "channel": "warehouse, delivery or click and collect",
    "product_id": "product number, see the products table",
    "product": "product name",
    "department": "one of twelve departments",
    "quantity": "units bought; negative for a return",
    "unit_price": "price paid per unit; missing for a few lines (till glitch, MCAR)",
    "on_promo": "whether the product was on promotion that week (20% off)",
}


@dataclass
class Club:
    """The data a club would have (lines, members, products, survey) and the truth only the simulator knows."""

    lines: pd.DataFrame
    members: pd.DataFrame
    products: pd.DataFrame
    survey: pd.DataFrame
    truth: pd.DataFrame  # one row per member: the planted segment, the behaviour shown, the spend scale
    rules: pd.DataFrame  # the planted pairs and the pairs that only look related
    on_promo: np.ndarray  # product x week


def catalogue() -> pd.DataFrame:
    """The 120 products: department, tier, list price and unit cost. The same whatever the seed of the members."""
    rng = np.random.default_rng(SEED)
    rows = []
    for dept, text in CATALOGUE.items():
        for item in text.split():
            name, tier = item.rsplit(":", 1)
            tier = {"v": "value", "s": "standard", "p": "premium"}[tier]
            lo, hi = {"value": (4, 9), "standard": (7, 16), "premium": (14, 40)}[tier]
            m_lo, m_hi = {"value": (0.10, 0.14), "standard": (0.14, 0.20), "premium": (0.22, 0.32)}[tier]
            if dept == "Office and catering":
                m_lo, m_hi = 0.09, 0.13  # bulk supplies carry thin margins whatever the tier
            price = round(float(rng.uniform(lo, hi)), 2)
            rows.append(
                (
                    name.replace("_", " "),
                    dept,
                    tier,
                    price,
                    round(price * (1 - rng.uniform(m_lo, m_hi)), 2),
                    rng.uniform(0.5, 1.5),
                )
            )
    out = pd.DataFrame(rows, columns=["product", "department", "tier", "list_price", "unit_cost", "popularity"])
    out.insert(0, "product_id", np.arange(len(out)))
    return out


def _around(rng, mean: np.ndarray, focus) -> np.ndarray:
    """Rows of proportions scattered around `mean` (Dirichlet); a higher focus keeps them closer."""
    draws = rng.gamma(np.maximum(mean * np.asarray(focus)[:, None] if np.ndim(focus) else mean * focus, 1e-3))
    return draws / draws.sum(1, keepdims=True)


def _beta(rng, mean: np.ndarray, focus: float) -> np.ndarray:
    return rng.beta(mean * focus, (1 - mean) * focus)


def _pick(rng, proportions: np.ndarray) -> np.ndarray:
    """One category per row, drawn from that row's proportions."""
    return (rng.random(len(proportions))[:, None] > np.cumsum(proportions, 1)).sum(1).clip(max=proportions.shape[1] - 1)


def simulate(seed: int = SEED, n_members: int = N_MEMBERS, shift: float = 0.0) -> Club:
    """One year of the club. `shift` is the share of families who behave like deal seekers (used to study drift)."""
    rng = np.random.default_rng(seed)
    products = catalogue()
    pid = {name.replace(" ", "_"): i for i, name in enumerate(products["product"])}
    n, P = n_members, len(products)

    # ---- members: a hidden segment, and personal habits scattered around the segment's
    seg = rng.choice(len(SEGMENTS), n, p=SHARE)
    shows = np.where((seg == 0) & (rng.random(n) < shift), 2, seg)
    rate = VISITS[shows] * rng.gamma(4.0, 0.25, n)
    size = LINES[shows] * np.exp(rng.normal(0, 0.22, n))
    dept_mix = _around(rng, DEPT[shows], DEPT_FOCUS[shows])
    tier_mix = _around(rng, TIER[shows], 20.0)
    promo = _beta(rng, PROMO[shows], 25.0)
    weekend, morning = _beta(rng, WEEKEND[shows], 12.0), _beta(rng, MORNING[shows], 12.0)
    channel_mix = _around(rng, CHANNEL[shows], 8.0)
    joined = np.where(rng.random(n) < 0.12, rng.integers(1, WINDOW_DAYS - 30, n), 0)
    reseller = np.zeros(n, bool)
    reseller[rng.choice(np.flatnonzero(seg == 1), 12, replace=False)] = True  # a dozen accounts that buy by the pallet
    scale = np.clip(rate * size / (VISITS[shows] * LINES[shows]), 0.3, 3.0)

    business = rng.random(n) < BUSINESS_CARD[seg]
    gold = ~business & (rng.random(n) < GOLD_CARD[seg])
    online = rng.random(n) < ONLINE_SIGNUP[seg]
    age = _pick(rng, AGE[seg])
    age_missing = rng.random(n) < np.where(age == 3, 0.35, 0.08)  # MNAR: the oldest band declines to say more often
    household = np.where(seg == 0, 3 + rng.poisson(1.0, n), 1 + rng.poisson(0.9, n)).astype(float)
    household[rng.random(n) < np.where(online, 0.40, 0.05)] = np.nan  # MAR: depends on where the card was opened
    area = _pick(
        rng,
        np.array([[0.25, 0.55, 0.20], [0.60, 0.30, 0.10], [0.30, 0.45, 0.25], [0.55, 0.38, 0.07], [0.40, 0.40, 0.20]])[seg],
    )
    members = pd.DataFrame(
        {
            "member_id": np.arange(n),
            "joined_day": joined,
            "membership": np.where(business, "business", np.where(gold, "gold", "personal")),
            "signup_channel": np.where(online, "online", "warehouse"),
            "age_band": pd.Series(np.array(AGE_BANDS)[age]).where(~age_missing),
            "household_size": household,
            "home_warehouse": np.array(["urban", "suburban", "rural"])[area],
        }
    )

    # ---- baskets: how many, on which day, at what hour, through which channel
    days = np.arange(DAYS)
    weight = 1 + 0.35 * (days >= 330) + 0.08 * ((days >= SUMMER[0]) & (days < SUMMER[1]))  # December peak, a busier summer
    cdf = np.cumsum(weight) / weight.sum()
    visits = rng.poisson(rate * (DAYS - joined) / MONTH)
    b_member = np.repeat(np.arange(n), visits)
    start = np.where(joined > 0, cdf[np.maximum(joined - 1, 0)], 0.0)[b_member]
    day = np.searchsorted(cdf, start + rng.random(len(b_member)) * (1 - start)).clip(0, DAYS - 1)
    at_weekend = rng.random(len(b_member)) < weekend[b_member]
    day = (day - day % 7 + np.where(at_weekend, rng.integers(5, 7, len(b_member)), rng.integers(0, 5, len(b_member)))).clip(
        joined[b_member], DAYS - 1
    )
    order = np.argsort(day, kind="stable")  # basket numbers grow with time, as at a till
    b_member, day = b_member[order], day[order]
    B = len(b_member)
    hour = np.where(rng.random(B) < morning[b_member], rng.integers(8, 12, B), rng.integers(12, 21, B))
    channel = _pick(rng, channel_mix[b_member])
    week = np.minimum(day // 7, 51)

    # ---- lines: a department, a price tier, then one of two candidate products (a promotion can tip the choice)
    on_promo = rng.random((P, 52)) < 0.15
    lines_per = 1 + rng.poisson(np.maximum(size[b_member] - 1, 0.05))
    l_basket = np.repeat(np.arange(B), lines_per)
    l_member = b_member[l_basket]
    L = len(l_basket)
    l_dept, l_tier = _pick(rng, dept_mix[l_member]), _pick(rng, tier_mix[l_member])
    l_product = np.zeros(L, dtype=np.int64)
    shelf_dept, shelf_tier = (
        products["department"].map(DEPARTMENTS.index).to_numpy(),
        products["tier"].map(TIERS.index).to_numpy(),
    )
    popularity = products["popularity"].to_numpy()
    for d in range(len(DEPARTMENTS)):
        for t in range(3):
            rows = np.flatnonzero((l_dept == d) & (l_tier == t))
            shelf = np.flatnonzero((shelf_dept == d) & (shelf_tier == t))
            if not len(shelf):  # no product of that tier in the department: take any tier
                shelf = np.flatnonzero(shelf_dept == d)
            p = popularity[shelf] / popularity[shelf].sum()
            a, b = rng.choice(shelf, len(rows), p=p), rng.choice(shelf, len(rows), p=p)
            pa, pb = on_promo[a, week[l_basket[rows]]], on_promo[b, week[l_basket[rows]]]
            wants_promo = rng.random(len(rows)) < promo[l_member[rows]]
            take_b = (pb & ~pa & wants_promo) | (pa & ~pb & ~wants_promo)
            l_product[rows] = np.where(take_b, b, a)
    hunts = rng.random(L) < np.clip(
        2 * promo[l_member] - 1, 0, 1
    )  # deal hunting: look for something on promotion in that department
    products_per_dept = P // len(DEPARTMENTS)
    for _ in range(8):  # up to eight glances at the shelf
        glance = l_dept * products_per_dept + rng.integers(0, products_per_dept, L)
        found = hunts & on_promo[glance, week[l_basket]]
        l_product[found] = glance[found]
        hunts &= ~found
    has = np.zeros((B, P), dtype=bool)
    has[l_basket, l_product] = True

    # ---- what the generator plants on top: staples, seasonal items, complements and substitutes
    for name, p in STAPLES.items():
        has[:, pid[name]] |= rng.random(B) < p
    summer = (day >= SUMMER[0]) & (day < SUMMER[1])
    for name, (p_summer, p_other) in SEASONAL.items():
        has[:, pid[name]] |= rng.random(B) < np.where(summer, p_summer, p_other)
    for wanted, added, p, only, _ in RULES:
        fires = has[:, [pid[w] for w in wanted]].all(1) & (rng.random(B) < p)
        if only:
            fires &= shows[b_member] == SEGMENTS.index(only)
        has[fires, pid[added]] = True
    both = has[:, pid[SUBSTITUTES[0]]] & has[:, pid[SUBSTITUTES[1]]]
    has[both & (rng.random(B) < 0.85), pid[SUBSTITUTES[1]]] = False

    basket, product = np.nonzero(has)
    member = b_member[basket]
    quantity = 1 + rng.poisson(EXTRA_UNITS[shows[member]])
    quantity = np.where(reseller[member], quantity * 25, quantity)
    promoted = on_promo[product, week[basket]]
    price = np.round(products["list_price"].to_numpy()[product] * np.where(promoted, 0.8, 1.0), 2)
    lines = pd.DataFrame(
        {
            "basket_id": basket,
            "member_id": member,
            "day": day[basket],
            "hour": hour[basket],
            "channel": channel[basket],
            "product_id": product,
            "quantity": quantity,
            "unit_price": price,
            "on_promo": promoted,
        }
    )

    # ---- the flaws of a real till file
    returned = lines.sample(frac=0.008, random_state=seed)  # returns: a negative line some days later, on a new receipt
    returned = returned.assign(
        basket_id=B + np.arange(len(returned)),
        quantity=-returned["quantity"],
        channel=0,
        day=np.minimum(returned["day"] + rng.integers(1, 15, len(returned)), DAYS - 1),
    )
    guest_baskets = rng.choice(
        B, 3_000 * n // N_MEMBERS, replace=False
    )  # shoppers without a card: the cashier swipes a guest card
    guests = lines[lines["basket_id"].isin(guest_baskets)].copy()
    guests["member_id"] = n + guests["basket_id"].to_numpy() % 3
    guests["basket_id"] = B + len(returned) + pd.factorize(guests["basket_id"])[0]
    double_scans = lines.sample(frac=0.003, random_state=seed + 1)  # the same line scanned twice
    lines = (
        pd.concat([lines, returned, guests, double_scans], ignore_index=True)
        .sort_values(["day", "basket_id"], kind="stable")
        .reset_index(drop=True)
    )
    lines.loc[rng.random(len(lines)) < 0.005, "unit_price"] = np.nan  # MCAR: the price did not reach the file
    lines["channel"] = pd.Categorical.from_codes(lines["channel"].to_numpy(), CHANNELS)
    lines.insert(6, "product", pd.Categorical.from_codes(lines["product_id"].to_numpy(), list(products["product"])))
    lines.insert(7, "department", pd.Categorical.from_codes(shelf_dept[lines["product_id"].to_numpy()], DEPARTMENTS))
    lines = lines.astype(
        {
            "basket_id": "int32",
            "member_id": "int32",
            "day": "int16",
            "hour": "int8",
            "product_id": "int16",
            "quantity": "int32",
        }
    )

    # ---- a satisfaction survey answered by some members (frequent visitors answer more often)
    asked = rng.choice(n, 3_000 * n // N_MEMBERS, replace=False, p=np.sqrt(visits + 0.2) / np.sqrt(visits + 0.2).sum())
    survey = pd.DataFrame({"member_id": np.sort(asked)})
    survey["satisfaction"] = np.clip(np.round(rng.normal(SATISFACTION[seg[survey["member_id"]]], 11.0)), 0, 100)
    survey["renewal_intent"] = np.clip(
        np.round(rng.normal(48 + 8 * np.log1p(visits[survey["member_id"]]), 11.0)), 0, 100
    )  # engagement, not taste

    truth = pd.DataFrame(
        {
            "member_id": np.arange(n),
            "segment": np.array(SEGMENTS)[seg],
            "shows": np.array(SEGMENTS)[shows],
            "scale": scale,
            "reseller": reseller,
        }
    )
    rules = pd.DataFrame(
        [
            (" + ".join(w.replace("_", " ") for w in wanted), added.replace("_", " "), p, only or "everyone", kind)
            for wanted, added, p, only, kind in RULES
        ]
        + [
            ("bananas", "milk", 0.0, "everyone", "two best sellers, unrelated"),
            (SUBSTITUTES[0].replace("_", " "), SUBSTITUTES[1].replace("_", " "), 0.0, "everyone", "substitutes"),
            ("barbecue charcoal", "ice cream", 0.0, "everyone", "both sell in summer, unrelated"),
        ],
        columns=["if the basket has", "then", "planted probability", "for", "kind"],
    )
    return Club(lines, members, products.drop(columns="popularity"), survey, truth, rules, on_promo)


def expected_effect(truth: pd.DataFrame) -> np.ndarray:
    """Member x offer: the true expected extra margin over the next quarter if the member receives the offer."""
    seg = truth["segment"].map(SEGMENTS.index).to_numpy()
    return RESPONSE[seg] * truth["scale"].to_numpy()[:, None]


def pilot(truth: pd.DataFrame, members: np.ndarray, offers: np.ndarray, seed: int = SEED) -> np.ndarray:
    """What a trial would observe: the extra margin of each member under the offer they were sent (-1 = no offer), with noise."""
    rng = np.random.default_rng(seed)
    effect = np.where(offers >= 0, expected_effect(truth)[members, np.maximum(offers, 0)], 0.0)
    return effect + rng.normal(0, 5.0, len(members)) * (offers >= 0)


def uptake(products: pd.DataFrame, share: np.ndarray) -> tuple[np.ndarray, list]:
    """Truth for cross-selling: the chance that a basket WITHOUT product b adds it when b is suggested at the checkout.

    Returns the base chance per suggested product (popular products are accepted a little more often) and the planted
    rules as (products the basket must have, product suggested, chance, segment or None).
    """
    pid = {name: i for i, name in enumerate(products["product"])}
    base = UPTAKE_BASE + UPTAKE_POPULAR * share
    planted = [
        ([pid[w.replace("_", " ")] for w in wanted], pid[added.replace("_", " ")], 0.03 + UPTAKE_RULE * p, only)
        for wanted, added, p, only, _ in RULES
    ]
    return base, planted
