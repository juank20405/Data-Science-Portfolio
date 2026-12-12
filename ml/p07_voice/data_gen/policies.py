"""The retailer's rulebook: about 200 invented policy documents, the facts inside them, and the questions customers ask.

Every document is written from a table of facts (a return window, a fee, a warranty length), so for every question
the simulator knows the answer and the document it lives in. Three things make the collection behave like a real
knowledge base instead of a quiz: many documents look alike (one delivery sheet per city, one warranty sheet per
brand), customers do not use the rulebook's words ("send it back" for "return"), and some documents are out of date
and say so only in a line at the top.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .textgen import BRANDS, CATEGORIES, REGIONS

COMPANY = "Kettlebrook Home"
CHANGE = "2026-09-01"  # the day the return rules for large appliances were tightened
GROUPS = {"large": "large appliances", "small": "small appliances", "special": "special-order and built-in appliances", "clearance": "clearance and open-box items"}
GROUP_WORDS = {"large": ["fridge", "washer", "dishwasher", "dryer", "range", "air conditioner"], "small": ["microwave", "vacuum", "coffee machine"],
               "special": ["built-in oven", "special order range", "panel-ready dishwasher"], "clearance": ["open-box washer", "clearance fridge", "floor model"]}  # fmt: skip

# ---- the numbers of the rulebook (current), and the ones they replaced ------------------------------------------
RETURN_DAYS = {"large": 15, "small": 30, "special": 7, "clearance": 3}
RETURN_DAYS_OLD = {"large": 30}
RESTOCK = {"large": 15, "small": 0, "special": 25, "clearance": 20}  # percent, opened items
RESTOCK_OLD = {"large": 0}
PICKUP_FEE = {"large": 59, "special": 89}
INSTALL_FEE = {"refrigerator": 129, "washer": 99, "dryer": 109, "dishwasher": 149, "range": 179, "air conditioner": 199}
INSTALL_TIME = {"refrigerator": 45, "washer": 40, "dryer": 50, "dishwasher": 90, "range": 75, "air conditioner": 120}  # minutes
WARRANTY_YEARS = {"Tessaro": 2, "Halden": 1, "Brisanne": 3, "Kovalt": 1, "Mirelo": 2, "Ostren": 1}
SEALED_YEARS = {"Tessaro": 10, "Halden": 5, "Brisanne": 12, "Kovalt": 7, "Mirelo": 6, "Ostren": 8}
REGISTER_DAYS = {"Tessaro": 60, "Halden": 30, "Brisanne": 90, "Kovalt": 45, "Mirelo": 21, "Ostren": 14}
PLAN_PRICE = {"under $500": 59, "$500 to $999": 99, "$1,000 to $1,999": 149, "$2,000 and over": 219}
MAINTENANCE = {"refrigerator": ("replace the water filter", 6), "washer": ("run the tub clean cycle", 1), "dryer": ("clean the exhaust duct", 12), "dishwasher": ("clean the filter", 1),
               "range": ("check the door gasket", 12), "microwave": ("replace the charcoal filter", 6), "vacuum": ("wash the filter", 1), "air conditioner": ("rinse the air filter", 1),
               "coffee machine": ("descale the machine", 3)}  # fmt: skip
ERROR_MEANING = ["the drain is blocked", "the door is not latched", "the water supply is off", "a sensor has failed", "the unit has overheated", "the filter needs cleaning"]
ERROR_MEANING_DRY = ["the door is not latched", "a sensor has failed", "the unit has overheated", "the filter needs cleaning", "the motor is blocked", "the power supply is unstable"]  # appliances with no water
DRY = {"dryer", "range", "microwave", "vacuum"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
SIMPLE = {  # one-off facts: key -> (value shown, document it belongs to, sentence, questions)
    "refund_card": ("5 to 7 business days", "Refund timing", "Refunds to a credit or debit card arrive {v} after the returned item passes inspection.",
                    ["how long does a refund take to get back on my card", "when will my money be back on my card after a return", "how many days for a card refund"]),
    "refund_financing": ("10 business days", "Refund timing", "Refunds to a {c} financing account are posted within {v}.",
                         ["how long does a refund to my financing account take", "when is a financed purchase credited back after I return it"]),
    "refund_credit": ("the same day", "Refund timing", "Store credit is issued {v} the return is accepted.", ["how fast do I get store credit for a return", "when is store credit issued"]),
    "delivery_fee": ("$49", "Standard delivery", "Standard delivery costs {v} per order.", ["how much is delivery", "what do you charge to deliver", "whats the delivery fee for a normal order"]),
    "delivery_free": ("$499", "Standard delivery", "Delivery is free on orders of {v} or more.", ["how much do I have to spend to get free delivery", "is delivery free over a certain amount", "minimum order for free delivery"]),
    "delivery_window": ("4 hours", "Standard delivery", "The delivery window is {v} long, and the driver calls 30 minutes before arriving.", ["how long is the delivery window", "how big is the time slot for delivery"]),
    "express_fee": ("$89", "Express delivery", "Next-day express delivery costs {v} and is offered in metro zones for orders placed before 2 pm.", ["how much is next day delivery", "what does express delivery cost", "can I pay to get it tomorrow and how much"]),
    "stairs_fee": ("$25", "Standard delivery", "Carrying a large appliance above the second floor without a lift costs {v} per flight.", ["is there a charge for carrying it up stairs", "do you charge extra for a third floor walk up"]),
    "redelivery_fee": ("$45", "Missed deliveries", "If nobody is home during the window, a second delivery attempt costs {v}.", ["what happens if I miss the delivery, is there a fee", "how much is a second delivery attempt", "I wasnt home for the delivery, will I be charged"]),
    "reschedule_notice": ("24 hours", "Missed deliveries", "A delivery can be moved free of charge up to {v} before the window starts.", ["how late can I reschedule a delivery for free", "how much notice to change my delivery date"]),
    "damage_report": ("48 hours", "Damaged or defective on arrival", "Damage must be reported within {v} of delivery, with photos of the item and the packaging.", ["how long do I have to report a damaged delivery", "my appliance came dented, whats the deadline to tell you", "time limit to report damage"]),
    "doa_days": ("30 days", "Damaged or defective on arrival", "An appliance that fails within {v} of delivery is replaced or refunded, at the customer's choice, with no restocking fee.", ["it stopped working in the first few weeks, can I get a new one", "what if it breaks in the first month"]),
    "haul_fee": ("$30", "Haul-away and recycling", "Haul-away of an old appliance costs {v} per unit.", ["how much to take my old appliance away", "what is the haul away fee", "do you charge to remove the old one"]),
    "haul_refrigerant": ("$45", "Haul-away and recycling", "Refrigerators, freezers and air conditioners cost {v} to haul away because the refrigerant has to be recovered.", ["how much to haul away an old fridge", "cost to remove my old air conditioner"]),
    "plan_response": ("3 business days", "Protection plan: service promise", "A technician visits within {v} of an approved claim.", ["how fast does a technician come under the protection plan", "how long to wait for a repair visit with the plan"]),
    "plan_lemon": ("3 repairs", "Protection plan: service promise", "After {v} for the same fault within 12 months, the appliance is replaced.", ["how many repairs before you replace it", "is there a lemon rule in the protection plan", "they keep fixing the same thing, when do I get a new one"]),
    "plan_food": ("$250", "Protection plan: service promise", "Food spoiled by a covered refrigerator failure is reimbursed up to {v} per claim.", ["does the plan pay for spoiled food", "my fridge died and I lost my groceries, how much do you cover"]),
    "plan_cancel": ("30 days", "Protection plan: buying and cancelling", "A protection plan can be cancelled for a full refund within {v} of purchase.", ["can I cancel the protection plan and get my money back", "how long do I have to cancel the extended warranty"]),
    "plan_five": ("1.6 times", "Protection plan: buying and cancelling", "A five-year plan costs {v} the price of the three-year plan.", ["how much more is the 5 year plan than the 3 year", "five year protection plan price"]),
    "match_days": ("14 days", "Price match", "A lower price from an authorised local retailer is matched within {v} of purchase.", ["how long after buying can I ask for a price match", "I found it cheaper somewhere else, how many days do I have"]),
    "drop_days": ("30 days", "Price match", "If {c} lowers its own price within {v} of purchase, the difference is refunded on request.", ["you dropped the price after I bought, can I get the difference", "price went down after I ordered, how long do I have to claim it"]),
    "finance_months": ("12 months", "Financing", "Purchases over the minimum can be paid over {v} at 0% interest with the {c} card.", ["how long is the 0% financing", "how many months interest free"]),
    "finance_min": ("$999", "Financing", "The minimum purchase for 0% financing is {v}.", ["minimum purchase for financing", "how much do I have to spend to get interest free payments"]),
    "finance_late": ("$39", "Financing", "A late payment carries a fee of {v}.", ["what is the late fee on the store card", "how much if I miss a financing payment"]),
    "finance_apr": ("26.99%", "Financing", "If the balance is not paid in full by the end of the promotional period, interest is charged at {v} from the date of purchase.", ["what interest rate if I dont pay it off in time", "what is the APR after the promo period"]),
    "member_fee": ("$49", "Kettlebrook Plus membership", "{c} Plus costs {v} a year.", ["how much is the plus membership", "what does kettlebrook plus cost per year"]),
    "member_points": ("5%", "Kettlebrook Plus membership", "Members earn {v} of every purchase back in points.", ["how many points do members earn", "what percent back with plus"]),
    "member_return_large": ("30 days", "Kettlebrook Plus membership", "Members may return large appliances within {v} of delivery instead of the standard window.", ["I'm a plus member, how long do I have to return a washer", "do members get longer to return a fridge"]),
    "cancel_special": ("20%", "Cancelling or changing an order", "Special orders cancelled more than 48 hours after they are placed carry a cancellation fee of {v} of the price.", ["fee to cancel a special order", "I want to cancel my built in oven order, what will it cost"]),
    "diag_fee": ("$95", "Out-of-warranty repairs", "The diagnostic visit costs {v}, credited toward the repair if you go ahead.", ["how much is a repair visit out of warranty", "what is the diagnostic fee"]),
    "labour_rate": ("$120", "Out-of-warranty repairs", "Labour is billed at {v} per hour.", ["what is your hourly rate for repairs", "how much per hour for a technician"]),
    "parts_warranty": ("90 days", "Out-of-warranty repairs", "Replacement parts fitted by our technicians are guaranteed for {v}.", ["are repair parts guaranteed", "warranty on a part you replaced"]),
    "pickup_hold": ("7 days", "Store pickup", "Orders for store pickup are held for {v}; after that they are cancelled and refunded.", ["how long will you hold my order for pickup", "how many days do I have to collect my order"]),
    "support_hours": ("8 am to 8 pm, Monday to Saturday", "Contacting us", "Phone support is open {v}.", ["when is phone support open", "what are your customer service hours"]),
    "spanish_hours": ("9 am to 6 pm, Monday to Friday", "Contacting us", "The Spanish-language line is open {v}.", ["hours for the spanish line", "a que hora atienden en español"]),
    "trade_discount": ("8%", "Trade programme", "Registered contractors and landlords receive {v} off list prices on orders of three or more appliances.", ["do contractors get a discount", "discount for landlords buying several appliances"]),
    "gift_expiry": ("never expire", "Gift cards", "{c} gift cards {v} and cannot be exchanged for cash.", ["do gift cards expire", "can I cash out a gift card"]),
    "parts_return": ("30 days", "Parts and accessories", "Unopened parts and accessories can be returned within {v}.", ["can I return a part I didnt use", "return window for accessories"]),
}  # fmt: skip
UNANSWERABLE = [
    "do you deliver to Alaska", "is there a military discount", "do you rent appliances by the month", "can I pay with cryptocurrency", "do you sell used appliances",
    "what is your student discount", "do you install solar panels", "can I trade in my old phone", "do you deliver on Sundays at night", "is there a layaway plan",
    "do you offer a senior discount", "can you install a gas line where there is none", "do you repair appliances bought elsewhere at home for free", "do you price match online marketplaces from abroad",
    "can I return a mattress", "do you sell commercial kitchen equipment", "is there a referral bonus", "do you offer same hour delivery", "can I pay half now and half in cash to the driver",
    "what is the warranty on a Norvane appliance", "do you buy back old appliances for cash", "do you have a store in Kingsport", "is assembly of furniture included", "do you offer pet insurance with the plan",
    "can the installer mount my TV", "do you deliver to campsites", "do you take cheques from foreign banks", "is there a discount for teachers", "can I get a loaner fridge while mine is repaired",
    "do you charge for delivery to a storage unit",
]  # fmt: skip
SLANG = [("return", "send back"), ("refund", "money back"), ("installation", "hook up"), ("delivery", "drop off"), ("appliance", "unit"), ("protection plan", "extended warranty")]
BOILER = [
    "Policies can change; the version in force on the day of purchase applies to your order.",
    "Keep your order number at hand when you contact us: it starts with KB.",
    "This page is a summary. The full terms are printed on the back of your invoice.",
    "If something here is unclear, our support team can explain how it applies to your order.",
    "{c} serves the North, South, East, West and Central regions.",
]
FILLER = {
    "Returns": ["To start a return, sign in to your account and choose the order, or call support.", "Items must be clean and include all shelves, racks, hoses and manuals.", "A return is not complete until our team has inspected the item."],
    "Delivery": ["Please measure doorways, hallways and the space itself before delivery day.", "An adult must be present to sign for the order.", "Drivers cannot disconnect gas appliances."],
    "Installation": ["The installer tests the appliance before leaving.", "Installers cannot alter cabinets, countertops or wiring.", "Shut-off valves must be within reach and in working order."],
    "Warranty": ["Keep your invoice: it is your proof of purchase.", "Cosmetic damage reported after delivery day is not covered.", "Repairs are carried out by authorised technicians only."],
    "Money": ["Prices shown online include any instant savings.", "Only one promotional code can be used per order.", "Tax is calculated on the price after discounts."],
    "Help": ["Have the model code ready; it is on the rating plate inside the door.", "Unplug the appliance before any cleaning.", "If the problem continues, book a service visit from your account."],
}  # fmt: skip


@dataclass
class Rulebook:
    docs: pd.DataFrame  # doc_id, title, area, status, effective_from, effective_to, text
    facts: pd.DataFrame  # fact_id, doc_id, kind, value, sentence
    questions: pd.DataFrame  # question_id, text, fact_id, doc_id, answerable, kind, value


def build(seed: int) -> Rulebook:
    rng = np.random.default_rng([seed, 77])
    docs, facts, questions = [], [], []

    def add_doc(title: str, area: str, body: list[tuple[str, str, str, list[str]] | str], status: str = "current", start: str = "2025-01-01", end: str = "", filler: str = "Help") -> int:
        """body: plain sentences, or (kind, value, sentence, question variants) for a sentence that states a fact."""
        doc_id = len(docs)
        sentences = []
        for item in body:
            if isinstance(item, str):
                sentences.append(item)
                continue
            kind, value, sentence, asks = item
            fact_id = len(facts)
            facts.append(dict(fact_id=fact_id, doc_id=doc_id, kind=kind, value=value, sentence=sentence, current=status == "current"))
            sentences.append(sentence)
            if status == "current":  # nobody asks about a rule that no longer applies; the old page is only there to be found by mistake
                for ask in asks:
                    questions.append(dict(text=ask, fact_id=fact_id, doc_id=doc_id, answerable=True, kind=kind, value=value))
        extra = [str(s) for s in rng.choice(FILLER[filler], size=2, replace=False)]
        k = int(rng.integers(1, len(sentences) + 1)) if len(sentences) > 1 else 1
        sentences = sentences[:k] + extra[:1] + sentences[k:] + extra[1:] + [str(rng.choice(BOILER)).replace("{c}", COMPANY)]
        header = f"{COMPANY}: {title}. " + (f"In force from {start}." if status == "current" else f"ARCHIVED. This version applied from {start} to {end} and has been replaced.")
        docs.append(dict(doc_id=doc_id, title=title, area=area, status=status, effective_from=start, effective_to=end, text=header + " " + " ".join(sentences)))
        return doc_id

    V = lambda key: SIMPLE[key][0]  # noqa: E731
    fact = lambda key: (key, SIMPLE[key][0], SIMPLE[key][2].replace("{v}", SIMPLE[key][0]).replace("{c}", COMPANY), SIMPLE[key][3])  # noqa: E731

    # ---- one-off documents, built from SIMPLE
    areas = {"Refund timing": "Returns", "Standard delivery": "Delivery", "Express delivery": "Delivery", "Missed deliveries": "Delivery", "Damaged or defective on arrival": "Delivery",
             "Haul-away and recycling": "Installation", "Protection plan: service promise": "Warranty", "Protection plan: buying and cancelling": "Warranty", "Price match": "Money", "Financing": "Money",
             "Kettlebrook Plus membership": "Money", "Cancelling or changing an order": "Returns", "Out-of-warranty repairs": "Warranty", "Store pickup": "Delivery", "Contacting us": "Help",
             "Trade programme": "Money", "Gift cards": "Money", "Parts and accessories": "Returns"}  # fmt: skip
    for title, area in areas.items():
        add_doc(title, area, [fact(k) for k in SIMPLE if SIMPLE[k][1] == title], filler=area)

    # ---- returns: one page per group of products, with the version that was replaced on 1 September 2026
    for g, name in GROUPS.items():
        w = GROUP_WORDS[g]
        body = [
            ("return_window", f"{RETURN_DAYS[g]} days", f"{name.capitalize()} can be returned within {RETURN_DAYS[g]} days of delivery.",
             [f"how long do I have to return a {w[0]}", f"can I still send back my {w[1]} after two weeks", f"return window for {name}", f"how many days to return a {w[-1]}"]),
            ("restocking_fee", f"{RESTOCK[g]}%" if RESTOCK[g] else "no restocking fee",
             (f"Opened or installed {name} carry a restocking fee of {RESTOCK[g]}% of the price." if RESTOCK[g] else f"There is no restocking fee on {name}, opened or not."),
             [f"is there a restocking fee if I return an opened {w[0]}", f"how much do you keep if I send back a {w[1]} I already used", f"restocking fee for {name}"]),
        ]
        if g in PICKUP_FEE:
            body.append(("pickup_fee", f"${PICKUP_FEE[g]}", f"Collecting a returned item from your home costs ${PICKUP_FEE[g]}, waived when the item is defective or arrived damaged.",
                         [f"how much is the pickup when I return a {w[0]}", f"do I pay for you to collect a {w[2]} I am returning"]))
        add_doc(f"Returns: {name}", "Returns", body, start=CHANGE if g == "large" else "2025-01-01", filler="Returns")
        if g in RETURN_DAYS_OLD:
            add_doc(f"Returns: {name}", "Returns", [
                ("return_window", f"{RETURN_DAYS_OLD[g]} days", f"{name.capitalize()} can be returned within {RETURN_DAYS_OLD[g]} days of delivery.", []),
                ("restocking_fee", "no restocking fee", f"There is no restocking fee on {name}, opened or not.", []),
                ("pickup_fee", "$39", "Collecting a returned item from your home costs $39, waived when the item is defective or arrived damaged.", []),
            ], status="archived", start="2025-01-01", end="2026-08-31", filler="Returns")  # fmt: skip
    add_doc("Standard delivery", "Delivery", [("delivery_fee", "$39", "Standard delivery costs $39 per order.", []), ("delivery_free", "$399", "Delivery is free on orders of $399 or more.", [])],
            status="archived", start="2024-01-01", end="2024-12-31", filler="Delivery")  # fmt: skip
    add_doc("Price match", "Money", [("match_days", "7 days", "A lower price from an authorised local retailer is matched within 7 days of purchase.", [])], status="archived", start="2024-01-01", end="2024-12-31", filler="Money")
    add_doc("Protection plan: service promise", "Warranty", [("plan_response", "5 business days", "A technician visits within 5 business days of an approved claim.", []),
                                                               ("plan_lemon", "4 repairs", "After 4 repairs for the same fault within 12 months, the appliance is replaced.", [])],
            status="archived", start="2024-01-01", end="2025-06-30", filler="Warranty")  # fmt: skip

    # ---- one page per kind of appliance: installation, protection plan, care, error codes, how to return it
    for cat, info in CATEGORIES.items():
        noun = info["nouns"][0]
        art = "an" if noun[0] in "aeiou" else "a"
        if cat in INSTALL_FEE:
            add_doc(f"Installing a {cat}", "Installation", [
                ("install_fee", f"${INSTALL_FEE[cat]}", f"Installation of a {cat} costs ${INSTALL_FEE[cat]}.", [f"how much to install {art} {noun}", f"what do you charge to hook up {art} {noun}", f"{noun} installation price"]),
                ("install_time", f"{INSTALL_TIME[cat]} minutes", f"A standard {cat} installation takes about {INSTALL_TIME[cat]} minutes.", [f"how long does it take to install {art} {noun}", f"how much time should I plan for the {noun} install"]),
                f"The price includes the connection kit a standard {cat} needs and removal of the packaging.",
            ], filler="Installation")  # fmt: skip
        task, months = MAINTENANCE[cat]
        every = "every month" if months == 1 else f"every {months} months"
        add_doc(f"Looking after your {cat}", "Help", [
            ("maintenance", every, f"For a {cat}, {task} {every}.", [f"how often should I {task} on my {noun}", f"{noun} maintenance, when do I {task.split()[0]} it"]),
            f"A {cat} that is looked after uses less energy and lasts longer.",
        ])  # fmt: skip
        meanings = [str(m) for m in rng.choice(ERROR_MEANING_DRY if cat in DRY else ERROR_MEANING, size=len(info["errors"]), replace=False)]
        add_doc(f"Error codes: {cat}", "Help", [("error_code", m, f"Code {code} on a {cat} means {m}.", [f"what does {code} mean on my {noun}", f"my {noun} shows {code}, what is wrong"]) for code, m in zip(info["errors"], meanings)])
        lead = int(rng.integers(2, 6))
        add_doc(f"Preparing for your {cat} delivery", "Delivery", [
            ("prep", f"{lead} hours", (f"Empty and unplug the old {cat} at least {lead} hours before the delivery window." if info["large"] else f"Small parcels such as a {cat} are left with a neighbour only if you allow it {lead} hours ahead in your account."),
             [f"how long before delivery should I unplug my old {noun}"] if info["large"] else [f"can the courier leave my {noun} with a neighbour and how early must I say so"]),
        ], filler="Delivery")  # fmt: skip
    for tier, price in PLAN_PRICE.items():
        add_doc(f"Protection plan prices: appliances {tier}", "Warranty", [
            ("plan_price", f"${price}", f"The three-year protection plan for an appliance priced {tier} costs ${price}.", [f"how much is the 3 year plan for an appliance {tier}", f"protection plan price if my appliance cost {tier}"]),
            "The plan starts on the day the manufacturer's warranty ends.",
        ], filler="Warranty")  # fmt: skip

    # ---- one page per brand: the manufacturer's warranty
    for brand in BRANDS:
        add_doc(f"{brand} manufacturer warranty", "Warranty", [
            ("warranty_years", f"{WARRANTY_YEARS[brand]} year" + ("s" if WARRANTY_YEARS[brand] > 1 else ""), f"{brand} covers parts and labour for {WARRANTY_YEARS[brand]} year{'s' if WARRANTY_YEARS[brand] > 1 else ''} from delivery.",
             [f"how long is the warranty on a {brand}", f"is my {brand} still under warranty after a year and a half", f"{brand} warranty length"]),
            ("sealed_years", f"{SEALED_YEARS[brand]} years", f"The compressor and sealed cooling system of {brand} refrigerators are covered for {SEALED_YEARS[brand]} years.",
             [f"how long is the compressor covered on a {brand} fridge", f"{brand} sealed system warranty"]),
        ], filler="Warranty")  # fmt: skip
        add_doc(f"Registering a {brand} appliance", "Warranty", [
            ("register_days", f"{REGISTER_DAYS[brand]} days", f"Register a {brand} appliance within {REGISTER_DAYS[brand]} days of delivery to activate the full warranty.",
             [f"how long do I have to register my {brand}", f"deadline to register a {brand} appliance"]),
        ], filler="Warranty")  # fmt: skip

    # ---- one delivery sheet and one store page per city: the pages that look most alike
    for region, cities in REGIONS.items():
        for city in cities:
            days = [str(d) for d in sorted(rng.choice(WEEKDAYS, size=3, replace=False), key=WEEKDAYS.index)]
            said = f"{days[0]}, {days[1]} and {days[2]}"
            surcharge = int(rng.choice([0, 15, 25, 35, 45]))
            add_doc(f"Delivery in {city} ({region} region)", "Delivery", [
                ("delivery_days", said, f"Large appliances are delivered in {city} on {said}.", [f"what days do you deliver in {city}", f"which days can I get a fridge delivered in {city}", f"delivery days {city}"]),
                ("remote_fee", f"${surcharge}" if surcharge else "no surcharge", (f"Addresses outside the {city} metro zone pay a surcharge of ${surcharge}." if surcharge else f"There is no surcharge for addresses outside the {city} metro zone."),
                 [f"is there an extra charge for delivery outside {city}", f"I live outside {city}, do I pay more for delivery"]),
            ], filler="Delivery")  # fmt: skip
            opens, closes = int(rng.choice([8, 9, 10])), int(rng.choice([6, 7, 8, 9]))
            add_doc(f"{city} store", "Help", [
                ("store_hours", f"{opens} am to {closes} pm", f"The {city} store is open from {opens} am to {closes} pm, Monday to Saturday.", [f"when is the {city} store open", f"{city} store hours", f"what time does the store in {city} close"]),
                f"The pickup counter at the {city} store is at the rear entrance.",
            ])  # fmt: skip

    # ---- more pages per kind of appliance: returning it, what installation leaves out, repair times, rebates, last year's prices
    RETURN_PREP = {"refrigerator": ("defrosted and dry", 24), "washer": ("drained, with the transit bolts refitted", 12), "dryer": ("disconnected from the vent", 2), "dishwasher": ("drained and disconnected", 6),
                   "range": ("disconnected by a licensed fitter if it runs on gas", 24), "microwave": ("in its original box", 0), "vacuum": ("emptied, with the battery removed", 0),
                   "air conditioner": ("drained and upright", 8), "coffee machine": ("emptied and descaled", 0)}  # fmt: skip
    EXTRA_WORK = {"refrigerator": ("a water line longer than 6 feet", 35), "washer": ("a new shut-off valve", 55), "dryer": ("a gas conversion kit", 60), "dishwasher": ("cutting a cabinet opening", 120),
                  "range": ("an anti-tip bracket on tile", 20), "air conditioner": ("a wall sleeve", 85)}  # fmt: skip
    for cat, info in CATEGORIES.items():
        noun = info["nouns"][0]
        art = "an" if noun[0] in "aeiou" else "a"
        state, hours = RETURN_PREP[cat]
        add_doc(f"Returning a {cat}", "Returns", [
            ("return_prep", state, f"A {cat} being returned must be {state}" + (f" at least {hours} hours before pickup." if hours else "."), [f"what do I have to do to my {noun} before you collect it", f"how do I get my {noun} ready for a return"]),
            f"The driver will not collect a {cat} that is not ready.",
        ], filler="Returns")  # fmt: skip
        days = int(rng.integers(3, 12))
        add_doc(f"Repair times for a {cat}", "Warranty", [
            ("parts_days", f"{days} business days", f"Parts for a {cat} usually arrive within {days} business days of the technician's first visit.", [f"how long do parts for {'an' if noun[0] in 'aeiou' else 'a'} {noun} take", f"my {noun} repair is waiting on a part, how long is normal"]),
        ], filler="Warranty")  # fmt: skip
        rebate, claim = int(rng.choice([25, 40, 50, 75, 100, 150])), int(rng.choice([30, 45, 60, 90]))
        add_doc(f"Energy rebate for an efficient {cat}", "Money", [
            ("rebate", f"${rebate}", f"An efficient {cat} qualifies for a utility rebate of ${rebate}.", [f"is there a rebate for an energy efficient {noun}", f"how much is the energy rebate on {art} {noun}"]),
            ("rebate_claim", f"{claim} days", f"The rebate for a {cat} must be claimed within {claim} days of delivery.", [f"how long do I have to claim the rebate on my {noun}"]),
        ], filler="Money")  # fmt: skip
        if cat in EXTRA_WORK:
            work, cost = EXTRA_WORK[cat]
            add_doc(f"What {cat} installation does not include", "Installation", [
                ("install_extra", f"${cost}", f"Standard {cat} installation does not include {work}, which costs ${cost} extra.", [f"does {noun} installation include {work}", f"how much extra for {work} when you install my {noun}"]),
            ], filler="Installation")  # fmt: skip
            add_doc(f"Installing a {cat}", "Installation", [("install_fee", f"${INSTALL_FEE[cat] - 20}", f"Installation of a {cat} costs ${INSTALL_FEE[cat] - 20}.", [])],
                    status="archived", start="2024-01-01", end="2024-12-31", filler="Installation")  # fmt: skip
    for brand in BRANDS:
        years = int(rng.integers(5, 13))
        add_doc(f"{brand} parts and service", "Warranty", [
            ("parts_years", f"{years} years", f"{brand} keeps spare parts available for {years} years after a model is discontinued.", [f"how long are spare parts available for {brand}", f"can I still get parts for an old {brand}"]),
        ], filler="Warranty")  # fmt: skip
    for region in REGIONS:
        miles, fee = int(rng.choice([25, 30, 40, 50])), int(rng.choice([19, 29, 39]))
        add_doc(f"Service visits in the {region} region", "Warranty", [
            ("travel_fee", f"${fee}", f"In the {region} region, addresses more than {miles} miles from a service centre pay a travel fee of ${fee} per visit.", [f"is there a travel fee for a technician in the {region} region", f"I live far out in the {region}, do I pay for the technician to drive"]),
        ], filler="Warranty")  # fmt: skip
        for city in REGIONS[region]:
            fee, day = int(rng.choice([10, 12, 15, 20, 25])), str(rng.choice(WEEKDAYS))
            add_doc(f"Recycling drop-off in {city}", "Installation", [
                ("dropoff_fee", f"${fee}", f"Dropping an old appliance at the {city} recycling point costs ${fee} per unit.", [f"how much to drop off an old appliance in {city}", f"recycling fee at the {city} drop off"]),
                ("dropoff_day", day, f"The {city} recycling point accepts appliances on {day}s.", [f"what day can I drop off an old fridge in {city}"]),
            ], filler="Installation")  # fmt: skip
    PROMOS = [("Spring Sale 2026", "2026-03-15", "2026-04-15", 10, 799, "current"), ("Summer Cooling Event 2026", "2026-06-01", "2026-07-15", 12, 349, "current"), ("Laundry Pair Offer", "2026-01-01", "", 15, 1299, "current"),
              ("Kitchen Bundle Offer", "2026-01-01", "", 18, 2999, "current"), ("Holiday Price Guarantee 2026", "2026-11-01", "2026-12-31", 5, 499, "current"), ("Autumn Clearance 2026", "2026-09-15", "2026-10-31", 20, 199, "current"),
              ("Holiday Price Guarantee 2025", "2025-11-01", "2025-12-31", 8, 599, "archived"), ("Spring Sale 2025", "2025-03-15", "2025-04-15", 7, 999, "archived")]  # fmt: skip
    for name, start, end, pct, minimum, status in PROMOS:
        add_doc(name, "Money", [
            ("promo_pct", f"{pct}%", f"The {name} takes {pct}% off qualifying orders.", [f"how much off in the {name}", f"what is the discount for the {name}"]),
            ("promo_min", f"${minimum:,}", f"The {name} applies to orders of ${minimum:,} or more.", [f"minimum spend for the {name}"]),
        ], status=status, start=start, end=end or ("2025-12-31" if status == "archived" else ""), filler="Money")  # fmt: skip
    ONE = [("Tracking your order", "Delivery", "track_update", "every 2 hours", "Tracking information is updated {v} on delivery day.", ["how often does the tracking update", "why does my tracking not change during the day"]),
           ("Changing your account email", "Help", "email_change", "24 hours", "A change of email address takes effect within {v}, after you confirm it from the old address.", ["how long does it take to change my email on the account"]),
           ("Invoices and tax", "Money", "invoice_time", "1 business day", "The invoice is emailed within {v} of delivery.", ["when do I get my invoice", "how soon is the invoice sent"]),
           ("Tax-exempt purchases", "Money", "tax_exempt", "5 business days", "Tax-exempt status is reviewed within {v} of receiving the certificate.", ["how long to approve a tax exempt certificate"]),
           ("Measuring for your appliance", "Help", "clearance", "1 inch", "Leave at least {v} of clearance on each side and behind the appliance.", ["how much space should I leave around a new fridge", "how much clearance does an appliance need"]),
           ("Water filter subscription", "Money", "filter_discount", "10%", "Water filters on subscription are {v} cheaper and arrive every six months.", ["is there a discount for a water filter subscription"]),
           ("Your data", "Help", "data_retention", "24 months", "Order records are kept for {v} after the last purchase and then anonymised.", ["how long do you keep my data", "when is my order history deleted"]),
           ("Gift receipts", "Returns", "gift_return", "store credit", "An item returned with a gift receipt is refunded as {v}.", ["how is a gift refunded if I return it", "can I get cash back with a gift receipt"]),
           ("Business accounts", "Money", "net_terms", "30 days", "Approved business accounts pay invoices within {v}.", ["what are the payment terms for a business account"]),
           ("Open-box grading", "Returns", "openbox_warranty", "90 days", "Open-box and floor models carry a {v} store warranty on top of what remains of the manufacturer's.", ["what warranty comes with an open box appliance", "is a floor model covered"]),
           ("Holiday delivery cut-off", "Delivery", "holiday_cutoff", "December 18", "Orders placed by {v} are delivered before the holidays in all regions.", ["last day to order for delivery before the holidays", "will it arrive before christmas if I order now"]),
           ("Delivery to apartments", "Delivery", "lift_booking", "48 hours", "If your building needs a lift booking or a certificate of insurance, tell us at least {v} before delivery.", ["my building needs a certificate of insurance for deliveries, how early do you need to know"]),
           ("Product recalls", "Help", "recall_notice", "10 days", "Owners of a recalled model are contacted within {v} of the manufacturer's notice.", ["how will I know if my appliance is recalled"]),
           ("Using a promotional code", "Money", "promo_after", "7 days", "A code forgotten at checkout can be applied afterwards within {v} of the order.", ["I forgot to use my promo code, can you still apply it", "how long after ordering can a coupon be added"]),
           ("Split payments", "Money", "split_cards", "2 cards", "An order can be split across up to {v}.", ["can I pay with more than one card", "how many cards can I split a payment over"]),
           ("Accessibility services", "Help", "accessible_slot", "2 hours", "Customers who need assistance can book a narrower delivery window of {v} at no charge.", ["can I get a shorter delivery window for accessibility reasons"]),
           ("Returns of financed purchases", "Returns", "finance_return", "2 billing cycles", "After a financed item is returned, the adjustment shows on your statement within {v}.", ["I returned something I financed, when does my statement change"]),
           ("Bulk orders", "Money", "bulk_quote", "2 business days", "Quotes for orders of ten appliances or more are answered within {v}.", ["how fast do you quote a bulk order"]),
           ("Returning part of a bundle", "Returns", "bundle_return", "the bundle discount is reversed", "If one item of a bundle is returned, {v} on the items you keep.", ["what happens to my bundle discount if I return one of the appliances"]),
           ("Lost gift cards", "Money", "gift_lost", "12 months", "A lost gift card is replaced with the original receipt within {v} of purchase.", ["I lost my gift card, can it be replaced"]),
           ("Booking installation after delivery", "Installation", "install_later", "14 days", "Installation can be added to an order up to {v} after delivery, at the standard price.", ["can I add installation after the appliance was delivered", "how long after delivery can I still book the hook up"]),
           ("Writing a review", "Help", "review_wait", "3 days", "Reviews are published within {v}, after a check for personal information.", ["how long until my review shows on the site"])]  # fmt: skip
    for title, area, kind, value, sentence, asks in ONE:
        add_doc(title, area, [(kind, value, sentence.replace("{v}", value), asks)], filler=area if area in FILLER else "Help")

    article = lambda text: re.sub(r"\b([Aa]) (air conditioner|oven|open-box)", r"\1n \2", text)  # noqa: E731  'a air conditioner' is what a template writes
    for d in docs:
        d["title"], d["text"] = article(d["title"]), article(d["text"])
    for f in facts:
        f["sentence"] = article(f["sentence"])
    for item in questions:
        item["text"] = article(item["text"])
    questions = pd.DataFrame(questions)
    spanish = questions["text"].str.contains("español")
    questions["lang"] = np.where(spanish, "es", "en")
    extra = pd.DataFrame(dict(text=UNANSWERABLE, fact_id=-1, doc_id=-1, answerable=False, kind="none", value="", lang="en"))
    questions = pd.concat([questions, extra], ignore_index=True)
    # customers do not use the rulebook's words
    said = []
    for text in questions["text"]:
        for formal, casual in SLANG:
            if formal in text and rng.random() < 0.35:
                text = text.replace(formal, casual)
        said.append(text[:1].upper() + text[1:] + ("?" if rng.random() < 0.8 else ""))
    questions["text"] = said
    questions.insert(0, "question_id", np.arange(len(questions)))
    return Rulebook(pd.DataFrame(docs), pd.DataFrame(facts), questions)
