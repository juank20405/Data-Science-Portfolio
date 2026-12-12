"""Turns an order's story into the words a customer would write, and remembers which words name what.

A text is built as a list of pieces. Most pieces are plain words; some are fills of a slot that names something
(a model, a person, a city, a date, an amount, an order number). Because the pieces are kept until the very end,
the simulator knows the exact characters of every named thing even after typos have been sprinkled over the rest:
that is the answer key of the entity recognition chapter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import lexicon as lex

ENTITY_TYPES = ["PRODUCT", "PERSON", "LOCATION", "DATE", "MONEY", "ORDER"]

# ---------------------------------------------------------------------------------------------------------------
# The catalogue: nine kinds of appliance, six invented brands.
# ---------------------------------------------------------------------------------------------------------------
CATEGORIES: dict[str, dict] = {
    "refrigerator": dict(code="RF", large=True, install=0.25, price=(900, 2600), nouns=["fridge", "refrigerator"], es="refrigerador",
                         parts=["ice maker", "door seal", "water dispenser", "crisper drawer", "compressor", "door shelf"], features=["ice maker", "water dispenser", "freezer drawer", "door alarm"],
                         fail=["cool", "stay cold", "freeze"], fail_s=["cooled", "ran", "worked"], good=["cools", "keeps everything cold", "runs"],
                         bad_out=["food spoils in days", "milk is warm by morning", "everything in the freezer thawed"], good_out=["everything stays cold", "produce lasts twice as long"],
                         leak=["leaks water onto the floor", "leaves a puddle under the crisper", "ices up at the back"], coping=["living out of a cooler", "buying ice every day", "eating takeout"],
                         irony=["warm milk", "a freezer full of soup", "the sound of a helicopter in your kitchen"], errors=["5E", "22E", "dF", "ER FF"]),
    "washer": dict(code="WM", large=True, install=0.45, price=(600, 1500), nouns=["washer", "washing machine"], es="lavadora",
                   parts=["drum", "door latch", "drain pump", "detergent drawer", "control knob", "door seal"], features=["quick wash cycle", "steam cycle", "delay start", "drum light"],
                   fail=["spin", "drain", "fill", "finish a cycle"], fail_s=["spun", "drained", "worked"], good=["washes", "cleans", "spins"],
                   bad_out=["clothes come out soaking wet", "clothes come out still soapy", "towels come out smelling worse"], good_out=["clothes come out fresh", "clothes come out almost dry"],
                   leak=["leaks from the door", "leaves water all over the laundry room", "floods the floor on the spin cycle"], coping=["going to the laundromat", "washing clothes in the tub", "borrowing my neighbor's washer"],
                   irony=["wet clothes", "a flooded laundry room", "walking machines"], errors=["UE", "OE", "E21", "LE"]),
    "dryer": dict(code="DR", large=True, install=0.30, price=(550, 1300), nouns=["dryer"], es="secadora",
                  parts=["drum belt", "lint filter", "heating element", "door", "moisture sensor"], features=["steam refresh", "sensor dry", "wrinkle guard", "drum light"],
                  fail=["heat", "dry", "tumble"], fail_s=["heated", "dried", "worked"], good=["dries", "heats", "runs"],
                  bad_out=["clothes come out damp after two cycles", "towels take three hours", "everything comes out wrinkled and warm"], good_out=["clothes come out dry and soft", "a full load dries in 40 minutes"],
                  leak=["squeals the whole cycle", "shuts off after ten minutes", "gets hot enough to scorch a shirt"], coping=["hanging laundry all over the house", "going to the laundromat", "drying clothes on chairs"],
                  irony=["damp towels", "three hour drying cycles", "the smell of burning lint"], errors=["HE", "d80", "E64", "tE1"]),
    "dishwasher": dict(code="DW", large=True, install=0.60, price=(450, 1400), nouns=["dishwasher"], es="lavavajillas",
                       parts=["drain pump", "top rack", "door latch", "spray arm", "control panel", "bottom rack wheel"], features=["third rack", "quick wash cycle", "sanitize cycle", "soil sensor"],
                       fail=["drain", "clean", "dry", "start"], fail_s=["drained", "cleaned", "worked"], good=["cleans", "dries", "washes"],
                       bad_out=["dishes come out dirty", "glasses come out cloudy", "everything comes out wet"], good_out=["dishes come out spotless", "glasses come out sparkling"],
                       leak=["leaks", "is leaking from the door", "leaked all over the floor", "leaves a puddle every cycle"], coping=["washing dishes by hand", "eating off paper plates", "doing dishes in the sink"],
                       irony=["hand washing dishes", "a wet kitchen floor", "cloudy glasses"], errors=["E24", "E15", "i30", "E09"]),
    "range": dict(code="RG", large=True, install=0.35, price=(700, 2400), nouns=["oven", "range", "stove"], es="estufa",
                  parts=["igniter", "oven door", "left burner", "control knob", "temperature probe", "broiler element"], features=["air fry mode", "convection mode", "self clean", "griddle burner"],
                  fail=["heat", "bake evenly", "light", "hold temperature"], fail_s=["heated", "baked", "worked"], good=["bakes", "heats", "cooks"],
                  bad_out=["everything comes out burnt on one side", "it takes 40 minutes to preheat", "cookies come out raw in the middle"], good_out=["everything bakes evenly", "it preheats in minutes"],
                  leak=["smells like gas when it lights", "trips the breaker", "clicks nonstop"], coping=["eating takeout", "cooking on a hot plate", "living on microwave dinners"],
                  irony=["half raw chicken", "cold dinners", "a smoke alarm concert"], errors=["F2", "F10", "E1 F5", "F9"]),
    "microwave": dict(code="MW", large=False, install=0.0, price=(120, 480), nouns=["microwave"], es="microondas",
                      parts=["turntable", "door latch", "keypad", "handle", "interior light"], features=["sensor reheat", "popcorn button", "inverter defrost", "mute option"],
                      fail=["heat", "turn on", "spin"], fail_s=["heated", "worked", "ran"], good=["heats", "reheats", "works"],
                      bad_out=["food comes out cold in the middle", "it takes five minutes to warm a cup of coffee", "the plate stops turning"], good_out=["food comes out evenly hot", "popcorn comes out perfect"],
                      leak=["sparks inside", "hums and does nothing", "shuts off mid cycle"], coping=["reheating everything on the stove", "eating cold leftovers"],
                      irony=["cold leftovers", "sparks with your popcorn", "lukewarm coffee"], errors=["SE", "F3", "E-11", "door"]),
    "vacuum": dict(code="VC", large=False, install=0.0, price=(150, 700), nouns=["vacuum", "vacuum cleaner"], es="aspiradora",
                   parts=["brush roll", "battery", "hose", "dust bin", "charger", "filter"], features=["pet hair tool", "LED headlight", "boost mode", "wall dock"],
                   fail=["pick up anything", "hold a charge", "turn on"], fail_s=["picked up", "ran", "worked"], good=["picks up", "cleans", "works"],
                   bad_out=["it leaves half the dirt behind", "the battery dies in ten minutes", "it spits dust back out"], good_out=["the carpet looks new", "it picks up everything in one pass"],
                   leak=["loses suction after five minutes", "clogs constantly", "overheats and shuts off"], coping=["sweeping by hand", "borrowing my sister's vacuum"],
                   irony=["sweeping by hand", "ten minute batteries", "pushing dirt around"], errors=["E2", "F4", "red light", "E5"]),
    "air conditioner": dict(code="AC", large=True, install=0.50, price=(350, 1600), nouns=["air conditioner", "AC", "AC unit"], es="aire acondicionado",
                            parts=["remote", "compressor", "filter", "fan", "thermostat", "drain line"], features=["sleep mode", "wifi control", "dry mode", "quiet mode"],
                            fail=["cool", "turn on", "hold a temperature"], fail_s=["cooled", "ran", "worked"], good=["cools", "runs", "works"],
                            bad_out=["the room never gets below 80", "it blows warm air", "it freezes up every night"], good_out=["the whole floor is cool in minutes", "the bedroom stays cool all night"],
                            leak=["drips water down the wall", "leaks onto the floor", "trips the breaker"], coping=["sleeping with three fans", "sweating through the nights", "staying at my sister's"],
                            irony=["a sauna at home", "warm air on a hot day", "indoor rain"], errors=["E5", "P1", "F1", "H3"]),
    "coffee machine": dict(code="CM", large=False, install=0.0, price=(90, 900), nouns=["coffee machine", "espresso machine", "coffee maker"], es="cafetera",
                           parts=["water tank", "frother", "portafilter", "drip tray", "grinder", "steam wand"], features=["milk frother", "built in grinder", "cup warmer", "timer"],
                           fail=["brew", "heat", "froth", "pump"], fail_s=["brewed", "heated", "worked"], good=["brews", "heats", "froths"],
                           bad_out=["coffee comes out lukewarm", "it brews half a cup and stops", "the grinder jams every morning"], good_out=["the coffee comes out hot and strong", "espresso comes out better than the cafe"],
                           leak=["leaks water all over the counter", "drips from the bottom", "sprays steam from the side"], coping=["buying coffee every morning", "using instant coffee", "boiling water in a pot"],
                           irony=["lukewarm coffee", "a puddle with your espresso", "decaf mornings"], errors=["E3", "E8", "descale", "Err 2"]),
}  # fmt: skip
BRANDS = ["Tessaro", "Halden", "Brisanne", "Kovalt", "Mirelo", "Ostren"]
REGIONS = {"North": ["Ashford", "Brookhaven", "Calder"], "South": ["Marlow", "Pinecrest", "Redwater"], "East": ["Eastvale", "Fairmont", "Glenrock"],
           "West": ["Westbury", "Lakemont", "Harlow"], "Central": ["Oakridge", "Midvale", "Stonebridge"]}  # fmt: skip
PEOPLE = ["Maria", "James", "Priya", "Luis", "Hannah", "Marcus", "Elena", "Tom", "Aisha", "Carlos", "Nina", "Derek", "Sofia", "Ben", "Grace", "Omar", "Julia", "Kevin",
          "Rosa", "Dan", "Leah", "Victor", "Amy", "Sam", "Ines", "Paul", "Tara", "Diego", "Ruth", "Andre"]  # fmt: skip
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
MONTHS_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]

# ---------------------------------------------------------------------------------------------------------------
# The grammar: "[a|b]" picks one, "{slot}" is filled from the order.
# ---------------------------------------------------------------------------------------------------------------
_TREES: dict[str, list] = {}


def _parse(text: str, i: int = 0, inside: bool = False):
    """Parse from position i into a sequence of nodes; stops at '|' or ']' when inside brackets."""
    nodes, buf = [], []
    while i < len(text):
        ch = text[i]
        if ch == "[":
            if buf:
                nodes.append(("lit", "".join(buf)))
                buf = []
            options = []
            i += 1
            while True:
                seq, i = _parse(text, i, True)
                options.append(seq)
                if text[i] == "]":
                    break
                i += 1  # skip '|'
            nodes.append(("alt", options))
            i += 1
        elif ch == "{":
            j = text.index("}", i)
            if buf:
                nodes.append(("lit", "".join(buf)))
                buf = []
            nodes.append(("slot", text[i + 1 : j]))
            i = j + 1
        elif inside and ch in "|]":
            break
        else:
            buf.append(ch)
            i += 1
    if buf:
        nodes.append(("lit", "".join(buf)))
    return nodes, i


def tree(template: str) -> list:
    if template not in _TREES:
        _TREES[template] = _parse(template.lstrip("~"))[0]
    return _TREES[template]


def _walk(nodes: list, rng: np.random.Generator, fill, out: list) -> None:
    for kind, value in nodes:
        if kind == "lit":
            out.append([value, None])
        elif kind == "slot":
            out.append(list(fill(value, rng)))
        else:
            _walk(value[int(rng.integers(len(value)))], rng, fill, out)


def render(template: str, rng: np.random.Generator, fill) -> list[list]:
    """One random reading of a template, as pieces [text, entity type or None]."""
    out: list[list] = []
    _walk(tree(template), rng, fill, out)
    return [p for p in out if p[0]]


def n_readings(template: str) -> int:
    """How many different sentences a template can produce, before slots are filled."""

    def count(nodes) -> int:
        total = 1
        for kind, value in nodes:
            if kind == "alt":
                total *= sum(count(v) for v in value)
        return total

    return count(tree(template))


# ---------------------------------------------------------------------------------------------------------------
# Slots: how a number of days, an amount or a date is said out loud.
# ---------------------------------------------------------------------------------------------------------------
def say_days(days: float, rng: np.random.Generator) -> str:
    d = max(1, int(round(days)))
    if d >= 25 and rng.random() < 0.6:
        m = max(1, round(d / 30))
        return rng.choice(["a month", "almost a month", "over a month"]) if m == 1 else f"{NUMBER_WORDS[m] if m <= 10 else m} months"
    if d >= 6 and (d % 7 <= 1 or d % 7 == 6 or rng.random() < 0.35):
        w = max(1, round(d / 7))
        if w == 1:
            return str(rng.choice(["a week", "a full week", "one week"]))
        return f"{NUMBER_WORDS[w] if w <= 10 and rng.random() < 0.6 else w} weeks"
    if d == 1:
        return str(rng.choice(["a day", "one day", "a full day"]))
    return f"{NUMBER_WORDS[d] if d <= 10 and rng.random() < 0.45 else d} days"


def say_days_es(days: float, rng: np.random.Generator) -> str:
    d = max(1, int(round(days)))
    if d >= 25:
        m = max(1, round(d / 30))
        return "un mes" if m == 1 else f"{m} meses"
    if d >= 7 and d % 7 <= 1:
        w = round(d / 7)
        return "una semana" if w == 1 else f"{w} semanas"
    return "un día" if d == 1 else f"{d} días"


def say_money(value: float, rng: np.random.Generator) -> str:
    v = int(round(value))
    r = rng.random()
    if r < 0.55:
        return f"${v:,}" if rng.random() < 0.7 else f"${v}"
    if r < 0.70:
        return f"${v:,}.00" if v < 1000 else f"${v:,}"
    if r < 0.85:
        return f"{v} dollars"
    return f"{v} bucks"


def say_date(day: np.datetime64, rng: np.random.Generator) -> str:
    y, m, d = (int(x) for x in str(day)[:10].split("-"))
    suffix = "th" if 10 <= d % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    weekday = WEEKDAYS[(day.astype("datetime64[D]").astype(int) + 3) % 7]
    r = rng.random()
    if r < 0.30:
        return f"{MONTHS[m - 1]} {d}{suffix if rng.random() < 0.6 else ''}"
    if r < 0.45:
        return f"the {d}{suffix}"
    if r < 0.60:
        return f"{m}/{d}"
    if r < 0.72:
        return f"{MONTHS[m - 1][:3]} {d}"
    if r < 0.88:
        return weekday if rng.random() < 0.6 else f"last {weekday}"
    return f"{m}/{d}/{str(y)[2:]}"


def say_model(brand: str, code: str, noun: str, rng: np.random.Generator) -> str:
    r = rng.random()
    shown = code
    s = rng.random()
    if s < 0.10:
        shown = code.replace("-", "")
    elif s < 0.18:
        shown = code.replace("-", " ")
    elif s < 0.26:
        shown = code.lower()
    if r < 0.50:
        return f"{brand} {shown}"
    if r < 0.82:
        return shown
    return brand


def say_order(order_no: int, rng: np.random.Generator) -> str:
    r = rng.random()
    if r < 0.40:
        return f"#KB-{order_no}"
    if r < 0.70:
        return f"KB-{order_no}"
    if r < 0.85:
        return f"KB{order_no}"
    return f"#{order_no}"


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


@dataclass
class Story:
    """What one order looked like from the customer's side: the fills every template can ask for."""

    category: str
    brand: str
    code: str
    city: str
    order_no: int
    promised: np.datetime64
    late_days: float = 0.0
    owned_days: float = 20.0
    waiting_days: float = 12.0
    paid: float = 800.0
    amount: float = 120.0
    fee: float = 79.0
    refund: float = 800.0
    hold_minutes: float = 45.0
    contacts: int = 3
    person: str = "Maria"
    _noun: str | None = field(default=None, repr=False)

    def fill(self, name: str, rng: np.random.Generator) -> tuple[str, str | None]:
        c = CATEGORIES[self.category]
        pick = lambda options: str(options[int(rng.integers(len(options)))])  # noqa: E731
        if self._noun is None:  # a writer sticks to one word for the thing they bought
            self._noun = pick(c["nouns"])
        late = self.late_days if self.late_days >= 1 else float(rng.integers(1, 5))
        times = max(2, self.contacts)
        match name:
            case "prod":
                return self._noun, None
            case "prod_cap":
                return cap(self._noun), None
            case "prod_es":
                return c["es"], None
            case "model":
                return say_model(self.brand, self.code, self._noun, rng), "PRODUCT"
            case "brand":
                return self.brand, "PRODUCT"
            case "part":
                return pick(c["parts"]), None
            case "part_cap":
                return cap(pick(c["parts"])), None
            case "feature":
                return pick(c["features"]), None
            case "feature_cap":
                return cap(pick(c["features"])), None
            case "fail_verb":
                return pick(c["fail"]), None
            case "fail_verb_s":
                return pick(c["fail_s"]), None
            case "good_verb_cap":
                return cap(pick(c["good"])), None
            case "bad_out_cap":
                return cap(pick(c["bad_out"])), None
            case "good_out_cap":
                return cap(pick(c["good_out"])), None
            case "leak_phrase":
                return pick(c["leak"]), None
            case "coping":
                return pick(c["coping"]), None
            case "irony":
                return pick(c["irony"]), None
            case "error":
                return pick(c["errors"]), None
            case "late":
                return say_days(late, rng), None
            case "late_cap":
                return cap(say_days(late, rng)), None
            case "late_es":
                return say_days_es(late, rng), None
            case "owned":
                return say_days(self.owned_days, rng), None
            case "owned_cap":
                return cap(say_days(self.owned_days, rng)), None
            case "owned_es":
                return say_days_es(self.owned_days, rng), None
            case "waiting":
                return say_days(self.waiting_days, rng), None
            case "waiting_cap":
                return cap(say_days(self.waiting_days, rng)), None
            case "waiting_es":
                return say_days_es(self.waiting_days, rng), None
            case "date":
                return say_date(self.promised + np.timedelta64(int(rng.integers(-1, 3)), "D"), rng), "DATE"
            case "date_es":
                y, m, d = (int(x) for x in str(self.promised)[:10].split("-"))
                return f"{d} de {MONTHS_ES[m - 1]}", "DATE"
            case "city":
                return self.city, "LOCATION"
            case "person":
                return self.person, "PERSON"
            case "person2":
                return str(PEOPLE[(PEOPLE.index(self.person) + 7) % len(PEOPLE)]), "PERSON"
            case "order":
                return say_order(self.order_no, rng), "ORDER"
            case "paid":
                return say_money(self.paid, rng), "MONEY"
            case "amount":
                return say_money(self.amount, rng), "MONEY"
            case "fee":
                return say_money(self.fee, rng), "MONEY"
            case "fee2":
                return say_money(max(15, self.fee * 0.6), rng), "MONEY"
            case "refund":
                return say_money(self.refund, rng), "MONEY"
            case "hold" | "hold_cap":
                m = self.hold_minutes
                said = f"{int(round(m / 5) * 5)} minutes" if m < 55 else ("an hour" if m < 80 else ("an hour and a half" if m < 105 else f"{NUMBER_WORDS[min(10, round(m / 60))]} hours"))
                return (cap(said) if name == "hold_cap" else said), None
            case "hold_es":
                return ("una hora" if self.hold_minutes >= 50 else f"{int(round(self.hold_minutes / 5) * 5)} minutos"), None
            case "times":
                return ("twice" if times == 2 else f"{NUMBER_WORDS[times] if times <= 10 and rng.random() < 0.6 else times} times"), None
            case "times_cap":
                return f"{cap(NUMBER_WORDS[times]) if times <= 10 else times} calls", None
            case "times_n":
                return (NUMBER_WORDS[times] if times <= 10 else str(times)), None
            case "three":
                n = int(rng.integers(3, 6))
                return (NUMBER_WORDS[n] if rng.random() < 0.6 else str(n)), None
            case "n_spam":
                return str(int(rng.integers(100, 999))), None
        raise KeyError(name)


# ---------------------------------------------------------------------------------------------------------------
# Noise: how people actually type.
# ---------------------------------------------------------------------------------------------------------------
_NEIGHBOURS = {"a": "sq", "s": "ad", "d": "sf", "e": "wr", "r": "et", "t": "ry", "i": "uo", "o": "ip", "n": "bm", "m": "n", "l": "k", "c": "xv", "u": "yi", "h": "gj", "g": "fh"}
_ABBREVIATIONS = [(r"\bcustomer service\b", "cust svc"), (r"\bwith\b", "w/"), (r"\bbecause\b", "bc"), (r"\band\b", "&"), (r"\bthrough\b", "thru"), (r"\byou\b", "u"), (r"\bpeople\b", "ppl")]
_WORD = re.compile(r"[A-Za-z]{4,}")
EMOJI = {"pos": ["👍", "😊", "😍", "🙌"], "neg": ["😡", "🙄", "👎", "😤"], "neu": ["🤷", "😐"]}


def _typo(word: str, rng: np.random.Generator) -> str:
    i = int(rng.integers(1, len(word) - 1))
    r = rng.random()
    if r < 0.30:  # two letters swapped
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if r < 0.55:  # a letter dropped
        return word[:i] + word[i + 1 :]
    if r < 0.75:  # a letter doubled
        return word[:i] + word[i] + word[i:]
    near = _NEIGHBOURS.get(word[i].lower())
    return word[:i] + (near[int(rng.integers(len(near)))] if near else word[i]) + word[i + 1 :]


@dataclass
class Writer:
    """How one customer types. Drawn once per customer, so a careless writer is careless in every text."""

    typo_rate: float = 0.0
    no_apostrophes: bool = False
    lower_case: bool = False
    shouts: bool = False
    abbreviates: bool = False
    emphatic: bool = False
    emoji: bool = False


def scuff(pieces: list[list], writer: Writer, rng: np.random.Generator, mood: str = "neu") -> list[list]:
    """Apply a writer's habits to the plain pieces. Named things keep their boundaries; some writers lower-case them too."""
    out = []
    for text, tag in pieces:
        if tag is None:
            if writer.abbreviates:
                for pattern, short in _ABBREVIATIONS:
                    if rng.random() < 0.5:
                        text = re.sub(pattern, short, text)
            if writer.no_apostrophes:
                text = text.replace("'", "")
            if writer.typo_rate > 0:
                text = _WORD.sub(lambda m: _typo(m.group(0), rng) if rng.random() < writer.typo_rate else m.group(0), text)
            if writer.emphatic:
                text = re.sub(r"\.$", lambda m: str(rng.choice(["!!!", "!!", "...", "."])), text)
        if writer.shouts and tag != "ORDER":
            text = text.upper()
        elif writer.lower_case and tag != "ORDER":
            text = text.lower()
        out.append([text, tag])
    if writer.emoji and rng.random() < 0.7:
        out.append([" " + str(rng.choice(EMOJI[mood])), None])
    return out


def join(clauses: list[list[list]]) -> tuple[str, list[tuple[int, int, str]]]:
    """Clauses to one string, with the characters of every named thing."""
    text, spans = "", []
    for k, clause in enumerate(clauses):
        if k:
            text += " "
        for piece, tag in clause:
            if tag is not None:
                spans.append((len(text), len(text) + len(piece), tag))
            text += piece
    return text, spans


def clause(template: str, story: Story, rng: np.random.Generator) -> list[list]:
    return render(template, rng, story.fill)


def lower_first(pieces: list[list]) -> list[list]:
    """For a clause that continues a sentence after a comma: 'but the installer...'."""
    if pieces and pieces[0][1] is None and pieces[0][0][:2] not in ("I ", "I'"):
        pieces[0][0] = pieces[0][0][:1].lower() + pieces[0][0][1:]
    return pieces


def variety() -> dict[str, int]:
    """How many different sentences the phrase bank can produce before slots are filled, by part."""
    count = lambda groups: int(sum(n_readings(t) for group in groups for t in group))  # noqa: E731
    return {
        "complaints": count(lex.NEG.values()), "praise": count(lex.POS.values()), "sarcasm": count(lex.SARCASM.values()), "tickets": count(lex.TICKETS.values()),
        "context": count([lex.CONTEXT]), "templates": sum(len(v) for bank in (lex.NEG, lex.POS, lex.SARCASM, lex.TICKETS) for v in bank.values()) + len(lex.CONTEXT),
    }  # fmt: skip
