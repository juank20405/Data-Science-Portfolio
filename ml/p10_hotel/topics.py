"""The topics this project must demonstrate, and what each one means in this project.

Each entry is (inventory key, English label used in the notebook, meaning in the context of this project).
The notebook's glossary prints this table and a test fails if any topic was not demonstrated.
"""

TOPICS: list[tuple[str, str, str]] = [
    # ---- method topics every project repeats
    (
        "CRISP-DM",
        "CRISP-DM",
        "The order of work: business question, data, preparation, modelling, evaluation, deployment. The chapters follow it: the hotels and their costs, the export, the model, the two decisions, the money.",
    ),
    (
        "reproducibilidad",
        "reproducibility",
        "Anyone who runs the notebook gets the same figures: fixed seed, pinned library versions, a simulator that is part of the project, and tests at the end.",
    ),
    (
        "semilla",
        "seed",
        "The number that starts the random generator; with 20270518 the same requests, the same cancellations and the same price test come out on every run.",
    ),
    (
        "EDA",
        "EDA",
        "Looking before modelling: how full the hotels are, what guests pay by season, who cancels, how long before arrival, and which columns were filled in after the outcome.",
    ),
    (
        "d de Cohen",
        "Cohen's d",
        "A difference of means in units of the spread between bookings; used for the lead time of the guests who did not arrive against those who did, on a log scale.",
    ),
    (
        "V de Cramér",
        "Cramér's V",
        "Strength of the link between two categories from 0 to 1; used for deposit type and for sales channel against whether the guest arrived.",
    ),
    (
        "eta cuadrado",
        "eta squared",
        "Share of the variation of a number that a grouping explains; here how much of the weekly rate is explained by the hotel, by the season and by the two together (partial eta squared).",
    ),
    (
        "r de rango biserial",
        "rank-biserial r",
        "Effect size of the Mann-Whitney test: out of every pair made of a booking that fell through and one that did not, how much more often the first had the longer lead time.",
    ),
    (
        "odds ratio y riesgo relativo",
        "odds ratio and relative risk",
        "Two ways of comparing a rate between two groups; here bookings from online agencies against direct bookings, and flexible bookings against non-refundable ones.",
    ),
    (
        "baseline",
        "baseline",
        "What is done today, the reference for every gain: a room is sold only while a room is free, and the rate follows the rate card with the manager's adjustments.",
    ),
    (
        "benchmark",
        "benchmark",
        "The simple alternative any proposal has to beat: one flat percentage above capacity for the limit, and a spreadsheet table by deposit type and days left for the probabilities.",
    ),
    (
        "navaja de Occam",
        "Occam's razor",
        "Between two answers that cannot be told apart, keep the simpler one; applied to logistic regression against CatBoost, and to a flat limit against the model's limit.",
    ),
    (
        "glosario aplicado",
        "applied glossary",
        "Chapter 14: every term of the project, defined by what it did here.",
    ),
    # ---- topics of this project
    (
        "ANOVA de dos vías",
        "two-way ANOVA",
        "One test for two groupings at once and for their interaction: does the rate depend on the hotel, on the season, and does the season mean something different in each hotel?",
    ),
    (
        "clasificación de cancelaciones con probabilidades calibradas",
        "cancellation classifier with calibrated probabilities",
        "A model that gives every booking on the books a chance of not arriving, corrected so that of the bookings given 20%, about 20% really fall through; without that, counting expected guests is wrong.",
    ),
    (
        "regresión de elasticidad precio–demanda",
        "price elasticity regression",
        "A regression of the logarithm of requests on the logarithm of price: its slope is the percentage of demand lost for each 1% of price. Estimated badly from history and well from a price test.",
    ),
    (
        "Ocupación",
        "occupancy",
        "Rooms occupied divided by rooms available. The first of the three figures every hotel reads each morning.",
    ),
    (
        "ADR",
        "ADR (average daily rate)",
        "Room revenue divided by rooms occupied: what an occupied room pays on average.",
    ),
    (
        "RevPAR",
        "RevPAR",
        "Room revenue divided by rooms available, occupied or not: occupancy multiplied by ADR. It is the figure both decisions of this project try to raise.",
    ),
    (
        "ingresos por noche",
        "revenue per night",
        "Room revenue of a hotel on one night; summed over the year it is the top line of the profit and loss account.",
    ),
    (
        "antelación de la reserva",
        "booking lead time",
        "Days between the day a booking is made and the arrival. The longer a booking waits, the more days it has to be cancelled: the simulator's planted truth.",
    ),
    (
        "tasa de cancelación",
        "cancellation rate",
        "Share of bookings cancelled before arrival; with the no-shows it makes the share of bookings that never become a guest.",
    ),
    (
        "EBITDA",
        "EBITDA",
        "Revenue less commissions, variable and fixed costs, before depreciation, interest and tax: what the hotels' operation leaves.",
    ),
    (
        "margen neto",
        "net margin",
        "Net profit divided by revenue: of every dollar a guest pays, what is left after every cost, interest and tax.",
    ),
    (
        "simulación de overbooking",
        "overbooking simulation",
        "Drawing who turns up, booking by booking, with the model's probabilities, to see how many guests a night ends with; and replaying three years of requests under each rule for accepting bookings.",
    ),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: meaning for _, en, meaning in TOPICS}
