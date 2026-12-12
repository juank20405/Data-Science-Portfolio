"""The topics this project must demonstrate, and what each one means in this project.

Each entry is (inventory key, English label used in the notebook, meaning in the context of this project).
The notebook's glossary prints this table and a test fails if any topic was not demonstrated.
"""

TOPICS: list[tuple[str, str, str]] = [
    # ---- method topics every project repeats
    (
        "CRISP-DM",
        "CRISP-DM",
        "The order of work: business question, data, preparation, modelling, evaluation, deployment. The chapters follow it.",
    ),
    (
        "reproducibilidad",
        "reproducibility",
        "Anyone who runs the notebook gets the same figures: fixed seed, pinned library versions, a simulator that is part of the project, and tests at the end.",
    ),
    (
        "semilla",
        "seed",
        "The number that starts the random generator; with 20270301 the same accounts, titles and experiment come out on every run.",
    ),
    (
        "EDA",
        "EDA",
        "Looking at the product before modelling: how many accounts use it, how fast new ones get value, who pays, and how unequal the catalogue is.",
    ),
    (
        "d de Cohen",
        "Cohen's d",
        "A difference of means in units of the spread between accounts; used for revenue per account, where a real difference is a tiny d.",
    ),
    (
        "V de Cramér",
        "Cramér's V",
        "Strength of the link between two categories from 0 to 1; used to check that device, channel and region are spread evenly over the arms.",
    ),
    (
        "eta cuadrado",
        "eta squared",
        "Share of the variation between accounts that the arm explains; minutes in the app differ between arms and the arm still explains almost nothing.",
    ),
    (
        "r de rango biserial",
        "rank-biserial r",
        "For two recommenders scored on the same accounts: share of accounts where one is better minus the share where the other is.",
    ),
    (
        "odds ratio y riesgo relativo",
        "odds ratio and relative risk",
        "Two ways of saying how much more often an outcome happens in one group: the ratio of the rates (relative risk) and the ratio of the odds.",
    ),
    (
        "baseline",
        "baseline",
        "What the product does today, and so what any new recommender has to beat: the ten most popular titles, the same for everybody.",
    ),
    (
        "benchmark",
        "benchmark",
        "Reference points that put a score in context: a simple heuristic (popular within the account's own topics) and the ceiling (a recommender that knows the true tastes).",
    ),
    (
        "navaja de Occam",
        "Occam's razor",
        "When two recommenders cannot be told apart by the experiment, the one that is simpler to run and explain is the one that ships.",
    ),
    (
        "glosario aplicado",
        "applied glossary",
        "Every term of the project defined by what it did here, with the chapter where it is applied.",
    ),
    # ---- topics assigned to this project
    (
        "Chi-cuadrado de bondad de ajuste",
        "chi-square goodness-of-fit test",
        "Do counts follow the planned shares? Used to check that the four arms have the sizes a 25/25/25/25 split promises.",
    ),
    (
        "z de dos proporciones",
        "two-proportion z-test",
        "Is a rate different between two arms? Used for conversion to paid: variant against control.",
    ),
    (
        "análisis de potencia",
        "power analysis",
        "Before the experiment: the chance that it will detect an effect of a given size with the accounts available.",
    ),
    (
        "efecto mínimo detectable (MDE)",
        "minimum detectable effect (MDE)",
        "The smallest lift in conversion the experiment can detect four times out of five; smaller effects will usually be missed.",
    ),
    (
        "tamaño de muestra",
        "sample size",
        "Accounts needed in each arm to detect a given lift with a given power; it grows with the square of how small the lift is.",
    ),
    (
        "prueba A/A",
        "A/A test",
        "An experiment in which every arm shows the same page: any 'effect' it finds is a fault in the pipeline or plain chance.",
    ),
    (
        "desbalance de asignación (SRM)",
        "sample ratio mismatch (SRM)",
        "Sample ratio mismatch: an arm has clearly more or fewer accounts than the split promised, so some accounts went missing and the arms are no longer comparable.",
    ),
    (
        "aleatorización",
        "randomisation",
        "Chance alone decides the arm of each account (a hash of its id), so the arms differ only in the page they see.",
    ),
    (
        "Dunnett",
        "Dunnett's test",
        "Compares every variant with the same control while keeping one error rate for the whole family of comparisons.",
    ),
    (
        "Bonferroni",
        "Bonferroni",
        "Multiply each p-value by the number of tests: safe against any false positive, and the most demanding.",
    ),
    (
        "Holm",
        "Holm",
        "Bonferroni applied step by step, from the smallest p-value: the same guarantee, never fewer discoveries.",
    ),
    (
        "Benjamini-Hochberg",
        "Benjamini-Hochberg",
        "Controls the share of false positives among the results declared significant, which leaves more power when many measures are tested.",
    ),
    (
        "multi-armed bandits",
        "multi-armed bandits",
        "Policies that shift traffic towards the arm that is doing best while the evidence is still coming in, instead of a fixed split.",
    ),
    (
        "epsilon-greedy",
        "epsilon-greedy",
        "Show the best arm so far, except a fixed share of the time (epsilon), when an arm is picked at random.",
    ),
    (
        "Thompson sampling",
        "Thompson sampling",
        "Draw a plausible rate for each arm from what is known about it and show the arm with the highest draw.",
    ),
    (
        "UCB",
        "UCB",
        "Show the arm whose rate could plausibly be the highest: its average plus a bonus that shrinks as the arm is tried.",
    ),
    (
        "filtrado colaborativo (usuario–usuario e ítem–ítem)",
        "collaborative filtering (user-user and item-item)",
        "Recommend from behaviour alone: what similar accounts started (user-user), or titles similar to those the account started (item-item).",
    ),
    (
        "factorización de matrices (ALS/SVD)",
        "matrix factorisation (ALS/SVD)",
        "Summarise every account and every title as a short vector so that their product predicts the interaction matrix; fitted by SVD and by alternating least squares.",
    ),
    (
        "recomendación basada en contenido",
        "content-based recommendation",
        "Recommend titles whose catalogue description (topic, level, format) resembles what the account started or declared; needs no other account.",
    ),
    (
        "recomendador híbrido",
        "hybrid recommender",
        "A weighted mix of collaborative and content scores, leaning on content for accounts with little or no history.",
    ),
    (
        "learning to rank (LambdaMART)",
        "learning to rank (LambdaMART)",
        "A second-stage model that reorders the candidates of the other recommenders, trained with boosted trees on a loss built around NDCG.",
    ),
    (
        "exploración vs. explotación",
        "exploration vs. exploitation",
        "Trying arms to learn about them costs conversions now; showing the best-looking arm risks never finding a better one. Every policy is a way of trading the two.",
    ),
    (
        "Precision@K (ranking)",
        "Precision@K (ranking)",
        "Share of the ten recommended titles that the account went on to finish.",
    ),
    (
        "Recall@K (ranking)",
        "Recall@K (ranking)",
        "Share of the titles the account finished that were among the ten recommended.",
    ),
    (
        "NDCG",
        "NDCG",
        "Like precision, but a hit counts more the higher it sits in the list; divided by the best possible score, so it runs from 0 to 1.",
    ),
    (
        "MAP (mean average precision)",
        "MAP (mean average precision)",
        "Precision measured at each hit and averaged, then averaged over accounts: rewards lists with several hits near the top.",
    ),
    (
        "MRR (mean reciprocal rank)",
        "MRR (mean reciprocal rank)",
        "One over the position of the first hit, averaged over accounts: how far down the row the first good title is.",
    ),
    (
        "hit rate",
        "hit rate",
        "Share of accounts for whom at least one of the ten titles was a hit.",
    ),
    (
        "cobertura del catálogo",
        "catalogue coverage",
        "Share of the 5,000 titles that appear in at least one account's row.",
    ),
    (
        "diversidad de las recomendaciones",
        "diversity of recommendations",
        "How different the ten titles of one row are from each other (1 minus their average similarity in topic, level and format).",
    ),
    (
        "CTR",
        "CTR (click-through rate)",
        "Visits in which the home-page row was clicked, divided by visits.",
    ),
    (
        "tasa de conversión",
        "conversion rate",
        "Share of free accounts that start paying within the period.",
    ),
    (
        "DAU",
        "DAU (daily active users)",
        "Accounts that open the app on a given day.",
    ),
    (
        "MAU",
        "MAU (monthly active users)",
        "Accounts that open the app at least once in a four-week month.",
    ),
    (
        "stickiness",
        "stickiness",
        "DAU divided by MAU: on a typical day, the share of the month's users who show up.",
    ),
    (
        "activación de usuarios",
        "user activation",
        "Share of new accounts that finish a first title within seven days of signing up.",
    ),
    (
        "adopción de funcionalidades",
        "feature adoption",
        "Share of active accounts that use a feature in a month; here the 'My list' feature for saving titles.",
    ),
    (
        "tiempo hasta el primer valor",
        "time to first value",
        "Days from opening the account to the first finished title.",
    ),
    (
        "conversión por etapa del embudo",
        "conversion by funnel stage",
        "Of the accounts at each step (visited, clicked the row, started a title, finished one, subscribed), the share that reach the next.",
    ),
    (
        "MRR (ingreso recurrente mensual)",
        "MRR (monthly recurring revenue)",
        "What all live subscriptions bill per month (an annual plan counts a twelfth of its price).",
    ),
    (
        "ARR",
        "ARR (annual recurring revenue)",
        "Twelve times the MRR: the yearly value of the subscriptions that are live today.",
    ),
    (
        "shadow deploy",
        "shadow deployment",
        "The new recommenders answer real requests without showing anything to anybody: it tests speed, failures and how different the page would be, not the effect.",
    ),
    (
        "A/B test de modelos",
        "A/B test of models",
        "Showing each recommender to a random share of accounts at the same time and comparing what they do: the only way to measure its effect on conversion.",
    ),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: text for _, en, text in TOPICS}
