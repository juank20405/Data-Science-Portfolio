"""The topics this project must demonstrate, and what each one means in this project.

Each entry is (inventory key, English label used in the notebook, meaning in the context of this project).
The notebook's glossary prints this table and a test fails if any topic was not demonstrated.
"""

TOPICS: list[tuple[str, str, str]] = [
    # ---- method topics every project repeats
    (
        "CRISP-DM",
        "CRISP-DM",
        "The order of work: business question, data, preparation, modelling, evaluation, deployment. The chapters follow it, once for the campaign and once for the pipeline.",
    ),
    (
        "reproducibilidad",
        "reproducibility",
        "Anyone who runs the notebook gets the same figures: fixed seed, pinned library versions, a simulator that is part of the project, and tests at the end.",
    ),
    (
        "semilla",
        "seed",
        "The number that starts the random generator; with 20270409 the same accounts, the same random assignment and the same leads come out on every run.",
    ),
    (
        "EDA",
        "EDA",
        "Looking before modelling: who upgrades, how the segments differ, which columns were filled in after the campaign, and what the pipeline looks like month by month.",
    ),
    (
        "d de Cohen",
        "Cohen's d",
        "A difference of means in units of the spread between accounts; used to check that the campaign and control groups were alike before the campaign.",
    ),
    (
        "V de Cramér",
        "Cramér's V",
        "Strength of the link between two categories from 0 to 1; used for group against upgrade, and for acquisition channel against winning the lead.",
    ),
    (
        "eta cuadrado",
        "eta squared",
        "Share of the variation of a number that a grouping explains; used for how much of the length of the sales cycle the size of the company explains.",
    ),
    (
        "r de rango biserial",
        "rank-biserial r",
        "Chance that a value from one group is larger than one from the other, minus the reverse; used to compare how long won and lost deals stay open.",
    ),
    (
        "odds ratio y riesgo relativo",
        "odds ratio and relative risk",
        "Two ways of saying how much more often contacted accounts upgrade: the ratio of the rates (relative risk) and the ratio of the odds, per segment and overall.",
    ),
    (
        "baseline",
        "baseline",
        "What the company does today, and so what any new method has to beat: contact the accounts most likely to upgrade, and call leads in order of arrival.",
    ),
    (
        "benchmark",
        "benchmark",
        "Reference points a model is measured against: random targeting, a rule by segment, the team's points score, and the best possible ranking that only the simulator knows.",
    ),
    (
        "navaja de Occam",
        "Occam's razor",
        "When two models cannot be told apart on data they have not seen, the simpler one is used: fewer parts to explain, maintain and monitor.",
    ),
    (
        "glosario aplicado",
        "applied glossary",
        "Chapter 14: every term of the project defined by what it did here, with a link to the place where it is used.",
    ),
    # ---- experiment and causality
    (
        "grupo de control",
        "control group",
        "Accounts chosen at random and left out of the campaign on purpose. What they do is the only measure of what the contacted accounts would have done alone.",
    ),
    (
        "incrementalidad",
        "incrementality",
        "The part of the result that exists because of the campaign: upgrades of contacted accounts minus the upgrades they would have made anyway.",
    ),
    (
        "correlación vs. causalidad",
        "correlation vs. causation",
        "Contacted accounts upgrading more does not prove the campaign made them: here the groups were a different mix of segments, and accounts that answer the call differ from those that do not.",
    ),
    (
        "Cochran-Mantel-Haenszel",
        "Cochran-Mantel-Haenszel",
        "A test of campaign against control that compares inside each lifecycle segment and then adds the evidence up, so a group with more of the best segment gets no credit for it.",
    ),
    (
        "prueba de Breslow-Day (homogeneidad de odds ratios)",
        "Breslow-Day test (homogeneity of odds ratios)",
        "Checks whether the campaign's odds ratio is the same in every segment. It is not, so one number cannot describe the effect and the question becomes who to contact.",
    ),
    # ---- uplift models
    (
        "modelo de propensión",
        "propensity model",
        "A model of how likely an account is to upgrade when contacted. It finds buyers, including those who would buy anyway; it is also the building block of the uplift learners.",
    ),
    (
        "S-learner",
        "S-learner",
        "One model for all accounts with 'was contacted' as an input; the effect is its prediction with the input on minus its prediction with it off.",
    ),
    (
        "T-learner",
        "T-learner",
        "Two models, one fitted to the control group and one to the campaign group; the effect is the difference between their predictions for the same account.",
    ),
    (
        "X-learner",
        "X-learner",
        "A T-learner with a second step: each account's observed result is compared with the other group's model, and two new models learn those differences.",
    ),
    (
        "transformación de clase (uplift)",
        "class transformation (uplift)",
        "One model predicts a made-up label that is 1 for 'contacted and upgraded' or 'not contacted and did not'; with the groups weighted to equal size the effect is 2p - 1.",
    ),
    (
        "Qini",
        "Qini",
        "Curve and coefficient: going down a ranking, upgrades of the contacted minus upgrades of the control scaled to the same size. The area above random targeting is the coefficient.",
    ),
    (
        "AUUC",
        "AUUC (area under the uplift curve)",
        "Area under the curve of incremental upgrades against share of accounts contacted. It scores how well a ranking puts first the accounts the campaign changes.",
    ),
    # ---- marketing KPIs
    (
        "lift incremental",
        "incremental lift",
        "How much higher the upgrade rate is with the campaign than without it, in points and as a percentage of the control group's rate.",
    ),
    (
        "CPA",
        "CPA (cost per acquisition)",
        "Campaign spend divided by all the upgrades of contacted accounts, including those that would have happened without it.",
    ),
    (
        "costo por respuesta incremental",
        "cost per incremental response",
        "Campaign spend divided only by the upgrades the campaign created: what an upgrade really costs.",
    ),
    (
        "ROAS",
        "ROAS",
        "Revenue per dollar of campaign spend. Attributed ROAS counts every upgrade of a contacted account; incremental ROAS counts only the revenue that would not exist otherwise.",
    ),
    (
        "ROI",
        "ROI",
        "Profit per dollar spent: incremental margin minus spend, divided by spend. Below zero the campaign costs more than it brings.",
    ),
    (
        "CPL",
        "CPL (cost per lead)",
        "Marketing spend of a channel divided by the leads it brought. It says how cheap leads are, not how good.",
    ),
    (
        "CAC",
        "CAC (customer acquisition cost)",
        "Marketing spend plus the cost of the sales team, divided by the customers won: what a new Business customer costs, by channel.",
    ),
    # ---- sales KPIs and lead scoring
    (
        "Win rate",
        "win rate",
        "Share of closed opportunities that were won. It needs leads old enough to have closed, or recent months look worse than they are.",
    ),
    (
        "ciclo de venta",
        "sales cycle",
        "Days from the creation of a lead to the signature. It sets how long one has to wait before judging a month of leads.",
    ),
    (
        "lead scoring",
        "lead scoring",
        "A model that estimates, the minute a lead is created, how likely it is to become a customer, so the fast calls go to the leads where they matter most.",
    ),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: text for _, en, text in TOPICS}
