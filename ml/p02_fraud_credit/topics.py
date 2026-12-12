"""The topics this project must demonstrate, and what each one means in this project.

Each entry is (inventory key, English label used in the notebook, meaning in the context of this project).
The notebook's glossary prints this table and a test fails if any topic was not demonstrated.
"""

TOPICS: list[tuple[str, str, str]] = [
    (
        "CRISP-DM",
        "CRISP-DM",
        "The order of work: business question, data, preparation, modelling, evaluation, deployment. The 13 chapters follow it for two decisions at once.",
    ),
    (
        "EDA",
        "EDA",
        "Looking at the 500,000 purchases and 40,000 applications before modelling: how rare fraud is, what it looks like, who defaults.",
    ),
    (
        "semilla",
        "seed",
        "The number that starts the random generator; with 20261211 the same bank and the same results come out on every run.",
    ),
    (
        "reproducibilidad",
        "reproducibility",
        "Running the notebook again gives the same figures: fixed seed, pinned library versions, no step done by hand.",
    ),
    (
        "baseline",
        "baseline",
        "The simple alternative every model must beat: the fraud desk's rule for purchases, and the underwriter's rule for loans.",
    ),
    (
        "benchmark",
        "benchmark",
        "A fixed yardstick on the same data: a logistic regression for fraud, and gradient boosting for credit.",
    ),
    (
        "navaja de Occam",
        "Occam's razor",
        "Between two models that perform the same, keep the simpler one: the scorecard is kept for credit, and the more complex blend only where it pays, in fraud.",
    ),
    ("glosario aplicado", "applied glossary", "This table: every term, defined by what it did in this project."),
    (
        "d de Cohen",
        "Cohen's d",
        "How far apart the average amount of fraudulent and genuine purchases are, in standard deviations.",
    ),
    (
        "V de Cramér",
        "Cramér's V",
        "How strongly the merchant category is associated with fraud, from 0 (none) to 1 (perfect).",
    ),
    (
        "r de rango biserial",
        "rank-biserial r",
        "The chance that a random fraud is larger than a random genuine purchase, rescaled to run from -1 to 1.",
    ),
    (
        "odds ratio y riesgo relativo",
        "odds ratio and relative risk",
        "How many times more likely fraud is when the purchase comes from a new device: as a ratio of rates (relative risk) and of odds (odds ratio).",
    ),
    (
        "desbalance de clases",
        "class imbalance",
        "Three purchases in a thousand are fraud. A model that says 'never fraud' is 99.7% accurate and useless, so accuracy is not used.",
    ),
    (
        "error tipo I y error tipo II",
        "type I and type II errors",
        "A false alarm and a miss. For the fraud desk: blocking a good purchase (type I) and letting a fraud through (type II). They do not cost the same.",
    ),
    (
        "Kolmogórov-Smirnov de dos muestras",
        "two-sample Kolmogorov-Smirnov test",
        "The largest gap between two cumulative curves: used to measure how well a score separates good from bad, and whether a column changed between two periods.",
    ),
    (
        "WoE e IV (weight of evidence, information value)",
        "WoE and IV (weight of evidence, information value)",
        "WoE turns each bin of a column into the log of good payers over bad payers in it; IV adds those up into one number that says how much the column tells about default.",
    ),
    (
        "Isolation Forest",
        "Isolation Forest",
        "Flags purchases that random cuts isolate quickly: unusual on several columns at once. Needs no fraud labels.",
    ),
    (
        "LOF",
        "LOF (local outlier factor)",
        "Flags purchases that sit in a much emptier neighbourhood than their neighbours do (local outlier factor). Needs no labels.",
    ),
    (
        "One-Class SVM",
        "One-Class SVM",
        "Draws a boundary around what ordinary purchases look like and flags whatever falls outside. Needs no labels.",
    ),
    (
        "autoencoder para anomalías",
        "autoencoder for anomalies",
        "A small neural network trained to compress and rebuild ordinary purchases; a purchase it rebuilds badly is unusual.",
    ),
    (
        "red neuronal de grafos (GNN)",
        "graph neural network (GNN)",
        "A network that describes each account and merchant by its own columns and its neighbours' (GraphSAGE, written from scratch): it finds fraud rings that no single purchase reveals.",
    ),
    (
        "SMOTE",
        "SMOTE",
        "Invents new fraud rows between a fraud and its nearest fraud neighbours, to balance the training data.",
    ),
    ("oversampling", "oversampling", "Repeats fraud rows in the training data until they are no longer rare."),
    (
        "undersampling",
        "undersampling",
        "Throws away most genuine purchases from the training data so that fraud is no longer rare.",
    ),
    (
        "ponderación de clases",
        "class weighting",
        "Leaves the data alone and makes each fraud count as many times as needed in the loss.",
    ),
    (
        "pérdida focal",
        "focal loss",
        "A loss that shrinks the weight of purchases the model already classifies well, so that training concentrates on the hard ones.",
    ),
    (
        "aprendizaje sensible al costo",
        "cost-sensitive learning",
        "Weights each training purchase by what a mistake on it costs: a missed 900-dollar fraud counts more than a missed 9-dollar one.",
    ),
    (
        "elección del umbral por costo esperado",
        "choosing the threshold by expected cost",
        "Block when the expected loss of letting a purchase through (probability of fraud times its amount) exceeds the expected cost of blocking a good one.",
    ),
    (
        "scorecard de regresión logística (crédito)",
        "logistic regression scorecard (credit)",
        "A logistic regression on binned columns, rewritten as points per answer: the standard, readable credit model.",
    ),
    (
        "calibración de Platt",
        "Platt scaling",
        "A one-input logistic regression that maps a model's scores to probabilities that match what happens.",
    ),
    (
        "calibración isotónica",
        "isotonic calibration",
        "The same correction with a free-form rising step function instead of an S-shaped curve.",
    ),
    (
        "curva de confiabilidad",
        "reliability curve",
        "Predicted probability against the share that really happened, group by group; a calibrated model follows the diagonal.",
    ),
    (
        "ECE",
        "ECE (expected calibration error)",
        "Expected calibration error: the average distance between that curve and the diagonal, weighted by group size.",
    ),
    (
        "Hosmer-Lemeshow",
        "Hosmer-Lemeshow",
        "A chi-square test of whether the defaults observed in each tenth of applicants match the defaults the model predicted.",
    ),
    (
        "precision@k (anomalías)",
        "precision@k (anomalies)",
        "Of the k purchases a detector finds most unusual, the share that are fraud: what an analyst with time for k cases would experience.",
    ),
    (
        "AUC-PR (anomalías)",
        "PR AUC (anomalies)",
        "Area under the precision-recall curve of a detector's ranking; with rare fraud it is the honest summary, and its floor is the fraud rate.",
    ),
    (
        "índice Gini (2·AUC − 1)",
        "Gini index (2·AUC − 1)",
        "The credit industry's version of AUC: 0 for a coin, 1 for a perfect ranking of bad payers above good ones.",
    ),
    (
        "Out-of-time",
        "out-of-time",
        "Testing on a later period than the one used for training: month 6 for purchases, quarters 9 to 12 for loans.",
    ),
    (
        "out-of-sample",
        "out-of-sample",
        "Testing on rows set aside at random from the same period as the training rows: necessary, and more flattering than out-of-time.",
    ),
    (
        "backtesting",
        "backtesting",
        "Replaying history: train on what was known at each date, score the following month, and compare predictions with what happened.",
    ),
    ("Morosidad", "delinquency rate", "Delinquency rate: the share of loans that went 90 or more days past due."),
    (
        "rotación de cartera",
        "portfolio turnover",
        "Portfolio turnover: principal collected in a year divided by the average balance outstanding; shorter loans turn the book over faster.",
    ),
    (
        "pérdida esperada (PD × LGD × EAD)",
        "expected loss (PD × LGD × EAD)",
        "Expected loss of a loan: probability of default, times the share lost if it defaults, times the balance owed at that moment.",
    ),
    (
        "pérdida por fraude evitada",
        "fraud loss avoided",
        "Fraud loss avoided: the dollars of fraudulent purchases that were blocked.",
    ),
    ("tasa de falsos bloqueos", "false block rate", "False block rate: the share of genuine purchases that were blocked."),
    ("tasa de aprobación", "approval rate", "Approval rate: the share of loan applications that are accepted."),
    ("Paridad demográfica", "demographic parity", "Demographic parity: both groups are approved at the same rate."),
    (
        "igualdad de oportunidades",
        "equal opportunity",
        "Equal opportunity: among applicants who would repay, both groups are approved at the same rate.",
    ),
    (
        "model card",
        "model card",
        "A one-page record of a model: what it is for, what it was trained on, how it performs overall and per group, and where it should not be used.",
    ),
    (
        "impacto dispar (regla de los cuatro quintos)",
        "disparate impact (four-fifths rule)",
        "Disparate impact: the approval rate of one group divided by the other's; below four fifths (0.8) a regulator asks for an explanation.",
    ),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: text for _, en, text in TOPICS}
