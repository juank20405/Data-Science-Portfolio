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
        "EDA",
        "EDA",
        "Looking at three years of daily sales before modelling: the weekly and yearly rhythm, promotions, holidays, and which products sell rarely.",
    ),
    (
        "semilla",
        "seed",
        "The number that starts the random generator; with 20270111 the same chain and the same results come out on every run.",
    ),
    (
        "reproducibilidad",
        "reproducibility",
        "Running the notebook again gives the same figures: fixed seed, pinned library versions, no step done by hand.",
    ),
    (
        "baseline",
        "baseline",
        "What the chain does today and every method must beat: order 13 days of the average sales of the last four weeks.",
    ),
    (
        "benchmark",
        "benchmark",
        "A fixed yardstick on the same data: the seasonal naive forecast, against which the MASE measures every model.",
    ),
    (
        "navaja de Occam",
        "Occam's razor",
        "Between two models that the tests cannot tell apart, keep the one that is easier to run and to explain.",
    ),
    (
        "glosario aplicado",
        "applied glossary",
        "This table: every term defined by what it did in this project, with the chapter where it is used.",
    ),
    (
        "d de Cohen",
        "Cohen's d",
        "A difference between two means in units of their spread; here, how far a promotion week sits from a normal week.",
    ),
    (
        "V de Cramér",
        "Cramér's V",
        "Strength of association between two categories, from 0 to 1; here, between a lost record and the kind of till or the day of the week.",
    ),
    (
        "eta cuadrado",
        "eta squared",
        "Share of the variance explained by a grouping; here, how much of the day-to-day variation of sales the weekday accounts for.",
    ),
    (
        "r de rango biserial",
        "rank-biserial r",
        "Effect size of a rank test, from -1 to 1; here, how consistently one model's errors are below another's across the series.",
    ),
    (
        "odds ratio y riesgo relativo",
        "odds ratio and relative risk",
        "How much more likely an empty shelf is on a promotion day than on a normal day, as a ratio of odds and as a ratio of risks.",
    ),
    # ---- data preparation
    (
        "faltantes MCAR",
        "missing completely at random (MCAR)",
        "Records lost for reasons unrelated to anything: a file transfer that failed. Ignoring them loses data and biases nothing.",
    ),
    (
        "faltantes MAR",
        "missing at random (MAR)",
        "Records lost for a reason that is in the data: old tills drop records at weekends. Unbiased once the till and the weekday are taken into account.",
    ),
    (
        "faltantes MNAR",
        "missing not at random (MNAR)",
        "What is missing depends on its own value: on a sold-out day the demand above the stock was never recorded, and it is missing because it was high.",
    ),
    (
        "imputación en series",
        "imputation in time series",
        "Filling a missing day using its neighbours in time: zero, mean, last value, a straight line, the same weekday of nearby weeks, or a model.",
    ),
    # ---- terms
    (
        "demanda intermitente",
        "intermittent demand",
        "A product that sells nothing on most days and a few units on some: about one in five of the 500 store-products.",
    ),
    (
        "agente (RL)",
        "agent (RL)",
        "The program that decides how many cases to order each evening and learns from the cost of its decisions.",
    ),
    (
        "recompensa (RL)",
        "reward (RL)",
        "What the agent is told after each decision; here a cost to keep low: delivery, stock kept overnight, and sales lost.",
    ),
    ("política (RL)", "policy (RL)", "The agent's rule: for each stock level and weekday, how many cases to order."),
    # ---- time series
    (
        "ADF",
        "ADF test (augmented Dickey-Fuller)",
        "Test whose starting assumption is that a series wanders like a random walk; rejecting it says the series is pulled back to a level.",
    ),
    (
        "KPSS",
        "KPSS",
        "Test whose starting assumption is the opposite: that the series is stationary. Used next to the ADF because the two can disagree.",
    ),
    (
        "Phillips-Perron",
        "Phillips-Perron",
        "Same question as the ADF, with a correction for autocorrelation instead of extra lags.",
    ),
    (
        "Ljung-Box",
        "Ljung-Box",
        "Test of whether the residuals of a model are still correlated with their own past: if they are, the model left a pattern unused.",
    ),
    (
        "causalidad de Granger",
        "Granger causality",
        "Whether the past of one series improves the forecast of another; here, whether last week's promotion helps forecast this week's sales.",
    ),
    (
        "cointegración de Engle-Granger",
        "Engle-Granger cointegration",
        "Whether two wandering series stay together: the chain's shelf price and the competitor's price.",
    ),
    (
        "cointegración de Johansen",
        "Johansen cointegration",
        "The same question asked of several series at once: how many long-run relations tie them together.",
    ),
    (
        "Chow (cambio estructural en series)",
        "Chow test (structural break in a series)",
        "Whether a series follows different rules before and after a date; here, the week a competitor opened next to five stores.",
    ),
    ("pronóstico ingenuo", "naive forecast", "Tomorrow will be like the last day seen."),
    ("estacional ingenuo", "seasonal naive forecast", "Each day will be like the same weekday of last week."),
    (
        "medias móviles",
        "moving averages",
        "The average of the last 7 or 28 days, as a forecast and as a way to see the trend through the noise.",
    ),
    (
        "ETS",
        "ETS",
        "The family of exponential-smoothing models (error, trend, season); the form is chosen per series by an information criterion.",
    ),
    (
        "Holt-Winters",
        "Holt-Winters",
        "Exponential smoothing with a level, a trend and a weekly season, each updated a little every day.",
    ),
    (
        "ARIMA",
        "ARIMA",
        "A forecast from the series' own past values and past errors, after differencing it to make it stationary.",
    ),
    ("SARIMA", "SARIMA", "ARIMA with a seasonal part: the same idea applied to the value of seven days earlier."),
    ("ARIMAX", "ARIMAX", "SARIMA plus outside information known in advance: promotion, holiday, price."),
    (
        "Prophet",
        "Prophet",
        "A model that adds a trend with change points, weekly and yearly waves, holidays and extra regressors.",
    ),
    (
        "método de Croston",
        "Croston's method",
        "For products that sell rarely: forecast the size of a sale and the days between sales separately, then divide.",
    ),
    (
        "boosting con rezagos y ventanas móviles (LightGBM)",
        "boosting on lags and rolling windows (LightGBM)",
        "One gradient-boosting model for all 500 series, fed with recent days, recent averages, the calendar and the promotion plan.",
    ),
    # ---- validation
    (
        "split temporal",
        "time-based split",
        "Training on the past and testing on the future: the last 26 weeks are never used to build anything.",
    ),
    ("Out-of-time", "out-of-time", "Scored on a period later than anything the model was trained on."),
    (
        "out-of-sample",
        "out-of-sample",
        "Scored on rows the model did not see; for a time series that is not enough unless the rows are also later in time.",
    ),
    (
        "backtesting",
        "backtesting",
        "Repeating the forecast from several past dates (rolling origins) and scoring each one against what happened next.",
    ),
    # ---- reinforcement learning
    (
        "Q-learning",
        "Q-learning",
        "The agent keeps a table with the long-run cost of each order in each situation and improves it one cell at a time from experience.",
    ),
    (
        "policy gradients",
        "policy gradients",
        "The agent keeps a preference for each order in each situation and shifts it towards the orders that turned out cheaper than usual.",
    ),
    (
        "política de inventario (s, S)",
        "(s, S) inventory policy",
        "The classic rule: when stock falls to s or below, order up to S; otherwise order nothing.",
    ),
    # ---- deep learning and its training
    (
        "RNN",
        "RNN",
        "A network that reads a series one day at a time and carries a summary forward; the plain version forgets quickly.",
    ),
    (
        "LSTM",
        "LSTM",
        "An RNN with gates that decide what to keep, what to forget and what to output, so it can remember further back.",
    ),
    ("GRU", "GRU", "A lighter gated RNN: two gates instead of three, fewer weights than an LSTM."),
    ("época", "epoch", "One pass over all the training windows."),
    (
        "batch",
        "batch",
        "The 256 windows used for one correction of the weights; an epoch is made of many batches (mini-batches).",
    ),
    (
        "convergencia",
        "convergence",
        "The error stops improving from one epoch to the next; whether it gets there depends on the learning rate.",
    ),
    (
        "tasa de aprendizaje",
        "learning rate",
        "The size of each correction of the weights: too small and training crawls, too large and it never settles.",
    ),
    (
        "early stopping en redes",
        "early stopping in neural networks",
        "Stopping the training when the error on later, unseen weeks has not improved for three epochs, and keeping the best weights.",
    ),
    # ---- regression and comparison of models
    (
        "GLM de Poisson",
        "Poisson GLM",
        "A regression for counts: each effect multiplies the expected units (a promotion multiplies them, it does not add to them).",
    ),
    (
        "prueba de Diebold-Mariano",
        "Diebold-Mariano test",
        "Test of whether two forecasts are equally accurate, allowing for the errors of nearby days being correlated.",
    ),
    (
        "Wilcoxon de rangos con signo",
        "Wilcoxon signed-rank test",
        "Paired test on ranks: across the series, is one model's error systematically below the other's, weighing by how much?",
    ),
    (
        "prueba de los signos",
        "sign test",
        "The simplest paired test: in how many series does one model beat the other, and could that be a coin toss?",
    ),
    ("Friedman", "Friedman test", "Three or more models ranked within each series: do some rank consistently better?"),
    (
        "post hoc de Nemenyi",
        "Nemenyi post hoc test",
        "After Friedman: which pairs of models are further apart in mean rank than chance allows.",
    ),
    (
        "ANOVA de medidas repetidas",
        "repeated-measures ANOVA",
        "Comparing the mean error of three or more models measured on the same series, removing the differences between series first.",
    ),
    (
        "esfericidad de Mauchly",
        "Mauchly's sphericity test",
        "Checks the assumption of the repeated-measures ANOVA: that the differences between every pair of models vary equally.",
    ),
    (
        "corrección de Greenhouse-Geisser",
        "Greenhouse-Geisser correction",
        "What is applied when sphericity fails: the degrees of freedom are shrunk, which makes the test more cautious.",
    ),
    # ---- forecast metrics
    ("MAE (pronóstico)", "MAE (forecast)", "Average miss in units."),
    ("RMSE (pronóstico)", "RMSE (forecast)", "Like the MAE, but large misses weigh more."),
    (
        "MAPE (pronóstico)",
        "MAPE (forecast)",
        "Average miss as a percentage of the actual; undefined on days that sold nothing and inflated on low sellers.",
    ),
    ("sMAPE", "sMAPE", "A percentage error bounded between 0 and 200%; still misleading when many actual values are zero."),
    (
        "WAPE",
        "WAPE",
        "All the misses added up over all the units sold: the percentage error that survives zeros and weighs big sellers more.",
    ),
    (
        "MASE",
        "MASE",
        "The miss divided by the miss of the seasonal naive forecast on the history: below 1 beats it, comparable across products.",
    ),
    (
        "sesgo del pronóstico",
        "forecast bias",
        "Whether the forecast runs high or low on the whole; errors that cancel out in accuracy do not cancel out on the shelf.",
    ),
    (
        "pérdida cuantílica (pinball)",
        "quantile (pinball) loss",
        "The score of a forecast that aims at a percentile: being too low and being too high are charged differently.",
    ),
    (
        "intervalos de predicción",
        "prediction intervals",
        "A range that should contain the actual value a stated share of the time; checked by counting how often it did.",
    ),
    # ---- KPIs
    (
        "OTIF",
        "OTIF",
        "On time, in full: the share of demand lines (a product, a store, a day) that were served completely on the day.",
    ),
    ("fill rate", "fill rate", "Units sold over units customers wanted."),
    (
        "rotación de inventario",
        "inventory turnover",
        "How many times a year the stock is sold: yearly cost of goods sold over the average stock value.",
    ),
    ("días de inventario", "days of inventory", "How many days of sales the average stock covers: 365 over the turnover."),
    (
        "costo de quiebres de stock",
        "cost of stock-outs",
        "Margin of the sales lost on an empty shelf plus the goodwill lost with the customer.",
    ),
    (
        "Precisión del pronóstico de ventas",
        "sales forecast accuracy",
        "One minus the WAPE; it looks much better per month for the whole chain than per day for one product in one store.",
    ),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: text for _, en, text in TOPICS}
