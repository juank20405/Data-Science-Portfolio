"""The topics this project must demonstrate, and what each one means in this project.

Each entry is (inventory key, English label used in the notebook, meaning in the context of this project).
The notebook's glossary prints this table and a test fails if any topic was not demonstrated.
"""

TOPICS: list[tuple[str, str, str]] = [
    # ---- method
    ("CRISP-DM", "CRISP-DM", "The order of work: business question, data, preparation, modelling, evaluation, deployment. The 13 chapters follow it."),
    ("EDA", "EDA", "Looking at the 20,000 sales before modelling: skewed prices, typing errors, a market that turns, columns that repeat each other."),
    ("semilla", "seed", "The number that starts the random generator; with 20261210 the same city and the same results come out every run."),
    ("reproducibilidad", "reproducibility", "Anyone who runs the notebook with the pinned library versions gets the same figures as on this page."),
    ("baseline", "baseline", "The simple alternative every model must beat: the appraiser's rule, neighbourhood median price per square foot times area."),
    ("benchmark", "benchmark", "A fixed comparison: every model is scored on the same sales, between the appraiser's rule (floor) and the fair value only the simulator knows (ceiling)."),
    ("navaja de Occam", "Occam's razor", "Between two models that perform the same, keep the simpler one. Here the question is whether boosting's gain over a linear model pays for its opacity."),
    ("glosario aplicado", "applied glossary", "This table: every term, defined by what it did in this project."),
    ("d de Cohen", "Cohen's d", "How far the average price per square foot of a neighbourhood is from the reference value, in standard deviations."),
    # ---- exploring: correlation, outliers, vocabulary
    ("Pearson", "Pearson correlation", "How well a straight line relates price to living area, from -1 to 1."),
    ("Spearman", "Spearman correlation", "The same on ranks: does price rise whenever area rises, straight line or not?"),
    ("Kendall", "Kendall's tau", "Of every two properties, how often the larger one is also the dearer one."),
    ("multicolinealidad", "multicollinearity", "Bedrooms, bathrooms and total rooms say almost the same thing as living area, so a linear model cannot tell their effects apart."),
    ("heterocedasticidad", "heteroscedasticity", "Prices of large homes scatter more around their value than prices of small ones: the error is not equally wide everywhere."),
    ("Grubbs", "Grubbs' test", "Asks whether the single most extreme price per square foot of a neighbourhood is too extreme to belong to it."),
    ("Q de Dixon", "Dixon's Q", "The same question for a handful of sales: the gap to the nearest neighbour, as a share of the whole range."),
    ("ESD de Rosner", "Rosner's ESD test", "Looks for several outliers at once in a neighbourhood, removing the most extreme value step by step."),
    # ---- tests of shape, spread and means
    ("Shapiro-Wilk", "Shapiro-Wilk", "Tests whether prices (or residuals) follow a normal curve, by how straight their Q-Q plot is."),
    ("Kolmogórov-Smirnov/Lilliefors (normalidad)", "Kolmogorov-Smirnov / Lilliefors (normality)", "Tests normality by the largest gap between the data's cumulative curve and the normal one."),
    ("Anderson-Darling", "Anderson-Darling", "Like the previous one, but gives more weight to the tails, where expensive homes live."),
    ("Jarque-Bera", "Jarque-Bera", "Tests normality through skewness and kurtosis only."),
    ("D'Agostino-Pearson", "D'Agostino-Pearson", "Also skewness and kurtosis, with a correction that makes it usable on smaller samples."),
    ("Levene", "Levene's test", "Tests whether prices are equally spread before and after the market turned, using distances to each period's mean."),
    ("Brown-Forsythe", "Brown-Forsythe", "Levene's test using medians, which makes it the safest when data are skewed."),
    ("Bartlett", "Bartlett's test", "Tests equal spread assuming normal data; shown here to raise false alarms when that assumption fails."),
    ("F de dos varianzas", "F test of two variances", "The ratio of two variances; as fragile as Bartlett when data are not normal."),
    ("z de una muestra", "one-sample z-test", "Is a neighbourhood's average price per square foot different from the reference figure, when the spread is taken as known?"),
    ("t de una muestra", "one-sample t-test", "The same question when the spread has to be estimated from the sample itself."),
    # ---- how models learn
    ("Parámetros vs. hiperparámetros", "parameters vs. hyperparameters", "Parameters are learned from the sales (the weight of each feature); hyperparameters are chosen before training (the strength of the penalty, the depth of a tree)."),
    ("función de pérdida vs. función de costo", "loss function vs. cost function", "The loss is the error on one sale; the cost is the average loss over all training sales, which training minimises."),
    ("riesgo empírico", "empirical risk", "The cost measured on the sales we have, standing in for the cost on all the sales we will never see."),
    ("descenso de gradiente programado desde cero", "gradient descent written from scratch", "A dozen lines that fit the linear model by repeatedly stepping downhill on the cost, with no library doing the learning."),
    ("SGD", "SGD", "Gradient descent that takes one step per sale instead of one step per pass over all sales."),
    ("mini-batch", "mini-batch", "The compromise: one step per small group of sales (64 here)."),
    ("regularización L1", "L1 regularisation", "A penalty on the sum of absolute weights; it sets the weights of useless columns to exactly zero."),
    ("regularización L2", "L2 regularisation", "A penalty on the sum of squared weights; it shrinks all weights and shares weight among columns that repeat each other."),
    ("maldición de la dimensionalidad", "curse of dimensionality", "With many columns every property is far from every other, so 'similar properties' stop existing and neighbour-based methods fail."),
    ("compromiso entre learning rate y n_estimators", "learning rate vs. number of trees", "In boosting, smaller steps need more trees to reach the same error, and usually reach a slightly lower one."),
    # ---- regression models
    ("regresión lineal", "linear regression", "Value as a weighted sum of features, fitted on the log of price so that effects are percentages."),
    ("regresión polinómica", "polynomial regression", "Linear regression on powers and products of the features, to bend the line."),
    ("Ridge", "Ridge", "Linear regression with an L2 penalty."),
    ("Lasso", "Lasso", "Linear regression with an L1 penalty."),
    ("Elastic Net", "Elastic Net", "Linear regression with both penalties."),
    ("trayectoria de regularización", "regularisation path", "The chart of every weight as the penalty grows: who survives, who goes to zero, in what order."),
    ("regresión robusta (Huber)", "robust regression (Huber)", "A linear model that counts large errors linearly rather than squared, so typing errors pull it less."),
    ("regresión cuantílica", "quantile regression", "Predicts a chosen percentile of the price instead of its centre, which gives a range for each valuation."),
    ("GLM gamma", "gamma GLM", "A model for positive amounts whose spread grows with their size; it predicts the mean price directly, without logs."),
    ("GLM Tweedie", "Tweedie GLM", "A model for amounts that are often exactly zero and sometimes large: the yearly repair bill of a rental."),
    ("árbol de regresión", "regression tree", "A sequence of yes/no questions that ends in an average price."),
    ("Random Forest (regresión)", "random forest (regression)", "The average of hundreds of deep trees grown on resampled sales."),
    ("Gradient Boosting (regresión)", "gradient boosting (regression)", "Small trees added one after another, each correcting the errors left by the previous ones."),
    ("XGBoost (regresión)", "XGBoost (regression)", "A fast, regularised implementation of gradient boosting."),
    ("LightGBM (regresión)", "LightGBM (regression)", "Gradient boosting that grows trees leaf by leaf on binned features."),
    ("CatBoost (regresión)", "CatBoost (regression)", "Gradient boosting with symmetric trees and ordered boosting."),
    ("SVR", "SVR", "Support vector regression: ignores errors inside a tube and bends through a kernel."),
    ("k-NN para regresión", "k-NN regression", "Values a property as the average of its most similar sold properties: the appraiser's 'comparables', automated."),
    ("MLP regresor", "MLP regressor", "A small neural network with two hidden layers."),
    # ---- validation
    ("leave-one-out", "leave-one-out", "Cross-validation that leaves out one unit at a time: one sale (computed exactly for the linear model) or one whole neighbourhood."),
    ("validación cruzada agrupada (por barrio)", "grouped cross-validation (by neighbourhood)", "Folds made of whole neighbourhoods, to measure how the model values a neighbourhood it has never seen."),
    # ---- regression diagnostics
    ("Breusch-Pagan", "Breusch-Pagan", "Tests whether the size of the residuals depends on the features."),
    ("White", "White's test", "The same test including squares and products of the features."),
    ("Durbin-Watson", "Durbin-Watson", "Measures whether each residual resembles the previous one when sales are in date order."),
    ("Breusch-Godfrey", "Breusch-Godfrey", "A formal test of the same over several previous sales."),
    ("RESET de Ramsey", "Ramsey's RESET test", "Tests whether the linear form is missing a curve."),
    ("Chow", "Chow test", "Tests whether one equation fits the market before and after month 24."),
    ("F parcial", "partial F test", "Tests whether a group of extra columns improves a linear model more than chance would."),
    ("prueba de razón de verosimilitudes", "likelihood-ratio test", "The same comparison of nested models, made with likelihoods."),
    ("VIF", "VIF", "How much the uncertainty of a weight is inflated because its column can be predicted from the others."),
    # ---- metrics
    ("MAE", "MAE", "The average miss in dollars."),
    ("MSE", "MSE", "The average squared miss; large misses dominate it."),
    ("RMSE", "RMSE", "The square root of the MSE, back in dollars."),
    ("R²", "R²", "The share of the variation in prices that the model explains."),
    ("R² ajustado", "adjusted R²", "R² with a charge for every column used."),
    ("MAPE", "MAPE", "The average miss as a percentage of the price."),
    ("MedAE", "MedAE (median absolute error)", "The typical miss in dollars: half the valuations are closer than this."),
    ("RMSLE", "RMSLE", "The root mean squared error of the logs: a typical percentage miss that treats over- and under-valuing alike."),
    # ---- business KPIs
    ("flujo de caja", "cash flow", "What a rental leaves each year: rent collected minus operating costs and repairs."),
    ("cap rate", "cap rate", "First-year cash flow divided by the purchase price."),
    ("VPN", "NPV (net present value)", "Everything the purchase pays in the future, discounted at the fund's 7% required return, minus what it costs today."),
    ("TIR", "IRR (internal rate of return)", "The yearly return the purchase actually delivers: the discount rate at which its NPV is zero."),
    ("payback", "payback period", "How many years of rent it takes to recover the money put in."),
    ("margen bruto de la inversión", "gross margin on the investment", "Total profit over the five years as a share of the money put in, before discounting."),
]

ES_TO_EN = {es: en for es, en, _ in TOPICS}
MEANING = {en: meaning for _, en, meaning in TOPICS}
