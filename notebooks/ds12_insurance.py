# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Explaining a model: what drives insurance costs
#
# **Question.** A model predicts each policyholder's yearly medical cost. Can it explain itself well enough for
# an actuary to sign it, and what did the simple model miss?
#
# **Why the obvious analysis fails.**
#
# - **"Read the coefficients of the pricing model."** They are only an explanation if the model is right. A
#   main-effects model that is wrong in a pattern has tidy coefficients and wrong prices.
# - **"Ask the boosted model for its feature importances."** Importance has no sign and no shape, and it is an
#   average over every customer. An input that carries 7% of the total can double the price for one customer in
#   ten. Averaged response curves have the same flaw: they report an effect that is true for nobody.
# - **"Use Shapley values."** They explain the model's arithmetic, exactly. They do not say what would happen to
#   a customer who changed one of the inputs, and an input that merely stands in for something unmeasured gets
#   credit like any other.
# - **"Ship the boosted model, it is the most accurate."** A regulator can ask why two people were priced
#   differently. "The algorithm said so" is not an answer, and it is not necessary either.
#
# **Approach.**
#
# 1. Simulate 12,000 policyholders with a planted interaction, a curved age effect, two inputs that measure the
#    same thing, and one input that is only a proxy.
# 2. Fit the actuarial standard, a gamma GLM with a log link, by iteratively reweighted least squares written
#    here and checked against statsmodels. Compare with least squares and with gradient boosting.
# 3. Locate where the GLM is wrong, by segment.
# 4. Question the boosted model with tools written from scratch and tested on cases with known answers:
#    permutation importance, exact Shapley values, Friedman's H statistic, and individual response curves.
# 5. Show what an explanation is not: the proxy.
# 6. Put what was learned back into the GLM and read it as a rating table.
# 7. Price the pattern: what the wrong model costs once a competitor has the right one.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from importlib.metadata import version
from itertools import combinations
from math import factorial
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore", category=RuntimeWarning)
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.3f}".format, "display.width", 180)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · Policyholders
#
# Expected yearly cost is multiplicative, as medical costs are in practice:
#
# $$\log \mu = \log 2600 + 0.030\,(\text{age} - 40) + 0.0004\,(\text{age} - 40)^2 + 0.012\,(\text{BMI} - 30) + 0.09\,\text{children}
#   + 0.55\,\text{smoker} + 0.60\,\text{smoker} \cdot [\text{BMI} \ge 30] - 0.035\,(\text{activity} - 3)$$
#
# and the cost itself is gamma-distributed around $\mu$ with a coefficient of variation of 0.5.
#
# | Planted | What it is | Why it matters |
# |---|---|---|
# | An interaction | Smoking multiplies cost by 1.73. Smoking with a BMI of 30 or more multiplies it by 3.16. | A main-effects model cannot represent it. |
# | A curve | Cost rises faster with age after 40. | A straight line in age is wrong at both ends. |
# | Two inputs, one fact | Waist measurement is BMI plus noise (correlation about 0.9) and has no effect of its own. | A model may spread its reliance over both. The tools have to be able to tell. |
# | A proxy | Weekly hours of physical activity lower cost and are **not recorded**. Gym membership is recorded, is more common among active people, and does nothing by itself. | The model will use it. An explanation will credit it. |
# | Nothing | Region has no effect. | A check that the tools report nothing when there is nothing. |

# %%
FEATURES = ["age", "bmi", "waist", "children", "smoker", "region", "gym"]
NICE = {
    "age": "Age",
    "bmi": "BMI",
    "waist": "Waist",
    "children": "Children",
    "smoker": "Smoker",
    "region": "Region",
    "gym": "Gym member",
}
TRUE = dict(base=2600.0, age=0.030, age2=0.0004, bmi=0.012, children=0.09, smoker=0.55, smoker_obese=0.60, activity=-0.035)
SHAPE = 4.0  # gamma shape: coefficient of variation 1 / sqrt(4) = 0.5
LOADING = 1.15  # premium = expected cost x 1.15, a target loss ratio of 87%


def expected_cost(d: pd.DataFrame) -> np.ndarray:
    """The simulator's true expected yearly cost. Gym membership, waist and region do not appear in it."""
    a = d.age - 40
    return TRUE["base"] * np.exp(
        TRUE["age"] * a
        + TRUE["age2"] * a**2
        + TRUE["bmi"] * (d.bmi - 30)
        + TRUE["children"] * d.children
        + TRUE["smoker"] * d.smoker
        + TRUE["smoker_obese"] * d.smoker * (d.bmi >= 30)
        + TRUE["activity"] * (d.activity - 3)
    )


def make_policyholders(n: int = 12_000, seed: int = 1212) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    activity = np.clip(rng.gamma(2.0, 1.5, n), 0, 14)  # hours a week; not in the insurer's data
    bmi = np.clip(rng.normal(31.0 - 0.5 * activity, 5.2), 16, 52).round(1)
    d = pd.DataFrame(
        {
            "age": rng.integers(18, 65, n),
            "bmi": bmi,
            "waist": (38 + 1.95 * bmi + rng.normal(0, 4.5, n)).round(0),
            "children": rng.choice(5, n, p=[0.42, 0.24, 0.18, 0.11, 0.05]),
            "smoker": (rng.random(n) < 0.20).astype(int),
            "region": rng.integers(0, 4, n),
            "gym": (rng.random(n) < expit(-1.6 + 0.45 * activity)).astype(int),
            "activity": activity,
        }
    )
    d["mu"] = expected_cost(d)
    d["cost"] = rng.gamma(SHAPE, d.mu / SHAPE).round(2)
    return d


df = make_policyholders()
is_test = np.random.default_rng(0).random(len(df)) < 0.30
train, test = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
print(
    f"{len(df):,} policyholders ({len(train):,} to fit, {len(test):,} held out) | mean cost ${df.cost.mean():,.0f}, median ${df.cost.median():,.0f}, 99th percentile ${df.cost.quantile(0.99):,.0f}"
)
print(
    f"smokers {df.smoker.mean():.0%} | BMI 30 or more {np.mean(df.bmi >= 30):.0%} | gym members {df.gym.mean():.0%} | correlation of BMI and waist {df.bmi.corr(df.waist):.2f}"
)
print(
    f"activity (unrecorded): members {df.activity[df.gym == 1].mean():.1f} hours a week, others {df.activity[df.gym == 0].mean():.1f}"
)
SEGMENTS = ["Non-smoker, BMI under 30", "Non-smoker, BMI 30+", "Smoker, BMI under 30", "Smoker, BMI 30+"]


def segment(d: pd.DataFrame) -> np.ndarray:
    return np.array(SEGMENTS)[(2 * d.smoker + (d.bmi >= 30)).to_numpy()]


print(
    df.groupby(segment(df))
    .agg(policyholders=("cost", "size"), mean_cost=("cost", "mean"), true_expected=("mu", "mean"))
    .reindex(SEGMENTS)
    .to_string(float_format=lambda v: f"{v:,.0f}")
)

# %% [markdown]
# > **Insight.** The four cells of the table already show the planted interaction: smoking alone raises the mean
# > cost by 75%, a BMI of 30 or more alone by 13%, and the two together by 250%. A table like this finds an
# > interaction between two inputs someone thought to cross. The question for the rest of the notebook is
# > whether the models find it unprompted.

# %% [markdown]
# ## 2 · The actuarial baseline: a gamma GLM, from scratch
#
# Costs are positive, skewed, and their spread grows with their level. The standard model for that is a
# generalised linear model with a log link and gamma variance:
#
# $$\log \mu_i = x_i^\top \beta, \qquad \operatorname{Var}(y_i) = \phi\, \mu_i^2$$
#
# It is fitted by iteratively reweighted least squares. Each step regresses a working response on $X$:
#
# $$z_i = \eta_i + \frac{y_i - \mu_i}{\mu_i}, \qquad \beta \leftarrow (X^\top W X)^{-1} X^\top W z, \qquad
#   W_{ii} = \frac{1}{V(\mu_i)\, g'(\mu_i)^2} = \frac{1}{\mu_i^2 \cdot \mu_i^{-2}} = 1$$
#
# For this pair of link and variance the weights are all one, so IRLS is ordinary least squares repeated on a
# moving target. The dispersion $\phi$ is the Pearson statistic over its degrees of freedom, and the covariance
# of $\hat\beta$ is $\hat\phi\,(X^\top X)^{-1}$. The coefficients are log relativities: $e^{\beta}$ is the factor
# by which the premium is multiplied.
#
# Models are compared on held-out policyholders by mean gamma deviance, the loss the GLM minimises:
#
# $$D = \frac{2}{n} \sum_i \Bigl( \frac{y_i - \mu_i}{\mu_i} - \log \frac{y_i}{\mu_i} \Bigr)$$


# %%
def fit_gamma_glm(X: np.ndarray, y: np.ndarray, iters: int = 100, tol: float = 1e-10) -> dict:
    """Gamma GLM with a log link by IRLS. X must contain its own intercept column."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(y.mean())
    gram_inv = np.linalg.inv(X.T @ X)
    for it in range(1, iters + 1):
        eta = X @ beta
        mu = np.exp(eta)
        new = gram_inv @ (X.T @ (eta + (y - mu) / mu))
        done = np.abs(new - beta).max() < tol
        beta = new
        if done:
            break
    mu = np.exp(X @ beta)
    dispersion = float(np.sum(((y - mu) / mu) ** 2) / (len(y) - X.shape[1]))
    return dict(
        beta=beta,
        se=np.sqrt(dispersion * np.diag(gram_inv)),
        cov=dispersion * gram_inv,
        dispersion=dispersion,
        iterations=it,
    )


def design(d: pd.DataFrame, terms: list[str]) -> np.ndarray:
    """Design matrix with an intercept. Age is centred at 40 and BMI at 30, so the intercept is a reference policyholder."""
    cols = {
        "age": d.age - 40,
        "age2": (d.age - 40) ** 2,
        "bmi": d.bmi - 30,
        "smoker_obese": d.smoker * (d.bmi >= 30),
        "region_1": d.region == 1,
        "region_2": d.region == 2,
        "region_3": d.region == 3,
    }
    return np.column_stack([np.ones(len(d))] + [np.asarray(cols[t] if t in cols else d[t], float) for t in terms])


def gamma_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(2 * np.mean((y - mu) / mu - np.log(y / mu)))


def scorecard(y: np.ndarray, mu: np.ndarray) -> dict:
    return {
        "gamma deviance": gamma_deviance(y, mu),
        "mean absolute error ($)": float(np.mean(np.abs(y - mu))),
        "R2": float(1 - np.sum((y - mu) ** 2) / np.sum((y - y.mean()) ** 2)),
    }


MAIN = ["age", "bmi", "children", "smoker", "gym", "region_1", "region_2", "region_3"]
y_train, y_test = train.cost.to_numpy(), test.cost.to_numpy()
glm_main = fit_gamma_glm(design(train, MAIN), y_train)
PRED = {"Gamma GLM, main effects": np.exp(design(test, MAIN) @ glm_main["beta"])}
ols_beta = np.linalg.lstsq(design(train, MAIN), y_train, rcond=None)[0]
PRED["Least squares on dollars"] = np.maximum(design(test, MAIN) @ ols_beta, 1.0)
gbm = HistGradientBoostingRegressor(
    loss="gamma",
    max_iter=600,
    learning_rate=0.05,
    max_leaf_nodes=8,
    min_samples_leaf=40,
    early_stopping=True,
    validation_fraction=0.15,
    random_state=0,
)
gbm.fit(train[FEATURES], y_train)
PRED["Gradient boosting (gamma loss)"] = gbm.predict(test[FEATURES])
PRED["The simulator's true expected cost"] = test.mu.to_numpy()
compare = pd.DataFrame({name: scorecard(y_test, mu) for name, mu in PRED.items()}).T
print(
    f"IRLS converged in {glm_main['iterations']} iterations | dispersion {glm_main['dispersion']:.3f} (the simulator's is {1 / SHAPE:.3f}) | boosting stopped at {gbm.n_iter_} trees"
)
print(compare.to_string(float_format=lambda v: f"{v:,.4f}" if v < 10 else f"{v:,.0f}"))
negative = float(np.mean(design(test, MAIN) @ ols_beta < 0))
print(f"least squares predicts a negative cost for {negative:.1%} of held-out policyholders")

# %% [markdown]
# > **Insight.**
# >
# > - **Least squares on dollars is not a pricing model.** It predicts a negative cost for 3% of policyholders
# >   and explains 45% of the variance.
# > - **The main-effects GLM is respectable:** deviance 0.279, R² 0.54. Its fitted dispersion, 0.276, is above the
# >   simulator's 0.25. The excess is misfit being counted as noise.
# > - **Boosting is better:** deviance 0.266, against 0.259 for the true expected cost. It closes two thirds of
# >   the distance between the GLM and the best any model could do.

# %% [markdown]
# ## 3 · Where the GLM is wrong
#
# A model can have a respectable overall fit and be wrong for identifiable groups of customers. The actuarial
# check is actual over expected (A/E): total claims divided by total predicted, by segment. A well-specified
# model has A/E near 1 everywhere, not only on average.


# %%
def actual_to_expected(y: np.ndarray, mu: np.ndarray, groups: np.ndarray, order: list) -> pd.DataFrame:
    t = (
        pd.DataFrame({"g": groups, "y": y, "mu": mu})
        .groupby("g")
        .agg(policyholders=("y", "size"), actual=("y", "mean"), expected=("mu", "mean"))
        .reindex(order)
    )
    t["A/E"] = t.actual / t.expected
    t["SE"] = np.sqrt(1 / SHAPE / t.policyholders) * t["A/E"]  # coefficient of variation of a mean of gamma costs
    return t


ae_main = actual_to_expected(y_test, PRED["Gamma GLM, main effects"], segment(test), SEGMENTS)
ae_gbm = actual_to_expected(y_test, PRED["Gradient boosting (gamma loss)"], segment(test), SEGMENTS)
print("main-effects GLM, held-out policyholders:")
print(ae_main.to_string(float_format=lambda v: f"{v:,.3f}" if v < 10 else f"{v:,.0f}"))
print("\ngradient boosting: A/E " + ", ".join(f"{s}: {v:.3f}" for s, v in ae_gbm["A/E"].items()))
ages = pd.cut(test.age, [17, 25, 35, 45, 55, 64]).astype(str).to_numpy()
ae_age = actual_to_expected(y_test, PRED["Gamma GLM, main effects"], ages, sorted(set(ages)))
print("\nmain-effects GLM by age band: A/E " + ", ".join(f"{s}: {v:.3f}" for s, v in ae_age["A/E"].items()))

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7))
x = np.arange(4)
axes[0].bar(x - 0.2, ae_main["A/E"], 0.4, color="C1", label="GLM, main effects")
axes[0].bar(x + 0.2, ae_gbm["A/E"], 0.4, color="C0", label="Gradient boosting")
axes[0].errorbar(x - 0.2, ae_main["A/E"], yerr=1.96 * ae_main.SE, fmt="none", ecolor=INK, lw=0.8, capsize=2)
axes[0].axhline(1, color=INK, lw=0.8, ls=":")
axes[0].set(
    xticks=x,
    xticklabels=[s.replace(", ", "\n") for s in SEGMENTS],
    ylabel="Actual / expected cost",
    title="Right on average, wrong by segment",
)
axes[0].tick_params(axis="x", labelsize=8)
axes[0].legend(fontsize=8.5)
order = np.argsort(PRED["Gamma GLM, main effects"])
tenths = np.array_split(order, 10)
axes[1].plot(
    range(1, 11),
    [y_test[i].mean() / PRED["Gamma GLM, main effects"][i].mean() for i in tenths],
    "o-",
    color="C1",
    label="GLM, main effects",
)
order = np.argsort(PRED["Gradient boosting (gamma loss)"])
axes[1].plot(
    range(1, 11),
    [y_test[i].mean() / PRED["Gradient boosting (gamma loss)"][i].mean() for i in np.array_split(order, 10)],
    "o-",
    color="C0",
    label="Gradient boosting",
)
axes[1].axhline(1, color=INK, lw=0.8, ls=":")
axes[1].set(
    xlabel="Tenth of policyholders, by predicted cost",
    ylabel="Actual / expected cost",
    title="By predicted cost",
    xticks=range(1, 11),
)
plt.tight_layout()
plt.show()

# %% [markdown]
# > **Insight.** On average the GLM is right. By segment it is wrong in both directions among smokers: those with
# > a BMI under 30 cost 22% less than it predicts (A/E 0.78), and those with a BMI of 30 or more cost 26% more
# > (A/E 1.26). Across age bands A/E runs 1.06, 0.96, 0.93, 0.94, 1.07: a straight line through a curve. The
# > boosted model is within 3% in every segment.

# %% [markdown]
# ## 4 · Asking the boosted model what it found
#
# The boosted model is right where the GLM is wrong. It cannot say why in words, so it has to be questioned.
# Four instruments, each written here and tested on functions whose answers are known.
#
# ### Permutation importance
#
# Shuffle one column in the held-out data and measure how much the loss gets worse (Breiman, 2001). It needs no
# access to the model's inside. Its known weakness: when two columns carry the same information a model can
# spread its reliance between them, and shuffling either one alone leaves the other to carry the load. So
# BMI and waist are also shuffled together, and the model is refitted without waist.


# %%
def permutation_importance(
    predict, X: pd.DataFrame, y: np.ndarray, groups: dict[str, list[str]], repeats: int = 10, seed: int = 0
) -> pd.DataFrame:
    """Increase in mean gamma deviance when the columns of each group are shuffled together."""
    rng = np.random.default_rng(seed)
    base = gamma_deviance(y, predict(X))
    rows = {}
    for name, cols in groups.items():
        gains = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            gains.append(gamma_deviance(y, predict(shuffled)) - base)
        rows[name] = {"importance": float(np.mean(gains)), "sd": float(np.std(gains))}
    return pd.DataFrame(rows).T


X_test = test[FEATURES]
groups = {NICE[f]: [f] for f in FEATURES} | {"BMI and waist together": ["bmi", "waist"]}
importance = permutation_importance(gbm.predict, X_test, y_test, groups)
importance["share"] = importance.importance / importance.importance[[NICE[f] for f in FEATURES]].sum()
no_waist = [f for f in FEATURES if f != "waist"]
gbm_no_waist = HistGradientBoostingRegressor(
    loss="gamma",
    max_iter=600,
    learning_rate=0.05,
    max_leaf_nodes=8,
    min_samples_leaf=40,
    early_stopping=True,
    validation_fraction=0.15,
    random_state=0,
).fit(train[no_waist], y_train)
importance_no_waist = permutation_importance(gbm_no_waist.predict, test[no_waist], y_test, {"BMI": ["bmi"]})
print(importance.sort_values("importance", ascending=False).to_string(float_format=lambda v: f"{v:.4f}"))
print(
    f"\nBMI alone {importance.importance['BMI']:.4f} + waist alone {importance.importance['Waist']:.4f} = {importance.importance['BMI'] + importance.importance['Waist']:.4f} | shuffled together {importance.importance['BMI and waist together']:.4f} | BMI in a model fitted without waist {importance_no_waist.importance['BMI']:.4f}"
)
print(
    f"held-out deviance with waist {gamma_deviance(y_test, gbm.predict(X_test)):.4f}, without {gamma_deviance(y_test, gbm_no_waist.predict(test[no_waist])):.4f}"
)

# %% [markdown]
# > **Insight.**
# >
# > - **Nothing gets nothing.** Region scores zero and gym membership 0.1%.
# > - **The split between BMI and waist did not happen.** I expected the model to share its reliance between two
# >   measurements of the same thing. It did not: shuffling waist alone costs 0.0001, shuffling both together
# >   costs what shuffling BMI alone costs (0.0497 against 0.0487), and a model refitted without waist is as
# >   accurate (0.2661 against 0.2660). BMI is the planted driver and waist a noisier copy, and the trees chose
# >   the cleaner one. With two equally noisy measurements the credit would have been split. The grouped shuffle
# >   and the refit are how to tell which case one is in.
# > - **What importance cannot say.** Age 54%, smoker 37%, BMI 7%. That last number is an average over a
# >   population in which four in five do not smoke. It has no direction and no shape.

# %% [markdown]
# ### Shapley values, exactly
#
# Importance says which inputs matter. It does not say in which direction, or for whom. A Shapley value does,
# one policyholder at a time. For a prediction $f(x)$ with $p$ inputs, input $j$ receives
#
# $$\phi_j(x) = \sum_{S \subseteq \{1..p\} \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\bigl[v(S \cup \{j\}) - v(S)\bigr],
#   \qquad v(S) = \mathbb{E}_{X}\bigl[f(x_S, X_{\bar S})\bigr]$$
#
# $v(S)$ is the average prediction when the inputs in $S$ are fixed at this policyholder's values and the others
# are drawn from a background sample. The weights average over every order in which inputs could be revealed.
# The result is the only attribution that adds up exactly ($\sum_j \phi_j = f(x) - \mathbb{E} f$), treats
# interchangeable inputs alike, and gives zero to an input the model ignores.
#
# With seven inputs there are $2^7 = 128$ coalitions, few enough to compute every one. No sampling, no tree
# shortcuts. The function explained is the logarithm of the predicted cost, so $e^{\phi_j}$ is a multiplicative
# factor on the premium, the form a rating table has.


# %%
def coalition_values(f, X: np.ndarray, background: np.ndarray) -> np.ndarray:
    """v(S) for every coalition S (rows, indexed by bitmask) and every row of X (columns)."""
    n, p = X.shape
    m = len(background)
    out = np.zeros((2**p, n))
    for mask in range(2**p):
        members = [j for j in range(p) if mask >> j & 1]
        Z = np.repeat(background[None, :, :], n, axis=0)
        Z[:, :, members] = X[:, None, members]
        out[mask] = f(Z.reshape(n * m, p)).reshape(n, m).mean(axis=1)
    return out


def shapley_from_values(V: np.ndarray, p: int) -> np.ndarray:
    """Exact Shapley values (n, p) from the table of coalition values."""
    phi = np.zeros((V.shape[1], p))
    for j in range(p):
        others = [k for k in range(p) if k != j]
        for size in range(p):
            weight = factorial(size) * factorial(p - size - 1) / factorial(p)
            for S in combinations(others, size):
                mask = sum(1 << k for k in S)
                phi[:, j] += weight * (V[mask | 1 << j] - V[mask])
    return phi


def h_statistic(V: np.ndarray, j: int, k: int, relative: bool = True) -> float:
    """Friedman and Popescu's H for a pair of inputs: the share of their joint effect that is not additive.

    With `relative=False`, the size of the non-additive part itself, in the units of the prediction.
    """
    centre = lambda a: a - a.mean()
    joint, first, second = centre(V[1 << j | 1 << k]), centre(V[1 << j]), centre(V[1 << k])
    pure = joint - first - second
    return float(np.sqrt(np.sum(pure**2) / np.sum(joint**2))) if relative else float(np.sqrt(np.mean(pure**2)))


rng = np.random.default_rng(5)
explain = test.iloc[rng.choice(len(test), 300, replace=False)].reset_index(drop=True)
background = train[FEATURES].to_numpy(float)[rng.choice(len(train), 100, replace=False)]
log_cost = lambda Z: np.log(gbm.predict(pd.DataFrame(Z, columns=FEATURES)))
V = coalition_values(log_cost, explain[FEATURES].to_numpy(float), background)
phi = pd.DataFrame(shapley_from_values(V, len(FEATURES)), columns=FEATURES)
base_value = float(V[0].mean())
print(
    f"{V.shape[0]} coalitions x {len(explain)} policyholders x {len(background)} background rows | additivity error {np.abs(phi.sum(axis=1) + V[0] - V[-1]).max():.1e}"
)
shap_table = (
    pd.DataFrame(
        {
            "mean |phi| (log points)": phi.abs().mean(),
            "typical factor": np.exp(phi.abs().mean()),
            "largest factor": np.exp(phi.abs().max()),
        }
    )
    .rename(index=NICE)
    .sort_values("mean |phi| (log points)", ascending=False)
)
print(shap_table.to_string(float_format=lambda v: f"{v:.3f}"))
pairs = pd.DataFrame(
    {
        f"{NICE[FEATURES[j]]} x {NICE[FEATURES[k]]}": {
            "H": h_statistic(V, j, k),
            "size (log points)": h_statistic(V, j, k, relative=False),
        }
        for j, k in combinations(range(len(FEATURES)), 2)
    }
).T.sort_values("H", ascending=False)
print("\ninteractions between pairs of inputs, the five largest by Friedman's H:")
print(pairs.head(5).to_string(float_format=lambda v: f"{v:.3f}"))
print(
    f"largest size after BMI x Smoker: {pairs['size (log points)'].drop('BMI x Smoker').max():.3f} log points ({pairs['size (log points)'].drop('BMI x Smoker').idxmax()})"
)

# %%
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7))
smokes = explain.smoker.to_numpy() == 1
body = phi.bmi + phi.waist  # the two measurements of body size, credited together
for mask, colour, label in ((~smokes, "C0", "non-smoker"), (smokes, "C1", "smoker")):
    axes[0].scatter(explain.bmi[mask], np.exp(body[mask]), s=10, color=colour, alpha=0.7, lw=0, label=label)
axes[0].axvline(30, color=INK, lw=0.7, ls=":")
axes[0].set(xlabel="BMI", ylabel="Factor on predicted cost (BMI + waist)", title="What body size does to the price")
axes[0].legend(fontsize=8.5)
grid = np.arange(18, 47, 1.0)
sample = explain[FEATURES].to_numpy(float)[:120]
ice = np.empty((len(sample), len(grid)))
for i, g in enumerate(grid):
    Z = sample.copy()
    Z[:, FEATURES.index("waist")] += 1.95 * (g - Z[:, FEATURES.index("bmi")])  # move the waist with the BMI, as it would
    Z[:, FEATURES.index("bmi")] = g
    ice[:, i] = gbm.predict(pd.DataFrame(Z, columns=FEATURES))
for row, s in zip(ice, explain.smoker[:120]):
    axes[1].plot(grid, row, color="C1" if s else "C0", lw=0.6, alpha=0.45)
axes[1].plot(grid, ice.mean(axis=0), color=INK, lw=2.2, label="average of all curves (partial dependence)")
axes[1].set(xlabel="BMI", ylabel="Predicted yearly cost ($)", title="One curve per policyholder", yscale="log")
axes[1].legend(fontsize=8)
axes[2].scatter(explain.age, np.exp(phi.age), s=10, color="C2", alpha=0.7, lw=0)
axes[2].plot(
    np.arange(18, 65),
    np.exp(
        TRUE["age"] * (np.arange(18, 65) - 40)
        + TRUE["age2"] * (np.arange(18, 65) - 40) ** 2
        - np.mean(TRUE["age"] * (train.age - 40) + TRUE["age2"] * (train.age - 40) ** 2)
    ),
    color=INK,
    lw=1,
    ls=":",
    label="planted curve",
)
axes[2].set(xlabel="Age", ylabel="Factor on predicted cost", title="What age does to the price")
axes[2].legend(fontsize=8.5)
plt.tight_layout()
plt.show()
jump = {
    s: float(
        ice[(explain.smoker[:120] == s).to_numpy()][:, grid == 31].mean()
        / ice[(explain.smoker[:120] == s).to_numpy()][:, grid == 29].mean()
    )
    for s in (0, 1)
}
pdp_jump = float(ice[:, grid == 31].mean() / ice[:, grid == 29].mean())
body_factor = pd.Series(np.exp(body.to_numpy())).groupby(segment(explain)).mean().reindex(SEGMENTS)
print(
    "mean factor on the price from body size (BMI + waist), by segment: "
    + " | ".join(f"{k}: x{v:.2f}" for k, v in body_factor.items())
)
print(
    f"predicted cost at BMI 31 relative to BMI 29: non-smokers x{jump[0]:.2f}, smokers x{jump[1]:.2f} (planted: x{np.exp(2 * TRUE['bmi']):.2f} and x{np.exp(2 * TRUE['bmi'] + TRUE['smoker_obese']):.2f}) | the averaged curve says x{ice[:, grid == 31].mean() / ice[:, grid == 29].mean():.2f}"
)

# %% [markdown]
# > **Insight.**
# >
# > - **The attribution adds up exactly,** for every policyholder, to the gap between their prediction and the
# >   average. That is what makes it usable as an explanation of one price.
# > - **Body size, left panel.** For non-smokers the factor drifts with BMI, from 0.93 on average below 30 to
# >   1.09 above. For smokers it steps at 30, from 0.82 to 1.28. Importance called this input 7%.
# > - **Friedman's H ranks BMI x smoker first (0.31).** It also reports 0.24 for waist x gym membership, which is
# >   not an interaction. H is a ratio, and for two inputs with almost no effect it divides one small number by
# >   another. In absolute size BMI x smoker is 0.115 log points, waist x gym is 0.004, and the next largest
# >   pair of all is 0.024. H needs its numerator printed beside it.
# > - **One curve per policyholder, middle panel.** Crossing a BMI of 30 multiplies the predicted cost by 1.82 for
# >   smokers and by 1.02 for everyone else (planted: 1.87 and 1.02). The averaged curve, the partial dependence
# >   plot, says 1.27. That figure describes no customer.
# > - **Age, right panel.** The attribution follows the planted curve.

# %% [markdown]
# ## 5 · What an explanation is not
#
# Shapley values describe the model. Whether they describe the world depends on what the model's inputs stand
# for. Gym membership is in the data and the model uses it.


# %%
member = explain.gym.to_numpy() == 1
gym_factor = float(np.exp(phi.gym[member].mean() - phi.gym[~member].mean()))
raw_gap = float(train.cost[train.gym == 1].mean() / train.cost[train.gym == 0].mean())
enrolled = df.assign(gym=1)
causal = float(expected_cost(enrolled).mean() / df.mu.mean())
glm_gym = float(np.exp(glm_main["beta"][1 + MAIN.index("gym")]))
activity_gap = float(np.exp(TRUE["activity"] * (df.activity[df.gym == 1].mean() - df.activity[df.gym == 0].mean())))
print(f"members cost {raw_gap - 1:+.1%} relative to non-members in the raw data")
print(
    f"boosted model, Shapley: membership multiplies the predicted cost by {gym_factor:.3f} ({gym_factor - 1:+.1%}) | GLM coefficient: x{glm_gym:.3f} ({glm_gym - 1:+.1%})"
)
print(
    f"what the simulator says about the activity gap between members and others: x{activity_gap:.3f} ({activity_gap - 1:+.1%})"
)
print(f"enrolling every policyholder in a gym changes expected cost by {causal - 1:+.1%}")
body_share = pd.DataFrame(
    {
        "BMI": phi.bmi.abs().mean(),
        "Waist": phi.waist.abs().mean(),
        "BMI + waist, summed first": (phi.bmi + phi.waist).abs().mean(),
    },
    index=["mean |phi|"],
)
print("\nthe two measurements of body size: " + " | ".join(f"{k} {v:.3f}" for k, v in body_share.iloc[0].items()))

# %% [markdown]
# > **Insight.** Gym members cost 8.4% less than non-members. With BMI, age and smoking accounted for, the boosted
# > model still takes 3.4% off the price for membership and the GLM 4.4%. Both are right to: members are more
# > active, and in the simulator that activity gap is worth 5.6%. Enrolling every policyholder in a gym changes
# > expected cost by 0.0%.
# >
# > The attribution is a correct description of the model and a correct basis for a price. It is not advice. A
# > letter that says "join a gym and your costs will fall by 3%" makes a causal claim the model cannot support.
# > And a published discount invites people to join without becoming active, at which point the proxy stops
# > predicting.

# %% [markdown]
# ## 6 · Putting it back into the GLM
#
# The questioning produced three specific findings: cost is curved in age, smoking and a BMI of 30 or more
# multiply, and waist adds nothing to BMI. Each is one term in a GLM. The result is a rating table: a base rate
# and a multiplier for each characteristic, with an interval, that an actuary can sign and a regulator can read.

# %%
DISTILLED = ["age", "age2", "bmi", "children", "smoker", "smoker_obese", "gym"]
glm = fit_gamma_glm(design(train, DISTILLED), y_train)
PRED["Gamma GLM, with what was learned"] = np.exp(design(test, DISTILLED) @ glm["beta"])
compare = pd.DataFrame({name: scorecard(y_test, mu) for name, mu in PRED.items()}).T
print(compare.to_string(float_format=lambda v: f"{v:,.4f}" if v < 10 else f"{v:,.0f}"))
ae_final = actual_to_expected(y_test, PRED["Gamma GLM, with what was learned"], segment(test), SEGMENTS)
print("\nA/E by segment: " + ", ".join(f"{s}: {v:.3f}" for s, v in ae_final["A/E"].items()))
scale = {"age": 10, "age2": 100, "bmi": 5}  # report per 10 years, per (10 years) squared, per 5 BMI points
labels = {
    "age": "Age, per 10 years (at 40)",
    "age2": "Age, curvature per (10 years)^2",
    "bmi": "BMI, per 5 points",
    "children": "Each child",
    "smoker": "Smoker",
    "smoker_obese": "Smoker with BMI 30+, additional",
    "gym": "Gym member",
}
truth = {
    "age": TRUE["age"],
    "age2": TRUE["age2"],
    "bmi": TRUE["bmi"],
    "children": TRUE["children"],
    "smoker": TRUE["smoker"],
    "smoker_obese": TRUE["smoker_obese"],
    "gym": 0.0,
}
rating = pd.DataFrame(
    {
        labels[t]: {
            "multiplier": np.exp(scale.get(t, 1) * glm["beta"][i + 1]),
            "low": np.exp(scale.get(t, 1) * (glm["beta"][i + 1] - 1.96 * glm["se"][i + 1])),
            "high": np.exp(scale.get(t, 1) * (glm["beta"][i + 1] + 1.96 * glm["se"][i + 1])),
            "planted": np.exp(scale.get(t, 1) * truth[t]),
        }
        for i, t in enumerate(DISTILLED)
    }
).T
print(f"\nbase rate (age 40, BMI 30, no children, non-smoker, not a member): ${np.exp(glm['beta'][0]):,.0f}")
print(rating.to_string(float_format=lambda v: f"{v:.3f}"))

# %% [markdown]
# > **Insight.** Three terms close the gap and then some. The GLM with a curve in age and one interaction has a
# > deviance of 0.2621, against 0.2660 for boosting and 0.2591 for the truth. A/E is within 3% in every segment.
# > With 8,400 policyholders, estimating eight numbers of the right form beats learning the form from the data.
# >
# > Six of the seven multipliers have intervals that contain the planted value. The seventh is the gym: 0.95
# > (0.93 to 0.97), where the causal value is 1. The table is right to carry it as a rating factor, and section 5
# > says what it must not be read as.
# >
# > **Decision.** The tariff is the seven-factor GLM. The boosted model stays, as a challenger: refitted every
# > year and questioned with the tools of section 4, to find the next term the GLM is missing.

# %% [markdown]
# ## 7 · What the pattern costs
#
# Mispricing by segment is harmless only while nobody else prices better. Two insurers quote every held-out
# policyholder at expected cost times 1.15. Ours uses the main-effects GLM. The competitor uses the model of
# section 6. Each customer takes the lower quote.
#
# The customers we win are, by construction, the ones we quoted below the competitor: the ones we under-priced.
# Each year we do what an insurer does when claims exceed plan and raise every rate by the same percentage,
# which loses the next layer of fairly priced customers.


# %%
def book(ours: np.ndarray, theirs: np.ndarray, cost: np.ndarray) -> dict:
    """Our book when each customer takes the lower quote (an exact tie is split)."""
    share = np.where(ours < theirs, 1.0, np.where(ours == theirs, 0.5, 0.0))
    premium, claims = float(np.sum(share * ours)), float(np.sum(share * cost))
    return {
        "market share": float(share.mean()),
        "premium": premium,
        "claims": claims,
        "loss ratio": claims / premium if premium else float("nan"),
        "profit": premium - claims,
        "kept": share,
    }


true_cost = test.mu.to_numpy()  # expected claims: the simulator's truth, so that the comparison is not luck
quote_main, quote_good = LOADING * PRED["Gamma GLM, main effects"], LOADING * PRED["Gamma GLM, with what was learned"]
per = 10_000 / len(test)
alone = book(quote_main, np.full(len(test), np.inf), true_cost)
contested = book(quote_main, quote_good, true_cost)
matched = book(quote_good, quote_good, true_cost)
market = pd.DataFrame(
    {
        "Main-effects GLM, no competitor": alone,
        "Main-effects GLM, competitor has the better model": contested,
        "Both use the better model": matched,
    }
).T.drop(columns="kept")
market[["premium", "claims", "profit"]] = market[["premium", "claims", "profit"]].astype(float) * per
print("per 10,000 policyholders in the market:")
print(market.astype(float).to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}"))
mix = (
    pd.DataFrame(
        {
            "market": pd.Series(segment(test)).value_counts(normalize=True),
            "our book": pd.Series(segment(test)[contested["kept"] > 0]).value_counts(normalize=True),
        }
    )
    .reindex(SEGMENTS)
    .fillna(0)
)
mix["our price / true cost"] = [
    float(np.mean(quote_main[segment(test) == s] / (LOADING * true_cost[segment(test) == s]))) for s in SEGMENTS
]
print("\nwho we keep:")
print(mix.to_string(float_format=lambda v: f"{v:.3f}"))
spiral, rate = [], 1.0
for year in range(1, 7):
    b = book(rate * quote_main, quote_good, true_cost)
    kept = b["kept"] > 0
    spiral.append(
        {
            "year": year,
            "our rate level": rate,
            "market share": b["market share"],
            "loss ratio": b["loss ratio"],
            "profit per 10,000 in the market": b["profit"] * per,
            **{s: float(np.mean(segment(test)[kept] == s)) if kept.any() else 0.0 for s in SEGMENTS},
        }
    )
    rate *= b["loss ratio"] * LOADING  # raise every rate by the same percentage to get back to the target loss ratio
spiral = pd.DataFrame(spiral).set_index("year")
print("\nyear by year, re-rating across the board:")
print(spiral.to_string(float_format=lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}"))

# %% [markdown]
# > **Insight.**
# >
# > - **Alone in the market,** the main-effects GLM earns its target: a loss ratio of 88% and \$6.4 million per
# >   10,000 policyholders. The mispricing by segment cancels out.
# > - **Against a competitor with the better model,** it keeps 45% of the market and the wrong 45%. Smokers with a
# >   BMI of 30 or more, under-priced by 23%, are 21% of our book and 9% of the market. Smokers under 30,
# >   over-priced by 33%, are none of it. The loss ratio is 101% and the year ends \$0.2 million down.
# > - **With the same model as the competitor,** half the market and \$3.5 million. The pattern in the residuals of
# >   section 3 is worth \$3.7 million a year per 10,000 policyholders in the market.
# > - **A flat increase makes it worse.** Raising every rate by 16% restores the loss ratio and cuts market share
# >   from 45% to 12%. By the third year the book is 3.5% of the market and consists only of smokers with a BMI of
# >   30 or more. By the sixth there are no customers. A uniform increase cannot repair a relative mispricing. It
# >   removes the customers who were priced fairly.
# >
# > **Decision.**
# >
# > 1. **Price with the seven-factor GLM.** It is as accurate as the boosted model and can be signed.
# > 2. **Make A/E by segment a release gate** for any pricing model, alongside overall fit.
# > 3. **Keep a boosted challenger and question it every year.** It is a diagnostic, not the tariff.
# > 4. **Remove waist from the application form.** It adds nothing once BMI is known.
# > 5. **Carry gym membership as a rating factor only,** never as a health claim, and watch whether it keeps
# >    predicting once it is discounted.
# > 6. **When the loss ratio drifts in a contested market, look for a mispriced segment before raising every
# >    rate.**

# %% [markdown]
# ## 8 · Tests


# %%
def test_irls_matches_statsmodels():
    X = design(train, DISTILLED)
    reference = sm.GLM(y_train, X, family=sm.families.Gamma(sm.families.links.Log())).fit()
    assert np.allclose(glm["beta"], reference.params, atol=1e-7)
    assert np.allclose(glm["se"], reference.bse, rtol=1e-5)
    assert glm["dispersion"] == pytest.approx(reference.scale, rel=1e-6) and glm["iterations"] < 30


def test_glm_recovers_coefficients_it_can_represent():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(40_000), rng.normal(size=40_000), rng.integers(0, 2, 40_000)])
    mu = np.exp(X @ np.array([7.0, 0.3, -0.5]))
    fit = fit_gamma_glm(X, rng.gamma(SHAPE, mu / SHAPE))
    assert np.allclose(fit["beta"], [7.0, 0.3, -0.5], atol=0.02) and fit["dispersion"] == pytest.approx(1 / SHAPE, rel=0.05)
    assert np.all(np.abs(fit["beta"] - [7.0, 0.3, -0.5]) < 4 * fit["se"])


def test_gamma_deviance_is_zero_at_a_perfect_fit_and_positive_otherwise():
    y = np.array([100.0, 2500.0, 40.0])
    assert (
        gamma_deviance(y, y) == pytest.approx(0, abs=1e-12)
        and gamma_deviance(y, y * 1.3) > 0
        and gamma_deviance(y, y / 1.3) > 0
    )


def test_permutation_importance_is_zero_for_an_input_the_model_ignores():
    X = pd.DataFrame({"a": np.linspace(1, 2, 500), "b": np.random.default_rng(0).normal(size=500)})
    y = np.exp(X.a.to_numpy())
    table = permutation_importance(lambda d: np.exp(d.a.to_numpy()), X, y, {"a": ["a"], "b": ["b"]}, repeats=3)
    assert table.importance["b"] == 0 and table.importance["a"] > 0


def test_shapley_matches_the_closed_form_for_a_linear_model():
    rng = np.random.default_rng(2)
    beta = np.array([1.5, -2.0, 0.7, 0.0])
    X, B = rng.normal(size=(20, 4)), rng.normal(size=(50, 4))
    Vt = coalition_values(lambda Z: Z @ beta, X, B)
    assert np.allclose(
        shapley_from_values(Vt, 4), beta * (X - B.mean(axis=0)), atol=1e-10
    )  # phi_j = beta_j (x_j - mean x_j)


def test_shapley_splits_an_interaction_equally_and_adds_up():
    rng = np.random.default_rng(3)
    X, B = rng.normal(size=(15, 3)), rng.normal(size=(40, 3))
    f = lambda Z: Z[:, 0] * Z[:, 1] + 2 * Z[:, 2]
    Vt = coalition_values(f, X, B)
    ph = shapley_from_values(Vt, 3)
    assert np.allclose(ph.sum(axis=1), f(X) - f(B).mean(), atol=1e-10)  # efficiency
    m = B.mean(axis=0)
    pure = (X[:, 0] - m[0]) * (X[:, 1] - m[1])  # the part of x0*x1 that belongs to neither input alone
    assert np.allclose(
        ph[:, 0] - (X[:, 0] - m[0]) * m[1], pure / 2 - np.mean((B[:, 0] - m[0]) * (B[:, 1] - m[1])) / 2, atol=1e-10
    )
    assert np.allclose(ph[:, 2], 2 * (X[:, 2] - m[2]), atol=1e-10)


def test_shapley_gives_duplicated_inputs_equal_credit_and_ignored_inputs_none():
    rng = np.random.default_rng(4)
    X, B = rng.normal(size=(10, 3)), rng.normal(size=(30, 3))
    X[:, 1], B[:, 1] = X[:, 0], B[:, 0]
    ph = shapley_from_values(coalition_values(lambda Z: Z[:, 0] + Z[:, 1], X, B), 3)
    assert np.allclose(ph[:, 0], ph[:, 1]) and np.allclose(ph[:, 2], 0)


def test_shapley_weights_sum_to_one():
    p = len(FEATURES)
    assert sum(
        factorial(s) * factorial(p - s - 1) / factorial(p) * len(list(combinations(range(p - 1), s))) for s in range(p)
    ) == pytest.approx(1.0)


def test_h_statistic_is_zero_for_an_additive_function_and_one_for_a_pure_product():
    rng = np.random.default_rng(5)
    X, B = rng.normal(size=(200, 3)), rng.normal(size=(200, 3))
    B = B - B.mean(axis=0)
    additive = coalition_values(lambda Z: Z[:, 0] + Z[:, 1] ** 2, X, B)
    product = coalition_values(lambda Z: Z[:, 0] * Z[:, 1], X, B)
    assert h_statistic(additive, 0, 1) < 1e-8 and h_statistic(product, 0, 1) > 0.95 and h_statistic(product, 0, 2) < 1e-8


def test_actual_to_expected_is_one_for_the_truth_on_average():
    t = actual_to_expected(df.cost.to_numpy(), df.mu.to_numpy(), segment(df), SEGMENTS)
    assert (np.abs(t["A/E"] - 1) < 4 * t.SE).all()


def test_book_accounting():
    ours, theirs, cost = np.array([100.0, 200.0, 300.0]), np.array([150.0, 150.0, 300.0]), np.array([80.0, 190.0, 250.0])
    b = book(ours, theirs, cost)
    assert (
        b["kept"].tolist() == [1.0, 0.0, 0.5]
        and b["premium"] == 250.0
        and b["claims"] == 205.0
        and b["loss ratio"] == pytest.approx(0.82)
    )
    assert alone["market share"] == 1.0 and matched["market share"] == 0.5


def test_simulator_ignores_gym_waist_and_region():
    changed = df.assign(gym=1 - df.gym, waist=df.waist + 20, region=(df.region + 1) % 4)
    assert np.allclose(expected_cost(changed), df.mu)
    assert df.cost.mean() == pytest.approx(df.mu.mean(), rel=0.02)


def test_claims_the_baseline_is_wrong_in_a_pattern():
    assert (
        compare["gamma deviance"]["Gradient boosting (gamma loss)"]
        < compare["gamma deviance"]["Gamma GLM, main effects"] - 0.01
    )
    assert negative > 0.01 and compare.R2["Least squares on dollars"] < compare.R2["Gamma GLM, main effects"]
    assert ae_main.loc["Smoker, BMI under 30", "A/E"] < 0.85 and ae_main.loc["Smoker, BMI 30+", "A/E"] > 1.15
    assert (np.abs(ae_gbm["A/E"] - 1) < 0.05).all()
    assert ae_age["A/E"].iloc[[0, -1]].min() > 1.03 > 0.97 > ae_age["A/E"].iloc[1:-1].max()


def test_claims_importance():
    imp = importance.importance
    assert (
        imp["Age"]
        > imp["Smoker"]
        > imp["BMI"]
        > imp["Children"]
        > 10 * max(imp["Gym member"], imp["Waist"], abs(imp["Region"]))
    )
    assert abs(imp["Region"]) < 3 * importance.sd["Region"] + 1e-4 and imp["Waist"] < 0.01 * imp["BMI"]
    assert imp["BMI and waist together"] == pytest.approx(imp["BMI"], rel=0.1)  # no split: the model relies on BMI alone
    assert (
        abs(gamma_deviance(y_test, gbm_no_waist.predict(test[no_waist])) - gamma_deviance(y_test, gbm.predict(X_test)))
        < 0.002
    )


def test_claims_shapley_and_interactions():
    assert np.abs(phi.sum(axis=1) + V[0] - V[-1]).max() < 1e-9
    assert (
        pairs.index[0] == "BMI x Smoker"
        and pairs["size (log points)"].iloc[0] > 4 * pairs["size (log points)"].drop("BMI x Smoker").max()
    )
    assert pairs.H.drop("BMI x Smoker").max() > 0.15  # H alone flags a pair that has no real interaction
    assert body_factor["Smoker, BMI 30+"] / body_factor["Smoker, BMI under 30"] > 1.4
    assert body_factor["Non-smoker, BMI 30+"] / body_factor["Non-smoker, BMI under 30"] < 1.25
    assert jump[1] > 1.6 and jump[0] < 1.08 and jump[0] + 0.1 < pdp_jump < jump[1] - 0.3
    assert shap_table.index[:3].tolist() == ["Age", "Smoker", "BMI"]


def test_claims_the_proxy():
    assert raw_gap < gym_factor < 0.99 and glm_gym < 0.98
    assert causal == pytest.approx(1.0, abs=1e-12)
    assert rating.loc["Gym member", "high"] < 1.0


def test_claims_the_distilled_glm():
    dev = compare["gamma deviance"]
    assert dev["Gamma GLM, with what was learned"] <= dev["Gradient boosting (gamma loss)"] < dev["Gamma GLM, main effects"]
    assert dev["Gamma GLM, with what was learned"] - dev["The simulator's true expected cost"] < 0.005
    assert (np.abs(ae_final["A/E"] - 1) < 0.05).all()
    inside = (rating.low <= rating.planted) & (rating.planted <= rating.high)
    assert inside.drop("Gym member").all() and not inside["Gym member"]


def test_claims_the_market():
    assert alone["loss ratio"] == pytest.approx(1 / LOADING, abs=0.02) and matched["loss ratio"] == pytest.approx(
        1 / LOADING, abs=0.02
    )
    assert contested["loss ratio"] > 0.98 and contested["profit"] < 0.1 * matched["profit"]
    assert (
        mix.loc["Smoker, BMI 30+", "our book"] > 2 * mix.loc["Smoker, BMI 30+", "market"]
        and mix.loc["Smoker, BMI under 30", "our book"] < 0.01
    )
    assert (
        mix.loc["Smoker, BMI 30+", "our price / true cost"] < 0.85
        and mix.loc["Smoker, BMI under 30", "our price / true cost"] > 1.2
    )
    assert (
        (np.diff(spiral["market share"]) < 0).all()
        and spiral.loc[3, "market share"] < 0.1
        and spiral.loc[3, "Smoker, BMI 30+"] > 0.95
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **The planted structure is sharp.** One interaction, with a step at exactly 30, and one curve. Real cost
#   surfaces have many soft interactions. The boosted model's advantage would be larger, and three added terms
#   would not close the gap completely.
# - **Shapley values here break the dependence between inputs.** $v(S)$ fills the absent inputs from a background
#   sample, so the model is evaluated on combinations that do not occur, such as a BMI of 20 with a 110 cm
#   waist. Conditional versions avoid that and answer a different question. Exact enumeration is also only
#   feasible for a handful of inputs.
# - **Explanations describe the model.** The proxy was identifiable here because the simulator says so. In real
#   data nobody labels which inputs are stand-ins.
# - **The market is a caricature.** Two insurers, customers who always take the lower quote, claims at their
#   expectation. Real customers are stickier and the spiral is slower. Its direction is the same.
# - **One sample, one year.** No medical inflation, no change in the mix of policyholders.
# - **What may be rated on is a legal question.** Smoking and body mass are permitted rating factors in some
#   markets and prohibited in others. This notebook prices what the simulator makes predictive.

# %% tags=["export"]
picks = {
    "A young non-smoker": explain[(explain.smoker == 0) & (explain.age.between(24, 32)) & (explain.bmi < 28)].index[
        0
    ],
    "An older non-smoker": explain[(explain.smoker == 0) & (explain.age.between(55, 62))].index[0],
    "A smoker with a BMI under 30": explain[
        (explain.smoker == 1) & (explain.bmi < 28) & (explain.age.between(35, 50))
    ].index[0],
    "A smoker with a BMI over 30": explain[
        (explain.smoker == 1) & (explain.bmi > 32) & (explain.age.between(35, 50))
    ].index[0],
    "A gym member with three children": explain[(explain.gym == 1) & (explain.children >= 3) & (explain.smoker == 0)].index[
        0
    ],
}
examples = []
for name, i in picks.items():
    row = explain.loc[i]
    examples.append(
        {
            "name": name,
            "profile": {f: float(row[f]) for f in FEATURES},
            "factors": {NICE[f]: float(np.exp(phi.loc[i, f])) for f in FEATURES},
            "predicted": float(np.exp(V[-1][i])),
            "average": float(np.exp(base_value)),
        }
    )
b = dict(zip(DISTILLED, glm["beta"][1:]))
results = {
    "n": int(len(df)),
    "n_train": int(len(train)),
    "n_test": int(len(test)),
    "segments": SEGMENTS,
    "segment_cost": df.groupby(segment(df)).cost.mean().reindex(SEGMENTS).tolist(),
    "compare": {k: {c: float(v) for c, v in row.items()} for k, row in compare.iterrows()},
    "negative": negative,
    "iterations": int(glm_main["iterations"]),
    "ae_main": ae_main["A/E"].tolist(),
    "ae_gbm": ae_gbm["A/E"].tolist(),
    "ae_final": ae_final["A/E"].tolist(),
    "ae_age": {k: float(v) for k, v in ae_age["A/E"].items()},
    "importance": importance.reset_index(names="input").to_dict("records"),
    "no_waist": {
        "bmi": float(importance_no_waist.importance["BMI"]),
        "with": gamma_deviance(y_test, gbm.predict(X_test)),
        "without": gamma_deviance(y_test, gbm_no_waist.predict(test[no_waist])),
    },
    "shapley": shap_table.reset_index(names="input").to_dict("records"),
    "pairs": pairs.head(6).reset_index(names="pair").to_dict("records"),
    "next_size": float(pairs["size (log points)"].drop("BMI x Smoker").max()),
    "body_factor": {k: float(v) for k, v in body_factor.items()},
    "jump": {
        "non_smoker": jump[0],
        "smoker": jump[1],
        "average": pdp_jump,
        "planted_smoker": float(np.exp(2 * TRUE["bmi"] + TRUE["smoker_obese"])),
    },
    "gym": {"raw": raw_gap, "shapley": gym_factor, "glm": glm_gym, "activity": activity_gap, "causal": causal},
    "rating": rating.reset_index(names="factor").to_dict("records"),
    "base_rate": float(np.exp(glm["beta"][0])),
    "market": market.astype(float).reset_index(names="scenario").to_dict("records"),
    "mix": mix.reset_index(names="segment").to_dict("records"),
    "spiral": spiral.reset_index().to_dict("records"),
    "examples": examples,
    "calculator": {
        "intercept": float(glm["beta"][0] - 40 * b["age"] + 1600 * b["age2"] - 30 * b["bmi"]),
        "age": float(b["age"] - 80 * b["age2"]),
        "age2": float(b["age2"]),
        "bmi": float(b["bmi"]),
        "children": float(b["children"]),
        "smoker": float(b["smoker"]),
        "smoker_obese": float(b["smoker_obese"]),
        "gym": float(b["gym"]),
    },
    "loading": LOADING,
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ds12_insurance.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | statsmodels {version('statsmodels')} | ran in {time.time() - T0:.0f} s"
)
