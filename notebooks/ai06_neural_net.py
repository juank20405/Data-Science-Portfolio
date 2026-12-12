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
# # A neural network from scratch: backpropagation that is proven right, and what training really does
#
# **Question.** Deep learning libraries hide how a network learns. What is happening inside one training
# step, how do you know a hand-written implementation is correct, and which of the usual knobs (optimiser,
# learning rate, initialisation, size, regularisation) actually matter?
#
# **Why the obvious analysis fails.**
#
# - **"The loss goes down, so backpropagation works."** With a one-character bug planted in the backward pass,
#   the loss still falls in more than half of the epochs and nothing crashes. The network simply "learns
#   slowly", which reads as a tuning problem and not as a bug.
# - **"It reaches the same accuracy as scikit-learn."** Two networks can agree on accuracy and differ in every
#   weight. Agreement has to be checked where it is exact: gradients against finite differences, and the
#   forward pass against a reference given identical weights.
# - **"99% accurate, so the probabilities can be trusted."** Accuracy says nothing about whether "90% sure" is
#   right nine times in ten, or about points unlike anything in the training data.
#
# **Approach.**
#
# 1. A three-class spiral problem that no linear model can solve.
# 2. A multilayer perceptron in NumPy: forward pass, softmax cross-entropy, reverse-mode gradients by hand.
# 3. Verification: central-difference gradient checks on every parameter, a planted bug that the check catches
#    and the loss curve does not, and exact agreement with scikit-learn's forward pass.
# 4. Three optimisers written out (SGD, momentum, Adam) across three orders of magnitude of learning rate.
# 5. Initialisation: what happens to signals and gradients through eight layers.
# 6. Capacity and weight decay: where the network starts memorising noise.
# 7. Can the probabilities be trusted? Calibration, temperature scaling, ensembles, and far-away inputs.
#
# All data is simulated. Nothing here comes from an employer or a client.

# %% tags=["setup"]
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import ipytest
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import optimize
from scipy.special import logsumexp
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

try:  # house chart style; the notebook runs without it
    import nbstyle

    nbstyle.use()
except ImportError:
    pass

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ipytest.autoconfig()
pd.set_option("display.float_format", "{:,.4f}".format, "display.width", 170)
INK = plt.rcParams["text.color"]
T0 = time.time()

# %% [markdown]
# ## 1 · The problem
#
# Three classes wound around each other as spiral arms, with enough noise that the arms overlap: no model can
# be perfect here, and a flexible one can memorise the overlap. A straight line separates nothing. The data is
# split into 900 training points, 450 for validation (used to choose settings) and 900 for the final test.


# %%
def spirals(
    n_per_class: int, seed: int, noise: float = 0.55, radial: float = 0.03, classes: int = 3, turns: float = 1.1
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    r = np.tile(np.linspace(0.08, 1.0, n_per_class), classes)
    y = np.repeat(np.arange(classes), n_per_class)
    theta = 2 * np.pi * y / classes + turns * 2 * np.pi * r + rng.normal(0, noise, len(r))
    r = r + rng.normal(0, radial, len(r))
    return np.column_stack([r * np.cos(theta), r * np.sin(theta)]), y


Xtr, ytr = spirals(300, seed=1)
Xva, yva = spirals(150, seed=2)
Xte, yte = spirals(300, seed=3)
linear = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
print(
    f"train {len(Xtr)}, validation {len(Xva)}, test {len(Xte)} | logistic regression on the raw coordinates: {linear.score(Xte, yte):.1%} test accuracy (chance is 33.3%)"
)

# %% [markdown]
# ## 2 · The network, written out
#
# A layer computes $z_\ell = a_{\ell-1} W_\ell + b_\ell$ and $a_\ell = \phi(z_\ell)$, with $a_0 = x$. The last layer
# has no activation; its outputs are turned into probabilities by the softmax, and the loss is the mean
# cross-entropy plus an optional weight penalty:
#
# $$p_{ik} = \frac{e^{z_{ik}}}{\sum_j e^{z_{ij}}}, \qquad
#   \mathcal L = -\frac{1}{n} \sum_i \log p_{i, y_i} + \frac{\lambda}{2} \sum_\ell \lVert W_\ell \rVert^2$$
#
# **Backpropagation** is the chain rule applied from the loss backwards. The gradient with respect to the last
# layer's outputs has a closed form, $\delta_L = (p - \text{onehot}(y)) / n$, and each earlier layer receives
#
# $$\frac{\partial \mathcal L}{\partial W_\ell} = a_{\ell-1}^\top \delta_\ell + \lambda W_\ell, \qquad
#   \frac{\partial \mathcal L}{\partial b_\ell} = \sum_i \delta_{\ell, i}, \qquad
#   \delta_{\ell-1} = \big(\delta_\ell W_\ell^\top\big) \odot \phi'(z_{\ell-1})$$
#
# The whole network is these three lines in a loop. Parameters are kept as a flat list
# `[W1, b1, W2, b2, ...]` so that optimisers can treat them uniformly.

# %%
ACTIVATIONS = {
    "relu": (lambda z: np.maximum(z, 0), lambda z: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
}
INIT_SCALE = {
    "he": lambda fan_in: np.sqrt(2 / fan_in),
    "xavier": lambda fan_in: np.sqrt(1 / fan_in),
    "small": lambda fan_in: 0.01,
    "large": lambda fan_in: 1.0,
}


def init_params(sizes: list[int], seed: int, scheme: str = "he") -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        params += [rng.normal(0, INIT_SCALE[scheme](fan_in), (fan_in, fan_out)), np.zeros(fan_out)]
    return params


def forward(
    params: list[np.ndarray], X: np.ndarray, act: str = "relu"
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Returns the logits, the inputs to every layer (a_0 .. a_{L-1}) and the pre-activations z_1 .. z_L."""
    phi, a, inputs, pre = ACTIVATIONS[act][0], X, [], []
    for i in range(0, len(params), 2):
        inputs.append(a)
        z = a @ params[i] + params[i + 1]
        pre.append(z)
        a = phi(z) if i + 2 < len(params) else z
    return a, inputs, pre


def log_softmax(z: np.ndarray) -> np.ndarray:
    return z - logsumexp(z, axis=1, keepdims=True)


def loss_and_grads(
    params: list[np.ndarray], X: np.ndarray, y: np.ndarray, act: str = "relu", l2: float = 0.0, bug: bool = False
) -> tuple[float, list[np.ndarray]]:
    """Mean cross-entropy (+ L2 penalty) and its gradient with respect to every parameter.

    `bug=True` evaluates the activation's derivative at the layer's output instead of its input, a one-character
    slip in real code, to show what a slightly wrong gradient does."""
    logits, inputs, pre = forward(params, X, act)
    logp = log_softmax(logits)
    n = len(y)
    loss = -logp[np.arange(n), y].mean() + 0.5 * l2 * sum((W**2).sum() for W in params[0::2])
    delta = np.exp(logp)
    delta[np.arange(n), y] -= 1
    delta /= n
    grads = [None] * len(params)
    for layer in reversed(range(len(params) // 2)):
        W = params[2 * layer]
        grads[2 * layer], grads[2 * layer + 1] = inputs[layer].T @ delta + l2 * W, delta.sum(axis=0)
        if layer:
            delta = delta @ W.T
            delta = delta * ACTIVATIONS[act][1](inputs[layer] if bug else pre[layer - 1])
    return float(loss), grads


def predict_proba(params: list[np.ndarray], X: np.ndarray, act: str = "relu", temperature: float = 1.0) -> np.ndarray:
    return np.exp(log_softmax(forward(params, X, act)[0] / temperature))


def accuracy(params: list[np.ndarray], X: np.ndarray, y: np.ndarray, act: str = "relu") -> float:
    return float((forward(params, X, act)[0].argmax(axis=1) == y).mean())


SIZES = [2, 64, 64, 3]
start = init_params(SIZES, seed=0)
print(
    f"{sum(p.size for p in start):,} parameters | loss at initialisation {loss_and_grads(start, Xtr, ytr)[0]:.3f} (ln 3 = {np.log(3):.3f} would be a network that knows nothing)"
)

# %% [markdown]
# ## 3 · Is it right? Three kinds of evidence
#
# **Why.** A network with a wrong gradient is the most common silent bug in machine learning code: it usually
# still trains, just worse, and nothing crashes.
#
# **Gradient check.** Each partial derivative is compared with a central difference,
# $\big(\mathcal L(\theta + \epsilon e_j) - \mathcal L(\theta - \epsilon e_j)\big) / 2\epsilon$, which has error
# $O(\epsilon^2)$. In double precision with $\epsilon = 10^{-5}$, a correct implementation agrees to a relative
# error of about $10^{-8}$; a wrong one is off by a visible fraction. This is done for every one of the
# parameters of a small network, with both activations and with the weight penalty switched on.
#
# **A planted bug.** The same code with $\phi'$ evaluated at the layer's output $a$ instead of its input $z$:
# `dphi(a)` for `dphi(z)`, one character. For ReLU the two are identical, so the bug is invisible there; for
# tanh they differ. Both versions are then trained.
#
# **A reference.** scikit-learn's network given *our* weights must return *our* probabilities, to machine precision.


# %%
def numerical_grads(
    params: list[np.ndarray], X: np.ndarray, y: np.ndarray, act: str, l2: float, eps: float = 1e-5
) -> list[np.ndarray]:
    out = []
    for p in params:
        g = np.zeros_like(p)
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + eps
            up = loss_and_grads(params, X, y, act, l2)[0]
            p[idx] = old - eps
            down = loss_and_grads(params, X, y, act, l2)[0]
            p[idx] = old
            g[idx] = (up - down) / (2 * eps)
        out.append(g)
    return out


def gradient_check(act: str, l2: float, bug: bool, seed: int = 0) -> dict:
    """Largest relative error between analytic and numerical gradients over all parameters of a 2-7-6-3 network."""
    rng = np.random.default_rng(seed)
    params = init_params([2, 7, 6, 3], seed, "xavier")
    for p in params[1::2]:
        p += rng.normal(0, 0.1, p.shape)  # non-zero biases, so that their gradients are tested too
    X, y = Xtr[::30], ytr[::30]
    analytic = np.concatenate([g.ravel() for g in loss_and_grads(params, X, y, act, l2, bug)[1]])
    numeric = np.concatenate([g.ravel() for g in numerical_grads(params, X, y, act, l2)])
    rel = np.abs(analytic - numeric) / np.maximum(np.abs(analytic) + np.abs(numeric), 1e-12)
    cosine = analytic @ numeric / (np.linalg.norm(analytic) * np.linalg.norm(numeric))
    return {"activation": act, "weight penalty": l2, "backward pass": "bug: derivative taken at the output" if bug else "correct", "parameters checked": len(analytic),
            "largest relative error": rel.max(), "cosine with the true gradient": cosine}  # fmt: skip


checks = pd.DataFrame(
    [
        gradient_check("relu", 0.0, False),
        gradient_check("tanh", 0.0, False),
        gradient_check("relu", 0.01, False),
        gradient_check("tanh", 0.0, True),
        gradient_check("relu", 0.0, True),
    ]
)
checks.assign(**{"largest relative error": checks["largest relative error"].map("{:.1e}".format)})

# %%

# %% [markdown]
# > **Insight.** For the correct implementation the largest disagreement with finite differences, over all 90
# > parameters and three configurations, is of the order of one part in a billion. scikit-learn's forward pass
# > given the same weights agrees to sixteen decimal places.
# >
# > The planted bug shows why this check has to be run for every activation. With ReLU the slip changes
# > nothing: the derivative is the same whether it is taken at the layer's input or its output, and the error
# > is exactly zero. With tanh the largest relative error is 1.0. And yet the buggy gradient has a cosine of
# > 0.997 with the true one. By eye, or by any loose comparison, it is "about right".

# %% [markdown]
# ## 4 · Optimisers, written out
#
# **Why.** The gradient says which way is downhill for one mini-batch. What to do with it is a separate
# decision, and it changes the result by more than the architecture does.
#
# | Optimiser | Update for parameter $\theta$ with mini-batch gradient $g$ |
# |---|---|
# | SGD | $\theta \leftarrow \theta - \eta\, g$ |
# | Momentum | $v \leftarrow \mu v + g$, then $\theta \leftarrow \theta - \eta\, v$ |
# | Adam | $m \leftarrow \beta_1 m + (1 - \beta_1) g$, $\;s \leftarrow \beta_2 s + (1 - \beta_2) g^2$, then $\theta \leftarrow \theta - \eta\, \dfrac{m / (1 - \beta_1^t)}{\sqrt{s / (1 - \beta_2^t)} + \varepsilon}$ |
#
# Momentum averages gradients over time, which cancels the noise between mini-batches. Adam also divides each
# parameter's step by the recent size of its gradient, so every parameter moves at a similar pace. Each
# optimiser is run at seven learning rates from 0.001 to 1, with the same initial weights and the same batches.


# %%
def optimiser_step(
    params: list[np.ndarray],
    grads: list[np.ndarray],
    state: dict,
    name: str,
    lr: float,
    mu: float = 0.9,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    """One in-place update. `state` carries the optimiser's memory between calls."""
    state["t"] = state.get("t", 0) + 1
    for j, (p, g) in enumerate(zip(params, grads)):
        if name == "sgd":
            p -= lr * g
        elif name == "momentum":
            v = state[("v", j)] = mu * state.get(("v", j), 0.0) + g
            p -= lr * v
        elif name == "adam":
            m = state[("m", j)] = b1 * state.get(("m", j), 0.0) + (1 - b1) * g
            s = state[("s", j)] = b2 * state.get(("s", j), 0.0) + (1 - b2) * g**2
            p -= lr * (m / (1 - b1 ** state["t"])) / (np.sqrt(s / (1 - b2 ** state["t"])) + eps)
        else:
            raise ValueError(name)


def train(sizes: list[int], opt: str = "adam", lr: float = 0.01, epochs: int = 120, batch: int = 64, l2: float = 0.0, act: str = "relu", scheme: str = "he", seed: int = 0,
          X: np.ndarray | None = None, y: np.ndarray | None = None, snapshots: tuple[int, ...] = (), bug: bool = False) -> dict:  # fmt: skip
    """Mini-batch training. Returns the parameters, per-epoch train and validation loss, and optional snapshots of the weights."""
    X, y = (Xtr, ytr) if X is None else (X, y)
    params, state, rng = init_params(sizes, seed, scheme), {}, np.random.default_rng(seed + 1)
    history, kept = [], {}
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            rows = order[i : i + batch]
            optimiser_step(params, loss_and_grads(params, X[rows], y[rows], act, l2, bug)[1], state, opt, lr)
        tr, va = loss_and_grads(params, X, y, act)[0], loss_and_grads(params, Xva, yva, act)[0]
        history.append((tr, va))
        if epoch in snapshots:
            kept[epoch] = [p.copy() for p in params]
        if not np.isfinite(tr):
            break
    return {"params": params, "train_loss": [h[0] for h in history], "val_loss": [h[1] for h in history], "snapshots": kept}


# %% [markdown]
# **Back to the planted bug of section 3**, now that there is a training loop to run it with.

# %%
BUG_NET = [2, 32, 32, 32, 3]
run_good, run_bad = train(BUG_NET, "adam", 0.01, epochs=150, act="tanh", scheme="xavier", seed=5), train(
    BUG_NET, "adam", 0.01, epochs=150, act="tanh", scheme="xavier", seed=5, bug=True
)
planted = pd.DataFrame({name: {"training loss at epoch 1": r["train_loss"][0], "training loss at epoch 150": r["train_loss"][-1], "epochs in which the loss fell": np.mean(np.diff(r["train_loss"]) < 0),
                               "validation loss at epoch 150": r["val_loss"][-1], "test accuracy": accuracy(r["params"], Xte, yte, "tanh")}
                        for name, r in (("correct gradient", run_good), ("planted bug", run_bad))}).T  # fmt: skip
reference = MLPClassifier(hidden_layer_sizes=(64, 64), activation="relu", max_iter=1, random_state=0).fit(Xtr, ytr)
reference.coefs_, reference.intercepts_ = [p.copy() for p in start[0::2]], [p.copy() for p in start[1::2]]
forward_gap = float(np.abs(reference.predict_proba(Xte) - predict_proba(start, Xte)).max())
print(
    f"largest difference between scikit-learn's probabilities and ours, same weights, {len(Xte)} points: {forward_gap:.1e}"
)
planted

# %% [markdown]
# > **Insight.** Trained with the bug, the loss goes from 1.085 to 1.067 and falls in 56% of epochs, the same
# > share as the correct network. Test accuracy is 39% against 89%. A gradient that was 99.7% aligned at the
# > start is useless by the end, because the error grows as the units saturate.
# >
# > What makes this bug expensive is how it looks. Nothing fails. The curve wobbles downwards. The natural
# > response is to try another learning rate, another optimiser, a deeper network.
# >
# > **Decision.** Every hand-written layer or loss gets a finite-difference gradient check in its unit tests,
# > run on every activation it supports. It takes less than a second.

# %%
RATES = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
sweep = pd.DataFrame(
    {
        opt: {
            lr: (lambda r: r["val_loss"][-1] if np.isfinite(r["val_loss"][-1]) else np.inf)(
                train(SIZES, opt, lr, epochs=60)
            )
            for lr in RATES
        }
        for opt in ("sgd", "momentum", "adam")
    }
)
sweep.index.name = "learning rate"
best_lr = sweep.idxmin()
runs = {opt: train(SIZES, opt, float(best_lr[opt]), epochs=120) for opt in sweep.columns}
optimisers = pd.DataFrame({opt: {"best learning rate": best_lr[opt], "validation loss after 60 epochs": sweep[opt].min(), "learning rates within 0.05 of its best loss": int((sweep[opt] <= sweep[opt].min() + 0.05).sum()),
                                 "epochs to reach validation loss 0.45": next((e + 1 for e, v in enumerate(runs[opt]["val_loss"]) if v < 0.45), np.nan),
                                 "test accuracy after 120 epochs": accuracy(runs[opt]["params"], Xte, yte)} for opt in sweep.columns}).T  # fmt: skip
display(sweep.T, optimisers)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
for j, opt in enumerate(sweep.columns):
    ax1.plot(RATES, np.minimum(sweep[opt], 1.5), marker="o", color=f"C{j}", label=opt)
    ax2.plot(np.arange(1, 121), runs[opt]["val_loss"], color=f"C{j}", label=f"{opt}, lr {best_lr[opt]:g}")
ax1.set(
    xscale="log",
    xlabel="learning rate",
    ylabel="validation loss after 60 epochs (capped at 1.5)",
    title="Sensitivity to the learning rate",
)
ax1.axhline(np.log(3), color=INK, lw=0.8, ls=":")
ax2.set(xlabel="epoch", ylabel="validation loss", title="Each optimiser at its best learning rate", yscale="log")
ax1.legend(frameon=False, fontsize=8)
ax2.legend(frameon=False, fontsize=8)
fig.tight_layout()

# %% [markdown]
# > **Insight.** After 60 epochs each at its best learning rate, Adam reaches a validation loss of 0.31,
# > momentum 0.39 and plain SGD 0.46. The best learning rates are a factor of ten apart at each step: 0.003,
# > 0.03 and 0.3. A learning rate copied from one optimiser to another is wrong by an order of magnitude.
# >
# > The left-hand chart matters more than the ranking. SGD has one usable setting in seven. Adam is below 0.46
# > at four of them. Most of Adam's reputation is this: not a better final answer, a wider target.
# >
# > Every optimiser fails at a learning rate ten times its best, and the failure is not graceful. The dotted
# > line is ln 3, a network that has learned nothing; several runs end above it.

# %% [markdown]
# ## 5 · Initialisation: eight layers deep
#
# **Why.** Before the first update, the starting weights decide whether a signal survives the trip forward and
# whether a gradient survives the trip back. With weights drawn at scale $\sigma$ and a layer of width $n$, the
# variance of the activations is multiplied by roughly $n \sigma^2 \cdot c_\phi$ at every layer, where
# $c_\phi = \tfrac12$ for ReLU. Setting that product to one gives He initialisation, $\sigma^2 = 2 / n$. Anything
# else compounds: eight layers of "slightly too small" is a signal a hundred million times weaker.

# %%
DEEP = [2] + [64] * 8 + [3]
init_rows = {}
for scheme in ("small", "xavier", "he", "large"):
    params = init_params(DEEP, 0, scheme)
    _, inputs, _ = forward(params, Xtr)
    _, grads = loss_and_grads(params, Xtr, ytr)
    result = train(DEEP, "adam", 0.003, epochs=40, scheme=scheme)
    init_rows[scheme] = {"weight scale": INIT_SCALE[scheme](64), "activation sd, layer 1": inputs[1].std(), "activation sd, layer 8": inputs[8].std(),
                         "gradient norm, first layer": np.linalg.norm(grads[0]), "gradient norm, last layer": np.linalg.norm(grads[-2]), "loss at start": loss_and_grads(params, Xtr, ytr)[0],
                         "validation loss after 40 epochs": result["val_loss"][-1], "test accuracy": accuracy(result["params"], Xte, yte)}  # fmt: skip
initialisation = pd.DataFrame(init_rows).T
initialisation

# %% [markdown]
# > **Insight.** With weights at scale 0.01 the signal has vanished by the eighth layer and so has the gradient:
# > the network starts at a loss of exactly ln 3 and is still there 40 epochs later, at chance. With weights at
# > scale 1 the activations reach the tens of thousands and the starting loss is over 500,000. He
# > initialisation keeps the activation spread near 0.4 through all eight layers and trains to 89%.
# >
# > Xavier initialisation, derived for tanh, lets the ReLU signal shrink by a factor of ten and still trains
# > here (88%). It would not at 30 layers. The rule is not "use He"; it is "match the initialisation to the
# > activation", and check the activation statistics by layer before blaming the optimiser.

# %% [markdown]
# ## 6 · Capacity and weight decay
#
# **Why.** A larger network can fit anything, including the noise. Two questions: how large is large enough,
# and what does the weight penalty $\lambda$ buy? To make memorising visible, this section trains on a quarter
# of the training data (225 points) for 300 epochs. Validation and test data are unchanged.

# %%
Xsm, ysm = Xtr[::4], ytr[::4]  # 225 training points: small enough to memorise
WIDTHS, DECAYS = [2, 4, 8, 16, 32, 64, 128], [0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def fit_row(sizes: list[int], l2: float = 0.0) -> dict:
    r = train(sizes, "adam", 0.01, epochs=300, batch=32, l2=l2, X=Xsm, y=ysm)
    return {"parameters": sum(p.size for p in r["params"]), "train loss": r["train_loss"][-1], "validation loss": r["val_loss"][-1], "best validation loss during training": min(r["val_loss"]),
            "epoch of best validation loss": int(np.argmin(r["val_loss"])) + 1, "train accuracy": accuracy(r["params"], Xsm, ysm), "test accuracy": accuracy(r["params"], Xte, yte)}  # fmt: skip


capacity = pd.DataFrame([{"width": w} | fit_row([2, w, w, 3]) for w in WIDTHS]).set_index("width")
decay = (
    pd.DataFrame([{"weight decay": d} | fit_row([2, 128, 128, 3], d) for d in DECAYS])
    .set_index("weight decay")
    .drop(columns="parameters")
)
display(capacity, decay)

# %% [markdown]
# > **Insight.** With 225 training points, accuracy stops improving at a width of 16: every larger network
# > scores 85% to 87% on the test set. Judged by accuracy, size is harmless.
# >
# > Judged by loss, it is not. Each of those networks reaches its best validation loss within the first 100
# > epochs (width 32: 0.55 at epoch 30) and then roughly doubles it (1.19 at epoch 300) while the training loss
# > keeps falling towards zero. The network is not getting more answers wrong. It is becoming more certain
# > about the ones it gets wrong, which is exactly what section 7 measures.
# >
# > A weight penalty of 0.001 holds the validation loss at 0.47 for the full 300 epochs and keeps accuracy at
# > 87%. Ten times more and the network underfits (75%); at 0.03 it collapses to chance, because the penalty
# > outweighs the data.

# %% [markdown]
# ## 7 · Can the probabilities be trusted?
#
# **Why.** A classifier in production is used through its probabilities: to rank, to set thresholds, to decide
# when to hand over to a person. Three checks.
#
# - **Calibration.** Among predictions made with confidence $c$, a share $c$ should be right. The expected
#   calibration error is the average gap, $\text{ECE} = \sum_b \frac{n_b}{n} \lvert \text{acc}_b - \text{conf}_b \rvert$.
# - **Temperature scaling.** Divide the logits by one number $T$, chosen on validation data to minimise the
#   log-loss. It cannot change which class wins, only how sure the network claims to be.
# - **Far from the data.** A ReLU network is piecewise linear, so far away its logits grow without bound and the
#   softmax approaches certainty. An ensemble of networks that disagree there is one of the few cheap defences.


# %%
def ece(proba: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, right = proba.max(axis=1), proba.argmax(axis=1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(
        sum(
            (which == b).mean() * abs(right[which == b].mean() - conf[which == b].mean())
            for b in range(bins)
            if (which == b).any()
        )
    )


def nll(proba: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.maximum(proba[np.arange(len(y)), y], 1e-300)).mean())


def fit_temperature(params: list[np.ndarray], X: np.ndarray, y: np.ndarray) -> float:
    logits = forward(params, X)[0]
    return float(
        optimize.minimize_scalar(
            lambda t: -log_softmax(logits / t)[np.arange(len(y)), y].mean(), bounds=(0.05, 20), method="bounded"
        ).x
    )


members = [train([2, 128, 128, 3], "adam", 0.01, epochs=160, seed=s)["params"] for s in range(5)]
single = members[0]
T = fit_temperature(single, Xva, yva)
ensemble_proba = lambda X: np.mean([predict_proba(m, X) for m in members], axis=0)
far = np.column_stack(
    [
        3.0 * np.cos(np.linspace(0, 2 * np.pi, 600, endpoint=False)),
        3.0 * np.sin(np.linspace(0, 2 * np.pi, 600, endpoint=False)),
    ]
)  # a circle three times the radius of the data
trust = pd.DataFrame({name: {"test accuracy": (p(Xte).argmax(axis=1) == yte).mean(), "test log-loss": nll(p(Xte), yte), "calibration error (ECE)": ece(p(Xte), yte),
                             "mean confidence on test": p(Xte).max(axis=1).mean(), "mean confidence far from the data": p(far).max(axis=1).mean(),
                             "far points given over 99%": (p(far).max(axis=1) > 0.99).mean()}
                      for name, p in (("one network", lambda X: predict_proba(single, X)), ("one network, temperature-scaled", lambda X: predict_proba(single, X, temperature=T)), ("ensemble of five", ensemble_proba))}).T  # fmt: skip
disagree = np.mean([predict_proba(m, far).argmax(axis=1) for m in members] != ensemble_proba(far).argmax(axis=1), axis=0)
baselines = pd.Series({"logistic regression": linear.score(Xte, yte), "k nearest neighbours (k = 15)": KNeighborsClassifier(15).fit(Xtr, ytr).score(Xte, yte),
                       "random forest (300 trees)": RandomForestClassifier(300, random_state=0).fit(Xtr, ytr).score(Xte, yte),
                       "scikit-learn MLP, same architecture": MLPClassifier((128, 128), max_iter=160, random_state=0).fit(Xtr, ytr).score(Xte, yte),
                       "this notebook's network": accuracy(single, Xte, yte), "this notebook's ensemble of five": (ensemble_proba(Xte).argmax(axis=1) == yte).mean()}, name="test accuracy")  # fmt: skip
print(
    f"fitted temperature {T:.2f} | far from the data, the five networks disagree on the class for {np.mean(disagree > 0):.0%} of points"
)
display(trust, baselines.to_frame().T)

# %%
grid = np.linspace(-3.2, 3.2, 161)
gx, gy = np.meshgrid(grid, grid)
G = np.column_stack([gx.ravel(), gy.ravel()])
fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharex=True, sharey=True)
for ax, (name, p) in zip(
    axes,
    (
        ("one network: class", predict_proba(single, G)),
        ("one network: confidence", predict_proba(single, G)),
        ("ensemble of five: confidence", ensemble_proba(G)),
    ),
):
    if name.endswith("class"):
        ax.contourf(
            gx, gy, p.argmax(axis=1).reshape(gx.shape), levels=[-0.5, 0.5, 1.5, 2.5], colors=["C0", "C1", "C2"], alpha=0.35
        )
        ax.scatter(Xtr[:, 0], Xtr[:, 1], c=[f"C{k}" for k in ytr], s=4)
    else:
        im = ax.contourf(gx, gy, p.max(axis=1).reshape(gx.shape), levels=np.linspace(1 / 3, 1, 9), cmap="viridis")
        ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="white", lw=1, ls=":"))
    ax.set(title=name, xticks=[], yticks=[], aspect="equal")
    ax.grid(visible=False)
fig.colorbar(im, ax=axes, shrink=0.8, label="confidence in the predicted class")
plt.show()

# %% [markdown]
# > **Insight.** The network is 90.6% accurate and claims 94.3% confidence on average: overconfident by four
# > points (ECE 0.047). One number, a temperature of 1.50 fitted on validation data, cuts the calibration error
# > to 0.016 and the log-loss from 0.29 to 0.26 without changing a single prediction. An ensemble of five gets
# > the same log-loss and slightly more accuracy (91.2%).
# >
# > Far from the data nothing helps much. On a circle three times the radius of the training data, the single
# > network is more than 99% sure about almost every point (98.5%), where the honest answer is "no idea".
# > Temperature scaling barely changes that (98.3%). The ensemble brings it to 91%, and its members disagree on
# > the class for 8% of those points, which is at least a signal.
# >
# > On accuracy the hand-written network (90.6%) is level with scikit-learn's (90.0%), and neither is far
# > ahead of k nearest neighbours (89.0%) or a random forest (88.7%).
# >
# > **Decision.**
# >
# > 1. **Use Adam near 0.003 with He initialisation as the starting point.** Those two choices moved results
# >    more than width did.
# > 2. **Stop on validation loss or use weight decay.** Accuracy will not show the overfitting.
# > 3. **Temperature-scale before any probability is used for a threshold.**
# > 4. **Do not use the confidence as an out-of-distribution alarm.** Pair the network with a check on distance
# >    to the training data, or use ensemble disagreement.
# > 5. **On a small tabular problem like this one, a network is not the default.** It earns under two points over
# >    nearest neighbours here. Writing one from scratch is for understanding the tool, which is the point of
# >    this notebook.

# %% [markdown]
# ## 8 · Tests


# %%
def test_gradients_match_finite_differences_for_every_parameter():
    correct = checks[checks["backward pass"] == "correct"]
    assert (
        len(correct) == 3
        and (correct["largest relative error"] < 1e-6).all()
        and (correct["parameters checked"] == 90).all()
    )


def test_gradient_check_catches_the_planted_bug():
    buggy = checks[checks["backward pass"] != "correct"].set_index("activation")
    assert buggy["largest relative error"]["tanh"] > 0.5 and buggy["cosine with the true gradient"]["tanh"] > 0.99
    assert (
        buggy["largest relative error"]["relu"] < 1e-6
    )  # for ReLU the slip is invisible: same derivative at input and output


def test_forward_pass_equals_scikit_learn_given_the_same_weights():
    assert forward_gap < 1e-12


def test_softmax_is_stable_and_normalised():
    z = np.array([[1000.0, 0.0, -1000.0], [1e-9, 0.0, 0.0]])
    p = np.exp(log_softmax(z))
    assert (
        np.isfinite(p).all()
        and np.allclose(p.sum(axis=1), 1)
        and p[0, 0] == pytest.approx(1)
        and np.allclose(p[1], 1 / 3, atol=1e-9)
    )


def test_loss_at_zero_weights_is_log_of_the_number_of_classes():
    zero = [np.zeros_like(p) for p in start]
    assert loss_and_grads(zero, Xtr, ytr)[0] == pytest.approx(np.log(3))


def test_optimiser_updates_match_their_formulas():
    g = [np.array([0.5, -2.0])]
    p, s = [np.zeros(2)], {}
    optimiser_step(p, g, s, "adam", lr=0.1)
    assert np.allclose(p[0], -0.1 * np.sign(g[0]), atol=1e-6)  # Adam's first step has size lr whatever the gradient
    p, s = [np.zeros(2)], {}
    for _ in range(3):
        optimiser_step(p, g, s, "momentum", lr=0.1, mu=0.5)
    assert np.allclose(p[0], -0.1 * g[0] * (1 + 1.5 + 1.75))
    p = [np.ones(2)]
    optimiser_step(p, g, {}, "sgd", lr=0.1)
    assert np.allclose(p[0], 1 - 0.1 * g[0])


def test_network_can_memorise_a_handful_of_points():
    X, y = Xtr[::75], ytr[::75]
    r = train([2, 32, 32, 3], "adam", 0.01, epochs=400, batch=len(y), X=X, y=y)
    assert r["train_loss"][-1] < 0.01 and accuracy(r["params"], X, y) == 1.0


def test_training_is_reproducible():
    a, b = train(SIZES, "adam", 0.01, epochs=3, seed=4), train(SIZES, "adam", 0.01, epochs=3, seed=4)
    assert a["val_loss"] == b["val_loss"] and all(np.array_equal(p, q) for p, q in zip(a["params"], b["params"]))


def test_weight_penalty_enters_loss_and_gradient():
    base, pen = loss_and_grads(start, Xtr, ytr, l2=0.0), loss_and_grads(start, Xtr, ytr, l2=0.1)
    assert pen[0] - base[0] == pytest.approx(0.05 * sum((W**2).sum() for W in start[0::2]))
    assert np.allclose(pen[1][0] - base[1][0], 0.1 * start[0]) and np.allclose(pen[1][1], base[1][1])


def test_calibration_error_on_known_cases():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.34, 1.0, 40_000)
    y = (rng.random(40_000) < conf).astype(int)  # class 1 is "predicted class is right"
    proba = np.column_stack([(1 - conf) / 2, conf, (1 - conf) / 2])
    assert ece(proba, np.where(y == 1, 1, 0)) < 0.01
    sure = np.column_stack([np.full(1000, 0.005), np.full(1000, 0.99), np.full(1000, 0.005)])
    assert ece(sure, np.r_[np.ones(700, int), np.zeros(300, int)]) == pytest.approx(0.29, abs=1e-9)


def test_temperature_changes_confidence_and_not_the_decision():
    scaled = predict_proba(single, Xte, temperature=T)
    assert (scaled.argmax(axis=1) == predict_proba(single, Xte).argmax(axis=1)).all() and T > 0
    assert nll(predict_proba(single, Xva, temperature=T), yva) <= nll(predict_proba(single, Xva), yva) + 1e-9


def test_planted_bug_trains_without_crashing_and_learns_almost_nothing():
    assert planted["test accuracy"]["planted bug"] < 0.5 < 0.85 < planted["test accuracy"]["correct gradient"]
    assert planted["epochs in which the loss fell"]["planted bug"] > 0.4 and np.isfinite(run_bad["train_loss"]).all()
    assert planted["training loss at epoch 150"]["planted bug"] < planted["training loss at epoch 1"]["planted bug"]


def test_optimiser_claims():
    v = optimisers["validation loss after 60 epochs"]
    assert v["adam"] < v["momentum"] < v["sgd"] and list(optimisers["best learning rate"]) == [0.3, 0.03, 0.003]
    assert (sweep["adam"] < 0.46).sum() > (sweep["sgd"] < 0.46).sum() and (sweep.loc[1.0] > 0.9).all()


def test_initialisation_claims():
    i = initialisation
    assert i["test accuracy"]["small"] == pytest.approx(1 / 3, abs=0.01) and i["loss at start"]["small"] == pytest.approx(
        np.log(3), abs=1e-3
    )
    assert (
        0.2 < i["activation sd, layer 8"]["he"] < 0.8
        and i["activation sd, layer 8"]["xavier"] < 0.1
        and i["loss at start"]["large"] > 1e4
    )
    assert i["test accuracy"]["he"] > 0.85


def test_capacity_and_weight_decay_claims():
    big = capacity.loc[16:]
    assert big["test accuracy"].max() - big["test accuracy"].min() < 0.03 and capacity["test accuracy"][4] < 0.7
    assert (
        capacity.loc[32:, "validation loss"] > 1.5 * capacity.loc[32:, "best validation loss during training"]
    ).all() and (capacity.loc[16:, "train loss"] < 0.15).all()
    assert (
        decay["validation loss"][0.001] < 0.6 * decay["validation loss"][0.0]
        and decay["test accuracy"][0.03] < 0.4
        and decay["test accuracy"][0.001] > decay["test accuracy"][0.0]
    )


def test_calibration_and_far_field_claims():
    one, scaled, ens = trust.loc["one network"], trust.loc["one network, temperature-scaled"], trust.loc["ensemble of five"]
    assert (
        T > 1.2
        and scaled["calibration error (ECE)"] < 0.6 * one["calibration error (ECE)"]
        and scaled["test log-loss"] < one["test log-loss"]
    )
    assert (
        one["mean confidence on test"] > one["test accuracy"] + 0.02
        and one["far points given over 99%"] > 0.95
        and ens["far points given over 99%"] < one["far points given over 99%"]
    )
    assert (
        baselines["logistic regression"] < 0.4
        and abs(baselines["this notebook's network"] - baselines["scikit-learn MLP, same architecture"]) < 0.03
    )


exit_code = ipytest.run("-q", "-rA", "--no-header", "-p", "no:cacheprovider", "--color=no")
assert exit_code == 0, "tests failed"

# %% [markdown]
# ## 9 · Limitations
#
# - **Two inputs, three classes, 900 points.** Everything here is small enough to plot. The mechanics (chain
#   rule, optimiser updates, initialisation scale, calibration) carry over to large networks; the numbers do not.
# - **No convolutions, attention, normalisation layers or dropout.** Each is a different forward and backward
#   rule, and each would get the same gradient check before being trusted.
# - **One seed for most comparisons.** The optimiser ranking and the capacity table come from single runs. The
#   differences that are discussed are large; a difference of one point of accuracy between two rows is not evidence.
# - **Double precision.** The gradient check works to nine digits because the arithmetic is float64. In float32, as
#   on a GPU, the same check needs a larger step and a tolerance near 1e-3.
# - **Far from the data is one circle.** Out-of-distribution inputs in real problems are not a ring around the
#   training set; they are a new product, a new sensor, a new population. The qualitative result, confident nonsense,
#   is the one that transfers.


# %% tags=["export"]
def records(frame: pd.DataFrame, key: str) -> list[dict]:
    return [
        {key: str(k)}
        | {
            c: (None if isinstance(v, float) and not np.isfinite(v) else (v if isinstance(v, str) else float(v)))
            for c, v in row.items()
        }
        for k, row in frame.iterrows()
    ]


EPOCHS_SHOWN = (1, 2, 4, 8, 16, 32, 64, 120)
film = train(SIZES, "adam", 0.003, epochs=120, snapshots=EPOCHS_SHOWN)
axis = np.linspace(-1.3, 1.3, 53)
mesh = np.column_stack([m.ravel() for m in np.meshgrid(axis, axis)])
shown = np.random.default_rng(0).choice(len(Xtr), 300, replace=False)
results = {
    "n_train": len(Xtr),
    "parameters": int(sum(p.size for p in start)),
    "checks": records(checks, "row"),
    "forward_gap": forward_gap,
    "planted": records(planted, "run"),
    "rates": RATES,
    "sweep": {opt: [None if not np.isfinite(v) else float(v) for v in sweep[opt]] for opt in sweep.columns},
    "optimisers": records(optimisers, "optimiser"),
    "curves": {opt: [round(float(v), 4) for v in runs[opt]["val_loss"]] for opt in runs},
    "initialisation": records(initialisation, "scheme"),
    "capacity": records(capacity, "width"),
    "decay": records(decay, "weight decay"),
    "temperature": T,
    "trust": records(trust, "model"),
    "far_disagree": float(np.mean(disagree > 0)),
    "baselines": {k: float(v) for k, v in baselines.items()},
    "film": {
        "axis": axis.round(3).tolist(),
        "epochs": list(EPOCHS_SHOWN),
        "maps": [
            forward(film["snapshots"][e], mesh)[0].argmax(axis=1).reshape(len(axis), len(axis)).tolist()
            for e in EPOCHS_SHOWN
        ],
        "val_loss": [float(film["val_loss"][e - 1]) for e in EPOCHS_SHOWN],
        "accuracy": [accuracy(film["snapshots"][e], Xte, yte) for e in EPOCHS_SHOWN],
        "points": {"x": Xtr[shown, 0].round(3).tolist(), "y": Xtr[shown, 1].round(3).tolist(), "c": ytr[shown].tolist()},
    },
}
Path("_out").mkdir(exist_ok=True)
Path("_out/ai06_neural_net.results.json").write_text(json.dumps(results))
print(
    f"Python {platform.python_version()} | numpy {version('numpy')} | pandas {version('pandas')} | scikit-learn {version('scikit-learn')} | scipy {version('scipy')} | ran in {time.time() - T0:.0f} s"
)
