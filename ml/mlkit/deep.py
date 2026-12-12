"""Neural networks from the inside, written out so that every step can be read.

The first half uses only NumPy: a neuron, a hidden layer, the activation functions, the chain rule that turns an
error into a correction for every weight (backpropagation), and the three classic ways of applying that correction
(SGD with momentum, RMSProp, Adam). The tests of the notebook check each of them against PyTorch.
The second half builds deep stacks in PyTorch to watch a signal, and its gradient, travel through many layers.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------------------------------- activations
relu = lambda z: np.maximum(z, 0)  # noqa: E731
sigmoid = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
tanh = np.tanh
ACTIVATION = {  # name -> (function, its slope written in terms of the input z)
    "ReLU": (relu, lambda z: (z > 0).astype(float)),
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (tanh, lambda z: 1 - np.tanh(z) ** 2),
}


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Turn any row of scores into positive numbers that add up to 1. A high temperature flattens them, a low one sharpens them."""
    z = np.asarray(scores, dtype=float) / temperature
    z = z - z.max(axis=-1, keepdims=True)  # subtracting the largest score changes nothing and avoids overflow
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def neuron(x: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """One neuron: a weighted sum of its inputs plus a bias, squeezed between 0 and 1."""
    return sigmoid(x @ weights + bias)


# ----------------------------------------------------------------------------------------------- initial weights
def initial(fan_in: int, fan_out: int, how: str, rng: np.random.Generator) -> np.ndarray:
    """Starting weights of a layer with `fan_in` inputs and `fan_out` outputs."""
    if how == "zeros":
        return np.zeros((fan_in, fan_out))
    if how == "too small":
        return rng.normal(0, 0.01, (fan_in, fan_out))
    if how == "too large":
        return rng.normal(0, 1.0, (fan_in, fan_out))
    if how == "Xavier":  # keeps the spread of the signal for tanh and sigmoid: variance 2 / (inputs + outputs)
        return rng.normal(0, np.sqrt(2 / (fan_in + fan_out)), (fan_in, fan_out))
    if how == "He":  # the same idea for ReLU, which silences half of its inputs: variance 2 / inputs
        return rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out))
    raise ValueError(how)


def spread_by_layer(depth: int, width: int, activation: str, how: str, seed: int = 0, rows: int = 400) -> np.ndarray:
    """Push random inputs through `depth` layers and return the standard deviation of the signal after each."""
    rng = np.random.default_rng(seed)
    act = ACTIVATION[activation][0]
    h, out = rng.normal(0, 1, (rows, width)), []
    for _ in range(depth):
        h = act(h @ initial(width, width, how, rng))
        out.append(float(h.std()))
    return np.array(out)


# --------------------------------------------------------------------------------------- a network small enough to read
class TinyNet:
    """Inputs -> one hidden layer -> one score per class -> softmax. Forward, loss and backward are written by hand."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, activation: str = "ReLU", init: str = "He", seed: int = 0):
        rng = np.random.default_rng(seed)
        self.activation = activation
        self.p = {"W1": initial(n_in, n_hidden, init, rng), "b1": np.zeros(n_hidden), "W2": initial(n_hidden, n_out, "Xavier" if init != "zeros" else "zeros", rng), "b2": np.zeros(n_out)}

    def forward(self, x: np.ndarray) -> np.ndarray:
        f = ACTIVATION[self.activation][0]
        self.z1 = x @ self.p["W1"] + self.p["b1"]  # every hidden neuron: weighted sum plus bias
        self.h = f(self.z1)  # ... then its activation
        self.probs = softmax(self.h @ self.p["W2"] + self.p["b2"])
        return self.probs

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        """Cross-entropy: minus the log of the probability given to the right class, averaged."""
        probs = self.forward(x)
        return float(-np.log(probs[np.arange(len(y)), y] + 1e-12).mean())

    def backward(self, x: np.ndarray, y: np.ndarray) -> dict:
        """Backpropagation: the chain rule, applied from the loss back to the first layer."""
        slope = ACTIVATION[self.activation][1]
        n = len(y)
        d_scores = self.forward(x).copy()
        d_scores[np.arange(n), y] -= 1  # softmax + cross-entropy: (probability - 1) for the right class, probability for the others
        d_scores /= n
        d_h = d_scores @ self.p["W2"].T  # how the loss changes with each hidden output
        d_z1 = d_h * slope(self.z1)  # ... and with each hidden sum: multiplied by the slope of the activation
        return {"W2": self.h.T @ d_scores, "b2": d_scores.sum(0), "W1": x.T @ d_z1, "b1": d_z1.sum(0)}

    def numeric_gradient(self, x: np.ndarray, y: np.ndarray, name: str, eps: float = 1e-5, sample: int = 30, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """The slow, undeniable way: nudge one weight, measure the loss again. Returns (positions checked, slopes)."""
        w = self.p[name]
        flat = np.random.default_rng(seed).choice(w.size, size=min(sample, w.size), replace=False)
        out = []
        for k in flat:
            idx = np.unravel_index(k, w.shape)
            keep = w[idx]
            w[idx] = keep + eps
            up = self.loss(x, y)
            w[idx] = keep - eps
            down = self.loss(x, y)
            w[idx] = keep
            out.append((up - down) / (2 * eps))
        return flat, np.array(out)

    def fit(self, x: np.ndarray, y: np.ndarray, optimiser, epochs: int = 30, batch: int = 64, seed: int = 0) -> list[float]:
        rng, history = np.random.default_rng(seed), []
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for i in range(0, len(x), batch):
                idx = order[i : i + batch]
                optimiser.step(self.p, self.backward(x[idx], y[idx]))
            history.append(self.loss(x, y))
        return history

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x).argmax(1)


# -------------------------------------------------------------------------------------- three ways to take a step
class SGD:
    """Gradient descent with momentum: keep a running sum of past gradients (velocity) and move along it."""

    def __init__(self, lr: float, momentum: float = 0.0):
        self.lr, self.momentum, self.v = lr, momentum, {}

    def step(self, params: dict, grads: dict) -> None:
        for k, g in grads.items():
            self.v[k] = self.momentum * self.v.get(k, 0.0) + g
            params[k] -= self.lr * self.v[k]


class RMSProp:
    """Divide each weight's step by the recent size of its own gradient, so steep and flat directions move alike."""

    def __init__(self, lr: float, decay: float = 0.9, eps: float = 1e-8):
        self.lr, self.decay, self.eps, self.s = lr, decay, eps, {}

    def step(self, params: dict, grads: dict) -> None:
        for k, g in grads.items():
            self.s[k] = self.decay * self.s.get(k, 0.0) + (1 - self.decay) * g**2
            params[k] -= self.lr * g / (np.sqrt(self.s[k]) + self.eps)


class Adam:
    """Momentum and RMSProp together, with a correction for the first steps, when both running averages start at zero."""

    def __init__(self, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.b1, self.b2, self.eps, self.m, self.s, self.t = lr, beta1, beta2, eps, {}, {}, 0

    def step(self, params: dict, grads: dict) -> None:
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m.get(k, 0.0) + (1 - self.b1) * g
            self.s[k] = self.b2 * self.s.get(k, 0.0) + (1 - self.b2) * g**2
            m_hat, s_hat = self.m[k] / (1 - self.b1**self.t), self.s[k] / (1 - self.b2**self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(s_hat) + self.eps)


STEEP = 100.0  # how many times steeper the valley is across than along


def valley(w: np.ndarray) -> tuple[float, np.ndarray]:
    """A loss shaped like a long narrow valley (steep across, almost flat along): the classic trap for plain gradient descent."""
    x, y = w
    return float(0.5 * (x**2 + STEEP * y**2)), np.array([x, STEEP * y])


def descend(optimiser, start=(-4.0, 1.5), steps: int = 60) -> np.ndarray:
    """Follow an optimiser down the valley; returns the path, one row per step."""
    params = {"w": np.array(start, dtype=float)}
    path = [params["w"].copy()]
    for _ in range(steps):
        optimiser.step(params, {"w": valley(params["w"])[1]})
        path.append(params["w"].copy())
    return np.array(path)


# ------------------------------------------------------------------------------------- deep stacks, in PyTorch
def mlp(sizes: list[int], activation: str = "ReLU", norm: bool = False, dropout: float = 0.0, init: str = "default", seed: int = 0) -> nn.Sequential:
    """A stack of fully connected layers: sizes[0] inputs, sizes[-1] outputs, the rest hidden."""
    torch.manual_seed(seed)
    act = {"ReLU": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}[activation]
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        lin = nn.Linear(a, b)
        if init != "default":
            std = {"zeros": 0.0, "too small": 0.01, "too large": 2.0 * np.sqrt(2 / a), "Xavier": np.sqrt(2 / (a + b)), "He": np.sqrt(2 / a)}[init]
            nn.init.normal_(lin.weight, 0, std) if std > 0 else nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < len(sizes) - 2:
            if norm:
                layers.append(nn.BatchNorm1d(b))
            layers.append(act())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def gradient_by_layer(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """Mean absolute gradient of the weights of every linear layer, first layer first, for one batch."""
    model.train()
    model.zero_grad()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    return np.array([float(m.weight.grad.abs().mean()) for m in model if isinstance(m, nn.Linear)])
