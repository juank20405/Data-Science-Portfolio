"""Training loops and the few helpers around them: tensors, augmentation, prediction."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def tensor(images: np.ndarray, mean: float, std: float) -> torch.Tensor:
    """uint8 pictures (n, h, w) -> float tensor (n, 1, h, w), centred and scaled with numbers learned on the training pictures only."""
    return ((torch.from_numpy(images).float() / 255 - mean) / std).unsqueeze(1)


def augment(x: torch.Tensor, rng: torch.Generator, flips: bool = True, light: float = 0.0, shift: int = 0, quarter_turns: bool = False, mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    """Random changes that keep the label true: mirror the plate, dim or brighten the lamp, slide the picture a few pixels.

    `quarter_turns` is here to be shown wrong: turning a brushed plate by 90 degrees makes the brushing vertical, which the camera never sees.
    """
    n = x.shape[0]
    if flips:
        left_right = torch.rand(n, generator=rng) < 0.5
        x = torch.where(left_right[:, None, None, None], x.flip(3), x)
        up_down = torch.rand(n, generator=rng) < 0.5
        x = torch.where(up_down[:, None, None, None], x.flip(2), x)
    if quarter_turns:
        turn = torch.rand(n, generator=rng) < 0.5
        x = torch.where(turn[:, None, None, None], x.transpose(2, 3), x)
    if light > 0:  # the lamp: multiply the raw grey level, which means undoing and redoing the scaling
        factor = 1 + (torch.rand(n, 1, 1, 1, generator=rng) * 2 - 1) * light
        x = ((x * std + mean) * factor - mean) / std
    if shift > 0:
        dx, dy = (int(v) for v in torch.randint(-shift, shift + 1, (2,), generator=rng))
        x = torch.roll(x, (dy, dx), (2, 3))
    return x


def lr_at(step: int, total: int, base: float, schedule: str = "cosine", warmup: float = 0.05) -> float:
    """The learning rate at a given step, for the four calendars compared in the notebook."""
    progress = step / max(total - 1, 1)
    if schedule == "constant":
        return base
    if schedule == "step":  # divide by ten at 60% and at 85% of training
        return base * (0.1 if progress >= 0.6 else 1.0) * (0.1 if progress >= 0.85 else 1.0)
    if schedule == "cosine":
        return base * 0.5 * (1 + math.cos(math.pi * progress))
    if schedule == "warmup+cosine":
        if progress < warmup:
            return base * (0.1 + 0.9 * progress / warmup)
        return base * 0.5 * (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup)))
    raise ValueError(schedule)


def fit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 6, lr: float = 3e-3, batch: int = 64, seed: int = 0, weight: torch.Tensor | None = None, schedule: str = "cosine",
        augmenter=None, optimiser: str = "adam", watch: tuple | None = None, weight_decay: float = 0.0, params=None) -> dict:
    """Train a classifier with cross-entropy. Returns the history: loss per epoch, and accuracy on `watch` = (x, y) if given."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    params = list(model.parameters()) if params is None else list(params)
    opt = {"adam": lambda: torch.optim.Adam(params, lr=lr, weight_decay=weight_decay), "sgd": lambda: torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay),
           "plain sgd": lambda: torch.optim.SGD(params, lr=lr), "rmsprop": lambda: torch.optim.RMSprop(params, lr=lr, alpha=0.9)}[optimiser]()
    total, step, history, start = epochs * math.ceil(len(x) / batch), 0, {"loss": [], "watch": [], "lr": []}, time.time()
    for _ in range(epochs):
        model.train()
        order, running = torch.randperm(len(x), generator=rng), 0.0
        for i in range(0, len(x), batch):
            idx = order[i : i + batch]
            xb = x[idx] if augmenter is None else augmenter(x[idx], rng)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, lr, schedule)
            loss = F.cross_entropy(model(xb), y[idx], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
            step += 1
        history["loss"].append(running / len(x))
        history["lr"].append(opt.param_groups[0]["lr"])
        if watch is not None:
            history["watch"].append(float((predict(model, watch[0]).argmax(1) == watch[1].numpy()).mean()))
    history["seconds"] = time.time() - start
    return history


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch: int = 512, raw: bool = False) -> np.ndarray:
    """Class probabilities (or raw scores) for every picture, with the network in evaluation mode."""
    model.eval()
    out = torch.cat([model(x[i : i + batch]) for i in range(0, len(x), batch)])
    return (out if raw else out.softmax(1)).numpy()


@torch.no_grad()
def embed(model: nn.Module, x: torch.Tensor, batch: int = 512) -> np.ndarray:
    model.eval()
    return torch.cat([model.embed(x[i : i + batch]) for i in range(0, len(x), batch)]).numpy()
