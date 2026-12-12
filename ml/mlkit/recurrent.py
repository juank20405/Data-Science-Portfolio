"""Recurrent networks for forecasting: a plain RNN, an LSTM and a GRU with the same size and the same training loop.

The network reads the last days of a series one at a time and keeps a summary of what it has read (its hidden state).
That summary, together with what is already known about the days to forecast (promotions, holidays, time of year),
goes through a small dense layer that outputs one number per day ahead.

The training loop is written out so that every term can be seen at work: an epoch is one pass over the training
windows, a batch is the handful of windows used for one correction of the weights, the learning rate is the size of
that correction, and early stopping ends the training when the error on later, unseen weeks stops improving.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from torch import nn

CELLS = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}


class SequenceNet(nn.Module):
    """Encoder (RNN, LSTM or GRU) over the past, dense head over [summary of the past, what is known about the future]."""

    def __init__(self, cell: str, n_inputs: int, n_known: int, horizon: int, hidden: int = 24) -> None:
        super().__init__()
        self.cell = cell
        self.encoder = CELLS[cell](n_inputs, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_known, 64), nn.ReLU(), nn.Linear(64, horizon))

    def forward(self, past: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        states, _ = self.encoder(past)
        return self.head(torch.cat([states[:, -1], known], dim=1))


def _tensors(data: tuple) -> tuple[torch.Tensor, ...]:
    return tuple(torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in data)


def fit(
    cell: str,
    train: tuple,
    valid: tuple,
    hidden: int = 24,
    rate: float = 3e-3,
    batch: int = 256,
    epochs: int = 30,
    patience: int = 3,
    seed: int = 0,
    threads: int = 2,
) -> dict:
    """Train one network. `train` and `valid` are (past, known, target) arrays: past is (windows, days, inputs).

    Returns the network with the weights of its best epoch, the history of the training (one row per epoch) and
    whether early stopping ended it before `epochs`."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    past, known, target = _tensors(train)
    v_past, v_known, v_target = _tensors(valid)
    net = SequenceNet(cell, past.shape[2], known.shape[1], target.shape[1], hidden)
    optimiser = torch.optim.Adam(net.parameters(), lr=rate)
    loss_fn = nn.MSELoss()
    shuffle = torch.Generator().manual_seed(seed)
    history, best, best_state, waited, started = [], float("inf"), None, 0, time.time()
    for epoch in range(1, epochs + 1):
        net.train()
        order, running, seen = torch.randperm(len(past), generator=shuffle), 0.0, 0
        for start in range(0, len(order), batch):
            rows = order[start : start + batch]
            loss = loss_fn(net(past[rows], known[rows]), target[rows])
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimiser.step()
            running, seen = running + float(loss) * len(rows), seen + len(rows)
        net.eval()
        with torch.no_grad():
            valid_loss = float(loss_fn(net(v_past, v_known), v_target))
        history.append(
            {
                "epoch": epoch,
                "train loss": running / seen,
                "validation loss": valid_loss,
                "batches": int(np.ceil(len(order) / batch)),
                "seconds": time.time() - started,
            }
        )
        if not np.isfinite(valid_loss):
            break
        if valid_loss < best - 1e-5:
            best, best_state, waited = valid_loss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            waited += 1
            if waited >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    history = pd.DataFrame(history)
    return {
        "net": net,
        "history": history,
        "best epoch": int(history["validation loss"].idxmin() + 1) if np.isfinite(best) else 0,
        "best validation loss": best,
        "stopped early": len(history) < epochs,
        "weights": int(sum(p.numel() for p in net.parameters())),
    }


def predict(net: SequenceNet, past, known) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        return net(*_tensors((past, known))).numpy()
