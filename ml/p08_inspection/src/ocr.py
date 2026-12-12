"""Reading the lot label: cut the strip into characters at the printer's fixed pitch, then name each character."""
from __future__ import annotations

import numpy as np
import torch

from ..data_gen import render

CROP_H, CROP_W = 20, 16


def cells(strip: np.ndarray, n: int) -> np.ndarray:
    """The n character crops of a label. The printer advances 12 pixels per character, so no search is needed, only a margin for the play in the start position."""
    return np.stack([strip[2 : 2 + CROP_H, 5 + render.CELL_W * i : 5 + render.CELL_W * i + CROP_W] for i in range(n)])


def crops(strips: list[np.ndarray], n: int = 16) -> torch.Tensor:
    """All characters of all labels as one tensor (labels x n, 1, 20, 16), each crop centred on its own paper tone."""
    x = torch.from_numpy(np.concatenate([cells(s, n) for s in strips])).float() / 255
    return (x - x.mean(dim=(1, 2), keepdim=True)).unsqueeze(1) / 0.15


def templates() -> torch.Tensor:
    """One clean crop per symbol, as the print head would draw it with every nozzle working: the reference of template matching."""
    out = []
    for ch in render.SYMBOLS:
        ink = np.zeros((CROP_H, CROP_W), np.float32)
        for r, c in zip(*np.nonzero(render.GLYPH[ch])):
            ink[2 + r * render.DOT : 2 + r * render.DOT + render.DOT, 3 + c * render.DOT : 3 + c * render.DOT + render.DOT] = 1
        out.append(-ink)
    return torch.from_numpy(np.stack(out)).unsqueeze(1)


def match(x: torch.Tensor, shifts: int = 2) -> np.ndarray:
    """Template matching: slide every clean symbol over the crop by a few pixels and keep the best correlation."""
    ref = templates()
    ref = ref - ref.mean(dim=(2, 3), keepdim=True)
    best = torch.full((len(x), len(ref)), -1e9)
    for dy in range(-shifts, shifts + 1):
        for dx in range(-shifts, shifts + 1):
            moved = torch.roll(ref, (dy, dx), (2, 3))
            score = (x * moved.transpose(0, 1)).sum((2, 3)) / (x.flatten(1).norm(dim=1, keepdim=True) * moved.flatten(1).norm(dim=1)[None, :] + 1e-9)
            best = torch.maximum(best, score)
    return best.argmax(1).numpy()


def text_of(symbols: np.ndarray, n: int = 16) -> list[str]:
    return ["".join(render.SYMBOLS[k] for k in row) for row in np.asarray(symbols).reshape(-1, n)]


def passes_check(text: str) -> bool:
    """Does the last character agree with the rest? A misread label usually fails this, and can be sent to a person."""
    return render.check_symbol(text[:-2]) == text[-1]
