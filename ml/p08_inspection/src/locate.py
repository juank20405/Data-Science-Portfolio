"""Where is the defect: as a box (a one-shot grid detector in the manner of YOLO) and as pixels (U-Net)."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from . import nets

GRID, CELL = nets.Detector.GRID, 64 // nets.Detector.GRID


# ------------------------------------------------------------------------------------------------------- boxes
def lab_boxes(boxes: list[dict], margin: int = 1, min_side: int = 6) -> list[dict]:
    """Boxes as a person draws them: a pixel of margin around the defect, and never thinner than six pixels."""
    out = []
    for b in boxes:
        x0, y0, x1, y1 = b["x0"] - margin, b["y0"] - margin, b["x1"] + margin, b["y1"] + margin
        if x1 - x0 < min_side:
            x0, x1 = (x0 + x1 - min_side) / 2, (x0 + x1 + min_side) / 2
        if y1 - y0 < min_side:
            y0, y1 = (y0 + y1 - min_side) / 2, (y0 + y1 + min_side) / 2
        out.append({**b, "x0": max(x0, 0), "y0": max(y0, 0), "x1": min(x1, 64), "y1": min(y1, 64)})
    return out


def _corners(xywh: torch.Tensor) -> torch.Tensor:
    return torch.stack([xywh[:, 0] - xywh[:, 2] / 2, xywh[:, 1] - xywh[:, 3] / 2, xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2], 1)


def iou_loss(pred: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """1 - IoU between predicted and true boxes given as (centre x, centre y, width, height) in the same units: the score itself, as a loss."""
    a, b = _corners(pred), _corners(want)
    inter = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp(min=0) * (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp(min=0)
    union = pred[:, 2] * pred[:, 3] + want[:, 2] * want[:, 3] - inter
    return (1 - inter / union.clamp(min=1e-6)).mean()


def grid_targets(boxes: list[list[dict]], kinds: tuple[str, ...]) -> torch.Tensor:
    """What the detector should answer, cell by cell: [is a centre here, x and y of the centre inside the cell, width, height, kind]."""
    target = torch.zeros(len(boxes), 6, GRID, GRID)
    for i, items in enumerate(boxes):
        for b in items:
            if b["kind"] not in kinds:
                continue
            cx, cy, w, h = (b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2, b["x1"] - b["x0"], b["y1"] - b["y0"]
            gx, gy = min(int(cx // CELL), GRID - 1), min(int(cy // CELL), GRID - 1)
            target[i, :, gy, gx] = torch.tensor([1.0, cx / CELL - gx, cy / CELL - gy, w / 64, h / 64, float(kinds.index(b["kind"]))])
    return target


def detector_loss(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Three questions, three terms: is there a centre (every cell), where is the box (cells with a centre), what kind (same cells)."""
    has = target[:, 0] > 0.5
    objectness = F.binary_cross_entropy_with_logits(out[:, 0], target[:, 0], pos_weight=torch.tensor(4.0))
    if not has.any():
        return objectness
    picked = out.permute(0, 2, 3, 1)[has]
    wanted = target.permute(0, 2, 3, 1)[has]
    guess = torch.sigmoid(picked[:, 1:5])
    scale = torch.tensor([1.0, 1.0, GRID, GRID])  # widths and heights are fractions of the picture; put everything in cells
    box = F.l1_loss(guess, wanted[:, 1:5]) + iou_loss(guess * scale, wanted[:, 1:5] * scale)
    kind = F.cross_entropy(picked[:, 5:], wanted[:, 5].long())
    return objectness + 5 * box + kind


def fit_detector(model: nets.Detector, x: torch.Tensor, target: torch.Tensor, epochs: int = 14, lr: float = 3e-3, batch: int = 64, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(x) / batch)))
    history, start = [], time.time()
    for _ in range(epochs):
        model.train()
        order, running = torch.randperm(len(x), generator=rng), 0.0
        for i in range(0, len(x), batch):
            idx = order[i : i + batch]
            xb, tb = x[idx], target[idx]
            if torch.rand(1, generator=rng) < 0.5:  # mirror the pictures left to right, and their boxes with them
                xb, tb = xb.flip(3), tb.flip(3).clone()
                tb[:, 1] = torch.where(tb[:, 0] > 0.5, 1 - tb[:, 1], tb[:, 1])
            if torch.rand(1, generator=rng) < 0.5:  # ... and top to bottom
                xb, tb = xb.flip(2), tb.flip(2).clone()
                tb[:, 2] = torch.where(tb[:, 0] > 0.5, 1 - tb[:, 2], tb[:, 2])
            loss = detector_loss(model(xb), tb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(idx)
        history.append(running / len(x))
    return {"loss": history, "seconds": time.time() - start}


@torch.no_grad()
def detect(model: nets.Detector, x: torch.Tensor, kinds: tuple[str, ...], keep_above: float = 0.05, batch: int = 512) -> list[list[dict]]:
    """Boxes per picture, before any pruning: {kind, score, box (x0, y0, x1, y1)} for every cell whose confidence passes `keep_above`."""
    model.eval()
    found: list[list[dict]] = []
    gy, gx = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    for i in range(0, len(x), batch):
        out = model(x[i : i + batch])
        conf = torch.sigmoid(out[:, 0])
        xywh = torch.sigmoid(out[:, 1:5])
        probs = out[:, 5:].softmax(1)
        cx, cy = (gx + xywh[:, 0]) * CELL, (gy + xywh[:, 1]) * CELL
        w, h = xywh[:, 2] * 64, xywh[:, 3] * 64
        score, kind = (conf[:, None] * probs).max(1)
        for j in range(out.shape[0]):
            cells = torch.nonzero(score[j] > keep_above)
            found.append([{"kind": kinds[int(kind[j, a, b])], "score": float(score[j, a, b]),
                           "box": [float(cx[j, a, b] - w[j, a, b] / 2), float(cy[j, a, b] - h[j, a, b] / 2), float(cx[j, a, b] + w[j, a, b] / 2), float(cy[j, a, b] + h[j, a, b] / 2)]} for a, b in cells.tolist()])
    return found


# ------------------------------------------------------------------------------------------------------ pixels
def lab_outline(mask: np.ndarray) -> np.ndarray:
    """The defect as a technician outlines it: one pixel wider on every side than the defect really is."""
    import cv2

    return cv2.dilate((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8))


def boxes_from_mask(prob: np.ndarray, level: float = 0.5, min_area: int = 6) -> list[dict]:
    """Turn a map of pixel probabilities into boxes: one per connected patch of marked pixels, scored by its mean probability."""
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats((prob > level).astype(np.uint8), connectivity=8)
    out = []
    for j in range(1, count):
        x, y, w, h, area = stats[j]
        if area >= min_area:
            out.append({"score": float(prob[labels == j].mean()), "box": [float(x), float(y), float(x + w), float(y + h)], "area": int(area)})
    return out


def soft_dice_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """1 - Dice computed on probabilities, so that it can be differentiated. It does not care how many sound pixels there are."""
    p = torch.sigmoid(logits)
    inter = (p * mask).sum((1, 2, 3))
    return (1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + 1)).mean()


def fit_unet(model: nets.UNet, x: torch.Tensor, mask: torch.Tensor, epochs: int = 12, lr: float = 4e-3, batch: int = 32, seed: int = 0, dice_weight: float = 1.0) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * int(np.ceil(len(x) / batch)))
    history, start = [], time.time()
    for _ in range(epochs):
        model.train()
        order, running = torch.randperm(len(x), generator=rng), 0.0
        for i in range(0, len(x), batch):
            idx = order[i : i + batch]
            xb, mb = x[idx], mask[idx]
            if torch.rand(1, generator=rng) < 0.5:
                xb, mb = xb.flip(3), mb.flip(3)
            if torch.rand(1, generator=rng) < 0.5:
                xb, mb = xb.flip(2), mb.flip(2)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, mb) + dice_weight * soft_dice_loss(logits, mb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(idx)
        history.append(running / len(x))
    return {"loss": history, "seconds": time.time() - start}


@torch.no_grad()
def segment(model: nets.UNet, x: torch.Tensor, batch: int = 256) -> np.ndarray:
    """Probability, for every pixel, that it belongs to a defect."""
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i : i + batch])) for i in range(0, len(x), batch)])[:, 0].numpy()
