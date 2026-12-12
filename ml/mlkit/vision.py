"""Scores for the three questions asked of a picture: is there a defect (classification), where is it as a box
(detection: IoU, average precision, mAP), and which pixels is it (segmentation: IoU and Dice).
"""
from __future__ import annotations

import numpy as np


def binary_scores(truth: np.ndarray, said: np.ndarray) -> dict:
    """Precision, recall, specificity and F1 from the four cells of the confusion matrix."""
    truth, said = np.asarray(truth, bool), np.asarray(said, bool)
    tp, fp, fn, tn = int((truth & said).sum()), int((~truth & said).sum()), int((truth & ~said).sum()), int((~truth & ~said).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")  # of the plates rejected, how many were really defective
    recall = tp / (tp + fn) if tp + fn else float("nan")  # of the defective plates, how many were rejected
    specificity = tn / (tn + fp) if tn + fp else float("nan")  # of the sound plates, how many were let through
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"precision": precision, "recall": recall, "specificity": specificity, "F1": f1, "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in `a` with every box in `b`; boxes are (x0, y0, x1, y1)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a, area_b = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Pixels in both, divided by pixels in either. Two empty masks agree perfectly."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Twice the pixels in both, divided by the pixels of one plus the pixels of the other. Dice = 2 IoU / (1 + IoU)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    total = a.sum() + b.sum()
    return float(2 * (a & b).sum() / total) if total else 1.0


def nms(boxes: np.ndarray, scores: np.ndarray, overlap: float = 0.4) -> list[int]:
    """Non-maximum suppression: keep the most confident box, drop the boxes that overlap it too much, repeat."""
    order, keep = list(np.argsort(-np.asarray(scores))), []
    while order:
        best = order.pop(0)
        keep.append(int(best))
        if order:
            ious = box_iou(boxes[[best]], boxes[order])[0]
            order = [j for j, v in zip(order, ious) if v <= overlap]
    return keep


def average_precision(detections: list[tuple], truths: dict, iou_at: float = 0.5) -> dict:
    """Average precision of one class.

    `detections` are (image, score, box); `truths` maps image -> array of true boxes. Detections are taken from the
    most to the least confident; each is a hit if it overlaps a not-yet-matched true box by at least `iou_at`. AP is
    the area under the precision-recall curve after making precision non-increasing (the convention since VOC 2010).
    """
    total = sum(len(v) for v in truths.values())
    if total == 0:
        return {"AP": float("nan"), "precision": np.array([]), "recall": np.array([]), "n": 0}
    used = {image: np.zeros(len(v), bool) for image, v in truths.items()}
    hits = []
    for image, _score, box in sorted(detections, key=lambda d: -d[1]):
        real = truths.get(image)
        if real is None or len(real) == 0:
            hits.append(0)
            continue
        ious = box_iou(np.asarray(box)[None, :], real)[0]
        ious[used[image]] = -1
        j = int(ious.argmax())
        if ious[j] >= iou_at:
            used[image][j] = True
            hits.append(1)
        else:
            hits.append(0)
    hits = np.array(hits, float)
    tp, fp = np.cumsum(hits), np.cumsum(1 - hits)
    recall, precision = tp / total, tp / np.maximum(tp + fp, 1e-9)
    r, p = np.r_[0, recall, 1], np.r_[1, precision, 0]
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    return {"AP": float(((r[1:] - r[:-1]) * p[1:]).sum()), "precision": precision, "recall": recall, "n": total}


def mean_ap(detections: dict, truths: dict, iou_at=(0.5,)) -> dict:
    """mAP: the mean, over classes (and over IoU thresholds when several are given), of the average precision."""
    table = {kind: [average_precision(detections.get(kind, []), truths[kind], t)["AP"] for t in iou_at] for kind in truths}
    per_class = {kind: float(np.nanmean(v)) for kind, v in table.items()}
    return {"mAP": float(np.nanmean(list(per_class.values()))), "per_class": per_class, "table": table}
