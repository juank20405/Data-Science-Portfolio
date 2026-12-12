"""Classical computer vision: a dozen hand-made measurements per picture, and a threshold that marks odd pixels.

This is what was done before networks learned their own filters, and it is the baseline every network must beat.
The trick that matters on brushed metal: the brushing is horizontal, so anything that survives after the picture
has been averaged along the horizontal and subtracted from itself is not brushing.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

NAMES = ["mean grey", "grey spread", "strongest odd pixel", "odd pixels", "largest odd patch", "patch elongation", "darkest blob", "brightest blob", "vertical-edge energy", "strongest fine detail", "odd pixels, loose", "second patch"]


def residual(img: np.ndarray) -> np.ndarray:
    """What is left after removing the brushing: the picture minus its horizontal average, in units of its own typical deviation."""
    x = img.astype(np.float32) / 255
    r = x - cv2.blur(x, (21, 1))  # 21 pixels along the brushing, 1 across
    scale = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6  # robust spread: a defect must not inflate its own yardstick
    return r / scale


def rough_mask(img: np.ndarray, k: float = 3.2) -> np.ndarray:
    """Pixels that stand out after the brushing is removed, cleaned of specks smaller than six pixels."""
    odd = (np.abs(cv2.GaussianBlur(residual(img), (0, 0), 0.7)) > k).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(odd, connectivity=8)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 6)
    return np.isin(labels, keep[keep > 0])  # a thin scratch must survive, so specks are removed by size and not by eroding


def describe(img: np.ndarray) -> list[float]:
    x = img.astype(np.float32) / 255
    r = residual(img)
    smooth = cv2.GaussianBlur(r, (0, 0), 0.7)
    odd = (np.abs(smooth) > 3.2).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(odd, connectivity=8)
    areas = np.sort(stats[1:, cv2.CC_STAT_AREA])[::-1] if count > 1 else np.array([0])
    if count > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        elong = float(np.hypot(stats[big, cv2.CC_STAT_WIDTH], stats[big, cv2.CC_STAT_HEIGHT]) / np.sqrt(stats[big, cv2.CC_STAT_AREA]))
    else:
        elong = 0.0
    blobs = cv2.GaussianBlur(x, (0, 0), 2.0) - cv2.GaussianBlur(x, (0, 0), 6.0)  # difference of Gaussians: soft blobs the size of a stain
    edges = cv2.Sobel(cv2.GaussianBlur(x, (0, 0), 0.8), cv2.CV_32F, 1, 0, ksize=3)  # changes along the horizontal: the brushing has almost none
    fine = x - cv2.GaussianBlur(x, (0, 0), 1.5)
    return [float(x.mean()), float(x.std()), float(np.abs(smooth).max()), float(odd.sum()), float(areas[0]), elong, float(blobs.min()), float(blobs.max()), float(np.abs(edges).mean() * 100), float(np.abs(fine).max()),
            float((np.abs(smooth) > 2.4).sum()), float(areas[1]) if len(areas) > 1 else 0.0]


def table(images: np.ndarray) -> pd.DataFrame:
    """One row of measurements per picture."""
    return pd.DataFrame([describe(img) for img in images], columns=NAMES)
