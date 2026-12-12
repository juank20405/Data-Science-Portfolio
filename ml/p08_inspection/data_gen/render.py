"""Procedural pictures: plates of brushed metal, their defects, and the lot label printed on each batch.

Nothing here is a photograph. A plate is a grey surface with brushing streaks, uneven light and camera noise;
a defect is drawn on top from a short description (a list of lines, a blob, a jagged path, a cluster of dots),
so the pixels of every defect and the box around it are known exactly. The same description always gives the
same picture: each plate has its own random stream, seeded by the project seed and the plate number.
"""
from __future__ import annotations

import cv2
import numpy as np

SIZE = 64
KINDS = ("scratch", "stain", "crack", "pit")  # the order is also the class number used in masks, minus one
KIND_ID = {k: i + 1 for i, k in enumerate(KINDS)}  # 0 is "no defect" in a mask
SEVERITY = ("crack", "pit", "scratch", "stain")  # when a plate has several defects, the first of these names it


# ------------------------------------------------------------------------------------------------- the surface
def surface(rng: np.random.Generator, finish: str, strength: float, light: float) -> np.ndarray:
    """A defect-free plate: grey level, brushing, uneven light and sensor noise, as floats around 0.5."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    if finish == "brushed":  # long horizontal streaks: noise averaged along the brushing direction
        raw = rng.normal(0, 1, (SIZE, SIZE + 24)).astype(np.float32)
        csum = np.cumsum(raw, axis=1)
        long_streaks = (csum[:, 24:] - csum[:, :-24]) / np.sqrt(24)
        short = (csum[:, 16:-8] - csum[:, 10:-14]) / np.sqrt(6)
        img = 0.56 + strength * (0.75 * long_streaks + 0.35 * short)
    elif finish == "satin":  # a finer brushing: short streaks and some grain, the same direction
        raw = rng.normal(0, 1, (SIZE, SIZE + 10)).astype(np.float32)
        csum = np.cumsum(raw, axis=1)
        fine = (csum[:, 10:] - csum[:, :-10]) / np.sqrt(10)
        grain = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 0.8)
        img = 0.50 + strength * (0.55 * fine + 0.9 * grain)
    else:  # "blasted": an even, grainy matt surface with no direction
        raw = rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32)
        img = 0.44 + 1.9 * strength * cv2.GaussianBlur(raw, (0, 0), 0.9)
    tilt_x, tilt_y, bowl = rng.normal(0, 0.035), rng.normal(0, 0.035), rng.uniform(0.0, 0.07)
    shade = 1 + tilt_x * (xx - 31.5) / 32 + tilt_y * (yy - 31.5) / 32 - bowl * (((xx - 31.5) ** 2 + (yy - 31.5) ** 2) / 2048)
    img = img * shade * light
    for _ in range(rng.poisson(0.8)):  # dust: a bright pixel or two, not a defect
        img[rng.integers(0, SIZE), rng.integers(0, SIZE)] += rng.uniform(0.12, 0.25)
    if rng.random() < 0.2:  # a handling smudge the specification allows: wide and very faint
        cx, cy, radius = rng.uniform(8, 56), rng.uniform(8, 56), rng.uniform(9, 16)
        img -= rng.uniform(0.012, 0.028) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * radius**2))
    return img + rng.normal(0, 0.012, (SIZE, SIZE)).astype(np.float32)


# ------------------------------------------------------------------------------------------- describing a defect
def describe(rng: np.random.Generator, kind: str, roller: bool = False) -> dict:
    """Draw the geometry and the contrast of one defect. No pixels yet: this is cheap enough for every plate."""
    if kind == "scratch":
        if roller:  # a worn roller marks the plate along the direction of travel, always at the same place
            x = rng.normal(44, 1.2)
            y0, length, tilt = rng.uniform(2, 26), rng.uniform(28, 58), rng.normal(0, 0.035)
            points = [(x, y0), (x + tilt * length, min(y0 + length, SIZE - 1))]
        else:
            angle, length = rng.uniform(0, np.pi), rng.uniform(12, 44)
            cx, cy = rng.uniform(10, 54, 2)
            dx, dy = np.cos(angle) * length / 2, np.sin(angle) * length / 2
            points = [(cx - dx, cy - dy), (cx + dx, cy + dy)]
        contrast = float(np.clip(rng.lognormal(np.log(0.13), 0.5), 0.035, 0.38)) * (1 if rng.random() < 0.7 else -1)
        return {"kind": kind, "points": points, "contrast": contrast, "width": 1, "roller": roller, "size": float(np.hypot(*np.subtract(points[1], points[0])))}
    if kind == "stain":
        a, b = rng.uniform(3.5, 11), rng.uniform(3, 8)
        contrast = float(np.clip(rng.lognormal(np.log(0.085), 0.45), 0.03, 0.26)) * (-1 if rng.random() < 0.8 else 1)
        return {"kind": kind, "centre": tuple(rng.uniform(10, 54, 2)), "axes": (a, b), "angle": float(rng.uniform(0, 180)), "contrast": contrast, "wobble": int(rng.integers(0, 2**31 - 1)), "size": float(np.pi * a * b)}
    if kind == "crack":
        x, y = rng.uniform(12, 52, 2)
        heading, points = rng.uniform(0, 2 * np.pi), []
        points.append((x, y))
        for _ in range(int(rng.integers(5, 13))):
            heading += rng.normal(0, 0.55)
            step = rng.uniform(2.5, 5)
            x, y = float(np.clip(x + np.cos(heading) * step, 1, SIZE - 2)), float(np.clip(y + np.sin(heading) * step, 1, SIZE - 2))
            points.append((x, y))
        branch = None
        if rng.random() < 0.35 and len(points) > 4:
            k = int(rng.integers(2, len(points) - 2))
            turn = heading + rng.choice([-1, 1]) * rng.uniform(0.7, 1.3)
            branch = [points[k], (float(np.clip(points[k][0] + np.cos(turn) * 7, 1, SIZE - 2)), float(np.clip(points[k][1] + np.sin(turn) * 7, 1, SIZE - 2)))]
        size = float(sum(np.hypot(*np.subtract(q, p)) for p, q in zip(points[:-1], points[1:])))
        return {"kind": kind, "points": points, "branch": branch, "contrast": -float(rng.uniform(0.2, 0.42)), "width": 1, "size": size}
    cx, cy = rng.uniform(12, 52, 2)  # pitting: a cluster of small dark dots
    dots = [(float(np.clip(cx + rng.normal(0, 4.5), 2, SIZE - 3)), float(np.clip(cy + rng.normal(0, 4.5), 2, SIZE - 3))) for _ in range(int(rng.integers(5, 14)))]
    return {"kind": "pit", "dots": dots, "contrast": -float(rng.uniform(0.14, 0.32)), "size": float(5 * len(dots))}


def visibility(defect: dict) -> float:
    """How easy a defect is to see: its contrast times the square root of its extent (a long faint line counts like a short strong one)."""
    return abs(defect["contrast"]) * np.sqrt(defect["size"])


# ---------------------------------------------------------------------------------------------- drawing a defect
def _stamp(defect: dict) -> np.ndarray:
    """The defect alone, as a soft shape between 0 and 1 on an empty plate."""
    canvas = np.zeros((SIZE, SIZE), np.uint8)
    kind = defect["kind"]
    as_int = lambda p: (int(round(p[0] * 16)), int(round(p[1] * 16)))  # noqa: E731  (cv2 draws at 1/16 pixel with shift=4)
    if kind in ("scratch", "crack"):
        pts = defect["points"]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(canvas, as_int(p), as_int(q), 255, defect["width"], cv2.LINE_AA, 4)
        if defect.get("branch"):
            cv2.line(canvas, as_int(defect["branch"][0]), as_int(defect["branch"][1]), 255, 1, cv2.LINE_AA, 4)
        return cv2.GaussianBlur(canvas.astype(np.float32) / 255, (0, 0), 0.45 if kind == "scratch" else 0.35)
    if kind == "stain":
        cv2.ellipse(canvas, as_int(defect["centre"]), as_int(defect["axes"]), defect["angle"], 0, 360, 255, -1, cv2.LINE_AA, 4)
        edge = cv2.GaussianBlur(np.random.default_rng(defect["wobble"]).normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 2.2)
        shape = cv2.GaussianBlur(canvas.astype(np.float32) / 255, (0, 0), 1.6) * (1 + 2.4 * edge)
        return np.clip(shape, 0, 1)
    for dot in defect["dots"]:
        cv2.circle(canvas, as_int(dot), 16, 255, -1, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(canvas.astype(np.float32) / 255, (0, 0), 0.4)


def plate(plate_id: int, seed: int, finish: str = "brushed", strength: float = 0.06, light: float = 1.0, blur: float = 0.0, defects: list[dict] | tuple = ()) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """One picture (uint8), its mask (0 = sound, 1..4 = kind of defect) and one box per defect: {kind, x0, y0, x1, y1, area}."""
    rng = np.random.default_rng([seed, int(plate_id)])
    img = surface(rng, finish, strength, light)
    mask, boxes = np.zeros((SIZE, SIZE), np.uint8), []
    for defect in defects:
        shape = _stamp(defect)
        img = img + defect["contrast"] * shape
        inside = shape > 0.35
        if not inside.any():
            continue
        mask[inside] = KIND_ID[defect["kind"]]
        ys, xs = np.nonzero(inside)
        boxes.append({"kind": defect["kind"], "x0": int(xs.min()), "y0": int(ys.min()), "x1": int(xs.max()) + 1, "y1": int(ys.max()) + 1, "area": int(inside.sum())})
    if blur > 0:  # the camera shook
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return np.clip(img * 255, 0, 255).astype(np.uint8), mask, boxes


# ------------------------------------------------------------------------------------------------- lot labels
_FONT = {  # 5 x 7 dots, the font of an industrial inkjet printer
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110", "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110", "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000", "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100", "A": "01110 10001 10001 11111 10001 10001 10001", "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110", "L": "10000 10000 10000 10000 10000 10000 11111", "X": "10001 10001 01010 00100 01010 10001 10001",
    "-": "00000 00000 00000 11111 00000 00000 00000",
}
SYMBOLS = "".join(_FONT)
GLYPH = {c: np.array([[int(b) for b in row] for row in rows.split()], np.float32) for c, rows in _FONT.items()}
CELL_W, CELL_H, DOT = 12, 16, 2  # one character occupies 12 x 16 pixels; a dot is 2 x 2


def check_symbol(body: str) -> str:
    """The last character of a label: its digits weighted 2, 3, ... 10, 2, 3, ... from the right, added up modulo 11, with X for ten.

    Eleven is prime and no weight is a multiple of it, so changing any single digit always changes the symbol.
    """
    digits = [int(c) for c in body if c.isdigit()]
    total = sum((2 + i % 9) * d for i, d in enumerate(reversed(digits)))
    return "0123456789X"[total % 11]


def label_text(line: str, date, serial: int) -> str:
    body = f"L{line}-{date:%y%m%d}-{serial:04d}"
    return f"{body}-{check_symbol(body)}"


def label(text: str, seed: int, key: int, wear: float = 1.0) -> np.ndarray:
    """A printed label as a strip of pixels (uint8, 24 rows). `wear` scales the print faults: clogged nozzles, smear, tilt, weak ink."""
    rng = np.random.default_rng([seed, 7, int(key)])
    width = CELL_W * len(text) + 16
    ink = np.zeros((24, width), np.float32)
    x0, y0 = 8 + int(rng.integers(-2, 3)), 4 + int(rng.integers(-1, 2))
    dead_row = int(rng.integers(0, 7)) if rng.random() < 0.10 * wear else -1  # a clogged nozzle removes one row of dots on the whole label
    for i, ch in enumerate(text):
        glyph = GLYPH[ch].copy()
        glyph *= rng.random(glyph.shape) > 0.035 * wear  # dots that did not fire
        if dead_row >= 0:
            glyph[dead_row] = 0
        for r, c in zip(*np.nonzero(glyph)):
            y, x = y0 + r * DOT, x0 + i * CELL_W + c * DOT
            ink[y : y + DOT, x : x + DOT] = rng.uniform(0.75, 1.0)
    shear = rng.normal(0, 0.012 * wear)  # the plate was not square to the print head
    ink = cv2.warpAffine(ink, np.float32([[1, 0, 0], [shear, 1, -shear * width / 2]]), (width, 24), flags=cv2.INTER_LINEAR)
    ink = cv2.GaussianBlur(ink, (0, 0), 0.55 + 0.35 * wear * rng.random())  # the ink spreads
    raw = rng.normal(0, 1, (24, width + 24)).astype(np.float32)
    csum = np.cumsum(raw, axis=1)
    paper = 0.6 + 0.05 * (csum[:, 24:] - csum[:, :-24]) / np.sqrt(24)
    img = paper - ink * rng.uniform(0.3, 0.46) / (0.75 + 0.25 * wear)
    if rng.random() < 0.12 * wear:  # a smear across two or three characters
        cx = rng.uniform(20, width - 20)
        xx = np.arange(width, dtype=np.float32)[None, :]
        img -= rng.uniform(0.08, 0.16) * np.exp(-((xx - cx) ** 2) / (2 * rng.uniform(6, 12) ** 2)) * np.ones((24, 1), np.float32)
    return np.clip((img + rng.normal(0, 0.015, img.shape)) * 255, 0, 255).astype(np.uint8)
