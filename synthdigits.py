"""synthdigits.py · handwriting drawn by a program.

Each digit is a few pen strokes defined by control points. To make one image the program wobbles the points,
smooths the strokes, slants / rotates / stretches the result, picks a pen width, and rasterises it the same way
the classic scanned-digit benchmarks do: a 32 x 32 bitmap reduced to 8 x 8 by counting ink in 4 x 4 blocks.
No real handwriting is used to make the training data.
"""
import numpy as np

# Pen strokes per digit, in a unit square with y pointing down. Each stroke: (control points, smooth?)
# Several shapes per digit, because people write the same digit in different ways.
def _ring(cx, cy, rx, ry, a0=0.0, a1=2 * np.pi, n=14):
    a = np.linspace(a0, a1, n)
    return np.column_stack([cx + rx * np.sin(a), cy - ry * np.cos(a)])


SHAPES = {
    0: [[(_ring(.5, .5, .30, .44), True)],
        [(_ring(.5, .5, .36, .42, 0.25, 2 * np.pi + 0.5), True)]],
    1: [[([(.5, .04), (.5, .96)], False)],
        [([(.28, .28), (.55, .04), (.55, .96)], False)],
        [([(.28, .28), (.55, .04), (.55, .96)], False), ([(.28, .96), (.82, .96)], False)]],
    2: [[([(.2, .3), (.3, .08), (.62, .04), (.8, .22), (.72, .45), (.2, .95)], True), ([(.2, .95), (.85, .95)], False)],
        [([(.22, .22), (.45, .04), (.78, .16), (.74, .42), (.42, .7), (.2, .94), (.5, .86), (.84, .95)], True)]],
    3: [[([(.2, .12), (.5, .04), (.78, .2), (.62, .42), (.42, .48)], True), ([(.42, .48), (.7, .55), (.8, .76), (.55, .95), (.2, .88)], True)],
        [([(.2, .06), (.78, .06), (.45, .42)], False), ([(.45, .42), (.76, .55), (.78, .8), (.5, .96), (.18, .86)], True)]],
    4: [[([(.66, .04), (.14, .66), (.9, .66)], False), ([(.66, .04), (.66, .96)], False)],
        [([(.22, .05), (.2, .55), (.85, .55)], False), ([(.7, .05), (.7, .96)], False)]],
    5: [[([(.8, .06), (.26, .06), (.22, .46)], False), ([(.22, .46), (.5, .38), (.78, .52), (.8, .76), (.52, .95), (.16, .86)], True)],
        [([(.78, .05), (.28, .05), (.24, .42), (.6, .4), (.8, .62), (.66, .9), (.2, .92)], True)]],
    6: [[([(.72, .05), (.42, .22), (.24, .52), (.24, .76)], True), (_ring(.5, .72, .26, .23), True)],
        [([(.66, .04), (.3, .36), (.22, .7), (.42, .95), (.7, .88), (.78, .66), (.56, .5), (.28, .6)], True)]],
    7: [[([(.14, .08), (.86, .08), (.4, .96)], False)],
        [([(.14, .08), (.86, .08), (.42, .96)], False), ([(.3, .52), (.76, .52)], False)],
        [([(.16, .2), (.18, .08), (.84, .08), (.6, .5), (.46, .96)], True)]],
    8: [[(_ring(.5, .27, .21, .22), True), (_ring(.5, .71, .27, .25), True)],
        [([(.74, .2), (.5, .04), (.26, .2), (.5, .46), (.78, .72), (.5, .96), (.22, .72), (.5, .46), (.74, .2)], True)]],
    9: [[(_ring(.5, .3, .24, .25), True), ([(.74, .3), (.72, .6), (.64, .96)], True)],
        [(_ring(.48, .3, .24, .25), True), ([(.72, .28), (.74, .62), (.56, .92), (.24, .9)], True)]],
}

# Shapes added after looking at the model's mistakes on real scanned digits (see AI-02): four ways of writing
# a digit that the first version of the generator did not know about.
EXTRA = {
    1: [[([(.14, .46), (.52, .05), (.56, .96)], False)]],                                          # long flag
    4: [[([(.5, .02), (.2, .56), (.82, .6)], False), ([(.72, .3), (.52, .97)], False)]],          # open top, second stroke starts low and leans
    7: [[([(.2, .26), (.2, .08), (.8, .08), (.45, .96)], False), ([(.14, .55), (.8, .55)], False)]],   # serif and a long crossbar
    9: [[(_ring(.45, .25, .22, .22), True), ([(.68, .25), (.7, .7), (.55, .93), (.2, .85)], True)]],   # hooked tail
}

# How much variation the generator applies. Each level adds one kind of messiness on top of the previous one.
LEVELS = [
    ("Clean shapes, one per digit", dict(wobble=0.0, affine=0.0, pen=(2.3, 2.3), variants=False)),
    ("+ shaky hand", dict(wobble=0.035, affine=0.0, pen=(2.3, 2.3), variants=False)),
    ("+ slant, rotation, stretch", dict(wobble=0.035, affine=1.0, pen=(2.3, 2.3), variants=False)),
    ("+ thin and thick pens", dict(wobble=0.035, affine=1.0, pen=(1.5, 3.4), variants=False)),
    ("+ different ways to write each digit", dict(wobble=0.035, affine=1.0, pen=(1.5, 3.4), variants=True)),
    ("+ four shapes found by studying mistakes", dict(wobble=0.035, affine=1.0, pen=(1.5, 3.4), variants="all")),
]
FULL = LEVELS[-1][1]
_GRID = np.arange(32) + 0.5


def _chaikin(p, rounds=3):
    for _ in range(rounds):
        q, r_ = 0.75 * p[:-1] + 0.25 * p[1:], 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], np.column_stack([q, r_]).reshape(-1, 2), p[-1:]])
    return p


def _dense(p, step=0.012):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    out = [p[:1]]
    for a, b, d in zip(p[:-1], p[1:], seg):
        k = max(int(d / step), 1)
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.vstack(out)


def draw(digit, rng, wobble=0.035, affine=1.0, pen=(1.5, 3.4), variants="all"):
    """One 8 x 8 image (values 0 to 16) of `digit`."""
    shapes = SHAPES[digit] + (EXTRA.get(digit, []) if variants == "all" else [])
    strokes = shapes[rng.integers(len(shapes))] if variants else shapes[0]
    pts = []
    for cp, smooth in strokes:
        cp = np.asarray(cp, float) + rng.normal(0, wobble, (len(cp), 2))
        pts.append(_dense(_chaikin(cp) if smooth else cp))
    P = np.vstack(pts) - 0.5
    if affine:
        th, sh = rng.normal(0, 0.09) * affine, rng.normal(0.1, 0.14) * affine          # rotation and slant (people slant to the right)
        sx, sy = np.exp(rng.normal(-0.2, 0.15) * affine), np.exp(rng.normal(0, 0.08) * affine)          # written digits are taller than wide
        A = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[1, -sh], [0, 1]]) @ np.diag([sx, sy])
        P = P @ A.T
    r_ = rng.uniform(*pen)
    lo, hi = P.min(0), P.max(0)
    side = max((hi - lo).max(), 0.25)
    box = 32 - 2 * r_ - (rng.uniform(0, 3) if affine else 1)                           # fill the frame, like size-normalised scans
    P = (P - (lo + hi) / 2) / side * box + 16
    Q = P[::2]                                                                          # squared distance from every pixel centre to the pen path, built from row and column parts
    d2 = ((_GRID[:, None] - Q[None, :, 1]) ** 2)[:, None, :] + ((_GRID[:, None] - Q[None, :, 0]) ** 2)[None, :, :]
    ink = d2.min(axis=2) <= r_ * r_
    return ink.reshape(8, 4, 8, 4).sum((1, 3)).astype(float)


def make(n_per_digit, seed=0, **style):
    """X (n, 64) with values 0 to 16, y (n,). Balanced across the ten digits."""
    rng = np.random.default_rng(seed)
    X = np.array([draw(d, rng, **style).ravel() for d in range(10) for _ in range(n_per_digit)])
    y = np.repeat(np.arange(10), n_per_digit)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def scale(X):
    """Scale each image so its darkest cell is 1, which is also what the drawing box in the browser does."""
    return X / np.maximum(X.max(1, keepdims=True), 1e-9)
