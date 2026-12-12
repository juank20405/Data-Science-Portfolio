"""Chart helpers shared by the machine-learning notebooks (matplotlib, house style from nbstyle)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

INK, INK2, GRID = "#0f1b2a", "#4a5868", "#e8ecf1"
BLUE, ORANGE, GREEN, AMBER, PINK, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9aa5b1"


def boundary(ax, model, X: np.ndarray, y: np.ndarray, title: str, show: int = 250, seed: int = 0) -> None:
    """Draw where a fitted two-feature model says 'leaves' (orange) and 'stays' (blue), with a sample of customers."""
    x0, x1 = np.percentile(X[:, 0], [0.5, 99.5]), np.percentile(X[:, 1], [0.5, 99.5])
    gx, gy = np.meshgrid(np.linspace(*x0, 110), np.linspace(*x1, 110))
    grid = np.c_[gx.ravel(), gy.ravel()]
    z = model.predict(grid).reshape(gx.shape)
    ax.pcolormesh(gx, gy, z, cmap=ListedColormap(["#dbe9fb", "#fde3d5"]), shading="auto", rasterized=True, vmin=0, vmax=1)
    pick = np.random.default_rng(seed).choice(len(X), size=min(show, len(X)), replace=False)
    ax.scatter(X[pick, 0], X[pick, 1], c=np.where(y[pick] == 1, ORANGE, BLUE), s=7, linewidths=0, alpha=0.8)
    ax.set_xlim(*x0), ax.set_ylim(*x1)
    ax.set_title(title, fontsize=9.5)
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)


def confusion(ax, matrix: np.ndarray, labels: tuple[str, str] = ("stays", "leaves"), names: bool = True) -> None:
    """A 2x2 confusion matrix with the four cells named."""
    tags = [["TN", "FP"], ["FN", "TP"]]
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() * 1.6)
    for i in range(2):
        for j in range(2):
            text = f"{tags[i][j]}\n{matrix[i, j]:,}" if names else f"{matrix[i, j]:,}"
            ax.text(j, i, text, ha="center", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_xticks([0, 1], [f"predicted\n{labels[0]}", f"predicted\n{labels[1]}"])
    ax.set_yticks([0, 1], [f"actually\n{labels[0]}", f"actually\n{labels[1]}"])
    ax.grid(False)


def label_bars(ax, fmt: str = "{:.2f}", horizontal: bool = True, pad: float = 3, size: float = 8.5) -> None:
    """Write each bar's value next to it."""
    for bar in ax.patches:
        value = bar.get_width() if horizontal else bar.get_height()
        if np.isnan(value):
            continue
        xy = (value, bar.get_y() + bar.get_height() / 2) if horizontal else (bar.get_x() + bar.get_width() / 2, value)
        ax.annotate(fmt.format(value), xy, xytext=(pad, 0) if horizontal else (0, pad), textcoords="offset points",
                    ha="left" if horizontal else "center", va="center" if horizontal else "bottom", fontsize=size, color=INK2)
