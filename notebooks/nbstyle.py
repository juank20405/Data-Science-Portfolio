"""House chart style for the portfolio notebooks.

Optional: every notebook runs without this file, with matplotlib defaults.
The colours are the site's light-theme tokens; the site build swaps them for CSS
variables so the same SVG follows the reader's light or dark theme.
"""
import matplotlib as mpl
from cycler import cycler

INK, INK2, GRID, AXIS = "#0f1b2a", "#4a5868", "#e8ecf1", "#c2c9d2"
CYCLE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#9aa5b1"]


def use() -> None:
    mpl.rcParams.update({
        "figure.figsize": (7.6, 4.2), "figure.dpi": 100, "figure.facecolor": "none", "axes.facecolor": "none",
        "savefig.facecolor": "none", "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "axes.prop_cycle": cycler(color=CYCLE), "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9.5, "axes.labelcolor": INK2,
        "text.color": INK, "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "legend.fontsize": 9, "lines.linewidth": 2, "lines.markersize": 5, "font.size": 9.5,
        "svg.fonttype": "none", "svg.hashsalt": "jcm",
    })
    try:                                    # vector output inside Jupyter
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats("svg")
    except Exception:
        pass
