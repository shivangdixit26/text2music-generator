"""
plot_style.py - one consistent look for every matplotlib figure.

Each model always keeps the same colour, in the app, the figures and the
notebook:  MusicGen = blue, AudioLDM 2 = orange, MusicGen-Melody = aqua.
This three-colour set was checked with a colour-blind-safety validator.
Orange and aqua have low contrast on white, so charts also print their
values as text labels.
"""

import logging

import matplotlib

matplotlib.use("Agg")  # draw to images, no window needed (works on servers / Colab)
import matplotlib.pyplot as plt  # noqa: E402

# The font list below names Windows and macOS fonts; each system lacks the other's,
# which is expected - so hide matplotlib's "font not found" messages.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

MODEL_COLORS = {
    "musicgen": "#257de0",   # blue
    "audioldm2": "#f47230",  # orange
    "melody": "#00b894",     # aqua
}
NEUTRAL_COLOR = "#9c9c9c"    # for "ground truth" / other reference bars

INK = "#191919"              # main text
INK_SECONDARY = "#666666"    # axis labels, ticks, legends
GRID = "#e7e7e7"             # hairline gridlines
AXIS = "#c2c2c2"             # baseline / axis line
SURFACE = "#ffffff"


def apply_style() -> None:
    """Set matplotlib defaults: clean axes, hairline grid, readable fonts."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        # Windows, macOS, then matplotlib's bundled font - whichever exists first.
        "font.family": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
    })


def style_axes(ax, grid_axis: str = "y") -> None:
    """Hairline grid behind the data on one axis only."""
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis)


def label_bars(ax, bars, fmt: str = "{:.2f}", errors=None) -> None:
    """Write each bar's value just above its tip, in text colour (never the bar colour)."""
    for i, bar in enumerate(bars):
        height = bar.get_height()
        if height != height:  # NaN -> nothing to label
            continue
        top = height + (errors[i] if errors is not None else 0.0)
        ax.annotate(fmt.format(height), (bar.get_x() + bar.get_width() / 2, top),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK)


apply_style()
