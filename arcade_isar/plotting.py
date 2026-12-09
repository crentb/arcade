"""
plotting.py - the one figure style of the project, and helpers for radar images.

Author: Cameron Renteria

Purpose
-------
Every figure is drawn through this module so that all of them follow the same rules:
no text above a plot (what a panel shows is said in the caption), no grid and no grey
lines, all text black, type legible at the displayed size, colours that every reader
can tell apart, a bold panel letter inside each panel's upper-left corner, and the
author in the file's metadata.

Why this exists
---------------
Figures drawn by different scripts read as one document only when they share one
style. The helpers also fix how a range-Doppler image is shown (power in dBm, Doppler
in kilohertz, range in metres) so that panels can be compared at a glance.

Inputs / Outputs
----------------
None of its own; `save` writes the figure the calling script draws, as an image file
or a document file according to the file name's ending.

Side effects / non-obvious behaviour
------------------------------------
* Importing this module tells matplotlib to draw to files only (never to a window) and
  sets its default style (`plt.rcParams`).
* Images use the "magma" colour map: equal steps in decibels look like equal steps in
  brightness, and it stays readable with every common form of colour blindness. Lines
  use the eight colours chosen by Okabe and Ito for the same reason.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # the file-only drawing backend: never opens a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from arcade_isar.radar import DEFAULT, RadarParameters  # noqa: E402

AUTHOR = "Cameron Renteria"
FULL_WIDTH = 7.0  # inches: the width of a figure as displayed on the repository page
DOTS_PER_INCH = 200  # 1,400 pixels across: sharp on high-density screens

# Helvetica where it exists; Nimbus Sans and Liberation Sans are its free equivalents, and
# DejaVu Sans ships with matplotlib, so the list never ends up empty. Only the families
# installed on this computer are kept: matplotlib builds a fallback chain from the whole
# list and logs a "font family not found" line for every missing one, for every text drawn.
_INSTALLED_FONTS = {entry.name for entry in font_manager.fontManager.ttflist}
FONT_FAMILIES = [
    name
    for name in ("Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans")
    if name in _INSTALLED_FONTS
] or ["DejaVu Sans"]

# --- 1. Type and lines: black everywhere, no grid, no box around the legend ------------------
STYLE = {
    "font.family": FONT_FAMILIES,  # see the comment above FONT_FAMILIES
    "font.size": 9.5,  # points: legible at the 7 inch display width
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "axes.grid": False,  # no grid
    "axes.spines.top": False,  # a plot keeps only its left and bottom axis lines
    "axes.spines.right": False,
    "legend.frameon": False,  # no box around the legend
    "lines.linewidth": 1.4,
    "lines.markersize": 4.5,
    "image.interpolation": "antialiased",  # smooth when a large image is shown small
    "pdf.fonttype": 42,  # text stays editable text in document output
    "savefig.dpi": DOTS_PER_INCH,
    "savefig.bbox": "tight",  # trim empty margins
    "savefig.pad_inches": 0.04,
    "savefig.facecolor": "white",
}
# Newer matplotlib type hints accept only its own setting names as keys, which a plain
# dictionary cannot promise; every key above is one of them, so this call is exempt.
plt.rcParams.update(STYLE)  # type: ignore[arg-type]

# --- 2. Colours: the Okabe-Ito set (distinguishable with every common colour blindness) -------
BLUE, ORANGE, GREEN, VERMILLION = "#0072b2", "#e69f00", "#009e73", "#d55e00"
SKY, PURPLE, YELLOW, BLACK = "#56b4e9", "#cc79a7", "#f0e442", "#000000"
CYCLE = [BLUE, VERMILLION, GREEN, ORANGE, PURPLE, SKY, BLACK]
DASH = (0, (4, 3))  # dashed reference lines: 4 points on, 3 off
DOT = (0, (1, 2))  # dotted lines: 1 point on, 2 off
IMAGE_COLOUR_MAP = "magma"  # the colour map of every radar image


# --- 3. Panel furniture ---------------------------------------------------------------------------
def letter(ax, text: str, image: bool = False) -> None:
    """Bold panel letter inside the upper-left corner (on a white box over images)."""
    settings = dict(
        transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left", color="black"
    )
    if image:
        settings["bbox"] = dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none")
    ax.text(0.02, 0.98, text, **settings)


def frame(ax, ticks: bool = True) -> None:
    """A thin black frame on all four sides (images are framed; plots keep left and bottom)."""
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_linewidth(0.8)
        side.set_edgecolor("black")
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])


def colorbar(fig, im, ax, label: str, **settings):
    """A slim colour bar with a black outline, labelled with its quantity and unit."""
    bar = fig.colorbar(
        im, ax=ax, fraction=settings.pop("fraction", 0.046), pad=settings.pop("pad", 0.02), **settings
    )
    bar.set_label(label)
    bar.outline.set_linewidth(0.8)
    bar.outline.set_edgecolor("black")
    return bar


# --- 4. Radar images ------------------------------------------------------------------------------
def show_image(
    ax,
    image: np.ndarray,
    vmin: float = -100.0,
    vmax: float = -50.0,
    radar: RadarParameters = DEFAULT,
    is_power: bool = False,
    doppler_khz: tuple[float, float] | None = None,
):
    """Draw a range-Doppler image in dBm with Doppler (kilohertz) across and range (metres) up.

    `image` is complex (or a power image in watts with is_power=True). The colour scale
    runs from vmin to vmax dBm; give every panel that should be compared the same two
    values. `doppler_khz` limits the Doppler axis, for example (-3, 3).
    """
    power = image if is_power else np.abs(image) ** 2
    dbm = 10.0 * np.log10(np.maximum(power, 1e-300)) + 30.0
    doppler = radar.doppler_axis_hz() / 1e3  # kilohertz
    half_bin = radar.doppler_bin_hz / 2e3
    # Row 0 is the far edge of the range window (20 m): origin="upper" draws it at the
    # top, so range increases upward, as in the data set's own pictures.
    drawn = ax.imshow(
        dbm,
        origin="upper",
        aspect="auto",
        cmap=IMAGE_COLOUR_MAP,
        vmin=vmin,
        vmax=vmax,
        extent=(doppler[0] - half_bin, doppler[-1] + half_bin, 0.0, radar.range_span_m),
    )
    if doppler_khz is not None:
        ax.set_xlim(*doppler_khz)
    frame(ax)
    return drawn


def label_image(ax, x: bool = True, y: bool = True) -> None:
    """Axis labels of a range-Doppler panel; switch one off for the inner panels of a grid."""
    # tick_params hides the numbers of this panel only; clearing the tick labels
    # themselves would also blank every panel that shares the axis.
    if x:
        ax.set_xlabel("Doppler (kHz)")
    ax.tick_params(labelbottom=x)
    if y:
        ax.set_ylabel("Range (m)")
    ax.tick_params(labelleft=y)


# --- 5. Saving --------------------------------------------------------------------------------------
def save(fig, path) -> None:
    """Write the figure with the author in its metadata, then close it."""
    fig.savefig(str(path), metadata={"Author": AUTHOR})
    plt.close(fig)
