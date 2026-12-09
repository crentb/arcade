"""
Lesson 6 - a figure that follows the rules.

Author: Cameron Renteria

Purpose: draw a two-panel figure by the project's figure rules: no titles, no grid,
black text, axis labels with units, a panel letter in each upper-left corner, colours
from the Okabe-Ito set, and the author in the file's metadata.
Run:     python ex06_figures.py
"""

import matplotlib.pyplot as plt
import numpy as np

from arcade_isar import lessons as checks
from arcade_isar import plotting


def envelope_figure(taper, noise_envelope):
    """Return a figure with one panel: both envelopes against pulse number.

    Rules to follow: x label "Pulse number", y label "Relative amplitude", a legend
    with one entry per line, the panel letter "a", no title, no grid.
    """
    # Hint: `fig, ax = plt.subplots(figsize=(plotting.FULL_WIDTH / 2, 2.6))`; the colours
    # `plotting.BLUE` and `plotting.VERMILLION`; `plotting.letter(ax, "a")` places the letter.
    # >>> solution
    fig, ax = plt.subplots(figsize=(plotting.FULL_WIDTH / 2, 2.6), constrained_layout=True)
    pulses = np.arange(len(taper))
    ax.plot(pulses, taper, color=plotting.BLUE, label="Target signal")
    ax.plot(pulses, noise_envelope, color=plotting.VERMILLION, label="Noise")
    ax.set_xlabel("Pulse number")
    ax.set_ylabel("Relative amplitude")
    ax.legend()
    plotting.letter(ax, "a")
    return fig
    # <<< solution


def image_figure(noisy, clean):
    """Return a figure with two image panels side by side on one colour scale, plus one colour bar.

    Rules to follow: both panels drawn with plotting.show_image and the same vmin and vmax,
    axis labels through plotting.label_image (the range label only on the left panel), letters
    "a" and "b" on white boxes (image=True), a colour bar labelled "Power (dBm)".
    """
    # Hint: fig, axes = plt.subplots(1, 2, sharey=True, constrained_layout=True);
    # plotting.colorbar(fig, im, axes, "Power (dBm)").
    # >>> solution
    fig, axes = plt.subplots(1, 2, figsize=(plotting.FULL_WIDTH, 2.8), sharey=True, constrained_layout=True)
    for ax, image, letter in zip(axes, (noisy, clean), "ab"):
        im = plotting.show_image(ax, image, vmin=-100, vmax=-50)
        plotting.label_image(ax, y=(letter == "a"))
        plotting.letter(ax, letter, image=True)
    plotting.colorbar(fig, im, axes, "Power (dBm)")
    return fig
    # <<< solution


if __name__ == "__main__":
    checks.run(checks.lesson06, __name__)
