#!/usr/bin/env python3
"""
12_figure_self_organizing_map.py - the self-organizing map, read with the labels it never saw.

Author: Cameron Renteria

Purpose
-------
Draw the trained map as eight panels: the map of distances between neighbouring nodes;
the majority vehicle, maneuver and impairment of each node; and four component planes
(the value of one measurement across the map).

Why this exists
---------------
The label maps show which of vehicle, maneuver and impairment the measurements organize
by; the component planes show which measurements carry that organization.

Inputs
------
--map     folder written by 08_self_organizing_map.py (map.npz)
--out     figure file to create
--planes  four measurement names for the component planes
          (default: range_extent doppler_spread tilt energy_db)

Outputs
-------
The figure.

Side effects / non-obvious behaviour
------------------------------------
* Refuses to overwrite an existing figure.
* Nodes that win no image are left white in the label maps.
* Component planes are shown in the standardized units the map was trained in
  (0 = the mean over all images, 1 = one standard deviation).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from arcade_isar import plotting

# name in the tables -> name shown in the figure
SHOWN_AS = {
    "fullsize_car": "Full-size car",
    "truck": "Truck",
    "left_turn": "Left turn",
    "right_turn": "Right turn",
    "straight": "Straight",
    "u_turn": "U-turn",
    "noise": "Noise",
    "clutter": "Clutter",
    "range_extent": "Range extent",
    "doppler_extent": "Doppler extent",
    "doppler_spread": "Doppler spread",
    "range_spread": "Range spread",
    "tilt": "Tilt",
    "energy_db": "Energy",
    "peak_db": "Peak",
    "elongation": "Elongation",
    "zero_doppler_fraction": "Share near zero Doppler",
}
CLASS_COLOURS = [
    plotting.BLUE,
    plotting.ORANGE,
    plotting.GREEN,
    plotting.VERMILLION,
    plotting.PURPLE,
    plotting.SKY,
    plotting.YELLOW,
    plotting.BLACK,
]


def label_map(ax, majority: np.ndarray, classes: list[str], legend_columns: int = 1) -> None:
    """Colour each node by its majority label; empty nodes (marked -1) stay white."""
    colours = ListedColormap(CLASS_COLOURS[: len(classes)])
    shown = np.ma.masked_less(majority, 0)  # hide the empty nodes
    ax.imshow(shown, cmap=colours, vmin=-0.5, vmax=len(classes) - 0.5, interpolation="nearest")
    handles = [
        Patch(facecolor=CLASS_COLOURS[k], edgecolor="black", linewidth=0.5, label=SHOWN_AS.get(name, name))
        for k, name in enumerate(classes)
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.04),  # under the panel
        ncol=legend_columns,
        handlelength=1.0,
        columnspacing=1.0,
    )


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--planes", nargs=4, default=["range_extent", "doppler_spread", "tilt", "energy_db"])
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new name")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = np.load(Path(args.map) / "map.npz", allow_pickle=False)
    names = [str(name) for name in data["measurement_names"]]

    # --- 2. Top row: distances between neighbours, and the three label maps ---------------------
    # 3.8 in tall: the two rows of maps with their keys need about 3.75 in at this width;
    # a taller figure only leaves an empty band between the rows.
    fig, axes = plt.subplots(2, 4, figsize=(plotting.FULL_WIDTH, 3.8), constrained_layout=True)
    top, bottom = axes
    drawn = top[0].imshow(data["neighbour_distance"], cmap=plotting.IMAGE_COLOUR_MAP, interpolation="nearest")
    # The colour bar is a strip just under the map (8 % of its height, 5 % below it), drawn as
    # an inset so that it moves with the map, the way the legends sit under panels b to d.
    strip = top[0].inset_axes([0.0, -0.13, 1.0, 0.08])
    plotting.colorbar(fig, drawn, top[0], "Distance to neighbours", cax=strip, orientation="horizontal")
    # Three passes, one label map each: vehicle (legend in 1 column), maneuver (2 columns,
    # because it has four classes), impairment (1 column).
    for ax, label, columns in ((top[1], "vehicle", 1), (top[2], "maneuver", 2), (top[3], "impairment", 1)):
        label_map(ax, data[f"majority_{label}"], [str(name) for name in data[f"classes_{label}"]], columns)
    # Pin the four maps of the top row to the top of their places, so that their upper edges
    # (and panel letters) line up although only panel a has a colour bar under it.
    for ax in top:
        ax.set_anchor("N")

    # --- 3. Bottom row: component planes -----------------------------------------------------------
    weights = data["weights"]
    for ax, name in zip(bottom, args.planes):
        plane = weights[:, :, names.index(name)]
        limit = float(np.abs(plane).max())
        # A two-sided colour map centred on 0: purple above the mean, orange below.
        drawn = ax.imshow(plane, cmap="PuOr_r", vmin=-limit, vmax=limit, interpolation="nearest")
        plotting.colorbar(
            fig,
            drawn,
            ax,
            # Two lines, so that the labels of neighbouring colour bars do not run together.
            f"{SHOWN_AS.get(name, name)}\n(standardized)",
            location="bottom",
            fraction=0.08,
            pad=0.04,
        )

    # --- 4. Panel furniture: framed maps without ticks, letters -----------------------------------
    for ax, panel in zip(axes.ravel(), "abcdefgh"):
        plotting.frame(ax, ticks=False)
        plotting.letter(ax, panel, image=True)
    plotting.save(fig, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
