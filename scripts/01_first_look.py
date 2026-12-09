#!/usr/bin/env python3
"""
01_first_look.py - the first pictures of the data: one scene under four conditions, and a check of the reader.

Author: Cameron Renteria

Purpose
-------
Draw (1) the same instant of a truck's and a car's drive as a clean reference, at the
cleanest and the noisiest noise level, and under the strongest clutter, on one colour
scale; and (2) the picture the data set's authors published for one file next to this
project's own drawing of the same file, to confirm the reader and the axes.

Why this exists
---------------
Before any processing, the data should be seen as they are, with physical axes and a
fixed scale in dBm. The second figure guards against an axis that is swapped or
mirrored.

Inputs
------
--data    folder holding the zip archives (default: the folder named by ARCADE_DATA)
--out     folder for the figures (created; default ./figures)
--maneuver, --direction, --image-number   which scene to show (default right_turn / east / 25)

Outputs
-------
<out>/first_look.png     2 x 4 panels (truck above, car below)
<out>/reader_check.png   the authors' picture and this project's drawing, side by side

Side effects / non-obvious behaviour
------------------------------------
Reads ten files from the zip files; refuses to overwrite existing figures. The clean
reference is the weakest-clutter file of the scene: it holds no receiver noise, only a
narrow clutter line at zero Doppler.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from arcade_isar import plotting
from arcade_isar.dataset import ImageArchive


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default="figures")
    parser.add_argument("--maneuver", default="right_turn")
    parser.add_argument("--direction", default="east")
    parser.add_argument("--image-number", type=int, default=25)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("first_look.png", "reader_check.png"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} already exists; choose a new folder")
    data = ImageArchive(args.data)

    # --- 2. Figure 1: one scene per vehicle under four conditions --------------------------
    conditions = ["clutter_2.5mps", "noise_+10dB", "noise_-5dB", "clutter_10mps"]
    vehicles = ["truck", "fullsize_car"]
    fig, axes = plt.subplots(
        2, 4, figsize=(plotting.FULL_WIDTH, 3.9), sharex=True, sharey=True, constrained_layout=True
    )
    letters = iter("abcdefgh")
    # The two loops fill the grid row by row:
    #   pass 1 (truck, clutter_2.5mps): top-left panel, letter a
    #   pass 2 (truck, noise_+10dB):    next panel to the right, letter b
    #   ... passes 5 to 8 draw the car in the bottom row, letters e to h.
    for row, vehicle in enumerate(vehicles):
        scene = f"{vehicle}/{args.maneuver}/{args.direction}/image{args.image_number:02d}"
        for col, condition in enumerate(conditions):
            ax = axes[row, col]
            drawn = plotting.show_image(ax, data.read_scene(scene, condition), vmin=-100, vmax=-50)
            plotting.label_image(ax, x=(row == 1), y=(col == 0))
            plotting.letter(ax, next(letters), image=True)
    plotting.colorbar(fig, drawn, axes, "Power (dBm)", fraction=0.025, pad=0.015)
    plotting.save(fig, out / "first_look.png")
    print(f"wrote {out / 'first_look.png'}")

    # --- 3. Figure 2: the authors' picture against this project's drawing --------------------
    row = data.select(
        vehicle="truck",
        maneuver=args.maneuver,
        direction=args.direction,
        condition="noise_+10dB",
        image_number=args.image_number,
    ).iloc[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(plotting.FULL_WIDTH, 2.9), constrained_layout=True)
    left.imshow(data.picture(row))
    plotting.frame(left, ticks=False)
    plotting.letter(left, "a", image=True)
    # The authors' colour scale runs from -90 to -40 dBm for the noisy images.
    drawn = plotting.show_image(right, data.read(row), vmin=-90, vmax=-40)
    plotting.label_image(right)
    plotting.letter(right, "b", image=True)
    plotting.colorbar(fig, drawn, right, "Power (dBm)")
    plotting.save(fig, out / "reader_check.png")
    print(f"wrote {out / 'reader_check.png'}")


if __name__ == "__main__":
    main()
