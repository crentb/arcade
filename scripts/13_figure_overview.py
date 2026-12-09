#!/usr/bin/env python3
"""
13_figure_overview.py - the whole data set in four panels of measurements.

Author: Cameron Renteria

Purpose
-------
Draw, from the table of all 11,984 images:
  a  the estimated noise floor of every noisy image, by the noise label of its file
  b  range extent against Doppler spread of every clean-reference image, by vehicle
  c  Doppler spread through a drive (mean over drives), by maneuver
  d  tilt through a drive (mean over drives), by maneuver

Why this exists
---------------
Before any model is trained, the table already shows what separates the classes: how
long each vehicle is in range, and how the Doppler spread and the tilt of each maneuver
change over the five seconds of a drive.

Inputs
------
--table  folder written by 06_build_image_table.py (images.csv)
--out    figure file to create

Outputs
-------
The figure, and a file of the same name ending in .json with the group means behind it.

Side effects / non-obvious behaviour
------------------------------------
* Refuses to overwrite an existing figure.
* Panels b to d use the clean-reference images only (`clutter_2.5mps`), so noise does
  not blur the picture of the classes themselves.
* Extents and spreads are converted from bins to metres and hertz (7.5 cm and 10 Hz per
  bin).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from arcade_isar import plotting
from arcade_isar.radar import DEFAULT as RADAR

REFERENCE = "clutter_2.5mps"
# name in the table -> (legend label, colour)
VEHICLES = {"truck": ("Truck", plotting.BLUE), "fullsize_car": ("Full-size car", plotting.ORANGE)}
MANEUVERS = {
    "straight": ("Straight", plotting.BLACK),
    "left_turn": ("Left turn", plotting.BLUE),
    "right_turn": ("Right turn", plotting.VERMILLION),
    "u_turn": ("U-turn", plotting.GREEN),
}


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new name")
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(Path(args.table) / "images.csv")
    clean = table[table["condition"] == REFERENCE].copy()
    clean["range_extent_m"] = clean["range_extent"] * RADAR.range_bin_m
    clean["doppler_spread_hz"] = clean["doppler_spread"] * RADAR.doppler_bin_hz
    clean["time_s"] = clean["image_number"] * RADAR.image_interval_s
    record: dict = {}

    fig, axes = plt.subplots(2, 2, figsize=(plotting.FULL_WIDTH, 5.2), constrained_layout=True)
    a, b, c, d = axes.ravel()

    # --- 2. Panel a: estimated noise floor by noise label -----------------------------------------
    noisy = table[table["impairment"] == "noise"]
    levels = sorted(noisy["level"].unique())
    groups = [noisy[noisy["level"] == level]["noise_dbm"].to_numpy() for level in levels]
    # One filled shape per level, as wide at each height as there are images with that
    # noise floor; the short black bar marks where the label says the floor should be.
    shapes = a.violinplot(groups, positions=range(len(levels)), showextrema=False, widths=0.8)
    for body in shapes["bodies"]:
        body.set_facecolor(plotting.SKY)
        body.set_edgecolor(plotting.BLACK)
        body.set_alpha(1.0)
        body.set_linewidth(0.6)
    a.plot(
        range(len(levels)),
        [-80 - level for level in levels],
        color=plotting.BLACK,
        ls="none",
        marker="_",
        markersize=22,
        label="-80 dBm minus the label",
    )
    a.set_xticks(range(len(levels)), [f"{level:+g}" for level in levels])
    a.set_xlabel("Noise label of the file (dB)")
    a.set_ylabel("Estimated noise floor (dBm)")
    a.legend(loc="upper right")
    # Headroom at the top, so the panel letter clears the highest violin (-75 dBm).
    low, high = a.get_ylim()
    a.set_ylim(low, high + 0.12 * (high - low))
    record["noise_floor_dbm"] = {
        f"{level:+g}": {"mean": float(group.mean()), "std": float(group.std()), "n": int(len(group))}
        for level, group in zip(levels, groups)
    }

    # --- 3. Panel b: size in range against spread in Doppler, by vehicle ----------------------------
    record["by_vehicle"] = {}
    for key, (label, colour) in VEHICLES.items():
        rows = clean[clean["vehicle"] == key]
        b.plot(
            rows["doppler_spread_hz"],
            rows["range_extent_m"],
            ls="none",
            marker="o",
            markersize=2.2,
            color=colour,
            alpha=0.55,
            label=label,
        )
        record["by_vehicle"][key] = {
            "range_extent_m_median": float(rows["range_extent_m"].median()),
            "doppler_spread_hz_median": float(rows["doppler_spread_hz"].median()),
            "n": int(len(rows)),
        }
    b.set_xlabel("Doppler spread (Hz)")
    b.set_ylabel("Range extent (m)")
    b.legend(loc="upper right", markerscale=2.5)
    # Headroom at the top, so the panel letter clears the longest trucks.
    low, high = b.get_ylim()
    b.set_ylim(low, high + 0.12 * (high - low))

    # --- 4. Panels c and d: histories through a drive, by maneuver ---------------------------------
    record["by_maneuver"] = {}
    # One pass per maneuver. Pass 1 ("straight"): take every clean image of a straight
    # drive, average the Doppler spread and the tilt over all drives at each instant
    # (0.1 s, 0.2 s, ...), and draw the two histories in black. Passes 2 to 4 do the
    # same for the left turn, the right turn and the U-turn in their own colours.
    for key, (label, colour) in MANEUVERS.items():
        rows = clean[clean["maneuver"] == key]
        by_time = rows.groupby("time_s")[["doppler_spread_hz", "tilt"]].mean()
        c.plot(by_time.index, by_time["doppler_spread_hz"], color=colour, label=label)
        d.plot(by_time.index, by_time["tilt"], color=colour, label=label)
        record["by_maneuver"][key] = {
            "doppler_spread_hz_mean": float(rows["doppler_spread_hz"].mean()),
            "tilt_mean": float(rows["tilt"].mean()),
            "n": int(len(rows)),
        }
    d.axhline(0.0, color=plotting.BLACK, ls=plotting.DASH, lw=0.8)
    for ax, ylabel in ((c, "Doppler spread (Hz)"), (d, "Tilt (range-Doppler correlation)")):
        ax.set_xlabel("Time in the drive (s)")
        ax.set_ylabel(ylabel)
    # The legend goes in the upper right, in one column, with headroom above the highest
    # peak: there every curve has fallen back below about 300 Hz, so no curve is covered.
    c.set_ylim(0.0, 1.25 * c.get_ylim()[1])
    c.legend(loc="upper right")

    for ax, panel in zip((a, b, c, d), "abcd"):
        plotting.letter(ax, panel)
    plotting.save(fig, out)
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
