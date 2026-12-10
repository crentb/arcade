#!/usr/bin/env python3
"""
16_figure_maneuver_from_drives.py - the maneuver from a whole drive: the signature, the scores and their limits.

Author: Cameron Renteria

Purpose
-------
Draw five panels from the results of 15_recognize_maneuver_from_drives.py:
  a  how the Doppler extent of the vehicle changes during the drive, for each maneuver
     (cleanest condition; one line per drive, and the mean of the eight drives)
  b  accuracy under the three protocols: one image against the whole drive
  c  which maneuvers are confused (held-out direction, random forest)
  d  accuracy at each noise and clutter level, for the truck and for the car
  e  accuracy when only the first seconds of each drive are used

Why this exists
---------------
Panel a is the physical reason the method can work: turning widens the image in
Doppler, and each maneuver turns at a different time and for a different length of
time. Panel b is the result, next to what luck alone scores. Panels c, d and e are its
limits: which maneuvers look alike, where the weak car is lost in the noise, and how
long a drive has to be watched.

Inputs
------
--drives   folder written by 15_recognize_maneuver_from_drives.py
--single   folder written by 07_recognize.py --task maneuver --skip-network on the same
           drive table (the single-image scores)
--out      figure file to create

Outputs
-------
The figure, and a file of the same name ending in .json with the numbers drawn.

Side effects / non-obvious behaviour
------------------------------------
* Refuses to overwrite an existing figure.
* The panels show the descriptor "shape" (how the measurements change, not how big
  they are), which was named as the main one before the test was run; the scores of
  "shape and level" are in the tables of step 15.
* The vertical bars in panel b span the middle 95 % of the scores obtained when whole
  drives are resampled; the short black lines mark the score that 95 % of the
  shuffled-label tests stay below.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arcade_isar import drives as drive_tools
from arcade_isar import plotting

MAIN_DESCRIPTOR = "shape"
CLEANEST = "clutter_2.5mps"  # the condition without receiver noise and with the weakest clutter
MANEUVERS = {"left_turn": "Left turn", "right_turn": "Right turn", "straight": "Straight", "u_turn": "U-turn"}
SHORT_NAMES = {"left_turn": "Left", "right_turn": "Right", "straight": "Straight", "u_turn": "U-turn"}
VEHICLES = {
    "truck": ("Truck", plotting.BLUE, "o"),
    "fullsize_car": ("Full-size car", plotting.VERMILLION, "s"),
}
PROTOCOLS = {
    "held-out direction": "Held-out\ndirection",
    "held-out vehicle": "Held-out\nvehicle",
    "held-out vehicle and direction": "Both\nheld out",
}
# The bars of panel b: (label, where the score comes from, model, colour)
BARS = [
    ("One image, random forest", "single", "random forest", "white"),
    ("Whole drive, logistic regression", "drives", "logistic regression", plotting.ORANGE),
    ("Whole drive, random forest", "drives", "random forest", plotting.GREEN),
]
CONDITIONS = [
    "noise_-5dB",
    "noise_+0dB",
    "noise_+5dB",
    "noise_+10dB",
    "clutter_2.5mps",
    "clutter_5mps",
    "clutter_7.5mps",
    "clutter_10mps",
]
CONDITION_TICKS = ["-5", "0", "+5", "+10", "2.5", "5", "7.5", "10"]
GUESSING = 0.25  # four maneuvers: one in four


def main() -> None:
    # --- 1. Read the options and the tables ---------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--drives", required=True)
    parser.add_argument("--single", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new name")
    out.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(args.drives)
    courses = pd.read_csv(folder / "courses.csv")
    accuracy = pd.read_csv(folder / "accuracy.csv")
    confusion = pd.read_csv(folder / "confusion.csv")
    observed = pd.read_csv(folder / "observed_time.csv")
    run = json.loads((folder / "record.json").read_text())
    single = pd.read_csv(Path(args.single) / "accuracy.csv")
    classes = run["classes"]
    shuffled = pd.DataFrame(run["shuffled_label_tests"]).set_index(["protocol", "descriptor", "model"])
    main_rows = accuracy[accuracy["descriptor"] == MAIN_DESCRIPTOR]
    record: dict = {"descriptor": MAIN_DESCRIPTOR}

    # Three rows of panels, each row a sub-figure with its own layout: the four small
    # plots of panel a, then panels b and c, then panels d and e.
    fig = plt.figure(figsize=(plotting.FULL_WIDTH, 8.2), constrained_layout=True)
    upper, middle, lower = fig.subfigures(3, 1, height_ratios=[1.0, 1.1, 0.95])
    top = upper.subplots(1, 4, sharey=True)
    b, c = middle.subplots(1, 2, width_ratios=[1.45, 1.0])
    d, e = lower.subplots(1, 2, width_ratios=[1.45, 1.0])

    # --- 2. Panel a: the Doppler extent through the drive, one small plot per maneuver ----------
    # Time at the middle of each slice: slice 0 covers 0 to 0.6 s, so its middle is 0.3 s.
    slice_seconds = drive_tools.IMAGES_PER_SLICE * drive_tools.SECONDS_PER_IMAGE
    seconds = (np.arange(drive_tools.N_SLICES) + 0.5) * slice_seconds
    slice_columns = [f"slice{k}" for k in range(drive_tools.N_SLICES)]
    rows = courses[(courses["measurement"] == "doppler_extent") & (courses["condition"] == CLEANEST)]
    record["doppler_extent_over_drive_mean"] = {}
    # One pass per maneuver (one small plot each). Within it, one pass per drive:
    #   pass 1: "fullsize_car/left_turn/east"  -> a thin vermillion line
    #   pass 2: "fullsize_car/left_turn/north" -> the next thin line ... eight drives,
    # then the black line: the mean of the eight.
    for ax, maneuver in zip(top, MANEUVERS):
        of_maneuver = rows[rows["trajectory"].str.split("/").str[1] == maneuver]
        ratios = []
        for drive in of_maneuver.itertuples():
            course = np.array([getattr(drive, column) for column in slice_columns], dtype=float)
            # The course holds natural logarithms; subtracting its mean and undoing the
            # logarithm gives the extent as a multiple of the drive's own typical extent.
            ratio = np.exp(course - np.nanmean(course))
            vehicle = drive.trajectory.split("/")[0]
            ax.plot(seconds, ratio, color=VEHICLES[vehicle][1], lw=0.7, alpha=0.75)
            ratios.append(ratio)
        mean = np.exp(np.nanmean(np.log(ratios), axis=0))  # the mean is taken in logarithms
        ax.plot(seconds, mean, color=plotting.BLACK, lw=1.8, marker="o", markersize=3.5)
        ax.set_yscale("log")
        ax.set_ylim(0.1, 14.0)
        ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
        ax.minorticks_off()
        ax.set_xlim(0.0, 4.8)
        ax.set_xticks([0, 2, 4])
        ax.text(0.97, 0.97, MANEUVERS[maneuver], transform=ax.transAxes, ha="right", va="top")
        record["doppler_extent_over_drive_mean"][maneuver] = [round(float(v), 3) for v in mean]
    top[0].set_ylabel("Doppler extent /\nits mean over the drive")
    fig_handles = [
        plt.Line2D([], [], color=colour, lw=0.9, label=f"{label}, one drive")
        for label, colour, _ in VEHICLES.values()
    ] + [
        plt.Line2D(
            [], [], color=plotting.BLACK, lw=1.8, marker="o", markersize=3.5, label="Mean of the eight drives"
        )
    ]
    upper.legend(handles=fig_handles, loc="outside upper center", ncol=3, frameon=False)
    # One label for the shared time axis of the four small plots.
    upper.supxlabel("Time into the drive (s)", fontsize=10)

    # --- 3. Panel b: one image against the whole drive, under the three protocols ---------------
    overall = main_rows[main_rows["subset"] == "all"].set_index(["protocol", "model"])
    single_overall = single[single["condition"] == "all"].set_index(["protocol", "model"])["accuracy"]
    width = 0.8 / len(BARS)
    record["accuracy_by_protocol"] = {protocol: {} for protocol in PROTOCOLS}
    # One pass per bar of the legend; each pass draws that bar in every group of protocols.
    #   pass 1 (i = 0): "One image" bars, 0.27 left of each group's centre, white
    #   pass 2 (i = 1): "Whole drive, logistic regression", at the centre, orange
    #   pass 3 (i = 2): "Whole drive, random forest", 0.27 right of the centre, green
    for i, (label, source, model, colour) in enumerate(BARS):
        offset = (i - (len(BARS) - 1) / 2) * width
        for g, protocol in enumerate(PROTOCOLS):
            x = g + offset
            if source == "single":
                if (protocol, model) not in single_overall.index:
                    continue  # the single-image script has no round that holds out both
                height = float(single_overall[(protocol, model)])
                entry = {"accuracy": height}
            else:
                row = overall.loc[(protocol, model)]
                height = float(row["accuracy"])
                luck = float(shuffled.loc[(protocol, MAIN_DESCRIPTOR, model), "shuffled_95th"])
                # Range from resampling whole drives, drawn as a vertical bar.
                b.plot([x, x], [row["range_low"], row["range_high"]], color=plotting.BLACK, lw=1.0, zorder=3)
                # What 95 % of the shuffled-label tests stay below, drawn as a short line.
                b.plot(
                    [x - width * 0.42, x + width * 0.42], [luck, luck], color=plotting.BLACK, lw=1.6, zorder=4
                )
                entry = {
                    "accuracy": height,
                    "range_low": float(row["range_low"]),
                    "range_high": float(row["range_high"]),
                    "shuffled_95th": luck,
                    "chance_of_luck": float(
                        shuffled.loc[(protocol, MAIN_DESCRIPTOR, model), "chance_of_luck"]
                    ),
                }
            b.bar(
                x,
                height,
                width=width * 0.92,
                color=colour,
                edgecolor="black",
                linewidth=0.6,
                label=label if g == 0 else None,
            )
            record["accuracy_by_protocol"][protocol][label] = entry
    b.axhline(GUESSING, color=plotting.BLACK, ls=plotting.DASH, lw=0.8, label="Guessing (one in four)")
    b.plot([], [], color=plotting.BLACK, lw=1.6, label="95 % of shuffled-label tests below")
    b.set_xticks(range(len(PROTOCOLS)), list(PROTOCOLS.values()))
    b.set_ylabel("Maneuver accuracy")
    b.set_ylim(0.0, 1.55)  # room above the bars for the legend
    b.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    b.legend(loc="upper left", bbox_to_anchor=(0.06, 1.0), fontsize=8, ncol=1)

    # --- 4. Panel c: which maneuvers are confused (held-out direction, random forest) -----------
    chosen = confusion[
        (confusion["protocol"] == "held-out direction")
        & (confusion["descriptor"] == MAIN_DESCRIPTOR)
        & (confusion["model"] == "random forest")
    ]
    n = len(classes)
    counts = np.zeros((n, n))
    # One pass per row of the table: put its count into the cell (true maneuver, answer).
    #   pass 1: truth "left_turn", answer "left_turn", count 190 -> counts[0, 0] = 190
    #   pass 2: truth "left_turn", answer "u_turn",    count 85  -> counts[0, 3] = 85
    for row in chosen.itertuples():
        counts[classes.index(row.truth), classes.index(row.answer)] = row.count
    share = counts / counts.sum(axis=1, keepdims=True)  # each row adds up to 1
    drawn = c.imshow(share, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")  # fill the panel
    for i in range(n):
        for j in range(n):
            # Dark cells get white numbers so every value stays readable.
            c.text(
                j,
                i,
                f"{share[i, j] * 100:.0f}",
                ha="center",
                va="center",
                color="white" if share[i, j] > 0.55 else "black",
            )
    names = [SHORT_NAMES.get(name, name) for name in classes]
    c.set_xticks(range(n), names)
    c.set_yticks(range(n), names)
    c.set_xlabel("Answer")
    c.set_ylabel("True maneuver")
    plotting.frame(c)
    plotting.colorbar(fig, drawn, c, "Share of the true maneuver")
    record["confusion_percent"] = {"classes": classes, "share_percent": (share * 100).round(1).tolist()}

    # --- 5. Panel d: accuracy at each noise and clutter level, per vehicle ------------------------
    # The table of step 15 lists accuracy per condition and per vehicle but not per pair,
    # so the pairs are counted here from the predictions.
    predictions = pd.read_csv(folder / "predictions.csv")
    held_out = predictions[
        (predictions["protocol"] == "held-out direction")
        & (predictions["descriptor"] == MAIN_DESCRIPTOR)
        & (predictions["model"] == "random forest")
    ]
    by_pair = held_out.groupby(["vehicle", "condition"])["correct"].mean()
    record["accuracy_by_condition"] = {}
    # One pass per vehicle: its eight accuracies are drawn as two separate lines, the four
    # noise levels on the left and the four wind speeds on the right, because the two
    # halves of the axis are different quantities and should not be joined.
    for vehicle, (label, colour, marker) in VEHICLES.items():
        values = [float(by_pair.get((vehicle, condition), np.nan)) for condition in CONDITIONS]
        d.plot(range(4), values[:4], color=colour, marker=marker, label=label)
        d.plot(range(4, 8), values[4:], color=colour, marker=marker)
        record["accuracy_by_condition"][vehicle] = dict(zip(CONDITIONS, values))
    d.axhline(GUESSING, color=plotting.BLACK, ls=plotting.DASH, lw=0.8)
    d.axvline(3.5, color=plotting.BLACK, ls=plotting.DOT, lw=0.8)
    d.set_xticks(range(8), CONDITION_TICKS)
    d.set_xlim(-0.7, 7.4)  # room at the left, so the panel letter clears the first points
    d.set_ylim(0.0, 1.05)
    d.set_xlabel("Noise label (dB)            Wind speed (m/s)")
    d.set_ylabel("Maneuver accuracy")
    d.legend(loc="lower right", fontsize=8)

    # --- 6. Panel e: how long the drive has to be watched -----------------------------------------
    watched = observed[(observed["descriptor"] == MAIN_DESCRIPTOR) & (observed["model"] == "random forest")]
    record["accuracy_by_seconds_observed"] = {}
    styles = {
        "held-out direction": ("-", "o", "Held-out direction"),
        "held-out vehicle": (plotting.DASH, "s", "Held-out vehicle"),
    }
    for protocol, (line, marker, label) in styles.items():
        part = watched[watched["protocol"] == protocol].sort_values("seconds")
        e.plot(part["seconds"], part["accuracy"], color=plotting.GREEN, ls=line, marker=marker, label=label)
        record["accuracy_by_seconds_observed"][protocol] = dict(
            zip([float(s) for s in part["seconds"]], [float(a) for a in part["accuracy"]])
        )
    e.axhline(GUESSING, color=plotting.BLACK, ls=plotting.DASH, lw=0.8)
    e.set_xticks([1.2, 2.4, 3.6, 4.8])
    e.set_xlim(0.7, 5.1)
    e.set_ylim(0.0, 1.05)
    e.set_xlabel("Seconds of the drive used")
    e.set_ylabel("Maneuver accuracy")
    e.legend(loc="lower right", fontsize=8)

    # --- 7. Panel letters, save -------------------------------------------------------------------
    for ax, panel in zip((top[0], b, d, e), "abde"):
        plotting.letter(ax, panel)
    plotting.letter(c, "c", image=True)
    plotting.save(fig, out)
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1)[:2500])


if __name__ == "__main__":
    main()
