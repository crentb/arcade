#!/usr/bin/env python3
"""
11_figure_recognition.py - recognition results: the leak of a random split, noise and clutter, and confusions.

Author: Cameron Renteria

Purpose
-------
Draw four panels from the recognition results:
  a  vehicle recognition: accuracy of each model under the held-out-direction protocol
     and under a random split of images
  b  vehicle recognition, held-out direction: accuracy at each noise and clutter level
  c  maneuver recognition: accuracy of each model per protocol, per image and per drive
  d  maneuver recognition, held-out direction, best model: which maneuvers are confused

Why this exists
---------------
Panel a is the size of the leak; panel b shows whether recognition survives noise and
clutter; panels c and d show what a single image can and cannot say about a maneuver,
and how much a vote over the drive adds.

Inputs
------
--vehicle   folder written by 07_recognize.py --task vehicle
--maneuver  folder written by 07_recognize.py --task maneuver
--out       figure file to create

Outputs
-------
The figure, and a file of the same name ending in .json with the numbers drawn.

Side effects / non-obvious behaviour
------------------------------------
* Refuses to overwrite an existing figure.
* "Best model" in panel d is the one with the highest overall accuracy under the
  held-out-direction protocol; its name is written next to the numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arcade_isar import plotting

# name of the model in the tables -> (legend label, colour, marker)
MODELS = {
    "logistic regression": ("Logistic regression", plotting.ORANGE, "v"),
    "support vector machine": ("Support vector machine", plotting.VERMILLION, "^"),
    "random forest": ("Random forest", plotting.GREEN, "s"),
    "convolutional network": ("Convolutional network", plotting.BLUE, "o"),
}
# name of the protocol in the tables -> (legend label, colour)
PROTOCOLS = {
    "held-out direction": ("Held-out direction", plotting.BLUE),
    "random images": ("Random images", plotting.ORANGE),
    "held-out vehicle": ("Held-out vehicle", plotting.GREEN),
}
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
MANEUVER_NAMES = {"left_turn": "Left", "right_turn": "Right", "straight": "Straight", "u_turn": "U-turn"}


def grouped_bars(ax, accuracy: pd.DataFrame, protocols: list[str], models: list[str]) -> dict:
    """Bars of overall accuracy: one group per model, one bar per protocol. Returns the values.

    The loop draws one protocol per pass. With two protocols and four models:
      pass 1 (j = 0): four bars, one per model, each shifted 0.2 to the left of its
                      group's centre
      pass 2 (j = 1): four bars shifted 0.2 to the right
    so each model ends up with a pair of bars side by side.
    """
    overall = accuracy[accuracy["condition"] == "all"].set_index(["protocol", "model"])["accuracy"]
    width = 0.8 / len(protocols)
    values: dict = {}
    for j, protocol in enumerate(protocols):
        heights = [float(overall.get((protocol, model), np.nan)) for model in models]
        positions = np.arange(len(models)) + (j - (len(protocols) - 1) / 2) * width
        ax.bar(
            positions,
            heights,
            width=width * 0.92,
            color=PROTOCOLS[protocol][1],
            edgecolor="black",
            linewidth=0.6,
            label=PROTOCOLS[protocol][0],
        )
        values[protocol] = dict(zip(models, heights))
    # Model names on two lines, so that four of them fit under the bars.
    ax.set_xticks(np.arange(len(models)), [MODELS[model][0].replace(" ", "\n", 1) for model in models])
    return values


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vehicle", required=True)
    parser.add_argument("--maneuver", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new name")
    out.parent.mkdir(parents=True, exist_ok=True)
    vehicle_accuracy = pd.read_csv(Path(args.vehicle) / "accuracy.csv")
    maneuver_accuracy = pd.read_csv(Path(args.maneuver) / "accuracy.csv")
    maneuver_predictions = pd.read_csv(Path(args.maneuver) / "predictions.csv")
    drives = pd.read_csv(Path(args.maneuver) / "drives.csv")
    classes = json.loads((Path(args.maneuver) / "record.json").read_text())["classes"]
    models = [model for model in MODELS if model in set(vehicle_accuracy["model"])]
    record: dict = {}

    fig, axes = plt.subplots(2, 2, figsize=(plotting.FULL_WIDTH, 5.6), constrained_layout=True)
    a, b, c, d = axes.ravel()

    # --- 2. Panel a: vehicle accuracy under the two protocols ------------------------------------
    record["vehicle_overall"] = grouped_bars(
        a, vehicle_accuracy, ["held-out direction", "random images"], models
    )
    a.set_ylabel("Vehicle accuracy")
    lowest = min(min(values.values()) for values in record["vehicle_overall"].values())
    a.set_ylim(max(0.0, np.floor(lowest * 20) / 20 - 0.05), 1.0)  # start the axis just below the lowest bar
    a.legend(loc="lower right")

    # --- 3. Panel b: vehicle accuracy at each condition (held-out direction) ---------------------
    held_out = vehicle_accuracy[vehicle_accuracy["protocol"] == "held-out direction"]
    record["vehicle_by_condition"] = {}
    # One pass per model: its eight accuracies are drawn as two separate lines, the four
    # noise levels on the left and the four wind speeds on the right, because the two
    # halves of the axis are different quantities and should not be joined.
    for model in models:
        rows = held_out[held_out["model"] == model].set_index("condition")["accuracy"]
        values = [float(rows.get(condition, np.nan)) for condition in CONDITIONS]
        label, colour, marker = MODELS[model]
        b.plot(range(4), values[:4], color=colour, marker=marker, label=label)
        b.plot(range(4, 8), values[4:], color=colour, marker=marker)
        record["vehicle_by_condition"][model] = dict(zip(CONDITIONS, values))
    b.axvline(3.5, color=plotting.BLACK, ls=plotting.DASH, lw=0.8)
    b.set_xticks(range(8), CONDITION_TICKS)
    b.set_xlabel("Noise label (dB)            Wind speed (m/s)")
    b.set_ylabel("Vehicle accuracy")
    b.legend(loc="lower right", fontsize=8)

    # --- 4. Panel c: maneuver accuracy per protocol; the vote over a drive as markers ------------
    protocols = [protocol for protocol in PROTOCOLS if protocol in set(maneuver_accuracy["protocol"])]
    record["maneuver_overall"] = grouped_bars(c, maneuver_accuracy, protocols, models)
    vote = drives.set_index(["protocol", "model"])["drive_accuracy"]
    width = 0.8 / len(protocols)
    record["maneuver_drive_vote"] = {}
    for j, protocol in enumerate(protocols):
        heights = [float(vote.get((protocol, model), np.nan)) for model in models]
        positions = np.arange(len(models)) + (j - (len(protocols) - 1) / 2) * width  # the centre of each bar
        c.plot(
            positions,
            heights,
            ls="none",
            marker="D",
            markersize=5,
            color="white",
            markeredgecolor="black",
            markeredgewidth=1.0,
            label="Vote over the drive" if j == 0 else None,
        )
        record["maneuver_drive_vote"][protocol] = dict(zip(models, heights))
    c.axhline(0.25, color=plotting.BLACK, ls=plotting.DASH, lw=0.8)  # four classes: guessing gives 0.25
    c.set_ylabel("Maneuver accuracy")
    c.set_ylim(0.0, 1.05)
    c.legend(loc="lower left", fontsize=8, ncol=2)

    # --- 5. Panel d: which maneuvers the best model confuses (held-out direction) ----------------
    overall = maneuver_accuracy[
        (maneuver_accuracy["protocol"] == "held-out direction") & (maneuver_accuracy["condition"] == "all")
    ]
    best = overall.loc[overall["accuracy"].idxmax(), "model"]
    rows = maneuver_predictions[
        (maneuver_predictions["protocol"] == "held-out direction") & (maneuver_predictions["model"] == best)
    ]
    n = len(classes)
    counts = np.zeros((n, n))
    # One pass per test image: add 1 to the cell (true class, predicted class).
    #   pass 1: truth 0 (left turn), predicted 0 -> counts[0, 0] becomes 1 (a correct answer)
    #   pass 2: truth 0 (left turn), predicted 3 -> counts[0, 3] becomes 1 (taken for a U-turn)
    for truth, predicted in zip(rows["truth"], rows["predicted"]):
        counts[truth, predicted] += 1
    share = counts / counts.sum(axis=1, keepdims=True)  # each row adds up to 1
    drawn = d.imshow(share, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(n):
        for j in range(n):
            # Dark cells get white numbers so every value stays readable.
            d.text(
                j,
                i,
                f"{share[i, j] * 100:.0f}",
                ha="center",
                va="center",
                color="white" if share[i, j] > 0.55 else "black",
            )
    names = [MANEUVER_NAMES.get(name, name) for name in classes]
    d.set_xticks(range(n), names)
    d.set_yticks(range(n), names)
    d.set_xlabel("Predicted maneuver")
    d.set_ylabel("True maneuver")
    plotting.frame(d)
    plotting.colorbar(fig, drawn, d, "Share of the true class")
    record["maneuver_confusion"] = {
        "model": best,
        "classes": classes,
        "share_percent": (share * 100).round(1).tolist(),
    }

    for ax, panel in zip((a, b, c), "abc"):
        plotting.letter(ax, panel)
    plotting.letter(d, "d", image=True)
    plotting.save(fig, out)
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1)[:1500])


if __name__ == "__main__":
    main()
