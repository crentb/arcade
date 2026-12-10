#!/usr/bin/env python3
"""
18_compare_noise_removal.py - what removing the noise first changes: the measurement and the maneuver scores.

Author: Cameron Renteria

Purpose
-------
Set the drive table measured on the stored images (14_build_drive_table.py) next to the
tables measured after noise removal (17_remove_noise_then_measure.py), and the
whole-drive maneuver scores on each (15_recognize_maneuver_from_drives.py), and answer
three questions with numbers:
  1. Is the vehicle found, and does it come out the same size as in the cleanest file,
     once the noise has been removed?
  2. Is its maneuver then recognized, level by level, and is the change more than the
     luck of which drives are in the set?
  3. Do the trained networks only help on the drives they were trained on?

Why this exists
---------------
The first half of the project raises the signal-to-noise ratio of single images, and the
second half recognizes what the vehicle does. This is where the first half is put to
work for the second: the car at the noisiest level is the case the measurement on stored
images loses.

Inputs
------
--stored <table> <results>    the folder of step 14 and the folder of step 15 run on it
--variant <table> <results>   (repeat) a folder of step 17 and the folder of step 15 run on
                              it; the method's name is read from the table's record.json
--out        folder for the comparison tables (created; refused if it already holds them)
--figure     figure file to create
--resamples  resamples of the drives for the range of a difference (default 2000)

Outputs
-------
<out>/measurement.csv               per method, vehicle and condition: pixels kept, share of images in which
                                    the vehicle is found, and the size check against the cleanest file
<out>/measurement_by_direction.csv  the size check per direction of the drive, noise conditions only
<out>/accuracy.csv                  per method, protocol, model, vehicle and condition: maneuver accuracy,
                                    and for the methods with noise removal its difference from the stored
                                    images, with the range of that difference
<out>/accuracy_by_held_out_direction.csv   accuracy per held-out direction (held-out direction protocol)
<out>/record.json                   the methods, what was compared and how
The figure, and a file of the same name ending in .json with the numbers drawn.

Side effects / non-obvious behaviour
------------------------------------
* All scores use the main descriptor of step 15, "shape".
* A difference is paired: the stored images and the images after noise removal show the
  same drives, tested in the same rounds with the same seeds, so the difference is taken
  row by row, and its range comes from resampling whole drives (the same drives for
  both). A range that excludes 0 means the change is more than which drives happened to
  be in the set.
* "noise levels together" pools the four noise conditions; "all" pools all eight.
* The networks were trained on images of the drives from the east and the north, tuned
  on the south and never shown the west. The two tables by direction are there to show
  whether their help is confined to the directions they were trained on.
* Refuses to overwrite an existing figure or comparison.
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
STORED = "as stored"
NOISE_CONDITIONS = ["noise_-5dB", "noise_+0dB", "noise_+5dB", "noise_+10dB"]
NOISE_TICKS = ["-5", "0", "+5", "+10"]
# name of the method in the records -> (legend label, colour, marker): the colours and
# markers the same methods have in the figure of the noise results
METHODS = {
    STORED: ("As stored", plotting.BLACK, "s"),
    "local Wiener": ("Local Wiener gain first", plotting.PURPLE, "P"),
    "network, clean targets": ("Network (clean targets) first", plotting.BLUE, "o"),
    "network, noisy targets": ("Network (noisy targets) first", plotting.SKY, "s"),
    "network, one recording": ("Network (one recording) first", plotting.GREEN, "D"),
}
CAR = "fullsize_car"
GUESSING = 0.25  # four maneuvers: one in four


def row_scores(predictions: pd.DataFrame, protocol: str, model: str) -> pd.DataFrame:
    """Share of the seeds that were right, for every (drive, condition) row of one test.

    The forest is run with several seeds; a row's score is the share of them that
    named its maneuver (0, 0.2, ..., 1 with five seeds). The logistic regression has one
    run, so its score is 0 or 1.
    """
    chosen = predictions[
        (predictions["protocol"] == protocol)
        & (predictions["descriptor"] == MAIN_DESCRIPTOR)
        & (predictions["model"] == model)
    ]
    labels = ["trajectory", "condition", "vehicle", "direction"]
    return chosen.groupby(labels, sort=True)["correct"].mean().rename("score").reset_index()


def cells(scores: pd.DataFrame):
    """Every (vehicle, condition) cell a score is reported for: yields (vehicle, condition, row selection).

    Vehicles: each one, and "both". Conditions: each of the eight, "noise levels together"
    (the four noise conditions) and "all".
    """
    is_noise = scores["condition"].isin(NOISE_CONDITIONS).to_numpy()
    for vehicle in sorted(scores["vehicle"].unique()) + ["both"]:
        of_vehicle = (
            np.ones(len(scores), dtype=bool)
            if vehicle == "both"
            else (scores["vehicle"] == vehicle).to_numpy()
        )
        for condition in sorted(scores["condition"].unique()):
            yield vehicle, condition, of_vehicle & (scores["condition"] == condition).to_numpy()
        yield vehicle, "noise levels together", of_vehicle & is_noise
        yield vehicle, "all", of_vehicle


def difference_range(
    difference: np.ndarray, trajectories: np.ndarray, draws: np.ndarray
) -> tuple[float, float]:
    """The middle 95 % of the mean difference when whole drives are resampled.

    `difference` holds one value per row of a cell and `trajectories` the drive of each
    row. `draws` has one line per resample: positions in the list of the cell's drives,
    drawn with replacement. A drive drawn twice counts twice, with all of its rows.

    Worked example with three drives A, B, C that have row differences
    A: [0.2, 0.0], B: [0.4], C: [0.0, 0.0] and the draw (B, B, C):
      sum of the differences: 0.4 + 0.4 + 0.0 = 0.8; rows: 1 + 1 + 2 = 4; mean 0.2.
    """
    names, position = np.unique(trajectories, return_inverse=True)
    sums = np.bincount(position, weights=difference, minlength=len(names))  # per drive: sum of its rows
    counts = np.bincount(position, minlength=len(names))  # per drive: number of its rows
    chosen = draws[:, : len(names)] % len(names)  # positions of the drawn drives, one line per resample
    means = sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stored", required=True, nargs=2, metavar=("table", "results"))
    parser.add_argument("--variant", required=True, nargs=2, action="append", metavar=("table", "results"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--figure", required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    out, figure = Path(args.out), Path(args.figure)
    if (out / "accuracy.csv").exists():
        raise FileExistsError(f"{out} already holds a comparison; choose a new folder")
    if figure.exists():
        raise FileExistsError(f"{figure} already exists; choose a new name")
    out.mkdir(parents=True, exist_ok=True)
    figure.parent.mkdir(parents=True, exist_ok=True)

    # --- 2. Load every method: its table of measurements and its predictions -------------------
    # `sources` maps the name of a method to its two folders. The stored images come
    # first; the name of each other method is read from the record of its table.
    sources = {STORED: (Path(args.stored[0]), Path(args.stored[1]))}
    for table_folder, results_folder in args.variant:
        name = json.loads((Path(table_folder) / "record.json").read_text())["settings"]["method"]
        sources[name] = (Path(table_folder), Path(results_folder))
    tables = {name: pd.read_csv(folders[0] / "images.csv") for name, folders in sources.items()}
    predictions = {name: pd.read_csv(folders[1] / "predictions.csv") for name, folders in sources.items()}
    methods = list(sources)
    print(f"methods: {methods}", flush=True)

    # --- 3. The measurement: is the vehicle found, and is it the same size? ------------------------
    measurement_rows, direction_rows = [], []
    for name in methods:
        found = drive_tools.found_summary(tables[name]).reset_index()
        found["share_found"] = 1.0 - found["share_not_found"]
        agreement = drive_tools.extent_agreement(tables[name])
        merged = found.merge(agreement, on=["vehicle", "condition"], how="left")
        merged.insert(0, "method", name)
        measurement_rows.append(merged.drop(columns=["share_not_found"]))
        by_direction = drive_tools.extent_agreement(tables[name], by=("vehicle", "condition", "direction"))
        by_direction = by_direction[by_direction["condition"].isin(NOISE_CONDITIONS)]
        by_direction.insert(0, "method", name)
        direction_rows.append(by_direction)
    measurement = pd.concat(measurement_rows, ignore_index=True)
    measurement.to_csv(out / "measurement.csv", index=False, float_format="%.4f")
    by_direction = pd.concat(direction_rows, ignore_index=True)
    by_direction.to_csv(out / "measurement_by_direction.csv", index=False, float_format="%.4f")
    shown = measurement[(measurement["vehicle"] == CAR) & measurement["condition"].isin(NOISE_CONDITIONS)]
    columns = [
        "method",
        "condition",
        "median_pixels",
        "share_found",
        "range_extent_median_error",
        "doppler_extent_median_error",
    ]
    print(shown[columns].round(3).to_string(index=False), flush=True)

    # --- 4. The maneuver scores, and their differences from the stored images ---------------------
    # Four nested loops: protocol, model, method, cell. The first passes:
    #   pass 1: "held-out direction", logistic regression, "as stored", (car, 10 m/s clutter)
    #   pass 2: the same, (car, 2.5 m/s clutter) ... through every cell of the stored images,
    #   then the same cells for "local Wiener", now with the difference from pass 1, and so on.
    rng = np.random.default_rng(0)
    n_drives = predictions[STORED]["trajectory"].nunique()
    draws = rng.integers(0, 2**31 - 1, size=(args.resamples, n_drives))  # reused for every cell: paired
    protocols = list(dict.fromkeys(predictions[STORED]["protocol"]))
    models = list(dict.fromkeys(predictions[STORED]["model"]))
    accuracy_rows, held_out_rows = [], []
    for protocol in protocols:
        for model in models:
            stored_scores = row_scores(predictions[STORED], protocol, model)
            for name in methods:
                scores = row_scores(predictions[name], protocol, model)
                assert scores[["trajectory", "condition"]].equals(stored_scores[["trajectory", "condition"]])
                difference = scores["score"].to_numpy() - stored_scores["score"].to_numpy()
                for vehicle, condition, chosen in cells(scores):
                    row = dict(
                        method=name,
                        protocol=protocol,
                        model=model,
                        vehicle=vehicle,
                        condition=condition,
                        accuracy=scores["score"].to_numpy()[chosen].mean(),
                        n_rows=int(chosen.sum()),
                    )
                    if name != STORED:
                        low, high = difference_range(
                            difference[chosen], scores["trajectory"].to_numpy()[chosen], draws
                        )
                        row.update(
                            difference=difference[chosen].mean(), difference_low=low, difference_high=high
                        )
                    accuracy_rows.append(row)
                if protocol == "held-out direction":
                    # In this protocol a drive's direction is the direction that was held out
                    # when it was tested: one group per direction, vehicle and noise level.
                    noisy = scores[scores["condition"].isin(NOISE_CONDITIONS)]
                    grouped = noisy.groupby(["vehicle", "condition", "direction"])["score"].agg(
                        ["mean", "size"]
                    )
                    for (vehicle, condition, direction), r in grouped.iterrows():
                        held_out_rows.append(
                            dict(
                                method=name,
                                model=model,
                                vehicle=vehicle,
                                condition=condition,
                                held_out_direction=direction,
                                accuracy=r["mean"],
                                n_rows=int(r["size"]),
                            )
                        )
    accuracy = pd.DataFrame(accuracy_rows)
    accuracy.to_csv(out / "accuracy.csv", index=False, float_format="%.4f")
    held_out = pd.DataFrame(held_out_rows)
    held_out.to_csv(out / "accuracy_by_held_out_direction.csv", index=False, float_format="%.4f")
    main_rows = accuracy[
        (accuracy["protocol"] == "held-out direction") & (accuracy["model"] == "random forest")
    ]
    print(
        main_rows[(main_rows["vehicle"] == CAR) & main_rows["condition"].isin(NOISE_CONDITIONS + ["all"])]
        .pivot(index="method", columns="condition", values="accuracy")
        .loc[methods]
        .round(3)
        .to_string(),
        flush=True,
    )
    record = dict(
        methods=methods,
        descriptor=MAIN_DESCRIPTOR,
        protocols=protocols,
        models=models,
        resamples=args.resamples,
        difference="accuracy after noise removal minus accuracy on the stored images, row by row; "
        "range: middle 95 % over resamples of whole drives",
        directions_of_the_networks=dict(trained_on=["east", "north"], tuned_on="south", never_shown="west"),
    )
    (out / "record.json").write_text(json.dumps(record, indent=1))

    # --- 5. The figure: the car at the four noise levels ---------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(plotting.FULL_WIDTH, 5.9), constrained_layout=True)
    a, b, c, d = axes.ravel()
    drawn: dict = {"vehicle": CAR, "conditions": NOISE_CONDITIONS}
    car = measurement[measurement["vehicle"] == CAR].set_index(["method", "condition"])
    car_scores = main_rows[main_rows["vehicle"] == CAR].set_index(["method", "condition"])
    x = np.arange(len(NOISE_CONDITIONS))
    # One pass per method draws its line in panels a, b and c; panel d shows only the
    # methods with noise removal, as their difference from the stored images.
    offsets = np.linspace(-0.18, 0.18, max(len(methods) - 1, 1))  # side-by-side points in panel d
    for k, name in enumerate(methods):
        label, colour, marker = METHODS.get(name, (name, plotting.ORANGE, "x"))
        style = dict(color=colour, marker=marker, label=label)
        found = [float(car.loc[(name, condition), "share_found"]) for condition in NOISE_CONDITIONS]
        error = [
            float(car.loc[(name, condition), "range_extent_median_error"]) for condition in NOISE_CONDITIONS
        ]
        score = [float(car_scores.loc[(name, condition), "accuracy"]) for condition in NOISE_CONDITIONS]
        a.plot(x, found, **style)
        b.plot(x, error, **style)
        c.plot(x, score, **style)
        drawn[name] = dict(share_found=found, range_extent_median_error=error, accuracy=score)
        if name != STORED:
            change = [
                float(car_scores.loc[(name, condition), "difference"]) for condition in NOISE_CONDITIONS
            ]
            low = [
                float(car_scores.loc[(name, condition), "difference_low"]) for condition in NOISE_CONDITIONS
            ]
            high = [
                float(car_scores.loc[(name, condition), "difference_high"]) for condition in NOISE_CONDITIONS
            ]
            place = x + offsets[k - 1]
            # The vertical bar is the range of the difference when whole drives are resampled.
            d.vlines(place, low, high, color=colour, lw=1.2)
            d.plot(place, change, ls="none", color=colour, marker=marker)
            drawn[name].update(difference=change, difference_low=low, difference_high=high)
    a.set_ylabel("Share of the car's images\nin which it is found")
    a.set_ylim(0.6, 1.03)
    b.set_ylabel("Range extent: median error\nagainst the cleanest file")
    b.set_ylim(-0.05, 1.25)
    c.axhline(GUESSING, color=plotting.BLACK, ls=plotting.DASH, lw=0.8)
    c.set_ylabel("Maneuver accuracy, car")
    c.set_ylim(0.0, 1.0)
    d.axhline(0.0, color=plotting.BLACK, ls=plotting.DASH, lw=0.8)
    d.set_ylabel("Change in accuracy\nagainst the stored images")
    d.set_xlim(-0.6, len(NOISE_CONDITIONS) - 0.4)
    for ax, panel in zip((a, b, c, d), "abcd"):
        ax.set_xticks(x, NOISE_TICKS)
        ax.set_xlabel("Noise label (dB)")
        if ax is not d:
            ax.set_xlim(-0.45, len(NOISE_CONDITIONS) - 0.7)  # room at the left for the panel letter
        plotting.letter(ax, panel)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    plotting.save(fig, figure)
    figure.with_suffix(".json").write_text(json.dumps(drawn, indent=1))
    print(f"wrote {out} and {figure}", flush=True)


if __name__ == "__main__":
    main()
