#!/usr/bin/env python3
"""
07_recognize.py - recognize the vehicle or the maneuver, and measure the leak of a random split.

Author: Cameron Renteria

Purpose
-------
For one task (--task vehicle: truck or full-size car; --task maneuver: left turn, right
turn, U-turn or straight), train classical models on the image measurements and a small
convolutional network on the compact pictures, under two protocols:
  held-out direction   four rounds; every image of one direction label is tested by
                       models that never saw that direction
  random images        70 % of all images for training, 30 % for testing (the usual
                       protocol; near-copies of each test image sit in the training set)
and report the accuracy for each noise and clutter condition. The maneuver task adds a
third protocol, held-out vehicle: learn the maneuvers from one vehicle and recognize
them on the other.

Why this exists
---------------
The difference between the two protocols is the part of a reported accuracy that comes
from memorizing drives instead of recognizing vehicles. For the maneuver task the script
also combines the answers for all images of a drive into one answer by majority vote.

The models and their settings (hyperparameters)
-----------------------------------------------
logistic regression      a straight-line boundary between the classes. C = 1: the usual
                         strength of the pull that keeps its weights small.
support vector machine   a curved boundary built from bell-shaped similarity to the
                         training images. C = 3: allows a slightly tighter fit than the
                         default of 1; the width of the bell is set from the data
                         ("scale").
random forest            300 decision trees, each grown on a random resample of the
                         training images; the trees vote. More trees only smooth the
                         vote; 300 is past the point where the answer changes.
convolutional network    `arcade_isar.learning.classifier` (its docstring lists every
                         setting): 6 epochs, batches of 64, learning rate up to 0.003.
The three classical models see each measurement shifted to a mean of 0 and scaled to a
standard deviation of 1, with the shift and scale computed from the training rows only.

Inputs
------
--table   folder written by 06_build_image_table.py
--task    vehicle | maneuver
--out     results folder (created; refused if it already holds results)
--epochs  passes through the training pictures for the network (default 6)
--seed    seed of the random split, the forest and the network (default 0)
--skip-network  classical models only (fast; the table then needs no pictures)

Outputs
-------
<out>/predictions.csv   one row per (protocol, model, test image): truth, prediction, round
<out>/accuracy.csv      accuracy per (protocol, model, condition), and overall
<out>/drives.csv        (maneuver task) accuracy of the majority vote per drive
<out>/record.json       settings, class names, counts, drives shared by each protocol

Side effects / non-obvious behaviour
------------------------------------
Measurements and pictures use one fixed power cut for every image (see
06_build_image_table.py), so a cleaner image does not look different merely because
more of its weak returns clear its own noise.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from arcade_isar import splits
from arcade_isar.features import FEATURE_NAMES

CLASSICAL_SETTINGS = {
    "logistic regression": {"C": 1.0, "max_iter": 2000},
    "support vector machine": {"C": 3.0, "kernel": "rbf", "gamma": "scale"},
    "random forest": {"n_estimators": 300},
}


def classical_models(seed: int) -> dict:
    """The three classical classifiers, freshly made (see the module notes for their settings)."""
    return {
        "logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(**CLASSICAL_SETTINGS["logistic regression"])
        ),
        "support vector machine": make_pipeline(
            StandardScaler(), SVC(**CLASSICAL_SETTINGS["support vector machine"])
        ),
        "random forest": RandomForestClassifier(
            **CLASSICAL_SETTINGS["random forest"], n_jobs=3, random_state=seed
        ),
    }


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--task", required=True, choices=["vehicle", "maneuver"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "accuracy.csv").exists():
        raise FileExistsError(f"{out} already holds results; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)

    # --- 2. Load the table ------------------------------------------------------------------
    table = pd.read_csv(Path(args.table) / "images.csv")
    # The pictures feed only the network; a table without them (the drive table of step
    # 14) can still be used with --skip-network.
    pictures = None if args.skip_network else np.load(Path(args.table) / "pictures.npy", mmap_mode="r")
    classes = sorted(table[args.task].unique())
    labels = (
        table[args.task].map({name: k for k, name in enumerate(classes)}).to_numpy()
    )  # class names -> 0, 1, ...
    measurements = table[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    print(
        f"task {args.task}: classes {classes}, {len(table)} images, {measurements.shape[1]} measurements each",
        flush=True,
    )
    print(f"settings of the classical models: {CLASSICAL_SETTINGS}", flush=True)

    # --- 3. The protocols: each is a list of rounds (name, training rows, test rows) ---------
    protocols = {
        "held-out direction": list(splits.leave_one_direction_out(table)),
        "random images": [("random", *splits.random_image_split(len(table), 0.3, args.seed))],
    }
    if args.task == "maneuver":
        protocols["held-out vehicle"] = list(splits.leave_one_out(table, "vehicle"))
    shared = {
        name: [splits.shared_groups(table, train, test) for _, train, test in rounds]
        for name, rounds in protocols.items()
    }
    print(f"drives on both sides of a split: {shared}", flush=True)

    # --- 4. Train and predict ---------------------------------------------------------------------
    rows, started = [], time.time()

    def keep(protocol, model, held_out, test, predicted):
        for i, answer in zip(test, predicted):
            rows.append(
                dict(
                    protocol=protocol,
                    model=model,
                    held_out=held_out,
                    image=int(i),
                    truth=int(labels[i]),
                    predicted=int(answer),
                )
            )

    # Three nested loops: protocols, rounds, models. The first passes:
    #   pass 1: "held-out direction", round "east", logistic regression: fit on the
    #           roughly 9,000 rows whose direction is north, south or west; predict the
    #           roughly 3,000 east rows; keep truth and prediction of each
    #   pass 2: the same round, support vector machine
    #   pass 3: the same round, random forest
    #   pass 4: the same round, the network (trained on the pictures of the same rows)
    #   pass 5: round "north", logistic regression ... and so on through all rounds,
    #   then the single round of "random images".
    for protocol, rounds in protocols.items():
        for held_out, train, test in rounds:
            for name, model in classical_models(args.seed).items():
                model.fit(measurements[train], labels[train])
                predicted = model.predict(measurements[test])
                keep(protocol, name, held_out, test, predicted)
                print(
                    f"  {protocol} / {held_out} / {name}: {np.mean(predicted == labels[test]):.4f} ({time.time() - started:.0f} s)",
                    flush=True,
                )
            if not args.skip_network:
                from arcade_isar.learning import classifier

                train_sorted, test_sorted = np.sort(train), np.sort(
                    test
                )  # reading the array in order is faster
                print(f"  {protocol} / {held_out} / network: training on {len(train)} pictures", flush=True)
                network, _ = classifier.train(
                    np.asarray(pictures[train_sorted]),
                    labels[train_sorted],
                    len(classes),
                    epochs=args.epochs,
                    seed=args.seed,
                    log=lambda text: print(text, flush=True),
                )
                predicted = classifier.predict(network, np.asarray(pictures[test_sorted])).argmax(1)
                keep(protocol, "convolutional network", held_out, test_sorted, predicted)
                print(
                    f"  {protocol} / {held_out} / network: {np.mean(predicted == labels[test_sorted]):.4f} ({time.time() - started:.0f} s)",
                    flush=True,
                )

    # --- 5. Accuracy tables ---------------------------------------------------------------------
    predictions = pd.DataFrame(rows)
    described = table[
        ["vehicle", "maneuver", "direction", "condition", "impairment", "level", "trajectory", "image_number"]
    ]
    predictions = predictions.join(described, on="image")
    predictions["correct"] = predictions["truth"] == predictions["predicted"]
    predictions.to_csv(out / "predictions.csv", index=False)
    by_condition = (
        predictions.groupby(["protocol", "model", "condition"])["correct"].agg(["mean", "size"]).reset_index()
    )
    overall = (
        predictions.groupby(["protocol", "model"])["correct"]
        .agg(["mean", "size"])
        .reset_index()
        .assign(condition="all")
    )
    accuracy = pd.concat([by_condition, overall]).rename(columns={"mean": "accuracy", "size": "n_test"})
    accuracy.to_csv(out / "accuracy.csv", index=False)
    print(
        accuracy.pivot_table(index=["protocol", "model"], columns="condition", values="accuracy")
        .round(4)
        .to_string(),
        flush=True,
    )

    # --- 6. One answer per drive (majority vote over its images) -------------------------------
    if args.task == "maneuver":
        # Each group is one drive under one condition (about 47 images). Its vote is the
        # answer given most often, for example 30 x "left turn", 12 x "U-turn",
        # 5 x "straight" -> "left turn".
        per_drive = (
            predictions.groupby(["protocol", "model", "trajectory", "condition"])
            .agg(
                truth=("truth", "first"),
                vote=("predicted", lambda answers: answers.value_counts().idxmax()),
                n=("correct", "size"),
            )
            .reset_index()
        )
        per_drive["correct"] = per_drive["truth"] == per_drive["vote"]
        drives = per_drive.groupby(["protocol", "model"])["correct"].agg(["mean", "size"]).reset_index()
        drives = drives.rename(columns={"mean": "drive_accuracy", "size": "n_drives"})
        drives.to_csv(out / "drives.csv", index=False)
        print(drives.to_string(index=False), flush=True)

    record = dict(
        task=args.task,
        classes=classes,
        n_images=len(table),
        classical_settings=CLASSICAL_SETTINGS,
        network_settings=dict(
            epochs=args.epochs, batch=64, learning_rate=3e-3, weight_decay=1e-4, dropout=0.2, width=16
        ),
        seed=args.seed,
        drives_shared_between_train_and_test=shared,
        seconds=round(time.time() - started),
    )
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
