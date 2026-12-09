#!/usr/bin/env python3
"""
08_self_organizing_map.py - a self-organizing map of the image measurements.

Author: Cameron Renteria

Purpose
-------
Train a self-organizing map on the measurements of every image and save what the map
shows: how many images each node wins, which vehicle, maneuver and impairment dominates
each node and how purely, the map of distances between neighbouring nodes, and the
value of each measurement across the map.

Why this exists
---------------
The map is trained without labels. Colouring it afterwards by vehicle, maneuver or
noise level shows which of them the measurements actually organize by, and the value of
each measurement across the map shows which measurements carry that structure.

The settings of the map (its hyperparameters)
---------------------------------------------
--rows 14 --cols 20   280 nodes for 11,984 images: about 43 images per node, enough to
                      judge each node's majority label, with room for structure
--epochs 40           rounds through the data; the fit error is flat well before
neighbourhood radius  shrinks from 20 / 3 = 6.7 nodes to 0.6 node (set inside
                      `arcade_isar.self_organizing_map`)
Inputs are shifted and scaled column by column to a mean of 0 and a standard deviation
of 1, so that every measurement counts equally.

Inputs
------
--table   folder written by 06_build_image_table.py
--out     results folder (created; refused if it already holds results)

Outputs
-------
<out>/map.npz        weights, distances between neighbours, hit counts, and for each label
                     the majority class and purity of each node
<out>/map_nodes.csv  best-matching node (row, column) of every image
<out>/record.json    settings, errors of the map, purity for each label

Side effects / non-obvious behaviour
------------------------------------
"Purity" of a label is the share of images that sit on a node whose majority class is
their own. It is compared with the share of the largest class, which is what a map with
no structure at all would reach.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from arcade_isar.features import FEATURE_NAMES
from arcade_isar.self_organizing_map import SelfOrganizingMap, standardize


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rows", type=int, default=14)
    parser.add_argument("--cols", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "map.npz").exists():
        raise FileExistsError(f"{out} already holds results; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)

    # --- 2. Load the measurements and put them on a common scale ------------------------------
    table = pd.read_csv(Path(args.table) / "images.csv")
    names = list(FEATURE_NAMES)
    values, mean, std = standardize(table[names].to_numpy())
    print(
        f"{len(table)} images, {len(names)} measurements; map {args.rows} x {args.cols}, {args.epochs} epochs",
        flush=True,
    )

    # --- 3. Train the map -------------------------------------------------------------------------
    trained = SelfOrganizingMap(args.rows, args.cols).fit(values, epochs=args.epochs)
    fit_error, order_error = trained.quantization_error(values), trained.topographic_error(values)
    print(
        f"mean distance from an image to its node: {fit_error:.3f} (from {trained.history[0]:.3f} at the start);"
        f" share of images whose two nearest nodes are not neighbours: {order_error:.3f}",
        flush=True,
    )

    # --- 4. Read the map with the labels ------------------------------------------------------------
    nodes = trained.winners(values)
    arrays = dict(
        weights=trained.weights,
        neighbour_distance=trained.neighbour_distance(),
        hits=trained.hits(values),
        measurement_names=np.array(names),
        mean=mean,
        std=std,
    )
    purity = {}
    # One pass per kind of label. Pass 1 ("vehicle"): for every node, which vehicle do
    # most of its images show, and what share is that? Pass 2 does the same for the
    # maneuver, and so on. The map itself is the same in every pass; only the colouring
    # question changes.
    for label in ("vehicle", "maneuver", "impairment", "condition", "direction"):
        majority, share, classes = trained.class_map(values, table[label].to_numpy())
        arrays[f"majority_{label}"] = majority
        arrays[f"purity_{label}"] = share
        arrays[f"classes_{label}"] = np.array(classes)
        own_class = table[label].map({name: k for k, name in enumerate(classes)}).to_numpy()
        on_own_node = majority[nodes[:, 0], nodes[:, 1]] == own_class
        purity[label] = float(on_own_node.mean())
        print(
            f"  {label:10s}: {len(classes)} classes, {on_own_node.mean() * 100:.1f} % of images on a node of their own class",
            flush=True,
        )
    np.savez_compressed(out / "map.npz", **arrays)
    pd.DataFrame(dict(image=np.arange(len(table)), row=nodes[:, 0], col=nodes[:, 1])).to_csv(
        out / "map_nodes.csv", index=False
    )
    record = dict(
        rows=args.rows,
        cols=args.cols,
        epochs=args.epochs,
        n_images=len(table),
        measurements=names,
        fit_error=fit_error,
        fit_error_at_start=trained.history[0],
        order_error=order_error,
        purity=purity,
        share_of_largest_class={
            label: float(table[label].value_counts(normalize=True).max()) for label in purity
        },
    )
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
