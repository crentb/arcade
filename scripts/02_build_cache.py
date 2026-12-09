#!/usr/bin/env python3
"""
02_build_cache.py - copy the training, validation and test scenes into a fast cache.

Author: Cameron Renteria

Purpose
-------
Choose the scenes of the fixed split by direction (training: east and north;
validation: south; test: west) and store each under the four noise levels plus the
clean reference in one large array on disk.

Why this exists
---------------
The denoiser's training loop reads each image many times; the cache makes a read cost
microseconds instead of 40 milliseconds. Thinning the scenes (every second image of a
drive for training, a fixed random sample for validation and test) keeps the cache near
4 gigabytes.

Inputs
------
--data         folder holding the zip archives (default: the folder named by ARCADE_DATA)
--out          cache folder to create
--train-step   keep every n-th image of each training drive (default 2)
--n-val        validation scenes, sampled at random from the "south" drives (default 80)
--n-test       test scenes, sampled at random from the "west" drives (default 160)
--workers      reader processes (default 3)
--seed         seed of the random samples (default 0)

Outputs
-------
<out>/train, <out>/val, <out>/test   one cache each (images.f16 + index.json)
<out>/split.json                     the lists of scenes and the settings used

Side effects / non-obvious behaviour
------------------------------------
Reads about 3,000 images (15 gigabytes) from the zip files and writes about 4
gigabytes. Refuses to write into a folder that already holds a cache.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from arcade_isar import cache
from arcade_isar.dataset import NOISE_LEVELS_DB, ImageArchive
from arcade_isar.splits import DEFAULT_SPLIT, direction_masks

REFERENCE = "clutter_2.5mps"  # the clean reference: no receiver noise, weakest clutter


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--train-step", type=int, default=2)
    parser.add_argument("--n-val", type=int, default=80)
    parser.add_argument("--n-test", type=int, default=160)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    rng = np.random.default_rng(args.seed)

    # --- 2. Choose the scenes of each part ----------------------------------------------
    data = ImageArchive(args.data)
    one_row_per_scene = data.table[data.table["condition"] == REFERENCE]
    masks = direction_masks(one_row_per_scene)
    train = one_row_per_scene[masks["train"]]
    train_scenes = sorted(train[train["image_number"] % args.train_step == 0]["scene"])
    val_scenes = sorted(
        rng.choice(one_row_per_scene[masks["val"]]["scene"].to_numpy(), size=args.n_val, replace=False)
    )
    test_scenes = sorted(
        rng.choice(one_row_per_scene[masks["test"]]["scene"].to_numpy(), size=args.n_test, replace=False)
    )
    conditions = [f"noise_{level:+g}dB" for level in NOISE_LEVELS_DB] + [REFERENCE]
    parts = {"train": train_scenes, "val": val_scenes, "test": test_scenes}
    print(
        {name: len(scenes) for name, scenes in parts.items()},
        "scenes;",
        len(conditions),
        "conditions each",
        flush=True,
    )

    # --- 3. Build one cache per part ------------------------------------------------------
    # Three passes: "train" (380 scenes x 5 conditions = 1,900 images), then "val"
    # (80 x 5 = 400), then "test" (160 x 5 = 800).
    out.mkdir(parents=True, exist_ok=True)
    for name, scenes in parts.items():
        started = time.time()
        cache.build(data, list(scenes), conditions, out / name, workers=args.workers)
        print(f"{name}: {len(scenes)} scenes cached in {time.time() - started:.0f} s", flush=True)

    # --- 4. Record the split -----------------------------------------------------------------
    record = {
        "split_by_direction": {name: list(labels) for name, labels in DEFAULT_SPLIT.items()},
        "reference_condition": REFERENCE,
        "conditions": conditions,
        "train_step": args.train_step,
        "seed": args.seed,
        "scenes": {name: list(scenes) for name, scenes in parts.items()},
    }
    (out / "split.json").write_text(json.dumps(record, indent=1))
    print(f"wrote {out / 'split.json'}", flush=True)


if __name__ == "__main__":
    main()
