#!/usr/bin/env python3
"""
06_build_image_table.py - one row of measurements and one compact picture per image.

Author: Cameron Renteria

Purpose
-------
Read all 11,984 images once and store, for each, its labels, its estimated noise level
and peak, the physical measurements of `arcade_isar.features.describe`, and the
block-averaged picture of `arcade_isar.features.pooled_db`.

Why this exists
---------------
Classification, maneuver recognition, the self-organizing map and the overview plots
all work from this table and array, so the 60 gigabytes of raw files are read exactly
once.

Inputs
------
--data     folder holding the zip archives (default: the folder named by ARCADE_DATA)
--out      folder to create
--workers  reader processes (default 3)
--limit    read only the first N images (for a quick trial)

Outputs
-------
<out>/images.csv       labels, noise_dbm, peak_dbm and the named measurements, one row per image
<out>/pictures.npy     array (images, 133, 300) of 16-bit floats: decibels relative to -90 dBm
<out>/record.json      counts, names of the measurements, settings

Side effects / non-obvious behaviour
------------------------------------
* Row i of the table and slice i of the array describe the same image.
* Every image is measured the same way whatever its noise level: the measurements use
  one fixed power cut, 8 times the noise floor of the noisiest files (-66 dBm), and one
  fixed reference (-90 dBm); the pictures are clipped to -72 ... -40 dBm, whose lower
  end is 3 decibels above that worst noise floor. A cleaner image therefore does not
  look different just because more of its weak returns are visible.
* `noise_dbm` is each image's own estimated floor (median rule). The clutter files hold
  no receiver noise; there it reads the weak tail of the clutter.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from arcade_isar import features, metrics
from arcade_isar.cache import AMPLITUDE_SCALE, POWER_UNIT_DBM, noise_power_units
from arcade_isar.dataset import ImageArchive, read_image

WORST_NOISE_UNITS = noise_power_units(-5.0)  # noise floor of the noisiest files (-75 dBm), in cache units
CUT_UNITS = 8.0 * WORST_NOISE_UNITS  # fixed power cut of the measurements (-66 dBm)
PICTURE_RANGE_DB = (18.0, 50.0)  # clip of the compact pictures, decibels relative to -90 dBm


def work(job: tuple[int, str, str]) -> tuple[int, dict, np.ndarray]:
    """Worker: the measurements and the compact picture of one image."""
    i, archive_path, member = job
    image = read_image(archive_path, member, dtype=None) * AMPLITUDE_SCALE  # a power of 1 is now -90 dBm
    noise = metrics.noise_power(image)
    row = {
        "noise_dbm": 10 * np.log10(max(noise, 1e-12)) + POWER_UNIT_DBM,
        "peak_dbm": 10 * np.log10(np.max(np.abs(image) ** 2)) + POWER_UNIT_DBM,
    }
    row.update(features.describe(image, noise, cut_power=CUT_UNITS, reference_power=1.0))
    return i, row, features.pooled_db(image, 1.0, *PICTURE_RANGE_DB).astype(np.float16)


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "images.csv").exists():
        raise FileExistsError(f"{out} already holds a table")
    out.mkdir(parents=True, exist_ok=True)

    # --- 2. List the images -----------------------------------------------------------------
    data = ImageArchive(args.data)
    table = data.table if args.limit is None else data.table.iloc[: args.limit]
    table = table.reset_index(drop=True)
    jobs = [(i, str(data.archives[row.archive]), row.member) for i, row in enumerate(table.itertuples())]

    # --- 3. Measure every image ---------------------------------------------------------------
    # The worker processes hand results back in whatever order they finish, so each
    # result carries its row number i and is stored at that place:
    #   first result to arrive might be image 2  -> rows[2] and pictures[2] are filled
    #   the next might be image 0                -> rows[0] and pictures[0] are filled
    # When the loop ends every place is filled, in the order of the table.
    pictures = np.lib.format.open_memmap(
        out / "pictures.npy", mode="w+", dtype=np.float16, shape=(len(jobs), 133, 300)
    )
    rows: list[dict | None] = [None] * len(jobs)
    started = time.time()
    with Pool(args.workers) as pool:
        for done, (i, row, picture) in enumerate(pool.imap_unordered(work, jobs, chunksize=8)):
            rows[i] = row
            pictures[i] = picture
            if (done + 1) % 1000 == 0:
                print(f"  {done + 1} of {len(jobs)} images ({time.time() - started:.0f} s)", flush=True)
    pictures.flush()

    # --- 4. Write the table --------------------------------------------------------------------
    labels = table[
        [
            "vehicle",
            "maneuver",
            "direction",
            "impairment",
            "level",
            "image_number",
            "trajectory",
            "scene",
            "condition",
        ]
    ]
    measured = pd.concat([labels, pd.DataFrame(rows)], axis=1)
    measured.to_csv(out / "images.csv", index=False, float_format="%.6g")
    record = {
        "n_images": len(measured),
        "measurement_names": list(features.FEATURE_NAMES),
        "cut_power_dbm": 10 * np.log10(CUT_UNITS) + POWER_UNIT_DBM,
        "reference_power_dbm": POWER_UNIT_DBM,
        "picture_shape": [133, 300],
        "picture_meaning": "mean power over blocks of 2 range x 4 Doppler bins, decibels relative to -90 dBm, clipped to 18 ... 50",
        "seconds": round(time.time() - started),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(f"wrote {out}: {len(measured)} rows in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
