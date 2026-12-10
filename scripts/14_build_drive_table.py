#!/usr/bin/env python3
"""
14_build_drive_table.py - measure every image so that a weak vehicle can be followed through its drive.

Author: Cameron Renteria

Purpose
-------
Read all 11,984 images once more and measure each with `arcade_isar.features.describe_target`:
the power is averaged over 7 range bins x 15 Doppler bins, kept where it exceeds a cut
set just above the image's own noise, and cleared of small isolated groups of pixels.
The result is one row per image with the same named measurements as the table of
06_build_image_table.py.

Why this exists
---------------
The table of step 06 measures above one fixed power cut, -66 dBm, chosen so that the
noisiest files are safe. The full-size car is a weak target: its strongest pixel is
typically at -59 dBm, so only about ten of its pixels clear that cut, and in a third of
its images five or fewer do. Its measured size and shape are then set by a handful of
pixels. To follow a vehicle through a drive (15_recognize_maneuver_from_drives.py) its
size has to be measured in every image and has to come out the same whatever the noise
level; this table is built for that.

How the recipe was chosen
-------------------------
By one rule, on a sample of 93 scenes read under all eight conditions: the range
extent and the Doppler extent of a vehicle should be the same in a degraded file as in
the cleanest file of the same scene. Averaging windows of 3 x 5, 5 x 9 and 7 x 15
pixels were compared, each with and without the removal of small groups; 7 x 15 with
groups under 105 pixels removed changed the car's extents least down to the 0 dB noise
level. That comparison was a preliminary one and is not among the repository's
results; what this script keeps is the check of the chosen recipe on every scene
(agreement.csv, described under Outputs). No recipe measured the car reliably at the
-5 dB level, where most of its body lies below the noise.

Inputs
------
--data     folder holding the zip archives (default: the folder named by ARCADE_DATA)
--out      folder to create
--workers  reader processes (default 3)
--limit    read only the first N images (for a quick trial)

Outputs
-------
<out>/images.csv      labels, noise_dbm, peak_dbm, cut_dbm and the named measurements, one row per image
<out>/agreement.csv   per vehicle and condition: how far the range and Doppler extents are from
                      those of the same scenes in the cleanest file (the 2.5 m/s clutter file):
                      median and 90th percentile of the error, and the share of scenes far off
<out>/record.json     counts, names of the measurements, settings of the recipe, both checks

Side effects / non-obvious behaviour
------------------------------------
* The image's own noise power is subtracted from the averaged power, and what is left
  (the vehicle's own power) is kept where it exceeds the larger of two cuts: 0.47 x the
  noise power (the mean of 105 noise pixels exceeds its own mean by that much once in
  100,000 pixels), and -88.3 dBm, which is 1.47 x the noise floor of the cleanest noisy
  files (-90 dBm). The second cut is one fixed depth: it applies to the files without
  receiver noise (the clutter files) and to the +10 dB and +5 dB noise files, so all of
  them are measured equally deep into the vehicle. It lies several decibels above the
  mean level of the ground clutter at zero Doppler (about -95 to -100 dBm where it was
  measured).
* A first version of this step cut the averaged power itself at 1.47 x the noise. It
  measured the +10 dB files 5 dB deeper into the vehicle than the clean files of the
  same scenes, and their extents disagreed; subtracting the noise first removed that.
* `area_px` is the number of pixels kept; 0 means the vehicle was not found in that
  image, and the later steps then leave the image out.
* Positions and extents are in bins, as in step 06, and are blurred by the averaging
  window: the kept region reaches up to 3 range bins and 7 Doppler bins beyond the
  vehicle on each side.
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

# The noise floor of the cleanest noisy files (-90 dBm), which is 1.0 in the units used here
# (a power of 1 is -90 dBm). CUT_FACTOR times this is the fixed depth no file is measured below.
FLOOR_UNITS = noise_power_units(10.0)
# The cut as a multiple of the noise power, for the window and the false-alarm chance of the recipe.
CUT_FACTOR = features.cut_factor(features.SMOOTHING_WINDOW[0] * features.SMOOTHING_WINDOW[1])
CLEANEST = "clutter_2.5mps"  # the condition without receiver noise and with the weakest clutter
FAR_OFF = 0.5  # an extent counts as far off when its error exceeds this: a factor of 1.65


def work(job: tuple[int, str, str]) -> tuple[int, dict]:
    """Worker: the measurements of one image."""
    i, archive_path, member = job
    image = read_image(archive_path, member, dtype=None) * AMPLITUDE_SCALE  # a power of 1 is now -90 dBm
    noise = metrics.noise_power(image)  # the image's own noise power, from its median
    row = {
        "noise_dbm": 10 * np.log10(max(noise, 1e-12)) + POWER_UNIT_DBM,
        "peak_dbm": 10 * np.log10(np.max(np.abs(image) ** 2)) + POWER_UNIT_DBM,
        # The cut applied to the vehicle's own power in this image (see `features.target_excess`).
        "cut_dbm": 10 * np.log10(max((CUT_FACTOR - 1.0) * noise, CUT_FACTOR * FLOOR_UNITS)) + POWER_UNIT_DBM,
    }
    row.update(features.describe_target(image, noise, floor_power=FLOOR_UNITS, reference_power=1.0))
    return i, row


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
    settings = {
        "smoothing_window_range_x_doppler": list(features.SMOOTHING_WINDOW),
        "false_alarm_chance_per_pixel": features.FALSE_ALARM,
        "cut_factor": CUT_FACTOR,
        "smallest_group_kept_px": features.MIN_GROUP_PX,
        "fixed_depth_dbm": float(10 * np.log10(CUT_FACTOR * FLOOR_UNITS) + POWER_UNIT_DBM),
        "reference_power_dbm": POWER_UNIT_DBM,
    }
    print(f"{len(jobs)} images; settings of the recipe: {settings}", flush=True)

    # --- 3. Measure every image ---------------------------------------------------------------
    # The worker processes hand results back in whatever order they finish, so each
    # result carries its row number i and is stored at that place:
    #   first result to arrive might be image 5  -> rows[5] is filled
    #   the next might be image 0                -> rows[0] is filled
    # When the loop ends every place is filled, in the order of the table.
    rows: list[dict | None] = [None] * len(jobs)
    started = time.time()
    with Pool(args.workers) as pool:
        for done, (i, row) in enumerate(pool.imap_unordered(work, jobs, chunksize=8)):
            rows[i] = row
            if (done + 1) % 1000 == 0:
                print(f"  {done + 1} of {len(jobs)} images ({time.time() - started:.0f} s)", flush=True)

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

    # --- 5. A first check, printed and kept: is each vehicle found under each condition? -------
    # For every vehicle and condition: the median number of pixels kept, and the share of
    # images in which nothing was kept (the vehicle was not found).
    found = (
        measured.assign(not_found=measured["area_px"] == 0)
        .groupby(["vehicle", "condition"])
        .agg(median_pixels=("area_px", "median"), share_not_found=("not_found", "mean"))
        .round(3)
    )
    print(found.to_string(), flush=True)

    # --- 6. A second check: does a vehicle come out the same size under every condition? -------
    # Every scene exists under all eight conditions, with the same vehicle at the same instant.
    # The extents measured in a degraded file are compared with those measured in the
    # cleanest file of the same scene:
    #     error = | natural logarithm of (extent in the degraded file / extent in the cleanest file) |
    # 0 means the same size, 0.1 about 10 % off, 0.69 a factor of two. One pass per vehicle
    # and condition; for example
    #   pass 1: car, 10 m/s clutter: its 749 scenes against the same 749 scenes at 2.5 m/s
    #   pass 2: car, 5 m/s clutter ... and so on; the cleanest condition itself is skipped.
    cleanest = measured[measured["condition"] == CLEANEST].set_index("scene")
    agreement_rows = []
    for (vehicle, condition), part in measured.groupby(["vehicle", "condition"]):
        if condition == CLEANEST:
            continue
        part = part.set_index("scene")
        reference = cleanest.loc[part.index]  # the same scenes, in the same order
        both = (part["area_px"].to_numpy() > 0) & (reference["area_px"].to_numpy() > 0)
        row = dict(vehicle=vehicle, condition=condition, scenes=len(part), share_found_in_both=both.mean())
        for name in ("range_extent", "doppler_extent"):
            error = np.abs(np.log(part[name].to_numpy()[both] / reference[name].to_numpy()[both]))
            row[f"{name}_median_error"] = np.median(error)
            row[f"{name}_90th_percentile_error"] = np.percentile(error, 90)
            # The share of scenes that are far off: an error above 0.5 is a factor of 1.65.
            row[f"{name}_share_far_off"] = np.mean(error > FAR_OFF)
        agreement_rows.append(row)
    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(out / "agreement.csv", index=False, float_format="%.4f")
    print(agreement.round(3).to_string(index=False), flush=True)
    record = {
        "n_images": len(measured),
        "measurement_names": list(features.FEATURE_NAMES),
        "settings": settings,
        "pixels_kept": {
            f"{vehicle} / {condition}": {
                "median_pixels": float(r.median_pixels),
                "share_not_found": float(r.share_not_found),
            }
            for (vehicle, condition), r in found.iterrows()
        },
        "extent_agreement_with_the_cleanest_file": agreement.round(4).to_dict(orient="records"),
        "seconds": round(time.time() - started),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(f"wrote {out}: {len(measured)} rows in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
