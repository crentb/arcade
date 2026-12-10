#!/usr/bin/env python3
"""
17_remove_noise_then_measure.py - remove the noise from every noisy image first, then measure the vehicle.

Author: Cameron Renteria

Purpose
-------
Rebuild the drive table of 14_build_drive_table.py with one change: each image of the
four noise conditions is first passed through a noise-removal method, and the vehicle is
measured on the result. The method is either the local Wiener gain of the classical
study or one of the trained gain networks. The rows of the four clutter conditions,
which hold no receiver noise, are copied from the drive table unchanged.

Why this exists
---------------
Measured as stored, the full-size car is lost at the noisiest level (-5 dB): it is not
found at all in a quarter of its images, its measured length is off by a factor of
three, and its maneuvers are not recognized (docs/RESULTS.md, findings 18 and 20). The
first half of this project raises the signal-to-noise ratio of exactly those images.
This step joins the two halves: does removing the noise first bring the car back? The
output has the layout of the drive table, so 15_recognize_maneuver_from_drives.py runs
on it unchanged.

Inputs
------
--table    folder written by 14_build_drive_table.py (its rows for the clutter conditions
           are copied; its rows for the noise conditions are measured again)
--method   wiener | network
--model    for --method network: a folder written by 04_train_denoiser.py
--window   for --method wiener: range bins and Doppler bins of its window (default 11 31,
           the window that 03_classical_methods.py chose on its validation scenes)
--data     folder holding the zip archives (default: the folder named by ARCADE_DATA)
--out      folder to create
--workers  processes (default 4; each uses one processor core)
--limit    measure only the first N noisy images again (for a quick trial)

Outputs
-------
<out>/images.csv                  the drive table, with the noise conditions measured after noise removal;
                                  two more columns: background_dbm (level of the averaged power away from
                                  the vehicle, after noise removal) and stored_background_over_noise
<out>/agreement.csv               the size check of step 14: extents against the cleanest file, per vehicle
                                  and condition
<out>/agreement_by_direction.csv  the same check per vehicle, condition and direction (see the last note below)
<out>/record.json                 the method and its settings, counts, both checks

Side effects / non-obvious behaviour
------------------------------------
* The noise power handed to the method is estimated from the stored image (median
  rule), never read from the label, as in 05_score_denoisers.py.
* After noise removal the background of an image is no longer noise of a known level,
  and most single pixels are close to zero. The level that `describe_target` subtracts
  is therefore the median of the averaged power (`features.background_power`). For the
  stored images that median is close to their noise power; the column
  stored_background_over_noise holds the ratio of the two, as a check, and the record
  its median, lowest and highest value.
* In practice the background after noise removal lies far below -90 dBm, so every image
  is measured to the one fixed depth of step 14, -88.3 dBm, like the files without noise.
* The gain networks were trained on images of the drives from the east and the north,
  tuned on the south and never shown the west (02_build_cache.py). A network could do
  better on images it was trained on; agreement_by_direction.csv lets that be checked.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from arcade_isar import drives as drive_tools
from arcade_isar import enhance, features, metrics
from arcade_isar.cache import AMPLITUDE_SCALE, POWER_UNIT_DBM, noise_power_units
from arcade_isar.dataset import ImageArchive, read_image

# The noise floor of the cleanest noisy files (-90 dBm): 1.0 in the units used here.
FLOOR_UNITS = noise_power_units(10.0)
CUT_FACTOR = features.cut_factor(features.SMOOTHING_WINDOW[0] * features.SMOOTHING_WINDOW[1])
# The names of the three trainings, as in 05_score_denoisers.py.
NETWORK_NAMES = {
    "supervised": "network, clean targets",
    "noise2noise": "network, noisy targets",
    "pulse_split": "network, one recording",
}
# What each worker process keeps in memory: the settings and, for a network, the model.
_WORKER: dict = {}


def _start_worker(method: str, window: tuple[int, int], model_file: str | None) -> None:
    """Called once in each worker process: remember the method and load the network if there is one."""
    _WORKER.update(method=method, window=window, model=None)
    if method == "network":
        import torch  # imported here so that the Wiener method needs no PyTorch

        from arcade_isar.learning import denoiser

        torch.set_num_threads(1)  # one core per worker; the workers together use them all
        _WORKER["model"] = denoiser.load(model_file)[0]


def decibels_dbm(power_units: float) -> float:
    """A power in the units used here (1 = -90 dBm) as dBm; powers of zero are held at a very low value."""
    return float(10 * np.log10(max(power_units, 1e-12)) + POWER_UNIT_DBM)


def work(job: tuple[int, str, str]) -> tuple[int, dict]:
    """Worker: remove the noise from one image and measure the vehicle on the result."""
    i, archive_path, member = job
    image = read_image(archive_path, member, dtype=None) * AMPLITUDE_SCALE  # a power of 1 is now -90 dBm
    noise = metrics.noise_power(image)  # of the stored image, from its median
    if _WORKER["method"] == "wiener":
        cleaned = enhance.local_wiener(image, noise, _WORKER["window"])
    else:
        from arcade_isar.learning import denoiser

        cleaned = image * denoiser.predict_gain(_WORKER["model"], image, noise)
    background = features.background_power(cleaned)  # what is left of the noise, away from the vehicle
    row = {
        "noise_dbm": decibels_dbm(noise),
        "peak_dbm": decibels_dbm(float(np.max(np.abs(cleaned) ** 2))),
        # The cut applied to the vehicle's own power in this image (see `features.target_excess`).
        "cut_dbm": decibels_dbm(max((CUT_FACTOR - 1.0) * background, CUT_FACTOR * FLOOR_UNITS)),
        "background_dbm": decibels_dbm(background),
        "stored_background_over_noise": features.background_power(image) / noise,
    }
    row.update(features.describe_target(cleaned, background, floor_power=FLOOR_UNITS, reference_power=1.0))
    return i, row


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--table", required=True)
    parser.add_argument("--method", required=True, choices=["wiener", "network"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--window", type=int, nargs=2, default=[11, 31])
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "images.csv").exists():
        raise FileExistsError(f"{out} already holds a table")
    if args.method == "network" and args.model is None:
        parser.error("--method network needs --model")
    out.mkdir(parents=True, exist_ok=True)

    # --- 2. The method and its settings ---------------------------------------------------
    model_file = None
    if args.method == "wiener":
        name = "local Wiener"
        settings = {"method": name, "window_range_x_doppler": list(args.window)}
    else:
        from arcade_isar.learning import denoiser

        model_file = str(Path(args.model) / "model.pt")
        training = denoiser.load(model_file)[1]  # the record saved with the weights
        name = NETWORK_NAMES.get(training.get("mode"), Path(args.model).name)
        settings = {
            "method": name,
            "training_mode": training.get("mode"),
            "weights_saved_at_iteration": training.get("iteration"),
            "trained_on_directions": ["east", "north"],
            "tuned_on_direction": "south",
            "never_shown_direction": "west",
        }
    settings.update(
        smoothing_window_range_x_doppler=list(features.SMOOTHING_WINDOW),
        cut_factor=CUT_FACTOR,
        smallest_group_kept_px=features.MIN_GROUP_PX,
        fixed_depth_dbm=decibels_dbm(CUT_FACTOR * FLOOR_UNITS),
    )
    print(f"settings: {settings}", flush=True)

    # --- 3. The drive table as stored, and where each of its noisy images is ----------------
    stored = pd.read_csv(Path(args.table) / "images.csv")
    data = ImageArchive(args.data)
    place = data.table.set_index(["scene", "condition"])  # (scene, condition) -> archive and member
    noisy_rows = np.flatnonzero(stored["impairment"].to_numpy() == "noise")
    if args.limit is not None:
        noisy_rows = noisy_rows[: args.limit]
    jobs = []
    for i in noisy_rows:
        found = place.loc[(stored.at[i, "scene"], stored.at[i, "condition"])]
        jobs.append((int(i), str(data.archives[found.archive]), found.member))
    print(f"{len(stored)} rows; {len(jobs)} noisy images are measured again after noise removal", flush=True)

    # --- 4. Remove the noise and measure ------------------------------------------------------
    # The worker processes hand results back in whatever order they finish; each result
    # carries the number i of its row in the table and is stored under that number:
    #   first result to arrive might be row 5,994 -> rows[5994] is filled
    #   the next might be row 5,992               -> rows[5992] is filled
    rows: dict[int, dict] = {}
    started = time.time()
    with Pool(
        args.workers, initializer=_start_worker, initargs=(args.method, tuple(args.window), model_file)
    ) as pool:
        for done, (i, row) in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            rows[i] = row
            if (done + 1) % 500 == 0:
                print(f"  {done + 1} of {len(jobs)} images ({time.time() - started:.0f} s)", flush=True)

    # --- 5. Put the new measurements in place of the stored ones -------------------------------
    # The two new columns exist only for the rows measured again; elsewhere they stay empty.
    measured = stored.copy()
    measured["background_dbm"] = np.nan
    measured["stored_background_over_noise"] = np.nan
    again = pd.DataFrame.from_dict(rows, orient="index")
    measured.loc[again.index, again.columns] = again
    measured.to_csv(out / "images.csv", index=False, float_format="%.6g")

    # --- 6. The two checks of step 14, and the second one per direction ---------------------------
    found_table = drive_tools.found_summary(measured)
    print(found_table.to_string(), flush=True)
    agreement = drive_tools.extent_agreement(measured)
    agreement.to_csv(out / "agreement.csv", index=False, float_format="%.4f")
    print(agreement.round(3).to_string(index=False), flush=True)
    by_direction = drive_tools.extent_agreement(measured, by=("vehicle", "condition", "direction"))
    by_direction.to_csv(out / "agreement_by_direction.csv", index=False, float_format="%.4f")
    ratio = again["stored_background_over_noise"].to_numpy()
    background_check = {
        "median": float(np.median(ratio)),
        "lowest": float(ratio.min()),
        "highest": float(ratio.max()),
    }
    print(f"background of the stored noisy images over their noise power: {background_check}", flush=True)
    print(
        "background after noise removal, dBm, median per condition: "
        + str(measured.loc[again.index].groupby("condition")["background_dbm"].median().round(1).to_dict()),
        flush=True,
    )

    record = {
        "n_images": len(measured),
        "n_measured_after_noise_removal": len(again),
        "n_copied_from_the_drive_table": len(measured) - len(again),
        "settings": settings,
        "pixels_kept": {
            f"{vehicle} / {condition}": {
                "median_pixels": float(r.median_pixels),
                "share_not_found": float(r.share_not_found),
            }
            for (vehicle, condition), r in found_table.iterrows()
        },
        "extent_agreement_with_the_cleanest_file": agreement.round(4).to_dict(orient="records"),
        "stored_background_over_noise": background_check,
        "background_after_noise_removal_dbm_median": {
            condition: float(value)
            for condition, value in measured.loc[again.index]
            .groupby("condition")["background_dbm"]
            .median()
            .items()
        },
        "seconds": round(time.time() - started),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(f"wrote {out}: {len(again)} images measured again in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
