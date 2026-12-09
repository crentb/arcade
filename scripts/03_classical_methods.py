#!/usr/bin/env python3
"""
03_classical_methods.py - score the classical methods against the clean reference.

Author: Cameron Renteria

Purpose
-------
For every test scene and every noise level, apply each classical method and measure
(1) the gain in signal-to-error ratio over the noisy input and (2) how well pixel
brightness separates target pixels from background afterwards. The setting of each
method is chosen on the validation scenes and reported on the test scenes.

Why this exists
---------------
These numbers are the baseline every learned method is compared with, and they show
how much of the possible gain simple signal processing already captures. Two rows are
yardsticks that need the clean image: the ideal Wiener gain (true signal power known),
which filters and networks aim at, and the best real gain per pixel, the strict ceiling
for any method that only scales pixels.

Inputs
------
--cache    folder written by 02_build_cache.py (holds val/ and test/)
--data     folder holding the zip archives, for the neighbouring images of the
           averaging-in-time method (default: the folder named by ARCADE_DATA)
--out      results folder (created; refused if it already holds results)
--workers  processes (default 3)

Outputs
-------
<out>/classical_per_image.csv   one row per (scene, noise level, method)
<out>/classical_summary.csv     mean and standard deviation per (noise level, method)
<out>/classical_tuning.json     the settings tried on validation and the ones chosen

Columns of the tables
---------------------
noise_label_db                   the level in the file's folder name (-5, 0, +5, +10)
noise_floor_dbm                  the noise floor that label stands for (-75 ... -90)
input_signal_to_error_db         signal-to-error ratio of the noisy input, whole frame
gain_db                          signal-to-error ratio of the output minus that of the input
gain_far_from_zero_doppler_db    the same on columns more than 300 Hz from zero Doppler
amplitude_signal_to_error_db     score of the amplitude image (for methods that output power)
detection_score                  chance that a target pixel is brighter than a background pixel
peak_gain_db                     change in peak-to-noise ratio (matched weighting only)

Side effects / non-obvious behaviour
------------------------------------
* All powers are in cache units (1 = -90 dBm). The noise power handed to each method is
  estimated from the noisy image (median rule), as it would be in practice; the true
  value is recorded next to it.
* Methods that keep the phase are scored on the complex image; methods that average
  powers on the amplitude image. The two scores are in separate columns and are not
  interchangeable.
* The target footprint is every pixel whose clean power exceeds -90 dBm.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from arcade_isar import enhance, metrics
from arcade_isar.cache import AMPLITUDE_SCALE, Cache, noise_power_units
from arcade_isar.dataset import NOISE_LEVELS_DB, ImageArchive

REFERENCE = "clutter_2.5mps"
FOOTPRINT_UNITS = 1.0  # clean power above -90 dBm counts as target

# Settings tried on the validation scenes for each method that has one.
GRID = {
    "soft threshold": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],  # threshold in noise amplitudes
    "hard threshold": [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0],  # threshold in noise amplitudes
    "local Wiener": [
        (3, 5),
        (5, 9),
        (7, 15),
        (9, 21),
        (11, 31),
        (15, 41),
        (21, 61),
    ],  # window: range x Doppler bins
    "singular-value truncation": [0.9, 1.0, 1.1, 1.2, 1.35],  # margin above the noise edge
}

_ARCHIVES: dict[str, ImageArchive] = {}


def archive(data_dir: str | None) -> ImageArchive:
    """The indexed data set, opened once per worker process (indexing the zip files takes seconds)."""
    key = str(data_dir)
    if key not in _ARCHIVES:
        _ARCHIVES[key] = ImageArchive(data_dir)
    return _ARCHIVES[key]


def apply(method: str, setting, image: np.ndarray, noise: float) -> np.ndarray:
    """Run one phase-keeping method with one setting."""
    if method == "soft threshold":
        return enhance.soft_threshold(image, noise, setting)
    if method == "hard threshold":
        return enhance.hard_threshold(image, noise, setting)
    if method == "local Wiener":
        return enhance.local_wiener(image, noise, tuple(setting))
    if method == "singular-value truncation":
        return enhance.truncate_singular_values(image, noise, setting)
    if method == "wavelet shrinkage":
        return enhance.wavelet_shrink(image, noise)
    raise KeyError(method)


def tune_scene(i: int, cache_dir: str) -> list[dict]:
    """Validation worker: the gain of every setting on one scene, at all noise levels.

    Three nested loops. For validation scene i:
      pass 1: level -5, method "soft threshold", setting 1.5 -> one row with its gain
      pass 2: level -5, method "soft threshold", setting 2.0 -> one row
      ... all 7 settings, then the next method, then the next noise level:
      4 levels x (7 + 7 + 7 + 5 settings) = 104 rows per scene.
    """
    cache = Cache(cache_dir)
    reference = cache.get(i, REFERENCE)
    rows = []
    for level in NOISE_LEVELS_DB:
        noisy = cache.get(i, f"noise_{level:+g}dB")
        noise = metrics.noise_power(noisy)
        for method, settings in GRID.items():
            for setting in settings:
                output = apply(method, setting, noisy, noise)
                rows.append(
                    dict(
                        noise_label_db=level,
                        method=method,
                        setting=json.dumps(setting),
                        gain_db=metrics.gain_db(output, noisy, reference),
                    )
                )
    return rows


def score_scene(i: int, cache_dir: str, data_dir: str | None, chosen: dict) -> list[dict]:
    """Test worker: every method on one scene at every noise level."""
    cache = Cache(cache_dir)
    scene = cache.scenes[i]
    reference = cache.get(i, REFERENCE)
    target = np.abs(reference) ** 2 > FOOTPRINT_UNITS
    far = metrics.far_doppler_mask(reference.shape, guard_bins=30)
    data = archive(data_dir)
    trajectory, number = scene.rsplit("/image", 1)
    rows = []
    # One pass per noise level. Pass 1 (label -5, floor -75 dBm) reads the noisiest
    # version of the scene and scores every method on it; pass 2 does the same for the
    # 0 dB version, and so on up to +10 dB.
    for level in NOISE_LEVELS_DB:
        condition = f"noise_{level:+g}dB"
        noisy = cache.get(i, condition)
        noise = metrics.noise_power(noisy)
        common = dict(
            scene=scene,
            noise_label_db=level,
            noise_floor_dbm=-80.0 - level,
            noise_true=noise_power_units(level),
            noise_estimated=noise,
            input_signal_to_error_db=metrics.signal_to_error_db(noisy, reference),
            target_pixels=int(target.sum()),
        )

        def keeps_phase(name, output):
            rows.append(
                dict(
                    common,
                    method=name,
                    kind="keeps phase",
                    gain_db=metrics.gain_db(output, noisy, reference),
                    gain_far_from_zero_doppler_db=metrics.gain_db(output, noisy, reference, far),
                    amplitude_signal_to_error_db=metrics.amplitude_signal_to_error_db(
                        np.abs(output) ** 2, reference
                    ),
                    detection_score=metrics.detection_score(np.abs(output) ** 2, target),
                )
            )

        def averages_power(name, power):
            rows.append(
                dict(
                    common,
                    method=name,
                    kind="averages power",
                    gain_db=np.nan,
                    gain_far_from_zero_doppler_db=np.nan,
                    amplitude_signal_to_error_db=metrics.amplitude_signal_to_error_db(power, reference),
                    detection_score=metrics.detection_score(power, target),
                )
            )

        # --- methods that keep the phase (complex output) ---
        keeps_phase("noisy input", noisy)
        for method, setting in chosen.items():
            keeps_phase(method, apply(method, setting, noisy, noise))
        keeps_phase("wavelet shrinkage", apply("wavelet shrinkage", None, noisy, noise))
        keeps_phase(
            "ideal Wiener gain (true signal power)",
            enhance.ideal_wiener_gain(noisy, reference, noise_power_units(level)),
        )
        keeps_phase("best real gain per pixel (ceiling)", enhance.best_real_gain(noisy, reference))
        # --- methods that average powers (power output) ---
        averages_power("single image, noise subtracted", enhance.single_power(noisy, noise))
        averages_power("4 looks", enhance.looks_power(noisy, noise, 4))
        neighbours = []
        for other in (int(number) - 1, int(number) + 1):
            try:
                neighbours.append(
                    data.read_scene(f"{trajectory}/image{other:02d}", condition) * AMPLITUDE_SCALE
                )
            except KeyError:
                pass  # the drive starts or ends here
        if len(neighbours) == 2:
            averages_power("3 images in time", enhance.temporal_power([noisy] + neighbours, noise))
        # --- matched weighting: trades resolution for peak-to-noise ratio; scored by the peak only ---
        matched = enhance.matched_weighting(noisy)
        rows.append(
            dict(
                common,
                method="matched pulse weighting",
                kind="weights pulses",
                gain_db=np.nan,
                gain_far_from_zero_doppler_db=np.nan,
                amplitude_signal_to_error_db=np.nan,
                detection_score=metrics.detection_score(np.abs(matched) ** 2, target),
                peak_gain_db=metrics.peak_signal_to_noise_db(matched, noise)
                - metrics.peak_signal_to_noise_db(noisy, noise),
            )
        )
    return rows


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "classical_summary.csv").exists():
        raise FileExistsError(f"{out} already holds results; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    val_dir, test_dir = str(Path(args.cache) / "val"), str(Path(args.cache) / "test")

    # --- 2. Choose each method's setting on the validation scenes ----------------------------
    n_val = len(Cache(val_dir))
    with Pool(args.workers) as pool:
        rows = [
            r
            for chunk in pool.imap_unordered(partial(tune_scene, cache_dir=val_dir), range(n_val))
            for r in chunk
        ]
    tried = pd.DataFrame(rows).groupby(["method", "setting"])["gain_db"].mean().reset_index()
    chosen = {}
    # One pass per method: keep the setting with the highest mean gain over all
    # validation scenes and noise levels.
    #   pass 1 ("hard threshold"): of 2.5 ... 6.0 the best is kept
    #   pass 2 ("local Wiener"):   of the seven windows the best is kept, and so on.
    for method, group in tried.groupby("method"):
        best = group.loc[group["gain_db"].idxmax()]
        chosen[method] = json.loads(best["setting"])
        print(
            f"validation: {method:26s} best setting {best['setting']:9s} mean gain {best['gain_db']:.2f} dB",
            flush=True,
        )
    (out / "classical_tuning.json").write_text(
        json.dumps(
            {
                "mean_gain_db_per_setting": tried.to_dict("records"),
                "chosen": chosen,
                "n_validation_scenes": n_val,
            },
            indent=1,
        )
    )

    # --- 3. Score every method on the test scenes ---------------------------------------------
    n_test = len(Cache(test_dir))
    worker = partial(score_scene, cache_dir=test_dir, data_dir=args.data, chosen=chosen)
    with Pool(args.workers) as pool:
        rows = [r for chunk in pool.imap_unordered(worker, range(n_test)) for r in chunk]
    per_image = pd.DataFrame(rows).sort_values(["noise_label_db", "method", "scene"])
    per_image.to_csv(out / "classical_per_image.csv", index=False)

    # --- 4. Summarize -------------------------------------------------------------------------
    scores = [
        "input_signal_to_error_db",
        "gain_db",
        "gain_far_from_zero_doppler_db",
        "amplitude_signal_to_error_db",
        "detection_score",
        "peak_gain_db",
    ]
    groups = ["noise_label_db", "noise_floor_dbm", "kind", "method"]
    summary = per_image.groupby(groups)[scores].agg(["mean", "std"]).round(3)
    summary.columns = [f"{score}_{statistic}" for score, statistic in summary.columns]
    summary = summary.reset_index()
    summary["n_scenes"] = per_image.groupby(groups).size().to_numpy()
    summary.to_csv(out / "classical_summary.csv", index=False)
    shown = summary[
        ["noise_floor_dbm", "method", "input_signal_to_error_db_mean", "gain_db_mean", "detection_score_mean"]
    ]
    print(shown.to_string(index=False), flush=True)
    bias = 10 * np.log10(per_image["noise_estimated"] / per_image["noise_true"])
    print(
        f"noise estimate against truth: mean {bias.mean():+.3f} dB, worst {bias.abs().max():.3f} dB",
        flush=True,
    )
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
