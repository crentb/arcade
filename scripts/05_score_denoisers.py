#!/usr/bin/env python3
"""
05_score_denoisers.py - score the trained gain networks on the test scenes.

Author: Cameron Renteria

Purpose
-------
Apply each trained network to every test scene at every noise level and measure the
same quantities as for the classical methods: the gain in signal-to-error ratio, the
score of the amplitude image, and how well brightness separates target from background.

Why this exists
---------------
One table, on one set of scenes, with one reference, for classical and learned methods
alike, so their numbers can be compared directly.

Inputs
------
--cache    folder written by 02_build_cache.py (uses test/)
--models   one or more folders written by 04_train_denoiser.py
--out      results folder (created; refused if it already holds results)
--threads  processor cores used by PyTorch (default 4)

Outputs
-------
<out>/learned_per_image.csv   one row per (scene, noise level, model)
<out>/learned_summary.csv     mean and standard deviation per (noise level, model)
The columns are the same as in the classical tables (see 03_classical_methods.py),
plus `output_signal_to_error_db` and the mean gain on and off the target.

Side effects / non-obvious behaviour
------------------------------------
* The noise power given to the network is estimated from each noisy image (median
  rule), never read from the label.
* The pulse-split model was trained on images made from half of the pulses and is
  applied here, unchanged, to full images.
* An output of all zeros would score exactly 0 dB signal-to-error ratio, which on these
  frames is already a large "gain". The columns `output_signal_to_error_db`,
  `gain_on_target` and `gain_off_target` are there to show that the networks do not
  win that way.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from arcade_isar import metrics
from arcade_isar.cache import Cache, noise_power_units
from arcade_isar.dataset import NOISE_LEVELS_DB
from arcade_isar.learning import denoiser

REFERENCE = "clutter_2.5mps"
FOOTPRINT_UNITS = 1.0  # clean power above -90 dBm counts as target
NAMES = {
    "supervised": "network, clean targets",
    "noise2noise": "network, noisy targets",
    "pulse_split": "network, one recording",
}


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", required=True)
    parser.add_argument("--models", required=True, nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "learned_summary.csv").exists():
        raise FileExistsError(f"{out} already holds results; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    # --- 2. Load the models ---------------------------------------------------------------
    models = {}
    for folder in args.models:
        model, record = denoiser.load(Path(folder) / "model.pt")
        models[NAMES.get(record.get("mode"), Path(folder).name)] = model
        print(
            f"loaded {folder}: mode {record.get('mode')}, saved at iteration {record.get('iteration')}",
            flush=True,
        )

    # --- 3. Score every model on every test scene and noise level ----------------------------
    cache = Cache(Path(args.cache) / "test")
    far = metrics.far_doppler_mask((266, 1200), guard_bins=30)
    rows, started = [], time.time()
    # Three nested loops: scenes, noise levels, models. For 160 scenes, 4 levels and
    # 3 models that is 1,920 denoised images:
    #   pass 1: scene 0, level -5, "network, clean targets"  -> one row of scores
    #   pass 2: scene 0, level -5, "network, noisy targets"  -> one row
    #   pass 3: scene 0, level -5, "network, one recording"  -> one row
    #   pass 4: scene 0, level  0, "network, clean targets"  -> ... and so on.
    for i, scene in enumerate(cache.scenes):
        reference = cache.get(i, REFERENCE)
        target = np.abs(reference) ** 2 > FOOTPRINT_UNITS
        for level in NOISE_LEVELS_DB:
            noisy = cache.get(i, f"noise_{level:+g}dB")
            noise = metrics.noise_power(noisy)
            for name, model in models.items():
                gain = denoiser.predict_gain(model, noisy, noise)
                estimate = noisy * gain
                rows.append(
                    dict(
                        scene=scene,
                        noise_label_db=level,
                        noise_floor_dbm=-80.0 - level,
                        method=name,
                        kind="learned",
                        noise_true=noise_power_units(level),
                        noise_estimated=noise,
                        input_signal_to_error_db=metrics.signal_to_error_db(noisy, reference),
                        output_signal_to_error_db=metrics.signal_to_error_db(estimate, reference),
                        gain_db=metrics.gain_db(estimate, noisy, reference),
                        gain_far_from_zero_doppler_db=metrics.gain_db(estimate, noisy, reference, far),
                        amplitude_signal_to_error_db=metrics.amplitude_signal_to_error_db(
                            np.abs(estimate) ** 2, reference
                        ),
                        detection_score=metrics.detection_score(np.abs(estimate) ** 2, target),
                        gain_on_target=float(gain[target].mean()) if target.any() else np.nan,
                        gain_off_target=float(gain[~target].mean()),
                    )
                )
        if (i + 1) % 20 == 0:
            print(f"  {i + 1} of {len(cache)} scenes ({time.time() - started:.0f} s)", flush=True)

    # --- 4. Write the tables ----------------------------------------------------------------
    per_image = pd.DataFrame(rows).sort_values(["noise_label_db", "method", "scene"])
    per_image.to_csv(out / "learned_per_image.csv", index=False)
    scores = [
        "input_signal_to_error_db",
        "output_signal_to_error_db",
        "gain_db",
        "gain_far_from_zero_doppler_db",
        "amplitude_signal_to_error_db",
        "detection_score",
        "gain_on_target",
        "gain_off_target",
    ]
    groups = ["noise_label_db", "noise_floor_dbm", "kind", "method"]
    summary = per_image.groupby(groups)[scores].agg(["mean", "std"]).round(3)
    summary.columns = [f"{score}_{statistic}" for score, statistic in summary.columns]
    summary = summary.reset_index()
    summary["n_scenes"] = per_image.groupby(groups).size().to_numpy()
    summary.to_csv(out / "learned_summary.csv", index=False)
    shown = [
        "noise_floor_dbm",
        "method",
        "gain_db_mean",
        "gain_db_std",
        "output_signal_to_error_db_mean",
        "detection_score_mean",
    ]
    print(summary[shown].to_string(index=False), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
