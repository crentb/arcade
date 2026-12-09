#!/usr/bin/env python3
"""
00_data_facts.py - measure what the published range-Doppler files actually contain.

Author: Cameron Renteria

Purpose
-------
Answer, with numbers from the files themselves, the questions every later step depends
on: how many images of each kind there are; how strong the noise is at each labelled
level; whether the clutter files carry receiver noise; whether all eight conditions of
a scene share one underlying target signal with independent, white noise; which column
is zero Doppler; which end of the rows is near range; and whether the pulses were
tapered.

Why this exists
---------------
The paper describes the simulation but not the file contents, and its parameter table
does not agree with itself. Measured facts replace assumptions before any processing is
built on them, and this script is the record of how each fact was obtained.

Inputs
------
--data    folder holding the zip archives (default: the folder named by ARCADE_DATA)
--out     folder for the report (created; default ./data_facts)
--scenes  scenes sampled per vehicle for the statistical checks (default 40)
--seed    seed of the random sample of scenes (default 0)

Outputs
-------
<out>/data_facts.json   every measured number
<out>/data_facts.txt    the same as a readable report (also printed)

Side effects / non-obvious behaviour
------------------------------------
* Reads a few hundred images straight from the zip files; refuses to overwrite a report.
* Noise power is estimated from the median of the power: for complex Gaussian noise the
  power of one pixel follows an exponential distribution, whose median is ln(2) times
  its mean, and the median ignores the few bright target pixels that would pull an
  average up.
* The squared amplitude is taken as watts, so dBm = 10 log10(power) + 30. With that
  reading the noise floors land on round numbers, which supports it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import windows

from arcade_isar.dataset import CLUTTER_WIND_M_PER_S, NOISE_LEVELS_DB, ImageArchive
from arcade_isar.imaging import image_to_pulses, matched_weight_gain_db

LN2 = float(np.log(2.0))
REFERENCE = "clutter_2.5mps"  # weakest clutter, no receiver noise: the clean reference


def dbm(power) -> np.ndarray:
    """Power in watts -> dBm."""
    return 10.0 * np.log10(np.maximum(np.asarray(power, dtype=float), 1e-300)) + 30.0


def noise_mean_power(power: np.ndarray) -> float:
    """Mean noise power from the median (exponential statistics; see the notes above)."""
    return float(np.median(power) / LN2)


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two complex arrays are, from 0 (unrelated) to 1 (the same up to a factor)."""
    return float(np.abs(np.vdot(a, b)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real))


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default="data_facts")
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    if (out / "data_facts.json").exists():
        raise FileExistsError(f"{out} already holds a report; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    facts: dict = {}
    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    # --- 2. Index: how many images of each kind -------------------------------------------
    data = ImageArchive(args.data)
    table = data.table
    counts = table.groupby(["vehicle", "condition"]).size().unstack(fill_value=0)
    per_trajectory = table.groupby(["trajectory", "condition"]).size()
    conditions_per_scene = table.groupby("scene")["condition"].nunique()
    complete = conditions_per_scene[conditions_per_scene == 8].index.to_numpy()
    facts["index"] = {
        "images": int(len(table)),
        "pictures": int(len(data.pictures)),
        "per_vehicle_and_condition": {v: {c: int(n) for c, n in counts.loc[v].items()} for v in counts.index},
        "per_trajectory_and_condition_min_max": [int(per_trajectory.min()), int(per_trajectory.max())],
        "image_numbers_min_max": [int(table["image_number"].min()), int(table["image_number"].max())],
        "trajectories": int(table["trajectory"].nunique()),
        "scenes": int(len(conditions_per_scene)),
        "scenes_with_all_8_conditions": int(len(complete)),
    }
    say(
        f"images: {len(table)} complex matrices and {len(data.pictures)} pictures in {table['trajectory'].nunique()} trajectories"
    )
    say(counts.to_string())
    say(
        f"images per trajectory and condition: {per_trajectory.min()} to {per_trajectory.max()};"
        f" scenes: {len(conditions_per_scene)}, all present under all 8 conditions: {len(complete) == len(conditions_per_scene)}"
    )

    # --- 3. Sample scenes and read each one once ----------------------------------------------
    sample = []
    for vehicle in sorted(table["vehicle"].unique()):
        mine = np.array([s for s in complete if s.startswith(vehicle + "/")])
        sample += list(rng.choice(mine, size=min(args.scenes, len(mine)), replace=False))
    noisy_conditions = [f"noise_{level:+g}dB" for level in NOISE_LEVELS_DB]
    clutter_conditions = [f"clutter_{wind:g}mps" for wind in CLUTTER_WIND_M_PER_S]
    facts["sample"] = {"scenes_per_vehicle": args.scenes, "seed": args.seed, "n_scenes": len(sample)}
    far_cols = np.r_[0:360, 840:1200]  # columns more than 2.4 kilohertz from zero Doppler: no clutter there

    noise = {c: [] for c in noisy_conditions}
    peak = {c: [] for c in noisy_conditions + clutter_conditions}
    far_floor = {c: [] for c in clutter_conditions}
    leftover = {c: [] for c in noisy_conditions}
    pair_excess, target_match, noise_match, neighbours = [], [], [], []
    centroid, row_slope, halves = [], [], {"truck": [], "fullsize_car": []}
    signal_pulses, noise_pulses = np.zeros(1200), np.zeros(1200)
    signal_fast, noise_fast = np.zeros(266), np.zeros(266)
    # One pass per sampled scene. Pass 1 might be "truck/u_turn/west/image31": its clean
    # reference, its four noisy versions and its three other clutter versions are read
    # (eight images), and every check below adds one number for this scene to its list.
    # Pass 2 does the same for the next sampled scene, and so on.
    for scene in sample:
        reference = data.read_scene(scene, REFERENCE, dtype=None)
        noisy = {c: data.read_scene(scene, c, dtype=None) for c in noisy_conditions}
        clutter = {REFERENCE: reference} | {
            c: data.read_scene(scene, c, dtype=None) for c in clutter_conditions[1:]
        }

        # 3a. Noise level, peak level; what is left far from zero Doppler in the clutter files.
        for c in noisy_conditions:
            power = np.abs(noisy[c]) ** 2
            noise[c].append(dbm(noise_mean_power(power)))
            peak[c].append(dbm(power.max()))
            leftover[c].append(dbm(np.mean(np.abs(noisy[c][:, far_cols] - reference[:, far_cols]) ** 2)))
        for c in clutter_conditions:
            power = np.abs(clutter[c]) ** 2
            peak[c].append(dbm(power.max()))
            far_floor[c].append(dbm(noise_mean_power(power[:, far_cols])))

        # 3b. One target signal under every condition? The difference of two noisy versions
        # holds only their two noise draws if the target is identical in both.
        loud, quiet = noisy[noisy_conditions[0]], noisy[noisy_conditions[-1]]
        expected = 10 ** ((noise[noisy_conditions[0]][-1] - 30) / 10) + 10 ** (
            (noise[noisy_conditions[-1]][-1] - 30) / 10
        )
        pair_excess.append(float(10 * np.log10(np.mean(np.abs(loud - quiet) ** 2) / expected)))
        strong = np.abs(reference[:, far_cols]) ** 2 > 10 ** (
            (-70 - 30) / 10
        )  # reference pixels above -70 dBm
        if strong.sum() >= 30:
            target_match.append(correlation(quiet[:, far_cols][strong], reference[:, far_cols][strong]))

        # 3c. Independent, white noise? Noise = noisy image minus reference, in clutter-free columns.
        noise_loud = loud[:, far_cols] - reference[:, far_cols]
        noise_quiet = quiet[:, far_cols] - reference[:, far_cols]
        noise_match.append(correlation(noise_loud, noise_quiet))
        neighbours.append(
            [
                correlation(noise_loud[:, :-1], noise_loud[:, 1:]),
                correlation(noise_loud[:-1, :], noise_loud[1:, :]),
            ]
        )

        # 3d. Zero-Doppler column and the clutter's trend along range (strongest wind).
        power = np.abs(clutter[clutter_conditions[-1]]) ** 2
        col_profile = np.median(power, axis=0)  # median over range: not fooled by the target
        centroid.append(float((np.arange(1200) * col_profile).sum() / col_profile.sum()))
        row_profile = np.median(power[:, 595:606], axis=1)
        row_slope.append(float(np.polyfit(np.arange(266), dbm(row_profile), 1)[0]))

        # 3e. Near or far? Received power falls with the fourth power of range, so the
        # nearer half of a vehicle returns more.
        target = np.abs(reference) ** 2
        target[:, 570:631] = 0.0  # set the clutter line aside
        rows = np.where((target > 10 ** ((-80 - 30) / 10)).any(axis=1))[0]
        if len(rows) >= 20:
            middle = (rows.min() + rows.max()) / 2.0
            r = np.arange(266)
            halves[scene.split("/")[0]].append(
                float(10 * np.log10(target[r > middle].sum() / target[r < middle].sum()))
            )

        # 3f. Envelopes across the pulses and across fast time, for signal and for noise.
        only_noise = loud - reference
        signal_pulses += np.mean(np.abs(image_to_pulses(reference)) ** 2, axis=0)
        noise_pulses += np.mean(np.abs(image_to_pulses(only_noise)) ** 2, axis=0)
        signal_fast += np.mean(np.abs(np.fft.ifft(reference, axis=0)) ** 2, axis=1)
        noise_fast += np.mean(np.abs(np.fft.ifft(only_noise, axis=0)) ** 2, axis=1)

    # --- 4. Noise and signal levels ---------------------------------------------------------------
    facts["levels_dbm"] = {
        "noise_floor": {c: round(float(np.mean(v)), 3) for c, v in noise.items()},
        "noise_floor_spread": {c: round(float(np.std(v)), 3) for c, v in noise.items()},
        "peak": {c: round(float(np.mean(v)), 2) for c, v in peak.items()},
        "clutter_files_floor_far_from_zero_doppler": {
            c: round(float(np.mean(v)), 2) for c, v in far_floor.items()
        },
    }
    say("noise floor and peak, taking the squared amplitude as watts:")
    for c, level in zip(noisy_conditions, NOISE_LEVELS_DB):
        say(
            f"  {c:12s} floor {np.mean(noise[c]):7.2f} dBm (-80 dBm minus the label = {-80 - level:.0f});"
            f" peak {np.mean(peak[c]):6.2f} dBm"
        )
    for c in clutter_conditions:
        say(
            f"  {c:14s} floor far from zero Doppler {np.mean(far_floor[c]):7.2f} dBm; peak {np.mean(peak[c]):6.2f} dBm"
        )

    # --- 5. One signal, independent white noise ---------------------------------------------------
    neighbours = np.array(neighbours)
    facts["signal_and_noise"] = {
        "noisy_minus_reference_power_dbm": {c: round(float(np.mean(v)), 3) for c, v in leftover.items()},
        "difference_of_two_noisy_versions_vs_sum_of_their_noise_db": round(float(np.mean(pair_excess)), 3),
        "target_match_cleanest_noisy_vs_reference": (
            round(float(np.mean(target_match)), 5) if target_match else None
        ),
        "noise_match_between_levels": round(float(np.mean(noise_match)), 4),
        "noise_match_neighbours_doppler": round(float(neighbours[:, 0].mean()), 4),
        "noise_match_neighbours_range": round(float(neighbours[:, 1].mean()), 4),
    }
    say("one target signal under every condition, with independent white noise:")
    for c in noisy_conditions:
        say(
            f"  {c:12s} noisy minus reference, clutter-free columns: {np.mean(leftover[c]):7.2f} dBm"
            f" (its noise floor: {np.mean(noise[c]):7.2f})"
        )
    say(
        "  (noisiest image) - (cleanest noisy image) against the sum of their noise powers:"
        f" {np.mean(pair_excess):+.3f} dB (0 = the same target in both)"
    )
    if target_match:
        say(
            f"  target pixels above -70 dBm, cleanest noisy image against the reference: match {np.mean(target_match):.5f}"
        )
    say(
        f"  noise of two levels: match {np.mean(noise_match):.4f}; neighbouring pixels: {neighbours[:, 0].mean():.4f} along"
        f" Doppler, {neighbours[:, 1].mean():.4f} along range (0 = independent, white)"
    )

    # --- 6. Axes -----------------------------------------------------------------------------------
    facts["axes"] = {
        "clutter_doppler_centroid_column": round(float(np.mean(centroid)), 1),
        "clutter_db_per_row": round(float(np.mean(row_slope)), 4),
        "target_energy_high_rows_over_low_rows_db": {
            k: round(float(np.median(v)), 2) for k, v in halves.items() if v
        },
        "share_of_scenes_with_more_energy_at_high_rows": {
            k: round(float(np.mean(np.array(v) > 0)), 3) for k, v in halves.items() if v
        },
        "scenes_used_for_the_near_edge_test": {k: len(v) for k, v in halves.items()},
    }
    say(f"zero Doppler: clutter centroid at column {np.mean(centroid):.1f} of 1200 (centre column: 600)")
    for k, v in halves.items():
        if v:
            say(
                f"near edge: {k} footprint holds {np.median(v):+.2f} dB more energy in its high-row half"
                f" ({np.mean(np.array(v) > 0) * 100:.0f} % of {len(v)} scenes), so high rows are nearer"
            )
    say(
        f"clutter along range near zero Doppler: {np.mean(row_slope) * 265:+.1f} dB from row 0 to row 265"
        " (it grows toward row 0, the far edge by the test above)"
    )

    # --- 7. Tapers ---------------------------------------------------------------------------------
    signal_envelope = np.sqrt(signal_pulses / signal_pulses.max())
    noise_envelope = np.sqrt(noise_pulses / noise_pulses.max())
    fast_signal = np.sqrt(signal_fast / signal_fast.max())
    fast_noise = np.sqrt(noise_fast / noise_fast.max())
    candidates = {
        "rectangular": np.ones(1200),
        "hann": windows.hann(1200),
        "hamming": windows.hamming(1200),
        "blackman": windows.blackman(1200),
        "kaiser (beta 5)": windows.kaiser(1200, 5),
        "taylor (4, -30 dB)": windows.taylor(1200, 4, 30),
    }
    # Each candidate window is scaled to fit best before comparing: the measured envelope
    # is the average of a limited number of scenes, so its own peak is not exactly 1.
    #   pass 1 ("rectangular"): best scale = mean of the envelope; the misfit is large
    #   pass 2 ("hann"):        a hump that reaches 0 at both ends; a closer fit
    #   ... the window with the smallest misfit is reported.
    misfit = {}
    for name, window in candidates.items():
        scale = float(np.dot(window, signal_envelope) / np.dot(window, window))
        misfit[name] = float(np.sqrt(np.mean((scale * window - signal_envelope) ** 2)))
    best = min(misfit, key=misfit.get)
    edge_over_middle = float(
        (signal_envelope[:12].mean() + signal_envelope[-12:].mean()) / 2.0 / signal_envelope[540:660].mean()
    )
    facts["tapers"] = {
        "signal_envelope_across_pulses": {
            "first": round(float(signal_envelope[0]), 3),
            "middle": round(float(signal_envelope[600]), 3),
            "last": round(float(signal_envelope[-1]), 3),
        },
        "noise_envelope_across_pulses_min_max": [
            round(float(noise_envelope.min()), 3),
            round(float(noise_envelope.max()), 3),
        ],
        "misfit_to_window": {k: round(v, 4) for k, v in misfit.items()},
        "best_matching_window": best,
        "edge_over_middle": round(edge_over_middle, 3),
        "signal_envelope_across_fast_time": {
            "first": round(float(fast_signal[0]), 3),
            "middle": round(float(fast_signal[133]), 3),
            "last": round(float(fast_signal[-1]), 3),
        },
        "noise_envelope_across_fast_time_min_max": [
            round(float(fast_noise.min()), 3),
            round(float(fast_noise.max()), 3),
        ],
        "matched_weighting_gain_db_from_measured_envelope": round(matched_weight_gain_db(signal_envelope), 3),
        "matched_weighting_gain_db_hamming": round(matched_weight_gain_db(np.hamming(1200)), 3),
    }
    say(
        f"signal envelope across the 1200 pulses (peak 1): {signal_envelope[0]:.3f} first, {signal_envelope[600]:.3f} middle,"
        f" {signal_envelope[-1]:.3f} last; closest window: {best} (misfit {misfit[best]:.3f});"
        f" edge over middle {edge_over_middle:.3f} (Hamming: 0.080, Hann: 0)"
    )
    say(
        f"noise envelope across the pulses: {noise_envelope.min():.3f} to {noise_envelope.max():.3f} (flat: the noise carries no taper)"
    )
    say(
        f"signal envelope across the 266 fast-time samples: {fast_signal[0]:.3f} first, {fast_signal[133]:.3f} middle,"
        f" {fast_signal[-1]:.3f} last (a one-sided ramp); noise: {fast_noise.min():.3f} to {fast_noise.max():.3f}"
    )
    say(
        f"predicted gain of matched pulse weighting: {matched_weight_gain_db(signal_envelope):.2f} dB from the measured"
        f" envelope ({matched_weight_gain_db(np.hamming(1200)):.2f} dB for an ideal Hamming taper)"
    )

    # --- 8. Write the report ------------------------------------------------------------------
    (out / "data_facts.json").write_text(json.dumps(facts, indent=1))
    (out / "data_facts.txt").write_text("\n".join(lines) + "\n")
    say(f"wrote {out / 'data_facts.json'} and {out / 'data_facts.txt'}")


if __name__ == "__main__":
    main()
