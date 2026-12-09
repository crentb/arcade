#!/usr/bin/env python3
"""
09_figure_pulse_domain.py - what the pulses of one image show, and two ways to use them.

Author: Cameron Renteria

Purpose
-------
Draw four panels from the published data:
  a  the amplitude envelope across the 1200 pulses for the target signal and for the
     noise, with a Hamming window for comparison
  b  a cut along Doppler through the strongest scatterer of the clean image before and
     after matched pulse weighting, in decibels above the noise floor of the noisiest
     files (the weighting leaves that floor where it was)
  c  the image formed from the even-numbered pulses of one noisy recording
  d  the difference of the even-pulse and odd-pulse images: the target cancels and
     only noise remains

Why this exists
---------------
Panels a and b explain where the gain of matched weighting comes from; panels c and d
show that two halves of one recording hold the same target with independent noise,
which is what lets a network learn to denoise from single recordings.

Inputs
------
--data    folder holding the zip archives (default: the folder named by ARCADE_DATA)
--out     figure file to create
--scenes  scenes averaged for the envelopes (default 40)
--scene   the scene of panels b to d (default truck/right_turn/west/image25)
--seed    seed of the random sample of scenes (default 0)

Outputs
-------
The figure, and a file of the same name ending in .json with the numbers quoted from it.

Side effects / non-obvious behaviour
------------------------------------
Reads about 90 images from the zip files. Refuses to overwrite an existing figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from arcade_isar import enhance, imaging, metrics, plotting
from arcade_isar.dataset import ImageArchive
from arcade_isar.radar import DEFAULT as RADAR

REFERENCE = "clutter_2.5mps"
NOISIEST = "noise_-5dB"  # source of the noise for the envelopes, and the floor of panel b
SPLIT = "noise_+5dB"  # the recording that panels c and d split into halves


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scenes", type=int, default=40)
    parser.add_argument("--scene", default="truck/right_turn/west/image25")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"{out} already exists; choose a new name")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = ImageArchive(args.data)
    rng = np.random.default_rng(args.seed)

    # --- 2. Envelopes across the pulses: signal (clean reference) and noise (noisy minus reference) ---
    scenes = rng.choice(data.table["scene"].unique(), size=args.scenes, replace=False)
    signal, noise = np.zeros(1200), np.zeros(1200)
    # One pass per scene: the mean power of each pulse is added to a running sum, once
    # for the clean image and once for the noise alone. After 40 passes the sums are
    # smooth enough to show the shape that all scenes share.
    for scene in scenes:
        reference = data.read_scene(scene, REFERENCE, dtype=None)
        only_noise = data.read_scene(scene, NOISIEST, dtype=None) - reference
        signal += np.mean(np.abs(imaging.image_to_pulses(reference)) ** 2, axis=0)
        noise += np.mean(np.abs(imaging.image_to_pulses(only_noise)) ** 2, axis=0)
    signal, noise = np.sqrt(signal), np.sqrt(noise)
    hamming = np.hamming(1200)
    signal *= np.dot(hamming, signal) / np.dot(signal, signal)  # scaled to fit the window best
    noise /= noise.mean()

    # --- 3. Matched weighting on the clean image; the two halves of one noisy recording ------
    # The weights have a mean square of 1, so white noise keeps its mean power: the
    # noise floor is the same line before and after, and the change of the clean peak
    # is the change in peak-to-noise ratio.
    reference = data.read_scene(args.scene, REFERENCE, dtype=None)
    floor = metrics.noise_power(data.read_scene(args.scene, NOISIEST, dtype=None))
    matched = enhance.matched_weighting(reference)
    away = np.abs(reference).copy()
    away[:, 570:631] = 0.0  # look for the scatterer away from the clutter line
    row, col = np.unravel_index(away.argmax(), away.shape)
    cut = slice(col - 15, col + 16)
    doppler_khz = RADAR.doppler_axis_hz()[cut] / 1e3
    before = 10 * np.log10(np.abs(reference[row, cut]) ** 2 / floor)
    after = 10 * np.log10(np.abs(matched[row, cut]) ** 2 / floor)
    noisy = data.read_scene(args.scene, SPLIT, dtype=None)
    even, odd = imaging.split_interleaved(noisy, 2)
    half_floor = metrics.noise_power(even)
    match = np.abs(np.vdot(even, odd)) / np.sqrt(np.vdot(even, even).real * np.vdot(odd, odd).real)

    # --- 4. Draw ---------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(plotting.FULL_WIDTH, 5.2), constrained_layout=True)
    a, b, c, d = axes.ravel()
    pulses = np.arange(1200)
    a.plot(pulses, hamming, color=plotting.BLACK, ls=plotting.DASH, lw=1.0, label="Hamming window")
    a.plot(pulses, signal, color=plotting.BLUE, label="Target signal")
    a.plot(pulses, noise, color=plotting.VERMILLION, label="Noise")
    a.set_xlabel("Pulse number")
    a.set_ylabel("Relative amplitude")
    a.set_xlim(0, 1199)
    a.set_ylim(0, 1.45)
    a.legend(loc="lower center", ncol=1, handlelength=1.6)
    plotting.letter(a, "a")

    b.axhline(0.0, color=plotting.BLACK, ls=plotting.DASH, lw=1.0, label="Noise floor")
    b.plot(doppler_khz, before, color=plotting.BLUE, marker="o", label="As published")
    b.plot(doppler_khz, after, color=plotting.ORANGE, marker="s", label="Matched weighting")
    b.set_xlabel("Doppler (kHz)")
    b.set_ylabel("Power above noise floor (dB)")
    b.set_ylim(-12, max(before.max(), after.max()) + 20)  # headroom for the legend above the peak
    b.legend(loc="upper right", handlelength=1.6)
    plotting.letter(b, "b")

    # Half images cover the central 600 Doppler bins; show them on that part of the axis.
    half_axis = RADAR.doppler_axis_hz()[300:900] / 1e3
    extent = (half_axis[0], half_axis[-1], 0.0, RADAR.range_span_m)
    settings = dict(
        origin="upper", aspect="auto", cmap=plotting.IMAGE_COLOUR_MAP, vmin=-5, vmax=40, extent=extent
    )
    drawn = c.imshow(10 * np.log10(np.abs(even) ** 2 / half_floor), **settings)
    d.imshow(10 * np.log10(np.maximum(np.abs(even - odd) ** 2, 1e-300) / (2 * half_floor)), **settings)
    for ax, panel in ((c, "c"), (d, "d")):
        plotting.frame(ax)
        ax.set_xlabel("Doppler (kHz)")
        plotting.letter(ax, panel, image=True)
    c.set_ylabel("Range (m)")
    d.tick_params(labelleft=False)
    plotting.colorbar(fig, drawn, [c, d], "Power above noise floor (dB)", fraction=0.03, pad=0.015)
    plotting.save(fig, out)

    # --- 5. Numbers quoted from the figure ----------------------------------------------------
    record = {
        "scene": args.scene,
        "noise_floor_condition": NOISIEST,
        "split_condition": SPLIT,
        "scenes_averaged_for_envelopes": int(args.scenes),
        "signal_edge_over_middle": float(
            (signal[:12].mean() + signal[-12:].mean()) / 2 / signal[540:660].mean()
        ),
        "noise_envelope_min_max": [float(noise.min()), float(noise.max())],
        "peak_above_floor_db_as_published": float(before.max()),
        "peak_above_floor_db_matched": float(after.max()),
        "matched_gain_db_this_scatterer": float(after.max() - before.max()),
        "matched_gain_db_predicted_hamming": imaging.matched_weight_gain_db(hamming),
        "match_of_even_and_odd_images": float(match),
        "even_minus_odd_power_over_twice_half_floor_db": float(
            10 * np.log10(np.mean(np.abs(even - odd) ** 2) / (2 * half_floor))
        ),
    }
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
