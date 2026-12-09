#!/usr/bin/env python3
"""
10_figure_noise_results.py - the noise-removal results: methods compared, example images, training curves.

Author: Cameron Renteria

Purpose
-------
Draw three figures from the result tables and the trained networks:
  noise_methods.png    gain in signal-to-error ratio (a) and detection score (b) of
                       every method at the four noise levels
  noise_examples.png   one test scene at the noisiest level: the input, two classical
                       methods, the clean reference and the three networks
  noise_training.png   validation loss of the three networks during training

Why this exists
---------------
The first figure is the result of the noise work in one view; the second shows what the
numbers look like; the third shows that each training ran until its loss was flat.

Inputs
------
--classical  folder with classical_summary.csv and classical_tuning.json (script 03)
--learned    folder with learned_summary.csv (script 05)
--models     folder holding supervised/, noise2noise/, pulse_split/ (script 04)
--cache      folder written by 02_build_cache.py (uses test/)
--out        folder for the figures (created)
--scene      position of the test scene shown in the example figure (default 60)

Outputs
-------
The three figures and noise_figures.json with the numbers read from them.

Side effects / non-obvious behaviour
------------------------------------
* Refuses to overwrite existing figures.
* In the example figure the classical settings are the ones chosen on the validation
  scenes (read from classical_tuning.json), and every panel shares one colour scale.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arcade_isar import enhance, metrics, plotting
from arcade_isar.cache import POWER_UNIT_W, Cache
from arcade_isar.learning import denoiser

REFERENCE = "clutter_2.5mps"
# name of the method in the tables -> (legend label, colour, marker, line style)
LINES = {
    "best real gain per pixel (ceiling)": (
        "Ceiling for a gain per pixel",
        plotting.BLACK,
        None,
        plotting.DOT,
    ),
    "ideal Wiener gain (true signal power)": ("Ideal Wiener gain", plotting.BLACK, None, plotting.DASH),
    "network, clean targets": ("Network, clean targets", plotting.BLUE, "o", "-"),
    "network, noisy targets": ("Network, noisy targets", plotting.SKY, "s", "-"),
    "network, one recording": ("Network, one recording", plotting.GREEN, "D", "-"),
    "hard threshold": ("Hard threshold", plotting.VERMILLION, "^", "-"),
    "soft threshold": ("Soft threshold", plotting.ORANGE, "v", "-"),
    "local Wiener": ("Local Wiener gain", plotting.PURPLE, "P", "-"),
    "singular-value truncation": ("Singular-value truncation", plotting.YELLOW, "X", "-"),
}


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--classical", required=True)
    parser.add_argument("--learned", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scene", type=int, default=60)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("noise_methods.png", "noise_examples.png", "noise_training.png"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} already exists; choose a new folder")
    record: dict = {}

    # --- 2. Figure 1: every method at the four noise levels -----------------------------------
    table = pd.concat(
        [
            pd.read_csv(Path(args.classical) / "classical_summary.csv"),
            pd.read_csv(Path(args.learned) / "learned_summary.csv"),
        ]
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(plotting.FULL_WIDTH, 3.5), constrained_layout=True)
    record["methods"] = {}
    # One pass per method: its four rows (one per noise level) become one line in each
    # panel. Pass 1 draws the ceiling as a dotted black line, pass 2 the ideal Wiener
    # gain as a dashed black line, pass 3 the first network in blue with circles, ...
    for method, (label, colour, marker, style) in LINES.items():
        rows = table[table["method"] == method].sort_values("noise_floor_dbm")
        if rows.empty:
            continue
        settings = dict(color=colour, ls=style, marker=marker, label=label)
        if colour == plotting.YELLOW:  # yellow needs a dark edge to be visible on white
            settings.update(markeredgecolor=plotting.BLACK, markeredgewidth=0.5)
        a.plot(rows["noise_floor_dbm"], rows["gain_db_mean"], **settings)
        b.plot(rows["noise_floor_dbm"], rows["detection_score_mean"], **settings)
        record["methods"][method] = {
            f"{floor:g} dBm": {
                "gain_db": float(g),
                "gain_spread_db": float(sd),
                "detection_score": float(u),
                "scenes": int(n),
            }
            for floor, g, sd, u, n in zip(
                rows["noise_floor_dbm"],
                rows["gain_db_mean"],
                rows["gain_db_std"],
                rows["detection_score_mean"],
                rows["n_scenes"],
            )
        }
    noisy = table[table["method"] == "noisy input"].sort_values("noise_floor_dbm")
    b.plot(
        noisy["noise_floor_dbm"],
        noisy["detection_score_mean"],
        color=plotting.BLACK,
        marker=".",
        ls="-",
        lw=1.0,
        label="Noisy input",
    )
    record["noisy_input"] = {
        f"{floor:g} dBm": {"signal_to_error_db": float(i), "detection_score": float(u)}
        for floor, i, u in zip(
            noisy["noise_floor_dbm"], noisy["input_signal_to_error_db_mean"], noisy["detection_score_mean"]
        )
    }
    for ax, ylabel, panel in ((a, "Gain in signal-to-error ratio (dB)", "a"), (b, "Detection score", "b")):
        ax.set_xlabel("Noise floor of the input (dBm)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([-90, -85, -80, -75])
        plotting.letter(ax, panel)
    # Headroom above 1: the ideal Wiener gain scores exactly 1, and its line must pass below
    # the panel letter, not through it.
    b.set_ylim(0.45, 1.08)
    # One legend for both panels, under the figure, so that no curve is covered.
    handles, labels = b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, handlelength=2.2, columnspacing=1.4)
    plotting.save(fig, out / "noise_methods.png")

    # --- 3. Figure 2: one test scene at the noisiest level ---------------------------------------
    chosen = json.loads((Path(args.classical) / "classical_tuning.json").read_text())["chosen"]
    cache = Cache(Path(args.cache) / "test")
    scene = cache.scenes[args.scene]
    reference = cache.get(args.scene, REFERENCE)
    noisy_image = cache.get(args.scene, "noise_-5dB")
    noise = metrics.noise_power(noisy_image)
    networks = {
        name: denoiser.load(Path(args.models) / name / "model.pt")[0]
        for name in ("supervised", "noise2noise", "pulse_split")
    }
    panels = [
        ("noisy input", noisy_image),
        ("hard threshold", enhance.hard_threshold(noisy_image, noise, chosen["hard threshold"])),
        ("local Wiener gain", enhance.local_wiener(noisy_image, noise, tuple(chosen["local Wiener"]))),
        ("clean reference", reference),
        ("network, clean targets", denoiser.denoise(networks["supervised"], noisy_image, noise)),
        ("network, noisy targets", denoiser.denoise(networks["noise2noise"], noisy_image, noise)),
        ("network, one recording", denoiser.denoise(networks["pulse_split"], noisy_image, noise)),
    ]
    fig, axes = plt.subplots(
        2, 4, figsize=(plotting.FULL_WIDTH, 4.3), sharex=True, sharey=True, constrained_layout=True
    )
    flat = axes.ravel()
    record["example"] = {"scene": scene, "condition": "noise_-5dB", "panels": {}}
    # One pass per panel, left to right, top row first:
    #   pass 1 (k = 0): the noisy input, letter a, top-left
    #   pass 2 (k = 1): the hard threshold, letter b
    #   ... pass 4 is the clean reference (top-right), passes 5 to 7 the three networks.
    for k, (ax, (name, image)) in enumerate(zip(flat, panels)):
        # Cache units -> watts, so that the colour scale reads in dBm like every other figure.
        drawn = plotting.show_image(
            ax, image * np.sqrt(POWER_UNIT_W), vmin=-100, vmax=-50, doppler_khz=(-3, 3)
        )
        plotting.label_image(ax, x=(k >= 3), y=(k % 4 == 0))
        plotting.letter(ax, "abcdefg"[k], image=True)
        record["example"]["panels"]["abcdefg"[k]] = {
            "content": name,
            "signal_to_error_db": (
                None if name == "clean reference" else round(metrics.signal_to_error_db(image, reference), 2)
            ),
        }
    # Seven panels in a grid of eight: the last place holds the colour bar. The bar is a slim
    # strip drawn inside that empty place (7 % of its width, full height, ticks to its right),
    # so it takes no room from the grid and the gaps between the four columns stay equal.
    flat[7].axis("off")
    strip = flat[7].inset_axes([0.0, 0.0, 0.07, 1.0])
    plotting.colorbar(fig, drawn, flat[7], "Power (dBm)", cax=strip)
    plotting.save(fig, out / "noise_examples.png")

    # --- 4. Figure 3: validation loss during training ----------------------------------------------
    fig, ax = plt.subplots(figsize=(plotting.FULL_WIDTH / 2, 2.7), constrained_layout=True)
    record["training"] = {}
    for name, label, colour in (
        ("supervised", "Clean targets", plotting.BLUE),
        ("noise2noise", "Noisy targets", plotting.SKY),
        ("pulse_split", "One recording", plotting.GREEN),
    ):
        log = pd.read_csv(Path(args.models) / name / "training.csv")
        # Each mode's loss has its own offset (the noise of its target), so each curve is
        # shown relative to its own final value: what matters is that it flattens.
        ax.plot(
            log["iteration"],
            log["validation_loss"] / log["validation_loss"].iloc[-1],
            color=colour,
            marker=".",
            label=label,
        )
        saved = json.loads((Path(args.models) / name / "record.json").read_text())
        record["training"][name] = {
            "best_validation_loss": saved["best_validation_loss"],
            "best_iteration": saved["best_iteration"],
            "seconds": saved["seconds"],
            "first_validation_loss": float(log["validation_loss"].iloc[0]),
        }
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Validation loss / final value")
    ax.legend()
    # Headroom at the top, so the panel letter clears the first point of the clean-target curve.
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.12 * (high - low))
    plotting.letter(ax, "a")
    plotting.save(fig, out / "noise_training.png")

    (out / "noise_figures.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record["example"], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
