"""
command_line.py - the `arcade-isar` command.

Author: Cameron Renteria

Purpose
-------
Run the common steps without writing Python: list the images of the data set, make a
simulated scene, raise the signal-to-noise ratio of an image with a classical method,
and draw an image.

Why this exists
---------------
A command makes the package usable from a shell script or a batch job, and gives each
step a single documented entry point.

Commands
--------
arcade-isar index    --data folder --out images.csv    table of every image and its labels
arcade-isar simulate --out scene.npz                   simulated scene with ground truth
arcade-isar enhance  --input scene.npz --method soft --out out.npz
arcade-isar show     --input scene.npz --out image.png

Inputs / Outputs
----------------
Scenes are NumPy archive files (ending .npz) holding `noisy` (a complex image), and
optionally `clean` and `noise_power`. `enhance` adds `estimate`.

Side effects / non-obvious behaviour
------------------------------------
No command overwrites a file: each refuses an output path that already exists.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from arcade_isar import __version__


def _new_path(path: str) -> Path:
    """An output path that does not exist yet (writers never overwrite)."""
    chosen = Path(path)
    if chosen.exists():
        raise SystemExit(f"{chosen} already exists; choose a new name")
    chosen.parent.mkdir(parents=True, exist_ok=True)
    return chosen


# --- 1. Commands -----------------------------------------------------------------------------------
def command_index(args) -> int:
    from arcade_isar.dataset import ImageArchive

    out = _new_path(args.out)
    data = ImageArchive(args.data)
    data.table.to_csv(out, index=False)
    print(f"{len(data)} images from {len(data.archives)} archive(s) -> {out}")
    return 0


def command_simulate(args) -> int:
    from arcade_isar import simulate

    out = _new_path(args.out)
    scene = simulate.vehicle_scene(
        np.random.default_rng(args.seed),
        shape=tuple(args.shape),
        peak_signal_to_noise_db=args.peak_signal_to_noise,
    )
    np.savez_compressed(out, noisy=scene.noisy, clean=scene.clean, noise_power=scene.noise_power)
    print(
        f"simulated scene {scene.noisy.shape}, peak signal-to-noise ratio {args.peak_signal_to_noise} dB -> {out}"
    )
    return 0


def command_enhance(args) -> int:
    from arcade_isar import enhance, metrics

    out = _new_path(args.out)
    data = dict(np.load(args.input))
    noisy = data["noisy"]
    noise = metrics.noise_power(noisy)  # estimated from the image itself
    # Each entry is a function that is only called if its method was chosen.
    methods = {
        "soft": lambda: enhance.soft_threshold(noisy, noise, args.k if args.k is not None else 2.5),
        "hard": lambda: enhance.hard_threshold(noisy, noise, args.k if args.k is not None else 3.5),
        "wiener": lambda: enhance.local_wiener(noisy, noise, tuple(args.window)),
        "singular": lambda: enhance.truncate_singular_values(noisy, noise),
        "matched": lambda: enhance.matched_weighting(noisy),
    }
    estimate = methods[args.method]()
    np.savez_compressed(out, **data, estimate=estimate)
    line = f"{args.method}: estimated noise power {noise:.4g}"
    if "clean" in data:
        line += f", gain {metrics.gain_db(estimate, noisy, data['clean']):+.2f} dB"
    print(f"{line} -> {out}")
    return 0


def command_show(args) -> int:
    import matplotlib.pyplot as plt

    from arcade_isar import metrics, plotting

    out = _new_path(args.out)
    data = np.load(args.input)
    image = data[args.key]
    noise_db = 10 * np.log10(metrics.noise_power(data["noisy"]))
    fig, ax = plt.subplots(figsize=(plotting.FULL_WIDTH / 2, 2.6), constrained_layout=True)
    # Pixel axes: a file on its own carries no radar parameters. The colour scale runs
    # from 10 decibels below the noise floor to 40 above it.
    decibels = 10 * np.log10(np.maximum(np.abs(image) ** 2, 1e-300))
    drawn = ax.imshow(
        decibels,
        origin="upper",
        aspect="auto",
        cmap=plotting.IMAGE_COLOUR_MAP,
        vmin=noise_db - 10,
        vmax=noise_db + 40,
    )
    plotting.frame(ax)
    ax.set_xlabel("Doppler bin")
    ax.set_ylabel("Range bin")
    plotting.colorbar(fig, drawn, ax, "Power (dB)")
    plotting.save(fig, out)
    print(f"{args.key} {image.shape} -> {out}")
    return 0


# --- 2. The command's options ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arcade-isar", description="Automotive Radar Classification And DEnoising"
    )
    parser.add_argument("--version", action="version", version=f"arcade-isar {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="write a table of every image in the data set")
    index.add_argument("--data", default=None, help="folder holding the zip archives (default: $ARCADE_DATA)")
    index.add_argument("--out", required=True)
    index.set_defaults(run=command_index)

    simulate = commands.add_parser("simulate", help="make a simulated scene with ground truth")
    simulate.add_argument("--out", required=True)
    simulate.add_argument("--peak-signal-to-noise", type=float, default=15.0, help="in decibels")
    simulate.add_argument("--shape", type=int, nargs=2, default=[128, 256])
    simulate.add_argument("--seed", type=int, default=0)
    simulate.set_defaults(run=command_simulate)

    enhance = commands.add_parser(
        "enhance", help="raise the signal-to-noise ratio of an image with a classical method"
    )
    enhance.add_argument("--input", required=True)
    enhance.add_argument("--method", required=True, choices=["soft", "hard", "wiener", "singular", "matched"])
    enhance.add_argument("--k", type=float, default=None, help="threshold in noise amplitudes (soft, hard)")
    enhance.add_argument(
        "--window", type=int, nargs=2, default=[11, 31], help="range x Doppler bins (wiener)"
    )
    enhance.add_argument("--out", required=True)
    enhance.set_defaults(run=command_enhance)

    show = commands.add_parser("show", help="draw an image of a scene file")
    show.add_argument("--input", required=True)
    show.add_argument("--key", default="noisy", help="array to draw: noisy, clean or estimate")
    show.add_argument("--out", required=True)
    show.set_defaults(run=command_show)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
