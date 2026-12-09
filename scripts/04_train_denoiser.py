#!/usr/bin/env python3
"""
04_train_denoiser.py - train the gain network with one of three kinds of target.

Author: Cameron Renteria

Purpose
-------
Train `arcade_isar.learning.denoiser.GainUNet` on patches of the cached training scenes:
  --mode supervised    input: a noisy image; target: the clean reference
  --mode noise2noise   input: a noisy image; target: the same scene at the neighbouring
                       noise level (an independent draw of the noise)
  --mode pulse_split   input: the image formed from the even-numbered pulses of one
                       noisy recording; target: the image formed from its odd pulses

Why this exists
---------------
The three modes need less and less extra data. Training them with one script, one
network and one schedule makes the comparison between them a statement about the
targets alone.

The settings of the training (its hyperparameters)
--------------------------------------------------
option                 default   what it controls, and why this value
--iterations           4000      number of training steps. The validation loss is flat
                                 long before the end, so more would add nothing.
--batch                16        patches per step. Larger batches give steadier steps
                                 but fewer steps per minute; 16 is a common middle.
--patch                64 128    height and width of a patch in pixels. Big enough to
                                 hold a body edge or a stretch of wheel line, small
                                 enough for 16 of them to pass through the network in a
                                 quarter of a second on four processor cores.
--learning-rate        0.002     size of each step at the start. It falls smoothly to a
                                 twentieth of this by the last step (a half-cosine
                                 curve): large steps to get close, small ones to settle.
--width                16        feature maps at full resolution (164,161 weights).
--seed                 0         fixes the starting weights and the patches drawn, so a
                                 run can be repeated exactly.
--validate-every       250       how often the validation loss is measured.
--validation-batches   24        fixed validation batches (384 patches), drawn once.
--threads              4         processor cores used.
The optimizer is Adam, which adapts the step of each weight to how its slope has
behaved so far. There is no weight decay and no dropout: with fresh random patches at
every step the network never sees the same input twice.

Inputs
------
--cache   folder written by 02_build_cache.py (uses train/ and val/)
--mode    supervised | noise2noise | pulse_split
--out     folder for the model and its training record (created)

Outputs
-------
<out>/model.pt        the weights with the lowest validation loss
<out>/training.csv    iteration, learning rate, training loss, validation loss, seconds
<out>/record.json     every setting above, the best iteration, the software versions

Side effects / non-obvious behaviour
------------------------------------
* The validation loss is computed against the same kind of target as the training
  loss. For the two modes without clean targets this means the model is chosen without
  ever looking at a clean image, as it would have to be with real radar data.
* Each image is divided by its noise amplitude before the network sees it, so all four
  noise levels train one network. The nominal noise power of each level is used (floor
  = -80 dBm minus the label; the estimate from the median agrees with it to 0.1 dB).
* Losses are in units of the input's noise power: 1.0 means "no better than leaving
  the noise in", and for noisy targets the target's own noise adds a constant.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from arcade_isar.cache import Cache, noise_power_units
from arcade_isar.dataset import NOISE_LEVELS_DB
from arcade_isar.imaging import split_interleaved
from arcade_isar.learning import denoiser

REFERENCE = "clutter_2.5mps"
LEVELS = [float(level) for level in NOISE_LEVELS_DB]


def condition(level: float) -> str:
    return f"noise_{level:+g}dB"


class PatchSampler:
    """Draws (input patch, target patch, noise power of the input) for one training mode."""

    def __init__(self, cache: Cache, mode: str, patch: tuple[int, int], seed: int):
        self.cache, self.mode, self.patch = cache, mode, patch
        self.rng = np.random.default_rng(seed)
        self._waiting: list[tuple[np.ndarray, np.ndarray, float]] = []  # patches cut but not yet handed out

    def _corner(self, shape: tuple[int, int], central: bool) -> tuple[int, int]:
        """Top-left corner of a random patch; `central` keeps most patches near the target."""
        height, width = self.patch
        top = int(self.rng.integers(0, shape[0] - height + 1))
        if central and self.rng.uniform() < 0.8:
            # Four in five patches fall in the middle half of the Doppler axis, where the
            # vehicle body and wheel lines are; the rest sample the empty background.
            left = int(self.rng.integers(shape[1] // 4, 3 * shape[1] // 4 - width + 1))
        else:
            left = int(self.rng.integers(0, shape[1] - width + 1))
        return top, left

    def one(self) -> tuple[np.ndarray, np.ndarray, float]:
        """One training example.

        Every call picks a random scene and a random noise level. What happens next
        depends on the mode. For "pulse_split", four examples are cut from each
        recording, so the list `_waiting` works like this over four calls:
          call 1: the list is empty -> split one recording into its even-pulse and
                  odd-pulse images, cut 4 patch pairs, store them, hand out the last one
                  (3 left)
          call 2: the list is not empty -> hand out one more (2 left)
          calls 3 and 4: likewise (1, then 0 left); call 5 splits a new recording.
        """
        height, width = self.patch
        scene = int(self.rng.integers(len(self.cache)))
        level = LEVELS[int(self.rng.integers(len(LEVELS)))]
        if self.mode == "pulse_split":
            # Split one noisy recording into its even-pulse and odd-pulse images. Each
            # half holds the central 600 Doppler bins, half the signal amplitude and half
            # the noise power, with independent noise.
            if not self._waiting:
                even, odd = split_interleaved(self.cache.get(scene, condition(level)), 2)
                half_noise = noise_power_units(level) / 2.0
                for _ in range(4):
                    top, left = self._corner(even.shape, central=False)
                    first = even[top : top + height, left : left + width]
                    second = odd[top : top + height, left : left + width]
                    # Which half is the input and which the target is decided by a coin.
                    self._waiting.append(
                        (first, second, half_noise)
                        if self.rng.uniform() < 0.5
                        else (second, first, half_noise)
                    )
            return self._waiting.pop()
        top, left = self._corner((266, 1200), central=True)
        noisy = self.cache.patch(scene, condition(level), top, left, height, width)
        if self.mode == "supervised":
            target = self.cache.patch(scene, REFERENCE, top, left, height, width)
        elif self.mode == "noise2noise":
            # The neighbouring noise level: an independent recording of the same scene.
            # The lowest and highest level have one neighbour; the others pick one of two.
            position = LEVELS.index(level)
            if position == 0:
                other = LEVELS[1]
            elif position == len(LEVELS) - 1:
                other = LEVELS[-2]
            else:
                other = LEVELS[position + int(self.rng.choice([-1, 1]))]
            target = self.cache.patch(scene, condition(other), top, left, height, width)
        else:
            raise ValueError(self.mode)
        return noisy, target, noise_power_units(level)

    def batch(self, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`count` examples stacked into three tensors: inputs, targets, noise powers."""
        inputs, targets, powers = zip(*(self.one() for _ in range(count)))
        return (
            torch.from_numpy(np.stack(inputs)).to(torch.complex64),
            torch.from_numpy(np.stack(targets)).to(torch.complex64),
            torch.tensor(powers, dtype=torch.float32),
        )


def loss_on(model, inputs, targets, powers) -> torch.Tensor:
    """The loss of the model on one batch: network input -> gain -> error against the target."""
    gain = model(denoiser.features(inputs, powers[:, None, None])[:, None])
    return denoiser.gain_loss(gain, inputs, targets, powers)


def main() -> None:
    # --- 1. Read the options ----------------------------------------------------------
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", required=True)
    parser.add_argument("--mode", required=True, choices=["supervised", "noise2noise", "pulse_split"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--iterations", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patch", type=int, nargs=2, default=[64, 128])
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--validation-batches", type=int, default=24)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model.pt").exists():
        raise FileExistsError(f"{out} already holds a trained model")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    # --- 2. Data: a training sampler and a fixed validation set -----------------------------
    patch = (args.patch[0], args.patch[1])
    train = PatchSampler(Cache(Path(args.cache) / "train"), args.mode, patch, args.seed)
    validation = PatchSampler(Cache(Path(args.cache) / "val"), args.mode, patch, args.seed + 1)
    validation_set = [
        validation.batch(args.batch) for _ in range(args.validation_batches)
    ]  # drawn once, reused

    # --- 3. Model, optimizer, learning-rate schedule ------------------------------------------
    model = denoiser.GainUNet(args.width)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    final_rate = args.learning_rate / 20
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.iterations, eta_min=final_rate
    )
    settings = {
        "mode": args.mode,
        "iterations": args.iterations,
        "batch": args.batch,
        "patch": list(patch),
        "learning_rate_start": args.learning_rate,
        "learning_rate_end": final_rate,
        "learning_rate_schedule": "half-cosine from start to end",
        "optimizer": "Adam (default momentum terms 0.9 and 0.999, no weight decay)",
        "width": args.width,
        "weights": denoiser.count_parameters(model),
        "seed": args.seed,
        "validate_every": args.validate_every,
        "validation_patches": args.validation_batches * args.batch,
        "training_scenes": len(train.cache),
        "validation_scenes": len(validation.cache),
        "threads": args.threads,
    }
    print("training settings:", flush=True)
    for name, value in settings.items():
        print(f"  {name:24s} {value}", flush=True)

    # --- 4. Training loop -----------------------------------------------------------------------
    # One pass of the loop is one training step. The first two passes, in words:
    #   pass 1: draw 16 patch pairs; turn each input into decibels above its noise; the
    #           network (random weights, so every gain is near 0.5) outputs a gain map;
    #           the loss measures gain x input against the target; `backward` computes
    #           how the loss would change with each of the 164,161 weights; `step` moves
    #           every weight a little in the direction that lowers the loss; the
    #           learning rate moves one notch down its schedule (0.002 -> 0.0019999997).
    #   pass 2: 16 new patch pairs, the same five actions, starting from the weights
    #           that pass 1 left. The loss is usually already a little lower.
    #   Every 250th pass the fixed validation set is scored without changing any weight,
    #   and the weights are saved if that score is the best so far.
    best, best_iteration, smoothed, started = float("inf"), 0, None, time.time()
    with open(out / "training.csv", "w", newline="") as handle:
        log = csv.writer(handle)
        log.writerow(["iteration", "learning_rate", "training_loss", "validation_loss", "seconds"])
        for iteration in range(1, args.iterations + 1):
            model.train()
            inputs, targets, powers = train.batch(args.batch)
            optimizer.zero_grad()  # forget the slopes of the previous step
            loss = loss_on(model, inputs, targets, powers)
            loss.backward()  # slopes of the loss with respect to every weight
            optimizer.step()  # one step downhill
            schedule.step()  # lower the learning rate a notch
            # A running average of the training loss (each new value counts 2 %), because
            # the loss of a single batch jumps around too much to read.
            smoothed = loss.item() if smoothed is None else 0.98 * smoothed + 0.02 * loss.item()
            if iteration % args.validate_every == 0 or iteration == args.iterations:
                model.eval()
                with torch.no_grad():  # scoring only: no slopes are needed
                    validation_loss = float(
                        np.mean([loss_on(model, *batch).item() for batch in validation_set])
                    )
                rate = schedule.get_last_lr()[0]
                log.writerow(
                    [
                        iteration,
                        f"{rate:.6g}",
                        f"{smoothed:.5f}",
                        f"{validation_loss:.5f}",
                        f"{time.time() - started:.0f}",
                    ]
                )
                handle.flush()
                mark = ""
                if validation_loss < best:
                    best, best_iteration, mark = validation_loss, iteration, " (best so far, saved)"
                    denoiser.save(
                        model,
                        out / "model.pt",
                        mode=args.mode,
                        iteration=iteration,
                        validation_loss=validation_loss,
                    )
                print(
                    f"  iteration {iteration:5d}  learning rate {rate:.5f}  training loss {smoothed:.4f}"
                    f"  validation loss {validation_loss:.4f}{mark}  ({time.time() - started:.0f} s)",
                    flush=True,
                )

    # --- 5. Record ------------------------------------------------------------------------------
    record = settings | {
        "best_iteration": best_iteration,
        "best_validation_loss": best,
        "seconds": round(time.time() - started),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    print(f"best validation loss {best:.4f} at iteration {best_iteration}; wrote {out}", flush=True)


if __name__ == "__main__":
    main()
