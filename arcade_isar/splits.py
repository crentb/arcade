"""
splits.py - training, validation and test splits that keep whole drives together.

Author: Cameron Renteria

Purpose
-------
Assign images to training, validation and test sets by trajectory (one vehicle doing
one maneuver from one direction), never by single image.

Why this exists
---------------
Consecutive images of one drive are 0.1 s apart and look almost alike, and every scene
exists under eight noise or clutter conditions. A random split of images therefore puts
near-copies of each test image into the training set, and a model can score well by
memory alone. Holding out all images that share a direction label means the test
vehicles are seen from an approach geometry the model never trained on.

Inputs
------
A table with at least the columns `direction` and `trajectory` (see
`arcade_isar.dataset.to_table`).

Outputs
-------
True/False arrays or arrays of row numbers, aligned with the rows of the table.

Side effects / non-obvious behaviour
------------------------------------
None; the functions only compute. `DEFAULT_SPLIT` is the fixed split used for the
denoiser; `leave_one_direction_out` gives the four rounds of testing used for the
classifiers.
"""

from __future__ import annotations

import numpy as np

# The fixed split by direction label: two directions to learn from, one to tune on,
# one to report.
DEFAULT_SPLIT = {"train": ("east", "north"), "val": ("south",), "test": ("west",)}


def direction_masks(table, split: dict[str, tuple[str, ...]] = DEFAULT_SPLIT) -> dict[str, np.ndarray]:
    """For each part of a split by direction label, a True/False array marking its rows."""
    directions = table["direction"].to_numpy()
    masks = {name: np.isin(directions, labels) for name, labels in split.items()}
    times_covered = np.sum([m.astype(int) for m in masks.values()], axis=0)
    if times_covered.max() > 1:
        raise ValueError("a direction appears in more than one part of the split")
    return masks


def leave_one_out(table, column: str):
    """One round per value of `column`: hand back (held-out value, training rows, test rows).

    This is a generator: `yield` hands one round to the calling `for` loop and waits
    until the next is asked for. With column="direction":
      round 1: held out "east"  -> test = every row whose direction is east,
                                   training = every other row
      round 2: held out "north" -> test = the north rows, training = the rest
      rounds 3 and 4 hold out "south" and "west". Every row is tested exactly once.
    """
    values = table[column].to_numpy()
    for held in sorted(set(values)):
        yield held, np.flatnonzero(values != held), np.flatnonzero(values == held)


def leave_one_direction_out(table):
    """Four rounds: each direction label is tested by models that never saw it."""
    yield from leave_one_out(table, "direction")


def random_image_split(n: int, test_fraction: float = 0.3, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A plain random split of images: the leaky protocol, kept only to measure the leak."""
    order = np.random.default_rng(seed).permutation(n)
    cut = int(round(n * (1.0 - test_fraction)))
    return np.sort(order[:cut]), np.sort(order[cut:])


def shared_groups(table, train: np.ndarray, test: np.ndarray, column: str = "trajectory") -> int:
    """How many groups (default: trajectories) have images on both sides of a split."""
    values = table[column].to_numpy()
    return len(set(values[train]) & set(values[test]))
