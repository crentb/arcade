"""
Lesson 7 - splitting data without leaking.

Author: Cameron Renteria

Purpose: split a list of images into training and test parts by drive, count how many
drives a split shares, and see why a random split of images flatters a model.
Run:     python ex07_splits.py
"""

import numpy as np

from arcade_isar import lessons as checks


def split_by_direction(records, test_direction):
    """Return (train indices, test indices): every record whose "direction" equals
    test_direction goes to the test list, all others to the training list.

    records is a list of dicts with a "direction" key. Indices are positions in the list.
    """
    # Hint: enumerate(records) gives (index, record) pairs.
    raise NotImplementedError("write this function, then run this file again")


def shared_drives(records, train, test):
    """Return how many different "trajectory" values appear on both sides of a split."""
    # Hint: build one set of trajectories per side; set_a & set_b is their overlap.
    raise NotImplementedError("write this function, then run this file again")


def random_split(n, test_fraction, seed):
    """Return (train indices, test indices) of a random split of n images, as sorted lists."""
    # Hint: np.random.default_rng(seed).permutation(n) is a shuffled list of 0 .. n-1;
    # the last round(n * test_fraction) of it are the test images.
    raise NotImplementedError("write this function, then run this file again")


if __name__ == "__main__":
    checks.run(checks.lesson07, __name__)
