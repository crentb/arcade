"""
Lesson 5 - classical ways to raise the signal-to-noise ratio (SNR).

Author: Cameron Renteria

Purpose: write two of the baseline methods and the small search that picks a setting
on validation data.
Run:     python ex05_classical.py
"""

import numpy as np

from arcade_isar import lessons as checks


def soft_threshold(image, noise, k):
    """Shrink every pixel's amplitude by k * sqrt(noise); what falls below zero becomes 0. Keep the phase."""
    # Hint: new amplitude = max(|x| - k * sigma, 0). Keeping the phase means multiplying
    # x by (new amplitude / old amplitude). Guard against dividing by zero.
    raise NotImplementedError("write this function, then run this file again")


def wiener_gain(local_power, noise):
    """Return the gain  signal / (signal + noise)  with  signal = max(local_power - noise, 0)."""
    # Hint: np.maximum(a, 0.0) clips negatives to zero.
    raise NotImplementedError("write this function, then run this file again")


def best_setting(settings, score):
    """Return the entry of `settings` for which score(setting) is largest."""
    # Hint: a loop that remembers the best score so far and the setting that gave it.
    raise NotImplementedError("write this function, then run this file again")


if __name__ == "__main__":
    checks.run(checks.lesson05, __name__)
