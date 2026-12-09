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
    # >>> solution
    sigma = np.sqrt(noise)
    amplitude = np.abs(image)
    scale = np.maximum(amplitude - k * sigma, 0.0) / np.maximum(amplitude, 1e-300)
    return image * scale
    # <<< solution


def wiener_gain(local_power, noise):
    """Return the gain  signal / (signal + noise)  with  signal = max(local_power - noise, 0)."""
    # Hint: np.maximum(a, 0.0) clips negatives to zero.
    # >>> solution
    signal = np.maximum(local_power - noise, 0.0)
    return signal / (signal + noise)
    # <<< solution


def best_setting(settings, score):
    """Return the entry of `settings` for which score(setting) is largest."""
    # Hint: a loop that remembers the best score so far and the setting that gave it.
    # >>> solution
    best, best_score = None, -np.inf
    for setting in settings:
        value = score(setting)
        if value > best_score:
            best, best_score = setting, value
    return best
    # <<< solution


if __name__ == "__main__":
    checks.run(checks.lesson05, __name__)
