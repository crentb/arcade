"""
Lesson 3 - noise level and signal-to-noise ratio.

Author: Cameron Renteria

Purpose: estimate the noise of an image from the image itself, and put numbers on how
far the target stands above it and how close an estimate is to the truth.
Run:     python ex03_noise.py
"""

import numpy as np

from arcade_isar import lessons as checks


def noise_power_from_median(image):
    """Return the mean noise power per pixel, estimated as median(|x|^2) / ln(2)."""
    # Hint: np.median, np.abs(image) ** 2, np.log(2.0).
    raise NotImplementedError("write this function, then run this file again")


def peak_signal_to_noise_db(image):
    """Return the strongest pixel's power over the mean noise power, in dB."""
    # Hint: reuse noise_power_from_median; np.max finds the strongest pixel.
    raise NotImplementedError("write this function, then run this file again")


def signal_to_error_db(estimate, reference):
    """Return 10 log10( sum |reference|^2 / sum |estimate - reference|^2 )."""
    # Hint: np.sum over all pixels, top and bottom.
    raise NotImplementedError("write this function, then run this file again")


if __name__ == "__main__":
    checks.run(checks.lesson03, __name__)
