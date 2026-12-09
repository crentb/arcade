"""
Lesson 1 - complex images and decibels.

Author: Cameron Renteria

Purpose: the four small functions behind every picture in this project: power of a
complex number, decibels, dBm to watts, and finding the strongest pixel.
Run:     python ex01_decibels.py      (prints which functions pass)
"""

import numpy as np

from arcade_isar import lessons as checks


def power(x):
    """Return |x|^2 for a complex number or array: real part squared plus imaginary part squared."""
    # Hint: x.real and x.imag are the two parts. Do not use abs() here: writing it out once
    # shows what "power" means.
    # >>> solution
    return x.real**2 + x.imag**2
    # <<< solution


def to_db(p, reference=1.0):
    """Return a power ratio in decibels: 10 times log10 of (p / reference)."""
    # Hint: np.log10 works on arrays.
    # >>> solution
    return 10.0 * np.log10(p / reference)
    # <<< solution


def dbm_to_watts(dbm):
    """Return the power in watts of a level in dBm (0 dBm is one milliwatt)."""
    # Hint: undo the decibel formula, then remember that 1 mW = 0.001 W, which is -30 dB.
    # >>> solution
    return 10.0 ** ((dbm - 30.0) / 10.0)
    # <<< solution


def strongest_pixel(image):
    """Return (row, column) of the pixel with the largest power in a 2-D complex image."""
    # Hint: np.argmax gives one flat index; np.unravel_index turns it into (row, column).
    # >>> solution
    flat = np.argmax(power(image))
    row, col = np.unravel_index(flat, image.shape)
    return int(row), int(col)
    # <<< solution


if __name__ == "__main__":
    checks.run(checks.lesson01, __name__)
