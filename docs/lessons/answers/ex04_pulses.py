"""
Lesson 4 - the Fourier transform between pulses and the image.

Author: Cameron Renteria

Purpose: build the Doppler axis, move an image back to its pulses and forward again,
and weight the pulses.
Run:     python ex04_pulses.py
"""

import numpy as np

from arcade_isar import lessons as checks


def doppler_axis_hz(n, cpi_seconds):
    """Return the Doppler frequency (Hz) of each of n columns, zero at column n // 2.

    One column is 1 / cpi_seconds wide.
    """
    # Hint: np.arange(n) - n // 2 counts columns from the centre.
    # >>> solution
    return (np.arange(n) - n // 2) / cpi_seconds
    # <<< solution


def image_to_pulses(image):
    """Return the pulses (rows: range, columns: pulse number) that the image was formed from."""
    # Hint: two steps along the last axis: np.fft.ifftshift undoes the centring, then
    # np.fft.ifft undoes the transform. Both take axis=-1.
    # >>> solution
    return np.fft.ifft(np.fft.ifftshift(image, axes=-1), axis=-1)
    # <<< solution


def pulses_to_image(pulses):
    """Return the image of a block of pulses: the reverse of image_to_pulses."""
    # Hint: np.fft.fft then np.fft.fftshift, both along the last axis.
    # >>> solution
    return np.fft.fftshift(np.fft.fft(pulses, axis=-1), axes=-1)
    # <<< solution


def weight_pulses(image, weights):
    """Multiply the pulses by `weights`, scaled to a mean square of 1, and return the new image."""
    # Hint: divide the weights by np.sqrt(np.mean(weights ** 2)) first, so that white
    # noise keeps its power; then go to pulses, multiply, and come back.
    # >>> solution
    weights = weights / np.sqrt(np.mean(weights**2))
    return pulses_to_image(image_to_pulses(image) * weights)
    # <<< solution


if __name__ == "__main__":
    checks.run(checks.lesson04, __name__)
