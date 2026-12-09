"""
Lesson 8 - the gain network's input, loss and training pair.

Author: Cameron Renteria

Purpose: write the three pieces that surround the network: what it looks at, what it
is penalized for, and how one noisy recording becomes an input and a target.
Run:     python ex08_gain_network.py      (needs PyTorch)
"""

import numpy as np
import torch

from arcade_isar import imaging
from arcade_isar import lessons as checks


def features(image, noise_power):
    """Return the network input: 10 log10(|x|^2 / noise_power + 1e-4), clipped to [-30, 50], divided by 20.

    image is a complex torch tensor; the result is real with the same shape.
    """
    # Hint: image.real ** 2 + image.imag ** 2 is the power; torch.log10; torch.clamp(x, lo, hi).
    # >>> solution
    ratio = (image.real**2 + image.imag**2) / noise_power
    return torch.clamp(10.0 * torch.log10(ratio + 1e-4), -30.0, 50.0) / 20.0
    # <<< solution


def gain_loss(gain, noisy, target, noise_power):
    """Return the mean of |gain * noisy - target|^2 over all pixels, divided by noise_power.

    gain is real, noisy and target are complex, all the same shape; noise_power is a number.
    """
    # Hint: the error is complex; its power is real part squared plus imaginary part squared.
    # >>> solution
    error = gain * noisy - target
    return (error.real**2 + error.imag**2).mean() / noise_power
    # <<< solution


def training_pair(noisy_image):
    """Return (input, target): the even-pulse and odd-pulse images of one noisy recording (NumPy arrays)."""
    # Hint: imaging.split_interleaved(noisy_image, 2) returns the two halves, already lined up.
    # >>> solution
    even, odd = imaging.split_interleaved(np.asarray(noisy_image), 2)
    return even, odd
    # <<< solution


if __name__ == "__main__":
    checks.run(checks.lesson08, __name__)
