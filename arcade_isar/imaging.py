"""
imaging.py - move between the image and the pulses, and form looks.

Author: Cameron Renteria

Purpose
-------
The transforms every other module builds on: decibel scaling, the Fourier pair between
a range-Doppler image and the pulses it was formed from, re-weighting of the pulses,
splitting the pulses of one image into groups, and averaging the images of several
groups.

Why this exists
---------------
The published files hold focused images, but most ways of raising the signal-to-noise
ratio act on the pulses: weighting them, splitting them into groups with independent
noise, or averaging the images of several groups. These functions fix one convention
for that round trip so that image -> pulses -> image returns the input exactly.

Words used here
---------------
pulses      the radar's 1200 transmissions during one image; for each range bin they
            give 1200 complex samples in a row ("slow time")
look        an image made from only part of the pulses
decibel     ten times the base-10 logarithm of a power ratio (symbol dB); with one
            milliwatt as the reference the symbol is dBm

Conventions (measured on the data set by scripts/00_data_facts.py)
------------------------------------------------------------------
* An image is a complex array of shape (range bins, Doppler bins) = (266, 1200).
* The Doppler axis is centred: zero Doppler sits at column n // 2.
* Image = centred Fourier transform, along the pulses, of the range-compressed pulses.
  The signal part of the pulses carries a Hamming taper (the authors' control of
  sidelobes); the receiver noise is white in both domains and carries no taper.
* |image|^2 is power in watts: 10 log10(|x|^2) + 30 gives dBm.

Inputs / Outputs
----------------
NumPy arrays in, NumPy arrays out; no files are read or written.

Side effects / non-obvious behaviour
------------------------------------
`reweight_pulses` scales its weights to a mean square of 1, so white noise keeps its
mean power while the signal peak changes; the change in peak-to-noise ratio is then the
true gain or loss of the weighting.
"""

from __future__ import annotations

import numpy as np

# --- 1. Decibels -----------------------------------------------------------------------------
TINY = 1e-300  # keeps the logarithm finite for exact zeros


def power_db(x: np.ndarray, reference: float = 1.0) -> np.ndarray:
    """10 log10(|x|^2 / reference): the power of a complex image in decibels."""
    return 10.0 * np.log10(np.maximum(np.abs(x) ** 2, TINY) / reference)


def power_dbm(x: np.ndarray) -> np.ndarray:
    """Power of a complex image in dBm, taking |x|^2 as watts (one milliwatt is 0 dBm)."""
    return power_db(x) + 30.0


def dbm_to_power(dbm: float) -> float:
    """Power in watts of a level given in dBm."""
    return 10.0 ** ((dbm - 30.0) / 10.0)


# --- 2. Image <-> pulses ---------------------------------------------------------------------
def image_to_pulses(image: np.ndarray) -> np.ndarray:
    """Range-compressed pulses (range bins x pulses) that the image was formed from.

    Two steps along the last axis. First `ifftshift` moves zero Doppler from the middle
    column back to column 0, where the transform expects it. Then the inverse Fourier
    transform turns "how much of each Doppler frequency" back into "the sample of each
    pulse". Column m of the result is pulse m.
    """
    return np.fft.ifft(np.fft.ifftshift(image, axes=-1), axis=-1)


def pulses_to_image(pulses: np.ndarray) -> np.ndarray:
    """Range-Doppler image of a block of pulses (the inverse of `image_to_pulses`).

    The Fourier transform sorts the pulses of each range bin by frequency; `fftshift`
    then moves zero Doppler to the middle column.
    """
    return np.fft.fftshift(np.fft.fft(pulses, axis=-1), axes=-1)


def pulse_envelope(image: np.ndarray) -> np.ndarray:
    """Typical amplitude of each pulse (root of the mean square over range), with a peak of 1.

    A flat envelope means no taper; the clean signal of this data set follows a Hamming
    window, while noise alone is flat.
    """
    envelope = np.sqrt(np.mean(np.abs(image_to_pulses(image)) ** 2, axis=0))
    return envelope / envelope.max()


# --- 3. Pulse weighting ----------------------------------------------------------------------
def unit_mean_square(weights: np.ndarray) -> np.ndarray:
    """Scale a weight vector so that the mean of its squares is 1 (white noise keeps its power)."""
    weights = np.asarray(weights, dtype=float)
    return weights / np.sqrt(np.mean(weights**2))


def reweight_pulses(image: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Multiply the pulses by `weights` (one per pulse) and re-form the image.

    With weights equal to the signal's own taper this is a matched filter along the
    pulses: pulses that carry more signal count more. It raises the peak-to-noise ratio
    of a point scatterer by mean(w^2) / mean(w)^2 (1.36, or +1.35 dB, for a Hamming
    taper) and widens the Doppler response in exchange.
    """
    pulses = image_to_pulses(image)
    return pulses_to_image(pulses * unit_mean_square(weights))


def matched_weight_gain_db(taper: np.ndarray) -> float:
    """Gain in peak-to-noise ratio (decibels) of weighting pulses by the signal's own taper."""
    taper = np.asarray(taper, dtype=float)
    return float(10.0 * np.log10(np.mean(taper**2) / np.mean(taper) ** 2))


# --- 4. Groups of pulses, and looks ----------------------------------------------------------
def split_interleaved(image: np.ndarray, parts: int = 2) -> list[np.ndarray]:
    """Images from every `parts`-th pulse: independent noise, the same scene.

    Group j holds pulses j, j + parts, j + 2 parts, ... Each group spans the whole
    0.1 s, so the width of a Doppler bin is unchanged, but its pulses come `parts`
    times less often, so each image covers only the central 1/parts of the Doppler
    axis (columns n/2 - n/(2 parts) to n/2 + n/(2 parts) of the full image).
    Scatterers outside that band fold into it. Group j starts j pulses late; that
    delay is removed, so where nothing folds, all groups show the same signal at
    1/parts of the full amplitude, each with its own noise.

    This is the radar counterpart of splitting tomography projections into interleaved
    groups: the pieces see one scene and carry statistically independent noise.

    The loop, for 1200 pulses and parts = 2 (group size 600):
      pass 1 (j = 0): pulses 0, 2, 4, ..., 1198 -> an image of 600 columns; its delay
                      is zero, so the phase factor is exp(0) = 1 and nothing changes.
      pass 2 (j = 1): pulses 1, 3, 5, ..., 1199 -> an image of 600 columns. These
                      pulses are one pulse later. A scatterer in column k of the
                      600-column image has turned its phase by 2 pi k / 1200 in that
                      time, so every column k is multiplied by exp(-2 pi i k / 1200).
                      After that the two images agree wherever the target is.
    """
    n = image.shape[-1]
    if n % parts:
        raise ValueError(f"{n} pulses do not divide into {parts} equal groups")
    pulses = image_to_pulses(image)
    # Doppler of each column of a group image, in cycles per group sample, zero at the centre.
    k = np.fft.fftshift(np.fft.fftfreq(n // parts))
    images = []
    for j in range(parts):
        group = pulses_to_image(pulses[..., j::parts])
        # Remove the delay of j pulses: a phase that grows in a straight line across Doppler.
        images.append(group * np.exp(-2j * np.pi * k * j / parts))
    return images


def split_contiguous(image: np.ndarray, parts: int = 2) -> list[np.ndarray]:
    """Images from consecutive blocks of pulses (the classic "looks").

    Each block is 1/parts of the 0.1 s, so its Doppler resolution is `parts` times
    coarser, with no folding. The pulses outside the block are set to zero, which keeps
    the image at the full number of Doppler bins so that the looks share the grid of
    the input. Because the signal carries a taper across the pulses, blocks near the
    ends hold less signal than central ones.

    The loop, for 1200 pulses and parts = 4 (block size 300):
      pass 1 (j = 0): keep pulses 0 to 299, zero the rest, form the image
      pass 2 (j = 1): keep pulses 300 to 599, zero the rest, form the image
      ... and likewise for pulses 600 to 899 and 900 to 1199.
    """
    n = image.shape[-1]
    if n % parts:
        raise ValueError(f"{n} pulses do not divide into {parts} equal blocks")
    pulses = image_to_pulses(image)
    step = n // parts
    looks = []
    for j in range(parts):
        block = np.zeros_like(pulses)
        block[..., j * step : (j + 1) * step] = pulses[..., j * step : (j + 1) * step]
        looks.append(pulses_to_image(block))
    return looks


def multilook_power(image: np.ndarray, parts: int = 4) -> np.ndarray:
    """Mean power of `parts` consecutive looks (averaging powers, not complex values).

    Averaging the powers of independent looks leaves the mean noise level where it was
    but divides the spread of the noise floor by `parts`, so weak returns stand out
    from a smoother background. The price is Doppler resolution.
    """
    looks = split_contiguous(image, parts)
    # Each look holds 1/parts of the pulses; scaling by parts restores the input's noise level.
    return parts * np.mean([np.abs(look) ** 2 for look in looks], axis=0)


def block_mean_power(image: np.ndarray, range_factor: int = 2, doppler_factor: int = 4) -> np.ndarray:
    """Mean power over non-overlapping blocks of pixels: a smaller, smoother image.

    Used to hand a classifier a compact input: (266, 1200) with factors (2, 4) becomes
    (133, 300). Rows or columns that do not fill a block are dropped.

    How the reshape does it, on a tiny 2 x 4 power image with factors (2, 2):
        [[1, 3, 5, 7],        reshape to (1, 2, 2, 2): one row-block, two rows in it,
         [1, 3, 5, 7]]        two column-blocks, two columns in each
      block 1 holds 1, 3, 1, 3 -> mean 2;   block 2 holds 5, 7, 5, 7 -> mean 6
      result: [[2, 6]]
    Taking the mean over the "rows in a block" and "columns in a block" axes averages
    every block in one step, with no Python loop.
    """
    power = np.abs(image) ** 2
    rows = (power.shape[-2] // range_factor) * range_factor
    cols = (power.shape[-1] // doppler_factor) * doppler_factor
    power = power[..., :rows, :cols]
    shape = power.shape[:-2] + (rows // range_factor, range_factor, cols // doppler_factor, doppler_factor)
    return power.reshape(shape).mean(axis=(-3, -1))
