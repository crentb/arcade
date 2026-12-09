"""
features.py - numbers that describe a range-Doppler image of a vehicle.

Author: Cameron Renteria

Purpose
-------
Reduce an image to (1) a small set of physically meaningful measurements - how big,
how bright, how spread in range and Doppler, how tilted the target is - and (2) a
compact picture (power averaged over blocks, in decibels) for convolutional networks.

Why this exists
---------------
Classical classifiers and the self-organizing map need a description of each image
with a fixed number of entries, and descriptions with a physical meaning can be checked
by eye: a truck is longer in range than a car, a turning vehicle is wider in Doppler
than one driving straight. The same table also serves the overview of the whole set.

Inputs
------
A complex image (range bins x Doppler bins) and its mean noise power.

Outputs
-------
`describe` gives a dict of named numbers (FEATURE_NAMES lists them in order);
`pooled_db` gives an array (133, 300) of block-averaged power in decibels.

Side effects / non-obvious behaviour
------------------------------------
* The measurements are taken on the excess power  max(P - cut, 0). By default the cut
  is 8 x the image's own noise power, which only about 3 noise pixels in 10,000
  survive. Measurements made that way change with the noise level, because a cleaner
  image shows more of the weak returns. To compare images across noise levels, pass
  one fixed `cut_power` (for example 8 x the noise of the noisiest level) and one fixed
  `reference_power`: every image is then described by the same part of its target.
* A weak target can vanish under the cut; then the extents are zero and the other
  measurements fall back to neutral values.
* Positions are in bins (range rows counted from the far edge, Doppler columns from
  zero Doppler); multiply by 7.5 cm or 10 Hz for physical units.
"""

from __future__ import annotations

import numpy as np

from arcade_isar.imaging import block_mean_power

EXCESS_FACTOR = 8.0  # target = power above 8 x the mean noise power
N_RANGE_PROFILE = 12  # coarse bins of the range profile
N_DOPPLER_PROFILE = 16  # coarse bins of the Doppler profile
TINY = 1e-30

FEATURE_NAMES = (
    [
        "energy_db",
        "peak_db",
        "area_px",
        "range_extent",
        "doppler_extent",
        "range_centroid",
        "doppler_centroid",
    ]
    + ["range_spread", "doppler_spread", "tilt", "elongation", "entropy", "contrast", "zero_doppler_fraction"]
    + [f"range_profile_{i:02d}" for i in range(N_RANGE_PROFILE)]
    + [f"doppler_profile_{i:02d}" for i in range(N_DOPPLER_PROFILE)]
)


def _extent(profile: np.ndarray, fraction: float = 0.98) -> float:
    """Number of bins that hold the central `fraction` of a profile's sum.

    Worked example: profile [0, 0, 2, 2, 2, 2, 0, 0] and fraction 0.98.
      running total / sum:  [0, 0, 0.25, 0.5, 0.75, 1, 1, 1]
      first bin where it reaches 1 %:  bin 2      (0.25 is the first value >= 0.01)
      first bin where it reaches 99 %: bin 5      (1.0 is the first value >= 0.99)
      extent = 5 - 2 + 1 = 4 bins: exactly the four bins that hold the target.
    """
    total = profile.sum()
    if total <= 0:
        return 0.0
    running = np.cumsum(profile) / total
    low = np.searchsorted(running, (1.0 - fraction) / 2.0)
    high = np.searchsorted(running, 1.0 - (1.0 - fraction) / 2.0)
    return float(high - low + 1)


def _coarse(profile: np.ndarray, bins: int) -> np.ndarray:
    """Profile summed into `bins` equal parts and scaled to sum to 1.

    Worked example: profile [1, 1, 2, 2, 3, 3] into 3 parts.
      the parts start at positions 0, 2 and 4
      sums of the parts: [1 + 1, 2 + 2, 3 + 3] = [2, 4, 6]
      scaled to sum to 1: [0.167, 0.333, 0.5]
    """
    starts = np.linspace(0, len(profile), bins + 1).astype(int)
    sums = np.add.reduceat(profile, starts[:-1])
    return sums / max(sums.sum(), TINY)


def describe(
    image: np.ndarray, noise: float, cut_power: float | None = None, reference_power: float | None = None
) -> dict[str, float]:
    """Physically meaningful measurements of one image (FEATURE_NAMES lists them).

    cut_power        power subtracted before measuring (default: 8 x noise)
    reference_power  what energy_db and peak_db are relative to (default: noise)
    """
    power = np.abs(image) ** 2
    cut = EXCESS_FACTOR * noise if cut_power is None else cut_power
    reference = noise if reference_power is None else reference_power
    excess = np.maximum(power - cut, 0.0)  # what rises above the cut: the target
    total = excess.sum()
    n_range, n_doppler = excess.shape
    rows = np.arange(n_range)
    cols = np.arange(n_doppler) - n_doppler // 2  # Doppler counted from zero Doppler
    range_profile = excess.sum(axis=1)  # how much target power each range row holds
    doppler_profile = excess.sum(axis=0)  # how much each Doppler column holds
    if total > 0:
        # Centroids: the power-weighted mean position along each axis.
        range_centroid = (rows * range_profile).sum() / total
        doppler_centroid = (cols * doppler_profile).sum() / total
        # Spreads: the power-weighted standard deviation of position along each axis.
        range_spread = np.sqrt(((rows - range_centroid) ** 2 * range_profile).sum() / total)
        doppler_spread = np.sqrt(((cols - doppler_centroid) ** 2 * doppler_profile).sum() / total)
        # Tilt: correlation between range and Doppler position of the target's power.
        # A turning vehicle draws a slanted shape; the sign follows the turn direction.
        covariance = (
            (rows[:, None] - range_centroid) * (cols[None, :] - doppler_centroid) * excess
        ).sum() / total
        tilt = covariance / max(range_spread * doppler_spread, TINY)
        # Elongation: ratio of the long to the short axis of the power distribution.
        shape_matrix = np.array([[range_spread**2, covariance], [covariance, doppler_spread**2]])
        short, long = np.linalg.eigvalsh(shape_matrix)
        elongation = float(np.sqrt(max(long, TINY) / max(short, TINY)))
        share = excess[excess > 0] / total
        entropy = float(-(share * np.log(share)).sum())
    else:
        range_centroid, doppler_centroid, range_spread, doppler_spread = n_range / 2.0, 0.0, 0.0, 0.0
        tilt, elongation, entropy = 0.0, 1.0, 0.0
    near_zero = slice(n_doppler // 2 - 10, n_doppler // 2 + 11)  # within 100 Hz of zero Doppler
    measured = {
        "energy_db": 10.0 * np.log10(max(total, TINY) / reference),
        "peak_db": 10.0 * np.log10(max(power.max(), TINY) / reference),
        "area_px": float((excess > 0).sum()),
        "range_extent": _extent(range_profile),
        "doppler_extent": _extent(doppler_profile),
        "range_centroid": float(range_centroid),
        "doppler_centroid": float(doppler_centroid),
        "range_spread": float(range_spread),
        "doppler_spread": float(doppler_spread),
        "tilt": float(tilt),
        "elongation": elongation,
        "entropy": entropy,
        "contrast": float(excess.std() / max(excess.mean(), TINY)),
        "zero_doppler_fraction": float(doppler_profile[near_zero].sum() / max(total, TINY)),
    }
    measured.update(
        {f"range_profile_{i:02d}": float(v) for i, v in enumerate(_coarse(range_profile, N_RANGE_PROFILE))}
    )
    measured.update(
        {
            f"doppler_profile_{i:02d}": float(v)
            for i, v in enumerate(_coarse(doppler_profile, N_DOPPLER_PROFILE))
        }
    )
    return measured


def pooled_db(image: np.ndarray, noise: float, floor_db: float = -10.0, ceil_db: float = 50.0) -> np.ndarray:
    """Mean power over blocks of 2 range x 4 Doppler bins, in decibels relative to `noise`: (133, 300).

    Averaging 8 pixels smooths the noise; clipping at `floor_db` hides the part of the
    scale below the floor, which carries no information about the target.
    """
    power = block_mean_power(image, 2, 4) / noise
    return np.clip(10.0 * np.log10(np.maximum(power, TINY)), floor_db, ceil_db).astype(np.float32)
