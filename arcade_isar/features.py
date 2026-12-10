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
`describe_target` gives the same numbers measured on smoothed power, for following a
weak vehicle; `pooled_db` gives an array (133, 300) of block-averaged power in decibels.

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
* A cut of 8 x the noise is needed pixel by pixel, because single noise pixels stray far
  above their mean. `describe_target` first averages the power over 7 x 15 pixels, which
  lets the cut drop to about 1.5 x the noise, and then drops small isolated groups of
  pixels. It trades fine detail (the averaging blurs by a few bins) for reach.
* Positions are in bins (range rows counted from the far edge, Doppler columns from
  zero Doppler); multiply by 7.5 cm or 10 Hz for physical units.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.special import gammainccinv

from arcade_isar.imaging import block_mean_power

EXCESS_FACTOR = 8.0  # target = power above 8 x the mean noise power
N_RANGE_PROFILE = 12  # coarse bins of the range profile
N_DOPPLER_PROFILE = 16  # coarse bins of the Doppler profile
TINY = 1e-30

# Settings of `target_excess`, the recipe that keeps a weak vehicle measurable.
SMOOTHING_WINDOW = (7, 15)  # pixels averaged before the cut: 7 range bins x 15 Doppler bins = 105
FALSE_ALARM = 1e-5  # chance that a smoothed pixel holding only noise passes the cut
MIN_GROUP_PX = 105  # smallest connected group of pixels kept: one smoothing window's worth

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
    return _measure(excess, float(power.max()), reference)


def cut_factor(looks: int, false_alarm: float = FALSE_ALARM) -> float:
    """Multiple of the mean noise power that the mean of `looks` noise pixels exceeds with chance `false_alarm`.

    The power of one noise pixel follows an exponential distribution, so a single pixel
    is often far above the mean: one in 100,000 exceeds 11.5 times the mean. The mean
    of several pixels strays much less, so a cut can sit much closer to the noise:
        pixels averaged      1      15      45     105
        factor           11.51    2.50    1.77    1.47      (chance of 1 in 100,000)
    The mean of n exponential values follows a gamma distribution with shape n, and
    `gammainccinv` inverts the upper tail of that distribution.
    """
    return float(gammainccinv(looks, false_alarm) / looks)


def background_power(image: np.ndarray, window: tuple[int, int] = SMOOTHING_WINDOW) -> float:
    """The level of the averaged power where there is no vehicle: the median of the local mean.

    The power is averaged over `window`, as in `target_excess`, and the median of that
    map is taken. A vehicle covers a small part of an image, so the median sits in the
    empty part, whatever the single pixels there look like.

    For an image as stored this is close to its noise power, the number
    `metrics.noise_power` gets from single pixels (on the data set of this project the
    two differ by less than 1 % in the typical image; where a large vehicle fills much
    of the image the single-pixel number reads up to 10 % higher). After noise has been
    removed the two part ways: most single pixels are then close to zero and their
    median says nothing, while the averaged power still has a typical level. Use this
    function to give `target_excess` the background of an image that is no longer
    plain noise.
    """
    smooth = ndimage.uniform_filter(np.abs(image) ** 2, size=window, mode="nearest")
    return float(np.median(smooth))


def target_excess(
    image: np.ndarray,
    noise: float,
    floor_power: float | None = None,
    window: tuple[int, int] = SMOOTHING_WINDOW,
    false_alarm: float = FALSE_ALARM,
    min_group: int = MIN_GROUP_PX,
) -> np.ndarray:
    """Smoothed power above a cut set just over the noise, with the specks of noise removed.

    Three steps:
      1. Average the power over `window` (range bins x Doppler bins) and subtract the
         noise power: what is left estimates the vehicle's own power. Averaging steadies
         the noise, so the cut can drop from 8 x the noise power (`describe`) to about
         1.5 x: weak parts of a vehicle that no single pixel shows now count.
      2. Keep the pixels where that estimate exceeds the cut. With F = `cut_factor`
         (1.47 for the default window), the cut is the larger of two numbers:
           (F - 1) x noise     what smoothed noise alone exceeds with chance `false_alarm`;
           F x floor_power     a fixed depth, used only when `floor_power` is given.
         The second number makes every file be measured to the same depth into the
         vehicle at most. Without it a file with little noise would be measured deeper
         than a file with none, and the same vehicle would come out larger.
      3. Join the kept pixels into connected groups (pixels that touch by a side or a
         corner) and drop every group smaller than `min_group` pixels. The noise that
         still passes the cut comes as small, isolated specks; a vehicle comes as
         large groups.

    Worked example of step 2 with F = 1.47 and floor_power = 1:
        noise 0 (a file without noise):  cut = larger of 0.00 and 1.47 = 1.47
        noise 1:                         cut = larger of 0.47 and 1.47 = 1.47
        noise 10:                        cut = larger of 4.70 and 1.47 = 4.70
    Worked example of step 3 on a small mask (1 = above the cut) with min_group = 3:
        1 1 0 0 0        group A: the three touching pixels on the left  -> kept
        0 1 0 0 1        group B: the single pixel on the right          -> dropped
        0 0 0 0 0
    Returns an array shaped like the image: the vehicle's estimated power minus the cut
    where a pixel is kept, and 0 everywhere else.
    """
    smooth = ndimage.uniform_filter(np.abs(image) ** 2, size=window, mode="nearest")
    signal = smooth - noise  # the vehicle's own power, as far as the noise allows it to be known
    factor = cut_factor(window[0] * window[1], false_alarm)
    cut = (factor - 1.0) * noise
    if floor_power is not None:
        cut = max(cut, factor * floor_power)
    above = signal > cut
    # `label` numbers the connected groups 1, 2, 3, ... (0 marks the pixels below the cut);
    # the 3 x 3 block of ones says that touching by a corner also connects two pixels.
    groups, _ = ndimage.label(above, structure=np.ones((3, 3)))
    sizes = np.bincount(groups.ravel())  # sizes[k] = number of pixels of group k
    large = sizes >= min_group
    large[0] = False  # group 0 is the background, never part of the target
    return np.where(large[groups], signal - cut, 0.0)


def describe_target(
    image: np.ndarray,
    noise: float,
    floor_power: float | None = None,
    reference_power: float | None = None,
    **settings,
) -> dict[str, float]:
    """The measurements of `describe`, taken on `target_excess` instead of on single pixels.

    Use this to follow one vehicle through noise levels or through time: it keeps a weak
    vehicle measurable where `describe` with a high fixed cut leaves a handful of pixels.
    `settings` are passed to `target_excess` (window, false_alarm, min_group).
    """
    excess = target_excess(image, noise, floor_power, **settings)
    reference = noise if reference_power is None else reference_power
    return _measure(excess, float(np.max(np.abs(image) ** 2)), reference)


def _measure(excess: np.ndarray, peak_power: float, reference: float) -> dict[str, float]:
    """The named measurements of a map of excess power (`describe` and `describe_target` share it).

    excess       power above the cut in every pixel, 0 where there is no target
    peak_power   power of the strongest pixel of the image, before any cut
    reference    power that energy_db and peak_db are relative to
    """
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
        "peak_db": 10.0 * np.log10(max(peak_power, TINY) / reference),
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
