"""
metrics.py - noise floor, signal-to-noise ratio and measures of image quality.

Author: Cameron Renteria

Purpose
-------
Numbers that say how good a radar image is: how strong its noise is, how far the
target stands above it, how close a processed image is to a clean reference, and how
well weak target pixels can be told from noise.

Why this exists
---------------
"Better imaging" has to be a measurement. Each method in this project is scored with
the same functions, on the same scenes, against the same reference.

The measures
------------
noise_power                    mean noise power of an image, from its median (no reference needed)
peak_signal_to_noise_db        strongest pixel's power over the mean noise power
signal_to_error_db             energy of the reference over energy of the error (needs a clean reference)
gain_db                        signal_to_error_db of the output minus that of the input
amplitude_signal_to_error_db   the same score for methods that output power, not a complex image
target_background_db           mean power on target pixels over mean power elsewhere
detection_score                how well pixel brightness separates target pixels from noise
image_contrast, image_entropy  sharpness measures that need no reference

Inputs / Outputs
----------------
Complex or power images as NumPy arrays; floats out.

Side effects / non-obvious behaviour
------------------------------------
* `noise_power` assumes complex Gaussian noise seen once per pixel. The power of such a
  pixel follows an exponential distribution, for which  median = ln(2) x mean . The
  median ignores the bright target as long as the target covers less than half of the
  pixels.
* The clean reference used in this project is the weakest-clutter file of the same
  scene. It holds no receiver noise, but it does hold ground clutter near zero Doppler,
  which caps the highest signal-to-error ratio that can be measured there.
  `far_doppler_mask` gives the columns that avoid it.
"""

from __future__ import annotations

import numpy as np

LN2 = float(np.log(2.0))  # 0.693: median of exponential noise power, divided by its mean
TINY = 1e-300


# --- 1. Noise level and peak signal-to-noise ratio (no reference) ------------------------------
def noise_power(image: np.ndarray) -> float:
    """Mean noise power per pixel, estimated as median(|x|^2) / ln 2."""
    return float(np.median(np.abs(image) ** 2) / LN2)


def peak_signal_to_noise_db(image: np.ndarray, noise: float | None = None) -> float:
    """Strongest pixel's power over the mean noise power, in decibels."""
    noise = noise_power(image) if noise is None else noise
    return float(10.0 * np.log10(np.max(np.abs(image) ** 2) / max(noise, TINY)))


# --- 2. Measures against a clean reference ---------------------------------------------------------
def far_doppler_mask(shape: tuple[int, int], guard_bins: int = 30) -> np.ndarray:
    """True for pixels more than `guard_bins` columns away from zero Doppler.

    Ground clutter in the reference is concentrated in the columns around zero Doppler;
    scores restricted to this mask are free of it.
    """
    mask = np.ones(shape, dtype=bool)
    centre = shape[1] // 2
    mask[:, centre - guard_bins : centre + guard_bins + 1] = False
    return mask


def signal_to_error_db(estimate: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None) -> float:
    """10 log10( sum |reference|^2 / sum |estimate - reference|^2 ).

    For a noisy image this is its true signal-to-noise ratio over the whole frame. A
    perfect estimate gives infinity; an all-zero estimate gives exactly 0 decibels,
    because then the error is the signal itself.
    """
    if mask is not None:
        estimate, reference = estimate[mask], reference[mask]
    error = np.sum(np.abs(estimate - reference) ** 2)
    return float(10.0 * np.log10(np.sum(np.abs(reference) ** 2) / max(error, TINY)))


def gain_db(
    output: np.ndarray, noisy: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """How many decibels a method raised the signal-to-error ratio of its input."""
    return signal_to_error_db(output, reference, mask) - signal_to_error_db(noisy, reference, mask)


def amplitude_signal_to_error_db(
    estimate_power: np.ndarray, reference: np.ndarray, mask: np.ndarray | None = None
) -> float:
    """Signal-to-error ratio of the amplitude image, for methods that discard phase.

    Compares sqrt(estimate_power) with |reference|. Methods that average powers
    (several looks, several images in time) return power, not a complex image, so they
    are scored here.
    """
    a, b = np.sqrt(np.maximum(estimate_power, 0.0)), np.abs(reference)
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(10.0 * np.log10(np.sum(b**2) / max(np.sum((a - b) ** 2), TINY)))


# --- 3. Target against background --------------------------------------------------------------------
def target_mask(reference: np.ndarray, threshold_dbm: float = -85.0) -> np.ndarray:
    """Pixels where the clean reference exceeds `threshold_dbm`: the target's footprint."""
    return 10.0 * np.log10(np.maximum(np.abs(reference) ** 2, TINY)) + 30.0 > threshold_dbm


def target_background_db(power: np.ndarray, target: np.ndarray) -> float:
    """Mean power on the target footprint over mean power off it, in decibels."""
    return float(10.0 * np.log10(power[target].mean() / max(power[~target].mean(), TINY)))


def detection_score(score: np.ndarray, target: np.ndarray) -> float:
    """Probability that a random target pixel is brighter than a random background pixel.

    0.5 means brightness says nothing about where the target is; 1.0 means every target
    pixel is brighter than every background pixel. (This number is the area under the
    curve that plots detections against false alarms as a brightness threshold is
    lowered, the "receiver operating characteristic".)

    It is computed from ranks: sort all pixels by brightness and number them 1, 2, 3, ...
    Equal values share the average of their numbers, so a tie between a target pixel and
    a background pixel counts as half a win. That matters for thresholded images, where
    most pixels are exactly zero.

    Worked example with five pixels, brightness [0.1, 0.9, 0.4, 0.4, 0.2], of which
    pixels 2 and 3 are target (brightness 0.9 and 0.4):
      ranks:            [1, 5, 3.5, 3.5, 2]      (the two 0.4 values share rank 3.5)
      sum of the target ranks:  5 + 3.5 = 8.5
      subtract the smallest possible sum for two pixels, 1 + 2 = 3:      5.5
      divide by (2 target pixels x 3 background pixels = 6 pairs):       0.917
    Check by counting pairs: 0.9 beats all three background pixels (3 wins); 0.4 beats
    0.1 and 0.2 and ties with the other 0.4 (2.5 wins); 5.5 of 6.
    """
    from scipy.stats import rankdata

    values = np.asarray(score).ravel()
    is_target = np.asarray(target).ravel().astype(bool)
    n_target, n_background = int(is_target.sum()), int((~is_target).sum())
    if n_target == 0 or n_background == 0:
        return float("nan")
    ranks = rankdata(values, method="average")
    wins = ranks[is_target].sum() - n_target * (n_target + 1) / 2.0
    return float(wins / (n_target * n_background))


# --- 4. Sharpness without a reference ------------------------------------------------------------------
def image_contrast(power: np.ndarray) -> float:
    """Standard deviation of the power over its mean: higher for a sharper, cleaner image."""
    return float(np.std(power) / max(np.mean(power), TINY))


def image_entropy(power: np.ndarray) -> float:
    """Shannon entropy of the normalized power: lower for a sharper, cleaner image.

    The power is divided by its sum so that it adds up to 1 like a probability, and the
    entropy is  -sum p ln p . All the power in one pixel gives 0; power spread evenly
    over N pixels gives ln N, the largest possible value.
    """
    p = np.asarray(power, dtype=np.float64).ravel()
    p = p / max(p.sum(), TINY)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def equivalent_looks(power: np.ndarray, background: np.ndarray) -> float:
    """mean^2 / variance of the background power: 1 for one look, L for L averaged looks."""
    values = power[background]
    return float(values.mean() ** 2 / max(values.var(), TINY))
