"""
enhance.py - classical ways to raise the signal-to-noise ratio of a range-Doppler image.

Author: Cameron Renteria

Purpose
-------
Model-based improvement of the signal-to-noise ratio, each method in a few lines:
matched pulse weighting, thresholding (the sparse-reconstruction solution for a Fourier
image), a local Wiener gain, truncation of singular values, wavelet shrinkage, and
averaging of powers over looks or over neighbouring images.

Why this exists
---------------
These are the baselines a learned denoiser has to beat, and each one teaches a
different idea about where the gain comes from: knowing the signal's shape (matched
weighting), knowing the image is mostly empty (thresholding), knowing neighbours agree
(Wiener gain), knowing the scene is built from few patterns (singular values), or
simply measuring more than once (averaging).

Inputs
------
A complex image of shape (range bins, Doppler bins) and, for most methods, the mean
noise power per pixel (`arcade_isar.metrics.noise_power` estimates it from the image).

Outputs
-------
A complex image of the same shape for the methods that keep the phase; a power image
for the ones that average powers (their names end in `_power`).

Side effects / non-obvious behaviour
------------------------------------
* Thresholds are given in units of the noise amplitude sigma = sqrt(noise power), so
  one setting serves every noise level.
* `ideal_wiener_gain` and `best_real_gain` use the clean reference and are therefore
  not usable methods. They are yardsticks. The first is the ideal that the Wiener
  filter and the gain network aim at: the gain when every pixel's true signal power is
  known. The second is the strict ceiling for any method that multiplies each pixel by
  a number between 0 and 1: no such method can score higher on the same noisy image.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from arcade_isar.imaging import multilook_power, reweight_pulses

TINY = 1e-300


# --- 1. Matched pulse weighting -----------------------------------------------------------------
def matched_weighting(image: np.ndarray, taper: np.ndarray | None = None) -> np.ndarray:
    """Weight the pulses by the signal's own taper (default: Hamming) and re-form the image.

    The signal in this data set was tapered across the pulses but the noise was not, so
    the pulses near the ends carry little signal and full noise. Giving them less weight
    is the matched filter for a point scatterer: about +1.35 dB of peak-to-noise ratio
    for a Hamming taper, paid for with a wider Doppler response.
    """
    n = image.shape[-1]
    taper = np.hamming(n) if taper is None else taper
    return reweight_pulses(image, taper)


# --- 2. Thresholding: sparse reconstruction for a Fourier image -----------------------------
def soft_threshold(image: np.ndarray, noise: float, k: float = 2.0) -> np.ndarray:
    """Shrink every pixel's amplitude by k sigma and zero what falls below (phase kept).

    This is the exact minimizer of  1/2 ||x - image||^2 + k sigma ||x||_1 , the
    sparse-reconstruction problem ("find the closest image whose pixels are mostly
    zero") when the measurement is a full Fourier transform, as it is here.

    With sigma = 1 and k = 1, three pixels of amplitude 5, 0.5 and 2 become 4, 0 and 1:
    each loses 1, and the one that would go negative is set to zero.
    """
    shrink_by = k * np.sqrt(noise)
    amplitude = np.abs(image)
    return image * np.maximum(1.0 - shrink_by / np.maximum(amplitude, TINY), 0.0)


def hard_threshold(image: np.ndarray, noise: float, k: float = 3.0) -> np.ndarray:
    """Keep pixels whose amplitude exceeds k sigma unchanged; zero the rest."""
    return np.where(np.abs(image) > k * np.sqrt(noise), image, 0.0)


# --- 3. Wiener gains ---------------------------------------------------------------------------------
def local_wiener(image: np.ndarray, noise: float, window: tuple[int, int] = (3, 5)) -> np.ndarray:
    """Scale each pixel by an estimate of signal / (signal + noise) from its neighbourhood.

    The mean power around a pixel estimates signal + noise; subtracting the known noise
    power leaves the signal power S. The gain S / (S + noise) is near 1 on the target
    and near 0 on empty background. `window` is (range bins, Doppler bins).

    With noise = 1: a pixel whose neighbourhood has mean power 101 gets S = 100 and a
    gain of 100 / 101 = 0.99; one whose neighbourhood has mean power 1 gets S = 0 and a
    gain of 0.
    """
    local = uniform_filter(np.abs(image) ** 2, size=window, mode="nearest")
    signal = np.maximum(local - noise, 0.0)
    return image * (signal / (signal + noise))


def ideal_wiener_gain(image: np.ndarray, reference: np.ndarray, noise: float) -> np.ndarray:
    """The ideal Wiener gain: gain = |s|^2 / (|s|^2 + noise), with the true signal power |s|^2.

    Not a method (it needs the answer). It is the gain with the smallest expected error
    among gains that depend on the pixel's true signal power alone, and so the target
    that a local Wiener filter or a gain network tries to approximate.
    """
    signal = np.abs(reference) ** 2
    return image * (signal / (signal + noise))


def best_real_gain(image: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """The strict ceiling for gains between 0 and 1 applied pixel by pixel.

    For one noisy pixel x and its clean value s, the real number g that minimizes
    |g x - s|^2 is  Re(conj(x) s) / |x|^2 ; clipped to the range 0 to 1 it is the best
    any method that only scales pixels can do on this image. It uses the noise sample
    itself (through x and s together), which no real method can, so nothing is expected
    to reach it.
    """
    power = np.maximum(np.abs(image) ** 2, TINY)
    gain = np.clip((np.conj(image) * reference).real / power, 0.0, 1.0)
    return image * gain


# --- 4. Few patterns: singular values -----------------------------------------------------------------
def truncate_singular_values(image: np.ndarray, noise: float, margin: float = 1.0) -> np.ndarray:
    """Keep the singular components that rise above what noise alone would produce.

    Any matrix can be written as a sum of simple patterns (an outer product of one
    column and one row each), ordered by strength; the strengths are its singular
    values. A structured target needs few strong patterns, while noise spreads evenly
    over all of them. The largest singular value of a matrix of m by n complex Gaussian
    noise samples with mean power sigma^2 is close to sigma (sqrt(m) + sqrt(n)).
    Components above `margin` times that edge are kept; the rest, which cannot be told
    from noise, are dropped.
    """
    left, strengths, right = np.linalg.svd(image, full_matrices=False)
    edge = margin * np.sqrt(noise) * (np.sqrt(image.shape[0]) + np.sqrt(image.shape[1]))
    keep = strengths > edge
    return (left[:, keep] * strengths[keep]) @ right[keep]


# --- 5. Wavelet shrinkage ----------------------------------------------------------------------------
def wavelet_shrink(image: np.ndarray, noise: float, wavelet: str = "db2") -> np.ndarray:
    """Wavelet denoising (the BayesShrink rule) of the real and imaginary parts.

    Each part of complex noise with mean power sigma^2 has standard deviation
    sigma / sqrt(2). Wavelets suit pictures made of smooth regions and edges better
    than point-like radar images, which is why this baseline is included: it shows what
    a general image denoiser does on radar data.
    """
    from skimage.restoration import denoise_wavelet

    sigma_part = float(np.sqrt(noise / 2.0))
    settings = dict(sigma=sigma_part, wavelet=wavelet, mode="soft", method="BayesShrink", rescale_sigma=False)
    real = denoise_wavelet(np.ascontiguousarray(image.real, dtype=np.float64), **settings)
    imaginary = denoise_wavelet(np.ascontiguousarray(image.imag, dtype=np.float64), **settings)
    return real + 1j * imaginary


# --- 6. Averaging powers -----------------------------------------------------------------------------
def looks_power(image: np.ndarray, noise: float, parts: int = 4) -> np.ndarray:
    """Mean power of `parts` looks of one image, with the mean noise power subtracted.

    Averaging looks smooths the noise floor (its spread falls by `parts`); the known
    mean noise power is then subtracted so that empty pixels read about zero.
    """
    return np.maximum(multilook_power(image, parts) - noise, 0.0)


def temporal_power(images: list[np.ndarray], noise: float) -> np.ndarray:
    """Mean power of several images of the same target (neighbours in time), noise subtracted.

    The noise of each image is independent, so averaging K images divides the spread of
    the noise floor by K. The target changes slowly from one 0.1 s image to the next,
    so some blur is traded for the smoother floor.
    """
    mean_power = np.mean([np.abs(x) ** 2 for x in images], axis=0)
    return np.maximum(mean_power - noise, 0.0)


def single_power(image: np.ndarray, noise: float) -> np.ndarray:
    """Power of one image with the mean noise power subtracted: nothing averaged, for comparison."""
    return np.maximum(np.abs(image) ** 2 - noise, 0.0)


# --- 7. The methods that keep the phase, by name (used by the tests) ---------------------------------
# name -> function taking (image, noise power)
COHERENT_METHODS = {
    "soft threshold (2 sigma)": lambda x, n: soft_threshold(x, n, 2.0),
    "hard threshold (3 sigma)": lambda x, n: hard_threshold(x, n, 3.0),
    "local Wiener (3 x 5)": lambda x, n: local_wiener(x, n, (3, 5)),
    "singular-value truncation": lambda x, n: truncate_singular_values(x, n, 1.0),
    "wavelet shrinkage": lambda x, n: wavelet_shrink(x, n),
}
