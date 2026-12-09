"""
autofocus.py - phase errors across the pulses, and two ways to remove them.

Author: Cameron Renteria

Purpose
-------
Simulate what imperfect motion compensation does to an image (a phase error that
varies from pulse to pulse smears every scatterer along Doppler) and undo it with the
two classical autofocus methods: minimum-entropy autofocus and the phase gradient
method.

Why this exists
---------------
The published images were focused with the vehicle's true trajectory, which a real
radar does not have. A leftover range error of a fraction of the 3.9 mm wavelength
between pulses is already a large phase error. Blur spreads each scatterer's energy
over many pixels, which lowers its peak-to-noise ratio as surely as added noise does,
so image quality depends on focus as much as on noise. These functions let the effect
be measured on the same data and with the same scores as the denoising.

The model
---------
image = centred Fourier transform, over the pulses m, of  z[r, m] * exp(i * phase[m])
where z are the well-focused pulses and phase[m] is one phase error per pulse, the same
for every range bin r (a range error of the whole target). Autofocus estimates the
phase from the blurred image alone and multiplies the pulses by exp(-i * phase).

Two things autofocus cannot recover, by construction: a constant phase (it changes no
pixel's power) and a phase that grows in a straight line across the pulses (it shifts
the whole image along Doppler without blurring it). Both are removed from every
estimate and from the measure of the remaining error.

Inputs / Outputs
----------------
Complex images (range bins x Doppler bins) in; complex images and phase vectors
(radians, one value per pulse) out.

Side effects / non-obvious behaviour
------------------------------------
* `minimum_entropy` minimizes the entropy of the normalized image power, using the
  exact gradient (the tests compare it with small finite steps). Entropy is lowest for
  the sharpest image; noise raises it for every phase alike, so the minimum stays in
  place until noise dominates the image.
* `phase_gradient` follows Wahl, Eichel, Ghiglia and Jakowatz (1994): centre the
  brightest scatterer of each range bin, cut a window around it, and estimate the phase
  step from pulse to pulse that all range bins share. It assumes one scatterer
  dominates each range bin; on simulated vehicle scenes, where several compete, the
  error left after it varied from 1.0 to 2.7 radians of a 1.8-radian error (three
  scenes), while on isolated points it is below 0.03 radians.
* Neither method is used for any result in this repository yet: the published images
  were already focused with the true trajectory. They are here for the autofocus
  experiment listed in docs/LITERATURE.md.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from arcade_isar.imaging import image_to_pulses, pulses_to_image

TINY = 1e-300


# --- 1. Phase errors ---------------------------------------------------------------------------------
def remove_linear(phase: np.ndarray) -> np.ndarray:
    """Subtract the best-fitting straight line (constant and slope) from a phase vector."""
    m = np.arange(len(phase))
    return phase - np.polyval(np.polyfit(m, phase, 1), m)


def quadratic_phase(n: int, edge_radians: float) -> np.ndarray:
    """A phase error shaped like a parabola that reaches `edge_radians` at both ends of the pulses.

    This is the error of an uncorrected constant radial acceleration, the first kind of
    motion error that blurs (a constant speed only shifts the image).
    """
    t = np.linspace(-1.0, 1.0, n)
    return edge_radians * t**2


def random_phase(
    n: int, typical_radians: float, correlation_pulses: float, rng: np.random.Generator
) -> np.ndarray:
    """A smooth random phase error whose root-mean-square value is `typical_radians`.

    White noise smoothed by a bell curve `correlation_pulses` wide, with constant and
    slope removed: a stand-in for what an imperfect trajectory estimate leaves behind.
    """
    from scipy.ndimage import gaussian_filter1d

    phase = gaussian_filter1d(rng.normal(size=n), correlation_pulses, mode="reflect")
    phase = remove_linear(phase)
    return phase * (typical_radians / np.sqrt(np.mean(phase**2)))


def apply_phase(image: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Multiply the pulses of an image by exp(i * phase) and re-form the image."""
    return pulses_to_image(image_to_pulses(image) * np.exp(1j * phase))


def phase_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Root-mean-square difference of two phase vectors, constant and slope removed (radians)."""
    return float(np.sqrt(np.mean(remove_linear(estimate - truth) ** 2)))


# --- 2. Minimum-entropy autofocus --------------------------------------------------------------------
def entropy_and_gradient(correction: np.ndarray, pulses: np.ndarray) -> tuple[float, np.ndarray]:
    """Entropy of the image formed after applying a phase correction, and its slope.

    With X = Fourier transform over the pulses of ( z[r, m] exp(i c[m]) ),
    p = |X|^2 / sum |X|^2 and entropy E = -sum p ln p, the slope of E with respect to
    the correction of pulse m is

        dE/dc[m] = (2 N / S) * sum over range of  Im( z[r, m] exp(i c[m]) * conj(G[r, m]) )

    where G is the inverse Fourier transform over Doppler of ( ln(p) * X ), S is the
    total power sum |X|^2 and N the number of pulses. The total power S does not depend
    on the phases (a phase changes no pulse's strength), which is what keeps the
    formula this short.
    """
    n = pulses.shape[-1]
    corrected = pulses * np.exp(1j * correction)
    x = np.fft.fft(corrected, axis=-1)
    power = x.real**2 + x.imag**2
    total = power.sum()
    p = np.maximum(power / total, TINY)
    log_p = np.log(p)
    entropy = float(-(p * log_p).sum())
    g = np.fft.ifft(log_p * x, axis=-1)
    gradient = (2.0 * n / total) * np.sum((corrected * np.conj(g)).imag, axis=0)
    return entropy, gradient


def minimum_entropy(image: np.ndarray, iterations: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Autofocus by minimizing image entropy over one phase per pulse.

    The search is done by a standard minimizer that uses the slope computed above (the
    limited-memory Broyden-Fletcher-Goldfarb-Shanno method, called "L-BFGS-B" in SciPy).
    It starts from a correction of zero and repeats: evaluate entropy and slope, step
    downhill, re-evaluate. Measured on a simulated vehicle image of 32 x 256 pixels
    blurred by a 6-radian parabola (`simulate.vehicle_scene`, seed 0, peak
    signal-to-noise ratio 40 dB), whose entropy is 5.382 blurred and 4.913 sharp:
      pass 1: entropy 5.343, the slope is large -> a long step
      pass 2: entropy 5.301, a shorter, better-aimed step
      ...     after 60 passes 4.889, lower than the sharp image itself.
    That last number shows the method's limit: with one free phase per pulse, the search
    can also sharpen noise and the overlap of nearby scatterers, so a lower entropy does
    not mean the true correction was found (on that scene the phase error fell only
    from 1.80 to 1.45 radians). On isolated point targets the same code removes the
    error completely (tests/test_autofocus.py).

    Returns (focused image, estimated phase error). The estimate is the phase that was
    removed, with constant and slope taken out so that the image is not shifted.
    """
    pulses = image_to_pulses(image)
    start = np.zeros(pulses.shape[-1])
    result = minimize(
        entropy_and_gradient,
        start,
        args=(pulses,),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": iterations},
    )
    correction = remove_linear(result.x)
    return pulses_to_image(pulses * np.exp(1j * correction)), -correction


# --- 3. Phase gradient autofocus ---------------------------------------------------------------------
def phase_gradient(
    image: np.ndarray, iterations: int = 6, window_fraction: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Autofocus by the phase gradient method.

    Each pass does five things:
      (1) for every range bin, roll its brightest pixel to zero Doppler, which removes
          that scatterer's own frequency;
      (2) keep only a window around it, which removes other scatterers and most noise;
      (3) return to the pulses, where every range bin now carries the same phase error
          plus its own constant;
      (4) estimate the phase step from each pulse to the next that all range bins
          share, by summing conj(previous pulse) x (current pulse) over the range bins
          (strong range bins count more, and each bin's constant cancels);
      (5) add the steps up, remove constant and slope, and correct the pulses.

    For 1200 pulses and the default settings:
      pass 1: window 600 columns wide. The image is still blurred, so a wide window is
              needed to catch each scatterer's smeared energy. Most of the error is
              removed in this pass.
      pass 2: window 480 columns (20 % narrower). The image is sharper, so a narrower
              window holds the scatterer and lets less noise in; what is estimated now
              is the smaller error that pass 1 left.
      passes 3 to 6: 384, 307, 245 and 196 columns, each refining the last.
    Returns (focused image, estimated phase error summed over the passes).
    """
    pulses = image_to_pulses(image)
    n = pulses.shape[-1]
    total = np.zeros(n)
    width = int(n * window_fraction)
    for _ in range(iterations):
        x = pulses_to_image(pulses)
        # (1) centre the brightest scatterer of each range bin
        shift = n // 2 - np.argmax(np.abs(x), axis=-1)
        centred = np.stack([np.roll(row, s) for row, s in zip(x, shift)])
        # (2) window around the centre
        half = max(width // 2, 8)
        window = np.zeros(n)
        window[n // 2 - half : n // 2 + half + 1] = 1.0
        # (3) back to the pulses
        g = image_to_pulses(centred * window)
        # (4) the phase step shared by all range bins, between neighbouring pulses
        step = np.angle(np.sum(np.conj(g[:, :-1]) * g[:, 1:], axis=0))
        # (5) add up the steps, remove constant and slope, correct the pulses
        estimate = remove_linear(np.concatenate([[0.0], np.cumsum(step)]))
        pulses = pulses * np.exp(-1j * estimate)
        total += estimate
        width = max(int(width * 0.8), 16)
    return pulses_to_image(pulses), remove_linear(total)
