"""
simulate.py - a small point-scatterer radar simulator with known ground truth.

Author: Cameron Renteria

Purpose
-------
Make range-Doppler images whose clean version is known exactly: a handful of point
scatterers on a turning vehicle outline, optional returns from spinning wheels, the
same taper across the pulses as the published data, and white receiver noise at a
chosen level.

Why this exists
---------------
The real data set is 60 gigabytes and stays on the processing machine. Tests, the
automated checks on every change, and the lessons need images that can be made
anywhere in milliseconds, and a method can only be checked rigorously where the right
answer is known. The simulator follows the same signal model that was measured in the
published files:

    image = centred two-dimensional Fourier transform of (tapered scatterer returns)
            + white noise

Inputs
------
Scatterer positions (range row and Doppler column, which may fall between pixels) and
amplitudes, or a call to `vehicle_scatterers` that lays them out; the image size; the
noise power.

Outputs
-------
`Scene`, holding the clean complex image, the noisy complex image, and the noise power.

Side effects / non-obvious behaviour
------------------------------------
* Amplitudes are scaled so that a scatterer of amplitude a that sits exactly on a pixel
  gives a peak of |a| in the image, whatever the taper.
* The physics is deliberately minimal (no shadowing, no reflections between parts, no
  drift of a scatterer from one range bin to the next): enough to exercise every
  processing step, not to replace the data set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scene:
    """One simulated image with its ground truth."""

    clean: np.ndarray  # complex image without noise
    noisy: np.ndarray  # clean + white complex Gaussian noise
    noise_power: float  # mean noise power per pixel (same unit as |image|^2)


# --- 1. Image of a set of point scatterers ---------------------------------------------------
def scatterer_image(
    rows: np.ndarray,
    cols: np.ndarray,
    amplitudes: np.ndarray,
    shape: tuple[int, int] = (64, 128),
    taper: bool = True,
) -> np.ndarray:
    """Clean complex image of point scatterers at (row, column) positions.

    Each scatterer is a complex sinusoid along fast time (its frequency sets the range
    row) and along the pulses (its frequency sets the Doppler column). The Hamming taper
    of the published data is applied across the pulses when `taper` is true, then the
    two-dimensional Fourier transform focuses the returns. Zero Doppler is the centre
    column.

    The loop adds one scatterer per pass. For an image of 16 rows by 64 columns and two
    scatterers at (row 8, column 32) and (row 4, column 40):
      pass 1: range frequency 8/16 = 0.5 cycles per sample; Doppler frequency
              (32 - 32)/64 = 0 cycles per pulse (it sits at zero Doppler)
              -> a sinusoid along fast time that is constant from pulse to pulse
      pass 2: range frequency 4/16 = 0.25; Doppler frequency (40 - 32)/64 = 0.125
              -> its phase advances by an eighth of a turn from each pulse to the next
    The transform at the end turns each sinusoid into one bright spot at its position.
    """
    n_range, n_doppler = shape
    n = np.arange(n_range)[:, None]  # index of the fast-time sample, as a column
    m = np.arange(n_doppler)[None, :]  # index of the pulse, as a row
    weights = np.hamming(n_doppler) if taper else np.ones(n_doppler)
    data = np.zeros(shape, dtype=np.complex128)
    for row, col, amplitude in zip(np.atleast_1d(rows), np.atleast_1d(cols), np.atleast_1d(amplitudes)):
        range_frequency = row / n_range  # cycles per fast-time sample
        doppler_frequency = (col - n_doppler // 2) / n_doppler  # cycles per pulse, zero at the centre
        data += amplitude * np.exp(2j * np.pi * (range_frequency * n + doppler_frequency * m))
    data *= weights[None, :]
    image = np.fft.fftshift(np.fft.fft(np.fft.fft(data, axis=0), axis=1), axes=1)
    return image / (n_range * weights.sum())  # an amplitude of 1 gives a peak of 1


def add_noise(clean: np.ndarray, noise_power: float, rng: np.random.Generator) -> np.ndarray:
    """Add white complex Gaussian noise of mean power `noise_power` per pixel."""
    # The real and the imaginary part each carry half of the power.
    spread = np.sqrt(noise_power / 2.0)
    noise = rng.normal(0.0, spread, clean.shape) + 1j * rng.normal(0.0, spread, clean.shape)
    return clean + noise


# --- 2. A vehicle-like layout of scatterers ------------------------------------------------------
def vehicle_scatterers(
    rng: np.random.Generator,
    shape: tuple[int, int] = (64, 128),
    length_rows: float = 24.0,
    width_cols: float = 30.0,
    n_body: int = 60,
    wheels: bool = True,
    tilt: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scatterers along the outline of a turning vehicle, plus returns from its wheels.

    A turning vehicle maps to a slanted rectangle in the range-Doppler plane (its
    width becomes Doppler). Body scatterers sit on the edges of that rectangle with
    random strengths. Each axle adds a horizontal row of weak returns spread widely in
    Doppler: the points of a spinning wheel rim move at up to twice the vehicle's speed.
    Returns (rows, columns, amplitudes).

    The wheel loop runs twice, once per axle:
      pass 1: a row of 40 weak scatterers 35 % of the vehicle's length behind its centre
      pass 2: the same, 35 % of the length ahead of its centre
    """
    n_range, n_doppler = shape
    centre_row, centre_col = n_range / 2.0, n_doppler / 2.0
    # Body: each point is placed on one of the four edges of a rectangle, then the
    # rectangle is sheared by `tilt` (columns per row) to make it slanted.
    along = rng.uniform(-0.5, 0.5, n_body)  # position along the chosen edge
    edge = rng.integers(0, 4, n_body)  # which edge: 0 and 1 are the long sides, 2 and 3 the ends
    row_offset = np.where(edge < 2, along * length_rows, np.where(edge == 2, -0.5, 0.5) * length_rows)
    col_offset = np.where(edge < 2, np.where(edge == 0, -0.5, 0.5) * width_cols, along * width_cols)
    rows = centre_row + row_offset
    cols = centre_col + col_offset + tilt * row_offset
    amplitudes = rng.rayleigh(1.0, n_body) * np.exp(2j * np.pi * rng.uniform(size=n_body))
    if wheels:
        for axle in (-0.35, 0.35):  # rear and front axle, as fractions of the length
            count = 40
            wheel_rows = np.full(count, centre_row + axle * length_rows)
            wheel_cols = centre_col + rng.uniform(-0.45, 0.45, count) * n_doppler * 0.8
            wheel_amplitudes = 0.15 * rng.rayleigh(1.0, count) * np.exp(2j * np.pi * rng.uniform(size=count))
            rows = np.r_[rows, wheel_rows]
            cols = np.r_[cols, wheel_cols]
            amplitudes = np.r_[amplitudes, wheel_amplitudes]
    return rows, cols, amplitudes


def vehicle_scene(
    rng: np.random.Generator,
    shape: tuple[int, int] = (64, 128),
    peak_signal_to_noise_db: float = 20.0,
    taper: bool = True,
    **vehicle,
) -> Scene:
    """A vehicle-like scene with noise set so that its strongest pixel has the given ratio.

    peak signal-to-noise ratio = power of the strongest pixel / mean noise power, the
    quantity `arcade_isar.metrics.peak_signal_to_noise_db` measures. Extra keyword
    arguments (length_rows, width_cols, n_body, wheels, tilt) go to `vehicle_scatterers`.
    """
    rows, cols, amplitudes = vehicle_scatterers(rng, shape, **vehicle)
    clean = scatterer_image(rows, cols, amplitudes, shape, taper)
    noise_power = float(np.max(np.abs(clean) ** 2) / 10.0 ** (peak_signal_to_noise_db / 10.0))
    return Scene(clean=clean, noisy=add_noise(clean, noise_power, rng), noise_power=noise_power)
