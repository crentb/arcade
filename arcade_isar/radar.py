"""
radar.py - the radar parameters of the simulated vehicle images and the axes they imply.

Author: Cameron Renteria

Purpose
-------
Hold the numbers that turn array indices into physical units: which Doppler frequency
(hertz) and radial speed (metres per second) a column stands for, and which range
(metres) a row stands for.

Why this exists
---------------
The published files store only a complex matrix. Its physical meaning comes from the
radar that was simulated (Pandey and Ram, "Classification of Automotive Targets Using
Inverse Synthetic Aperture Radar Images", 2022, Table I) and from the matrix size
itself. Keeping the parameters and the derived axes in one place stops each script from
deriving them differently.

Inputs
------
None; the default values are the simulation column of the paper's Table I plus the
matrix size measured in the files (266 range bins by 1200 Doppler bins).

Outputs
-------
`RadarParameters`, a frozen dataclass with derived quantities as properties, and
`DEFAULT`, the instance for the data set.

Words used here
---------------
pulse        one transmitted chirp; the radar sends one every 83.33 microseconds
slow time    the sequence of pulses; "slow" because it advances once per pulse
image        the picture formed from the 1200 pulses of one tenth of a second
             (radar texts call that stretch of pulses a coherent processing interval)
Doppler      the frequency shift caused by motion toward or away from the radar

Side effects / non-obvious behaviour
------------------------------------
* The spacing of the range bins is not given in the paper. It is taken as the 20 m
  range span divided by the 266 range bins in the files (7.5 cm); the data set's own
  pictures label the range axis 0 to 20 m. The paper's formula with the chirp rate and
  chirp duration of Table I gives 3 cm, which cannot hold a 20 m span in 266 bins, so
  the span is treated as the reliable number.
* Row 0 is the far edge of the range window (20 m) and the last row the near edge. Two
  measurements agree on this: the data set's pictures draw row 0 at the 20 m end, and
  the half of each vehicle at higher row numbers returns more power, as it must if it
  is the nearer half (received power falls with the fourth power of range). The script
  scripts/00_data_facts.py makes both measurements.
* Cross-range in metres needs the vehicle's turn rate in each image
  (cross-range = Doppler frequency x wavelength / (2 x turn rate)). The files do not
  carry the turn rate, so the axes here stop at Doppler frequency and radial speed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Speed of light in vacuum (metres per second).
SPEED_OF_LIGHT_M_PER_S = 299_792_458.0


@dataclass(frozen=True)
class RadarParameters:
    """Waveform and sampling parameters of the radar, and what they imply for one image."""

    # --- 1. Published parameters (paper's Table I, simulation column) ------------------
    carrier_hz: float = 77e9  # carrier frequency: 77 gigahertz
    chirp_rate_hz_per_s: float = 60e12  # how fast each pulse sweeps in frequency
    pulse_interval_s: float = 83.33e-6  # time from one pulse to the next
    image_interval_s: float = 0.1  # time span of the pulses that form one image
    sampling_hz: float = 5e6  # sampling frequency within a pulse (fast time)
    transmit_power_dbm: float = 25.0  # transmitted power
    range_span_m: float = 20.0  # range extent of an image (paper's figure captions)

    # --- 2. Matrix size measured in the published files --------------------------------
    n_range: int = 266  # rows: range bins
    n_doppler: int = 1200  # columns: Doppler bins = pulses in one image

    # --- 3. Derived quantities ---------------------------------------------------------
    @property
    def wavelength_m(self) -> float:
        """Carrier wavelength (metres): 3.9 mm at 77 gigahertz."""
        return SPEED_OF_LIGHT_M_PER_S / self.carrier_hz

    @property
    def pulse_rate_hz(self) -> float:
        """Pulses per second (12,000): also the width of the Doppler band seen without ambiguity."""
        return 1.0 / self.pulse_interval_s

    @property
    def pulses_per_image(self) -> int:
        """Pulses in one image (0.1 s / 83.33 microseconds = 1200), the number of Doppler bins."""
        return int(round(self.image_interval_s / self.pulse_interval_s))

    @property
    def doppler_bin_hz(self) -> float:
        """Width of one Doppler bin (hertz) = 1 / time span of the image: 10 Hz for 0.1 s."""
        return 1.0 / self.image_interval_s

    @property
    def velocity_bin_m_per_s(self) -> float:
        """Radial-speed step of one Doppler bin: speed = Doppler frequency x wavelength / 2."""
        return self.doppler_bin_hz * self.wavelength_m / 2.0

    @property
    def unambiguous_velocity_m_per_s(self) -> float:
        """Largest radial speed seen without folding: wavelength / (4 x pulse interval)."""
        return self.wavelength_m / (4.0 * self.pulse_interval_s)

    @property
    def range_bin_m(self) -> float:
        """Spacing of the range bins (metres): the 20 m span over 266 bins (see the module notes)."""
        return self.range_span_m / self.n_range

    # --- 4. Axes -----------------------------------------------------------------------
    def doppler_axis_hz(self) -> np.ndarray:
        """Doppler frequency of each column (hertz), zero at the centre column.

        The files store the Doppler axis with zero frequency in the middle (column
        n_doppler // 2 = 600). Counting columns from there and multiplying by the bin
        width gives -6000, -5990, ..., 0, ..., +5990 hertz.
        """
        return (np.arange(self.n_doppler) - self.n_doppler // 2) * self.doppler_bin_hz

    def velocity_axis_m_per_s(self) -> np.ndarray:
        """Radial speed of each column (metres per second)."""
        return self.doppler_axis_hz() * self.wavelength_m / 2.0

    def range_axis_m(self) -> np.ndarray:
        """Range of each row within the 20 m window (metres): row 0 is the far edge.

        Bin centres, from 20 m minus half a bin at row 0 down to half a bin at the
        last row (the module notes say how the orientation was established).
        """
        return self.range_span_m - (np.arange(self.n_range) + 0.5) * self.range_bin_m

    def cross_range_axis_m(self, turn_rate_rad_per_s: float) -> np.ndarray:
        """Cross-range of each column (metres) for a known turn rate (paper's equation 15).

        cross-range = Doppler frequency x wavelength / (2 x turn rate). The sign of the
        turn rate sets the orientation, and a turn rate near zero makes the scale
        meaningless, which is why images of straight drives are best read in Doppler.
        """
        if abs(turn_rate_rad_per_s) < 1e-9:
            raise ValueError("turn rate is zero: cross-range is undefined")
        return self.doppler_axis_hz() * self.wavelength_m / (2.0 * turn_rate_rad_per_s)


# The parameters of the published data set.
DEFAULT = RadarParameters()
