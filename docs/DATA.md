# The data: what the published files contain

Everything here was measured on the files themselves by [scripts/00_data_facts.py](../scripts/00_data_facts.py); the numbers are in [results/data_facts/data_facts.txt](../results/data_facts/data_facts.txt) (80 scenes sampled, seed 0). Where a statement is a reading of the evidence instead of a measurement, it says so.

## Source

"Dataset of simulated inverse synthetic aperture radar (ISAR) images of automotive targets", N. Pandey and S. S. Ram, IEEE DataPort, 2021, digital object identifier (DOI) [10.21227/hjw9-d428](https://doi.org/10.21227/hjw9-d428), Creative Commons Attribution. It is described in N. Pandey and S. S. Ram, "Classification of Automotive Targets Using Inverse Synthetic Aperture Radar Images", IEEE Transactions on Intelligent Vehicles 7(3), 675-689, 2022 (DOI 10.1109/TIV.2022.3146639; arXiv:2101.12535).

The set has five vehicles, one zip archive each. This project uses two: `Truck.zip` (30,244,544,851 bytes) and `Fullsize_car.zip` (30,190,192,471 bytes). The simulated radar is a 77 GHz linear frequency-modulated radar with a pulse interval of 83.33 microseconds and a coherent processing interval (CPI) of 0.1 s, standing at a four-way junction.

## Organization

| Level | Values |
|:--|:--|
| Vehicle | truck, full-size car |
| Maneuver | left turn, right turn, U-turn, straight |
| Direction | east, north, south, west (the label in the folder names) |
| Condition | receiver noise at signal-to-noise ratio (SNR) labels -5, 0, +5, +10 dB; ground clutter at wind speeds 2.5, 5, 7.5, 10 m/s |
| Image number | CPI 2 to 49: one image per 0.1 s of a 5 s drive |

- 32 trajectories (vehicle x maneuver x direction), 1,498 scenes (one instant of one trajectory), and every scene is present under all 8 conditions: 11,984 images.
- 749 images per vehicle and condition; 44 to 48 per trajectory and condition.
- Each image comes twice: a MATLAB file with the complex data and a picture (`.png`) drawn by the authors. There is no noise-free, clutter-free version in the archives.

## One image

Each MATLAB file (version 5, about 4.9 MB) holds one variable, `rd`: a complex128 matrix of 266 rows by 1,200 columns.

| Property | Finding | How it was established |
|:--|:--|:--|
| Domain | `rd` is the focused range-Doppler image, not raw pulses | Its energy is most concentrated as stored; a Fourier transform along either axis spreads it |
| Columns | Doppler, 10 Hz per column, zero Doppler at column 600 | 1,200 pulses in 0.1 s; the clutter's Doppler centroid sits at column 601 |
| Rows | Range, 7.5 cm per row over a 20 m window, **row 0 at the far edge** | The authors' pictures label the axis 0 to 20 m with row 0 at 20 m; the high-row half of a truck's footprint holds 8.2 dB more energy (all 40 sampled scenes), as the 1/r^4 law requires of the nearer half. The spacing is a reading: the paper gives no bin size, and its Table I formula would give 3 cm |
| Scale | `abs(rd)^2` is power in watts | With that reading the noise floors land on round dBm values (next table) |
| Slow-time taper | The target signal carries a Hamming window across the 1,200 pulses | Signal envelope: 0.076 at the first pulse, 0.981 in the middle, 0.083 at the last; Hamming fits best (edge over middle 0.088 against 0.080) |
| Fast-time taper | The signal envelope along the 266 fast-time samples is a one-sided ramp, 0.12 to 1.0 | Measured; the paper does not describe it |

## Noise and clutter

| Condition | Noise floor (dBm) | Peak (dBm) |
|:--|--:|--:|
| `noise_-5dB` | -74.98 | -49.5 |
| `noise_+0dB` | -79.96 | -49.9 |
| `noise_+5dB` | -84.94 | -50.0 |
| `noise_+10dB` | -89.90 | -50.0 |
| `clutter_2.5mps` | -138.9 (far from zero Doppler) | -49.8 |
| `clutter_10mps` | -124.6 (far from zero Doppler) | -49.9 |

- **The SNR label is a noise floor.** Floor = -80 dBm minus the label, to within 0.1 dB. It is not the ratio of the target's power to the noise in the image: over a whole frame that ratio is -16 dB for the "-5 dB" files and -1 dB for the "+10 dB" files ([results/classical/classical_summary.csv](../results/classical/classical_summary.csv), column `input_ser_db_mean`).
- **The noise is white and unwindowed.** Neighbouring pixels are uncorrelated (0.002 along either axis) and the noise envelope across pulses is flat (0.98 to 1.00). The noise therefore did not pass through the Hamming window that shaped the signal. This is what makes matched pulse weighting gain SNR on these files.
- **The clutter files hold no receiver noise.** Far from zero Doppler their floor is 35 to 49 dB below the cleanest noisy files.
- **All eight conditions of a scene share one target signal.** A noisy image minus the `clutter_2.5mps` image of the same scene, in clutter-free columns, has exactly the power of the noise floor (-75.00, -80.00, -85.00, -90.00 dBm), and the difference of two noisy versions has the summed power of their two noise floors to within 0.03 dB.
- **Noise draws are independent between levels** (correlation 0.002).

## The clean reference

Because the target is identical in all conditions and the clutter files carry no noise, the `clutter_2.5mps` image of a scene is used as its **clean reference**: the answer a denoiser should approach. Its one flaw is the clutter itself, which is concentrated in the columns around zero Doppler. Every reference-based score is therefore also computed on the columns more than 300 Hz from zero Doppler (`gain_far_db`), as a check that the clutter does not drive a conclusion.

## Quirks worth knowing

1. **The clutter grows toward the far edge.** Near zero Doppler it is 4.6 dB stronger at row 0 than at row 265, and row 0 is the far edge by the two tests above. Ground clutter should fall with range. This is a property of the simulated files, recorded here so that nobody builds a range-dependent clutter model on it.
2. **Wheels spread far in Doppler.** The spinning wheels of a vehicle draw horizontal dotted lines several kHz wide at the range of each axle (visible in [figures/first_look.png](figures/first_look.png)), far wider than the body.
3. **The authors' pictures** use a blue-to-red colour scale from -90 to -40 dBm with cross-range in metres on the horizontal axis. Cross-range needs the turn rate of each image, which the files do not carry; this project plots Doppler instead. [figures/reader_check.png](figures/reader_check.png) shows one of their pictures next to this project's rendering of the same file.
