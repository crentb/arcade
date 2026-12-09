# Lesson 4: Pulses, the Fourier transform and matched weighting

**You will be able to:** explain how 1,200 pulses become one image, move between the two with NumPy, read the Doppler axis in physical units, and get 1.3 dB of signal-to-noise ratio (SNR) from knowing the signal's shape.

**Read first:** `arcade_isar/radar.py`; `arcade_isar/imaging.py`, blocks 2 to 4.

## The idea

The radar sends a pulse every 83.33 microseconds. In 0.1 s (one coherent processing interval, CPI) that is 1,200 pulses. For each range bin the radar therefore has 1,200 complex samples in a row, called **slow time**.

A scatterer moving toward or away from the radar changes its distance slightly from pulse to pulse, so the phase of its echo turns steadily: a sinusoid along slow time whose frequency is the **Doppler frequency**, `f_D = 2 v / wavelength`. A turning vehicle has parts moving at different radial speeds, so its parts have different Doppler frequencies. The **Fourier transform** along slow time sorts the 1,200 samples by frequency, and each part of the vehicle lands in its own column. That is the image: rows are range, columns are Doppler.

The numbers, all from `radar.py`:

- 1,200 pulses over 0.1 s give columns 10 Hz wide (1 / 0.1 s), spanning -6,000 to +5,990 Hz, with zero Doppler at column 600;
- the wavelength at 77 GHz is 3.893 mm, so one column is 0.0195 m/s of radial speed and the edge of the axis is 11.68 m/s;
- 266 rows over a 20 m window give 7.5 cm per row, with row 0 at the far edge.

**Windows.** Before the transform, the data set's authors multiplied the 1,200 samples by a Hamming window: a smooth hump, 1 in the middle and 0.08 at the ends. It suppresses the ripples (sidelobes) a strong scatterer would otherwise spread across the image. The price is that the pulses near the ends hardly count.

**The opening for SNR.** In these files the window was applied to the signal but the noise was added afterwards, so the noise is equally strong in every pulse while the signal is weak at the ends. Pulses that carry little signal and full noise should count less. Weighting each pulse by the signal's own shape is the **matched filter**. For a Hamming shape it raises a scatterer's peak-to-noise ratio by `mean(w^2) / mean(w)^2 = 1.36`, that is 1.35 dB, and widens the scatterer a little along Doppler.

## Try it

```python
import numpy as np
from arcade_isar import simulate, imaging

# One scatterer exactly on a pixel: row 8, column 32 of a 16 x 64 image.
one = simulate.scatterer_image([8], [32], [1.0], shape=(16, 64))
print(np.abs(one).max())                    # 1.0
print(np.abs(one[8, 30:35]).round(3))       # [0.005 0.435 1.    0.435 0.005]  the Hamming response

pulses = imaging.image_to_pulses(one)       # back to slow time
print(pulses.shape)                         # (16, 64)
print(np.abs(pulses[8, [0, 32, 63]]) / np.abs(pulses[8]).max())   # [0.078 1. 0.078]  the window

back = imaging.pulses_to_image(pulses)
print(np.allclose(back, one))               # True: the round trip is exact
```

A scatterer half-way between two columns loses signal, because its energy is split between them:

```python
half = simulate.scatterer_image([8], [32.5], [1.0], shape=(16, 64))
print(np.abs(half).max())                   # 0.8207   that is -1.72 dB
```

Matched weighting:

```python
w = np.hamming(64)
for image in (one, half):
    out = imaging.reweight_pulses(image, w)
    print(20 * np.log10(np.abs(out).max() / np.abs(image).max()))   # 1.39, then 2.13 (dB)
```

The on-pixel scatterer gains what theory says for 64 pulses. The half-way one gains more: the wider response loses less to the split. On the real data the gain averages 1.6 dB over 160 test scenes (`results/classical/classical_summary.csv`), between these two cases, because real scatterers fall anywhere between columns.

## In the code

- **`radar.py`**: a frozen dataclass of the published parameters, with every derived quantity as a property. Read the module notes: they say which numbers are published, which are measured, and which are informed readings.
- **`imaging.py` block 2**: `image_to_pulses` and `pulses_to_image`. `fftshift` moves zero frequency to the middle of the axis; `ifftshift` undoes it. Forgetting one of them is the classic bug: the image comes out split in half and swapped.
- **Block 3**: `unit_rms` scales weights so that white noise keeps its mean power. Then any change of the peak IS the change in peak-to-noise ratio. `reweight_pulses` is three lines.
- **Block 4**: `split_interleaved` takes every second pulse. Lesson 8 uses it.

## Exercises

`exercises/ex04_pulses.py`: write `doppler_axis_hz`, `image_to_pulses`, `pulses_to_image`, `weight_pulses`.

## Check yourself

1. A car part moves toward the radar at 1 m/s. Which column does it land in? *(f_D = 2 x 1 / 0.003893 = 514 Hz, about 51 columns from the centre.)*
2. Why must the weights be scaled to a mean square of 1 before comparing peaks? *(Otherwise the noise level changes too, and a bigger peak would not mean a better ratio.)*
3. If the noise had been added before the Hamming window, would matched weighting still gain 1.35 dB? *(No. Noise and signal would share the window; the best weighting would be flat and the window would simply have cost SNR.)*
