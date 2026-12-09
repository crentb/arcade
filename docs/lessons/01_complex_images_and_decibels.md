# Lesson 1: Complex images and decibels

**You will be able to:** say what one pixel of a radar image is, turn it into a power, put that power on a decibel scale, and find the strongest pixel of an image.

**Read first:** `arcade_isar/imaging.py`, block 1 (Decibels).

## The idea

A radar image is a table of numbers with rows and columns, like a photograph. Two things are different.

1. **Each pixel is a complex number.** It has a real part and an imaginary part, or equivalently an amplitude (how strong the echo is) and a phase (where in its cycle the wave arrived). The picture you look at shows only the amplitude; the phase is what later lets pulses add up or cancel.
2. **The values span a huge range.** The strongest scatterer on a truck returns about ten thousand times more power than the noise. Plotted directly, everything but the few brightest pixels would look black. So radar people use decibels: a scale that counts factors of ten.

**Power** of a pixel `x` is `|x|^2 = real^2 + imag^2`.

**Decibels** compare a power with a reference: `dB = 10 * log10(power / reference)`. Ten times the power is +10 dB, a hundred times is +20 dB, half is about -3 dB.

**dBm** is decibels with one milliwatt as the reference. Taking `|x|^2` in watts, `dBm = 10 * log10(|x|^2) + 30`. In this data set the noise floors sit at -75 to -90 dBm and the brightest pixels near -50 dBm.

## Try it

```python
import numpy as np

x = np.array([3 + 4j, 1j, 2.0])
print(x.real, x.imag)        # [3. 0. 2.] [4. 1. 0.]
print(np.abs(x))             # [5. 1. 2.]       amplitude
print(np.abs(x) ** 2)        # [25.  1.  4.]    power
print(10 * np.log10(25))     # 13.98            25 times the power is about +14 dB
```

Now a whole image. `vehicle_scene` makes a small radar scene with a known answer:

```python
from arcade_isar import simulate

scene = simulate.vehicle_scene(np.random.default_rng(0), shape=(64, 128), peak_signal_to_noise_db=20)
print(scene.noisy.shape, scene.noisy.dtype)      # (64, 128) complex128

power = np.abs(scene.noisy) ** 2
row, col = np.unravel_index(np.argmax(power), power.shape)
print(row, col, power[row, col])                 # 20 42 8.733...
```

`shape` is (rows, columns) = (range bins, Doppler bins). `np.argmax` returns one number counting pixels row by row; `np.unravel_index` turns it back into a row and a column.

## In the code

Open `arcade_isar/imaging.py`, block 1.

- `power_db(x, reference)` is the decibel formula. Note `np.maximum(..., TINY)`: the logarithm of zero is minus infinity, so exact zeros are lifted to a tiny number first.
- `power_dbm(x)` adds the 30.
- `dbm_to_power(dbm)` goes the other way.

## Exercises

`exercises/ex01_decibels.py`: write `power`, `to_db`, `dbm_to_watts`, `strongest_pixel`.

## Check yourself

1. A pixel is `0 - 6j`. What is its power? *(36: the sign and which part it sits in do not matter.)*
2. One image has a noise floor of -75 dBm, another -90 dBm. How many times stronger is the first one's noise? *(15 dB = 10^1.5, about 32 times.)*
3. Why does the real data use the type `complex64` in this project when the files store `complex128`? *(Half the memory; seven significant digits are far more than noisy data carry. See `read_image` in `dataset.py`.)*
