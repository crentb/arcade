# Lesson 3: Noise and signal-to-noise ratio

**You will be able to:** estimate the noise level of an image from the image alone, and compute the three numbers this project uses to say how good an image is.

**Read first:** `arcade_isar/metrics.py`, blocks 1 and 2.

## The idea

Receiver noise adds a random complex number to every pixel. Its real and imaginary parts are independent bell-shaped (Gaussian) values. A useful fact follows: the **power** of a pure-noise pixel has an exponential distribution. Most noise pixels are weak, a few are strong, and

```
median of the noise power = ln(2) x mean of the noise power       (ln 2 = 0.693)
```

Why this matters: to know the noise level you want the mean noise power, but the image also holds the target, and a plain average over all pixels is pulled up by it. The median is not: as long as the target covers less than half of the pixels, the middle value of the sorted powers is a noise pixel. So

```
noise power = median(|x|^2) / ln 2
```

Three ways to say "how good":

- **Peak SNR**: strongest pixel over the mean noise power, in dB. Needs no reference.
- **Signal-to-error ratio**: `10 log10( sum |clean|^2 / sum |estimate - clean|^2 )`. Needs the clean image. For a raw noisy image it is the true SNR over the whole frame, and it is often negative: the target fills few pixels and the noise fills all of them.
- **SNR gain** of a method: its output's signal-to-error ratio minus its input's.

## Try it

```python
import numpy as np
from arcade_isar import simulate, metrics

scene = simulate.vehicle_scene(np.random.default_rng(0), shape=(64, 128), peak_signal_to_noise_db=20)
power = np.abs(scene.noisy) ** 2

print(scene.noise_power)                 # 0.09005   the truth (the simulator knows it)
print(power.mean())                      # 0.10849   plain average: 20 % too high, the target leaks in
print(metrics.noise_power(scene.noisy))  # 0.09155   median rule: within 2 %

print(metrics.peak_signal_to_noise_db(scene.noisy))                       # 19.8
print(metrics.signal_to_error_db(scene.noisy, scene.clean))   # -6.74
```

The exponential law itself, on 100,000 noise samples of mean power 1: the mean comes out 0.998, the median 0.688 (ln 2 = 0.693), and the fraction above 8 times the mean is 0.00034, which is `exp(-8)`. That last number is used in Lesson 9: a cut at 8 times the noise power lets about 3 noise pixels in 10,000 through.

## In the code

- **Block 1**: `noise_power` and `peak_snr_db`. One line each.
- **Block 2**: `signal_to_error_db`, `gain_db`, and `far_doppler_mask`. The mask exists because the clean reference of the real data still holds ground clutter near zero Doppler; restricting a metric to the mask avoids it.
- **Block 3**: `detection_score` asks a different question: if you rank pixels by brightness, how well does the ranking separate target pixels from background? 0.5 means not at all, 1.0 means perfectly. It uses ranks; equal scores share their average rank so that an image thresholded to mostly zeros is scored fairly.

On the real data the measured floors are -74.98, -79.96, -84.94 and -89.90 dBm for the files labelled -5, 0, +5 and +10 dB (`results/data_facts/data_facts.txt`). So the "SNR" in a file name means: the noise floor is -80 dBm minus that number.

## Exercises

`exercises/ex03_noise.py`: write `noise_power_from_median`, `peak_snr_db`, `signal_to_error_db`.

## Check yourself

1. In an image that is 70 % target, would the median rule still work? *(No: the middle pixel would be a target pixel. Estimate the noise from a region known to be empty instead.)*
2. A method outputs an all-zero image. What is its signal-to-error ratio? *(0 dB: the error equals the signal.)*
3. On the noisiest files the whole-frame SNR is about -16 dB while the peak SNR is above +20 dB. How can both be true? *(The peak compares one bright pixel with the noise in one pixel; the frame value compares the target's total energy with the noise summed over 319,200 pixels.)*
