# Lesson 5: Classical ways to raise the signal-to-noise ratio (SNR)

**You will be able to:** explain where each classical method gets its gain, write two of them, and choose a setting on validation data.

**Read first:** `arcade_isar/enhance.py`; `scripts/03_classical_methods.py`.

## The idea

Noise can only be removed by knowing something about the signal that is not true of the noise. Each method uses a different piece of knowledge.

| Method | What it knows | What it does |
|:--|:--|:--|
| Matched weighting | the signal's shape across the pulses | weights pulses by that shape (Lesson 4) |
| Thresholding | the image is mostly empty | removes pixels that are no stronger than noise can be |
| Local Wiener gain | target pixels have target neighbours | scales each pixel by `signal / (signal + noise)` estimated nearby |
| Singular-value truncation | the image is built from few patterns | keeps only the patterns stronger than noise alone produces |
| Averaging looks or images | noise differs between measurements, the target does not | averages powers |

**Thresholding in detail.** Soft thresholding shrinks every amplitude by `k x sigma` (sigma is the noise amplitude) and sets what falls below zero to zero; the phase is kept. It is not an ad-hoc trick: it is the exact solution of the sparse-reconstruction problem "find the image closest to the data whose pixels are mostly zero" when the measurement is a full Fourier transform, as here.

**The Wiener gain.** If a pixel's signal power is S and the noise power is N, the scaling that minimizes the expected error is `S / (S + N)`: near 1 where signal dominates, near 0 where noise does. S is unknown, so it is estimated: the mean power in a small neighbourhood estimates S + N, and N is known from Lesson 3.

**Two yardsticks.** With the clean image in hand you can compute the true `S / (S + N)` for every pixel: the **ideal Wiener gain**. It is not a method, since it needs the answer; it is what the local estimate is trying to reach, so the distance to it is the room left for a better estimate. A second yardstick is stricter: for each noisy pixel x and its clean value s, the best possible multiplier is `Re(conj(x) s) / |x|^2`, clipped to between 0 and 1 (`best_real_gain`). No method that only scales pixels can beat that on the same image, because it uses the noise sample itself.

**Choosing k.** A threshold that is too low leaves noise; one that is too high cuts into the target. The honest way to choose: try several values on **validation** scenes, keep the best, and report the result on **test** scenes that played no part in the choice.

## Try it

```python
import numpy as np
from arcade_isar import simulate, metrics, enhance

scene = simulate.vehicle_scene(np.random.default_rng(2), shape=(128, 256), peak_signal_to_noise_db=18)
noise = metrics.noise_power(scene.noisy)              # estimated, as in practice

def gain(estimate):
    return metrics.gain_db(estimate, scene.noisy, scene.clean)

print(gain(enhance.soft_threshold(scene.noisy, noise, 2.5)))                 # 17.17
print(gain(enhance.hard_threshold(scene.noisy, noise, 3.5)))                 # 18.10
print(gain(enhance.local_wiener(scene.noisy, noise, (3, 5))))                # 14.38
print(gain(enhance.truncate_singular_values(scene.noisy, noise)))                        # 12.02
print(gain(enhance.ideal_wiener_gain(scene.noisy, scene.clean, scene.noise_power)))   # 22.69  ideal Wiener gain
print(gain(enhance.best_real_gain(scene.noisy, scene.clean)))                    # 24.12  the strict ceiling
```

The threshold has a best value:

```python
for k in (1.0, 2.0, 2.5, 3.0, 4.0, 6.0):
    print(k, round(gain(enhance.soft_threshold(scene.noisy, noise, k)), 2))
# 1.0 10.09 | 2.0 17.68 | 2.5 17.17 | 3.0 16.41 | 4.0 15.19 | 6.0 14.17
```

## In the code

- `enhance.py` blocks 1 to 6 are the methods, each a few lines under a docstring that says what it knows about the signal.
- `scripts/03_classical_methods.py` block 2 tunes each method on the validation scenes (`GRID` lists the settings tried), block 3 scores the chosen settings on the test scenes. Note what is passed as noise power: the **estimate** from each noisy image, not the true value, because a real system would not have the true value.
- Why two scores? Thresholding wins on signal-to-error ratio at low SNR but removes weak target pixels along with the noise, so its detection score is poor; the Wiener gain keeps them. Which is "better" depends on what the image is for.

## Exercises

`exercises/ex05_classical.py`: write `soft_threshold`, `wiener_gain`, `best_setting`.

## Check yourself

1. Why is a gain of about 17 dB possible at all on a frame whose input SNR is -14 dB? *(Almost all of the error is noise in empty pixels; zeroing those removes it at no cost to the target.)*
2. If you tuned k on the test scenes, what would be wrong with the reported number? *(It would be the best case for those particular scenes, not what to expect on new ones.)*
3. Averaging four looks does not lower the mean noise level. What does it improve? *(The spread of the noise floor: it becomes smoother, so weak returns stand out. See `multilook_power`.)*
