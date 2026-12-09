# Results

Every number on this page comes from the final run of [scripts/run_all.sh](../scripts/run_all.sh) (version 0.1.0, 9 December 2026) and can be traced to a table in [results/](../results). How each number was produced is in [METHODS.md](METHODS.md); what the data files contain is in [DATA.md](DATA.md).

Unless a table says otherwise, values are means over the 160 test scenes (the west approach direction, never used for training or tuning), at each of the four noise levels. A level is named by the label in the data set's folder names. That label is a noise floor, not a signal-to-noise ratio (SNR): measured over the whole frame against the clean reference, the input's SNR is -16.0, -11.0, -6.0 and -1.0 dB for the labels -5, 0, +5 and +10 dB, with a standard deviation over scenes of 9.8 dB.

## 1. The data

Measured on 80 sampled scenes ([results/data_facts/data_facts.txt](../results/data_facts/data_facts.txt)); the evidence for each statement is in [DATA.md](DATA.md).

- The four noise labels are noise floors of -74.98, -79.96, -84.94 and -89.90 dBm: -80 dBm minus the label, to within 0.1 dB.
- All eight versions of a scene hold one and the same target signal: a noisy image minus its reference, in columns free of clutter, has exactly the power of the noise floor (-75.00, -80.00, -85.00 and -90.00 dBm). The `clutter_2.5mps` image therefore serves as a clean reference.
- The noise is white: neighbouring pixels correlate by 0.002 along either axis, and noise of two levels by 0.002.
- The target signal carries a Hamming taper across the 1,200 pulses (envelope 0.076 at the first pulse, 0.981 in the middle, 0.083 at the last), but the noise does not (0.98 to 1.00). Weighting the pulses by the same taper should therefore raise the peak-to-noise ratio by 1.32 dB (figure [pulse_domain.png](figures/pulse_domain.png), panels a and b).
- The even-numbered and the odd-numbered pulses of one recording form two images of the same target with independent noise: their difference holds no target (panels c and d). This is what lets a network learn to denoise from single recordings.

## 2. Classical methods

Gain in signal-to-error ratio over the whole frame, in dB (higher is better). Each setting was tuned on the 80 validation scenes ([results/classical/](../results/classical)).

| Method (tuned setting) | -5 dB | 0 dB | +5 dB | +10 dB |
|:--|--:|--:|--:|--:|
| Hard threshold (3.5 times the noise amplitude) | 22.24 | 19.21 | 16.52 | 14.08 |
| Soft threshold (2.5 times the noise amplitude) | 21.64 | 18.52 | 15.64 | 12.94 |
| Local Wiener gain (window 11 x 31 pixels) | 21.00 | 19.09 | 17.17 | 15.20 |
| Singular-value truncation (1.2 times the largest singular value of noise alone) | 18.69 | 15.43 | 12.78 | 10.74 |
| Wavelet shrinkage | 14.60 | 13.01 | 11.05 | 8.93 |
| *Ideal Wiener gain (needs the clean image)* | *25.88* | *23.10* | *20.44* | *17.81* |
| *Best real gain per pixel (needs the clean image)* | *27.33* | *24.55* | *21.89* | *19.27* |

Detection score: the chance that a pixel of the target is brighter than a pixel of the background (0.5 is a coin toss, 1 is perfect):

| Method | -5 dB | 0 dB | +5 dB | +10 dB |
|:--|--:|--:|--:|--:|
| Noisy input | 0.590 | 0.659 | 0.760 | 0.874 |
| Local Wiener gain | 0.843 | 0.903 | 0.946 | 0.970 |
| Singular-value truncation | 0.690 | 0.774 | 0.871 | 0.942 |
| 4 looks (power only) | 0.656 | 0.748 | 0.850 | 0.929 |
| Matched pulse weighting | 0.626 | 0.713 | 0.820 | 0.917 |
| 3 images in time (power only) | 0.619 | 0.698 | 0.797 | 0.893 |
| Wavelet shrinkage | 0.575 | 0.663 | 0.778 | 0.903 |
| Soft threshold | 0.528 | 0.560 | 0.618 | 0.715 |
| Hard threshold | 0.515 | 0.533 | 0.571 | 0.640 |
| *Ideal Wiener gain (needs the clean image)* | *0.999* | *0.999* | *0.999* | *0.999* |

What the two tables say together:

1. **The local Wiener gain is the best classical method.** It comes within 4.9, 4.0, 3.3 and 2.6 dB of the ideal Wiener gain, and it has the best detection score of every method that does not see the clean image.
2. **The two scores can disagree, and here they do.** The thresholds lead the gain at the two noisiest levels, yet they are the worst detectors, below the noisy input itself: they set weak target pixels to zero along with the noise. That removes error energy, which the gain rewards, but weak target pixels then tie with the background, which the detection score penalizes. Ranked by gain alone, the wrong method would have been chosen.
3. **Matched pulse weighting raises the peak-to-noise ratio by 1.61, 1.64, 1.65 and 1.67 dB** (standard deviation over scenes 0.45 to 0.53 dB), more than the 1.32 dB predicted for a scatterer centred on a pixel: a scatterer that falls between two pixels loses less of its peak to the wider response ([lesson 4](lessons/04_pulses_and_fourier.md)). The gain is paid for in resolution, so it is scored by the peak only.

<!-- the networks, recognition and the self-organizing map follow when their part of the run ends -->
